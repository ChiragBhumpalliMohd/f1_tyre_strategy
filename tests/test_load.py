"""Checks for racesim/load.py. Run them with: pytest

The tests come in two groups.

1. Tiny race: two made up drivers and five laps, saved in tests/data.
   Small enough to check by eye. Start here.
2. Real race: the file named in configs. Skipped until you download it.
"""

import json
from pathlib import Path

import pytest
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from racesim.load import LAP_COLUMNS, load_laps

ROOT = Path(__file__).parent.parent
TINY = ROOT / "tests" / "data" / "tiny_race.json"
CONFIG = json.loads((ROOT / "configs" / "2026_united_states.json").read_text())
CHECKS = CONFIG["checks"]


def one_driver(laps, driver):
    return laps[laps["driver"] == driver].sort_values("lap")


# Group 1: the tiny race


@pytest.fixture
def tiny():
    return load_laps(TINY)


def test_tiny_has_the_standard_columns(tiny):
    assert list(tiny.columns) == LAP_COLUMNS


def test_tiny_has_one_row_per_driver_per_lap(tiny):
    assert len(tiny) == 10
    assert one_driver(tiny, "AAA")["lap"].tolist() == [1, 2, 3, 4, 5]
    assert one_driver(tiny, "BBB")["lap"].tolist() == [1, 2, 3, 4, 5]


def test_tiny_text_none_becomes_missing(tiny):
    bbb = one_driver(tiny, "BBB")
    assert bbb["lap_time_s"].isna().tolist() == [False, False, False, False, True]
    assert bbb["tyre_age"].isna().tolist() == [True, True, False, False, False]


def test_tiny_times_and_ages_are_numbers(tiny):
    for column in ["lap_time_s", "tyre_age", "session_time_s"]:
        assert is_numeric_dtype(tiny[column]), f"{column} holds text, not numbers"
    assert one_driver(tiny, "AAA")["lap_time_s"].sum() == pytest.approx(479.5)


def test_tiny_pit_laps_are_true_or_false(tiny):
    for column in ["is_in_lap", "is_out_lap"]:
        assert is_bool_dtype(tiny[column]), f"{column} should hold only True or False"
    aaa = one_driver(tiny, "AAA")
    assert aaa["is_in_lap"].tolist() == [False, False, True, False, False]
    assert aaa["is_out_lap"].tolist() == [False, False, False, True, False]
    assert not one_driver(tiny, "BBB")["is_in_lap"].any()


def test_tiny_track_status_stays_as_text(tiny):
    # "126" means codes 1, 2 and 6 all happened on that lap.
    # It is not the number one hundred and twenty six.
    assert one_driver(tiny, "BBB")["track_status"].tolist() == ["12", "1", "1", "1", "126"]


# Group 2: the real race


@pytest.fixture(scope="module")
def race():
    path = ROOT / CONFIG["raw_file"]
    if not path.exists():
        pytest.skip("race file not downloaded yet, see racesim/README.md")
    return load_laps(path)


def test_race_has_every_driver_and_lap(race):
    assert race["driver"].nunique() == CHECKS["drivers"]
    assert len(race) == CHECKS["rows"]
    assert race["lap"].max() == CONFIG["total_laps"]


def test_race_has_no_gaps_in_any_drivers_laps(race):
    for driver in race["driver"].unique():
        laps = one_driver(race, driver)["lap"].tolist()
        assert laps == list(range(1, len(laps) + 1)), f"{driver} has a missing or repeated lap"


def test_race_winner_lap_times_add_up_to_the_race_time(race):
    winner = one_driver(race, CHECKS["winner"])
    assert winner["lap_time_s"].sum() == pytest.approx(CHECKS["winner_time_s"], abs=0.01)


def test_race_lap_times_match_the_clock(race):
    # The clock moves from the end of lap 1 to the end of the last lap.
    # The lap times from lap 2 onwards should add up to the same amount.
    for driver in race["driver"].unique():
        laps = one_driver(race, driver)
        if laps["lap_time_s"].isna().any():
            continue  # a missing time cannot be added up
        clock = laps["session_time_s"].iloc[-1] - laps["session_time_s"].iloc[0]
        total = laps["lap_time_s"].iloc[1:].sum()
        assert total == pytest.approx(clock, abs=0.1), f"{driver} does not add up"


def test_race_tyre_age_goes_up_by_one_each_lap(race):
    for (driver, stint), laps in race.groupby(["driver", "stint"]):
        steps = laps.sort_values("lap")["tyre_age"].diff().dropna()
        assert (steps == 1).all(), f"{driver} stint {stint} has a jump in tyre age"
