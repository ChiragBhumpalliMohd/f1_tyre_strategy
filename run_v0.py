"""Run version 0 of the race simulator. For now it runs step 1 only."""

import json
from pathlib import Path

from racesim.load import load_laps

ROOT = Path(__file__).parent
CONFIG = ROOT / "configs" / "2026_united_states.json"


def main():
    config = json.loads(CONFIG.read_text())
    raw_path = ROOT / config["raw_file"]
    if not raw_path.exists():
        raise SystemExit("Race file not found. racesim/README.md shows how to download it.")

    laps = load_laps(raw_path)
    out_path = ROOT / "data" / "processed" / "laps.csv"
    laps.to_csv(out_path, index=False)
    print(f"{config['race']}: saved {len(laps)} laps to {out_path.relative_to(ROOT)}")

    # Still to come: clean, fit, replay, evaluate.


if __name__ == "__main__":
    main()
