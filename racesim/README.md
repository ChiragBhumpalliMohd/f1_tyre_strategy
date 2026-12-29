# racesim

A lap by lap race simulator. Version 0 replays one 2026 race and measures how far its finishing gaps are from the real ones.

## The five steps

| Step | File | What it does | Status |
| :--- | :--- | :--- | :--- |
| 1 | `load.py` | Reads one race into the standard lap table | Your first task |
| 2 | `clean.py` | Labels laps and decides which are usable | Empty |
| 3 | `fit.py` | Estimates pace, fuel, tyre and pit loss numbers | Empty |
| 4 | `replay.py` | Runs a strategy lap by lap | Empty |
| 5 | `evaluate.py` | Compares simulated gaps with real gaps | Empty |

`model.py` holds the lap time formula, which steps 3 and 4 share.

## Set up

Run these from the main folder of the repo.

```bash
pip install -r requirements_racesim.txt
curl -L -o data/raw/2026_united_states.json "https://raw.githubusercontent.com/TracingInsights/2026/6edf4592eb5447176980b074fdf59691adeb2d93/United%20States%20Grand%20Prix/Race/session_laptimes.json"
pytest
```

The race file is about 350 KB and git ignores it. It comes from [TracingInsights](https://github.com/TracingInsights/2026), pinned to one version so the numbers cannot change under you.

## Writing load.py

Run `pytest` after every change. At the start every test fails with "load_laps is yours to write". That is expected. Work on the tiny race first:

```bash
pytest -k tiny
```

When those pass, run the real race:

```bash
pytest -k race_
```

When everything passes, `python run_v0.py` saves the lap table to `data/processed/laps.csv`.

### One hint per test

Open one only when you are stuck.

<details><summary>Columns</summary>
You need two moves: give columns new names, then keep only the ones in LAP_COLUMNS, in that order. The raw file has many you can ignore.
</details>

<details><summary>Text None becomes missing</summary>
The file holds the word "None" as text, so pandas does not know it means missing. What could you swap it for that pandas does understand?
</details>

<details><summary>Times and ages are numbers</summary>
A column that once held text can stay a text style column after the swap. Print laps.dtypes and look. pandas has a function whose name says exactly what you want: to numeric.
</details>

<details><summary>Pit laps are True or False</summary>
You do not need the pit time itself, only whether there is one. Which pandas method asks "is this value present?"
</details>

<details><summary>Track status stays as text</summary>
If this one fails, you probably converted every column to numbers. Convert only the ones that need it.
</details>

## Trying another race

Copy the file in `configs`, then change the race details, the source link and the numbers under `checks`. Point `run_v0.py` and `tests/test_load.py` at the new config.
