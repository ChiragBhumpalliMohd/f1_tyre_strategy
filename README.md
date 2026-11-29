# F1 Tyre Strategy and Degradation Prediction System

A full stack system that predicts Formula 1 tyre degradation and pit strategy from real race telemetry, then explains the results in plain English using AI.

Built as my final year project for a BSc in Computer Science at the University of East London (grade: 90%).

## What it does

* Pulls race telemetry for every Grand Prix from 2018 to 2025 using FastF1
* Predicts whether a 1 stop or 2 stop strategy is optimal with an **XGBoost classifier** trained on 18 engineered features
* Models tyre wear with a **three zone degradation model** (fresh, worn, cliff) calibrated from **2,865 real F1 stints across 23 circuits**
* Evaluates hundreds of candidate strategies per race and ranks them by degradation cost, track position cost and risk
* Compares the recommended strategy with what each driver actually did, stint by stint
* Uses the **Claude API** to write a plain English strategy debrief, with a rule based fallback if the API is unavailable
* Shows everything in an interactive React dashboard

## How it works

```
FastF1 telemetry  >  feature engineering  >  XGBoost classifier + degradation model  >  FastAPI  >  React dashboard
                                                                                          |
                                                                                     Claude API debrief
```

1. **Data:** race laps, stints, weather and safety car messages are loaded with FastF1.
2. **Features:** 18 features per driver per race, including pit loss, overtaking difficulty, safety car probability, grid position, track temperature, driver tyre management and interaction features such as degradation x temperature.
3. **Classification:** an XGBoost model predicts 1 stop vs 2 stop, evaluated with 5 fold cross validation and class balancing.
4. **Degradation model:** per circuit, per compound rates for fresh, worn and beyond the cliff tyres, fuel corrected and calibrated from real stints, with a global fallback for circuits without enough data.
5. **Strategy search:** every candidate compound sequence and pit lap is costed, then adjusted for lost track position and safety car expected value, and given a risk rating.
6. **Explaining:** all numbers are computed in Python first, and the Claude API only turns them into a readable briefing, so the AI never invents figures.

## Results

* **65.5% cross validated accuracy** (5 fold, standard deviation 9.3%) predicting 1 stop vs 2 stop strategies on 2,392 driver race samples, against a 52% baseline from always predicting the most common class
* Classes are well balanced (1,244 one stop vs 1,148 two stop), so the accuracy is not inflated by class imbalance
* The most important features were average stint length, pit loss ratio and race length

## Tech stack

| Area | Tools |
| :--- | :--- |
| Data | Python, FastF1, Pandas |
| Machine learning | XGBoost, scikit learn, NumPy |
| Backend | FastAPI |
| Frontend | React |
| AI | Claude API |

## Running it locally

**Backend**

```bash
pip install -r requirements.txt
python f1_server.py
```

**Frontend**

```bash
cd frontend
npm install
npm run dev
```

You will need a Claude API key set as an environment variable:

```bash
export ANTHROPIC_API_KEY=your_key_here
```

## Project structure

```
f1_server.py               FastAPI backend: data pipeline, XGBoost classifier, strategy engine, Claude briefings
cache_all.py               Downloads and caches race telemetry with FastF1
calibrate_deg.py           Calibrates the tyre degradation model
calibrate_per_circuit.py   Calibrates degradation rates for each circuit
per_circuit_rates.json     Calibrated degradation rates per circuit
calibration_results.csv    Calibration results
frontend/                  React dashboard (Vite)
```

## What I would build next

* Live predictions during a race weekend
* More circuits and seasons in the training data
* Weather data as an extra feature

## Author

**Mohd Chirag Bhumpalli**
[LinkedIn](https://www.linkedin.com/in/chiragbhumpalli) · bhumpallichirag@gmail.com
