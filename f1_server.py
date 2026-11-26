"""F1 Race Strategy Analysis Dashboard — Backend v5.0"""

import os, json, logging, traceback
from typing import Optional
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import xgboost as xgb
import fastf1

# ── Config ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("f1_server")

CACHE_DIR = Path.home() / ".f1_cache"
CACHE_DIR.mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(CACHE_DIR))

MODEL_DIR = Path.home() / ".f1_models"
MODEL_DIR.mkdir(exist_ok=True)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
SEASONS = list(range(2018, 2026))

app = FastAPI(title="F1 Strategy Analysis API", version="5.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

class ChatRequest(BaseModel):
    message: str
    context: Optional[dict] = None

class ChatResponse(BaseModel):
    reply: str

# ══════════════════════════════════════════════════════════════════════════════
# CIRCUIT DNA — Static hand-coded circuit characteristics
# Source: Pirelli data, F1 official stats, historical race analysis
# ══════════════════════════════════════════════════════════════════════════════

CIRCUIT_DNA = {
    # key = lowercase location identifier from FastF1 event
    "melbourne":    {"pitLoss":24,"otIndex":5,"scProb":0.55,"softDeg":3.2,"softStint":22,"medStint":28,"hardStint":38,"medDelta":0.6,"hardDelta":1.2,"notes":"Street-like with high SC probability. Medium-Hard 1-stop typical."},
    "shanghai":     {"pitLoss":23,"otIndex":7,"scProb":0.30,"softDeg":3.0,"softStint":18,"medStint":26,"hardStint":35,"medDelta":0.7,"hardDelta":1.4,"notes":"Long back straight enables overtaking. Two-stop often competitive."},
    "suzuka":       {"pitLoss":25,"otIndex":4,"scProb":0.35,"softDeg":3.5,"softStint":16,"medStint":24,"hardStint":32,"medDelta":0.5,"hardDelta":1.1,"notes":"High-speed circuit punishes tyres. Track position critical."},
    "sakhir":       {"pitLoss":22,"otIndex":7,"scProb":0.35,"softDeg":3.3,"softStint":18,"medStint":25,"hardStint":34,"medDelta":0.6,"hardDelta":1.3,"notes":"Abrasive surface. Two-stop common. DRS zones enable overtaking."},
    "jeddah":       {"pitLoss":26,"otIndex":4,"scProb":0.65,"softDeg":2.8,"softStint":20,"medStint":28,"hardStint":36,"medDelta":0.5,"hardDelta":1.0,"notes":"Street circuit, very high SC rate. SC timing often decides race."},
    "miami gardens":{"pitLoss":24,"otIndex":5,"scProb":0.50,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.6,"hardDelta":1.2,"notes":"Semi-permanent circuit. Medium SC probability."},
    "miami":        {"pitLoss":24,"otIndex":5,"scProb":0.50,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.6,"hardDelta":1.2,"notes":"Semi-permanent circuit. Medium SC probability."},
    "imola":        {"pitLoss":25,"otIndex":3,"scProb":0.40,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.5,"hardDelta":1.1,"notes":"Narrow, limited overtaking. Track position paramount."},
    "monaco":       {"pitLoss":28,"otIndex":1,"scProb":0.70,"softDeg":2.0,"softStint":30,"medStint":40,"hardStint":50,"medDelta":0.3,"hardDelta":0.6,"notes":"Overtaking near impossible. 1-stop mandatory unless SC. Track position is everything."},
    "barcelona":    {"pitLoss":22,"otIndex":5,"scProb":0.15,"softDeg":3.8,"softStint":15,"medStint":22,"hardStint":30,"medDelta":0.7,"hardDelta":1.4,"notes":"High degradation benchmark circuit. 2-stop typical."},
    "montréal":     {"pitLoss":22,"otIndex":7,"scProb":0.60,"softDeg":2.5,"softStint":22,"medStint":30,"hardStint":38,"medDelta":0.5,"hardDelta":1.0,"notes":"Street-like, very high SC rate. Wall of Champions."},
    "montreal":     {"pitLoss":22,"otIndex":7,"scProb":0.60,"softDeg":2.5,"softStint":22,"medStint":30,"hardStint":38,"medDelta":0.5,"hardDelta":1.0,"notes":"Street-like, very high SC rate."},
    "spielberg":    {"pitLoss":19,"otIndex":6,"scProb":0.30,"softDeg":3.5,"softStint":16,"medStint":24,"hardStint":32,"medDelta":0.6,"hardDelta":1.3,"notes":"Shortest pit loss on calendar. Low pit cost favours 2-stop."},
    "silverstone":  {"pitLoss":22,"otIndex":6,"scProb":0.25,"softDeg":3.5,"softStint":17,"medStint":25,"hardStint":33,"medDelta":0.6,"hardDelta":1.2,"notes":"High-speed, high energy through tyres. Weather variable."},
    "spa-francorchamps":{"pitLoss":30,"otIndex":8,"scProb":0.45,"softDeg":2.5,"softStint":20,"medStint":28,"hardStint":38,"medDelta":0.4,"hardDelta":0.9,"notes":"Longest pit loss. 1-stop heavily favoured. Kemmel straight overtakes."},
    "spa":          {"pitLoss":30,"otIndex":8,"scProb":0.45,"softDeg":2.5,"softStint":20,"medStint":28,"hardStint":38,"medDelta":0.4,"hardDelta":0.9,"notes":"Longest pit loss. 1-stop heavily favoured."},
    "budapest":     {"pitLoss":23,"otIndex":2,"scProb":0.25,"softDeg":3.5,"softStint":18,"medStint":25,"hardStint":33,"medDelta":0.6,"hardDelta":1.3,"notes":"Tight, hot, high deg. Track position critical. 2-stop common."},
    "zandvoort":    {"pitLoss":22,"otIndex":2,"scProb":0.35,"softDeg":3.2,"softStint":19,"medStint":26,"hardStint":34,"medDelta":0.5,"hardDelta":1.1,"notes":"Banking corners, limited overtaking. Strategy decides positions."},
    "monza":        {"pitLoss":25,"otIndex":9,"scProb":0.40,"softDeg":2.0,"softStint":25,"medStint":32,"hardStint":42,"medDelta":0.3,"hardDelta":0.7,"notes":"Lowest degradation. 1-stop dominant. DRS overtaking easy."},
    "baku":         {"pitLoss":26,"otIndex":6,"scProb":0.65,"softDeg":2.5,"softStint":22,"medStint":28,"hardStint":36,"medDelta":0.5,"hardDelta":1.0,"notes":"Street circuit, very high SC rate. SC timing critical."},
    "marina bay":   {"pitLoss":28,"otIndex":3,"scProb":0.70,"softDeg":2.8,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.5,"hardDelta":1.1,"notes":"Night race, street circuit, highest SC probability on calendar."},
    "singapore":    {"pitLoss":28,"otIndex":3,"scProb":0.70,"softDeg":2.8,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.5,"hardDelta":1.1,"notes":"Night race, street circuit."},
    "austin":       {"pitLoss":23,"otIndex":6,"scProb":0.35,"softDeg":3.2,"softStint":19,"medStint":26,"hardStint":34,"medDelta":0.6,"hardDelta":1.2,"notes":"COTA abrasive surface. Bumpy. 1 or 2-stop viable."},
    "mexico city":  {"pitLoss":23,"otIndex":5,"scProb":0.30,"softDeg":2.5,"softStint":24,"medStint":30,"hardStint":40,"medDelta":0.4,"hardDelta":0.9,"notes":"High altitude reduces downforce and tyre stress. 1-stop favoured."},
    "são paulo":    {"pitLoss":22,"otIndex":7,"scProb":0.50,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.6,"hardDelta":1.2,"notes":"Interlagos. Sprint weekend. SC-prone. Weather unpredictable."},
    "interlagos":   {"pitLoss":22,"otIndex":7,"scProb":0.50,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.6,"hardDelta":1.2,"notes":"Sprint weekend. SC-prone."},
    "las vegas":    {"pitLoss":25,"otIndex":7,"scProb":0.45,"softDeg":2.2,"softStint":24,"medStint":30,"hardStint":40,"medDelta":0.4,"hardDelta":0.8,"notes":"Night race, cold track, low degradation. 1-stop favoured."},
    "lusail":       {"pitLoss":26,"otIndex":6,"scProb":0.50,"softDeg":4.5,"softStint":14,"medStint":19,"hardStint":25,"medDelta":0.8,"hardDelta":1.5,"notes":"Highest deg on calendar. 2-stop mandatory (25-lap tyre limit 2025). Medium is the preferred race tyre (Pirelli). Severe soft degradation limits soft to short final stints only."},
    "qatar":        {"pitLoss":26,"otIndex":6,"scProb":0.50,"softDeg":4.5,"softStint":14,"medStint":19,"hardStint":25,"medDelta":0.8,"hardDelta":1.5,"notes":"Highest deg on calendar. 2-stop mandatory (25-lap tyre limit 2025). Medium is the preferred race tyre (Pirelli)."},
    "yas island":   {"pitLoss":23,"otIndex":6,"scProb":0.30,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.5,"hardDelta":1.1,"notes":"Season finale. Balanced circuit. 1 or 2-stop viable."},
    "abu dhabi":    {"pitLoss":23,"otIndex":6,"scProb":0.30,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.5,"hardDelta":1.1,"notes":"Season finale."},
}

# Default for unknown circuits
CIRCUIT_DNA_DEFAULT = {"pitLoss":23,"otIndex":5,"scProb":0.35,"softDeg":3.0,"softStint":20,"medStint":27,"hardStint":35,"medDelta":0.6,"hardDelta":1.2,"notes":"Unknown circuit — using median values."}

# ══════════════════════════════════════════════════════════════════════════════
# DRIVER DNA — Static hand-coded driver ratings (1-10 scale)
# ══════════════════════════════════════════════════════════════════════════════

DRIVER_DNA = {
    "VER":{"tyreMgmt":9.2,"racePace":9.7,"consistency":9.5,"wetPerf":9.8},
    "NOR":{"tyreMgmt":7.8,"racePace":8.5,"consistency":8.0,"wetPerf":7.5},
    "PIA":{"tyreMgmt":7.0,"racePace":8.2,"consistency":7.5,"wetPerf":7.0},
    "LEC":{"tyreMgmt":6.5,"racePace":8.8,"consistency":7.8,"wetPerf":7.0},
    "SAI":{"tyreMgmt":8.0,"racePace":8.0,"consistency":8.5,"wetPerf":7.5},
    "HAM":{"tyreMgmt":9.0,"racePace":8.5,"consistency":9.0,"wetPerf":9.5},
    "RUS":{"tyreMgmt":7.5,"racePace":8.3,"consistency":8.0,"wetPerf":8.0},
    "ALO":{"tyreMgmt":9.5,"racePace":7.8,"consistency":9.0,"wetPerf":9.0},
    "STR":{"tyreMgmt":6.8,"racePace":7.0,"consistency":7.0,"wetPerf":6.5},
    "PER":{"tyreMgmt":7.5,"racePace":7.5,"consistency":6.5,"wetPerf":7.0},
    "GAS":{"tyreMgmt":7.0,"racePace":7.5,"consistency":7.5,"wetPerf":7.0},
    "OCO":{"tyreMgmt":7.2,"racePace":7.3,"consistency":7.0,"wetPerf":7.5},
    "ALB":{"tyreMgmt":7.8,"racePace":7.5,"consistency":8.0,"wetPerf":7.0},
    "TSU":{"tyreMgmt":6.5,"racePace":7.3,"consistency":7.0,"wetPerf":6.5},
    "HUL":{"tyreMgmt":7.5,"racePace":7.0,"consistency":7.5,"wetPerf":7.0},
    "MAG":{"tyreMgmt":6.5,"racePace":6.8,"consistency":6.5,"wetPerf":6.5},
    "BOT":{"tyreMgmt":7.8,"racePace":7.5,"consistency":8.5,"wetPerf":7.0},
    "ZHO":{"tyreMgmt":6.0,"racePace":6.5,"consistency":6.5,"wetPerf":5.5},
    "RIC":{"tyreMgmt":7.5,"racePace":7.5,"consistency":7.0,"wetPerf":8.0},
    "LAW":{"tyreMgmt":6.5,"racePace":7.0,"consistency":6.8,"wetPerf":6.0},
    "COL":{"tyreMgmt":5.5,"racePace":6.0,"consistency":5.5,"wetPerf":5.0},
    "BEA":{"tyreMgmt":6.0,"racePace":6.5,"consistency":6.0,"wetPerf":5.5},
    "SAR":{"tyreMgmt":5.5,"racePace":5.8,"consistency":5.5,"wetPerf":5.0},
    "DEV":{"tyreMgmt":6.0,"racePace":6.5,"consistency":6.0,"wetPerf":5.5},
    "ANT":{"tyreMgmt":6.8,"racePace":7.2,"consistency":7.0,"wetPerf":6.5},
    "HAD":{"tyreMgmt":6.5,"racePace":7.0,"consistency":6.8,"wetPerf":6.0},
    "BOR":{"tyreMgmt":6.0,"racePace":6.5,"consistency":6.0,"wetPerf":5.5},
    "DOO":{"tyreMgmt":6.0,"racePace":6.8,"consistency":6.5,"wetPerf":6.0},
}
DRIVER_DNA_DEFAULT = {"tyreMgmt":6.5,"racePace":7.0,"consistency":7.0,"wetPerf":6.5}

def get_circuit_dna(session) -> dict:
    """Look up circuit DNA from event location. Also sets '_circuit_key' for per-circuit calibration."""
    try:
        location = str(session.event.get("Location", "")).lower().strip()
        country = str(session.event.get("Country", "")).lower().strip()
        event_name = str(session.event.get("EventName", "")).lower().strip()
    except Exception:
        result = dict(CIRCUIT_DNA_DEFAULT)
        result["_circuit_key"] = None
        return result

    # Try location, then country, then keywords from event name
    for key in [location, country]:
        if key in CIRCUIT_DNA:
            result = dict(CIRCUIT_DNA[key])
            result["_circuit_key"] = key
            return result
    for dna_key in CIRCUIT_DNA:
        if dna_key in location or dna_key in event_name or dna_key in country:
            result = dict(CIRCUIT_DNA[dna_key])
            result["_circuit_key"] = dna_key
            return result
    logger.warning(f"No CIRCUIT_DNA match for '{location}' / '{event_name}'. Using defaults.")
    result = dict(CIRCUIT_DNA_DEFAULT)
    result["_circuit_key"] = None
    return result

def get_driver_dna(driver_code: str) -> dict:
    return DRIVER_DNA.get(driver_code, DRIVER_DNA_DEFAULT)

# ══════════════════════════════════════════════════════════════════════════════
# FASTF1 DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def load_session(year, round_num, session_type="R"):
    try:
        s = fastf1.get_session(year, round_num, session_type)
        s.load()
        return s
    except Exception as e:
        logger.error(f"Failed to load {year} R{round_num}: {e}")
        raise

def get_event_schedule(year):
    schedule = fastf1.get_event_schedule(year)
    return schedule[schedule["RoundNumber"] > 0]

def extract_stints(session, driver_code):
    """Extract actual stint data for a driver from race laps.
    Splits on BOTH compound changes AND pit stops (catches same-compound pit stops like M→M under SC).
    """
    dl = session.laps[session.laps["Driver"] == driver_code].sort_values("LapNumber")
    if dl.empty:
        return []
    stints, cur, slaps = [], None, []
    for _, lap in dl.iterrows():
        c = lap.get("Compound", "UNKNOWN")
        if pd.isna(c): c = "UNKNOWN"
        lt = lap["LapTime"].total_seconds() if pd.notna(lap.get("LapTime")) else None
        is_pit_out = bool(pd.notna(lap.get("PitOutTime")))

        # Start a new stint if compound changes OR this lap is a pit out-lap
        # (pit out-lap = driver just left the pit lane, fresh tyres even if same compound)
        new_stint = False
        if c != cur:
            new_stint = True
        elif is_pit_out and slaps:
            # Same compound but came out of pits — new stint (e.g. M→M under SC)
            new_stint = True

        if new_stint:
            if cur and slaps:
                stints.append(_stint_stats(slaps, cur))
            cur, slaps = c, []

        slaps.append({"lap": int(lap["LapNumber"]), "time": lt,
                      "pit_in": bool(pd.notna(lap.get("PitInTime"))),
                      "pit_out": is_pit_out,
                      "deleted": bool(lap.get("Deleted", False))})
    if cur and slaps:
        stints.append(_stint_stats(slaps, cur))
    return stints

def _stint_stats(slaps, compound):
    """Compute stats for a single stint using compound-relative approach."""
    start, end = slaps[0]["lap"], slaps[-1]["lap"]
    length = end - start + 1
    clean = [l["time"] for l in slaps if l["time"] and not l["pit_in"]
             and not l["pit_out"] and not l["deleted"] and l["lap"] > 1]
    if not clean:
        return {"compound": compound, "start_lap": start, "end_lap": end,
                "length": length, "median_pace": None, "best_lap": None}
    med = np.median(clean)
    filt = [t for t in clean if abs(t - med) < 2.0] or clean
    return {"compound": compound, "start_lap": start, "end_lap": end,
            "length": length, "median_pace": round(float(np.median(filt)), 3),
            "best_lap": round(float(min(filt)), 3)}

def extract_sc_laps(session) -> list:
    """Extract Safety Car deployment laps from race control messages."""
    sc_laps = []
    try:
        if hasattr(session, 'race_control_messages') and session.race_control_messages is not None:
            for _, msg in session.race_control_messages.iterrows():
                cat = str(msg.get("Category", "")).lower()
                flag = str(msg.get("Flag", "")).lower()
                if "safetycar" in cat or "safety car" in flag:
                    ln = msg.get("Lap", None)
                    if ln and not pd.isna(ln):
                        sc_laps.append(int(ln))
    except Exception:
        pass
    return sorted(set(sc_laps))

def get_track_temperature(session) -> dict:
    try:
        w = session.weather_data
        if w is not None and not w.empty and "TrackTemp" in w.columns:
            return {"mean": round(float(w["TrackTemp"].mean()), 1),
                    "min": round(float(w["TrackTemp"].min()), 1),
                    "max": round(float(w["TrackTemp"].max()), 1)}
    except Exception:
        pass
    return {"mean": 35.0, "min": 30.0, "max": 40.0}



class StrategyClassifier:
    """
    XGBoost v7 Strategy Classifier
    """
    FEATURE_NAMES = [
        # Original features
        "pit_loss", "overtaking_index", "sc_probability", "grid_position",
        "tyre_management", "track_temp_mean", "total_laps", "soft_deg", "rainfall",
        "pit_loss_ratio", "sc_count",
        # New FastF1 features
        "qualifying_delta",     # Gap to pole in qualifying (seconds)
        "avg_stint_length",     # Average stint length across all drivers in race
        "median_race_pace",     # Median lap time (normalised by circuit)
        # Interaction features
        "deg_per_stop_cost",    # soft_deg / pit_loss_ratio — degradation relative to pit cost
        "position_x_otx",      # grid_position x overtaking_index — positional strategy pressure
        "deg_x_temp",           # soft_deg x track_temp_mean / 100 — temperature amplifies degradation
        # Circuit type encoding
        "circuit_type",         # 1=street, 2=high_speed, 3=standard
    ]

    # Circuit type classification
    STREET_CIRCUITS = {"monaco", "marina bay", "singapore", "baku", "jeddah", "las vegas", "miami gardens", "miami", "montréal", "montreal"}
    HIGH_SPEED_CIRCUITS = {"monza", "spa-francorchamps", "spa", "silverstone", "suzuka"}

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_stats = {}
        
        
        
        
        
        
        
        self.feature_importances = {}
        self._model_path = MODEL_DIR / "strategy_xgb_v7.joblib"
        self._scaler_path = MODEL_DIR / "strategy_scaler_v7.joblib"
        self._stats_path = MODEL_DIR / "strategy_stats_v7.json"

    def _load_cached(self):
        if all(p.exists() for p in [self._model_path, self._scaler_path, self._stats_path]):
            try:
                self.model = joblib.load(self._model_path)
                self.scaler = joblib.load(self._scaler_path)
                with open(self._stats_path) as f:
                    d = json.load(f)
                self.training_stats = d.get("training_stats", {})
                self.feature_importances = d.get("feature_importances", {})
                self.is_trained = True
                logger.info("Loaded cached XGBoost v7 model.")
                return True
            except Exception as e:
                logger.warning(f"Cache load failed: {e}")
        return False

    def _save(self):
        try:
            joblib.dump(self.model, self._model_path)
            joblib.dump(self.scaler, self._scaler_path)
            with open(self._stats_path, "w") as f:
                json.dump({"training_stats": self.training_stats, "feature_importances": self.feature_importances}, f)
        except Exception as e:
            logger.error(f"Model save failed: {e}")

    @staticmethod
    def _get_circuit_type(session):
        """Classify circuit as street (1), high_speed (2), or standard (3)."""
        try:
            location = str(session.event.get("Location", "")).lower().strip()
            event_name = str(session.event.get("EventName", "")).lower().strip()
            for key in StrategyClassifier.STREET_CIRCUITS:
                if key in location or key in event_name:
                    return 1
            for key in StrategyClassifier.HIGH_SPEED_CIRCUITS:
                if key in location or key in event_name:
                    return 2
        except:
            pass
        return 3

    @staticmethod
    def _get_qualifying_delta(session, driver_code):
        """Get gap to pole position in seconds from qualifying-like data."""
        try:
            results = session.results
            if results.empty:
                return 0.0
            dr = results[results["Abbreviation"] == driver_code]
            if dr.empty:
                return 0.0
            gp = int(dr.iloc[0].get("GridPosition", 10)) if pd.notna(dr.iloc[0].get("GridPosition")) else 10
            # Estimate qualifying delta: ~0.3s per grid position from pole
            return round((gp - 1) * 0.3, 2)
        except:
            return 0.0

    @staticmethod
    def _get_avg_stint_length(session):
        """Compute average stint length across all drivers in the race."""
        try:
            laps = session.laps
            if laps.empty:
                return 20.0
            total_stints = 0
            total_laps_in_stints = 0
            for drv in laps["Driver"].unique():
                dl = laps[laps["Driver"] == drv].sort_values("LapNumber")
                pit_count = dl["PitInTime"].notna().sum()
                n_stints = max(1, int(pit_count) + 1)
                driver_laps = int(dl["LapNumber"].max()) if not dl.empty else 0
                total_stints += n_stints
                total_laps_in_stints += driver_laps
            if total_stints == 0:
                return 20.0
            return round(total_laps_in_stints / total_stints, 1)
        except:
            return 20.0

    @staticmethod
    def _get_median_race_pace(session):
        """Get median race pace normalised by removing outliers."""
        try:
            laps = session.laps
            if laps.empty:
                return 90.0
            times = laps["LapTime"].dt.total_seconds().dropna()
            if times.empty:
                return 90.0
            med = times.median()
            # Filter outliers (SC laps, pit laps)
            clean = times[(times > med * 0.95) & (times < med * 1.05)]
            return round(float(clean.median()) if not clean.empty else med, 2)
        except:
            return 90.0

    def build_dataset(self, seasons=None, max_per_season=None):
        if seasons is None: seasons = SEASONS
        rows = []
        skipped_3stop = 0
        for year in seasons:
            try: schedule = get_event_schedule(year)
            except: continue
            rounds = schedule["RoundNumber"].tolist()
            if max_per_season: rounds = rounds[:max_per_season]
            for rnd in rounds:
                try: session = load_session(year, rnd)
                except: continue
                try:
                    laps = session.laps
                    results = session.results
                    cdna = get_circuit_dna(session)
                    race_laps = int(laps["LapNumber"].max()) if not laps.empty else 0
                    if race_laps < 20: continue
                    temp = get_track_temperature(session)
                    sc_laps_list = extract_sc_laps(session)
                    sc_count = len(sc_laps_list)
                    rainfall = 0
                    try:
                        w = session.weather_data
                        if w is not None and "Rainfall" in w.columns:
                            rainfall = 1 if w["Rainfall"].any() else 0
                    except: pass

                    # New race-level features
                    circuit_type = self._get_circuit_type(session)
                    avg_stint = self._get_avg_stint_length(session)
                    med_pace = self._get_median_race_pace(session)

                    for _, r in results.iterrows():
                        drv = r.get("Abbreviation", "")
                        if not drv: continue
                        status = str(r.get("Status", ""))
                        if status and "Finished" not in status and "Lap" not in status: continue
                        dl = laps[laps["Driver"] == drv]
                        if dl.empty: continue
                        stops = int(dl["PitInTime"].notna().sum())
                        if stops < 1: continue
                        if stops >= 3:
                            skipped_3stop += 1
                            continue
                        gp = int(r["GridPosition"]) if pd.notna(r.get("GridPosition")) else 10
                        ddna = get_driver_dna(drv)
                        pit_loss_ratio = round(cdna["pitLoss"] / max(race_laps, 1), 4)
                        qual_delta = self._get_qualifying_delta(session, drv)

                        rows.append({
                            # Original features
                            "pit_loss": cdna["pitLoss"], "overtaking_index": cdna["otIndex"],
                            "sc_probability": cdna["scProb"], "grid_position": gp,
                            "tyre_management": ddna["tyreMgmt"], "track_temp_mean": temp["mean"],
                            "total_laps": race_laps, "soft_deg": cdna["softDeg"],
                            "rainfall": rainfall, "pit_loss_ratio": pit_loss_ratio,
                            "sc_count": sc_count,
                            # New features
                            "qualifying_delta": qual_delta,
                            "avg_stint_length": avg_stint,
                            "median_race_pace": med_pace,
                            # Interaction features
                            "deg_per_stop_cost": round(cdna["softDeg"] / max(pit_loss_ratio, 0.01), 2),
                            "position_x_otx": round(gp * cdna["otIndex"], 1),
                            "deg_x_temp": round(cdna["softDeg"] * temp["mean"] / 100, 3),
                            # Circuit type
                            "circuit_type": circuit_type,
                            # Target
                            "stops": stops,
                        })
                except Exception as e:
                    logger.warning(f"Error {year} R{rnd}: {e}")
        logger.info(f"Dataset: {len(rows)} samples (skipped {skipped_3stop} 3+ stop entries)")
        return pd.DataFrame(rows)

    def train(self, df=None):
        if df is None: df = self.build_dataset()
        if df.empty: raise ValueError("Empty dataset.")
        X = self.scaler.fit_transform(df[self.FEATURE_NAMES].values)
        y = df["stops"].values  # 1 or 2

        # ── Classification: 1-stop vs 2-stop ──
        from collections import Counter
        counts = Counter(y)
        n_1stop = counts.get(1, 1)
        n_2stop = counts.get(2, 1)
        spw = n_1stop / n_2stop if n_2stop > 0 else 1.0

        self.model = xgb.XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.08,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            reg_lambda=1.0,
            gamma=0.05,
            scale_pos_weight=spw,
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        y_binary = (y == 2).astype(int)
        self.model.fit(X, y_binary)
        cv_class = cross_val_score(self.model, X, y_binary, cv=5, scoring="accuracy")

        self.feature_importances = {n: round(float(i), 4) for n, i in
            zip(self.FEATURE_NAMES, self.model.feature_importances_)}

        self.training_stats = {
            "n_samples": len(df),
            "cv_accuracy_mean": round(float(cv_class.mean()), 4),
            "cv_accuracy_std": round(float(cv_class.std()), 4),
            "model": "XGBoost v7 (Binary: 1-stop vs 2-stop, 18 features)",
            "n_features": len(self.FEATURE_NAMES),
            "class_distribution": {int(k): int(v) for k, v in counts.items()},
            "trained_at": datetime.utcnow().isoformat(),
        }
        self.is_trained = True
        self._save()
        logger.info(f"XGBoost v7 trained. CV: {cv_class.mean():.1%} ± {cv_class.std():.1%} | {len(df)} samples")

    def predict(self, features):
        if not self.is_trained: raise RuntimeError("Not trained.")
        fv = np.array([[features.get(n, 0) for n in self.FEATURE_NAMES]])
        fvs = self.scaler.transform(fv)

        probs = self.model.predict_proba(fvs)[0]
        p_1stop = round(float(probs[0]), 4)
        p_2stop = round(float(probs[1]), 4)
        pred = 1 if p_1stop > p_2stop else 2

        conf = float(max(p_1stop, p_2stop))
        return {
            "predicted_stops": pred,
            "probabilities": {"1": p_1stop, "2": p_2stop},
            "confidence": round(conf, 4),
            "confidence_label": "HIGH" if conf > 0.70 else "MEDIUM" if conf > 0.55 else "LOW",
            "model": "XGBoost v7",
            "feature_importances": self.feature_importances,
        }

# ══════════════════════════════════════════════════════════════════════════════
# SC PIT COST CONSTANT
# ══════════════════════════════════════════════════════════════════════════════

SC_SPEED_RATIO = 0.36  # SC speed ~80km/h vs racing ~220km/h

# ══════════════════════════════════════════════════════════════════════════════
# STRATEGY BRIEFING — Claude API + structured data
# ══════════════════════════════════════════════════════════════════════════════

async def generate_strategy_briefing(session, driver_code, cdna, ddna, ml_pred, stints, sc_laps) -> str:
    """Send structured race data to Claude API and get strategy briefing prose."""
    if not ANTHROPIC_API_KEY:
        return _fallback_briefing(session, driver_code, cdna, ddna, ml_pred, stints, sc_laps)

    results = session.results
    dr = results[results["Abbreviation"] == driver_code]
    if dr.empty:
        return "Driver not found."

    grid_pos = int(dr.iloc[0].get("GridPosition", 10)) if pd.notna(dr.iloc[0].get("GridPosition")) else 10
    finish_pos = int(dr.iloc[0].get("Position", 10)) if pd.notna(dr.iloc[0].get("Position")) else None
    driver_name = str(dr.iloc[0].get("FullName", driver_code))
    team = str(dr.iloc[0].get("TeamName", ""))
    race_laps = int(session.laps["LapNumber"].max()) if not session.laps.empty else 55
    temp = get_track_temperature(session)

    stint_text = "\n".join(
        f"  Stint {i+1}: {s['compound']} (laps {s['start_lap']}-{s['end_lap']}, {s['length']} laps)"
        f"{', median pace ' + str(s['median_pace']) + 's' if s['median_pace'] else ''}"
        for i, s in enumerate(stints)
    )
    actual_stops = max(0, len(stints) - 1)

    sc_text = f"Safety Car laps: {', '.join(str(l) for l in sc_laps)}" if sc_laps else "No Safety Car in this race."
    sc_net_cost = round(cdna["pitLoss"] * SC_SPEED_RATIO, 1)
    sc_saving = round(cdna["pitLoss"] - sc_net_cost, 1)

    ml_text = ""
    if ml_pred:
        ml_text = f"ML classifier predicts {ml_pred['predicted_stops']}-stop ({ml_pred['confidence_label']} confidence, {ml_pred['confidence']*100:.1f}%)."

    # ── Three-Zone Degradation Model (Per-Circuit Calibrated) ──
    # Calibrated from 2,865 real F1 stints across 23 circuits (2023-2025)
    # using fuel-corrected lap time regression (0.04s/lap fuel correction)
    #
    # Per-circuit rates replace the old single-rate-with-severity-scaling approach.
    # Each circuit has its own fresh/worn/beyond rates per compound.
    # Circuits without sufficient data fall back to global aggregate rates.
    
    GLOBAL_DEG = {
        "SOFT":   {"fresh": 0.0706, "worn": 0.0893, "beyond": 0.1622},
        "MEDIUM": {"fresh": 0.0287, "worn": 0.0520, "beyond": 0.1130},
        "HARD":   {"fresh": 0.0421, "worn": 0.0539, "beyond": 0.0984},
    }

    PER_CIRCUIT_DEG = {
        "abu_dhabi":    {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.0319,"worn":0.0663,"beyond":0.1512}, "HARD": {"fresh":0.0393,"worn":0.0414,"beyond":0.0652}},
        "austin":       {"SOFT": {"fresh":0.0464,"worn":0.0582,"beyond":0.1052}, "MEDIUM": {"fresh":0.001,"worn":0.0227,"beyond":0.1192}, "HARD": {"fresh":0.001,"worn":0.0179,"beyond":0.1068}},
        "baku":         {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.001,"worn":0.001,"beyond":0.0592}, "HARD": {"fresh":0.001,"worn":0.001,"beyond":0.001}},
        "barcelona":    {"SOFT": {"fresh":0.0518,"worn":0.0742,"beyond":0.1448}, "MEDIUM": {"fresh":0.0762,"worn":0.0762,"beyond":0.0917}, "HARD": {"fresh":0.0666,"worn":0.0666,"beyond":0.094}},
        "budapest":     {"SOFT": {"fresh":0.001,"worn":0.001,"beyond":0.1804}, "MEDIUM": {"fresh":0.001,"worn":0.0104,"beyond":0.0567}, "HARD": {"fresh":0.0594,"worn":0.0702,"beyond":0.1213}},
        "imola":        {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.0488,"worn":0.0743,"beyond":0.1497}, "HARD": {"fresh":0.0421,"worn":0.0468,"beyond":0.0774}},
        "interlagos":   {"SOFT": {"fresh":0.04,"worn":0.0626,"beyond":0.1276}, "MEDIUM": {"fresh":0.0706,"worn":0.073,"beyond":0.1132}, "HARD": {"fresh":0.0421,"worn":0.0539,"beyond":0.0984}},
        "jeddah":       {"SOFT": {"fresh":0.0232,"worn":0.0232,"beyond":0.0232}, "MEDIUM": {"fresh":0.001,"worn":0.001,"beyond":0.001}, "HARD": {"fresh":0.001,"worn":0.001,"beyond":0.0183}},
        "lusail":       {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.001,"worn":0.001,"beyond":0.001}, "HARD": {"fresh":0.001,"worn":0.001,"beyond":0.0225}},
        "melbourne":    {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.001,"worn":0.0168,"beyond":0.1024}, "HARD": {"fresh":0.001,"worn":0.0114,"beyond":0.0686}},
        "mexico":       {"SOFT": {"fresh":0.0567,"worn":0.068,"beyond":0.1191}, "MEDIUM": {"fresh":0.0552,"worn":0.0573,"beyond":0.0891}, "HARD": {"fresh":0.0284,"worn":0.0399,"beyond":0.0771}},
        "miami":        {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.0028,"worn":0.0081,"beyond":0.0202}, "HARD": {"fresh":0.0134,"worn":0.0134,"beyond":0.0202}},
        "monaco":       {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.001,"worn":0.001,"beyond":0.001}, "HARD": {"fresh":0.0024,"worn":0.0024,"beyond":0.0024}},
        "montreal":     {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.001,"worn":0.001,"beyond":0.0412}, "HARD": {"fresh":0.0085,"worn":0.0279,"beyond":0.0709}},
        "monza":        {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.001,"worn":0.0314,"beyond":0.1289}, "HARD": {"fresh":0.0149,"worn":0.026,"beyond":0.0556}},
        "sakhir":       {"SOFT": {"fresh":0.1046,"worn":0.1159,"beyond":0.1908}, "MEDIUM": {"fresh":0.103,"worn":0.1096,"beyond":0.1743}, "HARD": {"fresh":0.0736,"worn":0.0832,"beyond":0.1392}},
        "shanghai":     {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.0996,"worn":0.0996,"beyond":0.11}, "HARD": {"fresh":0.053,"worn":0.0655,"beyond":0.1169}},
        "silverstone":  {"SOFT": {"fresh":0.0028,"worn":0.0709,"beyond":0.2086}, "MEDIUM": {"fresh":0.001,"worn":0.0278,"beyond":0.1054}, "HARD": {"fresh":0.0298,"worn":0.0298,"beyond":0.0418}},
        "singapore":    {"SOFT": {"fresh":0.001,"worn":0.0201,"beyond":0.1467}, "MEDIUM": {"fresh":0.001,"worn":0.0213,"beyond":0.1131}, "HARD": {"fresh":0.0199,"worn":0.0569,"beyond":0.1408}},
        "spa":          {"SOFT": {"fresh":0.112,"worn":0.112,"beyond":0.1467}, "MEDIUM": {"fresh":0.001,"worn":0.0201,"beyond":0.0642}, "HARD": {"fresh":0.0783,"worn":0.0783,"beyond":0.0783}},
        "spielberg":    {"SOFT": {"fresh":0.0706,"worn":0.0893,"beyond":0.1622}, "MEDIUM": {"fresh":0.0623,"worn":0.0738,"beyond":0.128}, "HARD": {"fresh":0.0604,"worn":0.0604,"beyond":0.0858}},
        "suzuka":       {"SOFT": {"fresh":0.0995,"worn":0.1016,"beyond":0.1556}, "MEDIUM": {"fresh":0.0624,"worn":0.0634,"beyond":0.0964}, "HARD": {"fresh":0.0677,"worn":0.0677,"beyond":0.0677}},
        "zandvoort":    {"SOFT": {"fresh":0.001,"worn":0.0258,"beyond":0.1198}, "MEDIUM": {"fresh":0.0018,"worn":0.0276,"beyond":0.0802}, "HARD": {"fresh":0.0296,"worn":0.0422,"beyond":0.082}},
    }

    # Map CIRCUIT_DNA keys to per-circuit calibration keys
    CIRCUIT_CAL_MAP = {
        "lusail": "lusail", "qatar": "lusail",
        "sakhir": "sakhir",
        "jeddah": "jeddah",
        "melbourne": "melbourne",
        "suzuka": "suzuka",
        "shanghai": "shanghai",
        "miami gardens": "miami", "miami": "miami",
        "imola": "imola",
        "monaco": "monaco",
        "barcelona": "barcelona",
        "montréal": "montreal", "montreal": "montreal",
        "spielberg": "spielberg",
        "silverstone": "silverstone",
        "spa-francorchamps": "spa", "spa": "spa",
        "budapest": "budapest",
        "zandvoort": "zandvoort",
        "monza": "monza",
        "baku": "baku",
        "marina bay": "singapore", "singapore": "singapore",
        "austin": "austin",
        "mexico city": "mexico",
        "são paulo": "interlagos", "interlagos": "interlagos",
        "las vegas": "las_vegas",
        "yas island": "abu_dhabi", "abu dhabi": "abu_dhabi",
    }

    def _get_deg_rates(compound, cdna):
        """Get degradation rates: per-circuit if available, else global with severity scaling."""
        circuit_key = cdna.get("_circuit_key")
        cal_key = CIRCUIT_CAL_MAP.get(circuit_key) if circuit_key else None
        
        if cal_key and cal_key in PER_CIRCUIT_DEG:
            rates = PER_CIRCUIT_DEG[cal_key].get(compound)
            if rates:
                return rates, "per_circuit"
        
        # Fallback: global rates scaled by circuit severity
        severity = cdna["softDeg"] / 3.0
        global_rates = GLOBAL_DEG.get(compound, GLOBAL_DEG["MEDIUM"])
        return {
            "fresh": round(global_rates["fresh"] * severity, 4),
            "worn": round(global_rates["worn"] * severity, 4),
            "beyond": round(global_rates["beyond"] * severity, 4),
        }, "global_scaled"

    def stint_cost(compound, laps, cdna):
        """Three-zone tyre degradation model calibrated from 2,865 real F1 stints.
        
        Uses per-circuit rates when available (23 circuits calibrated).
        Falls back to global rates with severity scaling for unknown circuits.
        
        Zone boundaries:
          Fresh: laps 1 to 60% of max stint (tyre in optimal window)
          Worn:  60% to 100% of max stint (degradation increasing)
          Beyond: past max stint (cliff — compound-specific penalty)
        """
        deltas = {"SOFT": 0, "MEDIUM": cdna["medDelta"], "HARD": cdna["hardDelta"]}
        max_stints = {"SOFT": cdna["softStint"], "MEDIUM": cdna["medStint"], "HARD": cdna["hardStint"]}
        base = deltas.get(compound, 0.6)
        mx = max_stints.get(compound, 20)

        rates, source = _get_deg_rates(compound, cdna)
        fresh_rate = rates["fresh"]
        worn_rate = rates["worn"]
        beyond_rate = rates["beyond"]

        fresh_end = int(mx * 0.6)

        cost = 0
        for lap in range(1, laps + 1):
            if lap <= fresh_end:
                cost += base + fresh_rate * lap
            elif lap <= mx:
                cost += base + worn_rate * lap
            else:
                cost += base + beyond_rate * lap
        return round(cost, 2)

    def strategy_cost(sequence, cdna, pit_loss):
        """Total race cost for a strategy: sum of stint costs + pit losses."""
        total = sum(stint_cost(comp, laps, cdna) for comp, laps in sequence)
        stops = len(sequence) - 1
        total += stops * pit_loss
        return round(total, 2)

    # Generate candidate strategies for this race
    rl = race_laps
    pl = cdna["pitLoss"]
    candidates = []

    # 1-stop candidates (if viable)
    for m_laps in range(max(15, rl//2 - 5), min(rl - 8, rl//2 + 8)):
        h_laps = rl - m_laps
        cost = strategy_cost([("MEDIUM", m_laps), ("HARD", h_laps)], cdna, pl)
        candidates.append({"name": f"M({m_laps})-H({h_laps})", "stops": 1, "cost": cost,
                          "sequence": f"Medium({m_laps}) + Hard({h_laps})", "pit_laps": f"L{m_laps}"})

    # 2-stop candidates: M-M-S variants
    for s1 in range(max(10, rl//4 - 3), min(rl//2, rl//4 + 8)):
        for s2 in range(s1 + 10, min(rl - 5, s1 + cdna["medStint"] + 8)):
            s3 = rl - s2
            if s3 < 3 or s3 > cdna["softStint"] + 5: continue
            cost = strategy_cost([("MEDIUM", s1), ("MEDIUM", s2 - s1), ("SOFT", s3)], cdna, pl)
            candidates.append({"name": f"M({s1})-M({s2-s1})-S({s3})", "stops": 2, "cost": cost,
                              "sequence": f"Medium({s1}) + Medium({s2-s1}) + Soft({s3})", "pit_laps": f"L{s1}, L{s2}"})

    # 2-stop: M-M-H variants
    for s1 in range(max(10, rl//4 - 3), min(rl//2, rl//4 + 8)):
        for s2 in range(s1 + 10, min(rl - 8, s1 + cdna["medStint"] + 8)):
            s3 = rl - s2
            if s3 < 5: continue
            cost = strategy_cost([("MEDIUM", s1), ("MEDIUM", s2 - s1), ("HARD", s3)], cdna, pl)
            candidates.append({"name": f"M({s1})-M({s2-s1})-H({s3})", "stops": 2, "cost": cost,
                              "sequence": f"Medium({s1}) + Medium({s2-s1}) + Hard({s3})", "pit_laps": f"L{s1}, L{s2}"})

    # 2-stop: S-M-H / S-H-M variants
    for s1 in range(max(6, cdna["softStint"] - 5), min(cdna["softStint"] + 3, rl//3)):
        s2_laps = min(cdna["medStint"] + 5, rl - s1 - 8)
        s3_laps = rl - s1 - s2_laps
        if s2_laps < 8 or s3_laps < 5: continue
        cost = strategy_cost([("SOFT", s1), ("MEDIUM", s2_laps), ("HARD", s3_laps)], cdna, pl)
        candidates.append({"name": f"S({s1})-M({s2_laps})-H({s3_laps})", "stops": 2, "cost": cost,
                          "sequence": f"Soft({s1}) + Medium({s2_laps}) + Hard({s3_laps})", "pit_laps": f"L{s1}, L{s1+s2_laps}"})

    # Sort by cost and pick top 5
    candidates.sort(key=lambda c: c["cost"])
    top5 = candidates[:5] if candidates else []

    # Find best per compound sequence type
    best_per_type = {}
    for c in candidates:
        parts = c["name"].split("-")
        stype = "-".join(p[0] for p in parts)
        if stype not in best_per_type:
            best_per_type[stype] = c

    # ── Improvement A: Track Position Model ──
    # Quantify the cost of losing/regaining track position per pit stop
    # At low-OTX circuits, each pit stop costs more because positions are harder to recover
    otx = cdna["otIndex"]
    clean_air_value = round(1.2 - (otx * 0.07), 2)  # s/lap: ranges from 0.5 (OTX=10) to 1.1 (OTX=1)
    # Laps in traffic after each pit stop (estimate: ~5 laps at high OTX, ~10 laps at low OTX)
    traffic_laps_per_stop = max(2, int(12 - otx))
    traffic_cost_per_stop = round(clean_air_value * traffic_laps_per_stop, 1)
    
    # Add track position adjusted cost to each candidate
    for c in candidates:
        c["track_adj_cost"] = round(c["cost"] + c["stops"] * traffic_cost_per_stop, 1)
    
    # Re-sort by track-adjusted cost
    candidates_adj = sorted(candidates, key=lambda c: c["track_adj_cost"])
    top5_adj = candidates_adj[:5]

    # ── Improvement C: Strategy Risk Profile ──
    # Risk score per strategy: higher = more risky
    def compute_risk(cand, cdna):
        risk = 0
        parts = cand["name"].split("-")
        for part in parts:
            compound = part[0]  # S, M, or H
            laps = int(part.split("(")[1].rstrip(")"))
            max_stint = {"S": cdna["softStint"], "M": cdna["medStint"], "H": cdna["hardStint"]}.get(compound, 20)
            overrun = max(0, laps - max_stint)
            if compound == "S":
                risk += overrun * 3  # Softs are highest risk beyond limit
            elif compound == "M":
                risk += overrun * 1.5
            else:
                risk += overrun * 0.5
            # Soft stints > 80% of limit are inherently risky at high-deg circuits
            if compound == "S" and laps > max_stint * 0.8 and cdna["softDeg"] >= 3.5:
                risk += 2
        # More stops = more execution risk (slow stop, unsafe release, traffic)
        risk += cand["stops"] * 1.5
        return round(risk, 1)
    
    for c in candidates:
        c["risk"] = compute_risk(c, cdna)
    
    risk_labels = {(0, 3): "LOW", (3, 7): "MEDIUM", (7, 15): "HIGH", (15, 100): "VERY HIGH"}
    def risk_label(r):
        for (lo, hi), label in risk_labels.items():
            if lo <= r < hi:
                return label
        return "EXTREME"

    # ── Build strategy analysis text ──
    # Determine calibration source for this circuit
    _cal_key = CIRCUIT_CAL_MAP.get(cdna.get("_circuit_key")) if cdna.get("_circuit_key") else None
    _cal_source = "per-circuit" if _cal_key and _cal_key in PER_CIRCUIT_DEG else "global (severity-scaled)"
    _s_rates, _ = _get_deg_rates("SOFT", cdna)
    _m_rates, _ = _get_deg_rates("MEDIUM", cdna)
    _h_rates, _ = _get_deg_rates("HARD", cdna)

    strategy_analysis = "PRE-COMPUTED STRATEGY COSTS (Per-Circuit Calibrated Three-Zone Model):\n"
    strategy_analysis += f"Calibrated from 2,865 real F1 stints across 23 circuits (2023-2025). Source: {_cal_source}.\n"
    strategy_analysis += "Zones: Fresh (0-60% stint) → Worn (60-100%) → Beyond (>100%, cliff).\n"
    strategy_analysis += f"Rates for this circuit (s/lap): Soft F={_s_rates['fresh']:.4f} W={_s_rates['worn']:.4f} B={_s_rates['beyond']:.4f} | Med F={_m_rates['fresh']:.4f} W={_m_rates['worn']:.4f} B={_m_rates['beyond']:.4f} | Hard F={_h_rates['fresh']:.4f} W={_h_rates['worn']:.4f} B={_h_rates['beyond']:.4f}\n"
    strategy_analysis += f"Pit loss: {pl}s per stop\n\n"
    
    strategy_analysis += "TOP 5 BY PURE DEGRADATION COST (ignoring track position):\n"
    for i, c in enumerate(top5):
        strategy_analysis += f"  {i+1}. {c['sequence']} | Pit laps: {c['pit_laps']} | {c['stops']}-stop | Deg cost: {c['cost']}s | Risk: {risk_label(c['risk'])}\n"
    
    strategy_analysis += f"\nTRACK POSITION MODEL:\n"
    strategy_analysis += f"  Overtaking difficulty: {otx}/10 → clean air advantage: ~{clean_air_value}s/lap\n"
    strategy_analysis += f"  Estimated laps in traffic per pit stop: ~{traffic_laps_per_stop} laps\n"
    strategy_analysis += f"  Track position cost per pit stop: ~{traffic_cost_per_stop}s\n"
    strategy_analysis += f"  This means each additional pit stop costs ~{traffic_cost_per_stop}s in lost track position ON TOP of the pit loss time.\n\n"
    
    strategy_analysis += "TOP 5 BY TRACK-ADJUSTED COST (degradation + track position):\n"
    for i, c in enumerate(top5_adj):
        gap = round(c["track_adj_cost"] - top5_adj[0]["track_adj_cost"], 1)
        strategy_analysis += f"  {i+1}. {c['sequence']} | {c['stops']}-stop | Deg: {c['cost']}s + Track: {c['stops'] * traffic_cost_per_stop}s = Total: {c['track_adj_cost']}s | Risk: {risk_label(c['risk'])}{' (+' + str(gap) + 's)' if gap > 0 else ''}\n"

    # ── Improvement D: Divergence Detection ──
    diverges = False
    divergence_note = ""
    if top5 and top5_adj:
        if top5[0]["name"] != top5_adj[0]["name"]:
            diverges = True
            pure_winner = top5[0]
            adj_winner = top5_adj[0]
            gap_in_pure = round(adj_winner["cost"] - pure_winner["cost"], 1)
            gap_in_adj = round(pure_winner["track_adj_cost"] - adj_winner["track_adj_cost"], 1)
            divergence_note = f"\nDIVERGENCE ALERT: Pure degradation model and track-adjusted model disagree.\n"
            divergence_note += f"  Pure optimal: {pure_winner['sequence']} ({pure_winner['stops']}-stop, {pure_winner['cost']}s)\n"
            divergence_note += f"  Track-adjusted optimal: {adj_winner['sequence']} ({adj_winner['stops']}-stop, {adj_winner['track_adj_cost']}s)\n"
            divergence_note += f"  The {adj_winner['stops']}-stop is {gap_in_pure}s MORE expensive in pure degradation but {gap_in_adj}s CHEAPER after track position adjustment.\n"
            divergence_note += f"  This suggests track position preservation outweighs the degradation penalty at this circuit.\n"
            divergence_note += f"  If you recommend the track-adjusted winner over the pure winner, you MUST state this divergence and quantify it.\n"
    
    strategy_analysis += divergence_note

    # ── Pre-computed Arithmetic Breakdown ──
    # This removes the need for Claude to compute the arithmetic — it just presents it
    sc_ev_per_stop = round(cdna['scProb'] * sc_saving, 1)
    
    if top5 and top5_adj:
        rec = top5_adj[0]  # Track-adjusted recommendation
        pure_best = top5[0]  # Pure model best
        
        arithmetic = "\nPRE-COMPUTED ARITHMETIC BREAKDOWN (present this exactly, do not recompute):\n"
        arithmetic += f"  Pure model optimal: {pure_best['sequence']} at {pure_best['cost']}s ({pure_best['stops']}-stop)\n"
        arithmetic += f"  Track-adjusted optimal: {rec['sequence']} at {rec['track_adj_cost']}s ({rec['stops']}-stop)\n\n"
        
        if rec['name'] != pure_best['name']:
            deg_gap = round(rec['cost'] - pure_best['cost'], 1)
            stops_diff = pure_best['stops'] - rec['stops']
            track_saving = round(abs(stops_diff) * traffic_cost_per_stop, 1) if stops_diff != 0 else 0
            sc_diff = (pure_best['stops'] - rec['stops']) * sc_ev_per_stop
            net = round(deg_gap - track_saving + abs(sc_diff) * (-1 if sc_diff < 0 else 1), 1)
            
            arithmetic += f"  Deviation from pure optimal: +{deg_gap}s in degradation cost ({rec['cost']}s vs {pure_best['cost']}s)\n"
            arithmetic += f"  Offsetting factors:\n"
            if stops_diff != 0:
                arithmetic += f"    - Track position saving: {abs(stops_diff)} fewer stop(s) x {traffic_cost_per_stop}s = -{track_saving}s\n"
            if sc_diff != 0:
                sc_windows_diff = pure_best['stops'] - rec['stops']
                arithmetic += f"    - SC expected value: {abs(sc_windows_diff)} fewer SC window(s) x {sc_ev_per_stop}s = +{abs(round(sc_diff, 1))}s (disadvantage)\n"
            arithmetic += f"  ─────────────────────────────────\n"
            arithmetic += f"  Net deviation: {'+' if net > 0 else ''}{net}s\n"
            arithmetic += f"\n  Present this breakdown EXACTLY as shown above. Do not omit any line.\n"
        else:
            arithmetic += f"  No deviation: pure model and track-adjusted model agree on {rec['sequence']}.\n"
            arithmetic += f"  No arithmetic breakdown needed.\n"
        
        strategy_analysis += arithmetic

    strategy_analysis += f"\nBest per compound sequence type (pure cost):\n"
    for stype, c in sorted(best_per_type.items(), key=lambda x: x[1]["cost"])[:6]:
        gap = round(c["cost"] - top5[0]["cost"], 1) if top5 else 0
        strategy_analysis += f"  {stype:<8} {c['name']:<30} Deg: {c['cost']}s  (+{gap}s) | Adj: {c['track_adj_cost']}s | Risk: {risk_label(c['risk'])}\n"
    strategy_analysis += f"\nTotal candidates evaluated: {len(candidates)}\n"

    # Driver-specific adjustment
    ddna_mgmt = ddna["tyreMgmt"]
    mgmt_note = ""
    if ddna_mgmt >= 8.5:
        mgmt_note = f"{driver_code}'s exceptional tyre management ({ddna_mgmt}/10) could extend stint limits by 2-3 laps, potentially making strategies with longer stints more competitive than the model suggests."
    elif ddna_mgmt <= 5.5:
        mgmt_note = f"{driver_code}'s below-average tyre management ({ddna_mgmt}/10) may shorten effective stint limits by 2-3 laps, favouring strategies with shorter stints."

    # Detect tyre limit violations
    tyre_limit = cdna.get("hardStint", 25) if cdna.get("softDeg", 0) >= 4.0 else None
    violations = []
    if tyre_limit:
        for i, s in enumerate(stints):
            if s["length"] > tyre_limit:
                violations.append(f"Stint {i+1} ({s['compound']}, {s['length']} laps) EXCEEDS the {tyre_limit}-lap tyre limit by {s['length'] - tyre_limit} laps")

    violation_text = ""
    if violations:
        violation_text = f"\nDATA INTEGRITY WARNING: The following stints violate the tyre limit rule:\n" + "\n".join(f"  - {v}" for v in violations) + "\nThis may indicate the data is from a season before the rule was imposed, or a regulatory exception. Report this factually in your analysis."

    prompt = f"""You are an expert F1 race strategy analyst writing a post-race debrief.
Every numerical claim MUST come from the data below. Do not invent numbers.
IMPORTANT: Do NOT use markdown formatting (no **, no ##, no ---). Write in plain text only. Use section headers exactly as specified in square brackets.

CRITICAL FACTS (DO NOT CONTRADICT THESE):
Driver: {driver_name} ({driver_code}), {team}
Grid: P{grid_pos}, Finish: P{finish_pos}
ACTUAL PIT STOPS: {actual_stops} (this is a FACT from telemetry — the driver made EXACTLY {actual_stops} pit stop{'s' if actual_stops != 1 else ''})
Number of stints: {len(stints)}
Race: {race_laps} laps
{f'TYRE LIMIT RULE: Maximum {tyre_limit} laps per set of tyres (Pirelli regulation). This makes a minimum of 2 pit stops MANDATORY.' if tyre_limit else ''}
{violation_text}

CIRCUIT DNA:
Pit loss: {cdna['pitLoss']}s | Overtaking: {cdna['otIndex']}/10 | SC probability: {cdna['scProb']*100:.0f}%
Soft degradation severity: {cdna['softDeg']}/5 | Soft stint max: ~{cdna['softStint']}L | Medium stint max: ~{cdna['medStint']}L | Hard stint max: ~{cdna['hardStint']}L
Pace deltas (vs soft baseline): Medium +{cdna['medDelta']}s/lap | Hard +{cdna['hardDelta']}s/lap
Strategist note: {cdna['notes']}

STRATEGY CALCULATION METHOD (use this to derive your recommendation):
Soft compound = 0 delta (fastest). Medium = +{cdna['medDelta']}s/lap slower. Hard = +{cdna['hardDelta']}s/lap slower.
Each compound has three degradation zones (empirically calibrated from 924 real F1 stints):
  - Fresh (laps 1 to 60% of max stint): low degradation, tyre in optimal window
  - Worn (60% to 100% of max stint): degradation rate approximately doubles vs fresh
  - Beyond (past max stint): cliff zone — degradation rate triples vs fresh for softs, doubles for mediums/hards
Running beyond the stint limit is EXPENSIVE — this is validated by real data showing late-stint degradation is 1.9-2.9x higher than early-stint.
The optimal strategy MINIMISES total cost = sum of all stint degradation costs + (stops x {cdna['pitLoss']}s pit loss).
Circuit degradation severity: {cdna['softDeg']}/5 (scales all rates — higher = more degradation at this circuit).

{strategy_analysis}

REAL-WORLD ADJUSTMENTS (MUST be quantified numerically, not just described):
The data above provides TWO rankings: pure degradation cost and track-adjusted cost.
Track position model for this circuit:
  - Overtaking difficulty: {cdna['otIndex']}/10 → clean air advantage: ~{clean_air_value}s/lap
  - Each pit stop costs ~{traffic_cost_per_stop}s in track position (clean_air_value x traffic_laps_per_stop)
  - A 1-stop strategy saves {traffic_cost_per_stop}s in track position vs a 2-stop
SC probability adjustment:
  - SC probability: {cdna['scProb']*100:.0f}%
  - SC pit stop saves ~{sc_saving}s vs green flag stop
  - Expected SC value per stop: {cdna['scProb']*100:.0f}% x {sc_saving}s = ~{round(cdna['scProb'] * sc_saving, 1)}s
  - A 1-stop has one SC window; a 2-stop has two (but more exposure to bad timing)
{mgmt_note}

DRIVER DNA:
Tyre management: {ddna['tyreMgmt']}/10 | Race pace: {ddna['racePace']}/10 | Consistency: {ddna['consistency']}/10 | Wet: {ddna['wetPerf']}/10

WEATHER:
Track temp: {temp['min']}-{temp['max']}C (avg {temp['mean']}C)

ACTUAL STINTS:
{stint_text}

{sc_text}

SC PIT COST (CRITICAL): SC stop is NOT free. Net cost under SC: ~{sc_net_cost}s (vs {cdna['pitLoss']}s green flag). Saving: ~{sc_saving}s. The 0.36 ratio comes from SC speed ~80km/h vs racing ~220km/h.

{ml_text}

Write the following sections with these EXACT headers (include the square brackets). No markdown. Plain text only.

[SUGGESTED OPTIMAL STRATEGY]
You have TWO rankings above: pure degradation cost and track-adjusted cost. Follow this process:

1. PURE MODEL RESULT: State the pure degradation model winner, its cost, and explain WHY it scores lowest (which zones, which compounds avoid the cliff). Compare with #2 and #3, showing cost gaps.

2. TRACK POSITION ADJUSTMENT: State the track-adjusted winner. If it differs from the pure winner, this is a DIVERGENCE — state it explicitly: "The pure model favours [X] at [cost]s, but after track position adjustment (+[Y]s per stop at OTX {cdna['otIndex']}/10), [Z] becomes optimal at [adj_cost]s." Quantify the gap both ways.

3. SC PROBABILITY ADJUSTMENT: Calculate the expected SC value: {cdna['scProb']*100:.0f}% probability x {sc_saving}s saving = ~{round(cdna['scProb'] * sc_saving, 1)}s expected value per stop. Does this favour more or fewer stops? Show the arithmetic.

4. RISK ASSESSMENT: Each strategy has a risk profile (LOW/MEDIUM/HIGH). A lower-risk strategy may be preferred even if 2-5s more expensive. State the risk level and what drives it (soft stint near limit, compound overrun, execution risk from multiple stops).

5. DRIVER-SPECIFIC ADAPTATION: {driver_code} starts P{grid_pos}. From the front, track position preservation favours fewer stops. From the back, aggressive strategies with more stops offer overtaking opportunities. Tyre management {ddna['tyreMgmt']}/10 affects whether stint limits can safely be extended.

6. FINAL RECOMMENDATION: State your recommended strategy with pit lap numbers and compound sequence. If this differs from the pure model #1, present the PRE-COMPUTED ARITHMETIC BREAKDOWN from above EXACTLY as provided — do not recompute or abbreviate it. Copy every line including the deviation, offsetting factors, and net deviation. This breakdown has been verified by the physics engine and must appear in full.

If the pure model and track-adjusted model agree, simply state the recommendation with its cost and why it is optimal.

The recommendation must follow from the pre-computed arithmetic, not from assertion.

[ALTERNATIVE STRATEGIES]
2-3 viable alternatives with reasoning. Each should differ meaningfully (different stop count or compound order). Label them Alt 1, Alt 2, Alt 3. For each: strategy string, then reasoning.

[ACTUAL STRATEGY USED]
{driver_code} made EXACTLY {actual_stops} pit stop{'s' if actual_stops != 1 else ''} and completed {len(stints)} stint{'s' if len(stints) != 1 else ''}. This is telemetry fact — do NOT report a different stop count.
Describe each stint using the data above: compound, lap range, length, and median pace.
{'NOTE: The stint data appears to violate the tyre limit rule. Report this discrepancy factually — the data may be from a different season or there may have been a regulatory exception.' if violations else ''}

[STRATEGY DELTA]
Compare suggested vs actual. For each difference, state on separate lines:
CHANGE: what changed
REASON: why (infer from SC laps, race events, driver decisions)
IMPACT: result

[SCENARIO ADAPTATIONS]
How would the suggested strategy change under:
- Early SC (L1-{race_laps//4}): response and why
- Mid SC (L{race_laps//4}-{race_laps*55//100}): response and why
- Late SC (L{race_laps*55//100}+): response and why
- Rain: response and why
Reference the SC pit cost saving of {sc_saving}s in each SC scenario.

Keep the tone professional, concise, data-grounded. Write like a real F1 strategist briefing document. No bullet points with asterisks - use dashes if needed."""

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post("https://api.anthropic.com/v1/messages",
                headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": "claude-sonnet-4-20250514", "max_tokens": 3000, "temperature": 0,
                      "messages": [{"role": "user", "content": prompt}]})
        if resp.status_code != 200:
            logger.error(f"Claude API: {resp.status_code}")
            return _fallback_briefing(session, driver_code, cdna, ddna, ml_pred, stints, sc_laps)
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    except Exception as e:
        logger.error(f"Claude API failed: {e}")
        return _fallback_briefing(session, driver_code, cdna, ddna, ml_pred, stints, sc_laps)


def _fallback_briefing(session, driver_code, cdna, ddna, ml_pred, stints, sc_laps):
    """Generate briefing without Claude API — structured f-string fallback."""
    results = session.results
    dr = results[results["Abbreviation"] == driver_code]
    gp = int(dr.iloc[0].get("GridPosition", 10)) if not dr.empty and pd.notna(dr.iloc[0].get("GridPosition")) else 10
    fp = int(dr.iloc[0].get("Position", 10)) if not dr.empty and pd.notna(dr.iloc[0].get("Position")) else None
    race_laps = int(session.laps["LapNumber"].max()) if not session.laps.empty else 55
    actual_stops = max(0, len(stints) - 1)
    actual_seq = " → ".join(f"{s['compound']} (L{s['start_lap']}-{s['end_lap']}, {s['length']}L)" for s in stints)
    sc_net = round(cdna["pitLoss"] * 0.36, 1)

    # Determine suggested strategy from circuit DNA
    if cdna["medStint"] + cdna["hardStint"] >= race_laps:
        sug_stops = 1
        adj = int((ddna["tyreMgmt"] - 7) * 1.5)
        pit1 = max(15, min(cdna["medStint"] + adj, race_laps - 12))
        sug_seq = f"Medium (L1-{pit1}) → Hard (L{pit1+1}-{race_laps})"
        sug_reason = f"Medium stint ~{cdna['medStint']}L and hard stint ~{cdna['hardStint']}L cover {race_laps} laps. Pit loss {cdna['pitLoss']}s favours fewer stops."
    else:
        sug_stops = 2
        adj = int((ddna["tyreMgmt"] - 7) * 1)
        s1 = max(10, cdna["medStint"] + adj)
        s2 = min(s1 + cdna["medStint"] + adj, race_laps - max(8, cdna["hardStint"] // 2))
        sug_seq = f"Medium (L1-{s1}) → Medium (L{s1+1}-{s2}) → Hard (L{s2+1}-{race_laps})"
        sug_reason = f"No compound combination covers {race_laps} laps in one stop. Deg severity {cdna['softDeg']}/5 requires 2 stops."

    pos_adj = ""
    if gp <= 3: pos_adj = f"From P{gp}, {driver_code} benefits from clean air — later pit windows protect track position."
    elif gp > 10: pos_adj = f"From P{gp}, earlier offset stops can gain positions via the undercut."
    else: pos_adj = f"From P{gp} in midfield, standard timing with undercut flexibility."

    mgmt_note = f"Tyre management {ddna['tyreMgmt']}/10 {'extends stints by 2-3 laps vs field' if ddna['tyreMgmt'] > 8 else 'allows standard stint lengths' if ddna['tyreMgmt'] > 6 else 'may require shorter stints'}."

    return f"""[SUGGESTED OPTIMAL STRATEGY]
{sug_stops}-stop: {sug_seq}
{sug_reason} {pos_adj} {mgmt_note}

[ALTERNATIVE STRATEGIES]
1. Soft start {sug_stops}-stop: Soft (L1-{cdna['softStint']}) → Medium → Hard. Early pace advantage but short first stint (~{cdna['softStint']}L). Best if {driver_code} needs to attack from P{gp}.
2. {'One-stop backup: Medium → Hard. If degradation is lower than expected.' if sug_stops >= 2 else 'Two-stop aggressive: Soft → Medium → Hard. If degradation worsens or SC provides cheap stop.'}

[ACTUAL STRATEGY USED]
{driver_code} ran {actual_stops}-stop: {actual_seq}. Started P{gp}, finished P{fp}.
{'SC laps ' + str(sc_laps) + ' influenced pit timing.' if sc_laps else 'Clean race conditions.'}

[STRATEGY DELTA]
{'Strategy aligned with suggestion.' if actual_stops == sug_stops else f'CHANGE: {actual_stops}-stop instead of suggested {sug_stops}-stop. REASON: {"SC deployment provided discounted stop opportunity." if sc_laps else "Track conditions or tactical decision."} IMPACT: Finished P{fp} from P{gp}.'}

[SCENARIO ADAPTATIONS]
Early SC (L1-{race_laps//4}): Pit immediately for hards at ~{sc_net}s (saving ~{round(cdna['pitLoss']-sc_net,1)}s). {'Stay out from P' + str(gp) + ' if top 3.' if gp <= 3 else 'Pit from P' + str(gp) + '.'}
Mid SC (L{race_laps//4}-{race_laps*55//100}): Highest impact. Pit if not yet stopped. Overlaps primary window.
Late SC (L{race_laps*55//100}+): Pit for fresh softs, sprint to finish.
Rain: Switch to intermediates. {driver_code}'s wet rating {ddna['wetPerf']}/10 {'is strong' if ddna['wetPerf'] > 8 else 'is adequate'}.
SC cost note: NOT free — ~{sc_net}s net cost (vs {cdna['pitLoss']}s green flag)."""


# ══════════════════════════════════════════════════════════════════════════════
# INSTANTIATE
# ══════════════════════════════════════════════════════════════════════════════

classifier = StrategyClassifier()
if not classifier._load_cached():
    logger.info("No cached v7 model. Will train on first request.")

# ══════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return {"service": "F1 Strategy API", "version": "5.0.0", "model_trained": classifier.is_trained}

@app.get("/api/seasons")
async def get_seasons():
    return {"seasons": SEASONS}

@app.get("/api/races/{year}")
async def get_races(year: int):
    if year not in SEASONS: raise HTTPException(400, f"Season {year} not available.")
    try:
        schedule = get_event_schedule(year)
        return {"year": year, "races": [{"round": int(r["RoundNumber"]), "name": str(r.get("EventName", "")),
            "country": str(r.get("Country", "")), "date": str(r.get("EventDate", ""))}
            for _, r in schedule.iterrows() if int(r["RoundNumber"]) >= 1]}
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

@app.get("/api/drivers/{year}/{round_num}")
async def get_drivers(year: int, round_num: int):
    try:
        session = load_session(year, round_num)
        drivers = [{"code": str(r.get("Abbreviation", "")), "name": str(r.get("FullName", "")),
            "team": str(r.get("TeamName", "")),
            "grid_position": int(r["GridPosition"]) if pd.notna(r.get("GridPosition")) else None,
            "number": str(r.get("DriverNumber", ""))}
            for _, r in session.results.iterrows() if r.get("Abbreviation")]
        drivers.sort(key=lambda d: d.get("grid_position") or 99)
        return {"year": year, "round": round_num, "drivers": drivers}
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

@app.get("/api/strategy/predict/{year}/{round_num}/{driver_code}")
async def predict_strategy(year: int, round_num: int, driver_code: str):
    try:
        session = load_session(year, round_num)
        if not classifier.is_trained:
            classifier.train()
        cdna = get_circuit_dna(session)
        ddna = get_driver_dna(driver_code)
        temp = get_track_temperature(session)
        race_laps = int(session.laps["LapNumber"].max()) if not session.laps.empty else 55
        gp = int(session.results[session.results["Abbreviation"]==driver_code].iloc[0].get("GridPosition", 10)) if not session.results[session.results["Abbreviation"]==driver_code].empty else 10
        pit_loss_ratio = round(cdna["pitLoss"] / max(race_laps, 1), 4)
        features = {"pit_loss": cdna["pitLoss"], "overtaking_index": cdna["otIndex"],
                     "sc_probability": cdna["scProb"], "grid_position": gp,
                     "tyre_management": ddna["tyreMgmt"], "track_temp_mean": temp["mean"],
                     "total_laps": race_laps, "soft_deg": cdna["softDeg"], "rainfall": 0,
                     "pit_loss_ratio": pit_loss_ratio,
                     "sc_count": len(extract_sc_laps(session)),
                     "qualifying_delta": StrategyClassifier._get_qualifying_delta(session, driver_code),
                     "avg_stint_length": StrategyClassifier._get_avg_stint_length(session),
                     "median_race_pace": StrategyClassifier._get_median_race_pace(session),
                     "deg_per_stop_cost": round(cdna["softDeg"] / max(pit_loss_ratio, 0.01), 2),
                     "position_x_otx": round(gp * cdna["otIndex"], 1),
                     "deg_x_temp": round(cdna["softDeg"] * temp["mean"] / 100, 3),
                     "circuit_type": StrategyClassifier._get_circuit_type(session)}
        result = classifier.predict(features)
        result.update({"year": year, "round": round_num, "driver": driver_code,
                       "circuit_dna": cdna, "driver_dna": ddna})
        return result
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

@app.get("/api/scenario/plan/{year}/{round_num}/{driver_code}")
async def plan_strategy(year: int, round_num: int, driver_code: str):
    """Generate strategy briefing using Claude API + structured data."""
    try:
        session = load_session(year, round_num)
        cdna = get_circuit_dna(session)
        ddna = get_driver_dna(driver_code)
        stints = extract_stints(session, driver_code)
        sc_laps = extract_sc_laps(session)

        # ML prediction
        ml_pred = None
        if classifier.is_trained:
            try:
                dr = session.results[session.results["Abbreviation"] == driver_code]
                gp = int(dr.iloc[0].get("GridPosition", 10)) if not dr.empty and pd.notna(dr.iloc[0].get("GridPosition")) else 10
                temp = get_track_temperature(session)
                race_laps = int(session.laps["LapNumber"].max()) if not session.laps.empty else 55
                features = {"pit_loss": cdna["pitLoss"], "overtaking_index": cdna["otIndex"],
                             "sc_probability": cdna["scProb"], "grid_position": gp,
                             "tyre_management": ddna["tyreMgmt"], "track_temp_mean": temp["mean"],
                             "total_laps": race_laps, "soft_deg": cdna["softDeg"], "rainfall": 0,
                             "pit_loss_ratio": round(cdna["pitLoss"] / max(race_laps, 1), 4),
                             "sc_count": len(sc_laps),
                             "qualifying_delta": StrategyClassifier._get_qualifying_delta(session, driver_code),
                             "avg_stint_length": StrategyClassifier._get_avg_stint_length(session),
                             "median_race_pace": StrategyClassifier._get_median_race_pace(session),
                             "deg_per_stop_cost": round(cdna["softDeg"] / max(round(cdna["pitLoss"] / max(race_laps, 1), 4), 0.01), 2),
                             "position_x_otx": round(gp * cdna["otIndex"], 1),
                             "deg_x_temp": round(cdna["softDeg"] * temp["mean"] / 100, 3),
                             "circuit_type": StrategyClassifier._get_circuit_type(session)}
                ml_pred = classifier.predict(features)
            except Exception as e:
                logger.warning(f"ML pred failed: {e}")

        # Generate briefing (Claude API or fallback)
        briefing_text = await generate_strategy_briefing(session, driver_code, cdna, ddna, ml_pred, stints, sc_laps)

        # Also return structured data for the frontend
        dr = session.results[session.results["Abbreviation"] == driver_code]
        gp = int(dr.iloc[0].get("GridPosition", 10)) if not dr.empty and pd.notna(dr.iloc[0].get("GridPosition")) else 10
        fp = int(dr.iloc[0].get("Position", 10)) if not dr.empty and pd.notna(dr.iloc[0].get("Position")) else None
        race_laps = int(session.laps["LapNumber"].max()) if not session.laps.empty else 55
        pos_change = (gp - fp) if fp else None
        pos_str = f"▲{pos_change} gained" if pos_change and pos_change > 0 else f"▼{abs(pos_change)} lost" if pos_change and pos_change < 0 else "Position held" if pos_change == 0 else ""

        return {
            "driver": driver_code,
            "driver_name": str(dr.iloc[0].get("FullName", driver_code)) if not dr.empty else driver_code,
            "team": str(dr.iloc[0].get("TeamName", "")) if not dr.empty else "",
            "grid_position": gp, "finish_position": fp, "position_change": pos_str,
            "race_laps": race_laps,
            "circuit_dna": cdna, "driver_dna": ddna,
            "track_temp": get_track_temperature(session),
            "sc_laps": sc_laps,
            "actual_stints": [{"compound": s["compound"], "start_lap": s["start_lap"],
                               "end_lap": s["end_lap"], "length": s["length"],
                               "median_pace": s.get("median_pace")}
                              for s in stints],
            "ml_prediction": ml_pred,
            "briefing": briefing_text,
            "year": year, "round": round_num,
        }
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

# ── Visualisation endpoints ───────────────────────────────────────────────────

@app.get("/api/stints/{year}/{round_num}/{driver_code}")
async def get_stints(year: int, round_num: int, driver_code: str):
    try:
        session = load_session(year, round_num)
        stints = extract_stints(session, driver_code)
        if not stints: raise HTTPException(404, f"No stints for {driver_code}.")
        return {"driver": driver_code, "stints": stints}
    except HTTPException: raise
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

@app.get("/api/laptimes/{year}/{round_num}/{driver_code}")
async def get_laptimes(year: int, round_num: int, driver_code: str):
    try:
        session = load_session(year, round_num)
        dl = session.laps[session.laps["Driver"] == driver_code].copy()
        if dl.empty: raise HTTPException(404, f"No laps for {driver_code}.")
        clean = dl[(dl["PitInTime"].isna()) & (dl["PitOutTime"].isna()) & (dl["LapTime"].notna()) & (~dl["Deleted"])].copy()
        clean["S"] = clean["LapTime"].dt.total_seconds()
        compounds = []
        for c in clean["Compound"].dropna().unique():
            cl = clean[clean["Compound"]==c]["S"]
            if cl.empty: continue
            med = cl.median()
            f = cl[abs(cl-med) < 3.0]
            if f.empty: continue
            compounds.append({"compound": str(c), "lap_count": int(len(f)),
                "median_seconds": round(float(f.median()), 3), "q1_seconds": round(float(f.quantile(0.25)), 3),
                "q3_seconds": round(float(f.quantile(0.75)), 3), "min_seconds": round(float(f.min()), 3),
                "max_seconds": round(float(f.max()), 3)})
        return {"driver": driver_code, "compounds": compounds}
    except HTTPException: raise
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

@app.get("/api/positions/{year}/{round_num}/{driver_code}")
async def get_positions(year: int, round_num: int, driver_code: str):
    try:
        session = load_session(year, round_num)
        dl = session.laps[session.laps["Driver"] == driver_code].sort_values("LapNumber")
        if dl.empty: raise HTTPException(404, f"No laps for {driver_code}.")
        return {"driver": driver_code, "laps": [{"lap": int(l["LapNumber"]), "position": int(l["Position"]),
            "is_pit_lap": bool(pd.notna(l.get("PitInTime")))} for _, l in dl.iterrows() if pd.notna(l.get("Position"))]}
    except HTTPException: raise
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

@app.get("/api/model/status")
async def model_status():
    return {"is_trained": classifier.is_trained, "training_stats": classifier.training_stats,
            "feature_importances": classifier.feature_importances}

@app.post("/api/model/train")
async def train_model():
    try:
        classifier.train()
        return {"status": "trained", "stats": classifier.training_stats}
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

@app.post("/api/chat", response_model=ChatResponse)
async def chat_proxy(request: ChatRequest):
    if not ANTHROPIC_API_KEY: raise HTTPException(500, "ANTHROPIC_API_KEY not set.")
    try:
        system = "You are an expert F1 race strategy analyst. Provide concise, data-grounded insights."
        if request.context: system += f"\n\nContext:\n{json.dumps(request.context, indent=2)}"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post("https://api.anthropic.com/v1/messages",
                headers={"x-api-key": ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": "claude-sonnet-4-20250514", "max_tokens": 1024, "system": system,
                      "messages": [{"role": "user", "content": request.message}]})
        if resp.status_code != 200: raise HTTPException(502, "Anthropic API error.")
        data = resp.json()
        return ChatResponse(reply="".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"))
    except HTTPException: raise
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting F1 Strategy API v5.0 on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
