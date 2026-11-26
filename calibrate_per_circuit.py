"""
Per-Circuit Tyre Degradation Calibration
==========================================
Runs the three-zone calibration separately for each circuit,
producing circuit-specific fresh/worn/beyond rates instead of
scaling a single set of rates by severity factor.

Usage:
    cd ~/Downloads/demo-sim
    python3 calibrate_per_circuit.py > per_circuit_output.txt 2>&1

Output: per_circuit_rates.json (circuit-specific rates for f1_server.py)
        per_circuit_output.txt (human-readable analysis)
"""

import fastf1
import numpy as np
import pandas as pd
import json
from pathlib import Path

fastf1.Cache.enable_cache(str(Path.home() / ".f1_cache"))

FUEL_CORRECTION = 0.04  # s/lap

# Map circuit locations/names to canonical keys matching CIRCUIT_DNA
CIRCUIT_MAP = {
    "lusail": "lusail", "qatar": "lusail",
    "sakhir": "sakhir", "bahrain": "sakhir",
    "jeddah": "jeddah", "saudi": "jeddah",
    "melbourne": "melbourne", "australia": "melbourne",
    "suzuka": "suzuka", "japan": "suzuka",
    "shanghai": "shanghai", "china": "shanghai",
    "miami": "miami",
    "imola": "imola", "emilia": "imola",
    "monaco": "monaco",
    "barcelona": "barcelona", "spain": "barcelona", "montmeló": "barcelona",
    "montréal": "montreal", "montreal": "montreal", "canada": "montreal",
    "spielberg": "spielberg", "austria": "spielberg",
    "silverstone": "silverstone", "great britain": "silverstone",
    "spa": "spa", "spa-francorchamps": "spa", "belgium": "spa",
    "budapest": "budapest", "hungary": "budapest",
    "zandvoort": "zandvoort", "netherlands": "zandvoort",
    "monza": "monza", "italy": "monza", "italian": "monza",
    "baku": "baku", "azerbaijan": "baku",
    "marina bay": "singapore", "singapore": "singapore",
    "austin": "austin", "united states": "austin", "cota": "austin",
    "mexico city": "mexico", "mexico": "mexico",
    "são paulo": "interlagos", "interlagos": "interlagos", "brazil": "interlagos",
    "las vegas": "las_vegas",
    "yas island": "abu_dhabi", "abu dhabi": "abu_dhabi", "yas marina": "abu_dhabi",
}

def identify_circuit(session):
    """Map a session to a canonical circuit key."""
    try:
        location = str(session.event.get("Location", "")).lower().strip()
        event_name = str(session.event.get("EventName", "")).lower().strip()
        country = str(session.event.get("Country", "")).lower().strip()
        
        for key, canonical in CIRCUIT_MAP.items():
            if key in location or key in event_name or key in country:
                return canonical
    except:
        pass
    return None

# All races to process
races = []
for year in [2023, 2024, 2025]:
    try:
        schedule = fastf1.get_event_schedule(year)
        for _, event in schedule.iterrows():
            rnd = int(event["RoundNumber"])
            if rnd < 1:
                continue
            races.append((year, rnd, str(event.get("EventName", f"R{rnd}"))))
    except Exception as e:
        print(f"  Could not load {year} schedule: {e}")

print("=" * 90)
print("PER-CIRCUIT TYRE DEGRADATION CALIBRATION")
print(f"Processing {len(races)} race sessions...")
print("=" * 90)

# Collect all stints with circuit identification
all_stints = []

for year, rnd, name in races:
    try:
        session = fastf1.get_session(year, rnd, "R")
        session.load()
        laps = session.laps
        if laps.empty:
            continue
        
        circuit = identify_circuit(session)
        if not circuit:
            print(f"  ? {name} {year}: could not identify circuit")
            continue
        
        race_laps = int(laps["LapNumber"].max())
        
        for _, driver_row in session.results.iterrows():
            drv = driver_row.get("Abbreviation", "")
            if not drv:
                continue
            status = str(driver_row.get("Status", ""))
            if status and "Finished" not in status and "Lap" not in status:
                continue
            
            dl = laps[laps["Driver"] == drv].sort_values("LapNumber").copy()
            if dl.empty:
                continue
            
            dl["LapSec"] = dl["LapTime"].dt.total_seconds()
            dl["IsPitIn"] = dl["PitInTime"].notna()
            dl["IsPitOut"] = dl["PitOutTime"].notna()
            
            # Build stints
            stint_num = 0
            stint_ids = []
            for _, lap in dl.iterrows():
                if pd.notna(lap.get("PitOutTime")):
                    stint_num += 1
                stint_ids.append(stint_num)
            dl["StintNum"] = stint_ids
            
            for stint_id, stint_df in dl.groupby("StintNum"):
                compound = stint_df["Compound"].iloc[0] if pd.notna(stint_df["Compound"].iloc[0]) else None
                if not compound or compound in ("UNKNOWN", "INTERMEDIATE", "WET"):
                    continue
                
                clean = stint_df[
                    (~stint_df["IsPitIn"]) &
                    (~stint_df["IsPitOut"]) &
                    (stint_df["LapNumber"] > 1) &
                    (stint_df["LapSec"].notna()) &
                    (stint_df["LapSec"] > 0)
                ].copy()
                
                if len(clean) < 5:
                    continue
                
                median_time = clean["LapSec"].median()
                clean = clean[abs(clean["LapSec"] - median_time) < 3.0]
                
                if len(clean) < 5:
                    continue
                
                first_lap = clean["LapNumber"].iloc[0]
                clean = clean.copy()
                clean["LapInStint"] = clean["LapNumber"] - first_lap + 1
                stint_length = int(clean["LapInStint"].max())
                
                clean["FuelCorrected"] = clean["LapSec"] + FUEL_CORRECTION * clean["LapInStint"]
                
                x = clean["LapInStint"].values.astype(float)
                y = clean["FuelCorrected"].values
                
                slope, intercept = np.polyfit(x, y, 1)
                
                split_point = int(len(clean) * 0.6)
                if split_point >= 3 and (len(clean) - split_point) >= 3:
                    early_slope = np.polyfit(clean.iloc[:split_point]["LapInStint"].values.astype(float),
                                           clean.iloc[:split_point]["FuelCorrected"].values, 1)[0]
                    late_slope = np.polyfit(clean.iloc[split_point:]["LapInStint"].values.astype(float),
                                          clean.iloc[split_point:]["FuelCorrected"].values, 1)[0]
                else:
                    early_slope = slope
                    late_slope = slope
                
                all_stints.append({
                    "circuit": circuit,
                    "year": year,
                    "driver": drv,
                    "compound": compound,
                    "stint_length": stint_length,
                    "n_clean_laps": len(clean),
                    "deg_slope": round(slope, 4),
                    "early_slope": round(early_slope, 4),
                    "late_slope": round(late_slope, 4),
                })
        
        print(f"  ✅ {name} {year} → {circuit}")
    except Exception as e:
        print(f"  ❌ {name} {year}: {e}")

df = pd.DataFrame(all_stints)
print(f"\nTotal stints collected: {len(df)}")
print(f"Circuits identified: {df['circuit'].nunique()}")

# ══════════════════════════════════════════════════════════════════
# CALIBRATE PER CIRCUIT
# ══════════════════════════════════════════════════════════════════

# Global fallback rates (from original 924-stint calibration)
GLOBAL_RATES = {
    "SOFT":   {"fresh": 0.0706, "worn": 0.0893, "beyond": 0.1622},
    "MEDIUM": {"fresh": 0.0287, "worn": 0.0520, "beyond": 0.1130},
    "HARD":   {"fresh": 0.0421, "worn": 0.0539, "beyond": 0.0984},
}

MIN_STINTS_FOR_CALIBRATION = 8  # Need at least 8 stints per compound to calibrate

per_circuit_rates = {}

print(f"\n{'=' * 90}")
print("PER-CIRCUIT CALIBRATION RESULTS")
print(f"{'=' * 90}")

for circuit in sorted(df["circuit"].unique()):
    cdf = df[df["circuit"] == circuit]
    print(f"\n{'─' * 70}")
    print(f"  {circuit.upper()} ({len(cdf)} total stints)")
    print(f"{'─' * 70}")
    
    circuit_rates = {}
    
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        comp_df = cdf[(cdf["compound"] == compound) & (cdf["stint_length"] >= 5)]
        
        if len(comp_df) >= MIN_STINTS_FOR_CALIBRATION:
            # Enough data — use circuit-specific rates
            early = comp_df["early_slope"].median()
            late = comp_df["late_slope"].median()
            overall = comp_df["deg_slope"].median()
            
            fresh_rate = round(max(0.001, early), 4)
            worn_rate = round(max(fresh_rate, (early + late) / 2), 4)
            beyond_rate = round(max(worn_rate, late * 1.5), 4)
            
            circuit_rates[compound] = {
                "fresh": fresh_rate,
                "worn": worn_rate,
                "beyond": beyond_rate,
                "source": "calibrated",
                "n_stints": len(comp_df),
            }
            
            ratio = round(late / early, 2) if early > 0.001 else 0
            print(f"    {compound:8s}: n={len(comp_df):2d}  fresh={fresh_rate:.4f}  worn={worn_rate:.4f}  beyond={beyond_rate:.4f}  late/early={ratio}x  [CALIBRATED]")
        else:
            # Not enough data — use global fallback
            circuit_rates[compound] = {
                "fresh": GLOBAL_RATES[compound]["fresh"],
                "worn": GLOBAL_RATES[compound]["worn"],
                "beyond": GLOBAL_RATES[compound]["beyond"],
                "source": "global_fallback",
                "n_stints": len(comp_df),
            }
            print(f"    {compound:8s}: n={len(comp_df):2d}  (insufficient data, using global fallback)  [FALLBACK]")
    
    per_circuit_rates[circuit] = circuit_rates

# ══════════════════════════════════════════════════════════════════
# COMPARISON: Per-circuit vs Global
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("COMPARISON: Per-Circuit vs Global Rates (Medium compound)")
print(f"{'=' * 90}")
print(f"  {'Circuit':<16s} {'Fresh (circuit)':>16s} {'Fresh (global)':>16s} {'Diff':>8s} {'Source':>12s}")
print(f"  {'─'*16} {'─'*16} {'─'*16} {'─'*8} {'─'*12}")

for circuit in sorted(per_circuit_rates.keys()):
    rates = per_circuit_rates[circuit].get("MEDIUM", {})
    if rates.get("source") == "calibrated":
        c_fresh = rates["fresh"]
        g_fresh = GLOBAL_RATES["MEDIUM"]["fresh"]
        diff = round(c_fresh - g_fresh, 4)
        sign = "+" if diff >= 0 else ""
        print(f"  {circuit:<16s} {c_fresh:>16.4f} {g_fresh:>16.4f} {sign}{diff:>7.4f} {rates['source']:>12s}")
    else:
        print(f"  {circuit:<16s} {'—':>16s} {GLOBAL_RATES['MEDIUM']['fresh']:>16.4f} {'—':>8s} {'fallback':>12s}")

# ══════════════════════════════════════════════════════════════════
# SAVE OUTPUT
# ══════════════════════════════════════════════════════════════════

# Clean output for JSON (remove n_stints and source for the rates used by f1_server.py)
output_rates = {}
for circuit, compounds in per_circuit_rates.items():
    output_rates[circuit] = {}
    for compound, rates in compounds.items():
        output_rates[circuit][compound] = {
            "fresh": rates["fresh"],
            "worn": rates["worn"],
            "beyond": rates["beyond"],
            "source": rates["source"],
            "n_stints": rates["n_stints"],
        }

with open("per_circuit_rates.json", "w") as f:
    json.dump(output_rates, f, indent=2)

# Also save summary stats
summary = {
    "total_stints": len(df),
    "circuits_calibrated": sum(1 for c in per_circuit_rates.values() 
                               if any(r.get("source") == "calibrated" for r in c.values())),
    "circuits_fallback_only": sum(1 for c in per_circuit_rates.values() 
                                  if all(r.get("source") == "global_fallback" for r in c.values())),
    "total_circuits": len(per_circuit_rates),
    "compounds_calibrated": sum(1 for c in per_circuit_rates.values() 
                                for r in c.values() if r.get("source") == "calibrated"),
    "compounds_fallback": sum(1 for c in per_circuit_rates.values() 
                              for r in c.values() if r.get("source") == "global_fallback"),
}

print(f"\n{'=' * 90}")
print("SUMMARY")
print(f"{'=' * 90}")
print(f"  Total stints analysed: {summary['total_stints']}")
print(f"  Total circuits: {summary['total_circuits']}")
print(f"  Circuits with at least one calibrated compound: {summary['circuits_calibrated']}")
print(f"  Circuits using only global fallback: {summary['circuits_fallback_only']}")
print(f"  Compound-circuit pairs calibrated: {summary['compounds_calibrated']}")
print(f"  Compound-circuit pairs using fallback: {summary['compounds_fallback']}")
print(f"\nSaved: per_circuit_rates.json")
print(f"Upload per_circuit_rates.json and per_circuit_output.txt to Claude")
