"""
Three-Zone Degradation Model Calibration
=========================================
Analyses real FastF1 lap time data to extract empirical degradation rates
per compound. Run this on your machine where FastF1 is installed.

Usage:
    cd ~/Downloads/demo-sim
    python3 calibrate_deg.py

Output: Empirical degradation rates that can replace the assumed values
in the three-zone model.
"""

import fastf1
import numpy as np
import pandas as pd
from pathlib import Path

fastf1.Cache.enable_cache(str(Path.home() / ".f1_cache"))

FUEL_CORRECTION = 0.04  # s/lap improvement from fuel burn-off (well-established F1 estimate)

results = []

# Diverse sample of circuits across degradation spectrum
# Format: (year, round, name, expected_deg)
races = [
    # High degradation circuits
    (2025, 23, "Qatar 2025", 4.5),
    (2024, 22, "Qatar 2024", 4.5),
    (2024, 11, "Austria", 3.8),
    (2024, 10, "Barcelona", 3.5),
    # Medium degradation
    (2024, 1, "Bahrain", 3.0),
    (2024, 24, "Abu Dhabi", 3.0),
    (2024, 14, "Spa", 2.8),
    (2024, 7, "Imola", 2.5),
    # Low degradation
    (2024, 16, "Monza", 2.0),
    (2025, 22, "Las Vegas", 2.2),
    # Additional if cached
    (2024, 5, "China", 3.0),
    (2024, 9, "Montreal", 3.2),
    (2024, 12, "Silverstone", 3.0),
    (2024, 15, "Zandvoort", 3.5),
    (2024, 18, "Singapore", 3.0),
    (2024, 20, "Mexico", 3.5),
    (2024, 21, "Interlagos", 3.0),
    (2023, 1, "Bahrain 2023", 3.0),
    (2023, 10, "Silverstone 2023", 3.0),
    (2023, 14, "Spa 2023", 2.8),
]

print("=" * 80)
print("CALIBRATING THREE-ZONE DEGRADATION MODEL FROM FASTF1 DATA")
print("=" * 80)

for year, rnd, name, expected_deg in races:
    try:
        session = fastf1.get_session(year, rnd, "R")
        session.load()
        laps = session.laps
        if laps.empty:
            print(f"  ❌ {name}: no lap data")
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

            # Build stints by splitting on pit out-laps
            stint_num = 0
            stint_ids = []
            for _, lap in dl.iterrows():
                if pd.notna(lap.get("PitOutTime")):
                    stint_num += 1
                stint_ids.append(stint_num)
            dl["StintNum"] = stint_ids

            for stint_id, stint_df in dl.groupby("StintNum"):
                compound = stint_df["Compound"].iloc[0] if pd.notna(stint_df["Compound"].iloc[0]) else None
                if not compound or compound == "UNKNOWN":
                    continue

                # Filter: remove pit in/out laps, lap 1, SC laps, outliers
                clean = stint_df[
                    (~stint_df["IsPitIn"]) &
                    (~stint_df["IsPitOut"]) &
                    (stint_df["LapNumber"] > 1) &
                    (stint_df["LapSec"].notna()) &
                    (stint_df["LapSec"] > 0)
                ].copy()

                if len(clean) < 5:
                    continue

                # Remove extreme outliers (SC laps, VSC, red flags)
                median_time = clean["LapSec"].median()
                clean = clean[abs(clean["LapSec"] - median_time) < 3.0]

                if len(clean) < 5:
                    continue

                # Lap-in-stint
                first_lap = clean["LapNumber"].iloc[0]
                clean = clean.copy()
                clean["LapInStint"] = clean["LapNumber"] - first_lap + 1
                stint_length = int(clean["LapInStint"].max())

                # Fuel-corrected lap times
                clean["FuelCorrected"] = clean["LapSec"] + FUEL_CORRECTION * clean["LapInStint"]

                x = clean["LapInStint"].values.astype(float)
                y = clean["FuelCorrected"].values

                # Linear regression for overall degradation slope
                slope, intercept = np.polyfit(x, y, 1)

                # Split into early (first 60%) and late (last 40%) for zone analysis
                split_point = int(len(clean) * 0.6)
                if split_point >= 3 and (len(clean) - split_point) >= 3:
                    early = clean.iloc[:split_point]
                    late = clean.iloc[split_point:]
                    early_slope = np.polyfit(early["LapInStint"].values.astype(float),
                                           early["FuelCorrected"].values, 1)[0]
                    late_slope = np.polyfit(late["LapInStint"].values.astype(float),
                                          late["FuelCorrected"].values, 1)[0]
                else:
                    early_slope = slope
                    late_slope = slope

                results.append({
                    "race": name,
                    "year": year,
                    "driver": drv,
                    "compound": compound,
                    "stint_length": stint_length,
                    "n_clean_laps": len(clean),
                    "deg_slope": round(slope, 4),
                    "early_slope": round(early_slope, 4),
                    "late_slope": round(late_slope, 4),
                    "cliff_ratio": round(late_slope / early_slope, 2) if early_slope > 0.001 else None,
                    "median_pace": round(clean["LapSec"].median(), 3),
                    "expected_deg": expected_deg,
                })

        print(f"  ✅ {name}: processed")
    except Exception as e:
        print(f"  ❌ {name}: {e}")

df = pd.DataFrame(results)

print(f"\n{'=' * 80}")
print(f"TOTAL STINTS ANALYSED: {len(df)}")
print(f"{'=' * 80}")

# ══════════════════════════════════════════════════════════════════
# 1. OVERALL DEGRADATION BY COMPOUND
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("1. DEGRADATION BY COMPOUND (fuel-corrected, s/lap)")
print(f"{'=' * 80}")
for compound in ["SOFT", "MEDIUM", "HARD"]:
    cdf = df[df["compound"] == compound]
    if cdf.empty:
        continue
    print(f"\n  {compound}:")
    print(f"    Stints analysed: {len(cdf)}")
    print(f"    Deg slope:  mean={cdf['deg_slope'].mean():.4f}  median={cdf['deg_slope'].median():.4f}  std={cdf['deg_slope'].std():.4f}")
    print(f"    Early slope: mean={cdf['early_slope'].mean():.4f}  median={cdf['early_slope'].median():.4f}")
    print(f"    Late slope:  mean={cdf['late_slope'].mean():.4f}  median={cdf['late_slope'].median():.4f}")
    valid_cliff = cdf["cliff_ratio"].dropna()
    if len(valid_cliff) > 0:
        print(f"    Cliff ratio (late/early): mean={valid_cliff.mean():.2f}  median={valid_cliff.median():.2f}")
    print(f"    Avg stint length: {cdf['stint_length'].mean():.1f} laps")

# ══════════════════════════════════════════════════════════════════
# 2. COMPOUND DEGRADATION RATIOS
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("2. COMPOUND DEGRADATION RATIOS")
print(f"{'=' * 80}")
hard_deg = df[df["compound"] == "HARD"]["deg_slope"].median()
med_deg = df[df["compound"] == "MEDIUM"]["deg_slope"].median()
soft_deg = df[df["compound"] == "SOFT"]["deg_slope"].median()
if hard_deg and hard_deg > 0.001:
    print(f"  Hard baseline:  {hard_deg:.4f} s/lap")
    print(f"  Medium:         {med_deg:.4f} s/lap  ({med_deg/hard_deg:.2f}x hard)")
    print(f"  Soft:           {soft_deg:.4f} s/lap  ({soft_deg/hard_deg:.2f}x hard)")
    print(f"\n  → These ratios can replace our assumed beyond_multipliers (currently S:3.0, M:1.5, H:1.0)")
else:
    print(f"  Hard: {hard_deg}, Med: {med_deg}, Soft: {soft_deg}")

# ══════════════════════════════════════════════════════════════════
# 3. PER-CIRCUIT BREAKDOWN
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("3. DEGRADATION BY CIRCUIT AND COMPOUND")
print(f"{'=' * 80}")
for race in sorted(df["race"].unique()):
    rdf = df[df["race"] == race]
    print(f"\n  {race}:")
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        cdf = rdf[rdf["compound"] == compound]
        if cdf.empty:
            continue
        print(f"    {compound:8s}: n={len(cdf):2d}  deg={cdf['deg_slope'].mean():+.4f} s/lap"
              f"  early={cdf['early_slope'].mean():+.4f}  late={cdf['late_slope'].mean():+.4f}"
              f"  stint={cdf['stint_length'].mean():.0f}L")

# ══════════════════════════════════════════════════════════════════
# 4. ZONE ANALYSIS: Does degradation accelerate in late stint?
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("4. ZONE VALIDATION: Does late-stint deg exceed early-stint deg?")
print(f"{'=' * 80}")
for compound in ["SOFT", "MEDIUM", "HARD"]:
    cdf = df[(df["compound"] == compound) & (df["stint_length"] >= 10)]
    if cdf.empty:
        continue
    early_mean = cdf["early_slope"].mean()
    late_mean = cdf["late_slope"].mean()
    ratio = late_mean / early_mean if early_mean > 0.001 else 0
    print(f"\n  {compound} (stints ≥ 10 laps, n={len(cdf)}):")
    print(f"    Early zone deg: {early_mean:.4f} s/lap")
    print(f"    Late zone deg:  {late_mean:.4f} s/lap")
    print(f"    Ratio (late/early): {ratio:.2f}x")
    print(f"    → {'VALIDATES' if ratio > 1.2 else 'DOES NOT VALIDATE'} the three-zone model"
          f" (late deg should be > early deg)")

# ══════════════════════════════════════════════════════════════════
# 5. SHORT vs LONG STINT DEGRADATION (beyond-cliff evidence)
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("5. BEYOND-CLIFF EVIDENCE: Short vs Long stint degradation")
print(f"{'=' * 80}")
for compound in ["SOFT", "MEDIUM", "HARD"]:
    cdf = df[df["compound"] == compound]
    short = cdf[cdf["stint_length"] < 15]
    medium_len = cdf[(cdf["stint_length"] >= 15) & (cdf["stint_length"] < 25)]
    long = cdf[cdf["stint_length"] >= 25]
    print(f"\n  {compound}:")
    if len(short) > 0:
        print(f"    Short (<15L):  n={len(short):2d}  deg={short['deg_slope'].mean():.4f} s/lap")
    if len(medium_len) > 0:
        print(f"    Medium (15-24): n={len(medium_len):2d}  deg={medium_len['deg_slope'].mean():.4f} s/lap")
    if len(long) > 0:
        print(f"    Long (≥25L):   n={len(long):2d}  deg={long['deg_slope'].mean():.4f} s/lap")

# ══════════════════════════════════════════════════════════════════
# 6. RECOMMENDED MODEL PARAMETERS
# ══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 80}")
print("6. RECOMMENDED THREE-ZONE MODEL PARAMETERS")
print(f"{'=' * 80}")

# Compute recommended rates from data
for compound in ["SOFT", "MEDIUM", "HARD"]:
    cdf = df[(df["compound"] == compound) & (df["stint_length"] >= 8)]
    if cdf.empty:
        continue
    early_rate = cdf["early_slope"].median()
    late_rate = cdf["late_slope"].median()
    overall = cdf["deg_slope"].median()
    print(f"\n  {compound}:")
    print(f"    Empirical early-stint rate: {early_rate:.4f} s/lap")
    print(f"    Empirical late-stint rate:  {late_rate:.4f} s/lap")
    print(f"    Empirical overall rate:     {overall:.4f} s/lap")
    print(f"    Suggested fresh_rate:  {early_rate:.4f}")
    print(f"    Suggested worn_rate:   {(early_rate + late_rate) / 2:.4f}")
    print(f"    Suggested beyond_rate: {late_rate * 1.5:.4f}  (1.5x late rate, extrapolated)")

print(f"\n{'=' * 80}")
print("CALIBRATION COMPLETE — Use these values to update f1_server.py")
print(f"{'=' * 80}")

# Save raw data for further analysis
df.to_csv("calibration_results.csv", index=False)
print(f"\nRaw data saved to calibration_results.csv ({len(df)} rows)")
