import fastf1
import time
from pathlib import Path

Path.home().joinpath(".f1_cache").mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(Path.home() / ".f1_cache"))

for year in range(2018, 2026):
    try:
        schedule = fastf1.get_event_schedule(year)
        rounds = schedule[schedule["RoundNumber"] > 0]["RoundNumber"].tolist()
        print(f"\n{'='*50}")
        print(f"Season {year}: {len(rounds)} rounds")
        print(f"{'='*50}")
        
        for rnd in rounds:
            try:
                print(f"  Loading {year} R{rnd}...", end=" ")
                session = fastf1.get_session(year, rnd, "R")
                session.load()
                print("✅")
            except Exception as e:
                print(f"❌ {e}")
            time.sleep(5)  # 5 second gap between requests
    except Exception as e:
        print(f"Season {year} schedule failed: {e}")

print("\n\nDone! All available sessions cached.")

import fastf1
from pathlib import Path
fastf1.Cache.enable_cache(str(Path.home() / ".f1_cache"))

s = fastf1.get_session(2025, 23, "R")
s.load()

dl = s.laps[s.laps["Driver"] == "VER"].sort_values("LapNumber")
print(dl[["LapNumber", "Compound", "PitInTime", "PitOutTime"]].to_string())