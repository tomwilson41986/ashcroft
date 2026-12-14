"""aw-turf-check-1214 (read-only, descriptive): races at the seven courses the old all-weather list named (Chelmsford,
Kempton, Wolverhampton, Southwell, Lingfield, Newcastle, Dundalk), 2026-09-01 to 2026-12-13, by their surface read by
race (research/surface.py). The older all-weather queries dropped jumps before using the list, so a turf flat race at
one of these courses is the only race they could have mislabelled."""
import os
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from research import surface as sf  # noqa: E402

pd.set_option("display.width", 250)
con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
use = [c for c in ("race_date", "track", "race_time", "race_type", "race_name", "surface_type", "going_description")
       if c in cols]
res = pd.read_sql_query(f"SELECT DISTINCT {', '.join(use)} FROM race_results WHERE race_date >= '2026-09-01' "
                        "AND race_date <= '2026-12-13'", con)
r = sf.race_table(res)
seven = r[r.k_trk.isin(["chelmsfordcity", "chelmsford", "kempton", "wolverhampton", "southwell", "lingfield",
                        "newcastle", "dundalk"])].copy()
seven["month"] = seven["day"].str[:7]
print(f"races 2026-09-01..2026-12-13: {len(r):,}; at the seven courses {len(seven):,}")
print(seven.pivot_table(index=["k_trk"], columns=["month", "surface"], values="k_time", aggfunc="count")
      .fillna(0).astype(int).to_string())
tf = seven[seven.surface.isin(["turf_flat", "unknown"])]
print("\nturf flat or unknown at the seven courses, by day:")
print(tf.groupby(["day", "k_trk", "surface"]).size().to_string() if len(tf) else "none")
