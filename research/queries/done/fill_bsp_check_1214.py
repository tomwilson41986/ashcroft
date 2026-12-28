"""fill-bsp-check-1214 (read-only, on a copy of the database): what betfair_prices.fill_results_bsp would do, the
replacement for the results load's Betfair login (403 every night). Missing BFSP in race_results by month, then the
fill run on a copy (the real database is not written) for 2026-09-01..2026-12-13 and for 2018-01-01 on."""
import os
import shutil
import sqlite3
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.getcwd())
import betfair_prices as bp  # noqa: E402

pd.set_option("display.width", 200)
con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
m = pd.read_sql_query("SELECT substr(race_date, 1, 7) AS month, COUNT(*) AS rows, "
                      "SUM(BFSP IS NULL OR BFSP <= 1) AS missing FROM race_results WHERE race_date >= '2025-06-01' "
                      "GROUP BY 1 ORDER BY 1", con)
con.close()
print("race_results BFSP missing (NULL or <= 1), by month:\n" + m.to_string(index=False))
tmp = os.path.join(tempfile.mkdtemp(), "copy.db")
shutil.copy("horse_racing.db", tmp)
for a, b in (("2026-09-01", "2026-12-13"), ("2018-01-01", "2026-12-13")):
    print(f"fill on the copy {a}..{b}:", bp.fill_results_bsp(tmp, a, b))
c = sqlite3.connect(tmp)
after = pd.read_sql_query("SELECT substr(race_date, 1, 7) AS month, SUM(BFSP IS NULL OR BFSP <= 1) AS missing_after "
                          "FROM race_results WHERE race_date >= '2025-06-01' GROUP BY 1 ORDER BY 1", c)
print("after the fill (the copy):\n" + m.merge(after, on="month").to_string(index=False))
