"""card-trip-1211c (read-only, diagnostic): the four races the 06:00 card carried with no distance (Chelmsford City,
3 Dec 6:15; 10 Dec 7:30, 8:00, 8:30): their distance in race_results and Betfair's market names for them."""
import sqlite3

conn = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
races = [("2026-12-03", "%6:15%", "%18:15%"), ("2026-12-10", "%7:30%", "%19:30%"),
         ("2026-12-10", "%8:00%", "%20:00%"), ("2026-12-10", "%8:30%", "%20:30%")]
for day, t1, t2 in races:
    r = conn.execute("""SELECT race_date, race_time, track, race_name, dist_furlongs, COUNT(*) FROM race_results
                        WHERE race_date = ? AND track LIKE '%Chelm%' AND (race_time LIKE ? OR race_time LIKE ?)
                        GROUP BY 1, 2, 3, 4, 5""", (day, t1, t2)).fetchall()
    print(day, t1, "race_results:", r or "no data found")
cols = [c[1] for c in conn.execute("PRAGMA table_info(betfair_live_markets)")]
print("betfair_live_markets columns:", cols)
for day in ("2026-12-03", "2026-12-10", "2026-12-11"):
    r = conn.execute("""SELECT DISTINCT market_start_utc, venue, market_name FROM betfair_live_markets
                        WHERE substr(market_start_utc, 1, 10) = ? AND (venue LIKE '%Chelm%' OR venue LIKE '%Southw%')
                        AND market_type = 'WIN' ORDER BY 1""", (day,)).fetchall()
    print(day, "Betfair WIN markets:")
    for x in r:
        print("   ", x)
print("Chelmsford City distances in race_results since 2025, by count:",
      conn.execute("""SELECT dist_furlongs, COUNT(DISTINCT race_date || race_time) FROM race_results
                      WHERE track LIKE '%Chelm%' AND race_date >= '2025-01-01' GROUP BY 1 ORDER BY 2 DESC""").fetchall())
