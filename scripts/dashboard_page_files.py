"""traders.json (the dashboard build, trader-dashboard.yml) -> the four files the Ashcroft Traders page reads:
traders_rows.json, daily_pnl.json, races.json, clv_daily.json. Every trader and race row is kept as the build holds it.

Usage: python3 -I scripts/dashboard_page_files.py <folder>   (reads <folder>/x/traders.json, writes into <folder>)
"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
d = json.loads((root / "x/traders.json").read_text())
built = d["generated_utc"]
rows, daily, races, clv = [], [], [], []
for sport in d["sports"]:
    for t in sport["traders"]:
        day, month, al, e = (t.get(k) or {} for k in ("today", "month", "all_time", "edge"))
        sw = t.get("switch") or {}
        row = {k: t.get(k) for k in ("id", "sport", "name", "mode", "has_data")}
        row["traded_today"] = bool(day.get("traded"))
        for k in ("pnl", "volume", "forecast", "forecast_lo", "forecast_hi"):
            row[f"today_{k}"] = day.get(k)
        row["markets_today"] = day.get("markets") or 0
        row["settled_today"] = day.get("settled") or 0
        row["last_order_utc"] = day.get("last_order_utc")
        for k in ("pnl", "forecast", "forecast_lo", "forecast_hi"):
            row[f"month_{k}"] = month.get(k)
        row["month_days"] = month.get("days") or 0
        row["all_time_pnl"] = al.get("pnl")
        row["all_time_days"] = al.get("days") or 0
        row["days_up"] = al.get("days_up") or 0
        row["first_day"] = al.get("first_day")
        row["built_utc"] = built
        for k in ("clv_today", "clv_7d", "clv_7d_lo", "clv_7d_hi", "clv_7d_n", "clv_record", "ev_today",
                  "ev_today_pct", "realised_vs_ev", "realised_vs_ev_7d", "flag", "flag_reason"):
            row[k] = e.get(k)
        for k in ("name", "state", "armed", "stop", "loss_limit", "label", "from"):
            row[f"switch_{k}"] = sw.get(k)
        rows.append(row)
        daily += [{"id": t["id"], **{k: r.get(k) for k in ("day", "pnl", "volume")}} for r in t.get("daily") or []]
        clv += [{"id": t["id"], **r} for r in t.get("clv_daily") or []]
        races += [{"id": t["id"], **r} for r in t.get("races") or []]
for name, data in (("traders_rows", rows), ("daily_pnl", daily), ("races", races), ("clv_daily", clv)):
    (root / f"{name}.json").write_text(json.dumps(data, indent=0))
print(len(rows), "trader rows;", len(daily), "daily rows; built", built, "; errors:", d.get("errors"),
      "; ids:", [r["id"] for r in rows], "; race rows:", len(races), "; clv day rows:", len(clv))
