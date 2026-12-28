"""racing² - ante-post picks backed to win and left to run, with no lay (ledger antepost-straight-back-1228; the owner,
28 Dec 2026: "how about just backing these horses?"). Read once. No order call.

    python -m research.antepost.straight_back --artifact <dir of the antepost-research run's artifact> \\
        --walk <verify_edge/v1.parquet> --quotes <external/bookmaker_vs_betfair.csv> --out out/straight_back.json

``--walk`` holds the walk-forward P(ran) of Jul 2024 to Dec 2025 (reports/antepost_review_1228/scripts/verify_edge/v1.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from antepost import price as pr
from antepost import tradeout as to
from antepost import turnup as tu

COMM = 0.02
P_MIN = 0.6
BANDS = np.array([3, 5, 10, 20, 50])
BACK_OVER_LTP = np.array([1.0, 1.0, .973, .95, .955, .80])      # measured on the recorded books: verify_edge/v2.py K
MARKS = ("d60", "d45", "d30", "d21", "d14")
NOT_WIN = r"w/o|without|to be placed|match bet"


def back_price(ltp):
    ltp = np.asarray(ltp, float)
    return np.maximum(1.01, ltp * BACK_OVER_LTP[np.searchsorted(BANDS, ltp)])


def straight(price, status):
    """GBP1 backed to win and left to run: won, void (removed) or lost."""
    price, status = np.asarray(price, float), np.asarray(status)
    return np.where(status == "WINNER", (price - 1) * (1 - COMM), np.where(status == "REMOVED", 0.0, -1.0))


def laid(price, y, bsp):
    """The same bet laid at the race-day SP: greened if it ran, the stake lost if not, void if removed."""
    r = np.asarray(price, float) / np.where(np.asarray(y) == "ran", np.asarray(bsp, float), np.nan) - 1
    return np.where(np.asarray(y) == "ran", np.where(r > 0, r * (1 - COMM), r), np.where(np.asarray(y) == "void", 0.0, -1.0))


def picks(d: pd.DataFrame, p_min: float | None) -> pd.DataFrame:
    e = d[d["mark"].isin(MARKS) & (d["days_out"] <= 60) & (d["has_price"] == 1) & (d["marked_out"] == 0)]
    if p_min is not None:
        e = e[e["p_ran"] >= p_min]
    return e.sort_values("days_out", ascending=False).drop_duplicates(["market_id", "selection_id"])


def read(e: pd.DataFrame) -> dict:
    r = straight(e["back"], e["final_status"])
    g = e["market_id"].to_numpy()
    won = e["final_status"] == "WINNER"
    by_race = pd.Series(r).groupby(g).sum().sort_values()
    out = {"bets": int(len(e)), "races": int(len(set(g))), "ran": int((e["y"] == "ran").sum()), "won": int(won.sum()),
           "avg_price": round(float(e["back"].mean()), 2), "roi": round(float(r.mean()), 4),
           "interval_90": tu.race_bootstrap(r, g), "pnl_gbp1": round(float(r.sum()), 2),
           "roi_without_best_race": round(float((r.sum() - by_race.iloc[-1]) / (g != by_race.index[-1]).sum()), 4),
           "same_bets_laid_at_sp": round(float(np.nanmean(laid(e["back"], e["y"], e["bsp"]))), 4),
           "sharpe_per_race": round(float(by_race.mean() / by_race.std(ddof=1)), 4)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("artifact", "walk", "quotes", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    a = ap.parse_args(argv)
    panel = pd.read_parquet(a.artifact / "antepost_turnup" / "turnup_panel.parquet")
    runners = pd.read_parquet(a.artifact / "antepost_phase0" / "historic_runners.parquet",
                              columns=["market_id", "selection_id", "final_status"])
    names = pd.read_parquet(a.artifact / "antepost_phase0" / "historic_markets.parquet").set_index("market_id")["market_name"]
    won = runners[runners["final_status"] == "WINNER"].groupby("market_id").size()
    all_markets = set(panel["market_id"])
    good = {m for m in all_markets if won.get(m, 0) == 1 and not pd.Series([names[m]]).str.contains(NOT_WIN, case=False)[0]}
    walk = pd.read_parquet(a.walk)
    walk["p_ran"] = walk["c_ran"]
    tr, va, te = pr.splits(panel)
    n = tu.fit_gbm(tr, va)[1]
    model, _ = tu.fit_gbm(pd.concat([tr, va]), None, n)
    te = to.scored(te, model)
    out = {"markets": len(all_markets), "left_out": sorted(f"{m} {names[m]} (winners {won.get(m, 0)})" for m in all_markets - good),
           "reads": {}}
    for name, d in (("walk_forward_2024H2_2025", walk), ("2026", te)):
        d = d[d["market_id"].isin(good)].merge(runners, on=["market_id", "selection_id"], how="left", validate="m:1")
        d["back"] = back_price(np.exp(d["log_ltp"]))
        for who, p in (("picks", P_MIN), ("every_horse", None)):
            e = picks(d, p)
            out["reads"][f"{name}|{who}|all"] = read(e)
            out["reads"][f"{name}|{who}|to_20"] = read(e[np.exp(e["log_ltp"]) <= 20])
    q = pd.read_csv(a.quotes, dtype={"market_id": str})
    q = q[q["terms"] == "N"].drop_duplicates(["market_id", "runner", "quoted", "firm", "O"])
    named = pd.read_parquet(a.artifact / "antepost_phase0" / "historic_runners.parquet",
                            columns=["market_id", "runner_name", "final_status"]).rename(columns={"runner_name": "runner"})
    named = named.assign(o=named["final_status"].ne("WINNER")).sort_values("o").drop_duplicates(["market_id", "runner"])
    q = q.merge(named, on=["market_id", "runner"], how="left", validate="m:1")      # 27 horses hold two selection ids
    for nm, s in (("all", q), ("to_20", q[q["ltp"] <= 20])):
        r = np.where(s["final_status"] == "WINNER", s["O"] - 1, np.where(s["y"] == "ran", -1.0, 0.0))     # no commission
        out["reads"][f"nrnb_quotes|{nm}"] = {"bets": int(len(s)), "races": int(s["market_id"].nunique()),
            "unmatched": int(s["final_status"].isna().sum()), "ran": int((s["y"] == "ran").sum()),
            "won": int((s["final_status"] == "WINNER").sum()), "roi": round(float(r.mean()), 4),
            "interval_90": tu.race_bootstrap(r, s["market_id"].to_numpy())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
