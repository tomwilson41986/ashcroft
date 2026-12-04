"""How the ante-post picks would have done in recent weeks (the owner, 4 Dec 2026: "How would picks have done in
recent weeks?"). A look back, not a registered test: descriptive, read once, no rule chosen from it.

Races run from RACES_FROM (the day after the Historic Data bundle's last race, so the frozen turn-up model never saw
them) to the day before the run, on the daily recorded ante-post books (betfair_recorder.py --antepost, from 7 Oct
2026). Each snapshot day the frozen turn-up model (antepost/paper.py train_frozen: SNAP_FEATURES) scores every GB/IE
horse listed 60 to 14 days out with a price, a best back and a real best lay. A pick is a horse's first day with
P(ran) >= P_MIN; the field is every such horse's first eligible day, whatever its P(ran) (the comparison).

Each pick scored three ways, per GBP1 backed at the best back on the pick day:

  hold      held to the race: laid at the race-day SP if it ran, the stake lost if not, 0 if Betfair removed it
  cross     traded out at the best lay on the last snapshot the market was open and the horse priced (crossing the
            spread both ways); stuck (marked out, removed, no lay) settles as hold
  resting   the paper replay (antepost/paper.py replay): a resting back one tick under the best lay, a resting lay at
            30% shorter, crossing at 3 days out; only the picks it filled

    python -m antepost.recent --panel turnup_panel.parquet --books recorded_books.parquet \\
        --catalogue recorded_catalogue.parquet --db horse_racing.db --out out/antepost_recent
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from antepost import ev
from antepost import paper as pp
from antepost import turnup as tu

log = logging.getLogger(__name__)
RACES_FROM = "2026-10-25"
P_MIN = pp.P_MIN
MAX_SPREAD = 0.20     # the owner, 4 Dec 2026: skip books wider than this (best lay / best back - 1). 20% is about the
                      # median spread at 3-10 in the recorded books (reports/antepost_data.md s.5: 14% at 3-5, 21% at
                      # 5-10); set after the first look-back had been seen (Grey Dawning: back 1.03, lay 1.97)


def first_days(snap: pd.DataFrame, p_min: float | None, max_spread: float | None = MAX_SPREAD) -> pd.DataFrame:
    ok = snap[snap["active"] & (snap["has_price"] == 1) & (snap["marked_out"] == 0) & snap["back1"].notna()
              & snap["lay1"].notna() & (snap["lay1"] < 1000) & (snap["days_out"] <= pp.ENTRY_MAX)
              & (snap["days_out"] > pp.ENTRY_MIN)]
    if max_spread is not None:
        ok = ok[ok["lay1"] / ok["back1"] - 1 <= max_spread + 1e-9]
    if p_min is not None:
        ok = ok[ok["p_ran"] >= p_min]
    return ok.sort_values("day").drop_duplicates(["market_id", "selection_id"])


def last_exit(snap: pd.DataFrame) -> pd.DataFrame:
    """Each horse's last snapshot with its market open, the horse active and priced, and a real best lay."""
    ok = snap[snap["active"] & (snap["has_price"] == 1) & (snap["marked_out"] == 0) & snap["lay1"].notna()
              & (snap["lay1"] < 1000)]
    return ok.sort_values("day").drop_duplicates(["market_id", "selection_id"], keep="last")[
        ["market_id", "selection_id", "day", "lay1", "days_out"]].rename(
        columns={"day": "exit_day", "lay1": "exit_lay", "days_out": "exit_days_out"})


def score(picks: pd.DataFrame, snap: pd.DataFrame, outcome: pd.DataFrame) -> pd.DataFrame:
    p = picks.reset_index(drop=True).merge(outcome, on=["market_id", "selection_id"], how="left")
    # the last snapshot after the pick at which the horse could still be laid
    later = last_exit(snap)
    p = p.merge(later, on=["market_id", "selection_id"], how="left")
    after = p["exit_day"].notna() & (p["exit_day"] > p["day"])
    last_seen = snap.sort_values("day").drop_duplicates(["market_id", "selection_id"], keep="last")[
        ["market_id", "selection_id", "marked_out", "runner_status"]].rename(
        columns={"marked_out": "last_marked_out", "runner_status": "last_status"})
    p = p.merge(last_seen, on=["market_id", "selection_id"], how="left")
    # stuck: marked out or removed after its last layable snapshot
    stuck = (p["last_marked_out"] == 1) | (p["last_status"] != "ACTIVE") | ~after
    bsp = pd.to_numeric(p["bsp"], errors="coerce")
    void = p["removed"] == True                                                       # noqa: E712
    ran = (p["label"] == "ran") & ~void
    known = p["label"].isin(["ran", "no_run", "ran_elsewhere"]) | void
    hold = np.select([void, ran, known], [0.0, ev.net(p["back1"] / bsp - 1), -1.0], default=np.nan)
    p["ret_hold"] = hold
    cross = ev.net(p["back1"] / p["exit_lay"] - 1)
    p["ret_cross"] = np.where(stuck, hold, cross)
    p["exit"] = np.where(stuck, "stuck", "crossed")
    p["outcome"] = np.select([void, ran, p["label"].isin(["no_run", "ran_elsewhere"])], ["void", "ran", "lost"],
                             default="unknown")
    return p


def table(p: pd.DataFrame, col: str) -> dict:
    s = p[p[col].notna()]
    if s.empty:
        return {"picks": 0}
    out = {"picks": int(len(s)), "races": int(s["market_id"].nunique()), "roi": round(float(s[col].mean()), 4),
           "pnl_gbp1_stakes": round(float(s[col].sum()), 2), "winners": int((s[col] > 0).sum())}
    if s["market_id"].nunique() >= 2:
        out["interval_90"] = tu.race_bootstrap(s[col].to_numpy(), s["market_id"].to_numpy())
    return out


def run(panel, books, catalogue, db, today: str | None = None) -> dict:
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    model, meta, _ = pp.train_frozen(panel)
    snap = pp.snapshot_rows(books, catalogue)
    snap, _ = tu.add_recent_runs(snap, db)
    snap["p_ran"] = model.predict(snap[pp.SNAP_FEATURES])[:, 1]
    snap["race_day"] = pd.to_datetime(snap["market_start_utc"], utc=True).dt.tz_convert("Europe/London").dt.date \
        .astype(str)
    window = snap[(snap["race_day"] >= RACES_FROM) & (snap["race_day"] < today)]
    outcome = pp.outcomes(books, catalogue, db)
    picks = score(first_days(window, P_MIN), snap, outcome)
    field = score(first_days(window, None), snap, outcome)
    trades = pp.replay(snap, max_spread=MAX_SPREAD)
    trades = pp.settle(trades, outcome) if len(trades) else trades.assign(ret=np.nan)
    trades = trades.merge(snap[["market_id", "race_day"]].drop_duplicates("market_id"), on="market_id", how="left")
    rest = trades[(trades["race_day"] >= RACES_FROM) & (trades["race_day"] < today)]
    keep = ["race_day", "event_name", "market_name", "runner_name", "day", "days_out", "p_ran", "back1", "lay1",
            "exit_day", "exit_lay", "exit", "outcome", "bsp", "ret_hold", "ret_cross"]
    picks_out = picks
    return {"model": meta, "window": [RACES_FROM, today], "p_min": P_MIN, "max_spread": MAX_SPREAD,
            "races_in_window": sorted(window.drop_duplicates("market_id").apply(
                lambda r: f"{r['race_day']} {r['event_name']} | {r['market_name']}", axis=1).tolist()),
            "picks": {"hold": table(picks, "ret_hold"), "cross": table(picks, "ret_cross"),
                      "outcomes": picks["outcome"].value_counts().to_dict(),
                      "exits": picks["exit"].value_counts().to_dict()},
            "field": {"hold": table(field, "ret_hold"), "cross": table(field, "ret_cross"),
                      "outcomes": field["outcome"].value_counts().to_dict()},
            "resting": {"orders": int(len(rest)), "by_status": rest["status"].value_counts().to_dict() if len(rest)
                        else {}, "settled": table(rest.rename(columns={"ret": "r"}), "r") if len(rest) else {}},
            "pick_list": picks_out.reindex(columns=keep).sort_values(["race_day", "event_name"]).to_dict("records")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--panel", required=True)
    ap.add_argument("--books", required=True)
    ap.add_argument("--catalogue", required=True)
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--out", default="out/antepost_recent")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = run(pd.read_parquet(a.panel), pd.read_parquet(a.books), pd.read_parquet(a.catalogue), a.db)
    rep["run_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (out / "antepost_recent.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "pick_list"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
