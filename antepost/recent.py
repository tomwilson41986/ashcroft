"""How the ante-post picks would have done in recent weeks (the owner, 4 Dec 2026: "How would picks have done in
recent weeks?"). A look back, not a registered test: descriptive, read once, no rule chosen from it.

Races run from RACES_FROM (the day after the Historic Data bundle's last race, so the frozen turn-up model never saw
them) to the day before the run, on the daily recorded ante-post books (betfair_recorder.py --antepost, from 7 Oct
2026). Each snapshot day the frozen turn-up model (antepost/paper.py train_frozen: SNAP_FEATURES) scores every GB/IE
horse listed 60 to 14 days out with a price, a best back and a real best lay. A pick is a horse's first day with
P(ran) >= P_MIN; the field is every such horse's first eligible day, whatever its P(ran) (the comparison).

Each pick scored three ways, per GBP1 backed at the best back on the pick day:

  hold      held to the race: laid at the race-day SP if it ran, the stake lost if not, 0 if Betfair removed it
  cross     traded out at the best lay on the one daily snapshot between 3 and 2 days out, the last look before the
            market closes (a median 55.6 h before the off): crossing the spread both ways. If the horse can't be laid
            on it (no lay, marked out, removed, market shut) the position is held and settles as hold. If the
            recorder has no snapshot there, the trade-out is not scored. Fixed 28 Dec 2026 (the review,
            reports/antepost_review_1228.md): the exit was the last snapshot that had a lay, which is known only
            afterwards, and an exit before a recording gap was scored as if it were the last look
  resting   the paper replay (antepost/paper.py replay): a resting back one tick under the best lay, a resting lay at
            30% shorter, crossing at 3 days out; only the picks it filled

A race with no result yet is pending: none of its picks is scored either way, so a marked-out pick can't drop out of a
total while the others in its race stay in.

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
EXIT_FROM, EXIT_TO = pp.EXIT_AT, pp.EXIT_AT - 1.0      # days out: exactly one daily snapshot falls in (2, 3]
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


def exit_look(snap: pd.DataFrame) -> pd.DataFrame:
    """Each market's exit snapshot, the first between 3 and 2 days out, and each horse's best lay on it (NaN if it could
    not be laid). A market missing from the result has no snapshot there."""
    w = snap[(snap["days_out"] <= EXIT_FROM) & (snap["days_out"] > EXIT_TO)]
    first = w.groupby("market_id")["day"].transform("min")
    w = w[w["day"] == first].drop_duplicates(["market_id", "selection_id"])
    can = w["active"] & (w["marked_out"] == 0) & (w["has_price"] == 1) & w["lay1"].notna() & (w["lay1"] < 1000)
    return pd.DataFrame({"market_id": w["market_id"], "selection_id": w["selection_id"], "exit_day": w["day"],
                         "exit_lay": w["lay1"].where(can)})


def score(picks: pd.DataFrame, snap: pd.DataFrame, outcome: pd.DataFrame) -> pd.DataFrame:
    p = picks.reset_index(drop=True).merge(outcome, on=["market_id", "selection_id"], how="left")
    look = exit_look(snap)
    p = p.merge(look[["market_id", "selection_id", "exit_lay"]], on=["market_id", "selection_id"], how="left")
    p["exit_day"] = p["market_id"].map(look.drop_duplicates("market_id").set_index("market_id")["exit_day"])
    bsp = pd.to_numeric(p["bsp"], errors="coerce")
    void = p["removed"] == True                                                       # noqa: E712
    ran = (p["label"] == "ran") & ~void
    lost = p["label"].isin(["no_run", "ran_elsewhere"]) & ~void
    raced = p["label"].isin(["ran", "no_run", "ran_elsewhere"])                       # the race has its result
    p["ret_hold"] = np.select([raced & void, ran, lost], [0.0, ev.net(p["back1"] / bsp - 1), -1.0], default=np.nan)
    looked, laid = p["exit_day"].notna(), p["exit_lay"].notna()
    p["exit"] = np.select([looked & laid, looked], ["crossed", "held"], default="no_snapshot")
    p["ret_cross"] = np.select([~raced | ~looked, laid], [np.nan, ev.net(p["back1"] / p["exit_lay"] - 1)],
                               default=p["ret_hold"])
    p["outcome"] = np.select([raced & void, ran, lost], ["void", "ran", "lost"], default="pending")
    return p


def table(p: pd.DataFrame, col: str) -> dict:
    s = p[p[col].notna()]
    if s.empty:
        return {"picks": 0, "not_scored": int(len(p))}
    out = {"picks": int(len(s)), "not_scored": int(len(p) - len(s)), "races": int(s["market_id"].nunique()), "roi": round(float(s[col].mean()), 4),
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
    rest = trades[(trades["race_day"] >= RACES_FROM) & (trades["race_day"] < today)].copy()
    # a filled position with no exit snapshot was not closed by the rule but by a gap in the recording: not scored
    gap = rest["status"].eq("stuck") & ~rest["market_id"].isin(exit_look(snap)["market_id"])
    rest.loc[gap, "status"], rest.loc[gap, "ret"] = "no_snapshot", np.nan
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
