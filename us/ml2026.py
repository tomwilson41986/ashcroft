"""The morning line beside the BSP, on the 2026 races the HRN archive covers (ledger us-ml-benter-1205).

HRN's printed morning line is the strongest single public input we hold for US racing. The Benter second stage
(us/benter.py, reused unchanged) asks whether it says anything the Betfair SP does not:

    stage A   z = beta * log p_bsp                       p_bsp = (1/BSP) normalised within the race
    stage B   z = beta * log p_bsp + alpha * log p_ml    p_ml  = the printed line's chance over every listed runner
                                                                 (us/hrn_join.py ml_lp, as it stands)

fitted on the registered fit dates and scored on the registered score dates. If alpha is nothing beside the BSP, no
pick rule built from the HRN card can be expected to pay at the BSP, and what is left for the line is forecasting
the BSP early (us/model.py's date-split read, ledger us-m2-2026-1205).

The sample is fixed by the registration's dates: Betfair runners with a BSP on meeting dates from the fit fold's
first day to the score fold's last. A LATER ROW IS NEVER LOADED INTO A TABLE (``window``): December 2026 onward is
the next hold-out. A race is used when every runner with a BSP is on the HRN card with a line (``covered``), the
result is settled and there is exactly one winner (``prepare``).

Beside the read, descriptive and counted as zero trials (``descriptive``): the line's own error against the BSP,
mean and p_bsp-weighted |log p_ml - log p_bsp| with the line renormalised over the runners with a BSP, by the lay
study's nine BSP bands; and how often the line's favourite is the BSP favourite.

    python -m us.ml2026 --join-only                          # S3 in; counts by fold, no result and no error read
    python -m us.ml2026 --read --tag us-ml-benter-1205       # the registered read, once (us/benter.py's guards)

Read-only on S3 (nothing is written there) and never near Betfair.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from us import benter, hrn_join
from us.lay_study import BANDS

log = logging.getLogger(__name__)

TAG = "us-ml-benter-1205"
#: all the join reads from the Betfair targets: no result, no in-running column
JOIN_COLUMNS = ("market_id", "selection_id", "horse", "horse_norm", "track", "meeting_date", "race_no", "bsp")
REASONS = ("track has no HRN slug", "no HRN card for the track-day", "a runner with a BSP is not on the card",
           "a runner without a line (or a race with a listed line missing)")


def window(t: pd.DataFrame, lo: str, hi: str, columns=None) -> pd.DataFrame:
    """The targets' runners with a BSP on meeting dates lo..hi, both included. Rows after ``hi`` are dropped here,
    before any other table is made: nothing later than the registered score fold is read."""
    day = t["meeting_date"].astype(str)
    keep = (day >= lo) & (day <= hi) & (t["bsp"] > 1)
    out = t.loc[keep, list(columns) if columns is not None else list(t.columns)].copy()
    out["meeting_date"] = out["meeting_date"].astype(str)
    return out


def covered(t: pd.DataFrame, entries: pd.DataFrame, track_map=None) -> tuple[pd.DataFrame, dict]:
    """``t`` (window()'s rows) joined to the HRN card (``entries``: us.hrn_join.declared). Returns the rows of the
    races in which every runner with a BSP has a morning line, with ``ml_lp`` and ``date``; and the count of every
    race left out, by the first reason that applies. No result is read: ``t`` need not carry one."""
    j, jrep = hrn_join.join(t, entries, track_map)
    days = set(entries["slug"].astype(str) + "|" + entries["race_date"].astype(str))
    j["date"] = j["meeting_date"].astype(str)
    has_card = (j["hrn_slug"].fillna("?").astype(str) + "|" + j["date"]).isin(days)
    why = np.select([j["hrn_slug"].isna(), ~has_card, j["hrn_row"].isna(), j["ml_lp"].isna()],
                    [0, 1, 2, 3], default=9)
    worst = pd.Series(why, index=j.index).groupby(j["market_id"]).transform("min")
    whole = worst == 9
    races = j.assign(_why=worst).drop_duplicates("market_id")
    rep = {"runners_in": int(len(j)), "races_in": int(len(races)),
           "races_covered": int(whole.groupby(j["market_id"]).first().sum()), "runners_covered": int(whole.sum()),
           "races_left_out": {r: int((races["_why"] == i).sum()) for i, r in enumerate(REASONS)},
           "duplicate_runners": int(j.duplicated(["market_id", "selection_id"]).sum()),
           "also_eligibles_covered": (int((j.loc[whole, "hrn_also_eligible"] == 1).sum())
                                      if "hrn_also_eligible" in j else None),
           "track_days_covered": int(j.loc[whole, ["track", "date"]].drop_duplicates().shape[0]),
           "tracks_covered": int(j.loc[whole, "track"].nunique()),
           "hrn_join": {k: jrep[k] for k in ("hrn_track_days", "hrn_races", "hrn_races_with_a_missing_line",
                                             "hrn_runners_pages_disagree", "hrn_line_from", "tracks_not_in_the_map")
                        if k in jrep}}
    rep["races_in_minus_covered_equals_left_out"] = (rep["races_in"] - rep["races_covered"]
                                                     == sum(rep["races_left_out"].values()))
    return j[whole].copy(), rep


def by_fold(d: pd.DataFrame, spec: dict) -> dict:
    out = {}
    for name in ("fit", "score"):
        lo, hi = spec[name]
        g = d[(d["date"] >= lo) & (d["date"] <= hi)]
        out[name] = {"dates": [lo, hi], "races": int(g["market_id"].nunique()), "runners": int(len(g)),
                     "track_days": int(g[["track", "date"]].drop_duplicates().shape[0]),
                     "first_day_held": g["date"].min() if len(g) else None,
                     "last_day_held": g["date"].max() if len(g) else None}
    return out


def prepare(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Covered rows with Betfair's result -> the races the logit can use: settled, exactly one winner. p_bsp is
    normalised within the race; p_ml is the line's chance over every listed runner (exp ml_lp), and p_ml_n the same
    renormalised over the runners with a BSP (for the line as a forecast of its own)."""
    d = rows.copy()
    n = int(d["market_id"].nunique())
    m = d["market_id"]
    settled = d["won"].isin([0, 1]).groupby(m).transform("all")
    winners = (d["won"] == 1).astype(int).groupby(m).transform("sum")
    rep = {"races_in": n,
           "dropped_races": {"no winner in the Betfair result": int(d.loc[(winners == 0) | ~settled, "market_id"].nunique()),
                             "dead heat (more than one winner)": int(d.loc[settled & (winners > 1), "market_id"].nunique())}}
    d = d[settled & (winners == 1)].copy()
    inv = 1.0 / d["bsp"]
    d["p_bsp"] = inv / inv.groupby(d["market_id"]).transform("sum")
    d["p_ml"] = np.exp(d["ml_lp"])
    d["p_ml_n"] = d["p_ml"] / d.groupby("market_id")["p_ml"].transform("sum")
    rep["races_out"], rep["runners_out"] = int(d["market_id"].nunique()), int(len(d))
    rep["races_in_minus_out_equals_dropped"] = n - rep["races_out"] == sum(rep["dropped_races"].values())
    return d, rep


def _error_cell(g: pd.DataFrame) -> dict:
    w, e = g["p_bsp"].to_numpy(), g["err"].to_numpy()
    return {"runners": int(len(g)), "mae_log": round(float(e.mean()), 4),
            "mae_log_weighted": round(float((w * e).sum() / w.sum()), 4),
            "bias_log": round(float(g["bias"].mean()), 4)}          # above zero: the line is shorter than the BSP


def descriptive(d: pd.DataFrame, spec: dict) -> dict:
    """Zero trials. The line as a forecast of the BSP on prepare()'s races, per fold and over both: its error by
    BSP band, and whether its favourite is the BSP favourite. No result enters any figure here."""
    d = d.copy()
    d["err"] = np.abs(np.log(d["p_ml_n"]) - np.log(d["p_bsp"]))
    d["bias"] = np.log(d["p_ml_n"]) - np.log(d["p_bsp"])
    d["band"] = pd.cut(d["bsp"], BANDS, right=False).astype(str)
    order = [str(x) for x in pd.cut(pd.Series(BANDS[:-1]), BANDS, right=False)]
    m = d["market_id"]
    top_bsp = d["p_bsp"] == d.groupby(m)["p_bsp"].transform("max")
    top_ml = d["p_ml_n"] >= d.groupby(m)["p_ml_n"].transform("max") * (1 - 1e-12)
    d["_bsp_fav"], d["_ml_fav"] = top_bsp, top_ml
    d["_both"] = top_bsp & top_ml
    out = {}
    for name, (lo, hi) in (("fit", spec["fit"]), ("score", spec["score"]), ("both", (spec["fit"][0], spec["score"][1]))):
        g = d[(d["date"] >= lo) & (d["date"] <= hi)]
        if g.empty:
            out[name] = "no data found"
            continue
        r = g.groupby("market_id").agg(ml_favs=("_ml_fav", "sum"), bsp_favs=("_bsp_fav", "sum"), both=("_both", "sum"))
        sole = r["ml_favs"] == 1
        out[name] = {"dates": [lo, hi], "races": int(len(r)), **_error_cell(g),
                     "by_bsp_band": {b: _error_cell(g[g["band"] == b]) for b in order if (g["band"] == b).any()},
                     "favourite": {
                         "races_with_one_line_favourite": int(sole.sum()),
                         "races_with_joint_line_favourites": int((~sole).sum()),
                         "bsp_favourite_is_the_line_favourite_or_a_joint_one": int((r["both"] > 0).sum()),
                         "share_of_races": round(float((r["both"] > 0).mean()), 4),
                         "sole_line_favourite_is_the_bsp_favourite": int(((r["both"] > 0) & sole).sum()),
                         "share_of_races_with_one_line_favourite": (round(float((r.loc[sole, "both"] > 0).mean()), 4)
                                                                    if sole.any() else None)}}
    return out


def _load(targets_arg: str, hrn_db: str | None, columns=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = benter._targets(targets_arg)
    if columns is not None:
        t = t[[c for c in columns if c in t]]
    path = hrn_db or tempfile.mkstemp(suffix=".sqlite")[1]
    if not hrn_db and not hrn_join.fetch_db(path):
        raise SystemExit("no data found: the HRN archive is not in the store")
    return t, hrn_join.read_entries(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--join-only", action="store_true", help="covered races by fold; no result, no error figure")
    mode.add_argument("--read", action="store_true", help="the registered read (needs --tag)")
    ap.add_argument("--tag", default=TAG, help="the ledger tag of the registered read")
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--hrn-db", help="a local HRN database in place of the S3 copy")
    ap.add_argument("--ledger", default=str(benter.LEDGER))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if args.read:
        benter.read_guard()
        spec = benter.spec_for_read(args.tag, args.ledger)        # before anything is loaded
    else:
        reg, _ = benter.registration(args.tag, args.ledger)
        spec = (reg or {}).get("spec")
        if not spec:
            raise SystemExit(f"{args.tag}: not registered in the ledger: the folds come from the registration")
    if list(spec["columns"]) != ["p_bsp", "p_ml"]:
        raise SystemExit(f"{args.tag}: registered with columns {spec['columns']}, this module reads ['p_bsp', 'p_ml']")
    lo, hi = spec["fit"][0], spec["score"][1]
    full, raw = _load(args.targets, args.hrn_db, None if args.read else JOIN_COLUMNS)
    raw = raw[(raw["race_date"].astype(str) >= lo) & (raw["race_date"].astype(str) <= hi)]
    rep = {"built_at": now, "mode": "read" if args.read else "join-only", "tag": args.tag, "spec": spec,
           "targets_rows": int(len(full)), "window": [lo, hi],
           "hrn_entries_rows_in_window": int(len(raw)),
           "hrn_dates_in_window": [str(raw["race_date"].min()), str(raw["race_date"].max())] if len(raw) else None}
    t = window(full, lo, hi, JOIN_COLUMNS)
    rep["window_rows_with_a_bsp"] = int(len(t))
    rows, rep["join"] = covered(t, hrn_join.declared(raw))
    rep["join"]["by_fold"] = by_fold(rows, spec)
    if not args.read:
        print(json.dumps(rep, indent=1, default=str))
        return 0
    res = window(full, lo, hi, ["market_id", "selection_id", "won", "bsp", "meeting_date"])
    res = res[["market_id", "selection_id", "won"]].drop_duplicates(["market_id", "selection_id"])
    d, rep["prepare"] = prepare(rows.merge(res, on=["market_id", "selection_id"], how="left"))   # the label: Betfair's
    rep["read"] = benter.evaluate(d, spec)
    rep["descriptive_zero_trials"] = descriptive(d, spec)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
