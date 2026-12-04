"""The US form block beside the Betfair SP: the build report, the leak check and the one registered read.

US review, 4 Dec 2026, roadmap item 11 (a first real US form block from the HRN results we hold). Ledger tag
us-benter-hrnform-1205, one trial.

    python -m us.form_read --counts                                # S3 in; counts only, no result of a race read
    python -m us.form_read --read --tag us-benter-hrnform-1205     # the registered read, once

--counts builds the history (us/form_history.py) and the block (us/form_features.py), joins the card to Betfair's
runners (date, track by us/hrn_track_map.csv, race number and horse name: Betfair's US files carry no cloth number)
and prints rows, the join by track, the feature coverage by fold and the leak check. It loads no Betfair result:
the targets are cut to JOIN_COLUMNS when they are read. It reads HRN's results only as the history the features are
made of, and prints no figure that sets a feature against a finish or a price.

--read is the Benter second stage (us/benter.py, imported): the winner within the race on log p_bsp (stage A), then
on log p_bsp plus the ten block columns (stage B), both fitted on the registered fit fold and scored on the score
fold. Beside it, in the same read, the control: the block's rows shuffled among the runners of each race, which
must give no gain. The read takes its folds and columns from the ledger line and stops if the line is missing, if
its spec is not the code's, if a result line is already there, or if the leak check moves a feature.

Every race dated UNTOUCHED_FROM or later is dropped from the targets and the card when they are loaded, in every
mode: December 2026 onward is not read here.

Read-only on S3 (nothing is written there), no Betfair login.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us import benter, form_features as ff, form_history as fh

log = logging.getLogger(__name__)

TAG = "us-benter-hrnform-1205"
LEDGER = benter.LEDGER
#: the registered sample. The spec in the ledger line must say the same (spec_check)
HISTORY_FROM = "2026-02-06"
FIT = ["2026-05-01", "2026-08-31"]
SCORE = ["2026-09-01", "2026-11-30"]
UNTOUCHED_FROM = "2026-12-01"
MIN_SCORE_RACES = 2500
CONTROL_SEED = 11
COLUMNS = ["p_bsp", *ff.COLUMNS]
#: all the join reads from the Betfair targets: no result, no in-running column
JOIN_COLUMNS = ("market_id", "selection_id", "horse", "horse_norm", "track", "meeting_date", "race_no", "bsp")
REASONS = ("track has no HRN slug", "no HRN card for the track that day",
           "more than one Betfair market for the race", "race not on the HRN card", "a runner not on the HRN card")
#: the days the leak check scrambles: one in the history-only months, one in each fold (Saturdays)
LEAK_DAYS = ("2026-03-14", "2026-06-13", "2026-10-17")
LEAK_AFTER_DAYS = 45


# ------------------------------------------------------------------------------------------------------- the build

def build(results: pd.DataFrame, entries: pd.DataFrame, headers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The archive's tables -> the history, the card with its raw history figures, the accounting."""
    hist, rep = fh.history(results, entries, headers)
    runners = fh.today(entries, headers)
    runners["race"] = pd.to_numeric(runners["race"], errors="coerce")
    feats = ff.raw(runners, hist)
    return hist, feats, rep


def cut(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Rows dated from HISTORY_FROM and before UNTOUCHED_FROM."""
    d = df[col].astype(str)
    return df[(d >= HISTORY_FROM) & (d < UNTOUCHED_FROM)].copy()


def join(targets: pd.DataFrame, feats: pd.DataFrame, track_map: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """Betfair's runners with a BSP joined to the card on date, track, race number and horse name. Only whole races
    are kept: every Betfair runner with a BSP found on the HRN card. No result is read: ``targets`` is cut to
    JOIN_COLUMNS first. Returns one row a runner of the whole races (raw history figures beside the BSP) and the
    report."""
    import betfair_prices as bp
    t = targets.copy()
    if "horse_norm" not in t:
        t["horse_norm"] = t["horse"].map(bp.normalise_horse)
    t = cut(t[list(JOIN_COLUMNS)], "meeting_date")
    t["meeting_date"] = t["meeting_date"].astype(str)
    rep: dict = {"betfair_rows_in_the_window": int(len(t)), "dates": [HISTORY_FROM, UNTOUCHED_FROM + " (not included)"]}
    priced = t["bsp"] > 1
    rep["betfair_rows_without_a_bsp_dropped"] = int((~priced).sum())
    t = t[priced].copy()
    rep["duplicate_betfair_runners"] = int(t.duplicated(["market_id", "selection_id"]).sum())
    t["race_no"] = pd.to_numeric(t["race_no"], errors="coerce")
    t["hrn_slug"] = t["track"].astype(str).str.strip().str.lower().map(lambda x: track_map.get(x) or None)
    f = feats.drop_duplicates(fh.KEY + ["horse_norm"]).rename(
        columns={"slug": "hrn_slug", "race_date": "meeting_date", "race": "race_no", "horse": "hrn_horse"})
    f["meeting_date"] = f["meeting_date"].astype(str)
    f["on_card"] = 1.0
    keep = ["hrn_slug", "meeting_date", "race_no", "horse_norm", "hrn_horse", "on_card", "trainer", "jockey",
            "surface", "distance_m", *ff.RAW]
    m = t.merge(f[keep], on=["hrn_slug", "meeting_date", "race_no", "horse_norm"], how="left")
    assert len(m) == len(t), "the join changed the row count"
    days = set(f["hrn_slug"].astype(str) + "|" + f["meeting_date"])
    m["covered"] = (m["hrn_slug"].fillna("?").astype(str) + "|" + m["meeting_date"]).isin(days)
    m["found"] = m["on_card"].notna()
    g = m.groupby("market_id")
    n, n_found = g["found"].transform("size"), g["found"].transform("sum")
    rk = m["hrn_slug"].astype(str) + "|" + m["meeting_date"] + "|" + m["race_no"].astype(str)
    doubled = m.groupby(rk)["market_id"].transform("nunique") > 1
    reason = pd.Series("", index=m.index, dtype=object)
    reason[n_found < n] = REASONS[4]
    reason[n_found == 0] = REASONS[3]
    reason[doubled & m["hrn_slug"].notna()] = REASONS[2]
    reason[~m["covered"]] = REASONS[1]
    reason[m["hrn_slug"].isna()] = REASONS[0]
    m["reason"] = reason
    whole = m["reason"] == ""
    out = m[whole].drop(columns=["on_card", "covered", "found", "reason"]).reset_index(drop=True)
    rep.update(betfair_runners=int(len(m)), betfair_races=int(m["market_id"].nunique()),
               runners_joined=int(len(out)), races_joined_whole=int(out["market_id"].nunique()))
    rep["races_dropped"] = {k: int(m.loc[m["reason"] == k, "market_id"].nunique()) for k in REASONS}
    rep["runners_dropped"] = {k: int((m["reason"] == k).sum()) for k in REASONS}
    rep["races_in_minus_joined_equals_dropped"] = (rep["betfair_races"] - rep["races_joined_whole"]
                                                   == sum(rep["races_dropped"].values()))
    rep["runner_name_match_on_covered_track_days"] = (round(float(m.loc[m["covered"], "found"].mean()), 4)
                                                      if m["covered"].any() else None)
    rep["race_join_rate"] = round(rep["races_joined_whole"] / max(rep["betfair_races"], 1), 4)
    rows = []
    for track, x in m.groupby("track"):
        ok = x["reason"] == ""
        slug = x["hrn_slug"].iloc[0]
        rows.append({"betfair_track": track, "hrn_slug": slug if isinstance(slug, str) else None,
                     "races": int(x["market_id"].nunique()), "runners": int(len(x)),
                     "track_days": int(x["meeting_date"].nunique()),
                     "track_days_with_a_card": int(x.loc[x["covered"], "meeting_date"].nunique()),
                     "runners_on_the_card": int(x["found"].sum()),
                     "races_joined_whole": int(x.loc[ok, "market_id"].nunique()),
                     "race_join_rate": round(float(x.loc[ok, "market_id"].nunique() / x["market_id"].nunique()), 4)})
    rep["by_track"] = sorted(rows, key=lambda r: -r["races"])
    return out, rep


def fold_of(date: pd.Series) -> pd.Series:
    d = date.astype(str)
    return pd.Series(np.select([(d >= FIT[0]) & (d <= FIT[1]), (d >= SCORE[0]) & (d <= SCORE[1]), d < FIT[0]],
                               ["fit", "score", "history only (before the fit fold)"], "outside"), index=date.index)


def coverage_by_fold(j: pd.DataFrame) -> dict:
    fold = fold_of(j["meeting_date"])
    out = {}
    for k, x in j.groupby(fold):
        figs = x["spd_last"].notna().groupby(x["market_id"]).sum()
        out[k] = {"races": int(x["market_id"].nunique()), **ff.coverage(x),
                  "races_with_two_or_more_last_figures": int((figs >= 2).sum())}
    return out


# --------------------------------------------------------------------------------------------------- the leak check

def scramble_day(results: pd.DataFrame, day: str, seed: int = 0) -> pd.DataFrame:
    """``results`` with everything the pages printed about ``day``'s races replaced: the finishing labels are dealt
    again among the day's rows, every row is given a speed figure drawn at random, and one row in five is removed."""
    rng = np.random.default_rng(seed)
    r = results.reset_index(drop=True).copy()
    idx = np.flatnonzero((r["race_date"].astype(str) == day).to_numpy())
    r.loc[idx, "finish"] = rng.permutation(r.loc[idx, "finish"].to_numpy())
    r["speed"] = r["speed"].astype(object)
    r.loc[idx, "speed"] = [str(int(v)) for v in rng.integers(1, 140, size=len(idx))]
    return r.drop(index=idx[rng.random(len(idx)) < 0.2]).reset_index(drop=True)


def _moved(a: pd.DataFrame, b: pd.DataFrame, cols) -> np.ndarray:
    k = fh.KEY + ["horse_norm"]
    a, b = a.set_index(k).sort_index(), b.set_index(k).sort_index()
    if not a.index.equals(b.index):
        raise AssertionError("the scramble changed the card: it may only change results")
    moved = np.zeros(len(a), dtype=bool)
    for c in cols:
        x, y = a[c], b[c]
        if c in ("last_surface",):
            moved |= ~((x.astype(object) == y.astype(object)) | (x.isna() & y.isna())).to_numpy()
        else:
            x, y = x.to_numpy(float), y.to_numpy(float)
            moved |= ~((x == y) | (np.isnan(x) & np.isnan(y)))
    return moved


def leak_check(results: pd.DataFrame, entries: pd.DataFrame, headers: pd.DataFrame, day: str, seed: int = 0) -> dict:
    """Scramble a day: every result of ``day`` is replaced with noise, the history and the features are rebuilt, and
    the features of that day's card (the raw figures and the ten block columns) must be bit for bit what they were.
    The control: the cards of the LEAK_AFTER_DAYS days after it, which do read that day, must move (else the
    scramble did nothing). No price and no result is set against a feature; only counts of rows moved are returned."""
    last = (pd.Timestamp(day) + pd.Timedelta(days=LEAK_AFTER_DAYS)).strftime("%Y-%m-%d")
    r = results[results["race_date"].astype(str) <= last]
    e = entries[entries["race_date"].astype(str) <= last]
    h = headers[headers["race_date"].astype(str) <= last]
    cols = list(ff.RAW) + list(ff.COLUMNS)

    def feats(res):
        _, f, _ = build(res, e, h)
        f = f[f["race_date"].astype(str) >= day]
        return ff.block(f, fh.KEY)

    a, b = feats(r), feats(scramble_day(r, day, seed))
    moved = _moved(a, b, cols)
    on_day = (a.set_index(fh.KEY + ["horse_norm"]).sort_index().index.get_level_values("race_date").astype(str) == day)
    out = {"day": day, "result_rows_scrambled": int((r["race_date"].astype(str) == day).sum()),
           "card_runners_that_day": int(on_day.sum()), "moved_that_day": int(moved[on_day].sum()),
           "card_runners_in_the_days_after": int((~on_day).sum()),
           "moved_in_the_days_after": int(moved[~on_day].sum())}
    out["ok"] = out["moved_that_day"] == 0 and out["card_runners_that_day"] > 0
    out["scramble_is_live"] = out["moved_in_the_days_after"] > 0
    return out


# --------------------------------------------------------------------------------------------------------- the read

def spec_check(spec: dict) -> None:
    """The ledger's spec against the code: a read whose registration says something else does not run."""
    want = {"fit": FIT, "score": SCORE, "columns": COLUMNS, "min_score_races": MIN_SCORE_RACES,
            "history_from": HISTORY_FROM, "untouched_from": UNTOUCHED_FROM, "control_seed": CONTROL_SEED}
    for k, v in want.items():
        if spec.get(k) != v:
            raise SystemExit(f"{TAG}: the registration says {k} = {spec.get(k)!r}, the code holds {v!r}")


def shuffle_block(d: pd.DataFrame, seed: int = CONTROL_SEED) -> pd.DataFrame:
    """The control: each race's block rows dealt again among its runners (whole rows, so the block's own
    structure is kept); the BSP and the result stay where they are."""
    rng = np.random.default_rng(seed)
    out = d.reset_index(drop=True).copy()
    order = np.arange(len(out))
    for idx in out.groupby("market_id", sort=True).indices.values():
        order[idx] = rng.permutation(idx)
    out[list(ff.COLUMNS)] = out[list(ff.COLUMNS)].to_numpy()[order]
    return out


def _stage_b(f1: pd.DataFrame, f2: pd.DataFrame, a: dict, la: pd.DataFrame) -> dict:
    from au.model import _race_boot                              # import only: the 90% whole-race bootstrap
    wl, lin = tuple(COLUMNS), tuple(ff.COLUMNS)
    b = benter.fit(f1, COLUMNS, wl, lin)
    lb = benter.winner_logloss(f2, COLUMNS, b["coef"], wl, lin)
    s = la.merge(lb, on="market_id", suffixes=("_a", "_b"))
    s["d_ll"] = s["ll_b"] - s["ll_a"]
    lo, hi = _race_boot(s, "d_ll", n=benter.BOOT_N, seed=benter.BOOT_SEED)
    lr_fit = 2.0 * a["races"] * (a["logloss"] - b["logloss"])
    from scipy.stats import chi2
    return {"coef": {c: round(v, 4) for c, v in zip(COLUMNS, b["coef"])},
            "se": {c: round(v, 4) for c, v in zip(COLUMNS, b["se"])},
            "fit_logloss": round(b["logloss"], 5), "score_logloss": round(float(s["ll_b"].mean()), 5),
            "delta_logloss_per_race": round(float(s["d_ll"].mean()), 6), "ci90": [round(lo, 6), round(hi, 6)],
            "p_one_sided": round(benter.boot_p(s), 4),
            "likelihood_ratio": {"fit_fold": round(lr_fit, 3), "df": len(lin),
                                 "fit_fold_chi2_p": round(float(chi2.sf(max(lr_fit, 0.0), len(lin))), 5),
                                 "out_of_sample": round(-2.0 * float(s["d_ll"].sum()), 3)}}


def evaluate(d: pd.DataFrame, spec: dict) -> dict:
    """Stage A (log p_bsp) and stage B (log p_bsp + the block) fitted on the fit fold, scored on the score fold,
    and the same again with the block shuffled within each race. ``d`` is us.benter.prepare_block's table with
    ``meeting_date``."""
    date = d["meeting_date"].astype(str)
    f1 = d[(date >= spec["fit"][0]) & (date <= spec["fit"][1])]
    f2 = d[(date >= spec["score"][0]) & (date <= spec["score"][1])]
    out = {"columns": COLUMNS,
           "fit_fold": {"dates": spec["fit"], "races": int(f1["market_id"].nunique()), "runners": int(len(f1))},
           "score_fold": {"dates": spec["score"], "races": int(f2["market_id"].nunique()), "runners": int(len(f2))},
           "min_score_races": int(spec["min_score_races"])}
    if f1.empty or f2.empty:
        out["verdict"] = "no data found: a fold is empty"
        return out
    wl = tuple(COLUMNS)
    a = benter.fit(f1, COLUMNS[:1], wl)
    la = benter.winner_logloss(f2, COLUMNS[:1], a["coef"], wl)
    won = f2["won"] == 1
    out["stage_a"] = {"beta": round(a["coef"][0], 4), "se": round(a["se"][0], 4),
                      "fit_logloss": round(a["logloss"], 5), "score_logloss": round(float(la["ll"].mean()), 5)}
    out["descriptive"] = {"score_logloss_bsp_as_is": round(float(-np.log(f2.loc[won, "p_bsp"]).mean()), 5),
                          "score_logloss_uniform":
                              round(float(np.log(f2.groupby("market_id")["bsp"].transform("size")[won]).mean()), 5)}
    out["stage_b"] = _stage_b(f1, f2, a, la)
    seed = int(spec["control_seed"])
    out["shuffled_control"] = {"seed": seed, **_stage_b(shuffle_block(f1, seed), shuffle_block(f2, seed + 1), a, la)}
    out["bootstrap"] = {"n": benter.BOOT_N, "seed": benter.BOOT_SEED, "unit": "whole races"}
    b, c = out["stage_b"], out["shuffled_control"]
    out["control_gives_no_gain"] = not c["ci90"][1] < 0
    if out["score_fold"]["races"] < out["min_score_races"]:
        out["verdict"] = "underpowered"
    elif not out["control_gives_no_gain"]:
        out["verdict"] = "void: the shuffled block shows a gain, so the test itself is not sound"
    elif b["ci90"][1] < 0 and b["likelihood_ratio"]["out_of_sample"] > 0:
        out["verdict"] = "pass"
    else:
        out["verdict"] = "fail"
    return out


# ---------------------------------------------------------------------------------------------------------- the CLI

def _db(arg: str | None) -> str:
    if arg:
        return arg
    from us.hrn_census import fetch
    path = tempfile.mkstemp(suffix=".sqlite")[1]
    if fetch(path) is None:
        raise SystemExit("no data found: sources/us/hrn/morning_lines.sqlite is not in the store")
    return path


def main(argv=None) -> int:
    from us.hrn_join import load_track_map
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--counts", action="store_true", help="the build report; no result of a race is read")
    mode.add_argument("--read", action="store_true", help="the registered read (needs --tag)")
    ap.add_argument("--tag")
    ap.add_argument("--db", help="a local HRN database in place of the S3 copy")
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--ledger", default=str(LEDGER))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    spec = None
    if args.read:
        if args.tag != TAG:
            raise SystemExit(f"--read needs --tag {TAG}")
        benter.read_guard()
        spec = benter.spec_for_read(args.tag, args.ledger)       # before anything is loaded
        spec_check(spec)
    rep: dict = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "mode": "read" if args.read else "counts", "tag": TAG, "columns": COLUMNS,
                 "sample": {"history_from": HISTORY_FROM, "fit": FIT, "score": SCORE, "untouched_from": UNTOUCHED_FROM}}
    db = _db(args.db)
    results, entries = fh.read_results(db), fh.read_entries(db)
    day = results["race_date"].astype(str)
    # what the archive holds, before the cut to the registered window (dates and row counts only)
    rep["archive"] = {"result_rows": int(len(results)), "entry_rows": int(len(entries)),
                      "result_dates": [day.min(), day.max()] if len(day) else None,
                      "result_rows_before_history_from": int((day < HISTORY_FROM).sum()),
                      "result_track_days_before_history_from":
                          int(results.loc[day < HISTORY_FROM, ["slug", "race_date"]].drop_duplicates().shape[0]),
                      "result_rows_from_untouched_from": int((day >= UNTOUCHED_FROM).sum())}
    results, entries = cut(results, "race_date"), cut(entries, "race_date")
    headers, rep["headers"] = fh.read_headers(db)
    headers = cut(headers, "race_date")
    hist, feats, rep["history"] = build(results, entries, headers)
    rep["card"] = {"runners": int(len(feats)), "races": int(feats.drop_duplicates(fh.KEY).shape[0]),
                   "track_days": int(feats.drop_duplicates(["slug", "race_date"]).shape[0]),
                   "dates": [str(feats["race_date"].min()), str(feats["race_date"].max())] if len(feats) else None,
                   "duplicates": int(feats.duplicated(fh.KEY + ["horse_norm"]).sum())}
    rep["leak_check"] = [leak_check(results, entries, headers, day, seed=i) for i, day in enumerate(LEAK_DAYS)]
    if args.read and not all(c["ok"] for c in rep["leak_check"]):
        print(json.dumps(rep, indent=1, default=str))            # before any Betfair price or result is loaded
        raise SystemExit("the leak check moved a feature (or found no card): the read is not run")
    full = benter._targets(args.targets)
    full = full[full["meeting_date"].astype(str) < UNTOUCHED_FROM]
    rep["targets_rows_before_the_untouched_month"] = int(len(full))
    j, rep["join"] = join(full, feats, load_track_map())
    rep["coverage_by_fold"] = coverage_by_fold(j)
    if not args.read:
        print(json.dumps(rep, indent=1, default=str))
        return 0
    j = ff.block(j, "market_id")                                 # the z scores over the runners with a BSP
    res = full[["market_id", "selection_id", "won"]].drop_duplicates(["market_id", "selection_id"])
    rows = j.merge(res, on=["market_id", "selection_id"], how="left")      # the label: Betfair's own result
    d, rep["prepare"] = benter.prepare_block(rows, COLUMNS)
    rep["spec"] = spec
    rep["read"] = evaluate(d, spec)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
