"""The US BSP model, walk-forward (us/README.md stage 3; the owner, 2 Dec 2026: "build an ashcroft model that predicts
US BFSP so that we can trade it from early - BFSP. In the same way as our UK model").

The UK model's way: forecast each runner's BSP before the market forms, then back early where the early price is
longer than the forecast (the CLV edge). Here, from Betfair's own US history (us/data.py, 2012-2026):

  M0  market-blind: au/features.py's Betfair-only horse history (the horse's earlier BSP chances, ranks, wins, A-E,
      days, distance and track records, within-race ranks and centres), unchanged
  M1  M0 plus the early market: the runner's MORNINGWAP chance (normalised over the runners with one, ranked and
      centred in the race), the money matched in the morning, and the share of the field with a morning price

For each test year Y: LightGBM fitted on every runner before 1 Jan Y (target the logit of the normalised BSP
chance, au/model.py's), never refitted inside Y. Scored out of sample:

  - error against the BSP: mean |log p_model - log p_bsp|, with the uniform, last-run and morning-price baselines;
    race log-loss of the winners; the blend p ~ p_bsp^a p_model^b fitted on earlier years only (au/model.score);
  - the early trade: back GBP1 at the MORNINGWAP wherever p_model > (1 + t) / MORNINGWAP, lay where
    p_model < (1 - t) / MORNINGWAP, with t in 0, 5, 10, 20%; the CLV (MORNINGWAP / BSP - 1) and the profit after
    commission (us.config.COMMISSION_US: 2%, confirmed 10 Dec 2026; 5% unconfirmed 4-10 Dec; the ledger's
    us-bsp-model-1202 figures are at 2%),
    settled on the result, with 90% race-bootstrap intervals; every year and the last two pooled.

MORNINGWAP is the average price matched in Betfair's "morning" period of the day file (assumed to end before a US
card starts; not verified). Taking that average assumes the money was there: the morning money matched is reported
beside every trade line. Nothing is traded; the out-of-sample prices are stored for the paper stage.

    python -m us.model --out-key us/model_report.json
    python -m us.model --targets local.parquet --years 2024-2026 --rounds 200      # a quick local run
    python -m us.model --thoroughbred-only --out-key us/model_report_tb.json       # ledger us-bsp-model-tb-1205

--thoroughbred-only (off by default) passes the targets through us/breed.py before anything else reads them: the
harness and quarter-horse rows Betfair marks in the track name are dropped, and each track takes one name. The
stored targets are not changed, and the stored baseline (us/model_report.json) is never written with the flag on.

The date-split read (ledger us-m2-2026-1205; the HRN archive holds 2026-02-06 onward only, so a year-by-year walk
gives M2 no fitted row with a morning line): M0 and M2 = M0 plus the morning-line features are each fitted once on
every runner before --fit-until and price the markets from that day to --score-until. They are scored on the
HRN-covered runners (--hrn-rows-only: the markets in which every runner with a BSP has a line) against each other
and against the morning line alone, on the p_norm-weighted error of log chance with paired whole-race bootstraps
(``split_scores``). Rows after --score-until are dropped before any feature is built. On the S3 targets the mode
runs only as a registered read (--read-tag: us/benter.py's read_guard and read-once check, the dates and rounds
taken from the registration's spec), and writes nothing to S3.

    python -m us.model --read-tag us-m2-2026-1205 --split-name-clashes --hrn-rows-only     # the registered read, once
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from au.features import leak_check
from au.model import _race_boot, walk_forward
from au.model import score as _au_score
from us import config, leakcheck

log = logging.getLogger(__name__)
COMMISSION = config.COMMISSION_US
THRESHOLDS = (0.0, 0.05, 0.10, 0.20)
EARLY_FORBIDDEN = {"ppwap", "ppmax", "ppmin", "ipmax", "ipmin", "pp_vol", "ip_vol"}   # after the morning
#: the columns of the stored out-of-sample prices (<out-key>_oos.parquet), those a run holds. The last five were
#: added on 4 Dec 2026 for the scorecard (us/score.py), so it need not rebuild them: the race's family, the field
#: (runners with a BSP), the horse's earlier runs and days since the last, and the money matched before the off.
#: pp_vol is today's market: stored beside the price as a weight for scoring, never a feature (au.features.FORBIDDEN).
#: track_betfair is held only by a --thoroughbred-only run: Betfair's own spelling beside the canonical 'track'.
OOS_COLUMNS = ["market_id", "selection_id", "meeting_date", "off_uk", "track", "horse", "bsp", "won", "p_norm",
               "p_m0", "p_m1", "p_m2", "race_family", "field", "h_n", "h_days", "pp_vol", "track_betfair"]
#: the report and prices the ledger's us-bsp-model-1202 read, rewritten by the Monday run: the stored baseline
BASELINE_OUT_KEY = "us/model_report.json"


#: the priced rows a date-split read writes to its run's artifact (--oos-out; never to S3)
SPLIT_COLUMNS = ["market_id", "selection_id", "meeting_date", "off_uk", "track", "race_no", "horse", "bsp", "won",
                 "p_norm", "p_m0", "p_m2", "ml_lp", "hrn_slug", "field"]


def score(res: pd.DataFrame) -> dict:
    """au.model.score, unchanged, with its value-at-the-BSP block charged at the US rate (us.config.COMMISSION_US)
    in place of au/model.py's own 2%. au/ is not edited: its module constant is set for the length of the call and
    put back, and the rate used is written into the result. The error, log-loss and blend figures do not use it."""
    import au.model as aum
    was = aum.COMMISSION
    aum.COMMISSION = COMMISSION
    try:
        out = _au_score(res)
    finally:
        aum.COMMISSION = was
    out["value_at_bsp_commission"] = COMMISSION
    return out


def early_features(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The morning market, known before the off: the runner's MORNINGWAP chance normalised over the runners priced
    in the morning, its rank and centre in the race, the morning money and how much of the field had a price."""
    d = d.copy()
    w = pd.to_numeric(d.get("morningwap"), errors="coerce")
    ok = w > 1
    inv = pd.Series(np.where(ok, 1.0 / w.where(ok), np.nan), index=d.index)
    m = d["market_id"]
    d["e_book"] = inv.groupby(m).transform("sum")
    d["e_p"] = inv / d["e_book"].replace(0, np.nan)
    d["e_lp"] = np.log(d["e_p"])
    d["e_raw_lp"] = np.log(inv)
    d["e_vol"] = np.log1p(pd.to_numeric(d.get("morningtradedvol"), errors="coerce").fillna(0))
    d["e_share"] = ok.groupby(m).transform("mean")
    d["e_rank"] = d.groupby("market_id")["e_lp"].rank(ascending=False, pct=True)
    d["e_c_lp"] = d["e_lp"] - d.groupby("market_id")["e_lp"].transform("mean")
    d["e_vs_hist"] = d["e_lp"] - d["h_mean3_lp"]
    feats = ["e_lp", "e_raw_lp", "e_vol", "e_share", "e_rank", "e_c_lp", "e_vs_hist", "e_book"]
    assert not EARLY_FORBIDDEN & set(feats)
    return d, feats


def early_trade(res: pd.DataFrame) -> dict:
    """Back and lay at the MORNINGWAP on the model's view, by threshold: CLV and profit, by year and pooled."""
    r = res[(res["morningwap"] > 1) & (res["bsp"] > 1)].copy()
    q = 1.0 / r["morningwap"]
    out = {"runners_with_morning_price": int(len(r)),
           "share_of_runners": round(float(len(r) / max(len(res), 1)), 4),
           "morning_vol_median": round(float(r["morningtradedvol"].median()), 2)}
    won = r["won"] == 1
    r["back_ret"] = np.where(won, (r["morningwap"] - 1) * (1 - COMMISSION), -1.0)
    r["lay_ret"] = np.where(won, -(r["morningwap"] - 1), 1 - COMMISSION)
    r["back_clv"] = r["morningwap"] / r["bsp"] - 1
    r["lay_clv"] = r["bsp"] / r["morningwap"] - 1
    last2 = sorted(r["year"].unique())[-2:]

    def line(s: pd.DataFrame, side: str) -> dict:
        if len(s) < 50:
            return {"bets": int(len(s))}
        lo, hi = _race_boot(s, f"{side}_ret")
        clo, chi = _race_boot(s, f"{side}_clv")
        return {"bets": int(len(s)), "races": int(s["market_id"].nunique()),
                "roi_pct": round(100 * float(s[f"{side}_ret"].mean()), 2), "ci90_pct": [round(100 * lo, 2), round(100 * hi, 2)],
                "clv_pct": round(100 * float(s[f"{side}_clv"].mean()), 2), "clv_ci90_pct": [round(100 * clo, 2), round(100 * chi, 2)],
                "median_morningwap": round(float(s["morningwap"].median()), 2),
                "median_morning_vol": round(float(s["morningtradedvol"].median()), 2)}

    out["every_runner_backed"] = line(r, "back")
    for model in ("m0", "m1"):
        p = r[f"p_{model}"]
        for t in THRESHOLDS:
            b, l = r[p > q * (1 + t)], r[p < q * (1 - t)]
            key = f"{model}_t{int(t * 100):02d}"
            out[key] = {"back": line(b, "back"), "lay": line(l, "lay"),
                        "back_last2": line(b[b["year"].isin(last2)], "back"),
                        "lay_last2": line(l[l["year"].isin(last2)], "lay"),
                        "back_by_year": {int(y): round(100 * float(g["back_ret"].mean()), 2)
                                         for y, g in b.groupby("year") if len(g) >= 50}}
    return out


def fit_split(d: pd.DataFrame, feats: list[str], fit_until: str, lo: str, hi: str, rounds: int) -> tuple[pd.DataFrame, dict]:
    """One fit on every runner with a meeting date before ``fit_until``; every runner of the markets dated lo..hi
    priced, each chance normalised within its market (au.model.walk_forward's fit and pricing, with a date in
    place of a year). Returns the priced rows (p_model) and the fit's counts and gain shares."""
    import lightgbm as lgb

    from au.model import PARAMS, _logit, _norm_within
    if lo < fit_until:
        raise ValueError(f"the scored dates start {lo}, before the fit ends {fit_until}")
    d = d[d["p_norm"].notna()]
    day = d["meeting_date"].astype(str)
    tr, te = d[day < fit_until], d[(day >= lo) & (day <= hi)].copy()
    if tr.empty or te.empty:
        raise ValueError(f"no rows to fit ({len(tr)}) or to price ({len(te)})")
    booster = lgb.train(PARAMS, lgb.Dataset(tr[feats].astype("float32"), _logit(tr["p_norm"].to_numpy())),
                        num_boost_round=rounds)
    raw = 1.0 / (1.0 + np.exp(-booster.predict(te[feats].astype("float32"))))
    te["p_model"] = _norm_within(te["market_id"], raw)
    gain = pd.Series(booster.feature_importance("gain"), index=feats, dtype=float)
    share = gain / gain.sum() if gain.sum() > 0 else gain
    tday = tr["meeting_date"].astype(str)
    info = {"fit_rows": int(len(tr)), "fit_dates": [tday.min(), tday.max()], "priced_rows": int(len(te)),
            "priced_races": int(te["market_id"].nunique()), "features": len(feats), "rounds": int(rounds),
            "gain_share_top15": share.sort_values(ascending=False).head(15).round(4).to_dict(),
            "gain_share": share.round(6).to_dict()}
    return te, info


def split_scores(res: pd.DataFrame, min_races: int = 0) -> dict:
    """M2 against M0 and the morning line alone on the HRN-covered runners of ``res`` (one row a priced runner:
    market_id, bsp, won, p_norm, p_m0, p_m2, ml_lp). A market is covered when every one of its runners has an ml_lp;
    the line alone is exp(ml_lp) renormalised over those runners. The primary measure is the p_norm-weighted mean
    of |log p - log p_norm|: in whole races the weights sum to one a race, so it is the mean over races of
    sum p_norm x |error|, and the paired difference is resampled by whole races (au.model._race_boot)."""
    from us.lay_study import BANDS
    r = res.copy()
    n_all = int(r["market_id"].nunique())
    whole = r["ml_lp"].notna().groupby(r["market_id"]).transform("all")
    r = r[whole].copy()
    out = {"priced_races": n_all, "priced_runners": int(len(res)), "races": int(r["market_id"].nunique()),
           "runners": int(len(r)), "races_left_out_a_runner_without_a_line": n_all - int(r["market_id"].nunique()),
           "min_score_races": int(min_races), "bootstrap": {"n": 1000, "seed": 7, "unit": "whole races"}}
    if r.empty:
        out["verdict"] = "no data found: no covered race in the scored dates"
        return out
    r["p_ml"] = np.exp(r["ml_lp"])
    r["p_ml"] = r["p_ml"] / r.groupby("market_id")["p_ml"].transform("sum")
    names = {"m2": "p_m2", "m0": "p_m0", "ml": "p_ml"}
    lb = np.log(r["p_norm"])
    for k, c in names.items():
        r[f"err_{k}"] = np.abs(np.log(r[c]) - lb)
        r[f"werr_{k}"] = r["p_norm"] * r[f"err_{k}"]
    race = r.groupby("market_id")[[f"werr_{k}" for k in names]].sum().reset_index()
    out["weights_sum_to_one_a_race"] = bool(np.allclose(r.groupby("market_id")["p_norm"].sum(), 1.0, atol=1e-9))

    def pair(frame: pd.DataFrame, a: str, b: str, pre: str) -> dict:
        v = frame.assign(_d=frame[f"{pre}_{a}"] - frame[f"{pre}_{b}"])
        lo, hi = _race_boot(v, "_d")
        return {"diff": round(float(v["_d"].mean()), 5), "ci90": [round(lo, 5), round(hi, 5)]}

    out["primary_weighted_mae_log"] = {k: round(float(race[f"werr_{k}"].mean()), 5) for k in names}
    out["primary_paired"] = {"m2_minus_m0": pair(race, "m2", "m0", "werr"), "m2_minus_ml": pair(race, "m2", "ml", "werr"),
                             "ml_minus_m0": pair(race, "ml", "m0", "werr")}
    out["unweighted_mae_log"] = {k: round(float(r[f"err_{k}"].mean()), 5) for k in names}
    out["unweighted_paired"] = {"m2_minus_m0": pair(r, "m2", "m0", "err"), "m2_minus_ml": pair(r, "m2", "ml", "err"),
                                "ml_minus_m0": pair(r, "ml", "m0", "err")}
    r["band"] = pd.cut(r["bsp"], BANDS, right=False).astype(str)
    order = [str(x) for x in pd.cut(pd.Series(BANDS[:-1]), BANDS, right=False)]
    w = r["p_norm"]
    out["by_bsp_band"] = {b: {"runners": int((r["band"] == b).sum()),
                              **{f"mae_w_{k}": round(float((w * r[f"err_{k}"])[r["band"] == b].sum() / w[r["band"] == b].sum()), 4)
                                 for k in names},
                              **{f"mae_{k}": round(float(r.loc[r["band"] == b, f"err_{k}"].mean()), 4) for k in names}}
                          for b in order if (r["band"] == b).any()}
    one = (r["won"] == 1).astype(int).groupby(r["market_id"]).transform("sum") == 1
    win = r[one & (r["won"] == 1)]
    out["winners_logloss"] = {"races": int(len(win)), "bsp": round(float(-np.log(win["p_norm"]).mean()), 5),
                              **{k: round(float(-np.log(win[c]).mean()), 5) for k, c in names.items()}} if len(win) else None
    a, b = out["primary_paired"]["m2_minus_m0"], out["primary_paired"]["m2_minus_ml"]
    if out["races"] < min_races:
        out["verdict"] = "underpowered"
    elif a["ci90"][1] < 0 and b["ci90"][1] < 0:
        out["verdict"] = "pass"
    else:
        out["verdict"] = "fail"
    return out


def split_spec(tag: str, ledger: str) -> dict:
    """The registered spec of a date-split read, or SystemExit: off a manual first-attempt dispatch on Actions
    (us.benter.read_guard), not registered, already read, or a registration without the spec."""
    from us import benter
    benter.read_guard()
    reg, results = benter.registration(tag, ledger)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{tag}: the ledger already holds its result: a registered read is read once")
    spec = reg.get("spec")
    if not isinstance(spec, dict) or not {"fit_until", "score", "rounds", "leak_days", "min_score_races"} <= set(spec):
        raise SystemExit(f"{tag}: the registration carries no spec (fit_until, score, rounds, leak_days, min_score_races)")
    return spec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--years", default="2018-2026", help="test years")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--leak-days", default="2019-06-15,2023-03-04,2026-09-12")
    ap.add_argument("--out-key", help="store the report and the out-of-sample prices under sources/")
    ap.add_argument("--morning", action="store_true",
                    help="also fit M1 on MORNINGWAP (void for the US: ledger us-morningwap-check-1202)")
    ap.add_argument("--hrn-years", default="",
                    help="fit M2 (M0 plus HRN's morning line, us/hrn_join.py) and test it on these years, e.g. 2025-2026")
    ap.add_argument("--split-name-clashes", action="store_true",
                    help="give the second and later rows of a name on a day their own history, so none reads a "
                         "same-day row (us/leakcheck.py; off by default: it moves M0's figures)")
    ap.add_argument("--categories", default="",
                    help="a stored category file (a key under sources/, or a local path) to take the track and "
                         "family codes from, in place of codes re-made on this table")
    ap.add_argument("--fit-until", default="", help="the date-split read: fit M0 and M2 once on every runner before "
                                                    "this date (YYYY-MM-DD) and price from it to --score-until")
    ap.add_argument("--score-until", default="", help="the last scored date; later rows are dropped before any feature")
    ap.add_argument("--hrn-rows-only", action="store_true",
                    help="score the HRN-covered runners only (the date-split read needs it)")
    ap.add_argument("--read-tag", default="", help="the ledger tag of a registered date-split read: its dates, rounds "
                                                   "and leak days are taken from the registration")
    ap.add_argument("--ledger", default="", help="the ledger file --read-tag is looked up in")
    ap.add_argument("--hrn-db", default="", help="a local HRN database in place of the S3 copy")
    ap.add_argument("--oos-out", default="", help="write the date-split read's priced rows to this local parquet")
    ap.add_argument("--thoroughbred-only", action="store_true",
                    help="drop the harness and quarter-horse rows and give each track one name (us/breed.py) before "
                         "the features are built; off by default, so the stored baseline run is as it was")
    args = ap.parse_args(argv)
    if args.thoroughbred_only and args.hrn_years:
        # us/hrn_track_map.csv is keyed on Betfair's own spelling, and M2's one read is registered without the filter
        raise SystemExit("--thoroughbred-only is not run with --hrn-years: M2 joins on Betfair's own track spelling")
    if args.thoroughbred_only and args.out_key == BASELINE_OUT_KEY:
        raise SystemExit(f"--thoroughbred-only does not write {BASELINE_OUT_KEY}: that is the stored baseline; "
                         "give another --out-key")
    if args.thoroughbred_only and (args.fit_until or args.score_until or args.read_tag):
        raise SystemExit("--thoroughbred-only is not run with the date-split read: it is registered without the filter")
    split = bool(args.fit_until or args.score_until or args.read_tag)
    spec = None
    if split:
        if args.hrn_years or args.morning or args.out_key:
            raise SystemExit("the date-split read runs alone: no --hrn-years, --morning or --out-key with it")
        if not args.split_name_clashes:
            raise SystemExit("the date-split read needs --split-name-clashes: M2 is not fitted or scored without it")
        if not args.hrn_rows_only:
            raise SystemExit("the date-split read needs --hrn-rows-only: it is scored on the HRN-covered runners")
        if args.read_tag:                                        # before anything is loaded
            from us.benter import LEDGER
            spec = split_spec(args.read_tag, args.ledger or str(LEDGER))
            for flag, want in (("fit_until", spec["fit_until"]), ("score_until", spec["score"][1])):
                if getattr(args, flag) and getattr(args, flag) != want:
                    raise SystemExit(f"--{flag.replace('_', '-')} {getattr(args, flag)} is not the registered {want}")
            if spec["score"][0] != spec["fit_until"] or not spec.get("hrn_rows_only") or not spec.get("split_name_clashes"):
                raise SystemExit(f"{args.read_tag}: the spec is not one this mode runs")
            args.fit_until, args.score_until = spec["fit_until"], spec["score"][1]
            args.rounds, args.leak_days = int(spec["rounds"]), ",".join(spec["leak_days"])
        elif args.targets == "s3":
            raise SystemExit("on the S3 targets the date-split read runs only with --read-tag (a registered read)")
        if not (args.fit_until and args.score_until and args.fit_until <= args.score_until):
            raise SystemExit("the date-split read needs --fit-until and --score-until, in that order")
    if args.hrn_years and not args.split_name_clashes:
        # ledger us-bsp-m2-hrn-1202 (amendment of 4 Dec 2026): M2 is read with no row reading a same-day row
        raise SystemExit("--hrn-years needs --split-name-clashes: M2 is not fitted or scored without it")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store
    store = Store()
    t_all = store.get_parquet(config.TARGETS_KEY) if args.targets == "s3" else pd.read_parquet(args.targets)
    if split:                                       # nothing after the last scored date is read: the next hold-out
        t_all = t_all[t_all["meeting_date"].astype(str) <= args.score_until]
    filtered = None
    if args.thoroughbred_only:
        from us import breed
        t_all, filtered = breed.apply(t_all)           # before any feature: the rows dropped, by reason, in the report
        log.info("thoroughbred only: %d rows in, %d out, dropped %s", filtered["rows_in"], filtered["rows_out"], filtered["dropped"])
    t = t_all[t_all["bsp"] > 1].copy()              # a runner with no BSP (a non-runner) is no target
    rep = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "targets_rows": int(len(t)),
           "targets_dates": [str(t["meeting_date"].min()), str(t["meeting_date"].max())],
           "morningwap_by_year": {str(y): round(float((g["morningwap"] > 1).mean()), 4) if "morningwap" in g else None
                                  for y, g in t.groupby(t["meeting_date"].str[:4])}}
    if filtered is not None:
        rep["thoroughbred_only"] = filtered
    # same-day name clashes (US review item 18): counted over the whole table on every run
    rep["same_day_name_clashes"] = {"targets_table": leakcheck.clash_count(t_all),
                                    "rows_with_a_bsp": leakcheck.clash_count(t)}
    cats = None
    if args.categories:
        from pathlib import Path
        raw_cats = Path(args.categories).read_bytes() if Path(args.categories).exists() else store.get(args.categories)
        if not raw_cats:
            raise SystemExit(f"no category file at {args.categories}")
        cats = json.loads(raw_cats)["categories"]
    hrn_raw = None
    if args.hrn_years or split:
        import tempfile
        from pathlib import Path

        from us.hrn_join import HRN_FEATURES, declared, fetch_db, join, read_entries
        if args.hrn_db:
            hrn_raw = read_entries(args.hrn_db)
        else:
            path = tempfile.mkstemp(suffix=".sqlite")[1]
            if fetch_db(path):
                hrn_raw = read_entries(path)
            Path(path).unlink(missing_ok=True)
        if split and hrn_raw is None:
            raise SystemExit("no HRN data found in S3: the date-split read cannot run")
        if split:
            hrn_raw = hrn_raw[hrn_raw["race_date"].astype(str) <= args.score_until]
    held = set(t["meeting_date"].astype(str))
    days = [x for x in args.leak_days.split(",") if x in held]
    rep["leak_check"] = leak_check(t, days) if days else "no leak days in the data"
    if days and not all(v.get("ok") for v in rep["leak_check"].values()):
        print(json.dumps(rep, indent=1, default=str))
        raise SystemExit("leak check failed: a feature read the future")
    # the US check: the day's BSPs, results and (for M2) HRN scratch marks and printed lines scrambled; the features must not move
    rep["leak_check_us"] = (leakcheck.leak_check(t, days, hrn_raw, split_clashes=args.split_name_clashes, categories=cats)
                            if days else "no leak days in the data")
    if days and not all(v.get("ok") for v in rep["leak_check_us"].values()):
        print(json.dumps(rep, indent=1, default=str))
        raise SystemExit("US leak check failed: a feature moved when the day was scrambled, outside a name clash")
    d, f0, built = leakcheck.build(t, split_clashes=args.split_name_clashes, categories=cats)
    rep["features_built"] = {k: v for k, v in built.items() if k != "categories"}
    rep["categories_counts"] = {k: len(v) for k, v in built["categories"].items()}
    rep["features_m0"] = f0
    rep["params_rounds"] = args.rounds
    if split:
        d, rep["hrn_join"] = join(d, declared(hrn_raw))
        fh = [c for c in HRN_FEATURES if c in d]
        lo_d, hi_d = args.fit_until, args.score_until
        rep["read"] = {"tag": args.read_tag or None, "spec": spec, "fit_until": lo_d, "scored_dates": [lo_d, hi_d],
                       "features_m2_extra": fh,
                       "fit_rows_with_a_line": int(d.loc[d["meeting_date"].astype(str) < lo_d, "ml_lp"].notna().sum())}
        r0, rep["read"]["m0_fit"] = fit_split(d, f0, lo_d, lo_d, hi_d, args.rounds)
        r2, rep["read"]["m2_fit"] = fit_split(d, f0 + fh, lo_d, lo_d, hi_d, args.rounds)
        k = ["market_id", "selection_id"]
        res = r0.rename(columns={"p_model": "p_m0"}).merge(r2[k + ["p_model"]].rename(columns={"p_model": "p_m2"}),
                                                           on=k, how="inner")
        gain = rep["read"]["m2_fit"].pop("gain_share")
        rep["read"]["m0_fit"].pop("gain_share")
        rep["read"]["m2_gain_share_on_the_line_features"] = round(float(sum(gain.get(c, 0.0) for c in fh)), 4)
        rep["read"]["m0_on_every_priced_runner"] = {
            "runners": int(len(res)), "races": int(res["market_id"].nunique()),
            "mae_log": round(float(np.abs(np.log(res["p_m0"]) - np.log(res["p_norm"])).mean()), 4),
            "mae_log_m2": round(float(np.abs(np.log(res["p_m2"]) - np.log(res["p_norm"])).mean()), 4)}
        rep["read"]["scores"] = split_scores(res, int(spec["min_score_races"]) if spec else 0)
        if args.oos_out:
            keep = [c for c in SPLIT_COLUMNS if c in res]
            res[keep].to_parquet(args.oos_out, index=False)
            rep["read"]["oos_rows_written"] = int(len(res))
        print(json.dumps(rep, indent=1, default=str))
        return 0
    lo, hi = (int(x) for x in args.years.split("-"))
    years = list(range(lo, hi + 1))
    r0 = walk_forward(d, f0, years, args.rounds)
    rep["score_m0"] = score(r0)
    res = r0.rename(columns={"p_model": "p_m0"})
    if args.morning:
        d, fe = early_features(d)
        r1 = walk_forward(d, f0 + fe, years, args.rounds)
        rep["features_m1_extra"], rep["score_m1"] = fe, score(r1)
        res = res.merge(r1[["market_id", "selection_id", "p_model"]].rename(columns={"p_model": "p_m1"}),
                        on=["market_id", "selection_id"], how="left")
        rep["early_trade_void"] = early_trade(res.assign(morningwap=d.set_index(["market_id", "selection_id"])
                                                         .reindex(res.set_index(["market_id", "selection_id"]).index)
                                                         ["morningwap"].to_numpy()))
    if args.hrn_years:
        if hrn_raw is None:
            rep["m2"] = "no HRN data found in S3"
        else:
            d, rep["hrn_join"] = join(d, declared(hrn_raw))
            fh = [c for c in HRN_FEATURES if c in d]
            a, b = (int(x) for x in args.hrn_years.split("-"))
            r2 = walk_forward(d, f0 + fh, list(range(a, b + 1)), args.rounds)
            rep["features_m2_extra"], rep["score_m2"] = fh, score(r2)
            k = ["market_id", "selection_id"]
            both = r2[k + ["p_model", "p_norm", "ml_lp", "year"]].merge(res[k + ["p_m0"]], on=k, how="inner")
            m = both[both["ml_lp"].notna()].copy()
            m["p_ml"] = np.exp(m["ml_lp"])
            for c in ("p_model", "p_m0", "p_ml"):
                m[f"err_{c}"] = np.abs(np.log(m[c]) - np.log(m["p_norm"]))
            rep["m2_on_hrn_rows"] = {int(y): {"runners": int(len(g)), "mae_log_morning_line": round(float(g["err_p_ml"].mean()), 4),
                                              "mae_log_m0": round(float(g["err_p_m0"].mean()), 4),
                                              "mae_log_m2": round(float(g["err_p_model"].mean()), 4)}
                                     for y, g in m.groupby("year")}
            res = res.merge(r2[k + ["p_model"]].rename(columns={"p_model": "p_m2"}), on=k, how="left")
    if args.out_key:
        store.put(args.out_key, json.dumps(rep, indent=1, default=str).encode())
        store.put_parquet(args.out_key.replace(".json", "_oos.parquet"), res[[c for c in OOS_COLUMNS if c in res]])
        # the track and family lists behind this run's integer codes, for a live scorer (us/leakcheck.py
        # apply_categories; US review item 21)
        cat_key = args.out_key.replace(".json", "_categories.json")
        store.put(cat_key, json.dumps({"built_at": rep["built_at"], "targets_dates": rep["targets_dates"],
                                       "code_columns": leakcheck.CODE_COLUMNS, "categories": built["categories"]},
                                      indent=1).encode())
        rep["written"] = [store.where(args.out_key), store.where(args.out_key.replace(".json", "_oos.parquet")),
                          store.where(cat_key)]
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
