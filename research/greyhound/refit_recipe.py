"""The monthly refit's recipe on history (the owner, 17 Dec 2026: "make all changes", after the review of the monthly
refit; ledger greyhound-refit-recipe-1217).

The monthly refit (research/greyhound/sp_offset_challenger.py ``refit``, through sp_offset_forward ``freeze_fit``)
trains on the fit days before the 90th percentile of its days; the last tenth (about 230 days) is used only to stop the
trees early and to set the lay cuts. Each month's model therefore trains only to about 7.5 months before its fit date,
while the cadence study (research/greyhound/refit_cadence.py, greyhound-refit-cadence-1207) found recency worth
+0.00041 a race. This study tests the fix on the cadence study's windows (every month from January 2024 to November
2026, each refitted on every race before its first day, the mean of the same five seeds, the same rows and features):

- **current**: the recipe as it runs (sp_offset ``fit``: early-stopped on the last tenth of the fit days), its
  lay_bottom10 cut read off the early-stopping days (as ``freeze_fit``);
- **full**: the same early stop, for its rounds only; then each seed fitted again on ALL the fit days at
  round(best_iteration x 1.1) rounds (half up, at least 1), with no early stop; its lay_bottom10 cut the 10th
  percentile of the centred residuals the previous month's full model gave on the month just ended (that model's
  out-of-sample scores), the current early-stop cut only where no previous month's scores exist (counted).

Every race is scored on the winner's log-loss under the BSP and under each recipe. The rule ``full_beats_current``:
the current recipe's loss less the full recipe's (full minus current gain over the BSP) a race, pooled, its 90%
interval from 10,000 bootstrap draws of the days (seed 0); a pass only if the lower bound is above zero. Beside it,
not in the gate: each recipe's lay_bottom10 at the win SP (a lay risking 1, netted by race, 2% off a race's gain:
research/greyhound/sp_lay_review.py ``settle``) and the picks' A/E against the BSP's chance
(research/greyhound/sp_lay_calibration.py ``ae``).

A job reads half a year (``--year``, ``--half``) and fits one warm-up month before it (its scores give the first
month's full cut); it writes ``races_<part>.parquet``, ``runners_<part>.parquet`` and ``cuts_<part>.json``.
``--collect`` reads every part and writes the report. Read-only on S3 (the fast-loop cache), no Betfair key.

    python -m research.greyhound.refit_recipe --year 2024 --half 1 --out out/recipe
    python -m research.greyhound.refit_recipe --collect out/recipe --out out/recipe
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import refit_cadence as rc

log = logging.getLogger(__name__)

TAG = "greyhound-refit-recipe-1217"
SEEDS = rc.SEEDS                      # the cadence study's five
GROWTH = 1.1                          # the full fit's rounds: the early stop's best iteration x this
LAY_RULE, LAY_Q = "lay_bottom10", 0.10
COMM = 0.02                           # greyhound/costs.py COMMISSION
BOOT_N, BOOT_SEED = 10_000, 0


# --------------------------------------------------------------------------------------------------------------------
# The pure parts
# --------------------------------------------------------------------------------------------------------------------

def full_rounds(best_iteration) -> int:
    """The full fit's rounds: round(best_iteration x 1.1), half up, at least 1."""
    return max(1, int(np.floor(float(best_iteration or 0) * GROWTH + 0.5)))


def prev_month(month: str) -> str:
    return str(pd.Period(month, freq="M") - 1)


def part_months(year: int, half: int, last_month: str = rc.LAST_MONTH) -> list[tuple[str, str]]:
    """The half year's months as (first day, last day): January-June (1) or July-December (2), none after
    ``last_month``."""
    return [m for m in rc.months(year, last_month) if (int(m[0][5:7]) <= 6) == (half == 1)]


def centre(v: np.ndarray, race: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v - pd.Series(v).groupby(np.asarray(race)).transform("mean").to_numpy()


def lay_cuts(months: list[str], scores: dict[str, np.ndarray], es_cuts: dict[str, float], q: float = LAY_Q) -> dict:
    """Each month's full-recipe lay cut: the ``q`` quantile of the centred residuals the previous month's model gave on
    the previous month (``scores``: month -> those residuals), or the month's own early-stop cut where the previous
    month has none. Returns month -> {"cut", "source"}."""
    out = {}
    for m in months:
        prev = scores.get(prev_month(m))
        if prev is not None and len(prev):
            out[m] = {"cut": float(np.quantile(np.asarray(prev, float), q)), "source": "previous_month"}
        else:
            out[m] = {"cut": float(es_cuts[m]), "source": "early_stop_fallback"}
    return out


def day_bootstrap(day, num, den=None, n: int = BOOT_N, seed: int = BOOT_SEED, chunk: int = 1000) -> dict:
    """sum(num) / sum(den) and its 90% interval from ``n`` draws of the days with replacement (5th and 95th
    percentiles)."""
    num = np.asarray(num, float)
    den = np.ones(len(num)) if den is None else np.asarray(den, float)
    g = pd.DataFrame({"d": np.asarray(day), "n": num, "e": den}).groupby("d").sum()
    G = len(g)
    if G < 1 or g.e.sum() <= 0:
        return {"days": int(G), "ratio": None, "lo": None, "hi": None}
    N, E = g.n.to_numpy(), g.e.to_numpy()
    ratio = float(N.sum() / E.sum())
    if G < 2:
        return {"days": 1, "ratio": ratio, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    draws = []
    for k in range(0, n, chunk):
        idx = rng.integers(0, G, size=(min(chunk, n - k), G))
        e = E[idx].sum(axis=1)
        draws.append(np.where(e > 0, N[idx].sum(axis=1) / np.where(e > 0, e, 1.0), np.nan))
    b = np.concatenate(draws)
    lo, hi = np.nanpercentile(b, [5, 95])
    return {"days": int(G), "ratio": ratio, "lo": float(lo), "hi": float(hi)}


def paired(r: pd.DataFrame) -> dict:
    """The full recipe's gain over the current a race (current loss less full loss), each recipe's gain over the BSP,
    their 90% intervals by day bootstrap, and the rule."""
    if not len(r):
        return {"note": "no data found"}
    f = lambda v: None if v is None else round(float(v), 6)
    out = {"races": int(len(r)), "days": int(r.day.nunique()), "from": str(r.day.min()), "to": str(r.day.max())}
    for name, v in (("current_over_bsp", r.ll_bsp - r.ll_current), ("full_over_bsp", r.ll_bsp - r.ll_full),
                    ("full_over_current", r.ll_current - r.ll_full)):
        b = day_bootstrap(r.day.to_numpy(), v.to_numpy(float))
        out[name] = {"gain": f(b["ratio"]), "90%": [f(b["lo"]), f(b["hi"])]}
    return out


def lay_reading(runners: pd.DataFrame, cuts: dict, arm: str, comm: float = COMM) -> dict:
    """``arm``'s lay_bottom10 at the win SP: the runners whose centred residual ``s_<arm>`` is at or under the month's
    cut (``cuts``: month -> {arm: cut}), with an SP; return on liability with its 90% by day bootstrap, and the A/E of
    the picks against the BSP's chance ``p``."""
    from research.greyhound.sp_lay_calibration import ae
    from research.greyhound.sp_lay_review import settle
    cut = runners.month.map(lambda m: (cuts.get(m) or {}).get(arm, np.nan)).to_numpy(float)
    b = runners[(runners[f"s_{arm}"].to_numpy(float) <= cut) & (runners.bsp.to_numpy(float) > 1)]
    if not len(b):
        return {"lays": 0, "note": "no data found"}
    pr = settle(b, "win", comm)
    bs = day_bootstrap(pr.day.to_numpy(), pr.net.to_numpy(float), pr.risk.to_numpy(float))
    pc = lambda v: None if v is None else round(100 * v, 3)
    a = ae(b.day, b.won, b.p)
    return {"lays": int(len(b)), "races": int(len(pr)), "days": bs["days"], "net": round(float(pr.net.sum()), 2),
            "roi_%": pc(bs["ratio"]), "roi_90%": [pc(bs["lo"]), pc(bs["hi"])], "mean_bsp": round(float(b.bsp.mean()), 2),
            "ae": {k: a.get(k) for k in ("n", "A", "E", "ae", "lo", "hi", "z")}}


# --------------------------------------------------------------------------------------------------------------------
# The fits
# --------------------------------------------------------------------------------------------------------------------

def prepare(d: pd.DataFrame, feats: list[str]) -> dict:
    """The arrays every fold reads, built once a job (rows: wholly priced races grouped by race in time order)."""
    return {"day": d.day.to_numpy(), "race": pd.factorize(d.race_id)[0], "race_id": d.race_id.to_numpy(),
            "won": d.won.to_numpy(float), "bsp": d.bsp.to_numpy(float), "p": d.bsp_p_norm.to_numpy(float),
            "base": np.log(np.clip(d.bsp_p_norm.to_numpy(float), 1e-9, 1.0)),
            "A": d[feats].to_numpy(np.float32, na_value=np.nan)}


def fit_fixed(X, won, race, base, rounds: int, params: dict):
    """The residual softmax (sp_offset ``fit``) fitted for a fixed number of rounds, no early stop."""
    import lightgbm as lgb
    from greyhound.model import race_objective
    fobj, _ = race_objective(race, won)
    return lgb.train(dict(params, objective=fobj, metric="None"), lgb.Dataset(X, won, init_score=base), int(rounds))


def fold(P: dict, test_from: str, test_to: str, seeds=SEEDS) -> dict:
    """One month under both recipes: per race the winner's loss under the BSP, the current and the full recipe; per
    runner the centred residual of each; the current recipe's early-stop cut; the rounds."""
    from research.greyhound import sp_offset as so
    day, race, won, base, A = P["day"], P["race"], P["won"], P["base"], P["A"]
    fit_i = np.flatnonzero(day < test_from)
    te_i = np.flatnonzero((day >= test_from) & (day <= test_to))
    if not len(fit_i) or not len(te_i):
        return {"note": "no data found: no fit or test rows", "test": [test_from, test_to]}
    days = np.unique(day[fit_i])
    cut = days[int(len(days) * 0.9)]                               # as sp_offset run_fold and freeze_fit
    tr_i, es_i = fit_i[day[fit_i] < cut], fit_i[day[fit_i] >= cut]
    params = [dict(so.PARAMS, seed=int(sd)) for sd in seeds]
    Xtr, Xes = A[tr_i], A[es_i]
    current = [so.fit(Xtr, won[tr_i], race[tr_i], base[tr_i], Xes, won[es_i], race[es_i], base[es_i], params=p)
               for p in params]
    del Xtr
    s_es = centre(np.mean([m.predict(Xes, num_iteration=m.best_iteration, raw_score=True) for m in current], axis=0),
                  race[es_i])
    del Xes
    es_cut = float(np.quantile(s_es, LAY_Q))
    best = [int(m.best_iteration or 0) for m in current]
    Xte = A[te_i]
    f_cur = np.mean([m.predict(Xte, num_iteration=m.best_iteration, raw_score=True) for m in current], axis=0)
    del current
    Xfit = A[fit_i]
    rounds = [full_rounds(b) for b in best]
    full = [fit_fixed(Xfit, won[fit_i], race[fit_i], base[fit_i], r, p) for r, p in zip(rounds, params)]
    del Xfit
    f_full = np.mean([m.predict(Xte, raw_score=True) for m in full], axis=0)
    rt, wt = race[te_i], won[te_i]
    rcode, ll_c = so.race_ll(base[te_i] + f_cur, wt, rt)
    _, ll_f = so.race_ll(base[te_i] + f_full, wt, rt)
    _, ll_b = so.race_ll(base[te_i], wt, rt)
    first = pd.Series(day[te_i]).groupby(rt).first()
    per_race = pd.DataFrame({"race_id": pd.Series(P["race_id"][te_i]).groupby(rt).first().reindex(rcode).to_numpy(),
                             "day": first.reindex(rcode).to_numpy(), "ll_bsp": ll_b, "ll_current": ll_c, "ll_full": ll_f})
    runners = pd.DataFrame({"day": day[te_i], "race_id": P["race_id"][te_i], "won": wt, "bsp": P["bsp"][te_i],
                            "p": P["p"][te_i], "s_current": centre(f_cur, rt), "s_full": centre(f_full, rt)})
    return {"test": [test_from, test_to], "per_race": per_race, "runners": runners, "es_cut": es_cut,
            "early_stop_from": str(cut), "fit_rows": int(len(fit_i)), "best_iteration": best, "full_rounds": rounds}


def run_part(P: dict, year: int, half: int, seeds=SEEDS, fold_fn=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The half year's months under both recipes, after one warm-up month whose full-recipe scores give the first
    month's cut. Returns the races, the runners (with ``month``) and each month's cuts and rounds."""
    fold_fn = fold_fn or fold
    span = part_months(year, half)
    if not span:
        return pd.DataFrame(), pd.DataFrame(), {}
    warm = pd.Period(span[0][0][:7], freq="M") - 1
    scores, es_cuts, info, races, runners = {}, {}, {}, [], []
    for a, b in [(str(warm.start_time.date()), str(warm.end_time.date()))] + span:
        f = fold_fn(P, a, b, seeds=seeds)
        m = a[:7]
        if "runners" not in f:
            log.info("%s: %s", m, f.get("note"))
            continue
        scores[m] = f["runners"].s_full.to_numpy(float)
        es_cuts[m] = f["es_cut"]
        info[m] = {k: f.get(k) for k in ("early_stop_from", "fit_rows", "best_iteration", "full_rounds")}
        if m == str(warm):
            info[m]["warm_up"] = True
            continue
        races.append(f["per_race"].assign(month=m))
        runners.append(f["runners"].assign(month=m))
        log.info("%s: %d races, rounds %s -> %s", m, len(f["per_race"]), f.get("best_iteration"), f.get("full_rounds"))
    months_read = [m for m in es_cuts if not info[m].get("warm_up")]
    full_cuts = lay_cuts(months_read, scores, es_cuts)
    cuts = {m: {**info[m], "current": es_cuts[m], "full": full_cuts[m]["cut"], "full_source": full_cuts[m]["source"]}
            for m in months_read}
    if str(warm) in info:
        cuts[str(warm)] = {**info[str(warm)], "current": es_cuts[str(warm)]}
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()
    return cat(races), cat(runners), cuts


# --------------------------------------------------------------------------------------------------------------------
# Collect and report
# --------------------------------------------------------------------------------------------------------------------

def collect(folder: Path) -> dict:
    files = sorted(folder.rglob("races_*.parquet"))
    if not files:
        return {"tag": TAG, "note": "no data found: no part's file"}
    r = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).drop_duplicates("race_id")
    run_files = sorted(folder.rglob("runners_*.parquet"))
    runners = pd.concat([pd.read_parquet(p) for p in run_files], ignore_index=True) if run_files else pd.DataFrame()
    cuts: dict = {}
    for p in sorted(folder.rglob("cuts_*.json")):
        for m, c in json.loads(p.read_text()).items():
            if not c.get("warm_up"):
                cuts[m] = c
    pooled = paired(r)
    lo = pooled.get("full_over_current", {}).get("90%", [None])[0]
    src = pd.Series({m: c.get("full_source") for m, c in cuts.items()})
    res = {"tag": TAG, "files": [p.name for p in files], "pooled": pooled,
           "rule": {"name": "full_beats_current", "passed": bool(lo is not None and lo > 0),
                    "reading": "the full recipe's gain over the current a race (current loss less full loss), pooled, "
                               "90% interval by day bootstrap (10,000, seed 0), lower bound above 0"},
           "by_year": {str(y): paired(g) for y, g in r.groupby(r.month.str[:4])},
           "by_month": [{"month": str(m), "races": int(len(g)),
                         "full_over_current": round(float((g.ll_current - g.ll_full).mean()), 6),
                         "best_iteration_median": (int(np.median(cuts[m]["best_iteration"]))
                                                   if m in cuts and cuts[m].get("best_iteration") else None),
                         "full_rounds_median": (int(np.median(cuts[m]["full_rounds"]))
                                                if m in cuts and cuts[m].get("full_rounds") else None),
                         "cut_current": cuts.get(m, {}).get("current"), "cut_full": cuts.get(m, {}).get("full"),
                         "cut_full_source": cuts.get(m, {}).get("full_source")} for m, g in r.groupby("month")],
           "cut_sources": {"months": int(len(src)), "previous_month": int((src == "previous_month").sum()),
                           "early_stop_fallback": int((src == "early_stop_fallback").sum())}}
    if len(runners):
        res["beside"] = {arm: lay_reading(runners, cuts, arm) for arm in ("current", "full")}
    else:
        res["beside"] = {"note": "no data found: no runners file"}
    return res


def markdown(res: dict) -> str:
    if "pooled" not in res or "races" not in res["pooled"]:
        return f"## The refit recipe ({TAG})\n\n{res.get('note') or res.get('pooled', {}).get('note')}\n"
    p = res["pooled"]
    row = lambda name, d: (f"| {name} | {d['races']:,} | {d['days']} | {d['current_over_bsp']['gain']} | "
                           f"{d['full_over_bsp']['gain']} | {d['full_over_current']['gain']} "
                           f"({d['full_over_current']['90%'][0]} to {d['full_over_current']['90%'][1]}) |")
    cs = res["cut_sources"]
    md = [f"## The refit recipe ({TAG})", "",
          f"{p['from']} to {p['to']}. Gains are the winner's log-loss a race (positive: better); intervals are 90% "
          f"from 10,000 bootstrap draws of the days (seed 0). Rule full_beats_current: "
          f"**{'passed' if res['rule']['passed'] else 'not passed'}**.", "",
          "| Span | Races | Days | Current over BSP | Full over BSP | Full over current (90%) |",
          "|---|---|---|---|---|---|", row("pooled", p)]
    md += [row(y, d) for y, d in res["by_year"].items() if "races" in d]
    md += ["", f"The full recipe's lay cut: {cs['previous_month']} of {cs['months']} months from the previous month's "
           f"out-of-sample scores, {cs['early_stop_fallback']} from the early-stop fallback.", "",
           "Beside the rule (not in the gate): lay_bottom10 at the win SP, a lay risking 1, 2% off a race's gain; A/E "
           "of the picks against the BSP's chance.", "",
           "| Recipe | Lays | Days | Return on liability % (90%) | Mean SP | A/E (90%) |", "|---|---|---|---|---|---|"]
    for arm, b in (res.get("beside") or {}).items():
        if isinstance(b, dict) and b.get("lays"):
            a = b["ae"]
            md.append(f"| {arm} | {b['lays']:,} | {b['days']} | {b['roi_%']} ({b['roi_90%'][0]} to {b['roi_90%'][1]}) | "
                      f"{b['mean_bsp']} | {a.get('ae')} ({a.get('lo')} to {a.get('hi')}) |")
    md += ["", "| Month | Races | Full over current | Rounds (median) | Full rounds | Cut current | Cut full | Source |",
           "|---|---|---|---|---|---|---|---|"]
    for m in res["by_month"]:
        rnd = lambda v: None if v is None else round(v, 5)
        md.append(f"| {m['month']} | {m['races']:,} | {m['full_over_current']} | {m['best_iteration_median']} | "
                  f"{m['full_rounds_median']} | {rnd(m['cut_current'])} | {rnd(m['cut_full'])} | {m['cut_full_source']} |")
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--half", type=int, choices=(1, 2), default=None)
    ap.add_argument("--collect", default=None, help="a folder holding every part's races_, runners_ and cuts_ files")
    ap.add_argument("--out", default="out/recipe")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.collect:
        res = collect(Path(a.collect))
        (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
        (out / "report.md").write_text(markdown(res))
        print(markdown(res))
        return 0
    if a.year is None or a.half is None:
        ap.error("--year and --half, or --collect")
    span = part_months(a.year, a.half)
    if not span:
        raise SystemExit(f"no month of {a.year} half {a.half} is read (the last is {rc.LAST_MONTH})")
    from greyhound import fastloop as fl
    from research.greyhound import sp_offset as so
    from research.greyhound.sp_offset_forward import DROP_FEATURES
    from sources.common import Store
    df, meta = fl.load_cache(Store())
    if str(meta.get("last_day")) < span[-1][1]:
        raise SystemExit(f"the cache ends {meta.get('last_day')}: before the last month read")
    feats = [f for f in fl.feature_set(meta, "card_safe") if f in df.columns and f not in fl.LABELS
             and f not in DROP_FEATURES]
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, dropped = so.study_rows(df, True)
    d = df[keep & (df.day <= span[-1][1]).to_numpy()].reset_index(drop=True)
    del df
    log.info("cache %s to %s: %d rows, %d touched races out, %d features", meta.get("hash"), meta.get("last_day"),
             len(d), dropped, len(feats))
    P = prepare(d, feats)
    del d
    races, runners, cuts = run_part(P, a.year, a.half)
    part = f"{a.year}-{a.half}"
    races.to_parquet(out / f"races_{part}.parquet", index=False)
    runners.to_parquet(out / f"runners_{part}.parquet", index=False)
    (out / f"cuts_{part}.json").write_text(json.dumps(cuts, indent=1, default=str))
    (out / f"meta_{part}.json").write_text(json.dumps({"tag": TAG, "year": a.year, "half": a.half,
                                                       "cache": meta.get("hash"), "last_day": meta.get("last_day"),
                                                       "features": len(feats), "seeds": list(SEEDS),
                                                       "read": paired(races)}, indent=1, default=str))
    print(json.dumps(paired(races), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
