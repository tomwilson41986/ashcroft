"""The residual's refit cadence on history (the owner, 7 Dec 2026: "run ... the refit-cadence backtest and a challenger
switch rule"; ledger greyhound-refit-cadence-1207; reports/greyhound_model_review_1207.md idea A2).

The live SP lay reads a residual frozen on 20 Nov 2026 (research/greyhound/sp_offset_forward.py) and never fitted
again; a challenger is the same recipe fitted again at the start of each month (research/greyhound/sp_offset_challenger.py).
Five days of the two side by side cannot say whether refitting helps. This study asks it of two years: over every month
from January 2024 to November 2026, the same recipe

- **fitted once**, on every wholly priced race before 1 Jan 2024 (the single fit: it ages a month a month), against
- **fitted again each month**, on every race before that month's first day (the monthly refit),

each the mean of five fits that differ only in the seed (sp_offset ``run_fold``: early-stopped on the last tenth of its
fit days), both on the card-safe features the frozen model reads (less the two the cut check barred) and the races a
twin row touches left out. Each race is scored on the winner's log-loss under the BSP and under each model; the
reading is the monthly refit's loss less the single fit's, a race, with its 90% interval from the days (positive: the
refit is better), pooled, by year and by the single fit's age in months.

A job runs one year (``--year``, its months to the last whole month the cache holds) and writes ``races_<year>.parquet``;
``--collect`` reads every year's file and writes the report. Read-only on S3 (the fast-loop cache), no Betfair key.

    python -m research.greyhound.refit_cadence --year 2024 --out out/cadence
    python -m research.greyhound.refit_cadence --collect out/cadence --out out/cadence
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TAG = "greyhound-refit-cadence-1207"
SINGLE_FROM = "2024-01-01"            # the single fit: every race before this day
LAST_MONTH = "2026-11"                # the last whole month read (registered 7 Dec 2026)
SEEDS = (1, 2, 3, 4, 5)


def months(year: int, last_month: str = LAST_MONTH) -> list[tuple[str, str]]:
    """The year's months as (first day, last day), none after ``last_month``."""
    out = []
    for m in pd.period_range(f"{year}-01", f"{year}-12", freq="M"):
        if str(m) > last_month:
            break
        out.append((str(m.start_time.date()), str(m.end_time.date())))
    return out


def per_race(fold: dict, name: str) -> pd.DataFrame:
    pr = fold.get("_per_race")
    if pr is None or not len(pr):
        return pd.DataFrame(columns=["race_id", "day", "ll_bsp", name])
    return pr.rename(columns={"ll_model": name})[["race_id", "day", "ll_bsp", name]]


def run_year(d: pd.DataFrame, feats: list[str], year: int, seeds=SEEDS, fold=None) -> pd.DataFrame:
    """One year's races scored by the single fit and by that month's refit."""
    from research.greyhound import sp_offset as so
    fold = fold or so.run_fold
    span = months(year)
    if not span:
        return pd.DataFrame()
    lo, hi = span[0][0], span[-1][1]
    single_rows = (d.day < SINGLE_FROM) | ((d.day >= lo) & (d.day <= hi))
    one = per_race(fold(d[single_rows.to_numpy()], feats, lo, hi, seeds=seeds), "ll_single")
    log.info("%s single fit: %d races", year, len(one))
    parts = []
    for a, b in span:
        f = per_race(fold(d, feats, a, b, seeds=seeds), "ll_monthly")
        log.info("%s refit: %d races", a[:7], len(f))
        parts.append(f[["race_id", "ll_monthly"]])
    mon = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["race_id", "ll_monthly"])
    out = one.merge(mon, on="race_id", how="inner")
    out["month"] = out.day.astype(str).str[:7]
    return out


def age(month: pd.Series) -> pd.Series:
    """The single fit's age in months: 0 in January 2024."""
    p = pd.PeriodIndex(month.astype(str), freq="M")
    return pd.Series((p.year - 2024) * 12 + p.month - 1, index=month.index)


def read(r: pd.DataFrame) -> dict:
    """The refit's gain over the single fit a race (single loss less refit loss), each model's gain over the BSP, and
    the 90% intervals by day."""
    from research.greyhound.sp_harness import ratio_t
    if not len(r):
        return {"note": "no data found"}
    f = lambda v: None if v is None else round(float(v), 6)
    out = {"races": int(len(r)), "days": int(r.day.nunique()), "from": str(r.day.min()), "to": str(r.day.max())}
    for name, v in (("single_over_bsp", r.ll_bsp - r.ll_single), ("refit_over_bsp", r.ll_bsp - r.ll_monthly),
                    ("refit_over_single", r.ll_single - r.ll_monthly)):
        t = ratio_t(r.day.to_numpy(), v.to_numpy(float), np.ones(len(r)))
        out[name] = {"gain": f(t["ratio"]), "90%": [f(t["lo"]), f(t["hi"])],
                     "t": None if t["t"] is None else round(t["t"], 2)}
    return out


def collect(folder: Path) -> dict:
    files = sorted(folder.rglob("races_*.parquet"))
    if not files:
        return {"tag": TAG, "note": "no data found: no year's file"}
    r = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).drop_duplicates("race_id")
    r["age"] = age(r.month)
    pooled = read(r)
    passed = bool(pooled.get("refit_over_single", {}).get("90%", [None])[0] is not None
                  and pooled["refit_over_single"]["90%"][0] > 0)
    return {"tag": TAG, "files": [p.name for p in files], "pooled": pooled,
            "rule": {"name": "refit_beats_single", "passed": passed,
                     "reading": "the monthly refit's gain over the single fit, pooled, 90% interval by day above 0"},
            "by_year": {str(y): read(g) for y, g in r.groupby(r.month.str[:4])},
            "by_age": [{"age_months": int(a), "month": str(g.month.iloc[0]), **read(g)} for a, g in r.groupby("age")]}


def markdown(res: dict) -> str:
    if "pooled" not in res:
        return f"## The refit cadence ({TAG})\n\n{res.get('note')}\n"
    p = res["pooled"]
    row = lambda name, d: (f"| {name} | {d['races']:,} | {d['days']} | {d['single_over_bsp']['gain']} | "
                           f"{d['refit_over_bsp']['gain']} | {d['refit_over_single']['gain']} "
                           f"({d['refit_over_single']['90%'][0]} to {d['refit_over_single']['90%'][1]}) | "
                           f"{d['refit_over_single']['t']} |")
    md = [f"## The refit cadence ({TAG})", "",
          f"{p['from']} to {p['to']}. Gains are the winner's log-loss a race (positive: better). Rule "
          f"refit_beats_single: **{'passed' if res['rule']['passed'] else 'not passed'}**.", "",
          "| Span | Races | Days | Single over BSP | Refit over BSP | Refit over single (90%) | t |",
          "|---|---|---|---|---|---|---|", row("pooled", p)]
    md += [row(y, d) for y, d in res["by_year"].items() if "races" in d]
    md += ["", "By the single fit's age (months since 1 Jan 2024):", "",
           "| Age | Month | Races | Single over BSP | Refit over BSP | Refit over single (90%) |", "|---|---|---|---|---|---|"]
    for a in res["by_age"]:
        if "races" in a:
            md.append(f"| {a['age_months']} | {a['month']} | {a['races']:,} | {a['single_over_bsp']['gain']} | "
                      f"{a['refit_over_bsp']['gain']} | {a['refit_over_single']['gain']} "
                      f"({a['refit_over_single']['90%'][0]} to {a['refit_over_single']['90%'][1]}) |")
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--collect", default=None, help="a folder holding every year's races_<year>.parquet")
    ap.add_argument("--out", default="out/cadence")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.collect:
        res = collect(Path(a.collect))
        (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
        (out / "report.md").write_text(markdown(res))
        print(markdown(res))
        return 0
    if a.year is None:
        ap.error("--year or --collect")
    from greyhound import fastloop as fl
    from research.greyhound import sp_offset as so
    from research.greyhound.sp_offset_forward import DROP_FEATURES
    from sources.common import Store
    df, meta = fl.load_cache(Store())
    if str(meta.get("last_day")) < months(a.year)[-1][1]:
        raise SystemExit(f"the cache ends {meta.get('last_day')}: before the last month read")
    feats = [f for f in fl.feature_set(meta, "card_safe") if f in df.columns and f not in fl.LABELS
             and f not in DROP_FEATURES]
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, dropped = so.study_rows(df, True)
    d = df[keep].reset_index(drop=True)
    del df
    log.info("cache %s to %s: %d rows, %d touched races out, %d features", meta.get("hash"), meta.get("last_day"),
             len(d), dropped, len(feats))
    r = run_year(d, feats, a.year)
    r.to_parquet(out / f"races_{a.year}.parquet", index=False)
    (out / f"meta_{a.year}.json").write_text(json.dumps({"tag": TAG, "year": a.year, "cache": meta.get("hash"),
                                                         "last_day": meta.get("last_day"), "features": len(feats),
                                                         "seeds": list(SEEDS), "read": read(r)}, indent=1, default=str))
    print(json.dumps(read(r), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
