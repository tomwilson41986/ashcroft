"""The place-short skip, history (ledger greyhound-sp-lay-place-short-1216, Part A; read once).

The owner, 16 Dec 2026 ("Register place test", then "Run history test"): would the live place lay skip, with gain, the
picks whose PLACE market is short before the off? One rule, skip_place_short: a pick's place lay is skipped when its
place market's pre-off price (PPWAP in Betfair's greyhound price files) is under 1.5.

Rows: research/greyhound/sp_lay_review.py's picks (run 46388754526's lay_picks.parquet: cache 296fa691e4b2, 20 seeds,
folds 2024, 2025, Jan-May 2026, lay_bottom10), 2-place markets with a whole-race place market. The picks carry the WIN
market's PPWAP; the place market's PPWAP and MORNINGWAP are joined here from the same price files the review read, by
date, off time, track and trap (residual_strategies.join_prices' key).

Measure: the skipped set's return (a lay risking 1 at the place SP, netted by race, commission 2% off a race's gain),
its 90% interval from a bootstrap over race days (10,000 draws, seed 0), each fold's; the place lay with and without
it. Pass: the skipped set's 90% upper bound below zero, below zero in at least 2 of 3 folds, and the deflated Sharpe
of the rule's gain (the skipped set's returns sign-flipped, by day) at least 0.95 with every greyhound trial counted.
Reads S3 and a file; nothing reaches Betfair; the trader is unchanged.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_strategies as rs

log = logging.getLogger(__name__)

TAG = "greyhound-sp-lay-place-short-1216"
CUT = 1.5
COMMISSION = 0.02                                       # as registered
DRAWS, SEED = 10_000, 0
KEY = ["race_date", "race_time", "track", "trap"]


def place_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """The place market's pre-off prices, one row a runner (rs.join_prices' key and dedup)."""
    from greyhound.data import canonical_track
    p = prices[prices.market == "place"].dropna(subset=["trap"])
    u = pd.Series(p.track.dropna().astype(str).unique())
    p = p.assign(track=p.track.astype(str).map(dict(zip(u, canonical_track(u)))), trap=p.trap.astype("int64"),
                 race_date=pd.to_datetime(p.race_date.astype(str), errors="coerce").dt.strftime("%Y-%m-%d"),
                 race_time=p.race_time.astype(str).str[:5])
    p = p.drop_duplicates(KEY, keep="last")
    cols = {"ppwap": "place_ppwap", "morningwap": "place_morningwap", "pp_vol": "place_pp_vol"}
    for c in cols:
        if c not in p:
            p[c] = np.nan
    return p[KEY + list(cols)].rename(columns=cols)


def coverage(prices: pd.DataFrame) -> list[dict]:
    """The GB price files' pre-off columns, by market and year: rows and the share with each price or volume."""
    if not len(prices):
        return []
    y = pd.to_datetime(prices.race_date.astype(str), errors="coerce").dt.year
    out = []
    for (m, yr), g in prices.assign(_y=y).groupby(["market", "_y"]):
        row = {"market": m, "year": int(yr), "rows": int(len(g))}
        for c in ("bsp", "ppwap", "morningwap"):
            row[f"{c}>1"] = round(float((pd.to_numeric(g[c], errors="coerce") > 1).mean()), 4) if c in g else None
        for c in ("pp_vol", "morning_vol"):
            row[f"{c}>0"] = round(float((pd.to_numeric(g[c], errors="coerce") > 0).mean()), 4) if c in g else None
        out.append(row)
    return out


def attach(picks: pd.DataFrame, pp: pd.DataFrame) -> pd.DataFrame:
    out = picks.assign(race_date=picks.race_date.astype(str).str[:10], race_time=picks.race_time.astype(str).str[:5],
                       track=picks.track.astype(str).str.strip(), trap=pd.to_numeric(picks.trap).astype("int64"))
    out = out.merge(pp, on=KEY, how="left", validate="many_to_one")
    for c in ("place_ppwap", "place_morningwap", "place_pp_vol"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def rows(picks: pd.DataFrame) -> pd.DataFrame:
    """The registered rows: 2-place markets with a whole-race place market (a place SP and a place result)."""
    return picks[(picks.places_paid == 2) & (picks.place_bsp > 1) & picks.placed.notna()].copy()


def settle(p: pd.DataFrame, comm: float) -> pd.DataFrame:
    risk, gross = rs.hold("lay", p.place_bsp, p.placed, np.ones(len(p)))
    pr = rs.per_race(p.day, p.race_id, risk, gross, comm)
    fold = p.drop_duplicates("race_id").set_index("race_id").fold
    return pr.assign(fold=pr.race_id.map(fold).to_numpy())


def boot(pr: pd.DataFrame, draws: int = DRAWS, seed: int = SEED) -> dict:
    """sum(net) / sum(risk) and its 90% interval, race days resampled with replacement."""
    if not len(pr):
        return {"lays": 0, "note": "no data found"}
    d = pr.groupby("day")[["net", "risk"]].sum()
    n, e = d.net.to_numpy(), d.risk.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(draws, len(d)))
    r = n[idx].sum(1) / e[idx].sum(1)
    pc = lambda v: round(100 * float(v), 3)
    return {"lays": int(round(e.sum())), "races": int(len(pr)), "days": int(len(d)), "net": round(float(n.sum()), 2),
            "roi_%": pc(n.sum() / e.sum()), "roi_90%": [pc(np.quantile(r, 0.05)), pc(np.quantile(r, 0.95))]}


def by_fold(pr: pd.DataFrame) -> list[dict]:
    return [{"fold": f, **boot(pr[pr.fold == f])} for f in sorted(pd.unique(pr.fold))]


def gain_dsr(skip_pr: pd.DataFrame, n_trials: int) -> dict:
    """The rule's gain is the skipped lays' result sign-flipped; its deflated Sharpe by day (sp_harness.read)."""
    from research.greyhound.sp_harness import read
    g = skip_pr.assign(net=-skip_pr.net, gross=-skip_pr.gross)
    r = read(g, n_trials)
    return {k: r.get(k) for k in ("days", "roi_%", "roi_90%", "t", "dsr", "dsr_passed", "n_trials")}


def split(p: pd.DataFrame, col: str, comm: float) -> list[dict]:
    """Descriptive: the place lay by a pre-off price band."""
    edges = (1.0, 1.25, 1.5, 2.0, 3.0, np.inf)
    lab = pd.cut(p[col], edges, right=False).astype(str).where(p[col] > 1, "no price")
    return [{"band": b, **{k: v for k, v in boot(settle(p[lab == b], comm), draws=2000).items()
                           if k in ("lays", "roi_%", "roi_90%")}} for b in sorted(lab.unique())]


def study(picks: pd.DataFrame, prices: pd.DataFrame, n_trials: int, comm: float = COMMISSION,
          house_comm: float | None = None) -> dict:
    p = rows(attach(picks, place_prices(prices)))
    has = p.place_ppwap > 1
    skip = has & (p.place_ppwap < CUT)
    sk, keep, every = settle(p[skip], comm), settle(p[~skip], comm), settle(p, comm)
    whole = boot(sk)
    folds = by_fold(sk)
    dsr = gain_dsr(sk, n_trials)
    neg = sum(1 for f in folds if (f.get("roi_%") or 0) < 0)
    upper = (whole.get("roi_90%") or [None, None])[1]
    checks = {"upper_below_zero": upper is not None and upper < 0, "folds_below_zero": neg,
              "folds_ok": neg >= 2, "dsr_ok": bool(dsr.get("dsr_passed"))}
    verdict = "pass" if checks["upper_below_zero"] and checks["folds_ok"] and checks["dsr_ok"] else "fail"
    m_skip = (p.place_morningwap > 1) & (p.place_morningwap < CUT)
    return {
        "tag": TAG, "rule": f"skip the place lay when the place market's PPWAP < {CUT}", "commission": comm,
        "house_commission": house_comm, "n_trials": int(n_trials),
        "rows": {"picks_in": int(len(picks)), "two_place_settleable": int(len(p)),
                 "with_place_ppwap": int(has.sum()), "without_place_ppwap_kept": int((~has).sum()),
                 "skipped": int(skip.sum()), "skipped_by_fold": p[skip].fold.value_counts().sort_index().to_dict(),
                 "date_range": [str(p.day.min()), str(p.day.max())] if len(p) else None},
        "skipped": {**whole, "folds": folds},
        "rule_gain": dsr,
        "place_lay_all": {**boot(every), "folds": by_fold(every)},
        "place_lay_with_rule": {**boot(keep), "folds": by_fold(keep)},
        "checks": checks, "verdict": verdict if len(sk) else "no reading: no pick has a place PPWAP (no data found)",
        "price_file_coverage": coverage(prices),
        "descriptive": {"by_place_ppwap": split(p, "place_ppwap", comm),
                        "by_place_morningwap": split(p, "place_morningwap", comm),
                        "morningwap_skip_set": boot(settle(p[m_skip], comm))},
    }


STREAM_TAG = "greyhound-sp-lay-place-short-stream-1216"
STREAM_PRE = "ltp_t_10"
STREAM_MARKS = ("ltp_t_15", "ltp_t_10", "ltp_t_5", "ltp_t_1")


def stream_prices(marks: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The stream marks (research/greyhound/stream_place_marks.py) one row a runner: 2-winner place markets, a race
    key held by one market only (a key two markets share is dropped, not guessed)."""
    m = marks[pd.to_numeric(marks.number_of_winners, errors="coerce") == 2].dropna(subset=["trap"])
    m = m.assign(trap=m.trap.astype("int64"))
    per_key = m.groupby(["race_date", "race_time", "track"]).market_id.transform("nunique")
    notes = {"stream_rows": int(len(marks)), "two_winner_rows": int(len(m)),
             "rows_dropped_shared_key": int((per_key > 1).sum())}
    m = m[per_key == 1].drop_duplicates(KEY, keep="last")
    cols = {c: f"place_{c}" for c in STREAM_MARKS}
    for c in cols:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    return m[KEY + list(cols)].rename(columns=cols), notes


def quarter(day) -> np.ndarray:
    d = pd.to_datetime(pd.Series(np.asarray(day)).astype(str))
    return (d.dt.year.astype(str) + "-Q" + d.dt.quarter.astype(str)).to_numpy()


def study_stream(picks: pd.DataFrame, marks: pd.DataFrame, n_trials: int, comm: float = COMMISSION,
                 house_comm: float | None = None, lo: str = "2026-01-01", hi: str = "2026-09-30") -> dict:
    """The rule on the stream's place price at 10 minutes out (``STREAM_PRE``), the picks of ``lo``..``hi``, folds
    by quarter."""
    pp, notes = stream_prices(marks)
    picks = picks[(picks.day.astype(str) >= lo) & (picks.day.astype(str) <= hi)]
    picks = picks.drop_duplicates(["race_id", "trap"], keep="last")
    p = rows(picks).copy()
    p = p.assign(race_date=p.race_date.astype(str).str[:10], race_time=p.race_time.astype(str).str[:5],
                 track=p.track.astype(str).str.strip(), trap=pd.to_numeric(p.trap).astype("int64"))
    p = p.merge(pp, on=KEY, how="left", validate="many_to_one")
    p["fold"] = quarter(p.day)
    pre = f"place_{STREAM_PRE}"
    has = p[pre] > 1
    skip = has & (p[pre] < CUT)
    sk, keep, every = settle(p[skip], comm), settle(p[~skip], comm), settle(p, comm)
    whole, folds, dsr = boot(sk), by_fold(sk), gain_dsr(sk, n_trials)
    neg = sum(1 for f in folds if (f.get("roi_%") or 0) < 0)
    upper = (whole.get("roi_90%") or [None, None])[1]
    checks = {"upper_below_zero": upper is not None and upper < 0, "folds_below_zero": neg,
              "folds_ok": neg >= 2, "dsr_ok": bool(dsr.get("dsr_passed"))}
    verdict = "pass" if checks["upper_below_zero"] and checks["folds_ok"] and checks["dsr_ok"] else "fail"
    return {
        "tag": STREAM_TAG, "rule": f"skip the place lay when the place market's last traded price 10 minutes before "
                                   f"the off is under {CUT}", "commission": comm, "house_commission": house_comm,
        "n_trials": int(n_trials), "stream": notes,
        "rows": {"picks_in_window": int(len(picks)), "two_place_settleable": int(len(p)),
                 "with_stream_price": int(has.sum()), "without_stream_price_kept": int((~has).sum()),
                 "skipped": int(skip.sum()), "skipped_by_fold": p[skip].fold.value_counts().sort_index().to_dict(),
                 "settleable_by_fold": p.fold.value_counts().sort_index().to_dict(),
                 "date_range": [str(p.day.min()), str(p.day.max())] if len(p) else None},
        "skipped": {**whole, "folds": folds}, "rule_gain": dsr,
        "place_lay_all": {**boot(every), "folds": by_fold(every)},
        "place_lay_with_rule": {**boot(keep), "folds": by_fold(keep)},
        "checks": checks, "verdict": verdict if len(sk) else "no reading: nothing skipped (no data found)",
        "descriptive": {f"stream_{c}": split(p, f"place_{c}", comm) for c in STREAM_MARKS},
    }


def markdown(r: dict) -> str:
    s, g, c = r["skipped"], r["rule_gain"], r["checks"]
    L = [f"# {r['tag']} - Part A (history)", "",
         *([f"Stream marks: {json.dumps(r['stream'])}", ""] if r.get("stream") else []),
         f"Rule: {r['rule']}. Commission {r['commission']}. Trials counted: {r['n_trials']}.", "",
         f"Rows: {json.dumps(r['rows'])}", "",
         "| set | lays | days | return % | 90% (day bootstrap) |", "|---|---|---|---|---|"]
    for name, x in (("skipped", s), ("place lay, all", r["place_lay_all"]), ("place lay, with rule", r["place_lay_with_rule"])):
        L.append(f"| {name} | {x.get('lays')} | {x.get('days')} | {x.get('roi_%')} | {x.get('roi_90%')} |")
        for f in x.get("folds", []):
            L.append(f"| - {f['fold']} | {f.get('lays')} | {f.get('days')} | {f.get('roi_%')} | {f.get('roi_90%')} |")
    L += ["", f"Rule gain (skipped set sign-flipped, by day): return {g.get('roi_%')}% {g.get('roi_90%')}, "
              f"t {g.get('t')}, DSR {g.get('dsr')} (pass {g.get('dsr_passed')})", "",
          f"Checks: upper bound below zero {c['upper_below_zero']}; folds below zero {c['folds_below_zero']} of 3; "
          f"DSR >= 0.95 {c['dsr_ok']}", "", f"**Verdict: {r['verdict']}**", "",
          "Price files, pre-off coverage by market and year:", ""]
    for c in r.get("price_file_coverage", []):
        L.append(f"- {json.dumps(c)}")
    L += ["", "Descriptive, place PPWAP bands:", ""]
    for b in r["descriptive"].get("by_place_ppwap", []):
        L.append(f"- {b['band']}: {b.get('lays')} lays, {b.get('roi_%')}% {b.get('roi_90%')}")
    L += ["", "Descriptive, place MORNINGWAP bands:", ""]
    for b in r["descriptive"].get("by_place_morningwap", []):
        L.append(f"- {b['band']}: {b.get('lays')} lays, {b.get('roi_%')}% {b.get('roi_90%')}")
    for name, bands in r["descriptive"].items():
        if name.startswith("stream_"):
            L += ["", f"Descriptive, {name}:", ""] + [f"- {b['band']}: {b.get('lays')} lays, {b.get('roi_%')}% "
                                                      f"{b.get('roi_90%')}" for b in bands]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    from greyhound.costs import commission
    from research.greyhound.sp_lay_review import load_prices
    from research.greyhound.trial_count import greyhound_trials
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--picks", required=True, nargs="+", help="sp_lay_review's lay_picks.parquet file(s)")
    ap.add_argument("--stream", default="", help="stream_place_marks.py's place_marks.parquet: the stream reading")
    ap.add_argument("--out", default="out/sp_lay_place_short")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    picks = pd.concat([pd.read_parquet(x) for x in a.picks], ignore_index=True)
    if a.stream:
        res = study_stream(picks, pd.read_parquet(a.stream), greyhound_trials(), COMMISSION, commission())
        (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
        (out / "report.md").write_text(markdown(res))
        print(markdown(res))
        return 0
    prices = load_prices(Store(), "2024-2026")
    log.info("picks %d, price rows %d (%s)", len(picks), len(prices),
             prices.market.value_counts().to_dict() if len(prices) else {})
    res = study(picks, prices, greyhound_trials(), COMMISSION, commission())
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
