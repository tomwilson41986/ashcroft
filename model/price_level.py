"""The served price's level against the BSP (audit defects MT-2 and B1; ledger price-bias-1113, price-level-1130).

The served predicted_bfsp is 1 / p with the race's book forced to 1, so it reads as 1 / E[1/BSP], not as the BSP's
median: on iteration 131's out-of-sample gate_stn file the mean ln(pred / BSP) is -0.1075 and the median -0.0807
(reports/model_audit_1124.md). The owner's yardstick, the mean |log(price / BSP)| (scripts/compare_oos_runs.py),
rewards the median, so a level that is median-unbiased lowers it with no probability changed.

The level is a monotone map of the served price, fitted by least absolute deviation (the yardstick itself):

    log(level) = log(pred) + a + b * (log(pred) - centre)

``mode="const"`` fits ``a`` alone (b = 0): every price moves by the same factor, so the race-normalised
probabilities, Brier skill and concordance are exactly unchanged. ``mode="linear"`` also fits the slope ``b``
(bounded to |b| <= 0.5, so the map keeps the order of the prices and concordance is unchanged), which lets the
long end move further than the short end (the audit's by-band reading); the race-normalised probabilities then move
a little (p proportional to pred ** -(1 + b)), which Brier skill reads.

Nothing here is served by default: predict_bfsp_today.py writes the levelled price to its own column
(``predicted_bfsp_level``) only when it is given a fitted file (--price-level or PRICE_LEVEL_FILE), and writes it
into predicted_bfsp only when also told to (--price-level-replace or PRICE_LEVEL_REPLACE=yes). The live trader does
not read this module.

    python -m model.price_level --fit data/oos_gate_stn.csv --out data/models/price_level.json [--mode linear]
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CENTRE = math.log(10.0)        # the slope pivots at a price of 10, near the middle of a race's log prices
MAX_SLOPE = 0.5                # |b| bound: 1 + b > 0 keeps the map increasing in the served price
MIN_PRICE = 1.01               # Betfair's shortest price: no level reads under it
MIN_ROWS = 1000                # fewer usable rows than this and nothing is fitted
HOLDOUT_FROM = "2026-03-28"    # the locked holdout (CLAUDE.md): never fitted on
MODES = ("const", "linear")


def _usable(pred, bsp) -> tuple[np.ndarray, np.ndarray]:
    p = pd.to_numeric(pd.Series(np.asarray(pred).ravel()), errors="coerce").to_numpy(float)
    s = pd.to_numeric(pd.Series(np.asarray(bsp).ravel()), errors="coerce").to_numpy(float)
    ok = np.isfinite(p) & np.isfinite(s) & (p > 1.0) & (s > 1.0)
    return p[ok], s[ok]


def _lad_line(y: np.ndarray, z: np.ndarray, iters: int = 80) -> tuple[float, float]:
    """(a, b) minimising mean |y - a - b z| with |b| <= MAX_SLOPE: for a given b the best a is the median of
    y - b z, and the minimum over a of a convex function is convex in b, so a golden-section search on b is exact
    to its tolerance."""
    def loss(b):
        r = y - b * z
        a = float(np.median(r))
        return float(np.mean(np.abs(r - a))), a

    lo, hi = -MAX_SLOPE, MAX_SLOPE
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = loss(c)[0], loss(d)[0]
    for _ in range(iters):
        if fc <= fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = loss(c)[0]
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = loss(d)[0]
    b = 0.5 * (lo + hi)
    return loss(b)[1], b


def fit(pred, bsp, mode: str = "linear", min_rows: int = MIN_ROWS) -> dict:
    """The level fitted on (served price, BSP) pairs. Raises ValueError with fewer than ``min_rows`` usable pairs
    (both prices above 1)."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: one of {MODES}")
    p, s = _usable(pred, bsp)
    if len(p) < min_rows:
        raise ValueError(f"no data found: {len(p)} usable rows, fewer than {min_rows}")
    x = np.log(p)
    y = np.log(s) - x                                       # log(BSP / pred): what the level adds
    if mode == "const":
        a, b = float(np.median(y)), 0.0
    else:
        a, b = _lad_line(y, x - CENTRE)
    fitted = x + a + b * (x - CENTRE)
    return {"mode": mode, "a": float(a), "b": float(b), "centre": CENTRE, "n": int(len(p)),
            "mae_before": float(np.mean(np.abs(x - np.log(s)))),
            "mae_after": float(np.mean(np.abs(fitted - np.log(s)))),
            "median_log_ratio_before": float(np.median(-y))}


def shift(pred, cal: dict) -> np.ndarray:
    """log(level / pred) for each served price (NaN where the price is not above 1)."""
    p = pd.to_numeric(pd.Series(np.asarray(pred).ravel()), errors="coerce").to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(p > 1.0, np.log(p), np.nan)
    return float(cal["a"]) + float(cal.get("b", 0.0)) * (x - float(cal.get("centre", CENTRE)))


def apply(pred, cal: dict) -> np.ndarray:
    """The levelled price: pred * exp(shift), never under MIN_PRICE; NaN where the served price is not above 1."""
    p = pd.to_numeric(pd.Series(np.asarray(pred).ravel()), errors="coerce").to_numpy(float)
    out = p * np.exp(shift(p, cal))
    return np.where(np.isfinite(out), np.maximum(out, MIN_PRICE), np.nan)


def walk_forward(df: pd.DataFrame, mode: str = "linear", fold_col: str = "fold_idx",
                 pred_col: str = "predicted_bfsp", bsp_col: str = "bfsp",
                 min_rows: int = MIN_ROWS) -> tuple[pd.Series, pd.DataFrame]:
    """Fold k levelled by a fit on folds before k only (an expanding window). Returns (the levelled price, NaN on
    the folds with too few earlier rows to fit, e.g. the first; one row a fold: its fit's coefficients, rows and the
    earlier folds it read)."""
    f = pd.to_numeric(df[fold_col], errors="coerce")
    out = pd.Series(np.nan, index=df.index, dtype=float)
    rows = []
    for k in sorted(int(v) for v in f.dropna().unique()):
        here, before = (f == k).to_numpy(), (f < k).to_numpy()
        row = {"fold": k, "rows": int(here.sum()), "fit_rows": 0, "fit_folds": "", "a": np.nan, "b": np.nan,
               "fitted": False}
        if before.any():
            row["fit_folds"] = f"{int(f[before].min())}-{int(f[before].max())}"
        try:
            cal = fit(df.loc[before, pred_col], df.loc[before, bsp_col], mode=mode, min_rows=min_rows)
        except ValueError:
            rows.append(row)
            continue
        out[here] = apply(df.loc[here, pred_col], cal)
        row.update(fit_rows=cal["n"], a=cal["a"], b=cal["b"], fitted=True)
        rows.append(row)
    return out, pd.DataFrame(rows)


def save(cal: dict, path: str | Path, **meta) -> None:
    body = {**cal, **meta, "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(body, indent=2) + "\n")


def load(path: str | Path) -> dict:
    cal = json.loads(Path(path).read_text())
    for k in ("a", "mode"):
        if k not in cal:
            raise ValueError(f"{path}: not a price-level file (no {k!r})")
    if cal["mode"] not in MODES or abs(float(cal.get("b", 0.0))) > MAX_SLOPE:
        raise ValueError(f"{path}: mode {cal['mode']!r} or slope {cal.get('b')} out of range")
    return cal


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True, help="an out-of-sample file with predicted_bfsp and bfsp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="linear", choices=MODES)
    ap.add_argument("--until", default=HOLDOUT_FROM, help="fit on rows dated before this (default: the holdout)")
    a = ap.parse_args(argv)
    d = pd.read_csv(a.fit, dtype={"race_time": str})
    n_in = len(d)
    d = d[d["race_date"].astype(str).str[:10] < min(a.until, HOLDOUT_FROM)]
    cal = fit(d["predicted_bfsp"], d["bfsp"], mode=a.mode)
    save(cal, a.out, source=str(a.fit), rows_in=n_in, rows_dated_before=len(d),
         date_from=str(d["race_date"].min())[:10], date_to=str(d["race_date"].max())[:10])
    print(f"{a.fit}: {n_in:,} rows, {len(d):,} before {a.until}, {cal['n']:,} usable; a {cal['a']:+.4f}, "
          f"b {cal['b']:+.4f}; mean |log(price/BSP)| {cal['mae_before']:.4f} -> {cal['mae_after']:.4f} (in sample)")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
