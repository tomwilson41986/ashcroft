"""price-level-1130 (ledger, registered before its run): a median-unbiased level for the served price.

The owner, 30 Nov 2026 ("fix all of these"; reports/model_audit_1124.md, defects MT-2 and B1; ledger price-bias-1113):
the served predicted_bfsp is forced to a book of 1 a race and reads short of the BSP in every band. Here the level of
model/price_level.py is fitted walk-forward on the served blend's out-of-sample file (gate_stn, iteration 131, run
44715810929, else iteration 130's run 44473514515), fold k on folds before k only; fold 0 has no earlier
out-of-sample fold of this blend and is skipped (scored by neither arm). Rows dated 2026-03-28 or later (the locked
holdout) are dropped unread by the loader before anything else.

    PRIMARY  mode linear: log(level) = log(pred) + a + b (log(pred) - log 10), least absolute deviation
    BESIDE   mode const:  b = 0 (one factor for every price; Brier skill and concordance exactly unchanged)

Reading (registered): pass if the paired mean |log(price / BSP)| improves by at least 0.0007 with the race-bootstrap
90% interval below zero and the fold-clustered 90% interval below zero, and Brier skill against the market and
concordance not resolved worse (scripts/compare_oos_runs.decide). Then, descriptive and labelled so: the trader's
guard (never back under our predicted BFSP) replayed on the live record's first backs from 1 Oct with the level
(fitted on every development fold) as the guard's price. Nothing here changes the served model or the trader.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from model import price_level as pl  # noqa: E402
from scripts import compare_oos_runs as cmp  # noqa: E402

HOLDOUT_FROM = "2026-03-28"
BANDS = [1.0, 4.0, 8.0, 16.0, 40.0, np.inf]
BAND_NAMES = ["<4", "4-8", "8-16", "16-40", "40+"]
PASS_DELTA = -0.0007
OUT = "out/price_level_1130"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def say(*a):
    print(*a, flush=True)


def head(t):
    say(f"\n{'=' * 100}\n{t}\n{'=' * 100}")


# ---------------------------------------------------------------------------------------------------- the file
os.makedirs(OUT, exist_ok=True)
head("1. the served blend's out-of-sample file (gate_stn)")
from research.strat100 import data_a  # noqa: E402

try:
    oos, src = data_a._oos_frame("oos_gate_stn.csv", [(data_a.OOS_RUN, data_a.OOS_PREFIX),
                                                      (data_a.OOS_RUN_ST, data_a.OOS_PREFIX_ST)], {})
except data_a.NoData as exc:
    say(str(exc))
    raise SystemExit(0)
assert (oos["race_date"].astype(str).str[:10] < HOLDOUT_FROM).all(), "the holdout must be dropped"
n0 = len(oos)
for c in ("predicted_bfsp", "bfsp", "fold_idx", "won"):
    if c not in oos.columns:
        say(f"no data found: oos_gate_stn.csv has no {c} column")
        raise SystemExit(0)
    oos[c] = pd.to_numeric(oos[c], errors="coerce")
ok = (oos["predicted_bfsp"] > 1) & (oos["bfsp"] > 1) & oos["fold_idx"].notna()
d = oos[ok].copy().reset_index(drop=True)
d["fold_idx"] = d["fold_idx"].astype(int)
dups = int(d.duplicated(["race_date", "track", "race_time", "horse_name"]).sum())
say(f"rows in {n0:,}; dropped {n0 - len(d):,} (no price above 1 on either side, or no fold); kept {len(d):,}; "
    f"duplicate runner keys {dups}; {d['race_date'].min()} to {d['race_date'].max()}")
say(d.groupby("fold_idx")["race_date"].agg(["min", "max", "size"]).to_string())

# ---------------------------------------------------------------------------------------------- walk-forward
head("2. the level fitted walk-forward (fold k on folds < k)")
arms = {}
for mode in ("linear", "const"):
    lv, coef = pl.walk_forward(d, mode=mode)
    arms[mode] = lv
    say(f"\n-- {mode}: coefficients by fold (a = level at a price of 10, b = slope on log price)")
    say(coef.round(4).to_string(index=False))
scored = arms["linear"].notna() & arms["const"].notna()
s = d[scored].copy()
say(f"\nscored: folds {sorted(s['fold_idx'].unique())}, {len(s):,} runners, {s['race_date'].min()} to "
    f"{s['race_date'].max()}; fold(s) {sorted(set(d['fold_idx']) - set(s['fold_idx']))} skipped "
    f"({int((~scored).sum()):,} runners: no earlier out-of-sample fold to fit on)")
base_csv = f"{OUT}/base.csv"
s.to_csv(base_csv, index=False)
paths = {}
for mode, lv in arms.items():
    v = s.copy()
    v["predicted_bfsp"] = lv[scored].to_numpy()
    paths[mode] = f"{OUT}/level_{mode}.csv"
    v.to_csv(paths[mode], index=False)

# ------------------------------------------------------------------------------------------------- scoring
summary = {}
for mode in ("linear", "const"):
    head(f"3{'a' if mode == 'linear' else 'b'}. {'PRIMARY' if mode == 'linear' else 'BESIDE'}: levelled ({mode}) "
         f"against the served price, scripts/compare_oos_runs.py")
    r = subprocess.run([sys.executable, "scripts/compare_oos_runs.py", "--base", base_csv, "--variant", paths[mode],
                        "--json-out", f"{OUT}/compare_{mode}.json"], capture_output=True, text=True)
    say(r.stdout.strip() or r.stderr[-3000:])
    try:
        summary[mode] = json.load(open(f"{OUT}/compare_{mode}.json"))
    except Exception:  # noqa: BLE001
        summary[mode] = None

    b, v = cmp.load(base_csv), cmp.load(paths[mode])
    m = cmp.paired(b, v)
    say(f"\n   by served price band (paired, race bootstrap 90%):")
    m["band"] = pd.cut(m["predicted_bfsp_b"], BANDS, labels=BAND_NAMES, right=False)
    rows = []
    for band, g in m.groupby("band", observed=True):
        lo, hi = cmp.race_bootstrap(g["delta"].to_numpy(), g["raceid"].to_numpy())
        lr_b = np.log(g["predicted_bfsp_b"] / g["bfsp_b"])
        lr_v = np.log(g["predicted_bfsp_v"] / g["bfsp_v"])
        rows.append({"band": band, "n": len(g), "err_base": g["err_b"].mean(), "err_level": g["err_v"].mean(),
                     "delta": g["delta"].mean(), "ci_lo": lo, "ci_hi": hi, "median_lr_base": lr_b.median(),
                     "median_lr_level": lr_v.median()})
    say(pd.DataFrame(rows).round(4).to_string(index=False))
    # the race-normalised statistics, side by side to the last digit
    sb, sv = cmp.skill(b, "predicted_bfsp"), cmp.skill(v, "predicted_bfsp")
    cb, cv = cmp.concordance(b, "predicted_bfsp"), cmp.concordance(v, "predicted_bfsp")
    say(f"\n   race-normalised: Brier skill vs market base {sb['brier_skill_vs_market']:.10f}, level "
        f"{sv['brier_skill_vs_market']:.10f} (difference {sv['brier_skill_vs_market'] - sb['brier_skill_vs_market']:+.2e}); "
        f"concordance base {cb:.10f}, level {cv:.10f} (difference {cv - cb:+.2e})")
    if mode == "linear":
        say("   (the linear level keeps every race's order, so concordance is unchanged; it moves the normalised "
            "probabilities as pred ** -(1 + b), which Brier skill reads: its interval is the guard)")
    else:
        say("   (one factor for every price: the normalised probabilities are the same numbers, so both are "
            "unchanged to rounding)")

# -------------------------------------------------------------------------------------------------- reading
head("4. THE REGISTERED READING (price-level-1130), on the primary arm (linear)")
j = summary.get("linear")
if not j:
    say("no data found: the comparison did not run")
else:
    dl, (lo, hi) = j["delta"], j["delta_ci"]
    flo, fhi = (j.get("fold_delta_ci") or [np.nan, np.nan])
    c1 = dl <= PASS_DELTA
    c2 = hi < 0
    c3 = fhi < 0
    c4 = j["brier_skill_ci"][1] >= 0
    c5 = j["concordance_ci"][1] >= 0
    say(f"   paired error {j['err_base']:.4f} -> {j['err_variant']:.4f}, difference {dl:+.4f} "
        f"(at most {PASS_DELTA}: {'yes' if c1 else 'no'})")
    say(f"   race bootstrap 90% {lo:+.4f} to {hi:+.4f} (below zero: {'yes' if c2 else 'no'})")
    say(f"   fold-clustered 90% {flo:+.4f} to {fhi:+.4f}, {j.get('folds_same_sign')} of {j.get('n_folds')} folds "
        f"the same sign (below zero: {'yes' if c3 else 'no'})")
    say(f"   Brier skill {j['brier_skill']:+.5f} ({j['brier_skill_ci'][0]:+.5f} to {j['brier_skill_ci'][1]:+.5f}) not "
        f"resolved worse: {'yes' if c4 else 'no'}; concordance {j['concordance']:+.5f} ({j['concordance_ci'][0]:+.5f} "
        f"to {j['concordance_ci'][1]:+.5f}) not resolved worse: {'yes' if c5 else 'no'}")
    say(f"   level, log(price / BSP): base mean {j['level']['b']['mean_log_ratio']:+.4f} median "
        f"{j['level']['b']['median_log_ratio']:+.4f}; levelled mean {j['level']['v']['mean_log_ratio']:+.4f} median "
        f"{j['level']['v']['median_log_ratio']:+.4f}")
    say(f"\n   READING: {'PASS' if all((c1, c2, c3, c4, c5)) else 'FAIL'}")
    k = summary.get("const")
    if k:
        say(f"   beside (const, not the reading): difference {k['delta']:+.4f} ({k['delta_ci'][0]:+.4f} to "
            f"{k['delta_ci'][1]:+.4f}), fold-clustered {k['fold_delta_ci'][0]:+.4f} to {k['fold_delta_ci'][1]:+.4f}")

# the level as it would be served: fitted on every development fold (none of the holdout)
head("5. the level fitted on every development fold (what a served file would hold; written to out/)")
final = {}
for mode in ("linear", "const"):
    cal = pl.fit(d["predicted_bfsp"], d["bfsp"], mode=mode)
    final[mode] = cal
    pl.save(cal, f"{OUT}/price_level_{mode}.json", source=src, date_from=str(d["race_date"].min()),
            date_to=str(d["race_date"].max()), tag="price-level-1130")
    say(f"   {mode}: a {cal['a']:+.4f}, b {cal['b']:+.4f}, {cal['n']:,} rows; in-sample mean |log(price/BSP)| "
        f"{cal['mae_before']:.4f} -> {cal['mae_after']:.4f}; level factor at 2.0 {np.exp(pl.shift([2.0], cal))[0]:.3f}, "
        f"at 10 {np.exp(pl.shift([10.0], cal))[0]:.3f}, at 50 {np.exp(pl.shift([50.0], cal))[0]:.3f}")

# --------------------------------------------------------------------------------- the guard, descriptive
head("6. DESCRIPTIVE ONLY (no reading): the trader's guard replayed on the live record with the level as its price")
try:
    db = os.environ.get("ASHCROFT_DB", "horse_racing.db")
    if not os.path.exists(db):
        raise FileNotFoundError(f"no data found: {db} is not here")
    con = sqlite3.connect(f"file:{os.path.abspath(db)}?mode=ro", uri=True)
    lo_ = pd.read_sql_query("SELECT * FROM live_orders WHERE mode = 'live' AND event = 'back' "
                            "AND race_date >= '2026-10-01'", con)
    say(f"   live_orders, live backs from 1 Oct: {len(lo_):,} rows, {lo_['race_date'].min()} to "
        f"{lo_['race_date'].max()}")
    for c in ("move", "best_back", "matched", "avg_price", "bsp", "clv", "asked"):
        lo_[c] = pd.to_numeric(lo_[c], errors="coerce")
    lo_["seq"] = pd.to_numeric(lo_["seq"], errors="coerce")
    lo_ = lo_.sort_values(["race_date", "ts", "seq"])
    first = lo_.drop_duplicates(["market_id", "selection_id"], keep="first").copy()
    n1 = len(first)
    first = first[np.isfinite(first["move"]) & (first["best_back"] > 1)]
    say(f"   first back a horse: {n1:,}; with a recorded move and best back {len(first):,} "
        f"(dropped {n1 - len(first):,})")
    first["pred"] = first["best_back"] / np.exp(first["move"])          # the predicted BFSP the trader read
    first["period"] = np.where(first["race_date"] >= "2026-10-20", "from 20 Oct (guard on)", "1-19 Oct (guard off)")
    for mode in ("linear", "const"):
        sh = pl.shift(first["pred"], final[mode])
        first[f"pass_{mode}"] = (first["move"] - sh) >= -1e-12
        first[f"sh_{mode}"] = sh
    first["pass_now"] = first["move"] >= -1e-12
    first["matched_v"] = first["matched"].fillna(0)
    first["clv_bsp"] = np.where(first["bsp"] > 1, first["avg_price"] / first["bsp"] - 1, np.nan)
    for mode in ("linear", "const"):
        say(f"\n   -- the {mode} level as the guard's price (descriptive):")
        rows = []
        for per, g in first.groupby("period"):
            for lab, sel in (("all first backs", g["pass_now"] | True),
                             ("passes today's guard", g["pass_now"]),
                             ("would pass with the level", g[f"pass_{mode}"]),
                             ("passes today, refused with the level", g["pass_now"] & ~g[f"pass_{mode}"])):
                x = g[sel]
                mt = x[x["matched_v"] > 0]
                rows.append({"period": per, "first backs": lab, "n": len(x), "matched": len(mt),
                             "stake_matched": round(float(mt["matched_v"].sum()), 2),
                             "clv_vs_bsp_mean": (round(float(mt["clv_bsp"].mean()), 4) if len(mt) else np.nan),
                             "level_shift_mean": round(float(x[f"sh_{mode}"].mean()), 4) if len(x) else np.nan})
        say(pd.DataFrame(rows).to_string(index=False))
    say("\n   descriptive only: the trader's other steps (ladder, top-ups, the bar) are not replayed; a back refused "
        "here may have been taken later at a longer price.")
except Exception as exc:  # noqa: BLE001
    say(f"   no data found for the guard replay: {type(exc).__name__}: {exc}")
    traceback.print_exc()
