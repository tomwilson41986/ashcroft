"""aw-parity-1222 (aw_member_parity_1207.py on the refit member and the new blend, the feature fixes on): the served all-weather correction (model/aw_member.py) against the research path
that fitted it, on real all-weather days of the development window. Read-only; a check, not a test.

For each day D of 20-27 Mar 2026 (the last development days; the holdout from 28 Mar is never read): the serving
path builds the member's inputs from race_results 2018..D with D's own results blanked (a card, as the morning sees
it); the research path (research/aw_features.build, as aw-member-fit-1207 read it) holds the same runners' inputs
from the whole development history. Then both factors on the new blend's out-of-sample price for those runners, with the
fitted member in data/models/aw_member/. PASS if every all-weather runner of the out-of-sample file on those days is
matched and the factors agree to 1e-9 (inputs printed where they differ). Also the wall time and the peak memory of
the serving path on one day.
"""
from __future__ import annotations

import os
import resource
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
os.environ["ASHCROFT_FEATURE_FIXES"] = "1130"      # as the new model is served
from model import aw_member as am  # noqa: E402
from research.aw_features import HOLDOUT_FROM, KEY, build  # noqa: E402

DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-03-20", "2026-03-27")]
META = "data/models/aw_member/aw_member_meta.json"


def say(*a):
    print(*a, flush=True)


booster, meta = am.load(META)
h, INTENT = build(say=say)
from research.strat100 import data_a  # noqa: E402

oos, _ = data_a._oos_frame("oos_gate_fxhm.csv", [(50990998426, "research-iter135")], {})
oos["race_date"] = oos["race_date"].astype(str).str[:10]
oos = oos[oos["race_date"].isin(DAYS)].copy()
oos["predicted_bfsp"] = pd.to_numeric(oos["predicted_bfsp"], errors="coerce")
FEAT = ["code", "trk", "class", "kind", "last surface", "draw_pct", "p_lead", "pred_epf", "shape_exp_leaders",
        "lead_rank", "aw_before", "dsl", "official_rating", "month", "dist_furlongs"] + INTENT
oos = oos.drop(columns=[c for c in FEAT if c in oos.columns])           # as aw-member-fit-1207: the history's columns
r_in = oos.merge(h[KEY + ["code", "trk", "class", "kind", "last surface", "draw_pct", "p_lead", "pred_epf",
                          "shape_exp_leaders", "lead_rank", "aw_before", "dsl", "official_rating", "month",
                          "dist_furlongs"] + INTENT].drop_duplicates(KEY), on=KEY, how="left")
r_in = r_in[r_in["code"] == "aw"].copy()
r_in["dist"] = pd.to_numeric(r_in["dist_furlongs"], errors="coerce")
race = r_in["race_date"] + "|" + r_in["track"] + "|" + r_in["race_time"].astype(str)
say(f"out-of-sample all-weather runners on {DAYS[0]}..{DAYS[-1]}: {len(r_in):,}")

con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
cols = {r[1] for r in con.execute("PRAGMA table_info(race_results)")}
use = [c for c in am.HIST_COLS if c in cols]
rows, worst, t_one, mem_one = [], 0.0, None, None
for D in DAYS:
    o = r_in[r_in["race_date"] == D]
    if o.empty:
        continue
    fr = pd.read_sql_query(f"SELECT {', '.join(use)} FROM race_results WHERE race_date >= '2018-01-01' AND race_date <= ?",
                           con, params=(D,))
    fr["race_date"] = fr["race_date"].astype(str).str[:10]
    assert (fr["race_date"] < HOLDOUT_FROM).all()
    mask = (fr["race_date"] == D).to_numpy()
    for c in ("placing_numerical", "total_dst_bt", "comment", "bfsp"):
        fr.loc[mask, c] = np.nan                                     # the card: no result of its own day
    t0 = time.time()
    s_in = am.card_inputs(fr, mask, meta, db=None)
    if t_one is None:
        t_one, mem_one = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    tgt = o[KEY + ["predicted_bfsp"]].copy()
    k = am._keys(tgt)
    m = k.merge(s_in, on=KEY, how="left")
    m.index = tgt.index
    m["nrun"] = (k["race_date"] + "|" + k["track"] + "|" + k["race_time"]).map(
        (k["race_date"] + "|" + k["track"] + "|" + k["race_time"]).value_counts()).to_numpy()
    f_s = am.factors(m.assign(code=m["code"].fillna("?")), tgt["predicted_bfsp"], booster, meta)
    rr = o.copy()
    rr["nrun"] = race[o.index].map(race[o.index].value_counts()).to_numpy()
    f_r = am.factors(rr, rr["predicted_bfsp"], booster, meta)
    d = np.abs(f_s.to_numpy() - f_r.to_numpy())
    worst = max(worst, float(np.nanmax(d)))
    diff_cols = [c for c in meta["numeric"] + meta["categorical"] if c not in ("lp", "nrun")
                 and not np.allclose(pd.to_numeric(m[c], errors="coerce").fillna(-999).to_numpy(float)
                                     if c in meta["numeric"] else 0,
                                     pd.to_numeric(rr[c], errors="coerce").fillna(-999).to_numpy(float)
                                     if c in meta["numeric"] else 0, atol=1e-9)]
    cat_diff = [c for c in meta["categorical"] if (m[c].astype(str).to_numpy() != rr[c].astype(str).to_numpy()).any()]
    rows.append({"day": D, "runners": len(o), "matched": int(m["code"].notna().sum()), "max |factor diff|": float(np.nanmax(d)),
                 "median factor": float(np.median(f_s)), "inputs that differ": ",".join(diff_cols + cat_diff) or "-"})
con.close()
t = pd.DataFrame(rows)
say(t.to_string(index=False))
ok = len(t) and (t["runners"] == t["matched"]).all() and worst <= 1e-9
say(f"\nserving path on one day: {t_one:.0f}s, peak memory {mem_one:.1f} GB (this process)")
say(f"PARITY: {'PASS' if ok else 'FAIL'} (worst factor difference {worst:.2e})")
