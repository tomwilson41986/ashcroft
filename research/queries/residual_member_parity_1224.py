"""residual-member-parity-1224 (ledger, registered before its run; read-only): the residual member's file, and whether the 03:00 card feeds it
what the results table fed it when it passed.

1. THE FILE. model/residual_member.fit on the served recipe's out-of-sample prices (28 Dec 2024 to 27 Mar 2026) with the miss memory's frozen
   coefficients, trees chosen on February and March 2026: the form of residual-live-1224's resid_srv. Twice:
       all118   the served features residual-live-1224 read
       held85   those less the 33 whose value can differ between the card and the table (going, rider, late results, claim, stall): the
                judge's list (outputs/model_review_1224/attack_verdict.md)
2. THE CARD. On eight days of 29 Oct to 21 Dec 2026, taken a week or so apart, the first card fetched that morning (S3 racecards/) goes through
   the served path: prepare_and_predict on the history to two days before, with the switches predict.yml carries and the sectionals table the job
   refreshes first. Only the FEATURES are taken from it. The price is the one really served that morning (S3 predictions/, before the all-weather
   correction), because today's model was trained to 20 Dec 2026 and its own price of these races is in sample. The memory is added to it with misses
   to two days before, then the member (residual_member.maybe_apply). Beside it the same price with the member reading the results table's rows of the
   same runners (what residual-live-1224 read), so that only the inputs differ. The history is today's copy of the rows to two days before.

READING, each form, on the runners that ran, prices renormalised in the race, 90% intervals by resampling meetings, seed 7, at least six days and 1,500
runners. PARITY HOLDS when all three:
   a) with the member on the card the error is below the memory's (the point: eight days cannot resolve more; the interval is printed);
   b) card less table: the interval's upper end is at most +0.0019, all that the member added beyond its price curve on the live record;
   c) the two shifts correlate at 0.95 or more.
The form for the shadow column: all118 if it holds and the sectionals were refreshed, else held85 if that holds, else none until the cause is found.
Nothing is served and no bet is read. These days were read before by residual-live-1224: a check of the plumbing, not new evidence for the member.
Days from 22 Dec 2026 are never opened; the locked holdout is a horse's history only.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sqlite3
import subprocess
import sys
import time

os.environ["ASHCROFT_FEATURE_FIXES"], os.environ["CARD_AS_TABLE"] = "1130", "stall"          # as predict.yml serves
for _v in ("MISS_MEMORY_FILE", "MISS_MEMORY_REPLACE", "RESIDUAL_MEMBER_FILE", "RESIDUAL_MEMBER_REPLACE", "AW_MEMBER_FILE"):
    os.environ.pop(_v, None)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())
from betfair_prices import normalise_horse  # noqa: E402

T0 = time.time()
# spread first: if the time runs out, the days read still span the period
DAYS = ["2026-12-21", "2026-10-29", "2026-11-21", "2026-12-06", "2026-11-05", "2026-12-13", "2026-11-13", "2026-11-28"]
assert max(DAYS) < "2026-12-22" and min(DAYS) >= "2026-10-29"
BUDGET_MIN, A_DAY = 300, 32                       # the job stops at 330 minutes; a day's card takes 20 to 30
DB, TMP, OUT, MEMORY, HOLDOUT = "horse_racing.db", os.path.abspath("residual_parity_tmp"), "out/residual_member_parity_1224", "data/models/miss_memory.json", "2026-03-28"
SECTIONALS = f"{TMP}/sectionals.csv.gz"
KEY = ["race_date", "track", "race_time", "horse_name"]
FORMS = ("all118", "held85")
NOT_HELD = ["hm_h_plc_going", "hm_h_win_going", "hm_fig_avg_going", "going_experience", "first_at_going", "unexposure_score", "et_win", "et_rank",
            "im_level", "im_level_z", "cr_sum_m", "cr_sum_m_z", "rTJNFP", "jockeyWOArank", "db_x", "db_pred", "db_vs_mr", "db_x_vs_mr",
            "ff_l5_n5_nfp", "ff_l3_n5_nfp", "ff_l5_n5_wr", "ff_l3_n5_wr", "ff_l1_n5_nfp", "fl_l1_wins", "fl_l3_plc", "weight_vs_avg", "sc_runs",
            "draw_x_style", "draw_field_weight", "CIL10", "RPS", "racepacescore", "pred_pace_spread"]
pd.set_option("display.width", 200)


def say(*a):
    print(f"[{(time.time() - T0) / 60:5.0f}m]", *a, flush=True)


def earlier():
    """residual-live-1224's own script: its matrix route and its list of the served features."""
    s = importlib.util.spec_from_file_location("residual_live_1224", "research/queries/done/residual_live_1224.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def runner_key(x):
    return pd.to_datetime(x["race_date"]).dt.strftime("%Y-%m-%d") + "|" + x["horse_name"].map(normalise_horse)      # one run a horse a day, as the memory joins


def meta_file(form):
    return f"{OUT}/{form}/residual_member_meta.json"


# ---------------------------------------------------------------------------------------------- each stage in a process of its own (memory)
def stage_matrix():
    m, top = earlier().matrix_top("2024-12-28")
    m = m[(m["race_date"] < HOLDOUT) | m["race_date"].isin(DAYS)].reset_index(drop=True)
    m.to_parquet(f"{TMP}/top.parquet", index=False)
    json.dump(top, open(f"{TMP}/top.json", "w"))
    say(f"matrix rows kept {len(m):,}: {(m['race_date'] < HOLDOUT).sum():,} to fit on, {m['race_date'].isin(DAYS).sum():,} on the card days; {len(top)} features")


def stage_fit():
    from model import miss_memory as mm
    from model import residual_member as rm
    from research.strat100 import data_a
    live, coef = earlier(), json.load(open(MEMORY))["coef"]
    assert coef == live.COEF, "the memory's coefficients are not the ones the member passed on"
    top = json.load(open(f"{TMP}/top.json"))
    M = pd.read_parquet(f"{TMP}/top.parquet")
    o, src = data_a._oos_frame(live.OOS[0], live.OOS[1], {})
    o["race_date"] = o["race_date"].astype(str).str[:10]
    assert (o["race_date"] < HOLDOUT).all()
    o = o[(o["predicted_bfsp"] > 1) & (o["bfsp"] > 1)].drop_duplicates(KEY).reset_index(drop=True)
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    h = pd.read_sql_query("SELECT race_date, track, race_time, horse_name, jockey_name, trainer, race_type AS rt, race_code AS rc, dist_furlongs AS df "
                          "FROM race_results WHERE race_date >= ? AND race_date < ?", con, params=(o["race_date"].min(), HOLDOUT))
    con.close()
    h["race_date"] = h["race_date"].astype(str).str[:10]
    o = o[KEY + ["predicted_bfsp", "bfsp"]].merge(h.drop_duplicates(KEY), on=KEY, how="left", validate="one_to_one")
    rk = o["track"].astype(str) + "|" + o["race_time"].astype(str)
    s = mm.backtest(pd.DataFrame({"date": o["race_date"], "race": rk, "horse": o["horse_name"], "track": o["track"], "race_type": o["rt"], "code": o["rc"],
                                  "dist": o["df"], "price": o["predicted_bfsp"], "bsp": o["bfsp"], "jockey": o["jockey_name"], "trainer": o["trainer"]}), coef)
    w = o.merge(M, on=KEY, how="left", validate="one_to_one")
    w = w.assign(date=w["race_date"], race=rk, horse=w["horse_name"], race_type=w["rt"], bsp=w["bfsp"],
                 price=w["predicted_bfsp"] * np.exp(s.reindex(w.index).fillna(0.0)))
    e = np.abs(np.log(w["price"] / w["bsp"]))
    say(f"fit rows {len(w):,} ({src}); {w['date'].min()} to {w['date'].max()}; error with the memory {e.mean():.4f}; "
        f"no features on {w[[c for c in top if c != 'race_type_cat']].isna().all(axis=1).mean():.4f}")
    assert set(NOT_HELD) <= set(top), sorted(set(NOT_HELD) - set(top))
    for form, cols in (("all118", top), ("held85", [c for c in top if c not in NOT_HELD])):
        t = time.time()
        b, meta = rm.fit(w, cols, choose_from="2026-02-01", num_threads=os.cpu_count() or 2, tag=f"residual-member-1224 {form}",
                         source=f"research/queries/residual_member_parity_1224.py; {src}", memory={"file": MEMORY, "coef": coef})
        path = rm.save(b, meta, f"{OUT}/{form}")
        rm.load(path)
        g = pd.Series(b.feature_importance("gain"), index=b.feature_name())
        say(f"{form}: {len(cols)} features, {meta['trees']} trees, chosen on {meta['chosen_on']}, {meta['rows']:,} rows, {(time.time() - t) / 60:.1f} min; "
            f"gain {(g / g.sum()).sort_values(ascending=False).head(12).round(3).to_dict()}")


def stage_card(day):
    from daily_predictions import declared_runners
    from model import miss_memory as mm
    from model import residual_member as rm
    from model.blocks import sectionals
    from predict_bfsp_today import load_bfsp_model, load_historical, prepare_and_predict
    from research.strat100 import data_b

    def csv_of(k):
        raw = data_b._get(k)
        return pd.read_csv(io.BytesIO(raw), low_memory=False) if raw else pd.DataFrame()
    if os.path.exists(SECTIONALS):
        sectionals.TABLE_PATH = SECTIONALS
    keys = sorted(data_b._ls(f"racecards/{day}_"))
    if not keys:
        say(f"{day}: no data found: no stored card")
        return
    card = declared_runners(csv_of(keys[0]), quiet=True)
    if "headgear" in card.columns:
        card["headgear"] = card["headgear"].fillna("")                     # as fetched: a blank is '', a level of the vocabulary; read_csv makes it NaN
    last = (pd.Timestamp(day) - pd.Timedelta(days=2)).strftime("%Y-%m-%d")                 # the results loaded by 03:00 UTC
    hist = load_historical(DB, start_date="2018-01-01")
    hist["race_date"] = pd.to_datetime(hist["race_date"])
    hist = hist[hist["race_date"] <= pd.Timestamp(last)].reset_index(drop=True)
    model, cols, vocab = load_bfsp_model("data/models")
    got = prepare_and_predict(hist, card, model, cols, pd.Timestamp(day).date(), vocab)
    # THE PRICE is the one really served that morning, before the all-weather correction: data/models was trained through 20 Dec 2026, so its own
    # price of these races is in sample (error 0.29 and 0.25 on 21 Oct to 20 Dec, its meta, against 0.397 served) and says nothing of the member
    p = csv_of(f"predictions/{day}.csv")
    if not {"venue", "race_time", "runner_name", "predicted_bfsp"} <= set(p.columns):
        say(f"{day}: no data found: no predictions file")
        return
    px = pd.Series(np.nan, index=p.index)
    for c in mm.PRICE_COLS:
        if c in p.columns:
            px = px.fillna(pd.to_numeric(p[c], errors="coerce"))
    px = px.groupby(runner_key(p.assign(race_date=day, horse_name=p["runner_name"]))).last()
    got["p_now"], got["predicted_bfsp"] = got["predicted_bfsp"], runner_key(got).map(px).to_numpy(float)
    say(f"{day}: a served price for {got['predicted_bfsp'].notna().mean():.3f} of {len(got)} card runners")
    got = mm.maybe_apply(got, db=DB, file=MEMORY, replace=False, reader=lambda x: csv_of(f"predictions/{x}.csv") if x <= last else pd.DataFrame())
    top = json.load(open(f"{TMP}/top.json"))
    out = got[KEY + ["race_type", "predicted_bfsp", "p_now"] + [c for c in top if c in got.columns]].copy()
    if "predicted_bfsp_memory" not in got.columns:
        say(f"{day}: the memory did not apply")
        return
    out["p_mem"] = got["predicted_bfsp_memory"]
    for form in FORMS:
        r = rm.maybe_apply(got, file=meta_file(form), replace=False)
        if "predicted_bfsp_residual" not in r.columns:
            say(f"{day}: {form} did not apply: read as the price with the memory, which is what would stand")
        out[form] = r.get("predicted_bfsp_residual", got["predicted_bfsp_memory"])
    out["_k"], out["day"] = runner_key(out), day
    for c in top:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float) if c in out.columns else np.nan
    out["race_date"] = day
    out.to_parquet(f"{TMP}/card_{day}.parquet", index=False)
    say(f"{day}: {keys[0]}, {len(out)} runners, {out.groupby(['track', 'race_time']).ngroups} races; served features the card lacks {[c for c in top if c not in got.columns]}")


# ---------------------------------------------------------------------------------------------- the reading
def boot(x, race, n=10_000):
    g = pd.DataFrame({"x": np.asarray(x, float), "r": np.asarray(race)}).groupby("r")["x"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(7).integers(0, len(g), (n, len(g)))
    r = g[i, 0].sum(1) / g[i, 1].sum(1)
    return g[:, 0].sum() / g[:, 1].sum(), *np.quantile(r, [.05, .95])


def show(v):
    return f"{v[0]:+.4f} ({v[1]:+.4f} to {v[2]:+.4f})"


def compare():
    from model import residual_member as rm
    top = json.load(open(f"{TMP}/top.json"))
    files = [f"{TMP}/card_{d}.parquet" for d in DAYS if os.path.exists(f"{TMP}/card_{d}.parquet")]
    if not files:
        say("no data found: no card day was priced")
        return
    c = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    M = pd.read_parquet(f"{TMP}/top.parquet")
    M = M[M["race_date"].isin(c["day"].unique())].copy()
    M["_k"] = runner_key(M)
    con = sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)
    q = ",".join("?" * c["day"].nunique())
    res = pd.read_sql_query(f"SELECT race_date, track, race_time, horse_name, race_type, bfsp FROM race_results WHERE race_date IN ({q})", con,
                            params=tuple(c["day"].unique()))
    con.close()
    res["_k"], res["bsp"] = runner_key(res), pd.to_numeric(res["bfsp"], errors="coerce")
    res = res.drop_duplicates("_k")
    c["race"] = c["day"] + "|" + c["track"].astype(str) + "|" + c["race_time"].astype(str)
    # a horse on the day's card twice: its races go whole, or the table's member would read a shorter field than the card's
    twice = c["race"].isin(c.loc[c["_k"].duplicated(keep=False), "race"])
    say(f"races with a horse on the day's card twice, left out: {c.loc[twice, 'race'].nunique()} ({int(twice.sum())} runners)")
    c = c[~twice].reset_index(drop=True)
    c["bsp"] = c["_k"].map(res.set_index("_k")["bsp"])
    t = c[["_k"]].merge(M.drop_duplicates("_k")[["_k"] + top], on="_k", how="left")
    t["race_type"] = c["_k"].map(res.set_index("_k")["race_type"])
    t["race"], t["price"] = c["race"], c["p_mem"]
    for form in FORMS:
        b, meta = rm.load(meta_file(form))
        got = rm.apply(t, b, meta)
        c[f"{form}_table"], c[f"{form}_read"] = got["price_res"], got["res_known"]
        for side, x in (("card", c), ("table", t)):                       # the part of the shift the served features make, the price's shape left out
            X = rm.matrix(x.assign(race=c["race"], price=c["p_mem"]), meta["features"], meta["levels"])
            c[f"{form}_info_{side}"] = b.predict(X, pred_contrib=True)[:, len(rm.SHAPE):-1].sum(axis=1)
    ran = c["bsp"] > 1
    say(f"{c['day'].nunique()} days, {len(c):,} card runners, {int(ran.sum()):,} ran in {c.loc[ran, 'race'].nunique()} races; with the table's features "
        f"{t['price'].notna().sum() and float(c.loc[ran, 'all118_read'].mean()):.3f}")
    c["meet"] = c["day"] + "|" + c["track"].astype(str)
    priced = c["p_mem"].gt(1).groupby(c["race"]).transform("all")           # a race with a price missing keeps its prices in every arm
    say(f"card runners in a race with a served price missing, left out: {int((~priced).sum())}")
    d = c[ran & priced & c["all118_read"]].reset_index(drop=True)
    d = d[d.groupby("race")["bsp"].transform("size") > 1].reset_index(drop=True)
    norm = lambda p: (1 / p) / (1 / p).groupby(d["race"]).transform("sum")  # noqa: E731
    lb = np.log(norm(d["bsp"]))
    ln = {k: np.log(norm(d[k])) for k in ("predicted_bfsp", "p_mem", *FORMS, *(f"{f}_table" for f in FORMS))}
    err = {k: (v - lb).abs() for k, v in ln.items()}
    say(f"read on {len(d):,} runners in {d['race'].nunique()} races; error {({k: round(float(v.mean()), 4) for k, v in err.items()})}")
    say(f"the memory less the served price {show(boot(err['p_mem'] - err['predicted_bfsp'], d['race']))}")
    held, enough = {}, d["day"].nunique() >= 6 and len(d) >= 1500
    for f in FORMS:
        card, table, gap = (boot(err[a] - err[b], d["meet"]) for a, b in ((f, "p_mem"), (f"{f}_table", "p_mem"), (f, f"{f}_table")))
        zc, zt = ln[f] - ln["p_mem"], ln[f"{f}_table"] - ln["p_mem"]
        r = float(np.corrcoef(zc, zt)[0, 1])
        i_c, i_t = (d[f"{f}_info_{k}"] - d.groupby("race")[f"{f}_info_{k}"].transform("mean") for k in ("card", "table"))
        r_i = float(np.corrcoef(i_c, i_t)[0, 1])
        held[f] = enough and card[0] < 0 and gap[2] <= .0019 and r >= .95
        print(f"\n{f}: on the card less the memory {show(card)}; on the table less the memory {show(table)}; card less table {show(gap)}; share of the gain "
              f"kept {card[0] / table[0]:.2f}; shifts correlate {r:.3f}, their feature part {r_i:.3f}, |difference| median {(zc - zt).abs().median():.4f}, 95% {(zc - zt).abs().quantile(.95):.4f}; "
              f"PARITY {'HOLDS' if held[f] else 'NOT READ: too few days' if not enough else 'DOES NOT HOLD'}")
        print("   by day, card less the memory and card less table:", {k: (round(float(g.mean()), 4), round(float((err[f] - err[f + '_table'])[g.index].mean()), 4))
                                                                         for k, g in (err[f] - err["p_mem"]).groupby(d["day"])})
    say(f"on the card, held85 less all118 {show(boot(err['held85'] - err['all118'], d['meet']))}")
    fresh = os.path.exists(SECTIONALS)
    print(f"\nFORM FOR THE SHADOW: {next((f for f in FORMS if held[f] and (fresh or f != 'all118')), 'none')} (sectionals refreshed for the card: {fresh})")
    b, meta = rm.load(meta_file("all118"))
    for z in (d, t):                                     # the matrix numbers race types by its own list, the card by the model's: compare the text
        z["race_type_cat"] = z["race_type"].astype("string").map({v: float(k) for k, v in enumerate(meta["levels"]["race_type_cat"])}).astype(float)
    g = pd.Series(b.feature_importance("gain"), index=b.feature_name())
    x = t.set_index("_k").loc[d["_k"]].reset_index(drop=True)
    rows = []
    for k in top:
        a, z = d[k].to_numpy(float), pd.to_numeric(x[k], errors="coerce").to_numpy(float)
        same = (np.isnan(a) & np.isnan(z)) | (np.abs(a - z) <= 1e-6 + 1e-5 * np.abs(z))
        rows.append((k, round(float(g[k] / g.sum()), 4), round(1 - same.mean(), 3), round(float(np.isnan(a).mean()), 3), round(float(np.isnan(z).mean()), 3), k in NOT_HELD))
    s = pd.DataFrame(rows, columns=["input", "gain", "differs", "empty_card", "empty_table", "left_out_of_85"]).sort_values("differs", ascending=False)
    s.to_csv(f"{OUT}/inputs.csv", index=False)
    print(f"\ninputs, the card against the table, share of runners that differ (gain-weighted {(s['gain'] * s['differs']).sum() / s['gain'].sum():.3f}):")
    print(s.head(60).to_string(index=False))


def run(stage, *a, minutes=None):
    try:
        r = subprocess.run([sys.executable, __file__, stage, *a], capture_output=True, text=True, timeout=minutes and minutes * 60)
    except subprocess.TimeoutExpired:
        print(f"!! {stage} {a} stopped after {minutes:.0f} minutes", flush=True)
        return False
    print(r.stdout if stage == "compare" else r.stdout[-6000:], flush=True)
    keep = [x for x in r.stderr.splitlines() if any(k in x for k in ("miss memory", "residual member", "NOT applied", "SERVING CHECK", "Error", "error:"))]
    print("\n".join(x[:400] for x in keep[-12:]), flush=True)
    if r.returncode:
        print(f"!! {stage} {a} failed ({r.returncode}): {r.stderr[-2500:]}", flush=True)
    return r.returncode == 0


def main():
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if not run("matrix") or not run("fit"):
        raise SystemExit(1)
    say("the file is made")
    # the table the 03:00 job refreshes before it prices (predict.yml, "Refresh the sectionals table"): the committed one, which the matrix read, holds
    # 47,420 runs from July 2025 on, the served one 117,805 on 21 Dec 2026. Only the card reads the fresh one; a run after the card's day never enters
    try:
        z = subprocess.run([sys.executable, "scripts/build_sectionals.py", "--fetch", "--site", f"{TMP}/site", "--history-table",
                            "data/external/sectionals.csv.gz", "--out", f"{SECTIONALS}.part"], capture_output=True, text=True, timeout=1500)
        if z.returncode == 0:
            os.replace(f"{SECTIONALS}.part", SECTIONALS)                      # whole, or not there
        say(f"sectionals refreshed: {z.returncode == 0} {z.stdout[-120:].strip()} {z.stderr[-300:] if z.returncode else ''}")
    except subprocess.TimeoutExpired:
        say("sectionals NOT refreshed in 25 minutes: sc_runs on the card is the committed table's, not the served one's")
    longest = A_DAY
    for day in DAYS:
        used = (time.time() - T0) / 60
        if used + 1.1 * longest > BUDGET_MIN:
            say(f"time: stopped before {day}")
            break
        run("card", day, minutes=BUDGET_MIN - used)
        longest = max(longest, (time.time() - T0) / 60 - used)
        say(f"{day} done")
    run("compare")
    say("done")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    {"matrix": stage_matrix, "fit": stage_fit, "compare": compare}.get(what, main)() if what != "card" else stage_card(sys.argv[2])
