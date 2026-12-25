"""sum_card (ledger sum-card-1225, registered before its run; read-only): does the morning's first card give the frozen sum the number the results
table gave it?

leftover-live-1224 moved the price with the miss memory by one weighted sum of 1,416 columns (outputs/model_review_1224/leftover/) and made GBP+53.81 a
day more on the recorded books. Its numbers came from the results table's rows. Here, on the eight days of residual-member-parity-1224, one a job:

    card     the first card stored that morning (S3 racecards/), its declared runners, on the history to two days before, with the sectionals the 03:00 job
             refreshes, through predict_bfsp_today.prepare_and_predict asked for the lab's 1,460 features: it builds the nine newer blocks as it builds a
             served one (blocks.attach_as_trained). The number is leftover.number()'s arithmetic over the card's DECLARED runners of the race
    table    the number of leftover-live-1224, from leftover_export's artifact
    rebuilt  the same day's rows of race_results, their results taken away, on the history to the day before and the committed sectionals, as the lab had
             them, through the same path: the lab's live days stay shut. It says which columns differ from the card's; how well it repeats `table` is printed

ASHCROFT_FEATURE_FIXES=1224 is set before a build starts, and load_bfsp_model is never called: it would put the switch back to the served model's 1130. While
that model is served the sum needs a second build beside its own; each build's minutes and memory are printed for that. The vocabulary given to the build is the lab's own
text, so a category's code is the lab's; the form's levels are found in it by their text.
The price is the one served that morning before the memory, the memory added with misses to two days before; curve and sum as leftover_live_1224 moves them.

READING, read(folder) on the parts together, by hand: `PYTHONPATH=. python research/lab/done/sum_card.py read <folder>`. The runners that ran, prices
renormalised in the race, 90% intervals by resampling meetings, seed 7, at least six days and 1,500 runners. PARITY HOLDS when all three:
    a) the card's sum less the memory is below zero with its interval;
    b) card less table: the interval's upper end is at most +0.0025, a quarter of what the sum added;
    c) the two numbers correlate at 0.95 or more.
These days were read by leftover-live-1224: a check of the plumbing, no new evidence for the sum. What goes out (public): prices, numbers and column names with
one summary number each; the features stay in a temporary folder. Days from 22 Dec 2026 are never opened.
A line that starts with !! is a fault to look at before the reading, and read() prints them first: a block that says nothing on the card (missing, or one value a race) or
is much emptier there than in the lab, the sectionals not refreshed, the memory not applied, numbers that do not join. What can be missing is asked for before the builds.
"""
# needs: db
# needs: books
# parts: a b c d e g h i
from __future__ import annotations

import gc
import glob
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import pandas as pd

from model import miss_memory as mm
from research.lab import build, core, leftover as lo, linear as ln, pool
from research.lab.core import KEY, say
from research.strat100 import data_a, data_b

TAG, T0 = "sum-card-1225", time.time()
DAYS = dict(zip("abcdeghi", ["2026-12-21", "2026-10-29", "2026-11-21", "2026-12-06", "2026-11-05", "2026-12-13", "2026-11-13", "2026-11-28"]))
assert max(DAYS.values()) < "2026-12-22" and min(DAYS.values()) >= "2026-10-29"
LEFT, RUN = core.ROOT / "outputs/model_review_1224/leftover", 51686241102                      # the frozen form and curve; the run of the table's numbers
DB, MEMORY = "horse_racing.db", str(core.ROOT / "data/models/miss_memory.json")
SWITCHES = {"ASHCROFT_FEATURE_FIXES": build.FIXES, "CARD_AS_TABLE": "stall"}
OFF = ("MISS_MEMORY_FILE", "MISS_MEMORY_REPLACE", "RESIDUAL_MEMBER_FILE", "RESIDUAL_MEMBER_REPLACE", "AW_MEMBER_FILE", "SERVING_CHECKS_PATH")
RESULTS = ["placing_numerical", "place", "total_dst_bt", "distbt", "comment", "comptime", "comptime_numeric", "bfsp", "bfsp_place", "odds", "fav", "horse_prizewin"]
STOP, A_CARD = 305, 200                                                                         # minutes: the job's own limit, and a card's


# ---------------------------------------------------------------------------------------------- one build, in a process of its own
class Flat:
    """Stands in for the booster: only the features are wanted."""
    def predict(self, X, num_iteration=None):
        return np.zeros(len(X))


def csv_of(key) -> pd.DataFrame:
    raw = data_b._get(key)
    return pd.read_csv(io.BytesIO(raw), dtype={"race_time": str}, low_memory=False) if raw else pd.DataFrame()


def first_card(day) -> str:
    keys = sorted(k for k in data_b._ls(f"racecards/{day}_") if k.endswith(".csv"))
    if not keys:
        raise SystemExit(f"{day}: no data found: no stored card")
    return keys[0]


def the_served(day) -> pd.DataFrame:
    p = csv_of(f"predictions/{day}.csv")
    if not {"runner_name", "predicted_bfsp"} <= set(p.columns):
        raise SystemExit(f"{day}: no data found: no predictions file")
    return p


def watch() -> list:
    """The most this process has held, RAM and swap, GB: read every two seconds."""
    most = [0.0]

    def look():
        while True:
            most[0] = max(most[0], sum(map(int, re.findall(r"^Vm(?:RSS|Swap):\s+(\d+)", open("/proc/self/status").read(), re.M))) / 1e6)
            time.sleep(2)
    threading.Thread(target=look, daemon=True).start()
    return most


def features(side, day, tmp):
    """The lab's features of the day's runners, the card's or the rebuilt rows', into tmp (never under out/)."""
    import predict_bfsp_today as pt
    from model import feature_fixes
    from model.blocks import sectionals
    if feature_fixes.setting() != build.FIXES:
        raise SystemExit("the switch was not set before Python started")
    most, tic, want, at = watch(), time.time(), json.load(open(f"{tmp}/want.json")), pd.Timestamp(day)
    h, last = pt.load_historical(DB, start_date=build.START), at - pd.Timedelta(days=2)          # the results loaded by 03:00 UTC
    if side == "card":
        from daily_predictions import declared_runners
        key = first_card(day)
        other = os.environ.get("CARD_NAMES_FILE")                         # card_names.py: the same card, its races named
        got = pd.read_csv(other, dtype={"race_time": str}, low_memory=False) if other else csv_of(key)
        card = declared_runners(got, quiet=True)
        say(f"{day}: {key}, {len(got)} on it, {len(card)} declared")
        for c in ("headgear", "race_class", "race_name", "race_distance", "going_description", "prize_money", "trainer"):
            if c in card.columns and (c == "headgear" or not pd.api.types.is_numeric_dtype(card[c])):
                card[c] = card[c].fillna("")                              # as fetched: a blank is '' (a level of the headgear's vocabulary); read_csv makes it NaN
        h = h[h["race_date"] <= last].reset_index(drop=True)
        if os.path.exists(f"{tmp}/sectionals.csv.gz"):
            sectionals.TABLE_PATH = f"{tmp}/sectionals.csv.gz"
    else:
        on = h["race_date"].eq(at)                                        # the lab holds the runs with a usable price
        h = h[h["race_date"].lt(at) | (on & pd.to_numeric(h["bfsp"], errors="coerce").gt(1))].reset_index(drop=True)
        for c in [c for c in RESULTS if c in h.columns]:
            h[c] = h[c].mask(h["race_date"].eq(at))
        card = h.iloc[:0]
    say(f"{day} {side}: history of {int(h['race_date'].lt(at).sum()):,} runs, {h['race_date'].min():%Y-%m-%d} to {h.loc[h['race_date'].lt(at), 'race_date'].max():%Y-%m-%d}, "
        f"{int(h['race_date'].ge(at).sum())} rows of the day itself")
    got = pt.prepare_and_predict(h, card, Flat(), want["names"], at.date(), want["vocab"]).reset_index(drop=True)
    del h
    if feature_fixes.setting() != build.FIXES:
        raise SystemExit(f"the switch reads {feature_fixes.setting()!r} after the build")
    if len(got) != (len(card) or len(got)):
        say(f"!! {day}: {len(got)} rows came back for {len(card)} runners")
    seen = pt.LAST_SERVING_CHECKS or {}
    say(f"{day} {side}: features not built {seen.get('missing_features')}; empty for every runner {seen.get('all_nan_features')}; "
        f"levels outside the vocabulary {seen.get('unseen_categories')}")
    got["race_date"] = day
    out = pd.concat([got[KEY], got[want["names"]].apply(pd.to_numeric, errors="coerce").astype(np.float32)], axis=1)
    if side == "card":                                                    # the price: the parity check's own route
        p = the_served(day)
        px = pd.Series(np.nan, index=p.index)
        for c in [c for c in mm.PRICE_COLS if c in p.columns]:
            px = px.fillna(pd.to_numeric(p[c], errors="coerce"))
        got["predicted_bfsp"] = out["served"] = got["horse_name"].map(mm.horse_key).map(px.groupby(p["runner_name"].map(mm.horse_key)).last()).astype(float)
        got = mm.maybe_apply(got, db=DB, file=MEMORY, replace=False, reader=lambda x: csv_of(f"predictions/{x}.csv") if x <= str(last.date()) else pd.DataFrame())
        if "predicted_bfsp_memory" not in got.columns:                    # the numbers still stand; read() leaves a race without a price out
            say(f"!! {day}: THE MEMORY DID NOT APPLY: no price of this day can be read, its numbers can")
        out["memory"] = got["predicted_bfsp_memory"].astype(float) if "predicted_bfsp_memory" in got.columns else np.nan
    out.to_parquet(f"{tmp}/{side}.parquet", index=False)
    say(f"{day} {side}: {len(out)} runners, {len(want['names']):,} features in {(time.time() - tic) / 60:.1f} minutes, {most[0]:.1f} GB held at the most, RAM and swap "
        f"(the 03:00 job's runner has 16 GB of each)")


def child(side, day, tmp, minutes) -> bool:
    env = {k: v for k, v in os.environ.items() if k not in OFF} | SWITCHES
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__), "features", side, day, tmp], env=env, capture_output=True, text=True,
                           timeout=60 * minutes)
    except subprocess.TimeoutExpired:
        say(f"!! {side} stopped after {minutes:.0f} minutes")
        return False
    say(r.stdout.rstrip())
    for x in [x for x in r.stderr.splitlines() if "miss memory" in x or "NOT applied" in x or re.match(r"[\w.]+(Error|Exception): ", x)]:
        say(x[:300])
    if r.returncode:
        say(f"!! {side} failed ({r.returncode}): {r.stderr[-2500:]}")
    return r.returncode == 0


# ---------------------------------------------------------------------------------------------- the number
def the_form(lab) -> pd.DataFrame:
    """The frozen sum; a category's line under the code its TEXT has in this lab's vocabulary."""
    f = pd.read_csv(LEFT / "leftover_form_all_old.txt", sep="\t", keep_default_na=False, na_values={"low": [""], "high": [""]})
    for i, c in f["column"].items():
        name, is_level, k = c.partition("=")
        if is_level and k != "-1":
            f.loc[i, "column"] = f"{name}={lab.info['cats'][name].index(f.loc[i, 'level'])}"       # a level the lab does not know stops it here
    gone = {c.split("=")[0] for c in f["column"] if not c.startswith("missing:")} - set(lab.names)
    if gone:
        raise ValueError(f"the lab lacks {sorted(gone)[:8]}")
    return f


def parts(x, race, f, of) -> tuple:
    """(weight x value, a column a line of the form; each runner's number): leftover.number()'s arithmetic on a plain frame. of: a block's features."""
    g = np.unique(race, return_inverse=True)[1]
    W, m = np.empty((len(x), len(f))), g.max() + 1
    col = lambda n: np.where(np.isfinite(v := x[n].to_numpy(np.float32).astype(np.float64)), v, np.nan)  # noqa: E731
    for i, c in enumerate(f.itertuples(index=False)):
        name, is_level, k = c.column.partition("=")
        if c.column.startswith("missing:"):
            v = np.sum([np.isnan(col(n)) for n in of[c.block]], axis=0, dtype=float)
        else:
            v = col(name)
            v = np.where(np.isnan(v), np.nan, v == float(k)) if is_level else np.clip(v, c.low, c.high) if np.isfinite(c.low) else v
        W[:, i] = c.weight * np.nan_to_num(np.clip(ln.centre(v, g, m) / c.spread, -ln.CLIP, ln.CLIP))
    return W, ln.centre(W.sum(axis=1), g, m)


def still(W, usual) -> np.ndarray:
    return np.abs(W).max(0) <= 1e-6 * usual                               # one value a race, less its mean, is rounding and not 0


def silent(W, f, usual, x, holes, of, where) -> np.ndarray:
    """The columns that say nothing on this card (0 for every runner: missing for all, or one value a race) although they do in the lab, and by block how much of
    the usual weight x spread that is; shouted where a block is mostly silent, or much emptier than the lab's rows. `usual`: a column's spread x weight there."""
    dead = still(W, usual) & (usual > 0)
    t = pd.DataFrame({"block": f["block"], "columns": 1, "silent": dead, "w": usual, "gone": usual * dead}).groupby("block", sort=False).sum()
    t["silent_share"] = t["gone"] / t["w"]
    t["empty"], t["empty_in_the_lab"] = [x[of[b]].isna().mean().mean() for b in t.index], [holes[of[b]].mean() for b in t.index]
    t["newer"] = t.index.isin(build.NEWER)
    say(f"\n{where}: {int(dead.sum())} of {len(f):,} columns say nothing, {usual[dead].sum() / usual.sum():.4f} of the usual weight x spread: "
        f"{', '.join(f['column'][dead].head(40)) or 'none'}\n" + t.drop(columns=["w", "gone"]).round(3).to_string())
    for b, r in t.iterrows():
        if r["silent_share"] > .5 or r["empty"] > r["empty_in_the_lab"] + .15:
            say(f"!! {where}: BLOCK {b}{' (NEWER)' if r['newer'] else ''} IS {r['silent_share']:.0%} SILENT, {r['empty']:.0%} EMPTY ({r['empty_in_the_lab']:.0%} in the lab)")
    return dead


def the_races(x) -> np.ndarray:
    return (x["track"].astype(str) + "|" + x["race_time"].astype(str)).to_numpy()


def moved(race, price, shift, on=None) -> np.ndarray:
    """leftover_live_1224.moved: `price` times exp(shift) on the runners `on`, their part of the race's book kept; the others stay where they are."""
    on = np.ones(len(price), bool) if on is None else on
    x = price * np.exp(np.where(on, shift, 0.0))
    book = lambda c: pd.Series(np.where(on, 1 / c, 0.0)).groupby(race).transform("sum").to_numpy()  # noqa: E731
    return np.maximum(np.where(on, x * book(x) / np.where(on, book(price), 1.0), price), 1.01)


def the_table(day) -> pd.DataFrame:
    """The day's rows of race_results, the BSP and the table's number of each (`table`), one row a horse: a name there twice is in neither."""
    at = os.environ.get("LEFTOVER_DIR")                                   # a folder with the csv, or the artifact
    if at:
        raw = open(os.path.join(at, "leftover_live.csv"), "rb").read()
    else:
        for wait in (30, 120, 0):                                         # eight jobs ask GitHub for it in the same minutes
            try:
                z = next(z for a, z in data_a._artifact_zips(RUN, "lab-leftover_export", {}) if a == "lab-leftover_export")
                break
            except Exception as e:  # noqa: BLE001
                if not wait:
                    raise
                say(f"the numbers' artifact: {type(e).__name__}: {e}; again in {wait} s")
                time.sleep(wait)
        raw = z.read(next(n for n in z.namelist() if os.path.basename(n) == "leftover_live.csv"))
    N = pd.read_csv(io.BytesIO(raw), dtype={"race_time": str})
    N = N[N["race_date"] == day].rename(columns={"all_old": "table"})
    with sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True) as c:
        r = pd.read_sql_query("SELECT track, race_time, horse_name, bfsp FROM race_results WHERE race_date >= ? AND race_date < ?", c, params=(day, day + "~"))
    r = r.astype({"race_time": str}).merge(N[["track", "race_time", "horse_name", "table"]], on=["track", "race_time", "horse_name"], how="left")
    r["k"], r["in"], r["bsp"] = r["horse_name"].map(mm.horse_key), the_races(r), pd.to_numeric(r["bfsp"], errors="coerce")
    twice, ran, has = r["k"].duplicated(keep=False), r["bsp"] > 1, r["table"].notna()
    say(f"{day}: results {len(r)} rows, {int(ran.sum())} with a BSP; {int(has.sum())} of the table's {len(N)} numbers on them, {int(twice.sum())} of a name twice left out")
    if not len(N) or has.sum() < .9 * len(N) or has[ran].mean() < .9:
        raise SystemExit(f"{day}: no data found, or the table's numbers do not join the results")
    return r.loc[~twice, ["k", "in", "bsp", "table"]]


def the_prices(x, num, day, r) -> pd.DataFrame:
    """A line a declared runner: the prices, the BSP, ran or not, the card's number and the table's. x: the card's rows, a race's together; r: the_table's."""
    d = pd.DataFrame({"day": day, **{c: x[c].to_numpy() for c in ("track", "race_time", "horse_name", "served", "memory")}, "race": the_races(x), "card": num})
    d = d.assign(k=d["horse_name"].map(mm.horse_key)).merge(r, on="k", how="left", validate="many_to_one")
    stray = d["in"].notna() & d["in"].ne(d["race"].map(d.dropna(subset="in").groupby("race")["in"].agg(lambda v: v.mode().iloc[0])))
    d.loc[stray, ["bsp", "table"]] = np.nan                               # declared here, ran in another race
    d["ran"] = d["bsp"] > 1
    say(f"{day}: card {len(d)} runners in {d['race'].nunique()} races, {int(d['ran'].sum())} ran, {int(d['table'].notna().sum())} with a table's number, "
        f"{int(stray.sum())} ran in another race; no served price {int(d['served'].isna().sum())}, no price with the memory {int(d['memory'].isna().sum())}; in the results and not on the card "
        f"{int((r['bsp'].gt(1) & ~r['k'].isin(d['k'])).sum())}")
    if d.loc[d["ran"], "table"].notna().mean() < .9 or not d["ran"].any():
        say(f"!! {day}: THE TABLE'S NUMBERS DO NOT JOIN THE CARD")
    C, race, p = json.loads((LEFT / "leftover_live.json").read_text())["curve"], d["race"].to_numpy(), d["memory"].to_numpy()
    s = pool.starts(race)
    d["curve"] = moved(race, p, -(lo.terms(pool.soft(-np.log(p), s), s) / C["spread"]) @ np.array(C["weights"]))
    d["sum_card"] = moved(race, d["curve"].to_numpy(), -d["card"].to_numpy())
    d["sum_table"] = moved(race, d["curve"].to_numpy(), -d["table"].fillna(0.0).to_numpy(), d["table"].notna().to_numpy())     # no number: the curve's price
    return d


def the_columns(d, x, W, t, V, f, names, part, dead, usual):
    """Which columns make the difference, card (x, W) against rebuilt (t, V): the runners that ran, each side less its race's mean over them, as a horse
    withdrawn moves every mean and no price. One summary number a column goes out."""
    at = pd.Series(np.arange(len(t)), index=t["horse_name"].map(mm.horse_key))
    i = np.flatnonzero(d["table"].notna() & d["k"].isin(at.index[~at.index.duplicated(keep=False)]))
    j, s = at[d["k"].iloc[i]].to_numpy(), pool.starts(d["race"].to_numpy()[i])
    A, B, T = pool.centre(W[i], s), pool.centre(V[j], s), pool.centre(d["table"].to_numpy()[i], s)
    a, b, r = A.sum(1), B.sum(1), lambda u, v: np.corrcoef(u, v)[0, 1]
    say(f"\n{len(i)} runners. The rebuilt rows repeat the table's number: correlation {r(b, T):.4f}, largest difference {np.abs(b - T).max():.4f}, spread {T.std():.4f}.\n"
        f"The card's number and the rebuilt one correlate {r(a, b):.4f}; the variance of their difference is {np.mean((a - b) ** 2) / np.mean(b ** 2):.4f} of the number's")
    c = pd.DataFrame({"column": f["column"], "block": f["block"], "difference": np.abs(A - B).mean(0), "of_the_variance": (A - B).T @ (a - b) / (b @ b)})
    c[["column", "block", "difference"]].to_csv(core.out_dir() / f"sum_card_columns_{part}.csv", index=False, float_format="%.6f")
    g = c.assign(differ=c["difference"] > 1e-6).groupby("block").agg(columns=("differ", "size"), differ=("differ", "sum"), difference=("difference", "sum"),
                                                                     of_the_variance=("of_the_variance", "sum"))
    say("by block: columns, how many differ, the sum of their mean |weight x value| differences, the share of the number's variance that is their difference\n"
        + g.sort_values("of_the_variance", key=np.abs, ascending=False).round(4).to_string())
    say("the 60 columns whose weight x value differs most, card against rebuilt (mean |difference|)\n"
        + c.nlargest(60, "difference")[["column", "block", "difference"]].round(5).to_string(index=False))
    e, z = x[names].iloc[i].isna().mean(), t[names].iloc[j].isna().mean()
    more = (e - z)[e - z > .005].sort_values(ascending=False)
    say(f"columns that say nothing on the card and do on the rebuilt rows: {', '.join(f['column'][dead & ~still(V, usual)]) or 'none'}\n"
        f"features empty on the card for every runner and not on the rebuilt rows: {[n for n in names if e[n] == 1 > z[n]] or 'none'}\n"
        f"{len(more)} features more often empty on the card, the share of runners more: {', '.join(f'{n} {v:.3f}' for n, v in more.head(60).items()) or 'none'}")


def the_blend(d, x, t, names, part):
    """Beside, no reading: the features' part of the market blend's trees that passed (stage2-all-live-1224) on the card's features and on the rebuilt rows', the
    same runners and prices on both sides; the memory's price stands in for the book. One number a runner goes out."""
    import lzma

    import lightgbm as lgb
    sys.path.insert(0, str(core.ROOT / "research/lab/done"))
    from stage2_live import one
    at = core.ROOT / "outputs/model_review_1224/second_stage"
    A, S = (lgb.Booster(model_str=lzma.decompress((at / f"stage2_all_{k}.txt.xz").read_bytes()).decode()) for k in "AS")
    if A.num_feature() != len(names) + 12:
        raise ValueError(f"the trees read {A.num_feature()} columns, the lab has {len(names)} and the shape's eleven and a flag")
    k = pd.Series(np.arange(len(t)), index=t["horse_name"].map(mm.horse_key))
    k = k[~k.index.duplicated(keep=False)]
    d = d.assign(j=d["k"].map(k), i=np.arange(len(d)))
    d = d[d["j"].notna() & (d["memory"] > 1)]
    d = d[d.groupby("race")["i"].transform("size") > 1]
    shape = np.concatenate([one(p, p) for p in (g["memory"].to_numpy(float) for _, g in d.groupby("race", sort=False))])
    d = pd.concat([g for _, g in d.groupby("race", sort=False)])
    part_of = lambda v: A.predict(np.column_stack([shape, v, np.zeros(len(v), np.float32)]), raw_score=True) - S.predict(shape, raw_score=True)  # noqa: E731
    d["blend_card"], d["blend_rebuilt"] = part_of(x[names].to_numpy(np.float32)[d["i"]]), part_of(t[names].to_numpy(np.float32)[d["j"].astype(int)])
    a, b = (d[c] - d.groupby("race")[c].transform("mean") for c in ("blend_card", "blend_rebuilt"))
    say(f"\nTHE BLEND'S FEATURES' PART, {len(d)} runners in {d['race'].nunique()} races: card and rebuilt rows correlate {a.corr(b):.4f} less their race's mean; "
        f"|difference| median {(a - b).abs().median():.4f}, 95% {(a - b).abs().quantile(.95):.4f}, spread {b.std():.4f}")
    d[["day", "track", "race_time", "horse_name", "blend_card", "blend_rebuilt"]].to_csv(core.out_dir() / f"sum_card_blend_{part}.csv", index=False, float_format="%.6g")


def run():
    part = os.environ.get("LAB_FOLD", "")
    if part not in DAYS:
        raise SystemExit(f"LAB_FOLD is {part!r}: a part is one of {', '.join(DAYS)}")
    lo.registered(TAG)                                                    # before a row of these days is opened
    if json.loads(open(MEMORY).read())["coef"] != json.loads((LEFT / "leftover_live.json").read_text())["memory"]:
        raise ValueError("the miss memory in the repository is not the one the sum was fitted on")
    day, tmp = DAYS[part], tempfile.mkdtemp(prefix="sum_card_")
    r = the_table(day)                                                    # what can be missing is asked for before the hour of building
    say(f"{day}: the card {first_card(day)}; {len(the_served(day))} prices served")
    lab = core.open_lab()
    f, names, of = the_form(lab), lab.names, {b: lab.names_of(b) for b in lab.groups()}
    rows = np.flatnonzero(lab.race > lab.race[-1] - 400)                  # the last 400 races of the development rows
    X = pd.DataFrame(lab.X(rows), columns=names)
    W, num = parts(X, lab.race[rows], f, of)
    off, usual, holes = np.abs(num - lo.number(lab, rows, f)).max(), np.sqrt(np.mean(W ** 2, 0)), X.isna().mean()
    say(f"the arithmetic against leftover.number() on {len(rows):,} lab rows: {off:.1e} apart at most; matrix {lab.info.get('key')} (the form's 94aed264183cc6b5d26d)")
    if off > 1e-6:
        raise ValueError("the plain frame's arithmetic is not leftover.number()'s")
    with open(f"{tmp}/want.json", "w") as w:
        json.dump({"names": names, "vocab": {c.removesuffix("_cat"): v for c, v in lab.info["cats"].items()}}, w)
    del lab, X, W
    gc.collect()                                                          # the build wants the machine
    try:
        z = subprocess.run([sys.executable, "scripts/build_sectionals.py", "--fetch", "--site", f"{tmp}/site", "--history-table", "data/external/sectionals.csv.gz",
                            "--out", f"{tmp}/fresh"], capture_output=True, text=True, timeout=1500)
        if z.returncode == 0:
            os.replace(f"{tmp}/fresh", f"{tmp}/sectionals.csv.gz")        # whole, or not there
        say(f"sectionals refreshed: True {z.stdout[-100:].strip()}" if z.returncode == 0 else f"!! SECTIONALS NOT REFRESHED: the card reads the committed table: {z.stderr[-300:]}")
    except subprocess.TimeoutExpired:
        say("!! SECTIONALS NOT REFRESHED in 25 minutes: the card reads the committed table")
    if not child("card", day, tmp, A_CARD):
        raise SystemExit(1)
    x = pd.read_parquet(f"{tmp}/card.parquet")
    x = x.sort_values(["track", "race_time"], kind="stable").reset_index(drop=True)
    W, num = parts(x, the_races(x), f, of)
    d = the_prices(x, num, day, r)
    d[["day", "track", "race_time", "horse_name", "served", "memory", "bsp", "ran", "card", "table", "curve", "sum_card", "sum_table"]].to_csv(
        core.out_dir() / f"sum_card_{part}.csv", index=False, float_format="%.6g")
    dead = silent(W, f, usual, x, holes, of, f"{day} card")
    if child("rebuilt", day, tmp, max(1, STOP - (time.time() - T0) / 60)):
        t = pd.read_parquet(f"{tmp}/rebuilt.parquet")
        the_columns(d, x, W, t, parts(t, the_races(t), f, of)[0], f, names, part, dead, usual)
        try:
            the_blend(d, x, t, names, part)
        except Exception as e:  # noqa: BLE001 - it is beside the reading, which stands without it
            say(f"!! the blend's part was not compared: {type(e).__name__}: {e}")
    else:
        say("!! no rebuilt rows: which columns differ is not known for this day; its prices and numbers stand")


# ---------------------------------------------------------------------------------------------- the reading, by hand
def boot(v, meet, n=10_000) -> tuple:
    g = pd.DataFrame({"v": np.asarray(v, float), "m": np.asarray(meet)}).groupby("m")["v"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(7).integers(0, len(g), (n, len(g)))
    return g[:, 0].sum() / g[:, 1].sum(), *np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [.05, .95])


def read(folder) -> dict:
    files = sorted(glob.glob(f"{folder}/**/sum_card_[a-i].csv", recursive=True))
    for p in sorted(glob.glob(f"{folder}/**/sum_card_[a-i].txt", recursive=True)):              # what a part shouted, and what its builds took
        say("\n".join(x[:300] for x in open(p) if x.startswith("!!") or "GB held at the most" in x or "history of" in x).replace("\n\n", "\n"))
    d = pd.concat([pd.read_csv(p, dtype={"race_time": str}) for p in files], ignore_index=True)
    d["race"], d["meet"] = d["day"] + "|" + the_races(d), d["day"] + "|" + d["track"]
    if d.duplicated(["race", "horse_name"]).any():
        raise ValueError("a day is there twice")
    of = lambda bad: d["race"].isin(d.loc[bad, "race"])  # noqa: E731
    unpriced, twice = of(~(d["memory"] > 1)), of(d.duplicated(["day", "horse_name"], keep=False))
    d["field"] = np.where(of(~d["ran"]), "one or more", "no non-runner")
    say(f"{len(files)} parts, {d['day'].nunique()} of {len(DAYS)} days, {d['day'].min()} to {d['day'].max()}: {len(d):,} declared runners in {d['race'].nunique()} races, "
        f"{int(d['ran'].sum()):,} ran; left out, whole races: {int(unpriced.sum())} runners where a price is missing, {int((twice & ~unpriced).sum())} where a horse is on "
        f"the day's card twice; ran without a table's number {int((d['ran'] & d['table'].isna()).sum())} (it keeps the curve's price)")
    if d.loc[d["ran"], "table"].notna().mean() < .9:
        raise ValueError("the table's numbers do not join the runners that ran: nothing is read")
    d = d[d["ran"] & ~unpriced & ~twice]
    d = d[d.groupby("race")["ran"].transform("size") > 1].reset_index(drop=True)
    share = lambda p: np.log((1 / p) / (1 / p).groupby(d["race"]).transform("sum"))  # noqa: E731
    err = {k: (share(d[k]) - share(d["bsp"])).abs() for k in ("served", "memory", "curve", "sum_card", "sum_table")}
    iv = lambda a, b, on=slice(None): "{:+.4f} ({:+.4f} to {:+.4f})".format(*boot((err[a] - err[b])[on], d["meet"][on]))  # noqa: E731
    say(f"read on {len(d):,} runners in {d['race'].nunique()} races at {d['meet'].nunique()} meetings; error {({k: round(float(v.mean()), 4) for k, v in err.items()})}")
    for k, a, b in (("the card's sum less the memory", "sum_card", "memory"), ("the table's sum less the memory", "sum_table", "memory"),
                    ("card less table", "sum_card", "sum_table"), ("the card's sum less the curve", "sum_card", "curve")):
        say(f"   {k}: {iv(a, b)}")
    say(f"   the share of the table's gain on the memory that the card keeps: {(err['sum_card'] - err['memory']).mean() / (err['sum_table'] - err['memory']).mean():.2f}")
    both = d[d["table"].notna()]
    r, (c, t) = float(both["card"].corr(both["table"])), (both[k] - both.groupby("race")[k].transform("mean") for k in ("card", "table"))
    gap = (c - t).abs()
    say(f"   the numbers correlate {r:.4f} as made, {c.corr(t):.4f} less their race's mean over the runners that ran; |difference| of those median {gap.median():.4f}, "
        f"95% {gap.quantile(.95):.4f}, spread {t.std():.4f}")
    for k, g in [x for by in ("field", "day") for x in d.groupby(by)]:
        n = both.loc[both.index.intersection(g.index)]
        say(f"   {k} ({len(g):,}): card's less the memory {iv('sum_card', 'memory', g.index)}; table's {iv('sum_table', 'memory', g.index)}; "
            f"card less table {iv('sum_card', 'sum_table', g.index)}; correlate {n['card'].corr(n['table']):.4f}")
    a, b = (boot(err["sum_card"] - err[k], d["meet"]) for k in ("memory", "sum_table"))
    got = {"a": bool(a[2] < 0), "b": bool(b[2] <= .0025), "c": r >= .95, "enough": d["day"].nunique() >= 6 and len(d) >= 1500}
    say(f"PARITY {'HOLDS' if all(got.values()) else 'NOT READ: too few days' if not got['enough'] else 'DOES NOT HOLD'} {got}")
    more = [pd.read_csv(p) for p in sorted(glob.glob(f"{folder}/**/sum_card_columns_[a-i].csv", recursive=True))]
    if more:
        m = pd.concat(more).groupby(["column", "block"], sort=False)["difference"].mean().reset_index()
        say(f"the 30 columns that differ most over {len(more)} days (mean |weight x value| difference)\n" + m.nlargest(30, "difference").round(5).to_string(index=False))
    return got


if __name__ == "__main__":
    if sys.argv[1:2] == ["features"]:
        features(*sys.argv[2:5])
    elif sys.argv[1:2] == ["read"]:
        read(sys.argv[2])
    else:
        core.main(run)
