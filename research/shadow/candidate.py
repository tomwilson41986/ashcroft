"""The candidate's second version (ledger lab-cand-v2-1225) priced on each morning's first card: a SHADOW for the forward test candidate-forward-1225.

    python -m research.shadow.candidate --setup                 the frozen texts of the lab's runs into s3://<bucket>/shadow/candidate_v2/model/ (once)
    python -m research.shadow.candidate [--day 2026-12-27]      the day's first stored card priced into s3://<bucket>/shadow/candidate_v2/<day>.csv, and what it was made
                                                                from into <day>.json; a day of the test is written once, and under late/ when it was priced after 11:00

It places no bet, changes no served price and is read by no live job. Nothing here compares a price with a result: the days from 26 December 2026 are read once, on or
after 1 March 2027, by the test that registered them. What goes out is one line a runner: four boosters' prices, their pool, the last-five-runs layer's price.

A morning: the first card stored, its declared runners, history to two days before, the sectionals refreshed by the workflow as the 03:00 job does; the lab's 1,460
features through predict_bfsp_today.prepare_and_predict under ASHCROFT_FEATURE_FIXES=1224 with the lab's vocabulary (research/lab/done/sum_card.py's path); the boosters
(research/lab/frozen.py), the pool's weights by price, the layer reading our own pooled price on every earlier run to two days before. A feature no training runner was
ever without (the trip) that the card lacks is filled as the served path fills it (predict_bfsp_today.fill_never_missing). The code is pinned by the workflow: the features
under frozen boosters must not change under them.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from model import miss_memory as mm
from model import seq_layer as sl
from research.lab import build, core, frozen, pool
from research.lab.core import KEY, ROOT, say
from research.strat100 import data_a, data_b

sys.path.insert(0, str(ROOT / "research/lab/done"))

DB, HOME = "horse_racing.db", "shadow/candidate_v2"
FIT, LAYER = 51722921428, 51723124458                                       # the lab's runs: cand_fit, cand_layer
BLIND = {"main": ("live_prices_m", 51692347562, "main"), "ce": ("live_prices_c", 51692347562, "ce"), "main_plain": ("live_prices_plain_p", 51700185362, "main"),
         "ce_plain": ("cand_fit_h", FIT, "ce_plain")}                      # 1 October to 21 December 2026, priced blind by fits that ended on 27 March: the layer's misses there
RACE = ["race_type", "race_code", "race_name", "surface_type", "going_description", "dist_furlongs", "race_class"]
SWITCHES = {"ASHCROFT_FEATURE_FIXES": build.FIXES, "CARD_AS_TABLE": "stall"}
OFF = ("MISS_MEMORY_FILE", "MISS_MEMORY_REPLACE", "RESIDUAL_MEMBER_FILE", "RESIDUAL_MEMBER_REPLACE", "AW_MEMBER_FILE", "SERVING_CHECKS_PATH")
FIRST, LATE = "2026-12-26", 11                                            # the test's first day; the London hour from which a price of the day is a late one


def put(key, raw: bytes, once=False) -> bool:
    """once: a file that is there already stays, whatever the listing said; False then."""
    from botocore.exceptions import ClientError
    from research.arms import core as ac
    try:
        ac.s3().put_object(Bucket=ac.bucket(), Key=f"{HOME}/{key}", Body=raw, **({"IfNoneMatch": "*"} if once else {}))
        return True
    except ClientError as e:
        if once and e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") in (409, 412):
            return False
        raise


def must_get(key) -> bytes:
    """An object that is listed: read, or an error; a fault of S3 is never a day without a file."""
    for wait in (5, 20, 0):
        if (raw := data_b._get(key)) is not None:
            return raw
        time.sleep(wait)
    raise SystemExit(f"{key} is listed and could not be read: nothing is priced")


def held() -> dict:
    """{day: the key of its prices}: the morning's own, else the late one."""
    keys = [k for k in data_b._ls(f"{HOME}/") if re.fullmatch(rf"{HOME}/(late/)?20\d\d-\d\d-\d\d\.csv", k)]
    return {k[-14:-4]: k for k in sorted(keys, key=lambda k: "/late/" not in k)}


def races(x) -> np.ndarray:
    return (x["track"].astype(str) + "|" + x["race_time"].astype(str)).to_numpy()


def pooled(L, race, P) -> np.ndarray:
    """The pool's log share of the runners (rows x members, in any order), P: pool.json."""
    o = np.argsort(np.asarray(race), kind="stable")
    p = pool.Pool(P["form"])
    p.w, out = np.array(P["weights"]), np.empty(len(o))
    out[o] = p.predict(np.asarray(L)[o], pool.starts(np.asarray(race)[o]))
    return out


# ---------------------------------------------------------------------------------------------- once
def artifact(run, name) -> zipfile.ZipFile:
    got = [z for a, z in data_a._artifact_zips(run, name, {}) if a == name]
    if not got:
        raise SystemExit(f"no data found: run {run} has no artifact {name}")
    return got[0]


def setup() -> None:
    files = {}
    for part in "mcpq":
        z = artifact(FIT, f"lab-cand_fit_{part}")
        files |= {os.path.basename(n): z.read(n) for n in z.namelist() if os.path.basename(n).startswith("frozen_")}
    z = artifact(LAYER, "lab-cand_layer")
    for n in z.namelist():
        base = os.path.basename(n)
        if base in ("pool.json", "past_prices.csv", "layer.json") or re.fullmatch(r"(trees_\d\.txt|net_\d\.json)", base):
            files[base] = z.read(n)
    P = json.loads(files["pool.json"])
    want = {f"frozen_{m}.{x}" for m in P["members"] for x in ("txt", "json")} | {"frozen_main_ridge.csv", "frozen_main_plain_sum.csv", "frozen_lab.json", "trees_0.txt", "trees_1.txt",
                                                                               "net_0.json", "net_1.json"}
    if lost := want - set(files):
        raise SystemExit(f"no data found: {sorted(lost)}")
    d = None
    for name, (file, run, col) in BLIND.items():
        z = artifact(run, f"lab-{file}")
        x = pd.read_csv(io.BytesIO(z.read(next(n for n in z.namelist() if os.path.basename(n) == f"{file}.csv"))), dtype={k: str for k in KEY})[KEY + [col]].rename(columns={col: name})
        d = x if d is None else d.merge(x, on=KEY, how="outer", validate="one_to_one")
    d["race"] = d["race_date"] + "|" + races(d)
    whole = d[list(BLIND)].notna().all(axis=1).groupby(d["race"]).transform("all")
    say(f"blind prices of {d['race_date'].min()} to {d['race_date'].max()}: {len(d):,} runners, {int((~whole).sum())} in a race with one missing, left out")
    d = d[whole].reset_index(drop=True)
    d["price"] = np.exp(-pooled(-np.log(d[P["members"]].to_numpy(float)), d["race"].to_numpy(), P))
    past = pd.concat([pd.read_csv(io.BytesIO(files.pop("past_prices.csv")), dtype={k: str for k in KEY}), d[KEY + ["price"]]], ignore_index=True)
    if past.duplicated(KEY).any() or past["race_date"].between(core.HOLDOUT, "2026-09-30").any() or past["race_date"].max() > core.LAST:
        raise SystemExit("the price history holds a runner twice, a locked day or a day of the test")
    if len(seen := {json.loads(files[f"frozen_{m}.json"]).get("matrix") for m in P["members"]}) != 1:
        raise SystemExit(f"the boosters come from {len(seen)} matrices: {seen}")
    files["past_prices.csv.gz"] = gzip.compress(past.to_csv(index=False, float_format="%.8g").encode())
    files["memory.json"] = json.dumps(json.loads(sl.COEF_FILE.read_text())["coef"]).encode()             # the coefficients the layer was taught with
    for name, raw in sorted(files.items()):
        put(f"model/{name}", raw)
        say(f"   {name}: {len(raw) / 1e6:.2f} MB")
    say(f"{len(files)} files in {HOME}/model; {len(past):,} earlier runs with a price of ours, {past['race_date'].min()} to {past['race_date'].max()}")


def the_model(folder) -> dict:
    """Everything setup() stored, read back from S3 into folder."""
    keys, digest = data_b._ls(f"{HOME}/model/"), hashlib.sha256()
    if f"{HOME}/model/pool.json" not in keys:
        raise SystemExit("no data found: no frozen model; run --setup first")
    for k in sorted(keys):
        raw = must_get(k)
        digest.update(raw)
        (Path(folder) / os.path.basename(k)).write_bytes(raw)
    for f in Path(folder).glob("net_*.json"):
        np.savez(f.with_suffix(".npz"), **{k: np.array(v["values"], v["dtype"]).reshape(v["shape"]) for k, v in json.loads(f.read_text()).items()})
    P, L = (json.loads((Path(folder) / n).read_text()) for n in ("pool.json", "frozen_lab.json"))
    return {"pool": P, "lab": L, "layer": sl.load(folder), "members": {m: frozen.load(folder, m) for m in P["members"]}, "sha256": digest.hexdigest(),
            "coef": json.loads((Path(folder) / "memory.json").read_text()), "past": pd.read_csv(Path(folder) / "past_prices.csv.gz", dtype={k: str for k in KEY})}


def filled(told: dict):
    """frozen.price's fill: the served path's own (a trip a card lacks is the median of its race, else of the card, never 0 furlongs)."""
    import predict_bfsp_today as pt

    def fill(f, race, m):
        if "profile" not in m:
            q, names = pt.booster_profile(pt._PROFILE_LINE.finditer(m["booster"].model_to_string())), m["columns"]
            at = {f"Column_{i}": n for i, n in enumerate(names)}
            m["profile"] = SimpleNamespace(serving_profile={"never_missing": [at.get(n, n) for n in q["never_missing"]], "ranges": {at.get(n, n): v for n, v in q["ranges"].items()}})
        out, n = pt.fill_never_missing(f.assign(raceid=race), m["profile"])
        told.update(n)
        return out[f.columns]
    return fill


# ---------------------------------------------------------------------------------------------- the card's features, in a process of their own
def features(day, tmp) -> None:
    import predict_bfsp_today as pt
    from daily_predictions import declared_runners
    from model import feature_fixes
    from model.race_shape import race_code
    import sum_card as sc
    if feature_fixes.setting() != build.FIXES:
        raise SystemExit("the switch was not set before Python started")
    most, L, at = sc.watch(), json.load(open(f"{tmp}/frozen_lab.json")), pd.Timestamp(day)
    got = pd.read_csv(f"{tmp}/card.csv", dtype={"race_time": str}, low_memory=False)
    card = declared_runners(got, quiet=True)
    for c in ("headgear", "race_class", "race_name", "race_distance", "going_description", "prize_money", "trainer"):
        if c in card.columns and (c == "headgear" or not pd.api.types.is_numeric_dtype(card[c])):
            card[c] = card[c].fillna("")                                  # as fetched: a blank is '' (a level of the headgear's vocabulary); read_csv makes it NaN
    if old := pt.repeated_card(got, at.date()):
        raise SystemExit(f"{day}: the card is {old}'s, shown again: nothing is priced")
    h, last = pt.load_historical(DB, start_date=build.START), at - pd.Timedelta(days=2)
    h = h[h["race_date"] <= last].reset_index(drop=True)
    say(f"{day}: {len(got)} on the card, {len(card)} declared; {len(h):,} runs of history to {h['race_date'].max():%Y-%m-%d}")
    x = pt.prepare_and_predict(h, card, sc.Flat(), L["names"], at.date(), {c.removesuffix("_cat"): v for c, v in L["cats"].items()}).reset_index(drop=True)
    seen = pt.LAST_SERVING_CHECKS or {}
    say(f"features not built {seen.get('missing_features')}; empty for every runner {seen.get('all_nan_features')}; levels outside the vocabulary {seen.get('unseen_categories')}")
    if feature_fixes.setting() != build.FIXES or len(x) != len(card):
        raise SystemExit(f"the switch reads {feature_fixes.setting()!r} after the build; {len(x)} rows came back for {len(card)} runners")
    if not seen or seen.get("missing_features"):
        raise SystemExit(f"features not built: {seen.get('missing_features', 'the checks did not run')}")
    empty = x[L["names"]].apply(pd.to_numeric, errors="coerce").isna().all()
    blocks = empty.groupby(pd.Series(L["groups"])).all()
    from model.blocks import sectionals
    try:
        cut = str(pd.read_csv(sectionals.TABLE_PATH, usecols=["day"])["day"].max())[:10]
    except Exception as e:  # noqa: BLE001 - said, not a reason to stop
        cut = f"not read ({type(e).__name__})"
    said = {"declared": len(card), "card_source": str(card["card_source"].iloc[0]) if "card_source" in card and len(card) else "hrb", "history_to": f"{h['race_date'].max():%Y-%m-%d}",
            "sectionals_to": cut, "empty_features": [str(c) for c in empty.index[empty]], "empty_blocks": [str(b) for b in blocks.index[blocks]],
            "unseen_levels": {str(k): str(v) for k, v in (seen.get("unseen_categories") or {}).items()}, "flags": [str(f) for f in seen.get("flags") or []]}
    Path(tmp, "said.json").write_text(json.dumps(said))
    x["race_date"], x["code"] = day, race_code(x)
    out = pd.concat([x[KEY + ["code"] + [c for c in (*RACE, "jockey_name", "trainer") if c in x.columns]],
                     x[L["names"]].apply(pd.to_numeric, errors="coerce").astype(np.float32).add_prefix("f:")], axis=1)
    out.to_parquet(f"{tmp}/features.parquet", index=False)
    say(f"{len(L['names']):,} features, {most[0]:.1f} GB held at the most")


# ---------------------------------------------------------------------------------------------- a morning
def the_card(day, wait) -> tuple:
    """(key, bytes) of the first card stored that morning; waited for, up to `wait` minutes."""
    end = time.time() + 60 * wait
    while True:
        keys = sorted(k for k in data_b._ls(f"racecards/{day}_") if k.endswith(".csv"))
        if keys and (raw := data_b._get(keys[0])):
            return keys[0], raw
        if time.time() > end:
            raise SystemExit(f"{day}: no data found: no stored card")
        time.sleep(60)


def ours(day, past, h) -> tuple:
    """(our pooled price on every earlier run to two days before: the frozen file's, then the shadow's own days after it; the racing days since without one)."""
    first, last = pd.Timestamp(past["race_date"].max()) + pd.Timedelta(days=1), str((pd.Timestamp(day) - pd.Timedelta(days=2)).date())
    have, got, lost = held(), [past], []
    raced = set(h.loc[pd.to_numeric(h["bfsp"], errors="coerce") > 1, "race_date"])
    for d in pd.date_range(first, last).strftime("%Y-%m-%d"):
        if d in have:
            got.append(pd.read_csv(io.BytesIO(must_get(have[d])), dtype={k: str for k in KEY})[KEY + ["price"]])
        elif d in raced:
            lost.append(d)
    out = pd.concat(got, ignore_index=True)
    return out[out["race_date"] <= last], lost


def runs(day) -> pd.DataFrame:
    """race_results as the layer reads it, to two days before."""
    want = KEY + RACE + ["jockey_name", "trainer", "placing_numerical", "total_dst_bt", "official_rating", "number_of_runners", "bfsp"]
    a, b = (str((pd.Timestamp(x) - pd.Timedelta(days=n)).date()) for x, n in (("2023-09-30", sl.MAX_AGE), (day, 2)))
    with sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True) as c:
        have = {r[1] for r in c.execute("PRAGMA table_info(race_results)")}
        h = pd.read_sql_query(f"SELECT {', '.join(x for x in want if x in have)} FROM race_results WHERE race_date >= ? AND race_date <= ?", c, params=(a, b + "~"))
    h["race_date"] = h["race_date"].astype(str).str[:10]
    return h.drop_duplicates(KEY).reset_index(drop=True)


def with_prices(h, p) -> np.ndarray:
    """Our price on each run of h, by day and horse: a card writes the course and the time its own way."""
    k = lambda x: pd.MultiIndex.from_arrays([x["race_date"], x["horse_name"].map(mm.horse_key)])  # noqa: E731
    s = pd.Series(p["price"].to_numpy(float), index=k(p))
    s = s[~s.index.duplicated(keep=False)]
    return s.reindex(k(h)).to_numpy()


def price(x, M, h, p, told=None) -> pd.DataFrame:
    """x: features()'s frame. One line a runner: each booster's price, the pool's, the layer's; a race's shares sum to one. told: a dict given what was filled."""
    race, names = races(x), M["lab"]["names"]
    of = pd.Series(M["lab"]["groups"]).pipe(lambda s: {g: list(i.index) for g, i in s.groupby(s)})
    f = x[[f"f:{n}" for n in names]].set_axis(names, axis=1)
    told = {} if told is None else told
    fill = filled(told)
    U = {m: frozen.price(f, race, x["code"], k, of, M["lab"]["cats"], fill=fill) for m, k in M["members"].items()}
    u = pooled(np.column_stack([U[m] for m in M["pool"]["members"]]), race, M["pool"])
    past = sl.facts(h, with_prices(h, p), pd.to_numeric(h["bfsp"], errors="coerce"))
    trip = pd.to_numeric(x["dist_furlongs"], errors="coerce") if "dist_furlongs" in x else pd.Series(np.nan, index=x.index)
    x = x.assign(dist_furlongs=trip.fillna(trip.groupby(race).transform("median")).fillna(trip.median()))
    s = sl.shift(sl.facts(x, np.exp(-u)), sl.History(past, M["coef"]), M["layer"])
    v = pooled((u + s)[:, None], race, {"form": "pos", "weights": [1.0, 1.0, 1.0]})
    return x[KEY + ["code"]].assign(**{m: np.exp(-w) for m, w in U.items()}, price=np.exp(-u), shift=s, price_layer=np.exp(-v))


def morning(day, wait=60, again=False) -> None:
    tic, tmp, test = time.time(), tempfile.mkdtemp(prefix="shadow_"), day >= FIRST
    if again and test:
        raise SystemExit(f"{day} is a day of the test: it is priced once")
    if f"{HOME}/model/pool.json" not in data_b._ls(f"{HOME}/model/"):
        raise SystemExit("no data found: no frozen model; run --setup first")
    if day in held() and not again:
        say(f"{day}: priced already")
        return
    key, raw = the_card(day, wait)
    (Path(tmp) / "card.csv").write_bytes(raw)
    (Path(tmp) / "frozen_lab.json").write_bytes(must_get(f"{HOME}/model/frozen_lab.json"))
    env = {k: v for k, v in os.environ.items() if k not in OFF} | SWITCHES
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "research.shadow.candidate", "--features", day, tmp], env=env, capture_output=True, text=True, cwd=ROOT)
    say(r.stdout.rstrip())
    if r.returncode:
        raise SystemExit(f"the features failed ({r.returncode}): {r.stderr[-2500:]}")
    built, M = time.time(), the_model(tmp)                                # the boosters are read once the build has given its memory back
    x, h, told = pd.read_parquet(f"{tmp}/features.parquet"), runs(day), {}
    p, lost = ours(day, M["past"], h)
    out = price(x, M, h, p, told)
    if not np.isfinite(out[["price", "price_layer"]].to_numpy()).all():
        raise SystemExit("a runner without a price: nothing is stored")
    now = datetime.now(timezone.utc)
    late = now >= pd.Timestamp(f"{day} {LATE}:00", tz="Europe/London")
    out.insert(0, "written", now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    out["card"] = os.path.basename(key)
    to = f"late/{day}" if late and test else day
    said = json.loads(Path(tmp, "said.json").read_text()) | {
        "day": day, "written": out["written"].iloc[0], "late": bool(late), "card": key, "card_sha256": hashlib.sha256(raw).hexdigest(), "runners": len(out), "filled": told,
        "racing_days_without_our_price": lost, "model_sha256": M["sha256"], "commit": os.environ.get("SHADOW_COMMIT", ""), "run": os.environ.get("GITHUB_RUN_ID", ""),
        "minutes": {"features": round((built - tic) / 60, 1), "prices": round((time.time() - built) / 60, 1)}}
    if not put(f"{to}.csv", out.to_csv(index=False, float_format="%.8g").encode(), once=test):
        say(f"{day}: priced already, and kept")
        return
    put(f"{to}.json", json.dumps(said, indent=1).encode(), once=test)
    say(f"{day}: {len(out)} runners in {out.groupby(['track', 'race_time']).ngroups} races priced from {key}{', LATE' if late and test else ''}; mean |shift| {out['shift'].abs().mean():.4f}")
    say(json.dumps({k: v for k, v in said.items() if k not in ("empty_features",)}))
    blind = M["past"][M["past"]["race_date"] == day]
    if len(blind):                                                        # a day the lab priced blind: how near the card's price comes to it, no result read
        k, race = with_prices(out.assign(race_date=day), blind), races(out)
        ok = np.isfinite(k)
        ok &= pd.Series(ok).groupby(race).transform("sum").to_numpy() > 1
        both = [np.log(q) - np.log(q).groupby(race[ok]).transform("mean") for q in (pd.Series(k[ok]), out["price"][ok].reset_index(drop=True))]
        say(f"   the lab's blind price of the day (fits that ended on 27 March): {ok.sum()} runners, within races the logs correlate {np.corrcoef(*both)[0, 1]:.4f}, "
            f"mean |difference| {(both[0] - both[1]).abs().mean():.4f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--setup", action="store_true")
    a.add_argument("--day", default="")
    a.add_argument("--wait", type=int, default=60, help="minutes to wait for the first card")
    a.add_argument("--again", action="store_true", help="price a day that has a file already")
    a.add_argument("--features", nargs=2, metavar=("DAY", "FOLDER"), help="the child's own call")
    o = a.parse_args()
    if o.features:
        features(*o.features)
    elif o.setup:
        setup()
    else:
        morning(o.day or datetime.now(ZoneInfo("Europe/London")).strftime("%Y-%m-%d"), o.wait, o.again)
