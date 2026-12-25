"""card_names (ledger card-race-names-1225; read-only): what a race loses when the card gives the page's date for its name.

card-race-facts-1225: in 112 of 2,917 races from 1 October to 21 December 2026 the morning's card carried the date as the race's name, for the one-day page's parser refuses a name
with a grade or a going's word in it; the race was then typed "Non-Handicap", 79 jumps races as flat ones. On five days that have many of them (days read before), one a job: one
booster on every development row (cand_card.py's, fitted to 27 March 2026: these days are new to it) prices

    stored    the first card stored that morning, as the served path would build it
    named     the same card, a race whose name is a date given the name race_results holds for it, nothing else changed

One number a runner out, and the error of each against the BSP on the races that change. No price served and nothing chosen.
"""
# needs: db
# needs: books
# live: yes
# parts: a b c d e
import gc
import io
import json
import os
import re
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd

from model import miss_memory as mm
from research.lab import core, pool
from research.lab.core import KEY, say

sys.path.insert(0, str(core.ROOT / "research/lab/done"))
import cand_card as cc  # noqa: E402
import sum_card as sc  # noqa: E402

DAYS = {"a": "2026-11-21", "b": "2026-11-14", "c": "2026-12-06", "d": "2026-12-07", "e": "2026-11-29"}
DATE = re.compile(r"(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\w*\s+\d{1,2}(st|nd|rd|th)\s+\w+\s+\d{4}")


def named(card, day) -> tuple:
    """(the card with the results table's name where its own is a date, the races given one)."""
    with sqlite3.connect(f"file:{os.path.abspath(sc.DB)}?mode=ro", uri=True) as c:
        r = pd.read_sql_query("SELECT horse_name, race_name FROM race_results WHERE race_date >= ? AND race_date < ?", c, params=(day, day + "~"))
    r["k"] = r["horse_name"].map(mm.horse_key)
    want = card["horse_name"].map(mm.horse_key).map(r.drop_duplicates("k", keep=False).set_index("k")["race_name"])
    race = card["track"].astype(str) + "|" + card["race_time"].astype(str)
    want = want.groupby(race).transform(lambda v: v.mode().iloc[0] if v.notna().any() else np.nan)
    lost = card["race_name"].astype(str).str.fullmatch(DATE.pattern) & want.notna()
    return card.assign(race_name=want.where(lost, card["race_name"])), sorted(set(race[lost]))


def run(lab):
    part, tmp = os.environ["LAB_FOLD"], tempfile.mkdtemp(prefix="card_names_")
    day, get = DAYS[part], sc.data_b._get
    key = sc.first_card(day)
    card, changed = named(pd.read_csv(io.BytesIO(get(key)), dtype={"race_time": str}, low_memory=False), day)
    say(f"{day}: {key}; {len(changed)} races whose name is a date: {', '.join(changed)}")
    if not changed:
        raise SystemExit("no data found: no such race")
    b, names = cc.booster(lab, lab.live_rows()[0]), lab.names
    with open(f"{tmp}/want.json", "w") as w:
        json.dump({"names": names, "vocab": {c.removesuffix("_cat"): v for c, v in lab.info["cats"].items()}}, w)
    vars(lab).clear()
    gc.collect()
    out = None
    for arm in ("stored", "named"):
        if arm == "named":
            card.to_csv(f"{tmp}/named.csv", index=False)
            os.environ["CARD_NAMES_FILE"] = f"{tmp}/named.csv"            # the child reads this card in the stored one's place
        if not sc.child("card", day, tmp, 100):
            raise SystemExit(1)
        x = pd.read_parquet(f"{tmp}/card.parquet")
        x[f"u_{arm}"] = b.predict(x[names].to_numpy(np.float32), raw_score=True)
        out = x[KEY + ["served", "memory", "u_stored"]] if out is None else out.merge(x[KEY + ["u_named"]], on=KEY, validate="one_to_one")
    with sqlite3.connect(f"file:{os.path.abspath(sc.DB)}?mode=ro", uri=True) as c:
        r = pd.read_sql_query("SELECT horse_name, bfsp FROM race_results WHERE race_date >= ? AND race_date < ?", c, params=(day, day + "~"))
    r["k"] = r["horse_name"].map(mm.horse_key)
    out["bsp"] = out["horse_name"].map(mm.horse_key).map(pd.to_numeric(r.drop_duplicates("k", keep=False).set_index("k")["bfsp"], errors="coerce"))
    out["race"] = sc.the_races(out)
    out["changed"] = out["race"].isin(changed)
    out.to_csv(core.out_dir() / f"card_names_{part}.csv", index=False, float_format="%.6g")
    d = out[out["bsp"] > 1]
    d = d[d.groupby("race")["bsp"].transform("size") > 1].sort_values("race", kind="stable")
    s = pool.starts(d["race"].to_numpy())
    y = pool.soft(-np.log(d["bsp"].to_numpy()), s)
    e = {a: np.abs(pool.soft(v.to_numpy(float), s) - y) for a, v in {"served": -np.log(d["served"]), "stored": d["u_stored"], "named": d["u_named"]}.items()}
    for where, on in (("the races given their name", d["changed"].to_numpy()), ("the other races", ~d["changed"].to_numpy())):
        if on.any():
            say(f"{day}, {where}, {on.sum()} runners: error " + ", ".join(f"{a} {v[on].mean():.4f}" for a, v in e.items()) + f"; named less stored {(e['named'] - e['stored'])[on].mean():+.4f}")


core.main(run)
