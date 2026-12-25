"""cand_card (ledger cand-card-1225; read-only): does the race-loss booster on every feature price the morning's first card as well as it prices the results table?

candidate-live-1225 passed with a larger gain on the price than the folds showed. Its features came from the results table. If a column of the table knows
something the morning did not, the gain is smaller on the card. On five of sum-card-1225's days, one a job:

    fit      one booster on every development row (1 January 2021 to 27 March 2026): the race loss and settings of the candidate's main member without the
             ridge column, 2,000 rounds at 0.08 (a short fit: it is the comparison that counts)
    table    its price on the lab's rows of that day, as the candidate's were made
    card     its price on the features built from the first card stored that morning, history to two days before (sum_card.py's own path)

Both out as one number a runner, with the price served that morning and the memory's. Printed: the error of each against the BSP on the runners that ran, and the
features whose part in the price differs most between the two (the booster's own shares, summed over the runners). A check of the plumbing on days already read:
nothing is chosen. Days from 22 December 2026 are never opened.
"""
# needs: db
# needs: books
# live: yes
# parts: a b d e i
import gc
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from model import miss_memory as mm
from research.lab import core, leftover as lo, linear as ln, pool, race_trees as rt
from research.lab.core import KEY, say

sys.path.insert(0, str(core.ROOT / "research/lab/done"))
import sum_card as sc  # noqa: E402

DAYS = {"a": "2026-12-21", "b": "2026-10-29", "d": "2026-12-06", "e": "2026-12-13", "i": "2026-11-28"}
assert max(DAYS.values()) < "2026-12-22"
ROUNDS, RATE = int(os.environ.get("CAND_CARD_ROUNDS", 2000)), 0.08


def booster(lab, tr):
    import lightgbm as lgb
    y = np.asarray(lab.y, float)
    tr = tr[np.isfinite(y[tr])]
    ds = lgb.Dataset(lab.X(tr), label=y[tr], params={**ln.DATA, "max_bin": rt.BINS}, free_raw_data=True).construct()
    gc.collect()
    b = lgb.train({**rt.PARAMS, "objective": rt.RaceLoss(lab.race[tr], y[tr], 0.3, 10.0, 1.0), "learning_rate": RATE}, ds, num_boost_round=ROUNDS)
    say(f"{len(tr):,} training rows, {lab.meta['race_date'].iloc[tr].min()} to {lab.meta['race_date'].iloc[tr].max()}, {b.current_iteration():,} rounds")
    return b


def read(d, a, b):
    """Error against the BSP on whole races' runners that ran, prices renormalised among them."""
    d = d[(d["bsp"] > 1) & (d["memory"] > 1) & d["u_table"].notna()]
    d = d[d.groupby("race")["bsp"].transform("size") > 1].sort_values("race", kind="stable")
    s = pool.starts(d["race"].to_numpy())
    share = lambda u: pool.soft(np.asarray(u, float), s)  # noqa: E731
    y = share(-np.log(d["bsp"]))
    e = {k: np.abs(share(v) - y) for k, v in {"served": -np.log(d["served"].fillna(d["memory"])), "memory": -np.log(d["memory"]), "table": d["u_table"], "card": d["u_card"]}.items()}
    n = np.sqrt(len(d))
    say(f"{len(d)} runners in {len(s)} races: error " + ", ".join(f"{k} {v.mean():.4f}" for k, v in e.items()))
    say(f"   card less table {np.mean(e['card'] - e['table']):+.4f} (se {np.std(e['card'] - e['table']) / n:.4f}); table less memory {np.mean(e['table'] - e['memory']):+.4f} "
        f"(se {np.std(e['table'] - e['memory']) / n:.4f}); card less memory {np.mean(e['card'] - e['memory']):+.4f}; the two prices correlate {np.corrcoef(share(d['u_card']), share(d['u_table']))[0, 1]:.4f}")


def run(lab):
    part = os.environ["LAB_FOLD"]
    day, tmp = DAYS[part], tempfile.mkdtemp(prefix="cand_card_")
    say(f"{day}: the card {sc.first_card(day)}; {len(sc.the_served(day))} prices served")
    dev, live = lab.live_rows()
    te = live[lab.meta["race_date"].to_numpy(object)[live] == day]
    b, names = booster(lab, dev), lab.names
    T = lab.X(te)
    t = lab.meta.iloc[te][KEY + ["bfsp"]].reset_index(drop=True).rename(columns={"bfsp": "bsp"}).assign(u_table=b.predict(T, raw_score=True))
    groups = {n: g for g in lab.groups() for n in lab.names_of(g)}
    with open(f"{tmp}/want.json", "w") as w:
        json.dump({"names": names, "vocab": {c.removesuffix("_cat"): v for c, v in lab.info["cats"].items()}}, w)
    vars(lab).clear()
    gc.collect()                                                          # the build wants the machine
    z = subprocess.run([sys.executable, "scripts/build_sectionals.py", "--fetch", "--site", f"{tmp}/site", "--history-table", "data/external/sectionals.csv.gz",
                        "--out", f"{tmp}/fresh"], capture_output=True, text=True, timeout=1500)
    if z.returncode == 0:
        os.replace(f"{tmp}/fresh", f"{tmp}/sectionals.csv.gz")
    say(f"sectionals refreshed: {z.returncode == 0}")
    if not sc.child("card", day, tmp, sc.A_CARD):
        raise SystemExit(1)
    x = pd.read_parquet(f"{tmp}/card.parquet")
    C = x[names].to_numpy(np.float32)
    x["u_card"], x["k"], x["i"] = b.predict(C, raw_score=True), x["horse_name"].map(mm.horse_key), np.arange(len(x))
    t["k"], t["j"] = t["horse_name"].map(mm.horse_key), np.arange(len(t))
    d = x[KEY + ["k", "i", "served", "memory", "u_card"]].merge(t.loc[~t["k"].duplicated(keep=False), ["k", "j", "bsp", "u_table"]], on="k", how="left", validate="many_to_one")
    d["race"] = sc.the_races(d)
    d[["race_date", "track", "race_time", "horse_name", "served", "memory", "bsp", "u_card", "u_table"]].to_csv(core.out_dir() / f"cand_card_{part}.csv", index=False, float_format="%.6g")
    say(f"{day}: {len(d)} declared, {int(d['u_table'].notna().sum())} of the table's {len(t)} runners joined")
    read(d, x, t)
    on = d[d["j"].notna()]
    i, j = on["i"].to_numpy(int), on["j"].to_numpy(int)
    s = pool.starts(on.sort_values("race", kind="stable")["race"].to_numpy())
    o = np.argsort(on["race"].to_numpy(), kind="stable")
    tic = time.time()
    P, Q = (pool.centre(b.predict(v, pred_contrib=True)[:, :-1], s) for v in (C[i[o]], T[j[o]]))
    c = pd.DataFrame({"feature": names, "block": [groups.get(n, "engine") for n in names], "shares_differ": np.abs(P - Q).mean(0), "share_on_table": np.abs(Q).mean(0),
                      "values_differ": np.mean(~np.isclose(C[i], T[j], rtol=1e-3, atol=1e-6, equal_nan=True), 0), "empty_card": np.isnan(C[i]).mean(0), "empty_table": np.isnan(T[j]).mean(0)})
    c.to_csv(core.out_dir() / f"cand_card_columns_{part}.csv", index=False, float_format="%.6g")
    say(f"\nthe 50 features whose part in the price differs most, card against table ({(time.time() - tic) / 60:.1f} minutes)\n" + c.nlargest(50, "shares_differ").round(4).to_string(index=False))
    g = c.groupby("block")[["shares_differ", "share_on_table"]].sum().sort_values("shares_differ", ascending=False)
    say("\nby block\n" + g.round(4).to_string())


if __name__ == "__main__":
    core.main(run)
