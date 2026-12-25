"""seq_long: the sequence layer (model/seq_layer.py) taught by our own misses since July 2021 instead of since 30 Sep 2023, when our stored prices begin.

Idea: the layer corrects a finished price by the horse's last five runs, each with what our price got wrong on it. Taught on 240 days only it was worse by
0.0008, and its gain was smallest on the last fold, so it may want more years. Both arms are the same code on the same kind of price: exp/wf_history.py's
before the first fold, the base's own prices from then on; the short one is given nothing of ours before 30 Sep 2023, to read or to learn from. Its trees
alone (two seeds), fitted before each fold, on two bases: the served gate and its half with cx2.

PASS (on the half): the layer taught since 2021 less the layer taught since 2023, both curve matched, folds 1 to 4: below zero by at least 0.0007 with the
90% race interval below zero, cross-entropy, Brier skill and concordance not resolved worse, and no worse on the gate. Beside it each less its own control
(the same trees on the card, the price's shape and the memory's shift) and less the served memory. A fail keeps the short training set.

To run: model/seq_layer.py on the branch (History, facts, fit, columns, CONTROL as on 24 Dec 21:50 UTC), core.HISTORY_RUN set, this file moved to exp/."""
# needs: db
import gc
import os
import time

import numpy as np
import pandas as pd

from research.lab import core, misses

SINCE = {"2023": "2023-09-30", "2021": "2021-07-01"}
FACTS = ["race_type", "race_code", "race_class", "surface_type", "going_description", "dist_furlongs", "jockey_name", "trainer", "placing_numerical",
         "total_dst_bt", "official_rating", "number_of_runners", "bfsp"]


def run(lab):
    from model import seq_layer as sl
    hist, gate, cx = lab.history(), lab.base("gate_fxhm"), lab.base("cx2")
    first = misses.first_day(lab)
    r = core._db_rows(FACTS, str(pd.Timestamp(SINCE["2021"]) - pd.Timedelta(days=sl.MAX_AGE))[:10], lab.live).drop_duplicates(core.KEY, keep="last").reset_index(drop=True)
    key = pd.MultiIndex.from_frame(lab.meta[core.KEY].astype(str))
    at = pd.Series(np.arange(lab.n), index=key)[~key.duplicated(keep="last")].reindex(pd.MultiIndex.from_frame(r[core.KEY])).fillna(-1).to_numpy(np.int64)
    past = sl.facts(r, np.nan, pd.to_numeric(r["bfsp"], errors="coerce"))
    core.say(f"race_results: {len(r):,} runs {r['race_date'].min()} to {r['race_date'].max()}, {(at >= 0).sum():,} of them the lab's {lab.n:,}; pounds beaten known "
             f"{past['lbsc'].notna().mean():.3f}, class {past['cls'].notna().mean():.3f}")
    del r
    day, arms, control = lab.meta["race_date"].to_numpy(str), {}, {}
    for b, base in (("gate", gate), ("half", lab.race_softmax((gate + cx) / 2))):
        own = np.where(day < first, hist, base)
        arms[b] = base
        for name, since in SINCE.items():
            u = np.where(day >= since, own, np.nan)
            layer(lab, sl, past.assign(price=np.where(at >= 0, np.exp(-u[at]), np.nan)), at, since, f"{b} + ", name, base, arms)
        control |= {f"{b} + memory": b, f"{b} + layer since 2023": f"{b} + memory", f"{b} + control since 2021": f"{b} + control since 2023",
                    f"{b} + layer since 2021": f"{b} + layer since 2023"}
    out = {b: misses.read(lab, {k: v for k, v in arms.items() if k.split(" + ")[0] == b}, control, base=b) for b in ("gate", "half")}
    for b in out:
        core.say(f"{b}: the layer since 2021 against its own control")
        misses.read(lab, {k: arms[k] for k in (f"{b} + control since 2021", f"{b} + layer since 2021")}, {f"{b} + layer since 2021": f"{b} + control since 2021"})
    lab.report("seq_long", arms["half + layer since 2021"])
    return out


def layer(lab, sl, past, at, since, b, name, base, arms) -> None:
    """The layer, its control and the memory's shift on the scored folds, each fold by a fit on the days before it, put into arms as prices."""
    threads, H = os.cpu_count() or 1, sl.History(past)
    ran, race = past["bsp"] > 1, [past["date"], past["race"]]             # a row with no BSP is not in the matrix and must not lose its race
    whole = ran & ((past["price"] > 1) | ~ran).groupby(race).transform("all") & (ran.groupby(race).transform("sum") > 1)
    rows = past[whole & (at >= 0) & (past["date"] >= since)]
    got = {k: np.full(lab.n, np.nan) for k in ("layer", "control", "memory")}
    for k, _, te in lab.folds():
        t = time.time()
        d0 = lab.meta["race_date"].iloc[te].min()
        fit = rows[rows["date"] <= str(pd.Timestamp(d0) - pd.Timedelta(days=sl.LAG))[:10]]
        now = rows[np.isin(at[rows.index], te)]
        m = sl.fit(fit, H, net=False, control=True, threads=threads)
        X, i = sl.columns(now, H), at[now.index]
        for a, (trees, c) in {"layer": (m["trees"], list(sl.NAMES)), "control": (m["control"], list(sl.CONTROL))}.items():
            got[a][i] = np.mean([x.predict(X[c].to_numpy()) for x in trees], 0)
        got["memory"][i] = X["mem"].to_numpy(float)
        core.say(f"  {b}{name}, fold {k}: taught by {len(fit):,} runners from {fit['date'].min()} to {fit['date'].max()} less the first {sl.WARM} days, {len(now):,} of {len(te):,} "
                 f"scored, our miss on the last run known for {X['r1_miss'].notna().mean():.3f} ({time.time() - t:.0f}s)")
        del m, X
        gc.collect()
    for a, s in got.items():
        arms[f"{b}memory" if a == "memory" else f"{b}{a} since {name}"] = lab.race_softmax(base + lab.centre(s))


if __name__ == "__main__":
    core.main(run)
