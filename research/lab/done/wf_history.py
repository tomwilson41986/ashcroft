"""wf_history: a price of ours for every development runner from July 2021, each half-year priced by trees fitted on what came before it.

Not a test: raw material. Out-of-sample prices of ours exist only from 30 Sep 2023, so what is learned from our own misses (the miss memory, the
sequence layer) has little to learn from and long histories are blank. tree_race's settings at 1,500 rounds, 30 days left out before each block, the
rows from 2021-01-01; seven fits, then the five scored folds again at the same short settings, so that one kind of price runs through the whole.
Writes out/lab/wf_history.csv (the race, the horse and the price only) and prints the error by block.
"""
import gc

import numpy as np
import pandas as pd

from research.lab import core, linear as ln, race_trees as rt

CUTS = ["2021-07-01", "2022-01-01", "2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01"]


def run(lab):
    import lightgbm as lgb
    d, ly, u, block = lab.meta["race_date"].astype(str).to_numpy(object), np.asarray(lab.y, float), np.full(lab.n, np.nan), np.full(lab.n, "", object)
    todo = [(a, np.flatnonzero((d < str(pd.Timestamp(a) - pd.Timedelta(days=30))[:10]) & np.isfinite(ly)), np.flatnonzero((d >= a) & (d < b)))
            for a, b in zip(CUTS, CUTS[1:] + ["2024-12-28"])] + [(f"fold {k}", tr[np.isfinite(ly[tr])], te) for k, tr, te in lab.folds()]
    for a, tr, te in todo:
        X = lab.X(tr)
        ds = lgb.Dataset(X, label=ly[tr], params={**ln.DATA, "max_bin": rt.BINS}).construct()
        del X
        gc.collect()
        b = lgb.train({**rt.PARAMS, "learning_rate": 0.08, "min_child_samples": 300, "objective": rt.RaceLoss(lab.race[tr], ly[tr])}, ds, num_boost_round=1500)
        u[te], block[te] = ln.logshare(b.predict(lab.X(te), raw_score=True), lab.race[te]), a
        ln.say(f"{a}: {len(tr):,} training rows to {d[tr].max()}, {len(te):,} priced from {d[te].min()} to {d[te].max()}, error {np.abs(u[te] - ly[te]).mean():.4f}")
        del ds, b
        gc.collect()
    ok = np.isfinite(u)
    o = lab.meta.loc[ok, core.KEY].assign(predicted_bfsp=np.round(np.exp(-u[ok]), 4), block=block[ok])
    core.say(f"{len(o):,} runners priced, {o.duplicated(core.KEY).sum()} twice, {o.predicted_bfsp.isna().sum()} blank, {o.race_date.min()} to {o.race_date.max()}; "
             f"{((d >= CUTS[0]) & ~ok).sum():,} from {CUTS[0]} left without one")
    o.to_csv(core.out_dir() / "wf_history.csv", index=False)


core.main(run)
