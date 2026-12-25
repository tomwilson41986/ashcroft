"""cand_layer (ledger cand-fit-1225): what goes on the four boosters of lab-cand-v2-1225, frozen for days to come. Nothing is scored.

    pool.json           their weights by price, at or above zero, fitted on the five folds' out-of-sample prices (research/lab/pool.py pos)
    seq/                the last-five-runs layer (model/seq_layer.py, trees and nets, holes dealt) as candidate_replay.py fits it: taught by the misses of the walked
                        pool since 30 September 2023, to 27 March 2026; the nets as json, for the lab's artifacts hold no binary file
    past_prices.csv     the price a runner the layer reads its misses from: wf_history's before the folds, the walked pool's on them
"""
# needs: db
# pip: torch==2.16.0
import json
import os
import sys

import numpy as np
import pandas as pd

from research.lab import candidate as cand, core, pool

sys.path.insert(0, str(core.ROOT / "research/queries/done"))

MEMBERS = {"main": ("long_race_lin", [51690303444]), "ce": ("long_ce", [51684933880]), "main_plain": ("long_plain", [51700185362]), "ce_plain": ("long_ce_plain", [51700185362, 51712735452])}


def run(lab):
    import seq_layer_live_1224 as sq
    from model import seq_layer as sl
    if not sq.have_torch():
        raise SystemExit("no torch: the layer that passed has nets")
    out, te = core.out_dir(), np.flatnonzero(lab.fold >= 0)
    L = np.column_stack([cand.price(lab, tag, runs)[te] for tag, runs in MEMBERS.values()])
    if not np.isfinite(L).all():
        raise SystemExit(f"runners without a price, by member: {dict(zip(MEMBERS, (~np.isfinite(L)).sum(0).tolist()))}")
    lb, race = np.log(lab.meta["bfsp"].to_numpy(float)[te]), lab.race[te]
    walked, _ = pool.pool_smooth(L, lb, race, lab.fold[te], "pos")
    p = pool.Pool("pos").fit(L, lb, pool.starts(race))
    again = pool.Pool("pos")
    (out / "pool.json").write_text(json.dumps({"members": list(MEMBERS), "form": "pos", "weights": p.w.tolist(), "folds": [str(lab.meta["race_date"].iloc[te].min()), str(lab.meta["race_date"].iloc[te].max())]}))
    again.w = np.array(json.loads((out / "pool.json").read_text())["weights"])
    assert np.array_equal(again.predict(L, pool.starts(race)), p.predict(L, pool.starts(race)))
    core.say(f"the pool on {len(te):,} runners; weights at 53, 15 and 3.0 on: {dict(zip(MEMBERS, p.weights().round(2).tolist()))}")
    u = lab.history()
    u[te] = walked
    h = sq.results()
    held = pd.Series(np.exp(-u), index=pd.MultiIndex.from_frame(lab.meta[core.KEY].astype(str)))
    held = held[~held.index.duplicated(keep="last")]
    price = held.reindex(pd.MultiIndex.from_frame(h[core.KEY].astype(str))).to_numpy()
    price = np.where((h["race_date"] >= "2023-09-30").to_numpy(), price, np.nan)
    if np.isfinite(price[(h["race_date"] >= core.HOLDOUT).to_numpy()]).any():
        raise ValueError("a price of ours in the locked days or after them")
    past = sl.facts(h, price, pd.to_numeric(h["bfsp"], errors="coerce"))
    dev = past[(past["date"] < core.HOLDOUT) & (past["bsp"] > 1)]
    dev = dev[(dev["price"] > 1).groupby([dev["date"], dev["race"]]).transform("all") & (dev.groupby(["date", "race"])["bsp"].transform("size") > 1)]
    m = sl.fit(dev, sl.History(past), net=True, holes=sq.HOLES, threads=os.cpu_count() or 2)
    sl.save(m, out / "seq")
    for f in sorted((out / "seq").glob("net_*.npz")):
        f.with_suffix(".json").write_text(json.dumps({k: {"shape": list(v.shape), "dtype": str(v.dtype), "values": v.ravel().tolist()} for k, v in np.load(f).items()}))
    core.say(f"the layer taught by {len(dev):,} runners, {dev['date'].min()} to {dev['date'].max()}: {len(m['trees'])} boosters, {len(m['nets'])} nets")
    ok = np.isfinite(price)
    h.loc[ok, core.KEY].assign(price=price[ok]).to_csv(out / "past_prices.csv", index=False, float_format="%.8g")
    core.say(f"past_prices.csv: {ok.sum():,} runs, {h.loc[ok, 'race_date'].min()} to {h.loc[ok, 'race_date'].max()}")


core.main(run)
