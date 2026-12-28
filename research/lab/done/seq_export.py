"""seq_export: the sequence layer that passed on the recorded books (seq-layer-live-1224, run 51678136208), fitted again by the same code and saved, so that days
from 26 December 2026 can be priced with the very layer that was tested: two boosters as text, two small nets as numbers (text too: the workflow uploads no binary file), read back without torch.

Check: eight of the tested days priced from the saved files must give the tested prices again (within 0.1%). Nothing is scored and nothing is served.
"""
# needs: db
# needs: books
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from research.lab import core

sys.path.insert(0, str(core.ROOT / "research/queries/done"))
import seq_layer_live_1224 as q  # noqa: E402

RUN, CHECK = 51678136208, ("2026-10-31", "2026-11-05", "2026-11-14", "2026-11-23", "2026-12-01", "2026-12-08", "2026-12-15", "2026-12-20")


def run():
    from model import seq_layer as sl
    from research.strat100 import data_a
    os.environ["OMP_NUM_THREADS"] = "1"
    if not q.have_torch():
        raise SystemExit("no torch: the tested layer has nets")
    past, dev = q.record()
    H, tic, to = sl.History(past, json.load(open(q.COEF_FILE))["coef"]), time.time(), core.out_dir().parent / "seq_layer"
    sl.save(sl.fit(dev, H, net=True, holes=q.HOLES, control=False, threads=os.cpu_count() or 2), to)
    core.say(f"fitted on {len(dev):,} runners {dev['date'].min()} to {dev['date'].max()} in {time.time() - tic:.0f} s and saved: "
             + ", ".join(f"{f.name} {f.stat().st_size / 1e6:.2f} MB" for f in sorted(to.iterdir())))
    for f in sorted(to.glob("net_*.npz")):                                        # the workflow uploads no binary file: the nets as text too, and read from it
        text = {k: {"shape": list(v.shape), "dtype": str(v.dtype), "values": v.ravel().tolist()} for k, v in np.load(f).items()}
        f.with_suffix(".json").write_text(json.dumps(text))
        np.savez(f, **{k: np.array(v["values"], v["dtype"]).reshape(v["shape"]) for k, v in json.loads(f.with_suffix(".json").read_text()).items()})
    m = sl.load(to)
    z = [z for a, z in data_a._artifact_zips(RUN, "research-query", {}) if any(n.endswith("seq_layer_live_1224/prices.csv.gz") for n in z.namelist())][0]
    was = pd.read_csv(io.BytesIO(z.read([n for n in z.namelist() if n.endswith("seq_layer_live_1224/prices.csv.gz")][0])), compression="gzip", dtype={"market": str})
    with ProcessPoolExecutor(max_workers=3) as ex:
        got = list(ex.map(q.prices, CHECK))
    d = q.card_rows(pd.concat([x for _, x, _ in got if x is not None], ignore_index=True))
    d["again"] = q.moved(d, sl.shift(sl.facts(d, d["p"]), H, m))
    x = d.merge(was[["day", "market", "sel", "p_seq", "p"]], on=["day", "market", "sel"], how="outer", suffixes=("", "_was"), indicator=True)
    x = x[x["day"].isin(CHECK)]
    off = np.abs(np.log(x["again"] / x["p_seq"]))
    core.say(f"{x['day'].nunique()} days, {len(x):,} runners, {int((x['_merge'] != 'both').sum())} in one file only; the saved layer's price against the tested one: "
             f"mean |log| {off.mean():.6f}, largest {off.max():.6f}: {'THE SAME' if off.max() < 1e-3 and (x['_merge'] == 'both').all() else 'NOT THE SAME'}")


core.main(run)
