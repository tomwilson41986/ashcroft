"""blend_newest hands the lab the snapshot's matrix (made-up rows: a code test, no real figure)."""
import numpy as np
import pandas as pd

from research.greyhound import blend_forward as bf
from research.greyhound import blend_newest as bn
from research.greyhound import residual_lab as lab


def test_the_snapshot_stands_in_for_the_cache_and_cur_reads_no_table(tmp_path, monkeypatch):
    rng, rows = np.random.default_rng(0), []
    for i, d in enumerate(pd.date_range("2026-10-01", "2026-12-23").strftime("%Y-%m-%d")):
        for r in range(6):
            q = rng.dirichlet(np.ones(6) * 3)
            w = rng.choice(6, p=q)
            for t in range(6):
                rows.append({"race_id": f"{i:03d}-{r}", "dog_id": f"{i}-{r}-{t}", "day": d, "trap": t + 1, "bsp": 1 / q[t],
                             "bsp_p_norm": q[t], "won": float(t == w), "position": 1.0 if t == w else 2.0 + t})
    m = pd.DataFrame(rows)
    A = rng.normal(size=(len(m), 4)).astype(np.float32)
    names = ["e1", "e2", "pit_x", "pit_y"]
    monkeypatch.setattr(bf, "snapshot", lambda store, run: (A, names, m, {"hash": "h", "table_columns": names[2:]}))
    monkeypatch.setattr(lab, "load", bn.loader("1", store=object()))
    assert lab.fit(["pit+ridge", "ridge"], ("2026-12-06", "2026-12-31"), (1,), tmp_path, True) == 0
    d = pd.read_parquet(next(tmp_path.glob("runners_*.parquet")))
    test = d[d.part == "test"]
    assert (test.day.min(), test.day.max()) == ("2026-12-06", "2026-12-23")
    own = lab.own_columns(lab.parse_arm("cur"), ["engine", "engine", "pit", "pit"])
    assert list(own) == [0, 1]
