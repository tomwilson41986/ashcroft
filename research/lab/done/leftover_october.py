"""leftover_october (ledger leftover-october-fills-1225, registered before its run): the frozen sum's number against the owner's REAL fills of 1 to 28 October 2026.
Run by hand on downloaded artifacts:  python research/lab/done/leftover_october.py <folder of runs>
    51547014329/execution_fill_and_sizing_1224/bets.csv.gz          arm live:REAL, the trader's own fills with the BSP and the cuts
    51686241102/lab-leftover_export/lab/leftover_live.csv           the number a runner, written blind
    51578005422/second_stage_live_1224/prices.csv.gz                market and selection to horse"""
import glob
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from model import miss_memory as mm  # noqa: E402


def joined(folder):
    f = lambda p: glob.glob(f"{folder}/{p}", recursive=True)[0]  # noqa: E731
    b = pd.read_csv(f("51547014329/**/bets.csv.gz"), dtype={"race_key": str})
    b = b[b["arm"].eq("live:REAL") & ~b["void"].astype(bool) & b["side"].eq("back") & (b["exit_price"] > 1)]
    b = b.assign(eff=np.maximum(1.01, b["entry_price"] * b["cut_factor"].fillna(1)))
    b["gain"] = b["stake"] * (b["eff"] / b["exit_price"] - 1)
    b = b.rename(columns={"race_date": "day", "race_key": "market", "selection": "sel"}).groupby(["day", "market", "sel"], as_index=False)[["stake", "gain"]].sum()
    h = pd.read_csv(f("51578005422/**/prices.csv.gz"), dtype={"market": str}, usecols=["day", "market", "sel", "k"]).drop_duplicates(["day", "market", "sel"])
    n = pd.read_csv(f("51686241102/**/leftover_live.csv"), dtype={"race_time": str})
    n = n.assign(day=n["race_date"], k=n["horse_name"].map(mm.horse_key))
    n = n[~n.duplicated(["day", "k"], keep=False)][["day", "k", "all_old"]]
    x = b.merge(h, on=["day", "market", "sel"], how="left").merge(n, on=["day", "k"], how="left")
    return x


def read(x, name, draws=10_000):
    days, i = np.unique(x["day"], return_inverse=True)
    z, w, g = x["all_old"].to_numpy(), x["stake"].to_numpy(), x["gain"].to_numpy()
    parts = np.stack([np.bincount(i, v) for v in (w, w * z, w * z * z, g, g * z)], 1)                      # a day's sums: the slope is a ratio of them
    slope = lambda s: (s[..., 4] / s[..., 0] - s[..., 1] / s[..., 0] * s[..., 3] / s[..., 0]) / (s[..., 2] / s[..., 0] - (s[..., 1] / s[..., 0]) ** 2) * 10  # noqa: E731
    D = np.random.default_rng(7).integers(0, len(days), (draws, len(days)))
    o = np.argsort(z)
    third = np.empty(len(z), int)
    third[o] = np.minimum((np.cumsum(w[o]) / w.sum() * 3).astype(int), 2)                                  # thirds of the money by the number
    T = np.stack([[np.bincount(i[third == k], v[third == k], len(days)) for v in (w, g)] for k in range(3)])
    clv = lambda k, d=None: T[k][1].sum() / T[k][0].sum() if d is None else T[k][1][d].sum(1) / T[k][0][d].sum(1)  # noqa: E731
    q = lambda a: tuple(np.quantile(a, [.05, .95]))  # noqa: E731
    a, b = slope(parts.sum(0)), q(slope(parts[D].sum(1)))
    t = q(clv(2, D) - clv(0, D))
    print(f"{name}: {len(days)} days, {len(x):,} horses backed, GBP{w.sum() / len(days):,.0f} a day, CLV {g.sum() / w.sum():+.2%}; "
          f"CLV points per 0.1 of the number {100 * a:+.2f} ({100 * b[0]:+.2f} to {100 * b[1]:+.2f}); thirds of the money by the number "
          + ", ".join(f"{clv(k):+.2%}" for k in range(3)) + f"; top less bottom {clv(2) - clv(0):+.2%} ({t[0]:+.2%} to {t[1]:+.2%})")
    return b[0] > 0 and t[0] > 0


if __name__ == "__main__":
    x = joined(sys.argv[1])
    print(f"{len(x):,} horses with a real back, {x['k'].isna().sum():,} without a name, {x['all_old'].isna().sum():,} without a number ({x.loc[x['all_old'].isna(), 'stake'].sum() / x['stake'].sum():.2%} of the money)")
    x = x.dropna(subset="all_old")
    ok = read(x[x["day"] < "2026-10-29"], "1 to 28 October, never read with this number")
    read(x[(x["day"] >= "2026-10-29") & (x["day"] <= "2026-12-21")], "29 October to 21 December, read before")
    print("PASS" if ok else "FAIL")
