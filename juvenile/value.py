"""What a two-year-old would have fetched as a yearling, sold or not: the value of a homebred (2yo model).

The owner's ask (1 Dec 2026): "consider how we value homebreds, particularly if they didn't go through a sale
prior to racing". A horse that never went through the ring has no price, but the market prices its pedigree
every year: a regression on sold European yearling lots gives every runner an estimated yearling value from what
was known before its own yearling sale season.

For runners foaled in F (yearlings in F + 1, two-year-olds in F + 2) the model is fitted on sold yearling lots
of sale years before F + 1 only, so no runner's own price, nor its year's market, is in the fit behind its own
estimate. Inputs, each read from earlier sale years only:
    ln_fee          the conception stud fee (juvenile/sources/stud_fees.py, covering year F - 1)
    sire_med, sire_n          the sire's earlier yearlings: median log price, how many sold
    dam_med, dam_n, dam_sold  the dam's earlier foals: median log yearling price, how many offered, share sold
    colt            sex
Held-out reading: the sold yearlings of sale year F + 1, scored by the model fitted for them (median absolute log
error, and the same for a sire-median-only benchmark), so the estimate is judged before it is used.

Also, per runner key: dam_sell_rate, the share of the dam's earlier foals (her earlier two-year-old runners in
race_results) that went through a ring: a commercial breeder sells most, an owner-breeder keeps them.

    python -m juvenile.value --db horse_racing.db --lots data/juvenile/sale_lots.parquet \\
        --fees data/juvenile/stud_fees.parquet --out data/juvenile/value.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3

import numpy as np
import pandas as pd

from juvenile.sources.sale_lots import dam_key as name_key
from juvenile.sources.stud_fees import fee_for

FEATURES = ["ln_fee", "sire_med", "sire_n", "dam_med", "dam_n", "dam_sold", "colt"]
MIN_TRAIN = 500
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.9, verbose=-1, random_state=7)


def yearling_sales(lots: pd.DataFrame) -> pd.DataFrame:
    y = lots[(lots["type"] == "yearling") & lots["foaled"].notna()].copy()
    y["sire_key"] = y["sire"].map(name_key)
    y["foaled"] = y["foaled"].astype(int)
    y["sold"] = (y["status"] == "sold") & (y["price_gbp"] > 0)
    y["ln_price"] = np.where(y["sold"], np.log(y["price_gbp"].where(y["sold"], 1.0)), np.nan)
    return y


def _prior(y: pd.DataFrame, key: str, before: np.ndarray, qkeys: np.ndarray) -> pd.DataFrame:
    """For each query (key value, a sale year), the median log price and count of the key's sold yearlings in
    sale years before it, and its offered lots and share sold."""
    rows = []
    g = {k: d.sort_values("year") for k, d in y.groupby(key)}
    for k, b in zip(qkeys, before):
        d = g.get(k)
        if d is None:
            rows.append((np.nan, 0.0, 0.0, np.nan)); continue
        e = d[d["year"] < b]
        s = e["ln_price"].dropna()
        rows.append((float(s.median()) if len(s) else np.nan, float(len(s)), float(len(e)),
                     float(e["sold"].mean()) if len(e) else np.nan))
    return pd.DataFrame(rows, columns=["med", "n_sold", "n_offered", "sold_share"])


def features(q: pd.DataFrame, y: pd.DataFrame, fees: pd.DataFrame | None) -> pd.DataFrame:
    """q: dam_key, sire_key, foaled, colt; features as known before the sale year foaled + 1."""
    before = (q["foaled"].to_numpy(int) + 1)
    s = _prior(y, "sire_key", before, q["sire_key"].to_numpy(object))
    d = _prior(y, "dam_key", before, q["dam_key"].to_numpy(object))
    out = pd.DataFrame({"sire_med": s["med"], "sire_n": s["n_sold"], "dam_med": d["med"], "dam_n": d["n_offered"],
                        "dam_sold": d["sold_share"], "colt": q["colt"].to_numpy(float)}, index=range(len(q)))
    if fees is not None:
        f = fee_for(fees, q["sire_key"].to_numpy(object), q["foaled"].to_numpy(float) - 1, before.astype(float))
        out["ln_fee"] = np.log(f["fee_gbp"].to_numpy(float))
    else:
        out["ln_fee"] = np.nan
    return out[FEATURES]


def fit_predict(y: pd.DataFrame, q: pd.DataFrame, fees) -> tuple[pd.DataFrame, list[dict]]:
    """Estimates for the query keys, one model per foaling year fitted on sale years before its yearling year."""
    import lightgbm as lgb
    sold = y[y["sold"]].reset_index(drop=True)
    sold_q = sold.assign(colt=(sold["sex"].astype(str).str.lower().isin(["colt", "c", "m", "male"])).astype(float))
    X_all = features(sold_q[["dam_key", "sire_key", "foaled", "colt"]], y, fees)
    out = np.full(len(q), np.nan)
    reading = []
    for f in sorted(q["foaled"].unique()):
        train = (sold["year"] < f + 1).to_numpy()
        if train.sum() < MIN_TRAIN:
            reading.append({"foaled": int(f), "train_lots": int(train.sum()), "note": "too few earlier sales"})
            continue
        m = lgb.LGBMRegressor(**PARAMS).fit(X_all[train], sold["ln_price"][train])
        rows = (q["foaled"] == f).to_numpy()
        out[rows] = m.predict(features(q[rows].reset_index(drop=True), y, fees))
        test = (sold["year"] == f + 1).to_numpy()
        if test.any():
            err = np.abs(m.predict(X_all[test]) - sold["ln_price"][test])
            bench = np.abs(X_all["sire_med"][test] - sold["ln_price"][test]).dropna()
            reading.append({"foaled": int(f), "sale_year": int(f + 1), "train_lots": int(train.sum()),
                            "test_lots": int(test.sum()), "mdae_log": round(float(np.median(err)), 4),
                            "mdae_log_sire_median": round(float(np.median(bench)), 4) if len(bench) else None})
    return pd.DataFrame({"est_ln_value": out}, index=q.index), reading


def runner_keys(db: str, from_date: str = "2015-01-01") -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        r = pd.read_sql_query("SELECT DISTINCT horse_name, dam, stallion, horse_sex, CAST(substr(race_date,1,4) AS INTEGER)"
                              " - CAST(horse_age AS INTEGER) AS foaled FROM race_results WHERE CAST(horse_age AS INTEGER)"
                              " = 2 AND race_date >= ?", con, params=(from_date,))
    finally:
        con.close()
    r["dam_key"], r["sire_key"] = r["dam"].map(name_key), r["stallion"].map(name_key)
    r["colt"] = r["horse_sex"].astype(str).str.upper().str[:1].isin(["C", "H", "G", "R"]).astype(float)
    return r.drop_duplicates(["dam_key", "sire_key", "foaled"]).reset_index(drop=True)


def dam_sell_rate(keys: pd.DataFrame, lots: pd.DataFrame) -> np.ndarray:
    """Of the dam's earlier two-year-old runners (foaled before this one), the share with a lot in the store."""
    offered = set(zip(lots["dam_key"], lots["foaled"]))
    k = keys.assign(off=[(d, f) in offered for d, f in zip(keys["dam_key"], keys["foaled"])])
    out = np.full(len(k), np.nan)
    for _, g in k.groupby("dam_key"):
        g = g.sort_values("foaled")
        off, f = g["off"].to_numpy(float), g["foaled"].to_numpy()
        for j, i in enumerate(g.index):
            prev = off[f < f[j]]
            out[i] = prev.mean() if len(prev) else np.nan
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--lots", default="data/juvenile/sale_lots.parquet")
    ap.add_argument("--fees", default="data/juvenile/stud_fees.parquet")
    ap.add_argument("--out", default="data/juvenile/value.parquet")
    ap.add_argument("--report", default="reports/juvenile/value_reading.json")
    a = ap.parse_args(argv)
    lots = pd.read_parquet(a.lots)
    fees = pd.read_parquet(a.fees) if os.path.exists(a.fees) else None
    y = yearling_sales(lots)
    keys = runner_keys(a.db)
    est, reading = fit_predict(y, keys[["dam_key", "sire_key", "foaled", "colt"]], fees)
    keys["est_ln_value"] = est["est_ln_value"].to_numpy()
    keys["dam_sell_rate"] = dam_sell_rate(keys, lots)
    out = keys[["dam_key", "sire_key", "foaled", "est_ln_value", "dam_sell_rate"]]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_parquet(a.out, index=False)
    rep = {"runner_keys": int(len(keys)), "with_estimate": int(out["est_ln_value"].notna().sum()),
           "yearling_lots": int(len(y)), "sold_yearlings": int(y["sold"].sum()), "by_season": reading}
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    with open(a.report, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
