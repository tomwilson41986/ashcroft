"""Stud fees by sire and covering year, read-only from the owner's Blandford sources (2yo model).

The owner's ask (1 Dec 2026): "read stud fees from the year each horse would have been conceived; use that as a
feature". A runner foaled in year F was conceived in F - 1, the covering year, and its sire's advertised fee
that season is known long before it races.

Two public sources, both the owner's:
  workbook  GET https://horseracesbackend-production.up.railway.app/api/breeding/commercial: sires[].fees, the
            European workbook fees in pounds by covering year ([[year, gbp], ...]; 2015-2022 when read on 30 Nov
            2026). Key: sires[].key, the store's nameKey (sales/normalise.mjs).
  roster    https://www.blandfordbloodstock.tech/data/stallions/fee-model.json history[id].points ({y, fee, src}
            in history[id].ccy) with the stallion names from /data/stallions/index.json; a European stallion wins a
            shared name, as the backend's sales/service.mjs loadFees does. Converted to pounds at the year's mean of
            the monthly ECB rates (juvenile/fx_eur_monthly.csv, from the backend's sales/fx.mjs); a currency the
            table lacks (JPY, ZAR, ...) is left out.

Where both give a sire and year, the roster's figure is kept and the workbook's beside it (the backend's own
order: sales/metrics.mjs feeFinder). The lookup the block uses (`fee_for`) never reads a fee year at or after the
race's season.

    python -m juvenile.sources.stud_fees --out data/juvenile/stud_fees.parquet
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import urllib.request

import numpy as np
import pandas as pd

from juvenile.sources.sale_lots import dam_key as name_key

WORKBOOK_URL = "https://horseracesbackend-production.up.railway.app/api/breeding/commercial"
MODEL_URL = "https://www.blandfordbloodstock.tech/data/stallions/fee-model.json"
INDEX_URL = "https://www.blandfordbloodstock.tech/data/stallions/index.json"
FX_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fx_eur_monthly.csv")
EUROPE = re.compile(r"GB|IRE|FR|EUR|UK|GER|ITY")
COLUMNS = ["sire_key", "cover_year", "fee_gbp", "source", "workbook_gbp"]


def _get(url: str, timeout: float = 120.0):
    req = urllib.request.Request(url, headers={"User-Agent": "racing2-juvenile/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gbp_per_unit(path: str = FX_PATH) -> dict[tuple[str, int], float]:
    """(currency, year) -> pounds per unit, the year's mean of the monthly ECB rates."""
    fx = pd.read_csv(path, comment="#")
    fx["year"] = fx["month"].str[:4].astype(int)
    y = fx.groupby("year")[["gbp", "usd", "aud", "nzd"]].mean()
    out = {}
    for year, r in y.iterrows():
        out[("GBP", year)] = 1.0
        out[("EUR", year)] = r["gbp"]
        for c in ("usd", "aud", "nzd"):
            out[(c.upper(), year)] = r["gbp"] / r[c]
    return out


def workbook_rows(body: dict) -> pd.DataFrame:
    rows = [(s.get("key") or name_key(s.get("sire")), int(y), float(fee))
            for s in body.get("sires") or [] for y, fee in (s.get("fees") or []) if fee and fee > 0]
    return pd.DataFrame(rows, columns=["sire_key", "cover_year", "workbook_gbp"])


def roster_rows(model: dict, index: dict, fx: dict) -> pd.DataFrame:
    names: dict[str, tuple[str, bool]] = {}
    for s in index.get("stallions") or []:
        k, eu = name_key(s.get("n")), any(EUROPE.search(r or "") for r in s.get("regions") or [])
        if k and (k not in names or (eu and not names[k][1])):
            names[k] = (str(s.get("id")), eu)
    by_id = {i: k for k, (i, _) in names.items()}
    rows = []
    for sid, h in (model.get("history") or {}).items():
        k = by_id.get(str(sid))
        if not k:
            continue
        for p in h.get("points") or []:
            rate = fx.get((str(h.get("ccy")), int(p["y"])))
            if rate and p.get("fee") and p["fee"] > 0:
                rows.append((k, int(p["y"]), round(float(p["fee"]) * rate), f"roster {p.get('src', '')}".strip()))
    return pd.DataFrame(rows, columns=["sire_key", "cover_year", "fee_gbp", "source"])


def combine(workbook: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    r = roster.drop_duplicates(["sire_key", "cover_year"])
    w = workbook.drop_duplicates(["sire_key", "cover_year"])
    t = r.merge(w, on=["sire_key", "cover_year"], how="outer")
    t["source"] = t["source"].where(t["fee_gbp"].notna(), "workbook")
    t["fee_gbp"] = t["fee_gbp"].fillna(t["workbook_gbp"])
    return t[COLUMNS].sort_values(["sire_key", "cover_year"]).reset_index(drop=True)


def fee_for(table: pd.DataFrame, sire_key, cover_year, race_year, reach: int = 2) -> pd.DataFrame:
    """For each query, the fee of that covering year, else the nearest year within ``reach`` (flagged approx),
    never a fee year at or after the race's season. Returns fee_gbp and approx (NaN where none)."""
    q = pd.DataFrame({"sire_key": np.asarray(sire_key, dtype=object), "cover": np.asarray(cover_year, float),
                      "race_year": np.asarray(race_year, float)})
    q["i"] = np.arange(len(q))
    m = q.merge(table[["sire_key", "cover_year", "fee_gbp"]], on="sire_key", how="inner")
    m = m[(m["cover_year"] < m["race_year"]) & ((m["cover_year"] - m["cover"]).abs() <= reach)]
    m["dist"] = (m["cover_year"] - m["cover"]).abs()
    m = m.sort_values(["i", "dist", "cover_year"]).drop_duplicates("i")
    out = pd.DataFrame({"fee_gbp": np.nan, "approx": np.nan}, index=range(len(q)))
    out.loc[m["i"].to_numpy(), "fee_gbp"] = m["fee_gbp"].to_numpy(float)
    out.loc[m["i"].to_numpy(), "approx"] = (m["dist"] > 0).astype(float).to_numpy()
    return out


def conflicts(t: pd.DataFrame, tol: float = 0.25) -> list[dict]:
    """Sire-years where the roster and the workbook differ by more than ``tol`` in log terms: the roster's figure is
    kept (the backend's order), and these are listed for the owner to check, not resolved here."""
    b = t[t["workbook_gbp"].notna() & ~t["source"].eq("workbook")]
    r = np.log(b["fee_gbp"] / b["workbook_gbp"])
    bad = b[r.abs() > tol]
    return [{"sire_key": k, "cover_year": int(y), "roster_gbp": float(f), "workbook_gbp": float(w), "roster_src": s}
            for k, y, f, w, s in bad[["sire_key", "cover_year", "fee_gbp", "workbook_gbp", "source"]].itertuples(
                index=False)]


def summary(t: pd.DataFrame) -> dict:
    return {"conflicts_over_25pct": conflicts(t), "rows": int(len(t)), "sires": int(t["sire_key"].nunique()),
            "duplicates": int(t.duplicated(["sire_key", "cover_year"]).sum()),
            "by_year": {int(k): int(v) for k, v in t["cover_year"].value_counts().sort_index().items()},
            "by_source": {str(k).split()[0]: int(v) for k, v in t["source"].str.split().str[0].value_counts().items()},
            "both_sources": int(t["workbook_gbp"].notna().sum() - (t["source"] == "workbook").sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/juvenile/stud_fees.parquet")
    ap.add_argument("--summary", default="reports/juvenile/stud_fees_summary.json")
    a = ap.parse_args(argv)
    t = combine(workbook_rows(_get(WORKBOOK_URL)), roster_rows(_get(MODEL_URL), _get(INDEX_URL), gbp_per_unit()))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t.to_parquet(a.out, index=False)
    rep = {"sources": [WORKBOOK_URL, MODEL_URL, INDEX_URL], **summary(t), "written": a.out,
           "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
    with open(a.summary, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
