"""Each two-year-old row's sale lot, and the sale-level market figures, for the sale and vendor blocks (2yo model).

A runner's lot is the latest of its lots public before the race (juvenile/match.py: dam, sire and foaling year;
public from the month after the sale, juvenile/calendar.py): the ring it last went through, sold or not. Its
price is that lot's price when it sold; a horse bought back (RNA) has a sale and a vendor but no price.

A sale is named by its calendar pattern where the calendar knows it ('tattersalls october book 1'), else by its
normalised name with the year taken out, so one sale is one key across years. The sale-level figures are read
from the lots in the store (every lot out of the dams of UK/IE two-year-olds since 2015, juvenile/sources/
sale_lots.py), not the whole catalogue: a sale's median here is the median of the lots the store holds for it.
They are market facts of the sale itself, public once it ends, which is before any lot of it enters a race.

Price brackets (pounds, fixed before any test): under 10k, 10-30k, 30-75k, 75-200k, 200k and over.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from juvenile.calendar import norm_sale, rule_for
from juvenile.match import STAGE, match
from juvenile.sources.sale_lots import dam_key

BRACKETS = [10_000, 30_000, 75_000, 200_000]
HIST_YEARS = 3


def party(name) -> str:
    """'Tally-Ho Stud, Ireland' -> 'tallyhostud': the name before any comma, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").split(",")[0].lower())


def sale_id(name) -> str:
    r = rule_for(name)
    if r is not None:
        return r.pattern
    return re.sub(r"\s+", " ", re.sub(r"\b(19|20)\d\d\b", " ", norm_sale(name))).strip()


def bracket(price_gbp) -> np.ndarray:
    p = np.asarray(price_gbp, dtype=float)
    return np.where(np.isfinite(p), np.searchsorted(BRACKETS, p, side="right"), -1)


def _ln_sold(t: pd.DataFrame) -> pd.Series:
    sold = (t["status"] == "sold") & (pd.to_numeric(t["price_gbp"], errors="coerce") > 0)
    return np.log(pd.to_numeric(t["price_gbp"], errors="coerce").where(sold))


def sale_table(lots: pd.DataFrame) -> pd.DataFrame:
    """Per (sale, year): the median log price of the lots that sold, how many lots, the share bought back, the
    highest lot number, and the median of the same sale's previous HIST_YEARS years (sold lots, pooled)."""
    t = lots.copy()
    t["sale_id"] = t["sale"].map(sale_id)
    t["year"] = pd.to_numeric(t["year"], errors="coerce")
    t["ln"] = _ln_sold(t)
    t["rna"] = t["status"].isin(["rna", "unsold"]).astype(float)
    t["lot_no"] = pd.to_numeric(t["lot"], errors="coerce")
    t = t.dropna(subset=["year"])
    g = t.groupby(["sale_id", "year"])
    out = pd.DataFrame({"med_ln": g["ln"].median(), "n_lots": g.size().astype(float), "rna_share": g["rna"].mean(),
                        "max_lot": g["lot_no"].max()}).reset_index()
    hist = []
    for (s, y) in out[["sale_id", "year"]].itertuples(index=False):
        prev = t.loc[(t["sale_id"] == s) & (t["year"] < y) & (t["year"] >= y - HIST_YEARS), "ln"]
        hist.append(float(prev.median()) if prev.notna().any() else np.nan)
    out["hist_med_ln"] = hist
    return out


def sire_year_table(lots: pd.DataFrame) -> pd.DataFrame:
    """Per (sire, sale year, lot kind): the median log price of the sire's lots that sold (his crop's market)."""
    t = lots.copy()
    t["sire_key"] = t["sire"].map(dam_key)
    t["year"] = pd.to_numeric(t["year"], errors="coerce")
    t["ln"] = _ln_sold(t)
    g = t.dropna(subset=["year"]).groupby(["sire_key", "year", "type"])["ln"]
    return pd.DataFrame({"sire_med_ln": g.median(), "sire_n": g.count().astype(float)}).reset_index()


def row_lots(df: pd.DataFrame, juv: np.ndarray, lots: pd.DataFrame | None) -> pd.DataFrame:
    """One record per row (NaN/'' off juvenile rows and for horses with no public lot): its latest lot's sale,
    year, kind, lot number, price, sold flag, vendor and buyer; the vendor of its first lot (the breeder's
    consignor where it went through more than one ring); and the sale's market figures."""
    cols = ["sale_id", "sale_year", "stage", "type", "lot_no", "price_gbp", "ln", "sold", "vendor", "vendor_first",
            "buyer", "med_ln", "n_lots", "rna_share", "max_lot", "hist_med_ln", "sire_med_ln", "sire_n",
            "sale_pct", "available_from"]
    out = pd.DataFrame(index=df.index, columns=cols, dtype=object)
    idx = df.index[juv]
    if lots is None or not len(idx):
        return out
    m, _ = match(df.loc[idx], lots)
    if m.empty:
        return out
    m["stage"] = m["type"].map(STAGE).astype(float)
    m["lot_sort"] = pd.to_numeric(m["lot"], errors="coerce")
    # a stable order with every tie broken, so the first and last lot never depend on the rows' order
    m = m.sort_values(["row", "available_from", "stage", "year", "sale", "lot_sort", "vendor"], kind="mergesort",
                      na_position="first")
    m["sale_id"] = m["sale"].map(sale_id)
    m["ln"] = _ln_sold(m)
    first = m.groupby("row", sort=False).head(1).set_index("row")
    last = m.groupby("row", sort=False).tail(1).set_index("row").copy()
    st = sale_table(lots)
    last["year"] = pd.to_numeric(last["year"], errors="coerce")
    last = last.reset_index().merge(st, left_on=["sale_id", "year"], right_on=["sale_id", "year"], how="left")
    sy = sire_year_table(lots)
    last = last.merge(sy, on=["sire_key", "year", "type"], how="left").set_index("row")

    # the lot's price percentile within its sale and year, among the store's sold lots of that sale
    t = lots.copy()
    t["sale_id"] = t["sale"].map(sale_id)
    t["year"] = pd.to_numeric(t["year"], errors="coerce")
    t["ln"] = _ln_sold(t)
    pools = {k: np.sort(v.dropna().to_numpy()) for k, v in t.groupby(["sale_id", "year"])["ln"]}
    pct = []
    for s, y, v in last[["sale_id", "year", "ln"]].itertuples(index=False):
        pool = pools.get((s, y))
        pct.append(np.searchsorted(pool, v, side="right") / len(pool) if pool is not None and len(pool)
                   and np.isfinite(v) else np.nan)
    last["sale_pct"] = pct

    out.loc[last.index, "sale_id"] = last["sale_id"]
    out.loc[last.index, "sale_year"] = last["year"]
    for c in ("stage", "type", "price_gbp", "ln", "med_ln", "n_lots", "rna_share", "max_lot", "hist_med_ln",
              "sire_med_ln", "sire_n", "sale_pct", "available_from"):
        out.loc[last.index, c] = last[c]
    out.loc[last.index, "lot_no"] = pd.to_numeric(last["lot"], errors="coerce")
    out.loc[last.index, "sold"] = last["ln"].notna().astype(float)
    out.loc[last.index, "price_gbp"] = pd.to_numeric(last["price_gbp"], errors="coerce").where(last["ln"].notna())
    out.loc[last.index, "vendor"] = last["vendor"].map(party)
    out.loc[last.index, "buyer"] = last["buyer"].map(party).where(last["ln"].notna(), "")
    out.loc[first.index, "vendor_first"] = first["vendor"].map(party)
    return out


def num(rec: pd.DataFrame, c: str) -> np.ndarray:
    return pd.to_numeric(rec[c], errors="coerce").to_numpy(dtype=float)


def text(rec: pd.DataFrame, c: str) -> np.ndarray:
    return rec[c].fillna("").astype(str).to_numpy()
