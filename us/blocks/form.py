"""The US form-window block (fw_): a horse's own results over its last run, last 3, last 5, last 5 weighted by recency
and its career, from runs on days STRICTLY BEFORE the race day.

US model plan of 7 Dec 2026 (reports/us_model_review_1207.md section 3: WIV/WAX/career win and place rates DIRECT,
NFP PROXY), batch 2 of the owner's 8 Dec request. The UK block is model/form_windows.py; this follows its window
rules exactly:

    l1   the last run
    m3   the mean of the last 3 runs        m5   the mean of the last 5 runs
    w5   the last 5 runs weighted linearly by recency: the last run weighs 5, the one before 4, ... the 5th back 1
    car  the mean over every earlier run held

A window counts RUNS, not known values. A run whose measure is unknown keeps its place in the window and adds nothing
to it; a window with no known value is NaN. A horse with no earlier run held is NaN in every column. Nothing is
imputed.

THE RUNS, one a horse a day (two rows of one horse on one day are averaged, as the UK block's day blocks are):

  US_Data   us/us_data.py's clean table, rows dated up to USDATA_TO (the file of 8 Dec 2026 ends on 2026-07-16,
            us/us_data.py's docstring and its census). Every row is a run. Its trust rules decide the measures:
              win  won (1/0 only in a race with one trusted winner; NaN otherwise)
              plc  fin_pos_trusted <= 3 where fin_pos_trusted is held
              nfp  (field_size - fin_pos_trusted) / (field_size - 1), only in a race_order_full race (1 the winner,
                   0 last)
              ae   won - p_norm (p_norm is the file's odds chance normalised in a race whose runners all have one)
  Betfair   the starter table (ctx["history"]) after USDATA_TO, where US_Data is stale: a row with a BSP above 1 is a
            run.
              win  Betfair's won (1/0)
              plc  1 for a winner; DRF's section ('placed' is the first three, 'also_ran' is not); else HRN's printed
                   position (first four: 1-3 placed, 4 not), and an HRN result row with no position is an also-ran
              nfp  NaN: neither DRF (first three) nor HRN (first four) prints the full order
              ae   won - the BSP's chance normalised over the market's priced runners
            The two sources never overlap: US_Data up to USDATA_TO, Betfair after it, so no run is counted twice.

THE HORSE. US_Data keys a horse as name + birth year (us/starters.usdata_ids). A starter row and a Betfair history row
take their usdata_horse_id (pre_off: the id of the horse's latest US_Data row before the day), else name|na.

THE TEN COLUMNS, picked from the 4 measures x 5 windows grid so every window and every measure is used and nothing
repeats us/blocks_usdata.py (ud_runs, ud_wins, ud_wr is the career win rate shrunk, ud_days):

    fw_win_l1  fw_win_w5  fw_plc_car  fw_plc_w5  fw_nfp_l1  fw_nfp_m3  fw_nfp_w5  fw_ae_car  fw_ae_m5  fw_ae_w5

Every feature is from rows dated before the row's meeting_date: US_Data rows by their date, starter history rows by
their meeting_date. The same-day row and anything later are never read (us.feature_cache.leak_check proves it).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "fw_"
COLUMNS = ["fw_win_l1", "fw_win_w5", "fw_plc_car", "fw_plc_w5", "fw_nfp_l1", "fw_nfp_m3", "fw_nfp_w5", "fw_ae_car",
           "fw_ae_m5", "fw_ae_w5"]
SOURCES = ("usdata",)
KEYS = ["market_id", "selection_id"]

MEASURES = ["win", "plc", "nfp", "ae"]
#: the last US_Data day used; Betfair history is read only after it (the US_Data file of 8 Dec 2026 ends here)
USDATA_TO = "2026-07-16"
MEAN_WINDOWS = (3, 5)
WEIGHTED_WINDOW = 5
DEPTH = 5


def _key(horse_norm: pd.Series, horse_id: pd.Series | None) -> pd.Series:
    """The horse: its US_Data id (name|birth year) where held, else name|na."""
    k = horse_norm.astype(str) + "|na"
    if horse_id is None:
        return k
    hid = horse_id.astype("object")
    return pd.Series(np.where(hid.notna(), hid.astype(str), k), index=horse_norm.index)


def usdata_runs(clean: pd.DataFrame, to: str | None = None) -> pd.DataFrame:
    """One row a US_Data run up to ``to`` (USDATA_TO): key, date and the four measures (us/us_data.py's trust
    rules)."""
    to = to or USDATA_TO
    c = clean[clean["date"].astype(str) <= to]
    key = c["horse_norm"].astype(str) + "|" + c["birth_year"].astype("string").fillna("na")
    won = pd.to_numeric(c["won"], errors="coerce")
    pos = pd.to_numeric(c["fin_pos_trusted"], errors="coerce")
    n = pd.to_numeric(c["field_size"], errors="coerce").astype(float)
    full = c["race_order_full"].astype("boolean").fillna(False).astype(bool) if "race_order_full" in c else False
    with np.errstate(invalid="ignore", divide="ignore"):
        nfp = ((n - pos) / (n - 1).where(n > 1)).where(full & pos.notna())
    return pd.DataFrame({"key": key.to_numpy(), "date": c["date"].astype(str).to_numpy(), "win": won.to_numpy(),
                         "plc": (pos <= 3).astype(float).where(pos.notna()).to_numpy(),
                         "nfp": nfp.clip(0.0, 1.0).to_numpy(),
                         "ae": (won - pd.to_numeric(c["p_norm"], errors="coerce")).to_numpy()})


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return df[name] if name in df else pd.Series(np.nan, index=df.index)


def betfair_runs(history: pd.DataFrame, after: str | None = None) -> pd.DataFrame:
    """One row a Betfair run dated after ``after`` (USDATA_TO): key, date and the four measures (nfp always NaN)."""
    after = after or USDATA_TO
    h = history[history["meeting_date"].astype(str) > after]
    bsp = pd.to_numeric(_col(h, "bsp"), errors="coerce")
    h = h[bsp > 1]
    bsp = bsp[bsp > 1]
    won = pd.to_numeric(_col(h, "won"), errors="coerce")
    won = won.where(won.isin([0, 1]))
    p = 1.0 / bsp
    pn = p / p.groupby(h["market_id"]).transform("sum")
    sec = _col(h, "drf_section").astype("object")
    hpos = pd.to_numeric(_col(h, "hrn_finish_pos"), errors="coerce")
    hres = pd.to_numeric(_col(h, "hrn_field_ran"), errors="coerce").notna()
    plc = pd.Series(np.nan, index=h.index)
    plc[hres & hpos.isna()] = 0.0                              # an HRN also-ran
    plc[hpos.notna()] = (hpos[hpos.notna()] <= 3).astype(float)
    plc[sec == "also_ran"] = 0.0
    plc[sec == "placed"] = 1.0
    plc[won == 1] = 1.0
    return pd.DataFrame({"key": _key(h["horse_norm"], _col(h, "usdata_horse_id")).to_numpy(),
                         "date": h["meeting_date"].astype(str).str[:10].to_numpy(), "win": won.to_numpy(),
                         "plc": plc.to_numpy(), "nfp": np.full(len(h), np.nan), "ae": (won - pn).to_numpy()})


def runs(clean: pd.DataFrame | None, history: pd.DataFrame | None) -> pd.DataFrame:
    """Every run held, one a horse a day, sorted by horse then day."""
    parts = []
    if clean is not None and len(clean):
        parts.append(usdata_runs(clean))
    if history is not None and len(history):
        parts.append(betfair_runs(history))
    if not parts:
        return pd.DataFrame(columns=["key", "date", *MEASURES])
    r = pd.concat(parts, ignore_index=True)
    r = r.groupby(["key", "date"], sort=True)[MEASURES].mean().reset_index()
    return r


def windows(r: pd.DataFrame, key: np.ndarray, day: np.ndarray) -> dict[str, np.ndarray]:
    """Every measure x window for each (key, day) target, from runs of the key dated strictly before the day."""
    n = len(key)
    out: dict[str, np.ndarray] = {}
    if r.empty or n == 0:
        return {f"{m}_{w}": np.full(n, np.nan) for m in MEASURES for w in ("l1", "m3", "m5", "w5", "car")}
    r = r.reset_index(drop=True)
    rkey = pd.factorize(r["key"])[0]
    rdt = pd.to_datetime(r["date"], format="%Y-%m-%d")
    right = pd.DataFrame({"dt": rdt, "key": r["key"].to_numpy(), "ri": np.arange(len(r), dtype=float)})
    right = right.sort_values("dt", kind="mergesort")
    left = pd.DataFrame({"_i": np.arange(n), "dt": pd.to_datetime(pd.Series(day).str[:10], format="%Y-%m-%d"),
                         "key": key.astype(object)}).sort_values("dt", kind="mergesort")
    m = pd.merge_asof(left, right, on="dt", by="key", direction="backward", allow_exact_matches=False)
    ri = m.set_index("_i")["ri"].reindex(np.arange(n)).to_numpy()
    has = np.isfinite(ri)
    last = np.where(has, ri, 0).astype(np.int64)
    lag_ok = []
    for j in range(DEPTH):
        rj = last - j
        lag_ok.append(has & (rj >= 0) & (rkey[np.clip(rj, 0, None)] == rkey[last]))
    for meas in MEASURES:
        v = r[meas].to_numpy(dtype=float)
        x = [np.where(lag_ok[j], v[np.clip(last - j, 0, None)], np.nan) for j in range(DEPTH)]
        out[f"{meas}_l1"] = x[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            for k in MEAN_WINDOWS:
                s = sum(np.nan_to_num(x[j]) for j in range(k))
                c = sum(np.isfinite(x[j]).astype(float) for j in range(k))
                out[f"{meas}_m{k}"] = np.where(c > 0, s / np.where(c > 0, c, 1.0), np.nan)
            k = WEIGHTED_WINDOW
            s = sum((k - j) * np.nan_to_num(x[j]) for j in range(k))
            c = sum((k - j) * np.isfinite(x[j]).astype(float) for j in range(k))
            out[f"{meas}_w{k}"] = np.where(c > 0, s / np.where(c > 0, c, 1.0), np.nan)
            f = np.isfinite(v)
            cs = pd.Series(np.where(f, v, 0.0)).groupby(rkey).cumsum().to_numpy()
            cn = pd.Series(f.astype(float)).groupby(rkey).cumsum().to_numpy()
            ok = has & (cn[last] > 0)
            out[f"{meas}_car"] = np.where(ok, cs[last] / np.where(ok, cn[last], 1.0), np.nan)
    return out


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """KEYS + COLUMNS for every starter row, in one pass."""
    clean = ctx["sources"].get("usdata")
    r = runs(clean, ctx.get("history"))
    key = _key(starters["horse_norm"], _col(starters, "usdata_horse_id")).to_numpy()
    w = windows(r, key, starters["meeting_date"].astype(str).to_numpy())
    out = starters[KEYS].reset_index(drop=True).copy()
    for c in COLUMNS:
        out[c] = w[c[len(PREFIX):]].astype(float)
    return out


def coverage(out: pd.DataFrame, starters: pd.DataFrame) -> dict:
    """Counts only: rows by year and the share of rows with each column set."""
    yr = starters["meeting_date"].astype(str).str[:4].to_numpy()
    d = out[COLUMNS].notna().assign(year=yr)
    by = {y: {"rows": int(len(g)), **{c: round(float(g[c].mean()), 4) for c in COLUMNS}}
          for y, g in d.groupby("year")}
    return {"rows": int(len(out)), "share_set": {c: round(float(out[c].notna().mean()), 4) for c in COLUMNS},
            "by_year": by}
