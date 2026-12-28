"""The pedigree block: sire and dam produce records and the horse's age, from US_Data rows dated strictly before the
race day. US model plan of 7 Dec 2026 (reports/us_model_review_1207.md section 3, SIRE and pedigree rows): crop-lagged
only, never an undated career snapshot.

WHO THE HORSE IS BY AND OUT OF. The sire and dam are read off the horse's latest US_Data row dated strictly before the
meeting date (matched on the normalised name, as us/starters.py join_usdata). A horse with no earlier US_Data row (a
debut runner) takes its sire from the HRN card (hrn_sire, pre_off: the card is out before the race) and has no dam.
Sire and dam names are keyed by betfair_prices.normalise_horse.

THE PRODUCE RECORD. Every US_Data row of another runner by the same sire (out of the same dam) dated strictly before
the meeting date, with a trusted result and price (won and p_norm both known, us/us_data.py's trust rules). The
horse's own earlier runs are taken out, so the record is its relatives' and not its own form.

  pd_sire_ae        sire progeny A/E: (wins + AE_K) / (sum p_norm + AE_K), shrunk to 1 with AE_K expected wins
  pd_sire_debut_ae  the same over progeny debut runs (a horse's first US_Data row, dated at least DEBUT_WARMUP_DAYS
                    after the file's first day, so a career already under way when the file starts is not a debut)
  pd_sire_dist_ae   the same over progeny runs in today's distance band (DIST_BANDS; today's distance is the Betfair
                    distance_m, else the HRN card's hrn_distance_m; NaN when neither is known)
  pd_sire_runs      log(1 + progeny runs in the overall record)
  pd_dam_wr         dam produce win rate: wins / runs, shrunk to us.form_features.PRIOR_WIN with PRIOR_K runs
  pd_dam_ae         dam produce A/E, shrunk to 1 with AE_K expected wins
  pd_dam_runs       log(1 + produce runs in the dam's record)
  pd_age            meeting year - birth year (US horses age on 1 January), birth year from the latest earlier US_Data
                    row; NaN outside 2 to 12

NaN where the input is missing: no sire known (the four sire columns), no dam known (the three dam columns), no
earlier row (pd_age), and every column for a race on or before US_Data's first day (no history at all). A known sire
or dam with no earlier produce run gets the shrinkage prior (its runs column says 0). After US_Data's last day the
records stop growing; the values are still the latest known and are kept.

Sex: US_Data's gender column is "M" or blank on every row of the 8 Dec 2026 file (3,058,974 "M", 222,065 blank), so no
sex column is built.

Dam names are not unique across horses and the file has no damsire, so two dams of one name share a record.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PREFIX = "pd_"
COLUMNS = ["pd_sire_ae", "pd_sire_debut_ae", "pd_sire_dist_ae", "pd_sire_runs", "pd_dam_wr", "pd_dam_ae",
           "pd_dam_runs", "pd_age"]
SOURCES = ("usdata",)
KEYS = ["market_id", "selection_id"]

#: the weight, in expected wins (sum of p_norm), that shrinks an A/E to 1 (fixed before any read)
AE_K = 5.0
#: a first US_Data row counts as a debut only this many days after the file's first day
DEBUT_WARMUP_DAYS = 365
#: distance bands, metres: [0, 1300) sprint, [1300, 1600) middle, [1600, inf) route
DIST_BANDS = (1300.0, 1600.0)
AGE_RANGE = (2, 12)


def _norm(s: pd.Series) -> pd.Series:
    import betfair_prices as bp
    s = pd.Series(s, dtype="object")
    u = pd.Series(s.dropna().unique())
    m = dict(zip(u, u.map(bp.normalise_horse)))
    out = s.map(m)
    return out.where(out.astype(str).str.len() > 0)


def _band(d) -> pd.Series:
    d = pd.to_numeric(pd.Series(d), errors="coerce").astype(float)
    b = pd.Series(np.digitize(d.fillna(0).to_numpy(), DIST_BANDS), index=d.index).astype(str)
    return b.where(d.notna() & (d > 0))


def _dt(s) -> np.ndarray:
    return pd.to_datetime(pd.Series(s).astype(str).str[:10], format="%Y-%m-%d").to_numpy()


def runs(usdata: pd.DataFrame) -> pd.DataFrame:
    """One US_Data row a run: date, horse, sire and dam keys, distance band, debut flag, won, p_norm."""
    u = usdata
    r = pd.DataFrame({"dt": _dt(u["date"]), "horse": u["horse_norm"].astype(str).to_numpy(),
                      "by": pd.to_numeric(u["birth_year"], errors="coerce").to_numpy(dtype=float),
                      "sire": _norm(u["sire"]).to_numpy(), "dam": _norm(u["dam"]).to_numpy(),
                      "band": _band(u["distance_m"]).to_numpy(),
                      "won": pd.to_numeric(u["won"], errors="coerce").to_numpy(dtype=float),
                      "p": pd.to_numeric(u["p_norm"], errors="coerce").to_numpy(dtype=float)})
    hid = r["horse"] + "|" + pd.Series(r["by"]).map(lambda v: "na" if pd.isna(v) else f"{v:.0f}")
    order = np.argsort(r["dt"].to_numpy(), kind="stable")
    first = np.zeros(len(r), dtype=bool)
    first[order] = ~hid.iloc[order].duplicated().to_numpy()      # one first row a horse, even with two that day
    start = r["dt"].min() if len(r) else pd.NaT
    r["debut"] = first & (r["dt"] >= start + pd.Timedelta(days=DEBUT_WARMUP_DAYS)).to_numpy()
    r["known"] = r["won"].notna() & r["p"].notna()
    return r


def _cum(rows: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    """Per key and day: running sums of wins, expected wins and runs over rows with a trusted result and price."""
    k = rows["known"].to_numpy() & key.notna().to_numpy()
    a = pd.DataFrame({"key": key[k].to_numpy(), "dt": rows["dt"].to_numpy()[k], "w": rows["won"].to_numpy()[k],
                      "e": rows["p"].to_numpy()[k], "n": 1.0})
    a = a.groupby(["key", "dt"], sort=True)[["w", "e", "n"]].sum().reset_index()
    a[["w", "e", "n"]] = a.groupby("key")[["w", "e", "n"]].cumsum()
    return a.sort_values("dt", kind="mergesort").reset_index(drop=True)


def _asof(dt: np.ndarray, key: pd.Series, cum: pd.DataFrame) -> pd.DataFrame:
    """For each target: (w, e, n) of its key's latest cumulative row dated STRICTLY before its day; 0 with none."""
    t = pd.DataFrame({"_i": np.arange(len(dt)), "dt": dt, "key": key.to_numpy()})
    lf = t.dropna(subset=["key"]).sort_values("dt", kind="mergesort")
    res = pd.DataFrame(0.0, index=np.arange(len(dt)), columns=["w", "e", "n"])
    if lf.empty or cum.empty:
        return res
    m = pd.merge_asof(lf, cum, on="dt", by="key", direction="backward", allow_exact_matches=False)
    res.loc[m["_i"].to_numpy(), ["w", "e", "n"]] = m[["w", "e", "n"]].fillna(0.0).to_numpy()
    return res


def _cat(*parts: pd.Series) -> pd.Series:
    out = parts[0].astype("object")
    for p in parts[1:]:
        out = out + "|" + p.astype("object")
    return out


def _record(r: pd.DataFrame, mask, group: str, dt, tgt_group: pd.Series, tgt_horse: pd.Series,
            tgt_band: pd.Series | None = None) -> pd.DataFrame:
    """The relatives' record: the group's (sire or dam) sums before the day minus the horse's own runs under it."""
    rr = r[mask].reset_index(drop=True)
    g, h = rr[group], rr["horse"]
    tg, th = tgt_group, tgt_horse
    if tgt_band is not None:
        g, tg = _cat(g, rr["band"]), _cat(tgt_group, tgt_band)
    tot = _asof(dt, tg, _cum(rr, g))
    own = _asof(dt, _cat(tg, th), _cum(rr, _cat(g, h)))
    return (tot - own).clip(lower=0.0)


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    from model.shrinkage import shrunk_mean
    from us.form_features import PRIOR_K, PRIOR_WIN

    u = ctx["sources"]["usdata"]
    st = starters.reset_index(drop=True)
    n = len(st)
    D = _dt(st["meeting_date"])
    horse = st["horse_norm"].astype(str).reset_index(drop=True)
    r = runs(u)

    # the horse's sire, dam and birth year: its latest US_Data row dated strictly before the day
    last = r[["dt", "horse", "sire", "dam", "by"]].sort_values(["horse", "dt"], kind="mergesort")
    last = last.drop_duplicates(["horse", "dt"], keep="last").sort_values("dt", kind="mergesort")
    lf = pd.DataFrame({"_i": np.arange(n), "dt": D, "horse": horse.to_numpy()}).sort_values("dt", kind="mergesort")
    me = pd.merge_asof(lf, last, on="dt", by="horse", direction="backward", allow_exact_matches=False)
    me = me.set_index("_i").reindex(np.arange(n))
    card_sire = _norm(st["hrn_sire"]) if "hrn_sire" in st else pd.Series([np.nan] * n, dtype="object")
    sire = me["sire"].astype("object").where(me["sire"].notna(), card_sire.to_numpy())
    sire = pd.Series(sire.to_numpy(), dtype="object")
    dam = pd.Series(me["dam"].to_numpy(), dtype="object")
    dist = pd.to_numeric(st["distance_m"], errors="coerce") if "distance_m" in st else pd.Series(np.nan, index=st.index)
    if "hrn_distance_m" in st:
        dist = dist.fillna(pd.to_numeric(st["hrn_distance_m"], errors="coerce"))
    band = _band(dist.reset_index(drop=True))

    allrows = np.ones(len(r), dtype=bool)
    sr = _record(r, allrows, "sire", D, sire, horse)
    sd = _record(r, r["debut"].to_numpy(), "sire", D, sire, horse)
    sb = _record(r, r["band"].notna().to_numpy(), "sire", D, sire, horse, tgt_band=band)
    dr = _record(r, allrows, "dam", D, dam, horse)

    out = pd.DataFrame(index=np.arange(n))
    out["pd_sire_ae"] = shrunk_mean(sr["w"], sr["e"], 1.0, AE_K)
    out["pd_sire_debut_ae"] = shrunk_mean(sd["w"], sd["e"], 1.0, AE_K)
    out["pd_sire_dist_ae"] = shrunk_mean(sb["w"], sb["e"], 1.0, AE_K)
    out["pd_sire_runs"] = np.log1p(sr["n"].to_numpy())
    out["pd_dam_wr"] = shrunk_mean(dr["w"], dr["n"], PRIOR_WIN, PRIOR_K)
    out["pd_dam_ae"] = shrunk_mean(dr["w"], dr["e"], 1.0, AE_K)
    out["pd_dam_runs"] = np.log1p(dr["n"].to_numpy())
    year = pd.DatetimeIndex(D).year.to_numpy(dtype=float)
    age = year - me["by"].to_numpy(dtype=float)
    out["pd_age"] = np.where((age >= AGE_RANGE[0]) & (age <= AGE_RANGE[1]), age, np.nan)

    no_sire = sire.isna().to_numpy()
    out.loc[no_sire, ["pd_sire_ae", "pd_sire_debut_ae", "pd_sire_dist_ae", "pd_sire_runs"]] = np.nan
    out.loc[band.isna().to_numpy(), "pd_sire_dist_ae"] = np.nan
    out.loc[dam.isna().to_numpy(), ["pd_dam_wr", "pd_dam_ae", "pd_dam_runs"]] = np.nan
    start = r["dt"].min() if len(r) else None
    if start is None or pd.isna(start):
        out.loc[:, COLUMNS] = np.nan
    else:
        out.loc[D <= np.datetime64(start), COLUMNS] = np.nan
    return pd.concat([st[KEYS].reset_index(drop=True), out[COLUMNS].astype(float)], axis=1)


def coverage(out: pd.DataFrame, starters: pd.DataFrame) -> dict:
    """Counts only: rows, and the share of rows with each column, overall and by year."""
    y = starters["meeting_date"].astype(str).str[:4].to_numpy()
    o = out[COLUMNS].reset_index(drop=True)
    rep = {"rows": len(o), "share": {c: round(float(o[c].notna().mean()), 4) if len(o) else None
                                           for c in COLUMNS}}
    rep["by_year"] = {yr: {"rows": len(g), **{c: round(float(g[c].notna().mean()), 4) for c in COLUMNS}}
                      for yr, g in o.groupby(y)}
    return rep
