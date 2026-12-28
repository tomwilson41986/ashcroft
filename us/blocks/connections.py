"""The connections block: trainer, jockey, owner, trainer-jockey pair and trainer-at-track against the market, over
30 and 365 trailing days, shrunk with model.shrinkage. The US port of the UK connection_windows / connections_rating
A-E (reports/us_model_review_1207.md section 3: "bookings, connection_windows, connections_rating ... DIRECT on ae").

A-E here is won minus the runner's race-normalised market chance, summed over the connection's runs in the window and
shrunk to 0 with the weight of AE_K runs (us/blocks_usdata.py's constant, fixed before any read):

    ae = shrunk_mean(sum(won - chance), runs, 0, AE_K)

THE RUNS (the event table, every one dated strictly before the row's meeting date):

  US_Data   us/us_data.py's clean rows with won and p_norm both known: chance = p_norm (the race-normalised odds
            chance), trainer, jockey and owner as printed. No track.
  Betfair   the starter table's own earlier rows (ctx["history"]) with a BSP over 1 and a 0/1 result: chance = 1/bsp
            normalised over the market's runners with a BSP. Trainer and jockey from the HRN card (hrn_trainer,
            hrn_jockey), else from the US_Data row of the same horse on that same earlier day (when the name is
            there once). These rows count in the trainer, jockey and pair windows only on a day US_Data holds no row
            at all: after the file ends (2026-07-16 for the file of 8 Dec 2026) and on its gap days, so a race is
            never counted twice. The trainer-at-track cut reads only Betfair rows (US_Data carries no track), every
            day.

TODAY'S CONNECTIONS: the trainer and jockey on today's HRN card (pre_off) when held, else those of the horse's last
run held (US_Data or a Betfair row with a trainer, strictly before the day). The owner is the one on the horse's last
US_Data row: US_Data is the only owner source. Names are keyed by ``person_key`` (lower case, no full stops or
commas, single spaces), which matches HRN's "William L. Aylor, Jr." with US_Data's "William L. Aylor jr.".

THE COLUMNS (ud_tr_ae and ud_jk_ae already hold the 365-day trainer and jockey A-E on US_Data; not repeated):

  cn_tr_ae30     trainer A-E, 30 days
  cn_jk_ae30     jockey A-E, 30 days
  cn_tj_ae365    trainer-jockey pair A-E, 365 days
  cn_ow_ae30     owner A-E, 30 days (US_Data only)
  cn_ow_ae365    owner A-E, 365 days (US_Data only)
  cn_trk_ae365   trainer at today's track A-E, 365 days (Betfair rows only)
  cn_tr_n30      log(1 + the trainer's runs held in the 30 days): how much cn_tr_ae30 rests on
  cn_trk_n365    log(1 + the trainer's Betfair runs at the track in 365 days)
  cn_tr_change   1 when today's card trainer differs from the trainer of the horse's last run held, 0 when the same;
                 NaN when today's trainer is not on a card or no earlier run is held
  cn_jk_change   the same for the jockey

MISSING STAYS NaN. A column is NaN when its connection is unknown (no card and no earlier run), when its window holds
no run of any connection (the sources stop: US_Data has ended and no Betfair row carries a trainer), when the window
starts before its source's first day (US_Data's for every column but the track cut, the starter table's
for it: no full window of history), and, for the owner columns, when US_Data's latest
day before the meeting date is more than OWNER_STALE_DAYS before it (the file has ended: the owner and his record go
stale). A connection known with no run in the window takes the prior, 0, and its count says so.

Every cut is computed from rows dated strictly before the day (the source's first day before D, the latest US_Data
day before D, the days US_Data holds), so us.feature_cache.leak_check's scramble of the day and of everything after
it cannot move a feature. Nothing reaches Betfair; nothing is fitted.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from model.shrinkage import shrunk_mean
from us.blocks_usdata import AE_K

PREFIX = "cn_"
COLUMNS = ["cn_tr_ae30", "cn_jk_ae30", "cn_tj_ae365", "cn_ow_ae30", "cn_ow_ae365", "cn_trk_ae365", "cn_tr_n30",
           "cn_trk_n365", "cn_tr_change", "cn_jk_change"]
SOURCES = ("usdata",)
KEYS = ["market_id", "selection_id"]
SHORT, LONG = 30, 365
#: owner columns are NaN when US_Data's latest day before the meeting date is more than this many days before it
OWNER_STALE_DAYS = 7

_PUNCT = re.compile(r"[.,]")


def person_key(s: pd.Series) -> pd.Series:
    """A trainer's, jockey's or owner's name as a join key: lower case, full stops and commas removed, single spaces;
    NaN when blank."""
    k = s.astype("string").str.lower().str.replace(_PUNCT, " ", regex=True).str.split().str.join(" ")
    return k.where(k.notna() & (k != ""), other=pd.NA).astype(object)


def _dt(s) -> pd.Series:
    return pd.to_datetime(pd.Series(s).astype(str).str[:10], format="%Y-%m-%d")


def _col(df: pd.DataFrame, c: str) -> pd.Series:
    return df[c] if c in df.columns else pd.Series(np.nan, index=df.index, dtype=object)


def _pair(a: pd.Series, b: pd.Series) -> pd.Series:
    out = a.astype(object) + "|" + b.astype(object)
    return out.where(a.notna() & b.notna(), other=None)


# ---------------------------------------------------------------------------------------------------------- the runs

def usdata_runs(u: pd.DataFrame) -> pd.DataFrame:
    """US_Data rows as runs: dt, horse_norm, trainer, jockey, owner, won, chance (p_norm)."""
    r = pd.DataFrame({"dt": _dt(u["date"]).to_numpy(), "horse_norm": u["horse_norm"].astype(object).to_numpy(),
                      "trainer": person_key(_col(u, "trainer")).to_numpy(),
                      "jockey": person_key(_col(u, "jockey")).to_numpy(),
                      "owner": person_key(_col(u, "owner")).to_numpy(),
                      "won": pd.to_numeric(u["won"], errors="coerce").to_numpy(float),
                      "chance": pd.to_numeric(u["p_norm"], errors="coerce").to_numpy(float)})
    return r


def betfair_runs(h: pd.DataFrame, ur: pd.DataFrame) -> pd.DataFrame:
    """The starter history as runs: chance = 1/bsp normalised over the market's runners with a BSP; trainer and jockey
    from the HRN card, else from the horse's US_Data row on the same day (that day's name held once)."""
    bsp = pd.to_numeric(_col(h, "bsp"), errors="coerce")
    won = pd.to_numeric(_col(h, "won"), errors="coerce")
    ok = (bsp > 1) & won.isin([0, 1])
    d = pd.DataFrame({"dt": _dt(h["meeting_date"]).to_numpy(), "market_id": h["market_id"].to_numpy(),
                      "horse_norm": h["horse_norm"].astype(object).to_numpy(),
                      "track": h["track"].astype(object).to_numpy(),
                      "trainer": person_key(_col(h, "hrn_trainer")).to_numpy(),
                      "jockey": person_key(_col(h, "hrn_jockey")).to_numpy(),
                      "won": won.to_numpy(float), "inv": (1.0 / bsp.where(ok)).to_numpy(float)})
    d = d[ok.to_numpy()].copy()
    d["chance"] = d["inv"] / d.groupby("market_id")["inv"].transform("sum")
    once = ur.drop_duplicates(["dt", "horse_norm"], keep=False)[["dt", "horse_norm", "trainer", "jockey"]]
    m = d[["dt", "horse_norm"]].merge(once, on=["dt", "horse_norm"], how="left")
    d["trainer"] = d["trainer"].where(d["trainer"].notna(), m["trainer"].to_numpy())
    d["jockey"] = d["jockey"].where(d["jockey"].notna(), m["jockey"].to_numpy())
    return d.drop(columns=["inv", "market_id"])


# ------------------------------------------------------------------------------------------------- window arithmetic

def _cum(runs: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per key and day: running sums of (won - chance) and of runs, over runs with all three known."""
    r = runs[runs[by].notna() & runs["won"].notna() & runs["chance"].notna()]
    a = (r.assign(ae=r["won"] - r["chance"], n=1.0).groupby([by, "dt"], sort=True)[["ae", "n"]].sum().reset_index())
    a[["cum_ae", "cum_n"]] = a.groupby(by)[["ae", "n"]].cumsum()
    return a[[by, "dt", "cum_ae", "cum_n"]].rename(columns={by: "key"}).sort_values("dt", kind="mergesort")


def _asof(t: pd.DataFrame, on: str, right: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each row of t (columns _i, ``on``, key): ``cols`` of right's latest row for its key dated STRICTLY before."""
    lf = t[["_i", on, "key"]].dropna(subset=["key"]).sort_values(on, kind="mergesort")
    if lf.empty or right.empty:
        return pd.DataFrame(np.nan, index=t["_i"], columns=cols)
    m = pd.merge_asof(lf, right.rename(columns={"dt": on}), on=on, by="key", direction="backward",
                      allow_exact_matches=False)
    return m.set_index("_i")[cols].reindex(t["_i"])


def window(t: pd.DataFrame, key: pd.Series, runs: pd.DataFrame, by: str, days: int) -> tuple[np.ndarray, np.ndarray]:
    """(sum of won - chance, runs) for each row's key over runs dated D - days to D - 1."""
    cum = _cum(runs, by)
    tt = pd.DataFrame({"_i": t["_i"].to_numpy(), "D": t["D"].to_numpy(), "key": key.to_numpy(),
                       "D_lo": (t["D"] - pd.Timedelta(days=days)).to_numpy()})
    hi = _asof(tt, "D", cum, ["cum_ae", "cum_n"])
    lo = _asof(tt, "D_lo", cum, ["cum_ae", "cum_n"])
    ae = hi["cum_ae"].fillna(0).to_numpy() - lo["cum_ae"].fillna(0).to_numpy()
    n = hi["cum_n"].fillna(0).to_numpy() - lo["cum_n"].fillna(0).to_numpy()
    return ae, n


def _last_before(t: pd.DataFrame, runs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The horse's latest run dated strictly before D: ``cols`` and its dt (as last_dt)."""
    r = runs[["dt", "horse_norm", *cols]].rename(columns={"horse_norm": "key"}).assign(last_dt=runs["dt"])
    r = r.sort_values("dt", kind="mergesort")
    tt = pd.DataFrame({"_i": t["_i"].to_numpy(), "D": t["D"].to_numpy(), "key": t["horse_norm"].to_numpy()})
    return _asof(tt, "D", r, cols + ["last_dt"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------ build

def features(starters: pd.DataFrame, history: pd.DataFrame, usdata: pd.DataFrame) -> pd.DataFrame:
    """The ten columns for each starter row (same order), plus the diagnostics cn_src_trainer ('card', 'last_run' or
    NaN) and cn_owner_valid."""
    t = pd.DataFrame({"_i": np.arange(len(starters)), "D": _dt(starters["meeting_date"]).to_numpy(),
                      "horse_norm": starters["horse_norm"].astype(object).to_numpy(),
                      "track": starters["track"].astype(object).to_numpy(),
                      "card_tr": person_key(_col(starters, "hrn_trainer")).to_numpy(),
                      "card_jk": person_key(_col(starters, "hrn_jockey")).to_numpy()})
    ur = usdata_runs(usdata)
    br = betfair_runs(history, ur)
    ud_days = set(ur["dt"].unique())
    br_fill = br[~br["dt"].isin(ud_days)]                   # Betfair rows on days US_Data holds no row
    ab = pd.concat([ur.drop(columns=["owner"]), br_fill.drop(columns=["track"])], ignore_index=True)

    # today's trainer and jockey: the card, else the horse's last run held (US_Data or a Betfair row with a trainer)
    horse_runs = pd.concat([ur[["dt", "horse_norm", "trainer", "jockey"]],
                            br.loc[br["trainer"].notna(), ["dt", "horse_norm", "trainer", "jockey"]]],
                           ignore_index=True)
    last = _last_before(t, horse_runs, ["trainer", "jockey"])
    tr = t["card_tr"].where(t["card_tr"].notna(), last["trainer"])
    jk = t["card_jk"].where(t["card_jk"].notna(), last["jockey"])
    own = _last_before(t, ur[ur["owner"].notna()], ["owner"])["owner"]

    out = pd.DataFrame(index=t.index)
    first_bf = br["dt"].min() if len(br) else pd.NaT
    first_ud = ur["dt"].min() if len(ur) else pd.NaT

    def ae_col(key, runs, by, days, first):
        ae, n = window(t, key, runs, by, days)
        v = pd.Series(shrunk_mean(ae, n, 0.0, AE_K), index=t.index)
        _, held = window(t, pd.Series("all", index=t.index), runs.assign(**{by: runs[by].notna().map({True: "all"})}),
                         by, days)                       # runs of any connection in the window
        bad = key.isna().to_numpy() | ~(t["D"] >= first + pd.Timedelta(days=days)).to_numpy() | (held == 0)
        v[bad] = np.nan
        return v, pd.Series(np.where(bad, np.nan, np.log1p(n)), index=t.index)

    ab_tr = ab.rename(columns={"trainer": "k"})
    out["cn_tr_ae30"], out["cn_tr_n30"] = ae_col(tr, ab_tr, "k", SHORT, first_ud)
    out["cn_jk_ae30"], _ = ae_col(jk, ab.rename(columns={"jockey": "k"}), "k", SHORT, first_ud)
    out["cn_tj_ae365"], _ = ae_col(_pair(tr, jk), ab.assign(k=_pair(ab["trainer"], ab["jockey"])), "k", LONG,
                                   first_ud)
    uo = ur.rename(columns={"owner": "k"})
    out["cn_ow_ae30"], _ = ae_col(own, uo, "k", SHORT, first_ud)
    out["cn_ow_ae365"], _ = ae_col(own, uo, "k", LONG, first_ud)
    out["cn_trk_ae365"], out["cn_trk_n365"] = ae_col(_pair(tr, t["track"]),
                                                     br.assign(k=_pair(br["trainer"], br["track"])), "k", LONG,
                                                     first_bf)

    # owner columns go stale once US_Data's latest day before D is more than OWNER_STALE_DAYS old
    days_held = np.sort(np.array(list(ud_days), dtype="datetime64[ns]"))
    pos = np.searchsorted(days_held, t["D"].to_numpy(), side="left") - 1        # the latest US_Data day before D
    nat = np.datetime64("NaT", "ns")
    picked = days_held[np.clip(pos, 0, None)] if len(days_held) else np.full(len(pos), nat)
    ud_last = pd.Series(np.where(pos >= 0, picked, nat).astype("datetime64[ns]"), index=t.index)
    owner_valid = ((t["D"] - ud_last).dt.days <= OWNER_STALE_DAYS).to_numpy()
    out.loc[~owner_valid, ["cn_ow_ae30", "cn_ow_ae365"]] = np.nan

    for col, card, lastv in (("cn_tr_change", t["card_tr"], last["trainer"]),
                             ("cn_jk_change", t["card_jk"], last["jockey"])):
        both = card.notna() & lastv.notna()
        out[col] = np.where(both, (card != lastv).astype(float), np.nan)
    out["cn_src_trainer"] = np.where(t["card_tr"].notna(), "card", np.where(tr.notna(), "last_run", None))
    out["cn_owner_valid"] = owner_valid
    out.index = starters.index
    return out


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    f = features(starters, ctx["history"], ctx["sources"]["usdata"])
    return pd.concat([starters[KEYS].reset_index(drop=True), f[COLUMNS].reset_index(drop=True).astype(float)],
                     axis=1)


def coverage(starters: pd.DataFrame, feats: pd.DataFrame) -> dict:
    """Counts only: rows by year, the share of rows with each column, where today's trainer came from."""
    y = _dt(starters["meeting_date"]).dt.year.to_numpy()
    rep = {"rows": len(starters), "by_year": {}}
    for yr in sorted(set(y)):
        m = y == yr
        f = feats[m]
        rep["by_year"][str(yr)] = {"rows": int(m.sum()),
                                   "share_non_null": {c: round(float(f[c].notna().mean()), 4) for c in COLUMNS},
                                   "trainer_from": {k: int(v) for k, v in
                                                    f["cn_src_trainer"].fillna("none").value_counts().items()}}
    rep["share_non_null"] = {c: round(float(feats[c].notna().mean()), 4) for c in COLUMNS} if len(feats) else {}
    return rep
