"""The intent block: what the trainer's choices on the card say, and how the trainer's earlier runners with the same
choice did against their price.

US model plan of 7 Dec 2026 (reports/us_model_review_1207.md section 3, the block table: intent, after
model/intent_features.py); batch 2. The UK block reads a trainer's choices off the card (a return from a break, a drop
in class, a new yard, a debut) and measures each trainer x angle record as the decayed, shrunk mean of (won - p) over
earlier days, p the price's own chance. The US version keeps that measure and takes the angles the US sources hold.

THE ANGLES, each a flag for the runner (1, 0, or NaN where it cannot be known):

  it_layoff         a return from 60+ days since the horse's last run
  it_second_up      the second start off such a break (the last run was itself a return from 60+ days, today's gap is
                    under 60)
  it_class_drop     today's claiming price under 90% of the last run's, where both races carry one; else today's purse
                    under 90% of the last run's
  it_surface_switch today's surface (HRN's card header: dirt, turf, synthetic) is not the last run's
  it_trainer_change today's trainer (HRN's card) is not the last run's
  it_debut          a first-time starter: no run held before the day
  it_short_turn     a return inside 14 days

and the trainer's record with them:

  it_ae_sum         the sum over the runner's angles of the trainer's A-E with that angle: the decayed (half-life 730
                    days), shrunk (toward 0 by 60 effective runners) mean of (won - p) over the trainer's earlier
                    runners with the angle; 0 for a runner with no angle; NaN where today's trainer is not on the card
  it_ae_best        the largest of those A-E values (0 with no angle, NaN as it_ae_sum)
  it_n_angles       how many of the seven flags are 1 (NaN where all seven are unknown)

The half-life and the shrinkage are model/intent_features.py's INTENT_HALFLIFE_DAYS and INTENT_AE_K, by import.

THE RUNS. One row a horse a day, from every source the block may read, the first non-empty value taken in this order:
US_Data (us/us_data.py clean table: trainer, purse, won and p_norm, the price's chance from the file's odds), HRN's
history (us/form_history.py: trainer, surface, claim price, purse, won), and the earlier starter rows (ctx history:
hrn_trainer, drf_surface else hrn_surface, the claim price and purse of HRN else DRF, won, and p from the BSPs where
every runner of the market has one). A runner's last run is the latest of these dated STRICTLY BEFORE its meeting date.

WHAT IS LEFT EMPTY (never guessed):

  - a long gap (a break, no short turnaround, the second start off a break) and a debut on a day US_Data does not
    cover: no US_Data row in the COVER_DAYS days before it, or fewer than DEPTH_DAYS of US_Data behind it. A run
    missing from the sources can only make a gap look longer, so a short gap is kept on any day. US_Data runs
    31 Dec 2014 - 16 Jul 2026, so after its end a long gap or a debut is empty until the file is refreshed; HRN and
    the starter rows still supply the last run, its trainer, surface and class.
  - every angle where the last run is more than LINK_DAYS before the day: a name that comes back after that long may be
    another horse under the same name.
  - the trainer change and surface switch where either side is not printed; the class drop where neither the claim
    prices nor the purses of both races are held.

Today's values are pre_off starter columns only (us/starters.py COLUMN_SPEC): hrn_trainer, hrn_surface,
hrn_claim_price_usd else drf_claim_max, hrn_purse_usd else drf_purse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.intent_features import INTENT_AE_K, INTENT_HALFLIFE_DAYS
from model.race_shape import _codes, asof_decayed_mean, shrink

PREFIX = "it_"
ANGLES = ("layoff", "second_up", "class_drop", "surface_switch", "trainer_change", "debut", "short_turn")
COLUMNS = [f"it_{a}" for a in ANGLES] + ["it_ae_sum", "it_ae_best", "it_n_angles"]
SOURCES = ("usdata", "hrn_history")
KEYS = ["market_id", "selection_id"]

LAYOFF_DAYS = 60
SHORT_TURN_DAYS = 14
#: a class drop: today's level under this share of the last run's
DROP_SHARE = 0.9
#: a day is covered for the gap angles when US_Data holds a row in the COVER_DAYS days before it ...
COVER_DAYS = 3
#: ... and at least DEPTH_DAYS of US_Data behind it
DEPTH_DAYS = 365
#: a last run further back than this is not linked (the name may be another horse's)
LINK_DAYS = 730

_SURF = (("turf", "turf"), ("dirt", "dirt"), ("all weather", "synthetic"), ("synthetic", "synthetic"),
         ("tapeta", "synthetic"), ("polytrack", "synthetic"))
_RUN_COLS = ["trainer", "surface", "claim", "purse", "won", "p"]


# ------------------------------------------------------------------------------------------------------- the values

def trainer_key(s: pd.Series) -> pd.Series:
    """A trainer's name as a key: lower case, no full stops or commas, single spaces; NaN when blank."""
    t = s.astype("string").str.lower().str.replace(r"[.,]", " ", regex=True).str.split().str.join(" ").fillna("")
    v = t.to_numpy(object)
    return pd.Series(np.where(v != "", v, np.nan), index=s.index, dtype=object)


def surface_class(s: pd.Series) -> pd.Series:
    """dirt, turf or synthetic from HRN's or DRF's surface words ('Inner turf', 'All Weather Track'); NaN otherwise
    (a jump race, a blank)."""
    low = s.astype("string").str.lower().fillna("")
    out = np.full(len(s), np.nan, dtype=object)
    for word, cls in reversed(_SURF):                              # the first word listed wins
        out = np.where(low.str.contains(word, regex=False).to_numpy(bool), cls, out)
    return pd.Series(out, index=s.index, dtype=object)


def _num(df: pd.DataFrame, col: str, positive: bool = True) -> pd.Series:
    if col not in df:
        return pd.Series(np.nan, index=df.index)
    v = pd.to_numeric(df[col], errors="coerce").astype(float)
    return v.where(v > 0) if positive else v


def _col(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] if col in df else pd.Series(np.nan, index=df.index, dtype=object)


def _days(s: pd.Series) -> np.ndarray:
    d = pd.to_datetime(s.astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
    return np.where(d.isna().to_numpy(), -1, d.to_numpy().astype("datetime64[D]").astype(np.int64))


# ---------------------------------------------------------------------------------------------------------- the runs

def runs(history: pd.DataFrame, sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row a (horse_norm, day) from US_Data, HRN's history and the starter history, first non-empty value in that
    order: day, horse_norm, trainer, surface, claim, purse, won, p. Rows on every date: the caller reads only rows
    before the day it builds for."""
    parts = []
    u = sources.get("usdata")
    if u is not None and len(u):
        parts.append(pd.DataFrame({"day": _days(u["date"]), "horse_norm": u["horse_norm"].astype(str).to_numpy(),
                                   "trainer": trainer_key(_col(u, "trainer")).to_numpy(), "surface": np.nan,
                                   "claim": np.nan, "purse": _num(u, "purse_usd").to_numpy(),
                                   "won": _num(u, "won", False).to_numpy(), "p": _num(u, "p_norm").to_numpy(),
                                   "_src": 0}))
    h = sources.get("hrn_history")
    if h is not None and len(h):
        parts.append(pd.DataFrame({"day": _days(h["race_date"]), "horse_norm": h["horse_norm"].astype(str).to_numpy(),
                                   "trainer": trainer_key(_col(h, "trainer")).to_numpy(),
                                   "surface": surface_class(_col(h, "surface")).to_numpy(),
                                   "claim": _num(h, "claim_price_usd").to_numpy(),
                                   "purse": _num(h, "purse_usd").to_numpy(), "won": _num(h, "won", False).to_numpy(),
                                   "p": np.nan, "_src": 1}))
    if history is not None and len(history):
        st = history
        surf = surface_class(_col(st, "drf_surface")).fillna(surface_class(_col(st, "hrn_surface")))
        bsp = _num(st, "bsp")
        inv = 1.0 / bsp.where(bsp > 1)
        g = inv.groupby(st["market_id"])
        priced = g.transform("count") == g.transform("size")
        p = (inv / g.transform("sum")).where(priced)
        parts.append(pd.DataFrame({"day": _days(st["meeting_date"]),
                                   "horse_norm": st["horse_norm"].astype(str).to_numpy(),
                                   "trainer": trainer_key(_col(st, "hrn_trainer")).to_numpy(),
                                   "surface": surf.to_numpy(),
                                   "claim": _num(st, "hrn_claim_price_usd").fillna(
                                       _num(st, "drf_claim_max")).to_numpy(),
                                   "purse": _num(st, "hrn_purse_usd").fillna(_num(st, "drf_purse")).to_numpy(),
                                   "won": _num(st, "won", False).to_numpy(), "p": p.to_numpy(), "_src": 2}))
    if not parts:
        return pd.DataFrame({"day": pd.Series(dtype=np.int64), "horse_norm": pd.Series(dtype=object),
                             **{c: pd.Series(dtype=object if c in ("trainer", "surface") else float)
                                for c in _RUN_COLS}})
    r = pd.concat(parts, ignore_index=True)
    r = r[(r["day"] >= 0) & (r["horse_norm"] != "") & (r["horse_norm"] != "nan")]
    r = r.sort_values(["horse_norm", "day", "_src"], kind="mergesort")
    out = r.groupby(["horse_norm", "day"], sort=True)[_RUN_COLS].first().reset_index()
    # won and p of one run must be one race's: p is kept only where won is held
    out.loc[out["won"].isna(), "p"] = np.nan
    return out


def cover(usdata: pd.DataFrame | None, qday: np.ndarray) -> np.ndarray:
    """True where US_Data holds a row in the COVER_DAYS days before the day and its first row is DEPTH_DAYS or more
    before it. Reads only US_Data rows dated before the day."""
    if usdata is None or not len(usdata):
        return np.zeros(len(qday), dtype=bool)
    d = np.unique(_days(usdata["date"]))
    d = d[d >= 0]
    if not len(d):
        return np.zeros(len(qday), dtype=bool)
    i = np.searchsorted(d, qday, side="left") - 1                 # the latest US_Data day strictly before
    last = np.where(i >= 0, d[np.clip(i, 0, None)], -10**9)
    return (i >= 0) & (qday - last <= COVER_DAYS) & (qday - d[0] >= DEPTH_DAYS)


def _angles(day, trainer, surface, claim, purse, has_prev, pday, ptrainer, psurface, pclaim, ppurse, pgap,
            covered, pcovered) -> dict[str, np.ndarray]:
    """The seven flags from a run's values and its last run's.

    ``pgap`` is the last run's own gap to the run before it (NaN when none is held); ``covered``/``pcovered`` say
    whether US_Data covers the run's / the last run's day (``cover``). A run missing from the sources can only make
    a gap look longer, so a short gap is certain on any day and a long one (a break, no short turnaround) or a
    debut only on a covered day."""
    with np.errstate(invalid="ignore"):
        gap = np.where(has_prev, day - pday, np.nan)
        linked = ~has_prev | (gap <= LINK_DAYS)
        ok = has_prev & linked
        nan = np.full(len(day), np.nan)
        out = {}
        long_ = ok & (gap >= LAYOFF_DAYS)
        out["layoff"] = np.where(ok & ~long_, 0.0, np.where(long_ & covered, 1.0,
                                                          np.where(~has_prev & covered, 0.0, nan)))
        short = ok & (gap < SHORT_TURN_DAYS)
        out["short_turn"] = np.where(short, 1.0, np.where(ok & covered, 0.0,
                                                          np.where(~has_prev & covered, 0.0, nan)))
        out["debut"] = np.where(ok, 0.0, np.where(~has_prev & covered, 1.0, nan))
        pg_ok = np.isfinite(pgap) & (pgap <= LINK_DAYS)
        p_long = pg_ok & (pgap >= LAYOFF_DAYS)
        prev_state = np.where(pg_ok & ~p_long, 0.0, np.where(p_long & pcovered, 1.0,
                                                             np.where(~np.isfinite(pgap) & pcovered, 0.0, nan)))
        out["second_up"] = np.where(ok & ~long_, prev_state, np.where(long_ & covered, 0.0,
                                                                     np.where(~has_prev & covered, 0.0, nan)))
        both_c = ok & np.isfinite(claim) & np.isfinite(pclaim)
        both_p = ok & np.isfinite(purse) & np.isfinite(ppurse)
        drop = np.where(both_c, claim < DROP_SHARE * pclaim, purse < DROP_SHARE * ppurse)
        out["class_drop"] = np.where(both_c | both_p, drop.astype(float), nan)
    for name, now, then in (("trainer_change", trainer, ptrainer), ("surface_switch", surface, psurface)):
        a, b = pd.Series(now, dtype=object), pd.Series(then, dtype=object)
        k = ok & a.notna().to_numpy() & b.notna().to_numpy()
        out[name] = np.where(k, (a.astype(str).to_numpy() != b.astype(str).to_numpy()).astype(float), np.nan)
    return out


def _history_angles(r: pd.DataFrame, usdata) -> pd.DataFrame:
    """The seven flags of every run in the run table (sorted by horse, day), each from the row before it, the
    horse's last run; and each run's gap to that run."""
    hn = r["horse_norm"].to_numpy()
    same = np.r_[False, hn[1:] == hn[:-1]] if len(r) else np.zeros(0, dtype=bool)
    day = r["day"].to_numpy(np.int64)

    def prev(col):
        return r[col].shift(1).where(same).to_numpy()

    pday = np.where(same, pd.Series(day).shift(1).to_numpy(), np.nan)
    gap = np.where(same, day - pday, np.nan)
    cov = cover(usdata, day)
    pgap = np.where(same, pd.Series(gap).shift(1).to_numpy(), np.nan)
    pcov = same & pd.Series(cov).shift(1, fill_value=False).to_numpy(bool)
    a = _angles(day, r["trainer"].to_numpy(object), r["surface"].to_numpy(object), r["claim"].to_numpy(float),
                r["purse"].to_numpy(float), same, pday, prev("trainer"), prev("surface"),
                prev("claim").astype(float), prev("purse").astype(float), pgap.astype(float), cov, pcov)
    return pd.DataFrame({**a, "gap": gap, "cov": cov})


# ------------------------------------------------------------------------------------------------------------ build

def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    src = ctx.get("sources", {})
    usdata = src.get("usdata")
    r = runs(ctx.get("history"), src).reset_index(drop=True)
    ha = _history_angles(r, usdata)

    # today's runner against its last run (the latest run STRICTLY before the meeting date)
    s = starters.reset_index(drop=True)
    day = _days(s["meeting_date"])
    q = pd.DataFrame({"_i": np.arange(len(s)), "day": day, "horse_norm": s["horse_norm"].astype(str).to_numpy()})
    hist = pd.DataFrame({"day": r["day"].to_numpy(np.int64), "horse_norm": r["horse_norm"].to_numpy(),
                         "p_trainer": r["trainer"].to_numpy(object), "p_surface": r["surface"].to_numpy(object),
                         "p_claim": r["claim"].to_numpy(float), "p_purse": r["purse"].to_numpy(float),
                         "p_gap": ha["gap"].to_numpy(float), "p_cov": ha["cov"].to_numpy(float),
                         "p_day": r["day"].to_numpy(float)}).sort_values("day", kind="mergesort")
    m = pd.merge_asof(q.sort_values("day", kind="mergesort"), hist, on="day", by="horse_norm",
                      direction="backward", allow_exact_matches=False).set_index("_i").reindex(range(len(s)))
    has_prev = m["p_day"].notna().to_numpy()
    trainer = trainer_key(_col(s, "hrn_trainer")).to_numpy(object)
    surface = surface_class(_col(s, "hrn_surface")).to_numpy(object)
    claim = _num(s, "hrn_claim_price_usd").fillna(_num(s, "drf_claim_max")).to_numpy(float)
    purse = _num(s, "hrn_purse_usd").fillna(_num(s, "drf_purse")).to_numpy(float)
    a = _angles(day, trainer, surface, claim, purse, has_prev, m["p_day"].to_numpy(float),
                m["p_trainer"].to_numpy(object), m["p_surface"].to_numpy(object), m["p_claim"].to_numpy(float),
                m["p_purse"].to_numpy(float), m["p_gap"].to_numpy(float), cover(usdata, day),
                m["p_cov"].fillna(0).to_numpy(float) > 0)

    # each trainer's record with each angle, against the price: earlier days only (asof_decayed_mean)
    tcode_all = _codes(np.r_[r["trainer"].astype(str).to_numpy(), pd.Series(trainer).astype(str).to_numpy()])
    t_hist = np.where(r["trainer"].notna().to_numpy(), tcode_all[:len(r)], -1)
    t_now = np.where(pd.Series(trainer).notna().to_numpy(), tcode_all[len(r):], -1)
    resid = (r["won"] - r["p"]).to_numpy(float)
    ae = np.zeros((len(s), len(ANGLES)))
    act = np.zeros((len(s), len(ANGLES)), dtype=bool)
    for j, ang in enumerate(ANGLES):
        hflag = np.nan_to_num(ha[ang].to_numpy(float)) > 0
        mean, n = asof_decayed_mean(np.where(hflag, t_hist, -1), r["day"].to_numpy(), resid,
                                    t_now, day, INTENT_HALFLIFE_DAYS)
        flag = np.nan_to_num(a[ang]) > 0
        act[:, j] = flag
        ae[:, j] = np.where(flag, shrink(mean, n, 0.0, INTENT_AE_K), 0.0)
    known_t = t_now >= 0
    out = s[KEYS].copy()
    for ang in ANGLES:
        out[f"it_{ang}"] = a[ang].astype(float)
    out["it_ae_sum"] = np.where(known_t, ae.sum(axis=1), np.nan)
    out["it_ae_best"] = np.where(known_t, np.where(act.any(axis=1), np.where(act, ae, -np.inf).max(axis=1), 0.0),
                                 np.nan)
    flags = np.column_stack([a[ang] for ang in ANGLES]).astype(float)
    out["it_n_angles"] = np.where(np.isfinite(flags).any(axis=1), np.nansum(flags, axis=1), np.nan)
    return out[KEYS + COLUMNS].reset_index(drop=True)


def coverage(out: pd.DataFrame, starters: pd.DataFrame) -> dict:
    """Rows by year and the share of them with each column held."""
    yr = starters["meeting_date"].astype(str).str[:4].to_numpy()
    res = {}
    for y in sorted(set(yr)):
        o = out[yr == y]
        res[y] = {"rows": int(len(o)), **{c: round(float(o[c].notna().mean()), 4) for c in COLUMNS}}
    return res
