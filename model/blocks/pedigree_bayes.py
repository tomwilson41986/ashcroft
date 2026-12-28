"""Pedigree as a hierarchy of priors: sire of sire, sire, dam sire, dam, the cross, each with its uncertainty.

The pedigree blocks so far read the sire's and the dam's levels and aptitudes one at a time, with shrinkage
constants typed in, on results or on the raw market level (sire_apt, dam_line, pedigree_market, sire_windows: each
worth 0.0006 or less). The owner's ask of 12 Nov 2026: "a strong set of Bayesian statistics and priors ... how to
handle different and small sample sizes in pedigrees". Here every estimate is a posterior mean: the entity's own
record (decayed, half-life HALF days) pulled toward the level above it by a prior strength K fitted from the data
before FIT_UNTIL (the variance within entities over the variance between them, by moments), with its posterior
standard deviation beside it:

    sire of sire  ->  sire  ->  the cross (sire x dam sire), whose prior is the sire's plus the dam sire's
    dam sire      ->  dam (her other foals only: the horse's own runs are taken out)

on two residuals of each relation's run, neither of which leans with the price:

    m   the run's price against the price its field's market ratings implied (model/blocks/market_rating.py):
        how the market rates the stock beyond what their own price history says - what prices an unraced horse
    s   the run's finishing position against earlier runners at its price (model/blocks/_resid.py)

    pb_sire_<r>  pb_sire_<r>_sd      the sire: posterior mean and standard deviation
    pb_ss_<r>  pb_ds_<r>             the sire of the sire (where the sire himself raced in this data), the dam sire
    pb_dam_<r>  pb_dam_<r>_sd        the dam, from her other foals
    pb_cross_<r>                     the cross
    pb_ped_<r>                       the horse's pedigree prior: half the sire's plus half the dam's, plus what the
                                     cross adds beyond its two parents
    pb_ped_unexp_m                   pb_ped_m divided by (1 + the horse's own runs): the prior fading with exposure
    pb_sire_debut_m  pb_dam_debut_m  the same m record on first runs only, each shrunk to its all-runs posterior
    pb_sire_trip_s  pb_sire_going_s  pb_ds_trip_s  pb_ds_going_s
                                     the sire's (dam sire's) stock at today's trip band and going group, against
                                     their own level: the cell's record shrunk to zero
    pb_sire_trip_m                   the market's view of the sire's stock at this trip band, against its level
    pb_sire_impr  pb_dam_impr        improvement with experience: the time figure of the sire's stock (the dam's
                                     other foals) less each runner's own earlier level, at this many runs
    pb_sire_ss  pb_dam_ss            the spread of the stock's s (root mean square): a sire or a dam whose stock
                                     is all much of a muchness, or all over the place
    pb_sire_n  pb_dam_n              the decayed number of runs behind the sire's and the dam's estimates

Earlier days only for every record. Who a horse's sire and dam are is on the card.

Under ASHCROFT_FEATURE_FIXES=1224 (D9, the feature review of 24 Dec 2026):
    - m is centred on the mean of earlier runs at the same career-run count and code, so that the priors of 0 are the
      average and a record does not count runs (the improvement gain likewise, by run count, age and code);
    - the horse's own runs are out of every relation, not the dam's only;
    - the runs of one foal are not independent: the prior strength is K + K_foal x the average foal's runs, both from
      a two-level ANOVA (runs in foals in relations) before FIT_UNTIL; a trip or going cell's strength is fitted too;
    - a debut is career_runs 0, not the first run held; a dam is her name and her sire;
    - pb_ped_unexp_m fades by a fitted strength; the spreads (_ss) are shrunk, the sire's to his code, the dam's to his.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model import feature_fixes
from model.blocks import _resid
from model.blocks import time_figure as _tf
from model.blocks.cond_form import GOING, classify_going
from model.freshness_features import _Days, _col
from model.race_shape import DIST_BANDS, asof_decayed_mean, bands, day_index, race_key

R = ("m", "s")
FEATURES = ([f"pb_{e}_{r}" for r in R for e in ("sire", "ss", "ds", "dam", "cross", "ped")]
            + [f"pb_{e}_{r}_sd" for r in R for e in ("sire", "dam")]
            + ["pb_ped_unexp_m", "pb_sire_debut_m", "pb_dam_debut_m", "pb_sire_trip_s", "pb_sire_going_s", "pb_ds_trip_s",
               "pb_ds_going_s", "pb_sire_trip_m", "pb_sire_impr", "pb_dam_impr", "pb_sire_ss", "pb_dam_ss", "pb_sire_n",
               "pb_dam_n"])
POST_RACE: set[str] = set()
READS = sorted(set(_tf.READS) | {"stallion", "dam", "dam_stallion", "number_of_runners", "bfsp", "mr_lshare", "career_runs", "horse_age"})
AFTER = ("market_rating",)
FIT_UNTIL = "2021-01-01"
HALF = 4 * 365.0
K_DEFAULT = {"sire": 30.0, "ss": 60.0, "ds": 40.0, "dam": 8.0, "cross": 15.0, "cell": 30.0, "debut": 10.0}
K_BOUNDS = (3.0, 300.0)
MIN_FIT = 3000


def _norm(s: pd.Series) -> pd.Series:
    t = s.fillna("").astype(str).str.lower().str.strip()
    t = t.str.replace(r"\s*\([a-z]{2,3}\)\s*$", "", regex=True).str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
    return t.where(~t.isin(["", "nan", "none"]), "")


def _codes(t: pd.Series) -> np.ndarray:
    return np.where((t == "").to_numpy(), -1, pd.factorize(t, sort=True)[0]).astype(np.int64)


def _key(*parts) -> np.ndarray:
    bad = np.zeros(len(parts[0]), dtype=bool)
    out = np.zeros(len(parts[0]), dtype=np.int64)
    for p in parts:
        p = np.asarray(p, dtype=np.int64)
        bad |= p < 0
        out = out * (int(p.max()) + 2) + np.where(p < 0, 0, p)
    return np.where(bad, -1, pd.factorize(out, sort=True)[0]).astype(np.int64)


def _fit_k(key, value, fit, default):
    """Prior strength in runs: the variance within entities over the variance between them, on the fit rows."""
    ok = fit & (key >= 0) & np.isfinite(value)
    if ok.sum() < MIN_FIT:
        return default, float(np.nanstd(value[ok])) if ok.sum() > 10 else 1.0
    g = pd.Series(value[ok]).groupby(key[ok])
    n, mean, var = g.size(), g.mean(), g.var()
    big = n >= 2
    within = float((var[big] * (n[big] - 1)).sum() / max((n[big] - 1).sum(), 1))
    if feature_fixes.active():
        # PED-1 (audit 24 Nov): the one-way ANOVA moment estimator. The line below takes an n-weighted spread of the
        # means about their unweighted mean and subtracts within x mean(1/n), whose right term is within x G/N; with
        # a few sires of thousands of runs and many of a handful that drives `between` to zero and K to its bound.
        nb, mb = n[big].to_numpy(float), mean[big].to_numpy(float)
        big_n, groups = float(nb.sum()), len(nb)
        grand = float((nb * mb).sum() / big_n) if big_n > 0 else 0.0
        ssb = float((nb * (mb - grand) ** 2).sum())
        denom = big_n - float((nb ** 2).sum()) / big_n if big_n > 0 else 0.0
        between = (ssb - (groups - 1) * within) / denom if denom > 0 else 0.0
        k = within / between if between > 1e-9 else K_BOUNDS[1]
        return float(np.clip(k, *K_BOUNDS)), float(np.sqrt(max(within, 1e-12)))
    between = float(np.average((mean[big] - mean[big].mean()) ** 2, weights=n[big])) - within * float((1.0 / n[big]).mean())
    k = within / between if between > 1e-9 else K_BOUNDS[1]
    return float(np.clip(k, *K_BOUNDS)), float(np.sqrt(max(within, 1e-12)))


def _fit_nested(key, foal, value, fit, default):
    """D9: prior strengths when a relation's runs come in foals, by the two-level ANOVA (Henderson's method 1) on the fit
    rows: (K a run, K a foal's repeated runs, K of a foal's own runs against its relation, the sd of a run)."""
    ok = fit & (key >= 0) & (foal >= 0) & np.isfinite(value)
    if ok.sum() < MIN_FIT:
        return default, 0.0, 1.0, float(np.nanstd(value[ok])) if ok.sum() > 10 else 1.0
    v, e = value[ok], np.unique(key[ok], return_inverse=True)[1]
    _, first, f = np.unique(foal[ok], return_index=True, return_inverse=True)
    of = e[first]                                                       # each foal's relation
    N, nf, ne = float(len(v)), np.bincount(f).astype(float), np.bincount(e).astype(float)
    mf, me, grand = np.bincount(f, weights=v) / nf, np.bincount(e, weights=v) / ne, float(v.mean())
    within = float(((v - mf[f]) ** 2).sum()) / max(N - len(nf), 1.0)
    a, b, c = float((nf ** 2 / ne[of]).sum()), float((nf ** 2).sum()) / N, float((ne ** 2).sum()) / N
    foals = (float((nf * (mf - me[of]) ** 2).sum()) - (len(nf) - len(ne)) * within) / max(N - a, 1.0)
    foals = max(foals, 0.0)
    between = (float((ne * (me - grand) ** 2).sum()) - (len(ne) - 1) * within - (a - b) * foals) / max(N - c, 1.0)
    k = float(np.clip(within / between, *K_BOUNDS)) if between > 1e-9 else K_BOUNDS[1]
    own = float(np.clip(within / foals, *K_BOUNDS)) if foals > 1e-9 else K_BOUNDS[1]
    return k, k * foals / max(within, 1e-12), own, float(np.sqrt(max(within, 1e-12)))


def build(df: pd.DataFrame) -> pd.DataFrame:
    fix = feature_fixes.review()
    day = day_index(df)
    fit = day < int(np.datetime64(FIT_UNTIL, "D").astype(np.int64))
    race = pd.Series(pd.factorize(race_key(df), sort=True)[0], index=df.index)
    hname, sname = _norm(df["horse_name"]), _norm(_col(df, "stallion"))
    horse, sire, dam, ds = _codes(hname), _codes(sname), _codes(_norm(_col(df, "dam"))), _codes(_norm(_col(df, "dam_stallion")))
    own_sire = pd.Series(sname.to_numpy(), index=hname.to_numpy())
    own_sire = own_sire[(own_sire.index != "") & (own_sire != "")]
    own_sire = own_sire[~own_sire.index.duplicated()]
    ss = _codes(sname.map(own_sire).fillna(""))                    # the sire's own sire, where the sire raced here
    cross = _key(sire, ds)
    if fix:                                                        # D9: two mares of one name are two dams
        dam = _key(dam, ds + 1)
        foal = _key(_key(horse, sire + 1), dam + 1, ds + 1)

    s, _ = _resid.price_residual(df, day, race)
    bsp = pd.to_numeric(_col(df, "bfsp"), errors="coerce").to_numpy(float)
    priced = np.isfinite(bsp) & (bsp > 1.0)
    inv = pd.Series(np.where(priced, 1.0 / np.where(priced, bsp, 1.0), 0.0), index=df.index)
    tot = inv.groupby(race).transform("sum").to_numpy()
    rows = pd.Series(1.0, index=df.index).groupby(race).transform("sum").to_numpy()
    npr = pd.Series(priced.astype(float), index=df.index).groupby(race).transform("sum").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(priced & (tot > 0) & (npr >= 0.9 * rows), np.log(rows * inv.to_numpy() / np.where(tot > 0, tot, 1.0)), np.nan)
    m = np.clip(x - pd.to_numeric(_col(df, "mr_lshare"), errors="coerce").to_numpy(float), -3.0, 3.0)
    val = {"m": m, "s": s}
    H = _Days(horse, day)
    runs = H.to_rows(H.pos.astype(float))

    ran = runs
    if fix:
        code = _resid.code_id(df)
        ran = pd.to_numeric(_col(df, "career_runs"), errors="coerce").to_numpy(float)
        ran = np.where(np.isfinite(ran), ran, runs)
        m = val["m"] = _resid.centred(m, day, np.searchsorted([1, 2, 3, 5, 10], ran, side="right") * 8 + code, HALF)

    def rec(key, v, half=HALF):
        mean, n = asof_decayed_mean(key, day, v, key, day, halflife_days=half)
        return np.nan_to_num(mean), np.nan_to_num(n)

    def others(key, v, own, by_foal=True):
        """D9: a relation's record without the horse's own (its mean and runs there): the mean, the runs, and the average
        foal's runs, a run counted each (the sum over foals of runs squared, which decays at half the half-life, over n).
        That sum: a foal's run takes its runs r to r + 1, and r squared up by 2r + 1."""
        mean, n = rec(key, v)
        hm, hn = own
        left = np.maximum(n - hn, 0.0)
        some = left > 1e-9
        by = np.where(some, left, 1.0)
        sm, sn = rec(key, np.where(np.isfinite(v), 2.0 * hn + 1.0, np.nan), HALF / 2) if by_foal else (0.0, 0.0)
        return (np.where(some, (mean * n - hm * hn) / by, 0.0), np.where(some, left, 0.0),
                np.where(some, np.maximum(sm * sn - hn ** 2, 0.0) / by, 0.0))

    def post(mean, n, prior, k):
        return (n * mean + k * prior) / (n + k)

    cols: dict[str, np.ndarray] = {}
    theta = {}
    for r in R:
        v = val[r]
        hm, hn = rec(foal if fix else horse, v)
        got, k, sd = {}, {}, {}
        for e, key in (("sire", sire), ("ss", ss), ("ds", ds), ("dam", dam), ("cross", cross)):
            if fix:
                k0, k_foal, k_own, sig = _fit_nested(key, foal, v, fit, K_DEFAULT[e])
                mean, n, per = others(key, v, (hm, hn))
                k[e] = k0 + k_foal * per
                sd[e] = sig * np.sqrt(k[e] / (k0 * (n + k[e])))
            else:
                k[e], sig = _fit_k(key, v, fit, K_DEFAULT[e])
                mean, n = rec(key, v)
                if e == "dam":                                      # her other foals
                    on = np.maximum(n - hn, 0.0)
                    mean, n = np.where(on > 1e-9, (mean * n - hm * hn) / np.where(on > 1e-9, on, 1.0), 0.0), on
                sd[e] = sig / np.sqrt(n + k[e])
            got[e] = (mean, n)
            if e == "dam" and r == "m":
                fade = k_own if fix else 1.0                        # what the horse's own runs weigh against its pedigree
        t_ss = np.where(ss >= 0, post(*got["ss"], 0.0, k["ss"]), 0.0)
        t_s = post(*got["sire"], t_ss, k["sire"])
        t_ds = post(*got["ds"], 0.0, k["ds"])
        t_d = post(*got["dam"], np.where(ds >= 0, t_ds, 0.0), k["dam"])
        t_x = post(*got["cross"], np.where(sire >= 0, t_s, 0.0) + np.where(ds >= 0, t_ds, 0.0), k["cross"])
        cols[f"pb_sire_{r}"] = np.where(sire >= 0, t_s, np.nan)
        cols[f"pb_sire_{r}_sd"] = np.where(sire >= 0, sd["sire"], np.nan)
        cols[f"pb_ss_{r}"] = np.where(sire >= 0, t_ss, np.nan)             # 0, the prior, where the sire's sire is not held
        cols[f"pb_ds_{r}"] = np.where(ds >= 0, t_ds, np.nan)
        cols[f"pb_dam_{r}"] = np.where(dam >= 0, t_d, np.nan)
        cols[f"pb_dam_{r}_sd"] = np.where(dam >= 0, sd["dam"], np.nan)
        cols[f"pb_cross_{r}"] = np.where(cross >= 0, t_x, np.nan)
        extra = np.where(cross >= 0, t_x - np.where(sire >= 0, t_s, 0.0) - np.where(ds >= 0, t_ds, 0.0), 0.0)
        ped = 0.5 * np.where(sire >= 0, t_s, 0.0) + 0.5 * np.where(dam >= 0, t_d, 0.0) + extra
        cols[f"pb_ped_{r}"] = np.where((sire >= 0) | (dam >= 0), ped, np.nan)
        theta[r] = (t_s, t_ds, t_d, got)
    cols["pb_ped_unexp_m"] = cols["pb_ped_m"] / (1.0 + np.nan_to_num(ran) / fade)
    cols["pb_sire_n"] = np.where(sire >= 0, theta["s"][3]["sire"][1], np.nan)
    cols["pb_dam_n"] = np.where(dam >= 0, theta["s"][3]["dam"][1], np.nan)

    fm = np.where(ran == 0, m, np.nan)                               # a debut: the first run held, or (D9) the career's
    own1 = rec(foal, fm) if fix else None
    for e, key, prior in (("sire", sire, theta["m"][0]), ("dam", dam, theta["m"][2])):
        a, n1 = others(key, fm, own1, by_foal=False)[:2] if fix else rec(key, fm)
        kd = _fit_k(key, fm - prior, fit, K_DEFAULT["debut"])[0] if fix else K_DEFAULT["debut"]
        cols[f"pb_{e}_debut_m"] = np.where(key >= 0, post(a, n1, prior, kd), np.nan)

    dist = pd.to_numeric(_col(df, "dist_furlongs"), errors="coerce").to_numpy(float)
    tb = pd.Series(bands(dist, DIST_BANDS)).fillna(-1).to_numpy().astype(np.int64)
    gg = pd.to_numeric(_col(df, "going_description").map(classify_going).map(GOING), errors="coerce").fillna(-1) \
        .to_numpy().astype(np.int64)
    kc = K_DEFAULT["cell"]
    held: dict = {}
    for name, e, key, cell, r in (("pb_sire_trip_s", "sire", sire, tb, "s"), ("pb_sire_going_s", "sire", sire, gg, "s"),
                                  ("pb_ds_trip_s", "ds", ds, tb, "s"), ("pb_ds_going_s", "ds", ds, gg, "s"),
                                  ("pb_sire_trip_m", "sire", sire, tb, "m")):
        v, at, k = val[r], _key(key, cell), kc
        if fix:                                                      # D9: fitted, by foal, without the horse's own runs
            here = _key(foal, cell)
            k0, k_foal, _, _ = _fit_nested(at, here, v - theta[r][0 if e == "sire" else 1], fit, kc)
            cm, cn, per = others(at, v, rec(here, v))
            raw, k = theta[r][3][e][0], k0 + k_foal * per
        else:
            cm, cn = rec(at, v)
            raw = held[e, r] = held[e, r] if (e, r) in held else rec(key, v)[0]
        cols[name] = np.where((key >= 0) & (cell >= 0), cn * (cm - raw) / (cn + k), np.nan)

    fig = np.asarray(_tf.figures(df)["fig"], dtype=float)
    own_fig, _ = asof_decayed_mean(horse, day, fig, horse, day, halflife_days=365.0)
    gain = fig - own_fig
    exp_b = np.where(np.isfinite(ran), np.minimum(ran, 7), -1).astype(np.int64)
    exp_b = np.where(exp_b >= 4, np.where(exp_b >= 7, 5, 4), exp_b)   # 0, 1, 2, 3, 4-6, 7+
    s2 = s ** 2
    if fix:                                                          # D9: less the gain any horse makes at that stage
        age = np.clip(pd.to_numeric(_col(df, "horse_age"), errors="coerce").fillna(4), 2, 4).to_numpy(np.int64) - 2
        gain = _resid.centred(gain, day, np.where(exp_b >= 0, (exp_b * 3 + age) * 8 + code, -1), HALF)
        own_gain, own_s2 = rec(_key(foal, exp_b), gain), rec(foal, s2)
        spread, cnt = rec(code, s2)                                  # what a spread is shrunk to: the code's, then the sire's
        spread = np.where(cnt > 0, spread, np.nan)
    for e, key in (("sire", sire), ("dam", dam)):
        at = _key(key, exp_b)
        cm, cn = others(at, gain, own_gain, by_foal=False)[:2] if fix else rec(at, gain)
        cols[f"pb_{e}_impr"] = np.where((key >= 0) & (exp_b >= 0), cn * cm / (cn + kc), np.nan)
        if fix:
            k0, k_foal, _, _ = _fit_nested(key, foal, s2, fit, K_DEFAULT[e])
            sq, sqn, per = others(key, s2, own_s2)
            spread = np.where(key >= 0, np.maximum(post(sq, sqn, spread, k0 + k_foal * per), 0.0), spread)
            cols[f"pb_{e}_ss"] = np.where(key >= 0, np.sqrt(spread), np.nan)
        else:
            sq, sqn = rec(key, s2)
            cols[f"pb_{e}_ss"] = np.where((key >= 0) & (sqn > 0), np.sqrt(sq), np.nan)

    new = pd.DataFrame(cols, index=df.index)[FEATURES]
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)
