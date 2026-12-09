"""The HRN + Cramer model: one win chance a US runner from HRN's card and Cramer's Projected Speed Rating, no price.

The owner, 9 Dec 2026: "Lets have a HRN + Cramer Model. Then compare with a 'Tom US Model' using all of our historic
data and our Ashcroft Modelling techniques". This module is the HRN + Cramer side, frozen before the comparison
(ledger us-hrn-cramer-model-1209). No Betfair price enters it: the comparison sets it beside the market on its own.

The form: a within-race conditional logit (Benter's first stage, us/benter.py's softmax by import) in two stages.

    stage 1 (HRN)    z1 = b . [ml_lp, spd_last_z, spd_none, pp_r1, pp_r2, pp_r3, pp_r4, pp_score_z, pp_r1_lead]
    stage 2 (Cramer) z2 = z1 + g . [psr_z, psr_r1, psr_fts]                      z1 held fixed as an offset
    p_hc = softmax of z2 within the race where has_psr, else softmax of z1

Why this form, and not a tree or a larger model: the outcome is one winner a race, so the conditional logit is the
likelihood the data has (race constants cancel, a scratch is a renormalisation and nothing else); it has 9 + 3
parameters for about 1,100 HRN races and about 200 Cramer races, and every coefficient can be read. Cramer is held
for five training days only, so its three terms are fitted on those days alone, on top of the frozen HRN stage, with
a Gaussian prior of standard deviation 0.5 (ridge LAMBDA_PSR = 4 on the summed log likelihood). The HRN stage takes a
weak prior (LAMBDA_HRN = 1, standard deviation 1) that only keeps the rank dummies finite.

The columns, each a number on every runner:

    ml_lp        log of the printed morning line's chance, 1 / decimal (us.hrn_join.line_decimal: the morning page's
                 line, else the evening page's; us.hrn_join.declared). Race constants cancel, so it is not normalised
    spd_last_z   HRN's last speed figure as the race day's MORNING page prints it beside the runner's name (a figure
                 of an earlier run), z within the race over the runners with one, 0 without. Only a morning page
                 fetched before MORNING_BY_UTC on the day is read (morning_figures); the evening page's figure is
                 never read (us/hrn_feed.py stores none: it can be that race's own figure)
    spd_none     1 when the morning page prints no figure (a first-time starter, or none printed)
    pp_r1..r4    HRN Power Picks rank dummies (0 off the four); pp_score_z, the score's z within the four signed so
                 above zero is better; pp_r1_lead, rank 2's score less rank 1's in tens on the rank 1 row
                 (us.panel.hrn_features by import). A race whose picks do not hold ranks 1-4 once each, or whose
                 program number finds another horse, takes 0 on every PP column
    psr_z        Cramer's PSR z within the race over the file's unscratched field (us.panel.psr_features by import),
                 0 for a first-time starter or a runner without a figure; psr_r1 1 for the PSR top rank; psr_fts 1 for
                 a first-time starter

has_psr is 1 when a Cramer file is held for the race and every runner the model prices is found in it (program
number with the name agreeing, else the whole name); otherwise the race takes the HRN-only chance and has_psr is 0.

The rules held by code:

  - the lockbox: fit() cuts every table at us.folds.LOCKBOX_START (2026-12-08) before anything is built and checks
    what is left with us.folds.lockbox_guard. The training cut is TRAIN_CUT, 2026-12-07 inclusive;
  - point in time: every feature for day D is printed before D's first post: the morning page (its line and the
    earlier figure it prints, from a fetch before MORNING_BY_UTC), the day's Power Picks and Cramer files. No result
    enters a feature: results are read by the fit as the label only, and predict_frame reads none;
  - the label is HRN's result (finish 1), read for the fit only; the page's scratch marks and last_speed are never
    features (us.hrn_join.HRN_FORBIDDEN);
  - the frozen file FROZEN (us/hrn_cramer_model_1209.json) is checked against FROZEN_SHA256 before any prediction.

    python -m us.hrn_cramer_model fit --db <feed.sqlite> --pp <power_picks.csv> --cramer <hrn_cramer.csv> [--write]
    python -m us.hrn_cramer_model predict --day 2026-12-09 --db <feed.sqlite> --pp <...> --cramer <...> --out <csv>

The three paths default to the environment variables US_HRN_DB, US_PP_CSV and US_CRAMER_CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from us import folds
from us.hrn_parse import SLUG2CODE

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "hrn_cramer_model_1209.json"
#: sha256 of FROZEN as registered (ledger us-hrn-cramer-model-1209). A change to the file is a new registration
FROZEN_SHA256 = "906d9985aeeff1ea9fac36ef5893ec48ddc1031cc903124db1cab917cd727ae1"
TAG = "us-hrn-cramer-model-1209"
TRAIN_CUT = "2026-12-07"                      # the last day the fit reads, inclusive
SCORE_FROM = "2026-12-09"                     # the registered scoring starts here
LOCKBOX = folds.LOCKBOX_START                 # 2026-12-08: nothing on or after it is read by the fit
HRN_COLUMNS = ("ml_lp", "spd_last_z", "spd_none", "pp_r1", "pp_r2", "pp_r3", "pp_r4", "pp_score_z", "pp_r1_lead")
PSR_COLUMNS = ("psr_z", "psr_r1", "psr_fts")
LAMBDA_HRN = 1.0                              # ridge on the summed log likelihood: a N(0, 1) prior
#: a morning page fetched at or after this time (UTC) on the race day gives no figure. The morning pages held were
#: fetched 16:17-16:25 UTC (11:17-11:25 ET); the earliest first post in the Power Picks files held is 11:40 ET
#: (BEL, 5 Dec 2026), 16:40 UTC
MORNING_BY_UTC = "16:30"
LAMBDA_PSR = 4.0                              # a N(0, 0.5^2) prior: Cramer is held for five training days
#: HRN slugs in scope: us.hrn_parse.SLUG2CODE, plus the one slug the local feed holds that is the Cramer and Power
#: Picks track LRC (71 of its horse names on 4 Dec 2026 are in the Cramer LRC file, 78 in the Power Picks LRC rows;
#: the slug 'los-alamitos' shares 2 and 0 and is left out)
EXTRA_SLUGS = {"los-alamitos-day": "LRC"}
OUT_COLUMNS = ("date", "track", "race", "program", "horse", "p_hc", "has_psr")
KEY = ["slug", "race_date", "race"]
RACE_REASONS = ("slug not in scope", "a starter not on the card", "a starter with no printed morning line",
                "no winner in the result", "dead heat (more than one winner)", "the name twice in the result",
                "fewer than two starters")


def slug_code() -> dict[str, str]:
    return {**SLUG2CODE, **EXTRA_SLUGS}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------- the inputs

def read_feed(db_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(entries, results) of the HRN feed database, opened read-only."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        ent = pd.read_sql_query("select slug, race_date, kind, race, program, pp, horse, sire, trainer, jockey, "
                                "ml_text, scratched, also_eligible, last_speed, fetched_at_utc from entries", con)
        res = pd.read_sql_query("select slug, race_date, race, finish, program, horse, speed from results", con)
    finally:
        con.close()
    return ent, res


def read_inputs(db=None, pp=None, cramer=None) -> dict:
    db = db or os.environ.get("US_HRN_DB")
    pp = pp or os.environ.get("US_PP_CSV")
    cramer = cramer or os.environ.get("US_CRAMER_CSV")
    if not (db and pp and cramer):
        raise SystemExit("give --db, --pp and --cramer (or US_HRN_DB, US_PP_CSV, US_CRAMER_CSV)")
    ent, res = read_feed(db)
    return {"entries": ent, "results": res,
            "pp": pd.read_csv(pp, dtype=str, keep_default_na=False),
            "cramer": pd.read_csv(cramer, dtype=str, keep_default_na=False),
            "files": {"db": {"path_name": Path(db).name, "sha256": sha256(db)},
                      "pp": {"path_name": Path(pp).name, "sha256": sha256(pp)},
                      "cramer": {"path_name": Path(cramer).name, "sha256": sha256(cramer)}}}


def cut(inputs: dict, before: str) -> tuple[dict, dict]:
    """Every table without its rows dated on or after ``before`` (us.folds.cut_lockbox), checked by the guard."""
    out, rep = dict(inputs), {}
    for name, col in (("entries", "race_date"), ("results", "race_date"), ("pp", "date"), ("cramer", "date")):
        t = inputs[name]
        kept, r = folds.cut_lockbox(t, before, col) if len(t) else (t, {"rows_in": 0, "rows_dropped_lockbox": 0})
        out[name] = kept.reset_index(drop=True)
        rep[name] = {"rows_in": r["rows_in"], "rows_dropped_on_or_after": r["rows_dropped_lockbox"]}
    return out, rep


# ------------------------------------------------------------------------------------------------------- the card

def card(entries: pd.DataFrame) -> pd.DataFrame:
    """One row a runner a race (us.hrn_join.declared) with its line, its scratch mark on any page held and its code."""
    from us.hrn_join import declared, line_decimal, norm
    e = entries.copy()
    e["race"] = pd.to_numeric(e["race"], errors="coerce")
    e = e[e["race"].notna() & e["slug"].isin(slug_code())]
    if not len(e):
        return pd.DataFrame(columns=KEY + ["horse_norm", "horse", "program", "ml_text", "also_eligible", "scratched",
                                           "code", "ml_dec", "spd_last"])
    d = declared(e)
    e["horse_norm"] = e["horse"].map(norm)
    scr = e.groupby(KEY + ["horse_norm"])["scratched"].max().rename("scratched").reset_index()
    d = d.merge(scr, on=KEY + ["horse_norm"], how="left")
    d["scratched"] = d["scratched"].fillna(0).astype(int)
    fig = morning_figures(e)
    d = d.merge(fig, on=KEY + ["horse_norm"], how="left")
    d["code"] = d["slug"].map(slug_code())
    d["ml_dec"] = pd.to_numeric(d["ml_text"].map(line_decimal), errors="coerce")
    return d


def morning_figures(e: pd.DataFrame) -> pd.DataFrame:
    """HRN's last speed figure as the MORNING page prints it beside the name (us.hrn_feed keeps last_speed from
    morning pages only), from a morning page fetched before MORNING_BY_UTC on the race day: a figure of an earlier
    run, printed before the day's first post. A later morning fetch, an evening page or a blank gives no figure."""
    m = e[(e["kind"] == "morning")].copy()
    if "fetched_at_utc" not in m or "last_speed" not in m:
        return pd.DataFrame(columns=KEY + ["horse_norm", "spd_last"])
    t = pd.to_datetime(m["fetched_at_utc"].astype(str), format="%Y-%m-%dT%H:%M:%SZ", errors="coerce")
    by = pd.to_datetime(m["race_date"].astype(str) + "T" + MORNING_BY_UTC, format="%Y-%m-%dT%H:%M", errors="coerce")
    m = m[t.notna() & (t < by)]
    m["spd_last"] = pd.to_numeric(m["last_speed"].astype(str).str.strip().replace("", np.nan), errors="coerce")
    m = m.sort_values(KEY + ["horse_norm", "spd_last"], kind="mergesort")
    return m.drop_duplicates(KEY + ["horse_norm"])[KEY + ["horse_norm", "spd_last"]]


def _z(x: pd.Series, g) -> pd.Series:
    m, s = x.groupby(g).transform("mean"), x.groupby(g).transform("std", ddof=0)
    return ((x - m) / s.where(s > 0)).fillna(0.0)


def _match(rows: pd.DataFrame, printed: pd.DataFrame, cut_col: str | None = None) -> tuple[np.ndarray, list[str]]:
    """For each printed runner (program, horse) its row position in ``rows`` (or -1), and how (us.panel._find)."""
    from us import benter
    from us.backtest_picks import cloth_key
    from us.panel import _find, _is_cut
    rr = pd.DataFrame({"cloth_k": rows["program"].map(cloth_key).to_numpy(),
                       "nk": rows["horse"].map(benter.name_key).to_numpy()})
    pos, how = [], []
    for _, p in printed.iterrows():
        i, h = _find(p["program"], p["horse"], rr, _is_cut(p[cut_col]) if cut_col else False)
        pos.append(-1 if i is None else int(i))
        how.append(h)
    return np.array(pos, dtype=int), how


def features(runners: pd.DataFrame, pp: pd.DataFrame, cramer: pd.DataFrame
             ) -> tuple[pd.DataFrame, dict]:
    """``runners``: the runners the model prices, one row each (KEY, code, horse, horse_norm, program, ml_dec), every
    race whole. Returns them with HRN_COLUMNS, PSR_COLUMNS and has_psr, and counts."""
    from us.panel import hrn_features, psr_features
    d = runners.reset_index(drop=True).copy()
    rep = {"pp_races_used": 0, "pp_races_unusable_ranks": 0, "pp_races_name_disagrees": 0, "pp_picks_absent": 0,
           "psr_races_held": 0, "psr_races_used": 0, "psr_races_runner_not_found": 0}
    d["ml_lp"] = np.log(1.0 / d["ml_dec"].astype(float))
    if "spd_last" not in d:
        d["spd_last"] = np.nan
    g = [d[c] for c in KEY]
    d["spd_last_z"] = _z(d["spd_last"].astype(float), g)
    d["spd_none"] = d["spd_last"].isna().astype(float)
    for c in ("pp_r1", "pp_r2", "pp_r3", "pp_r4", "pp_score_z", "pp_r1_lead", *PSR_COLUMNS):
        d[c] = 0.0
    d["has_psr"] = 0
    races = {k: idx.to_numpy() for k, idx in d.groupby(["race_date", "code", "race"]).groups.items()}

    if len(pp):
        p = pp[pp["date"].isin(set(d["race_date"]))].copy()
        if len(p):
            picks, bad = hrn_features(p)
            rep["pp_races_unusable_ranks"] = int(len(bad))
            for (day, code, race), pk in picks.groupby(["date", "track_code", "race"]):
                idx = races.get((day, code, int(race)))
                if idx is None:
                    continue
                pos, how = _match(d.loc[idx], pk, "name_truncated")
                if "disagrees" in how:
                    rep["pp_races_name_disagrees"] += 1
                    continue
                rep["pp_races_used"] += 1
                rep["pp_picks_absent"] += int((pos < 0).sum())
                for (_, row), i in zip(pk.iterrows(), pos):
                    if i < 0:
                        continue
                    j = idx[i]
                    d.at[j, f"pp_r{int(row['pick_rank'])}"] = 1.0
                    d.at[j, "pp_score_z"] = float(row["hrn_score_z"])
                    if int(row["pick_rank"]) == 1 and pd.notna(row["hrn_lead"]):
                        d.at[j, "pp_r1_lead"] = float(row["hrn_lead"]) / 10.0

    if len(cramer):
        c = cramer[cramer["date"].isin(set(d["race_date"]))].copy()
        if len(c):
            c = psr_features(c)
            for (day, code, race), cr in c.groupby(["date", "track", "race"]):
                idx = races.get((day, code, int(race)))
                if idx is None:
                    continue
                rep["psr_races_held"] += 1
                cr = cr.reset_index(drop=True)
                pos, how = _match(cr, d.loc[idx])          # each priced runner found in the Cramer file
                if (pos < 0).any() or "disagrees" in how:
                    rep["psr_races_runner_not_found"] += 1
                    continue
                rep["psr_races_used"] += 1
                for j, i in zip(idx, pos):
                    row = cr.iloc[i]
                    d.at[j, "psr_z"] = float(row["psr_z"])
                    d.at[j, "psr_r1"] = float(row["psr_rank"] == 1 and int(row["cramer_scratched"]) == 0)
                    d.at[j, "psr_fts"] = float(row["psr_fts"])
                    d.at[j, "has_psr"] = 1
    bad = [c for c in (*HRN_COLUMNS, *PSR_COLUMNS) if not np.isfinite(d[c].to_numpy(float)).all()]
    if bad:
        raise AssertionError(f"a model column is not a number on every runner: {bad}")
    return d, rep


# -------------------------------------------------------------------------------------------------------- the logit

def _groups(d: pd.DataFrame) -> tuple[np.ndarray, int]:
    g = pd.factorize(pd.MultiIndex.from_frame(d[KEY].astype(str)))[0]
    return g, int(g.max()) + 1 if len(g) else 0


def clogit(X: np.ndarray, g: np.ndarray, G: int, won: np.ndarray, offset=None, lam: float = 0.0) -> dict:
    """Penalised maximum likelihood of the winner within each race: minimise -sum log p_winner + lam/2 |coef|^2, by
    Newton's method from zero (the problem is convex). Standard errors from the penalised information matrix."""
    from us.benter import _log_p
    off = np.zeros(len(X)) if offset is None else np.asarray(offset, float)
    xw = X[won].sum(0)
    k = X.shape[1]
    th = np.zeros(k)

    def parts(th):
        lp = _log_p(off + X @ th, g, G)
        p = np.exp(lp)
        mean = np.stack([np.bincount(g, p * X[:, j], G) for j in range(k)], 1)[g]
        D = X - mean
        info = (D * p[:, None]).T @ D + lam * np.eye(k)
        grad = -(xw - (p[:, None] * X).sum(0)) + lam * th
        return -lp[won].sum() + lam / 2 * th @ th, grad, info

    f, grad, info = parts(th)
    steps = 0
    for steps in range(1, 101):
        step = np.linalg.solve(info, grad)
        t = 1.0
        while True:                                    # backtracking: never accept a worse objective
            f_new, g_new, i_new = parts(th - t * step)
            if f_new <= f + 1e-12 or t < 1e-8:
                break
            t /= 2
        th, f, grad, info = th - t * step, f_new, g_new, i_new
        if np.abs(grad).max() < 1e-9:
            break
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    return {"coef": [float(v) for v in th], "se": [float(v) for v in se],
            "converged": bool(np.abs(grad).max() < 1e-6), "newton_steps": steps, "penalised_nll": float(f)}


def scores(d: pd.DataFrame, coef: dict) -> tuple[np.ndarray, np.ndarray]:
    """(z1, z2) for every row: the HRN stage, and the HRN stage plus Cramer's terms (where has_psr; else z1)."""
    z1 = d[list(HRN_COLUMNS)].to_numpy(float) @ np.array([coef["hrn"][c] for c in HRN_COLUMNS])
    z2 = z1 + d[list(PSR_COLUMNS)].to_numpy(float) @ np.array([coef["psr"][c] for c in PSR_COLUMNS])
    return z1, np.where(d["has_psr"].to_numpy() == 1, z2, z1)


def probabilities(d: pd.DataFrame, coef: dict) -> np.ndarray:
    from us.benter import _log_p
    g, G = _groups(d)
    _, z = scores(d, coef)
    return np.exp(_log_p(z, g, G))


# ---------------------------------------------------------------------------------------------------------- the fit

def fit_sample(inputs: dict) -> tuple[pd.DataFrame, dict]:
    """The training runners: every HRN race dated up to TRAIN_CUT whose starters (the result's rows) are all on the
    card with a printed line and which has exactly one winner. Every table is cut at the lockbox first."""
    from us.hrn_join import norm
    data, cut_rep = cut(inputs, LOCKBOX)
    for name in ("entries", "results", "pp", "cramer"):
        col = "race_date" if name in ("entries", "results") else "date"
        if len(data[name]):
            folds.lockbox_guard(data[name], LOCKBOX, col)
            if str(data[name][col].max()) > TRAIN_CUT:
                raise AssertionError(f"{name} holds a row after the training cut {TRAIN_CUT}")
    rep: dict = {"cut_at_lockbox": cut_rep}
    res = data["results"].copy()
    res["race"] = pd.to_numeric(res["race"], errors="coerce")
    res["horse_norm"] = res["horse"].map(norm)
    res = res[res["race"].notna() & (res["horse_norm"] != "")]
    res["won"] = (res["finish"].astype(str).str.strip() == "1").astype(int)
    rep["result_rows_in"] = int(len(data["results"]))
    rep["result_rows_without_race_or_name"] = int(len(data["results"]) - len(res))
    c = card(data["entries"])
    c["race"] = c["race"].astype(int)
    res["race"] = res["race"].astype(int)
    m = res.merge(c[KEY + ["horse_norm", "horse", "program", "code", "ml_dec"]].rename(
        columns={"horse": "card_horse", "program": "card_program"}), on=KEY + ["horse_norm"], how="left")
    assert len(m) == len(res), "the card join changed the row count"
    gr = m.groupby(KEY)
    why = pd.Series("", index=pd.MultiIndex.from_frame(m[KEY].drop_duplicates()))
    races = gr.agg(n=("horse_norm", "size"), uniq=("horse_norm", "nunique"), wins=("won", "sum"),
                   oncard=("code", lambda s: int(s.notna().sum())), lines=("ml_dec", lambda s: int((s > 1).sum())))
    in_scope = races.index.get_level_values("slug").isin(list(slug_code()))
    reasons = np.select([~in_scope, races["oncard"] < races["n"], races["lines"] < races["n"], races["wins"] == 0,
                         races["wins"] > 1, races["uniq"] < races["n"], races["n"] < 2],
                        list(RACE_REASONS), default="")
    races["why"] = reasons
    rep["races_in"] = int(len(races))
    rep["races_dropped"] = {r: int((races["why"] == r).sum()) for r in RACE_REASONS}
    keep = races.index[races["why"] == ""]
    m = m.set_index(KEY).loc[keep].reset_index()
    m["horse"], m["program"] = m["card_horse"], m["card_program"]
    c_fig = c[KEY + ["horse_norm", "spd_last"]]
    m = m.merge(c_fig, on=KEY + ["horse_norm"], how="left")
    d, frep = features(m, data["pp"], data["cramer"])
    rep["features"] = frep
    rep["races_out"] = int(d.drop_duplicates(KEY).shape[0])
    rep["runners_out"] = int(len(d))
    rep["races_in_minus_out_equals_dropped"] = rep["races_in"] - rep["races_out"] == sum(rep["races_dropped"].values())
    rep["dates"] = [str(d["race_date"].min()), str(d["race_date"].max())] if len(d) else None
    return d, rep


def by_date(d: pd.DataFrame) -> list[dict]:
    out = []
    for day, x in d.groupby("race_date", sort=True):
        pp = x[["pp_r1", "pp_r2", "pp_r3", "pp_r4"]].sum(1) > 0
        out.append({"date": str(day), "races": int(x.drop_duplicates(KEY).shape[0]), "runners": int(len(x)),
                    "pp_races": int(x[pp].drop_duplicates(KEY).shape[0]),
                    "psr_races": int(x[x["has_psr"] == 1].drop_duplicates(KEY).shape[0]),
                    "runners_with_a_figure": int((x["spd_none"] == 0).sum())})
    return out


def fit(inputs: dict) -> tuple[dict, pd.DataFrame, dict]:
    """The frozen model: (coefficients and their record, the training runners, the sample's report). Deterministic:
    the same inputs give the same numbers (BFGS from zero, no random draw)."""
    d, rep = fit_sample(inputs)
    g, G = _groups(d)
    won = d["won"].to_numpy() == 1
    X1 = d[list(HRN_COLUMNS)].to_numpy(float)
    s1 = clogit(X1, g, G, won, lam=LAMBDA_HRN)
    coef = {"hrn": dict(zip(HRN_COLUMNS, s1["coef"])), "psr": dict.fromkeys(PSR_COLUMNS, 0.0)}
    z1, _ = scores(d, coef)
    ps = d["has_psr"].to_numpy() == 1
    dp = d[ps].reset_index(drop=True)
    gp, Gp = _groups(dp)
    s2 = clogit(dp[list(PSR_COLUMNS)].to_numpy(float), gp, Gp, dp["won"].to_numpy() == 1, offset=z1[ps],
                lam=LAMBDA_PSR)
    coef["psr"] = dict(zip(PSR_COLUMNS, s2["coef"]))
    model = {"tag": TAG, "form": "two-stage within-race conditional logit", "train_cut": TRAIN_CUT,
             "lockbox_start": LOCKBOX, "score_from": SCORE_FROM,
             "hrn_columns": list(HRN_COLUMNS), "psr_columns": list(PSR_COLUMNS),
             "lambda_hrn": LAMBDA_HRN, "lambda_psr": LAMBDA_PSR, "morning_by_utc": MORNING_BY_UTC,
             "extra_slugs": EXTRA_SLUGS,
             "coef": {"hrn": {k: round(v, 8) for k, v in coef["hrn"].items()},
                      "psr": {k: round(v, 8) for k, v in coef["psr"].items()}},
             "se": {"hrn": {k: round(v, 8) for k, v in zip(HRN_COLUMNS, s1["se"])},
                    "psr": {k: round(v, 8) for k, v in zip(PSR_COLUMNS, s2["se"])}},
             "converged": {"hrn": s1["converged"], "psr": s2["converged"]},
             "sample": {"hrn_races": G, "hrn_runners": int(len(d)), "psr_races": Gp, "psr_runners": int(len(dp)),
                        "dates": rep["dates"]},
             "inputs": inputs.get("files", {})}
    return model, d, rep


def in_sample(d: pd.DataFrame, model: dict) -> dict:
    """In-sample log loss of the winner per race (NOT evidence: every race here was in the fit)."""
    from us.benter import _log_p
    coef = model["coef"]
    g, G = _groups(d)
    won = d["won"].to_numpy() == 1
    z1, z2 = scores(d, coef)
    ml = d["ml_lp"].to_numpy(float)
    out = {"label": "in-sample, not evidence"}
    ll = lambda z, gg, GG, w: float(-_log_p(z, gg, GG)[w].sum() / GG)            # noqa: E731
    out["all_races"] = {"races": G, "uniform": float(np.log(np.bincount(g)).mean()),
                        "morning_line_alone": ll(ml, g, G, won), "hrn_stage": ll(z1, g, G, won)}
    ps = d["has_psr"].to_numpy() == 1
    gp, Gp = _groups(d[ps])
    wp = won[ps]
    out["psr_races"] = {"races": Gp, "morning_line_alone": ll(ml[ps], gp, Gp, wp), "hrn_stage": ll(z1[ps], gp, Gp, wp),
                        "hrn_plus_cramer": ll(z2[ps], gp, Gp, wp)}
    p = np.exp(_log_p(z2, g, G))
    top = pd.Series(p).groupby(g).transform("max").to_numpy() == p
    out["top_choice_won_share"] = round(float(won[top].sum() / G), 4)
    return out


def write_frozen(model: dict, path=FROZEN) -> str:
    Path(path).write_text(json.dumps(model, indent=1, sort_keys=True) + "\n")
    return sha256(path)


def load_frozen(path=FROZEN, expect: str | None = None) -> dict:
    expect = FROZEN_SHA256 if expect is None else expect
    got = sha256(path)
    if expect and got != expect:
        raise ValueError(f"{path}: sha256 {got} is not the registered {expect}")
    model = json.loads(Path(path).read_text())
    held = (model["hrn_columns"], model["psr_columns"], model["morning_by_utc"], model["extra_slugs"])
    if held != (list(HRN_COLUMNS), list(PSR_COLUMNS), MORNING_BY_UTC, EXTRA_SLUGS):
        raise ValueError(f"{path}: its columns, morning cut or slugs are not this module's")
    return model


# ------------------------------------------------------------------------------------------------------- predicting

def predict_frame(day: str, inputs: dict, model: dict) -> tuple[pd.DataFrame, dict]:
    """One row a runner of day ``day``'s card (runners not marked scratched on any page held), OUT_COLUMNS. No result
    is read: the model's inputs are the day's card, Power Picks and Cramer rows only."""
    ent = inputs["entries"]
    c = card(ent[ent["race_date"].astype(str) == day])
    c = c[c["scratched"] == 0].copy()
    rep = {"day": day, "card_runners_unscratched": int(len(c)), "card_races": int(c.drop_duplicates(KEY).shape[0])}
    no_line = c.groupby(KEY)["ml_dec"].transform(lambda s: bool((s > 1).all()))
    rep["races_dropped_a_runner_with_no_printed_line"] = int(c.loc[~no_line].drop_duplicates(KEY).shape[0])
    c = c[no_line].copy()
    small = c.groupby(KEY)["horse_norm"].transform("size") < 2
    rep["races_dropped_fewer_than_two_runners"] = int(c.loc[small].drop_duplicates(KEY).shape[0])
    c = c[~small].reset_index(drop=True)
    c["race"] = c["race"].astype(int)
    pp, cr = inputs["pp"], inputs["cramer"]
    d, frep = features(c, pp[pp["date"] == day], cr[cr["date"] == day])
    rep["features"] = frep
    d["p_hc"] = probabilities(d, model["coef"]) if len(d) else np.array([])
    out = pd.DataFrame({"date": d["race_date"], "track": d["code"], "race": d["race"], "program": d["program"],
                        "horse": d["horse"], "p_hc": d["p_hc"], "has_psr": d["has_psr"].astype(int)})
    rep["rows_out"] = int(len(out))
    rep["races_out"] = int(out.drop_duplicates(["date", "track", "race"]).shape[0])
    rep["races_with_psr"] = int(out[out["has_psr"] == 1].drop_duplicates(["date", "track", "race"]).shape[0])
    return out[list(OUT_COLUMNS)], rep


def predict(day: str, db=None, pp=None, cramer=None, out=None, model_path=FROZEN) -> tuple[pd.DataFrame, dict]:
    model = load_frozen(model_path)
    frame, rep = predict_frame(day, read_inputs(db, pp, cramer), model)
    if out:
        frame.to_csv(out, index=False)
    return frame, rep


# --------------------------------------------------------------------------------------------------------- the CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "predict"):
        s = sub.add_parser(name)
        s.add_argument("--db")
        s.add_argument("--pp")
        s.add_argument("--cramer")
    sub.choices["fit"].add_argument("--write", action="store_true", help="write the frozen file (a new registration)")
    sub.choices["fit"].add_argument("--report", help="write the fit's report as JSON here")
    sub.choices["predict"].add_argument("--day", required=True)
    sub.choices["predict"].add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        model, d, rep = fit(read_inputs(a.db, a.pp, a.cramer))
        rep = {"model": model, "sample": rep, "by_date": by_date(d), "in_sample": in_sample(d, model)}
        if a.write:
            rep["frozen_sha256"] = write_frozen(model)
        if a.report:
            Path(a.report).write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 0
    frame, rep = predict(a.day, a.db, a.pp, a.cramer, a.out)
    print(json.dumps(rep, indent=1, default=str))
    if not a.out:
        frame.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
