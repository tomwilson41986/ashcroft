"""p_tom_plus: the Tom US Model's forecast with HRN's morning card beside it. A forecast test, no bet.

US review of 17 Dec 2026 (action 9, section 4 "New features", section 5 test 2; the owner, 17 Dec 2026: "work all
improvements"). Registered as us-tom-plus-1217 in reports/research_ledger.jsonl before any fit.

WHAT IT IS NOT. At best this is a better forecast of the BSP than p_tom_blind. The review puts it about 0.3 nats
from the BSP's own winners' log loss, so there is nothing here to bet at the BSP, and no rule, stake or order route
is in this module. A pass says "use p_tom_plus where p_tom_blind is used as a forecast"; any betting rule built on
it is a new registration through us/gate.py.

THE FORM. One within-race conditional logit (us.benter._log_p, the softmax, and us.hrn_cramer_model.clogit, the
penalised Newton fit, both by import) on COLUMNS, 7 parameters, ridge LAMBDA on the summed log likelihood:

    ln_tom       log p_tom_blind, the nightly forecast (s3 sources/us/tom_paper/forecasts/<day>.parquet, written
                 before racing by us/tom_paper.py). The softmax runs over the runners that ran, so the forecast is
                 renormalised over them: a scratch is a renormalisation and nothing else
    ml_lp        log of HRN's printed morning line's chance (us.hrn_cramer_model.card and features, by import)
    spd_last_z   HRN's last speed figure as the morning page prints it, z within the race; spd_none 1 where none is
    spd_none     printed (us.hrn_cramer_model.features, by import)
    pp_r1        HRN Power Picks: the top pick, and any of the four picks (us/panel.py's hrn_r1 and in_top4, from
    pp_top4      a file stamped before the card's first post; 0 on every runner of a race the panel does not hold)
    psr_z        Cramer's Projected Speed Rating, z within the race (us/panel.py's psr_z, same stamp rule; 0 where
                 no Cramer file is held)

Post-position bias is left out: the only copy held (us/block_inputs/hrn_post_bias.csv.gz) covers 7 report days,
2026-11-29 to 2026-12-08, and no forward feed stores the reports, so there is no point-in-time source for the
scoring days.

POINT IN TIME. The morning line and the speed figure are read only from a MORNING page fetched before
us.hrn_cramer_model.MORNING_BY_UTC on the race day (``morning_entries``): no evening page, no later fetch. Power
Picks and Cramer come through the panel's stamp rule. p_tom_blind is the forecast stored before racing. The BSP is
used once, as a presence flag (a runner with no BSP did not run); the result is the label of the fit and the
scorer's last join, and never a feature.

THE FIT. Races dated FIT_FROM to TRAIN_CUT, both included. Every table is cut at SCORE_FROM before anything is
built and ``fit`` raises if a later row is present. The coefficients go to a JSON with its sha256
(``write_frozen``); the sha256 is then written to the ledger as an amendment of the tag, and ``load_frozen``
refuses a file whose hash is not the ledger's.

THE SCORE, read once. Qualifying races dated SCORE_FROM or later, up to and including the first date on which the
running count reaches N_RACES (us.compare_hrn_cramer_tom.fix_sample, by import). Per race the winner's log loss
under p_tom_plus, p_tom_blind and p_hc (us/hrn_cramer_model.py's frozen file, as registered). Two pairs,

    plus_vs_tom   p_tom_plus less p_tom_blind
    plus_vs_hc    p_tom_plus less p_hc

each with the mean difference, its 90% paired bootstrap interval BY RACE DAY (whole days resampled, BOOT_N draws,
seed BOOT_SEED) and the two-sided bootstrap p; Holm across the two (us.block_batch.holm) at FAMILY_ALPHA
two-sided. A pair passes when Holm rejects it and its 90% interval is wholly below zero. The test passes when both
pairs pass. The score refuses while the targets hold no day after the sample's last day (that day's results may
not all be in), when the code is not the registered spec (``spec_check``) and when the ledger holds two different
frozen hashes (``one_hash``).

    python -m us.tom_plus --task power                                # the power figures in the registration
    python -m us.tom_plus --task count                                # qualifying races so far: counts only
    python -m us.tom_plus --task fit --out out/                       # the frozen file (S3 in, Actions only)
    python -m us.tom_plus --task predict --day 2026-12-20 --out out/  # p_tom_plus for a day's forecast runners
    python -m us.tom_plus --task score --out out/                     # the registered read, once, when due

Read-only on Betfair: nothing here opens a session, and nothing reaches a market.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from us import benter
from us import hrn_cramer_model as H
from us import tom_model as T

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
TAG = "us-tom-plus-1217"
FIT_FROM = T.FORWARD_FROM                      # 2026-12-09: the first day p_tom_blind is a forward price
TRAIN_CUT = "2026-12-17"                       # the last day the fit reads, inclusive
SCORE_FROM = "2026-12-18"                      # the registered scoring starts here
N_RACES = 1600
COLUMNS = ("ln_tom", "ml_lp", "spd_last_z", "spd_none", "pp_r1", "pp_top4", "psr_z")
LAMBDA = 1.0                                   # ridge on the summed log likelihood: a N(0, 1) prior on each term
STORE_PREFIX = "us/tom_plus/1217"
FROZEN_NAME = "tom_plus_1217.json"
FROZEN = HERE / FROZEN_NAME                    # the repo copy, once the fit has run and the file is committed
FROZEN_KEY = f"{STORE_PREFIX}/model/{FROZEN_NAME}"
READ_MARK_KEY = f"{STORE_PREFIX}/read/started.json"
RESULT_KEY = f"{STORE_PREFIX}/read/result.json"
#: us/tom_paper.py's nightly forecasts (its PREFIX + '/forecasts'; tests/test_us_tom_plus.py holds the two equal)
FORECAST_PREFIX = "us/tom_paper/forecasts"
KEYS = ["market_id", "selection_id"]
PAIRS = {"plus_vs_tom": ("plus", "tom_blind"), "plus_vs_hc": ("plus", "hc")}
MODELS = {"plus": "p_tom_plus", "tom_blind": "p_tom_blind", "hc": "p_hc"}
FAMILY_ALPHA = 0.10                            # two-sided: the 90% interval
POWER = 0.8
BOOT_N, BOOT_SEED = benter.BOOT_N, benter.BOOT_SEED
SPINE_COLUMNS = ("market_id", "selection_id", "horse", "track", "meeting_date", "race_no", "bsp")
REASONS = ("track has no HRN slug", "a runner not on an early morning page with a line",
           "a runner with no p_tom_blind forecast", "a runner with no p_hc", "fewer than two runners")
LABEL_REASONS = ("a runner with no result", "not exactly one winner")
#: the per-race sd of a paired difference in winners' log loss the registration's power figures use, each with
#: its source (``power_table``)
SD_SOURCES = {"us-compare-hc-tom-1209 (US_Data proxy, 33,370 races)": 0.6956,
              "review skeptic1/x2.py, morning line less Tom, 339 races 11-16 Dec 2026": 0.5066}
#: the review's effects, in thousandths of a nat
EFFECTS = {"0.068 nats: morning line less Tom on 339 races (x2.py)": 68,
           "0.0345 nats: 1.9378 v 1.9723 held out on 161 races (x3.py)": 34.5,
           "0.020 nats: morning line less Tom without 11 Dec, 256 races (x2.py)": 20}


# -------------------------------------------------------------------------------------------------------- the power

def power(sd: float, effect: float, n: int = N_RACES, alpha: float = FAMILY_ALPHA, pairs: int = len(PAIRS)) -> float:
    """The chance that a true per-race difference of ``effect`` nats clears Holm's first bar (alpha / pairs,
    two-sided) on ``n`` independent races with per-race sd ``sd``. Days are treated as independent races here: a
    day effect widens the by-day interval and lowers this."""
    from scipy.stats import norm
    z = effect * np.sqrt(n) / sd
    return float(norm.cdf(z - norm.ppf(1 - alpha / pairs / 2)))


def detectable(sd: float, n: int = N_RACES, alpha: float = FAMILY_ALPHA, pairs: int = len(PAIRS),
               power_level: float = POWER) -> float:
    """The per-race difference seen with ``power_level`` at Holm's first bar."""
    from scipy.stats import norm
    return float((norm.ppf(1 - alpha / pairs / 2) + norm.ppf(power_level)) * sd / np.sqrt(n))


def power_table() -> dict:
    return {"n_races": N_RACES, "holm_first_bar_two_sided": FAMILY_ALPHA / len(PAIRS), "power_level": POWER,
            "by_sd": {name: {"sd": sd, "detectable_nats_at_80pct": round(detectable(sd), 4),
                             "power_at": {e: round(power(sd, v / 1000), 3) for e, v in EFFECTS.items()}}
                      for name, sd in SD_SOURCES.items()}}


# ------------------------------------------------------------------------------------------------------- the inputs

def keyed(df: pd.DataFrame) -> pd.DataFrame:
    """KEYS as text, the same in every table: the market id without Betfair's '1.' and the selection id whole."""
    d = df.copy()
    d["market_id"] = d["market_id"].astype(str).str.strip().str.removeprefix("1.")
    sel = pd.to_numeric(d["selection_id"], errors="coerce")
    d["selection_id"] = sel.round().astype("Int64").astype(str)
    return d


def morning_entries(entries: pd.DataFrame) -> pd.DataFrame:
    """The feed's rows of MORNING pages fetched before us.hrn_cramer_model.MORNING_BY_UTC on the race day. Every
    other row (an evening page, a later fetch, a row with no fetch time) is dropped before a feature is built."""
    e = entries
    if not len(e):
        return e.copy()
    t = pd.to_datetime(e["fetched_at_utc"].astype(str), format="%Y-%m-%dT%H:%M:%SZ", errors="coerce")
    by = pd.to_datetime(e["race_date"].astype(str) + "T" + H.MORNING_BY_UTC, format="%Y-%m-%dT%H:%M", errors="coerce")
    return e[(e["kind"] == "morning") & t.notna() & (t < by)].reset_index(drop=True)


def hrn_rows(entries: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row a runner of the early morning card: slug, race_date, race, horse_norm, ml_lp, spd_last_z, spd_none.
    The card and the three columns are us.hrn_cramer_model's (card, features), on morning_entries alone and with no
    Power Picks or Cramer table; the races dropped are predict_frame's (a scratch mark on the morning page takes
    the runner out, a race with a runner without a printed line or with fewer than two runners is dropped)."""
    cols = H.KEY + ["horse_norm", "ml_lp", "spd_last_z", "spd_none"]
    m = morning_entries(entries)
    rep = {"entries_rows_in": int(len(entries)), "rows_on_an_early_morning_page": int(len(m))}
    c = H.card(m) if len(m) else pd.DataFrame()
    if not len(c):
        return pd.DataFrame(columns=cols), {**rep, "races_out": 0, "runners_out": 0}
    c = c[c["scratched"] == 0].copy()
    lined = c.groupby(H.KEY)["ml_dec"].transform(lambda s: bool((s > 1).all()))
    rep["races_dropped_a_runner_with_no_printed_line"] = int(c.loc[~lined].drop_duplicates(H.KEY).shape[0])
    c = c[lined].copy()
    small = c.groupby(H.KEY)["horse_norm"].transform("size") < 2
    rep["races_dropped_fewer_than_two_runners"] = int(c.loc[small].drop_duplicates(H.KEY).shape[0])
    c = c[~small].reset_index(drop=True)
    c["race"] = c["race"].astype(int)
    if not len(c):
        return pd.DataFrame(columns=cols), {**rep, "races_out": 0, "runners_out": 0}
    d, _ = H.features(c, pd.DataFrame(), pd.DataFrame())
    twice = d.duplicated(H.KEY + ["horse_norm"], keep=False)
    rep["runners_dropped_name_twice_in_a_race"] = int(twice.sum())
    d = d[~twice]
    rep["races_out"], rep["runners_out"] = int(d.drop_duplicates(H.KEY).shape[0]), int(len(d))
    return d[cols].reset_index(drop=True), rep


def hc_rows(inputs: dict, days: list[str], model: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """p_hc for ``days`` as registered: us.hrn_cramer_model.predict_frame with its frozen file (hash checked)."""
    from us.hrn_join import norm
    model = H.load_frozen() if model is None else model
    parts, rep = [], {"days": len(days), "days_priced": 0}
    for day in days:
        f, _ = H.predict_frame(day, inputs, model)
        if len(f):
            rep["days_priced"] += 1
            parts.append(f)
    cols = ["date", "code", "race_no", "horse_norm", "p_hc"]
    if not parts:
        return pd.DataFrame(columns=cols), rep
    f = pd.concat(parts, ignore_index=True)
    f = f.assign(code=f["track"], race_no=f["race"].astype(int), horse_norm=f["horse"].map(norm))
    f = f.drop_duplicates(["date", "code", "race_no", "horse_norm"], keep=False)
    rep["rows"] = int(len(f))
    return f[cols], rep


def spine(targets: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    """The Betfair runners that ran (a BSP is held) on meeting dates lo..hi: KEYS, date, race_no, horse_norm, the
    HRN slug and code of the track. us.ml2026.window cuts every later row first. The BSP is dropped here: it is a
    presence flag and nothing else. No result is read."""
    from us import hrn_join, ml2026
    cols = [c for c in (*SPINE_COLUMNS, "horse_norm") if c in targets]
    s = keyed(ml2026.window(targets, lo, hi, cols)).drop(columns=["bsp"])
    if "horse_norm" not in s:
        s["horse_norm"] = s["horse"].map(hrn_join.norm)
    tmap = hrn_join.load_track_map()
    s["slug"] = s["track"].astype(str).str.strip().str.lower().map(lambda x: tmap.get(x) or None)
    s["code"] = s["slug"].map(H.slug_code())
    s["date"] = s["meeting_date"].astype(str)
    s["race_no"] = pd.to_numeric(s["race_no"], errors="coerce")
    return s.drop_duplicates(KEYS).reset_index(drop=True)


def assemble(sp: pd.DataFrame, hrn: pd.DataFrame, tom: pd.DataFrame, panel: pd.DataFrame | None,
             hc: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row a spine runner with the HRN columns, p_tom_blind, the panel's Power Picks and Cramer columns and,
    where given, p_hc. Row count and order are the spine's."""
    d = sp.copy()
    h = hrn.rename(columns={"race_date": "date", "race": "race_no"}).assign(on_card=1.0)
    d = d.merge(h, on=["slug", "date", "race_no", "horse_norm"], how="left")
    t = keyed(tom)[KEYS + ["p_tom_blind"]].drop_duplicates(KEYS) if len(tom) else pd.DataFrame(columns=KEYS + ["p_tom_blind"])
    d = d.merge(t, on=KEYS, how="left")
    d["p_tom_blind"] = pd.to_numeric(d["p_tom_blind"], errors="coerce").where(lambda s: s > 0)
    pan_cols = ["hrn_r1", "in_top4", "psr_z", "psr_held"]
    if panel is not None and len(panel):
        p = keyed(panel)
        if "forward" in p:
            p = p[p["forward"].astype(bool)]
        p = p[KEYS + [c for c in pan_cols if c in p]].drop_duplicates(KEYS).assign(in_panel=1.0)
        d = d.merge(p, on=KEYS, how="left")
    for c in (*pan_cols, "in_panel"):
        if c not in d:
            d[c] = np.nan
    held = d["psr_held"].fillna(False).astype(bool)
    d["pp_r1"] = pd.to_numeric(d["hrn_r1"], errors="coerce").fillna(0.0)
    d["pp_top4"] = pd.to_numeric(d["in_top4"], errors="coerce").fillna(0.0)
    d["psr_z"] = pd.to_numeric(d["psr_z"], errors="coerce").where(held).fillna(0.0)
    d["has_pp"] = d["in_panel"].notna().astype(int)
    d["has_psr"] = held.astype(int)
    if hc is not None:
        d = d.merge(hc, on=["date", "code", "race_no", "horse_norm"], how="left")
    else:
        d["p_hc"] = np.nan
    if len(d) != len(sp):
        raise AssertionError(f"a join changed the row count: {len(sp)} -> {len(d)}")
    return d


def qualify(d: pd.DataFrame, need_hc: bool) -> tuple[pd.DataFrame, dict]:
    """The runners of the races in which every runner that ran is on the early morning card with a line and has a
    p_tom_blind forecast (and, for the score, a p_hc), two runners or more. p_tom_blind and p_hc are renormalised
    over the runners that ran; ln_tom is the log of that. Each race left out is counted under the first reason."""
    m = d["market_id"]
    n = m.groupby(m).transform("size")
    why = np.select([d["slug"].isna(), d["on_card"].isna() | d["ml_lp"].isna(), d["p_tom_blind"].isna(),
                     d["p_hc"].isna() if need_hc else np.zeros(len(d), bool), (n < 2).to_numpy()],
                    [0, 1, 2, 3, 4], default=9)
    worst = pd.Series(why, index=d.index).groupby(m).transform("min")
    races = d.assign(_why=worst).drop_duplicates("market_id")
    rep = {"runners_in": int(len(d)), "races_in": int(len(races)),
           "races_left_out": {r: int((races["_why"] == i).sum()) for i, r in enumerate(REASONS)}}
    q = d[worst == 9].copy()
    rep["races_out"], rep["runners_out"] = int(q["market_id"].nunique()), int(len(q))
    rep["races_in_minus_out_equals_left_out"] = rep["races_in"] - rep["races_out"] == sum(rep["races_left_out"].values())
    if len(q):
        q["p_tom_blind"] = T.norm_within(q["market_id"], q["p_tom_blind"])
        if need_hc:
            q["p_hc"] = T.norm_within(q["market_id"], q["p_hc"])
    q["ln_tom"] = np.log(q["p_tom_blind"].astype(float))
    rep["races_with_power_picks"] = int(q.loc[q["has_pp"] == 1, "market_id"].nunique())
    rep["races_with_cramer"] = int(q.loc[q["has_psr"] == 1, "market_id"].nunique())
    return q.reset_index(drop=True), rep


def with_labels(q: pd.DataFrame, targets: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The result, joined last: races where every runner has a result and exactly one won. Nothing else is read
    from the targets here."""
    lab = keyed(targets[KEYS + ["won"]]).drop_duplicates(KEYS)
    r = q.merge(lab, on=KEYS, how="left")
    m = r["market_id"]
    known = r["won"].isin([0, 1]).groupby(m).transform("all")
    one = (r["won"] == 1).astype(int).groupby(m).transform("sum") == 1
    races = r.assign(_k=known, _o=one).drop_duplicates("market_id")
    rep = {"races_in": int(len(races)),
           "races_left_out": {LABEL_REASONS[0]: int((~races["_k"]).sum()),
                              LABEL_REASONS[1]: int((races["_k"] & ~races["_o"]).sum())}}
    r = r[known & one].reset_index(drop=True)
    rep["races_out"] = int(r["market_id"].nunique())
    return r, rep


# -------------------------------------------------------------------------------------------------------- the model

def _groups(q: pd.DataFrame) -> tuple[np.ndarray, int]:
    g = pd.factorize(q["market_id"].astype(str))[0]
    return g, int(g.max()) + 1 if len(g) else 0


def design(q: pd.DataFrame) -> np.ndarray:
    X = q[list(COLUMNS)].to_numpy(float)
    if not np.isfinite(X).all():
        raise AssertionError("a model column is not a number on every runner")
    return X


def probabilities(q: pd.DataFrame, coef: dict) -> np.ndarray:
    """p_tom_plus: the softmax of the score within each race (us.benter._log_p). Over any subset of a race's
    runners it is the full race's chance renormalised: the logit's own property."""
    g, G = _groups(q)
    if not G:
        return np.array([])
    return np.exp(benter._log_p(design(q) @ np.array([coef[c] for c in COLUMNS]), g, G))


def fit(q: pd.DataFrame, inputs: dict | None = None) -> dict:
    """The frozen model from labelled qualifying runners. Raises if a row is dated outside FIT_FROM..TRAIN_CUT.
    Deterministic: Newton from zero on a convex problem, no random draw."""
    dates = q["date"].astype(str)
    if not len(q):
        raise ValueError("no data found: no qualifying race to fit on")
    if dates.max() > TRAIN_CUT or dates.min() < FIT_FROM:
        raise AssertionError(f"the fit sample holds a row outside {FIT_FROM}..{TRAIN_CUT}: {dates.min()}..{dates.max()}")
    g, G = _groups(q)
    won = q["won"].to_numpy() == 1
    if int(won.sum()) != G or (np.bincount(g[won], minlength=G) != 1).any():
        raise ValueError("every race needs exactly one winner")
    s = H.clogit(design(q), g, G, won, lam=LAMBDA)
    coef = dict(zip(COLUMNS, s["coef"]))
    p = probabilities(q, coef)
    by = q.assign(_w=won).groupby("date", sort=True)
    return {"tag": TAG, "form": "within-race conditional logit, ridge", "fit_from": FIT_FROM, "train_cut": TRAIN_CUT,
            "score_from": SCORE_FROM, "columns": list(COLUMNS), "lambda": LAMBDA, "morning_by_utc": H.MORNING_BY_UTC,
            "coef": {k: round(v, 8) for k, v in coef.items()},
            "se": {k: round(v, 8) for k, v in zip(COLUMNS, s["se"])},
            "converged": s["converged"],
            "sample": {"races": G, "runners": int(len(q)), "dates": [dates.min(), dates.max()],
                       "races_with_power_picks": int(q.loc[q["has_pp"] == 1, "market_id"].nunique()),
                       "races_with_cramer": int(q.loc[q["has_psr"] == 1, "market_id"].nunique()),
                       "by_date": {str(k): int(v["market_id"].nunique()) for k, v in by}},
            "in_sample_not_evidence": {"winners_logloss_plus": round(float(-np.log(p[won]).mean()), 5),
                                       "winners_logloss_tom_blind": round(float(-q.loc[won, "ln_tom"].mean()), 5)},
            "inputs": inputs or {}}


def frozen_bytes(model: dict) -> bytes:
    return (json.dumps(model, indent=1, sort_keys=True) + "\n").encode()


def write_frozen(model: dict, path) -> str:
    Path(path).write_bytes(frozen_bytes(model))
    return H.sha256(path)


def load_frozen(path=FROZEN, expect: str = "") -> dict:
    """The frozen file, only if its sha256 is ``expect`` (the ledger's) and its columns and dates are this
    module's. No expected hash is a refusal, never a pass."""
    if not expect:
        raise ValueError(f"{TAG}: no frozen sha256 is registered: fit first, then amend the ledger with its hash")
    got = H.sha256(path)
    if got != expect:
        raise ValueError(f"{path}: sha256 {got} is not the registered {expect}")
    model = json.loads(Path(path).read_text())
    held = (model.get("tag"), model.get("columns"), model.get("lambda"), model.get("fit_from"),
            model.get("train_cut"), model.get("score_from"), model.get("morning_by_utc"))
    if held != (TAG, list(COLUMNS), LAMBDA, FIT_FROM, TRAIN_CUT, SCORE_FROM, H.MORNING_BY_UTC):
        raise ValueError(f"{path}: its tag, columns, ridge, dates or morning cut are not this module's")
    if model["sample"]["dates"][1] > TRAIN_CUT:
        raise ValueError(f"{path}: fitted on a day after {TRAIN_CUT}")
    return model


# ------------------------------------------------------------------------------------------------------- the ledger

def code_spec() -> dict:
    """What this module would run, in the registration's spec keys: ``spec_check`` holds the two equal."""
    return {"module": "us/tom_plus.py", "columns": list(COLUMNS), "lambda": LAMBDA, "fit_from": FIT_FROM,
            "train_cut": TRAIN_CUT, "score_from": SCORE_FROM, "n_races": N_RACES, "morning_by_utc": H.MORNING_BY_UTC,
            "pairs": {k: [MODELS[a], MODELS[b]] for k, (a, b) in PAIRS.items()},
            "family_alpha_two_sided": FAMILY_ALPHA,
            "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "unit": "whole race days"},
            "frozen_key": f"sources/{FROZEN_KEY}", "read_mark_key": f"sources/{READ_MARK_KEY}",
            "p_tom_blind_source": f"sources/{FORECAST_PREFIX}/<day>.parquet", "p_hc": H.TAG, "bet": False}


def spec_check(reg: dict) -> None:
    """Refuse to fit, count or score when the code is not the registered spec (a changed column, ridge, date, race
    count, pair, bar or bootstrap is a new registration, never an edit)."""
    spec = reg.get("spec") or {}
    off = sorted(k for k, v in code_spec().items() if spec.get(k) != v)
    if off:
        raise SystemExit(f"{TAG}: the code is not the registered spec on {off}: nothing runs")


def registered(ledger=benter.LEDGER) -> dict:
    """The tag's registration, the frozen sha256 of its amendment that carries one, every hash so registered, and
    its result lines. ``one_hash`` refuses a second, different hash: the model is frozen once."""
    reg, results, sha, hashes = None, [], "", []
    for raw in Path(ledger).read_text().splitlines():
        if TAG not in raw:
            continue
        d = json.loads(raw)
        if d.get("tag") != TAG:
            continue
        if d.get("kind") == "preregistration":
            reg = d
        elif d.get("kind") == "result":
            results.append(d)
        elif d.get("kind") == "preregistration-amendment" and (d.get("spec") or {}).get("frozen_sha256"):
            sha = d["spec"]["frozen_sha256"]
            hashes.append(sha)
    return {"registration": reg, "frozen_sha256": sha, "frozen_hashes": sorted(set(hashes)), "results": results}


def one_hash(r: dict) -> None:
    if len(r["frozen_hashes"]) > 1:
        raise SystemExit(f"{TAG}: the ledger holds {len(r['frozen_hashes'])} different frozen hashes: the model is "
                         "frozen once, and a refit is a new registration")


def read_gate(ledger=benter.LEDGER, store=None, env=None) -> dict:
    """Everything that can refuse the registered read before a result is joined: us.benter.read_guard (a manual
    dispatch, first attempt), the registration, no result line, a registered frozen hash, and no mark of an
    earlier read in the store."""
    benter.read_guard(env)
    r = registered(ledger)
    if r["registration"] is None:
        raise SystemExit(f"{TAG}: not registered in the ledger: no read before the registration")
    spec_check(r["registration"])
    one_hash(r)
    if r["results"]:
        raise SystemExit(f"{TAG}: the ledger already holds its result: a registered read is read once")
    if not r["frozen_sha256"]:
        raise SystemExit(f"{TAG}: the ledger holds no frozen sha256: fit, commit the amendment, then read")
    if store is not None and store.get(READ_MARK_KEY) is not None:
        raise SystemExit(f"{TAG}: {store.where(READ_MARK_KEY)} exists: the read has already been started once")
    return r


# ------------------------------------------------------------------------------------------------------- the scorer

def winners_ll(r: pd.DataFrame) -> pd.DataFrame:
    """One row a race: the winner's log loss under each model held."""
    w = r[r["won"] == 1]
    return pd.DataFrame({"market_id": w["market_id"].to_numpy(), "date": w["date"].astype(str).to_numpy(),
                         **{k: -np.log(np.clip(w[c].to_numpy(float), T.P_FLOOR, None)) for k, c in MODELS.items()
                            if c in w}})


def paired_by_day(ll: pd.DataFrame, a: str, b: str, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """a less b per race: the mean over races, its 90% interval from a bootstrap of whole race days (each draw
    takes as many days as the sample holds, with replacement, and averages over the races drawn) and the two-sided
    bootstrap p."""
    v = (ll[a] - ll[b]).to_numpy(float)
    if not len(v):
        return {"races": 0, "days": 0, "p_two_sided": 1.0}
    day = pd.factorize(ll["date"])[0]
    D = int(day.max()) + 1
    tot, cnt = np.bincount(day, v, D), np.bincount(day, minlength=D).astype(float)
    idx = np.random.default_rng(seed).integers(0, D, size=(n, D))
    m = tot[idx].sum(1) / cnt[idx].sum(1)
    p = float(min(1.0, 2 * min((m >= 0).mean(), (m <= 0).mean())))
    return {"races": int(len(v)), "days": D, "diff": round(float(v.mean()), 6),
            "ci90": [round(float(np.percentile(m, 5)), 6), round(float(np.percentile(m, 95)), 6)],
            "p_two_sided": round(p, 4)}


def read(r: pd.DataFrame) -> dict:
    """The registered read on the fixed sample ``r`` (labelled, with p_tom_plus, p_tom_blind and p_hc)."""
    from us.block_batch import holm
    ll = winners_ll(r)
    pairs = {k: paired_by_day(ll, a, b) for k, (a, b) in PAIRS.items()}
    h = holm({k: v["p_two_sided"] for k, v in pairs.items()}, FAMILY_ALPHA)
    for k, v in pairs.items():
        v["holm"] = h[k]
        v["pass"] = bool(h[k]["reject"] and "ci90" in v and v["ci90"][1] < 0)
    return {"races": int(len(ll)), "days": int(ll["date"].nunique()), "runners": int(len(r)),
            "dates": [str(ll["date"].min()), str(ll["date"].max())] if len(ll) else None,
            "winners_logloss": {k: round(float(ll[k].mean()), 5) for k in MODELS if k in ll},
            "pairs": pairs, "family": {"alpha_two_sided": FAMILY_ALPHA, "pairs": len(PAIRS), "method": "Holm step-down"},
            "pass": bool(all(v["pass"] for v in pairs.values())),
            "note": "a forecast test: a pass is a better forecast of the BSP, not an edge at the BSP"}


def result_line(rep: dict, run: str, frozen_sha256: str) -> dict:
    return {"when": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "kind": "result", "tag": TAG,
            "sport": "horse_racing", "run": run, "outcome": "pass" if rep["pass"] else "fail",
            "result": {"races": rep["races"], "days": rep["days"], "dates": rep["dates"],
                       "frozen_sha256": frozen_sha256, "winners_logloss": rep["winners_logloss"],
                       **{k: {x: v.get(x) for x in ("diff", "ci90", "p_two_sided", "pass")}
                          for k, v in rep["pairs"].items()}},
            "reading": ""}


# -------------------------------------------------------------------------------------------------------------- CLI

def _days(lo: str, hi: str) -> list[str]:
    return [x.strftime("%Y-%m-%d") for x in pd.date_range(lo, hi)] if lo <= hi else []


def _concat(store, keys: list[str]) -> tuple[pd.DataFrame, int]:
    parts = [p for p in (store.get_parquet(k) for k in keys) if p is not None and len(p)]
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), len(parts)


def gather(store, targets: pd.DataFrame, lo: str, hi: str, need_hc: bool, cut_before: str | None = None
           ) -> tuple[pd.DataFrame, dict]:
    """Every table for meeting dates lo..hi, assembled. ``cut_before`` (the fit): the HRN, Power Picks and Cramer
    tables are cut at that date first (us.hrn_cramer_model.cut) and no forecast or panel day on or after it is
    asked for."""
    from us import panel as P
    days = _days(lo, hi)
    inputs = H.read_inputs()
    rep: dict = {"dates_asked": [lo, hi]}
    if cut_before:
        inputs, rep["cut"] = H.cut(inputs, cut_before)
        if days and days[-1] >= cut_before:
            raise AssertionError(f"a day on or after {cut_before} was asked for")
    sp = spine(targets, lo, hi)
    hrn, rep["hrn"] = hrn_rows(inputs["entries"][inputs["entries"]["race_date"].astype(str).isin(days)])
    tom, rep["forecast_days_held"] = _concat(store, [f"{FORECAST_PREFIX}/{d}.parquet" for d in days])
    pan, rep["panel_days_held"] = _concat(store, [f"{P.PANEL_PREFIX}/{d}.parquet" for d in days])
    hc = None
    if need_hc:
        hc, rep["p_hc"] = hc_rows(inputs, days)
    rep["spine_runners"], rep["spine_races"] = int(len(sp)), int(sp["market_id"].nunique())
    rep["input_files"] = inputs.get("files", {})
    return assemble(sp, hrn, tom, pan if len(pan) else None, hc), rep


def predict_day(store, day: str, model: dict) -> tuple[pd.DataFrame, dict]:
    """p_tom_plus for the runners of ``day``'s nightly forecast (no BSP, no result: the forecast's own rows are the
    spine, so a later scratch stays in the race until it is renormalised away by whoever uses the chance)."""
    from us import hrn_join
    from us import panel as P
    f = store.get_parquet(f"{FORECAST_PREFIX}/{day}.parquet")
    if f is None or not len(f):
        raise SystemExit(f"no data found: {store.where(f'{FORECAST_PREFIX}/{day}.parquet')}")
    need = [c for c in ("market_id", "selection_id", "horse", "track", "race_no", "p_tom_blind") if c not in f]
    if need:
        raise SystemExit(f"the forecast file lacks {need}")
    sp = keyed(f)
    sp["horse_norm"] = sp["horse"].map(hrn_join.norm)
    tmap = hrn_join.load_track_map()
    sp["slug"] = sp["track"].astype(str).str.strip().str.lower().map(lambda x: tmap.get(x) or None)
    sp["code"], sp["date"] = sp["slug"].map(H.slug_code()), day
    sp["race_no"] = pd.to_numeric(sp["race_no"], errors="coerce")
    sp = sp.drop_duplicates(KEYS).reset_index(drop=True)
    ent = H.read_inputs()["entries"]
    hrn, hrep = hrn_rows(ent[ent["race_date"].astype(str) == day])
    pan = store.get_parquet(f"{P.PANEL_PREFIX}/{day}.parquet")
    d = assemble(sp[KEYS + ["horse", "horse_norm", "slug", "code", "date", "race_no"]], hrn, f, pan)
    q, qrep = qualify(d, need_hc=False)
    q["p_tom_plus"] = probabilities(q, model["coef"])
    return q[KEYS + ["date", "horse", "p_tom_blind", "p_tom_plus", "has_pp", "has_psr"]], {"hrn": hrep, "qualify": qrep}


def _frozen(store, ledger, tmp: Path) -> tuple[dict, str]:
    """The frozen model checked against the ledger's hash: the repo copy if committed, else the store's."""
    r = registered(ledger)
    one_hash(r)
    sha = r["frozen_sha256"]
    path = FROZEN
    if not path.exists():
        raw = store.get(FROZEN_KEY)
        if raw is None:
            raise SystemExit(f"no data found: neither {FROZEN} nor {store.where(FROZEN_KEY)}: fit first")
        path = tmp / FROZEN_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    try:
        return load_frozen(path, sha), sha
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, choices=("power", "count", "fit", "predict", "score"))
    ap.add_argument("--to", default="", help="count and score: the last day looked at (default yesterday, UTC)")
    ap.add_argument("--day", default="", help="predict: the day")
    ap.add_argument("--ledger", default=str(benter.LEDGER))
    ap.add_argument("--store-root", default="", help="a local store folder in place of S3")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    if a.task == "power":
        rep = power_table()
    else:
        import os

        from sources.common import Store
        from us import config
        from us.compare_hrn_cramer_tom import fix_sample
        store = Store(root=a.store_root or None)
        run = os.environ.get("GITHUB_RUN_ID", "local")
        import tempfile
        tmp = out or Path(tempfile.mkdtemp(prefix="us_tom_plus_"))
        reg = registered(a.ledger)["registration"]
        if reg is None:
            raise SystemExit(f"{TAG}: not registered in the ledger: nothing runs before the registration")
        spec_check(reg)
        to = a.to or (pd.Timestamp.now(UTC).normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if a.task == "fit":
            benter.read_guard()
            if store.get(FROZEN_KEY) is not None:
                raise SystemExit(f"{store.where(FROZEN_KEY)} exists: the model is frozen once")
            targets = store.get_parquet(config.TARGETS_KEY)
            if not (targets["meeting_date"].astype(str) > TRAIN_CUT).any():
                raise SystemExit(f"not due: the targets hold no day after {TRAIN_CUT}, so its results may not be in")
            targets = targets[targets["meeting_date"].astype(str) <= TRAIN_CUT]      # before anything is built
            d, rep = gather(store, targets, FIT_FROM, TRAIN_CUT, need_hc=False, cut_before=SCORE_FROM)
            q, rep["qualify"] = qualify(d, need_hc=False)
            q, rep["labels"] = with_labels(q, targets)
            model = fit(q, rep.pop("input_files"))
            raw = frozen_bytes(model)
            (tmp / FROZEN_NAME).write_bytes(raw)
            sha = H.sha256(tmp / FROZEN_NAME)
            store.put(FROZEN_KEY, raw)
            rep.update(model=model, frozen_sha256=sha, stored=store.where(FROZEN_KEY),
                       ledger_amendment={"when": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"),
                                         "kind": "preregistration-amendment", "tag": TAG, "sport": "horse_racing",
                                         "note": f"The frozen fit, run {run}: {model['sample']['races']} races "
                                                 f"{model['sample']['dates'][0]} to {model['sample']['dates'][1]}. "
                                                 "Written before any scoring-day result is read; the score "
                                                 "refuses a file with another hash.",
                                         "spec": {"frozen_file": f"us/{FROZEN_NAME}", "frozen_sha256": sha}})
        elif a.task == "predict":
            model, _ = _frozen(store, a.ledger, tmp)
            frame, rep = predict_day(store, a.day, model)
            if out:
                frame.to_csv(out / f"us_tom_plus_{a.day}.csv", index=False)
        else:
            gate = read_gate(a.ledger, store) if a.task == "score" else None
            model, sha = _frozen(store, a.ledger, tmp) if a.task == "score" else (None, "")
            targets = store.get_parquet(config.TARGETS_KEY)
            d, rep = gather(store, targets, SCORE_FROM, to, need_hc=True)
            q, rep["qualify"] = qualify(d, need_hc=True)
            q, rep["labels"] = with_labels(q, targets)             # one winner's presence only, until the read
            rep["sample"] = sample = fix_sample(q[["market_id", "date"]], N_RACES)
            rep["by_date"] = {str(k): int(v) for k, v in q.drop_duplicates("market_id").groupby("date").size().items()}
            if a.task == "score":
                if not sample["due"]:
                    raise SystemExit(f"not due: {sample['qualifying_races']} of {N_RACES} races. Nothing was read.")
                if not (targets["meeting_date"].astype(str) > sample["sample_to"]).any():
                    raise SystemExit(f"not due: the targets hold no day after {sample['sample_to']}, the sample's "
                                     "last day, so its results may not all be in. Nothing was read.")
                store.put(READ_MARK_KEY, json.dumps({"run": run, "frozen_sha256": sha, "registered": gate["registration"]["when"],
                                                     "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}).encode())
                q = q[q["date"] <= sample["sample_to"]].reset_index(drop=True)
                q["p_tom_plus"] = probabilities(q, model["coef"])
                rep["read"] = read(q)
                rep["ledger_result_line"] = result_line(rep["read"], run, sha)
                store.put(RESULT_KEY, json.dumps(rep, indent=1, default=str).encode())
    text = json.dumps(rep, indent=1, default=str)
    if out:
        (out / f"us_tom_plus_{a.task}.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
