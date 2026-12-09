"""The three-way comparison: the HRN + Cramer model (p_hc, us/hrn_cramer_model.py, ledger us-hrn-cramer-model-1209),
the Tom US Model alone (p_tom_blind, us/tom_model.py) and the two together (p_combo). Registered as
us-compare-hc-tom-1209 in reports/research_ledger.jsonl and read once, at a fixed count of joined races.

The owner, 9 Dec 2026: "Lets have a HRN + Cramer Model. Then compare with a 'Tom US Model' using all of our historic
data and our Ashcroft Modelling techniques." and "Add a third model - HRN, Cramer + Ashcroft".

THE COMMON SAMPLE. US races dated FORWARD_FROM (2026-12-09) or later where

  - HRN Power Picks are held: the race is in the forward panel (us/panel.py: the card stamped before first post);
  - a Cramer file is held for the card (the panel's psr_held on the race);
  - p_hc is joined to every runner, by us/panel.py's name rules (``join_hc``: the program number with the name
    checked, else the whole name, else a cut name's prefix; a program number that finds another horse drops the
    race), with has_psr on every runner; and p_tom_blind is held for every runner (the frozen fit's forward prices);
  - every runner left has a BSP and the race has exactly one winner. As in us/panel.py's read, a runner with no BSP
    is a non-runner and is dropped before the check; the probabilities are renormalised over the runners left.

The sample is fixed from the races' dates and these presence checks alone (``fix_sample``): every qualifying race
from FORWARD_FROM up to and including the first date on which the running count reaches N_RACES, and no later date.

THE PRIMARY READ. Per race, the winner's log loss under each model. Two pairs, Holm across them at FAMILY_ALPHA
two-sided (a 90% interval is the 0.10 two-sided test):

    combo_vs_tom     p_combo less p_tom_blind: does HRN + Cramer add to the Ashcroft model?
    tom_vs_hc        p_tom_blind less p_hc: both market-blind, so the comparison is fair.

The difference's mean over races, its 90% paired whole-race bootstrap interval (BOOT_N resamples, seed BOOT_SEED,
us/benter.py's) and the two-sided bootstrap p. Below zero favours the first-named model. A pair passes when Holm
rejects it.

SECONDARY, descriptive: each model's Benter gain beside the BSP (us/benter.py conditional logit, fitted on the
earlier half of the sample's dates, scored on the later half); top-pick win rate; a level GBP1 back at the BSP on each
model's top pick, and on every runner with p x BSP > VALUE_EDGE, settled market by market at us.config.COMMISSION_US
(us/settle.py). Not a betting rule: any rule needs us/gate.py.

THE HRN-ONLY READ, secondary: races in the panel with no Cramer file, p_tom_blind against the HRN-only p_hc
(has_psr 0), read at the same date on every such race from FORWARD_FROM.

N. ``power`` sizes it: the per-race sd of a paired difference in winners' log loss between two market-blind
forecasts, measured on US_Data (``sd_proxy``), a target difference of EFFECT_MILLINATS, Holm's first bar of the
two-pair family two-sided, power POWER.

    python -m us.compare_hrn_cramer_tom --power <US_Data clean.parquet>    # the N and the expected dates
    python -m us.compare_hrn_cramer_tom --count                          # qualifying races so far (no outcome values)
    python -m us.compare_hrn_cramer_tom --read                           # the registered read, once, when due

Read-only: nothing reaches Betfair.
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
from us import tom_model as T

log = logging.getLogger(__name__)

KEYS = ["market_id", "selection_id"]
TAG = T.COMPARE_TAG
FORWARD_FROM = T.FORWARD_FROM
#: the joined races the primary read is fixed at (``power``, the module docstring)
N_RACES = 1600
#: the read's design figures
EFFECT_MILLINATS = 50                    # a per-race difference in winners' log loss of 0.050 nats
FAMILY_ALPHA = 0.10                      # two-sided, the 90% interval
PAIRS = 2
POWER = 0.8
#: qualifying races a night, the planning range given on 9 Dec 2026 (not measured: Cramer files arrive by hand)
RACES_A_NIGHT = (30, 65, 100)
VALUE_EDGE = 1.10
STAKE = 1.0
BOOT_N, BOOT_SEED = benter.BOOT_N, benter.BOOT_SEED
HC_COLUMNS = ("date", "track", "race", "program", "horse", "p_hc", "has_psr")
MODELS = {"hc": "p_hc", "tom_blind": "p_tom_blind", "combo": "p_combo"}
PRIMARY = {"combo_vs_tom": ("combo", "tom_blind"), "tom_vs_hc": ("tom_blind", "hc")}


# -------------------------------------------------------------------------------------------------------- the power

def sd_proxy(clean_path: str, since: str = "2023-01-01") -> dict:
    """The per-race sd of a paired difference in winners' log loss between two market-blind forecasts, on US_Data
    (sources/us/us_data/clean.parquet): the horse's mean odds chance over its last three runs, against its last run's
    alone and against the race's own odds chance, each renormalised within the race; races from ``since`` where
    every runner has an earlier run and one runner won."""
    d = pd.read_parquet(clean_path, columns=["date", "horse_norm", "birth_year", "race_key", "won", "p_norm"])
    d = d[d["date"].astype(str) >= since].sort_values(["horse_norm", "birth_year", "date"])
    g = d.groupby(["horse_norm", "birth_year"], dropna=False)["p_norm"]
    d["l1"] = g.shift(1)
    d["m3"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    rk = d.groupby("race_key")
    ok = rk["l1"].transform(lambda s: s.notna().all()) & (rk["won"].transform("sum") == 1)
    r = d[ok].copy()
    for c in ("l1", "m3"):
        r[c] = r[c].clip(1e-4) / r.groupby("race_key")[c].transform(lambda s: s.clip(1e-4).sum())
    w = r[r["won"] == 1]
    ll = {c: -np.log(w[c]) for c in ("l1", "m3", "p_norm")}
    pairs = {f"{a}_vs_{b}": {"mean": round(float((ll[a] - ll[b]).mean()), 4), "sd": round(float((ll[a] - ll[b]).std()), 4)}
             for a, b in (("m3", "l1"), ("m3", "p_norm"))}
    return {"source": f"{clean_path} (US_Data clean), races from {since}", "races": int(len(w)),
            "winners_logloss": {k: round(float(v.mean()), 4) for k, v in ll.items()}, "pairs": pairs,
            "sd_used": max(p["sd"] for p in pairs.values())}


def power(sd: float, effect_millinats: float = EFFECT_MILLINATS, alpha: float = FAMILY_ALPHA, pairs: int = PAIRS,
          power_level: float = POWER, start: str = FORWARD_FROM, per_night=RACES_A_NIGHT) -> dict:
    """Races needed for Holm's first bar (alpha / pairs, two-sided) to see ``effect`` with ``power_level``, and the
    date the read falls due at each nightly rate."""
    from scipy.stats import norm
    eff = effect_millinats / 1000.0
    z = float(norm.ppf(1 - alpha / pairs / 2) + norm.ppf(power_level))
    n = int(np.ceil((z * sd / eff) ** 2))
    due = {str(k): (pd.Timestamp(start) + pd.Timedelta(days=int(np.ceil(N_RACES / k)) - 1)).strftime("%Y-%m-%d")
           for k in per_night}
    return {"sd": sd, "effect_nats": eff, "alpha_two_sided_family": alpha, "pairs": pairs,
            "holm_first_bar_two_sided": alpha / pairs, "power": power_level, "races_needed": n,
            "races_fixed": N_RACES, "expected_read_date_by_races_a_night": due}


# --------------------------------------------------------------------------------------------------------- the data

def load_hc(src: str, days: list[str], report: dict | None = None) -> pd.DataFrame | None:
    """p_hc for ``days``: 'module' calls us.hrn_cramer_model.predict(day) (the other model's documented interface:
    (frame, report), the frame with date, track, race, program, horse, p_hc, has_psr; its inputs from US_HRN_DB,
    US_PP_CSV and US_CRAMER_CSV, us/hc_inputs.py); else a local parquet. None when it cannot be had.

    A day predict cannot price, by an exception or by SystemExit (read_inputs exits when the three inputs are not
    given), is counted in ``report`` and skipped: it never ends the caller's run. None when no day is priced."""
    rep = report if report is not None else {}
    if not src:
        return None
    if src == "module":
        try:
            from us import hrn_cramer_model as H
        except ImportError:
            log.warning("us.hrn_cramer_model is not on this branch: no data found for p_hc")
            rep["note"] = "no data found: us.hrn_cramer_model is not on this branch"
            return None
        parts = []
        rep.update(days=len(days), days_priced=0, days_empty=0, days_failed={}, rows=0)
        for day in days:
            try:
                p = H.predict(day)
            except (SystemExit, Exception) as exc:         # a day the other model cannot price is counted, not fatal
                why = f"{type(exc).__name__}: {str(exc)[:200]}"
                log.warning("p_hc %s: %s", day, why)
                rep["days_failed"][day] = why
                continue
            frame = p[0] if isinstance(p, tuple) else p    # predict returns (frame, report)
            if frame is None or not len(frame):
                rep["days_empty"] += 1
                continue
            rep["days_priced"] += 1
            parts.append(pd.DataFrame(frame))
        if not parts:
            rep["note"] = "no data found: no day priced by us.hrn_cramer_model.predict"
            return None
        d = pd.concat(parts, ignore_index=True)
        rep["rows"] = int(len(d))
    else:
        d = pd.read_parquet(src)
    missing = [c for c in HC_COLUMNS if c not in d]
    if missing:
        raise ValueError(f"p_hc lacks {missing}: the interface is {HC_COLUMNS}")
    d = d[d["date"].astype(str).isin(days)].copy()
    d["date"] = d["date"].astype(str).str[:10]
    return d


def load_panel(src: str, days: list[str], store=None) -> pd.DataFrame | None:
    """The forward panel (us/panel.py) for ``days``: 's3' (sources/us/panel/<date>.parquet) or a local folder."""
    from us import panel as P
    parts = []
    for day in days:
        if src == "s3":
            p = store.get_parquet(f"{P.PANEL_PREFIX}/{day}.parquet") if store is not None else None
        else:
            f = Path(src) / f"{day}.parquet"
            p = pd.read_parquet(f) if f.exists() else None
        if p is not None and len(p):
            parts.append(p)
    return pd.concat(parts, ignore_index=True) if parts else None


def join_hc(hc: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """p_hc onto the panel's Betfair runners (market_id, selection_id) by us/panel.py's rules (``us.panel._find``):
    the race by date, HRN track code and race number; the runner by program number with the name checked, else
    the whole name, else a cut name's prefix. A race whose program number finds another horse is dropped."""
    from us import panel as P
    from us.backtest_picks import cloth_key
    pan = P.assert_outcome_free(panel.copy())
    pan["date"] = pan["date"].astype(str).str[:10]
    pan["race"] = pd.to_numeric(pan["race"], errors="coerce")
    h = hc.copy()
    h["race"] = pd.to_numeric(h["race"], errors="coerce")
    rows, reasons, how = [], {}, {}
    pr = {k: g.reset_index(drop=True) for k, g in pan.groupby(["date", "track_code", "race"])}
    for key, g in h.groupby(["date", "track", "race"]):
        runners = pr.get(key)
        if runners is None:
            reasons["race not in the panel"] = reasons.get("race not in the panel", 0) + 1
            continue
        if runners["market_id"].nunique() != 1:
            reasons["more than one Betfair market"] = reasons.get("more than one Betfair market", 0) + 1
            continue
        runners = runners.assign(cloth_k=runners["cloth"].map(cloth_key), nk=runners["bf_horse"].map(benter.name_key))
        got, bad = [], False
        for r in g.itertuples(index=False):
            i, h_ = P._find(r.program, r.horse, runners)
            how[h_] = how.get(h_, 0) + 1
            if h_ == "disagrees":
                bad = True
                break
            if i is not None:
                got.append({"market_id": runners.at[i, "market_id"], "selection_id": runners.at[i, "selection_id"],
                            "date": key[0], "p_hc": float(r.p_hc), "has_psr": float(bool(r.has_psr)),
                            "hc_matched_by": h_})
        if bad:
            reasons["name disagrees (the program number finds another horse)"] = reasons.get(
                "name disagrees (the program number finds another horse)", 0) + 1
            continue
        rows += got
    j = pd.DataFrame(rows, columns=KEYS + ["date", "p_hc", "has_psr", "hc_matched_by"])
    dup = int(j.duplicated(KEYS).sum())
    j = j.drop_duplicates(KEYS, keep=False)
    return j, {"hc_races_in": int(h.groupby(["date", "track", "race"]).ngroups), "runners_joined": int(len(j)),
               "races_joined": int(j["market_id"].nunique()), "races_dropped": reasons, "runners_matched_by": how,
               "runners_found_twice_dropped": dup}


def frame(panel: pd.DataFrame, tom: pd.DataFrame, hcj: pd.DataFrame, combo: dict | None,
          outcomes: pd.DataFrame) -> pd.DataFrame:
    """One row a panel runner with p_tom_blind, p_hc, p_combo and, last, the BSP and the result."""
    pan = panel.copy()
    pan["date"] = pan["date"].astype(str).str[:10]
    cram = pan["psr_held"].fillna(False).astype(bool).groupby(pan["market_id"]).transform("any")
    d = pan[KEYS + ["date"]].assign(cramer_held=cram.to_numpy(),
                                    forward=pan["forward"].astype(bool).to_numpy() if "forward" in pan else True)
    d = d.merge(tom[KEYS + ["p_tom_blind"]], on=KEYS, how="left")
    d = d.merge(hcj[KEYS + ["p_hc", "has_psr"]], on=KEYS, how="left")
    d = d.merge(outcomes[KEYS + ["bsp", "won"]], on=KEYS, how="left")            # the last step
    d["p_tom"] = np.nan
    return d


def qualify(d: pd.DataFrame, cramer: bool = True) -> pd.DataFrame:
    """The runners of qualifying races: forward, dated FORWARD_FROM on, Cramer held (or, for the HRN-only read,
    not held), non-runners (no BSP) dropped, every runner left with p_hc and p_tom_blind, one winner; each chance
    renormalised over the runners left. Only the presence of a BSP and of one winner is used here."""
    r = d[(d["date"] >= FORWARD_FROM) & d["forward"] & (d["cramer_held"] == cramer)]
    r = r[pd.to_numeric(r["bsp"], errors="coerce") > 1].copy()
    if not cramer:
        r = r.assign(has_psr=0.0)
    m = r["market_id"]
    ok = (r["p_hc"].notna() & r["p_tom_blind"].notna()).groupby(m).transform("all")
    ok &= (r["won"] == 1).astype(int).groupby(m).transform("sum") == 1
    ok &= r["won"].isin([0, 1]).groupby(m).transform("all")
    if cramer:
        ok &= (r["has_psr"] == 1).groupby(m).transform("all")
    r = r[ok].copy()
    for c in ("p_hc", "p_tom_blind"):
        r[c] = T.norm_within(r["market_id"], r[c])
    return r


def fix_sample(races: pd.DataFrame, n: int = N_RACES) -> dict:
    """From (market_id, date) of the qualifying races: due when the running count reaches ``n``; the sample is every
    race up to and including that date; the Benter halves split at the earliest dates holding half the races."""
    r = races.drop_duplicates("market_id")
    by = r.groupby("date").size().sort_index()
    cum = by.cumsum()
    out = {"qualifying_races": int(len(r)), "trigger_races": n, "dates": [str(by.index.min()), str(by.index.max())]
           if len(by) else None, "due": bool(len(cum) and cum.iloc[-1] >= n)}
    if not out["due"]:
        return out
    last = str(cum.index[int(np.argmax(cum.to_numpy() >= n))])
    s = by[by.index <= last]
    c = s.cumsum()
    mid = str(c.index[int(np.argmax(c.to_numpy() >= c.iloc[-1] / 2))])
    out.update({"sample_to": last, "sample_races": int(s.sum()), "fit_half": [str(s.index.min()), mid],
                "score_half": [str(c.index[c.index > mid].min()) if (c.index > mid).any() else None, last]})
    return out


# ------------------------------------------------------------------------------------------------------ the metrics

def winners_ll(r: pd.DataFrame, models=MODELS) -> pd.DataFrame:
    w = r[r["won"] == 1]
    return pd.DataFrame({"market_id": w["market_id"].to_numpy(), "date": w["date"].to_numpy(),
                         **{k: -np.log(np.clip(w[c].to_numpy(float), T.P_FLOOR, None)) for k, c in models.items()
                            if c in w}})


def paired(ll: pd.DataFrame, a: str, b: str) -> dict:
    """a less b per race: mean, 90% paired whole-race bootstrap interval, two-sided bootstrap p."""
    v = (ll[a] - ll[b]).to_numpy(float)
    if not len(v):
        return {"races": 0, "p_two_sided": 1.0}
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(v), size=(BOOT_N, len(v)))
    m = v[idx].mean(1)
    p = float(min(1.0, 2 * min((m >= 0).mean(), (m <= 0).mean())))
    return {"races": int(len(v)), "diff": round(float(v.mean()), 6),
            "ci90": [round(float(np.percentile(m, 5)), 6), round(float(np.percentile(m, 95)), 6)],
            "p_two_sided": round(p, 4)}


def holm2(reads: dict, alpha: float = FAMILY_ALPHA) -> dict:
    """us.block_batch.holm (by import) over the pairs' two-sided p."""
    from us.block_batch import holm
    h = holm({k: v["p_two_sided"] for k, v in reads.items()}, alpha)
    return {k: {**reads[k], "holm": h[k], "pass": bool(h[k]["reject"])} for k in reads}


def benter_gain_halves(r: pd.DataFrame, sample: dict) -> dict:
    """Each model's Benter gain beside the BSP: stage A log p_bsp, stage B + log p_model, fitted on the fit half,
    scored on the score half (us.benter.fit and winner_logloss); per race d_ll with its 90% race bootstrap."""
    out = {}
    if not sample.get("score_half") or not sample["score_half"][0]:
        return {"note": "no data found: the sample has one date, no score half"}
    q = r.assign(p_norm=T.norm_within(r["market_id"], 1.0 / r["bsp"].astype(float)))
    fit = q[(q["date"] >= sample["fit_half"][0]) & (q["date"] <= sample["fit_half"][1])]
    sc = q[(q["date"] >= sample["score_half"][0]) & (q["date"] <= sample["score_half"][1])]
    for k, c in MODELS.items():
        st = None
        rf = T.logit_races(fit, ["p_norm", c]).rename(columns={"p_norm": "p_bsp", c: "p_model"})
        rs = T.logit_races(sc, ["p_norm", c]).rename(columns={"p_norm": "p_bsp", c: "p_model"})
        if rf["market_id"].nunique() >= 2 and len(rs):
            a, b = benter.fit(rf, ["p_bsp"]), benter.fit(rf, ["p_bsp", "p_model"])
            la = benter.winner_logloss(rs, ["p_bsp"], a["coef"])
            lb = benter.winner_logloss(rs, ["p_bsp", "p_model"], b["coef"])
            s = la.merge(lb, on="market_id", suffixes=("_a", "_b"))
            s["d_ll"] = s["ll_b"] - s["ll_a"]
            idx = np.random.default_rng(BOOT_SEED).integers(0, len(s), size=(BOOT_N, len(s)))
            m = s["d_ll"].to_numpy()[idx].mean(1)
            st = {"races_fit": a["races"], "races_scored": int(len(s)), "alpha_model": round(b["coef"][1], 4),
                  "delta_logloss_per_race": round(float(s["d_ll"].mean()), 6),
                  "ci90": [round(float(np.percentile(m, 5)), 6), round(float(np.percentile(m, 95)), 6)]}
        out[k] = st or {"note": "no data found: too few races to fit and to score"}
    return out


def stakes(r: pd.DataFrame) -> dict:
    """Descriptive: top-pick win rate; level GBP1 at the BSP on each model's top pick and on value bets
    (p x BSP > VALUE_EDGE), commission on each market's net (us/settle.py, us.config.COMMISSION_US)."""
    from us import settle
    out = {}
    for k, c in MODELS.items():
        top = r.loc[r.groupby("market_id")[c].idxmax()]
        val = r[r[c] * r["bsp"] > VALUE_EDGE]
        line = {"top_pick_win_rate": round(float((top["won"] == 1).mean()), 4) if len(top) else None,
                "top_pick": settle.summary(settle.backs(top, "bsp", STAKE)) if len(top) else {"bets": 0},
                "value": settle.summary(settle.backs(val, "bsp", STAKE)) if len(val) else {"bets": 0}}
        for x in ("top_pick", "value"):
            s = line[x]
            if s.get("bets"):
                s["roi"] = round(s["net"] / s["stake"], 4)
        out[k] = line
    return out


def read(r: pd.DataFrame, sample: dict, hrn_only: pd.DataFrame | None = None) -> dict:
    """The registered read on the fixed sample ``r`` (qualify()'s rows, p_combo applied)."""
    ll = winners_ll(r)
    prim = holm2({k: paired(ll, a, b) for k, (a, b) in PRIMARY.items()})
    out = {"sample": sample, "races": int(r["market_id"].nunique()), "runners": int(len(r)),
           "combo_fallback_races": int(r.loc[r["combo_fallback"] == 1, "market_id"].nunique())
           if "combo_fallback" in r else None,
           "winners_logloss": {k: round(float(ll[k].mean()), 5) for k in MODELS if k in ll},
           "primary": prim, "family": {"alpha_two_sided": FAMILY_ALPHA, "pairs": PAIRS, "method": "Holm step-down"},
           "secondary": {"benter_gain_beside_bsp": benter_gain_halves(r, sample), "stakes_descriptive": stakes(r)}}
    if hrn_only is not None and len(hrn_only):
        llh = winners_ll(hrn_only, {"hc": "p_hc", "tom_blind": "p_tom_blind"})
        out["hrn_only"] = {"races": int(len(llh)), "tom_vs_hc": paired(llh, "tom_blind", "hc"),
                           "winners_logloss": {k: round(float(llh[k].mean()), 5) for k in ("hc", "tom_blind")}}
    else:
        out["hrn_only"] = {"races": 0, "note": "no data found: no HRN-only race joined"}
    return out


def result_line(rep: dict, run: str) -> dict:
    """The ledger's result line for this read, in the registered format."""
    p = rep["primary"]
    return {"when": datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), "kind": "result", "tag": TAG,
            "sport": "horse_racing", "run": run,
            "result": {"races": rep["races"], "dates": [rep["sample"]["dates"][0], rep["sample"]["sample_to"]],
                       "winners_logloss": rep["winners_logloss"],
                       "combo_vs_tom": {k: p["combo_vs_tom"].get(k) for k in ("diff", "ci90", "p_two_sided", "pass")},
                       "tom_vs_hc": {k: p["tom_vs_hc"].get(k) for k in ("diff", "ci90", "p_two_sided", "pass")},
                       "benter_gain_beside_bsp": rep["secondary"]["benter_gain_beside_bsp"],
                       "hrn_only_tom_vs_hc": rep["hrn_only"].get("tom_vs_hc")},
            "reading": ""}


# -------------------------------------------------------------------------------------------------------------- CLI

def _inputs(store, tom_prefix: str, hc_src: str, panel_src: str, days: list[str]):
    tom = []
    for day in days:
        p = store.get_parquet(f"{tom_prefix}/forward/{day}.parquet") if store is not None else None
        if p is not None and len(p):
            tom.append(p)
    tom = pd.concat(tom, ignore_index=True) if tom else pd.DataFrame(columns=KEYS + ["p_tom_blind"])
    pan = load_panel(panel_src, days, store)
    hc = load_hc(hc_src, days)
    return tom, pan, hc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--power", metavar="USDATA_CLEAN", help="the N and the expected dates from US_Data's sd")
    mode.add_argument("--count", action="store_true", help="qualifying races so far: dates and counts only")
    mode.add_argument("--read", action="store_true", help="the registered read, once, when due")
    ap.add_argument("--tom-prefix", default=T.STORE_PREFIX)
    ap.add_argument("--hc", default="module")
    ap.add_argument("--panel", default="s3")
    ap.add_argument("--to", default="", help="the last day looked at (default yesterday, UTC)")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.power:
        sd = sd_proxy(a.power)
        rep = {"sd_proxy": sd, "power": power(sd["sd_used"])}
    else:
        if a.read:
            benter.read_guard()
            reg, results = benter.registration(TAG, a.ledger or benter.LEDGER)
            if reg is None:
                raise SystemExit(f"{TAG}: not registered in the ledger")
            if results:
                raise SystemExit(f"{TAG}: the ledger already holds its result: a registered read is read once")
        from sources.common import Store
        from us import config
        store = Store()
        to = a.to or (pd.Timestamp.now(UTC).normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        days = [x.strftime("%Y-%m-%d") for x in pd.date_range(FORWARD_FROM, to)]
        tom, pan, hc = _inputs(store, a.tom_prefix, a.hc, a.panel, days)
        if pan is None or hc is None or tom.empty:
            rep = {"note": "no data found", "panel": pan is not None, "p_hc": hc is not None, "p_tom_rows": len(tom)}
        else:
            hcj, jrep = join_hc(hc, pan)
            targets = store.get_parquet(config.TARGETS_KEY)
            from us import panel as P
            d = frame(pan, tom, hcj, None, P.outcomes(targets))
            q = qualify(d)
            sample = fix_sample(q[["market_id", "date"]], N_RACES)
            rep = {"join": jrep, "sample": sample}
            if a.read:
                if not sample["due"]:
                    raise SystemExit(f"not due: {sample['qualifying_races']} of {N_RACES} races. Nothing was read.")
                doc = json.loads(store.get(f"{a.tom_prefix}/model/tom_model.json"))
                q = q[q["date"] <= sample["sample_to"]].copy()
                T.combo_apply(q, doc.get("combo"))
                ho = qualify(d, cramer=False)
                ho = ho[ho["date"] <= sample["sample_to"]]
                rep["read"] = read(q, sample, ho)
    text = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "us_compare_hc_tom.json").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
