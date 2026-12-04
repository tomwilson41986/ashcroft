"""The US scorecard: where the stored market-blind forecast M0 sits against the BSP (US review, 4 Dec 2026, item 7;
ledger us-scorecard-1204, registered before the first run).

Descriptive only: no rule is scored, nothing is fitted, nothing is written to S3. Read from the store:

    sources/us/model_report_oos.parquet   M0's out-of-sample chance p_m0 and the race-normalised BSP chance p_norm,
                                          one row a runner, test years 2018-2026 (us/model.py --out-key)
    sources/us/bsp_targets.parquet        the targets (us/data.py), for what the stored prices lack: the field, the
                                          money matched before the off and the horse's earlier chances

The gate comes first: the pooled mean of |log p_m0 - log p_norm| must be 0.7235 to 4 places, the figure of the
result line of us-bsp-model-1202. If it is not, the difference is reported and the run stops: a scorecard of a file
that is not the one the ledger read would be a different test.

Then, for M0 and three baselines (the horse's last-run chance, the mean of its last three chances, a uniform field):

    mae_w     the PRIMARY measure: mean |log p - log p_norm| weighted by p_norm (the error where the money is)
    mae       the same unweighted (the 0.7235 measure)
    mae_vol   weighted by the money matched before the off (pp_vol), M0 only
    bias      mean of log p - log p_norm (above zero: the forecast is too short), M0 only
    kl        KL(p_norm || p) a race, sum of p_norm x log(p_norm / p), averaged over races (whole-race cuts only)

pooled and by the lay study's 9 BSP bands, by field size, by year and by track (2,000+ scored runners); a 10-bin
reliability table of p_m0 against winners; the winners' log loss of the BSP itself by year.

The test years have been read before (us-bsp-model-1202, us-lay-bsp-1204): no cell here is a hypothesis without a
hold-out not yet seen.

    python -m us.score --out out/                       # S3 in, out/us_scorecard.json and .md
    python -m us.score --oos a.parquet --targets t.parquet --expect 0 --out out/     # local files, no gate

--compare (4 Dec 2026; ledger us-bsp-model-tb-1205) reads two or three stored price files instead and sets a new run
beside the stored baseline on the rows they share: whole races held with the same runners and the same BSP chances
in every file. Paired, with a whole-race bootstrap 90% interval on each difference: the MAE of log chance weighted
by the BSP chance (the primary), the same unweighted, the winners' log loss, KL a race, and the gain of the blend
with the BSP (fitted on the earlier years' prices, au/model.py's way). Nothing is fitted but that blend; nothing is
written to S3.

    python -m us.score --compare --new us/model_report_tb_oos.parquet --control us/model_report_tbctl_oos.parquet --out out/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us import config
from us.lay_study import BANDS

log = logging.getLogger(__name__)

OOS_KEY = "us/model_report_oos.parquet"
REPORT_KEY = "us/model_report.json"
MODEL = "p_m0"
#: the figures of the result line of us-bsp-model-1202 (reports/research_ledger.jsonl, run 46848320847)
EXPECTED_MAE = 0.7235
EXPECTED = {"mae_last_run": 0.8564, "mae_uniform": 0.9510, "logloss_bsp": 1.6019, "logloss_m0": 1.8629,
            "blend_races_2019_26": 168028}
FIELD_EDGES, FIELD_LABELS = [0, 6, 8, 10, 999], ["<=6", "7-8", "9-10", "11+"]       # us/lay_study.py's field cells
TRACK_MIN = 2000
BASELINES = {"last": "h_last_lp", "mean3": "h_mean3_lp"}
PRICES = ["m0", "last", "mean3", "uniform"]
KEYS = ["market_id", "selection_id"]
#: the columns au.features.build_features reads from the targets (the rest are dropped to keep the build small)
TARGET_COLS = KEYS + ["meeting_date", "off_uk", "track", "horse", "horse_norm", "bsp", "won", "pp_vol", "distance_m",
                      "race_family"]


def gate(oos: pd.DataFrame, expect: float | None = EXPECTED_MAE) -> dict:
    """The stored file against the ledger: pooled unweighted MAE of log chance, to 4 places."""
    r = oos[(oos[MODEL] > 0) & (oos["p_norm"] > 0)]
    err = np.abs(np.log(r[MODEL]) - np.log(r["p_norm"]))
    year = r["meeting_date"].astype(str).str[:4].astype(int)
    out = {"rows_in": int(len(oos)), "rows_scored": int(len(r)), "rows_without_both_prices": int(len(oos) - len(r)),
           "duplicate_market_selection": int(oos.duplicated(KEYS).sum()),
           "dates": [str(oos["meeting_date"].min()), str(oos["meeting_date"].max())],
           "mae_log_pooled": round(float(err.mean()), 6),
           "by_year": {int(y): {"runners": int(len(g)), "mae_log": round(float(g.mean()), 4)}
                       for y, g in err.groupby(year)}}
    if expect:
        out["expected"] = expect
        out["difference"] = round(out["mae_log_pooled"] - expect, 6)
        out["ok"] = round(out["mae_log_pooled"], 4) == round(expect, 4)
    else:
        out["ok"] = True
        out["note"] = "no gate asked for (--expect 0)"
    return out


def _norm_within(market: pd.Series, p: pd.Series) -> pd.Series:
    return p / p.groupby(market).transform("sum")


def prepare(oos: pd.DataFrame, targets: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The scored rows with the field, the money and the baselines, joined from the targets on market and selection.
    The history columns are au/features.py's own (imported, the targets prepared as us/model.py prepares them)."""
    from au.features import build_features

    r = oos[(oos[MODEL] > 0) & (oos["p_norm"] > 0)].copy()
    t = targets[targets["bsp"] > 1][[c for c in TARGET_COLS if c in targets]].copy()
    feats, _ = build_features(t)
    want = KEYS + ["field", "pp_vol", "h_n", "h_days", "h_last_lp", "h_mean3_lp", "race_family"]
    f = feats[want].rename(columns={c: f"t_{c}" for c in want if c not in KEYS})
    for k in KEYS:
        r[k], f[k] = r[k].astype("int64"), f[k].astype("int64")
    d = r.merge(f, on=KEYS, how="left", indicator=True, validate="one_to_one")
    rep = {"scored_rows": int(len(d)), "joined_to_targets": int((d["_merge"] == "both").sum()),
           "not_in_targets": int((d["_merge"] != "both").sum())}
    d = d.drop(columns="_merge")
    own = d.groupby("market_id")["selection_id"].transform("size")
    rep["field_agrees_with_targets"] = int((own == d["t_field"]).sum())
    d["field"] = own                               # the runners priced in the market: au.model.score's field
    d["pp_vol"] = d["t_pp_vol"]
    d["year"] = d["meeting_date"].astype(str).str[:4].astype(int)
    d["band"] = pd.cut(d["bsp"], BANDS, right=False).astype(str)
    d["field_cell"] = pd.cut(d["field"], FIELD_EDGES, labels=FIELD_LABELS).astype(str)
    d["p_m0"] = d[MODEL]
    d["p_uniform"] = 1.0 / d["field"]
    for name, col in BASELINES.items():            # a horse with no earlier chance is given 1/field, then renormalised
        raw = np.exp(d[f"t_{col}"].fillna(np.log(d["p_uniform"])))
        d[f"p_{name}"] = _norm_within(d["market_id"], raw)
        rep[f"runners_with_{name}"] = int(d[f"t_{col}"].notna().sum())
    lb = np.log(d["p_norm"])
    for m in PRICES:
        lm = np.log(d[f"p_{m}"])
        d[f"err_{m}"] = np.abs(lm - lb)
        d[f"klc_{m}"] = d["p_norm"] * (lb - lm)
    d["bias_m0"] = np.log(d["p_m0"]) - lb
    return d, rep


def cell(g: pd.DataFrame, whole_races: bool = True) -> dict:
    """One cut's line. KL is a race's own sum, so it is given only where the cut keeps races whole."""
    w = g["p_norm"].to_numpy()
    n_races = int(g["market_id"].nunique())
    out = {"runners": int(len(g)), "races": n_races}
    if not len(g):
        return out
    for m in PRICES:
        e = g[f"err_{m}"].to_numpy()
        out[f"mae_w_{m}"] = round(float((w * e).sum() / w.sum()), 4)
        out[f"mae_{m}"] = round(float(e.mean()), 4)
        if whole_races:
            out[f"kl_{m}"] = round(float(g[f"klc_{m}"].sum() / n_races), 4)
    v = g["pp_vol"].fillna(0).to_numpy()
    out["mae_vol_m0"] = round(float((v * g["err_m0"].to_numpy()).sum() / v.sum()), 4) if v.sum() > 0 else None
    out["bias_m0"] = round(float(g["bias_m0"].mean()), 4)
    out["bias_w_m0"] = round(float((w * g["bias_m0"].to_numpy()).sum() / w.sum()), 4)
    return out


def reliability(d: pd.DataFrame, bins: int = 10) -> list[dict]:
    """Equal-count bins of the model's chance: what it said, what the BSP said, how many won."""
    r = d[d["won"].isin([0, 1])].copy()
    r["bin"] = pd.qcut(r["p_m0"].rank(method="first"), bins, labels=False)
    out = []
    for b, g in r.groupby("bin"):
        out.append({"bin": int(b) + 1, "runners": int(len(g)), "p_m0_from": round(float(g["p_m0"].min()), 4),
                    "p_m0_to": round(float(g["p_m0"].max()), 4), "mean_p_m0": round(float(g["p_m0"].mean()), 4),
                    "mean_p_bsp": round(float(g["p_norm"].mean()), 4), "won": round(float(g["won"].mean()), 4),
                    "winners": int(g["won"].sum())})
    return out


def winners_logloss(d: pd.DataFrame) -> dict:
    """-mean log chance of the winner, races with exactly one winner (au.model.score's rule), by year and pooled."""
    one = d.groupby("market_id")["won"].transform("sum") == 1
    w = d[one & (d["won"] == 1)]

    def line(g):
        return {"races": int(len(g)), "bsp": round(float(-np.log(g["p_norm"]).mean()), 4),
                **{m: round(float(-np.log(g[f"p_{m}"]).mean()), 4) for m in PRICES}}
    out = {"pooled": line(w), "by_year": {int(y): line(g) for y, g in w.groupby("year")}}
    first = int(d["year"].min())
    out["races_one_winner_after_first_year"] = int((w["year"] > first).sum())
    out["races_not_one_winner"] = int(d["market_id"].nunique() - len(w))
    return out


def scorecard(d: pd.DataFrame) -> dict:
    out = {"pooled": cell(d),
           "by_band": {b: cell(g, whole_races=False) for b, g in d.groupby("band", sort=False)},
           "by_field": {c: cell(d[d["field_cell"] == c]) for c in FIELD_LABELS},
           "by_year": {int(y): cell(g) for y, g in d.groupby("year")},
           "by_track": {str(t): cell(g) for t, g in d.groupby("track") if len(g) >= TRACK_MIN},
           "reliability": reliability(d), "winners_logloss": winners_logloss(d)}
    order = [str(x) for x in pd.cut(pd.Series(BANDS[:-1]), BANDS, right=False)]
    out["by_band"] = {b: out["by_band"][b] for b in order if b in out["by_band"]}
    off = d[~d["band"].isin(order)]                # a BSP the bands do not cover (missing, or 1001 and over): counted
    out["outside_bands"] = {"runners": int(len(off)), "bsp_missing": int(off["bsp"].isna().sum()),
                            "bsp_min": None if off["bsp"].notna().sum() == 0 else float(off["bsp"].min()),
                            "bsp_max": None if off["bsp"].notna().sum() == 0 else float(off["bsp"].max())}
    out["tracks_scored"] = {"all": int(d["track"].nunique()), f"with_{TRACK_MIN}_runners": len(out["by_track"]),
                            "runners_at_smaller_tracks": int(len(d) - sum(c["runners"] for c in out["by_track"].values()))}
    ll, p = out["winners_logloss"], out["pooled"]
    out["against_the_ledger"] = {
        "mae_last_run": [p["mae_last"], EXPECTED["mae_last_run"]],
        "mae_uniform": [p["mae_uniform"], EXPECTED["mae_uniform"]],
        "logloss_bsp": [ll["pooled"]["bsp"], EXPECTED["logloss_bsp"]],
        "logloss_m0": [ll["pooled"]["m0"], EXPECTED["logloss_m0"]],
        "blend_races_2019_26": [ll["races_one_winner_after_first_year"], EXPECTED["blend_races_2019_26"]]}
    return out


# --------------------------------------------------------------------------------------------------------- the tables

def _table(head: list[str], rows: list[list]) -> str:
    def f(x):
        if x is None:
            return "-"
        if isinstance(x, float):
            return f"{x:.4f}"
        if isinstance(x, int):
            return f"{x:,}"
        return str(x)
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    lines += ["| " + " | ".join(f(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def _cut_rows(cells: dict, kl: bool) -> tuple[list[str], list[list]]:
    head = ["", "runners", "races", "M0 weighted", "M0", "last run", "mean of 3", "uniform", "bias"]
    head += ["KL M0", "KL last run"] if kl else []
    rows = []
    for k, c in cells.items():
        if c.get("runners", 0) == 0:
            continue
        row = [str(k), c["runners"], c["races"], c["mae_w_m0"], c["mae_m0"], c["mae_last"], c["mae_mean3"],
               c["mae_uniform"], c["bias_m0"]]
        rows.append(row + ([c["kl_m0"], c["kl_last"]] if kl else []))
    return head, rows


def _outside_line(s: dict, scored: int) -> str:
    """One line under the band table: the scored runners no band row holds (a stored run before the count has only the sum)."""
    o = s.get("outside_bands")
    if o is None:
        n = scored - sum(c["runners"] for c in s["by_band"].values())
        return f"Runners in no band row: {n:,} of {scored:,} scored (their BSP is not held in this run's file)."
    if not o["runners"]:
        return f"Runners in no band row: 0 of {scored:,} scored."
    span = "-" if o["bsp_min"] is None else f"{o['bsp_min']:g} to {o['bsp_max']:g}"
    return (f"Runners in no band row: {o['runners']:,} of {scored:,} scored (BSP outside {BANDS[0]:g} to {BANDS[-1]:g}: "
            f"{span}; BSP missing on {o['bsp_missing']:,}).")


def markdown(rep: dict) -> str:
    """The scorecard as plain tables (the JSON beside it holds every figure)."""
    s, g = rep["scorecard"], rep["gate"]
    p = s["pooled"]
    out = [f"Stored file: {g['rows_scored']:,} runners, {g['dates'][0]} to {g['dates'][1]}. Pooled MAE of log chance "
           f"{g['mae_log_pooled']:.4f} against the ledger's {g.get('expected', '-')}.", "",
           "### Pooled", "",
           _table(["price", "MAE weighted by BSP chance (primary)", "MAE unweighted", "KL a race", "winners' log loss"],
                  [[n, p[f"mae_w_{m}"], p[f"mae_{m}"], p[f"kl_{m}"], s["winners_logloss"]["pooled"][m]]
                   for n, m in (("M0", "m0"), ("last-run chance", "last"), ("mean of last 3 chances", "mean3"),
                                ("uniform field", "uniform"))]
                  + [["BSP itself", None, None, None, s["winners_logloss"]["pooled"]["bsp"]]]), "",
           f"M0 weighted by money matched before the off: {p['mae_vol_m0']}. M0 bias (mean log p_m0 - log p_bsp): "
           f"{p['bias_m0']:+.4f} unweighted, {p['bias_w_m0']:+.4f} weighted by BSP chance.", ""]
    for title, key, kl in (("By BSP band (MAE of log chance; M0 weighted is the primary)", "by_band", False),
                           ("By field size (runners with a BSP)", "by_field", True), ("By year", "by_year", True)):
        out += [f"### {title}", "", _table(*_cut_rows(s[key], kl)), ""]
        if key == "by_band":
            out += [_outside_line(s, p["runners"]), ""]
    tracks = dict(sorted(s["by_track"].items(), key=lambda kv: -kv[1]["runners"]))
    out += [f"### By track ({TRACK_MIN:,}+ scored runners, largest first)", "", _table(*_cut_rows(tracks, True)), "",
            "### Reliability: 10 equal-count bins of M0's chance", "",
            _table(["bin", "runners", "M0 from", "M0 to", "mean M0", "mean BSP chance", "share won", "winners"],
                   [[str(b["bin"]), b["runners"], b["p_m0_from"], b["p_m0_to"], b["mean_p_m0"], b["mean_p_bsp"], b["won"],
                     b["winners"]] for b in s["reliability"]]), "",
            "### Winners' log loss by year (races with one winner)", "",
            _table(["year", "races", "BSP", "M0", "last run", "mean of 3", "uniform"],
                   [[str(y), v["races"], v["bsp"], v["m0"], v["last"], v["mean3"], v["uniform"]]
                    for y, v in s["winners_logloss"]["by_year"].items()]), "",
            "### Against the ledger (us-bsp-model-1202)", "",
            _table(["figure", "this run", "ledger"], [[k, v[0], v[1]] for k, v in s["against_the_ledger"].items()]), ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------- two stored files, paired

BOOT_N, BOOT_SEED = 1000, 7                         # au.model._race_boot's count and seed


def _load_scored(oos: pd.DataFrame) -> pd.DataFrame:
    r = oos[(oos[MODEL] > 0) & (oos["p_norm"] > 0)].copy()
    for k in KEYS:
        r[k] = r[k].astype("int64")
    return r


def common_rows(files: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """The rows every file prices, kept only where the race is whole: the same runners and the same BSP chances in
    every file. The first file is the baseline: its BSP, result and date are the ones kept. One column of prices a
    file, 'p_<name>'; the track is the last file's (canonical where that run renamed it), with each file's own
    spelling beside it."""
    names = list(files)
    scored = {n: _load_scored(f) for n, f in files.items()}
    rep: dict = {"files": {n: {"rows": int(len(files[n])), "rows_scored": int(len(scored[n])),
                               "races_scored": int(scored[n]["market_id"].nunique()),
                               "duplicate_market_selection": int(scored[n].duplicated(KEYS).sum()),
                               "dates": [str(files[n]["meeting_date"].min()), str(files[n]["meeting_date"].max())]}
                           for n in names}}
    base = scored[names[0]]
    d = base[KEYS + ["meeting_date", "bsp", "won", "p_norm", "track"]].rename(columns={"track": f"track_{names[0]}"})
    d[f"p_{names[0]}"] = base[MODEL].to_numpy()
    for n in names[1:]:
        o = scored[n][KEYS + ["p_norm", MODEL, "track"]].rename(columns={"p_norm": f"p_norm_{n}", MODEL: f"p_{n}",
                                                                         "track": f"track_{n}"})
        d = d.merge(o, on=KEYS, how="inner", validate="one_to_one")
    rep["rows_in_every_file"] = int(len(d))
    rep["races_in_every_file"] = int(d["market_id"].nunique())
    here = d.groupby("market_id")["selection_id"].transform("size")
    whole = pd.Series(True, index=d.index)
    for n in names:
        size = scored[n].groupby("market_id").size()
        whole &= here == d["market_id"].map(size)
    same = pd.Series(True, index=d.index)
    for n in names[1:]:
        same &= (d[f"p_norm_{n}"] - d["p_norm"]).abs() <= 1e-9
    same_race = same.groupby(d["market_id"]).transform("all")
    rep["dropped"] = {"rows in races not held with the same runners in every file": int((~whole).sum()),
                      "rows in races whose BSP chances differ between files": int((whole & ~same_race).sum())}
    d = d[whole & same_race].copy()
    rep["rows_compared"], rep["races_compared"] = int(len(d)), int(d["market_id"].nunique())
    rep["dates_compared"] = [str(d["meeting_date"].min()), str(d["meeting_date"].max())] if len(d) else None
    d["track"] = d[f"track_{names[-1]}"]
    d["year"] = d["meeting_date"].astype(str).str[:4].astype(int)
    d["field"] = d.groupby("market_id")["selection_id"].transform("size")
    d["band"] = pd.cut(d["bsp"], BANDS, right=False).astype(str)
    d["field_cell"] = pd.cut(d["field"], FIELD_EDGES, labels=FIELD_LABELS).astype(str)
    lb = np.log(d["p_norm"])
    for n in names:
        lm = np.log(d[f"p_{n}"])
        d[f"err_{n}"] = np.abs(lm - lb)
        d[f"bias_{n}"] = lm - lb
        d[f"klc_{n}"] = d["p_norm"] * (lb - lm)
    return d, rep


def baseline_rows_left_out(base: pd.DataFrame, d: pd.DataFrame) -> dict:
    """The baseline's scored rows that are not compared, by the reason us/breed.py gives their track. The stored
    prices hold no distance, so the short quarter-horse races fall in the last line with the races that are not
    whole; the new run's own report (thoroughbred_only.dropped) has them apart."""
    from us import breed
    b = _load_scored(base)
    key = lambda x: pd.MultiIndex.from_frame(x[KEYS])
    out = b[~key(b).isin(key(d))]
    canon = breed.load_canon()

    def why(s):
        m = breed.marker(s)
        if m:
            return m
        br = (canon.get(s) or {}).get("breed", "")
        return (breed.R_HARNESS_FILE if br == "harness" else breed.R_QH_FILE if br == "quarter horse"
                else "no breed by the track name: an unmarked short race the filter drops (us/breed_distance.csv; the "
                     "stored prices hold no distance), or a race not whole or not the same in every file")
    reason = out["track"].map(why)
    return {"rows": int(len(out)), "races": int(out["market_id"].nunique()),
            "by_reason": {str(k): int(v) for k, v in reason.value_counts().items()},
            "by_track": {str(k): int(v) for k, v in out.groupby("track").size().sort_values(ascending=False).head(40).items()}}


def _fit_blend_fast(lb: np.ndarray, lm: np.ndarray, mk: np.ndarray, won: np.ndarray) -> tuple[float, float]:
    """au.model._fit_blend's fit (p ~ p_bsp^a p_model^b within the race, maximum likelihood on the winners, the
    same start and optimiser settings), with the race sums done in numpy. mk: race index from 0, sorted or not."""
    from scipy.optimize import minimize
    n_races = int(mk.max()) + 1 if len(mk) else 0
    n_won = max(int(won.sum()), 1)

    def nll(th):
        z = th[0] * lb + th[1] * lm
        zmax = np.full(n_races, -np.inf)
        np.maximum.at(zmax, mk, z)
        lse = np.log(np.bincount(mk, weights=np.exp(z - zmax[mk]), minlength=n_races)) + zmax
        return -(z - lse[mk])[won].sum() / n_won
    r = minimize(nll, x0=[1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7})
    return float(r.x[0]), float(r.x[1])


def blend_gain(d: pd.DataFrame, name: str) -> tuple[pd.Series, dict]:
    """For each year after the first: the blend fitted on the earlier years' races with one winner, applied to the
    year. Returns the winners' log loss of the blend minus the BSP's, one value a race (index market_id), and the
    weights by year. Below zero: the model holds something the BSP does not."""
    one = d.groupby("market_id")["won"].transform("sum") == 1
    r = d[one].copy()
    r["_lb"], r["_lm"] = np.log(r["p_norm"]), np.log(r[f"p_{name}"])
    years = sorted(r["year"].unique())
    out, by_year = [], {}
    for y in years[1:]:
        fit = r[r["year"] < y]
        mk = pd.factorize(fit["market_id"])[0]
        a, b = _fit_blend_fast(fit["_lb"].to_numpy(), fit["_lm"].to_numpy(), mk, (fit["won"] == 1).to_numpy())
        g = r[r["year"] == y]
        z = a * g["_lb"] + b * g["_lm"]
        z = z - z.groupby(g["market_id"]).transform("max")
        lp = z - np.log(np.exp(z).groupby(g["market_id"]).transform("sum"))
        w = g["won"] == 1
        dll = pd.Series((-lp[w] + g.loc[w, "_lb"]).to_numpy(), index=g.loc[w, "market_id"].to_numpy())
        by_year[int(y)] = {"a_bsp": round(a, 4), "b_model": round(b, 4), "races": int(len(dll)),
                           "d_logloss_x1000": round(1000 * float(dll.mean()), 3)}
        out.append(dll)
    return (pd.concat(out) if out else pd.Series(dtype=float)), by_year


def _race_table(d: pd.DataFrame, names: list[str], blends: dict[str, pd.Series]) -> pd.DataFrame:
    """One row a race: the sums the paired figures are ratios of."""
    g = d.groupby("market_id", sort=True)
    t = pd.DataFrame({"n": g.size(), "w": g["p_norm"].sum()})
    won = d["won"] == 1
    one = (g["won"].sum() == 1)
    for n in names:
        t[f"we_{n}"] = (d["p_norm"] * d[f"err_{n}"]).groupby(d["market_id"]).sum()
        t[f"e_{n}"] = g[f"err_{n}"].sum()
        t[f"kl_{n}"] = g[f"klc_{n}"].sum()
        ll = (-np.log(d.loc[won, f"p_{n}"])).groupby(d.loc[won, "market_id"]).sum()
        t[f"ll_{n}"] = ll.reindex(t.index).where(one, 0.0).fillna(0.0)
        b = blends.get(n)
        t[f"bl_{n}"] = (b.reindex(t.index) if b is not None and len(b) else np.nan)
    t["one"] = one.astype(float)
    t["bl_has"] = t[[f"bl_{n}" for n in names]].notna().all(axis=1).astype(float)
    for n in names:
        t[f"bl_{n}"] = t[f"bl_{n}"].fillna(0.0).where(t["bl_has"] == 1, 0.0)
    return t


#: figure -> (numerator column stem, denominator column)
PAIRED = {"mae_w": ("we", "w"), "mae": ("e", "n"), "kl_a_race": ("kl", None), "winners_logloss": ("ll", "one"),
          "blend_minus_bsp_logloss": ("bl", "bl_has")}


def paired(t: pd.DataFrame, a: str, b: str, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """b against a on the race table: each figure for both, b minus a, and the 90% interval of the difference with
    races resampled whole (the same races drawn for both). Below zero: b is closer to the BSP (or to the winner)."""
    cols = ["n", "w", "one", "bl_has"] + [f"{s}_{x}" for s, _ in PAIRED.values() for x in (a, b)]
    m = t[cols].to_numpy(float)
    ix = {c: i for i, c in enumerate(cols)}
    R = len(t)

    def figures(tot: np.ndarray, races: float) -> dict:
        out = {}
        for name, (stem, den) in PAIRED.items():
            dn = races if den is None else tot[ix[den]]
            va, vb = tot[ix[f"{stem}_{a}"]] / dn, tot[ix[f"{stem}_{b}"]] / dn
            out[name] = (va, vb, vb - va)
        return out
    point = figures(m.sum(0), float(R))
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_boot) for k in PAIRED}
    for i in range(n_boot):
        c = np.bincount(rng.integers(0, R, R), minlength=R).astype(float)
        f = figures(c @ m, float(R))
        for k in PAIRED:
            draws[k][i] = f[k][2]
    out = {"races": int(R), "runners": int(t["n"].sum()), "races_one_winner": int(t["one"].sum()),
           "races_in_the_blend": int(t["bl_has"].sum()), "bootstrap": {"draws": n_boot, "seed": seed, "unit": "race"}}
    for k in PAIRED:
        lo, hi = np.nanpercentile(draws[k], [5, 95])
        va, vb, df = point[k]
        out[k] = {a: round(float(va), 6), b: round(float(vb), 6), "difference": round(float(df), 6),
                  "ci90": [round(float(lo), 6), round(float(hi), 6)],
                  "interval_excludes_zero": bool(lo > 0 or hi < 0), "in_favour_of": (b if hi < 0 else a if lo > 0 else None)}
    return out


def _compare_cell(g: pd.DataFrame, names: list[str]) -> dict:
    w = g["p_norm"].to_numpy()
    out = {"runners": int(len(g)), "races": int(g["market_id"].nunique())}
    for n in names:
        e = g[f"err_{n}"].to_numpy()
        out[f"mae_w_{n}"] = round(float((w * e).sum() / w.sum()), 4)
        out[f"mae_{n}"] = round(float(e.mean()), 4)
        out[f"bias_{n}"] = round(float(g[f"bias_{n}"].mean()), 4)
    return out


def compare(files: dict[str, pd.DataFrame]) -> dict:
    """Two or three stored price files on the rows they share. The first is the baseline; the pairs reported are
    every later file against it, and the last against the one before it when there are three."""
    names = list(files)
    d, rep = common_rows(files)
    rep["baseline_rows_left_out"] = baseline_rows_left_out(files[names[0]], d)
    if not len(d):
        rep["error"] = "no data found: the files share no whole race"
        return rep
    blends, rep["blend_by_year"] = {}, {}
    for n in names:
        blends[n], rep["blend_by_year"][n] = blend_gain(d, n)
    t = _race_table(d, names, blends)
    pairs = [(names[0], n) for n in names[1:]] + ([(names[1], names[2])] if len(names) == 3 else [])
    rep["paired"] = {f"{b}_minus_{a}": paired(t, a, b) for a, b in pairs}
    order = [str(x) for x in pd.cut(pd.Series(BANDS[:-1]), BANDS, right=False)]
    by_band = {b: _compare_cell(g, names) for b, g in d.groupby("band", sort=False)}
    rep["by_band"] = {b: by_band[b] for b in order if b in by_band}
    rep["outside_bands"] = int((~d["band"].isin(order)).sum())
    rep["by_field"] = {c: _compare_cell(d[d["field_cell"] == c], names) for c in FIELD_LABELS if (d["field_cell"] == c).any()}
    rep["by_year"] = {int(y): _compare_cell(g, names) for y, g in d.groupby("year")}
    spellings = d.groupby("track")[f"track_{names[0]}"].nunique()
    rep["by_track"] = {str(k): {**_compare_cell(g, names), "baseline_spellings": int(spellings[k])}
                       for k, g in d.groupby("track") if len(g) >= TRACK_MIN}
    rep["tracks_compared"] = {"names": int(d["track"].nunique()), "baseline_spellings": int(d[f"track_{names[0]}"].nunique())}
    return rep


def compare_markdown(rep: dict, names: list[str]) -> str:
    label = {"mae_w": "MAE of log chance weighted by BSP chance (primary)", "mae": "MAE of log chance, unweighted",
             "kl_a_race": "KL a race", "winners_logloss": "winners' log loss",
             "blend_minus_bsp_logloss": "blend with the BSP minus the BSP, winners' log loss"}
    out = [f"Rows compared: {rep['rows_compared']:,} runners in {rep['races_compared']:,} races, "
           f"{rep['dates_compared'][0]} to {rep['dates_compared'][1]}; whole races held the same in every file.", ""]
    for key, p in rep["paired"].items():
        b, a = key.split("_minus_")
        out += [f"### {b} against {a} (paired, 90% interval by whole-race bootstrap)", "",
                _table(["figure", a, b, f"{b} minus {a}", "90% low", "90% high"],
                       [[label[k], p[k][a], p[k][b], p[k]["difference"], p[k]["ci90"][0], p[k]["ci90"][1]] for k in PAIRED]),
                "", f"{p['runners']:,} runners, {p['races']:,} races; {p['races_one_winner']:,} with one winner; "
                f"{p['races_in_the_blend']:,} in the blend (every year after the first).", ""]

    def rows(cells):
        head = ["", "runners", "races"] + [f"{n} weighted" for n in names] + [f"{n} unweighted" for n in names] + [f"{names[-1]} bias"]
        return head, [[str(k), c["runners"], c["races"]] + [c[f"mae_w_{n}"] for n in names] + [c[f"mae_{n}"] for n in names]
                      + [c[f"bias_{names[-1]}"]] for k, c in cells.items()]
    for title, key in (("By BSP band", "by_band"), ("By field size", "by_field"), ("By year", "by_year")):
        out += [f"### {title}", "", _table(*rows(rep[key])), ""]
    tracks = dict(sorted(rep["by_track"].items(), key=lambda kv: -kv[1]["runners"]))
    out += [f"### By track ({TRACK_MIN:,}+ compared runners, largest first; the name is the last file's)", "",
            _table(*rows(tracks)), ""]
    left = rep["baseline_rows_left_out"]
    out += ["### Baseline rows not compared, by reason", "",
            _table(["reason", "rows"], [[k, v] for k, v in left["by_reason"].items()]), ""]
    return "\n".join(out)


def _get_oos(store, where: str) -> pd.DataFrame | None:
    return pd.read_parquet(where) if Path(where).exists() else (store.get_parquet(where) if store is not None else None)


def main_compare(a, out: Path) -> int:
    rep = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "ledger_tag": a.tag,
           "seen_before": "test years 2018-2026 were read by us-bsp-model-1202, us-lay-bsp-1204 and us-scorecard-1204"}
    from sources.common import Store
    store = Store()
    wanted = {"stored": OOS_KEY if a.oos == "s3" else a.oos, "new": a.new}
    if a.control:
        wanted = {"stored": wanted["stored"], "control": a.control, "new": a.new}
    files = {}
    for n, where in wanted.items():
        f = _get_oos(store, where)
        if f is None or MODEL not in f:
            rep["error"] = f"no data found: {where} is missing or holds no {MODEL} column"
            (out / "us_compare.json").write_text(json.dumps(rep, indent=1, default=str))
            print(json.dumps(rep, indent=1, default=str))
            return 1
        files[n] = f
    rep["sources"] = wanted
    rep["gate"] = gate(files["stored"], a.expect or None)
    if not rep["gate"]["ok"]:
        rep["stopped"] = (f"the stored baseline gives a pooled MAE of {rep['gate']['mae_log_pooled']:.4f}, not "
                          f"{a.expect:.4f}: it is not the file the ledger read, nothing is compared")
        (out / "us_compare.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 1
    rep["compare"] = compare(files)
    (out / "us_compare.json").write_text(json.dumps(rep, indent=1, default=str))
    if "paired" in rep["compare"]:
        (out / "us_compare.md").write_text(compare_markdown(rep["compare"], list(files)))
    print(json.dumps(rep, indent=1, default=str))
    return 0 if "paired" in rep["compare"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oos", default="s3", help=f"'s3' (sources/{OOS_KEY}) or a local parquet")
    ap.add_argument("--targets", default="s3", help=f"'s3' (sources/{config.TARGETS_KEY}) or a local parquet")
    ap.add_argument("--expect", type=float, default=EXPECTED_MAE, help="the pooled MAE the file must give (0: no gate)")
    ap.add_argument("--out", default="out", help="a local folder for us_scorecard.json and us_scorecard.md")
    ap.add_argument("--compare", action="store_true",
                    help="set --new (and --control) beside the stored baseline (--oos) on the rows they share")
    ap.add_argument("--new", help="--compare: the new run's stored prices (a key under sources/, or a local parquet)")
    ap.add_argument("--control", help="--compare: a refit with no change, as the noise bar (a key or a local parquet)")
    ap.add_argument("--tag", default="us-bsp-model-tb-1205", help="--compare: the ledger tag written into the report")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.compare:
        if not a.new:
            ap.error("--compare needs --new")
        return main_compare(a, out)
    rep = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "ledger_tag": "us-scorecard-1204",
           "seen_before": "test years 2018-2026 were read by us-bsp-model-1202 and us-lay-bsp-1204: descriptive only"}
    store = None
    if "s3" in (a.oos, a.targets):
        from sources.common import Store
        store = Store()
    oos = store.get_parquet(OOS_KEY) if a.oos == "s3" else pd.read_parquet(a.oos)
    if oos is None or MODEL not in oos:
        rep["error"] = f"no data found: {OOS_KEY} is missing or holds no {MODEL} column"
        (out / "us_scorecard.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 1
    rep["source"] = store.where(OOS_KEY) if a.oos == "s3" else a.oos
    rep["oos_columns"] = list(oos.columns)
    if store is not None:
        raw = store.get(REPORT_KEY)
        if raw:                                    # the report written beside the stored prices, by the same run
            m = json.loads(raw)
            rep["stored_model_report"] = {"built_at": m.get("built_at"), "targets_rows": m.get("targets_rows"),
                                          "targets_dates": m.get("targets_dates"),
                                          "pooled": (m.get("score_m0") or {}).get("pooled")}
    rep["gate"] = gate(oos, a.expect or None)
    if not rep["gate"]["ok"]:
        rep["stopped"] = (f"the stored file gives a pooled MAE of {rep['gate']['mae_log_pooled']:.4f}, not "
                          f"{a.expect:.4f} (difference {rep['gate']['difference']:+.6f}): no table is read")
        (out / "us_scorecard.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 1
    targets = store.get_parquet(config.TARGETS_KEY) if a.targets == "s3" else pd.read_parquet(a.targets)
    if targets is None:
        rep["error"] = f"no data found: {config.TARGETS_KEY}"
        (out / "us_scorecard.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 1
    rep["targets"] = {"rows": int(len(targets)), "rows_with_bsp": int((targets["bsp"] > 1).sum()),
                      "dates": [str(targets["meeting_date"].min()), str(targets["meeting_date"].max())]}
    d, rep["join"] = prepare(oos, targets)
    rep["scorecard"] = scorecard(d)
    (out / "us_scorecard.json").write_text(json.dumps(rep, indent=1, default=str))
    (out / "us_scorecard.md").write_text(markdown(rep))
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
