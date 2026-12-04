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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oos", default="s3", help=f"'s3' (sources/{OOS_KEY}) or a local parquet")
    ap.add_argument("--targets", default="s3", help=f"'s3' (sources/{config.TARGETS_KEY}) or a local parquet")
    ap.add_argument("--expect", type=float, default=EXPECTED_MAE, help="the pooled MAE the file must give (0: no gate)")
    ap.add_argument("--out", default="out", help="a local folder for us_scorecard.json and us_scorecard.md")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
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
