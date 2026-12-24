"""The Tom US Model, version 2: the rating, the morning line and the people beside a pruned Tom.

US review of 24 Dec 2026 (reports/us_model_tourney_review_1224.md); the owner, 24 Dec 2026: "add all suggested
improvements". Registered as us-tom-model-v2-1224 in reports/research_ledger.jsonl before any fit on the real table.

WHAT IT IS NOT. A forecast of the BSP and the winner from pre-off information. On the review's figures nothing here
adds to the BSP, so no rule, stake or order route is in this module; a rule on it is a new registration.

WHAT CHANGED FROM VERSION 1 (us/tom_model.py), each from a finding of the review:

  features    KEEP_M0 of M0's 58 and KEEP of the batch 1-2 columns, plus three new blocks (us/blocks/rating.py, card.py,
              people.py). Out: every column empty on live days since 17 Jul 2026 (US_Data's own block, owners, finishing
              positions, short turnaround), repeats, unshrunk totals, and M0's ``field``, which counts runners with a
              BSP and is known only after the off (cd_field replaces it)
  codes       track and race type are categories, not numbers on a scale
  members     lgb_logit and lgb_xent. lgb_win took a weight of zero in version 1
  rounds      chosen on the last INNER_MONTHS of each fold's own fit window (early stopping on the race cross-entropy
              against the BSP chance), then refitted on the whole window. Version 1 fixed 400
  leaves      31 or 63, chosen the same way, once, on the first fold's inner window
  curve       one power on the pooled chance, by conditional logit on earlier folds, for the isotonic step that
              under-called the tail
  fit rows    from FIT_FROM: earlier rows feed the horses' histories only

The last speed figure is not here: HRN's stored pages carry it from 18 Nov 2026 only. It is in us/tom_plus.py.

TASKS

  fit     the walk-forward over version 1's own folds, scored against its stored out-of-sample prices on the same
          runners; the ablation on the last two folds; the frozen fit. Nothing dated on or after the lockbox start is read
  count   forward races held so far that version 1 and version 2 can both price: counts only
  score   the registered forward read, once, at N_RACES

    python -m us.tom_v2 --task fit --read-tag us-tom-model-v2-1224 --store-prefix us/tom_model/v2_1224 --out out/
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

from us import folds as F
from us import tom_model as T

log = logging.getLogger(__name__)

TAG = "us-tom-model-v2-1224"
KEYS = T.KEYS
STORE_PREFIX = "us/tom_model/v2_1224"
V1_OOS = "us/tom_model/1209/tom_oos.parquet"
V1_FORECASTS = "us/tom_paper/forecasts"
OLD_BLOCKS = "us/blocks/batch12_1208"
NEW_BLOCKS = "us/blocks/v2_1224"
FIT_FROM = "2018-01-01"
SCORE_FROM = "2026-12-26"                      # the first day after the registration's own day that no one has seen
N_RACES = 1600
MEMBERS = ("lgb_logit", "lgb_xent")
MAX_ROUNDS, STOP_AFTER, INNER_MONTHS = 1000, 50, 3
LEAVES = (31, 63)
CATEGORIES = ("track_code", "family_code", "last_family_code")
KEEP_M0 = ("distance_m", "race_no", "track_code", "family_code", "last_family_code", "first_starter", "h_n", "c_h_n",
           "h_days", "h_prev_days", "h_last_won", "h_wmean3_lp", "c_h_wmean3_lp", "r_h_wmean3_lp", "h_best5_lp",
           "c_h_best5_lp", "h_wr", "c_h_wr", "dist_change", "h_dist_runs", "race_first_starters")
KEEP = {"class": ("cl_purse", "cl_purse_last", "cl_claim", "cl_claim_last", "cl_family", "cl_family_move", "cl_ae_up"),
        "connections": ("cn_tr_ae30", "cn_jk_ae30", "cn_tj_ae365", "cn_trk_ae365", "cn_tr_n30", "cn_tr_change"),
        "form": ("fw_plc_w5", "fw_ae_w5"),
        "intent": ("it_layoff", "it_second_up", "it_class_drop", "it_surface_switch", "it_debut", "it_ae_sum"),
        "pedigree": ("pd_sire_ae", "pd_sire_debut_ae", "pd_sire_runs", "pd_dam_ae", "pd_age")}
NEW = ("rating", "card", "people")


def block_columns() -> dict[str, list[str]]:
    """Every block column the model reads, by block."""
    from us import feature_cache as FC
    out = {b: list(c) for b, c in KEEP.items()}
    for b in NEW:
        out[b] = list(FC.load_block(b).COLUMNS)
    return out


def features() -> list[str]:
    return list(KEEP_M0) + [c for cols in block_columns().values() for c in cols]


# ------------------------------------------------------------------------------------------------------ the members

def _race_loss(races: np.ndarray, p_norm: np.ndarray, member: str):
    """LightGBM's feval: the mean race cross-entropy -sum p_norm log p of the member's chance over ``races``."""
    g = pd.factorize(races)[0]
    G = int(g.max()) + 1

    def feval(raw, _):
        z = -np.asarray(raw, float) if member == "lgb_xent" else -np.log1p(np.exp(-np.asarray(raw, float)))
        top = np.full(G, -np.inf)
        np.maximum.at(top, g, z)
        lse = np.log(np.bincount(g, np.exp(z - top[g]), G)) + top
        return "race_xent", -float((p_norm * (z - lse[g])).sum()) / G, False
    return feval


def train(member: str, tr: pd.DataFrame, feats: list[str], rounds: int, leaves: int, valid: pd.DataFrame | None = None,
          override: dict | None = None):
    """One member on ``tr``. With ``valid``, early stopping on its race cross-entropy."""
    import lightgbm as lgb

    from au.model import _logit
    p = T._params(member, {"num_leaves": leaves, "metric": "None", **(override or {})})
    cats = [c for c in CATEGORIES if c in feats]

    def data(d, ref=None):
        X = d[feats].astype("float32")
        X[cats] = X[cats].fillna(-1).astype("int32") if cats else X[cats]
        y = _logit(d["p_norm"].to_numpy()) if member == "lgb_logit" else d["p_norm"].to_numpy()
        return lgb.Dataset(X, y, reference=ref, categorical_feature=cats, free_raw_data=False)

    ds = data(tr)
    if member == "lgb_xent":
        from model.bfsp_model import RaceIndex, race_xent_objective
        ds.race_index = RaceIndex(tr["market_id"].to_numpy())
        p["objective"] = race_xent_objective
    if valid is None:
        return lgb.train(p, ds, num_boost_round=rounds)
    return lgb.train(p, ds, num_boost_round=rounds, valid_sets=[data(valid, ds)],
                     feval=_race_loss(valid["market_id"].to_numpy(), valid["p_norm"].to_numpy(float), member),
                     callbacks=[lgb.early_stopping(STOP_AFTER, verbose=False)])


def chance(member: str, booster, te: pd.DataFrame, feats: list[str]) -> np.ndarray:
    X = te[feats].astype("float32")
    cats = [c for c in CATEGORIES if c in feats]
    if cats:
        X[cats] = X[cats].fillna(-1).astype("int32")
    raw = np.asarray(booster.predict(X), float)
    if member == "lgb_xent":
        return T._softmax_within(te["market_id"], -raw)
    return T.norm_within(te["market_id"], 1.0 / (1.0 + np.exp(-raw)))


def inner_split(tr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The fit window's last INNER_MONTHS as the validation rows, a day purged between."""
    d = F._days(tr["meeting_date"])
    cut = d.max() - pd.DateOffset(months=INNER_MONTHS)
    return tr[d < cut], tr[d > cut]


def choose(member: str, tr: pd.DataFrame, feats: list[str], leaves, max_rounds: int, override=None) -> dict:
    """The rounds (and, of several, the leaves) with the lowest race cross-entropy on the inner window."""
    fit, val = inner_split(tr)
    if fit.empty or val.empty:
        raise ValueError("no inner window to choose the rounds on")
    tried = []
    for lv in leaves:
        b = train(member, fit, feats, max_rounds, lv, val, override)
        tried.append({"leaves": int(lv), "rounds": max(int(b.best_iteration), 1),
                      "inner_race_xent": round(float(b.best_score["valid_0"]["race_xent"]), 6)})
    best = min(tried, key=lambda x: x["inner_race_xent"])
    return {**best, "tried": tried, "inner_from": str(val["meeting_date"].min()), "inner_rows": int(len(val))}


# ------------------------------------------------------------------------------------------------------- the stages

def fit_power(prev: pd.DataFrame, col: str = "p_ens") -> float:
    """The power b of p^b (renormalised in the race) that best fits the winners of ``prev``; 1 below MIN_STAGE_RACES."""
    from us import benter
    r = T.logit_races(prev, [col]) if len(prev) else prev
    if not len(r) or r["market_id"].nunique() < T.MIN_STAGE_RACES:
        return 1.0
    return float(benter.fit(r.rename(columns={col: "p_model"}), ["p_model"])["coef"][0])


def powered(frame: pd.DataFrame, b: float, col: str = "p_ens") -> np.ndarray:
    return T._softmax_within(frame["market_id"], b * np.log(np.clip(frame[col].to_numpy(float), T.P_FLOOR, None)))


def walk_forward(d: pd.DataFrame, feats: list[str], folds: list[F.Fold], lockbox_start: str = T.LOCKBOX_START,
                 max_rounds: int = MAX_ROUNDS, leaves=LEAVES, override: dict | None = None,
                 fit_from: str = FIT_FROM) -> tuple[pd.DataFrame, list[dict]]:
    """Each fold: rounds chosen inside its fit window, members refitted on all of it, the test window priced; the pool
    weights and the power from earlier folds' out-of-sample rows only. The first fold is the warm-up, not scored."""
    F.lockbox_guard(d, lockbox_start)
    d = d[d["p_norm"].notna()]
    day = F._days(d["meeting_date"])
    chosen: dict = {}
    out, rep = [], []
    for k, f in enumerate(folds):
        if pd.Timestamp(f.test_to) >= pd.Timestamp(lockbox_start):
            raise F.LockboxError(f"fold {f.name} tests to {f.test_to}, on or after the lockbox start")
        tr = d[(f.fit_mask(d["meeting_date"]) & (day >= pd.Timestamp(fit_from))).to_numpy()]
        te = d[f.test_mask(d["meeting_date"]).to_numpy()].copy()
        info = {}
        for m in MEMBERS:
            lv = leaves if k == 0 else (chosen[m],)
            info[m] = choose(m, tr, feats, lv, max_rounds, override)
            chosen[m] = info[m]["leaves"]
            te[f"p_{m}"] = chance(m, train(m, tr, feats, info[m]["rounds"], chosen[m], None, override), te, feats)
        prev = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        w = T.fit_weights(prev, MEMBERS)
        te["p_ens"] = T.pool(te, w)
        b = fit_power(prev.assign(p_ens=T.pool(prev, w))) if len(prev) else 1.0
        te["p_v2"] = powered(te, b)
        te["fold"], te["scored"] = f.name, k >= 1
        out.append(te)
        rep.append({"fold": f.name, "fit_rows": int(len(tr)), "test_rows": int(len(te)), "members": info,
                    "weights": {m: round(v, 4) for m, v in w.items()}, "power": round(b, 4)})
        log.info("fold %s: %d fit rows, %d priced, %s", f.name, len(tr), len(te),
                 {m: (i["leaves"], i["rounds"]) for m, i in info.items()})
    return pd.concat(out, ignore_index=True), rep


# ------------------------------------------------------------------------------------------------------- the scores

def paired(r: pd.DataFrame, new: str, old: str, by: str = "market_id", n: int = 1000, seed: int = 7) -> dict:
    """Winners' log loss of ``new`` less ``old`` a race, on races both price in full; 90% bootstrap over ``by``."""
    q = T.logit_races(r, [new, old])
    if not len(q):
        return {"races": 0}
    w = q[q["won"] == 1]
    x = pd.DataFrame({"by": w[by].to_numpy(), "d": -np.log(w[new].to_numpy(float)) + np.log(w[old].to_numpy(float))})
    g = x.groupby("by")["d"].agg(["sum", "size"]).to_numpy(float)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(g), (n, len(g)))
    boot = g[ix, 0].sum(1) / g[ix, 1].sum(1)
    lo, hi = np.percentile(boot, [5, 95])
    return {"races": int(len(w)), "new": round(float(-np.log(w[new]).mean()), 5),
            "old": round(float(-np.log(w[old]).mean()), 5), "diff": round(float(x["d"].mean()), 6),
            "ci90": [round(float(lo), 6), round(float(hi), 6)], "bootstrap_over": by}


def weighted_error(r: pd.DataFrame, col: str) -> float:
    """sum p_norm |log p - log p_norm| a race."""
    e = r["p_norm"] * np.abs(np.log(T.norm_within(r["market_id"], r[col])) - np.log(r["p_norm"]))
    return round(float(e.sum() / r["market_id"].nunique()), 5)


def bands(r: pd.DataFrame, col: str) -> list[dict]:
    """Won against expected by the model's own chance: the curve's check, tails included."""
    q = T.logit_races(r, [col])
    b = pd.cut(q[col], [0, .01, .03, .06, .1, .2, .35, .5, 1])
    t = q.groupby(b, observed=True).agg(runners=("won", "size"), won=("won", "sum"), expected=(col, "sum"))
    return [{"band": str(i), "runners": int(x.runners), "won": int(x.won), "expected": round(float(x.expected), 1),
             "a_e": round(float(x.won / x.expected), 3)} for i, x in t.iterrows()]


def score_oos(oos: pd.DataFrame, v1: pd.DataFrame) -> dict:
    """Version 2 against version 1's stored prices on the same runners of the scored folds."""
    j = oos[oos["scored"]].merge(v1[KEYS + ["p_tom_blind"]], on=KEYS, how="left", validate="one_to_one")
    prev = oos.copy()
    gain = []
    for f in j["fold"].unique():
        te = prev[prev["fold"] == f]
        gain.append(T.benter_gain(prev[prev["meeting_date"] < te["meeting_date"].min()], te, "p_v2"))
    g = pd.concat(gain, ignore_index=True)
    out = {"rows": int(len(j)), "rows_with_v1": int(j["p_tom_blind"].notna().sum()),
           "v2_less_v1": paired(j, "p_v2", "p_tom_blind"),
           "by_fold": {f: paired(x, "p_v2", "p_tom_blind") for f, x in j.groupby("fold")},
           "weighted_error": {}, "benter_gain_beside_bsp": None, "bands_v2": bands(j, "p_v2")}
    whole = j[j["p_tom_blind"].notna().groupby(j["market_id"]).transform("all")]
    if len(whole):
        out["weighted_error"] = {"v2": weighted_error(whole, "p_v2"), "v1": weighted_error(whole, "p_tom_blind")}
    if len(g):
        out["benter_gain_beside_bsp"] = {"races": int(len(g)), "delta_logloss_per_race": round(float(g["d_ll"].mean()), 6),
                                         "ci90": T._boot(g, "d_ll")}
    return out


def ablation(d: pd.DataFrame, feats: list[str], folds: list[F.Fold], stages: list[dict], override=None,
             fit_from: str = FIT_FROM) -> dict:
    """Descriptive: lgb_xent alone on the last two folds with one group left out, at the fold's own rounds and leaves."""
    groups = {**{b: list(c) for b, c in block_columns().items()}, "m0": list(KEEP_M0)}
    d = d[d["p_norm"].notna()]
    day = F._days(d["meeting_date"])
    res: dict = {}
    for f, st in list(zip(folds, stages))[-2:]:
        tr = d[(f.fit_mask(d["meeting_date"]) & (day >= pd.Timestamp(fit_from))).to_numpy()]
        te = d[f.test_mask(d["meeting_date"]).to_numpy()].copy()
        m = st["members"]["lgb_xent"]
        for name in ["full", *groups]:
            use = [c for c in feats if name == "full" or c not in groups[name]]
            te[f"a_{name}"] = chance("lgb_xent", train("lgb_xent", tr, use, m["rounds"], m["leaves"], None, override), te, use)
        res[f.name] = {f"less {n}": paired(te, f"a_{n}", "a_full") for n in groups}
    return res


# ----------------------------------------------------------------------------------------------------- the frozen fit

def freeze(d: pd.DataFrame, feats: list[str], oos: pd.DataFrame, stages: list[dict], categories: dict,
           last_day: str = T.FREEZE_LAST_DAY, override=None, max_rounds: int = MAX_ROUNDS, fit_from: str = FIT_FROM) -> dict:
    F.lockbox_guard(d)
    F.lockbox_guard(oos)
    tr = d[d["p_norm"].notna() & (F._days(d["meeting_date"]) >= pd.Timestamp(fit_from))]
    leaves = {m: stages[-1]["members"][m]["leaves"] for m in MEMBERS}
    info = {m: choose(m, tr, feats, (leaves[m],), max_rounds, override) for m in MEMBERS}
    boosters = {m: train(m, tr, feats, info[m]["rounds"], leaves[m], None, override) for m in MEMBERS}
    w = T.fit_weights(oos, MEMBERS)
    b = fit_power(oos.assign(p_ens=T.pool(oos, w)))
    imp = {m: dict(sorted(zip(feats, (x.feature_importance("gain") / max(x.feature_importance("gain").sum(), 1e-9)).round(5)
                              .tolist()), key=lambda t: -t[1])) for m, x in boosters.items()}
    return {"boosters": boosters, "doc": {"tag": TAG, "feats": feats, "members": list(MEMBERS), "weights": w, "power": b,
            "categories": categories, "chosen": info, "importance_gain": imp, "fit_rows": int(len(tr)),
            "fit_dates": [str(tr["meeting_date"].min()), str(tr["meeting_date"].max())], "freeze_last_day": last_day,
            "fitted_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}}


def save(model: dict, folder: Path) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    for m, b in model["boosters"].items():
        b.save_model(str(folder / f"member_{m}.txt"))
    (folder / "tom_v2.json").write_text(json.dumps(model["doc"], indent=1, default=str))
    return sorted(p.name for p in folder.iterdir())


def load(folder: Path) -> dict:
    import lightgbm as lgb
    doc = json.loads((folder / "tom_v2.json").read_text())
    return {"doc": doc, "boosters": {m: lgb.Booster(model_file=str(folder / f"member_{m}.txt")) for m in doc["members"]}}


def price(X: pd.DataFrame, model: dict) -> pd.DataFrame:
    doc = model["doc"]
    out = X[KEYS].reset_index(drop=True).copy()
    X = X.reset_index(drop=True)
    for m, b in model["boosters"].items():
        out[f"p_{m}"] = chance(m, b, X, doc["feats"])
    out["p_ens"] = T.pool(out, doc["weights"])
    out["p_v2"] = powered(out, doc["power"])
    return out


def predict(day: str, starters: pd.DataFrame, model: dict, sources: dict) -> pd.DataFrame:
    """A day priced from pre-off columns only (us.tom_model.features_for_day blanks the rest and drops later rows)."""
    X, _ = T.features_for_day(day, starters, sources, list(block_columns()), model["doc"]["categories"])
    return price(X, model).assign(meeting_date=day)


# ------------------------------------------------------------------------------------------------------------- tasks

def registered(ledger=None) -> tuple[dict, list]:
    from us import benter
    reg, results = benter.registration(TAG, ledger or benter.LEDGER)
    if reg is None:
        raise SystemExit(f"{TAG}: not registered in the ledger: nothing runs before the registration")
    spec, mine = reg.get("spec") or {}, code_spec()
    off = sorted(k for k in mine if json.dumps(spec.get(k), sort_keys=True) != json.dumps(mine[k], sort_keys=True))
    if off:
        raise SystemExit(f"{TAG}: the code is not the registered spec on {off}: nothing runs")
    return reg, results


def code_spec() -> dict:
    return {"features": features(), "members": list(MEMBERS), "categories": list(CATEGORIES), "fit_from": FIT_FROM,
            "max_rounds": MAX_ROUNDS, "stop_after": STOP_AFTER, "inner_months": INNER_MONTHS, "leaves": list(LEAVES),
            "test_from": "2024-01", "test_to": T.FREEZE_LAST_DAY[:7], "fold_months": 6, "lockbox_start": T.LOCKBOX_START,
            "freeze_last_day": T.FREEZE_LAST_DAY, "score_from": SCORE_FROM, "n_races": N_RACES,
            "v1_oos": V1_OOS, "v1_forecasts": V1_FORECASTS}


def matrix(starters: pd.DataFrame, read) -> tuple[pd.DataFrame, dict, dict]:
    """M0's features and the block columns on the rows with a BSP. ``read(prefix, block)`` gives a block's export."""
    d, _, info = T.m0_matrix(starters)
    cover = {}
    for b, cols in block_columns().items():
        x = read(NEW_BLOCKS if b in NEW else OLD_BLOCKS, b)
        n = len(d)
        d = d.merge(x[KEYS + cols], on=KEYS, how="left", validate="one_to_one")
        if len(d) != n:
            raise AssertionError(f"{b}: the join changed the row count")
        late = d["meeting_date"].astype(str) >= "2026-07-17"
        cover.update({c: {"all": round(float(d[c].notna().mean()), 4), "from_2026_07_17": round(float(d.loc[late, c].notna().mean()), 4)}
                      for c in cols})
    return d, info["categories"], cover


def _sources(items) -> dict:
    from us import feature_cache as FC
    out = {}
    for item in items:
        name, _, arg = item.partition("=")
        out[name] = FC.SOURCES[name]["load"](arg)
    return out


def forward_rows(store, starters: pd.DataFrame, model: dict | None, sources: dict, counting: bool) -> pd.DataFrame:
    """Races from SCORE_FROM on which version 1's stored forecast holds every runner with a BSP; with a model, version
    2's price beside it, both over the runners that ran."""
    st = starters[(F._days(starters["meeting_date"]) >= pd.Timestamp(SCORE_FROM)) & (starters["bsp"] > 1)]
    out = []
    for day in sorted(st["meeting_date"].astype(str).str[:10].unique()):
        raw = store.get(f"{V1_FORECASTS}/{day}.parquet")
        if raw is None:
            continue
        import io
        v1 = pd.read_parquet(io.BytesIO(raw))[KEYS + ["p_tom_blind"]].drop_duplicates(KEYS)
        r = st[st["meeting_date"].astype(str).str[:10] == day][KEYS + ["meeting_date", "won", "bsp"]].copy()
        for x in (r, v1):
            x["market_id"] = x["market_id"].astype(str).str.replace(r"^1\.", "", regex=True)
            x["selection_id"] = x["selection_id"].astype("int64")
        r = r.merge(v1, on=KEYS, how="left")
        if not counting:
            p = predict(day, starters, model, sources)[KEYS + ["p_v2"]]
            p["market_id"] = p["market_id"].astype(str).str.replace(r"^1\.", "", regex=True)
            p["selection_id"] = p["selection_id"].astype("int64")
            r = r.merge(p, on=KEYS, how="left")
        out.append(r)
    r = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=KEYS + ["meeting_date", "won", "bsp", "p_tom_blind"])
    m = r["market_id"]
    ok = r["p_tom_blind"].notna().groupby(m).transform("all") & ((r["won"] == 1).groupby(m).transform("sum") == 1)
    ok &= r["selection_id"].groupby(m).transform("size") >= 2
    return r[ok.astype(bool)].reset_index(drop=True)


def main(argv=None) -> int:
    from us import benter
    from us import feature_cache as FC
    from us import starters as S
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", choices=["fit", "count", "score"], required=True)
    ap.add_argument("--read-tag", default="", help="fit and score: the registered tag, typed in full")
    ap.add_argument("--source", action="append", default=[], help="name=s3|path: block sources (score)")
    ap.add_argument("--store-prefix", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    reg, results = registered()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store = T._store()
    rep: dict = {"tag": TAG, "task": a.task, "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "registered_when": reg.get("when")}
    if a.task in ("fit", "score"):
        if a.read_tag != TAG:
            raise SystemExit(f"--read-tag {TAG} is needed for {a.task}")
        benter.read_guard()
    if a.task == "fit":
        if store.get(f"{STORE_PREFIX}/model/tom_v2.json") is not None:
            raise SystemExit(f"{STORE_PREFIX}/model/tom_v2.json exists: the model is frozen once")
        st, rep["lockbox"] = F.cut_lockbox(FC._parquet("s3", S.STARTERS_KEY))
        d, cats, rep["coverage"] = matrix(st, lambda prefix, b: FC._parquet("s3", f"{prefix}/{b}.parquet"))
        feats = features()
        S.assert_pre_off([c for c in feats if c in S.COLUMN_SPEC])
        cfg = T.TomConfig()
        fl = T.tom_folds(cfg, str(d["meeting_date"].min())[:10])
        rep["folds"] = F.describe(fl)
        oos, rep["stages"] = walk_forward(d, feats, fl)
        rep["scores"] = score_oos(oos, FC._parquet("s3", V1_OOS))
        keep = KEYS + ["meeting_date", "track", "race_no", "horse", "bsp", "won", "p_norm", "fold", "scored",
                       *[f"p_{m}" for m in MEMBERS], "p_ens", "p_v2"]
        oos[keep].to_parquet(out / "tom_v2_oos.parquet", index=False)
        model = freeze(d, feats, oos, rep["stages"], cats)
        rep["frozen"] = {k: v for k, v in model["doc"].items() if k != "categories"}
        rep["files"] = save(model, out / "model")
        (out / "us_tom_v2_fit.json").write_text(json.dumps(rep, indent=1, default=str))
        if a.store_prefix:
            for f in (out / "model").iterdir():
                store.put(f"{a.store_prefix}/model/{f.name}", f.read_bytes())
            store.put_parquet(f"{a.store_prefix}/tom_v2_oos.parquet", oos[keep])
        rep["ablation"] = ablation(d, feats, fl, rep["stages"])          # last: a time-out here loses nothing above
    else:
        starters = FC._parquet("s3", S.STARTERS_KEY)
        n = forward_rows(store, starters, None, {}, counting=True)
        races = n.groupby("meeting_date")["market_id"].nunique().sort_index() if len(n) else pd.Series(dtype=int)
        rep["count"] = {"races": int(races.sum()), "of": N_RACES, "days": {str(k): int(v) for k, v in races.items()}}
        if a.task == "score":
            if any("forward" in (x.get("result") or {}) for x in results):
                raise SystemExit(f"{TAG}: the ledger already holds the forward result: it is read once")
            total = races.cumsum()
            if not len(total) or total.iloc[-1] < N_RACES:
                raise SystemExit(f"not due: {rep['count']['races']} of {N_RACES} races. Nothing was read.")
            last = str(total.index[(total >= N_RACES).to_numpy().argmax()])
            folder = out / "model"
            folder.mkdir(exist_ok=True)
            for name in ["tom_v2.json", *[f"member_{m}.txt" for m in MEMBERS]]:
                folder.joinpath(name).write_bytes(store.get(f"{STORE_PREFIX}/model/{name}"))
            held = starters[starters["meeting_date"].astype(str).str[:10] <= last]
            r = forward_rows(store, held, load(folder), _sources(a.source), counting=False)
            rep["forward"] = {"last_day": last, "v2_less_v1": paired(r, "p_v2", "p_tom_blind", by="meeting_date")}
    text = json.dumps(rep, indent=1, default=str)
    (out / f"us_tom_v2_{a.task}.json").write_text(text)
    if a.task == "fit" and a.store_prefix:
        store.put(f"{a.store_prefix}/us_tom_v2_fit.json", text.encode())
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
