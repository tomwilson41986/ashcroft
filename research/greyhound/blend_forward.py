"""The overnight blend, forward and on paper (the owner, 25 Dec 2026: "Build blend paper test"; ledger
greyhound-blend-forward-1225). No Betfair key, no order: a score written before each race, settled at the Betfair SP.

**Which blend.** The night's frozen blend R (greyhound-overnight-lab-1224-holdout) holds a sequence network, block
``rn``, that reads today's BSP share and rank of every runner (seq_residual.py ``Races``: ``card``). The BSP is not
known until the off, so R cannot be scored before a race. This is R without that network: the lab's B,

    pit+full & (pit+ridge+full * pit+net+full)

boosted trees, and beside them the mean of a ridge and a small network, on the live residual's card-safe features and
the 24 point-in-time tables the card is built with (greyhound/stack_model.py), less the 54 columns that failed the
card check. The BSP is only the offset the members are fitted on; no input reads it. On the holdout (1 June to 5
December 2026) B gained 0.00162 a race over the live recipe (90% 0.00109 to 0.00215); R over B was not resolved.

- ``--fit trees --seeds 1-2`` (three jobs) and ``--fit linear``: the members, by residual_lab's own code, on the
  snapshot pit_confirm built (rows, engine columns and tables to 23 December 2026). Each is fitted twice, as ``full``
  is there: early-stopped on the last tenth of the days, then on every day at what the stop chose. Stored once.
- ``--freeze``: the two slopes and the lay cut (the lowest tenth) from the early-stopping days. Never fitted again.
- ``--serve``: the card through the engine as the live lay's serve builds it (sp_offset_forward ``card_frame``), the
  tables as the hourly price run saved them for the very same runners of the race (greyhound/live.py
  ``card_table_columns``). A race whose runners no saved file holds waits for the next serve. A race is written once,
  at least ``LEAD_MIN`` minutes before its off, and never changed.
- ``--settle``: a completed day: each race's winner log-loss under the BSP, the live recipe's served score (the monthly
  refit the live lay bets from, sp_offset_challenger) and the blend's, and each model's lays of its lowest tenth at the
  SP, on the races both served and both had wholly priced. A day either serve calls incomplete is left out and said so.
- ``--read``: every settled day. The gate is read once, at ``READ_DAYS`` days.

    python -m research.greyhound.blend_forward --fit trees --seeds 1-2 --snapshot 51745211161
    python -m research.greyhound.blend_forward --fit linear --snapshot 51745211161
    python -m research.greyhound.blend_forward --freeze --snapshot 51745211161
    python -m research.greyhound.blend_forward --serve [--date 2026-12-27] [--dry-run]
    python -m research.greyhound.blend_forward --settle --days 4 --read --out out/blend
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import pit_confirm as pc
from research.greyhound import residual_lab as lab
from research.greyhound import sp_offset_challenger as ch
from research.greyhound import sp_offset_forward as fw

log = logging.getLogger(__name__)

TAG = "greyhound-blend-forward-1225"
PREFIX = "greyhound/blend_forward"                       # the only keys this module may write
SEEDS = tuple(range(1, 7))                               # the lab's six
RULE = "lay_bottom10"
FIRST_DAY = "2026-12-26"                                 # the fit ends 23 December
READ_DAYS, INTERIM_DAYS = 120, 45                        # the one reading; one look before it, for futility only
RESETTLE_DAYS = 4                                        # a day is settled again this long, then its figures stand
MIN_SHARE = 0.5                                          # of the live recipe's races: a day with fewer is not a whole day
BLANK_MAX = 0.02                                         # columns that hold values in the fit and none on the card
KEY = ["race_id", "dog_id"]
LONG = ("features", "table_columns", "filled")            # the meta's lists, kept out of the printed reports
PARTS = ("trees_1-2", "trees_3-4", "trees_5-6", "linear")
#: the blend's lays on the holdout, a day a row (risk and net of commission): the days pooled for the deflated Sharpe
HOLDOUT_DAILY = Path(__file__).with_name("blend_forward_holdout.csv")
SERVED_COLS = fw.SERVED_COLS + ["trees", "linear"]


def own(store):
    return pc.OnlyUnder(store, PREFIX)


# --------------------------------------------------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------------------------------------------------

def snapshot(store, run: str):
    """The rows, the matrix and the columns' names of pit_confirm's snapshot ``run``, its pit24 arm."""
    st = pc.OnlyUnder(store, pc.run_prefix(run))         # read only here
    raw = st.get(f"{st.prefix}meta.json")
    if not raw:
        raise SystemExit(f"no data found: no snapshot of run {run}")
    meta = json.loads(raw)
    m = st.get_parquet(f"{st.prefix}rows.parquet")
    A, names, source = pc.matrix(st, meta, "pit24", m)
    meta["table_columns"] = [c for c, t in zip(names, source) if t != pc.ENGINE]
    bad = sorted(set(names) & set(pc.DROP_COLUMNS))
    if bad:
        raise SystemExit(f"the snapshot holds columns that failed the card check: {bad[:5]}")
    return A, names, m, meta


def cut_day(day: np.ndarray) -> str:
    """The first early-stopping day: the last tenth of the days, as residual_lab ``split``."""
    days = np.unique(day)
    return str(days[int(len(days) * 0.9)])


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -60, 60)))


def score_ridge(Z: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return Z @ beta.astype(np.float32)


def score_net(Z: np.ndarray, nets: list[dict]) -> np.ndarray:
    """residual_lab ``fit_net``'s networks without torch: a linear term plus one hidden layer, the seeds' mean."""
    return np.mean([(Z @ w["lin.weight"].T + silu(Z @ w["body.1.weight"].T + w["body.1.bias"])
                     @ w["body.4.weight"].T)[:, 0] for w in nets], axis=0)


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def fit_part(store, part: str, run: str) -> dict:
    """One member (or two of the trees' seeds), fitted and stored under ``parts/``; a stored part is not fitted again."""
    st = own(store)
    if part not in PARTS:
        raise SystemExit(f"unknown part {part!r}: {PARTS}")
    held = st.get(f"{PREFIX}/parts/{part}.json")
    if held:
        return {"note": f"{part} already fitted: not fitted again"}
    if st.get(f"{PREFIX}/meta.json"):
        raise SystemExit("the blend is frozen: nothing is fitted again")
    A, names, m, meta = snapshot(store, run)
    day, race = m.day.to_numpy().astype(str), pd.factorize(m.race_id)[0]
    if (day[1:] < day[:-1]).any() or (np.diff(race) < 0).any():
        raise ValueError("rows are not grouped by race in day order")
    cut = cut_day(day)
    k = int(np.searchsorted(day, cut))
    tr, es = slice(0, k), slice(k, len(m))
    won, pos = m.won.to_numpy(float), m.position.to_numpy(float)
    base = np.log(np.clip(m.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    notes = {"part": part, "snapshot": str(run), "engine": meta["hash"], "features": len(names), "rows": len(m),
             "races": int(m.race_id.nunique()), "fit_from": day[0], "fit_to": day[-1], "early_stop_from": cut,
             "names": names, "table_columns": meta["table_columns"]}
    es_race = race[es]
    if part != "linear":
        seeds = tuple(int(x) for x in part.split("_")[1].split("-"))
        knobs = lab.parse_arm("pit+full")
        ms = lab.fit_trees(A[tr], base[tr], won[tr], pos[tr], race[tr], None, A[es], base[es], won[es], pos[es],
                           es_race, knobs, seeds)
        rounds = [int(b.best_iteration or 0) for b in ms]
        f_es = np.sum([b.predict(A[es], raw_score=True, num_iteration=b.best_iteration or None) for b in ms], axis=0)
        del ms
        gc.collect()
        each = [max(1, int(r * 1.1 + 0.5)) for r in rounds]               # greyhound-refit-recipe-1217, as the lab's full
        ms = lab.fit_trees(A, base, won, pos, race, None, A[es], base[es], won[es], pos[es], es_race, knobs, seeds, each)
        st.put(f"{PREFIX}/parts/{part}.models.json", json.dumps([b.model_to_string() for b in ms]).encode())
        st.put(f"{PREFIX}/parts/{part}.npz", _npz(es=f_es))
        notes.update({"seeds": seeds, "rounds": rounds, "rounds_full": each})
    else:
        b, _, tried = lab.fit_ridge(A[tr], base[tr], won[tr], race[tr], None, A[es], base[es], won[es], es_race)
        sd0 = lab.ridge_matrix(A[tr], *lab.groups(race[tr]))[1]
        ridge_es = score_ridge(lab.ridge_matrix(A[es], *lab.groups(es_race), sd0)[0], b)
        lam = min(tried, key=lambda t: t[1])[0]
        use, best, curve = lab.fit_net(A[tr], base[tr], won[tr], race[tr], None, A[es], base[es], won[es], es_race, SEEDS)
        net_es = use(A[es], es_race)
        del use
        gc.collect()
        beta, sd, _ = lab.fit_ridge(A, base, won, race, None, A[es], base[es], won[es], es_race,
                                    tuple(g for g in lab.RIDGE_GRID if g >= lam)[-2:], last=True)
        use, _, _ = lab.fit_net(A, base, won, race, None, None, None, None, es_race, SEEDS, best)
        nets = [{a: v.detach().cpu().numpy() for a, v in n.state_dict().items()} for n in use.nets]
        if not np.allclose(use.sd, sd):
            raise RuntimeError("the ridge and the network do not share their spreads")
        Z = lab.ridge_matrix(A[es], *lab.groups(es_race), sd)[0]
        gap = float(np.abs(score_net(Z, nets) - use(A[es], es_race)).max())
        if gap > 1e-4:
            raise RuntimeError(f"the network scored without torch differs by {gap}")
        st.put(f"{PREFIX}/parts/linear.npz", _npz(ridge_es=ridge_es, net_es=net_es, beta=beta, sd=sd, **{
            f"net{i}:{a}": v for i, n in enumerate(nets) for a, v in n.items()}))
        notes.update({"seeds": SEEDS, "penalty": lam, "penalties": tried, "epochs": best, "curve": curve,
                      "without_torch_gap": gap})
    st.put(f"{PREFIX}/parts/{part}.json", json.dumps(notes, default=str).encode())
    return {a: v for a, v in notes.items() if a not in ("names", "table_columns")}


def freeze(store, run: str) -> dict:
    """The slopes of the two members on the early-stopping days' winners, and the lay cut. Written once."""
    st = own(store)
    if st.get(f"{PREFIX}/meta.json"):
        return {"note": "already frozen: not fitted again", **{k: v for k, v in json.loads(
            st.get(f"{PREFIX}/meta.json")).items() if k not in LONG}}
    notes = {}
    for p in PARTS:
        raw = st.get(f"{PREFIX}/parts/{p}.json")
        if not raw:
            raise SystemExit(f"not frozen: part {p} is not fitted")
        notes[p] = json.loads(raw)
    same = ("snapshot", "engine", "names", "rows", "early_stop_from", "fit_to")
    if any(notes[p][k] != notes[PARTS[0]][k] for p in PARTS for k in same) or notes[PARTS[0]]["snapshot"] != str(run):
        raise SystemExit("not frozen: the parts are not of one snapshot")
    one = notes[PARTS[0]]
    A, names, m, _ = snapshot(store, run)
    day = m.day.to_numpy().astype(str)
    es = day >= one["early_stop_from"]
    # what the card must hold: a column with a value on at least half the early-stopping runners
    filled = [c for j, c in enumerate(names) if np.isfinite(A[es, j]).mean() >= 0.5]
    del A
    e = m[es]
    g = lab.groups(pd.factorize(e.race_id)[0])
    trees = sum(np.load(io.BytesIO(st.get(f"{PREFIX}/parts/{p}.npz")))["es"] for p in PARTS[:3]) / len(SEEDS)
    lin = np.load(io.BytesIO(st.get(f"{PREFIX}/parts/linear.npz")))
    S = np.column_stack([lab.centre(trees, *g), (lab.centre(lin["ridge_es"], *g) + lab.centre(lin["net_es"], *g)) / 2])
    base = np.log(np.clip(e.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    won = e.won.to_numpy(float)
    b = lab.fit_slopes(S, base, won, *g)
    s = S @ b
    loss = lambda z: float(lab.win_nll(z, won, *g).mean())                                                   # noqa: E731
    meta = {"tag": TAG, "blend": "pit+full&(pit+ridge+full*pit+net+full)", "features": names, "table_columns": one["table_columns"],
            "filled": filled,
            "slopes": [float(x) for x in b], "cuts": {RULE: float(np.quantile(s, lab.LAY_SHARE))},
            **{k: one[k] for k in ("snapshot", "engine", "rows", "races", "fit_from", "fit_to", "early_stop_from")},
            "early_stop_gain_over_bsp_in_sample": loss(base) - loss(base + s), "first_forward_day": FIRST_DAY,
            "parts": {p: {k: v for k, v in notes[p].items() if k not in ("names", "table_columns")} for p in PARTS},
            "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if not all(np.isfinite(meta["slopes"])) or min(meta["slopes"]) <= 0:
        raise SystemExit(f"not frozen: slopes {meta['slopes']}")
    st.put(f"{PREFIX}/meta.json", json.dumps(meta, indent=1, default=str).encode())
    return {k: v for k, v in meta.items() if k not in LONG}


def load(store) -> dict | None:
    """The frozen blend: its meta, the trees and the linear members' arrays."""
    import lightgbm as lgb
    raw = store.get(f"{PREFIX}/meta.json")
    if not raw:
        return None
    trees = [lgb.Booster(model_str=t) for p in PARTS[:3] for t in json.loads(store.get(f"{PREFIX}/parts/{p}.models.json"))]
    z = np.load(io.BytesIO(store.get(f"{PREFIX}/parts/linear.npz")))
    nets = [{k.split(":", 1)[1]: z[k] for k in z.files if k.startswith(f"net{i}:")} for i in range(len(SEEDS))]
    if len(trees) != len(SEEDS) or not all(nets):
        raise SystemExit("the frozen blend is not whole")
    return {"meta": json.loads(raw), "trees": trees, "beta": z["beta"], "sd": z["sd"], "nets": nets}


def score(model: dict, X: np.ndarray, race: np.ndarray) -> pd.DataFrame:
    """The members' race-centred scores and the blend's (``s``); ``X`` in the frozen features' order, by race."""
    g = lab.groups(race)
    t = lab.centre(np.mean([b.predict(X, raw_score=True) for b in model["trees"]], axis=0), *g)
    Z = lab.ridge_matrix(X, *g, model["sd"])[0]
    n = (lab.centre(score_ridge(Z, model["beta"]), *g) + lab.centre(score_net(Z, model["nets"]), *g)) / 2
    a, b = model["meta"]["slopes"]
    return pd.DataFrame({"trees": t, "linear": n, "s": a * t + b * n})


# --------------------------------------------------------------------------------------------------------------------
# Serve
# --------------------------------------------------------------------------------------------------------------------

def saved_tables(store, day: date, before: datetime | None = None) -> list[tuple[str, str]]:
    """(key, when written) of the day's saved card tables, the newest first; ``before``: those written by then."""
    from greyhound.live import CARD_TABLES_PREFIX
    from research.greyhound.pit_card_check import written_times
    got = written_times(store, f"{CARD_TABLES_PREFIX}/{day:%Y-%m-%d}/")
    keys = sorted(((at, k) for k, (at, _) in got.items() if k.endswith(".parquet")
                   and (before is None or at <= before)), reverse=True)
    return [(k, at.strftime("%Y-%m-%dT%H:%M:%SZ")) for at, k in keys]


def with_tables(card: pd.DataFrame, files, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """The card's rows with the tables' columns, a race at a time from the newest file that holds exactly its runners
    (the tables read the whole race). ``files``: an iterable of (name, frame). Races no file holds are left out."""
    key = lambda f: list(zip(pd.to_numeric(f.race_id).astype("int64"), pd.to_numeric(f.dog_id).astype("int64")))  # noqa: E731
    want = {}
    for r, d in key(card):
        want.setdefault(r, set()).add(d)
    left, parts, used, short = set(want), [], {}, []
    for name, f in files:
        if not left:
            break
        lost = [c for c in cols if c not in f.columns]
        if lost:
            short.append(f"{name} lacks {len(lost)}: {lost[:5]}")
            continue
        k = key(f)
        if len(set(k)) != len(k):
            log.warning("%s holds a runner twice: not read", name)
            continue
        have = {}
        for r, d in k:
            have.setdefault(r, set()).add(d)
        ok = {r for r in left if have.get(r) == want[r]}
        if ok:
            rid = pd.to_numeric(f.race_id).astype("int64")
            parts.append(f.loc[rid.isin(ok).to_numpy(), KEY + cols].assign(race_id=rid[rid.isin(ok)],
                                                                           dog_id=pd.to_numeric(f.dog_id).astype("int64")))
            used[name] = len(ok)
            left -= ok
    if short and not used:
        raise SystemExit(f"not served: the saved tables no longer hold the blend's columns ({short[0]})")
    c = card.assign(race_id=pd.to_numeric(card.race_id).astype("int64"), dog_id=pd.to_numeric(card.dog_id).astype("int64"))
    c = c.drop(columns=[x for x in cols if x in c.columns])
    out = c[~c.race_id.isin(left)]
    out = out.merge(pd.concat(parts, ignore_index=True), on=KEY, how="left", validate="1:1") if parts else \
        out.reindex(columns=[*out.columns, *cols])
    return out, {"files": used, "races_waiting_for_tables": len(left)}


def blank_columns(X: np.ndarray, names: list[str], filled: list[str]) -> list[str]:
    some = np.isfinite(X).any(axis=0)
    want = set(filled)
    return [c for j, c in enumerate(names) if c in want and not some[j]]


def changed_code(store, meta: dict) -> list[str]:
    """What is no longer the code the fit's inputs were built with: the engine, and each table the blend reads. A day
    served so is counted and named, and the reading is given without such days as well."""
    from greyhound import fastloop as fl
    from greyhound import pit
    raw = store.get(f"{pc.run_prefix(meta['snapshot'])}/meta.json")
    if not raw:
        return ["not known: the fit's snapshot is gone"]
    snap, mine = json.loads(raw), set(meta["table_columns"])
    out = [] if fl.code_hash() == meta["engine"] else ["engine"]
    for t, cols in snap["pit_columns"].items():
        if mine & set(cols):
            try:
                same = pit.code_hash(t) == snap["pit_tables"][t]["hash"]
            except Exception:                            # the table's module is gone
                same = False
            out += [] if same else [t]
    return out


def serve(store, day: date, now: datetime | None = None, dry: bool = False, card=None, files=None,
          wait_min: float = 0) -> dict:
    """``dry``: a rehearsal, written to ``served_dry/`` and never read by the settlement of the test. ``now``: the time
    a rehearsal stands at (tables saved later are not read; the card itself is the day's last). ``wait_min``: how long
    to wait, once the card is built, for the day's first saved tables. ``card`` and ``files`` stand in for the store's
    in tests."""
    from greyhound import fastloop as fl
    ds, st = f"{day:%Y-%m-%d}", own(store)
    folder = "served_dry" if dry else "served"
    if ds < FIRST_DAY and not dry:
        return {"day": ds, "note": f"before the first forward day ({FIRST_DAY}): not served"}
    model = load(store)
    if model is None:
        return {"day": ds, "note": "no frozen blend stored: not served"}
    meta, names = model["meta"], model["meta"]["features"]
    missed: list = []
    if card is None:
        with ch.gbgb_outage_tolerant(ch.Overlay(store)) as (guarded, missed):
            card = fw.card_frame(guarded, day)
    if card is None or not len(card):
        return {"day": ds, "note": "no data found: no greyhound catalogue or no GB win markets on the card"}
    dup = card.duplicated(KEY, keep=False).groupby(card.race_id).transform("any") | card.dog_id.isna().groupby(
        card.race_id).transform("any")
    unmatched = int(card.race_id[dup].nunique())
    c = card[~dup.to_numpy()]
    c = c[c.groupby("race_id").race_id.transform("size") >= fw.MIN_FIELD]
    tables = list(meta["table_columns"])
    lost = [f for f in names if f not in c.columns and f not in set(tables)]
    if lost:
        raise SystemExit(f"the frozen blend reads features this build no longer makes: {lost[:10]}")
    if files is None:
        until = time.monotonic() + 60 * wait_min
        while not saved_tables(store, day, now) and time.monotonic() < until:
            time.sleep(60)
        files = ((f"{k.rsplit('/', 1)[1]} ({at})", store.get_parquet(k)) for k, at in saved_tables(store, day, now))
    c, how = with_tables(c, files, tables)
    info = {"day": ds, "dry": dry, "card_races": int(card.race_id.nunique()), "races_with_a_dog_unmatched": unmatched, **how}
    if not len(c):
        return {**info, "note": "no race's tables are saved yet: the next serve reads them"}
    now = now or datetime.now(timezone.utc)              # after the build and the wait: the lead is to the write
    c = c.sort_values(["race_id", "trap"], kind="stable").reset_index(drop=True)
    X = c[names].to_numpy(np.float32, na_value=np.nan)
    blank = blank_columns(X, names, meta["filled"])
    if len(blank) > BLANK_MAX * len(meta["filled"]) and c.race_id.nunique() >= 10:
        raise SystemExit(f"not served: {len(blank)} columns the fit read are empty on the whole card: {blank[:12]}")
    s = score(model, X, pd.factorize(c.race_id)[0])
    if not np.isfinite(s.to_numpy()).all():
        raise SystemExit("not served: a score is not a number")
    off = pd.to_datetime(c.race_date.astype(str) + " " + c.race_time.astype(str), errors="coerce") \
        .dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    new = c.drop(columns=[x for x in s.columns if x in c.columns]).join(s).assign(
        day=ds, off_utc=off.dt.strftime("%Y-%m-%dT%H:%M:%SZ"), served_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        code_hash=fl.code_hash())[SERVED_COLS]
    raw = st.get(f"{PREFIX}/{folder}/{ds}.csv")
    old = _csv(raw) if raw else None
    out = fw.first_serve_wins(old, new, now)
    st.put(f"{PREFIX}/{folder}/{ds}.csv", out.to_csv(index=False).encode())
    h = json.loads(st.get(f"{PREFIX}/{folder}/{ds}.health.json") or b"{}")
    health = ch.serve_health(missed, meta["fit_to"][:7], day)
    code = list(dict.fromkeys([*h.get("changed_code", []), *changed_code(store, meta)]))
    doc = {"day": ds, "changed_code": code, "serve_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "complete": bool(h.get("complete", True)) and health["complete"],
           "why": list(dict.fromkeys([*h.get("why", []), *health["why"]])), "blank_columns": blank}
    st.put(f"{PREFIX}/{folder}/{ds}.health.json", json.dumps(doc, indent=1).encode())
    return {**info, "races_served_before": 0 if old is None else int(old.race_id.nunique()),
            "races_served": int(out.race_id.nunique()), "runners_served": int(len(out)),
            "lays": int((out.s <= meta["cuts"][RULE]).sum()), "complete": doc["complete"], "why": doc["why"],
            "blank_columns": blank, "s_spread": [round(float(out.s.quantile(q)), 4) for q in (0.02, 0.1, 0.5, 0.9, 0.98)]
            if len(out) else None, "code_changed_since_the_fit": code}


def _csv(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), dtype={"market_id": str, "race_id": str})


# --------------------------------------------------------------------------------------------------------------------
# Settle
# --------------------------------------------------------------------------------------------------------------------

def settle_races(blend: pd.DataFrame, live: pd.DataFrame, close: pd.DataFrame, cut_blend: float, cut_live: float,
                 comm: float) -> tuple[pd.DataFrame, dict]:
    """One row a race both models served on the same runners, those runners being all that ran (a dog in the book with an
    SP that was not served, a reserve let in, takes the race out whoever won), all priced: the winner's
    log-loss under the BSP, the live recipe and the blend, and each model's lays (risk, net of commission)."""
    from research.greyhound.sp_harness import settle as settle_bets
    ident = ["market_id", "selection_id"]
    fix = lambda f: f.assign(market_id=f.market_id.astype(str), selection_id=pd.to_numeric(f.selection_id,       # noqa: E731
                                                                                             errors="coerce"))
    b, v = fix(blend), fix(live)[ident + ["s"]].rename(columns={"s": "s_live"})
    book = fix(close)
    j = b.merge(v, on=ident, how="left").merge(book[ident + ["bsp", "won"]], on=ident, how="left")
    if len(j) != len(b):
        raise SystemExit("no settlement: a runner is matched twice")
    j["bsp"], j["won"] = pd.to_numeric(j.bsp, errors="coerce"), pd.to_numeric(j.won, errors="coerce")
    n_live = fix(live).groupby("market_id").size()
    by = lambda x: x.groupby(j.race_id).transform("all")                                                      # noqa: E731
    both = by(j.s_live.notna()) & (j.groupby("race_id").s.transform("size") == j.market_id.map(n_live).fillna(-1))
    ran = book[pd.to_numeric(book.bsp, errors="coerce") > 1].groupby("market_id").size()
    extra = j.market_id.map(ran).fillna(0) > j.groupby("race_id").s.transform("size")
    priced = by((j.bsp > 1) & j.won.notna()) & ~extra & (j.won.fillna(0).groupby(j.race_id).transform("sum") > 0)
    counts = {"races_blend": int(j.race_id.nunique()), "races_live": int(live.race_id.nunique()),
              "races_both_same_runners": int(j.race_id[both].nunique()),
              "races_with_an_unserved_runner": int(j.race_id[both & extra].nunique()), "races_paired": int(j.race_id[both & priced].nunique())}
    x = j[(both & priced).to_numpy()].sort_values(["race_id", "trap"], kind="stable").reset_index(drop=True)
    cols = ["day", "race_id", "nll_bsp", "nll_live", "nll_blend", "live_risk", "live_net", "blend_risk", "blend_net"]
    if not len(x):
        return pd.DataFrame(columns=cols), counts
    g = lab.groups(pd.factorize(x.race_id)[0])
    q = 1 / x.bsp.to_numpy(float)
    base = np.log(q / np.repeat(np.add.reduceat(q, g[0]), g[1]))
    won = x.won.to_numpy(float)
    out = pd.DataFrame({"day": x.day.to_numpy()[g[0]], "race_id": x.race_id.to_numpy()[g[0]],
                        "nll_bsp": lab.win_nll(base, won, *g), "nll_live": lab.win_nll(base + x.s_live.to_numpy(float), won, *g),
                        "nll_blend": lab.win_nll(base + x.s.to_numpy(float), won, *g)})
    for name, s, cut in (("live", x.s_live, cut_live), ("blend", x.s, cut_blend)):
        p = x[(s <= cut).to_numpy()]
        r = settle_bets(p.assign(side="lay"), comm).set_index("race_id")[["risk", "net"]] if len(p) else \
            pd.DataFrame(columns=["risk", "net"], dtype=float)
        for c in ("risk", "net"):
            out[f"{name}_{c}"] = out.race_id.map(r[c]).fillna(0.0).astype(float)
    return out[cols], counts


def settle(store, day: date, today: date | None = None, close=None, dry: bool = False) -> dict:
    """A completed day only. ``dry`` settles a rehearsal (``served_dry/``) into ``settled_dry/``, which nothing reads."""
    from greyhound.costs import commission
    from greyhound.fav_back import closing
    ds, st = f"{day:%Y-%m-%d}", own(store)
    if day >= (today or fw.uk_today()):
        return {"day": ds, "note": "not settled: the day is not over"}
    folder, to = ("served_dry", "settled_dry") if dry else ("served", "settled")
    raw, rawl, pin = st.get(f"{PREFIX}/{folder}/{ds}.csv"), store.get(ch.served_key(ds)), store.get(ch.pin_key(ds))
    if not raw:
        return {"day": ds, "note": "not served by the blend"}
    if not rawl or not pin:
        return {"day": ds, "note": "not paired: the live recipe served nothing this day"}
    health = [json.loads(store.get(k) or b"{}") for k in (f"{PREFIX}/{folder}/{ds}.health.json", ch.health_key(ds))]
    close = closing(day) if close is None else close
    if not len(close):
        return {"day": ds, "note": "no data found: no settled books yet"}
    meta = json.loads(store.get(f"{PREFIX}/meta.json"))
    races, counts = settle_races(_csv(raw), _csv(rawl), close, meta["cuts"][RULE], json.loads(pin)["cuts"][RULE], commission())
    why = [w for h in health if h.get("complete") is False for w in h.get("why") or ["a serve called itself incomplete"]]
    if counts["races_both_same_runners"] < MIN_SHARE * counts["races_live"]:
        why.append(f"the blend covers {counts['races_both_same_runners']} of the live recipe's {counts['races_live']} races")
    code = health[0].get("changed_code") or []
    st.put(f"{PREFIX}/{to}/{ds}.csv", races.assign(complete=not why, races_live=counts["races_live"],
                                                    changed_code=bool(code)).to_csv(index=False).encode())
    return {"day": ds, **counts, "complete": not why, "left_out_of_the_reading": why, "changed_code": code}


def due(store, day: date, days: int) -> list[date]:
    """The days to settle: the last ``days``, and any served day never settled."""
    names = lambda f: {k[-14:-4] for k in store.listing(f"{PREFIX}/{f}/") if k.endswith(".csv")}              # noqa: E731
    late = {date.fromisoformat(d) for d in names("served") - names("settled")}
    return sorted({day - timedelta(days=i) for i in range(1, days + 1)} | {d for d in late if d < day})


# --------------------------------------------------------------------------------------------------------------------
# Read
# --------------------------------------------------------------------------------------------------------------------

def load_settled(store, last: str | None = None) -> pd.DataFrame:
    last = last or f"{fw.uk_today() - timedelta(days=1):%Y-%m-%d}"
    keys = sorted(k for k in store.listing(f"{PREFIX}/settled/") if k.endswith(".csv") and FIRST_DAY <= k[-14:-4] <= last)
    out = [pd.read_csv(io.BytesIO(store.get(k)), dtype={"race_id": str, "day": str}) for k in keys]
    out = [x for x in out if len(x)]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[
        "day", "race_id", "nll_bsp", "nll_live", "nll_blend", "live_risk", "live_net", "blend_risk", "blend_net", "complete",
        "races_live", "changed_code"])


def read(r: pd.DataFrame, holdout: pd.DataFrame, n_trials: int, n_boot: int = 10_000) -> dict:
    """The reading: the blend's gain a race over the live recipe and over the BSP, both models' lays, the gate. Only
    the first ``READ_DAYS`` complete days are read: a later day never changes a gate that has been read."""
    from research.greyhound.sp_harness import read as read_rule
    whole = r[r.complete.astype(bool)] if len(r) else r
    days = sorted(whole.day.unique())[:READ_DAYS]
    x = whole[whole.day.isin(days)]
    out = {"tag": TAG, "days": len(days), "races": int(len(x)), "days_left_out": sorted(set(r.day) - set(whole.day)),
           "races_the_live_recipe_served": int(x.groupby("day").races_live.first().sum()) if len(x) else 0,
           "days_on_changed_code": sorted(set(x.day[x.changed_code.astype(bool)])),
           "from": days[0] if days else None, "to": days[-1] if days else None}
    if len(x):
        for name, a, b in (("over_live", "nll_live", "nll_blend"), ("over_bsp", "nll_bsp", "nll_blend"),
                           ("live_over_bsp", "nll_bsp", "nll_live")):
            v = x[a] - x[b]
            out[name] = {"gain": round(float(v.mean()), 6), "90%": lab.interval(v, x.day, n_boot) if len(days) > 1 else None}
        lays = lambda k: x.loc[x[f"{k}_risk"] > 0, ["day", "race_id", f"{k}_risk", f"{k}_net"]].rename(         # noqa: E731
            columns={f"{k}_risk": "risk", f"{k}_net": "net"})
        f = lays("blend")
        pooled = pd.concat([holdout.assign(race_id="holdout_" + holdout.day.astype(str))[["day", "race_id", "risk", "net"]],
                            f], ignore_index=True)
        out["lays"] = {"live": read_rule(lays("live"), n_trials), "blend": read_rule(f, n_trials),
                       "blend_with_the_holdout": read_rule(pooled, n_trials)}
    lo = lambda v: (v or [None])[0]                                                                            # noqa: E731
    up = lambda v: lo(v) is not None and lo(v) > 0                                                             # noqa: E731
    checks = {"1 the blend beats the live recipe": up(out.get("over_live", {}).get("90%")),
              "2 the blend beats the SP": up(out.get("over_bsp", {}).get("90%")),
              "3 its lays earn": up(out.get("lays", {}).get("blend", {}).get("roi_90%")),
              "4 deflated Sharpe with the holdout's days": bool(out.get("lays", {}).get("blend_with_the_holdout", {}).get(
                  "dsr_passed"))}
    n = out["days"]
    first = x[x.day.isin(days[:INTERIM_DAYS])]            # the one look: the first 45 days, whatever comes after
    futile = n >= INTERIM_DAYS and float((first.nll_live - first.nll_blend).mean()) <= 0
    out["gate"] = {"checks": checks if n >= READ_DAYS else "read once, at the end", "read_days": READ_DAYS,
                   "interim_days": INTERIM_DAYS, "state": ("PASS" if all(checks.values()) else "FAIL") if n >= READ_DAYS
                   else f"running: {n} of {READ_DAYS} days" + ("; futility look: the blend does not lead the live recipe"
                                                               if futile else "")}
    return out


def read_once(store, holdout: pd.DataFrame, n_trials: int, today: date | None = None, n_boot: int = 10_000) -> dict:
    """The stored reading if it has been made. Else the running figures; once ``READ_DAYS`` complete days are in and the
    last of them is past being settled again, the reading, stored and never made again."""
    st, key = own(store), f"{PREFIX}/reading.json"
    raw = st.get(key)
    if raw:
        return json.loads(raw)
    r, today = load_settled(store), today or fw.uk_today()
    res = read(r, holdout, n_trials, n_boot)
    if res["days"] < READ_DAYS:
        return res
    if (today - date.fromisoformat(res["to"])).days <= RESETTLE_DAYS:
        res["gate"].update(checks="read once, at the end", state=f"all {READ_DAYS} days are in: read when the last can no "
                                                                 "longer change")
        return res
    clean = r[~r.changed_code.astype(bool)]
    if res["days_on_changed_code"] and len(clean):
        res["without_the_days_on_changed_code"] = {k: v for k, v in read(clean, holdout, n_trials, n_boot).items()
                                                   if k in ("days", "races", "over_live", "over_bsp", "lays")}
    res["read_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    res = json.loads(json.dumps(res, default=str))
    st.put(key, json.dumps(res, indent=1).encode())
    return res


def markdown(res: dict) -> str:
    md = [f"## The overnight blend, forward on paper ({TAG})", "",
          f"{res['days']} complete days, {res['races']:,} races both models served on the same runners"
          + (f", {res['from']} to {res['to']}" if res["days"] else "") + f". Days left out as incomplete: "
          f"{res['days_left_out'] or 'none'}. The live recipe served {res['races_the_live_recipe_served']:,} races on the "
          f"days read. Days served on changed code: {res['days_on_changed_code'] or 'none'}. Gate, read once at {READ_DAYS} days: **{res['gate']['state']}**.", ""]
    if not res["races"]:
        return "\n".join(md + ["No data found: nothing settled yet."])
    md += ["| Winner's log-loss, a race | Gain | 90% by day |", "|---|---|---|"]
    md += [f"| {t} | {res[k]['gain']} | {res[k]['90%']} |" for k, t in (
        ("over_live", "The blend over the live recipe"), ("over_bsp", "The blend over the SP"),
        ("live_over_bsp", "The live recipe over the SP"))]
    md += ["", "| Lays of the lowest tenth at the SP, 2% off a gain | Lays | Return on liability % | 90% | Deflated Sharpe |",
           "|---|---|---|---|---|"]
    md += [f"| {t} | {v.get('bets')} | {v.get('roi_%')} | {v.get('roi_90%')} | {v.get('dsr')} |" for t, v in (
        ("The live recipe", res["lays"]["live"]), ("The blend", res["lays"]["blend"]),
        ("The blend, with the holdout's days", res["lays"]["blend_with_the_holdout"]))]
    if isinstance(res["gate"]["checks"], dict):
        md += ["", *(f"- {k}: {'yes' if v else 'no'}" for k, v in res["gate"]["checks"].items())]
    return "\n".join(md)


def main(argv=None) -> int:
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", choices=("trees", "linear"))
    ap.add_argument("--seeds", default="1-2", help="--fit trees: 1-2, 3-4 or 5-6")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--snapshot", default="", help="--fit, --freeze: the pit-confirm run whose snapshot is read")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="--serve, --settle: a rehearsal, never read")
    ap.add_argument("--at", help="--serve --dry-run: the time the rehearsal stands at, UTC, e.g. 2026-12-24T08:40")
    ap.add_argument("--wait", type=float, default=0, help="--serve: minutes to wait for the day's first saved tables")
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--date", help="UK racing day, YYYY-MM-DD (default today)")
    ap.add_argument("--days", type=int, default=4, help="--settle: this many completed days back from --date")
    ap.add_argument("--out", default="out/blend_forward")
    a = ap.parse_args(argv)
    if a.at and not a.dry_run:
        raise SystemExit("--at is for a rehearsal only")
    store, out, res = Store(), Path(a.out), {}
    day = date.fromisoformat(a.date) if a.date else fw.uk_today()
    out.mkdir(parents=True, exist_ok=True)
    if a.fit:
        res["fit"] = fit_part(store, "linear" if a.fit == "linear" else f"trees_{a.seeds}", a.snapshot)
    if a.freeze:
        res["freeze"] = freeze(store, a.snapshot)
    if a.serve:
        now = datetime.fromisoformat(a.at).replace(tzinfo=timezone.utc) if a.at else None
        res["serve"] = serve(store, day, now=now, dry=a.dry_run, wait_min=a.wait)
    if a.settle:
        res["settle"] = [settle(store, day, dry=True)] if a.dry_run else \
            [settle(store, d) for d in due(store, day, a.days)]
    md = ["```", json.dumps(res, indent=1, default=str), "```"]
    if a.read:
        from research.greyhound.trial_count import greyhound_trials
        res["read"] = read_once(store, pd.read_csv(HOLDOUT_DAILY, dtype={"day": str}), greyhound_trials())
        md = [markdown(res["read"]), ""] + md
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
