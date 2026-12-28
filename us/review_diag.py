"""The read-only diagnostics the US review of 17 Dec 2026 could not run on local files (ledger us-review-diag-1217).

The owner, 17 Dec 2026: "work all improvements". The review (action 5, action 6, section 5 item C, section 9
"Needs the S3 history") left five questions that need the S3 history. Each is a function here, each DESCRIPTIVE:
no rule is scored, no bet is priced, no trial is added (the ledger line is a diagnostic). Nothing reaches Betfair:
no login, no book, no order route. S3 is read, never written; the report goes to a local folder (the artifact).

  a  model_by_fold     the Tom US Model's out-of-sample file (s3 sources/us/tom_model/1209/tom_oos.parquet,
     nan_by_fold       us/tom_model.py STORE_PREFIX) by fold: weighted error, winners' log loss and the Benter gain
                       beside the BSP, with the fold that holds 2026-07-17 (US_Data's last day is 2026-07-16) split
                       there; and the NaN share of every feature of the frozen fit in the same spans.
  b  name_clashes      us/leakcheck.clash_count on s3 sources/us/starters.parquet. us/tom_model.py builds its
                       features with split_clashes left False (m0_matrix and features_for_day call
                       us.leakcheck.build without it), so a second row of a name on a day reads the first row's
                       BSP and result.
  c  reconcile         for each day 3-16 Dec 2026: the picks file's rows (every row is a pick the bettor bets,
                       us/bettor.load_picks) against the lines of s3 sources/us/bets/<day>.jsonl and _paper.jsonl by
                       status, Betfair's settled record (<day>_settled.json) and the review's own bets file
                       (us/review/bets_<day>.csv).
  d  census            every recorded stream day: the catalogue's market types (is there ever a PLACE market),
                       the money on the book by track at T-60/30/15/5/2 from the day's runner table, and the SP
                       bets resting at the turn (the stream's spb and spl ladders) from the tape where asked.
  e  forecast_gap      the nightly forecast against its replay for the same runner, with the inputs each job says
                       it held. The cause found in code is written in us/tom_paper_replay.py (AS LIVE).

Every part fails soft: a missing object is reported as "no data found" with its key, and the other parts run.

    python -m us.review_diag --out out/                                # S3 in, out/us_review_diag.json and CSVs
    python -m us.review_diag --out out/ --parts c,e --tape-days none
"""

from __future__ import annotations

import argparse
import gzip
import inspect
import io
import json
import logging
import sys
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TAG = "us-review-diag-1217"
NONE = "no data found"
#: US_Data's last day is 2026-07-16 (us/blocks_usdata.py; the replay's leak guard, us_data_clean latest 2026-07-16):
#: the fold that holds this day is read on each side of it (rows dated before it, and on or after it). The ud_
#: columns are still set on 2026-07-17 itself (us/blocks_usdata.py valid_to = the last day + 1) and NaN from
#: 2026-07-18, so the later span holds one day with them: feature_nan_by_fold.csv shows it
SPLIT_DAY = "2026-07-17"
RECONCILE_DAYS = [(date(2026, 12, 3) + timedelta(days=i)).isoformat() for i in range(14)]      # 3-16 Dec 2026
OOS_KEY = "us/tom_model/1209/tom_oos.parquet"            # us/tom_model.py STORE_PREFIX + /tom_oos.parquet
MODEL_JSON_KEY = "us/tom_model/1209/model/tom_model.json"
BETS_PREFIX = "us/bets"                                  # us/bettor.py LEDGER_PREFIX (not imported: no order code here)
PICKS_KEY = "us/picks/{day}.csv"                         # us/power_picks.py; us/bettor.load_picks
RUNNERS_KEY = "us/review/{day}_runners.parquet"          # us/review_day.py
REVIEW_KEY = "us/review/{day}.json"
STREAM_PREFIX = "betfair_stream/us/"                     # bucket root, us/stream_record.py
FORECAST_PREFIX = "us/tom_paper/forecasts"               # us/tom_paper.py
REPLAY_PREFIX = "us/tom_paper/replay"                    # us/tom_paper_replay.py
REPO = Path(__file__).resolve().parents[1]
CHECKPOINTS = (60, 30, 15, 5, 2)
STAKES = (2.0, 10.0, 20.0, 50.0)
#: the review's settled bets by day, counted on 17 Dec 2026 from the us-review artifacts the review read
#: (scratchpad rv_all/<day>/us_review_bets.csv and rv12*/a/us_review_bets.csv; rows, settled = status WINNER or
#: LOSER, winners). They sum to 681 rows, 653 settled, 152 winners: the review's "653 settled" (report section 2)
REVIEW_1217 = {"2026-12-03": (117, 91, 26), "2026-12-04": (116, 115, 22), "2026-12-05": (116, 116, 22),
               "2026-12-07": (18, 18, 6), "2026-12-08": (31, 31, 11), "2026-12-09": (69, 69, 19),
               "2026-12-10": (2, 2, 1), "2026-12-11": (74, 73, 18), "2026-12-13": (79, 79, 15),
               "2026-12-14": (13, 13, 5), "2026-12-15": (8, 8, 2), "2026-12-16": (38, 38, 5)}
#: the two totals that do not agree (report section 2): the review's files, and the figure in the review's brief
REVIEW_TOTAL = {"settled": 653, "net_gbp": -146.50, "source": "the review's files (REVIEW_1217; skeptic2/p.py)"}
BRIEF_TOTAL = {"settled": 652, "net_gbp": -148.50, "source": "the review's brief; where it was counted: " + NONE}


# ------------------------------------------------------------------------------------------------------- the reads

class Root:
    """Keys at the bucket root (the stream tape lies outside sources/), read-only: a local folder, or S3."""

    def __init__(self, folder: str | Path | None = None):
        self.folder = Path(folder) if folder else None
        self._s3 = self._bucket = None

    def _client(self):
        if self._s3 is None:
            from betfair_recorder import bucket, s3_client
            self._s3, self._bucket = s3_client(), bucket()
        return self._s3, self._bucket

    def get(self, key: str) -> bytes | None:
        if self.folder:
            p = self.folder / key
            return p.read_bytes() if p.exists() else None
        s3, b = self._client()
        try:
            return s3.get_object(Bucket=b, Key=key)["Body"].read()
        except Exception as exc:
            if "NoSuchKey" in str(exc) or "404" in str(exc):
                return None
            raise

    def keys(self, prefix: str) -> list[str]:
        if self.folder:
            base = self.folder / prefix
            return sorted(str(p.relative_to(self.folder)) for p in base.rglob("*") if p.is_file()) if base.exists() else []
        s3, b = self._client()
        out = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=prefix):
            out += [o["Key"] for o in page.get("Contents", [])]
        return sorted(out)


def soft(fn, *args, **kw):
    """``fn``'s result, or why it could not be had: one part that fails never stops the others."""
    try:
        return fn(*args, **kw)
    except SystemExit as exc:
        return {"status": NONE, "why": str(exc)[:400]}
    except Exception as exc:                                  # reported, never raised: the job is read-only
        log.exception("part failed")
        return {"status": "failed", "why": f"{type(exc).__name__}: {str(exc)[:400]}"}


def _r(x, n: int = 6):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if np.isfinite(x) else None


def _jsonl(raw: bytes | None) -> list[dict]:
    out = []
    for ln in (raw or b"").decode("utf-8", "replace").splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except ValueError:
                out.append({"status": "UNREADABLE LINE"})
    return out


# ------------------------------------------------------------------------------------------- a. the model by fold

def spans(oos: pd.DataFrame, split_day: str = SPLIT_DAY) -> list[dict]:
    """The spans read: each fold of the out-of-sample file (its own first and last day), and the fold that holds
    ``split_day`` again on each side of it."""
    days = oos["meeting_date"].astype(str).str[:10]
    out = []
    for fold, g in days.groupby(oos["fold"].astype(str), sort=False):
        out.append({"span": fold, "fold": fold, "from": g.min(), "to": g.max()})
    out.sort(key=lambda s: s["from"])
    for s in list(out):
        if s["from"] < split_day <= s["to"]:
            before = (pd.Timestamp(split_day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            out.append({"span": f"{s['fold']} to {before}", "fold": s["fold"], "from": s["from"], "to": before})
            out.append({"span": f"{s['fold']} from {split_day}", "fold": s["fold"], "from": split_day, "to": s["to"]})
    return out


def _span_scores(te: pd.DataFrame, models=("tom_blind", "m0", "ens")) -> dict:
    """us/tom_model.score's measures on one span: the chance-weighted mean absolute error of log chance against the
    BSP chance, and the winners' log loss in races with exactly one winner."""
    out: dict = {"runners": int(len(te)), "races": int(te["market_id"].nunique()) if len(te) else 0}
    if te.empty:
        return out
    out["dates"] = [str(te["meeting_date"].min())[:10], str(te["meeting_date"].max())[:10]]
    lb = np.log(te["p_norm"].to_numpy(float))
    w = te["p_norm"].to_numpy(float)
    out["mae_log_weighted"], out["mae_log_pooled"] = {}, {}
    for m in models:
        if f"p_{m}" not in te:
            continue
        e = np.abs(np.log(te[f"p_{m}"].to_numpy(float)) - lb)
        ok = np.isfinite(e) & np.isfinite(w)
        out["mae_log_weighted"][m] = _r((w[ok] * e[ok]).sum() / w[ok].sum(), 5) if ok.any() else None
        out["mae_log_pooled"][m] = _r(e[ok].mean(), 5) if ok.any() else None
    one = (te["won"] == 1).astype(int).groupby(te["market_id"]).transform("sum") == 1
    win = te[one & (te["won"] == 1)]
    if len(win):
        ll = {"races": int(len(win)), "bsp": _r(-np.log(win["p_norm"]).mean(), 5)}
        for m in models:
            if f"p_{m}" in win and win[f"p_{m}"].notna().all():
                ll[m] = _r(-np.log(win[f"p_{m}"]).mean(), 5)
        out["winners_logloss"] = ll
    return out


def model_by_fold(oos: pd.DataFrame, split_day: str = SPLIT_DAY, gain=None) -> dict:
    """The out-of-sample file by span. The Benter gain is us/tom_model.benter_gain (by import): both stages fitted on
    the folds before the span's fold, the winner log loss of market + model less the market alone, a race; below
    zero means the model adds beside the BSP. A warm-up fold (scored False) has its errors and no gain."""
    need = {"market_id", "meeting_date", "fold", "p_norm", "won", "p_tom_blind"}
    if not need <= set(oos.columns):
        return {"status": NONE, "why": f"the out-of-sample file lacks {sorted(need - set(oos.columns))}"}
    if gain is None:
        from us import tom_model as T
        gain = T.benter_gain
    oos = oos.copy()
    oos["_day"] = oos["meeting_date"].astype(str).str[:10]
    scored = oos["scored"].astype(bool) if "scored" in oos else pd.Series(True, index=oos.index)
    rows = []
    for s in spans(oos, split_day):
        fold_rows = oos[oos["fold"].astype(str) == s["fold"]]
        te = fold_rows[(fold_rows["_day"] >= s["from"]) & (fold_rows["_day"] <= s["to"])]
        line = {"span": s["span"], "fold": s["fold"], "scored": bool(scored[te.index].all()) if len(te) else False,
                **_span_scores(te)}
        if len(te) and line["scored"]:
            prev = oos[(oos["_day"] < fold_rows["_day"].min()) & (oos["fold"].astype(str) != s["fold"])]
            g = gain(prev, te, "p_tom_blind")
            if len(g):
                from au.model import _race_boot
                lo, hi = _race_boot(g, "d_ll")
                line["benter_gain_beside_bsp"] = {"races": int(len(g)), "delta_logloss_per_race": _r(g["d_ll"].mean()),
                                                  "ci90": [_r(lo), _r(hi)], "earlier_rows_fitted_on": int(len(prev))}
            else:
                line["benter_gain_beside_bsp"] = {"races": 0, "note": f"{NONE}: too few earlier races for the stages"}
        rows.append(line)
    return {"split_day": split_day, "rows": int(len(oos)), "spans": rows,
            "sign": "delta_logloss_per_race below zero: the model adds beside the BSP (us/tom_model.score's own sign)"}


def nan_by_fold(d: pd.DataFrame, feats: list[str], sp: list[dict], block_of: dict | None = None) -> pd.DataFrame:
    """One row a (span, feature): the rows of the feature table dated in the span and the share of them NaN."""
    day = d["meeting_date"].astype(str).str[:10]
    feats = [f for f in feats if f in d]
    rows = []
    for s in sp:
        x = d.loc[(day >= s["from"]) & (day <= s["to"]), feats]
        if x.empty:
            continue
        share = x.isna().mean()
        rows += [{"span": s["span"], "from": s["from"], "to": s["to"], "rows": int(len(x)), "feature": f,
                  "block": (block_of or {}).get(f, "m0"), "nan_share": round(float(share[f]), 6)} for f in feats]
    return pd.DataFrame(rows, columns=["span", "from", "to", "rows", "feature", "block", "nan_share"])


def nan_summary(table: pd.DataFrame) -> dict:
    """The table in brief: by span, the mean NaN share of each block and the features wholly or almost wholly NaN."""
    out = {}
    for span, g in table.groupby("span", sort=False):
        out[span] = {"rows": int(g["rows"].iloc[0]), "features": int(len(g)),
                     "mean_nan_share_by_block": {b: round(float(v), 4) for b, v in g.groupby("block")["nan_share"].mean().items()},
                     "features_nan_on_99pc_or_more": sorted(g.loc[g["nan_share"] >= 0.99, "feature"])}
    return out


def feature_table(store) -> tuple[pd.DataFrame, list[str], dict, dict]:
    """The frozen fit's feature table as us/tom_model.main builds it: the starter rows with a BSP dated up to the
    fit's last day (us/folds.lockbox_guard run on them), M0's features, and each exported block the fit used."""
    from us import feature_cache as FC
    from us import folds as F
    from us import starters as S
    from us import tom_model as T
    st = store.get_parquet(S.STARTERS_KEY)
    if st is None:
        raise SystemExit(f"{NONE}: {store.where(S.STARTERS_KEY)}")
    st = st[F._days(st["meeting_date"]) <= pd.Timestamp(T.FREEZE_LAST_DAY)]
    info = {"starter_rows_to_the_fit_last_day": int(len(st)), "lockbox": F.lockbox_guard(st, T.LOCKBOX_START)}
    d, f0, _ = T.m0_matrix(st)
    raw = store.get(MODEL_JSON_KEY)
    blocks = (json.loads(raw).get("blocks") or {}) if raw else {}
    info["blocks_from"] = store.where(MODEL_JSON_KEY) if raw else f"{NONE}: {store.where(MODEL_JSON_KEY)} (M0 only)"
    block_of = {}
    for b, cols in blocks.items():
        bt = store.get_parquet(f"{T.EXPORT_PREFIX}/{b}.parquet")
        if bt is None:
            info.setdefault("blocks_missing", []).append(f"{NONE}: {store.where(f'{T.EXPORT_PREFIX}/{b}.parquet')}")
            continue
        cols = [c for c in (cols or FC.load_block(b).COLUMNS) if c in bt]
        d = d.merge(bt[T.KEYS + cols], on=T.KEYS, how="left", validate="one_to_one")
        block_of.update({c: b for c in cols})
    info["rows"], info["m0_features"], info["block_columns"] = int(len(d)), len(f0), len(block_of)
    return d, list(f0) + list(block_of), block_of, info


# ------------------------------------------------------------------------------------------- b. same-day clashes

def name_clashes(starters: pd.DataFrame) -> dict:
    """us/leakcheck.clash_count on the starter table: every row, the rows with a BSP (the rows us/tom_model.m0_matrix
    reads) and those dated up to the frozen fit's last day; and whether us/tom_model.py asks for the split."""
    from us import leakcheck
    from us import tom_model as T
    need = {"horse_norm", "meeting_date", "off_uk", "market_id", "track"}
    if not need <= set(starters.columns):
        return {"status": NONE, "why": f"the starter table lacks {sorted(need - set(starters.columns))}"}
    bsp = starters[pd.to_numeric(starters["bsp"], errors="coerce") > 1] if "bsp" in starters else starters.iloc[:0]
    fit = bsp[bsp["meeting_date"].astype(str).str[:10] <= T.FREEZE_LAST_DAY]
    src = inspect.getsource(T.m0_matrix) + inspect.getsource(T.features_for_day)
    return {"every_row": leakcheck.clash_count(starters), "rows_with_a_bsp": leakcheck.clash_count(bsp),
            "rows_the_frozen_fit_read": leakcheck.clash_count(fit),
            "split_clashes": {"us.leakcheck.build default": inspect.signature(leakcheck.build).parameters["split_clashes"].default,
                              "us.tom_model passes it": "split_clashes" in src,
                              "reading": "False and not passed: a later same-day row of a name reads the earlier "
                                         "row's BSP and result (us/leakcheck.py)"}}


# ---------------------------------------------------------------------------------- c. the picks against the bets

def status_class(status) -> tuple[str, str]:
    """A ledger line's status -> (class, reason). The classes are us/bettor.py's own words."""
    s = str(status or "").strip()
    for k in ("SUCCESS", "SKIPPED", "UNKNOWN", "NOT PLACED", "REFUSED", "FAILURE", "PAPER"):
        if s.startswith(k):
            return k, s[len(k):].lstrip(" :(").rstrip(")")[:120]
    return ("NO STATUS", "") if not s else ("OTHER", s[:120])


def _pick_key(track, race, program) -> tuple:
    try:
        race = str(int(float(race)))
    except (TypeError, ValueError):
        race = str(race)
    return str(track).strip().upper(), race, str(program).strip().lstrip("0").upper()


def ledger_counts(lines: list[dict]) -> dict:
    """The lines of one ledger file: by status class over every line, and over the LAST line of each reference (a
    restart can write a reference again; the last line is what stands)."""
    if not lines:
        return {"lines": 0}
    last: dict = {}
    for i, x in enumerate(lines):
        last[x.get("ref") or f"no-ref-{i}"] = x
    cls = [status_class(x.get("status")) for x in last.values()]
    times = sorted(str(x.get("time_utc")) for x in lines if x.get("time_utc"))
    return {"lines": len(lines), "references": len(last),
            "by_status_every_line": dict(Counter(status_class(x.get("status"))[0] for x in lines)),
            "by_status": dict(Counter(c for c, _ in cls)),
            "by_kind": dict(Counter(str(x.get("kind")) for x in last.values())),
            "skipped_reasons": dict(Counter(r for c, r in cls if c == "SKIPPED").most_common(12)),
            "refused_reasons": dict(Counter(r for c, r in cls if c == "REFUSED").most_common(6)),
            "unknown_reasons": dict(Counter(r for c, r in cls if c == "UNKNOWN").most_common(6)),
            "not_placed_reasons": dict(Counter(r for c, r in cls if c == "NOT PLACED").most_common(6)),
            "first_line_utc": times[0] if times else None, "last_line_utc": times[-1] if times else None}


def reconcile_day(day: str, picks: pd.DataFrame | None, live: list[dict], paper: list[dict],
                  settled: dict | None, review_bets: pd.DataFrame | None, review: dict | None = None) -> dict:
    """One day: the picks file, the two ledgers by status, Betfair's settled record and the review's bets file,
    and what the counts say in words (``reading``)."""
    out: dict = {"day": day}
    keys = set()
    if picks is None:
        out["picks"] = f"{NONE}: no picks file"
    else:
        p = picks.drop_duplicates(["track", "race", "program"]) if {"track", "race", "program"} <= set(picks.columns) else picks
        if {"track", "race", "program"} <= set(p.columns):
            keys = {_pick_key(a, b, c) for a, b, c in zip(p["track"], p["race"], p["program"])}
        out["picks"] = {"rows_in_file": int(len(picks)), "picks": int(len(p)),
                        "tracks": sorted(map(str, p["track"].unique())) if "track" in p else None,
                        "by_lines": {str(k): int(v) for k, v in p["lines"].value_counts().items()} if "lines" in p else None,
                        "marked": "every row is a pick the bettor bets once it is matched on Betfair "
                                  "(us/bettor.load_picks reads no bet flag)"}
        flag = next((c for c in ("bet", "bet_flag", "action") if c in p), None)
        if flag:
            out["picks"]["flag_column"] = {flag: {str(k): int(v) for k, v in p[flag].astype(str).value_counts().items()}}
    out["ledger_live"], out["ledger_paper"] = ledger_counts(live), ledger_counts(paper)
    last = {}
    for i, x in enumerate(live):
        last[x.get("ref") or f"no-ref-{i}"] = x
    led_keys = {_pick_key(x.get("track"), x.get("race"), x.get("program")): status_class(x.get("status"))[0]
                for x in last.values() if str(x.get("kind") or "win") == "win"}
    placed = {k for k, c in led_keys.items() if c == "SUCCESS"}
    if keys:
        out["picks_against_the_live_ledger"] = {
            "picks": len(keys), "with_a_win_line": len(keys & set(led_keys)), "with_a_SUCCESS_win_line": len(keys & placed),
            "with_no_line": len(keys - set(led_keys)),
            "ledger_win_lines_not_in_the_picks_file": len(set(led_keys) - keys),
            "with_no_line_by_track": dict(Counter(k[0] for k in keys - set(led_keys)))}
    if settled is None:
        out["betfair_settled"] = f"{NONE}: no settled file (us.bettor --settle did not run for the day)"
    else:
        cl = settled.get("cleared") or []
        refs = {str(c.get("customerOrderRef")) for c in cl}
        out["betfair_settled"] = {"bets_logged": settled.get("bets_logged"), "settled": settled.get("settled", len(cl)),
                                  "profit_gbp": settled.get("profit_gbp"),
                                  "winners": sum(1 for c in cl if float(c.get("profit") or 0) > 0),
                                  "by_outcome": dict(Counter(str(c.get("betOutcome")) for c in cl)),
                                  "settled_not_in_the_ledger": len(refs - {str(x.get("ref")) for x in live}),
                                  "ledger_SUCCESS_not_settled": sum(1 for r, x in last.items()
                                                                    if status_class(x.get("status"))[0] == "SUCCESS"
                                                                    and str(r) not in refs)}
    if review_bets is None:
        out["review_bets_file"] = f"{NONE}: no us/review/bets_{day}.csv in the repository"
    else:
        rk = {_pick_key(a, b, c) for a, b, c in zip(review_bets["track"], review_bets["race"], review_bets["program"])}
        out["review_bets_file"] = {"rows": int(len(review_bets)),
                                   "by_status": {str(k): int(v) for k, v in review_bets["status"].astype(str)
                                                 .map(lambda s: status_class(s)[0]).value_counts().items()}
                                   if "status" in review_bets else None,
                                   "ledger_SUCCESS_not_in_the_review_file": len(placed - rk),
                                   "review_rows_not_a_ledger_SUCCESS": len(rk - placed)}
    r17 = REVIEW_1217.get(day)
    out["review_1217"] = ({"rows": r17[0], "settled": r17[1], "winners": r17[2]} if r17
                          else f"{NONE}: the review of 17 Dec read no bets file for the day")
    if review:
        out["stream_review"] = {"stream_parts": review.get("stream_parts"), "markets": review.get("markets"),
                                "our_bets": {k: (review.get("our_bets") or {}).get(k) for k in ("rows", "joined")},
                                "share_of_catalogue_complete": (review.get("completeness") or {}).get("share_of_catalogue_complete")}
    out["reading"] = _reading(out)
    return out


def _reading(d: dict) -> str:
    """The day's counts in one line: where the picks went."""
    n = d["picks"]["picks"] if isinstance(d["picks"], dict) else None
    lv = d["ledger_live"]
    ok = (lv.get("by_status") or {}).get("SUCCESS", 0)
    parts = []
    if n is None:
        parts.append("no picks file")
    if not lv.get("lines"):
        parts.append("no live ledger: the bettor wrote no line (not run, or run on paper)"
                     + (f"; paper ledger {d['ledger_paper']['lines']} lines" if d["ledger_paper"].get("lines") else ""))
    else:
        by = lv.get("by_status") or {}
        parts.append(f"{n if n is not None else '?'} picks, {lv['references']} references in the live ledger: "
                     + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
        j = d.get("picks_against_the_live_ledger")
        if j and j["with_no_line"]:
            parts.append(f"{j['with_no_line']} picks never reached the ledger (not matched on Betfair, or the bettor "
                         "stopped first)")
    rv = d["review_bets_file"]
    if isinstance(rv, dict) and ok != rv["rows"]:
        parts.append(f"the review's bets file holds {rv['rows']} rows against {ok} SUCCESS references: the review's "
                     "sample is not the ledger's")
    elif not isinstance(rv, dict) and ok:
        parts.append(f"{ok} SUCCESS references and no review bets file: these bets are in no review figure")
    return "; ".join(parts)


def reconcile(store, days: list[str] | None = None, repo: Path = REPO) -> dict:
    """Every day of ``days`` (default 3-16 Dec 2026), and the totals against the review's 653 and the brief's 652."""
    days = days or RECONCILE_DAYS
    out, tot = {}, Counter()
    profit = 0.0
    def one(day: str) -> dict:
        hand = repo / "us" / "picks" / "live" / f"{day}.csv"
        raw = hand.read_bytes() if hand.exists() else store.get(PICKS_KEY.format(day=day))
        picks = pd.read_csv(io.BytesIO(raw), dtype={"program": str}) if raw else None
        sraw = store.get(f"{BETS_PREFIX}/{day}_settled.json")
        rpath = repo / "us" / "review" / f"bets_{day}.csv"
        rraw = store.get(REVIEW_KEY.format(day=day))
        d = reconcile_day(day, picks, _jsonl(store.get(f"{BETS_PREFIX}/{day}.jsonl")),
                          _jsonl(store.get(f"{BETS_PREFIX}/{day}_paper.jsonl")), json.loads(sraw) if sraw else None,
                          pd.read_csv(rpath, dtype={"program": str}) if rpath.exists() else None,
                          json.loads(rraw) if rraw else None)
        d["picks_from"] = (str(hand.relative_to(repo)) if hand.exists() else store.where(PICKS_KEY.format(day=day))) if raw else NONE
        return d

    failed = {}
    for day in days:
        d = soft(one, day)                                    # a day that cannot be read never stops the others
        if "ledger_live" not in d:
            failed[day] = d
            continue
        out[day] = d
        tot["picks"] += d["picks"]["picks"] if isinstance(d["picks"], dict) else 0
        tot["ledger_SUCCESS"] += (d["ledger_live"].get("by_status") or {}).get("SUCCESS", 0)
        tot["ledger_references"] += d["ledger_live"].get("references", 0)
        if isinstance(d["betfair_settled"], dict):
            tot["betfair_settled"] += int(d["betfair_settled"]["settled"] or 0)
            profit += float(d["betfair_settled"]["profit_gbp"] or 0)
        tot["review_file_rows"] += d["review_bets_file"]["rows"] if isinstance(d["review_bets_file"], dict) else 0
    by_day = {day: {"betfair_settled": d["betfair_settled"]["settled"] if isinstance(d["betfair_settled"], dict) else None,
                    "review_1217_settled": d["review_1217"]["settled"] if isinstance(d["review_1217"], dict) else None}
              for day, d in out.items()}
    differ = {k: v for k, v in by_day.items()
              if v["betfair_settled"] is not None and v["betfair_settled"] != (v["review_1217_settled"] or 0)}
    unsettled = [k for k, v in by_day.items() if v["betfair_settled"] is None]
    return {"days": out, "totals": {**dict(tot), "betfair_profit_gbp": round(profit, 2),
                                    "betfair_profit_note": "Betfair's own profit on settled bets, before commission "
                                                           "(us.bettor --settle); the review's net is after 2% on "
                                                           "each market's net, so the two are not the same measure"},
            "review_total": REVIEW_TOTAL, "brief_total": BRIEF_TOTAL,
            "settled_by_day_betfair_against_the_review": by_day,
            "days_where_they_differ": differ,
            "days_with_no_settled_file": unsettled,          # no count to compare: not a difference
            "days_not_read": failed,
            "the_652_v_653_gap": ("the days where Betfair's settled count is not the review's are listed in "
                                  "days_where_they_differ; a single day one apart names the bet, and none means the "
                                  "brief's 652 was not counted from Betfair's settled record")}


# ----------------------------------------------------------------------------------------- d. the market census

def market_types(cat: list[dict]) -> dict:
    """A day's catalogue by market type and by venue: is there ever a PLACE market."""
    types = Counter(str(m.get("type")) for m in cat)
    venue = {}
    for m in cat:
        v = venue.setdefault(str(m.get("venue") or m.get("event_name") or "?"), Counter())
        v[str(m.get("type"))] += 1
    return {"markets": len(cat), "by_type": dict(types), "place_markets": int(types.get("PLACE", 0)),
            "venues": len(venue), "venues_with_a_place_market": sorted(v for v, c in venue.items() if c.get("PLACE"))}


def liquidity_by_track(run: pd.DataFrame, cat: list[dict], day: str) -> pd.DataFrame:
    """One row a (day, track, checkpoint) from a day's runner table (us/review_day.scan): among runners that ran
    (WINNER or LOSER) with a best back at the checkpoint, the median money matched on the market and on the runner,
    the median size at the best back and on the top three back and lay levels, and the share of runners whose best
    back takes each stake whole. The BSP is not in the checkpoint columns: see ``sp_pool``."""
    venue = {str(m.get("market_id")): str(m.get("venue") or m.get("event_name") or "?") for m in cat}
    d = run[run["status"].isin(["WINNER", "LOSER"])].copy() if "status" in run else run.copy()
    d["track"] = d["market_id"].astype(str).map(venue).fillna("not in the catalogue")
    rows = []
    for k in CHECKPOINTS:
        lab = f"t{k}"
        if f"bb_{lab}" not in d:
            continue
        x = d[pd.to_numeric(d[f"bb_{lab}"], errors="coerce") > 1]
        for track, g in x.groupby("track"):
            mk = g.drop_duplicates("market_id")
            row = {"day": day, "track": track, "checkpoint": f"T-{k}", "markets": int(len(mk)), "runners": int(len(g)),
                   "market_matched_median": _r(mk[f"mmatched_{lab}"].median(), 2),
                   "runner_matched_median": _r(g[f"rmatched_{lab}"].median(), 2),
                   "best_back_size_median": _r(g[f"bbsize_{lab}"].median(), 2),
                   "back_depth3_median": _r(g[f"backd3_{lab}"].median(), 2),
                   "lay_depth3_median": _r(g[f"layd3_{lab}"].median(), 2)}
            for s in STAKES:
                row[f"best_back_takes_gbp{s:g}"] = _r((g[f"bbsize_{lab}"] >= s).mean(), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def sp_pool(lines_by_part, win_ids: set | None = None) -> pd.DataFrame:
    """One row a runner from the tape: the SP bets resting on it in the last book before its market turned in play.
    ``sp_back_stake`` is the sum of the stream's ``spb`` ladder (SP backs: backers' stakes by price limit) and
    ``sp_lay_liability`` the sum of ``spl`` (SP lays: liabilities). These are the bets asked for at the SP, read
    before the reconciliation; the money Betfair matched at the BSP itself is not on the tape. The turn is the first
    definition that says the BSP is reconciled or the market is in play. Not checked on a real tape: whether a
    message before that one already empties the ladders. So the largest sum each ladder held before the turn is
    kept beside the last (``sp_back_stake_peak``, ``sp_lay_liability_peak``): a last of 0 under a peak above 0 is a
    ladder cleared early, not a runner with no SP bet. A market that never turned on the tape gives no row."""
    from research.greyhound.stream_replay import apply
    from us.review_day import _lines
    markets: dict = {}
    done: set = set()
    peak: dict = {}                                           # (market, runner) -> [largest spb sum, largest spl sum]
    rows = []
    for lines in lines_by_part:
        for t, msg in _lines(lines):
            if msg.get("op") != "mcm":
                continue
            for mc in msg.get("mc") or []:
                mid = str(mc["id"])
                m = markets.get(mid)
                d = mc.get("marketDefinition") or {}
                turned = bool(d.get("inPlay") or d.get("bspReconciled"))
                if m is not None and mid not in done and turned and not (m.inplay or m.defn.get("bspReconciled")):
                    done.add(mid)
                    if (win_ids is None and m.defn.get("marketType") in (None, "WIN")) or (win_ids and mid in win_ids):
                        for sid, r in m.runners.items():
                            rows.append({"market_id": mid, "selection_id": int(sid), "turn_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                         "sp_back_stake": round(sum(r.spb.values()), 2),
                                         "sp_lay_liability": round(sum(r.spl.values()), 2),
                                         "sp_back_stake_peak": round(peak.get((mid, sid), [0.0, 0.0])[0], 2),
                                         "sp_lay_liability_peak": round(peak.get((mid, sid), [0.0, 0.0])[1], 2),
                                         "sp_near": r.spn, "sp_far": r.spf,
                                         "matched_before_the_turn": round(sum(r.trd.values()), 2)})
                if turned:
                    done.add(mid)                             # first seen at or after its turn: no row, no peak
                apply(markets, mc)
                if mid not in done:
                    rs = markets[mid].runners
                    for rc in mc.get("rc") or []:
                        r = rs.get(rc.get("id"))
                        if r is not None and ("spb" in rc or "spl" in rc):
                            pk = peak.setdefault((mid, rc.get("id")), [0.0, 0.0])
                            pk[0], pk[1] = max(pk[0], sum(r.spb.values())), max(pk[1], sum(r.spl.values()))
    out = pd.DataFrame(rows, columns=["market_id", "selection_id", "turn_utc", "sp_back_stake", "sp_lay_liability",
                                      "sp_back_stake_peak", "sp_lay_liability_peak", "sp_near", "sp_far",
                                      "matched_before_the_turn"])
    if len(out):
        out["bsp"] = [markets[m].bsp(s) for m, s in zip(out["market_id"], out["selection_id"])]
    return out


def sp_pool_by_track(pool: pd.DataFrame, cat: list[dict], day: str) -> pd.DataFrame:
    venue = {str(m.get("market_id")): str(m.get("venue") or m.get("event_name") or "?") for m in cat}
    if pool.empty:
        return pd.DataFrame()
    mk = pool.groupby("market_id")[["sp_back_stake", "sp_lay_liability", "sp_back_stake_peak", "sp_lay_liability_peak",
                                    "matched_before_the_turn"]].sum().reset_index()
    mk["track"] = mk["market_id"].astype(str).map(venue).fillna("not in the catalogue")
    mk["none"] = ((mk["sp_back_stake_peak"] + mk["sp_lay_liability_peak"]) == 0).astype(int)
    mk["early"] = (((mk["sp_back_stake"] + mk["sp_lay_liability"]) == 0) & (mk["none"] == 0)).astype(int)
    out = mk.groupby("track").agg(
        markets=("market_id", "size"), sp_back_stake_median=("sp_back_stake", "median"),
        sp_back_stake_mean=("sp_back_stake", "mean"), sp_lay_liability_median=("sp_lay_liability", "median"),
        sp_back_stake_peak_median=("sp_back_stake_peak", "median"),
        sp_lay_liability_peak_median=("sp_lay_liability_peak", "median"),
        markets_with_no_sp_bet=("none", "sum"), markets_with_the_ladders_cleared_before_the_turn=("early", "sum"),
        matched_before_the_turn_median=("matched_before_the_turn", "median")).reset_index().round(2)
    out.insert(0, "day", day)
    return out


def stream_days(root: Root) -> dict[str, list[str]]:
    """Every recorded stream day and its keys (bucket root, betfair_stream/us/<day>/)."""
    days: dict = {}
    for k in root.keys(STREAM_PREFIX):
        part = k[len(STREAM_PREFIX):].split("/", 1)
        if len(part) == 2 and len(part[0]) == 10 and part[0][4] == "-":
            days.setdefault(part[0], []).append(k)
    return dict(sorted(days.items()))


def _tape(root: Root, keys: list[str]):
    from us.review_day import salvage
    for k in sorted(x for x in keys if x.endswith(".jsonl.gz")):
        raw = root.get(k) or b""
        try:
            yield gzip.decompress(raw).decode("utf-8", "replace").splitlines()
        except Exception:                                     # a part cut short: its whole lines
            yield salvage(raw)


def census(store, root: Root, tape_days: str = "none", budget_min: float = 150.0, clock=time.monotonic) -> tuple[dict, dict]:
    """The census over every stream day. ``tape_days``: 'none', 'all', or days separated by commas: the days whose
    tape is read for the SP bets (slow: a whole night's tape a day); no new day is started after ``budget_min``
    minutes and the days left are named. Returns the report and the tables (liquidity, sp pool, sp pool by track)."""
    days = stream_days(root)
    rep: dict = {"stream_days": len(days), "first_day": min(days) if days else None, "last_day": max(days) if days else None,
                 "by_day": {}}
    if not days:
        rep["status"] = f"{NONE}: no key under {STREAM_PREFIX}"
        return rep, {}
    want = set(days) if tape_days == "all" else {x.strip() for x in tape_days.split(",") if x.strip() and x != "none"}
    liq, pools, pool_tracks, types = [], [], [], Counter()
    start, left = clock(), []
    for day, keys in days.items():
        line: dict = {"tape_parts": sum(1 for k in keys if k.endswith(".jsonl.gz"))}
        raw = soft(root.get, f"{STREAM_PREFIX}{day}/catalogue.json")
        cat = soft(json.loads, raw) if isinstance(raw, bytes) and raw else None
        if isinstance(cat, list):
            line["catalogue"] = market_types(cat)
            types.update(line["catalogue"]["by_type"])
        else:                                                 # missing, or one that cannot be read: said, not fatal
            line["catalogue"] = f"{NONE}: no catalogue.json" if raw is None else {"status": "failed", "why": str(cat or raw)[:300]}
            cat = []
        run = soft(store.get_parquet, RUNNERS_KEY.format(day=day))
        if isinstance(run, dict):
            line["liquidity"] = run
        elif run is None or run.empty:
            line["liquidity"] = f"{NONE}: {store.where(RUNNERS_KEY.format(day=day))} (us-review.yml was not run for the day)"
        else:
            t = soft(liquidity_by_track, run, cat, day)
            if isinstance(t, pd.DataFrame):
                liq.append(t)
                line["liquidity"] = {"runners": int(len(run)), "tracks": int(t["track"].nunique()) if len(t) else 0}
            else:
                line["liquidity"] = t
        if day in want:
            if (clock() - start) / 60.0 > budget_min:
                left.append(day)
                line["sp_pool"] = "not read: the time budget was spent (dispatch again with tape_days set to this day)"
            else:
                win = {str(m["market_id"]) for m in cat if m.get("type") == "WIN"} or None
                p = soft(sp_pool, _tape(root, keys), win)
                if isinstance(p, pd.DataFrame):
                    p.insert(0, "day", day)
                    pools.append(p)
                    pool_tracks.append(sp_pool_by_track(p, cat, day))
                    line["sp_pool"] = {"markets": int(p["market_id"].nunique()), "runners": int(len(p)),
                                       "runners_with_an_sp_bet": int(((p["sp_back_stake_peak"] + p["sp_lay_liability_peak"]) > 0).sum()),
                                       "runners_with_the_ladders_cleared_before_the_turn": int(
                                           (((p["sp_back_stake"] + p["sp_lay_liability"]) == 0)
                                            & ((p["sp_back_stake_peak"] + p["sp_lay_liability_peak"]) > 0)).sum())}
                else:
                    line["sp_pool"] = p
        else:
            line["sp_pool"] = "not asked (tape_days)"
        rep["by_day"][day] = line
    rep["market_types_all_days"] = dict(types)
    rep["place_markets_all_days"] = int(types.get("PLACE", 0))
    rep["days_with_a_place_market"] = [d for d, v in rep["by_day"].items()
                                       if isinstance(v["catalogue"], dict) and v["catalogue"].get("place_markets")]
    rep["sp_pool_days_left_for_time"] = left
    rep["bsp_matched_volume"] = (f"{NONE}: neither the runner table nor the tape holds the money matched at the BSP; "
                                 "the SP bets resting at the turn (spb, spl) are read from the tape where asked")
    tables = {"liquidity_by_track_day": pd.concat(liq, ignore_index=True) if liq else pd.DataFrame(),
              "sp_pool_runners": pd.concat(pools, ignore_index=True) if pools else pd.DataFrame(),
              "sp_pool_by_track_day": pd.concat([x for x in pool_tracks if len(x)], ignore_index=True)
              if any(len(x) for x in pool_tracks) else pd.DataFrame()}
    lq = tables["liquidity_by_track_day"]
    if len(lq):
        num = [c for c in lq.columns if c not in ("day", "track", "checkpoint", "markets", "runners")]
        tables["liquidity_by_track"] = (lq.groupby(["track", "checkpoint"], sort=False)
                                        .agg(days=("day", "nunique"), markets=("markets", "sum"), runners=("runners", "sum"),
                                             **{c: (c, "median") for c in num}).reset_index().round(4))
        rep["liquidity_note"] = ("liquidity_by_track.csv: the median over days of each day's median (not a pooled "
                                 "median); liquidity_by_track_day.csv holds each day")
    return rep, tables


# -------------------------------------------------------------------------- e. the forecast against its replay

def _inputs(rep: dict | None) -> dict | None:
    """What a forecast job says it held (us/tom_paper.run_forecast's report; the replay's lies under 'forecast')."""
    if not rep:
        return None
    f = rep.get("forecast") if isinstance(rep.get("forecast"), dict) and "targets" in rep.get("forecast", {}) else rep
    dates = (f.get("targets") or {}).get("history_dates") or [None, None]
    st = f.get("starters") or {}
    return {"built_utc": rep.get("built_utc"), "targets_last_day": dates[1], "targets_history_rows": (f.get("targets") or {}).get("history_rows"),
            "starter_rows": st.get("rows"), "tonight_rows": st.get("tonight_rows"),
            "hrn_on_card_tonight": st.get("hrn_on_card_tonight"), "hrn_cut": f.get("hrn_cut"),
            "sources_latest": {k: v.get("latest") for k, v in (f.get("leak_guard") or {}).items()} or None}


def forecast_gap(live: pd.DataFrame, replay: pd.DataFrame, live_rep: dict | None = None,
                 replay_rep: dict | None = None) -> dict:
    """The same runner's p_tom_blind in the nightly forecast and in its replay, and the inputs that differ."""
    k = ["bf_market_id", "selection_id"]
    a, b = live.copy(), replay.copy()
    for d in (a, b):
        d["bf_market_id"] = d["bf_market_id"].astype(str)
    j = a[k + ["p_tom_blind"]].merge(b[k + ["p_tom_blind"]], on=k, how="outer", suffixes=("_live", "_replay"), indicator=True)
    both = j[j["_merge"] == "both"]
    diff = (both["p_tom_blind_live"] - both["p_tom_blind_replay"]).abs()
    out: dict = {"runners_live": int(len(a)), "runners_replay": int(len(b)), "in_both": int(len(both)),
                 "live_only": int((j["_merge"] == "left_only").sum()), "replay_only": int((j["_merge"] == "right_only").sum())}
    if len(both):
        per = diff.groupby(both["bf_market_id"]).max()
        out.update({"max_abs_diff": _r(diff.max()), "mean_abs_diff": _r(diff.mean()), "median_abs_diff": _r(diff.median()),
                    "share_of_runners_differing": _r((diff > 1e-6).mean(), 4), "markets": int(len(per)),
                    "markets_differing": int((per > 1e-6).sum()),
                    "corr_log_p": _r(np.corrcoef(np.log(both["p_tom_blind_live"]), np.log(both["p_tom_blind_replay"]))[0, 1], 4)
                    if len(both) > 2 else None})
    li, ri = _inputs(live_rep), _inputs(replay_rep)
    out["inputs"] = {"live": li or NONE, "replay": ri or NONE}
    causes = []
    if li and ri:
        lo, ro = li.get("hrn_on_card_tonight"), ri.get("hrn_on_card_tonight")
        if isinstance(lo, (int, float)) and isinstance(ro, (int, float)) and lo != ro:
            causes.append(f"the night's HRN cards: {lo} runners on a card in the forecast job, {ro} in the replay "
                          "(us/tom_paper_replay.cut_hrn_db drops a morning page fetched again after 13:53 UTC)")
        if li.get("targets_last_day") and ri.get("targets_last_day") and str(li["targets_last_day"]) != str(ri["targets_last_day"]):
            causes.append(f"the targets: to {li['targets_last_day']} in the forecast job, to {ri['targets_last_day']} "
                          "in the replay (the price files of the day before had not arrived at the forecast)")
    out["inputs_that_differ"] = causes or ([NONE + ": a report is missing"] if not (li and ri) else [])
    return out


def forecast_gaps(store, days: list[str]) -> dict:
    """Each day's forecast against its replay, and against its as-live replay where one was run."""
    out = {}
    for day in days:
        live = store.get_parquet(f"{FORECAST_PREFIX}/{day}.parquet")
        if live is None:
            out[day] = f"{NONE}: {store.where(f'{FORECAST_PREFIX}/{day}.parquet')}"
            continue
        lraw = store.get(f"{FORECAST_PREFIX}/{day}.json")
        line = {}
        for name, pre in (("replay", REPLAY_PREFIX), ("replay_as_live", f"{REPLAY_PREFIX}/as_live")):
            rp = store.get_parquet(f"{pre}/forecasts/{day}.parquet")
            if rp is None:
                line[name] = f"{NONE}: {store.where(f'{pre}/forecasts/{day}.parquet')}"
                continue
            rraw = store.get(f"{pre}/{day}.json")
            line[name] = soft(forecast_gap, live, rp, json.loads(lraw) if lraw else None, json.loads(rraw) if rraw else None)
        out[day] = line
    return out


# --------------------------------------------------------------------------------------------------------- the job

PARTS = ("a", "b", "c", "d", "e")


def run(store, root: Root, out: Path, parts=PARTS, tape_days: str = "none", budget_min: float = 150.0,
        features: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"tag": TAG, "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "kind": "diagnostic: descriptive, no rule scored, no trial; S3 read-only, no Betfair", "parts": list(parts)}

    def save():
        (out / "us_review_diag.json").write_text(json.dumps(rep, indent=1, default=str))

    def table(name: str, df) -> None:
        if isinstance(df, pd.DataFrame) and len(df):
            df.to_csv(out / f"{name}.csv", index=False)
            rep.setdefault("tables", {})[f"{name}.csv"] = int(len(df))

    oos = None
    if "a" in parts:
        oos = soft(store.get_parquet, OOS_KEY)
        if not isinstance(oos, pd.DataFrame):
            rep["a_model_by_fold"] = f"{NONE}: {store.where(OOS_KEY)}" if oos is None else oos
            oos = None
        else:
            rep["a_model_by_fold"] = {"source": store.where(OOS_KEY), **soft(model_by_fold, oos)}
            table("model_by_fold", pd.json_normalize(rep["a_model_by_fold"].get("spans") or []))
        save()
    starters = None
    if "b" in parts:
        from us import starters as S
        starters = soft(store.get_parquet, S.STARTERS_KEY)
        if not isinstance(starters, pd.DataFrame):
            rep["b_name_clashes"] = f"{NONE}: {store.where(S.STARTERS_KEY)}" if starters is None else starters
        else:
            rep["b_name_clashes"] = {"source": store.where(S.STARTERS_KEY), **soft(name_clashes, starters)}
        del starters
        save()
    if "c" in parts:
        rep["c_reconcile"] = soft(reconcile, store)
        if isinstance(rep["c_reconcile"].get("days"), dict):
            table("reconcile_by_day", pd.DataFrame([
                {"day": d, "picks": v["picks"]["picks"] if isinstance(v["picks"], dict) else None,
                 "live_lines": v["ledger_live"].get("lines"), "live_references": v["ledger_live"].get("references"),
                 **{f"live_{k}": n for k, n in (v["ledger_live"].get("by_status") or {}).items()},
                 "paper_lines": v["ledger_paper"].get("lines"),
                 "betfair_settled": v["betfair_settled"]["settled"] if isinstance(v["betfair_settled"], dict) else None,
                 "betfair_profit_gbp": v["betfair_settled"]["profit_gbp"] if isinstance(v["betfair_settled"], dict) else None,
                 "review_file_rows": v["review_bets_file"]["rows"] if isinstance(v["review_bets_file"], dict) else None,
                 "review_1217_settled": v["review_1217"]["settled"] if isinstance(v["review_1217"], dict) else None,
                 "reading": v["reading"]} for d, v in rep["c_reconcile"]["days"].items()]))
        save()
    if "e" in parts:
        days = soft(lambda: sorted({k.rsplit("/", 1)[-1][:10] for k in store.listing(FORECAST_PREFIX + "/")
                                    if k.endswith(".parquet")}))
        rep["e_forecast_gap"] = soft(forecast_gaps, store, days) if isinstance(days, list) and days else \
            (f"{NONE}: nothing under {store.where(FORECAST_PREFIX)}/" if isinstance(days, list) else days)
        rep["e_cause"] = "us/tom_paper_replay.py, AS LIVE: the day's HRN cards cut by their last fetch time, and one more day of targets"
        save()
    if "a" in parts and features and oos is not None:              # the heaviest table read (the whole feature table)
        def nan_part():
            d, feats, block_of, info = feature_table(store)
            t = nan_by_fold(d, feats, spans(oos), block_of)
            table("feature_nan_by_fold", t)
            return {**info, "by_span": nan_summary(t)}
        rep["a_feature_nan_by_fold"] = soft(nan_part)
        save()
    if "d" in parts:                                              # last: with tape_days, the longest part
        got = soft(census, store, root, tape_days, budget_min)
        if isinstance(got, tuple):
            rep["d_census"] = got[0]
            for name, df in got[1].items():
                table(name, df)
        else:
            rep["d_census"] = got
        save()
    save()
    return rep


def brief(rep: dict) -> dict:
    """The report's headline for the job summary."""
    out = {"tag": rep.get("tag"), "built_utc": rep.get("built_utc"), "tables": rep.get("tables")}
    a = rep.get("a_model_by_fold")
    if isinstance(a, dict) and a.get("spans"):
        out["a"] = [{k: s.get(k) for k in ("span", "scored", "races", "mae_log_weighted", "winners_logloss",
                                           "benter_gain_beside_bsp")} for s in a["spans"]]
    else:
        out["a"] = a
    n = rep.get("a_feature_nan_by_fold")
    out["a_nan"] = ({k: {"rows": v["rows"], "mean_nan_share_by_block": v["mean_nan_share_by_block"]}
                     for k, v in n["by_span"].items()} if isinstance(n, dict) and "by_span" in n else n)
    out["b"] = rep.get("b_name_clashes")
    c = rep.get("c_reconcile")
    out["c"] = ({"totals": c.get("totals"), "days_where_they_differ": c.get("days_where_they_differ"),
                 "readings": {d: v["reading"] for d, v in c["days"].items()}} if isinstance(c, dict) and "days" in c else c)
    d = rep.get("d_census")
    out["d"] = ({k: d.get(k) for k in ("stream_days", "first_day", "last_day", "market_types_all_days",
                                       "place_markets_all_days", "days_with_a_place_market",
                                       "sp_pool_days_left_for_time")} if isinstance(d, dict) else d)
    e = rep.get("e_forecast_gap")
    out["e"] = ({day: ({n: ({k: g.get(k) for k in ("in_both", "max_abs_diff", "mean_abs_diff", "inputs_that_differ")}
                            if isinstance(g, dict) else g) for n, g in v.items()} if isinstance(v, dict) else v)
                 for day, v in e.items()} if isinstance(e, dict) else e)
    return out


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="out")
    ap.add_argument("--parts", default=",".join(PARTS), help="any of a,b,c,d,e")
    ap.add_argument("--tape-days", default="none",
                    help="part d, the SP bets at the turn: 'none', 'all', or days separated by commas (a night's tape each)")
    ap.add_argument("--budget-min", type=float, default=150.0, help="no new tape day is started after this long")
    ap.add_argument("--no-features", action="store_true", help="part a without the feature table's NaN shares")
    ap.add_argument("--store-root", default="", help="a local folder in place of S3's sources/ (tests)")
    ap.add_argument("--bucket-root", default="", help="a local folder in place of the bucket root (tests)")
    a = ap.parse_args(argv)
    parts = tuple(p.strip() for p in a.parts.split(",") if p.strip())
    if not parts or set(parts) - set(PARTS):
        raise SystemExit(f"--parts: any of {','.join(PARTS)}")
    from sources.common import Store
    rep = run(Store(a.store_root or None), Root(a.bucket_root or None), Path(a.out), parts, a.tape_days,
              a.budget_min, not a.no_features)
    print(json.dumps(brief(rep), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
