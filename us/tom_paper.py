"""The Tom US Model on paper, forward: the T-60 lay (the owner, 10 Dec 2026: "build the paper trade"; ledger
us-tom-paper-1210) and the T-15 back (the owner, 10 Dec 2026: "add the T-15 back to the paper trade"; ledger
us-tom-paper-2-1210). NO MONEY: this module has no route to an order. It reads markets and prices only, through
trading.exchange.BetfairData (whose reader refuses every method but the catalogue, the book and the settled record),
and writes what it would have done to S3.

THE RULES (RULES below), each with the forecast 1 / p_tom_blind (us/tom_model.py's frozen fit, as stored, no
renormalisation), on the last traded price at the mark, which must have changed no more than 5 minutes before the
mark and lie in 1.01-1000; a race with a non-runner trading at the mark is skipped. Every constant is
us/tom_early.py's, by import.

  t_60_lay_t30   the one pass of us-tom-earlyprice-1209 (result line, run 48509827251): 60 minutes before the
                 scheduled off, lay any US thoroughbred WIN runner whose price is below 0.7 x the forecast.
  t_15_back_t50  the closest of us-tom-earlyprice-2-1210 (result line, run 48534386307), which FAILED that test's
                 DSR gate (0.443 against 0.95): 15 minutes before the scheduled off, back any runner whose price is
                 above 1.5 x the forecast. A forward test of a rule that did not pass in backtest.

THE STAKINGS, both recorded and settled on every paper bet of both rules, at both price marks:

  level            PRIMARY, as registered: backer stake GBP1 (a lay's liability = price - 1). The pass rule judges
                   this staking alone.
  to_win           descriptive, backs: stake = TO_WIN_GBP / (price - 1), so a winner's profit is GBP2 before
                   commission and a loser loses the stake.
  fixed_liability  descriptive, lays: backer stake = FIXED_LIABILITY_GBP / (price - 1), so the liability (the loss if
                   the runner wins) is GBP2 and a loser pays the backer stake.

FOUR STEPS, one CLI each:

  --forecast   tonight's runners priced before the off. The catalogue (the us-stream recorder's
               s3 betfair_stream/us/<day>/catalogue.json, us/stream_record.catalogue_record's shape; or a Betfair read)
               is put in the price files' shape and through us/data.build_targets, so tonight's rows carry the same
               Betfair columns as every historic row; appended to s3 sources/us/bsp_targets.parquet (every row dated
               before the day); through us/starters.build (HRN, US_Data and DRF joined, the HRN card from the
               morning's feed); then us/tom_model.predict with the frozen fit (s3 sources/us/tom_model/1209/model/).
               predict blanks every post_off column of the day, reads no later row and cuts every block source to
               rows dated before the day (us/feature_cache.py's rule, its scramble test in tests/). Written to
               s3 sources/us/tom_paper/forecasts/<day>.parquet; s3 sources/us/tom_model/1209/forward/ is not touched.
  --watch      each forecast market's book read (listMarketBook) from WATCH_LEAD_MIN before each rule's mark (T-68
               and T-23), every POLL_SECONDS; the last traded price's age is measured from these reads,
               conservatively (a change first seen at a read is dated at the read before it). At the first read at
               or after a rule's mark the rule is applied; each paper bet is written to s3 under the rule's prefix
               (sources/us/tom_paper/<day>.jsonl for the lay, sources/us/tom_paper/t_15_back_t50/<day>.jsonl for the
               back) with the best available offer on its side and its size, the forecast, the threshold test and
               both stakings, priced two ways: (a) the best offer, the realistic mark, and (b) the last traded price,
               the backtest's. Each passes the desk's risk kernel at the paper stage (desk/risk.py, the rule's
               strategy limits) at its level stake: recorded, never sent. After the off, each marked market's closed
               book is read once for its result and removals.
  --settle     the next morning, each rule in turn: each bet joined to its BSP and result from
               s3 sources/us/bsp_targets.parquet, else from the closed book; CLV against the BSP and P&L after
               commission (us/settle.py, us.config's rate, on each market's net) at both marks and both stakings;
               the running summary rewritten from every settled night.
  --read       the registered read of one tag, once (us.benter.read_guard; the ledger's spec, as last amended before
               any bet, must equal the code's): due at the first night on which the rule's paper-bet bar or
               READ_DAYS racing days are reached.
  --replay     a past day (the owner, 11 Dec 2026: "merge 642 and replay 10 Dec"; us/tom_paper_replay.py): the
               forecasts rebuilt by --forecast's code with every source cut before the day, both rules applied to the
               night's RECORDED book (the stream review's runner table), settled at the BSP and result. A replay uses
               the recorded book, not a live decision, so it cannot be a paper bet: every record is marked
               replay: true, it is written under s3 sources/us/tom_paper/replay/ only, adds no ledger line and no
               trial, and the registered reads ignore it. No Betfair at all.

A pass promotes a rule only to GBP2 live tracking, behind the owner's ask and desk/risk limits. Nothing here does.

THE RENORMALISED LINES (the owner, 17 Dec 2026: "work all improvements"; US review 17 Dec 2026, action 7; ledgers
us-tom-paper-renorm-1217 for the lay and us-tom-paper-renorm-2-1217 for the back; RENORM_RULES below). The same two
rules, the same watch, the same reads of the book, with one change: the forecast is 1 / p_renorm, where p_renorm is
p_tom_blind divided by the sum of p_tom_blind over the race's forecast runners that are ACTIVE in the book at the
mark. Each race's mark line records the share of probability removed (p_removed_share). They are new lines under new
tags and new prefixes (s3 sources/us/tom_paper/renorm/<rule>/): the two registered lines above, their records and
their reads are not touched. Their pass rule adds the deflated Sharpe (us/gate.py) to the three tests above.

THE SUMMARY also carries, for every line, the mean CLV at each price mark with its 90% whole-market interval and a
flag once that interval is wholly below zero after CLV_FLAG_BETS bets (the review's stop rule for price-timing
rules). A flag only: it stops nothing and is no part of any registered read. THE FORECAST JSON also carries the
share of each model feature that is NaN tonight (feature_coverage); descriptive.

    python -m us.tom_paper --forecast --date 2026-12-11 --catalogue s3 --out out/
    python -m us.tom_paper --watch --date 2026-12-11 --until 04:45 --out out/
    python -m us.tom_paper --settle --date 2026-12-11 --out out/
    python -m us.tom_paper --read --tag us-tom-paper-2-1210 --out out/
    python -m us.tom_paper --replay --date 2026-12-10 --catalogue s3 --tape s3 --out out/
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us import config
from us import tom_early as E
from us.gate import DSR_PASS                                  # research/overfit.py's bar for the deflated Sharpe

log = logging.getLogger(__name__)

TAG = "us-tom-paper-1210"
TAG2 = "us-tom-paper-2-1210"
SOURCE_TAG = E.TAG
SOURCE_RULE = "t_60_lay_t30"
SOURCE_TAG2 = E.TAG2
SOURCE_RULE2 = "t_15_back_t50"
STRATEGY_ID = "horse-us-tom-paper"
STRATEGY_ID2 = "horse-us-tom-paper-back"
PREFIX = "us/tom_paper"
MODEL_PREFIX = "us/tom_model/1209/model"
CATALOGUE_KEY = "betfair_stream/us/{day}/catalogue.json"      # the us-stream recorder's, bucket root (not sources/)
_RULE = next(r for r in E.RULES if r["rule"] == SOURCE_RULE)
_RULE2 = next(r for r in E.RULES2 if r["rule"] == SOURCE_RULE2)
MARK_MIN = E.MARK_MIN[_RULE["mark"]]                          # 60
THRESHOLD = _RULE["threshold"]                                # 0.30: lay where price < (1 - 0.30) x forecast
FACTOR = 1.0 - THRESHOLD
MARK_MIN2 = E.MARK_MIN[_RULE2["mark"]]                        # 15
THRESHOLD2 = _RULE2["threshold"]                              # 0.50: back where price > (1 + 0.50) x forecast
FACTOR2 = 1.0 + THRESHOLD2
PRICE_MIN, PRICE_MAX, FRESH_MIN = E.PRICE_MIN, E.PRICE_MAX, E.FRESH_MIN
COMMISSION = config.COMMISSION_US
#: the primary staking, level: backer stake GBP1 on every bet of both rules
BACKER_STAKE = 1.0
#: the descriptive stakings (the owner, 10 Dec 2026: "What about variable stakes? Where we back to win a certain
#: amount based on odds"): a back stakes TO_WIN_GBP / (price - 1) to win GBP2; a lay accepts a backer stake of
#: FIXED_LIABILITY_GBP / (price - 1), so its liability is GBP2
TO_WIN_GBP = 2.0
FIXED_LIABILITY_GBP = 2.0
#: paper caps, for reporting only: a lay whose liability is above this is flagged; the night's liability is totalled
LIABILITY_FLAG_GBP = 20.0
#: fill feasibility: the best offer's size (backers' stake) at the mark is at least this on FILL_SHARE of bets
FILL_STAKE_GBP = 2.0
FILL_SHARE = 0.80
READ_LAYS, READ_DAYS = 300, 60
READ_BACKS = 1000
WATCH_LEAD_MIN = 8.0          # reads start this long before the mark (more than FRESH_MIN, so a fresh change is seen)
POLL_SECONDS = 20.0
LATE_SECONDS = 120.0          # no read within this long after the mark: the market's mark is missed (counted)
CLOSED_AFTER_MIN = 20.0       # a marked market's closed book is read this long after its scheduled off
NONE = "no data found"

MARKS = {"best_offer": "the best available offer on the bet's side at the mark (realistic)",
         "ltp": "the last traded price at the mark (the backtest's measure)"}

STAKINGS = {
    "level": "primary, as registered: backer stake GBP1 on every bet (a lay's liability = price - 1); the pass rule "
             "judges this staking alone",
    "to_win": "descriptive, backs: stake = GBP2 / (price - 1), so a winner's profit is GBP2 before commission and a "
              "loser loses the stake; never judged",
    "fixed_liability": "descriptive, lays: backer stake = GBP2 / (price - 1), so the liability (the loss if the "
                       "runner wins) is GBP2 and a loser pays the backer stake; never judged",
}

#: each rule: its tag, side, mark, factor, desk strategy, S3 prefix, read bar and descriptive staking
RULES = {
    SOURCE_RULE: {"id": SOURCE_RULE, "tag": TAG, "side": "lay", "mark_min": MARK_MIN, "factor": FACTOR,
                  "test": f"ltp < {FACTOR} x forecast_bsp", "strategy": STRATEGY_ID, "prefix": PREFIX,
                  "read_bets": READ_LAYS, "read_days": READ_DAYS, "variable": "fixed_liability",
                  "variable_gbp": FIXED_LIABILITY_GBP},
    SOURCE_RULE2: {"id": SOURCE_RULE2, "tag": TAG2, "side": "back", "mark_min": MARK_MIN2, "factor": FACTOR2,
                   "test": f"ltp > {FACTOR2} x forecast_bsp", "strategy": STRATEGY_ID2,
                   "prefix": f"{PREFIX}/{SOURCE_RULE2}", "read_bets": READ_BACKS, "read_days": READ_DAYS,
                   "variable": "to_win", "variable_gbp": TO_WIN_GBP},
}
LAY, BACK = RULES[SOURCE_RULE], RULES[SOURCE_RULE2]

#: the renormalised lines (the owner, 17 Dec 2026: "work all improvements"): the same two rules on the forecast
#: renormalised over the runners ACTIVE at the mark, each under its own tag, desk strategy and S3 prefix. RULES above
#: is not changed, so everything that walks RULES (the replay) sees the two registered lines only.
TAG_R = "us-tom-paper-renorm-1217"
TAG_R2 = "us-tom-paper-renorm-2-1217"
STRATEGY_ID_R = "horse-us-tom-paper-renorm"
STRATEGY_ID_R2 = "horse-us-tom-paper-renorm-back"
RENORM_SUFFIX = "_renorm"
RENORM_RULES = {
    SOURCE_RULE + RENORM_SUFFIX: {**LAY, "id": SOURCE_RULE + RENORM_SUFFIX, "tag": TAG_R, "strategy": STRATEGY_ID_R,
                                  "prefix": f"{PREFIX}/renorm/{SOURCE_RULE}", "renorm": True, "dsr": True,
                                  "test": f"ltp < {FACTOR} x forecast_bsp (renormalised over active runners)"},
    SOURCE_RULE2 + RENORM_SUFFIX: {**BACK, "id": SOURCE_RULE2 + RENORM_SUFFIX, "tag": TAG_R2,
                                   "strategy": STRATEGY_ID_R2, "prefix": f"{PREFIX}/renorm/{SOURCE_RULE2}",
                                   "renorm": True, "dsr": True,
                                   "test": f"ltp > {FACTOR2} x forecast_bsp (renormalised over active runners)"},
}
LAY_R, BACK_R = RENORM_RULES[SOURCE_RULE + RENORM_SUFFIX], RENORM_RULES[SOURCE_RULE2 + RENORM_SUFFIX]
#: every paper line: the two registered on 10 Dec first, then the two renormalised ones
ALL_RULES = {**RULES, **RENORM_RULES}
BY_TAG = {r["tag"]: r for r in ALL_RULES.values()}
#: the summary's CLV flag (US review 17 Dec 2026, section 7: "stop if mean CLV at the price taken has a 90% interval
#: wholly below zero after 100 bets"): reported, never acted on by this module
CLV_FLAG_BETS = 100

#: what the registration fixes (as amended before any lay); --read refuses to run if the ledger's spec differs
SPEC = {"source": f"{SOURCE_TAG} {SOURCE_RULE} (result line, run 48509827251)",
        "rule": {"mark_minutes_before_scheduled_off": MARK_MIN, "side": "lay", "test": "ltp < 0.7 x forecast_bsp",
                 "factor": FACTOR, "forecast": "1 / p_tom_blind, us/tom_model.py frozen fit, as stored",
                 "price_range": [PRICE_MIN, PRICE_MAX], "fresh_min": FRESH_MIN,
                 "skip": "a race with a non-runner trading at the mark"},
        "price_marks": list(MARKS), "sizing": "backer-staked GBP1 (liability = price - 1)",
        "staking": {"primary": "level", "descriptive": ["fixed_liability"], "level": STAKINGS["level"],
                    "fixed_liability": STAKINGS["fixed_liability"], "fixed_liability_gbp": FIXED_LIABILITY_GBP,
                    "judged": "level only", "settled_at": "both price marks, commission on each market's net"},
        "caps_reporting_only": {"backer_stake": BACKER_STAKE, "flag_liability_over": LIABILITY_FLAG_GBP,
                                "night_liability_total": True},
        "read": {"lays": READ_LAYS, "racing_days": READ_DAYS, "rule": "once, at whichever comes first"},
        "pass": {"clv_best_offer_ci90_above_zero": True, "roi_after_commission_best_offer_ci90_above_zero": True,
                 "fill_stake_gbp": FILL_STAKE_GBP, "fill_share_at_least": FILL_SHARE},
        "commission": COMMISSION, "ci": E.CI, "bootstrap": {"n": E.BOOT_N, "seed": E.BOOT_SEED, "unit": "markets"}}

SPEC2 = {"source": f"{SOURCE_TAG2} {SOURCE_RULE2} (result line, run 48534386307; FAILED that test's DSR gate)",
         "rule": {"mark_minutes_before_scheduled_off": MARK_MIN2, "side": "back", "test": "ltp > 1.5 x forecast_bsp",
                  "factor": FACTOR2, "forecast": "1 / p_tom_blind, us/tom_model.py frozen fit, as stored",
                  "price_range": [PRICE_MIN, PRICE_MAX], "fresh_min": FRESH_MIN,
                  "skip": "a race with a non-runner trading at the mark"},
         "price_marks": list(MARKS),
         "staking": {"primary": "level", "descriptive": ["to_win"], "level": STAKINGS["level"],
                     "to_win": STAKINGS["to_win"], "to_win_gbp": TO_WIN_GBP,
                     "judged": "level only", "settled_at": "both price marks, commission on each market's net"},
         "read": {"backs": READ_BACKS, "racing_days": READ_DAYS, "rule": "once, at whichever comes first"},
         "pass": {"clv_best_offer_ci90_above_zero": True, "roi_after_commission_best_offer_ci90_above_zero": True,
                  "fill_stake_gbp": FILL_STAKE_GBP, "fill_share_at_least": FILL_SHARE},
         "commission": COMMISSION, "ci": E.CI, "bootstrap": {"n": E.BOOT_N, "seed": E.BOOT_SEED, "unit": "markets"}}

RENORM_FORECAST = ("1 / p_renorm, p_renorm = p_tom_blind / the sum of p_tom_blind over the race's forecast runners "
                   "ACTIVE in the book at the mark (us/tom_model.py frozen fit)")
RENORM_PASS = {"dsr_at_least": DSR_PASS,
               "dsr_series": "daily net after commission at the best offer, level stakes; us/gate.py, every US trial"}


def _renorm_spec(base: dict, source: str) -> dict:
    """A registered line's spec with the renormalised forecast and the deflated Sharpe added to the pass rule; the
    rule's mark, side, factor, price range, freshness and skip, the read and the bootstrap are the base's."""
    sp = json.loads(json.dumps(base))
    sp["source"] = source
    sp["rule"]["forecast"] = RENORM_FORECAST
    sp["pass"] = {**sp["pass"], **RENORM_PASS}
    return sp


SPEC_R = _renorm_spec(SPEC, f"{TAG} ({SOURCE_RULE}), the forecast renormalised over the runners active at the mark")
SPEC_R2 = _renorm_spec(SPEC2, f"{TAG2} ({SOURCE_RULE2}), the forecast renormalised over the runners active at the mark")

SPECS = {TAG: SPEC, TAG2: SPEC2, TAG_R: SPEC_R, TAG_R2: SPEC_R2}


def _r(x, n: int = 4):
    return E._r(x, n)


def _utc(s) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)


def _z(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------------- the stakings

def stake_level(side: str, price: float) -> float:
    """The primary staking: the backer's stake is GBP1, whatever the price, on either side."""
    return BACKER_STAKE


def stake_to_win(price: float) -> float:
    """A back's descriptive staking: the stake that wins TO_WIN_GBP (before commission) if the runner wins."""
    return TO_WIN_GBP / (float(price) - 1.0)


def stake_fixed_liability(price: float) -> float:
    """A lay's descriptive staking: the backer's stake whose liability (the loss if the runner wins) is
    FIXED_LIABILITY_GBP."""
    return FIXED_LIABILITY_GBP / (float(price) - 1.0)


def stake_variable(side: str, price: float) -> float:
    """The descriptive staking on the bet's side: to win GBP2 on a back, GBP2 liability on a lay."""
    return stake_to_win(price) if side == "back" else stake_fixed_liability(price)


def gross(side: str, price: float, stake: float, won: int) -> float:
    """A bet's P&L before commission: a back wins stake x (price - 1) or loses the stake; a lay loses
    stake x (price - 1) or wins the stake. Commission is charged on each market's net (us/settle.py), not here."""
    if side == "back":
        return stake * (price - 1) if won else -stake
    return -stake * (price - 1) if won else stake

# ---------------------------------------------------------------------------------------------------- the forecast

def catalogue_raw(cat: list[dict]) -> pd.DataFrame:
    """The catalogue (us/stream_record.catalogue_record's shape) -> rows in the price files' shape (au.data.KEEP), so
    us/data.build_targets reads tonight's markets exactly as it reads history. WIN markets only. The price files'
    EVENT_ID is the market id without '1.'; EVENT_DT is the scheduled off in UK time; SELECTION_NAME carries the
    cloth number ('3. Name'); BSP, the result and the money are not known and are left empty."""
    from zoneinfo import ZoneInfo
    uk = ZoneInfo("Europe/London")
    rows = []
    for m in cat:
        if str(m.get("type") or "WIN") != "WIN" or not m.get("market_id") or not m.get("start"):
            continue
        off = _utc(m["start"]).astimezone(uk)
        for r in m.get("runners") or []:
            name, cloth = str(r.get("name") or ""), r.get("cloth")
            if cloth not in (None, "") and not name[:1].isdigit():
                name = f"{cloth}. {name}"
            rows.append({"EVENT_ID": str(m["market_id"]).removeprefix("1."), "MENU_HINT": m.get("event_name") or "",
                         "EVENT_NAME": m.get("market_name") or "", "EVENT_DT": off.strftime("%d-%m-%Y %H:%M"),
                         "SELECTION_ID": str(r.get("selection_id")), "SELECTION_NAME": name, "WIN_LOSE": "",
                         "BSP": "", "PPTRADEDVOL": "", "IPTRADEDVOL": "", "FILE": "catalogue"})
    return pd.DataFrame(rows, columns=["EVENT_ID", "MENU_HINT", "EVENT_NAME", "EVENT_DT", "SELECTION_ID",
                                       "SELECTION_NAME", "WIN_LOSE", "BSP", "PPTRADEDVOL", "IPTRADEDVOL", "FILE"])


def tonight(cat: list[dict], day: str) -> tuple[pd.DataFrame, dict]:
    """Tonight's target-shaped rows (us/data.build_targets on the catalogue) dated ``day``, and the count."""
    from us import data as D
    raw = catalogue_raw(cat)
    rep: dict = {"catalogue_markets": len(cat), "win_runner_rows": int(len(raw))}
    if raw.empty:
        rep["rows_out"] = 0
        return pd.DataFrame(), rep
    t, br = D.build_targets(raw)
    rep["build_targets"] = {k: br[k] for k in ("rows_in", "rows_out", "dropped", "nulls") if k in br}
    other = t["meeting_date"] != day
    rep["dropped_not_dated_the_day"] = int(other.sum())
    t = t[~other].reset_index(drop=True)
    rep["rows_out"], rep["markets_out"] = int(len(t)), int(t["market_id"].nunique()) if len(t) else 0
    return t, rep


def history_plus_tonight(targets: pd.DataFrame, today: pd.DataFrame, day: str) -> tuple[pd.DataFrame, dict]:
    """Every target row dated before ``day``, then tonight's rows. A target row dated on or after the day is
    dropped (none should be there: the price files arrive after racing); a key in both is an error."""
    h = targets[targets["meeting_date"].astype(str).str[:10] < day]
    rep = {"history_rows": int(len(h)), "history_dropped_on_or_after_the_day": int(len(targets) - len(h)),
           "history_dates": [str(h["meeting_date"].min()), str(h["meeting_date"].max())] if len(h) else None}
    both = pd.concat([h, today], ignore_index=True)
    dup = int(both.duplicated(["market_id", "selection_id"]).sum())
    if dup:
        raise ValueError(f"{dup} tonight's (market, selection) keys are already in the targets")
    return both, rep


def forecast_frame(pred: pd.DataFrame, cat: list[dict]) -> pd.DataFrame:
    """predict's rows with the Betfair market id, the scheduled off (UTC) and the forecast BSP = 1 / p_tom_blind."""
    off = {str(m["market_id"]).removeprefix("1."): m.get("start") for m in cat if m.get("market_id")}
    p = pred.copy()
    p["bf_market_id"] = "1." + p["market_id"].astype(str)
    p["off_utc"] = p["market_id"].astype(str).map(off)
    p["forecast_bsp"] = 1.0 / pd.to_numeric(p["p_tom_blind"], errors="coerce")
    p["runners_priced"] = p.groupby("market_id")["selection_id"].transform("size")
    return p


def feature_coverage(X: pd.DataFrame, model) -> dict:
    """The share of tonight's runners with no value (NaN) in each feature the frozen fit reads, by feature and by
    block, worst first. Descriptive: it changes no forecast. The training share is given beside it only where the
    frozen model holds one (meta.feature_nan_share); the fit of 9 Dec 2026 holds none, so the table is tonight's
    alone and says so. No training share is estimated here."""
    block_of = {c: b for b, cols in (model.blocks or {}).items() for c in cols}
    train = (model.meta or {}).get("feature_nan_share")
    train = train if isinstance(train, dict) else None
    rows = []
    for c in model.feats:
        r = {"feature": c, "block": block_of.get(c, "m0"),
             "nan_share_tonight": _r(float(X[c].isna().mean()), 4) if c in X else None}
        if train is not None:
            r["nan_share_training"] = _r(train.get(c), 4) if train.get(c) is not None else None
        rows.append(r)
    rows.sort(key=lambda r: (-(r["nan_share_tonight"] if r["nan_share_tonight"] is not None else 2.0), r["feature"]))
    blocks: dict = {}
    for r in rows:
        b = blocks.setdefault(r["block"], {"features": 0, "all_nan_tonight": 0, "_sum": 0.0})
        b["features"] += 1
        b["all_nan_tonight"] += int(r["nan_share_tonight"] == 1.0)
        b["_sum"] += r["nan_share_tonight"] or 0.0
    by_block = {k: {"features": v["features"], "all_nan_tonight": v["all_nan_tonight"],
                    "mean_nan_share_tonight": _r(v["_sum"] / v["features"], 4)} for k, v in sorted(blocks.items())}
    return {"runners": int(len(X)), "features": len(rows),
            "training": ("the frozen model's meta.feature_nan_share" if train is not None else
                         f"{NONE}: the frozen model holds no NaN share from training; tonight's shares only"),
            "features_all_nan_tonight": [r["feature"] for r in rows if r["nan_share_tonight"] == 1.0],
            "by_block": by_block, "by_feature": rows,
            "note": "descriptive: the share of tonight's runners with no value in each feature the frozen fit reads"}


def load_model(store, tmp: Path):
    from us import tom_model as T
    folder = tmp / "tom_model"
    folder.mkdir(parents=True, exist_ok=True)
    keys = [k for k in store.listing(MODEL_PREFIX + "/")]
    if not keys:
        raise SystemExit(f"{NONE}: {store.where(MODEL_PREFIX)}/")
    for k in keys:
        (folder / Path(k).name).write_bytes(store.get(k))
    return T.TomModel.load(folder), keys


def read_catalogue_s3(day: str, wait_s: float = 0.0, every: float = 60.0, clock=time.monotonic, sleep=time.sleep):
    """The us-stream recorder's catalogue of the day (s3 betfair_stream/us/<day>/catalogue.json), waiting up to
    ``wait_s`` for it. None if it never arrives."""
    from betfair_recorder import bucket, s3_client
    s3, end = s3_client(), clock() + wait_s
    while True:
        try:
            return json.loads(s3.get_object(Bucket=bucket(), Key=CATALOGUE_KEY.format(day=day))["Body"].read())
        except Exception as exc:
            if clock() >= end:
                log.warning("catalogue not read (%s)", exc)
                return None
        sleep(every)


def read_catalogue_betfair(day: str) -> list[dict]:
    """The catalogue read from Betfair, read-only (betfair_recorder.read_catalogue over us/stream_record's window)."""
    from betfair_recorder import read_catalogue
    from trading.exchange import BetfairData
    from us.stream_record import COUNTRIES, HORSE_RACING, catalogue_record, window
    data = BetfairData(source="us_tom_paper")
    data.login()
    start, end = window(date.fromisoformat(day))
    return catalogue_record(read_catalogue(data, start, end, ("WIN",), COUNTRIES, event_type=HORSE_RACING))


def run_forecast(day: str, cat: list[dict], store, tmp: Path, sources: dict[str, str], drf: str | None,
                 cut_before_day: bool = False, as_live: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """The day's forecasts. ``cut_before_day`` (--replay of a past day): every source is first cut to what the
    forecast job would have held before racing (us/tom_paper_replay.py: the targets, US_Data, each block source and
    the HRN database), and a row dated on or after the day that survives stops the run (leak_guard).
    ``as_live`` (--replay --as-live only; read only with ``cut_before_day``, so the forecast job never takes it):
    us/tom_paper_replay.live_inputs of the day. The targets are cut to the last day the forecast job held and the
    HRN database at its build time with the day's morning cards kept (us/tom_paper_replay.py, AS LIVE)."""
    as_live = as_live if cut_before_day else None
    from us import feature_cache as FC
    from us import starters as S
    from us import tom_model as T
    from us.us_data import CLEAN_KEY
    rep: dict = {"day": day}
    today, rep["tonight"] = tonight(cat, day)
    if today.empty:
        raise SystemExit(f"{NONE}: no US WIN runner dated {day} in the catalogue")
    targets = store.get_parquet(config.TARGETS_KEY)
    if targets is None:
        raise SystemExit(f"{NONE}: {store.where(config.TARGETS_KEY)}")
    if as_live and as_live.get("targets_last"):
        late = ((targets["meeting_date"].astype(str).str[:10] > as_live["targets_last"])
                & (targets["meeting_date"].astype(str).str[:10] < day))
        rep["as_live"] = {**as_live, "targets_rows_dropped_after_the_live_last_day": int(late.sum())}
        targets = targets[~late]
    both, rep["targets"] = history_plus_tonight(targets, today, day)
    hrn_path = str(tmp / "hrn.sqlite")
    from us.hrn_feed import S3_KEY as HRN_KEY            # the HRN feed's database (us/hrn_join.fetch_db's key)
    raw_hrn = store.get(HRN_KEY)
    hrn = None
    if raw_hrn:
        Path(hrn_path).write_bytes(raw_hrn)
        if cut_before_day:
            from us import tom_paper_replay as R
            whole = str(tmp / "hrn_whole.sqlite")
            Path(hrn_path).replace(whole)
            rep["hrn_cut"] = (R.cut_hrn_db(whole, hrn_path, day, as_live.get("at_utc"), keep_day_morning=True)
                              if as_live else R.cut_hrn_db(whole, hrn_path, day))
        hrn = S.read_hrn(hrn_path)
    rep["hrn_db"] = store.where(HRN_KEY) if raw_hrn else f"{NONE}: {store.where(HRN_KEY)}"
    clean = store.get_parquet(CLEAN_KEY)
    if cut_before_day:
        from us import tom_paper_replay as R
        clean = R.cut_frame(clean, "date", day)
    st, srep = S.build(both, hrn, clean, S.read_drf(drf) if drf and Path(drf).exists() else None)
    rep["starters"] = {"sources": {k: (v if isinstance(v, str) else "joined") for k, v in srep["sources"].items()},
                       "rows": int(len(st)), "tonight_rows": int((st["meeting_date"] == day).sum()),
                       "hrn_on_card_tonight": int((st.loc[st["meeting_date"] == day, "hrn_on_card"] == 1).sum())
                       if "hrn_on_card" in st else NONE}
    model, rep["model_files"] = load_model(store, tmp)
    rep["blocks"] = list(model.blocks)
    srcs = {}
    for name, arg in sources.items():
        srcs[name] = FC.SOURCES[name]["load"](hrn_path if (arg == "s3" and name == "hrn_history") else arg)
    if cut_before_day:
        from us import tom_paper_replay as R
        srcs = {n: R.cut_frame(v, FC.SOURCES[n]["date_col"], day) for n, v in srcs.items()}
        hist = both[both["meeting_date"].astype(str).str[:10] < day]
        rep["leak_guard"] = R.leak_guard(day, {
            "targets_history": (hist, "meeting_date"), "us_data_clean": (clean, "date"),
            "starters_history": (st[st["meeting_date"].astype(str).str[:10] != day], "meeting_date"),
            **{f"source_{n}": (v, FC.SOURCES[n]["date_col"]) for n, v in srcs.items()}})
    seen: dict = {}                       # the feature rows predict hands the fit, kept for the coverage table only
    fit_frame = model.predict_frame

    def tap(X, *args, **kw):
        seen["X"] = X
        return fit_frame(X, *args, **kw)
    model.predict_frame = tap
    try:
        pred = T.predict(day, st, model, srcs)
    finally:
        del model.predict_frame
    p = forecast_frame(pred, cat)
    rep["forecast"] = {"runners": int(len(p)), "races": int(p["market_id"].nunique()),
                       "runners_with_a_forecast": int((p["forecast_bsp"] > 1).sum()),
                       "tonight_rows_not_priced": int(rep["starters"]["tonight_rows"] - len(p)),
                       "races_sum_p_tom_blind_1": bool(np.allclose(p.groupby("market_id")["p_tom_blind"].sum(), 1.0))}
    try:                                  # after the forecast block, so the long table does not push it down the page
        rep["feature_coverage"] = feature_coverage(seen["X"], model)
    except Exception as exc:              # the table is descriptive: it never stops a forecast
        rep["feature_coverage"] = f"{NONE}: the coverage table was not built ({exc})"
    return p, rep


# ------------------------------------------------------------------------------------------------------- the watch

def kernel():
    """The desk's risk kernel at the paper stage on both rules' strategies as registered (desk/risk.py, paper=True):
    every paper bet is checked as an intent at its level stake and recorded; nothing is sent. A registry that does
    not load both strategies at the paper stage stops the watch before any mark (fails safe)."""
    from desk.registry import load
    from desk.risk import DeskState, RiskKernel
    strategies, errs = load()
    out = []
    for sid in (STRATEGY_ID, STRATEGY_ID2):
        s = next((x for x in strategies if x.id == sid), None)
        if s is None or s.stage != "paper":
            raise SystemExit(f"{sid} not loaded at the paper stage ({errs[:3]}): no paper trade")
        out.append(s)
    return RiskKernel(out, envelope=None, state=DeskState(), paper=True)


def kernel_renorm():
    """The renormalised lines' own risk kernel at the paper stage, with its own state, so nothing they record can
    reach a check of the two registered lines. A strategy that does not load at the paper stage is left out with a
    warning and its line is not watched (main); the two registered lines run as before either way."""
    from desk.registry import load
    from desk.risk import DeskState, RiskKernel
    strategies, _ = load()
    out = []
    for sid in (STRATEGY_ID_R, STRATEGY_ID_R2):
        s = next((x for x in strategies if x.id == sid), None)
        if s is not None and s.stage == "paper":
            out.append(s)
        else:
            log.warning("%s not loaded at the paper stage: its line is not watched", sid)
    return RiskKernel(out, envelope=None, state=DeskState(), paper=True)


def _offer(q, side: str):
    """The best available offer on the bet's side: the best price to back at for a back, to lay at for a lay."""
    o = q.best_back if side == "back" else q.best_lay
    return (float(o[0]), float(o[1])) if o else (None, None)


def _depth3(q, side: str) -> float:
    ladder = (q.back if side == "back" else q.lay) or []
    return round(sum(x[1] for x in list(ladder)[:3]), 2)


class Watch:
    """One rule's night: the reads before each market's mark, the decision at it, the closed book after the off."""

    def __init__(self, day: str, fc: pd.DataFrame, risk=None, done: set | None = None, rule: dict | None = None):
        self.day = day
        self.rule = rule or LAY
        f = fc[pd.to_numeric(fc["forecast_bsp"], errors="coerce") > 1].copy()
        self.fc = {(str(r.bf_market_id), int(r.selection_id)): r for r in f.itertuples(index=False)}
        self.off = {str(m): _utc(o) for m, o in zip(f["bf_market_id"], f["off_utc"]) if isinstance(o, str) and o}
        self.priced = f.groupby("bf_market_id")["selection_id"].size().to_dict()
        self.ltp: dict[str, dict[int, tuple]] = {}         # market -> sid -> (ltp, changed_at or None)
        self.last_read: dict[str, datetime] = {}
        self.traded: dict[str, set] = {}                    # market -> sids seen with a last traded price
        self.done = set(done or ())
        self.closed_done: set = set()
        self.bets: list[dict] = []
        self.marks: list[dict] = []
        self.closed: list[dict] = []
        self.risk = risk

    @property
    def side(self) -> str:
        return self.rule["side"]

    def mark_of(self, mid: str) -> datetime:
        return self.off[mid] - timedelta(minutes=self.rule["mark_min"])

    def to_watch(self, now: datetime) -> list[str]:
        return sorted(m for m in self.off if m not in self.done
                      and self.mark_of(m) - timedelta(minutes=WATCH_LEAD_MIN) <= now)

    def observe(self, mid: str, book, now: datetime) -> None:
        """One read: each runner's last traded price, and when it changed. A change first seen now happened after
        the previous read, so it is dated at the previous read (the age is never under the true age); a price seen
        on the first read has no known change time."""
        prev_t = self.last_read.get(mid)
        st = self.ltp.setdefault(mid, {})
        tr = self.traded.setdefault(mid, set())
        for sid, q in book.runners.items():
            p = q.last_traded
            if p is not None:
                tr.add(int(sid))
            old = st.get(int(sid))
            if old is None:
                st[int(sid)] = (p, None)
            elif p != old[0]:
                st[int(sid)] = (p, prev_t)
        self.last_read[mid] = now

    def age_min(self, mid: str, sid: int, now: datetime) -> float | None:
        _, at = self.ltp.get(mid, {}).get(int(sid), (None, None))
        return None if at is None else (now - at).total_seconds() / 60.0

    def hits(self, price: float | None, forecast: float) -> bool:
        """The rule's threshold test: a lay below factor x forecast, a back above it."""
        if price is None:
            return False
        lim = self.rule["factor"] * forecast
        return price > lim if self.side == "back" else price < lim

    def decide(self, mid: str, book, now: datetime) -> dict:
        """The rule at the mark, on the first read at or after it. Returns the mark line (counts and reason)."""
        mark = self.mark_of(mid)
        line = {"rule": self.rule["id"], "market_id": mid, "off_utc": _z(self.off[mid]), "mark_utc": _z(mark),
                "read_utc": _z(now), "runners_priced": int(self.priced.get(mid, 0)), "bets": 0}
        self.done.add(mid)
        if (now - mark).total_seconds() > LATE_SECONDS:
            return {**line, "skipped": "no read within the grace after the mark"}
        if book.inplay or str(book.status) != "OPEN":
            return {**line, "skipped": f"market {book.status}{' in play' if book.inplay else ''} at the mark"}
        removed = [int(s) for s, q in book.runners.items() if str(q.status) == "REMOVED"]
        line["runners_active"] = int(sum(1 for q in book.runners.values() if str(q.status) == "ACTIVE"))
        traded_nr = [s for s in removed if s in self.traded.get(mid, set())
                     or book.runners[s].last_traded is not None]
        if traded_nr:
            return {**line, "skipped": "a non-runner trading at the mark", "non_runners_traded": traded_nr}
        traded_at_mark = sorted(int(s) for s, q in book.runners.items() if q.last_traded is not None)
        line["traded_at_mark"] = traded_at_mark
        why: dict[str, int] = {}
        rn = None
        if self.rule.get("renorm"):
            rn = self.renorm(mid, book)
            line.update({k: _r(rn[k], 6) for k in ("p_forecast_sum", "p_active_sum", "p_removed_share")})
            line.update({k: rn[k] for k in ("forecast_runners", "forecast_runners_active",
                                            "forecast_runners_not_active")})
            if not rn["p_active_sum"] > 0:
                return {**line, "skipped": "no active runner with a forecast at the mark"}
        for sid, q in book.runners.items():
            if str(q.status) != "ACTIVE":
                continue
            f = self.fc.get((mid, int(sid)))
            if f is None:
                why["runner without a forecast"] = why.get("runner without a forecast", 0) + 1
                continue
            ltp, age = q.last_traded, self.age_min(mid, sid, now)
            if ltp is None:
                why["no price at the mark"] = why.get("no price at the mark", 0) + 1
                continue
            ltp = float(ltp)
            if not PRICE_MIN <= ltp <= PRICE_MAX:
                why["price outside the range"] = why.get("price outside the range", 0) + 1
                continue
            if age is None or age > FRESH_MIN:
                why["price older than 5 min or of unknown age"] = why.get("price older than 5 min or of unknown age", 0) + 1
                continue
            if rn is None:
                if not self.hits(ltp, float(f.forecast_bsp)):
                    continue
                self.bets.append(self.record(mid, int(sid), f, q, ltp, age, now, traded_at_mark))
            else:
                fb = rn["p_active_sum"] / float(f.p_tom_blind)          # 1 / (p_tom_blind / p_active_sum)
                if not self.hits(ltp, fb):
                    continue
                self.bets.append(self.record(mid, int(sid), f, q, ltp, age, now, traded_at_mark, fb=fb, rn=rn))
            line["bets"] += 1
        line["not_takeable"] = why
        return line

    def renorm(self, mid: str, book) -> dict:
        """The race's forecast probability at the mark: the sum of p_tom_blind over every forecast runner of the
        market (as stored: 1 within float error when every catalogue runner was priced), the sum over those ACTIVE
        in the book now, and the share removed, 1 - active / all. A forecast runner the book does not list counts
        as not active. An ACTIVE runner with no forecast holds no forecast probability and is counted by decide."""
        active = {int(s) for s, q in book.runners.items() if str(q.status) == "ACTIVE"}
        mine = {s: float(r.p_tom_blind) for (m, s), r in self.fc.items() if m == mid}
        p_all = float(sum(mine.values()))
        p_act = float(sum(p for s, p in mine.items() if s in active))
        return {"p_forecast_sum": p_all, "p_active_sum": p_act,
                "p_removed_share": max(0.0, 1.0 - p_act / p_all) if p_all > 0 else None,
                "forecast_runners": len(mine), "forecast_runners_active": sum(1 for s in mine if s in active),
                "forecast_runners_not_active": sorted(s for s in mine if s not in active)}

    def record(self, mid: str, sid: int, f, q, ltp: float, age: float, now: datetime, traded_at_mark: list,
               fb: float | None = None, rn: dict | None = None) -> dict:
        side, rule = self.side, self.rule
        best_p, best_s = _offer(q, side)
        fb = float(f.forecast_bsp) if fb is None else float(fb)
        rec = {"tag": rule["tag"], "rule": rule["id"], "side": side, "day": self.day, "market_id": mid,
               "selection_id": sid, "horse": getattr(f, "horse", None), "track": getattr(f, "track", None),
               "race_no": _num(getattr(f, "race_no", None)),
               "off_utc": _z(self.off[mid]), "mark_utc": _z(self.mark_of(mid)), "read_utc": _z(now),
               "ltp": ltp, "ltp_age_min": round(age, 2),
               f"best_{side}_price": best_p, f"best_{side}_size": best_s, f"{side}_depth3": _depth3(q, side),
               "p_tom_blind": float(f.p_tom_blind), "forecast_bsp": round(fb, 4),
               "threshold_price": round(rule["factor"] * fb, 4),
               "test": f"ltp {ltp} {'>' if side == 'back' else '<'} {rule['factor']} x forecast {round(fb, 4)}",
               "best_offer_passes_test": bool(self.hits(best_p, fb)),
               "backer_stake": BACKER_STAKE,
               "staking_variable": rule["variable"],
               "stake_variable_ltp": round(stake_variable(side, ltp), 4) if ltp > 1 else None,
               "stake_variable_best_offer": round(stake_variable(side, best_p), 4) if best_p and best_p > 1 else None,
               "runners_priced": int(self.priced.get(mid, 0)), "traded_at_mark": traded_at_mark, "paper": True}
        if side == "lay":
            rec["liability_ltp"] = round(BACKER_STAKE * (ltp - 1), 2)
            rec["liability_best_offer"] = round(BACKER_STAKE * (best_p - 1), 2) if best_p else None
            rec["flag_liability_over_20"] = bool(max(rec["liability_ltp"], rec["liability_best_offer"] or 0)
                                                 > LIABILITY_FLAG_GBP)
        if rn is not None:
            # forecast_bsp above is the renormalised forecast the rule tested; the stored one is kept beside it
            rec.update(renorm=True, p_tom_renorm=round(float(f.p_tom_blind) / rn["p_active_sum"], 6),
                       forecast_bsp_stored=round(float(f.forecast_bsp), 4),
                       stored_forecast_passes_test=bool(self.hits(ltp, float(f.forecast_bsp))),
                       p_active_sum=_r(rn["p_active_sum"], 6), p_removed_share=_r(rn["p_removed_share"], 6),
                       forecast_runners_not_active=rn["forecast_runners_not_active"])
        if self.risk is not None:
            from desk.risk import Intent
            price = best_p or ltp
            it = Intent(rule["strategy"], mid, sid, side.upper(), price, BACKER_STAKE, price,
                        (now - self.last_read[mid]).total_seconds())
            v = self.risk.check(it)
            rec["kernel"] = {"size": v.size, "reason": v.reason, "stage": "paper", "sent": False}
            if v.ok:
                self.risk.state.record(it, v.size)
        return rec

    def night(self) -> dict:
        bets, side = self.bets, self.side
        tot = lambda k: round(sum(x.get(k) or 0 for x in bets), 2)
        out = {"tag": self.rule["tag"], "rule": self.rule["id"], "side": side, "day": self.day,
               "markets_forecast": len(self.off), "markets_marked": len(self.marks),
               "markets_with_a_decision": sum(1 for m in self.marks if "skipped" not in m),
               "skipped": _count(m.get("skipped") for m in self.marks if m.get("skipped")),
               "bets": len(bets), "bets_with_a_best_offer": sum(1 for x in bets if x.get(f"best_{side}_price")),
               "night_stake_level": round(BACKER_STAKE * len(bets), 2),
               "night_stake_variable_ltp": tot("stake_variable_ltp"),
               "night_stake_variable_best_offer": tot("stake_variable_best_offer"),
               "closed_books_read": len(self.closed), "decided": sorted(self.done)}
        if side == "lay":
            out.update(flagged_liability_over_20=sum(1 for x in bets if x.get("flag_liability_over_20")),
                       night_liability_ltp=tot("liability_ltp"), night_liability_best_offer=tot("liability_best_offer"))
        if self.rule.get("renorm"):
            out["p_removed"] = removed_share(self.marks)
        return out


def removed_share(marks: list[dict]) -> dict:
    """The share of forecast probability held by runners not ACTIVE at the mark, over the races a renormalised
    line reached with an OPEN book: races, races with any removed, the mean and the largest share."""
    v = [m["p_removed_share"] for m in marks if m.get("p_removed_share") is not None]
    if not v:
        return {"races": 0, "note": NONE}
    return {"races": len(v), "races_with_any_removed": sum(1 for x in v if x > 1e-9),
            "mean_share": _r(float(np.mean(v)), 5), "max_share": _r(float(np.max(v)), 5)}


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def closed_line(mid: str, book) -> dict:
    return {"market_id": mid, "status": book.status, "bsp_reconciled": book.bsp_reconciled,
            "runners": {str(s): {"status": q.status, "bsp": q.bsp} for s, q in book.runners.items()}}


def _decide(w, mid: str, book, now: datetime) -> dict:
    """The rule's decision at the mark. An error in a renormalised line's decision is written to its mark line
    (the market counted as decided, no bet) and goes no further, so it cannot end the night of the two registered
    lines, which share the loop; an error in a registered line is raised, as before the new lines were added."""
    if not w.rule.get("renorm"):
        return w.decide(mid, book, now)
    try:
        return w.decide(mid, book, now)
    except Exception as exc:
        log.warning("%s %s: decision not made (%s)", w.rule["id"], mid, exc)
        w.done.add(mid)
        return {"rule": w.rule["id"], "market_id": mid, "mark_utc": _z(w.mark_of(mid)), "read_utc": _z(now),
                "bets": 0, "skipped": "error in the decision", "error": f"{type(exc).__name__}: {exc}"[:300]}


def run_watch(ws, data, until: datetime, put=None, now=None, sleep=time.sleep, stopped: dict | None = None):
    """The night's loop over one Watch or several (one a rule): read the books of the markets near any rule's mark
    (data.books, read-only, one call for every rule), decide each rule at its mark, read each market with a paper bet
    once after the off; write a rule's bets after every change. Returns the night (one Watch) or each rule's night.

    It ends by itself, before ``until``, as soon as nothing is left to watch: every forecast market of every rule
    has had its mark (a market CLOSED or SUSPENDED at its mark, an abandoned card's, is decided as skipped there)
    and every market with a paper bet has had its closed book read. ``stopped``, if given, is filled with why the
    loop ended and what was left."""
    single = isinstance(ws, Watch)
    ws = [ws] if single else list(ws)
    now = now or (lambda: datetime.now(timezone.utc))

    def _left():
        return {"markets_not_decided": sorted({m for w in ws for m in w.off if m not in w.done}),
                "closed_books_not_read": sorted(set().union(*({x["market_id"] for x in w.bets} - w.closed_done
                                                              for w in ws)))}
    while True:
        t = now()
        if t >= until:
            if stopped is not None:
                stopped.update(why="the stop time", at_utc=_z(t), until_utc=_z(until), **_left())
            break
        per = [w.to_watch(t) for w in ws]
        watch = sorted(set().union(*per))
        if watch:
            try:
                books = data.books(watch)
            except Exception as exc:
                log.warning("books not read (%s)", exc)
                books = {}
            t = now()
            for w, mine in zip(ws, per):
                changed = False
                for mid in mine:
                    b = books.get(mid)
                    if b is None:
                        if (t - w.mark_of(mid)).total_seconds() > LATE_SECONDS:
                            w.marks.append({"rule": w.rule["id"], "market_id": mid, "mark_utc": _z(w.mark_of(mid)),
                                            "bets": 0, "skipped": "no book read at the mark"})
                            w.done.add(mid)
                            changed = True
                        continue
                    w.observe(mid, b, t)
                    if t >= w.mark_of(mid):
                        w.marks.append(_decide(w, mid, b, t))
                        changed = True
                if changed and put:
                    put(w)
        wants = [{m for m in {x["market_id"] for x in w.bets} - w.closed_done
                  if t >= w.off[m] + timedelta(minutes=CLOSED_AFTER_MIN)} for w in ws]
        due = sorted(set().union(*wants))
        if due:
            try:
                got = data.books(due, with_sp=True) or {}
                for w, want in zip(ws, wants):
                    if not want:
                        continue
                    for mid in sorted(want):
                        if mid in got:
                            w.closed.append(closed_line(mid, got[mid]))
                    w.closed_done |= want
                    if put:
                        put(w)
            except Exception as exc:
                log.warning("closed books not read (%s)", exc)
        left = [(w, m) for w in ws for m in w.off if m not in w.done]
        open_closed = set().union(*({x["market_id"] for x in w.bets} - w.closed_done for w in ws))
        if not left and not open_closed:
            if stopped is not None:
                stopped.update(why="nothing left to watch", at_utc=_z(now()), until_utc=_z(until), **_left())
            break
        nxt = min([w.mark_of(m) - timedelta(minutes=WATCH_LEAD_MIN) for w, m in left] or [until])
        wait = POLL_SECONDS if (watch or nxt <= now()) else min(60.0, max(1.0, (nxt - now()).total_seconds()))
        if open_closed and not watch:
            wait = min(wait, 60.0)
        sleep(wait)
    return ws[0].night() if single else {w.rule["id"]: w.night() for w in ws}


# ------------------------------------------------------------------------------------------------------ the settle

def _jsonl(raw: bytes | None) -> list[dict]:
    return [json.loads(x) for x in (raw or b"").decode().splitlines() if x.strip()]


def _side(x: dict) -> str:
    return str(x.get("side") or "lay")


def settle_day(bets: list[dict], targets: pd.DataFrame | None, closed: list[dict]) -> tuple[list[dict], dict]:
    """Each paper bet with its BSP and result: from the targets (us/data.py, the price files) where the market is
    there, else from the closed book. A bet in a race where a runner trading at the mark did not run is void, as in
    the backtest (us/tom_early.attach_marks: a market with a non-runner trading at the mark is out). Each is scored
    at both price marks and both stakings (gross P&L; commission goes on each market's net in measure)."""
    from us.latebook import _market_int
    by_t: dict = {}
    ran: dict = {}
    if targets is not None and len(targets):
        t = targets[["market_id", "selection_id", "bsp", "won"]].copy()
        t["mi"] = _market_int(t["market_id"])
        t = t[t["mi"].isin({int(str(x["market_id"]).removeprefix("1.")) for x in bets})]
        for r in t.itertuples(index=False):
            by_t[(int(r.mi), int(r.selection_id))] = (r.bsp, r.won)
            if r.bsp is not None and np.isfinite(r.bsp) and r.bsp > 1:
                ran.setdefault(int(r.mi), set()).add(int(r.selection_id))
    cl = {c["market_id"]: c for c in closed}
    out, rep = [], {"bets": len(bets), "from_targets": 0, "from_closed_book": 0, "unsettled": 0, "void": 0}
    for x in bets:
        mi = int(str(x["market_id"]).removeprefix("1."))
        side = _side(x)
        y = dict(x)
        bsp, won, src = None, None, None
        if (mi, int(x["selection_id"])) in by_t:
            b, w_ = by_t[(mi, int(x["selection_id"]))]
            if b is not None and np.isfinite(b) and b > 1 and w_ in (0, 1):
                bsp, won, src = float(b), int(w_), "targets"
            ran_here = ran.get(mi, set())
        else:
            c = (cl.get(x["market_id"]) or {}).get("runners") or {}
            q = c.get(str(x["selection_id"])) or {}
            if q.get("status") in ("WINNER", "LOSER"):
                won, src = int(q["status"] == "WINNER"), "closed book"
                bsp = float(q["bsp"]) if isinstance(q.get("bsp"), (int, float)) and q["bsp"] > 1 else None
            ran_here = {int(s) for s, v in c.items() if v.get("status") in ("WINNER", "LOSER")}
        void = bool(src) and any(s not in ran_here for s in x.get("traded_at_mark") or [])
        y.update(side=side, bsp=bsp, won=won, result_from=src, void=void)
        if void:
            y["void_reason"] = "a runner trading at the mark did not run (the backtest's rule)"
            rep["void"] += 1
        elif won is None:
            rep["unsettled"] += 1
        else:
            rep["from_targets" if src == "targets" else "from_closed_book"] += 1
        for mk, col in (("best_offer", f"best_{side}_price"), ("ltp", "ltp")):
            p = y.get(col)
            ok = p is not None and p > 1 and won is not None and not void
            y[f"pnl_gross_{mk}"] = round(gross(side, p, BACKER_STAKE, won), 2) if ok else None
            y[f"pnl_gross_variable_{mk}"] = round(gross(side, p, stake_variable(side, p), won), 4) if ok else None
            if ok and bsp:
                ratio = p / bsp
                y[f"clv_{mk}"] = round(ratio - 1 if side == "back" else 1 - ratio, 5)
            else:
                y[f"clv_{mk}"] = None
        out.append(y)
    return out, rep


def evaluable(settled: pd.DataFrame, mark: str, staking: str = "level") -> pd.DataFrame:
    """The bets scored at a price mark and a staking: settled, not void, with a price at that mark."""
    side = _rule_side(settled)
    col = f"best_{side}_price" if mark == "best_offer" else "ltp"
    if col not in settled:
        return settled.iloc[:0].assign(price=[], side=[], stake=[])
    s = settled[(settled["void"] != True) & settled["won"].isin([0, 1]) & (pd.to_numeric(settled[col], errors="coerce") > 1)]
    price = pd.to_numeric(s[col])
    stake = BACKER_STAKE if staking == "level" else price.map(lambda p: stake_variable(side, p))
    return s.assign(price=price, side=side, stake=stake, won=s["won"].astype(int))


def _rule_side(settled: pd.DataFrame) -> str:
    sides = set(settled["side"].dropna().astype(str)) if "side" in settled else set()
    if len(sides) > 1:
        raise ValueError(f"one rule at a time: sides {sorted(sides)}")
    return sides.pop() if sides else "lay"


def _scored(b: pd.DataFrame, side: str, intervals: bool) -> dict:
    from us import settle as SET
    s = SET.summary(b[["market_id", "side", "price", "stake", "won"]], COMMISSION)
    o = {"bets": int(len(b)), "stake": s["stake"], "net": s["net"], "commission": s["commission"],
         "roi_on_stake": _r(s["net"] / s["stake"], 5) if s["stake"] else None}
    if side == "lay":
        liab = float((b["stake"] * (b["price"] - 1)).sum())
        o["liability"] = round(liab, 2)
        o["roi_on_liability"] = _r(s["net"] / liab, 5) if liab else None
    if intervals:
        mk_ = SET.by_market(b[["market_id", "side", "price", "stake", "won"]], COMMISSION)
        o["roi_ci90"] = E._ci(E._draws(mk_, "net", "stake"))
    return o


def measure(settled: pd.DataFrame, intervals: bool = False) -> dict:
    """One rule's bets: CLV against the BSP and P&L after commission on each market's net (us/settle.py), at both
    price marks; the level staking (judged) and the rule's descriptive staking beside it; the fill feasibility; with
    ``intervals`` the 90% whole-market bootstrap (us/tom_early's)."""
    from us import settle as SET
    side = _rule_side(settled) if len(settled) else "lay"
    out: dict = {"side": side, "bets_recorded": int(len(settled)),
                 "void": int((settled["void"] == True).sum()) if len(settled) else 0,
                 "unsettled": int((~settled["won"].isin([0, 1])).sum()) if len(settled) else 0}
    base = settled[settled["void"] != True] if len(settled) else settled
    size_col = f"best_{side}_size"
    if len(base) and size_col in base:
        size = pd.to_numeric(base[size_col], errors="coerce")
        out["fill"] = {"bets": int(len(base)), "best_offer_size_at_least_gbp2": int((size >= FILL_STAKE_GBP).sum()),
                       "share": _r(float((size >= FILL_STAKE_GBP).mean()), 4), "needed": FILL_SHARE}
    for mk in MARKS:
        b = evaluable(settled, mk) if len(settled) else settled
        if b.empty:
            out[mk] = {"bets": 0, "note": NONE}
            continue
        clv = pd.to_numeric(b[f"clv_{mk}"], errors="coerce")
        o = {**_scored(b, side, False), "markets": int(b["market_id"].nunique()), "days": int(b["day"].nunique()),
             "mean_clv": _r(clv.mean(), 5), "clv_n": int(clv.notna().sum())}
        if intervals:
            mk_ = SET.by_market(b[["market_id", "side", "price", "stake", "won"]], COMMISSION).set_index("market_id")
            c = b[clv.notna()].groupby("market_id").agg(clv_sum=(f"clv_{mk}", "sum"), n=(f"clv_{mk}", "size"))
            per = mk_.join(c, how="left").fillna({"clv_sum": 0.0, "n": 0})
            pc = per[per["n"] > 0]
            o["clv_ci90"] = E._ci(E._draws(pc, "clv_sum", "n")) if len(pc) else [None, None]
            o["roi_ci90"] = E._ci(E._draws(per, "net", "stake"))
        v = evaluable(settled, mk, "variable")
        o["variable"] = {"staking": "to_win" if side == "back" else "fixed_liability",
                         "definition": STAKINGS["to_win" if side == "back" else "fixed_liability"],
                         **_scored(v, side, intervals), "judged": False}
        out[mk] = o
    return out


def clv_watch(settled: pd.DataFrame) -> dict:
    """The review's stop rule for price-timing rules (US review 17 Dec 2026, section 7), as a flag: at each price
    mark, the mean CLV against the BSP of every bet with one (settled, not void), its 90% interval (whole markets
    resampled, us/tom_early._draws, as the read's) and ``flag``: true once there are CLV_FLAG_BETS bets and the
    whole interval is below zero. The price taken is the best offer; the last traded price is shown beside it.
    A flag only: nothing here stops a line, and no registered read uses it."""
    out: dict = {"rule": f"mean CLV at the price taken, 90% whole-market interval wholly below zero after "
                         f"{CLV_FLAG_BETS} bets (US review 17 Dec 2026)", "price_taken": "best_offer",
                 "min_bets": CLV_FLAG_BETS, "ci": E.CI,
                 "note": "a flag only: it stops nothing and is no part of any registered read"}
    for mk in MARKS:
        col = f"clv_{mk}"
        b = evaluable(settled, mk) if len(settled) and "side" in settled else settled.iloc[:0]
        if len(b) and col in b:
            b = b.assign(**{col: pd.to_numeric(b[col], errors="coerce")})
            b = b[b[col].notna()]
        else:
            b = b.iloc[:0]
        if b.empty:
            out[mk] = {"bets": 0, "note": NONE, "flag": False}
            continue
        per = b.groupby("market_id").agg(clv_sum=(col, "sum"), n=(col, "size"))
        ci = E._ci(E._draws(per, "clv_sum", "n"))
        enough = len(b) >= CLV_FLAG_BETS
        out[mk] = {"bets": int(len(b)), "markets": int(len(per)), "mean_clv": _r(b[col].mean(), 5), "clv_ci90": ci,
                   "enough_bets": bool(enough), "flag": bool(enough and ci[1] is not None and ci[1] < 0)}
    out["flag"] = bool(out["best_offer"]["flag"])
    return out


def progress(nights: list[dict], settled: pd.DataFrame, rule: dict | None = None) -> dict:
    """Where one rule's read stands: racing days (nights the watch reached at least one of the rule's marks) and
    paper bets (recorded, not void), each against its bar; the read is due on the first night either is reached."""
    rule = rule or LAY
    days = sorted({n["day"] for n in nights if n.get("markets_marked", 0) > 0})
    bets = settled[settled["void"] != True] if len(settled) else settled
    by_day = bets.groupby("day").size().cumsum() if len(bets) else pd.Series(dtype=int)
    due_on = None
    for i, d in enumerate(days, 1):
        if i >= rule["read_days"] or int(by_day[by_day.index <= d].iloc[-1] if (by_day.index <= d).any() else 0) >= rule["read_bets"]:
            due_on = d
            break
    return {"rule": rule["id"], "racing_days": len(days), "read_days": rule["read_days"], "paper_bets": int(len(bets)),
            "read_bets": rule["read_bets"], "dates": [days[0], days[-1]] if days else None, "read_due_on": due_on}


def _settled_and_nights(store, rule: dict) -> tuple[pd.DataFrame, list[dict], int]:
    keys = sorted(store.listing(f"{rule['prefix']}/settled/"))
    # a replay (us/tom_paper_replay.py) is the recorded book, not a paper bet: never read, wherever it lies
    rows = [x for k in keys for x in _jsonl(store.get(k)) if x.get("replay") is not True]
    nights = [n for n in (json.loads(store.get(k)) for k in sorted(store.listing(f"{rule['prefix']}/nights/")))
              if n.get("replay") is not True]
    s = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["day", "market_id", "void", "won"])
    return s, nights, len(keys)


def summary(store, rule: dict | None = None) -> dict:
    """One rule's running summary, rebuilt from every settled night and night file (idempotent)."""
    rule = rule or LAY
    s, nights, n_keys = _settled_and_nights(store, rule)
    out = {"tag": rule["tag"], "rule": rule["id"], "built_utc": _z(datetime.now(timezone.utc)), "nights": len(nights),
           "settled_files": n_keys, "progress": progress(nights, s, rule), "running": measure(s) if len(s) else NONE,
           "night_stake": {n["day"]: {k: n.get(k) for k in ("bets", "night_stake_level", "night_stake_variable_ltp",
                                                            "night_stake_variable_best_offer", "night_liability_ltp",
                                                            "night_liability_best_offer", "flagged_liability_over_20")
                                      if k in n}
                           for n in nights},
           "note": "running point figures only; the pass rule is applied once, by --read, when the read is due, "
                   "to the level staking alone"}
    try:
        out["clv_watch"] = clv_watch(s)
    except Exception as exc:              # a flag only: it never stops a line's summary
        out["clv_watch"] = f"{NONE}: the CLV flag was not built ({exc})"
    if rule.get("renorm"):
        out["p_removed"] = removed_share([m for n in nights for m in n.get("marks") or []])
    return out


# -------------------------------------------------------------------------------------------------------- the read

def registered_spec(tag: str, ledger) -> tuple[dict | None, dict | None, list[dict]]:
    """The tag's preregistration, the spec it stands at (the last amendment that carries a spec, else the
    preregistration's) and its result lines."""
    from us import benter
    reg, results = benter.registration(tag, ledger)
    if reg is None:
        return None, None, results
    spec = reg.get("spec")
    for raw in Path(ledger).read_text().splitlines():
        if tag not in raw:
            continue
        d = json.loads(raw)
        if d.get("tag") == tag and d.get("kind") == "preregistration-amendment" and isinstance(d.get("spec"), dict):
            spec = d["spec"]
    return reg, spec, results


def guard(tag: str, ledger) -> dict:
    """Before anything is loaded: a first manual dispatch on Actions (us.benter.read_guard), the tag registered with
    this module's spec for it (as last amended), no result line yet."""
    from us import benter
    benter.read_guard()
    if tag not in SPECS:
        raise SystemExit(f"{tag}: not a paper read of this module ({sorted(SPECS)})")
    reg, spec, results = registered_spec(tag, ledger)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{tag}: the ledger already holds its result: a registered read is read once")
    if spec != json.loads(json.dumps(SPECS[tag])):
        raise SystemExit(f"{tag}: the registered spec is not the code's")
    return reg


def refuse_second_read(store, rule: dict) -> None:
    """A renormalised line's read is written to its prefix (read.json) before its result line reaches the ledger;
    a read found there stops a second dispatch in that gap. The two lines of 10 Dec are guarded as registered."""
    if rule.get("renorm") and store.get(f"{rule['prefix']}/read.json") is not None:
        raise SystemExit(f"{rule['tag']}: {store.where(rule['prefix'] + '/read.json')} is already written: a "
                         "registered read is read once")


def dsr_gate(settled: pd.DataFrame, ledger) -> dict:
    """The deflated Sharpe of a renormalised line (us/gate.py: every US rule in the ledger counted, at least 30
    days): one number a day with a settled bet, the day's net after commission on each market's net, level stakes
    at the best offer."""
    from us import gate
    from us import settle as SET
    b = evaluable(settled, "best_offer")
    days = SET.by_day(b[["market_id", "side", "price", "stake", "won", "day"]], COMMISSION)
    g = gate.gate(days["net"], ledger=ledger)
    return {k: g[k] for k in ("passed", "rule", "days", "total_pnl", "sharpe_daily", "sharpe_needed", "dsr",
                              "dsr_pass", "min_days", "n_trials", "reason")}


def verdict(m: dict, rule: dict | None = None) -> dict:
    """The pass rule, on the level staking at the best-offer price; the descriptive staking is never judged. A rule
    registered with the deflated Sharpe (the renormalised lines) also needs its gate (``m['gate']``) passed."""
    b = m.get("best_offer") or {}
    c = {"clv_ci90_above_zero_at_best_offer": bool((b.get("clv_ci90") or [None])[0] is not None and b["clv_ci90"][0] > 0),
         "roi_ci90_above_zero_at_best_offer": bool((b.get("roi_ci90") or [None])[0] is not None and b["roi_ci90"][0] > 0),
         "fill_share_at_least_0_8": bool((m.get("fill") or {}).get("share") is not None
                                         and m["fill"]["share"] >= FILL_SHARE)}
    if rule is not None and rule.get("dsr"):
        c["deflated_sharpe_at_least_0_95"] = bool((m.get("gate") or {}).get("passed"))
    c["verdict"] = ("pass: the rule may go to GBP2 live tracking, behind the owner's ask and desk/risk limits"
                    if all(c.values()) else "fail")
    return c


# ----------------------------------------------------------------------------------------------------------- the CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--forecast", action="store_true")
    g.add_argument("--watch", action="store_true")
    g.add_argument("--settle", action="store_true")
    g.add_argument("--summary", action="store_true")
    g.add_argument("--read", action="store_true")
    g.add_argument("--replay", action="store_true", help="a past day on its recorded book: never a paper bet")
    ap.add_argument("--date", default=None, help="the US racing day, YYYY-MM-DD (default today, UK)")
    ap.add_argument("--catalogue", default="s3", help="'s3' (the us-stream recorder's), 'betfair', or a local json")
    ap.add_argument("--catalogue-wait-min", type=float, default=0.0)
    ap.add_argument("--source", action="append", default=[], help="name=s3|path: a block source (us/feature_cache.py)")
    ap.add_argument("--drf-db", default="", help="a local drf_results.sqlite for the starter history")
    ap.add_argument("--until", default="04:45", help="UK time the watch stops (before 12:00: the next morning)")
    ap.add_argument("--tape", default="s3", help="--replay only: 's3' (the us-stream tape), a local folder, or 'none'")
    ap.add_argument("--as-live", action="store_true",
                    help="--replay only: cut the sources to what the day's forecast job held (us/tom_paper_replay.py, "
                         "AS LIVE); written under replay/as_live/. Off: the replay as it was")
    ap.add_argument("--tag", default=TAG, help=f"--read only: the registered read, one of {sorted(SPECS)}")
    ap.add_argument("--ledger", default=str(E.LEDGER))
    ap.add_argument("--store-root", default="", help="a local folder in place of S3 (tests)")
    ap.add_argument("--tmp", default=".")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.read:
        reg = guard(a.tag, a.ledger)                      # before anything is loaded
    from betfair_recorder import uk_today
    from sources.common import Store
    store = Store(a.store_root) if a.store_root else Store()
    day = a.date or str(uk_today())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    if a.replay:
        from us import tom_paper_replay as R
        if not a.date:
            raise SystemExit("--replay needs --date (a past US racing day)")
        if a.catalogue == "betfair":
            raise SystemExit("--replay never reads Betfair: --catalogue s3 or a local json")
        if day >= str(uk_today()):
            raise SystemExit(f"--replay is for a past day: {day} is not before today (UK)")
        cat = read_catalogue_s3(day) if a.catalogue == "s3" else json.loads(Path(a.catalogue).read_text())
        if not cat:
            raise SystemExit(f"{NONE}: no catalogue for {day} ({a.catalogue})")
        sources = dict(x.partition("=")[::2] for x in a.source)
        rep = (R.run(day, cat, store, tmp, out, sources, a.drf_db or None, tape=a.tape, as_live=True) if a.as_live
               else R.run(day, cat, store, tmp, out, sources, a.drf_db or None, tape=a.tape))
        rep["catalogue"] = a.catalogue
        print(json.dumps(R.brief(rep), indent=1, default=str))
        return 0

    if a.forecast:
        if a.catalogue == "s3":
            cat = read_catalogue_s3(day, wait_s=a.catalogue_wait_min * 60)
        elif a.catalogue == "betfair":
            cat = read_catalogue_betfair(day)
        else:
            cat = json.loads(Path(a.catalogue).read_text())
        if not cat:
            raise SystemExit(f"{NONE}: no catalogue for {day} ({a.catalogue})")
        sources = dict(x.partition("=")[::2] for x in a.source)
        p, rep = run_forecast(day, cat, store, tmp, sources, a.drf_db or None)
        rep["catalogue"] = a.catalogue
        rep["built_utc"] = _z(datetime.now(timezone.utc))
        p.to_parquet(out / f"forecast_{day}.parquet", index=False)
        store.put_parquet(f"{PREFIX}/forecasts/{day}.parquet", p)
        store.put(f"{PREFIX}/forecasts/{day}.json", json.dumps(rep, default=str).encode())
        (out / f"forecast_{day}.json").write_text(json.dumps(rep, indent=1, default=str))
        print(json.dumps(rep, indent=1, default=str))
        return 0

    if a.watch:
        from trading.exchange import BetfairData
        from us.stream_record import stop_at
        raw = store.get(f"{PREFIX}/forecasts/{day}.parquet")
        if raw is None:
            raise SystemExit(f"{NONE}: {store.where(f'{PREFIX}/forecasts/{day}.parquet')}: no forecast, no paper trade")
        fc = pd.read_parquet(io.BytesIO(raw))
        risk = kernel()
        try:
            risk_r = kernel_renorm()
        except Exception as exc:                           # the renormalised lines never stop the registered two
            log.warning("renormalised lines not watched (%s)", exc)
            risk_r = type("NoKernel", (), {"by_id": {}})()
        ws, prev = [], {}
        for rule in ALL_RULES.values():
            k = risk_r if rule.get("renorm") else risk
            if rule["strategy"] not in k.by_id:               # a renormalised line whose strategy did not load
                continue
            pre = rule["prefix"]
            prev[rule["id"]] = json.loads(store.get(f"{pre}/nights/{day}.json") or b"{}")
            w = Watch(day, fc, risk=k, done=set(prev[rule["id"]].get("decided") or ()), rule=rule)
            w.bets = _jsonl(store.get(f"{pre}/{day}.jsonl"))       # a restart keeps the night's bets and decisions
            w.closed = _jsonl(store.get(f"{pre}/{day}_closed.jsonl"))
            w.closed_done = {c["market_id"] for c in w.closed}
            ws.append(w)

        def put(w_: Watch) -> None:
            pre, rid = w_.rule["prefix"], w_.rule["id"]
            stem = "tom_paper" if w_.rule is LAY else f"tom_paper_{rid}"
            body = "".join(json.dumps(x, default=str) + "\n" for x in w_.bets).encode()
            store.put(f"{pre}/{day}.jsonl", body)
            (out / f"{stem}_{day}.jsonl").write_bytes(body)
            cb = "".join(json.dumps(x, default=str) + "\n" for x in w_.closed).encode()
            store.put(f"{pre}/{day}_closed.jsonl", cb)
            n = {**prev[rid], **w_.night(), "marks": prev[rid].get("marks", []) + w_.marks}
            n["markets_marked"] = len(n["marks"])
            if w_.rule.get("renorm"):
                n["p_removed"] = removed_share(n["marks"])
            store.put(f"{pre}/nights/{day}.json", json.dumps(n, default=str).encode())
            (out / f"night_{rid}_{day}.json").write_text(json.dumps(n, indent=1, default=str))

        data = BetfairData(source="us_tom_paper")         # read-only: its reader refuses every order method
        data.login()
        stopped: dict = {}
        rep = run_watch(ws, data, stop_at(date.fromisoformat(day), a.until), put=put, stopped=stopped)
        for w in ws:
            put(w)
        (out / f"watch_stopped_{day}.json").write_text(json.dumps(stopped, indent=1, default=str))
        print(json.dumps({**{r: {k: v for k, v in n.items() if k != "decided"} for r, n in rep.items()},
                          "stopped": stopped}, indent=1, default=str))
        return 0

    if a.settle:
        targets = None
        for rule in ALL_RULES.values():
            pre = rule["prefix"]
            bets = _jsonl(store.get(f"{pre}/{day}.jsonl"))
            closed = _jsonl(store.get(f"{pre}/{day}_closed.jsonl"))
            if bets and targets is None:
                targets = store.get_parquet(config.TARGETS_KEY)
            rows, rep = settle_day(bets, targets, closed)
            rep.update(rule=rule["id"], tag=rule["tag"], day=day)
            rep["targets_dates"] = ([str(targets["meeting_date"].min()), str(targets["meeting_date"].max())]
                                    if targets is not None and len(targets) else NONE)
            body = "".join(json.dumps(x, default=str) + "\n" for x in rows).encode()
            if rows:
                store.put(f"{pre}/settled/{day}.jsonl", body)
            stem = "settled" if rule is LAY else f"settled_{rule['id']}"
            (out / f"{stem}_{day}.jsonl").write_bytes(body)
            rep["night"] = measure(pd.DataFrame(rows)) if rows else NONE
            print(json.dumps(rep, indent=1, default=str))
        a.summary = True

    if a.summary:
        for rule in ALL_RULES.values():
            s = summary(store, rule)
            store.put(f"{rule['prefix']}/summary.json", json.dumps(s, default=str).encode())
            stem = "tom_paper_summary" if rule is LAY else f"tom_paper_{rule['id']}_summary"
            (out / f"{stem}.json").write_text(json.dumps(s, indent=1, default=str))
            print(json.dumps(s, indent=1, default=str))
        return 0

    if a.read:
        rule = BY_TAG[a.tag]
        refuse_second_read(store, rule)
        s, nights, _ = _settled_and_nights(store, rule)
        pr = progress(nights, s, rule)
        if not pr["read_due_on"]:
            raise SystemExit(f"{a.tag}: the read is not due: {pr}")
        s = s[s["day"] <= pr["read_due_on"]]
        m = measure(s, intervals=True)
        if rule.get("dsr"):
            m["gate"] = dsr_gate(s, a.ledger)
        rep = {"tag": a.tag, "rule": rule["id"], "registered_when": reg.get("when"),
               "built_utc": _z(datetime.now(timezone.utc)), "spec": SPECS[a.tag], "progress": pr, "measures": m,
               "verdict": verdict(m, rule)}
        text = json.dumps(rep, indent=1, default=str)
        (out / f"{a.tag.replace('-', '_')}_read.json").write_text(text)
        store.put(f"{rule['prefix']}/read.json", text.encode())
        print(text)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
