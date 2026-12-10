"""The Tom US Model's T-60 lay on paper, forward (the owner, 10 Dec 2026: "build the paper trade"; ledger
us-tom-paper-1210). NO MONEY: this module has no route to an order. It reads markets and prices only, through
trading.exchange.BetfairData (whose reader refuses every method but the catalogue, the book and the settled record),
and writes what it would have done to S3.

THE RULE (the one pass of us-tom-earlyprice-1209, t_60_lay_t30; result line, run 48509827251): 60 minutes before the
scheduled off, lay any US thoroughbred WIN runner whose last traded price is below 0.7 x the Tom model's BSP forecast,
the forecast being 1 / p_tom_blind (us/tom_model.py's frozen fit, as stored, no renormalisation). Backer-staked GBP1:
liability = price - 1. The last traded price must have changed no more than 5 minutes before the mark, and lie in
1.01-1000. A race with a non-runner trading at the mark is skipped. Every constant is us/tom_early.py's, by import.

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
  --watch      each forecast market's book read (listMarketBook) from WATCH_LEAD_MIN before its T-60 mark, every
               POLL_SECONDS; the last traded price's age is measured from these reads, conservatively (a change
               first seen at a read is dated at the read before it). At the first read at or after the mark the rule
               is applied; each paper lay is written to s3 sources/us/tom_paper/<day>.jsonl with the best available
               lay offer and its size, the forecast, the threshold test and the liability, priced two ways: (a) the
               best lay offer, the realistic mark, and (b) the last traded price, the backtest's. Each passes the
               desk's risk kernel at the paper stage (desk/risk.py, horse-us-tom-paper's limits): recorded, never
               sent. After the off, each marked market's closed book is read once for its result and removals.
  --settle     the next morning: each lay joined to its BSP and result from s3 sources/us/bsp_targets.parquet, else
               from the closed book; CLV against the BSP and P&L after commission (us/settle.py, us.config's rate,
               on each market's net) at both marks; the running summary rewritten from every settled night.
  --read       the registered read, once (us.benter.read_guard; the ledger's spec must equal SPEC): due at the
               first night on which READ_LAYS paper lays or READ_DAYS racing days are reached.

A pass promotes the rule only to GBP2 live tracking, behind the owner's ask and desk/risk limits. Nothing here does.

    python -m us.tom_paper --forecast --date 2026-12-11 --catalogue s3 --out out/
    python -m us.tom_paper --watch --date 2026-12-11 --until 04:45 --out out/
    python -m us.tom_paper --settle --date 2026-12-11 --out out/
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

log = logging.getLogger(__name__)

TAG = "us-tom-paper-1210"
SOURCE_TAG = E.TAG
SOURCE_RULE = "t_60_lay_t30"
STRATEGY_ID = "horse-us-tom-paper"
PREFIX = "us/tom_paper"
MODEL_PREFIX = "us/tom_model/1209/model"
CATALOGUE_KEY = "betfair_stream/us/{day}/catalogue.json"      # the us-stream recorder's, bucket root (not sources/)
_RULE = next(r for r in E.RULES if r["rule"] == SOURCE_RULE)
MARK_MIN = E.MARK_MIN[_RULE["mark"]]                          # 60
THRESHOLD = _RULE["threshold"]                                # 0.30: lay where price < (1 - 0.30) x forecast
FACTOR = 1.0 - THRESHOLD
PRICE_MIN, PRICE_MAX, FRESH_MIN = E.PRICE_MIN, E.PRICE_MAX, E.FRESH_MIN
COMMISSION = config.COMMISSION_US
BACKER_STAKE = 1.0
#: paper caps, for reporting only: a lay whose liability is above this is flagged; the night's liability is totalled
LIABILITY_FLAG_GBP = 20.0
#: fill feasibility: the best lay offer's size (backers' stake) at the mark is at least this on FILL_SHARE of lays
FILL_STAKE_GBP = 2.0
FILL_SHARE = 0.80
READ_LAYS, READ_DAYS = 300, 60
WATCH_LEAD_MIN = 8.0          # reads start this long before the mark (more than FRESH_MIN, so a fresh change is seen)
POLL_SECONDS = 20.0
LATE_SECONDS = 120.0          # no read within this long after the mark: the market's mark is missed (counted)
CLOSED_AFTER_MIN = 20.0       # a marked market's closed book is read this long after its scheduled off
NONE = "no data found"

MARKS = {"best_offer": "the best available lay offer at the mark (realistic)",
         "ltp": "the last traded price at the mark (the backtest's measure)"}

#: what the registration fixes; --read refuses to run if the ledger's spec differs
SPEC = {"source": f"{SOURCE_TAG} {SOURCE_RULE} (result line, run 48509827251)",
        "rule": {"mark_minutes_before_scheduled_off": MARK_MIN, "side": "lay", "test": "ltp < 0.7 x forecast_bsp",
                 "factor": FACTOR, "forecast": "1 / p_tom_blind, us/tom_model.py frozen fit, as stored",
                 "price_range": [PRICE_MIN, PRICE_MAX], "fresh_min": FRESH_MIN,
                 "skip": "a race with a non-runner trading at the mark"},
        "price_marks": list(MARKS), "sizing": "backer-staked GBP1 (liability = price - 1)",
        "caps_reporting_only": {"backer_stake": BACKER_STAKE, "flag_liability_over": LIABILITY_FLAG_GBP,
                                "night_liability_total": True},
        "read": {"lays": READ_LAYS, "racing_days": READ_DAYS, "rule": "once, at whichever comes first"},
        "pass": {"clv_best_offer_ci90_above_zero": True, "roi_after_commission_best_offer_ci90_above_zero": True,
                 "fill_stake_gbp": FILL_STAKE_GBP, "fill_share_at_least": FILL_SHARE},
        "commission": COMMISSION, "ci": E.CI, "bootstrap": {"n": E.BOOT_N, "seed": E.BOOT_SEED, "unit": "markets"}}


def _r(x, n: int = 4):
    return E._r(x, n)


def _utc(s) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)


def _z(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def run_forecast(day: str, cat: list[dict], store, tmp: Path, sources: dict[str, str], drf: str | None) -> tuple[
        pd.DataFrame, dict]:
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
    both, rep["targets"] = history_plus_tonight(targets, today, day)
    hrn_path = str(tmp / "hrn.sqlite")
    from us.hrn_feed import S3_KEY as HRN_KEY            # the HRN feed's database (us/hrn_join.fetch_db's key)
    raw_hrn = store.get(HRN_KEY)
    hrn = None
    if raw_hrn:
        Path(hrn_path).write_bytes(raw_hrn)
        hrn = S.read_hrn(hrn_path)
    rep["hrn_db"] = store.where(HRN_KEY) if raw_hrn else f"{NONE}: {store.where(HRN_KEY)}"
    clean = store.get_parquet(CLEAN_KEY)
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
    pred = T.predict(day, st, model, srcs)
    p = forecast_frame(pred, cat)
    rep["forecast"] = {"runners": int(len(p)), "races": int(p["market_id"].nunique()),
                       "runners_with_a_forecast": int((p["forecast_bsp"] > 1).sum()),
                       "tonight_rows_not_priced": int(rep["starters"]["tonight_rows"] - len(p)),
                       "races_sum_p_tom_blind_1": bool(np.allclose(p.groupby("market_id")["p_tom_blind"].sum(), 1.0))}
    return p, rep


# ------------------------------------------------------------------------------------------------------- the watch

def kernel():
    """The desk's risk kernel at the paper stage on horse-us-tom-paper as registered (desk/risk.py, paper=True): every
    paper lay is checked as an intent and recorded at its size; nothing is sent. A registry that does not load the
    strategy stops the watch before any mark (fails safe)."""
    from desk.registry import load
    from desk.risk import DeskState, RiskKernel
    strategies, errs = load()
    s = next((x for x in strategies if x.id == STRATEGY_ID), None)
    if s is None or s.stage != "paper":
        raise SystemExit(f"{STRATEGY_ID} not loaded at the paper stage ({errs[:3]}): no paper trade")
    return RiskKernel([s], envelope=None, state=DeskState(), paper=True)


class Watch:
    """One night's markets: the reads before each mark, the decision at it, the closed book after the off."""

    def __init__(self, day: str, fc: pd.DataFrame, risk=None, done: set | None = None):
        self.day = day
        f = fc[pd.to_numeric(fc["forecast_bsp"], errors="coerce") > 1].copy()
        self.fc = {(str(r.bf_market_id), int(r.selection_id)): r for r in f.itertuples(index=False)}
        self.off = {str(m): _utc(o) for m, o in zip(f["bf_market_id"], f["off_utc"]) if isinstance(o, str) and o}
        self.priced = f.groupby("bf_market_id")["selection_id"].size().to_dict()
        self.ltp: dict[str, dict[int, tuple]] = {}         # market -> sid -> (ltp, changed_at or None)
        self.last_read: dict[str, datetime] = {}
        self.traded: dict[str, set] = {}                    # market -> sids seen with a last traded price
        self.done = set(done or ())
        self.closed_done: set = set()
        self.lays: list[dict] = []
        self.marks: list[dict] = []
        self.closed: list[dict] = []
        self.risk = risk

    def mark_of(self, mid: str) -> datetime:
        return self.off[mid] - timedelta(minutes=MARK_MIN)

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

    def decide(self, mid: str, book, now: datetime) -> dict:
        """The rule at the mark, on the first read at or after it. Returns the mark line (counts and reason)."""
        mark = self.mark_of(mid)
        line = {"market_id": mid, "off_utc": _z(self.off[mid]), "mark_utc": _z(mark), "read_utc": _z(now),
                "runners_priced": int(self.priced.get(mid, 0)), "lays": 0}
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
            fb = float(f.forecast_bsp)
            if not ltp < FACTOR * fb:
                continue
            self.lays.append(self.record(mid, int(sid), f, q, ltp, age, now, traded_at_mark))
            line["lays"] += 1
        line["not_takeable"] = why
        return line

    def record(self, mid: str, sid: int, f, q, ltp: float, age: float, now: datetime, traded_at_mark: list) -> dict:
        bl = q.best_lay
        best_p, best_s = (float(bl[0]), float(bl[1])) if bl else (None, None)
        rec = {"tag": TAG, "day": self.day, "market_id": mid, "selection_id": sid, "horse": getattr(f, "horse", None),
               "track": getattr(f, "track", None), "race_no": _num(getattr(f, "race_no", None)),
               "off_utc": _z(self.off[mid]), "mark_utc": _z(self.mark_of(mid)), "read_utc": _z(now),
               "ltp": ltp, "ltp_age_min": round(age, 2),
               "best_lay_price": best_p, "best_lay_size": best_s,
               "lay_depth3": round(sum(x[1] for x in list(q.lay or [])[:3]), 2),
               "p_tom_blind": float(f.p_tom_blind), "forecast_bsp": round(float(f.forecast_bsp), 4),
               "threshold_price": round(FACTOR * float(f.forecast_bsp), 4),
               "test": f"ltp {ltp} < {FACTOR} x forecast {round(float(f.forecast_bsp), 4)}",
               "best_offer_passes_test": bool(best_p is not None and best_p < FACTOR * float(f.forecast_bsp)),
               "backer_stake": BACKER_STAKE,
               "liability_ltp": round(BACKER_STAKE * (ltp - 1), 2),
               "liability_best_offer": round(BACKER_STAKE * (best_p - 1), 2) if best_p else None,
               "runners_priced": int(self.priced.get(mid, 0)), "traded_at_mark": traded_at_mark, "paper": True}
        rec["flag_liability_over_20"] = bool(max(rec["liability_ltp"], rec["liability_best_offer"] or 0)
                                             > LIABILITY_FLAG_GBP)
        if self.risk is not None:
            from desk.risk import Intent
            price = best_p or ltp
            it = Intent(STRATEGY_ID, mid, sid, "LAY", price, BACKER_STAKE, price, (now - self.last_read[mid]).total_seconds())
            v = self.risk.check(it)
            rec["kernel"] = {"size": v.size, "reason": v.reason, "stage": "paper", "sent": False}
            if v.ok:
                self.risk.state.record(it, v.size)
        return rec

    def night(self) -> dict:
        lays = self.lays
        liab = lambda k: round(sum(x[k] or 0 for x in lays), 2)
        return {"tag": TAG, "day": self.day, "markets_forecast": len(self.off), "markets_marked": len(self.marks),
                "markets_with_a_decision": sum(1 for m in self.marks if "skipped" not in m),
                "skipped": _count(m.get("skipped") for m in self.marks if m.get("skipped")),
                "lays": len(lays), "flagged_liability_over_20": sum(1 for x in lays if x["flag_liability_over_20"]),
                "night_liability_ltp": liab("liability_ltp"), "night_liability_best_offer": liab("liability_best_offer"),
                "lays_with_a_best_offer": sum(1 for x in lays if x["best_lay_price"]),
                "closed_books_read": len(self.closed), "decided": sorted(self.done)}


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


def run_watch(w: Watch, data, until: datetime, put=None, now=None, sleep=time.sleep) -> dict:
    """The night's loop: read the books of the markets near their mark (data.books, read-only), decide at each mark,
    read each marked market's closed book once after the off; write the day's lays after every change."""
    now = now or (lambda: datetime.now(timezone.utc))
    while True:
        t = now()
        if t >= until:
            break
        watch = w.to_watch(t)
        if watch:
            try:
                books = data.books(watch)
            except Exception as exc:
                log.warning("books not read (%s)", exc)
                books = {}
            t = now()
            changed = False
            for mid in watch:
                b = books.get(mid)
                if b is None:
                    if (t - w.mark_of(mid)).total_seconds() > LATE_SECONDS:
                        w.marks.append({"market_id": mid, "mark_utc": _z(w.mark_of(mid)), "lays": 0,
                                        "skipped": "no book read at the mark"})
                        w.done.add(mid)
                        changed = True
                    continue
                w.observe(mid, b, t)
                if t >= w.mark_of(mid):
                    w.marks.append(w.decide(mid, b, t))
                    changed = True
            if changed and put:
                put(w)
        due = sorted(m for m in {x["market_id"] for x in w.lays} - w.closed_done
                     if t >= w.off[m] + timedelta(minutes=CLOSED_AFTER_MIN))
        if due:
            try:
                for mid, b in (data.books(due, with_sp=True) or {}).items():
                    w.closed.append(closed_line(mid, b))
                w.closed_done |= set(due)
                if put:
                    put(w)
            except Exception as exc:
                log.warning("closed books not read (%s)", exc)
        left = [m for m in w.off if m not in w.done]
        open_closed = {x["market_id"] for x in w.lays} - w.closed_done
        if not left and not open_closed:
            break
        nxt = min([w.mark_of(m) - timedelta(minutes=WATCH_LEAD_MIN) for m in left] or [until])
        wait = POLL_SECONDS if (watch or nxt <= now()) else min(60.0, max(1.0, (nxt - now()).total_seconds()))
        if open_closed and not watch:
            wait = min(wait, 60.0)
        sleep(wait)
    return w.night()


# ------------------------------------------------------------------------------------------------------ the settle

def _jsonl(raw: bytes | None) -> list[dict]:
    return [json.loads(x) for x in (raw or b"").decode().splitlines() if x.strip()]


def settle_day(lays: list[dict], targets: pd.DataFrame | None, closed: list[dict]) -> tuple[list[dict], dict]:
    """Each paper lay with its BSP and result: from the targets (us/data.py, the price files) where the market is
    there, else from the closed book. A lay in a race where a runner trading at the mark did not run is void, as in
    the backtest (us/tom_early.attach_marks: a market with a non-runner trading at the mark is out)."""
    from us.latebook import _market_int
    by_t: dict = {}
    ran: dict = {}
    if targets is not None and len(targets):
        t = targets[["market_id", "selection_id", "bsp", "won"]].copy()
        t["mi"] = _market_int(t["market_id"])
        t = t[t["mi"].isin({int(str(x["market_id"]).removeprefix("1.")) for x in lays})]
        for r in t.itertuples(index=False):
            by_t[(int(r.mi), int(r.selection_id))] = (r.bsp, r.won)
            if r.bsp is not None and np.isfinite(r.bsp) and r.bsp > 1:
                ran.setdefault(int(r.mi), set()).add(int(r.selection_id))
    cl = {c["market_id"]: c for c in closed}
    out, rep = [], {"lays": len(lays), "from_targets": 0, "from_closed_book": 0, "unsettled": 0, "void": 0}
    for x in lays:
        mi = int(str(x["market_id"]).removeprefix("1."))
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
        y.update(bsp=bsp, won=won, result_from=src, void=void)
        if void:
            y["void_reason"] = "a runner trading at the mark did not run (the backtest's rule)"
            rep["void"] += 1
        elif won is None:
            rep["unsettled"] += 1
        else:
            rep["from_targets" if src == "targets" else "from_closed_book"] += 1
        for mk, col in (("best_offer", "best_lay_price"), ("ltp", "ltp")):
            p = y.get(col)
            ok = p is not None and won is not None and not void
            y[f"pnl_gross_{mk}"] = (round(-(p - 1) if won else BACKER_STAKE, 2) if ok else None)
            y[f"clv_{mk}"] = round(1 - p / bsp, 5) if ok and bsp else None
        out.append(y)
    return out, rep


def evaluable(settled: pd.DataFrame, mark: str) -> pd.DataFrame:
    """The lays scored at a price mark: settled, not void, with a price at that mark."""
    col = "best_lay_price" if mark == "best_offer" else "ltp"
    s = settled[(settled["void"] != True) & settled["won"].isin([0, 1]) & (pd.to_numeric(settled[col], errors="coerce") > 1)]
    return s.assign(price=pd.to_numeric(s[col]), side="lay", stake=BACKER_STAKE, won=s["won"].astype(int))


def measure(settled: pd.DataFrame, intervals: bool = False) -> dict:
    """CLV against the BSP and P&L after commission on each market's net (us/settle.py), at both price marks; the
    fill feasibility; with ``intervals`` the 90% whole-market bootstrap (us/tom_early's)."""
    from us import settle as SET
    out: dict = {"lays_recorded": int(len(settled)),
                 "void": int((settled["void"] == True).sum()) if len(settled) else 0,
                 "unsettled": int((~settled["won"].isin([0, 1])).sum()) if len(settled) else 0}
    base = settled[settled["void"] != True] if len(settled) else settled
    if len(base):
        size = pd.to_numeric(base["best_lay_size"], errors="coerce")
        out["fill"] = {"lays": int(len(base)), "best_offer_size_at_least_gbp2": int((size >= FILL_STAKE_GBP).sum()),
                       "share": _r(float((size >= FILL_STAKE_GBP).mean()), 4), "needed": FILL_SHARE}
    for mk in MARKS:
        b = evaluable(settled, mk) if len(settled) else settled
        if b.empty:
            out[mk] = {"lays": 0, "note": NONE}
            continue
        s = SET.summary(b[["market_id", "side", "price", "stake", "won"]], COMMISSION)
        liab = float((b["price"] - 1).sum())
        clv = pd.to_numeric(b[f"clv_{mk}"], errors="coerce")
        o = {"lays": int(len(b)), "markets": int(b["market_id"].nunique()), "days": int(b["day"].nunique()),
             "mean_clv": _r(clv.mean(), 5), "clv_n": int(clv.notna().sum()), "net": s["net"],
             "commission": s["commission"], "roi_on_stake": _r(s["net"] / s["stake"], 5),
             "liability": round(liab, 2), "roi_on_liability": _r(s["net"] / liab, 5) if liab else None}
        if intervals:
            mk_ = SET.by_market(b[["market_id", "side", "price", "stake", "won"]], COMMISSION).set_index("market_id")
            c = b[clv.notna()].groupby("market_id").agg(clv_sum=(f"clv_{mk}", "sum"), n=(f"clv_{mk}", "size"))
            per = mk_.join(c, how="left").fillna({"clv_sum": 0.0, "n": 0})
            pc = per[per["n"] > 0]
            o["clv_ci90"] = E._ci(E._draws(pc, "clv_sum", "n")) if len(pc) else [None, None]
            o["roi_ci90"] = E._ci(E._draws(per, "net", "stake"))
        out[mk] = o
    return out


def progress(nights: list[dict], settled: pd.DataFrame) -> dict:
    """Where the read stands: racing days (nights the watch reached at least one mark) and paper lays (recorded, not
    void), each against its bar; the read is due on the first night either is reached."""
    days = sorted({n["day"] for n in nights if n.get("markets_marked", 0) > 0})
    lays = settled[settled["void"] != True] if len(settled) else settled
    by_day = lays.groupby("day").size().cumsum() if len(lays) else pd.Series(dtype=int)
    due_on = None
    for i, d in enumerate(days, 1):
        if i >= READ_DAYS or int(by_day[by_day.index <= d].iloc[-1] if (by_day.index <= d).any() else 0) >= READ_LAYS:
            due_on = d
            break
    return {"racing_days": len(days), "read_days": READ_DAYS, "paper_lays": int(len(lays)), "read_lays": READ_LAYS,
            "dates": [days[0], days[-1]] if days else None, "read_due_on": due_on}


def summary(store) -> dict:
    """The running summary, rebuilt from every settled night and night file (idempotent)."""
    keys = sorted(store.listing(f"{PREFIX}/settled/"))
    rows = [x for k in keys for x in _jsonl(store.get(k))]
    nights = [json.loads(store.get(k)) for k in sorted(store.listing(f"{PREFIX}/nights/"))]
    s = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["day", "market_id", "void", "won"])
    out = {"tag": TAG, "built_utc": _z(datetime.now(timezone.utc)), "nights": len(nights),
           "settled_files": len(keys), "progress": progress(nights, s), "running": measure(s) if len(s) else NONE,
           "night_liability": {n["day"]: {"ltp": n.get("night_liability_ltp"), "best_offer": n.get("night_liability_best_offer"),
                                          "lays": n.get("lays"), "flagged_over_20": n.get("flagged_liability_over_20")}
                               for n in nights},
           "note": "running point figures only; the pass rule is applied once, by --read, when the read is due"}
    return out


# -------------------------------------------------------------------------------------------------------- the read

def guard(tag: str, ledger) -> dict:
    """Before anything is loaded: a first manual dispatch on Actions (us.benter.read_guard), the tag registered with
    this module's SPEC, no result line yet."""
    from us import benter
    benter.read_guard()
    reg, results = benter.registration(tag, ledger)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{tag}: the ledger already holds its result: a registered read is read once")
    if reg.get("spec") != json.loads(json.dumps(SPEC)):
        raise SystemExit(f"{tag}: the registered spec is not the code's")
    return reg


def verdict(m: dict) -> dict:
    b = m.get("best_offer") or {}
    c = {"clv_ci90_above_zero_at_best_offer": bool((b.get("clv_ci90") or [None])[0] is not None and b["clv_ci90"][0] > 0),
         "roi_ci90_above_zero_at_best_offer": bool((b.get("roi_ci90") or [None])[0] is not None and b["roi_ci90"][0] > 0),
         "fill_share_at_least_0_8": bool((m.get("fill") or {}).get("share") is not None
                                         and m["fill"]["share"] >= FILL_SHARE)}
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
    ap.add_argument("--date", default=None, help="the US racing day, YYYY-MM-DD (default today, UK)")
    ap.add_argument("--catalogue", default="s3", help="'s3' (the us-stream recorder's), 'betfair', or a local json")
    ap.add_argument("--catalogue-wait-min", type=float, default=0.0)
    ap.add_argument("--source", action="append", default=[], help="name=s3|path: a block source (us/feature_cache.py)")
    ap.add_argument("--drf-db", default="", help="a local drf_results.sqlite for the starter history")
    ap.add_argument("--until", default="04:45", help="UK time the watch stops (before 12:00: the next morning)")
    ap.add_argument("--tag", default=TAG)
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
        held = _jsonl(store.get(f"{PREFIX}/{day}.jsonl"))
        night_prev = json.loads(store.get(f"{PREFIX}/nights/{day}.json") or b"{}")
        w = Watch(day, fc, risk=kernel(), done=set(night_prev.get("decided") or ()))
        w.lays = held                                     # a restart keeps the night's lays and its decided markets
        w.closed = _jsonl(store.get(f"{PREFIX}/{day}_closed.jsonl"))
        w.closed_done = {c["market_id"] for c in w.closed}

        def put(w_: Watch) -> None:
            body = "".join(json.dumps(x, default=str) + "\n" for x in w_.lays).encode()
            store.put(f"{PREFIX}/{day}.jsonl", body)
            (out / f"tom_paper_{day}.jsonl").write_bytes(body)
            cb = "".join(json.dumps(x, default=str) + "\n" for x in w_.closed).encode()
            store.put(f"{PREFIX}/{day}_closed.jsonl", cb)
            n = {**night_prev, **w_.night(), "marks": night_prev.get("marks", []) + w_.marks}
            n["markets_marked"] = len(n["marks"])
            store.put(f"{PREFIX}/nights/{day}.json", json.dumps(n, default=str).encode())
            (out / f"night_{day}.json").write_text(json.dumps(n, indent=1, default=str))

        data = BetfairData(source="us_tom_paper")         # read-only: its reader refuses every order method
        data.login()
        rep = run_watch(w, data, stop_at(date.fromisoformat(day), a.until), put=put)
        put(w)
        print(json.dumps({k: v for k, v in rep.items() if k != "decided"}, indent=1, default=str))
        return 0

    if a.settle:
        lays = _jsonl(store.get(f"{PREFIX}/{day}.jsonl"))
        closed = _jsonl(store.get(f"{PREFIX}/{day}_closed.jsonl"))
        targets = store.get_parquet(config.TARGETS_KEY) if lays else None
        rows, rep = settle_day(lays, targets, closed)
        rep["day"] = day
        rep["targets_dates"] = ([str(targets["meeting_date"].min()), str(targets["meeting_date"].max())]
                                if targets is not None and len(targets) else NONE)
        body = "".join(json.dumps(x, default=str) + "\n" for x in rows).encode()
        if rows:
            store.put(f"{PREFIX}/settled/{day}.jsonl", body)
        (out / f"settled_{day}.jsonl").write_bytes(body)
        rep["night"] = measure(pd.DataFrame(rows)) if rows else NONE
        a.summary = True
        print(json.dumps(rep, indent=1, default=str))

    if a.summary:
        s = summary(store)
        store.put(f"{PREFIX}/summary.json", json.dumps(s, default=str).encode())
        (out / "tom_paper_summary.json").write_text(json.dumps(s, indent=1, default=str))
        print(json.dumps(s, indent=1, default=str))
        return 0

    if a.read:
        keys = sorted(store.listing(f"{PREFIX}/settled/"))
        rows = [x for k in keys for x in _jsonl(store.get(k))]
        nights = [json.loads(store.get(k)) for k in sorted(store.listing(f"{PREFIX}/nights/"))]
        s = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["day", "market_id", "void", "won"])
        pr = progress(nights, s)
        if not pr["read_due_on"]:
            raise SystemExit(f"{a.tag}: the read is not due: {pr}")
        s = s[s["day"] <= pr["read_due_on"]]
        m = measure(s, intervals=True)
        rep = {"tag": a.tag, "registered_when": reg.get("when"), "built_utc": _z(datetime.now(timezone.utc)),
               "spec": SPEC, "progress": pr, "measures": m, "verdict": verdict(m)}
        text = json.dumps(rep, indent=1, default=str)
        (out / "us_tom_paper_read.json").write_text(text)
        store.put(f"{PREFIX}/read.json", text.encode())
        print(text)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
