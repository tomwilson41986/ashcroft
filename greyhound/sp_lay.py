"""The residual's lay at the Betfair SP, live (the owner, 21 Nov 2026: "Put any possible profitable strategies live";
then, asked: the bottom-10% SP lay only, GBP50 a lay, live today; later the same day: "yes add the place lay live, same
limit", then "daily loss limit GBP1000").

The rule is the paper forward test's gate rule (ledger greyhound-sp-offset-forward-1120; research/greyhound/
sp_offset_forward.py): the frozen residual on the BSP, served from the morning card (S3 sources/greyhound/sp_offset/
served/<day>.csv), and every runner whose centred residual is at or under the frozen lay_bottom10 cut is laid at the
Betfair SP: in the WIN market and, from 21 Nov 2026, to be placed in the race's PLACE market at the place SP (the
strategy screen's lay_place_sp, ledger greyhound-residual-strategies-1121). This trader reads the served picks and
nothing else of the model: it never prices a race itself.

- **When**: each pick is laid once a market, in the last ``place_from_seconds`` (600) before its race's scheduled off and
  no later than ``place_to_seconds`` (20) before it, while the market is open and not in play.
- **How**: a MARKET_ON_CLOSE lay for ``liability`` (GBP50) of liability in the WIN market and ``place_liability``
  (GBP50) in the PLACE market (``trading.exchange.LiveExchange.lay_at_bsp``, the horse trader's own SP lay), matched at
  the SP when each market reconciles at the off. The PLACE market is the race's (the same event and start in the
  recorder's catalogue, betfair_live/<day>/markets_greyhound.csv), the runner matched by name
  (research/greyhound/place_live.py); a race with no single PLACE market, or a runner not found in it, is laid to win only.
- **The place lay on paper** (the owner, 21 Dec 2026: "stop place lays in live, keep tracking them on paper";
  ``place_mode`` "paper", ledger greyhound-sp-lay-place-paper-1221): no PLACE order is sent. Each place decision the
  trader would have made (the same pick, the two-place rule, the intact-race check) is written to the live ledger as
  ``paper_place`` (status PAPER), outside the loss limit, and read at the settled place SP by the daily calibration
  (research/greyhound/sp_lay_calibration.py). ``place_mode`` "live" sends the place lay as before.
- **Two places only** (the owner, 7 Dec 2026: "skipping 3-place markets in the live trader"): a PLACE market is laid
  only when it pays at most ``place_max_places`` (2) places, read once a market from Betfair's market book
  (``numberOfWinners``). The review's backtest lost 25.6% a lay in markets paying 3 (184 lays, 90% -34.8 to -16.4; ledger
  greyhound-sp-lay-review-1130, run 46388754526) against +2.43% in those paying 2. A market paying more is skipped (its
  win lay still goes); one whose places cannot be read is not laid that poll (held, tried again the next).
- **The model, refitted monthly** (the owner, 7 Dec 2026: "move the frozen model to monthly refits"; ``model``
  "monthly"): from 8 Dec 2026 the picks and the cut are the monthly refit's (research/greyhound/sp_offset_challenger.py:
  the same recipe fitted again at 03:13 UTC on the 1st of each month on every race to the end of the month before,
  served from the same card the same way to ``sp_offset/challenger/served/<day>.csv``), with the day's own
  lay_bottom10 cut from that day's pin (``challenger/served/<day>.json``: the model is fixed at the day's first serve).
  The refit cadence backtest (ledger greyhound-refit-cadence-1207, run 47798563984) found the monthly refit ahead of a
  fit left alone by 0.00041 a race in log-loss (90% 0.00029 to 0.00053). A day with no pin lays nothing: the frozen
  model is never a fallback, so a day's lays always come from one model. ``model`` "frozen" reads the frozen test's
  files as before 8 Dec (the off switch). The frozen model goes on serving and settling on paper, unchanged.
- **The picks from the overnight blend** (the owner, 25 Dec 2026: "If it looks promising, then switch to it"; ``model``
  "blend"): the picks and the cut are the frozen blend's (research/greyhound/blend_forward.py; ledger
  greyhound-blend-forward-1225, greyhound-blend-newest-1225): ``blend_forward/served/<day>.csv``, each race written
  once, at least 10 minutes before its off, by hourly serves from 08:07 UTC, laid at the blend's own lay_bottom10 cut
  in ``blend_forward/meta.json``. The ledger's model reads "blend <the day it was frozen>". One line switches back:
  CONFIG ``model`` "monthly". The monthly refit goes on serving and settling on paper, unchanged, and the blend's
  daily settlement scores the two side by side (greyhound-blend-forward.yml).
  - A race is taken as first read and never read again; a later serve only adds races. It is taken only once the
    day's health file covers its serve (``served_utc`` at or before the health's ``serve_utc``): no health, no lay.
    A serve writes its races, then its health. One seen without its health for 10 minutes, or until a later serve's
    health took its place, died in between: its races are never laid that day (an ``alert`` row, read back after a
    restart), since a later serve's health does not speak for them. A session that was not running while the health
    was missing cannot tell, and takes them as covered.
  - A race or a day the blend did not serve is not laid. No other model stands in, and a session restarted under
    another model than the one that already decided picks that day lays nothing more until the next day.
  - ``complete`` false blocks the rest of the day, as below. So does ``changed_code`` (the engine or a table the blend
    reads is no longer the code it was fitted on; ``lay_on_changed_code`` overrides): the blend is never refitted, so
    its inputs would stay skewed until someone looks. The engine's code has not changed since 24 Nov 2026.
  - No place decisions, live or paper. The paper place rows' readings (greyhound-sp-lay-place-paper-1221,
    greyhound-sp-lay-place-forward-1207) are of the residual's picks; the blend's would be another rule under the
    same tag, and the blend has no place evidence of its own.
- **What is skipped**: a pick whose runner, or any runner served in its race, is no longer active in that market (the
  paper test counts only races where every served runner gets an SP); a market that is closed, suspended or in play.
- **The daily loss limit** (``daily_loss_limit``, GBP1,000, win and place together): no lay whose worst case (the day's
  settled net after commission, less every placed lay not yet settled at its full liability, less this lay's) would
  take the day past minus the limit; none at all once the settled net reaches minus the limit. A dog laid both to win
  and to be placed counts at both liabilities. So the day can never lose more than the limit.
- **A serve on a broken history lays nothing** (the greyhound review, 17 Dec 2026; the owner: "make all changes"):
  the monthly serve writes ``challenger/served/<day>.health.json`` (research/greyhound/sp_offset_challenger.py
  ``serve_health``). A day whose GBGB history had a day left out, or stood in by a stored copy under 80% of that
  weekday's usual races, is not complete: from the poll that reads it, nothing more is laid that day (a ``block``
  row in the ledger, the reason in the status). A day whose model month is not the day's month (a refit that failed
  on the 1st) is flagged (an ``alert`` row, ``stale_model`` in the status) and laid as before. A day with no health
  file (a serve from before this change) is laid as before.
- **Picks that cannot be read**: a load that fails once the cut is read is tried again every poll, and the races held
  stand. It is an ``alert`` row when the failures start and ``load_error`` in the status while they last; a session
  that ends with them still failing exits 1, so the job fails and the owner is told. One that fails before the cut is
  read ends the job at once.
- **Liability freed by a void** (the same review): a lay Betfair voided, lapsed or cancelled (listClearedOrders with
  those statuses, our ``spl-`` references only) no longer counts against the limit; before, only a SETTLED market
  freed it, so such a lay was held at its full liability all day (never a breach, only room lost).
- **Stop**: the S3 objects ``greyhound/sp_lay/STOP`` and ``trading/STOP`` (greyhound-stop.yml trader sp_lay) stop new
  lays within a poll. It asks Betfair to cancel the SP lays not yet matched too, but do not count on it: all four
  cancels of 21 Dec 2026 were refused and the lays stood, so a lay already placed runs. An unreadable switch counts as
  STOP. ``greyhound/STOP`` (the early lay's) does not stop this trader.
- **Real orders** only with ``--live`` and ``GREYHOUND_SP_LAY=live``; otherwise the same decisions are logged and
  nothing is sent. Orders carry ``spl-<mmdd>-<market>-<selection>`` (win) and ``spl-p<mmdd>-...`` (place) references.
  Ledger: ``sources/greyhound/sp_lay/<mode>/<day>/ledger.csv``; status beside it.

    GREYHOUND_SP_LAY=live python -m greyhound.sp_lay --trade --live --until 22:30
    python -m greyhound.sp_lay --reconcile --date 2026-11-21
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd

log = logging.getLogger(__name__)

PREFIX = "greyhound/sp_lay"
REF = "spl-"
STOP_KEYS = ("greyhound/sp_lay/STOP", "trading/STOP")
RULE = "lay_bottom10"
CONFIG = {
    "liability": 50.0,                 # the owner, 21 Nov 2026: "GBP50 a lay" (the WIN market)
    "place": True,                     # the owner, 21 Nov 2026: "yes add the place lay live, same limit"
    "place_mode": "paper",             # the owner, 21 Dec 2026: "stop place lays in live, keep tracking them on paper"
                                       # ("live": the place lay is sent as before; ledger greyhound-sp-lay-place-paper-1221)
    "place_liability": 50.0,           # the same GBP50 a lay in the PLACE market
    "place_max_places": 2,             # the owner, 7 Dec 2026: skip the PLACE markets paying 3 places
    "model": "blend",                  # the owner, 25 Dec 2026: "If it looks promising, then switch to it" (the overnight
                                       # blend). To switch back: "monthly" (the refit, live 8 Dec 2026 on) or "frozen"
    "daily_loss_limit": 1000.0,        # the owner, 21 Nov 2026: "daily loss limit GBP1000" (win and place together;
                                       # GBP300 from 08:12 UTC that morning, then GBP500 asked, then GBP1,000)
    "place_from_seconds": 600.0,       # lay in the last 10 minutes before the off, so the loss limit acts race by race
    "place_to_seconds": 20.0,          # and never in the last 20 seconds (the market may already be suspending)
    "poll_seconds": 15.0,
    "reload_seconds": 120.0,           # the served file and the catalogue: later serves add the races listed late
    "settled_every_seconds": 120.0,    # the day's settled net from Betfair's cleared orders
    "lay_on_incomplete_history": False,  # the greyhound review, 17 Dec 2026: no lays on a serve whose history broke
    "lay_on_changed_code": False,      # the blend: no lays once the code its inputs are built with has changed
}
MODELS = ("blend", "monthly", "frozen")
HEALTH_WAIT = timedelta(minutes=10)    # the blend writes a serve's health seconds after its races; serves are 30 min apart
NO_HEALTH = "a serve died before its health was written: its races are not laid: "   # then its served_utc (resume reads it)
SERVED_NEEDS = ("race_id", "market_id", "selection_id", "off_utc", "s")
FREED_STATUSES = ("VOIDED", "LAPSED", "CANCELLED")   # a lay in one of these frees its liability
LEDGER_FIELDS = ["time_utc", "mode", "kind", "action", "market_id", "selection_id", "race_id", "track", "race_time",
                 "trap", "dog", "s", "off_utc", "seconds_to_off", "liability", "bet_id", "status", "error",
                 "settled_net", "open_liability", "note", "model"]


def switch_on(env=None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("GREYHOUND_SP_LAY", "")).strip().lower() == "live"


def ref_for(day: date, market_id: str, selection_id, kind: str = "win") -> str:
    tag = "p" if kind == "place" else ""
    return f"{REF}{tag}{day:%m%d}-{market_id}-{int(selection_id)}"[:32]


def is_ours(ref, day: date) -> bool:
    """A customerOrderRef of this trader on ``day``: a win (``spl-<mmdd>-``) or a place (``spl-p<mmdd>-``) lay."""
    ref = str(ref or "")
    return ref.startswith(f"{REF}{day:%m%d}-") or ref.startswith(f"{REF}p{day:%m%d}-")


def kill_switch(store, keys=STOP_KEYS, every: float = 5.0):
    """True while S3 holds any of ``keys``; an unreadable switch counts as STOP (greyhound.live._exists)."""
    from greyhound.live import _exists
    state = {"at": 0.0, "on": False}

    def check() -> bool:
        now = time.monotonic()
        if state["at"] and now - state["at"] < every:
            return state["on"]
        state["at"] = now
        state["on"] = any(_exists(store, k) for k in keys)
        return state["on"]
    return check


# --------------------------------------------------------------------------------------------------------------------
# The picks and the decisions (pure: tested without an exchange)
# --------------------------------------------------------------------------------------------------------------------

def picks(served: pd.DataFrame, cut: float) -> pd.DataFrame:
    """The served runners the rule lays: centred residual at or under the frozen cut, with a market and a selection."""
    s = served.assign(s=pd.to_numeric(served.s, errors="coerce"))
    p = s[(s.s <= cut) & s.market_id.notna() & s.selection_id.notna()].copy()
    p["market_id"] = p.market_id.astype(str)
    p["selection_id"] = pd.to_numeric(p.selection_id, errors="coerce").astype("int64")
    return p


def place_pairs(catalogue: pd.DataFrame | None) -> pd.DataFrame:
    """Each WIN runner's PLACE market and selection: the race's PLACE market (the same event and start), the runner by
    its name without the trap prefix (research/greyhound/place_live.py). A race with more than one PLACE market is
    left out (which to lay cannot be told)."""
    cols = ["market_id", "selection_id", "place_market_id", "place_selection_id"]
    if catalogue is None or not len(catalogue) or "market_type" not in catalogue:
        return pd.DataFrame(columns=cols)
    mk = catalogue.assign(market_id=catalogue.market_id.astype(str),
                          selection_id=pd.to_numeric(catalogue.selection_id, errors="coerce"))
    mk = mk.dropna(subset=["selection_id"]).drop_duplicates(["market_id", "selection_id"])
    mk = mk.assign(race=mk.event_id.astype(str) + "|" + mk.market_start_utc.astype(str),
                   name=mk.runner_name.astype(str).str.replace(r"^\d+\.\s*", "", regex=True).str.strip().str.lower())
    win = mk[mk.market_type.astype(str) == "WIN"][["race", "name", "market_id", "selection_id"]]
    plc = mk[mk.market_type.astype(str) == "PLACE"][["race", "name", "market_id", "selection_id"]]
    one = plc.groupby("race").market_id.transform("nunique") == 1
    plc = plc[one].rename(columns={"market_id": "place_market_id", "selection_id": "place_selection_id"})
    out = win.merge(plc, on=["race", "name"], how="inner")
    out["selection_id"] = out.selection_id.astype("int64")
    out["place_selection_id"] = out.place_selection_id.astype("int64")
    return out[cols].drop_duplicates(["market_id", "selection_id"])


def with_place(p: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """The picks with their PLACE market and selection where the catalogue has one (else empty)."""
    if not len(pairs):
        return p.assign(place_market_id=pd.NA, place_selection_id=pd.NA)
    return p.merge(pairs, on=["market_id", "selection_id"], how="left")


def due(p: pd.DataFrame, now: datetime, done: set, cfg: dict) -> pd.DataFrame:
    """The picks to lay now: off between ``place_to`` and ``place_from`` seconds from now, with a market still to
    decide (the WIN lay, or the PLACE lay where there is one and the place lay is on)."""
    if not len(p):
        return p
    secs = (pd.to_datetime(p.off_utc, utc=True, errors="coerce") - pd.Timestamp(now)).dt.total_seconds()
    has_place = "place_market_id" in p and cfg.get("place")
    pend = []
    for r in p.itertuples(index=False):
        w = (str(r.market_id), int(r.selection_id)) not in done
        pl = bool(has_place and pd.notna(r.place_market_id)
                  and (str(r.place_market_id), int(r.place_selection_id)) not in done)
        pend.append(w or pl)
    mask = (secs <= cfg["place_from_seconds"]) & (secs >= cfg["place_to_seconds"]) & pd.Series(pend, index=p.index)
    out = p[mask].copy()                       # never .assign a full Series to an empty frame: it rebuilds the rows
    out["seconds_to_off"] = secs[mask].to_numpy()
    return out


def race_intact(sids, book) -> tuple[bool, str]:
    """Whether a race may be laid in this market: open and not in play, and every runner served in it (``sids``, this
    market's selection ids) still active."""
    if book is None:
        return False, "no book"
    if str(book.status) != "OPEN" or book.inplay:
        return False, f"market {book.status}{' in play' if book.inplay else ''}"
    for sid in sids:
        q = book.runners.get(int(sid))
        if q is None or str(q.status) != "ACTIVE":
            return False, f"runner {int(sid)} {getattr(q, 'status', 'missing')}"
    return True, ""


def loss_room(settled_net: float, open_liability: float, liability: float, limit: float) -> tuple[bool, str]:
    """A lay is allowed only if the day, at its worst (every open lay and this one lost), stays within the limit."""
    if settled_net <= -limit:
        return False, f"the day's settled net {settled_net:.2f} has reached the limit -{limit:.2f}"
    worst = settled_net - open_liability - liability
    if worst < -limit - 1e-9:
        return False, f"worst case {worst:.2f} would pass the limit -{limit:.2f}"
    return True, ""


def net_after_commission(profit_by_market: dict, comm: float) -> float:
    """Betfair's profit on our bets, a market at a time, commission off a market's gain."""
    return float(sum(v - comm * max(v, 0.0) for v in profit_by_market.values()))


def freed_bets(call, market_ids, day: date) -> set:
    """Our lays (``spl-`` references of ``day``) Betfair voided, lapsed or cancelled on these markets: bet ids.
    ``call``: an API call (``LiveExchange._call``). A status not read is left out (its lays stay counted)."""
    out: set = set()
    mids = sorted({str(m) for m in market_ids})
    for st in FREED_STATUSES:
        for i in range(0, len(mids), 50):
            start = 0
            while True:
                try:
                    reply = call("listClearedOrders", {"betStatus": st, "marketIds": mids[i:i + 50],
                                                       "fromRecord": start, "recordCount": 1000}) or {}
                except Exception as exc:
                    log.warning("%s orders not read (%s): those lays stay counted", st, exc)
                    break
                got = reply.get("clearedOrders", []) or []
                out |= {str(c.get("betId")) for c in got if is_ours(c.get("customerOrderRef"), day) and c.get("betId")}
                if not reply.get("moreAvailable") or not got:
                    break
                start += len(got)
    return out


def health_verdict(health: dict | None, pin_month: str | None, day: date) -> tuple[str, bool]:
    """From the serve's health file and the pin: the reason to lay nothing today (empty if none) and whether the
    model month served is stale (not the day's month)."""
    block = ""
    if health and not health.get("complete", True):
        block = "; ".join(health.get("why") or []) or "the serve's history was not whole"
    stale = bool(pin_month) and str(pin_month) != f"{day:%Y-%m}"
    return block, stale


def add_races(held: pd.DataFrame, served: pd.DataFrame, upto: str, ds: str) -> pd.DataFrame:
    """The day's races as held, with the served file's new ones: of day ``ds``, written by the serve the health file
    covers (``upto``, its serve_utc) or an earlier one. A race held, or whose market is, is never replaced."""
    new = served[(served.day.astype(str) == ds) & (served.served_utc.astype(str) <= upto)]
    if len(held):
        new = new[~new.race_id.isin(set(held.race_id)) & ~new.market_id.isin(set(held.market_id.dropna()))]
        return pd.concat([held, new], ignore_index=True) if len(new) else held
    return new.reset_index(drop=True)


def served_frame(raw: bytes) -> pd.DataFrame:
    """A served file, refused when it lacks a column the lay is decided on."""
    got = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str, "race_id": str})
    lost = [c for c in SERVED_NEEDS if c not in got]
    if lost:
        raise ValueError(f"the served file has no column {', '.join(lost)}")
    return got


def _catalogue(day: date):
    from betfair_recorder import _read_day_csv
    return _read_day_csv(day, "markets_greyhound.csv")


# --------------------------------------------------------------------------------------------------------------------
# The trader
# --------------------------------------------------------------------------------------------------------------------

class SpLay:
    def __init__(self, store, x, cfg: dict, day: date, live: bool, kill=lambda: False, comm: float = 0.02,
                 clock=lambda: datetime.now(timezone.utc), catalogue=_catalogue):
        self.store, self.x, self.cfg, self.day, self.live = store, x, cfg, day, live
        self.kind = str(cfg.get("model", "frozen"))
        if self.kind not in MODELS:                 # a misspelt model never falls to another one
            raise ValueError(f"CONFIG model {self.kind!r} is not one of {MODELS}")
        # the place rows, live or paper, are read as the residual's picks: the blend decides none
        self.place_on = bool(cfg.get("place")) and self.kind != "blend"
        self.kill, self.comm, self.clock, self.catalogue = kill, comm, clock, catalogue
        self.mode = "live" if live else "paper"
        self.rows: list[dict] = []
        self.done: set = set()                      # (market, selection) laid or decided not to lay
        self.placed: dict = {}                      # (market, selection) -> {bet, liability, off, kind} of each lay sent
        self.held: set = set()                      # picks held back by the loss limit (logged once)
        self._status_at = 0.0
        self.served = pd.DataFrame()
        self.pairs = place_pairs(None)
        self.places: dict = {}                      # PLACE market -> the places it pays (Betfair's numberOfWinners)
        self.cut: float | None = None
        self.model = ""                             # the day's one model: "blend YYYY-MM-DD", "monthly YYYY-MM" or "frozen"
        self.settled = {"net": 0.0, "markets": set(), "at": None}
        self.freed: set = set()                     # bet ids Betfair voided, lapsed or cancelled: no liability
        self.blocked = ""                           # why nothing more is laid today (a serve on a broken history)
        self.stale_model = False                    # the model month served is not the day's month
        self.stopped_cancelled = False
        self.load_error: dict | None = None         # while the served picks cannot be read: since when, and the error
        self.no_health: dict = {}                   # the blend: a serve seen without its health -> when first seen
        self.dead_serves: set = set()               # the blend: serves whose health never came, never laid

    # the record ------------------------------------------------------------------------------------------------
    def _key(self, name: str) -> str:
        return f"{PREFIX}/{self.mode}/{self.day:%Y-%m-%d}/{name}"

    def _write(self, row: dict) -> None:
        row = {"time_utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": self.mode, "model": self.model, **row}
        self.rows.append({k: row.get(k, "") for k in LEDGER_FIELDS})
        try:
            buf = io.StringIO()
            pd.DataFrame(self.rows, columns=LEDGER_FIELDS).to_csv(buf, index=False)
            self.store.put(self._key("ledger.csv"), buf.getvalue().encode())
        except Exception as exc:                    # the record never stops the trading
            log.warning("ledger not written: %s", exc)

    def status(self, state: str, force: bool = False, **extra) -> None:
        if not force and time.monotonic() - self._status_at < 60:
            return
        self._status_at = time.monotonic()
        kinds = {}
        for v in self.placed.values():
            kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
        try:
            self.store.put(self._key("status.json"), json.dumps({
                "time_utc": self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": self.mode, "state": state,
                "lays_sent": len(self.placed), "lays_by_market": kinds, "daily_loss_limit": self.cfg["daily_loss_limit"],
                "place_on": self.place_on, "place_mode": self.place_mode(),
                "place_paper_rows": sum(1 for r in self.rows if r["action"] == "paper_place"),
                "place_races_mapped": int(len(self.pairs)),
                "settled_net": round(self.settled["net"], 2), "open_liability": round(self.open_liability(), 2),
                "model": self.model or "no served model yet", "cut": self.cut,
                "blocked": self.blocked or None, "stale_model": self.stale_model, "freed_lays": len(self.freed),
                "load_error": self.load_error, "serves_without_health": sorted(self.dead_serves),
                **extra}, default=str).encode())
        except Exception as exc:
            log.warning("status not written: %s", exc)

    def resume(self) -> None:
        """A restarted session: what an earlier one decided today (its ledger) is not decided again, and the lays it
        sent count against the limit. A ledger from before the place lay (no 'kind') is all win."""
        raw = self.store.get(self._key("ledger.csv"))
        if not raw:
            return
        led = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str, "bet_id": str})
        self.rows = led.reindex(columns=LEDGER_FIELDS).fillna("").to_dict("records")
        for r in self.rows:                         # a bet id written as a number by an earlier resume: 123.0 -> 123
            b = str(r.get("bet_id") or "")
            r["bet_id"] = b[:-2] if b.endswith(".0") else b
            if r["action"] == "alert" and str(r["note"]).startswith(NO_HEALTH):
                self.dead_serves.add(str(r["note"])[len(NO_HEALTH):])
            if str(r["selection_id"]) in ("", "nan"):
                continue
            k = (str(r["market_id"]), int(float(r["selection_id"])))
            if r["action"] in ("lay", "paper_lay", "paper_place", "skip"):
                self.done.add(k)                    # a paper place row is decided, never an open lay (no liability)
            if r["action"] in ("lay", "paper_lay") and str(r["status"]) in ("PENDING", "PAPER", "UNKNOWN"):
                self.placed[k] = {"bet": str(r.get("bet_id") or ""),
                                  "liability": float(r.get("liability") or self.cfg["liability"]),
                                  "off": str(r.get("off_utc") or ""), "kind": str(r.get("kind") or "win")}
        log.info("resumed: %d decided, %d lays sent", len(self.done), len(self.placed))
        others = {str(r["model"]) for r in self.rows if r["action"] in ("lay", "paper_lay", "paper_place", "skip")
                  and str(r["model"]) and str(r["model"]).split(" ")[0] != self.kind}
        if others:                                  # a day's picks come from one model
            self._block(f"{', '.join(sorted(others))} has already decided picks today: {self.kind} starts tomorrow")

    def _block(self, why: str) -> None:
        """Nothing more is laid today; the reason in the ledger once and in the status."""
        if self.blocked:
            return
        self.blocked = why
        self._write({"action": "block", "note": f"no more lays today: {why}"})
        log.warning("no more lays today: %s", why)

    # the served picks ------------------------------------------------------------------------------------------
    def load(self) -> None:
        from research.greyhound import sp_offset_forward as fw
        ds = f"{self.day:%Y-%m-%d}"
        if self.kind == "blend":
            self.load_blend(ds)
            return
        if self.kind == "monthly":
            from research.greyhound import sp_offset_challenger as ch
            if self.cut is None:                    # the day's pin: its model month and cut, fixed at its first serve
                raw = self.store.get(ch.pin_key(ds))
                if raw:
                    pin = json.loads(raw)
                    self.cut, self.model = float(pin["cuts"][RULE]), f"monthly {pin.get('month')}"
                    log.info("the monthly refit %s serves %s: lay_bottom10 cut %.5f", pin.get("month"), ds, self.cut)
            served_key = ch.served_key(ds)
            if self.cut is not None:
                self.check_health(ds)
        else:
            if self.cut is None:
                raw = self.store.get(fw.META_KEY)
                if raw:
                    self.cut, self.model = float(json.loads(raw)["cuts"][RULE]), "frozen"
            served_key = f"{fw.PREFIX}/served/{ds}.csv"
        raw = self.store.get(served_key) if self.cut is not None else None
        if raw:
            self.served = served_frame(raw)
        if self.place_on:
            try:
                self.pairs = place_pairs(self.catalogue(self.day))
            except Exception as exc:                # no catalogue: the win lays go on, the place lays wait
                log.warning("the catalogue was not read (%s): no place lays this poll", exc)

    def load_blend(self, ds: str) -> None:
        """The frozen blend's cut, once, and the races its serves have written since the last read."""
        from research.greyhound import blend_forward as bf
        if self.cut is None:
            raw = self.store.get(f"{bf.PREFIX}/meta.json")
            if not raw:
                log.warning("no frozen blend stored: nothing is laid")
                return
            meta = json.loads(raw)
            cut = float(meta["cuts"][RULE])
            if meta.get("tag") != bf.TAG or not (math.isfinite(cut) and cut < 0):
                raise ValueError(f"not the frozen blend's meta: tag {meta.get('tag')}, cut {cut}")
            self.cut, self.model = cut, f"blend {str(meta['frozen_utc'])[:10]}"
            log.info("the %s serves %s: lay_bottom10 cut %.5f", self.model, ds, self.cut)
        raw = self.store.get(f"{bf.PREFIX}/served/{ds}.csv")
        if not raw:
            return
        got = served_frame(raw)
        # after the races: it is written after them. One that cannot be read is a failed load (``load_or_say``)
        health = json.loads(self.store.get(f"{bf.PREFIX}/served/{ds}.health.json") or b"null")
        upto = str((health or {}).get("serve_utc") or "")
        self.watch_serves(set(got.served_utc[got.day.astype(str) == ds].astype(str)), upto)
        if not health:
            log.warning("the blend's races have no health file yet: none is added")
            return
        why, _ = health_verdict(health, None, self.day)
        if why and not self.cfg.get("lay_on_incomplete_history"):
            self._block(why)
        code = health.get("changed_code") or []
        if code and not self.cfg.get("lay_on_changed_code"):
            self._block(f"the blend was served on changed code: {', '.join(map(str, code))}")
        self.served = add_races(self.served, got[~got.served_utc.astype(str).isin(self.dead_serves)], upto, ds)

    def watch_serves(self, serves: set, upto: str) -> None:
        """The serves in the blend's file against the health's (``upto``, its serve_utc): one seen without its health
        for ``HEALTH_WAIT``, or until a later serve's health took its place, is dead: its races are never laid."""
        now = self.clock()
        for u in sorted(serves - self.dead_serves):
            if u == upto:
                self.no_health.pop(u, None)
                continue
            if u > upto:
                if now - self.no_health.setdefault(u, now) < HEALTH_WAIT:
                    continue
            elif u not in self.no_health:           # an earlier serve, never seen without its health
                continue
            self.dead_serves.add(u)
            self._write({"action": "alert", "note": f"{NO_HEALTH}{u}"})
            log.warning("%s%s", NO_HEALTH, u)

    def load_or_say(self) -> bool:
        """``load``, a failure kept in the status and, when the failures start, in the ledger. Before the cut is read
        it ends the job; after, it is tried again and the races held stand."""
        try:
            self.load()
        except Exception as exc:
            first, self.load_error = self.load_error is None, {
                "since_utc": (self.load_error or {}).get("since_utc") or self.clock().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "error": f"{type(exc).__name__}: {exc}"[:200]}
            if first:
                self._write({"action": "alert", "note": f"the served picks are not read: {self.load_error['error']}"})
            if self.cut is None:
                raise
            log.exception("the served picks were not read (%s): the races held stand", exc)
            return False
        self.load_error = None
        return True

    def check_health(self, ds: str) -> None:
        """The monthly serve's health (``sp_offset_challenger.health_key``) and the pin's month: block the day's
        further lays on a broken history; flag a stale model month. Each written to the ledger once."""
        from research.greyhound import sp_offset_challenger as ch
        try:
            hraw = self.store.get(ch.health_key(ds))
            health = json.loads(hraw) if hraw else None
        except Exception as exc:                    # not read: as a day with no health file (as before)
            log.warning("serve health not read (%s)", exc)
            health = None
        month = self.model.split(" ", 1)[1] if self.model.startswith("monthly ") else None
        block, stale = health_verdict(health, month, self.day)
        if block and not self.cfg.get("lay_on_incomplete_history"):
            self._block(block)
        if stale and not self.stale_model:
            self.stale_model = True
            self._write({"action": "alert", "note": f"stale model: month {month} serves {self.day:%Y-%m}"})
            log.warning("stale model: the monthly refit %s serves %s (the refit on the 1st failed?)", month, ds)

    # the day's money -------------------------------------------------------------------------------------------
    def open_liability(self) -> float:
        """Every lay sent and not yet settled, at its full liability. Live: settled once Betfair's cleared orders hold
        its market. Paper (no settlement to read): open until 10 minutes after its off."""
        if self.live:
            return float(sum(v["liability"] for (m, _), v in self.placed.items()
                             if m not in self.settled["markets"] and str(v.get("bet") or "") not in self.freed))
        cutoff = pd.Timestamp(self.clock()) - pd.Timedelta(minutes=10)
        return float(sum(v["liability"] for v in self.placed.values()
                         if pd.isna(pd.to_datetime(v["off"], utc=True, errors="coerce"))
                         or pd.to_datetime(v["off"], utc=True) > cutoff))

    def refresh_settled(self, force: bool = False) -> None:
        if not self.live or not self.placed:
            return
        now = time.monotonic()
        if not force and self.settled["at"] and now - self.settled["at"] < self.cfg["settled_every_seconds"]:
            return
        self.settled["at"] = now
        mids = sorted({m for m, _ in self.placed})
        try:
            ours = [c for c in self.x.cleared(mids) if is_ours(c.get("customerOrderRef"), self.day)]
        except Exception as exc:                    # unknown: the open lays still count at their full liability
            log.warning("cleared orders not read (%s)", exc)
            return
        paid: dict = {}
        for c in ours:
            paid[str(c.get("marketId"))] = paid.get(str(c.get("marketId")), 0.0) + float(c.get("profit") or 0)
        self.settled["net"] = net_after_commission(paid, self.comm)
        self.settled["markets"] = set(paid)
        open_mids = sorted({m for (m, _), v in self.placed.items() if m not in paid and v.get("bet")})
        if open_mids:
            self.freed = freed_bets(self.x._call, open_mids, self.day)

    def place_mode(self) -> str:
        """'live' only when the config says so in so many words: anything else keeps the place lay on paper."""
        return "live" if str(self.cfg.get("place_mode", "paper")).strip().lower() == "live" else "paper"

    # one poll --------------------------------------------------------------------------------------------------
    def _lay(self, kind: str, mid: str, sid: int, sids, books: dict, base: dict) -> int:
        """One market's decision for one pick: skip, hold, or lay. Returns 1 for a lay sent."""
        k = (str(mid), int(sid))
        if k in self.done:
            return 0
        liab = self.cfg["place_liability"] if kind == "place" else self.cfg["liability"]
        row = {**base, "kind": kind, "market_id": mid, "selection_id": int(sid), "liability": liab}
        ok, why = race_intact(sids, books.get(mid))
        if not ok:
            self.done.add(k)
            self._write({**row, "action": "skip", "note": why})
            return 0
        if self.live and kind == "place" and self.place_mode() != "live":
            # the owner, 21 Dec 2026: no place order; the decision is kept as a paper row (its own action, so nothing
            # that reads the live lays counts it), outside the loss limit: it risks nothing
            self.done.add(k)
            self._write({**row, "mode": "paper", "action": "paper_place", "status": "PAPER",
                         "note": "place lays are on paper (the owner, 21 Dec 2026): no order sent"})
            log.info("paper place lay %s trap %s (s %s): no order", mid, base.get("trap"), base.get("s"))
            return 0
        ok, why = loss_room(self.settled["net"], self.open_liability(), liab, self.cfg["daily_loss_limit"])
        if not ok:                                  # not marked done: room may come back as races settle
            if k not in self.held:
                self.held.add(k)
                self._write({**row, "action": "hold", "note": why, "settled_net": round(self.settled["net"], 2),
                             "open_liability": round(self.open_liability(), 2)})
            return 0
        self.done.add(k)
        if not self.live:
            self.placed[k] = {"bet": "", "liability": liab, "off": str(base["off_utc"]), "kind": kind}
            self._write({**row, "action": "paper_lay", "status": "PAPER"})
            log.info("paper %s lay %s trap %s (s %s), %s s to the off", kind, mid, base.get("trap"), base.get("s"),
                     base.get("seconds_to_off"))
            return 0
        f = self.x.lay_at_bsp(mid, int(sid), liab, ref_for(self.day, mid, sid, kind))
        sent = 0
        if f.status in ("PENDING", "UNKNOWN"):      # UNKNOWN: counted as laid, so the limit holds either way
            self.placed[k] = {"bet": f.bet_id, "liability": liab, "off": str(base["off_utc"]), "kind": kind}
            sent = 1
        self._write({**row, "action": "lay", "bet_id": f.bet_id, "status": f.status, "error": f.error,
                     "settled_net": round(self.settled["net"], 2), "open_liability": round(self.open_liability(), 2)})
        log.info("%s lay at SP %s %s trap %s: %s %s %s", kind, mid, base.get("track"), base.get("trap"), f.status,
                 f.bet_id, f.error)
        return sent

    def read_places(self, mids) -> None:
        """The places each PLACE market pays, from Betfair's market book (``numberOfWinners``; no price projection),
        once a market: a market not read is asked again the next poll."""
        want = sorted({str(m) for m in mids} - set(self.places))
        for i in range(0, len(want), 40):
            try:
                got = self.x._call("listMarketBook", {"marketIds": want[i:i + 40]}) or []
            except Exception as exc:
                log.warning("the places paid were not read (%s): those place lays wait", exc)
                continue
            for b in got if isinstance(got, list) else []:
                n = pd.to_numeric(b.get("numberOfWinners"), errors="coerce")
                if b.get("marketId") and pd.notna(n) and n > 0:
                    self.places[str(b["marketId"])] = int(n)

    def place_allowed(self, pmid: str, psid: int, base: dict) -> bool:
        """Whether a PLACE market's places allow a lay: at most ``place_max_places``. More: skipped for good (its
        win lay still goes). Not read: held, logged once, and tried again the next poll."""
        cap = self.cfg.get("place_max_places")
        k = (str(pmid), int(psid))
        if not cap or k in self.done:
            return True
        n = self.places.get(str(pmid))
        row = {**base, "kind": "place", "market_id": str(pmid), "selection_id": int(psid),
               "liability": self.cfg["place_liability"]}
        if n is None:
            if ("places", k) not in self.held:
                self.held.add(("places", k))
                self._write({**row, "action": "hold", "note": "the places the market pays were not read"})
            return False
        if n > cap:
            self.done.add(k)
            self._write({**row, "action": "skip", "note": f"the PLACE market pays {n} places (laid only at {cap} or fewer)"})
            return False
        return True

    def step(self) -> int:
        stopped = self.kill()
        if stopped:
            if self.live and not self.stopped_cancelled:
                self.cancel_open("stopped (S3 STOP)")
                self.stopped_cancelled = True
            return 0
        self.stopped_cancelled = False
        if self.cut is None or not len(self.served) or self.blocked:
            return 0
        now = self.clock()
        p = with_place(picks(self.served, self.cut), self.pairs if self.place_on else place_pairs(None))
        d = due(p, now, self.done, self.cfg)
        if not len(d):
            return 0
        mids = set(d.market_id)
        if self.place_on:
            mids |= {str(m) for m in d.place_market_id.dropna()}
        try:
            books = self.x.books(sorted(mids))
        except Exception as exc:
            log.warning("books not read (%s): nothing laid this poll", exc)
            return 0
        self.refresh_settled()
        if self.place_on and self.cfg.get("place_max_places"):
            self.read_places(d.place_market_id.dropna())
        sent = 0
        for r in d.itertuples(index=False):
            base = {"race_id": r.race_id, "track": getattr(r, "track", ""), "race_time": getattr(r, "race_time", ""),
                    "trap": getattr(r, "trap", ""), "dog": getattr(r, "dog_name", ""), "s": round(float(r.s), 5),
                    "off_utc": r.off_utc, "seconds_to_off": round(float(r.seconds_to_off), 1)}
            race = self.served[self.served.race_id.astype(str) == str(r.race_id)]
            win_sids = pd.to_numeric(race.selection_id, errors="coerce").dropna().astype("int64").tolist()
            sent += self._lay("win", str(r.market_id), int(r.selection_id), win_sids, books, base)
            if (self.place_on and pd.notna(r.place_market_id)
                    and self.place_allowed(str(r.place_market_id), int(r.place_selection_id), base)):
                # every runner served in the race, in the PLACE market: one missing from the catalogue is not active
                pm = self.pairs.set_index(["market_id", "selection_id"]).place_selection_id
                place_sids = [int(pm.get((str(r.market_id), s), -1)) for s in win_sids]
                sent += self._lay("place", str(r.place_market_id), int(r.place_selection_id), place_sids, books, base)
        return sent

    def cancel_open(self, why: str) -> None:
        """The SP lays not yet matched (their markets not off), cancelled by bet id: never another trader's orders."""
        for (m, s), v in list(self.placed.items()):
            bet = v["bet"]
            if not bet or m in self.settled["markets"]:
                continue
            try:
                reply = self.x._call("cancelOrders", {"marketId": m, "instructions": [{"betId": bet}]}) or {}
                st = str(reply.get("status") or "")
            except Exception as exc:
                st = f"FAILURE: {exc}"[:200]
            self._write({"kind": v["kind"], "market_id": m, "selection_id": s, "action": "cancel", "bet_id": bet,
                         "status": st, "note": why})

    def run(self, until: datetime, sleep=time.sleep) -> dict:
        self.resume()
        last_load = 0.0
        self.status("running", force=True)
        try:
            while self.clock() < until:
                if time.monotonic() - last_load >= self.cfg["reload_seconds"] or not len(self.served):
                    if self.load_or_say():
                        last_load = time.monotonic()
                try:
                    self.step()
                except Exception as exc:            # one bad poll never ends the day
                    log.exception("poll failed: %s", exc)
                self.status("stopped (S3 STOP)" if self.kill() else "running")
                sleep(self.cfg["poll_seconds"])
        finally:
            self.refresh_settled(force=True)
            self.status("finished", force=True)
        lays = [r for r in self.rows if r["action"] in ("lay", "paper_lay")]
        return {"day": f"{self.day}", "mode": self.mode, "model": self.model or "no served model", "picks_served": int(len(picks(self.served, self.cut)))
                if self.cut is not None and len(self.served) else 0, "lays": len(lays),
                "lays_win": sum(1 for r in lays if r.get("kind", "win") in ("win", "")),
                "lays_place": sum(1 for r in lays if r.get("kind") == "place"),
                "place_mode": self.place_mode(),
                "place_paper": sum(1 for r in self.rows if r["action"] == "paper_place"),
                "skips": sum(1 for r in self.rows if r["action"] == "skip"),
                "holds": sum(1 for r in self.rows if r["action"] == "hold"),
                "settled_net": round(self.settled["net"], 2), "open_liability": round(self.open_liability(), 2),
                "load_error": self.load_error}


def reconcile(store, x, day: date, comm: float) -> dict:
    """A live day against Betfair's settled bets: per market what Betfair paid on our ``spl-`` lays, win and place; the
    day's net after commission. Written beside the ledger."""
    raw = store.get(f"{PREFIX}/live/{day:%Y-%m-%d}/ledger.csv")
    if not raw:
        return {"day": f"{day}", "note": "no data found: no live ledger"}
    led = pd.read_csv(io.BytesIO(raw), dtype={"market_id": str})
    if "kind" not in led:
        led["kind"] = "win"
    led["kind"] = led.kind.fillna("win").replace("", "win")
    lays = led[(led.action == "lay") & led.status.isin(["PENDING", "UNKNOWN"])]
    mids = sorted(set(lays.market_id.dropna().astype(str)))
    if not mids:
        return {"day": f"{day}", "note": "no lays"}
    ours = [c for c in x.cleared(mids) if is_ours(c.get("customerOrderRef"), day)]
    paid: dict = {}
    for c in ours:
        paid[str(c.get("marketId"))] = paid.get(str(c.get("marketId")), 0.0) + float(c.get("profit") or 0)
    by_kind = {}
    for kind, g in lays.groupby("kind"):
        km = set(g.market_id.astype(str))
        kp = {m: v for m, v in paid.items() if m in km}
        by_kind[kind] = {"lays": int(len(g)), "settled_markets": len(kp), "profit_gross": round(sum(kp.values()), 2),
                         "profit_net": round(net_after_commission(kp, comm), 2)}
    out = {"day": f"{day}", "lays": int(len(lays)), "markets": len(mids), "settled": len(paid),
           "unsettled": [m for m in mids if m not in paid], "profit_gross": round(sum(paid.values()), 2),
           "profit_net": round(net_after_commission(paid, comm), 2), "commission": comm, "by_kind": by_kind,
           "liability_laid": round(float(pd.to_numeric(lays.liability, errors="coerce").sum()), 2)}
    try:
        store.put(f"{PREFIX}/live/{day:%Y-%m-%d}/reconcile.json", json.dumps(out, indent=1).encode())
    except Exception as exc:
        log.warning("reconciliation not written (%s)", exc)
    return out


def main(argv=None) -> int:
    from betfair_recorder import uk_time_on, uk_today
    from greyhound import costs
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", default=None)
    ap.add_argument("--trade", action="store_true")
    ap.add_argument("--live", action="store_true", help="real orders (only with GREYHOUND_SP_LAY=live)")
    ap.add_argument("--until", default="22:30")   # the last race: 22:20 UK on 21 Nov 2026 (21:45 missed two picks)
    ap.add_argument("--date", default=None)
    ap.add_argument("--reconcile", action="store_true", help="a live day against Betfair's settled bets")
    a = ap.parse_args(argv)
    store = Store(root=a.store)
    comm = costs.commission()
    out: dict = {}
    if a.reconcile:
        from trading.exchange import BetfairData, LiveExchange
        x = LiveExchange(BetfairData(source="greyhound"))
        x.login()
        out["reconcile"] = reconcile(store, x, date.fromisoformat(a.date) if a.date else uk_today() - timedelta(days=1), comm)
    if a.trade:
        from trading.exchange import BetfairData, LiveExchange
        day = date.fromisoformat(a.date) if a.date else uk_today()
        live = a.live and switch_on()
        if a.live and not live:
            log.warning("GREYHOUND_SP_LAY is not 'live': the decisions are logged, nothing is sent")
        cfg = dict(CONFIG)
        if not (math.isfinite(cfg["daily_loss_limit"]) and cfg["daily_loss_limit"] > 0):
            raise SystemExit("no daily loss limit: nothing traded")
        x = LiveExchange(BetfairData(source="greyhound"))
        x.login()
        # read-only, live or paper today: the last three live days against Betfair's settled bets, so a market still
        # unsettled the next morning (22 Nov 2026: two) gets its final figure; reconcile.json is rewritten each time
        rec = []
        for back in range(1, 4):
            try:
                rec.append(reconcile(store, x, day - timedelta(days=back), comm))
            except Exception as exc:
                log.warning("%s not reconciled (%s)", day - timedelta(days=back), exc)
        out["reconcile_yesterday"] = rec[0] if rec else {"note": "not reconciled"}
        out["reconcile_recent"] = [{k: r.get(k) for k in ("day", "note", "lays", "settled", "unsettled", "profit_net",
                                                          "by_kind")} for r in rec]
        log.info("sp lay %s (model %s): GBP%.2f a win lay, %s, daily loss limit GBP%.2f (win and place), commission %.3f",
                 "live" if live else "paper", cfg.get("model", "frozen"), cfg["liability"],
                 (f"GBP{cfg['place_liability']:.2f} a place lay"
                  + ("" if str(cfg.get("place_mode", "paper")).lower() == "live" else " ON PAPER (no place order)"))
                 if cfg.get("place") and cfg.get("model") != "blend" else "no place lays",
                 cfg["daily_loss_limit"], comm)
        out["trade"] = SpLay(store, x, cfg, day, live, kill=kill_switch(store), comm=comm).run(uk_time_on(day, a.until))
    print(json.dumps(out, indent=1, default=str))
    if (out.get("trade") or {}).get("load_error"):  # a day its picks were not read never ends as a quiet one
        log.error("the session ended with the served picks still not read: %s", out["trade"]["load_error"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
