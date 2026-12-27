"""The lay book's exchanges: trading/exchange.py's, with the two orders it does not have.

    lay          a LIMIT lay, FILL_OR_KILL with a smallest fill, as the live trader's back is sent: filled at once or not
                 at all; nothing rests in the book. Betfair reads the price as the worst AVERAGE of what is matched, so
                 the liability is never over stake x (price - 1), though a part may match a tick past it
    back_at_bsp  a back at the Betfair SP (MARKET_ON_CLOSE) of the lay's own stake: the horse that wins pays
                 stake x (SP - price), the one that loses nothing. Betfair's smallest is GBP10 of liability for a lay
                 at the SP and its ordinary minimum for a back (its own example is a back of GBP2)

(Betfair's API pages placeOrders of 2 Nov 2026 and Betting Enums of 14 Dec 2026, read on 26 Dec 2026.)

LiveLays settles a reply that was lost or unclear by Betfair's own record of the orders, as LiveExchange does: only an
order it has not seen before can be the one just sent. Betfair can take 15 s to show a timed-out order, so the record is
read for that long first; an unclear one that still does not show is UNKNOWN, never taken for "not placed". PaperLays
fills against the book last read and sends nothing.
"""

from __future__ import annotations

import logging
import time

from trading.exchange import BetfairData, Fill, LiveExchange, PaperExchange, _floor2

log = logging.getLogger(__name__)


def sp_gone(o: dict) -> bool:
    """Whether an order at the SP is over with nothing matched: Betfair says so by what lapsed, was cancelled or void."""
    return not float(o.get("sizeMatched") or 0.0) and any(float(o.get(k) or 0.0) > 0 for k in (
        "sizeLapsed", "sizeCancelled", "sizeVoided"))


def sp_stake(o: dict) -> float:
    """The stake of a back at the SP as listCurrentOrders holds it: what was matched; while it waits, its bspLiability or
    its size (us/bettor.py order_size); one that lapsed closes nothing. Its status does not say that it waits: Betfair
    marks an order at the SP EXECUTION_COMPLETE from the moment it is placed (no part of it is on offer): all 82 of the
    live trader's waiting lays on 15 Dec 2026 (horse-hedge-check.yml 49509910465), and the first two backs of the lay
    book on 27 Dec, which were read here as closing nothing."""
    if sp_gone(o):
        return 0.0
    out = 0.0
    for v in (o.get("bspLiability"), (o.get("priceSize") or {}).get("size"), o.get("sizeMatched")):
        try:
            out = max(out, float(v or 0.0))
        except (TypeError, ValueError):
            pass
    return out


def listed(client) -> list[dict]:
    """The account's current orders as Betfair lists them (listCurrentOrders), with a client alone: nothing here can send one."""
    out: list[dict] = []
    while True:
        reply = client._api_call("listCurrentOrders", {"orderProjection": "ALL", "fromRecord": len(out), "recordCount": 1000}) or {}
        got = reply.get("currentOrders") or []
        out += got
        if not reply.get("moreAvailable") or not got:
            return out


class LiveLays(LiveExchange):
    """Real orders on the owner's account: laybook/live.py makes one only with LAY_BOOK_LIVE=yes, --live and the live key."""

    def _order(self, fill: Fill, kind: dict, ref: str) -> tuple[dict, str]:
        """One instruction sent: Betfair's report, and "ok", "refused", "lost" (no reply) or "unclear"."""
        reply = self._place(fill.market_id, {"selectionId": fill.selection_id, "handicap": 0, "side": fill.side,
                                             "orderType": fill.order_type, "customerOrderRef": ref[:32], **kind}, ref)
        if reply is None:
            return {}, "lost"
        rep, ok = self._report(reply)
        # _answered reads EXPIRED with nothing matched as a clean answer for a "BACK": this lay is fill-or-kill too
        if self._answered(reply, rep, "BACK" if fill.order_type == "LIMIT" else "") == "LOST":
            log.error("placeOrders %s %s: reply %s / %s; asking Betfair what was placed", fill.market_id, ref,
                      reply.get("status"), rep.get("status"))
            return rep, "unclear"
        fill.bet_id = str(rep.get("betId") or "")
        if fill.bet_id:
            self._known().add(fill.bet_id)
        if ok:
            return rep, "ok"
        fill.status, fill.error = "FAILURE", self._reason(reply, rep, str(rep.get("orderStatus") or "FAILURE"))
        return rep, "refused"

    def lay(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0) -> Fill:
        size = _floor2(size)
        fill = Fill(market_id=market_id, selection_id=int(selection_id), side="LAY", order_type="LIMIT",
                    price=float(price), size=size)
        rep, said = self._order(fill, {"limitOrder": {"size": size, "price": float(price), "persistenceType": "LAPSE",
                                                      "timeInForce": "FILL_OR_KILL",
                                                      "minFillSize": _floor2(min(min_fill, size))}}, ref)
        if said in ("lost", "unclear"):
            return self._confirm(fill, ref, said)
        matched = _floor2(rep.get("sizeMatched") or 0.0)
        if said == "ok" and matched > 0:
            fill.matched, fill.avg_price, fill.status = matched, float(rep.get("averagePriceMatched") or price), "SUCCESS"
        elif said == "ok":
            fill.status, fill.error = "FAILURE", str(rep.get("orderStatus") or "NOT_MATCHED")
        return fill

    def back_at_bsp(self, market_id, selection_id, stake, ref) -> Fill:
        stake = _floor2(stake)
        fill = Fill(market_id=market_id, selection_id=int(selection_id), side="BACK", order_type="MARKET_ON_CLOSE",
                    price=0.0, size=stake)
        _, said = self._order(fill, {"marketOnCloseOrder": {"liability": stake}}, ref)   # a back's liability: its stake
        if said in ("lost", "unclear"):
            return self._confirm(fill, ref, said)
        if said == "ok":
            fill.status = "PENDING"                        # matched at the off, at the Betfair SP
        return fill

    def _confirm(self, fill: Fill, ref: str, said: str) -> Fill:
        """An order whose reply was lost or unclear, from Betfair's record under its reference. The horse's earlier
        orders share the reference, so only one not seen before can be this one. Nothing found in 15 s: a lay with no
        reply at all was not placed (LiveExchange's reading; the record is read again before the next lay and takes it
        up if it shows after all), an unclear one is UNKNOWN; a back at the SP is UNKNOWN either way, since waiting
        costs it nothing and a second would stand alone."""
        limit, waits = fill.order_type == "LIMIT", list(self._reread())
        while True:
            try:
                got = [o for o in self.orders([fill.market_id], [ref[:32]])
                       if o.get("side") == fill.side and int(o.get("selectionId", 0)) == fill.selection_id]
            except Exception as exc:
                if not waits:
                    fill.status, fill.error = "UNKNOWN", f"reply {said}, and the orders could not be read: {exc}"[:200]
                    return fill
                got = []                                   # the same break that lost the reply: read again
            new = [o for o in got if str(o.get("betId") or "") not in self._known()
                   and (not limit or float(o.get("sizeMatched") or 0) > 0)]
            if new or not waits:
                break
            time.sleep(waits.pop(0))
        if len(new) == 1 and (limit or abs(sp_stake(new[0]) - fill.size) < 0.02):
            o = new[0]
            fill.bet_id, fill.status = str(o.get("betId") or ""), "SUCCESS" if limit else "PENDING"
            if limit:
                fill.matched, fill.avg_price = _floor2(o["sizeMatched"]), float(o.get("averagePriceMatched") or fill.price)
            fill.error = f"reply {said}; confirmed from Betfair's orders"
            if fill.bet_id:
                self._known().add(fill.bet_id)
        elif not new and limit and said == "lost":
            fill.status, fill.error = "FAILURE", "reply lost; no new matched order found under the reference"
        else:
            fill.status = "UNKNOWN"
            fill.error = f"reply {said}; {len(new)} orders under the reference that this session did not place"
        return fill


class PaperLays(PaperExchange):
    """Orders filled against the real book last read; none is sent. An offer taken stays taken: what this session laid
    is out of the book until that money has left its price (the replay's rule, ledger lays-attack-1225)."""

    mode = "paper"

    def __init__(self, data: BetfairData | None):
        super().__init__(data)
        self.taken: dict = {}                              # (market, selection) -> {price: GBP taken}

    def funds(self) -> dict | None:
        """The real account's (read-only): what it could have carried, for the record. Paper is never held back by it."""
        return self.data.funds()

    def books(self, market_ids, with_sp: bool = False) -> dict:
        got = self.data.books(market_ids, with_sp)
        for (mid, sid), took in self.taken.items():
            q = got[mid].runners.get(sid) if mid in got else None
            if q is None:
                continue
            shown = dict(q.lay)
            deepest = q.lay[-1][0] if len(q.lay) >= 3 else float("inf")      # past the third level we do not see
            for p in list(took):
                if p in shown or p < deepest:
                    took[p] = min(took[p], shown.get(p, 0.0))
            q.lay = [(p, round(s - took.get(p, 0.0), 2)) for p, s in q.lay if s - took.get(p, 0.0) > 0.01]
        self._books.update(got)
        return got

    def lay(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0) -> Fill:
        self._n += 1
        fill = Fill(market_id=market_id, selection_id=int(selection_id), side="LAY", order_type="LIMIT",
                    price=float(price), size=_floor2(size), bet_id=f"paper-{self._n}")
        book = self._books.get(market_id)
        q = book.runners.get(int(selection_id)) if book else None
        if not book or book.status != "OPEN" or book.inplay or q is None or q.status != "ACTIVE":
            fill.status, fill.error = "FAILURE", "MARKET_NOT_OPEN_FOR_BETTING"
            return fill
        left, takes = fill.size, []
        for p, s in q.lay:                                 # best (shortest) first
            if p > price + 1e-9 or left <= 0:
                break
            takes.append((p, min(s, left)))
            left -= takes[-1][1]
        got = sum(s for _, s in takes)
        if got + 1e-9 < min(min_fill, fill.size):
            fill.status, fill.error = "FAILURE", "NOT_MATCHED"
            return fill
        took = self.taken.setdefault((market_id, int(selection_id)), {})
        for p, s in takes:
            took[p] = took.get(p, 0.0) + s
        fill.matched, fill.avg_price = round(got, 2), round(sum(p * s for p, s in takes) / got, 4)
        fill.status = "SUCCESS"
        return fill

    def back_at_bsp(self, market_id, selection_id, stake, ref) -> Fill:
        self._n += 1
        return Fill(market_id=market_id, selection_id=int(selection_id), side="BACK", order_type="MARKET_ON_CLOSE",
                    price=0.0, size=_floor2(stake), bet_id=f"paper-{self._n}", status="PENDING")
