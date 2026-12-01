"""The conservative queue-aware fill of a resting BACK on Betfair (read-only research; the owner, 30 Nov 2026).

A back at price P that the book does not match at once (no money offered to back at P or more: P above the best back)
rests among the offers to layers (Betfair's "available to lay", the stream's ``atl``) at P. Layers take the cheapest
of those offers first, so it is matched only by money laid at P after the queue ahead of it, or by money traded at a
price beyond it (above P: every offer at P, ours too, was taken first).

The rules, each the conservative reading:

1. **Taken at once**: what the book offers at P or more (``atb`` prices >= P), dearest first, each at its own price
   (none in the arms tested here: every resting price is above the best back).
2. **Queue ahead at placement**: the money shown to lay at P (``atl[P]``) when the order goes in, plus our own earlier
   orders still resting at P on the runner, times ``1 + queue_haircut``. Zero when P improves on the best lay (a new
   best price: first in the queue). Cancellations ahead are never assumed: the queue is never shortened except by
   money traded at P (``mode="strict"``, the default). ``mode="shown"`` (the greyhound calibration's setting,
   ledger greyhound-queue-calibration-1120) also caps the queue at the money still shown at P.
3. **Money traded at P after placement**: the rise in the cumulative traded volume at P (``trd[P]``) after the order
   went in, times ``vol_factor`` (0.5: Betfair's printed volume read as counting both sides, the calibrated greyhound
   setting), first clears the queue ahead, then fills the order, partly where it falls short (partial fills).
4. **Money traded beyond P** (at prices above P) after placement fills the order only up to that money times
   ``vol_factor`` (capped trade-through), never in full on a token trade.
5. **No fill before placement**: the traded volume is based at the moment the order goes in; a change stamped at or
   before the placement time is never credited.
6. **Cancelled at the stop**: nothing fills at or after ``stop`` (the off less 15 minutes, the live trader's last
   new bet) nor once the market is in play or no longer OPEN; what is unmatched then lapses.

Caveat: the stream is conflated at 500 ms and stamped with Betfair's publish time; the live trader decides on REST
books it polled itself, so the book the replay places against can be a second or two away from the one the trader
saw. Our own resting offer is not in the recorded book: the market's reaction to a better lay price on show (other
backers joining behind it, layers taking it sooner) is not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

EPS = 1e-9


def _at(d: dict, price: float) -> float:
    for p, v in d.items():
        if abs(p - price) < EPS:
            return float(v)
    return 0.0


def _beyond(trd: dict, price: float) -> float:
    """Money traded at prices above ``price`` (beyond a resting back)."""
    return float(sum(v for p, v in trd.items() if p > price + EPS))


@dataclass
class RestingBack:
    """One resting back of ``size`` at ``price``, placed at ``t``, cancelled at ``stop``."""
    price: float
    size: float
    t: datetime
    stop: datetime
    key: str = ""
    vol_factor: float = 0.5
    queue_haircut: float = 0.10
    mode: str = "strict"               # "strict": queue shortened by trades only; "shown": also capped at money shown
    queue_ahead: float = 0.0
    queue_at_place: float = 0.0
    matched: float = 0.0
    value: float = 0.0                 # sum of stake x price matched
    taken: float = 0.0
    placed: bool = False
    done: bool = False
    first_fill: datetime | None = None
    last_fill: datetime | None = None
    via_through: float = 0.0           # stake filled by money traded beyond the price
    fills: list = field(default_factory=list)       # (time, stake, price)
    _base_at: float = 0.0
    _base_beyond: float = 0.0

    @property
    def remaining(self) -> float:
        return max(self.size - self.matched, 0.0)

    @property
    def avg(self) -> float | None:
        return self.value / self.matched if self.matched > EPS else None

    def _fill(self, stake: float, price: float, t: datetime) -> float:
        stake = min(stake, self.remaining)
        if stake <= EPS:
            return 0.0
        self.matched += stake
        self.value += stake * price
        self.first_fill = self.first_fill or t
        self.last_fill = t
        self.fills.append((t, stake, price))
        return stake

    def place(self, atb: dict, atl: dict, trd: dict, t: datetime | None = None, own_ahead: float = 0.0) -> None:
        """Into the book as it stands when the order goes in: take what is offered at P or more, rest the remainder
        behind the money shown to lay at P (and ``own_ahead``, our own earlier orders resting at P)."""
        t = t or self.t
        self.placed = True
        if t >= self.stop:                                   # placed at or after the stop: lapses at once
            self.done = True
        for p in sorted((x for x in atb if x >= self.price - EPS), reverse=True):
            if self.remaining <= EPS:
                break
            self._fill(float(atb[p]), p, t)
        self.taken = self.matched
        best_lay = min(atl) if atl else None
        shown = 0.0 if best_lay is None or self.price < best_lay - EPS else _at(atl, self.price)
        self.queue_at_place = shown + max(own_ahead, 0.0)
        self.queue_ahead = self.queue_at_place * (1.0 + self.queue_haircut)
        self._base_at = _at(trd, self.price)
        self._base_beyond = _beyond(trd, self.price)

    def rebase(self, trd: dict) -> None:
        """A change stamped at or before the placement: the traded volume it carries is never credited."""
        self._base_at = _at(trd, self.price)
        self._base_beyond = _beyond(trd, self.price)

    def update(self, atl: dict, trd: dict, t: datetime, open_: bool = True) -> None:
        """One later change of the runner: trades at P clear the queue, then fill; trades beyond P fill up to their
        money; nothing at or after the stop, before placement, or once the market is not open."""
        if self.done or not self.placed:
            return
        if t >= self.stop or not open_:
            self.done = True
            return
        if t <= self.t:
            self.rebase(trd)
            return
        now_at, now_beyond = _at(trd, self.price), _beyond(trd, self.price)
        d = max(now_at - self._base_at, 0.0) * self.vol_factor
        self._base_at = max(now_at, self._base_at)
        if d > EPS and self.remaining > EPS:
            clear = min(self.queue_ahead, d)
            self.queue_ahead -= clear
            self._fill(d - clear, self.price, t)
        crossed = max(now_beyond - self._base_beyond, 0.0) * self.vol_factor
        self._base_beyond = max(now_beyond, self._base_beyond)
        if crossed > EPS and self.remaining > EPS:
            self.via_through += self._fill(crossed, self.price, t)
        if self.mode == "shown":
            self.queue_ahead = min(self.queue_ahead, _at(atl, self.price))
        if self.remaining <= EPS:
            self.done = True
