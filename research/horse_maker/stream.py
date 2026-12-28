"""The horse WIN markets' Exchange Stream record, read (read-only research).

The recorder (research/horse_stream_record.py, through greyhound/stream_record.py ``Writer``) writes each line Betfair
sends as ``{"rt": "<received, UTC>", "m": "<the raw stream message as a JSON string>"}`` into gzipped parts at
``betfair_stream/horse/<day>/part-NNN.jsonl.gz``. The subscription's fields are EX_ALL_OFFERS (``atb``/``atl``: the
whole ladder as [price, size], size 0 removes the price), EX_TRADED (``trd``: [price, cumulative money traded there]),
EX_TRADED_VOL (``tv``), EX_LTP (``ltp``), EX_MARKET_DEF (``marketDefinition``: status, inPlay, marketTime, runners with
status, adjustmentFactor, removalDate and, once settled, bsp), SP_TRADED and SP_PROJECTED.

Read defensively, since no part can be opened where this was written: ``m`` may be a JSON string or an object; a
line may be a bare stream message; lines that are not JSON, messages that are not market changes (``op`` other than
``mcm``: connection, status, heartbeats) and changes with no market id are skipped and counted. Time is Betfair's
publish time ``pt`` (ms) where present, else the recorder's ``rt``. A change with ``img`` true replaces the market's
runners (a full image after a reconnect). The book itself is ``research/greyhound/stream_replay.py``'s ``apply`` (the
greyhound replay's, tested there), wrapped so one bad runner change cannot stop a day.
"""

from __future__ import annotations

import gzip
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from research.greyhound import stream_replay as sr

log = logging.getLogger(__name__)

PREFIX = "betfair_stream/horse"
DEPTH = 3


@dataclass
class ParseStats:
    lines: int = 0
    not_json: int = 0
    not_mcm: int = 0
    changes: int = 0
    bad_changes: int = 0
    first_keys: list = field(default_factory=list)      # the first line's keys, and its message's (format check)


def _time(msg: dict, row: dict | None) -> datetime | None:
    pt = msg.get("pt")
    if pt is not None:
        try:
            return datetime.fromtimestamp(float(pt) / 1000.0, tz=timezone.utc)
        except (TypeError, ValueError, OverflowError):
            pass
    rt = (row or {}).get("rt")
    if rt:
        try:
            t = datetime.fromisoformat(str(rt).replace("Z", "+00:00"))
            return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def events(lines, stats: ParseStats | None = None):
    """(time, market change) for every market change in the recorded lines, in file order."""
    st = stats if stats is not None else ParseStats()
    for ln in lines:
        st.lines += 1
        try:
            row = json.loads(ln) if isinstance(ln, (str, bytes)) else ln
            if not isinstance(row, dict):
                raise ValueError("not an object")
            if "m" in row:
                msg = row["m"]
                msg = json.loads(msg) if isinstance(msg, (str, bytes)) else msg
            else:
                msg, row = row, None                          # a bare stream message
            if not isinstance(msg, dict):
                raise ValueError("message not an object")
        except (ValueError, TypeError):
            st.not_json += 1
            continue
        if not st.first_keys:
            st.first_keys = [sorted((row or {}).keys()), sorted(msg.keys())]
        if msg.get("op") != "mcm" or not msg.get("mc"):
            st.not_mcm += 1
            continue
        t = _time(msg, row)
        if t is None:
            st.not_mcm += 1
            continue
        for mc in msg["mc"] or []:
            if isinstance(mc, dict) and mc.get("id") is not None:
                st.changes += 1
                yield t, mc
            else:
                st.bad_changes += 1


def apply(markets: dict, mc: dict, stats: ParseStats | None = None) -> tuple[str | None, set]:
    """One market change into the book (``stream_replay.apply``); a malformed change is skipped and counted."""
    try:
        return sr.apply(markets, mc)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        if stats is not None:
            stats.bad_changes += 1
        log.debug("change skipped (%s)", exc)
        return None, set()


def part_lines(raw: bytes) -> list[str]:
    """A part's lines (gzip, or plain text if it is not gzipped)."""
    try:
        data = gzip.decompress(raw)
    except OSError:
        data = raw
    return data.decode("utf-8", "replace").splitlines()


def ladder(r: sr.Runner, depth: int = DEPTH) -> dict:
    """The best ``depth`` backs (dearest first) and lays (cheapest first) with their sizes."""
    out = {}
    backs = sorted(r.atb.items(), key=lambda x: -x[0])[:depth]
    lays = sorted(r.atl.items(), key=lambda x: x[0])[:depth]
    for i in range(depth):
        out[f"back{i + 1}"], out[f"back{i + 1}_size"] = backs[i] if i < len(backs) else (None, None)
        out[f"lay{i + 1}"], out[f"lay{i + 1}_size"] = lays[i] if i < len(lays) else (None, None)
    return out


def runner_series(lines, markets_wanted=None, min_gap_s: float = 0.0, stats: ParseStats | None = None) -> pd.DataFrame:
    """Per-runner time series of the ladder: one row each time a runner changes (at most one every ``min_gap_s``),
    with the best three backs and lays and their sizes, the last traded price, the runner's total traded and its
    traded ladder (``trd``: {price: cumulative money traded there}) as it stood."""
    markets: dict = {}
    last: dict = {}
    rows = []
    want = {str(x) for x in markets_wanted} if markets_wanted is not None else None
    for t, mc in events(lines, stats):
        if want is not None and str(mc.get("id")) not in want:
            continue
        mid, changed = apply(markets, mc, stats)
        if mid is None:
            continue
        m = markets[mid]
        for sid in sorted(changed):
            k = (mid, sid)
            if min_gap_s and k in last and (t - last[k]).total_seconds() < min_gap_s:
                continue
            last[k] = t
            r = m.runners[sid]
            rows.append({"t": t, "market_id": mid, "selection_id": sid, "in_play": m.inplay,
                         "status": m.defn.get("status"), **ladder(r), "ltp": r.ltp,
                         "traded": round(sum(r.trd.values()), 2), "trd": dict(r.trd)})
    return pd.DataFrame(rows)


def removals(defn: dict) -> pd.DataFrame:
    """The runners a market definition lists as removed, with Betfair's reduction factor (%) and the removal time."""
    rows = []
    for r in (defn or {}).get("runners", []) or []:
        if str(r.get("status")) != "REMOVED":
            continue
        try:
            sid = int(r.get("id"))
        except (TypeError, ValueError):
            continue
        af = pd.to_numeric(r.get("adjustmentFactor"), errors="coerce")
        rt = pd.to_datetime(r.get("removalDate"), utc=True, errors="coerce")
        rows.append({"selection_id": sid, "af": float(af) if pd.notna(af) else 0.0, "removed_at": rt})
    return pd.DataFrame(rows, columns=["selection_id", "af", "removed_at"])


def is_open(m: sr.Market) -> bool:
    return not m.inplay and str(m.defn.get("status", "OPEN")) == "OPEN"
