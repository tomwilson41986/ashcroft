"""lays_small_1226 (ledger lays-small-1226; read-only): what the lay book makes at the size one bank leaves it, on the price SERVED those mornings and the live key's own ladder.

lays_attack_1225 read the caps of GBP1,000 to 3,000 a day on the retrained price alone, and the served price at GBP4,000 alone. The owner, 26 Dec 2026: "Just work with the money we have": the lays get what
the backs leave, GBP300 to 1,000 a day. Arms, 39 stream days as there: the served price with GBP300, 500, 750 and 1,000 of liability a day, GBP400 a horse, and GBP1,000 with GBP200 a horse.
Everything (the ladder, 5 seconds, the fills, the close at the SP after cuts, 2%) is lays_attack_1225's own code; its liveserved3 is run beside and has to repeat itself. Prints sums over the days."""
# needs: books
# parts: a b c d
from __future__ import annotations

import os
import sys
import time
import traceback
from datetime import timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

from research.lab import core
from research.lab.done import lays_attack_1225 as la

PARTS = "abcd"
ARMS = {"s300": dict(day_liability=300.0), "s500": dict(day_liability=500.0), "s750": dict(day_liability=750.0), "s1000": dict(day_liability=1000.0),
        "s1000h200": dict(day_liability=1000.0, liability=200.0), "liveserved3": {}}


def one(day) -> list:
    D, rem, written = la.mas.load(day)
    if D is None:
        return []
    D.clean, served = set(), D.preds.drop_duplicates(["market_id", "selection_id"])               # clean: a cut not read here
    t0 = max(la.ac.session_start(D, "win"), pd.Timestamp(written).to_pydatetime())
    t_end = (la.data_b.uk_time(day, la.data_b.RULE["trade_until"]).to_pydatetime() + timedelta(minutes=3)).astimezone(timezone.utc)
    first = la.data_b.uk_time(day, "05:14").to_pydatetime()
    minutes = [t for n in range(int((t_end - t0) / la.WAIT) + 2) if (t := t0 + n * la.WAIT) >= first]
    polls, _, _ = la.live_ladders(day, {m.market_id for m in D.markets}, sorted({*minutes, *(t + la.LAG for t in minutes)}), [])
    X = SimpleNamespace(**vars(D))
    X.polls = {m: [*polls.get(m, []), *(p for p in D.polls.get(m, []) if p[1].status == "CLOSED")] for m in D.starts}
    X.poll_times = {m: [t for t, _ in v] for m, v in X.polls.items()}
    reg, memo, out = {s.id: s for s in la.registry.load()[0]}[la.pr.LAYS].params, {}, []
    for arm, kw in ARMS.items():
        try:
            o, _ = la.session(X, served, la.Lay(**{**reg, **kw}), t0, t_end, memo, data=la.LiveData, exchange=la.Five)
            out.append({"day": day, "arm": arm, **la.money(la.bets(o, D, rem, True), day)})
        except Exception:  # noqa: BLE001
            print(f"!! {day} {arm}\n{traceback.format_exc(limit=5)}", flush=True)
    return out


def main():
    tic, k = time.time(), os.environ["LAB_FOLD"]
    p = la.pr.held_files("51866079856", "lab-lays_attack_1225", "lays_attack_daily", la.PARTS)
    was = p[p["arm"].eq("liveserved3") & p["covered"].ge(.9) & p["error"].isna()].set_index("day")["pnl"]
    days = sorted(was.index)
    core.say(f"{len(days)} stream days, {days[0]} to {days[-1]}; this part {len(days[PARTS.index(k)::len(PARTS)])}")
    rows = []
    for day in days[PARTS.index(k)::len(PARTS)]:
        try:
            got = one(day)
        except Exception:  # noqa: BLE001
            print(f"!! {day}\n{traceback.format_exc(limit=6)}", flush=True)
            continue
        rows += got
        mine = next((r["pnl"] for r in got if r["arm"] == "liveserved3"), np.nan)
        core.say(f"   {day}: {len(got)} arms, liveserved3 off its earlier self by GBP{abs(mine - was[day]):.2f} [{(time.time() - tic) / 60:.0f} min]")
        pd.DataFrame(rows).round(4).to_csv(core.out_dir() / f"lays_small_daily_{k}.csv", index=False)


if __name__ == "__main__" and len(sys.argv) == 1:
    main()
