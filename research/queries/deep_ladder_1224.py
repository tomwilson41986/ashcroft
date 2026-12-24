"""deep-ladder-1224 (the lead writes the ledger line BEFORE the run; read-only): the trader asks Betfair for three back
levels (trading/exchange.py, bestPricesDepth 3) and may top a horse up three times. In the early books a level holds
about GBP3 (depth-refill-1020), and most horses end the morning at the cap of fills with less than their stake
(topup-timing-1215: 1,790 of 2,692 horses at the cap). Does the same rule make more when it sees 6 or 10 levels?

Data: the horse WIN markets' Exchange Stream record (the whole ladder; s3 betfair_stream/horse/<day>/), 12 Nov - 21 Dec
2026, sampled each minute 05:13-10:03 UK, put in place of the recorded books in the trader's own Session. The rule is
research/strat100/data_b.RULE; its ladder stops itself at the first level under a 3% expected CLV or under our
price. Fills are level by level (the harness's own fill books a ladder order at its limit price only) and the real
trader's fills are netted by level. Closed at the BSP after the non-runners' cuts, 2% on each market's net.

Arms: D3 (the depth served), D6, D10. n_rules 2.
REGISTERED READING: PROMISING if D6 or D10 less D3 in GBP a day has its 90% day-bootstrap
interval (seed 7) above zero and the mean over the last 15 days has the same sign. Promising = a forward replay
registered from the next day on, never a live change. About 38 days: an effect under about GBP8 a day will not resolve.
Beside, deciding nothing: CLV by level; how often a cross-matched (virtual) back beats the best back shown. Betfair
matches those bets but listMarketBook hides them unless virtualise is asked for, which the trader does not do.
"""
from __future__ import annotations

import os
import re
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk import trials  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.horse_maker import stream as hst  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402
from trading.exchange import Book, Quote  # noqa: E402

FIRST, LAST = date(2026, 11, 12), date(2026, 12, 21)       # never later: 22 Dec on is a forward test's window
DEPTHS = (3, 6, 10)
KEEP = 25                                                  # levels kept in a snapshot, so what lies under our takes shows
BUCKET = os.environ.get("CAPTURE_BUCKET") or os.environ.get("PRED_BUCKET") or ""
OUT = "out/deep_ladder_1224"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)


class LevelExchange(ac.ReplayExchange):
    """ReplayExchange with each level of a ladder fill taken out at its own price, and kept in ``data.levels``."""

    def back(self, market_id, selection_id, price, size, ref, min_fill: float = 2.0):
        book = self._books.get(market_id)
        q = book.runners.get(int(selection_id)) if book else None
        levels = list(q.back) if q is not None else []
        key = (market_id, int(selection_id), round(float(price), 2))
        before = self.data.taken.get(key, 0.0)
        f = super().back(market_id, selection_id, price, size, ref, min_fill)
        if f.status == "SUCCESS":
            self.data.taken[key] = before
            left = f.matched
            for i, (p, s) in enumerate(levels, 1):
                if p + 1e-9 < price or left <= 1e-9:
                    break
                take = min(s, left)
                self.data.taken[(market_id, int(selection_id), round(float(p), 2))] += take
                left -= take
                LEVELS.append((market_id, int(selection_id), self.data.now, i, p, take))
        return f


class DepthData(ac.ReplayData):
    """The recorded books cut to ``DEPTH`` back levels AFTER our own takes come out, as a new read of Betfair's book
    would show them: cut before, the levels under a taken one would never come up and the served depth would lose."""

    DEPTH = 3

    def books(self, ids, with_sp=False):
        out = super().books(ids, with_sp)
        for b in out.values():
            for q in b.runners.values():
                q.back = q.back[:self.DEPTH]
        return out


LEVELS: list = []


def real_by_level(D):
    out, led = defaultdict(list), D.ledger
    if led is None or not len(led):
        return out
    r = led[(led["event"] == "back") & (pd.to_numeric(led["matched"], errors="coerce") > 0)]
    for x in r.itertuples(index=False):
        k, t, m = (str(x.market_id), int(x.selection_id)), pd.Timestamp(x.ts), float(x.matched)
        t = (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).to_pydatetime()
        lim = re.search(r"ladder to ([\d.]+)", str(getattr(x, "reason", "")))
        top = pd.to_numeric(getattr(x, "back_size", np.nan), errors="coerce")
        a = min(m, float(top)) if lim and np.isfinite(top) else m
        out[(*k, round(float(x.best_back), 2))].append((t, a))
        if m - a > 0.005:
            out[(*k, round(float(lim.group(1)), 2))].append((t, m - a))
    return out


def day_lines(day, bad):
    c, pre, tok = ac.s3(), f"{hst.PREFIX}/{day}/", None
    keys = []
    while True:
        r = c.list_objects_v2(Bucket=BUCKET, Prefix=pre, **({"ContinuationToken": tok} if tok else {}))
        keys += [o["Key"] for o in r.get("Contents", []) if o["Key"].endswith(".jsonl.gz")]
        if not r.get("IsTruncated"):
            break
        tok = r["NextContinuationToken"]
    for k in sorted(keys):
        try:
            ls = hst.part_lines(c.get_object(Bucket=BUCKET, Key=k)["Body"].read())
        except Exception as exc:  # noqa: BLE001 -- an unreadable part is skipped and counted
            bad.append(f"{k.rsplit('/', 1)[-1]}: {exc}"[:90])
            continue
        yield from ls


def snapshot(m, t):
    rs, st = {}, {int(r["id"]): str(r.get("status") or "ACTIVE") for r in m.defn.get("runners", []) or [] if r.get("id")}
    for sid, r in m.runners.items():
        rs[int(sid)] = Quote(int(sid), status=st.get(int(sid), "ACTIVE"),
                             back=sorted(((float(p), float(s)) for p, s in r.atb.items() if s > 0), reverse=True)[:KEEP],
                             lay=sorted((float(p), float(s)) for p, s in r.atl.items() if s > 0)[:3],
                             last_traded=r.ltp, traded=float(sum(r.trd.values())))
    return t, Book(m.id, str(m.defn.get("status") or "OPEN"), m.inplay, None, rs)


def minute_books(lines, wanted, t0, t1):
    """{market: [(minute, Book)]}: each wanted market as the stream left it at each whole minute from t0 to t1."""
    markets, out, nxt = {}, defaultdict(list), t0
    for t, mc in hst.events(lines):
        while nxt <= t and nxt <= t1:
            for mid, m in markets.items():
                if mid in wanted and m.defn and m.runners:
                    out[mid].append(snapshot(m, nxt))
            nxt += timedelta(minutes=1)
        if nxt > t1:
            break
        if str(mc.get("id")) in wanted:
            hst.apply(markets, mc)
    return out


def virtual_reads(books, D):
    """At five clock times: a back on A can meet the unmatched backs of every other runner. Their lays taken together
    make a price 1 / (1 - sum 1/lay) on A, for the smallest payout among them."""
    rows = []
    for mid, polls in books.items():
        for t, b in polls:
            uk = t.astimezone(ac.UK)
            if (uk.hour, uk.minute) not in ((5, 20), (6, 0), (7, 0), (8, 0), (9, 0)) or b.status != "OPEN":
                continue
            act = {s: q for s, q in b.runners.items() if q.status == "ACTIVE"}
            for s, q in act.items():
                bsp = D.settled.get((mid, s), (0,))[0]
                others = [z.lay[0] for k, z in act.items() if k != s and z.lay]
                if not q.back or bsp <= 1:
                    continue
                left = 1 - sum(1 / p for p, _ in others) if len(others) == len(act) - 1 else 1.0
                pv = 1 / left if left < 1 else np.nan
                pv = np.inf if left <= 0 else pv
                size = min((p * z for p, z in others), default=0.0) / pv if np.isfinite(pv) else 0.0
                rows.append((f"{uk:%H:%M}", q.back[0][0], q.back[0][1], pv, size, bsp))
    return pd.DataFrame(rows, columns=["uk", "back", "size", "virtual", "vsize", "bsp"])


def day_job(day: str):
    try:
        with data_b._memo_s3():
            written = data_b._modified(f"predictions/{day}.csv")
            if written is None or written > data_b.uk_time(day, data_b.PRED_LATEST_UK):
                return day, None, None, None, "no data found: a predictions file written in time"
            raw = data_b.read_raw(day)
            rem = data_b.removals_of(raw) if not raw.empty else None
            del raw
            D = data_b.load_replay_day(day)
            if D is None:
                return day, None, None, None, "no data found: the price file or the books"
        at = lambda hhmm: data_b.uk_time(day, hhmm).to_pydatetime().astimezone(timezone.utc)  # noqa: E731
        bad: list = []
        full = minute_books(day_lines(day, bad), {m.market_id for m in D.markets}, at("05:13"), at("10:03"))
        if not full:
            return day, None, None, None, "no data found: the stream's morning"
        closed = {m: [p for p in v if p[1].status == "CLOSED"] for m, v in D.polls.items()}
        real, out, lv, old = real_by_level(D), [], [], (ac.ReplayExchange, ac.ReplayData)
        try:
            ac.ReplayExchange = LevelExchange
            ac.ReplayData = DepthData
            X = SimpleNamespace(**vars(D))
            X.real_fills = real
            X.polls = {m: full.get(m, []) + closed.get(m, []) for m in D.polls}
            X.poll_times = {m: [t for t, _ in v] for m, v in X.polls.items()}
            for depth in DEPTHS:
                DepthData.DEPTH = depth
                LEVELS.clear()
                out.append(data_b.replay_day(X, {f"D{depth}": {}}, 20000, removals=rem,
                                             t_start=max(written, pd.Timestamp(at("05:13")))))
                x = pd.DataFrame(LEVELS, columns=["market_id", "selection_id", "ts", "level", "price", "gbp"])
                if len(x):
                    x["cut"] = data_b.cut_factor(rem, x["market_id"], x["selection_id"], x["ts"], data_b.min_af_for("back"))
                    x["bsp"] = [D.settled.get((m, s), (np.nan,))[0] for m, s in zip(x["market_id"], x["selection_id"])]
                    lv.append(x.assign(arm=f"D{depth}", day=day))
        finally:
            ac.ReplayExchange, ac.ReplayData = old
        note = f"markets with a stream book {len(full)} of {len(D.markets)}; unreadable parts {len(bad)}"
        print(f"-- {day}: {note}", flush=True)
        out, lv = [b for b in out if len(b)], [x for x in lv if len(x)]
        return (day, pd.concat(out, ignore_index=True) if out else None, pd.concat(lv, ignore_index=True) if lv else None,
                virtual_reads(full, D), "")
    except Exception:  # noqa: BLE001 -- said and left out, never filled in
        return day, None, None, None, traceback.format_exc(limit=5)


def boot(x):
    return tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(x, float), None, 10_000, 7, 0.90))


def main():
    tic, days = time.time(), [(FIRST + timedelta(n)).isoformat() for n in range((LAST - FIRST).days + 1)]
    lim = os.environ.get("DEEP_DAYS")
    days = [d for d in days if not lim or d in lim.split(",")]
    assert max(days) <= "2026-12-21"
    if not BUCKET:
        print("no bucket configured: no data found")
        return
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(day_job, days))
    for r in res:
        if r[4]:
            print(f"-- {r[0]}: {r[4]}")
    ok = [r[0] for r in res if not r[4]]
    if not any(r[1] is not None for r in res):
        print("no data found: nothing replayed")
        return
    bets = pd.concat([r[1] for r in res if r[1] is not None], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    bets.to_csv(f"{OUT}/bets.csv.gz", index=False)
    X, rows = {}, []
    for a, b in bets.groupby("id"):
        ds = sc.daily_series(sc.check_bets(b.drop(columns="id")), days=ok).reindex(ok, fill_value=0.0)
        X[a] = ds["pnl"]
        v = b[~b["void"].astype(bool)].sort_values("ts", kind="stable")
        gbp = v["stake"] * (np.maximum(1.01, v["entry_price"] * v["cut_factor"].fillna(1)) / v["exit_price"] - 1)
        n = v.groupby(["race_date", "race_key", "selection"])["stake"].agg(["size", "sum"])
        first = ~v.duplicated(["race_key", "selection"])
        rows.append({"arm": a, "horses": len(n), "at_the_cap": int((n["size"] >= 4).sum()), "stake_a_horse": n["sum"].mean(),
                     "stake_a_day": v["stake"].sum() / len(ok), "gbp_a_day": ds["pnl"].mean(), "sd": ds["pnl"].std(ddof=1),
                     "worst": ds["pnl"].min(), "clv": gbp.sum() / v["stake"].sum(),
                     "first_stake": v.loc[first, "stake"].sum() / len(ok), "first_clv": gbp[first].sum() / v.loc[first, "stake"].sum(),
                     "topup_clv": gbp[~first].sum() / max(v.loc[~first, "stake"].sum(), 1e-9)})
    print(f"\n{len(ok)} of {len(days)} days, {ok[0]}..{ok[-1]}\n" + pd.DataFrame(rows).round(4).to_string(index=False))
    X = pd.DataFrame(X)
    X.to_csv(f"{OUT}/daily.csv")
    lines, _ = trials.parse(trials.LEDGER.read_text())
    nt = trials.count_rules(lines, "horse_racing")
    for a in ("D6", "D10"):
        d = X[a] - X["D3"]
        print(f"{a} less D3, GBP a day {boot(d)}; last 15 days {boot(d[-15:])}; ahead {int((d > 0).sum())} of {len(d)}; "
              f"DSR {overfit.dsr_check(d, nt, None)}")
    L = pd.concat([r[2] for r in res if r[2] is not None], ignore_index=True)
    L = L[L["bsp"].gt(1)]
    L["clv"] = L["gbp"] * (np.maximum(1.01, L["price"] * L["cut"]) / L["bsp"] - 1)
    t = L.groupby(["arm", "level"])[["gbp", "clv"]].sum()
    t["per_gbp"] = t["clv"] / t["gbp"]
    print("\nby the level taken (GBP in all, CLV after the cuts)\n" + t.round(4).to_string())
    V = pd.concat([r[3] for r in res if r[3] is not None], ignore_index=True)
    if len(V):
        V["better"] = V["virtual"] > V["back"]
        g = V.groupby("uk").agg(reads=("back", "size"), virtual_better=("better", "mean"))
        z = V[V["better"] & np.isfinite(V["virtual"])]
        g["gain_median"] = (z["virtual"] / z["back"] - 1).groupby(z["uk"]).median()
        g["virtual_size_median"] = z.groupby("uk")["vsize"].median()
        print("\ncross-matched backs against the best back shown (the books, not our orders)\n" + g.round(4).to_string())
    print(f"done in {(time.time() - tic) / 60:.0f} min")


if __name__ == "__main__":
    main()
