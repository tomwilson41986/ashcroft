"""The top-up and staking fixes of 30 Nov 2026, replayed through the trader's own code on the live record (read-only;
registered before the run: ledger `topup-fix-1130`).

The owner, 30 Nov 2026 ("fix all of these"). Evidence: top-ups were 68% of the stake 24-29 Nov at about +1.6% CLV
against +7.3% on first backs (ledger live-day-1124 .. live-day-1129); the audit's MC-1 / EL-04 / DP4
(reports/model_audit_1124.md): a top-up reads our own take from the best back as the market shortening; strat100-1124
(outputs/audit_20261124/strat100_summary.md): S015 (top-up bar 7% on real fills), S013 (no top-ups), S019 (target by
hours). Three flags in trading/session.py, each OFF in trading/config_live.json:
  A  topup_pretake    a top-up judged on the closing model's read of the book before our own latest fill, until the
                      book has moved by more than our take (lay moved, a better back, or more matched than our fills)
  B  topup_clv_bar    a separate expected-CLV bar for a top-up and its ladder levels (0.05, 0.07)
  C  target_by_hours  to win GBP800 at 6 h or more to the off, GBP400 at 3 h or more, else GBP200 (floor GBP15, cap
                      GBP200 a horse, GBP4,000 a day as ever)

Arms: base (the live rule pinned in research/strat100/data_b.RULE: GBP400 to win, bar 3%, ladder, 3 top-ups), A,
B05, B07, AB05, C, AC, AB05C. Each is replayed a minute at a time from 05:00 UTC (or the predictions file's write
time) to 10:03 UK through trading.session.Session (research/arms ArmSession via strat100 replay_day), fills against
the recorded books (our takes stay taken), closed at the BSP, every price cut by the reduction factors of the runners
removed after it (K6), 2% on each market's net (research/strat100/core.daily_series). Days: 1 Oct to yesterday, each
day whose price file, raw books and predictions file (written by 10:00 UK) are in S3.

The reading (written in the ledger line before the run): an arm is adopted only if its paired difference against
base in GBP a day has its 90% day-bootstrap interval (seed 7, 10,000 draws) above zero on the whole window, the same
sign over the last 30 replayed days, and a deflated Sharpe of the daily difference of at least 0.95 with every
horse-racing rule in the ledger counted (desk/trials.py count_rules; research/overfit.py dsr_check). Not blind: the
days to 23 Nov were read by strat100-1124 (S013, S015, S019). The recorder's books are on Betfair's DELAYED key: a
price 'taken' here is not a fill. Nothing here reaches Betfair or changes the live trader.

    python research/queries/topup_fix_1130.py          # TOPUP_DAYS=a..b, TOPUP_JOBS, TOPUP_DRAWS, TOPUP_MAX_MINUTES
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from desk import trials  # noqa: E402
from research import overfit  # noqa: E402
from research.strat100 import core as sc  # noqa: E402
from research.strat100 import data_b  # noqa: E402

TAG = "topup-fix-1130"
UK = ZoneInfo("Europe/London")
FIRST = date(2026, 10, 1)
LAST = datetime.now(timezone.utc).date() - timedelta(days=1)
BY_HOURS = [[6.0, 800.0], [3.0, 400.0], [0.0, 200.0]]
ARMS = {
    "base": {},
    "A": {"over": {"topup_pretake": True}},
    "B05": {"over": {"topup_clv_bar": 0.05}},
    "B07": {"over": {"topup_clv_bar": 0.07}},
    "AB05": {"over": {"topup_pretake": True, "topup_clv_bar": 0.05}},
    "C": {"over": {"target_by_hours": BY_HOURS}},
    "AC": {"over": {"topup_pretake": True, "target_by_hours": BY_HOURS}},
    "AB05C": {"over": {"topup_pretake": True, "topup_clv_bar": 0.05, "target_by_hours": BY_HOURS}},
}
N_RULES = len(ARMS) - 1
LAST_N = 30
DRAWS_BOOT, SEED, LEVEL = 10_000, 7, 0.90
OUT = Path(os.environ.get("TOPUP_OUT") or "out/topup_fix_1130")
logging.getLogger("trading.session").setLevel(logging.WARNING)   # one line a market a session: noise here
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def days_asked() -> list[str]:
    spec = os.environ.get("TOPUP_DAYS") or f"{FIRST}..{LAST}"
    if ".." in spec:
        a, b = (date.fromisoformat(x.strip()) for x in spec.split(".."))
        return [(a + timedelta(n)).isoformat() for n in range((b - a).days + 1)]
    return sorted({date.fromisoformat(x.strip()).isoformat() for x in spec.split(",") if x.strip()})


def real_orders(days: list[str]) -> pd.DataFrame | None:
    """The live trader's matched backs (horse_racing.db live_orders, read-only), or None when the table is not here."""
    p = Path(os.environ.get("STRAT100_DB") or "horse_racing.db")
    if not p.exists() or p.stat().st_size == 0:
        print(f"no data found: the database {p} (the real fills are then read from each day's S3 ledger)")
        return None
    conn = sqlite3.connect(f"file:{p.resolve()}?mode=ro", uri=True)
    try:
        o = pd.read_sql_query("SELECT race_date, ts, event, market_id, selection_id, matched, avg_price, edge, "
                              "minutes_to_off FROM live_orders WHERE event = 'back' AND race_date >= ? "
                              "AND race_date <= ?", conn, params=(days[0], days[-1]))
    except Exception as exc:  # noqa: BLE001 -- said, and the S3 ledger read instead
        print(f"no data found: live_orders not read ({type(exc).__name__}: {exc})")
        return None
    finally:
        conn.close()
    o["matched"] = pd.to_numeric(o["matched"], errors="coerce")
    o = o[o["matched"] > 0]
    print(f"live_orders: {len(o):,} matched backs on {o['race_date'].nunique()} days")
    return o


def day_job(day: str, draws: int, real: pd.DataFrame | None) -> dict:
    """One day: the predictions file's write time, the raw books' removals, the replay of every arm, the real fills
    scored the same way. Every miss is said ('no data found') and the day is left out, never filled in."""
    t0 = time.time()
    res = {"day": day, "bets": None, "real": None, "note": "", "rows": {}}
    try:
        with data_b._memo_s3():
            written = data_b._modified(f"predictions/{day}.csv")
            latest = data_b.uk_time(day, data_b.PRED_LATEST_UK)
            if written is None:
                res["note"] = "no data found: predictions file or its write time"
                return res
            if written > latest:
                res["note"] = f"predictions file rewritten after {data_b.PRED_LATEST_UK} UK ({written}): not read"
                return res
            raw = data_b.read_raw(day)
            res["rows"]["raw_book_rows"] = int(len(raw))
            if raw.empty:
                res["note"] = "no data found: S3 betfair_live/<day>/ raw books"
                return res
            rem = data_b.removals_of(raw)
            res["rows"]["removed_runners"] = int(len(rem))
            del raw
            D = data_b.load_replay_day(day)
            if D is None:
                res["note"] = "no data found: Betfair's price file or the day's books (load_day)"
                return res
            res["rows"].update({"markets": len(D.markets), "priced_runners": int(len(D.preds)),
                                "settled_runners": len(D.settled)})
            bets = data_b.replay_day(D, ARMS, draws, removals=rem, t_start=written)
            res["bets"] = bets
            if real is not None:
                r = real[real["race_date"].astype(str).eq(day)]
                src = "live_orders"
            else:
                led = D.ledger if D.ledger is not None else pd.DataFrame()
                r = led[(led.get("event") == "back") & (pd.to_numeric(led.get("matched"), errors="coerce") > 0)] \
                    if len(led) else led
                src = "S3 trading/live/<day>/ledger.csv"
            res["real"] = data_b._orders_to_bets(r, D, "back", rem).assign(id="REAL") if len(r) else None
            res["rows"]["real_fills"] = int(len(r))
            res["rows"]["real_source"] = src
            for a in ARMS:
                b = bets[bets["id"].eq(a)] if len(bets) else bets
                res["rows"][f"bets_{a}"] = int(len(b))
                res["rows"][f"void_{a}"] = int(b["void"].sum()) if len(b) else 0
    except Exception as exc:  # noqa: BLE001 -- a day that fails is said and left out
        res["note"] = f"error: {type(exc).__name__}: {exc} | {traceback.format_exc(limit=4)}"
    finally:
        res["seconds"] = round(time.time() - t0, 1)
    return res


def run_days(days: list[str], draws: int, jobs: int, max_minutes: float, real: pd.DataFrame | None) -> list[dict]:
    """Every day, cached a day a file under OUT (a rerun reads the days done), at most ``max_minutes``."""
    OUT.mkdir(parents=True, exist_ok=True)
    t0, done, todo = time.time(), {}, []
    for d in days:
        f = OUT / f"day_{d}_d{draws}.pkl"
        if f.exists():
            try:
                done[d] = pd.read_pickle(f)
                continue
            except Exception:  # noqa: BLE001 -- a broken cache file is made again
                pass
        todo.append(d)
    print(f"{len(done)} days from the cache, {len(todo)} to replay ({jobs} at a time, {draws} draws a race)")

    def keep(r: dict) -> None:
        done[r["day"]] = r
        rows = r.get("rows") or {}
        print(f"-- {r['day']}: {r['seconds']} s; rows in: raw book rows {rows.get('raw_book_rows', 0):,}, markets "
              f"{rows.get('markets', 0)}, priced runners {rows.get('priced_runners', 0)}, settled runners "
              f"{rows.get('settled_runners', 0)}, removed {rows.get('removed_runners', 0)}, real fills "
              f"{rows.get('real_fills', 0)}; rows out (bets/void): "
              + ", ".join(f"{a} {rows.get(f'bets_{a}', 0)}/{rows.get(f'void_{a}', 0)}" for a in ARMS)
              + (f"; NOTE {r['note'].split(' | ')[0]}" if r.get("note") else ""), flush=True)
        if r.get("bets") is not None and not r.get("note"):
            try:
                pd.to_pickle(r, OUT / f"day_{r['day']}_d{draws}.pkl")
            except Exception as exc:  # noqa: BLE001 -- the cache is a convenience
                print(f"   cache not written ({type(exc).__name__})")

    def left() -> float:
        return max_minutes * 60 - (time.time() - t0)

    if jobs <= 1:
        for d in todo:
            if left() <= 0:
                break
            keep(day_job(d, draws, real))
    else:
        pool = ProcessPoolExecutor(max_workers=jobs)
        try:
            futs = {pool.submit(day_job, d, draws, real): d for d in todo}
            pending = set(futs)
            while pending and left() > 0:
                got, pending = wait(pending, timeout=min(60.0, max(1.0, left())), return_when=FIRST_COMPLETED)
                for f in got:
                    try:
                        keep(f.result())
                    except Exception as exc:  # noqa: BLE001
                        keep({"day": futs[f], "bets": None, "real": None, "rows": {}, "seconds": 0,
                              "note": f"error: the process died ({type(exc).__name__}: {exc})"})
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    missing = [d for d in days if d not in done]
    if missing:
        print(f"!! THE TIME BUDGET RAN OUT: {len(missing)} days not replayed (left out, not filled in): {missing}")
    return [done[d] for d in sorted(done)]


def clv(b: pd.DataFrame) -> float:
    """Stake-weighted CLV at the cut price against the BSP (the bets not void)."""
    x = b[~b["void"].astype(bool)]
    s = x["stake"].sum()
    if not s > 0:
        return float("nan")
    p = np.maximum(1.01, x["entry_price"] * x["cut_factor"].fillna(1.0))
    return float((x["stake"] * (p / x["exit_price"] - 1.0)).sum() / s)


def summarise(bets: pd.DataFrame, days: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row an arm, the daily net a day an arm): the daily series after the cuts and 2% on each market's net."""
    rows, daily = [], {}
    for a in [*ARMS, "REAL"]:
        b = bets[bets["id"].eq(a)].drop(columns=["id"]) if len(bets) else bets
        if a == "REAL" and b.empty:
            continue
        b = sc.check_bets(b) if len(b) else sc.empty_bets()
        ds = sc.daily_series(b, days=days, commission=sc.COMMISSION) if len(b) else \
            pd.DataFrame({"pnl": 0.0, "stake": 0.0, "bets": 0, "commission": 0.0}, index=pd.Index(days))
        ds = ds.reindex(days, fill_value=0.0)
        daily[a] = ds["pnl"]
        live = b[~b["void"]] if len(b) else b
        k = (live.sort_values("ts", kind="stable").groupby(["race_key", "selection"]).cumcount().reindex(live.index)
             if len(live) else pd.Series(dtype=int))
        first, tops = (live[k == 0], live[k > 0]) if len(live) else (live, live)
        stake = float(ds["stake"].sum())
        rows.append({"arm": a, "days": len(days), "bets": int(len(live)), "horses": int(len(first)),
                     "void": int(b["void"].sum()) if len(b) else 0, "staked": round(stake, 2),
                     "net": round(float(ds["pnl"].sum()), 2),
                     "return_per_gbp": round(float(ds["pnl"].sum()) / stake, 4) if stake > 0 else None,
                     "gbp_a_day": round(float(ds["pnl"].mean()), 2),
                     "first_staked": round(float(first["stake"].sum()), 2) if len(first) else 0.0,
                     "first_clv": round(clv(first), 4) if len(first) else None,
                     "topup_staked": round(float(tops["stake"].sum()), 2) if len(tops) else 0.0,
                     "topup_clv": round(clv(tops), 4) if len(tops) else None})
    return pd.DataFrame(rows).set_index("arm"), pd.DataFrame(daily)


def n_trials() -> dict:
    lines, _ = trials.parse(trials.LEDGER.read_text())
    held = any(d.get("tag") == TAG and isinstance(d.get("n_rules"), int) for d in lines)
    ledger = trials.count_rules(lines, "horse_racing")
    return {"ledger_rules": ledger, "registration_in_ledger": held, "n_trials": ledger + (0 if held else N_RULES)}


def paired(daily: pd.DataFrame, nt: int) -> pd.DataFrame:
    days = list(daily.index)
    last = days[-LAST_N:]
    diffs = {a: (daily[a] - daily["base"]).to_numpy(float) for a in ARMS if a != "base"}
    sharpes = [sc.daily_sharpe(x) for x in diffs.values()]
    rows = []
    for a, x in diffs.items():
        est, lo, hi = sc.day_bootstrap(x, None, DRAWS_BOOT, SEED, LEVEL)
        xl = (daily.loc[last, a] - daily.loc[last, "base"]).to_numpy(float)
        el, ll, hl = sc.day_bootstrap(xl, None, DRAWS_BOOT, SEED, LEVEL)
        dsr = overfit.dsr_check(x, nt, sharpes)
        adopt = bool(np.isfinite(lo) and lo > 0 and np.isfinite(el) and el > 0 and dsr["passed"])
        rows.append({"arm": a, "days": len(x), "diff_gbp_a_day": round(est, 2), "lo90": round(lo, 2),
                     "hi90": round(hi, 2), f"last{LAST_N}_days": len(xl), f"last{LAST_N}_diff": round(el, 2),
                     f"last{LAST_N}_lo90": round(ll, 2), f"last{LAST_N}_hi90": round(hl, 2),
                     "sharpe_daily": dsr.get("sharpe"), "dsr": dsr.get("dsr"), "n_trials": dsr["n_trials"],
                     "dsr_note": dsr.get("reason", ""), "adopt": adopt})
    return pd.DataFrame(rows).set_index("arm")


def main() -> int:
    days = days_asked()
    draws = int(os.environ.get("TOPUP_DRAWS") or 20000)
    jobs = int(os.environ.get("TOPUP_JOBS") or min(4, max(1, (os.cpu_count() or 2) - 1)))
    max_minutes = float(os.environ.get("TOPUP_MAX_MINUTES") or 240)
    print(f"{TAG}: arms {list(ARMS)} on {days[0]}..{days[-1]} ({len(days)} calendar days). {data_b.DELAYED}")
    real = real_orders(days)
    res = run_days(days, draws, jobs, max_minutes, real)
    ok = [r for r in res if r.get("bets") is not None and not r.get("note")]
    print(f"\n== days: {len(days)} asked, {len(res)} run, {len(ok)} replayed; left out: "
          + "; ".join(f"{r['day']} ({r['note'].split(' | ')[0]})" for r in res if r not in ok))
    if not ok:
        print("no data found: no day replayed")
        return 0
    rdays = [r["day"] for r in ok]
    bets = pd.concat([r["bets"] for r in ok if len(r["bets"])]
                     + [r["real"] for r in ok if r.get("real") is not None and len(r["real"])], ignore_index=True)
    table, daily = summarise(bets, rdays)
    print(f"\n== per arm, {rdays[0]}..{rdays[-1]} ({len(rdays)} replayed days): closed at the BSP, after the "
          f"non-runners' cuts and 2% on each market's net (REAL: the live trader's own matched backs, the same "
          f"scoring, for the replay's scale; not an arm)")
    print(table.to_string())
    nt = n_trials()
    print(f"\n== n_trials for the deflated Sharpe: {nt}")
    pr = paired(daily, nt["n_trials"])
    print(f"\n== paired difference against base, GBP a day (90% day bootstrap, seed {SEED}); last {LAST_N}: the "
          f"last {LAST_N} replayed days ({rdays[-LAST_N:][0]}..{rdays[-1]})")
    print(pr.to_string())
    if "REAL" in daily:
        both = daily[["base", "REAL"]]
        print(f"\n== the replay's base against the real fills by day (GBP after cuts and 2%): base "
              f"{both['base'].sum():,.2f}, real {both['REAL'].sum():,.2f}; correlation by day "
              f"{both.corr().iloc[0, 1]:.3f}")
        print(both.round(2).T.to_string())
    print("\n== daily net by arm (GBP)")
    print(daily.round(2).T.to_string())
    adopted = [a for a, r in pr.iterrows() if r["adopt"]]
    print(f"\n== reading ({TAG}): adopted {adopted or 'none'}; an arm is adopted only with its 90% interval above zero "
          f"on the whole window, the same sign over the last {LAST_N} days and a deflated Sharpe >= "
          f"{overfit.DSR_THRESHOLD}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({
        "tag": TAG, "days": rdays, "arms": table.reset_index().to_dict("records"),
        "paired": pr.reset_index().to_dict("records"), "n_trials": nt, "adopted": adopted}, indent=1, default=str))
    daily.to_csv(OUT / "daily.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
