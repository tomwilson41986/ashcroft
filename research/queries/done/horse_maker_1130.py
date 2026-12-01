"""Offer and wait, or take? The live trader's backs replayed as resting backs on the horse Exchange Stream (the owner,
30 Nov 2026: "fix all of these"; ledger horse-maker-1130, registered before this ran). Read-only: nothing reaches
Betfair.

Why: taking the best back at 08:00 costs about 10% against the BSP on an average runner (ledger
audit-1124-model-vs-market); no resting-order test for the horses was in the ledger. The stream record
(research/horse_stream_record.py, s3 betfair_stream/horse/<day>/, from about 10 Nov 2026) keeps the whole ladder and
the money traded at each price, so a resting back can be filled with its place in the queue.

What runs (research/horse_maker/): every live back with stake matched (live_orders, mode 'live', event 'back'),
first backs and top-ups, replayed as a resting BACK of the same stake at the best back + 1, 2, 3 ticks or at the best
lay, placed 2 s before the ledger's stamp, filled by the conservative queue-aware rule (research/horse_maker/fill.py:
the queue shown at the price, plus our own earlier orders, plus 10%, shortened by trades only, half the printed volume,
trade-through capped at the money beyond), cancelled at the off less 15 minutes; then nothing (``_none``) or the rest
taken from the best three backs at the stop (``_take``). Every position closed at the BSP after the non-runners' cuts
(the stream's settled definitions: adjustmentFactor, removalDate), 2% commission on each market's net win; the real
fills scored the same way. Eight arms. The greyhound calibration's trusted fill (queue as shown) printed beside it,
descriptive only.

Reading (fixed in the ledger before the run): an arm passes only if its paired GBP-a-day difference against the real
fills has its 90% bootstrap interval (days, seed 7) above zero AND a deflated Sharpe >= 0.95 with every horse-racing
rule counted (desk.trials count_rules, this test's 8 included); research/overfit.py needs 30 days, so with fewer
days no arm can pass and the result is descriptive. A pass becomes a paper forward test, never a live change.

Environment: CAPTURE_BUCKET (else PRED_BUCKET), PRED_REGION; HM_FROM / HM_TO (UK days, default 2026-11-10 to
yesterday); horse_racing.db in the working directory.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk import trials as dt  # noqa: E402
from research import overfit  # noqa: E402
from research.horse_maker import arms as ar  # noqa: E402
from research.horse_maker import stream as hst  # noqa: E402

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)
OUT = Path("out/horse_maker_1130")
OUT.mkdir(parents=True, exist_ok=True)
TAG = "horse-maker-1130"


def say(*a):
    print(*a, flush=True)


D0 = date.fromisoformat(os.environ.get("HM_FROM") or "2026-11-10")
D1 = date.fromisoformat(os.environ.get("HM_TO") or str(datetime.now(timezone.utc).date() - timedelta(days=1)))
bucket = os.environ.get("CAPTURE_BUCKET") or os.environ.get("PRED_BUCKET") or ""
say(f"{TAG}: days {D0} to {D1}; bucket {'set' if bucket else 'NOT SET'}")
if not bucket:
    say("no bucket configured: no data found")
    raise SystemExit(0)

import boto3  # noqa: E402

s3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")


def keys(prefix):
    out, tok = [], None
    while True:
        r = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, **({"ContinuationToken": tok} if tok else {}))
        out += [(o["Key"], o["Size"]) for o in r.get("Contents", [])]
        if not r.get("IsTruncated"):
            return out
        tok = r["NextContinuationToken"]


# ---- the live trader's backs and the BSPs
con = sqlite3.connect("file:horse_racing.db?mode=ro", uri=True)
lo = pd.read_sql_query("SELECT * FROM live_orders WHERE mode = 'live' AND race_date >= ? AND race_date <= ?", con,
                       params=[str(D0), str(D1)])
say(f"live_orders rows (live, {D0} to {D1}): {len(lo):,}")
for c in ("matched", "avg_price", "bsp", "best_back", "selection_id"):
    lo[c] = pd.to_numeric(lo[c], errors="coerce")
backs = lo[(lo.event == "back") & (lo.matched > 0) & (lo.avg_price > 1)].copy()
backs["t"] = pd.to_datetime(backs.ts, utc=True, errors="coerce", format="ISO8601")
n0 = len(backs)
backs = backs.dropna(subset=["t", "selection_id"])
say(f"backs with stake matched: {n0:,}; dropped for no time or selection: {n0 - len(backs)}")
backs = backs.sort_values("t")
backs["k"] = backs.groupby(["race_date", "market_id", "selection_id"]).cumcount()
backs["key"] = backs.race_date + ":" + backs.seq.astype(str)
backs["selection_id"] = backs.selection_id.astype(int)
settle = lo[(lo.event == "settle")][["race_date", "market_id", "selection_id", "result", "bsp"]].dropna(
    subset=["selection_id"]).drop_duplicates(["race_date", "market_id", "selection_id"], keep="last")
settle["selection_id"] = settle.selection_id.astype(int)
marks = pd.read_sql_query("SELECT market_id, selection_id, runner_status, bsp AS bsp_mark FROM betfair_live_marks "
                          "WHERE mark = 'final' AND race_date >= ? AND race_date <= ?", con, params=[str(D0), str(D1)])
con.close()
marks["selection_id"] = pd.to_numeric(marks.selection_id, errors="coerce")
marks = marks.dropna(subset=["selection_id"]).astype({"selection_id": int}).drop_duplicates(["market_id", "selection_id"])
backs = backs.drop(columns=["result", "bsp"]).merge(settle.rename(columns={"bsp": "bsp_settle"}), on=["race_date", "market_id", "selection_id"],
                    how="left").merge(marks, on=["market_id", "selection_id"], how="left")
say(f"backs by day:\n{backs.groupby('race_date').agg(backs=('key', 'size'), first=('k', lambda x: int((x == 0).sum())), stake=('matched', 'sum')).to_string()}")

# ---- the stream, a day at a time
sims_all, defs_all, inv = [], {}, []
first_keys_printed = False
for day in [D0 + timedelta(days=i) for i in range((D1 - D0).days + 1)]:
    ds = f"{day:%Y-%m-%d}"
    day_backs = backs[backs.race_date == ds]
    ks = sorted((k, s) for k, s in keys(f"{hst.PREFIX}/{ds}/") if k.endswith(".jsonl.gz"))
    say(f"\n{ds}: {len(ks)} stream parts, {sum(s for _, s in ks) / 1e6:.1f} MB; live backs {len(day_backs)}")
    if not ks or day_backs.empty:
        inv.append({"day": ds, "parts": len(ks), "backs": len(day_backs), "replayed": 0, "note":
                    "no stream parts" if not ks else "no live backs"})
        continue
    bad = []

    def lines():
        for k, _ in ks:
            try:
                raw = s3.get_object(Bucket=bucket, Key=k)["Body"].read()
                ls = hst.part_lines(raw)
            except Exception as e:                       # a part that cannot be read: skipped and counted
                bad.append((k.rsplit("/", 1)[-1], str(e)[:80]))
                continue
            yield from ls

    orders = [ar.RealBack(key=r.key, day=ds, market_id=str(r.market_id), selection_id=int(r.selection_id),
                          t=r.t.to_pydatetime(), stake=float(r.matched), price=float(r.avg_price), first=r.k == 0,
                          best_back=r.best_back) for r in day_backs.itertuples(index=False)]
    stats = hst.ParseStats()
    sims, defs = ar.replay(lines(), orders, stats=stats)
    if not first_keys_printed and stats.first_keys:
        say(f"  first line's keys {stats.first_keys[0]}; its message's keys {stats.first_keys[1]}")
        first_keys_printed = True
    say(f"  lines {stats.lines:,}; not JSON {stats.not_json}; not market changes {stats.not_mcm:,}; changes "
        f"{stats.changes:,}; malformed changes {stats.bad_changes}; parts unreadable {len(bad)} {bad[:3]}")
    nb = sims[sims.setting == "conservative"].drop_duplicates("key")
    say(f"  markets rebuilt {len(defs)} of {day_backs.market_id.nunique()} traded; backs placed against a book "
        f"{int((~nb.no_book).sum())} of {len(nb)} (no book: {int(nb.no_book.sum())})")
    inv.append({"day": ds, "parts": len(ks), "backs": len(day_backs), "replayed": int((~nb.no_book).sum()),
                "markets": len(defs), "unreadable_parts": len(bad), "lines": stats.lines})
    sims_all.append(sims)
    defs_all.update(defs)

inv = pd.DataFrame(inv)
inv.to_csv(OUT / "inventory.csv", index=False)
say(f"\n=== inventory\n{inv.to_string(index=False)}")
if not sims_all:
    say("no stream data found for any day with live backs")
    raise SystemExit(0)
sims = pd.concat(sims_all, ignore_index=True)

# ---- the BSP and the reductions
stream_bsp, removed = {}, {}
for mid, d in defs_all.items():
    removed[mid] = hst.removals(d)
    for r in (d or {}).get("runners", []) or []:
        v = pd.to_numeric(r.get("bsp"), errors="coerce")
        if pd.notna(v) and v > 1:
            stream_bsp[(mid, int(r["id"]))] = float(v)
backs["bsp_stream"] = [stream_bsp.get((str(m), int(s))) for m, s in zip(backs.market_id, backs.selection_id)]
backs["bsp_use"] = backs.bsp_settle.where(backs.bsp_settle > 1, pd.to_numeric(backs.bsp_mark, errors="coerce"))
backs["bsp_use"] = backs.bsp_use.where(backs.bsp_use > 1, backs.bsp_stream)
removed_horse = backs.result.astype(str).eq("REMOVED") | backs.runner_status.astype(str).eq("REMOVED")
replayed = set(sims.loc[~sims.no_book, "key"])
keep = backs[backs.key.isin(replayed) & ~removed_horse & (backs.bsp_use > 1)]
say(f"\nbacks: {len(backs):,}; replayed against a book {len(replayed):,}; the horse removed (void) "
    f"{int((removed_horse & backs.key.isin(replayed)).sum())}; no BSP {int((backs.key.isin(replayed) & ~removed_horse & ~(backs.bsp_use > 1)).sum())}; "
    f"scored {len(keep):,} (BSP from the settle row {int((keep.bsp_settle > 1).sum())}, the marks or stream otherwise)")
if keep.empty:
    say("no back could be scored")
    raise SystemExit(0)
real = pd.DataFrame({"key": keep.key, "day": keep.race_date, "market_id": keep.market_id.astype(str),
                     "selection_id": keep.selection_id, "t": keep.t, "stake": keep.matched, "price": keep.avg_price})
bsp = keep.set_index("key").bsp_use
first = keep.set_index("key").k.eq(0)
sims = sims[sims.key.isin(keep.key)].copy()
for c in ("stop", "first_fill"):
    sims[c] = pd.to_datetime(sims[c], utc=True, errors="coerce")
sims["fills"] = [[(pd.Timestamp(t), s, p) for t, s, p in f] for f in sims.fills]

# ---- the ledger's count for the deflated Sharpe
lines_, _ = dt.parse(dt.LEDGER.read_text())
n_trials = dt.count_rules(lines_, "horse_racing")
registered = any(d.get("tag") == TAG for d in lines_)
say(f"deflated Sharpe count: {n_trials} horse-racing rules (desk.trials count_rules; {TAG} registered: {registered})")

results = {}
for setting in ar.SETTINGS:
    pos = ar.positions(real, sims, removed, setting)
    closed = ar.close_at_bsp(pos, bsp)
    daily = ar.daily_net(closed)
    days = sorted(real.day.unique())
    piv = daily.pivot(index="day", columns="arm", values="net").reindex(days).fillna(0.0)
    stk = daily.pivot(index="day", columns="arm", values="staked").reindex(days).fillna(0.0)
    s = sims[sims.setting == setting]
    rows = []
    diffs = {a: (piv.get(a, pd.Series(0.0, index=days)) - piv["real"]).to_numpy() for a in ar.ARMS}
    sharpes = [float(np.mean(v) / np.std(v, ddof=1)) if len(v) > 1 and np.std(v, ddof=1) > 0 else np.nan
               for v in diffs.values()]
    for arm in ar.ARMS:
        rule = arm.rsplit("_", 1)[0]
        g = s[s.rule == rule]
        placed = g[g.placed]
        c = closed[closed.arm == arm]
        rest = c[c.kind == "rest"]
        merged = rest.merge(real[["key", "price"]].rename(columns={"price": "real_price"}), on="key")
        impr = float((merged.stake * (merged.price / merged.real_price - 1)).sum() / merged.stake.sum()) \
            if len(merged) else np.nan
        d = diffs[arm]
        lo_, hi_ = ar.boot_ci(d)
        chk = overfit.dsr_check(d, n_trials, trial_sharpes=sharpes)
        gf, gt = placed[placed.key.map(first).fillna(False)], placed[~placed.key.map(first).fillna(False)]
        rows.append({
            "arm": arm, "orders": len(g), "placed": len(placed),
            "fill_rate": round(float(placed.matched.sum() / placed.stake.sum()), 4) if len(placed) else None,
            "fill_rate_first": round(float(gf.matched.sum() / gf.stake.sum()), 4) if len(gf) else None,
            "fill_rate_topup": round(float(gt.matched.sum() / gt.stake.sum()), 4) if len(gt) else None,
            "any_fill": round(float((placed.matched > 0).mean()), 4) if len(placed) else None,
            "through_share": round(float(placed.via_through.sum() / max(placed.matched.sum(), 1e-9)), 4),
            "price_impr": round(impr, 4) if np.isfinite(impr) else None,
            "staked": round(float(c.stake.sum()), 2), "taken_at_stop": round(float(c[c.kind == "take"].stake.sum()), 2),
            "net": round(float(piv[arm].sum()) if arm in piv else 0.0, 2),
            "ret_per_gbp": round(float(piv[arm].sum() / stk[arm].sum()), 4) if arm in stk and stk[arm].sum() > 0 else None,
            "real_net": round(float(piv["real"].sum()), 2),
            "real_ret_per_gbp": round(float(piv["real"].sum() / stk["real"].sum()), 4) if stk["real"].sum() > 0 else None,
            "diff_day": round(float(np.mean(d)), 2), "diff_lo90": round(lo_, 2), "diff_hi90": round(hi_, 2),
            "days": len(d), "dsr": chk.get("dsr"), "dsr_reason": chk.get("reason"),
            "pass": bool(setting == "conservative" and lo_ > 0 and chk.get("passed"))})
    tab = pd.DataFrame(rows)
    adv = ar.adverse(sims, bsp, setting)
    say(f"\n=== {setting} fill{' (the registered reading)' if setting == 'conservative' else ' (descriptive only)'}: "
        f"{len(real):,} backs, {real.day.nunique()} days, real staked GBP{real.stake.sum():,.2f}")
    say(tab.to_string(index=False))
    say(f"\nadverse selection (CLV at the best back at t, stake-weighted, filled at all vs never filled):\n"
        f"{adv.to_string(index=False)}")
    say(f"\npaired GBP a day, arm less real:\n{pd.DataFrame(diffs, index=days).round(2).to_string()}")
    tab.to_csv(OUT / f"arms_{setting}.csv", index=False)
    adv.to_csv(OUT / f"adverse_{setting}.csv", index=False)
    closed.to_csv(OUT / f"positions_{setting}.csv", index=False)
    results[setting] = {"arms": rows, "adverse": adv.to_dict("records")}

passed = [r["arm"] for r in results["conservative"]["arms"] if r["pass"]]
say(f"\nREADING: {'PASS: ' + ', '.join(passed) + ' (a paper forward test, not a live change)' if passed else 'no arm passes'}")
(OUT / "summary.json").write_text(json.dumps({"tag": TAG, "n_trials": n_trials, "days": [str(D0), str(D1)],
                                              "results": results, "passed": passed}, default=str, indent=1))
