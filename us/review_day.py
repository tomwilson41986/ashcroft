"""A US racing day read back from the Exchange Stream: when our bets went on, how the prices moved to the off, and
what a back-to-lay would have done (the owner, 4 Dec 2026: "did we place bets at the correct time? How did prices
evolve? Any back to lay strategy?").

Read-only: S3 in (the stream parts and catalogue of s3://$CAPTURE_BUCKET/betfair_stream/us/<day>/, recorded by
us/stream_record.py), a runner table and a JSON report out (sources/us/review/<day>_runners.parquet and .json). No
Betfair login, no order.

Each WIN market's book is rebuilt message by message (research/greyhound/stream_replay.apply, unchanged). For every
runner:
  - the best back, best lay and last traded price at 60, 30, 15, 10, 5 and 2 minutes before the scheduled off, and
    at the turn in play (the book just before the market went in play: US races often go late);
  - the BSP and the result from the settled market definition;
  - in running: the lowest and highest price traded (a price whose traded volume rose after the turn).

Our bets (a CSV: time_utc, track, race, program, horse, price) are joined to their runner on the venue, race number
and cloth number. Back-to-lay, per GBP1 backed: back at P (the best back 30 minutes out, or the BSP), a lay resting in
running at L = 1 + (P - 1) f for f in 0.3, 0.5, 0.7, matched if the runner traded at L or lower in running; matched, the
lay is sized to green up (P / L - 1 either way); unmatched, the back runs to the result. "Matched" assumes our lay
was first in the queue at L: an upper bound. Commission on net winnings, 2% (as us/backtest_picks.py) and 5%.

    python -m us.review_day --date 2026-12-03 --bets us/review/bets_2026-12-03.csv
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import re
import sys
import zlib
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PREFIX = "betfair_stream/us"
OUT_PREFIX = "us/review"
CHECKPOINTS = (60, 30, 15, 10, 5, 2)          # minutes before the scheduled off
FRACTIONS = (0.3, 0.5, 0.7)
COMMISSIONS = (0.02, 0.05)
MAX_PRICE = 31.0                              # the bettor's ceiling (us/bettor.py MAX_EARLY_PRICE)


def salvage(raw: bytes) -> list[str]:
    """What a damaged gzip part holds up to the damage: its complete lines only."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = b""
    for i in range(0, len(raw), 65536):
        try:
            out += d.decompress(raw[i:i + 65536])
        except zlib.error:
            break
    return out.decode("utf-8", "replace").splitlines()[:-1]


def scan(lines_by_part, win_ids: set | None = None) -> pd.DataFrame:
    """Every WIN market's runners: prices at the checkpoints and the turn, BSP, result, in-running low and high."""
    from research.greyhound.stream_replay import apply, events
    markets: dict = {}
    st: dict = {}                                     # market id -> state

    def snap(m, label):
        s = st[m.id]["snaps"].setdefault(label, {})
        mkt = round(sum(sum(r.trd.values()) for r in m.runners.values()), 2)
        for sid, r in m.runners.items():
            (bb, bbs), (bl, bls) = r.best_back(), r.best_lay()
            b3 = round(sum(v for _, v in sorted(r.atb.items(), reverse=True)[:3]), 2)
            l3 = round(sum(v for _, v in sorted(r.atl.items())[:3]), 2)
            s[sid] = (bb, bl, r.ltp, bbs, b3, l3, round(sum(r.trd.values()), 2), mkt)

    for lines in lines_by_part:
        for t, mc in events(lines):
            mid = str(mc["id"])
            m = markets.get(mid)
            d = mc.get("marketDefinition") or {}
            if m is not None and mid in st:
                s = st[mid]
                off = m.off
                if off is not None and s["turn"] is None:
                    for k in CHECKPOINTS:
                        if f"t{k}" not in s["snaps"] and t >= off - timedelta(minutes=k):
                            snap(m, f"t{k}")
                    if d.get("inPlay") and not m.inplay:          # this change turns the market in play
                        snap(m, "turn")
                        s["turn"] = t
                        s["pre_trd"] = {sid: dict(r.trd) for sid, r in m.runners.items()}
            mid, changed = apply(markets, mc)
            m = markets[mid]
            if mid not in st:
                mt = m.defn.get("marketType")
                if (win_ids is not None and mid not in win_ids) or (win_ids is None and mt not in (None, "WIN")):
                    continue
                st[mid] = {"snaps": {}, "turn": None, "pre_trd": {}, "ip": {}}
            s = st[mid]
            if s["turn"] is not None and m.inplay:
                for sid in changed:
                    r = m.runners[sid]
                    pre = s["pre_trd"].get(sid, {})
                    for p, v in r.trd.items():
                        if v > pre.get(p, 0.0) + 1e-9:
                            lo, hi = s["ip"].get(sid, (None, None))
                            s["ip"][sid] = (p if lo is None else min(lo, p), p if hi is None else max(hi, p))
    rows = []
    for mid, s in st.items():
        m = markets[mid]
        for rd in m.defn.get("runners", []) or []:
            sid = int(rd.get("id"))
            r = m.runners.get(sid)
            row = {"market_id": mid, "selection_id": sid, "off": m.off, "turn": s["turn"],
                   "status": rd.get("status"), "bsp": m.bsp(sid), "won": m.won(sid),
                   "pre_vol": round(sum((s["pre_trd"].get(sid) or {}).values()), 2),
                   "ip_min": (s["ip"].get(sid) or (None, None))[0], "ip_max": (s["ip"].get(sid) or (None, None))[1]}
            for lab in [f"t{k}" for k in CHECKPOINTS] + ["turn"]:
                v = (s["snaps"].get(lab) or {}).get(sid, (None,) * 8)
                for i, name in enumerate(("bb", "bl", "ltp", "bbsize", "backd3", "layd3", "rmatched", "mmatched")):
                    row[f"{name}_{lab}"] = v[i]
            rows.append(row)
    return pd.DataFrame(rows)


def join_bets(bets: pd.DataFrame, cat: list[dict], runners: pd.DataFrame) -> pd.DataFrame:
    from us.bettor import RACE_RE, TRACK_WORD
    out = []
    for b in bets.itertuples(index=False):
        word = TRACK_WORD.get(str(b.track), "^$")
        mk = [m for m in cat if (m.get("type") in (None, "WIN"))
              and word in (str(m.get("venue") or "") + " " + str(m.get("event_name") or "")).lower()
              and (RACE_RE.match(str(m.get("market_name") or "")) or [None, None])[1] == str(int(b.race))]
        hit = [(m["market_id"], r["selection_id"]) for m in mk for r in m.get("runners") or []
               if str(r.get("cloth") or "").lstrip("0") == str(b.program).lstrip("0")]
        mid, sid = hit[0] if len(hit) == 1 else (None, None)
        out.append({**b._asdict(), "market_id": mid, "selection_id": sid})
    j = pd.DataFrame(out)
    return j.merge(runners, on=["market_id", "selection_id"], how="left")


def b2l(df: pd.DataFrame, price_col: str, c: float) -> dict:
    """Back GBP1 at ``price_col``, lay in running at L = 1 + (P - 1) f: per-f bets, matched share, P&L and ROI,
    beside the back alone."""
    d = df[(df[price_col] > 1) & df["won"].notna()].copy()
    if d.empty:
        return {"bets": 0}
    P, w = d[price_col], d["won"] == 1
    back = np.where(w, (P - 1) * (1 - c), -1.0)
    out = {"bets": int(len(d)), "winners": int(w.sum()), "with_inplay_trades": int(d["ip_min"].notna().sum()),
           "back_only": {"pl": round(float(back.sum()), 2), "roi": round(float(back.mean()), 4)}}
    for f in FRACTIONS:
        L = 1 + (P - 1) * f
        hit = d["ip_min"].notna() & (d["ip_min"] <= L)
        g = P / L - 1
        v = np.where(hit, g * (1 - c), back)
        out[f"b2l_{f}"] = {"matched": int(hit.sum()), "matched_share": round(float(hit.mean()), 4),
                           "pl": round(float(v.sum()), 2), "roi": round(float(v.mean()), 4),
                           "losers_saved": int((hit & ~w).sum()), "winners_capped": int((hit & w).sum())}
    return out


STAKES = (5, 20, 50, 100, 250)


def liquidity(df: pd.DataFrame) -> dict:
    """The money on the book at each checkpoint (the owner, 4 Dec 2026: "track liquidity and depth so we can make
    decisions on stake size later"): the median and quartiles of the money on the best back, on the top three back
    and lay levels and matched on the market so far, and the share of runners whose best back (or top three levels)
    would take each stake whole."""
    out = {}
    for lab in [f"t{k}" for k in CHECKPOINTS] + ["turn"]:
        x = df[df.get(f"bb_{lab}", pd.Series(dtype=float)) > 1] if f"bb_{lab}" in df else df.iloc[:0]
        if x.empty:
            continue
        q = lambda c: {k: round(float(v), 2) for k, v in x[c].quantile([.25, .5, .75]).rename({.25: "p25", .5: "median", .75: "p75"}).items()}
        out[lab] = {"n": int(len(x)), "best_back_size": q(f"bbsize_{lab}"), "back_depth3": q(f"backd3_{lab}"),
                    "lay_depth3": q(f"layd3_{lab}"), "market_matched": q(f"mmatched_{lab}"),
                    "takes_whole_at_best_back": {str(k): round(float((x[f"bbsize_{lab}"] >= k).mean()), 3) for k in STAKES},
                    "takes_whole_in_top3": {str(k): round(float((x[f"backd3_{lab}"] >= k).mean()), 3) for k in STAKES}}
    return out


def drift(df: pd.DataFrame) -> dict:
    """How the price moved to the off: the median of each checkpoint's best back over the BSP, the share shorter at
    the BSP than at 30 minutes, and the chance-weighted mean CLV of a back at each checkpoint."""
    d = df[(df["bsp"] > 1)]
    out = {"runners": int(len(d))}
    for lab in [f"t{k}" for k in CHECKPOINTS] + ["turn"]:
        x = d[d[f"bb_{lab}"] > 1]
        if len(x):
            ratio = x[f"bb_{lab}"] / x["bsp"]
            out[lab] = {"n": int(len(x)), "median_price_over_bsp": round(float(ratio.median()), 4),
                        "mean_clv_pct": round(100 * float((ratio - 1).mean()), 2),
                        "share_longer_than_bsp": round(float((ratio > 1).mean()), 4)}
    x = d[d["bb_t30"] > 1]
    if len(x):
        out["shortened_t30_to_bsp"] = round(float((x["bsp"] < x["bb_t30"]).mean()), 4)
    return out


def main(argv=None) -> int:
    from betfair_recorder import bucket, s3_client
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--bets", help="our bets: time_utc, track, race, program, horse, price (BSP or a price)")
    ap.add_argument("--out", help="also write the joined bets here (CSV)")
    a = ap.parse_args(argv)
    day = date.fromisoformat(a.date)
    s3, b = s3_client(), bucket()
    pre = f"{PREFIX}/{day:%Y-%m-%d}/"
    keys, tok = [], None
    while True:
        kw = {"Bucket": b, "Prefix": pre, **({"ContinuationToken": tok} if tok else {})}
        r = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in r.get("Contents", [])]
        if not r.get("IsTruncated"):
            break
        tok = r["NextContinuationToken"]
    parts = sorted(k for k in keys if k.endswith(".jsonl.gz"))
    rep: dict = {"built_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "day": str(day),
                 "stream_parts": len(parts), "part_names": [k.rsplit("/", 1)[-1] for k in parts][:400]}
    if not parts:
        rep["error"] = f"no data found under s3://{b}/{pre}"
        print(json.dumps(rep, indent=1))
        return 0
    cat = json.loads(s3.get_object(Bucket=b, Key=pre + "catalogue.json")["Body"].read()) if pre + "catalogue.json" in keys else []
    win_ids = {m["market_id"] for m in cat if m.get("type") == "WIN"} or None
    rep["catalogue_markets"] = {t: sum(1 for m in cat if m.get("type") == t) for t in {m.get("type") for m in cat}}

    bad: list = []

    def lines():
        for k in parts:
            raw = s3.get_object(Bucket=b, Key=k)["Body"].read()
            try:
                yield gzip.decompress(raw).decode("utf-8", "replace").splitlines()
            except Exception as exc:                  # a part cut short (a run stopped mid-write): its whole lines
                bad.append(f"{k.rsplit('/', 1)[-1]}: {exc}")
                yield salvage(raw)

    run = scan(lines(), win_ids)
    rep["parts_damaged"] = bad
    rep["runners"] = int(len(run))
    rep["markets"] = int(run["market_id"].nunique()) if len(run) else 0
    rep["markets_turned_in_play"] = int(run.drop_duplicates("market_id")["turn"].notna().sum()) if len(run) else 0
    rep["runners_with_bsp"] = int((run["bsp"] > 1).sum()) if len(run) else 0
    if len(run):
        late = run.drop_duplicates("market_id").dropna(subset=["turn", "off"])
        late = (pd.to_datetime(late["turn"], utc=True) - pd.to_datetime(late["off"], utc=True)).dt.total_seconds() / 60
        rep["turn_minus_scheduled_off_min"] = {"median": round(float(late.median()), 1), "p10": round(float(late.quantile(.1)), 1),
                                               "p90": round(float(late.quantile(.9)), 1)}
    act = run[run["status"].isin(["WINNER", "LOSER"])].copy()
    rep["all_runners"] = {"drift": drift(act), "liquidity": liquidity(act)}
    for c in COMMISSIONS:
        rep["all_runners"][f"b2l_t30_c{int(c * 100)}"] = b2l(act[act["bb_t30"] <= MAX_PRICE], "bb_t30", c)
        rep["all_runners"][f"b2l_bsp_c{int(c * 100)}"] = b2l(act[act["bsp"] <= MAX_PRICE], "bsp", c)
    act["band"] = pd.cut(act["bsp"], [1, 3, 6, 11, 21, 1001], labels=["<3", "3-6", "6-11", "11-21", "21+"])
    rep["all_runners"]["b2l_bsp_c2_by_band"] = {str(k): b2l(g, "bsp", 0.02) for k, g in act.groupby("band", observed=True)}
    if a.bets:
        bets = pd.read_csv(a.bets, dtype={"program": str})
        j = join_bets(bets, cat, run)
        rep["our_bets"] = {"rows": int(len(j)), "joined": int(j["market_id"].notna().sum())}
        j["price_num"] = pd.to_numeric(j["price"], errors="coerce")
        j["t"] = pd.to_datetime(j["time_utc"], utc=True)
        j["mins_before_off"] = (pd.to_datetime(j["off"], utc=True) - j["t"]).dt.total_seconds() / 60
        j["mins_before_turn"] = (pd.to_datetime(j["turn"], utc=True) - j["t"]).dt.total_seconds() / 60
        q = lambda s: {k: round(float(v), 1) for k, v in s.describe()[["count", "min", "25%", "50%", "75%", "max"]].items()}
        rep["our_bets"]["timing_by_batch"] = {("before 30 min rule" if x else "30 min rule"): {
            "mins_before_scheduled_off": q(g["mins_before_off"].dropna()), "mins_before_turn": q(g["mins_before_turn"].dropna())}
            for x, g in j.groupby(j["mins_before_off"] > 31)}
        j["clv_taken"] = j["price_num"] / j["bsp"] - 1
        k = j[(j["price_num"] > 1) & (j["bsp"] > 1)]
        rep["our_bets"]["taken_vs_bsp"] = {"n": int(len(k)), "mean_clv_pct": round(100 * float(k["clv_taken"].mean()), 2),
                                           "median_price_over_bsp": round(float((k["price_num"] / k["bsp"]).median()), 4),
                                           "share_beat_bsp": round(float((k["clv_taken"] > 0).mean()), 4)}
        rep["our_bets"]["drift"] = drift(j)
        rep["our_bets"]["liquidity"] = liquidity(j)
        j["taken"] = j["price_num"].where(j["price_num"] > 1, j["bsp"])
        for c in COMMISSIONS:
            rep["our_bets"][f"b2l_taken_c{int(c * 100)}"] = b2l(j, "taken", c)
            rep["our_bets"][f"b2l_bsp_c{int(c * 100)}"] = b2l(j, "bsp", c)
        res = j[(j["taken"] > 1) & j["won"].notna()]
        for lab in ["taken", "bsp"] + [f"bb_t{k}" for k in CHECKPOINTS] + ["bb_turn"]:
            x = res[res[lab] > 1]
            v = np.where(x["won"] == 1, 5 * (x[lab] - 1) * 0.98, -5.0)
            rep["our_bets"].setdefault("gbp5_back_at", {})[lab] = {"n": int(len(x)), "pl": round(float(v.sum()), 2)}
        if a.out:
            j.to_csv(a.out, index=False)
    store = Store()
    store.put_parquet(f"{OUT_PREFIX}/{day:%Y-%m-%d}_runners.parquet", run.astype({"off": str, "turn": str}))
    store.put(f"{OUT_PREFIX}/{day:%Y-%m-%d}.json", json.dumps(rep, indent=1, default=str).encode())
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
