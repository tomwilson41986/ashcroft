"""clv-forward-live read once (ledger clv-forward-live, 23 Sep 2026; reports/preregistration_clv_forward.md), overdue since 20 Nov. Read-only.

The registered rule, unchanged: back a runner at Betfair's morning volume-weighted price where ln(morning WAP / the morning file's
predicted_bfsp) >= 0.2 and at least GBP100 was matched in the morning; close at the BSP; 5% commission on a positive CLV alone. PASS when the
90% race-bootstrap interval of the mean net CLV is above zero and the mean is positive in both date halves. The join, the filters and the
bootstrap are research/queries/done/live_record_clv.py's, as registered; only the dates change. It is NOT the rule the live trader bets
(expected CLV of 3% at the best back, trading/config_live.json): the trader's own record stands beside it and decides nothing.

Where this reading differs from the registration (ledgered as an amendment before the run):
- the window opened on 25 Sep. 25-30 Sep lie in the locked holdout (race dates 28 Mar to 30 Sep 2026) and are not opened, so day 1 is 1 Oct;
- it ends, as registered, on the 28th race day or the 1,500th trade, whichever is later, counted from 1 Oct, and never after 19 Nov (8 weeks
  from 25 Sep). The end is found from counts alone, before any CLV is worked out;
- the odd day goes to the first half; the backtest's forecast for the same days (a walk-forward rebuild) is not here; no best back was kept
  at the time of the forecast, so the trader's 08:00 UK book stands in for the executable price.
The trader's ledgers are read to 21 Dec at the latest: days from 22 Dec belong to other forward tests. Totals by rule period only (no clock,
fill number or course), so the January readings are not pre-read. Sums only, no horse and no account balance: the page is public.
"""
import io
import os
import re
import sqlite3
import sys
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from betfair_prices import normalise_horse, normalise_track, race_time_to_24h  # noqa: E402
from desk import trials  # noqa: E402
from research.overfit import dsr_check  # noqa: E402

UK = ZoneInfo("Europe/London")
FIRST, CAP, TRADER_LAST = date(2026, 10, 1), date(2026, 11, 19), date(2026, 12, 21)
MIN_DAYS, MIN_TRADES, BAR, MIN_VOL, COMMISSION = 28, 1500, 0.2, 100.0, 0.05
assert FIRST > date(2026, 9, 30) and max(CAP, TRADER_LAST) < date(2026, 12, 22), "a locked day would be opened"
# the price model that made the morning file, by its first card (ledger serve-sectionals-1023, serve-market-rating-1113, serve-stack-1114, serve-stn-1121)
MODELS = [("2026-09-29", "the gated three (from 29 Sep)"), ("2026-10-24", "with sectionals (from 24 Oct)"), ("2026-11-14", "with the market rating (14 Nov)"), ("2026-11-15", "the stack (from 15 Nov)")]
# the live trader's rule, by its first whole day (TRADING.md "Live execution"; ledger owner-rule-1009b, window-0515, window-1000, changes-1121)
RULES = [("2026-10-01", "1-6 Oct: GBP250 to win, GBP4,000 a day, 08:00 UK on"), ("2026-10-07", "7-9 Oct: no day limit, the volume model"),
         ("2026-10-10", "10-18 Oct: no-volume model, GBP400 to win, GBP4,000 a day"), ("2026-10-19", "19-20 Oct: GBP15 to 200 a horse, top-ups at the price now"),
         ("2026-10-21", "21 Oct-4 Nov: the ladder, the guard, 200 at most, 5 top-ups"), ("2026-11-05", "5-21 Nov: 05:15 to 10:00 UK"),
         ("2026-11-22", "22 Nov-21 Dec: 3 top-ups, gate_stn prices")]
# days priced on a history that stopped short (ledger hrb-pause-1015, model-quality-1022, week-drop-1120): day from, day to, last result held
STALE = [("2026-10-14", "2026-10-21", "2026-10-13"), ("2026-11-17", "2026-11-19", "2026-11-16")]
bucket, DB = os.environ.get("PRED_BUCKET") or "ashcroft", "horse_racing.db"
pd.set_option("display.width", 250, "display.max_rows", 200)


def client():
    import boto3
    return boto3.client("s3", region_name=os.environ.get("PRED_REGION") or "eu-west-2")


def fetch(s3, key):
    """(the bytes, when written), or (None, None) when the object is not there. Any other failure stops the run: a missing day is never guessed."""
    try:
        o = s3.get_object(Bucket=bucket, Key=key)
        return o["Body"].read(), o["LastModified"]
    except Exception as exc:  # noqa: BLE001
        if "NoSuchKey" in repr(exc) or "404" in repr(exc):
            return None, None
        raise


def span(a, b):
    return [a + timedelta(days=i) for i in range((b - a).days + 1)]


def of(day, table):
    """The name of the period a day (YYYY-MM-DD) falls in."""
    return [name for start, name in table if start <= day][-1]


def key(day, track, off, horse):
    return day + "|" + track.map(normalise_track) + "|" + off.map(race_time_to_24h).astype(str) + "|" + horse.map(normalise_horse)


def cards(s3):
    """The morning files as registered: a day is left out only when its file is missing or was written after 09:00 UK, with the reason."""
    frames, written, left = [], {}, {}
    for d in span(FIRST, CAP):
        raw, at = fetch(s3, f"predictions/{d}.csv")
        if raw is None:
            left[str(d)] = "no morning file"
            continue
        if at.astimezone(UK) > datetime.combine(d, time(9), UK):
            left[str(d)] = f"file written {at.astimezone(UK):%d %b %H:%M} UK, after 09:00"
            continue
        x = pd.read_csv(io.BytesIO(raw), dtype=str)
        for a, b in (("track", "venue"), ("horse_name", "runner_name")):
            if a not in x and b in x:
                x[a] = x[b]
        if x.empty or not {"track", "race_time", "horse_name", "predicted_bfsp"} <= set(x):
            left[str(d)] = "the file holds no priced runner"
            continue
        written[str(d)] = at
        # only the forecast is carried on: the files hold their own bsp and price columns, which would meet Betfair's in the join
        frames.append(pd.DataFrame({"_k": key(str(d), x["track"], x["race_time"], x["horse_name"]), "predicted_bfsp": pd.to_numeric(x["predicted_bfsp"], errors="coerce"), "day": str(d)}))
    pred = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["_k", "predicted_bfsp", "day"])
    return pred, written, left


def prices(conn):
    b = pd.read_sql_query("""SELECT r.id AS rid, r.race_date, r.track, r.race_time, r.horse_name, b.morningwap, b.morning_vol, b.bsp
                             FROM betfair_prices b JOIN race_results r ON r.id = b.race_results_id
                             WHERE LOWER(b.market_type) = 'win' AND r.race_date >= ? AND r.race_date < ?""", conn, params=(str(FIRST), str(CAP + timedelta(days=1))))
    for c in ("morningwap", "morning_vol", "bsp"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b["race_date"] = b["race_date"].astype(str).str.slice(0, 10)
    b["_k"] = key(b["race_date"], b["track"], b["race_time"], b["horse_name"])
    return b


def join(pred, b):
    d = pred.drop_duplicates("_k", keep="last")[["_k", "predicted_bfsp"]].merge(b.drop_duplicates("_k"), on="_k")
    d = d[(d.morningwap > 1) & (d.bsp > 1) & (d.predicted_bfsp > 1)].copy()
    d["day"], d["race"] = d["race_date"], d["_k"].str.rsplit("|", n=1).str[0]
    d["pred_move"], d["net"] = np.log(d.morningwap / d.predicted_bfsp), net(d.morningwap / d.bsp - 1)
    d["t24"] = d["race"].str.rsplit("|", n=1).str[1]
    d["order"], d["rank"] = d.groupby("day")["t24"].rank(method="dense"), d.groupby("race")["predicted_bfsp"].rank(method="first")
    book = d.groupby("race")["morningwap"].agg(lambda v: (1 / v).sum())
    d["short"] = d["race"].map((1 - book / book.median()).clip(lower=0)) > 0.025          # scripts/clv_diagnostics.py's sign of a late non-runner
    return d.reset_index(drop=True)


def net(clv):
    return np.where(clv > 0, clv * (1 - COMMISSION), clv)


def window_end(trades):
    """The last day of the test from the trades of each race day (a Series by day, in order, counts alone): the 28th race day or the 1,500th
    trade, whichever is later. Neither reached: every day to the cap."""
    done = (np.arange(1, len(trades) + 1) >= MIN_DAYS) & (trades.cumsum().to_numpy() >= MIN_TRADES)
    return trades.index[int(np.argmax(done))] if done.any() else None


def boot(x, by, col="net", n=2000, seed=0):
    """The mean a bet with its 90% interval, whole races (the registered criterion: 2,000 draws, seed 0) or whole days resampled."""
    g = x.groupby(by)[col].agg(["sum", "size"])
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    v = g["sum"].to_numpy()[i].sum(1) / g["size"].to_numpy()[i].sum(1)
    return x[col].mean(), np.percentile(v, 5), np.percentile(v, 95)


def say(x, by="race", col="net"):
    if len(x) < 20 or x[by].nunique() < 2:
        return f"n={len(x)} (too few)"
    m, lo, hi = boot(x, by, col, *((2000, 0) if by == "race" else (10000, 7)))
    return f"{100 * m:+6.2f}% ({100 * lo:+.2f} to {100 * hi:+.2f}), {len(x):,} bets, {x['day'].nunique()} days"


def money(v, w=None):
    """A daily series: its mean with a 90% day interval, or with weights the ratio of the sums."""
    v, w = np.asarray(v, float), np.ones(len(v)) if w is None else np.asarray(w, float)
    if len(v) < 5 or w.sum() <= 0:
        return (v.sum() / w.sum() if w.sum() > 0 else np.nan), np.nan, np.nan
    i = np.random.default_rng(7).integers(0, len(v), (10000, len(v)))
    r = v[i].sum(1) / np.maximum(w[i].sum(1), 1e-9)
    return v.sum() / w.sum(), np.percentile(r, 5), np.percentile(r, 95)


def trader(s3, last):
    """The live trader's days from its own ledgers: Betfair's settled money after commission, and the CLV at the SP at the price settled (after the
    non-runners' cuts). Returns the days, the days with no ledger, the horses it backed (the join's keys)."""
    rows, none, backed = [], [], set()
    for d in span(FIRST, last):
        raw, _ = fetch(s3, f"trading/live/{d}/ledger.csv")
        if raw is None:
            none.append(str(d))
            continue
        x = pd.read_csv(io.BytesIO(raw), low_memory=False, dtype={"market_id": str})
        x = x.reindex(columns=list(dict.fromkeys([*x.columns, "mode", "event", "market_id", "selection_id", "matched", "clv", "pnl", "result", "venue", "off", "runner"])))
        x = x[x["mode"].isna() | x["mode"].eq("live")].copy()
        for c in ("selection_id", "matched", "clv", "pnl"):
            x[c] = pd.to_numeric(x[c], errors="coerce")
        b = x[x["event"].eq("back") & (x["matched"] > 0)]
        backed |= set(key(str(d), b["venue"], b["off"], b["runner"])) if len(b) else set()
        s = x[x["event"].eq("settle")].drop_duplicates(["market_id", "selection_id"], keep="last")
        ok = s[s["result"].isin(["WINNER", "LOSER"]) & np.isfinite(s["clv"]) & (s["matched"] > 0)]
        cost = x[x["event"].eq("commission")].drop_duplicates("market_id", keep="last")["pnl"].sum()
        rows.append({"day": str(d), "bets": len(b), "horses": len(ok), "staked": ok["matched"].sum(), "locked": (ok["matched"] * ok["clv"]).sum(), "settled": s["pnl"].sum() + cost,
                     "open": len(set(zip(b["market_id"], b["selection_id"])) - set(zip(s["market_id"], s["selection_id"])))})
    return pd.DataFrame(rows, columns=["day", "bets", "horses", "staked", "locked", "settled", "open"]), none, backed


def card_changes(s3, conn, written):
    """What changed between the morning's card and the result, a race: the going, a rider, a runner lost."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(race_results)")}
    jockey = next((c for c in ("jockey_name", "jockey") if c in have), None)
    r = pd.read_sql_query(f"SELECT race_date, track, race_time, horse_name, {jockey or 'NULL'} AS jockey_name, {'going_description' if 'going_description' in have else 'NULL'} AS going_description "
                          "FROM race_results WHERE race_date >= ? AND race_date < ?", conn, params=(str(FIRST), str(CAP + timedelta(days=1))))
    frames = []
    for d, at in written.items():
        objs = [o for o in s3.list_objects_v2(Bucket=bucket, Prefix=f"racecards/{d}_").get("Contents", []) if o["Key"].endswith(".csv") and o["LastModified"] <= at]
        if objs:                                                                           # the card the file was priced on: the last fetched before it was written
            c = pd.read_csv(io.BytesIO(fetch(s3, max(objs, key=lambda o: o["LastModified"])["Key"])[0]), dtype=str)
            frames.append(c.reindex(columns=["track", "race_time", "horse_name", "jockey_name", "going_description"]).assign(race_date=d))
    if not frames:
        return pd.DataFrame(), 0
    c = pd.concat(frames, ignore_index=True)
    plain = lambda v: re.sub(r"[^a-z ]", "", re.sub(r"\(.*?\)", "", str(v or "").lower())).strip() if pd.notna(v) else ""  # noqa: E731
    for x in (c, r):
        x["_k"] = key(x["race_date"].astype(str).str.slice(0, 10), x["track"], x["race_time"], x["horse_name"])
        x["race"], x["rider"], x["going"] = x["_k"].str.rsplit("|", n=1).str[0], x["jockey_name"].map(plain).map(lambda v: v.split()[-1] if v else ""), x["going_description"].map(plain)
    c = c[c["rider"].ne("") & c["rider"].ne("reserve") & c["race"].isin(set(r["race"]))].drop_duplicates("_k")
    m = c.merge(r.drop_duplicates("_k")[["_k", "rider", "going"]], on="_k", how="left", suffixes=("", "_ran"))
    m["lost"], m["swap"] = m["rider_ran"].isna(), m["rider_ran"].fillna("").ne("") & m["rider"].ne(m["rider_ran"])
    m["turned"] = m["going_ran"].fillna("").ne("") & m["going"].ne("") & m["going"].ne(m["going_ran"])
    return m.groupby("race")[["turned", "swap", "lost"]].any(), m.loc[~m["lost"], "swap"].mean()


def part(title, fn):
    """A part beside the reading: one that cannot be read says so and stops nothing."""
    print(f"\n{title}", flush=True)
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        print(f"  not read ({type(exc).__name__}: {str(exc)[:160]})")


def main(s3=None, db=DB):
    s3 = s3 or client()
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    pred, written, left = cards(s3)
    b = prices(conn)
    d = join(pred, b)
    print(f"clv-forward-live: race days {FIRST} to {CAP} at the latest; {len(written)} morning files in time, {len(left)} days left out: " + ("; ".join(f"{k} {v}" for k, v in left.items()) or "none"))
    unpriced = sorted(set(written) - set(d["day"]))
    print(f"files with no Betfair price or result joined, no data found: {', '.join(unpriced) or 'none'}")
    base = d[d["morning_vol"] >= MIN_VOL]
    trades = base[base["pred_move"] >= BAR].groupby("day").size().reindex(sorted(set(d["day"])), fill_value=0)
    if trades.empty or not trades.sum():
        print("no data found: the rule has no trade to read")
        return
    end = window_end(trades)
    last = end or trades.index[-1]
    print(f"the window: {trades.index[0]} to {last}, " + (f"the later of the {MIN_DAYS}th race day and the {MIN_TRADES:,}th trade" if end else f"to the 8-week cap; {MIN_DAYS} race days and {MIN_TRADES:,} trades not both reached"))
    share = pred[pred["day"].le(last)].drop_duplicates("_k")
    print(f"rows: {len(share):,} runners priced in the morning, {share['_k'].isin(set(b['_k'])).mean():.1%} joined to a Betfair price; {len(b.drop_duplicates('_k')):,} price rows from {len(b):,}; "
          f"{int(b['bsp'].isna().sum())} with no BSP and {int(b['morningwap'].isna().sum())} with no morning price in the table")
    d, base = d[d["day"] <= last], base[base["day"] <= last]
    rule = base[base["pred_move"] >= BAR]
    days = sorted(set(d["day"]))
    first = set(days[:(len(days) + 1) // 2])
    halves = [rule[rule["day"].isin(first)], rule[~rule["day"].isin(first)]]
    m, lo, hi = boot(rule, "race")
    means = [h["net"].mean() if len(h) else np.nan for h in halves]
    ok = bool(lo > 0 and all(x > 0 for x in means))

    print("\n1. THE READING, once: net CLV a unit staked, the morning price closed at the BSP")
    print(f"  the rule, 90% by race (the criterion)  {100 * m:+.2f}% ({100 * lo:+.2f} to {100 * hi:+.2f}); {len(rule):,} bets in {rule['race'].nunique():,} races on {rule['day'].nunique()} of {len(days)} race days")
    print(f"  the two halves by date                 {100 * means[0]:+.2f}% on {len(halves[0]):,} to {max(first)}; {100 * means[1]:+.2f}% on {len(halves[1]):,} after")
    print(f"  VERDICT: {'PASS' if ok else 'FAIL'} (the interval {'is' if lo > 0 else 'is not'} above zero; both halves {'positive' if all(x > 0 for x in means) else 'not both positive'}), on {len(days)} race days with 25-30 Sep not opened")
    if len(rule) < MIN_TRADES:
        print(f"  under {MIN_TRADES:,} bets: the registration says an edge of half +3.5% would probably be missed")

    print("\n2. BESIDE IT, deciding nothing. 90% intervals by race day (seed 7) unless marked")
    print(f"  the rule, by day                       {say(rule, 'day')}")
    unit = rule.groupby("day")["net"].sum().reindex(days, fill_value=0.0)
    lines, _ = trials.parse(trials.LEDGER.read_text())
    n = trials.count_rules(lines, "horse_racing")
    chk = dsr_check(unit.to_numpy(), n)
    print(f"  units a day at one unit a bet          {unit.mean():+.2f}, up on {int((unit > 0).sum())} of {len(unit)} days; deflated Sharpe {chk['dsr']} with {n:,} rules counted ({chk['reason'] or 'passes 0.95'}); not in the registration")
    print(f"  every runner with GBP100 matched       {say(base, 'day')}")
    print(f"  22% LONGER than the morning price      {say(base[base['pred_move'] <= -BAR], 'day')}")
    top = base[base["rank"].eq(1)]
    print(f"  the secondary, rank 1 where it fires   {say(top[top['pred_move'] >= BAR])} (by race, as registered); every rank 1 {say(top)}")
    print(f"  races with no sign of a late non-runner {say(rule[~rule['short']], 'day')}; short books {say(rule[rule['short']], 'day')}")

    def table(x, name):
        for k, g in x.groupby(name, sort=False):
            print(f"  {str(k):62s} {say(g, 'day')}")

    part("by the price model that made the file", lambda: table(rule.sort_values("day", kind="stable").assign(k=lambda x: x["day"].map(lambda v: of(v, MODELS))), "k"))
    part("the registered rule over the live trader's rule periods (the registered rule itself never changed)", lambda: table(rule.sort_values("day", kind="stable").assign(k=lambda x: x["day"].map(lambda v: of(v, RULES))), "k"))
    part("by the hour of the off (UK)", lambda: table(rule.assign(k=rule["t24"].str.slice(0, 2) + ":00").sort_values("k", kind="stable"), "k"))
    part("by the race's order in the day", lambda: table(rule.assign(k=np.select([rule["order"] <= 3, rule["order"] >= 10], ["the first three", "the tenth on"], "the fourth to the ninth")).sort_values("order", kind="stable"), "k"))

    def stale():
        held = {}
        for a, z, h in STALE:
            r = pd.read_sql_query("SELECT horse_name, race_date FROM race_results WHERE race_date > ? AND race_date <= ?", conn, params=(h + "~", z))
            held[a, z] = r.assign(h=r["horse_name"].map(normalise_horse), at=r["race_date"].astype(str).str.slice(0, 10)).groupby("h")["at"].min()
        horse = rule["_k"].str.rsplit("|", n=1).str[1]
        miss = np.zeros(len(rule), bool)
        for (a, z), seen in held.items():                                                  # a run since the last result held and before the day
            miss |= (rule["day"].between(a, z) & (horse.map(seen).fillna("9999") < rule["day"])).to_numpy()
        print(f"  without the bets whose last run was missing from the history: {say(rule[~miss], 'day')}; {int(miss.sum())} such bets")
        print("  covers 14-21 Oct and 17-19 Nov; no data found for the day the first pause's results came back, so the first days of October are not split")
    part("days priced on a history that stopped short", stale)

    def changed():
        ch, swaps = card_changes(s3, conn, written)
        if ch.empty:
            print("  no data found: no card kept")
            return
        x = rule.join(ch, on="race")
        known = x[x["turned"].notna()].copy()
        known[["turned", "swap", "lost"]] = known[["turned", "swap", "lost"]].astype(bool)
        got = ch[ch.index.isin(set(d["race"]))]
        print(f"  races read {len(got):,}: the going changed in {got['turned'].mean():.1%}, a rider in {got['swap'].mean():.1%} ({swaps:.1%} of riders), a runner lost in {got['lost'].mean():.1%}")
        if swaps > 0.25:
            print("  over a quarter of the riders differ, more than riders change: the two files write them differently, so the rider line says nothing")
        for lab, c in (("the going changed", "turned"), ("a rider changed", "swap"), ("a runner lost", "lost")):
            print(f"  {lab:20s} {say(known[known[c]], 'day')}; not: {say(known[~known[c]], 'day')}")
        some = known[["turned", "swap", "lost"]].any(axis=1)
        print(f"  {'any of the three':20s} {say(known[some], 'day')}; none: {say(known[~some], 'day')}")
    part("what changed between the morning's card and the race", changed)

    def executable():
        k = pd.read_sql_query("""SELECT m.race_results_id AS rid, k.back1 FROM betfair_live_marks k JOIN betfair_live_markets m ON m.market_id = k.market_id AND m.selection_id = k.selection_id
                                 WHERE k.mark = 'clock_08:00' AND k.race_date >= ? AND k.race_date <= ? AND m.race_results_id IS NOT NULL AND UPPER(m.market_type) = 'WIN'""", conn, params=(str(FIRST), last))
        k["back1"] = pd.to_numeric(k["back1"], errors="coerce")
        x = rule.merge(k[k["back1"] > 1].drop_duplicates("rid"), on="rid")
        x["at8"] = net(x["back1"] / x["bsp"] - 1)
        print(f"  the rule's bets with a book then: at that best back {say(x, 'day', 'at8')}; the same bets at the morning WAP {say(x, 'day')}")
        y = x[np.log(x["back1"] / x["predicted_bfsp"]) >= BAR]
        print(f"  those whose best back then still clears the 22%: {say(y, 'day', 'at8')}")
    part("at a price on offer: the best back recorded within 5 minutes of 08:00 UK, whatever its size (a stand-in; no commission but the 5%)", executable)

    t, none, backed = trader(s3, TRADER_LAST)
    part("the rule less the horses the live trader backed (its own bets are part of the morning price)", lambda: print(f"  {say(rule[~rule['_k'].isin(backed)], 'day')}; the ones it backed {say(rule[rule['_k'].isin(backed)], 'day')}"))

    print("\n3. THE LIVE TRADER, its own rule and real money: the CLV at the Betfair SP at the price settled, and what Betfair settled after commission")
    print(f"  days with no ledger: {', '.join(none) or 'none'}; backed horses with no settled row: {int(t['open'].sum())}")
    if t.empty:
        print("  no data found")
        return

    def line(name, g):
        c, cl, ch = money(g["locked"], g["staked"])
        p, pl, ph = money(g["settled"])
        q = dsr_check(g["settled"].to_numpy(), n)
        return {"": name, "days": len(g), "bets": int(g["bets"].sum()), "horses": int(g["horses"].sum()), "staked": g["staked"].sum(), "CLV %": 100 * c, "lo": 100 * cl, "hi": 100 * ch,
                "CLV x stake": g["locked"].sum(), "settled": g["settled"].sum(), "a day": p, "lo ": pl, "hi ": ph, "up": int((g["settled"] > 0).sum()), "DSR": q["dsr"] if q["dsr"] is not None else "under 30 days"}
    t["k"] = t["day"].map(lambda v: of(v, RULES))
    out = [line(f"the test's window, to {last}", t[t["day"] <= last]), line(f"every day to {TRADER_LAST}", t)] + [line(k, g) for k, g in t.groupby("k", sort=False)]
    print(pd.DataFrame(out).round(2).to_string(index=False))
    print(f"  GBP; 90% intervals by race day; the deflated Sharpe is of the daily settled money with {n:,} rules counted. Beside the test, not part of it.")


if __name__ == "__main__":
    main()
