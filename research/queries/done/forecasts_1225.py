"""forecasts-1225 (read-only): straight forecasts, reverse forecasts and trifectas on UK and Irish racing. Does any kind of combination pay over its fair price?

The owner, 25 Dec 2026: "Only horse strategies here. Any ideas ... Forecasts". What the record holds: the Tote's declared dividends (tote_recorder.py, S3 tote/live/<day>/results.jsonl.gz, from
6 Oct 2026) for the exacta (the straight forecast), swinger, trifecta and, where one ran, the quinella. Before the off the Tote shows these pools' totals only, never a combination's dividend, and
after it only the winning combination's. Betfair lists no forecast market on this racing (ledger market-census-1003; part 1 looks again) and race_results holds no computer forecast or tricast.

Each race's Tote dividends are joined to race_results by the placed horses' names and to the Betfair SP (betfair_prices). A combination's fair chance is Benter's form of Harville with the
project's own exponents by field size (core.ordering_exponents, ledger place-market-vs-win), not plain Harville. Two readings of a kind of combination:
  paid / fair   the winning combination's chance x its dividend, over the races that kind won. 1 = the fair price. It is what the kind returns per GBP if the chances are right, and it carries little
                of the luck of the result, so its interval is narrow.
  return        every combination of the kind staked in proportion to its chance (a pair worth 10% takes twice the money of one worth 5%): the dividends of those that won, less the stakes. This is
                the money, and the wide one. The twelve rules differ in one thing: they stake GBP 1 a race.
A combination nobody backed has no dividend: its pool is carried forward to another race (britbet.com/pool-betting-rules, read 25 Dec 2026), and it is counted as lost here.
Horses at the same price are ranked by name, never by the table's own order, which may follow the finish.
Part 1 what data exists; part 2 the fair chances checked; part 3 the kinds; part 4 whether the shortfall is the same for every kind; part 5 twelve fixed rules, chosen on 6 Oct to 15 Nov and read on
16 Nov to 21 Dec 2026; part 6 the power.
A rule PASSES only with all of: SELECT return above zero (chosen); CONFIRM's 90% interval by race day above zero, over 200+ races; a deflated Sharpe of 0.95 on the whole record's daily result
with every horse rule in the ledger and this test's own counted; CONFIRM still above zero with every dividend 5% lower, with the horses ordered by the book three minutes before the off (the
SP's order is known only at the off, when the pool shuts), and with GBP 10 a race of ours in the pool (it is small, and our own money cuts the dividend). A pass means a second look by hand.
A kind over fair in part 3 (over 1 on SELECT, CONFIRM's 90% interval above 1, and above 1 still with GBP 2 of ours on the winner) is a lead, not a pass. No bet is placed or proposed: the Tote is not bet by a machine here (the owner's rule). Aggregates only are printed.
"""
import io
import itertools
import json
import os
import re
import sqlite3
import sys
import time
import traceback
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import betfair_prices as bp  # noqa: E402
import tote_compare as tc  # noqa: E402
from desk import trials  # noqa: E402
from model.ordering import exacta_matrix, trifecta_probability  # noqa: E402
from model.race_shape import race_code  # noqa: E402
from research import overfit  # noqa: E402
from research.strat100 import core, data_b  # noqa: E402
from research.strat100.data_a import kind_of  # noqa: E402
from tote_recorder import read_lines  # noqa: E402

TAG = "forecasts-1225"
FIRST, SPLIT, LAST = "2026-10-06", "2026-11-15", "2026-12-21"          # SELECT to SPLIT, CONFIRM after it; nothing after LAST is opened
DB = os.environ.get("DB_PATH") or "horse_racing.db"
OWN = 10.0                                                             # GBP a race of ours in the pool, for the reading with our own money in it
HAND = 2.0                                                             # GBP of ours on the one winning combination, for the kinds
DED = {**tc.DEDUCTION, "quinella": .25}                                # the quinella's from the same rules page; tote_compare holds the others
MIN_RACES, MIN_WINNERS = 200, 20                                       # a rule's CONFIRM races, a kind's CONFIRM winners
GROUPS = ["1", "2", "3", "4", "5+"]                                    # a horse's rank by SP, 1 = favourite
ORDERED = [f"{a} over {b}" for a in GROUPS for b in GROUPS if a != b or a == "5+"]
PAIRS = [f"{a} and {b}" for i, a in enumerate(GROUPS) for b in GROUPS[i:] if a != b or a == "5+"]
FIELD = ["2-7", "8-11", "12-15", "16+"]
FAIR = ["under 10", "10-30", "30-100", "100-300", "300+"]              # the combination's fair dividend
POOLSIZE = ["under 1,000", "1,000-3,000", "3,000+"]                    # GBP in the pool at the off
CUTS = {"rank": None, "field": FIELD, "handicap": ["handicap", "other"], "code": ["flat", "aw", "hurdle", "chase", "nhflat"], "country": ["GB", "IE"], "pool": POOLSIZE, "fair dividend": FAIR}
SPLITS = [c for c in CUTS if c != "rank"]
RANKS = {"exacta": ORDERED, "reverse": PAIRS, "quinella": PAIRS, "swinger": PAIRS, "trifecta": ORDERED}
WHOLE = ["exacta", "swinger", "trifecta"]                              # these pools are cut every way; the reverse is the exacta's own money, the quinella rarely runs
RULES = [("X1", "exacta", "the favourite over the 2nd favourite"), ("X2", "exacta", "the favourite over the 3rd"), ("X3", "exacta", "the favourite over the 4th"),
         ("X4", "exacta", "the 2nd favourite over the favourite"), ("X5", "exacta", "the favourite over each horse ranked 5th or longer"),
         ("X6", "exacta", "each horse ranked 5th or longer over the favourite"), ("X7", "exacta", "the first three in the betting, boxed"),
         ("S1", "swinger", "the favourite with the 2nd favourite"), ("S2", "swinger", "the favourite with each horse ranked 5th or longer"),
         ("T1", "trifecta", "the first three in the betting, boxed"), ("M1", "exacta", "the exacta our own price makes likeliest"),
         ("M2", "exacta", "the exacta our price underrates most against the market (chance 2%+, ours 1.25x+)")]
# every combination of each of the four pools, the rank cells, the cuts, the twelve rules
N_KINDS = 4 + sum(len(v) for v in RANKS.values()) + len(WHOLE) * sum(len(CUTS[c]) for c in SPLITS)
N_RULES = N_KINDS + len(RULES)
T0 = time.time()
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400, "display.max_colwidth", 90)


def say(*a):
    print(*a, flush=True)


def part(title, fn, *a):
    """One part on its own: a failure is printed and the rest still runs."""
    say(f"\n{'=' * 60}\n{title}   [{time.time() - T0:.0f} s]")
    try:
        return fn(*a)
    except Exception as exc:  # noqa: BLE001
        say(f"!! this part FAILED ({type(exc).__name__}: {str(exc)[:300]})\n   " + "\n   ".join(traceback.format_exc().strip().splitlines()[-5:]))
        return None


def days_of():
    d = pd.date_range(FIRST, LAST).strftime("%Y-%m-%d").tolist()
    assert d[0] >= "2026-10-01" and d[-1] <= "2026-12-21", "a day outside the open window"            # the holdout ends 30 Sep; 22 Dec on is shut
    return d


def window(day):
    return "select" if day <= SPLIT else "confirm"


# ---------------------------------------------------------------------------------------------------------------- reading
def read_tote(days):
    """(placed runners, pools) of every day's declared dividends, race_id made unique by the day."""
    R, P, missing, off_day = [], [], [], 0
    for i, d in enumerate(days):
        raw = data_b._get(f"tote/live/{d}/results.jsonl.gz")
        try:
            r, p = tc.declared(read_lines(io.BytesIO(raw))) if raw else (pd.DataFrame(), pd.DataFrame())
        except Exception as exc:  # noqa: BLE001 -- one bad file costs its day, not the run
            say(f"   Tote {d}: file not read ({type(exc).__name__}: {str(exc)[:120]})")
            r = p = pd.DataFrame()
        if r.empty or p.empty:
            missing.append(d)
            continue
        uk = pd.to_datetime(r["post_utc"], utc=True, errors="coerce", format="ISO8601").dt.tz_convert("Europe/London").dt.strftime("%Y-%m-%d")
        other = uk.notna() & uk.ne(d)                                    # an answer about another day's race is not this day's
        off_day += r.loc[other, "race_id"].nunique()
        r = r[~other]
        p = p[p["race_id"].isin(r["race_id"])]
        R.append(r.assign(race_date=d, race_id=d + "|" + r["race_id"].astype(str)))
        P.append(p.assign(race_date=d, race_id=d + "|" + p["race_id"].astype(str)))
        if i % 15 == 0:
            say(f"   Tote {d}: {r['race_id'].nunique()} races   [{time.time() - T0:.0f} s]")
    if not R:
        raise SystemExit("no data found: no Tote results file in S3 tote/live/ for the window")
    say(f"   days asked {len(days)}, held {len(R)}, not held or empty {len(missing)}: {', '.join(missing) or 'none'}; races dated another day, dropped: {off_day}")
    P = pd.concat(P, ignore_index=True)
    P["total"] = pd.to_numeric(P["total"], errors="coerce")               # a day whose totals are all blank would leave None in the column
    return pd.concat(R, ignore_index=True), P


def connect():
    if not os.path.exists(DB) or os.path.getsize(DB) == 0:
        raise SystemExit(f"no data found: {DB} is not here")
    return sqlite3.connect(f"file:{os.path.abspath(DB)}?mode=ro", uri=True)


def sql(con, q, params):
    d = pd.read_sql_query(q, con, params=params)
    d.columns = [str(c).lower() for c in d.columns]                     # SQLite answers with the schema's own spelling (BFSP)
    return d


def read_db():
    """Every runner of the window with its finishing place and Betfair SP; the runners of a race whose SPs are not whole are marked, not guessed."""
    with connect() as con:
        want = ["id", "race_date", "race_time", "track", "race_name", "race_type", "surface_type", "number_of_runners", "placing_numerical", "horse_name", "bfsp"]
        have = {str(c[1]).lower() for c in con.execute("PRAGMA table_info(race_results)")}
        r = sql(con, f"SELECT {', '.join(c for c in want if c in have)} FROM race_results WHERE race_date >= ? AND race_date <= ?", (FIRST, LAST + "~"))
        b = sql(con, "SELECT race_results_id, race_date, horse_norm, country, bsp FROM betfair_prices WHERE market_type = 'win' AND race_date >= ? AND race_date <= ?", (FIRST, LAST + "~"))
    r["race_date"], b["race_date"] = r["race_date"].astype(str).str[:10], b["race_date"].astype(str).str[:10]
    r = r[r["race_date"].between(FIRST, LAST)]
    n0 = len(r)
    for c in [c for c in want if c not in r.columns]:
        say(f"   race_results has no {c}: read as empty")
        r[c] = np.nan
    r["race"], r["k"] = r["race_date"] + "|" + r["race_time"].astype(str) + "|" + r["track"].astype(str), r["horse_name"].map(bp.normalise_horse)
    # one row a horse a meeting (a race held twice under two spellings of its time would hide both). Then by name inside the race: the table may be kept in finishing order, and a tie in price
    # broken by that order would rank the better finisher first
    r = r.sort_values("id", kind="stable").drop_duplicates(["race_date", "track", "k"]).sort_values(["race", "k"], kind="stable").reset_index(drop=True)
    for x, cols in ((r, ["id", "placing_numerical", "bfsp", "number_of_runners"]), (b, ["race_results_id", "bsp"])):
        for c in cols:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    b = b[b["bsp"] > 1]
    by_id = b.dropna(subset=["race_results_id"]).drop_duplicates("race_results_id").set_index("race_results_id")
    by_name = b.drop_duplicates(["race_date", "horse_norm"], keep=False).set_index(["race_date", "horse_norm"])
    key = pd.MultiIndex.from_frame(r[["race_date", "k"]])
    one, two = r["id"].map(by_id["bsp"]).to_numpy(float), by_name["bsp"].reindex(key).to_numpy(float)
    own = r["bfsp"].where(r["bfsp"] > 1).to_numpy(float)
    r["sp"] = np.where(np.isfinite(two), two, np.where(np.isfinite(one), one, own))      # by name first: an id is written once and goes stale if the results row is replaced
    clash = np.isfinite(one) & np.isfinite(two) & (np.abs(one - two) > 1e-9)
    land = pd.Series(by_name["country"].reindex(key).to_numpy(object), index=r.index, dtype=object)
    land = land.where(land.notna(), r["id"].map(by_id["country"]).astype(object))
    r["land"] = land.astype(str).str.lower().map({"uk": "GB", "gb": "GB", "ire": "IE", "ie": "IE"})
    r["land"] = r.groupby("race")["land"].transform("first")
    r["code"], r["hcap"] = race_code(r).to_numpy(), np.where(kind_of(r["race_name"]) == "handicap", "handicap", "other")
    say(f"   race_results {FIRST} to {LAST}: {n0:,} rows, {n0 - len(r):,} duplicates dropped, {r['race'].nunique():,} races on {r['race_date'].nunique()} days; Betfair SP from the price files by "
        f"name {np.isfinite(two).sum():,}, by id only {(np.isfinite(one) & ~np.isfinite(two)).sum():,} (the two disagree on {int(clash.sum())}), from the results table "
        f"{(~np.isfinite(one) & ~np.isfinite(two) & np.isfinite(own)).sum():,}, none {r['sp'].isna().sum():,}; runners at the same SP as another in their race {int(r.dropna(subset=['sp']).duplicated(['race', 'sp'], keep=False).sum())}; "
        f"rows whose horse is in two races that day (not used to find a race): {int(r.duplicated(['race_date', 'k'], keep=False).sum())}; rows are not the declared runners in "
        f"{int((r.groupby('race')['number_of_runners'].first() != r.groupby('race').size()).sum())} races")
    return r


def read_early():
    """Each runner's price in the last recorded book about three minutes before the off (betfair_live_marks, off_3): the order a bettor could have seen. The books are on the delayed key."""
    with connect() as con:
        m = sql(con, "SELECT k.race_date, m.horse_norm, k.runner_status, k.back1, k.lay1, k.last_traded FROM betfair_live_marks k JOIN betfair_live_markets m ON m.market_id = k.market_id "
                     "AND m.selection_id = k.selection_id WHERE k.mark = 'off_3' AND UPPER(COALESCE(m.market_type, '')) IN ('WIN', '') AND k.race_date >= ? AND k.race_date <= ?", (FIRST, LAST + "~"))
    m["race_date"] = m["race_date"].astype(str).str[:10]
    m = m[m["race_date"].between(FIRST, LAST) & m["runner_status"].astype(str).str.upper().eq("ACTIVE")]
    back, lay, last = (pd.to_numeric(m[c], errors="coerce").where(lambda s: s > 1) for c in ("back1", "lay1", "last_traded"))
    mid = ((back + lay) / 2).where(lay <= 2 * back)                      # a book open by more than that is no price: the last trade, else the back
    m["early"] = mid.fillna(last).fillna(back)
    m = m.dropna(subset=["early"]).drop_duplicates(["race_date", "horse_norm"], keep=False)      # in two races that day: which price is which race's is not known here
    say(f"   prices three minutes before the off: {len(m):,} runners on {m['race_date'].nunique()} days")
    return m.set_index(["race_date", "horse_norm"])["early"]


def read_ours(days):
    """The served price of the morning (predictions/<day>.csv) with the time its file was last written."""
    p = data_b.read_predictions(days)
    p = p.drop_duplicates(["race_date", "k_horse"], keep=False)
    return p.set_index(["race_date", "k_horse"])[["predicted_bfsp", "written_utc"]]


# ------------------------------------------------------------------------------------------------------------- the races
def first(v):
    """A pool's one dividend, or None where none was declared."""
    return v[0] if isinstance(v, list) and len(v) and v[0] is not None else None


def build(R, P, D, early, ours):
    """One dict a race that every reading uses: chances by the SP, the order, the facts, each pool's dividend and total. Each race left out is counted by its reason."""
    R = R.assign(k=R["name"].map(bp.normalise_horse), finish=pd.to_numeric(R["finish"], errors="coerce"))
    where = D.drop_duplicates(["race_date", "k"], keep=False).set_index(["race_date", "k"])["race"]
    pools = {rid: g.drop_duplicates("pool", keep="last").set_index("pool") for rid, g in P.groupby("race_id")}
    field = {k: g.reset_index(drop=True) for k, g in D.groupby("race", sort=False)}
    out, why, used = [], Counter(), set()
    for rid, g in R.groupby("race_id", sort=True):
        day = g["race_date"].iloc[0]
        hit = [where.get((day, k)) for k in g["k"]]
        found = {h for h in hit if isinstance(h, str)}
        if len(found) != 1:
            why["not one race in the results table by its placed horses' names"] += 1
            continue
        key = found.pop()
        if key in used:
            why["a second Tote race on the same race"] += 1
            continue
        f = field[key]
        sp, place = f["sp"].to_numpy(float), f["placing_numerical"].to_numpy(float)
        if len(f) < 3 or not np.isfinite(sp).all():
            why["under 3 runners, or a runner without a Betfair SP"] += 1
            continue
        book = (1 / sp).sum()
        if not .90 <= book <= 1.15:                                      # a runner missing from the table leaves the book short
            why["the SP book is not whole (outside 0.90 to 1.15)"] += 1
            continue
        pos = [np.flatnonzero(place == x) for x in (1, 2, 3)]
        if len(pos[0]) != 1 or len(pos[1]) != 1:
            why["a dead heat for first or second, or no placing"] += 1
            continue
        a, b = int(pos[0][0]), int(pos[1][0])
        c = int(pos[2][0]) if len(pos[2]) == 1 else None
        if g.loc[g["finish"].isin([1, 2]), "finish"].duplicated().any():
            why["a dead heat for first or second in the Tote's own result"] += 1
            continue
        tote = {int(x): k for x, k in zip(g["finish"], g["k"]) if x in (1, 2)}
        names = f["k"].tolist()
        if any(tote.get(x) in names and tote[x] != names[i] for x, i in ((1, a), (2, b))):
            why["the Tote's first two are not the results table's"] += 1
            continue
        used.add(key)
        n, land = len(f), f["land"].iloc[0]
        gam, dlt = core.ordering_exponents(n)
        x = {"race": key, "day": day, "n": n, "p": tc.market_probabilities(sp), "abc": (a, b, c), "gam": gam, "dlt": dlt, "early": None, "ours": None,
             "field": FIELD[int(np.searchsorted([7, 11, 15], n))], "code": f["code"].iloc[0], "handicap": f["hcap"].iloc[0], "country": land if isinstance(land, str) else None, "pools": {}}
        if early is not None:
            e = early.reindex(pd.MultiIndex.from_arrays([[day] * n, f["k"]])).to_numpy(float)
            x["early"] = tc.market_probabilities(e) if np.isfinite(e).all() else None
        if ours is not None:
            o = ours.reindex(pd.MultiIndex.from_arrays([[day] * n, f["k"]]))
            off = pd.to_datetime(g["post_utc"].iloc[0], utc=True, errors="coerce")
            if o["predicted_bfsp"].notna().all() and (o["written_utc"] < off).all():        # a file written after the off is not a price we had
                x["ours"] = tc.market_probabilities(o["predicted_bfsp"].to_numpy(float))
        final = g["win"].notna().any() or (rid in pools and "WIN" in pools[rid].index and first(pools[rid].loc["WIN", "dividends"]) is not None)
        if not final:
            why["(kept, pools not read) the last answer declares no win dividend: not final"] += 1
            pools.pop(rid, None)
        for name in ("EXACTA", "QUINELLA", "SWINGER", "TRIFECTA"):
            if rid not in pools or name not in pools[rid].index or (c is None and name in ("SWINGER", "TRIFECTA")):
                continue
            q = pools[rid].loc[name]
            if not q["total"] > 0:                                       # no money taken: the pool did not run
                continue
            paid, base = q["dividends"], q["base_dividends"]
            if name == "SWINGER":
                paid = list(paid) if isinstance(paid, list) and len(paid) == 3 else None
                base = list(base) if isinstance(base, list) and len(base) == 3 else paid
                if n < 6 or (paid is None):                              # three pairs win: anything else cannot be told apart
                    why["(kept, swinger not read) not three dividends"] += 1
                    continue
            elif isinstance(paid, list) and len(paid) > 1:               # two winning combinations in a race this table calls clean
                why[f"(kept, {name.lower()} not read) more than one dividend"] += 1
                continue
            else:
                paid, base = first(paid), first(base) or first(paid)
            x["pools"][name.lower()] = {"D": paid, "base": base, "total": float(q["total"])}
        out.append(x)
    say(f"   Tote races {R['race_id'].nunique():,} in, {len(out):,} kept, {out[0]['day'] if out else '-'} to {out[-1]['day'] if out else '-'}; left out:")
    for k, v in why.most_common():
        say(f"      {v:5,}  {k}")
    say(f"   with a whole book three minutes before the off {sum(x['early'] is not None for x in out):,}; with our price for every runner {sum(x['ours'] is not None for x in out):,}")
    return out


def swinger_order(races):
    """The swinger's three dividends come in one order: 1st+2nd first, then 1st+3rd and 2nd+3rd or the reverse. The one the dividends follow best (rank correlation of chance with 1/dividend)."""
    got = {"12,13,23": [], "12,23,13": []}
    for x in races:
        if "swinger" in x["pools"]:
            a, b, c = x["abc"]
            for o, prs in (("12,13,23", [(a, b), (a, c), (b, c)]), ("12,23,13", [(a, b), (b, c), (a, c)])):
                got[o] += [(x["S"][i, j], 1 / d) for (i, j), d in zip(prs, x["pools"]["swinger"]["D"]) if d]
    corr = {o: pd.DataFrame(v).rank().corr().iloc[0, 1] if len(v) > 5 else np.nan for o, v in got.items()}
    best = "12,23,13" if corr["12,23,13"] > corr["12,13,23"] else "12,13,23"
    say(f"   swinger dividends read as {best} (rank correlation {', '.join(f'{k} {v:.3f}' for k, v in corr.items())})")
    return best


# ------------------------------------------------------------------------------------------------------------- the kinds
def cell_labels(order_rank, i, j, ordered):
    a, b = sorted((min(order_rank[i], 4), min(order_rank[j], 4))) if not ordered else (min(order_rank[i], 4), min(order_rank[j], 4))
    return f"{GROUPS[a]} {'over' if ordered else 'and'} {GROUPS[b]}"


def pool_money(pool, total, base, ours):
    """(the net money behind one winning combination with ``ours`` in the pool, the public's money on it). The public's is read back from the pool's own dividend: net / dividend."""
    k = 3 if pool == "swinger" else 1
    return (1 - DED[pool]) * (total + ours) / k, (1 - DED[pool]) * total / k / base


def kinds(races):
    """acc[(pool, cut, label)][day] = stake, returned, winners, sum of paid / fair, winners with a dividend, sum of paid / fair with GBP 2 of ours on it. Also one row a winner for part 4."""
    acc, won = defaultdict(lambda: defaultdict(lambda: np.zeros(6))), []
    edges = [10, 30, 100, 300]
    for x in races:
        day, n = x["day"], x["n"]
        rk = np.empty(n, int)
        rk[np.argsort(-x["p"], kind="stable")] = np.arange(n)
        G = np.eye(5)[np.minimum(rk, 4)]                                  # runner -> its rank group
        a, b, c = x["abc"]
        M = x["M"]
        for name, q in x["pools"].items():
            if name == "swinger":
                chance, wins = np.triu(x["S"], 1), [((min(i, j), max(i, j)), d, bd) for (i, j), d, bd in zip(x["swpairs"], q["D"], q["base"])]
            elif name == "trifecta":
                chance, wins = x["T"], [((a, b, c), q["D"], q["base"])]
            elif name == "quinella":
                chance, wins = np.triu(M + M.T, 1), [((min(a, b), max(a, b)), q["D"], q["base"])]
            else:
                chance, wins = M, [((a, b), q["D"], q["base"])]
            total = chance.sum()                                          # 1, or 3 for the swinger's three winning pairs
            stake = {("all", "every combination"): total}
            pair = chance.sum(axis=2) if name == "trifecta" else chance
            cells = G.T @ pair @ G
            ordered = name in ("exacta", "trifecta")
            for i, j in itertools.product(range(5), range(5)):
                if cells[i, j] > 0:
                    u, v = (i, j) if ordered else sorted((i, j))
                    lab = ("rank", f"{GROUPS[u]} {'over' if ordered else 'and'} {GROUPS[v]}")
                    stake[lab] = stake.get(lab, 0) + cells[i, j]
            size = POOLSIZE[int(np.searchsorted([1000, 3000], q["total"], side="right"))]
            mine = {"field": x["field"], "handicap": x["handicap"], "code": x["code"], "country": x["country"], "pool": size}
            if name in WHOLE:
                stake.update({(cut, lab): total for cut, lab in mine.items() if lab})
                flat = chance[chance > 0]
                for h, s in enumerate(np.bincount(np.searchsorted(edges, 1 / flat, side="right"), weights=flat, minlength=5)):
                    if s > 0:
                        stake[("fair dividend", FAIR[h])] = s
            for (cut, lab), s in stake.items():
                acc[(name, cut, lab)][day][0] += s
            if name == "exacta":                                          # the reverse forecast is both exactas: the same money, the order not asked
                for (cut, lab), s in list(stake.items()):
                    if cut == "rank":
                        u, v = sorted(lab.split(" over "), key=GROUPS.index)
                        acc[("reverse", "rank", f"{u} and {v}")][day][0] += s
            for combo, d, bd in wins:
                ch, fair = float(chance[combo]), 1 / float(chance[combo])
                pdv = ch * d if d else 0.0
                rank = cell_labels(rk, combo[0], combo[1], ordered)
                labs = [("all", "every combination"), ("rank", rank)]
                if name in WHOLE:
                    labs += [(cut, lab) for cut, lab in mine.items() if lab] + [("fair dividend", FAIR[int(np.searchsorted(edges, fair, side="right"))])]
                net, held = pool_money(name, q["total"], bd or d, HAND) if d else (0.0, 0.0)
                hit = np.array([0, pdv, 1, pdv, 1 if d else 0, ch * net / max(held + HAND, 1) if d else 0.0])
                for cut, lab in labs:
                    acc[(name, cut, lab)][day] += hit
                if name == "exacta":
                    acc[("reverse", "rank", cell_labels(rk, combo[0], combo[1], False))][day] += hit
                if d and name in WHOLE:
                    won.append({"kind": name, "day": day, "pd": pdv, "held": held, "over": bd is not None and held < .99, **dict(labs[1:])})
    return acc, pd.DataFrame(won)


def ratio(days, num, den):
    """(estimate, low, high) by race day: sums over the window's days, seed 7."""
    return core.day_bootstrap(np.array([num.get(d, 0.0) for d in days]), np.array([den.get(d, 0.0) for d in days]))


def kind_table(acc, days):
    """Every kind read once: the winners against the expected, paid / fair and the return on SELECT and on CONFIRM, with 90% intervals by race day on CONFIRM."""
    win = {w: [d for d in days if window(d) == w] for w in ("select", "confirm")}
    rows, labels = [], []
    for name in RANKS:
        labels += ([(name, "all", "every combination")] if name != "reverse" else []) + [(name, "rank", lab) for lab in RANKS[name]]
        labels += [(name, cut, lab) for cut in SPLITS for lab in CUTS[cut]] if name in WHOLE else []
    assert len(labels) == N_KINDS, f"{len(labels)} kinds read, {N_KINDS} registered"
    for key in labels:
        v = acc.get(key)
        r = {"pool": key[0], "cut": key[1], "kind": key[2]}
        if not v:
            rows.append(r)
            continue
        t = np.sum(list(v.values()), axis=0)
        r.update({"winners": int(t[2]), "expected": t[0], "no ticket": int(t[2] - t[4])})
        for w, ds in win.items():
            s = np.sum([v[d] for d in ds if d in v] or [np.zeros(6)], axis=0)
            r[f"{w}_won"], r[f"{w}_pf"], r[f"{w}_ret"] = int(s[4]), s[3] / s[4] if s[4] else np.nan, s[1] / s[0] - 1 if s[0] else np.nan
            r[f"{w}_hand"] = s[5] / s[4] if s[4] else np.nan
        ds = win["confirm"]
        r["pf_lo"], r["pf_hi"] = ratio(ds, {d: x[3] for d, x in v.items()}, {d: x[4] for d, x in v.items()})[1:]
        r["ret_lo"], r["ret_hi"] = ratio(ds, {d: x[1] - x[0] for d, x in v.items()}, {d: x[0] for d, x in v.items()})[1:]
        few = r["confirm_won"] < MIN_WINNERS
        over = r["select_pf"] > 1 and r["pf_lo"] > 1 and r["confirm_hand"] > 1
        money = r["select_ret"] > 0 and r["ret_lo"] > 0
        r["reads"] = "few winners" if few else "LEAD: over fair and pays" if over and money else "over fair" if over else "pays, not over fair" if money else ""
        rows.append(r)
    return pd.DataFrame(rows)


def show_kinds(t):
    for name in RANKS:
        g = t[t["pool"].eq(name)]
        if "winners" not in g or g["winners"].fillna(0).sum() == 0:
            say(f"\n{name}: no data found")
            continue
        g = g[g["winners"].notna()]
        say(f"\n{name}" + (" (both exactas of a pair, the order not asked)" if name == "reverse" else ""))
        f = lambda c, d=2: g[c].map(lambda v: "" if pd.isna(v) else f"{v:.{d}f}")  # noqa: E731
        say(pd.DataFrame({"cut": g["cut"], "kind": g["kind"], "winners": g["winners"].astype(int), "expected": f("expected", 1), "no ticket": g["no ticket"].astype(int),
                          "paid/fair SELECT": f("select_pf"), "CONFIRM": f("confirm_pf"), "90%": "[" + f("pf_lo") + ", " + f("pf_hi") + "]", f"GBP{HAND:.0f} on it": f("confirm_hand"), "return SELECT": f("select_ret"),
                          "return CONFIRM": f("confirm_ret"), "90% ": "[" + f("ret_lo") + ", " + f("ret_hi") + "]", "reads": g["reads"]}).to_string(index=False))


def spread(won):
    """A wrong unit or a mismatched race would show here before it is read as an edge."""
    if len(won):
        g = won.groupby("kind")["pd"]
        say(pd.DataFrame({"winners": g.size(), "median paid/fair": g.median(), "10th": g.quantile(.1), "90th": g.quantile(.9), "99th": g.quantile(.99), "largest": g.max(),
                          "over 5": g.apply(lambda v: int((v > 5).sum())), "GBP on the winner, median": won.groupby("kind")["held"].median(),
                          "over the net pool": won.groupby("kind")["over"].sum()}).round(2).to_string())
        say("   'over the net pool': by the rules a dividend is never more than the pool's net money, so any count here is money carried in from another race, or a wrong unit.")


def same_shortfall(won):
    """Is paid / fair the same for every kind? The between-kind share of its variance against 2,000 shuffles of the kinds, whole record: of its logarithm (the typical pay-out) and of itself (the
    mean, which is the money). A kind whose dividends only spread wider differs in the first and not in the second."""
    rng, rows = np.random.default_rng(core.SEED), []
    for name in WHOLE:
        g = won[won["kind"].eq(name)] if len(won) else won
        for cut in CUTS:
            if len(g) < 100 or cut not in g or g[cut].nunique() < 2:
                continue
            h = g.dropna(subset=[cut])
            z = pd.factorize(h[cut])[0]
            Y = np.column_stack([np.log(h["pd"].to_numpy(float)), h["pd"].to_numpy(float)])
            Y, cnt = Y - Y.mean(axis=0), np.bincount(z)
            between = lambda q: np.array([(np.bincount(q, weights=y) ** 2 / cnt).sum() / (y ** 2).sum() for y in Y.T])  # noqa: E731
            real = between(z)
            p = (1 + sum(between(rng.permutation(z)) >= real for _ in range(2000))) / 2001
            m = h.groupby(cut)["pd"].agg(["mean", "size"])
            m = m[m["size"] >= MIN_WINNERS]["mean"]
            rows.append({"pool": name, "cut": cut, "winners": len(h), "p, typical": round(float(p[0]), 4), "p, mean": round(float(p[1]), 4),
                         "lowest mean": f"{m.idxmin()} {m.min():.2f}" if len(m) else "", "highest mean": f"{m.idxmax()} {m.max():.2f}" if len(m) else ""})
    if rows:
        say(pd.DataFrame(rows).to_string(index=False))
        say(f"   p: the chance of a split this wide if every kind paid the same. {2 * len(rows)} tests: read a p under {0.05 / (2 * len(rows)):.4f} as a difference (Bonferroni). The shuffles treat a "
            "race's three swinger pairs as three draws, so those p are a little small.")
    else:
        say("   no data found")


# ------------------------------------------------------------------------------------------------------------- the rules
def picks(rule, q, x, M=None, S=None):
    """{combination: share of the GBP} for one race, the horses ordered and the stake spread by the chances q (the SP's, or the book's three minutes before the off). None: no bet."""
    n, o, gam, dlt = x["n"], np.argsort(-q, kind="stable"), x["gam"], x["dlt"]
    long = [int(i) for i in o[4:]]
    o = [int(i) for i in o]
    if rule in ("M1", "M2"):
        if x["ours"] is None:
            return None
        mine = exacta_matrix(x["ours"], gam)
        if rule == "M1":
            return {tuple(int(v) for v in np.unravel_index(mine.argmax(), mine.shape)): 1.0}
        up = np.where(M >= .02, mine / np.where(M > 0, M, 1), 0)
        return {tuple(int(v) for v in np.unravel_index(up.argmax(), up.shape)): 1.0} if up.max() >= 1.25 else None
    combos = {"X1": [(o[0], o[1])], "X2": [(o[0], o[2])], "X3": [(o[0], o[3])] if n > 3 else [], "X4": [(o[1], o[0])], "X5": [(o[0], j) for j in long], "X6": [(j, o[0]) for j in long],
              "X7": list(itertools.permutations(o[:3], 2)), "S1": [(o[0], o[1])], "S2": [(o[0], j) for j in long], "T1": list(itertools.permutations(o[:3], 3))}[rule]
    if not combos:
        return None
    w = np.array([trifecta_probability(q, *k, gam, dlt) if rule[0] == "T" else S[k] if rule[0] == "S" else M[k] for k in combos], float)
    return dict(zip(combos, w / w.sum()))


def settle(bet, x, pool):
    """GBP 1 on a race: returned at the declared dividend; the same per GBP with GBP 10 of ours in the pool; winning combinations held; those of them no ticket was sold on; and what the pools
    nobody won would have paid per GBP to our GBP 10."""
    q, (a, b, c) = x["pools"][pool], x["abc"]
    if pool == "swinger":
        won = [(k, d, bd) for (i, j), d, bd in zip(x["swpairs"], q["D"], q["base"]) for k in ((i, j), (j, i))]
    else:
        won = [((a, b, c) if pool == "trifecta" else (a, b), q["D"], q["base"])]
    ret = own = hit = lone = sole = 0.0
    for combo, d, base in won:
        w = bet.get(combo, 0.0)
        if w <= 0:
            continue
        hit += 1
        if not d:                                                        # no ticket, no declared dividend: a loser everywhere but here, where ours is the only ticket
            lone, sole = lone + 1, sole + w * pool_money(pool, q["total"], 1.0, OWN)[0] / max(OWN * w, 1)      # under GBP 1 on it: the net pool is the dividend
            continue
        ret += w * d
        net, held = pool_money(pool, q["total"], base or d, OWN)
        own += w * net / max(held + OWN * w, 1)
    return ret, own, hit, lone, sole


def chance_of(bet, x, pool):
    """The bet's chance by the SP (the swinger's: expected winning pairs)."""
    m = x["M"] if pool == "exacta" else x["S"] if pool == "swinger" else x["T"]
    return float(sum(m[k] for k in bet))


def run_rules(races):
    rows = []
    for x in races:
        early = x["early"]
        Me = exacta_matrix(early, x["gam"]) if early is not None else None
        Se = tc.swinger_matrix(early, x["gam"], x["dlt"]) if early is not None and "swinger" in x["pools"] else None
        for rule, pool, _ in RULES:
            if pool not in x["pools"]:
                continue
            bet = picks(rule, x["p"], x, x["M"], x["S"])
            if bet:
                rows.append((rule, x["day"], "sp", *settle(bet, x, pool), chance_of(bet, x, pool)))
            bet = picks(rule, early, x, Me, Se) if early is not None else None
            if bet:
                rows.append((rule, x["day"], "early", *settle(bet, x, pool), np.nan))
    return pd.DataFrame(rows, columns=["rule", "day", "order", "ret", "own", "hit", "lone", "sole", "chance"])


def rule_table(f, days):
    lines, _ = trials.parse(trials.LEDGER.read_text())
    held = any(d.get("tag") == TAG and isinstance(d.get("n_rules"), int) for d in lines)          # registered before the run: already in the count
    counted = trials.count_rules(lines, "horse_racing")
    n_trials = counted + (0 if held else N_RULES)
    say(f"   rules counted for the deflated Sharpe: {n_trials:,} (the ledger's {counted:,}{', this test among them' if held else f' and this test, {N_RULES}'})")
    ds = {w: [d for d in days if window(d) == w] for w in ("select", "confirm")}
    say(f"   SELECT {FIRST} to {SPLIT}, {len(ds['select'])} race days; CONFIRM to {LAST}, {len(ds['confirm'])} race days; GBP 1 a race, spread over the rule's combinations in proportion to their chance")
    rows = []
    for r, pool, words in RULES:
        g, e = f[(f["rule"] == r) & (f["order"] == "sp")], f[(f["rule"] == r) & (f["order"] == "early")]
        row = {"rule": r, "pool": pool, "what": words}
        for w in ds:
            x = g[g["day"].isin(ds[w])]
            k = x.assign(net=x["ret"] - 1).groupby("day").agg(net=("net", "sum"), n=("ret", "size"))
            row[f"{w}_n"] = len(x)
            row[w], row[f"{w}_lo"], row[f"{w}_hi"] = ratio(ds[w], k["net"].to_dict(), k["n"].to_dict()) if len(x) else (np.nan,) * 3
        x, y = g[g["day"].isin(ds["confirm"])], e[e["day"].isin(ds["confirm"])]
        # the whole record's days, as the 100-strategy harness deflates the live record; the spread of the trials is the null's: these rules' own Sharpes differ by what each loses to the deduction
        d = overfit.dsr_check(g.assign(net=g["ret"] - 1).groupby("day")["net"].sum().reindex(days, fill_value=0.0).to_numpy(), n_trials)
        row.update({"hits": x["hit"].sum(), "expected": x["chance"].sum(), "worse": x["ret"].mean() * .95 - 1, "early": y["ret"].mean() - 1 if len(y) else np.nan, "early_n": len(y),
                    "own": x["own"].mean() - 1, "pf": (x["chance"] * x["ret"]).sum() / max((x["hit"] - x["lone"]).sum(), 1), "lone": int(x["lone"].sum()), "sole": x["sole"].mean(), "dsr": d["dsr"], "half": (row["confirm_hi"] - row["confirm_lo"]) / 2})
        no = [] if row["confirm_n"] >= MIN_RACES and d["n_obs"] >= overfit.MIN_OBS else ["not read"]
        no += [] if row["select"] > 0 else ["not chosen"]
        no += [] if row["confirm_lo"] > 0 else ["interval"]
        no += [] if d["passed"] else ["deflated Sharpe"]
        no += [] if row["worse"] > 0 else ["5% worse"]
        no += [] if row["early"] > 0 else ["order three minutes out"]
        no += [] if row["own"] > 0 else [f"GBP {OWN:.0f} of ours in the pool"]
        row["verdict"] = "PASS" if not no else "FAIL: " + ", ".join(no) if "not read" not in no else "not read: too few"
        rows.append(row)
    t = pd.DataFrame(rows)
    p = lambda c: t[c].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}")  # noqa: E731
    say(pd.DataFrame({"rule": t["rule"], "pool": t["pool"], "what": t["what"], "races": t["select_n"].astype(str) + "/" + t["confirm_n"].astype(str), "SELECT": p("select"), "CONFIRM": p("confirm"),
                      "90%": p("confirm_lo") + " to " + p("confirm_hi"), "hits/expected": t["hits"].map("{:.0f}".format) + "/" + t["expected"].map("{:.1f}".format), "paid/fair": t["pf"].map("{:.2f}".format), "5% worse": p("worse"),
                      "ordered 3 min out": p("early") + " (" + t["early_n"].astype(str) + ")", f"GBP{OWN:.0f} of ours in": p("own"), "no ticket": t["lone"], "their pools": p("sole"),
                      "DSR": t["dsr"].map(lambda v: "" if v is None or pd.isna(v) else f"{v:.3f}")}).to_string(index=False))
    say("\n" + "\n".join(f"   {r.rule}  {r.verdict}" for r in t.itertuples()))
    say("   from hits/expected to 'their pools' CONFIRM's; the deflated Sharpe on every day. paid/fair is on the hits. 'no ticket': our combination won and nobody held it, so no dividend was "
        "declared. It is counted as lost in every return; 'their pools' is what those pools would have added to a return if ours had been the only ticket.")
    return t


# ---------------------------------------------------------------------------------------------------------------- parts
def what_exists(P):
    q = P[P["pool"].isin(["EXACTA", "QUINELLA", "SWINGER", "TRIFECTA", "WIN", "PLACE"])].copy()
    for c, frm in (("d", "dividends"), ("bd", "base_dividends")):
        q[c] = pd.to_numeric(pd.Series([first(v) for v in q[frm]], index=q.index, dtype=object), errors="coerce")
    g = q.groupby("pool")
    say(pd.DataFrame({"races": g.size(), "declared": g["d"].count(), "no dividend": g.size() - g["d"].count(), "median pool GBP": g["total"].median().round(0),
                      "median paid / pool's own dividend": (q["d"] / q["bd"]).groupby(q["pool"]).median().round(3)}).to_string())
    lost = q[q["pool"].isin(["EXACTA", "QUINELLA", "SWINGER", "TRIFECTA"]) & q["d"].isna() & q["total"].gt(0)].groupby("pool")["total"].agg(["size", "sum"])
    say("   pools with money and no dividend (nobody held the winner, so it is carried forward, or the last answer came too soon): " + ("; ".join(f"{k} {int(v['size'])}, GBP {v['sum']:,.0f}" for k, v in lost.iterrows()) or "none"))
    say(f"   other pools named in the answers: {', '.join(sorted(set(P['pool']) - set(q['pool']))) or 'none'}")
    want = re.compile(r"forecast|exacta|tricast|trifecta|quin|reverse|csf|tote|dividend|^div", re.I)
    with connect() as con:
        cols = [r[1] for r in con.execute("PRAGMA table_info(race_results)")]
        say(f"   race_results: {len(cols)} columns; any that could be a forecast, tricast or Tote dividend: {', '.join(c for c in cols if want.search(c)) or 'none'}")
        try:
            m = sql(con, "SELECT market_type, COUNT(DISTINCT market_id) AS n FROM betfair_live_markets WHERE race_date >= '2026-10-01' AND race_date <= ? GROUP BY market_type", (LAST + "~",))
            say("   Betfair markets recorded since 1 Oct by type: " + ", ".join(f"{a or 'WIN (trader)'} {b:,}" for a, b in zip(m["market_type"], m["n"])))
        except Exception as exc:  # noqa: BLE001
            say(f"   betfair_live_markets not read ({type(exc).__name__})")
    types, held = Counter(), 0
    for d in days_of()[:-1]:                                              # the evening census looks a day ahead: 21 Dec's is about 22 Dec, so it stays shut
        raw = data_b._get(f"betfair_live/{d}/census_sports.json")
        for s in (json.loads(raw).get("sports") or []) if raw else []:
            if str(s.get("event_type_id")) == "7":
                held += 1
                types.update((s.get("market_types") or {}).keys())
    say(f"   Betfair's own list of horse racing market types, every country, {held} evening censuses: {', '.join(f'{k} ({v})' for k, v in types.most_common()) or 'no data found'}")
    say(f"   of them a forecast, tricast or like market: {', '.join(k for k in types if want.search(str(k))) or 'none'}")


def chances_checked(races):
    """The fair chances against what happened, no dividend in it: is the fitted form better than plain Harville on the first two?"""
    fit = np.array([np.log(x["M"][x["abc"][:2]]) for x in races])
    har = np.array([np.log(exacta_matrix(x["p"], 1.0)[x["abc"][:2]]) for x in races])
    d = fit - har
    say(f"   log chance given to the first two in order, {len(d):,} races: fitted exponents {fit.mean():.4f}, plain Harville {har.mean():.4f}, gain {d.mean():+.4f} a race "
        f"(standard error {d.std(ddof=1) / np.sqrt(len(d)):.4f})")
    e = [x for x in races if x["early"] is not None]
    if e:
        top = np.mean([x["p"].argmax() == x["early"].argmax() for x in e])
        say(f"   three minutes before the off the favourite was already the SP favourite in {top:.1%} of {len(e):,} races")


def main():
    say(f"{TAG}: {N_RULES} rules counted ({N_KINDS} kinds of combination, {len(RULES)} fixed rules); {FIRST} to {LAST}")
    days = days_of()
    R, P = read_tote(days)
    part("1. What data exists", what_exists, P)
    D = read_db()
    early = part("   the books three minutes before the off", read_early)
    ours = part("   our own served price", read_ours, days)
    races = build(R, P, D, early, ours)
    if not races:
        raise SystemExit("no data found: no Tote race joined")
    for i, x in enumerate(races):
        x["M"] = exacta_matrix(x["p"], x["gam"])
        x["T"] = tc.trifecta_tensor(x["p"], x["gam"], x["dlt"]) if "trifecta" in x["pools"] else None
        x["S"] = tc.swinger_matrix(x["p"], x["gam"], x["dlt"]) if "swinger" in x["pools"] else None
        if i % 500 == 0:
            say(f"   chances {i:,} of {len(races):,} races   [{time.time() - T0:.0f} s]")
    how = swinger_order(races)
    for x in races:
        a, b, c = x["abc"]
        x["swpairs"] = [(a, b), (a, c), (b, c)] if how == "12,13,23" else [(a, b), (b, c), (a, c)]
    held = sorted({x["day"] for x in races})
    part("2. The fair chances checked", chances_checked, races)
    got = part("3. Every kind of combination: paid against fair, and the return of GBP 1 spread by chance", lambda: (lambda acc: (kind_table(acc[0], held), acc[1]))(kinds(races)))
    if got:
        part("   the winners' paid / fair, by pool", spread, got[1])
        part("   the kinds", show_kinds, got[0])
        part("4. Is the shortfall the same for every kind?", same_shortfall, got[1])
    t = part("5. Twelve fixed rules", lambda: rule_table(run_rules(races), held))
    say(f"\n{'=' * 60}\n6. Power, and the reading")
    if t is not None:
        h = t["half"].dropna()
        say(f"   the 90% interval on CONFIRM is a rule's return give or take {h.median():.1%} at the median rule ({h.min():.1%} to {h.max():.1%}): an edge smaller than that cannot be seen on this record.")
        ok = t[t["verdict"].eq("PASS")]
        thin = int(t["verdict"].str.startswith("not read").sum())
        say(f"   READING: {'PASS, worth a second look by hand: ' + ', '.join(ok['rule']) if len(ok) else 'FAIL: none of the twelve rules is worth a second look'}"
            + (f" ({thin} of them not read: too few races)" if thin else ""))
    if got:
        k = got[0]
        w = ((k["pf_hi"] - k["pf_lo"]) / 2)[k["confirm_won"].fillna(0) >= MIN_WINNERS] if "pf_hi" in k else pd.Series(dtype=float)
        say(f"   paid / fair is read to within {w.median():.2f} at the median kind of {len(w)} with {MIN_WINNERS}+ winners on CONFIRM")
        lead = k[k["reads"].isin(["over fair", "LEAD: over fair and pays", "pays, not over fair"])] if "reads" in k else k.iloc[:0]
        say("   kinds flagged (leads only: the best of many, to be registered again before anything): " + ("; ".join(f"{r.pool} {r.cut} {r.kind} ({r.reads})" for r in lead.itertuples()) or "none"))
    say(f"   done in {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
