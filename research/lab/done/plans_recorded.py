"""plans_recorded (ledger plans-recorded-1225, registered before its run; read-only): which bar, which size and which side on the books the trader really saw,
29 October to 21 December 2026, all on the retrained price.

candidate-live-1225 replayed one plan (bar 3%, to win GBP400) on that price: GBP240.58 a day. staking-plans-1225 had a higher bar and sizes that lean on the
edge ahead of it at morning AVERAGE prices, with money on long prices the books may not hold. Here every plan takes only what was on offer, through the
trader's own Session, minute by minute, ladder fills level by level, an offer taken staying taken, closed at the Betfair SP after the non-runners' cuts, 2%.

    base          today's plan: back at an expected CLV of 3% or more, to win GBP400, GBP15 to GBP200 a horse, GBP4,000 a day. Must repeat its earlier self
    bar5, bar8    the bar at 5%, at 8%
    win800        to win GBP800, the rest as today
    win_edge      to win GBP400 x expected CLV / 6.05%, GBP100 to GBP1,600 (6.05% is the base's usual expected CLV: ledger candidate-live-1225)
    bar5_win800   both
    win800_nocap  to win GBP800 and no GBP200 cap on a horse
    lay3          the lay book as registered (desk/strategies/horse_racing/horse-lay-book.json: a drift of 3% past the best lay, GBP400 at risk a horse, prices to
                  20, GBP4,000 at risk a day), through the desk's session and its risk kernel, closed by a back at the SP
    lay5          its bar at 5%
    backs_lay3    base and lay3 in one account, the backs first in each minute, under the account's GBP5,000 of exposure
9 rules (the base is candidate-live-1225's). Every arm runs in the replay's GBP5,000 account and the backs under the GBP4,000 day limit, as the trader does.
Two readings of the close, as the 100-strategy harness has them: locked (the closing bet sized knowing the SP, the replays' headline: what the base repeats) and
as the order Betfair takes (a back closed by a lay at the SP for its winnings, a lay by a back at the SP of its own stake). A pass has to stand on both.

The price and the base's earlier bets come from run 51710169535's artifacts (candidate_replay_<part>.csv, candidate_bets_<part>.csv): nothing is fitted here and
neither the database nor the lab's matrix is read. The books, results and non-runners come from the read-only S3, by candidate_replay's own loader.

Six jobs, every sixth day each. A job writes one row a day an arm (money, exposure, limits) and the money by price band, after every day, so that a lost worker costs
a day and not the part; no bet, price or runner leaves it, and it prints no arm's money. A day without its base, or whose base does not repeat, is run again,
twice at most.
read() joins the six and reads them ONCE, by hand:
    GITHUB_TOKEN=... PYTHONPATH=. python research/lab/done/plans_recorded.py <the run's number, or the folder its artifacts were unzipped in>
"""
# needs: books
# parts: a b c d e g
import glob
import io
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import timedelta, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from desk import registry, trials  # noqa: E402
from desk.algos.lay_book import LayBook  # noqa: E402
from desk.session import DeskSession  # noqa: E402
from research import overfit  # noqa: E402
from research.arms import core as ac  # noqa: E402
from research.arms.sessions import ArmSession  # noqa: E402
from research.lab import core, leftover as lo  # noqa: E402
from research.strat100 import core as sc, data_a, data_b, strategies_b_live as S  # noqa: E402
from trading.session import HELD  # noqa: E402

sys.path.insert(0, str(core.ROOT / "research/queries/done"))
import memory_as_served_1224 as mas  # noqa: E402  the day's loader and the exchange that fills a ladder level by level, as candidate_replay

TAG, FROM_RUN, START, LAST, DAYS = "plans-recorded-1225", 51710169535, "2026-10-29", "2026-12-21", 54
assert LAST < "2026-12-22", "days from 22 Dec 2026 belong to registered forward tests"
PARTS, DRAWS, MODEL_FROM, LAYS = "abcdeg", 20000, "2026-11-22", "horse-lay-book"          # (the workflow keeps the letter f for folds)
USUAL = 0.0605                                                                            # the base's stake-weighted expected CLV, from the ledger
BY_EDGE = (400.0, USUAL, 100.0, 1600.0)
WIN800 = {"target_by_hours": [[0.0, 800.0]]}                                              # the trader's own switch: to win GBP800 at any time to the off
ARMS = {"base": {}, "bar5": {"over": {"clv_bar": .05}}, "bar8": {"over": {"clv_bar": .08}}, "win800": {"over": WIN800}, "win_edge": {"policy": {"by_edge": BY_EDGE}},
        "bar5_win800": {"over": {"clv_bar": .05, **WIN800}}, "win800_nocap": {"over": {**WIN800, "limits.max_stake": 1e9}},
        "lay3": {"backs": False, "lay": {}}, "lay5": {"backs": False, "lay": {"bar": .05}}, "backs_lay3": {"lay": {}}}
BACKS, LAY, BOTH = ["bar5", "bar8", "win800", "win_edge", "bar5_win800", "win800_nocap"], ["lay3", "lay5"], "backs_lay3"
N_RULES = len(BACKS) + len(LAY) + 1
HELD_SHARES = (.25, .5, 1.0)
BANDS, NAMES = [1, 4, 8, 16, 40, 1e9], ["1-4", "4-8", "8-16", "16-40", "40+"]
ZIPS: dict = {}


# ---------------------------------------------------------------------------------------------- the sessions
class Backs(S.session_classes()[0]):
    """The trader's session as every replay runs it; policy by_edge (GBP, usual, least, most): to win GBP x expected CLV now / usual, between least and most."""

    def execute(self, m, book, d, now):
        w = self.policy.get("by_edge")
        if w and d.price and d.price > 1 and np.isfinite(d.edge):
            win = min(max(w[0] * d.edge / w[1], w[2]), w[3])
            d = replace(d, target=min(max(win / (d.price - 1), self.cfg.stake_floor), self.cfg.limits.max_stake))
        super().execute(m, book, d, now)


class Lays(DeskSession):
    """The desk's session. Its race forecast is kept for the day's other arms: only the draws' mean is read (LayBook.candidates), so only that is held."""

    def closing(self, views, n_draws):
        memo, key = self.policy["_memo"], tuple((v.selection_id, v.back, v.lay, v.last_traded, v.model_price) for v in views)
        if key not in memo:
            c = super().closing(views, n_draws)
            memo[key] = c and (*c[:4], c[4].mean(axis=0, keepdims=True))
        return memo[key]

    def execute(self, m, book, d, now):
        if self.policy.get("backs"):                                                       # the desk alone never backs
            ArmSession.execute(self, m, book, d, now)


class Both(Backs, Lays):
    """One account: Session.step's backs, then the desk's lays on what is left of the funds."""


# ---------------------------------------------------------------------------------------------- a day
def one_arm(D, name, t0, t_end, rem, memo) -> tuple:
    """(the arm's bets of the day, its account's facts): data_b.replay_day's steps for one arm, with the lay book beside or alone."""
    spec = ARMS[name]
    cfg = ac.make_cfg(**{**data_b.RULE, "clv_draws": DRAWS, **spec.get("over", {})})
    backs, policy, cls = spec.get("backs", True), {**spec.get("policy", {}), "_D": D, "_memo": memo}, Backs
    if "lay" in spec:
        reg = {s.id: s for s in registry.load()[0]}[LAYS]
        policy |= {"backs": backs, "algos": [LayBook(**{**reg.params, **spec["lay"]})], "registry": [reg], "envelope": None}
        cls = Both if backs else Lays
    led, s, x = ac.run_session(D, cls, cfg, policy, t0, t_end=t_end)
    led = led.reindex(columns=list(dict.fromkeys([*led.columns, "event", "matched", "error"])))
    won, sent, err = led["event"].eq("back"), pd.DataFrame(getattr(s, "desk_rows", [])), led["error"].astype(str)
    got = [data_b._orders_to_bets(led[won & (pd.to_numeric(led["matched"], errors="coerce") > 0)], D, "back", rem)]
    why = pd.Series(dtype=str)
    if len(sent):
        sent = sent.reindex(columns=list(dict.fromkeys([*sent.columns, "event", "matched", "avg_price", "reason", "ev"])))
        sent, why = sent[sent["event"].eq("intent")], sent["reason"].astype(str)
        got.append(data_b._orders_to_bets(sent[pd.to_numeric(sent["matched"], errors="coerce") > 0].rename(columns={"ev": "edge"}), D, "lay", rem))
    got = [b for b in got if len(b)]
    b = pd.concat(got, ignore_index=True) if got else pd.DataFrame()
    if len(b):                                                                              # a dead heat pays its share of the stake (Betfair's file has a 1 for each winner)
        winners = pd.Series([m for (m, _), (_, r) in D.settled.items() if r == "WINNER"], dtype=object).value_counts()
        b["won"] = b["won"] / b["race_key"].map(winners).fillna(1.0).astype(float)
    return b, {
        "peak": x.peak, "short_backs": int((won & err.str.contains("INSUFFICIENT_FUNDS")).sum()), "held_backs": int((led["event"].eq("skip") & err.eq(HELD)).sum()),
        "short_lays": int(why.str.contains("funds").sum()), "collar": int(why.str.contains("collar").sum()),
        "at_day_limit": int(s.state.turnover > cfg.limits.max_daily_turnover - 50), "at_lay_limit": int(any(a.day_liability_used > a.p["day_liability"] - 50 for a in getattr(s, "algos", [])))}


def money(b, day, held=()) -> tuple:
    """One day's money of an arm's bets, and the same by side and price band (GBP before commission)."""
    zero = {k: 0.0 for k in ("fills", "horses", "stake", "back_stake", "lay_risk", "expected", "got", "pnl", "pnl_2pct", "pnl_order", "pnl_backs", "pnl_lays")}
    if not len(b) or not (~b["void"].astype(bool)).any():
        return {**zero, **{f"held{round(100 * f)}": 0.0 for f in held}}, []
    net = lambda x, **k: float(sc.daily_series(sc.check_bets(x), days=[day], **k)["pnl"].sum())  # noqa: E731
    v = sc.settle(sc.check_bets(b))
    v = v[~v["void"]]
    back = v["side"].eq("back")
    r = {"fills": len(v), "horses": v.groupby(["race_key", "selection"]).ngroups, "stake": v["stake"].sum(), "back_stake": v.loc[back, "risk"].sum(), "lay_risk": v.loc[~back, "risk"].sum(),
         "expected": (v["edge"].astype(float) * v["stake"]).sum(), "got": v["pnl"].sum(), "pnl": net(b), "pnl_2pct": net(b, haircut=.02), "pnl_order": net(b, sp_hedge="liability"),
         **{f"pnl_{s}s": net(x) if len(x := b[b["side"].eq(s)]) else 0.0 for s in ("back", "lay")}}
    r |= {f"held{round(100 * f)}": net(b.assign(hedge_fraction=1.0 - f)) for f in held}                        # that share of each bet left to the result
    g = v.assign(band=pd.cut(v["entry_price"], BANDS, labels=NAMES, right=False).astype(str)).groupby(["side", "band"])[["risk", "pnl"]].agg(["sum", "size"])
    return r, [(s, k, int(x["risk", "size"]), x["risk", "sum"], x["pnl", "sum"]) for (s, k), x in g.iterrows()]


def day_job(job) -> tuple:
    """(day, a row an arm, the bands, what went wrong, what the loader said). An arm that fails is said and left out; the day's others go on."""
    said = io.StringIO()
    with redirect_stdout(said):
        got = replayed(*job)
    return *got, "; ".join(x.strip() for x in said.getvalue().splitlines() if x.strip())


def replayed(day, price) -> tuple:
    import logging
    if not START <= day <= LAST:
        raise ValueError(f"{day} is not one of the test's days")
    logging.disable(logging.WARNING)                                                        # the session says every hold for want of funds; they are counted here
    rows, bands, notes, old = [], [], [], ac.ReplayExchange
    try:
        D, rem, written = mas.load(day)
        if D is None:
            return day, rows, bands, "no data found: the books, the price file or a predictions file written in time"
        p = D.preds.drop_duplicates(["market_id", "selection_id"]).copy()
        new = [price.get((str(m), int(s))) for m, s in p[["market_id", "selection_id"]].itertuples(index=False)]
        if lost := sum(x is None and q > 1 for x, q in zip(new, p["predicted_bfsp"])):                         # (one the served file gave no price has none here either)
            notes.append(f"{lost} of {len(p)} priced runners are not in run {FROM_RUN}'s file and keep the served price")
        p["predicted_bfsp"] = [q if x is None else x for x, q in zip(new, p["predicted_bfsp"])]
        D.preds, memo = p, {}
        t0 = max(ac.session_start(D, "win"), pd.Timestamp(written).to_pydatetime())                            # no order before the day's prices were written
        t_end = (data_b.uk_time(day, data_b.RULE["trade_until"]).to_pydatetime() + timedelta(minutes=3)).astimezone(timezone.utc)
        ac.set_plan_cfg(ac.make_cfg(**{**data_b.RULE, "clv_bar": 0.0, "clv_draws": DRAWS}), reset=True)          # one plan a race a minute for every arm; each holds its own bar
        ac.ReplayExchange = mas.LevelExchange
        for a in ARMS:
            try:
                b, acc = one_arm(D, a, t0, t_end, rem, memo)
                r, z = money(b, day, HELD_SHARES if a == "base" else ())
                rows.append({"day": day, "arm": a, "error": "", **r, **acc})
                bands += [(a, *x) for x in z]
            except Exception as e:  # noqa: BLE001
                rows.append({"day": day, "arm": a, "error": f"{type(e).__name__}: {e}"[:200].replace("\n", " ")})
                notes.append(f"{a} failed\n{traceback.format_exc(limit=6)}")
        return day, rows, bands, "\n".join(notes)
    except Exception:  # noqa: BLE001
        return day, [], [], traceback.format_exc(limit=6)
    finally:
        ac.ReplayExchange = old
        ac.set_plan_cfg(ac.make_cfg(), reset=True)                                                              # and the day's plans let go


# ---------------------------------------------------------------------------------------------- the parts
def held_files(where, artifact, name, parts) -> pd.DataFrame:
    """<name>_<part>.csv of every part, put together: from a run's artifacts (a number; the newest of a job run twice) or from a folder of them unzipped."""
    got: dict = {}
    if str(where).isdigit():
        for _, z in data_a._artifact_zips(int(where), artifact, ZIPS):
            for n in z.namelist():
                k = os.path.basename(n)
                if k not in got or z.getinfo(n).date_time > got[k][0].getinfo(got[k][1]).date_time:
                    got[k] = (z, n)
    else:
        for f in sorted(glob.glob(f"{where}/**/*.csv", recursive=True)):
            got.setdefault(os.path.basename(f), (None, f))
    want = [f"{name}_{k}.csv" for k in parts]
    if lack := [w for w in want if w not in got]:
        raise SystemExit(f"no data found: {', '.join(lack)} of {where}: nothing was read")
    read_one = lambda z, n: pd.read_csv(io.BytesIO(z.read(n)) if z else n, dtype={"market": str, "race_key": str}, keep_default_na=False, na_values=["", "nan"])  # noqa: E731
    return pd.concat([read_one(*got[w]) for w in want], ignore_index=True)


def earlier() -> tuple:
    """(the retrained price of every priced runner, that run's own GBP a day on it and on the price served from 26 December)."""
    d = held_files(FROM_RUN, "lab-candidate_replay", "candidate_replay", "abcd")
    b = held_files(FROM_RUN, "lab-candidate_replay", "candidate_bets", "abcd")
    n, days = len(d), sorted(d["day"].unique())
    if not d["day"].between(START, LAST).all() or not b["race_date"].between(START, LAST).all():
        raise SystemExit("a day outside 29 October to 21 December 2026: nothing was read")
    twice, thin = int(d.duplicated(["market", "sel"]).sum()), int((~(d["p_cand"] > 1)).sum())
    core.say(f"run {FROM_RUN}: {n:,} priced runners in, {n - twice - thin:,} out, {twice} twice, {thin} without the retrained price; {len(days)} days, {days[0]} to {days[-1]}; "
             f"{int((d['bsp'] > 1).sum()):,} of them ran")
    if len(days) != DAYS or twice or thin:
        raise SystemExit("not the 54 days whole: nothing was replayed")
    was = {a: sc.daily_series(sc.check_bets(b[b["id"] == a].drop(columns="id")), days=days)["pnl"] for a in ("cand", "memory")}
    return d[["day", "market", "sel", "p_cand"]], pd.DataFrame(was)


def run():
    lo.registered(TAG)                                                                      # refused without its line in the ledger, or once its result is there
    k, tic = os.environ["LAB_FOLD"], time.time()
    d, was = earlier()
    mine = [x for i, x in enumerate(sorted(d["day"].unique())) if i % len(PARTS) == PARTS.index(k)]
    d = d[d["day"].isin(mine)]
    jobs = {x: {(m, int(s)): float(p) for m, s, p in g[["market", "sel", "p_cand"]].itertuples(index=False)} for x, g in d.groupby("day")}
    core.say(f"part {k}: {len(mine)} days, {len(d):,} priced runners, {len(ARMS)} arms")
    os.environ["OMP_NUM_THREADS"] = "1"
    done, state, left = {}, {}, list(mine)                                                    # state: 0 whole, 1 an arm failed, 2 no base or one that does not repeat
    for go, workers in enumerate((3, 2, 2)):
        if not left or (go and time.time() - tic > 40 * 60):
            break
        if go:
            core.say(f"once more, {len(left)} days: {', '.join(left)}")
        with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1), mp_context=multiprocessing.get_context("spawn")) as ex:
            asked = {ex.submit(day_job, (x, jobs[x])): x for x in left}
            for f in as_completed(asked):
                day = asked[f]
                try:
                    _, rows, bands, note, said = f.result()
                except Exception as e:  # noqa: BLE001  a worker killed takes the pool with it: every day not yet in comes here, and is run again
                    rows, bands, note, said = [], [], f"{type(e).__name__}: {e}", "lost with its worker"
                base = [r["pnl"] for r in rows if r["arm"] == "base" and not r["error"]]
                gap = abs(base[0] - was.loc[day, "cand"]) if base else np.inf
                now = 2 if gap > 1 else 1 if any(r["error"] for r in rows) else 0
                if day not in done or now <= state[day]:
                    done[day], state[day] = (rows, bands), now
                    save(k, done, was)
                core.say(f"   {day}: {sum(not r['error'] for r in rows)} of {len(ARMS)} arms, " + ("no base" if not base else "the base repeats" if gap <= 1 else f"the base DOES NOT REPEAT: GBP{gap:.2f} off")
                         + f" [{(time.time() - tic) / 60:.0f} min]\n      {said}" + (f"\n!! {day}: {note}" if note else ""))
        some = [x for x in mine if state[x] == 1]
        left = [x for x in mine if state[x] == 2 or (x in some and len(some) <= 3)]             # an arm that fails on most days is a fault of the code, not of the night
    bad = [x for x in mine if state[x] == 2]
    core.say(f"{sum(bool(done[x][0]) for x in mine)} of {len(mine)} days written, {sum(bool(r['error']) for x in mine for r in done[x][0])} arm-days failed; no arm's money is printed here: read() joins the six parts")
    if bad:
        raise SystemExit(f"no base, or one that does not repeat, on {', '.join(bad)}: run this part again before the reading")          # a red job, so that it is seen; its files are up all the same


def save(k, done, was):
    """The part's two files, whole again after every day."""
    R = pd.DataFrame([r for x in sorted(done) for r in done[x][0]])
    if len(R):
        R.round(4).merge(was.rename(columns={"cand": "was", "memory": "was_memory"}), left_on="day", right_index=True, how="left").to_csv(core.out_dir() / f"plans_daily_{k}.csv", index=False)
        B = pd.DataFrame([z for x in sorted(done) for z in done[x][1]], columns=["arm", "side", "band", "fills", "risk", "gbp"])
        B.groupby(["arm", "side", "band"], as_index=False).sum().round(2).to_csv(core.out_dir() / f"plans_bands_{k}.csv", index=False)


# ---------------------------------------------------------------------------------------------- the reading, once
def boot(z) -> tuple:
    return tuple(round(float(v), 2) for v in sc.day_bootstrap(np.asarray(z, float), None, 10_000, 7, 0.90))


def corr(x, y) -> str:
    i = np.random.default_rng(7).integers(0, len(x), (10_000, len(x)))
    a, b = x.to_numpy(float)[i], y.to_numpy(float)[i]
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return f"{x.corr(y):+.2f} ({np.nanquantile(c, .05):+.2f} to {np.nanquantile(c, .95):+.2f})"


def read(where):
    lo.registered(TAG)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    d, v = (held_files(where, "lab-plans_recorded", n, PARTS) for n in ("plans_daily", "plans_bands"))
    days, failed = sorted(d["day"].unique()), d[d["error"].notna()].groupby("arm")["day"].agg(["size", "min"])
    short = d.groupby("arm")["day"].nunique().reindex(list(ARMS), fill_value=0)
    if len(days) != DAYS or days[0] < START or days[-1] > LAST or d.duplicated(["day", "arm"]).any() or short["base"] != DAYS or "base" in failed.index:
        raise SystemExit(f"{len(days)} of {DAYS} days, the base on {short['base']}, {int(d.duplicated(['day', 'arm']).sum())} rows twice: no reading. Run the short part again")
    on = [a for a in ARMS if short[a] == DAYS and a not in failed.index]
    print(f"{len(d):,} rows, {len(days)} days {days[0]} to {days[-1]}, {len(on)} of {len(ARMS)} arms whole" + (f"; NOT READ, they failed: {failed.to_dict('index')}" if len(on) < len(ARMS) else ""))
    T = {c: d.pivot(index="day", columns="arm", values=c)[on].astype(float) for c in d.columns if c not in ("day", "arm", "error", "was", "was_memory")}
    base = d[d["arm"] == "base"].set_index("day").reindex(days)
    P, R = T["pnl"], T["back_stake"] + T["lay_risk"]
    off = (P["base"] - base["was"]).abs()
    same = bool(off.max() <= 1)
    lines = trials.parse(trials.LEDGER.read_text())[0]
    nt = trials.count_rules([x for x in lines if x.get("tag") != TAG], "horse_racing") + N_RULES
    dsr = lambda z: overfit.dsr_check(np.asarray(z, float), nt, None)["dsr"] or 0.0  # noqa: E731
    print(f"the base beside its own days of run {FROM_RUN} (GBP{base['was'].mean():+.2f} a day): largest difference GBP{off.max():.2f}: "
          f"{'IT REPEATS' if same else 'IT DOES NOT REPEAT, nothing below is as registered'}; the price served from 26 December, same plan, had GBP{base['was_memory'].mean():+.2f}; {nt:,} rules counted")
    print("\n1. EVERY ARM, GBP a day after 2%, closed at the SP after cuts. staked: the backs' stakes and the lays' liability; sd_order, worst_order: the close as the order Betfair takes (a lay "
          "for the back's\n   winnings, a back of the lay's stake); 2pct: every price 2% worse; limit: days the backs reached GBP4,000, lay_limit: the lays theirs; short: days an order was cut, refused or held for want of the GBP5,000")
    lack = (T["short_backs"] + T["held_backs"] + T["short_lays"]) > 0
    t = pd.DataFrame({"fills": T["fills"].mean(), "horses": T["horses"].mean(), "staked": R.mean(), "GBP": P.mean(), "per100": 100 * P.sum() / R.sum(), "exp%": 100 * T["expected"].sum() / T["stake"].sum(),
                      "got%": 100 * T["got"].sum() / T["stake"].sum(), "sd": P.std(ddof=1), "worst": P.min(), "losing": (P < 0).sum(), "2pct": T["pnl_2pct"].mean(), "order": T["pnl_order"].mean(), "sd_order": T["pnl_order"].std(ddof=1),
                      "worst_order": T["pnl_order"].min(), "expo_mean": T["peak"].mean(), "expo_max": T["peak"].max(), "limit": T["at_day_limit"].sum(), "lay_limit": T["at_lay_limit"].sum(), "short": lack.sum()}).reindex(on)
    print(t.round(2).to_string())
    print("\n2. LESS THE BASE, GBP a day (90% by resampling days); for the lays it decides nothing")
    O, W = T["pnl_order"], T["pnl_2pct"]
    up, late = {}, np.array(days) >= MODEL_FROM
    for a in on[1:]:
        x, eq = P[a] - P["base"], P[a] * R["base"].sum() / max(R[a].sum(), 1e-9) - P["base"]
        up[a], more = (boot(x), boot(eq), dsr(x), boot(O[a] - O["base"]), dsr(eq)), R[a].mean() - R["base"].mean()
        print(f"   {a}: as staked {up[a][0]}; at equal stakes {up[a][1]}; as staked with the close as the order Betfair takes {up[a][3]}; every price 2% worse {(W[a] - W['base']).mean():+.2f}; to 21 Nov {boot(x[~late])}, from 22 Nov {boot(x[late])}; ahead {int((x > 0).sum())} of {len(x)}; without the best 3 days "
              f"{np.sort(x)[:-3].mean():+.2f}; DSR {up[a][2]:.3f}, at equal stakes {up[a][4]:.3f}" + (f"; GBP{more:+,.0f} a day staked, GBP{100 * x.mean() / more:+.2f} for each GBP100 of the difference" if abs(more) > 50 else ""))
    print("\n3. THE LAYS on their own")
    own = {a: (boot(P[a]), dsr(P[a]), boot(O[a])) for a in LAY if a in on}
    for a, (iv, q, order) in own.items():
        print(f"   {a}: GBP a day {iv}, DSR {q:.3f}; with the close as the order Betfair takes {order}; every price 2% worse {W[a].mean():+.2f}; up on {int((P[a] > 0).sum())} of {len(P)}; correlation of its days with the base's {corr(P[a], P['base'])}; the sum of the two apart: sd "
              f"{(P[a] + P['base']).std(ddof=1):.1f} beside the base's {P['base'].std(ddof=1):.1f}; {int(T['collar'][a].sum())} orders refused by the kernel's 0.2 collar; at their GBP4,000 on {int(T['at_lay_limit'][a].sum())} days")
    if BOTH in on:
        q = T["short_backs"][BOTH] + T["held_backs"][BOTH], T["short_lays"][BOTH]
        print(f"   {BOTH}, one account: the backs GBP{T['pnl_backs'][BOTH].mean():+.2f}, the lays GBP{T['pnl_lays'][BOTH].mean():+.2f} a day" + (
            f"; the two arms apart add to GBP{(P['base'] + P['lay3']).mean():+.2f}, together GBP{P[BOTH].mean():+.2f}" if "lay3" in on else "") +
            f". The GBP5,000 bound on {int(lack[BOTH].sum())} of {len(P)} days: {int(q[0].sum())} backs refused or held, {int(q[1].sum())} lay orders cut or refused (one still wanted counts again each minute)")
    print("\n4. THE BASE'S BETS, a share of each left to the result (no rule, no verdict)")
    for n, z in (("none", P["base"]), *((f"{round(100 * f)}%", T[f"held{round(100 * f)}"]["base"]) for f in HELD_SHARES)):
        c = np.concatenate([[0.0], z.cumsum()])
        print(f"   {n:>4s} GBP a day {boot(z)}, sd {z.std(ddof=1):.0f}, worst day {z.min():+.0f}, losing days {int((z < 0).sum())}, deepest fall {(np.maximum.accumulate(c) - c).max():.0f}")
    g = v[v["arm"].isin(on)].groupby(["arm", "side", "band"])[["fills", "risk", "gbp"]].sum()
    print("\n5. BY THE PRICE TAKEN, before commission: GBP a day, then GBP a day at risk")
    for c in ("gbp", "risk"):
        print((g[c] / DAYS).unstack("band").reindex(columns=NAMES).reindex([a for a in on], level="arm").fillna(0.0).round(1).to_string())
    print()
    for a in list(ARMS)[1:]:
        if a not in on:
            word = "NOT READ: it failed"
        else:
            (iv, q, order), equal, dsr_eq = own[a] if a in LAY else (up[a][0], up[a][2], up[a][3]), up[a][1], up[a][4]
            good = iv[1] > 0 and q >= .95
            if good and a not in LAY and a != BOTH and not equal[1] > 0:
                word = "MORE MONEY, NOT A BETTER POUND: not a pass"
            elif good:
                word = "PASS" if order[1] > 0 else "PASS ON THE LOCKED CLOSE ONLY: not a pass"
            else:
                word = "FAIL" + (", though a better pound: it stakes less and makes more on each" if a in BACKS and equal[1] > 0 and dsr_eq >= .95 and R[a].sum() < R["base"].sum() else "")
        print(f"READING {a}: {word}" + ("" if same else " - NOT AS REGISTERED: the base does not repeat"))
    return T, up, own


if __name__ == "__main__" and len(sys.argv) > 1:
    read(sys.argv[1])
elif __name__ == "__main__":                                                                # a spawned worker imports this file again
    core.main(run)
