"""The line-up trader's paper test, at the recorded Betfair books (reports/preregistration_football_lineup_trader.md).

racing² football research, 30 Nov 2026 (the owner: "register the line-up trader paper test"). Registered as
``football-lineup-trader-1130`` in reports/research_ledger.jsonl before its first score. Nothing reaches Betfair.

For each match ``football.lineup_watch`` saw confirmed by Sportmonks:

1. **The surprise.** Each side's confirmed eleven against the eleven the market could expect: Sportmonks' last
   predicted eleven (the last unconfirmed record with 11 starters a side) where it has one, else each player's share
   of the side's starts in its previous five matches (API-Football's history). Players are rated by goals plus-minus
   (``football.player_ratings.fit_gpm``, matches before the month) and matched from Sportmonks to API-Football by
   team (the day's fixtures, paired by kick-off and names) and name (first initial and surname, else surname alone
   when unique in the squad); an unmatched player is the average (0). Surprise = (home confirmed - home baseline)
   - (away confirmed - away baseline), goal difference a 90 minutes.
2. **The trade.** At the first recorded book at least ``DELAY_MIN`` after the confirmed flag first showed, the side
   the surprise favours is backed when |surprise| > the cell's threshold, at the best back price; it is laid at the
   last recorded book before the off, at the best lay price, for the same stake times the back price (the greened
   ratio, back / lay - 1); 2% commission on a market's net gain.
3. **Cells:** |surprise| > 0.2 (the headline) and > 0.1.
4. **Reading:** once, at 300 headline trades or on 31 Mar 2027, whichever first. A pass needs: the headline's mean
   return per trade above zero with its 95% interval (resampled by match day) above zero; both halves (odd and even
   ISO weeks) above zero; the deflated Sharpe of its daily returns at least 0.95 with every football rule in the
   ledger counted. Until the reading only the counts and the descriptive correlations are shown (``gate:
   running``): no return is reported.

    python -m research.open_close.football_lineup_trial --out-json out/football_lineup_trial.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import sys
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TAG = "football-lineup-trader-1130"
START = date(2026, 12, 1)
READ_BY = date(2027, 3, 31)
READ_AT_TRADES = 300
DELAY_MIN = 1.0
CELLS = {"surprise over 0.2": 0.2, "surprise over 0.1": 0.1}
HEADLINE = "surprise over 0.2"
COMMISSION = 0.02
N_PREV = 5


# ---------------------------------------------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------------------------------------------

def _ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", s)


def name_keys(name: str) -> tuple[str, str]:
    """(first initial, surname) from 'Bruno Fernandes' or 'B. Fernandes'; ('', name) for a one-word name."""
    parts = _ascii(name).split()
    if not parts:
        return "", ""
    if len(parts) == 1:
        return "", parts[0]
    return parts[0][0], parts[-1]


def map_players(sm: list[dict], squad: pd.DataFrame) -> dict:
    """Sportmonks starters -> API-Football player ids, within one team (``squad``: apif_player_id, player)."""
    if squad.empty:
        return {}
    keys = squad.drop_duplicates("apif_player_id").assign(k=lambda d: d["player"].map(name_keys))
    by_full = keys.groupby("k")["apif_player_id"].apply(list).to_dict()
    by_sur = keys.assign(s=keys["k"].map(lambda k: k[1])).groupby("s")["apif_player_id"].apply(list).to_dict()
    out = {}
    for p in sm:
        ini, sur = name_keys(p.get("name"))
        c = by_full.get((ini, sur)) or []
        if len(c) != 1:
            c = by_sur.get(sur) or []
        if len(c) == 1:
            out[p["player_id"]] = int(c[0])
    return out


# ---------------------------------------------------------------------------------------------------------------
# the watch's records -> one row a confirmed match
# ---------------------------------------------------------------------------------------------------------------

def watch_records(store, days: list[str]) -> pd.DataFrame:
    rows = []
    for d in days:
        raw = store.get(f"sportmonks/lineup_watch/{d}.jsonl.gz")
        if raw:
            rows += [json.loads(x) for x in gzip.decompress(raw).decode().splitlines() if x.strip()]
    return pd.DataFrame(rows)


def confirmed_matches(rec: pd.DataFrame) -> list[dict]:
    """Per match: the confirmed eleven, the time the flag first showed, and the last predicted eleven before it."""
    out = []
    if rec.empty:
        return out
    for fid, g in rec.sort_values("polled_utc").groupby("fixture_id"):
        conf = g[g["confirmed"] == True]                       # noqa: E712 (a flag that may be None)
        if conf.empty:
            continue
        c = conf.iloc[0]
        before = g[(g["polled_utc"] < c["polled_utc"]) & (g["confirmed"] != True)]   # noqa: E712
        pred = None
        for r in list(before.itertuples(index=False))[::-1]:
            teams = pd.Series([p["team_id"] for p in r.starters]).value_counts()
            if len(teams) == 2 and (teams >= 11).all():
                pred = r.starters
                break
        out.append({"fixture_id": int(fid), "kickoff": int(c["kickoff"]), "league": c["league"], "home": c["home"],
                    "away": c["away"], "home_id": c["home_id"], "away_id": c["away_id"],
                    "confirmed_utc": c["polled_utc"], "confirmed_min": c["minutes_before_ko"],
                    "confirmed_xi": conf.iloc[-1]["starters"], "predicted_xi": pred})
    return out


# ---------------------------------------------------------------------------------------------------------------
# the surprise
# ---------------------------------------------------------------------------------------------------------------

def api_fixtures(store, days: list[str]) -> pd.DataFrame:
    from football.team_news import _docs, fixtures
    parts = [fixtures(_docs(store, "day_fixtures", d)) for d in days]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True).drop_duplicates("apif_fixture_id") if parts else pd.DataFrame()


def pair_fixture(m: dict, af: pd.DataFrame):
    """The API-Football fixture of a Sportmonks match: kick-off within 10 minutes and both names alike."""
    from football.reference import pair_event
    if af.empty:
        return None
    ko = pd.Timestamp(m["kickoff"], unit="s", tz="UTC")
    c = af[(af["kickoff_utc"] - ko).abs() <= pd.Timedelta(minutes=10)].reset_index(drop=True)
    if c.empty:
        return None
    j, _ = pair_event(m["home"], m["away"], [(i, h, a) for i, h, a in zip(c.index, c["home"], c["away"])], "", "sportmonks")
    return c.iloc[j] if j is not None else None


def side_rating(xi: list[dict], team_sm: int, idmap: dict, ratings: dict) -> tuple[float, int, int]:
    """Summed rating of one side's starters; (rating, starters, matched to API-Football)."""
    ps = [p for p in xi if p["team_id"] == team_sm]
    got = [idmap.get(p["player_id"]) for p in ps]
    return float(sum(ratings.get(g, 0.0) for g in got if g is not None)), len(ps), sum(g is not None for g in got)


def expected_rating(hist: pd.DataFrame, team_af: int, before: pd.Timestamp, ratings: dict) -> float | None:
    g = hist[(hist["apif_team_id"] == team_af) & (hist["date"] < before)]
    fids = g.drop_duplicates("apif_fixture_id").sort_values("date")["apif_fixture_id"].tail(N_PREV)
    if len(fids) < 3:
        return None
    st = g[g["apif_fixture_id"].isin(fids) & (g["role"] == "starter")]
    share = st.groupby("apif_player_id").size() / len(fids)
    return float(sum(ratings.get(p, 0.0) * w for p, w in share.items()))


def surprises(store, matches: list[dict], days: list[str]) -> pd.DataFrame:
    from research.open_close.football_lineup_release import gpm_ratings
    if not matches:
        return pd.DataFrame()
    month = pd.Timestamp(min(days)).replace(day=1)
    ratings, hp, hdates = gpm_ratings(store, month)
    hist = hp[hp["apif_player_id"].notna()].merge(hdates[["apif_fixture_id", "date"]], on="apif_fixture_id")
    hist["apif_player_id"] = hist["apif_player_id"].astype("int64")
    af = api_fixtures(store, days)
    rows = []
    for m in matches:
        f = pair_fixture(m, af)
        ko = pd.Timestamp(m["kickoff"], unit="s", tz="UTC").tz_convert(None)
        rec = {k: m[k] for k in ("fixture_id", "league", "home", "away", "confirmed_utc", "confirmed_min")}
        rec["kickoff_utc"] = str(pd.Timestamp(m["kickoff"], unit="s", tz="UTC"))
        if f is None:
            rows.append({**rec, "status": "no API-Football fixture paired"})
            continue
        val, matched, total = {}, 0, 0
        for side, sm_team, af_team in (("home", m["home_id"], f["home_id"]), ("away", m["away_id"], f["away_id"])):
            squad = hist[(hist["apif_team_id"] == int(af_team)) & (hist["date"] < ko)].sort_values("date") \
                .groupby("apif_player_id").tail(1).sort_values("date").tail(60)[["apif_player_id", "player"]]
            idmap = map_players([p for p in m["confirmed_xi"] + (m["predicted_xi"] or []) if p["team_id"] == sm_team],
                                squad)
            conf, n, k = side_rating(m["confirmed_xi"], sm_team, idmap, ratings)
            total, matched = total + n, matched + k
            if m["predicted_xi"]:
                base, _, _ = side_rating(m["predicted_xi"], sm_team, idmap, ratings)
                src = "sportmonks predicted"
            else:
                base = expected_rating(hist, int(af_team), ko, ratings)
                src = "api-football expected"
            val[side] = None if base is None else conf - base
            rec[f"{side}_baseline"] = src
        rec["players_matched_share"] = round(matched / total, 3) if total else None
        rec["apif_fixture_id"] = int(f["apif_fixture_id"])
        if val["home"] is None or val["away"] is None:
            rows.append({**rec, "status": "too few earlier matches for a baseline"})
            continue
        rows.append({**rec, "status": "ok", "surprise": round(val["home"] - val["away"], 4)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# the trade at the recorded books
# ---------------------------------------------------------------------------------------------------------------

def link_books(store, s: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    from research.open_close.football_feed_coverage import link
    from research.open_close.football_lineup_release import books_for, price_series
    ok = s[s.get("status", pd.Series(dtype=str)) == "ok"] if len(s) else s
    if ok.empty:
        return pd.DataFrame()
    m, b = books_for(store, days)
    if m.empty:
        return pd.DataFrame()
    mk = m.drop_duplicates("market_id").copy()
    mk["kickoff"] = pd.to_datetime(mk["market_start_utc"], utc=True, errors="coerce")
    parts = mk["event_name"].astype(str).str.split(" v ", n=1, regex=False)
    mk["ev_home"], mk["ev_away"] = parts.str[0].str.strip(), parts.str[1].str.strip()
    fx = ok.rename(columns={"fixture_id": "sm_fixture_id"}).assign(
        apif_fixture_id=ok["fixture_id"], kickoff_utc=pd.to_datetime(ok["kickoff_utc"], utc=True), status="NS",
        apif_league_id=0, league_country="", apif_season=0)
    j = link(mk.dropna(subset=["kickoff"]), fx[["apif_fixture_id", "kickoff_utc", "home", "away", "status",
                                                "apif_league_id", "league", "league_country", "apif_season"]])
    j = j.dropna(subset=["apif_fixture_id"]).rename(columns={"apif_fixture_id": "fixture_id"})
    j["fixture_id"] = j["fixture_id"].astype("int64")
    ps = price_series(m, b)
    ps = ps[ps["inplay"] == 0]
    out = []
    for r in j.merge(ok, on="fixture_id").itertuples(index=False):
        p = ps[ps["market_id"] == r.market_id]
        t_c = pd.Timestamp(r.confirmed_utc)
        t_c = t_c.tz_localize("UTC") if t_c.tzinfo is None else t_c
        pre, ent = p[p["t"] < t_c], p[p["t"] >= t_c + pd.Timedelta(minutes=DELAY_MIN)]
        if ent.empty:
            continue
        e, c = ent.iloc[0], p.iloc[-1]
        if c["t"] <= e["t"]:
            continue
        out.append({"fixture_id": r.fixture_id, "market_id": r.market_id, "day": str(t_c.date()),
                    "surprise": r.surprise, "pre_lr": pre.iloc[-1]["lr"] if len(pre) else np.nan, "entry_lr": e["lr"],
                    "close_lr": c["lr"], "entry_wait_min": (e["t"] - t_c).total_seconds() / 60,
                    "back_h": e["back1_h"], "back_a": e["back1_a"], "lay_close_h": c["lay1_h"],
                    "lay_close_a": c["lay1_a"]})
    return pd.DataFrame(out)


def trade_returns(d: pd.DataFrame, threshold: float) -> pd.DataFrame:
    sel = d[d["surprise"].abs() > threshold].copy()
    if sel.empty:
        return sel.assign(ret=[])
    home = sel["surprise"] > 0
    r = np.where(home, sel["back_h"] / sel["lay_close_h"] - 1, sel["back_a"] / sel["lay_close_a"] - 1)
    sel["ret"] = np.where(r > 0, r * (1 - COMMISSION), r)
    sel["side"] = np.where(home, "home", "away")
    return sel


def reading(t: pd.DataFrame, n_rules) -> dict:
    """The registered reading (made once): mean, 95% interval by day, halves, deflated Sharpe."""
    from research.overfit import dsr_check
    rng = np.random.default_rng(0)
    days = t["day"].unique()
    means = []
    for _ in range(2000):
        pick = rng.choice(days, size=len(days), replace=True)
        means.append(pd.concat([t[t["day"] == d] for d in pick])["ret"].mean())
    wk = pd.to_datetime(t["day"]).dt.isocalendar().week.to_numpy() % 2
    daily = t.groupby("day")["ret"].mean()
    dsr = dsr_check(daily.to_numpy(), n_rules or 1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    halves = [float(t.loc[wk == k, "ret"].mean()) if (wk == k).any() else None for k in (1, 0)]
    ok = (t["ret"].mean() > 0 and lo > 0 and all(h is not None and h > 0 for h in halves) and dsr.get("passed"))
    return {"trades": int(len(t)), "days": int(len(days)), "mean": round(float(t["ret"].mean()), 4),
            "lo95": round(float(lo), 4), "hi95": round(float(hi), 4), "odd_weeks": halves[0], "even_weeks": halves[1],
            "dsr": dsr, "pass": bool(ok)}


def run(store, today: date | None = None) -> dict:
    from research.open_close.football_strategy_100 import rules_counted
    today = today or date.today()
    res = {"tag": TAG, "prereg": "reports/preregistration_football_lineup_trader.md", "start": str(START),
           "read_by": str(READ_BY), "read_at_trades": READ_AT_TRADES, "cells": CELLS, "headline": HEADLINE,
           "note": "paper; nothing reaches Betfair"}
    if today < START:
        res["status"] = "not started"
        return res
    days = [(START + timedelta(days=i)).isoformat() for i in range((min(today, READ_BY) - START).days + 1)]
    rec = watch_records(store, days)
    matches = confirmed_matches(rec)
    res.update({"days": [days[0], days[-1]], "matches_recorded": int(rec["fixture_id"].nunique()) if len(rec) else 0,
                "confirmed": len(matches), "with_predicted_eleven": sum(m["predicted_xi"] is not None for m in matches)})
    s = surprises(store, matches, days)
    if len(s):
        res["surprise_status"] = s["status"].value_counts().to_dict()
        ok = s[s["status"] == "ok"]
        if len(ok):
            res["players_matched_share_median"] = float(ok["players_matched_share"].median())
            res["confirmed_minutes_before_ko"] = {q: round(float(ok["confirmed_min"].quantile(q)), 1)
                                                  for q in (0.1, 0.5, 0.9)}
    d = link_books(store, s, days)
    res["with_books"] = int(len(d))
    if len(d) >= 10:
        res["corr_surprise_with"] = {
            "move_pre_to_close": round(float(np.corrcoef(d["surprise"], d["close_lr"] - d["pre_lr"])[0, 1]), 4)
            if d["pre_lr"].notna().sum() >= 10 else None,
            "move_entry_to_close": round(float(np.corrcoef(d["surprise"], d["close_lr"] - d["entry_lr"])[0, 1]), 4)}
        res["median_entry_wait_min"] = round(float(d["entry_wait_min"].median()), 1)
    trades = {k: trade_returns(d, v) if len(d) else pd.DataFrame() for k, v in CELLS.items()}
    res["trades"] = {k: int(len(v)) for k, v in trades.items()}
    head = trades[HEADLINE]
    due = len(head) >= READ_AT_TRADES or today >= READ_BY
    if not due:
        res["gate"] = "running"
        res["note_reading"] = f"no return is reported before {READ_AT_TRADES} headline trades or {READ_BY}"
        return res
    n_rules = rules_counted()
    res["gate"] = "read"
    res["n_rules"] = n_rules
    res["reading"] = {k: reading(v, n_rules) for k, v in trades.items() if len(v)}
    res["pass"] = bool(res["reading"].get(HEADLINE, {}).get("pass"))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store
    res = run(Store())
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
