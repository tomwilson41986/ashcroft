"""How our US contest picks would have done on Betfair: win, place, back-to-lay and lay, all at the BSP.

The owner, 2 Dec 2026: "run a backtest, how would our picks have done so far - Win Bets, Place Bets, Back to Lay,
Lays". The picks are us/picks/contest_picks.csv (exported from winchell_ea_ratings contests/: entry 1, entry 2, the
model line and the pace line as played, after scratches; HRN's ranked picks 1-4 as the baseline). Each is joined to
Betfair's US price files (s3://$CAPTURE_BUCKET/betfair_prices_raw/dwbfpricesusawin/usaplace<DDMMYYYY>.csv) on the
meeting date, track, race number and program number (cloth), with the name checked.

Per GBP1, after commission (us.config.COMMISSION_US, 2%: the account's rate, confirmed 10 Dec 2026, run
48525682868; the first run, ledger us-picks-bsp-1202, used 2% too; the earlier unconfirmed 5% is shown beside it), charged bet by bet in the tables by line:

    win       back GBP1 at the win BSP
    place     back GBP1 at the place BSP (Betfair's own place terms; WIN_LOSE in the place file)
    lay       lay GBP1 (backer's stake) at the win BSP: +1 when it loses, -(BSP-1) when it wins
    b2l_f     back GBP1 at the win BSP, a lay resting in running at L = 1 + (BSP-1) f, matched when IPMIN < L
              (ledger edge-inplay-offsets-1002's rule); matched, the lay is sized to green up: BSP/L - 1 either way;
              unmatched, the back stands

Two of our picks often run in one race, and Betfair charges commission on a market's net winnings, so the P&L of
the lines the bettor plays (entry 1 and entry 2, one bet a horse) is also settled market by market and day by day
(us/settle.py): ``our_lines_win_market_net``.

IPMIN is the shortest price traded in running, so "matched" assumes our lay was first in the queue there: an upper
bound. Read-only on Betfair (no key, no login); writes nothing to S3.

    python -m us.backtest_picks                 # S3 in, JSON report on stdout
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us import config, settle

log = logging.getLogger(__name__)

COMMISSION = config.COMMISSION_US
OUR_LINES = ("entry1", "entry2")                # the lines the bettor plays (us/power_picks.py: B and D)
FRACTIONS = (0.3, 0.5, 0.7)
PICKS = Path(__file__).with_name("picks") / "contest_picks.csv"
#: our track codes -> a word in Betfair's meeting name (Parx is 'Philadelphia' there)
TRACKS = {"PRX": "philadelphia", "MNR": "mountaineer", "MVR": "mahoning", "TAM": "tampa", "CD": "churchill",
          "DMR": "del mar", "BEL": "belmont", "AQU": "aqueduct", "GP": "gulfstream", "TP": "turfway"}
EXTRA = ["IPMIN", "IPMAX"]


def read_file(s3, bucket: str, key: str) -> pd.DataFrame | None:
    from au.data import KEEP
    try:
        raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    if not text.strip():
        return None
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    df.columns = [c.strip().upper() for c in df.columns]
    cols = KEEP + [c for c in EXTRA if c in df.columns]
    return df[cols].assign(FILE=key.rsplit("/", 1)[-1]) if all(c in df.columns for c in KEEP) else None


def prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw rows -> one row a runner: us.data.build_targets plus IPMIN, joined back on (market, selection)."""
    from us.data import build_targets
    t, _ = build_targets(raw)
    t = t.drop(columns=[c for c in ("ipmin",) if c in t])      # us.data keeps it now; taken once, below
    ip = raw.assign(market_id=pd.to_numeric(raw["EVENT_ID"], errors="coerce").astype("Int64"),
                    selection_id=pd.to_numeric(raw["SELECTION_ID"], errors="coerce").astype("Int64"),
                    ipmin=pd.to_numeric(raw.get("IPMIN"), errors="coerce"))
    ip = ip.drop_duplicates(["market_id", "selection_id"])[["market_id", "selection_id", "ipmin"]]
    return t.merge(ip, on=["market_id", "selection_id"], how="left")


def cloth_key(x) -> str:
    """'1A' -> '1a', '01' -> '1', 4.0 -> '4'."""
    s = str(x or "").strip().lower()
    s = re.sub(r"\.0$", "", s)
    return s.lstrip("0") or s


def name_key(x) -> str:
    return re.sub(r"[^a-z0-9]", "", str(x or "").lower())


def join(picks: pd.DataFrame, win: pd.DataFrame, place: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    win = win.copy()
    win["track_l"] = win["track"].str.lower()
    win["cloth_k"] = win["cloth"].map(cloth_key)
    win["race_no"] = pd.to_numeric(win["race_no"], errors="coerce")
    rep: dict = {"picks_in": int(len(picks))}
    out = []
    why = {"track not in the price files that day": 0, "race not found": 0, "program not found": 0,
           "name disagrees": 0}
    for p in picks.itertuples(index=False):
        word = TRACKS.get(p.track)
        day = win[(win["meeting_date"] == p.date) & win["track_l"].str.contains(word or "^$", regex=False)]
        if not word or day.empty:
            why["track not in the price files that day"] += 1
            continue
        race = day[day["race_no"] == int(p.race)]
        if race.empty:
            why["race not found"] += 1
            continue
        a = name_key(p.horse)                            # our names can be cut short ('Campaign Mi'): a prefix
        hit = race[race["horse"].map(name_key).str.startswith(a)] if a else race.iloc[:0]
        if len(hit) != 1:                               # the program number, if the name finds no one horse
            hit = race[race["cloth_k"] == cloth_key(p.program)]
            if len(hit) != 1:
                why["program not found"] += 1
                continue
            b = name_key(hit.iloc[0]["horse"])
            if not (a and b and (b.startswith(a[:8]) or a.startswith(b[:8]))):
                why["name disagrees"] += 1
                continue
        h = hit.iloc[0]
        out.append({**p._asdict(), "bf_horse": h["horse"], "bf_track": h["track"], "market_id": h["market_id"],
                    "off_uk": h["off_uk"], "horse_norm": h["horse_norm"], "bsp": h["bsp"], "won": h["won"],
                    "ipmin": h["ipmin"], "pp_vol": h["pp_vol"]})
    j = pd.DataFrame(out)
    rep["unmatched"] = why
    seen = win[win["meeting_date"].isin(set(picks["date"]))]
    rep["betfair_tracks_by_date"] = {d: sorted(g["track"].unique().tolist()) for d, g in seen.groupby("meeting_date")}
    rep["betfair_name_examples"] = seen["horse"].head(8).tolist()
    rep["matched"] = int(len(j))
    if j.empty:
        return j, rep
    pl = place[["track", "off_uk", "horse_norm", "bsp", "won"]].rename(columns={"bsp": "place_bsp", "won": "placed"})
    pl = pl.drop_duplicates(["track", "off_uk", "horse_norm"])
    j = j.merge(pl, left_on=["bf_track", "off_uk", "horse_norm"], right_on=["track", "off_uk", "horse_norm"],
                how="left", suffixes=("", "_pl")).drop(columns=["track_pl"], errors="ignore")
    rep["no_win_bsp"] = int((~(j["bsp"] > 1)).sum())
    rep["no_place_market"] = int(j["place_bsp"].isna().sum())
    rep["dates_matched"] = [str(j["date"].min()), str(j["date"].max())]
    return j, rep


def returns(j: pd.DataFrame, c: float = COMMISSION) -> pd.DataFrame:
    j = j[j["bsp"] > 1].copy()
    b, w = j["bsp"], j["won"] == 1
    j["win"] = np.where(w, (b - 1) * (1 - c), -1.0)
    has_pl = j["place_bsp"] > 1
    j["place"] = np.where(~has_pl, np.nan, np.where(j["placed"] == 1, (j["place_bsp"] - 1) * (1 - c), -1.0))
    j["lay"] = np.where(w, -(b - 1), 1 - c)
    for f in FRACTIONS:
        L = 1 + (b - 1) * f
        hit = (j["ipmin"] > 1) & (j["ipmin"] < L)
        j[f"b2l_{f}_matched"] = hit
        j[f"b2l_{f}"] = np.where(hit, (b / L - 1) * (1 - c), j["win"])
    return j


def our_lines_market_net(r: pd.DataFrame, c: float = COMMISSION) -> dict:
    """The win backs of the lines the bettor plays, GBP1 a horse at the BSP, one bet a horse a race (a horse both
    lines pick is one bet, as in the bettor's picks file), commission on each market's net winnings: the totals and
    the P&L by day."""
    o = r[r["line"].isin(OUR_LINES) & (r["bsp"] > 1) & r["won"].isin([0, 1])]
    o = o.drop_duplicates(["market_id", "horse_norm"])
    bets = settle.backs(o, "bsp", 1.0, day_col="date")
    days = settle.by_day(bets, c)
    return {"lines": list(OUR_LINES), **settle.summary(bets, c),
            "by_day": [{"day": str(x.day), "markets": int(x.markets), "bets": int(x.bets), "gross": round(float(x.gross), 2),
                        "commission": round(float(x.commission), 2), "net": round(float(x.net), 2)}
                       for x in days.itertuples()]}


def summarise(r: pd.DataFrame) -> dict:
    cols = ["win", "place", "lay"] + [f"b2l_{f}" for f in FRACTIONS]

    def one(g: pd.DataFrame) -> dict:
        d = {"bets": int(len(g)), "days": int(g["date"].nunique()), "winners": int((g["won"] == 1).sum()),
             "placed": int((g["placed"] == 1).sum()), "place_markets": int(g["place"].notna().sum()),
             "median_bsp": round(float(g["bsp"].median()), 2)}
        for k in cols:
            v = g[k].dropna()
            d[k] = {"pl": round(float(v.sum()), 2), "roi": round(float(v.mean()), 4) if len(v) else None}
        for f in FRACTIONS:
            d[f"b2l_{f}"]["matched"] = int(g[f"b2l_{f}_matched"].sum())
        return d

    return {"by_line": {k: one(g) for k, g in r.groupby("line")},
            "by_line_track": {f"{a} {b}": one(g) for (a, b), g in r.groupby(["line", "track"])},
            "by_line_day": {f"{a} {b}": {k: round(float(g[k].sum()), 2) for k in ("win", "place", "lay", "b2l_0.5")}
                            for (a, b), g in r.groupby(["line", "date"])}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--picks", default=str(PICKS))
    ap.add_argument("--out", help="also write the per-bet rows here (CSV)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import betfair_prices as bp
    from sources.common import Store
    from us.data import s3_client
    picks = pd.read_csv(args.picks, dtype={"program": str})
    store = Store()
    s3 = s3_client()
    days = sorted({date.fromisoformat(d) + timedelta(days=k) for d in picks["date"].unique() for k in (0, 1)})
    frames = {"usawin": [], "usaplace": []}
    files = {"read": [], "missing": []}
    for m in frames:
        for d in days:
            key = f"{bp.S3_PREFIX}/dwbfprices{m}{d:%d%m%Y}.csv"
            df = read_file(s3, store.bucket, key)
            name = key.rsplit("/", 1)[-1]
            if df is None:
                files["missing"].append(name)
            else:
                files["read"].append(f"{name} {len(df)} rows")
            if df is not None:
                frames[m].append(df)
    win = prices(pd.concat(frames["usawin"], ignore_index=True))
    raw_pl = pd.concat(frames["usaplace"], ignore_index=True) if frames["usaplace"] else None
    if raw_pl is not None and raw_pl.empty:
        raw_pl = None
    try:
        place = prices(raw_pl) if raw_pl is not None else win.iloc[:0]
        place_error = None
    except Exception as exc:                            # the place file read is reported, never fatal to the win side
        place, place_error = win.iloc[:0], f"{type(exc).__name__}: {exc}"
    j, rep = join(picks, win, place)
    report = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commission": COMMISSION,
              "files": files, "join": rep}
    if place_error:
        report["place_error"] = {"error": place_error[:300], "sample": raw_pl.head(3).to_dict("records")}
    if not j.empty:
        r = returns(j)
        w = r[r["won"] == 1]
        report["ipmin_check"] = {"winners": int(len(w)), "winners_ipmin_le_1_05": int((w["ipmin"] <= 1.05).sum()),
                                 "ipmin_missing": int((~(r["ipmin"] > 1)).sum())}
        report["results"] = summarise(r)
        report["our_lines_win_market_net"] = our_lines_market_net(r)
        for c in config.COMMISSIONS_SHOWN:
            if c != COMMISSION:                         # the earlier unconfirmed 5%, beside the working 2%
                report[f"commission_{int(round(c * 100))}pct_by_line"] = {
                    k: {s: round(float(g[s].sum()), 2) for s in ("win", "place", "lay", "b2l_0.5")}
                    for k, g in returns(j, c).groupby("line")}
        if args.out:
            r.to_csv(args.out, index=False)
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
