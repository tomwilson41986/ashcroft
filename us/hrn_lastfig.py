"""Each run's HRN speed figure as printed on the horse's NEXT card, with the time it became known (US review,
7 Dec 2026, section 2 item 2 and section 6 row 6; ledger us-hrn-backfig-1207, read once).

HRN prints a speed figure in the payouts table for the placed runners only. Every card, though, prints each
runner's last figure beside its name ('(87)': us.hrn_parse ``last_speed``). So run k's figure, also-rans included,
can be read off the horse's card for run k+1. This module re-parses the stored entry pages (s3
sources/us/hrn/morning_lines.sqlite, table pages, both kinds) and gives each run held in the results table:

  backfig          the figure the next card prints for the horse ('' -> NaN)
  available_from   fetched_at_utc of the page it was read from: the morning page of the next card where its body
                   is held, else the evening page. Nothing may use the figure before this time.
  next_*           the next card's track slug, date, race and page kind
  missing_reason   '' when a figure was read, else why not (MISSING)

The next card is the horse's next listing in the archive (entries table, any track, any page kind) dated after
run k, provided no later run is held in between; if the horse's next held event is a run whose card the archive
does not list, no card is used ('next run held without its card').

Two checks, read once under us-hrn-backfig-1207:
  morning vs evening  us/hrn_feed.py:97 keeps last_speed from morning pages only, saying the evening page prints
                      that race's figure. On every track-day whose morning AND evening page bodies are held, each
                      runner listed on both and scratch-marked on neither: is the printed '(last)' text the same?
                      Differences counted (a number against another number, or a number against a blank, either
                      way). Pass = 0 differences.
  placed match        runs placed with a printed figure (the payouts table) and a backfig: the share where the two
                      are equal. Pass >= 0.97.
Both must pass. Reported beside it, not judged: differences among scratch-marked runners, whether a differing
evening value equals that runner's figure in that day's payouts, the match by the payouts' preliminary '*' flag, and
missing reasons by count.

Read-only over the database (mode=ro); nothing is fetched from HRN. Derived files only: out/ and, with --s3,
s3 sources/us/hrn/derived/hrn_lastfig.parquet and hrn_lastfig_check.json.

    python -m us.hrn_lastfig --s3 --read --tag us-hrn-backfig-1207
    python -m us.hrn_lastfig --hrn-db local.sqlite --out out/lastfig      # a local run, no tag
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import tempfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us.hrn_parse import parse_html

TAG = "us-hrn-backfig-1207"
#: differences allowed, and the placed match in whole per cent, compared exactly (100 x equal >= 97 x runs)
PASS = {"morning_vs_evening_differences": 0, "placed_match_pct": 97}
DERIVED = "us/hrn/derived"
RUN = ["slug", "race_date", "race", "horse_norm"]
MISSING = ("no later card held", "next run held without its card", "next card's pages have no body",
           "horse not found on the next card's page", "next card prints no figure",
           "name twice on the next card's day")
OUT_COLUMNS = ["slug", "race_date", "race", "horse", "horse_norm", "finish", "placed", "printed_speed",
               "printed_preliminary", "backfig", "next_slug", "next_date", "next_race", "next_kind", "available_from",
               "missing_reason"]


def norm(name) -> str:
    import betfair_prices as bp
    return bp.normalise_horse(name)


def _connect(path: str):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _fig(v) -> float:
    s = str(v if v is not None else "").strip()
    return float(s) if re.fullmatch(r"\d+", s) else np.nan


# ------------------------------------------------------------------------------------------------------ the pages

def page_cards(html: str, slug: str, date: str, kind: str, fetched: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One stored page parsed again: (card rows with the printed '(last)' text, payouts rows with the figure and
    its preliminary flag)."""
    entries, results, _ = parse_html(html, slug, date)
    card = pd.DataFrame([{"slug": slug, "race_date": date, "kind": kind, "race": int(e["race"]), "horse": e["horse"],
                          "horse_norm": norm(e["horse"]), "last_text": str(e["last_speed"]),
                          "scratched": bool(e["scratched"]), "fetched_at_utc": fetched} for e in entries],
                        columns=["slug", "race_date", "kind", "race", "horse", "horse_norm", "last_text", "scratched",
                                 "fetched_at_utc"])
    pays = pd.DataFrame([{"slug": slug, "race_date": date, "race": int(r["race"]), "horse_norm": norm(r["horse"]),
                          "pay_speed": _fig(r["speed"]), "preliminary": bool(r["speed_preliminary"])}
                         for r in results if r["finish"] != "also-ran"],
                        columns=["slug", "race_date", "race", "horse_norm", "pay_speed", "preliminary"])
    return card, pays


def read_pages(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    con = _connect(db_path)
    cards, pays = [], []
    rep = {"pages": 0, "pages_without_a_body": 0, "pages_unreadable": 0, "pages_parsed": 0}
    try:
        for slug, day, kind, fetched, body in con.execute(
                "select slug, race_date, kind, fetched_at_utc, body_zlib from pages"):
            rep["pages"] += 1
            if not body:
                rep["pages_without_a_body"] += 1
                continue
            try:
                html = zlib.decompress(body).decode("utf-8", "replace")
            except zlib.error:
                rep["pages_unreadable"] += 1
                continue
            rep["pages_parsed"] += 1
            c, p = page_cards(html, slug, day, kind, fetched)
            cards.append(c)
            if kind == "evening":
                pays.append(p)
    finally:
        con.close()
    c0, p0 = page_cards("", "", "", "", "")
    return (pd.concat(cards, ignore_index=True) if cards else c0,
            pd.concat(pays, ignore_index=True) if pays else p0, rep)


def read_tables(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The results table (the runs) and the entries table's listings (every card the archive lists, body or not)."""
    con = _connect(db_path)
    try:
        res = pd.read_sql_query("select slug, race_date, race, finish, horse, speed from results", con)
        lst = pd.read_sql_query("select distinct slug, race_date, race, horse from entries", con)
    finally:
        con.close()
    return res, lst


# ------------------------------------------------------------------------------------------------ the back figure

def backfill(res: pd.DataFrame, listings: pd.DataFrame, cards: pd.DataFrame, pays: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row a run held in the results table, with the figure its next card prints (see the module doc)."""
    r = res.copy()
    rep: dict = {"runs_in": int(len(r))}
    r["race"] = pd.to_numeric(r["race"], errors="coerce")
    r["horse_norm"] = r["horse"].map(norm)
    blank = (r["horse_norm"] == "") | r["race"].isna()
    r = r[~blank].copy()
    r["race"] = r["race"].astype(int)
    dup = r.duplicated(RUN, keep="first")
    r = r[~dup].copy()
    rep["dropped"] = {"no horse name or race": int(blank.sum()), "the name twice in one race": int(dup.sum())}
    r["placed"] = r["finish"].astype(str) != "also-ran"
    r["printed_speed"] = r["speed"].map(_fig)
    p = pays.drop_duplicates(RUN)[RUN + ["preliminary"]].rename(columns={"preliminary": "printed_preliminary"})
    r = r.merge(p, on=RUN, how="left")

    lst = listings.copy()
    lst["horse_norm"] = lst["horse"].map(norm)
    lst = lst[lst["horse_norm"] != ""]
    # the horse's events: runs (results) and listings (cards), one per day; a day with two listings is ambiguous
    ev_run = r[["horse_norm", "race_date"]].drop_duplicates().assign(is_run=1)
    lst_day = lst.groupby(["horse_norm", "race_date"]).agg(n_list=("race", "size"), next_slug=("slug", "first"),
                                                           next_race=("race", "first")).reset_index()
    ev = ev_run.merge(lst_day, on=["horse_norm", "race_date"], how="outer")
    ev["is_run"] = ev["is_run"].fillna(0).astype(int)
    ev["n_list"] = ev["n_list"].fillna(0).astype(int)
    ev = ev.sort_values(["horse_norm", "race_date"], kind="mergesort")
    nxt = ev.groupby("horse_norm").shift(-1)
    ev["next_date"] = nxt["race_date"]
    ev["next_n_list"] = nxt["n_list"]
    ev["next_slug_"] = nxt["next_slug"]
    ev["next_race_"] = nxt["next_race"]
    r = r.merge(ev[["horse_norm", "race_date", "next_date", "next_n_list", "next_slug_", "next_race_"]],
                on=["horse_norm", "race_date"], how="left")
    r = r.rename(columns={"next_slug_": "next_slug", "next_race_": "next_race"})

    # the next card's page: morning first where its body is held, else evening
    c = cards.copy()
    c["_o"] = (c["kind"] != "morning").astype(int)
    c = c.sort_values(["slug", "race_date", "race", "horse_norm", "_o"], kind="mergesort")
    body_days = set(zip(c["slug"], c["race_date"]))
    c1 = c.drop_duplicates(["slug", "race_date", "race", "horse_norm"])[
        ["slug", "race_date", "race", "horse_norm", "kind", "last_text", "fetched_at_utc"]].rename(
        columns={"slug": "next_slug", "race_date": "next_date", "race": "next_race", "kind": "next_kind"})
    r["next_race"] = pd.to_numeric(r["next_race"], errors="coerce")
    c1["next_race"] = pd.to_numeric(c1["next_race"], errors="coerce")
    n = len(r)
    r = r.merge(c1, on=["next_slug", "next_date", "next_race", "horse_norm"], how="left")
    assert len(r) == n, "the next-card join changed the row count"
    r["backfig"] = r["last_text"].map(_fig)
    r["available_from"] = r["fetched_at_utc"]

    has_body = [(s, d) in body_days for s, d in zip(r["next_slug"], r["next_date"])]
    reason = np.select(
        [r["next_date"].isna(),
         r["next_n_list"].fillna(0) == 0,
         r["next_n_list"].fillna(0) > 1,
         ~pd.Series(has_body, index=r.index),
         r["next_kind"].isna(),
         r["backfig"].isna()],
        [MISSING[0], MISSING[1], MISSING[5], MISSING[2], MISSING[3], MISSING[4]], default="")
    r["missing_reason"] = reason
    gone = r["missing_reason"] != ""
    r.loc[gone, ["backfig"]] = np.nan
    r.loc[gone, "available_from"] = None
    r["next_race"] = r["next_race"].astype("Int64")
    out = r[OUT_COLUMNS].sort_values(RUN, kind="mergesort").reset_index(drop=True)
    rep["runs_out"] = int(len(out))
    rep["rows_in_minus_out_equals_dropped"] = rep["runs_in"] - len(out) == sum(rep["dropped"].values())
    rep["with_a_backfig"] = int(out["backfig"].notna().sum())
    rep["with_a_backfig_also_rans"] = int((out["backfig"].notna() & ~out["placed"]).sum())
    rep["also_rans"] = int((~out["placed"]).sum())
    rep["missing_reason"] = {k: int(v) for k, v in out["missing_reason"].replace("", "(none: figure read)")
                             .value_counts().items()}
    rep["available_from_after_the_run_day"] = int((out["available_from"].dropna().str[:10]
                                                   > out.loc[out["available_from"].notna(), "race_date"]).sum())
    rep["dates"] = [str(out["race_date"].min()), str(out["race_date"].max())] if len(out) else None
    rep["duplicates_on_the_key"] = int(out.duplicated(RUN).sum())
    return out, rep


def placed_match(out: pd.DataFrame) -> dict:
    m = out[out["placed"] & out["printed_speed"].notna() & out["backfig"].notna()]
    eq = m["printed_speed"] == m["backfig"]
    by = {}
    for flag, g in m.groupby(m["printed_preliminary"].map({True: "preliminary", False: "final"}).fillna("no body")):
        by[str(flag)] = {"runs": int(len(g)), "equal": int((g["printed_speed"] == g["backfig"]).sum())}
    return {"placed_with_both": int(len(m)), "equal": int(eq.sum()),
            "rate": round(float(eq.mean()), 4) if len(m) else None,
            "by_preliminary_flag_not_judged": by,
            "placed_with_a_printed_figure": int((out["placed"] & out["printed_speed"].notna()).sum())}


# ----------------------------------------------------------------------------------------- morning against evening

def morning_vs_evening(cards: pd.DataFrame, pays: pd.DataFrame) -> dict:
    """Track-days with both page bodies: the '(last)' text of each runner on both pages."""
    k = ["slug", "race_date", "race", "horse_norm"]
    c = cards[cards["horse_norm"] != ""].drop_duplicates(k + ["kind"])
    m = c[c["kind"] == "morning"]
    e = c[c["kind"] == "evening"]
    days = set(zip(m["slug"], m["race_date"])) & set(zip(e["slug"], e["race_date"]))
    if not days:
        return {"track_days_both": 0, "runners_on_both": 0, "differences": None,
                "verdict": "no data found: no track-day with both page bodies"}
    j = m.merge(e, on=k, suffixes=("_m", "_e"))
    j = j[[(s, d) in days for s, d in zip(j["slug"], j["race_date"])]]
    j = j.merge(pays.drop_duplicates(k)[k + ["pay_speed"]], on=k, how="left")
    scr = j["scratched_m"] | j["scratched_e"]
    diff = j["last_text_m"].astype(str) != j["last_text_e"].astype(str)
    live = j[~scr]
    d = live[diff[~scr]]
    both_num = (d["last_text_m"] != "") & (d["last_text_e"] != "")
    ev_is_today = d["last_text_e"].map(_fig) == d["pay_speed"]
    return {"track_days_both": len(days), "track_days": sorted(f"{a}|{b}" for a, b in days),
            "runners_on_both": int(len(j)), "runners_on_both_not_scratch_marked": int(len(live)),
            "differences": int(len(d)),
            "differences_two_numbers": int(both_num.sum()),
            "differences_morning_blank_evening_number": int(((d["last_text_m"] == "") & (d["last_text_e"] != "")).sum()),
            "differences_morning_number_evening_blank": int(((d["last_text_m"] != "") & (d["last_text_e"] == "")).sum()),
            "of_differences_evening_equals_that_days_payout_figure": int(ev_is_today.sum()),
            "not_judged_scratch_marked_runners": int(scr.sum()),
            "not_judged_scratch_marked_differences": int((diff & scr).sum()),
            "identical_not_scratch_marked": int(len(live) - len(d))}


# ------------------------------------------------------------------------------------------------------------ CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hrn-db", help="a local HRN feed database in place of the S3 copy")
    ap.add_argument("--out", default="out/hrn_checks")
    ap.add_argument("--s3", action="store_true", help=f"also write the derived files to s3 sources/{DERIVED}/")
    ap.add_argument("--read", action="store_true", help="the registered read: needs --tag and its ledger line")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--ledger", default=str(Path(__file__).resolve().parents[1] / "reports" / "research_ledger.jsonl"))
    a = ap.parse_args(argv)
    rep: dict = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "check": "next-card figure",
                 "tag": a.tag if a.read else None, "trials": 0}
    if a.read:
        from us.finish_order_check import guard_read
        guard_read(a.tag, a.ledger)
    db = a.hrn_db
    if not db:
        from us.hrn_census import fetch
        db = tempfile.mkstemp(suffix=".sqlite")[1]
        size = fetch(db)
        if size is None:
            rep["verdict"] = "no data found: no HRN database in S3"
            print(json.dumps(rep, indent=1))
            return 1
        rep["hrn_s3_object_bytes"] = size
    cards, pays, prep = read_pages(db)
    rep["pages"] = prep
    res, listings = read_tables(db)
    out, brep = backfill(res, listings, cards, pays)
    rep["backfig"] = brep
    rep["morning_vs_evening"] = mve = morning_vs_evening(cards, pays)
    rep["placed_match"] = pm = placed_match(out)
    if mve.get("differences") is None or pm["rate"] is None:
        rep["verdict"] = "no data found: " + ("no track-day held both ways" if mve.get("differences") is None
                                              else "no placed run with both figures")
    else:
        ok = (mve["differences"] == PASS["morning_vs_evening_differences"]
              and 100 * pm["equal"] >= PASS["placed_match_pct"] * pm["placed_with_both"])
        rep["verdict"] = "pass" if ok else "fail"
    rep["pass_rule"] = "morning-vs-evening differences = 0 on every track-day held both ways AND placed match >= 0.97"
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    out.to_parquet(o / "hrn_lastfig.parquet", index=False)
    (o / "hrn_lastfig_check.json").write_text(json.dumps(rep, indent=1, default=str))
    if a.s3:
        from sources.common import Store
        st = Store()
        st.put_parquet(f"{DERIVED}/hrn_lastfig.parquet", out)
        st.put(f"{DERIVED}/hrn_lastfig_check.json", json.dumps(rep, indent=1, default=str).encode())
        rep["written"] = [st.where(f"{DERIVED}/hrn_lastfig.parquet"), st.where(f"{DERIVED}/hrn_lastfig_check.json")]
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
