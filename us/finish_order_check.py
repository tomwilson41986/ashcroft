"""Is HRN's also-ran line printed in finishing order? Checked against DRF's results (US review, 7 Dec 2026, section 2
item 1 and section 6 row 5; ledger us-hrn-order-check-1207, read once).

us/form_history.py treats the 'Also rans:' line of an HRN entries-results page as unordered (every also-ran at the
middle of the unplaced positions), because no stored check says the list is the finishing order. This module is
that check, on the races held by both sources:

  HRN  each stored evening page body (s3 sources/us/hrn/morning_lines.sqlite, table pages) is parsed again with
       us.hrn_parse.parse_html; the payouts table and then the also-rans line give every listed starter an explicit
       ``pos_in_page`` (1, 2, ... in the order printed). Nothing is taken from the results table for the judged read.
  DRF  usracingresultsdb data/drf_results.sqlite (14 Jun - 14 Sep 2026): ``runners`` holds the first three home
       with finish_position, ``also_rans`` the rest with list_order, which that schema documents as "order of finish
       after the top three". A DRF also-ran's position is the race's highest finish_position + list_order.

Join: race date, canonical track code (HRN slug -> us.hrn_parse.SLUG2CODE; DRF track_id, upper case), race number;
then horses by normalised name (betfair_prices.normalise_horse) within the race. A race with a name twice on either
side, or with more than one DRF card (day_evening) for the key, is set aside and counted.

The registered measures, over COMPARABLE races (joined, and an also-ran on both sides):
  races      the share whose every HRN starter is found by name in DRF, the two name sets are equal, and every
             starter's pos_in_page equals its DRF position;
  positions  over HRN also-ran rows found by name in the DRF race: the share whose pos_in_page equals the DRF
             position. Rows not found are counted beside it, not in it.
Pass (us-hrn-order-check-1207): races >= 0.98 AND positions >= 0.99. No comparable race: "no data found", not a pass.

Reported beside it, not judged: misses by track; by the race's eased and disqualification words (HRN page
text outside the entries table, payouts table and also-rans line: DRF's feed carries no such flag); the placed
rows' agreement; two controls on the order itself (the share of comparable races whose also-ran list is in
alphabetical order, and in program-number order from the same page's entries table: a list sorted either way
would agree between the sources without being the finish); and the same comparison from the results table's
row order for races whose page has no body.

What it cannot show: DRF's also-ran order is itself a list order. Both sources may copy one upstream chart, so
agreement says HRN prints what DRF prints, and the controls say neither is sorted by name or program; it does not
prove a third source's finishing order.

Read-only over both databases (opened mode=ro). Writes derived files only: out/ and, with --s3,
s3 sources/us/hrn/derived/finish_order_rows.parquet and finish_order_check.json. Nothing is fetched from HRN or DRF.

    python -m us.finish_order_check --drf-db drfdb/data/drf_results.sqlite --s3 --read --tag us-hrn-order-check-1207
    python -m us.finish_order_check --hrn-db local.sqlite --drf-db drf.sqlite --out out/order   # a local run, no tag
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

import pandas as pd

from us.hrn_parse import SLUG2CODE, parse_html

TAG = "us-hrn-order-check-1207"
#: the pass rule in whole per cent, compared exactly (100 x hits >= bar x count): no rounded rate decides it
PASS_PCT = {"races": 98, "positions": 99}
DERIVED = "us/hrn/derived"                     # under the Store's sources/ prefix
KEY = ["track", "race_date", "race"]
EASED_RE = re.compile(r"\beased\b", re.I)
DQ_RE = re.compile(r"\bdisqualif\w*|\bDQ\b", re.I)


def norm(name) -> str:
    import betfair_prices as bp
    return bp.normalise_horse(name)


def canon(code) -> str:
    return str(code or "").strip().upper()


def _connect(path: str):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


# --------------------------------------------------------------------------------------------------------- HRN side

def _race_flags(html: str) -> dict[int, dict]:
    """{race: {eased, dq}} from each race chunk's text outside its entries table, payouts table and also-rans line
    (a horse's name is never read as a flag)."""
    from bs4 import BeautifulSoup
    out = {}
    for ch in html.split('<a class="race-header"')[1:]:
        soup = BeautifulSoup('<a class="race-header"' + ch, "html.parser")
        m = re.search(r"Race # (\d+)", soup.find("a", class_="race-header").get_text(" ", strip=True))
        if not m:
            continue
        for t in soup.find_all("table", class_=["table-entries", "table-payouts"]):
            t.decompose()
        for t in soup.find_all("div", class_="race-also-rans"):
            t.decompose()
        text = soup.get_text(" ", strip=True)
        out[int(m.group(1))] = {"eased": bool(EASED_RE.search(text)), "dq": bool(DQ_RE.search(text))}
    return out


def page_order(html: str, slug: str, date: str) -> pd.DataFrame:
    """One row a listed starter of one evening page: track, race_date, race, horse, horse_norm, section ('placed' or
    'also_ran'), pos_in_page (the order printed: the payouts table, then the also-rans line), program (from the
    page's entries table, by name; '' when not found) and the race's eased and dq words."""
    entries, results, _ = parse_html(html, slug, date)
    flags = _race_flags(html)
    prog = {}
    for e in entries:
        prog.setdefault((int(e["race"]), norm(e["horse"])), str(e["program"] or ""))
    rows, pos = [], {}
    for r in results:
        race = int(r["race"])
        pos[race] = pos.get(race, 0) + 1
        hn = norm(r["horse"])
        f = flags.get(race, {"eased": False, "dq": False})
        rows.append({"track": canon(SLUG2CODE.get(slug, slug.upper())), "slug": slug, "race_date": date, "race": race,
                     "horse": r["horse"], "horse_norm": hn,
                     "section": "also_ran" if r["finish"] == "also-ran" else "placed", "pos_in_page": pos[race],
                     "program": prog.get((race, hn), ""), "eased": f["eased"], "dq": f["dq"]})
    return pd.DataFrame(rows, columns=["track", "slug", "race_date", "race", "horse", "horse_norm", "section",
                                       "pos_in_page", "program", "eased", "dq"])


def hrn_orders(db_path: str, dates: tuple[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Every evening page with a body, parsed again (``dates``: only pages dated inside, both ends included)."""
    con = _connect(db_path)
    rep = {"evening_pages": 0, "evening_pages_without_a_body": 0, "evening_pages_unreadable": 0,
           "evening_pages_parsed": 0}
    parts = []
    try:
        q = "select slug, race_date, body_zlib from pages where kind = 'evening'"
        args: tuple = ()
        if dates:
            q += " and race_date between ? and ?"
            args = dates
        for slug, day, body in con.execute(q, args):
            rep["evening_pages"] += 1
            if not body:
                rep["evening_pages_without_a_body"] += 1
                continue
            try:
                html = zlib.decompress(body).decode("utf-8", "replace")
            except zlib.error:
                rep["evening_pages_unreadable"] += 1
                continue
            rep["evening_pages_parsed"] += 1
            parts.append(page_order(html, slug, day))
    finally:
        con.close()
    out = pd.concat(parts, ignore_index=True) if parts else page_order("", "", "")
    rep["rows"] = int(len(out))
    return out, rep


def hrn_rowid_orders(db_path: str, skip: set, dates: tuple[str, str] | None = None) -> pd.DataFrame:
    """The results table in row order (the order us.hrn_feed.store inserted the parsed page), for the track-days in
    no ``skip`` (slug, date) pair: the descriptive read for pages without a body. Not the registered measure."""
    con = _connect(db_path)
    try:
        q = "select rowid, slug, race_date, race, finish, horse from results"
        args: tuple = ()
        if dates:
            q += " where race_date between ? and ?"
            args = dates
        r = pd.read_sql_query(q + " order by rowid", con, params=args)
    finally:
        con.close()
    r = r[~(r["slug"].astype(str) + "|" + r["race_date"].astype(str)).isin({f"{a}|{b}" for a, b in skip})].copy()
    r["race"] = pd.to_numeric(r["race"], errors="coerce").astype("Int64")
    r = r.dropna(subset=["race"])
    r["track"] = r["slug"].map(lambda s: canon(SLUG2CODE.get(s, str(s).upper())))
    r["horse_norm"] = r["horse"].map(norm)
    r["section"] = (r["finish"] == "also-ran").map({True: "also_ran", False: "placed"})
    r["pos_in_page"] = r.groupby(["slug", "race_date", "race"]).cumcount() + 1
    r["program"], r["eased"], r["dq"] = "", False, False
    return r[["track", "slug", "race_date", "race", "horse", "horse_norm", "section", "pos_in_page", "program",
              "eased", "dq"]].astype({"race": int})


# --------------------------------------------------------------------------------------------------------- DRF side

def drf_orders(db_path: str) -> pd.DataFrame:
    """One row a DRF starter: track, race_date, race, day_evening, horse, horse_norm, section, drf_pos."""
    con = _connect(db_path)
    try:
        run = pd.read_sql_query(
            "select ra.id race_id, ra.track_id, ra.race_date, ra.race_number, ra.day_evening, "
            "ru.finish_position pos, ru.horse_name from runners ru join races ra on ra.id = ru.race_id", con)
        ar = pd.read_sql_query(
            "select ra.id race_id, ra.track_id, ra.race_date, ra.race_number, ra.day_evening, "
            "a.list_order, a.horse_name from also_rans a join races ra on ra.id = a.race_id", con)
    finally:
        con.close()
    top = run.groupby("race_id")["pos"].max()
    ar["pos"] = ar["race_id"].map(top).fillna(0).astype(int) + ar["list_order"].astype(int)
    run["section"], ar["section"] = "placed", "also_ran"
    d = pd.concat([run, ar[run.columns]], ignore_index=True)
    d["track"] = d["track_id"].map(canon)
    d["horse_norm"] = d["horse_name"].map(norm)
    d = d.rename(columns={"race_number": "race", "horse_name": "horse", "pos": "drf_pos"})
    d["race"] = d["race"].astype(int)
    d["drf_pos"] = d["drf_pos"].astype(int)
    return d[["track", "race_date", "race", "day_evening", "race_id", "horse", "horse_norm", "section", "drf_pos"]]


# --------------------------------------------------------------------------------------------------- the compare

def _sorted(names: list[str]) -> bool:
    return len(names) >= 2 and names == sorted(names)


def _program_sorted(progs: list[str]) -> bool | None:
    nums = []
    for p in progs:
        m = re.match(r"^(\d+)([A-Za-z]?)$", str(p))
        if not m:
            return None
        nums.append((int(m.group(1)), m.group(2)))
    return len(nums) >= 2 and nums == sorted(nums)


def compare(h: pd.DataFrame, d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """HRN page order against DRF positions. Returns (race table, row table, report)."""
    rep: dict = {"hrn_races": int(h.drop_duplicates(KEY).shape[0]), "drf_races": int(d.drop_duplicates(KEY).shape[0])}
    # DRF: a key with two cards (day and evening) is ambiguous
    cards = d.groupby(KEY)["race_id"].nunique()
    two = set(cards[cards > 1].index)
    hk = set(map(tuple, h[KEY].drop_duplicates().itertuples(index=False, name=None)))
    dk = set(map(tuple, d[KEY].drop_duplicates().itertuples(index=False, name=None)))
    joined = sorted(hk & dk)
    rep["races_on_both"] = len(joined)
    rep["hrn_tracks_not_in_drf"] = sorted(set(h["track"]) - set(d["track"]))
    hdup = h.duplicated(KEY + ["horse_norm"], keep=False) | (h["horse_norm"] == "")
    ddup = d.duplicated(KEY + ["horse_norm"], keep=False) | (d["horse_norm"] == "")
    bad_h = set(map(tuple, h.loc[hdup, KEY].drop_duplicates().itertuples(index=False, name=None)))
    bad_d = set(map(tuple, d.loc[ddup, KEY].drop_duplicates().itertuples(index=False, name=None)))
    hg = {k: g for k, g in h.groupby(KEY)}
    dg = {k: g for k, g in d.groupby(KEY)}
    races, rows = [], []
    aside = {"two DRF cards for the key": 0, "a name twice or blank on the HRN page": 0,
             "a name twice or blank in DRF": 0, "no also-ran on the HRN page": 0, "no also-ran in DRF": 0}
    for k in joined:
        if k in two:
            aside["two DRF cards for the key"] += 1
            continue
        if k in bad_h:
            aside["a name twice or blank on the HRN page"] += 1
            continue
        if k in bad_d:
            aside["a name twice or blank in DRF"] += 1
            continue
        hr, dr = hg[k].sort_values("pos_in_page"), dg[k]
        if not (hr["section"] == "also_ran").any():
            aside["no also-ran on the HRN page"] += 1
            continue
        if not (dr["section"] == "also_ran").any():
            aside["no also-ran in DRF"] += 1
            continue
        dpos = dict(zip(dr["horse_norm"], dr["drf_pos"]))
        n_found = n_equal = ar_found = ar_equal = ar_rows = pl_found = pl_equal = 0
        for r in hr.itertuples(index=False):
            p = dpos.get(r.horse_norm)
            found = p is not None
            equal = found and int(p) == int(r.pos_in_page)
            n_found += found
            n_equal += equal
            if r.section == "also_ran":
                ar_rows += 1
                ar_found += found
                ar_equal += equal
            else:
                pl_found += found
                pl_equal += equal
            rows.append({"track": k[0], "race_date": k[1], "race": k[2], "horse": r.horse, "horse_norm": r.horse_norm,
                         "section": r.section, "pos_in_page": int(r.pos_in_page),
                         "drf_pos": int(p) if found else None, "found_in_drf": found, "equal": bool(equal)})
        ar_names = hr.loc[hr["section"] == "also_ran", "horse_norm"].tolist()
        ar_prog = hr.loc[hr["section"] == "also_ran", "program"].tolist()
        d_ar = dr[dr["section"] == "also_ran"].sort_values("drf_pos")["horse_norm"].tolist()
        full = (set(hr["horse_norm"]) == set(dr["horse_norm"])) and n_equal == len(hr)
        races.append({"track": k[0], "race_date": k[1], "race": k[2], "hrn_starters": int(len(hr)),
                      "drf_starters": int(len(dr)), "hrn_also_rans": ar_rows,
                      "drf_also_rans": int((dr["section"] == "also_ran").sum()),
                      "names_equal": set(hr["horse_norm"]) == set(dr["horse_norm"]),
                      "also_ran_found": ar_found, "also_ran_equal": ar_equal,
                      "placed_found": pl_found, "placed_equal": pl_equal, "full_match": bool(full),
                      "eased": bool(hr["eased"].any()), "dq": bool(hr["dq"].any()),
                      "hrn_also_rans_alphabetical": _sorted(ar_names), "drf_also_rans_alphabetical": _sorted(d_ar),
                      "hrn_also_rans_program_order": _program_sorted(ar_prog) if all(ar_prog) else None})
    rep["set_aside"] = aside
    rt = pd.DataFrame(races)
    rw = pd.DataFrame(rows)
    rep.update(summarise(rt))
    return rt, rw, rep


def _rate(a, b):
    return round(float(a) / float(b), 4) if b else None


def summarise(rt: pd.DataFrame) -> dict:
    if rt.empty:
        return {"comparable_races": 0, "verdict": "no data found: no race held by both HRN and DRF with an also-ran "
                                                  "on both sides"}
    n = len(rt)
    found, equal = int(rt["also_ran_found"].sum()), int(rt["also_ran_equal"].sum())
    races_rate, pos_rate = _rate(rt["full_match"].sum(), n), _rate(equal, found)
    full = int(rt["full_match"].sum())
    passed = found > 0 and 100 * full >= PASS_PCT["races"] * n and 100 * equal >= PASS_PCT["positions"] * found

    def by(col):
        g = rt.groupby(col)
        t = pd.DataFrame({"races": g.size(), "full_match": g["full_match"].sum(),
                          "also_ran_found": g["also_ran_found"].sum(), "also_ran_equal": g["also_ran_equal"].sum()})
        t["races_missed"] = t["races"] - t["full_match"]
        t["positions_missed"] = t["also_ran_found"] - t["also_ran_equal"]
        t["races_rate"] = [_rate(a, b) for a, b in zip(t["full_match"], t["races"])]
        t["positions_rate"] = [_rate(a, b) for a, b in zip(t["also_ran_equal"], t["also_ran_found"])]
        return {str(k): {c: (v if isinstance(v, float) or v is None else int(v)) for c, v in row.items()}
                for k, row in t.sort_values("races", ascending=False).iterrows()}

    prog = rt["hrn_also_rans_program_order"].dropna()
    multi = rt[rt["hrn_also_rans"] >= 2]
    return {
        "comparable_races": int(n), "dates": [str(rt["race_date"].min()), str(rt["race_date"].max())],
        "tracks": int(rt["track"].nunique()),
        "races_full_match": int(rt["full_match"].sum()), "races_rate": races_rate,
        "races_with_equal_name_sets": int(rt["names_equal"].sum()),
        "also_ran_rows": int(rt["hrn_also_rans"].sum()), "also_ran_found_in_drf": found,
        "also_ran_not_found_in_drf": int(rt["hrn_also_rans"].sum()) - found,
        "also_ran_positions_equal": equal, "positions_rate": pos_rate,
        "placed_found": int(rt["placed_found"].sum()), "placed_equal": int(rt["placed_equal"].sum()),
        "pass_rule": f"races >= {PASS_PCT['races']}% and positions >= {PASS_PCT['positions']}%",
        "verdict": "pass" if passed else "fail",
        "misses_by_track": by("track"),
        "misses_by_eased": by("eased"), "misses_by_dq": by("dq"),
        "controls_on_races_with_two_or_more_also_rans": {
            "races": int(len(multi)),
            "hrn_list_alphabetical": int(multi["hrn_also_rans_alphabetical"].sum()),
            "drf_list_alphabetical": int(multi["drf_also_rans_alphabetical"].sum()),
            "hrn_list_in_program_order": int(multi["hrn_also_rans_program_order"].fillna(False).astype(bool).sum()),
            "races_with_a_program_for_every_also_ran": int(multi["hrn_also_rans_program_order"].notna().sum())},
        "races_with_a_program_for_every_also_ran_all": int(len(prog)),
    }


# ------------------------------------------------------------------------------------------------------------ CLI

def guard_read(tag: str, ledger: str) -> dict:
    """The registration, or SystemExit: not registered, or the result already in the ledger (read once)."""
    from us.benter import read_guard, registration
    read_guard()
    reg, results = registration(tag, ledger)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{tag}: the ledger already holds its result: a registered read is read once")
    return reg


def drf_window(db_path: str) -> tuple[str, str] | None:
    con = _connect(db_path)
    try:
        a, b = con.execute("select min(race_date), max(race_date) from races").fetchone()
    finally:
        con.close()
    return (a, b) if a and b else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hrn-db", help="a local HRN feed database in place of the S3 copy")
    ap.add_argument("--drf-db", required=True, help="usracingresultsdb data/drf_results.sqlite")
    ap.add_argument("--out", default="out/hrn_checks")
    ap.add_argument("--s3", action="store_true", help=f"also write the derived files to s3 sources/{DERIVED}/")
    ap.add_argument("--read", action="store_true", help="the registered read: needs --tag and its ledger line")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--ledger", default=str(Path(__file__).resolve().parents[1] / "reports" / "research_ledger.jsonl"))
    a = ap.parse_args(argv)
    rep: dict = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "check": "finish order",
                 "tag": a.tag if a.read else None, "trials": 0}
    if a.read:
        guard_read(a.tag, a.ledger)
    if not Path(a.drf_db).exists():
        rep["verdict"] = f"no data found: DRF database {a.drf_db} is not on this machine; nothing was read"
        print(json.dumps(rep, indent=1))
        return 1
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
    window = drf_window(a.drf_db)
    rep["drf_window"] = list(window) if window else None
    d = drf_orders(a.drf_db)
    h, hrep = hrn_orders(db, window)
    rep["hrn_pages"] = hrep
    rep["drf_rows"] = int(len(d))
    races, rows, crep = compare(h, d)
    rep.update(crep)
    # descriptive, not judged: the same compare from the results table's row order, track-days with no page body
    have = set(map(tuple, h[["slug", "race_date"]].drop_duplicates().itertuples(index=False, name=None)))
    rid = hrn_rowid_orders(db, have, window)
    _, _, rrep = compare(rid, d)
    rep["not_judged_results_table_row_order_for_pages_without_a_body"] = {
        k: rrep.get(k) for k in ("races_on_both", "comparable_races", "races_full_match", "races_rate",
                                 "also_ran_found_in_drf", "also_ran_positions_equal", "positions_rate")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    races.to_csv(out / "finish_order_races.csv", index=False)
    rows.to_parquet(out / "finish_order_rows.parquet", index=False)
    (out / "finish_order_check.json").write_text(json.dumps(rep, indent=1, default=str))
    if a.s3:
        from sources.common import Store
        st = Store()
        st.put_parquet(f"{DERIVED}/finish_order_rows.parquet", rows)
        st.put(f"{DERIVED}/finish_order_check.json", json.dumps(rep, indent=1, default=str).encode())
        rep["written"] = [st.where(f"{DERIVED}/finish_order_rows.parquet"), st.where(f"{DERIVED}/finish_order_check.json")]
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
