"""US form history from the HRN archive: one row a starter (US review, 4 Dec 2026, roadmap item 11).

The archive (us/hrn_feed.py's database, s3 sources/us/hrn/morning_lines.sqlite) holds, for each track-day page:

  results   the payouts table (the first four home, each with HRN's speed figure) and the 'also rans' line (the
            rest of the field: a name, no position, no figure);
  entries   the card: program, post, horse, sire, trainer, jockey, morning line;
  pages     the page itself, whose race headers carry distance, surface, class and purse (us/hrn_header.py).

``history`` joins the three into one row a starter: date, track, race, horse, finish, field size, speed figure,
trainer, jockey, sire, distance, surface, class. What the page does not print is left empty, never guessed:

  - an also-ran's finishing position is not printed. ``fin_share`` (the position as a share of the field, 1/field
    for the winner) is the middle of the unplaced positions for every also-ran of the race;
  - the speed figure is printed for the placed rows only (ledger us-hrn-census-1204: 91.2% of placed rows, no
    also-ran), so 'has a figure' also says 'was placed';
  - the field is the count of result rows of the race (placed and also-rans); a late scratch the evening page does
    not mark is not in the results and is not a starter.

The horse is its name (betfair_prices.normalise_horse: Betfair's US files carry no cloth number, so the name is also
the join). Two horses with one name would share a history; a name twice in one race's results is dropped and counted.

Nothing is written and nothing is fetched: the database is opened read-only. Pages are untrusted data: only the
text of the header elements is read (us.hrn_header.parse_headers), nothing is followed or executed.
"""

from __future__ import annotations

import sqlite3
import zlib

import numpy as np
import pandas as pd

KEY = ["slug", "race_date", "race"]
ANCHOR = '<a class="race-header"'
HEADER_COLUMNS = ["distance_m", "surface", "race_class", "claim_price_usd", "purse_usd"]
HISTORY_COLUMNS = KEY + ["horse", "horse_norm", "finish_pos", "placed", "field", "fin_share", "won", "speed",
                         "trainer", "jockey", "sire", *HEADER_COLUMNS]


def norm(name) -> str:
    import betfair_prices as bp
    return bp.normalise_horse(name)


def person(name) -> str:
    """A trainer's or jockey's name as a key: lower case, single spaces; '' when blank."""
    return " ".join(str(name or "").lower().split())


def _connect(db_path: str):
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def read_results(db_path: str) -> pd.DataFrame:
    con = _connect(db_path)
    try:
        return pd.read_sql_query("select slug, race_date, race, finish, program, horse, speed from results", con)
    finally:
        con.close()


def read_entries(db_path: str) -> pd.DataFrame:
    con = _connect(db_path)
    try:
        return pd.read_sql_query("select slug, race_date, kind, race, program, pp, horse, sire, trainer, jockey, "
                                 "scratched, also_eligible from entries", con)
    finally:
        con.close()


def trim(html: str) -> str:
    """A page cut down to its race headers: each race's chunk up to its first table. The header elements
    (distance, restrictions, purse) are printed before the entries table, so us.hrn_header.parse_headers reads the
    same rows from the cut page as from the whole one (tests/test_us_form.py), in a fraction of the time."""
    parts = str(html).split(ANCHOR)
    return "".join(ANCHOR + (c[:c.index("<table")] if "<table" in c else c) for c in parts[1:])


def read_headers(db_path: str) -> tuple[pd.DataFrame, dict]:
    """Every race header on every stored page with a body: one row a (track, day, race, page kind)."""
    from us.hrn_header import parse_headers
    con = _connect(db_path)
    rows, rep = [], {"pages": 0, "pages_without_a_body": 0, "pages_unreadable": 0, "pages_with_a_header": 0}
    try:
        for slug, day, kind, body in con.execute("select slug, race_date, kind, body_zlib from pages"):
            rep["pages"] += 1
            if not body:
                rep["pages_without_a_body"] += 1
                continue
            try:
                html = zlib.decompress(body).decode("utf-8", "replace")
            except zlib.error:
                rep["pages_unreadable"] += 1
                continue
            got = parse_headers(trim(html), slug, day)
            rep["pages_with_a_header"] += bool(got)
            for r in got:
                r["kind"] = kind
            rows += got
    finally:
        con.close()
    h = pd.DataFrame(rows, columns=KEY + ["kind", *HEADER_COLUMNS]) if rows else \
        pd.DataFrame(columns=KEY + ["kind", *HEADER_COLUMNS])
    rep["header_rows"] = int(len(h))
    return h, rep


def _one_a_race(headers: pd.DataFrame, prefer: str) -> pd.DataFrame:
    """One header a race: the ``prefer`` page kind's where both are held."""
    h = headers.copy()
    h["race"] = pd.to_numeric(h["race"], errors="coerce")
    h["_o"] = (h["kind"] != prefer).astype(int)
    h = h.sort_values(KEY + ["_o"], kind="mergesort").drop_duplicates(KEY)
    return h[KEY + HEADER_COLUMNS]


def card(entries: pd.DataFrame, prefer: str = "morning") -> pd.DataFrame:
    """The entries table (one row a runner a page kind) -> one row a runner a race, the ``prefer`` page first.
    Every listed runner is kept: scratch marks and also-eligibles included."""
    e = entries.copy()
    e["horse_norm"] = e["horse"].map(norm)
    e = e[e["horse_norm"] != ""]
    e["_o"] = (e["kind"] != prefer).astype(int)
    k = KEY + ["horse_norm"]
    e = e.sort_values(k + ["_o"], kind="mergesort").drop_duplicates(k)
    for c in ("trainer", "jockey"):
        e[c] = e[c].map(person)
    e["sire"] = e["sire"].fillna("").astype(str).str.strip()
    return e[k + ["horse", "program", "pp", "sire", "trainer", "jockey", "scratched", "also_eligible"]].reset_index(drop=True)


def today(entries: pd.DataFrame, headers: pd.DataFrame) -> pd.DataFrame:
    """The card with what its page header prints for the race (distance, surface, class): what is known before the
    race. The morning page is read first where both kinds are held."""
    c = card(entries, "morning")
    out = c.merge(_one_a_race(headers, "morning"), on=KEY, how="left")
    assert len(out) == len(c)
    return out


def history(results: pd.DataFrame, entries: pd.DataFrame, headers: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row a starter, and the accounting: rows in, rows dropped and why, nulls in the key fields, dates."""
    r = results.copy()
    rep: dict = {"result_rows_in": int(len(r))}
    r["race"] = pd.to_numeric(r["race"], errors="coerce")
    r["horse_norm"] = r["horse"].map(norm)
    r["finish_pos"] = pd.to_numeric(r["finish"], errors="coerce")
    blank = (r["horse_norm"] == "") | r["race"].isna() | r["race_date"].isna()
    r = r[~blank].copy()
    # a name twice in one race: the placed row is kept (it carries the position and the figure), the other dropped
    r["_o"] = r["finish_pos"].isna().astype(int)
    r = r.sort_values(KEY + ["horse_norm", "_o", "finish_pos"], kind="mergesort")
    dup = r.duplicated(KEY + ["horse_norm"])
    r = r[~dup].copy()
    rep["dropped"] = {"no horse name, race or date": int(blank.sum()), "the name twice in one race": int(dup.sum())}
    g = r.groupby(KEY)
    r["field"] = g["horse_norm"].transform("size").astype(float)
    n_placed = g["finish_pos"].transform("count").astype(float)
    r["placed"] = r["finish_pos"].notna()
    middle = (n_placed + 1.0 + r["field"]) / 2.0                  # the middle of the unplaced positions
    r["fin_share"] = np.where(r["placed"], r["finish_pos"], middle) / r["field"]
    r["won"] = (r["finish_pos"] == 1).astype(float)
    r["speed"] = pd.to_numeric(r["speed"].replace("", np.nan), errors="coerce")
    ran = card(entries, "evening")                                # the connections on the page after the race
    ran["race"] = pd.to_numeric(ran["race"], errors="coerce")
    n = len(r)
    r = r.merge(ran[KEY + ["horse_norm", "trainer", "jockey", "sire"]], on=KEY + ["horse_norm"], how="left")
    hd = _one_a_race(headers, "evening")                          # the surface the race was run on
    hd["race"] = pd.to_numeric(hd["race"], errors="coerce")
    r = r.merge(hd, on=KEY, how="left")
    assert len(r) == n, "a join changed the row count"
    for c in ("trainer", "jockey", "sire"):
        r[c] = r[c].fillna("")
    out = r[HISTORY_COLUMNS].sort_values(KEY + ["fin_share", "horse_norm"], kind="mergesort").reset_index(drop=True)
    rep["starters_out"] = int(len(out))
    rep["rows_in_minus_out_equals_dropped"] = rep["result_rows_in"] - len(out) == sum(rep["dropped"].values())
    rep["races"] = int(out.drop_duplicates(KEY).shape[0])
    rep["track_days"] = int(out.drop_duplicates(["slug", "race_date"]).shape[0])
    rep["tracks"] = int(out["slug"].nunique())
    rep["dates"] = [str(out["race_date"].min()), str(out["race_date"].max())] if len(out) else None
    rep["placed_rows"] = int(out["placed"].sum())
    rep["with"] = {"a speed figure": int(out["speed"].notna().sum()),
                   "a trainer": int((out["trainer"] != "").sum()), "a jockey": int((out["jockey"] != "").sum()),
                   "a sire": int((out["sire"] != "").sum()), "a distance": int(out["distance_m"].notna().sum()),
                   "a surface": int(out["surface"].notna().sum()), "a class": int(out["race_class"].notna().sum())}
    rep["horses"] = int(out["horse_norm"].nunique())
    rep["a_name_twice_on_one_day"] = int(out.duplicated(["horse_norm", "race_date"]).sum())
    return out, rep
