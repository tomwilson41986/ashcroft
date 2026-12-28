"""The canonical US starter table: one row a Betfair WIN runner, the spine every US feature block is built against.

US model plan of 7 Dec 2026 (reports/us_model_review_1207.md section 3, the UK-to-US map and the block table; batch 1
of the owner's 8 Dec request: "Full set of blocks and ensemble models for the US").

THE ROWS. sources/us/bsp_targets.parquet (us/data.py), passed through us/breed.py's thoroughbred filter (harness and
quarter-horse rows dropped, one canonical name a track; Betfair's own spelling kept as track_betfair). Nothing else
removes a row: a runner no other source holds keeps its row with those columns empty. The keys are Betfair's
(market_id, selection_id), unique by us/data.py's build.

THE JOINS (each counted in the census, by year):

  HRN      us/hrn_feed.py's database (s3 sources/us/hrn/morning_lines.sqlite). Joined on the race day, the track
           (us/hrn_track_map.csv on Betfair's own spelling), the race number and the normalised name: the morning
           line by us/hrn_join.py (its rules: printed lines only, a race with a blank line left empty); the card
           (program, post position, trainer, jockey, sire) and the race header (surface, distance, class, claim
           price, purse) by us/form_history.py's ``today`` (the morning page first, else the evening page); the
           result (position, speed figure) by its ``history``.
  US_Data  us/us_data.py's clean table. US_Data has no track and no race number, so the key is the day and the
           normalised name. usdata_horse_id is the name + birth year rule of us/us_data.py, taken from the horse's
           latest US_Data row dated STRICTLY BEFORE the meeting date (us/blocks_usdata.py's rule); the same-day
           row's id is kept apart (usdata_horse_id_same_day), post-off, since the file is a results file.
  DRF      usracingresultsdb data/drf_results.sqlite (14 Jun - 14 Sep 2026). Joined on the DRF track code
           (us/track_map.csv, Betfair's spelling -> code), the race day, the race number and the name. A key with
           two DRF cards (day and evening) is set aside and counted. DRF lists the first three home with their
           details and the rest as also-rans.

COLUMN_SPEC gives every column its source and an ``available_from`` rule:

  pre_off   known before the off on the race day (the card, the conditions, the identity of the horse);
  post_off  known only after the off (the BSP, the result, the money, the race as it was run).

A block reads a post_off column only from rows dated strictly before the row it builds for: us/feature_cache.py
hands a block the pre_off view of the day and the whole table only as history, and its leak_check scrambles every
post_off value on and after a day to prove it. ``check_spec`` refuses a column with no rule.

    python -m us.starters --store --out out/starters        # S3 in; sources/us/starters.parquet + census
    python -m us.starters --targets t.parquet --hrn-db h.sqlite --usdata clean.parquet --drf-db drf.sqlite --out out/

Read-only on every source; nothing reaches Betfair, HRN or DRF.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

STARTERS_KEY = "us/starters.parquet"
CENSUS_KEY = "us/starters_census.json"
KEYS = ["market_id", "selection_id"]
#: the columns no starter row may lack (the census counts their nulls; race_no may be empty where Betfair's market
#: name does not carry it)
KEY_FIELDS = ["market_id", "selection_id", "meeting_date", "track", "horse_norm"]
PRE, POST = "pre_off", "post_off"
RULES = (PRE, POST)


def _c(rule: str, source: str, note: str = "") -> dict:
    return {"available_from": rule, "source": source, "note": note}


_BF = "sources/us/bsp_targets.parquet (us/data.py)"
_HRN = "HRN sources/us/hrn/morning_lines.sqlite"
_UD = "US_Data sources/us/us_data/clean.parquet (us/us_data.py)"
_DRF = "usracingresultsdb data/drf_results.sqlite"

#: every column of the starter table: its rule, its source and a note. A column not here is refused (check_spec).
COLUMN_SPEC: dict[str, dict] = {
    # Betfair: the market as listed before the off
    "market_id": _c(PRE, _BF, "key"),
    "selection_id": _c(PRE, _BF, "key"),
    "meeting_date": _c(PRE, _BF, "the US race day, ISO"),
    "off_uk": _c(PRE, _BF, "the scheduled off, UK time"),
    "track": _c(PRE, _BF + " via us/breed.py", "canonical track name (us/track_canon.csv)"),
    "track_betfair": _c(PRE, _BF, "Betfair's own spelling"),
    "track_abbrev": _c(PRE, _BF),
    "race_no": _c(PRE, _BF, "from the market name; empty where it does not parse"),
    "horse": _c(PRE, _BF),
    "horse_norm": _c(PRE, _BF, "betfair_prices.normalise_horse, the US code's normaliser"),
    "cloth": _c(PRE, _BF),
    "distance_m": _c(PRE, _BF, "from the market name"),
    "race_type": _c(PRE, _BF, "from the market name"),
    "race_family": _c(PRE, _BF, "us.config.race_family"),
    # Betfair: the result and the money, written after the race
    "bsp": _c(POST, _BF), "won": _c(POST, _BF), "pp_vol": _c(POST, _BF, "matched to the off"),
    "ip_vol": _c(POST, _BF), "ppwap": _c(POST, _BF), "ppmax": _c(POST, _BF), "ppmin": _c(POST, _BF),
    "ipmax": _c(POST, _BF), "ipmin": _c(POST, _BF),
    "morningwap": _c(POST, _BF, "us/leakcheck.py OUTCOME_COLUMNS: in the file written after the race"),
    "morningtradedvol": _c(POST, _BF, "as morningwap"),
    "source_file": _c(POST, _BF, "the day file the row came from"),
    # HRN: the morning line (us/hrn_join.py's rules)
    "hrn_slug": _c(PRE, "us/hrn_track_map.csv", "the HRN track the Betfair spelling maps to"),
    "hrn_on_card": _c(PRE, _HRN, "1 when the runner is on the HRN card (either page kind)"),
    "hrn_ml_decimal": _c(PRE, _HRN, "the printed morning line as decimal odds"),
    "hrn_ml_lp": _c(PRE, _HRN, "us/hrn_join.ml_features; empty in a race with a blank line"),
    "hrn_ml_rank": _c(PRE, _HRN, "as hrn_ml_lp"),
    "hrn_ml_c_lp": _c(PRE, _HRN, "as hrn_ml_lp"),
    "hrn_ml_book": _c(PRE, _HRN, "as hrn_ml_lp"),
    "hrn_ml_listed": _c(PRE, _HRN, "runners the card lists, scratches and also-eligibles included"),
    "hrn_also_eligible": _c(PRE, _HRN),
    # HRN: the card and the race header
    "hrn_card_from": _c(PRE, _HRN, "'morning' or 'evening': the page the card columns came from. An evening page "
                                   "is fetched after the races (the backfill); its printed card can carry a late "
                                   "rider change"),
    "hrn_program": _c(PRE, _HRN), "hrn_pp": _c(PRE, _HRN, "post position"),
    "hrn_trainer": _c(PRE, _HRN, "us.form_history.person"), "hrn_jockey": _c(PRE, _HRN, "as hrn_trainer"),
    "hrn_sire": _c(PRE, _HRN),
    "hrn_surface": _c(PRE, _HRN, "the header of the hrn_card_from page: an evening page shows an off-turf move"),
    "hrn_distance_m": _c(PRE, _HRN, "race header"), "hrn_race_class": _c(PRE, _HRN, "race header"),
    "hrn_claim_price_usd": _c(PRE, _HRN, "race header"), "hrn_purse_usd": _c(PRE, _HRN, "race header"),
    # HRN: the result
    "hrn_scratched": _c(POST, _HRN, "the page's scratch mark, known after the morning"),
    "hrn_finish_pos": _c(POST, _HRN, "printed for the first four only"),
    "hrn_fin_share": _c(POST, _HRN, "us/form_history.py: an also-ran takes the middle of the unplaced places"),
    "hrn_field_ran": _c(POST, _HRN, "result rows of the race"),
    "hrn_speed": _c(POST, _HRN, "HRN's speed figure, placed rows only"),
    # US_Data: identity
    "usdata_horse_id": _c(PRE, _UD, "name + birth year of the latest US_Data row dated before the meeting date"),
    "usdata_birth_year": _c(PRE, _UD, "as usdata_horse_id"),
    "usdata_horse_id_same_day": _c(POST, _UD, "the same-day row's id: from a results file"),
    "usdata_same_day_rows": _c(POST, _UD, "US_Data rows under the name that day (2+ = two horses or a clash)"),
    # DRF: the race card and the result
    "drf_code": _c(PRE, "us/track_map.csv", "the DRF track code the Betfair spelling maps to"),
    "drf_race_id": _c(POST, _DRF, "DRF's race row: the race is held only once its result is"),
    "drf_race_type": _c(PRE, _DRF, "condition book: race_type_description"),
    "drf_purse": _c(PRE, _DRF, "condition book"),
    "drf_claim_max": _c(PRE, _DRF, "condition book: max_claim_price"),
    "drf_surface": _c(POST, _DRF, "the surface run on (an off-turf move is on the day)"),
    "drf_track_condition": _c(POST, _DRF),
    "drf_section": _c(POST, _DRF, "'placed' (first three) or 'also_ran'"),
    "drf_finish_pos": _c(POST, _DRF, "first three only"),
    "drf_weight": _c(POST, _DRF, "first three only"),
    "drf_beyer": _c(POST, _DRF, "first three only; appears a day or two after the race"),
    "drf_win_payoff": _c(POST, _DRF, "$2 payoff"),
}


class SpecError(ValueError):
    """A column with no available_from rule, or a post_off column where only pre_off ones may be."""


def check_spec(df: pd.DataFrame, spec: dict | None = None) -> None:
    spec = COLUMN_SPEC if spec is None else spec
    missing = [c for c in df.columns if c not in spec]
    if missing:
        raise SpecError(f"columns with no available_from rule in COLUMN_SPEC: {missing}")
    bad = {c: spec[c].get("available_from") for c in df.columns if spec[c].get("available_from") not in RULES}
    if bad:
        raise SpecError(f"columns whose rule is neither pre_off nor post_off: {bad}")


def columns(rule: str, spec: dict | None = None) -> list[str]:
    spec = COLUMN_SPEC if spec is None else spec
    return [c for c, v in spec.items() if v["available_from"] == rule]


def pre_off_view(df: pd.DataFrame, spec: dict | None = None) -> pd.DataFrame:
    """``df`` with only its pre_off columns: what is known on the race day before the off."""
    check_spec(df, spec)
    pre = set(columns(PRE, spec))
    return df[[c for c in df.columns if c in pre]]


def assert_pre_off(cols, spec: dict | None = None) -> None:
    """Raise if any of ``cols`` is a post_off starter column (a feature list must hold none)."""
    post = set(columns(POST, spec))
    hit = sorted(set(cols) & post)
    if hit:
        raise SpecError(f"post_off starter columns used as features: {hit}")


def norm(name) -> str:
    import betfair_prices as bp
    return bp.normalise_horse(name)


def _share(a, b):
    return round(float(a) / float(b), 4) if b else None


def _year(s: pd.Series) -> pd.Series:
    return s.astype(str).str[:4]


# ------------------------------------------------------------------------------------------------------------ Betfair

def base(targets: pd.DataFrame, canon=None, bands=None) -> tuple[pd.DataFrame, dict]:
    """The targets -> thoroughbred rows under canonical tracks (us/breed.py), with only COLUMN_SPEC's Betfair
    columns. A key written twice is an error: us/data.py's build keeps one row a (market, selection)."""
    from us import breed
    d, rep = breed.apply(targets, canon, bands)
    keep = [c for c in COLUMN_SPEC if c in d.columns]
    d = d[keep].copy()
    d["meeting_date"] = d["meeting_date"].astype(str).str[:10]
    d["race_no"] = pd.to_numeric(d["race_no"], errors="coerce")
    if "horse_norm" not in d:
        d["horse_norm"] = d["horse"].map(norm)
    dup = int(d.duplicated(KEYS).sum())
    if dup:
        raise ValueError(f"{dup} (market_id, selection_id) pairs written twice in the targets")
    d = d.sort_values(["meeting_date", "off_uk", "market_id", "selection_id"], kind="mergesort").reset_index(drop=True)
    return d, {"breed": rep}


# ---------------------------------------------------------------------------------------------------------------- HRN

def read_hrn(db_path: str) -> dict[str, pd.DataFrame]:
    """The HRN tables, opened read-only: entries (every column the joins read), race headers, results."""
    from us import form_history as FH
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        e = pd.read_sql_query("select slug, race_date, kind, race, program, pp, horse, sire, trainer, jockey, ml_text, "
                              "scratched, also_eligible from entries", con)
    finally:
        con.close()
    h, hrep = FH.read_headers(db_path)
    return {"entries": e, "headers": h, "results": FH.read_results(db_path), "headers_report": hrep}


def join_hrn(s: pd.DataFrame, hrn: dict[str, pd.DataFrame], track_map: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """The HRN columns for every starter row (same order and count as ``s``), and the join report."""
    from us import form_history as FH
    from us import hrn_join as HJ
    e, headers, results = hrn["entries"], hrn["headers"], hrn["results"]
    t = pd.DataFrame({"track": s["track_betfair"].astype(str).to_numpy(), "meeting_date": s["meeting_date"].to_numpy(),
                      "race_no": s["race_no"].to_numpy(), "horse_norm": s["horse_norm"].astype(str).to_numpy()})
    ml, rep = HJ.join(t, HJ.declared(e), track_map)
    out = pd.DataFrame(index=range(len(s)))
    out["hrn_slug"] = ml["hrn_slug"].to_numpy()
    out["hrn_on_card"] = ml["hrn_row"].fillna(0).to_numpy()
    for c in ("ml_lp", "ml_rank", "ml_c_lp", "ml_book", "ml_listed"):
        out[f"hrn_{c}"] = ml[c].to_numpy() if c in ml else np.nan
    out["hrn_also_eligible"] = ml["hrn_also_eligible"].to_numpy() if "hrn_also_eligible" in ml else np.nan

    k = ["hrn_slug", "meeting_date", "race_no", "horse_norm"]
    left = t[["meeting_date", "race_no", "horse_norm"]].assign(hrn_slug=out["hrn_slug"].to_numpy())
    left["race_no"] = pd.to_numeric(left["race_no"], errors="coerce")
    # the card and the header: us/form_history.today (morning page first, else evening)
    td = FH.today(e, headers)
    td["race"] = pd.to_numeric(td["race"], errors="coerce")
    kinds = e.assign(horse_norm=e["horse"].map(norm), race=pd.to_numeric(e["race"], errors="coerce"))
    morning = set(zip(*[kinds.loc[kinds["kind"] == "morning", c] for c in ("slug", "race_date", "race", "horse_norm")]))
    td["hrn_card_from"] = ["morning" if key in morning else "evening"
                           for key in zip(td["slug"], td["race_date"], td["race"], td["horse_norm"])]
    line = HJ.declared(e)[HJ.KEY + ["horse_norm", "ml_text"]].copy()
    line["race"] = pd.to_numeric(line["race"], errors="coerce")
    td = td.merge(line, on=HJ.KEY + ["horse_norm"], how="left")
    td["hrn_ml_decimal"] = td["ml_text"].map(HJ.line_decimal)
    card_cols = {"program": "hrn_program", "pp": "hrn_pp", "trainer": "hrn_trainer", "jockey": "hrn_jockey",
                 "sire": "hrn_sire", "surface": "hrn_surface", "distance_m": "hrn_distance_m",
                 "race_class": "hrn_race_class", "claim_price_usd": "hrn_claim_price_usd",
                 "purse_usd": "hrn_purse_usd", "scratched": "hrn_scratched"}
    td = td.rename(columns={"slug": "hrn_slug", "race_date": "meeting_date", "race": "race_no", **card_cols})
    td = td.drop_duplicates(k)
    keep = list(card_cols.values()) + ["hrn_card_from", "hrn_ml_decimal"]
    got = left.merge(td[k + keep], on=k, how="left")
    # the result: us/form_history.history (one row a starter)
    hist, hist_rep = FH.history(results, e, headers)
    hist = hist.rename(columns={"slug": "hrn_slug", "race_date": "meeting_date", "race": "race_no",
                                "finish_pos": "hrn_finish_pos", "fin_share": "hrn_fin_share", "field": "hrn_field_ran",
                                "speed": "hrn_speed"}).drop_duplicates(k)
    hist["race_no"] = pd.to_numeric(hist["race_no"], errors="coerce")
    res = ["hrn_finish_pos", "hrn_fin_share", "hrn_field_ran", "hrn_speed"]
    got = got.merge(hist[k + res], on=k, how="left")
    if len(got) != len(s):
        raise AssertionError(f"the HRN join changed the row count: {len(s)} -> {len(got)}")
    for c in keep + res:
        out[c] = got[c].to_numpy()
    out["hrn_scratched"] = pd.to_numeric(out["hrn_scratched"], errors="coerce")
    rep = {"ml_join": {k2: rep[k2] for k2 in ("hrn_runners", "hrn_track_days", "matched", "on_card",
                                              "covered_track_days", "match_rate_on_covered", "on_card_rate_on_covered",
                                              "tracks_not_in_the_map") if k2 in rep},
           "history": {k2: hist_rep[k2] for k2 in ("starters_out", "dropped", "dates") if k2 in hist_rep},
           "headers": hrn.get("headers_report"),
           "on_card": int((out["hrn_on_card"] == 1).sum()),
           "card_from": out["hrn_card_from"].value_counts().to_dict(),
           "with_a_result_row": int(out["hrn_field_ran"].notna().sum())}
    return out, rep


# ----------------------------------------------------------------------------------------------------------- US_Data

def usdata_ids(clean: pd.DataFrame) -> pd.DataFrame:
    """One row a US_Data (date, horse_norm, horse_id): us/us_data.py's identity rule, horse_id = name + birth year."""
    u = clean[["date", "horse_norm", "birth_year"]].copy()
    u["horse_id"] = u["horse_norm"].astype(str) + "|" + u["birth_year"].astype("string").fillna("na")
    return u.drop_duplicates(["date", "horse_norm", "horse_id"]).reset_index(drop=True)


def join_usdata(s: pd.DataFrame, clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """usdata_horse_id from the latest US_Data row dated strictly before the meeting date (its birth year with it), and
    apart from it the same-day row's id and the count of same-day rows under the name."""
    u = usdata_ids(clean)
    out = pd.DataFrame(index=range(len(s)))
    day = u.groupby(["date", "horse_norm"]).agg(n=("horse_id", "size"), hid=("horse_id", "first")).reset_index()
    left = pd.DataFrame({"date": s["meeting_date"].to_numpy(), "horse_norm": s["horse_norm"].astype(str).to_numpy()})
    sd = left.merge(day, on=["date", "horse_norm"], how="left")
    out["usdata_same_day_rows"] = sd["n"].fillna(0).to_numpy()
    out["usdata_horse_id_same_day"] = sd["hid"].where(sd["n"] == 1).to_numpy()
    # the latest earlier row: one (name, date) a row, the last id in sorted order where a name has two that day
    last = (u.sort_values(["horse_norm", "date", "horse_id"], kind="mergesort")
            .drop_duplicates(["horse_norm", "date"], keep="last"))
    last = last.assign(dt=pd.to_datetime(last["date"], format="%Y-%m-%d")).sort_values("dt", kind="mergesort")
    lf = left.assign(_i=np.arange(len(left)), dt=pd.to_datetime(left["date"], format="%Y-%m-%d"))
    lf = lf.sort_values("dt", kind="mergesort")
    m = pd.merge_asof(lf, last[["dt", "horse_norm", "horse_id", "birth_year"]], on="dt", by="horse_norm",
                      direction="backward", allow_exact_matches=False).set_index("_i").reindex(range(len(left)))
    out["usdata_horse_id"] = m["horse_id"].to_numpy()
    out["usdata_birth_year"] = pd.to_numeric(m["birth_year"], errors="coerce").to_numpy()
    yr = _year(s["meeting_date"]).to_numpy()
    first, lastd = str(clean["date"].min()), str(clean["date"].max())
    inside = ((s["meeting_date"] >= first) & (s["meeting_date"] <= lastd)).to_numpy()
    w = pd.DataFrame({"year": yr, "earlier": out["usdata_horse_id"].notna(), "same": out["usdata_same_day_rows"] > 0,
                      "two": out["usdata_same_day_rows"] > 1, "inside": inside})
    rep = {"usdata_dates": [first, lastd], "rows_inside_usdata_dates": int(inside.sum()),
           "id_from_an_earlier_row": int(w["earlier"].sum()), "same_day_match": int(w["same"].sum()),
           "same_day_name_twice": int(w["two"].sum()),
           "same_day_match_rate_inside_dates": _share(w.loc[w["inside"], "same"].sum(), w["inside"].sum())}
    return out, rep


# --------------------------------------------------------------------------------------------------------------- DRF

def read_drf(db_path: str) -> pd.DataFrame:
    """One row a DRF starter (first three and also-rans) with its race's card and result columns."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        races = pd.read_sql_query(
            "select id race_id, track_id, race_date, race_number, day_evening, breed, race_type_description, purse, "
            "max_claim_price, surface_description, track_condition from races", con)
        run = pd.read_sql_query("select race_id, finish_position, horse_name, weight_carried, beyer_number, "
                                "win_payoff from runners", con)
        ar = pd.read_sql_query("select race_id, list_order, horse_name from also_rans", con)
    finally:
        con.close()
    run["section"], ar["section"] = "placed", "also_ran"
    d = pd.concat([run, ar.drop(columns=["list_order"])], ignore_index=True).merge(races, on="race_id", how="left")
    d["horse_norm"] = d["horse_name"].map(norm)
    return d


def drf_code_map(path=None) -> dict[str, str]:
    """Betfair's spelling -> DRF code, from us/track_map.csv (us.benter.load_track_map, inverted). A spelling under
    two codes is an error, never a silent choice."""
    from us import benter
    m = benter.load_track_map() if path is None else benter.load_track_map(path)
    out: dict[str, str] = {}
    for code, names in m.items():
        for n in names:
            if n in out and out[n] != code:
                raise ValueError(f"us/track_map.csv: Betfair track {n!r} maps to {out[n]} and {code}")
            out[n] = code
    return out


def join_drf(s: pd.DataFrame, drf: pd.DataFrame, code_map: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    cm = drf_code_map() if code_map is None else code_map
    out = pd.DataFrame(index=range(len(s)))
    out["drf_code"] = s["track_betfair"].astype(str).map(cm).to_numpy()
    d = drf.copy()
    d["race_number"] = pd.to_numeric(d["race_number"], errors="coerce")
    cards = d.groupby(["track_id", "race_date", "race_number"])["day_evening"].nunique()
    two = cards[cards > 1].index
    k3 = pd.MultiIndex.from_frame(d[["track_id", "race_date", "race_number"]])
    set_aside = k3.isin(two)
    d = d[~set_aside]
    k = ["track_id", "race_date", "race_number", "horse_norm"]
    name_twice = d.duplicated(k, keep=False)
    d = d[~name_twice]
    d = d.rename(columns={"race_type_description": "drf_race_type", "purse": "drf_purse",
                          "max_claim_price": "drf_claim_max", "surface_description": "drf_surface",
                          "track_condition": "drf_track_condition", "section": "drf_section",
                          "finish_position": "drf_finish_pos", "weight_carried": "drf_weight",
                          "beyer_number": "drf_beyer", "win_payoff": "drf_win_payoff", "race_id": "drf_race_id"})
    left = pd.DataFrame({"track_id": out["drf_code"].to_numpy(), "race_date": s["meeting_date"].to_numpy(),
                         "race_number": pd.to_numeric(s["race_no"], errors="coerce").to_numpy(),
                         "horse_norm": s["horse_norm"].astype(str).to_numpy()})
    cols = ["drf_race_id", "drf_race_type", "drf_purse", "drf_claim_max", "drf_surface", "drf_track_condition",
            "drf_section", "drf_finish_pos", "drf_weight", "drf_beyer", "drf_win_payoff"]
    got = left.merge(d[k + cols], on=k, how="left")
    if len(got) != len(s):
        raise AssertionError(f"the DRF join changed the row count: {len(s)} -> {len(got)}")
    for c in cols:
        out[c] = got[c].to_numpy()
    lo, hi = str(drf["race_date"].min()), str(drf["race_date"].max())
    inside = ((s["meeting_date"] >= lo) & (s["meeting_date"] <= hi)).to_numpy()
    covered = set(zip(d["track_id"], d["race_date"]))
    cov = np.array([(a, b) in covered for a, b in zip(left["track_id"], left["race_date"])])
    found = out["drf_race_id"].notna().to_numpy()
    rep = {"drf_dates": [lo, hi], "drf_starters": int(len(drf)),
           "drf_rows_set_aside_two_cards": int(set_aside.sum()), "drf_rows_set_aside_name_twice": int(name_twice.sum()),
           "starters_inside_drf_dates": int(inside.sum()), "starters_mapped_to_a_code": int(out["drf_code"].notna().sum()),
           "starters_on_a_drf_track_day": int(cov.sum()), "joined": int(found.sum()),
           "join_rate_on_drf_track_days": _share(found[cov].sum(), cov.sum())}
    return out, rep


# ------------------------------------------------------------------------------------------------------------- build

def build(targets: pd.DataFrame, hrn: dict | None = None, clean: pd.DataFrame | None = None,
          drf: pd.DataFrame | None = None, track_map=None, code_map=None, canon=None, bands=None
          ) -> tuple[pd.DataFrame, dict]:
    """The starter table and its census. A source passed as None leaves its columns out (and says so)."""
    s, rep = base(targets, canon, bands)
    parts, rep["sources"] = [s], {}
    joins = {"hrn": (hrn, lambda x: join_hrn(s, x, track_map)), "usdata": (clean, lambda x: join_usdata(s, x)),
             "drf": (drf, lambda x: join_drf(s, x, code_map))}
    for name, (src, fn) in joins.items():
        if src is None:
            rep["sources"][name] = "not given: its columns are absent"
            continue
        got, r = fn(src)
        got.index = s.index
        parts.append(got)
        rep["sources"][name] = r
    out = pd.concat(parts, axis=1)
    check_spec(out)
    rep["census"] = census(out)
    rep["built_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out, rep


#: the column that says a source holds the runner
JOINED = {"hrn": "hrn_on_card", "hrn_line": "hrn_ml_lp", "hrn_result": "hrn_field_ran", "usdata_earlier": "usdata_horse_id",
          "usdata_same_day": "usdata_horse_id_same_day", "drf": "drf_race_id"}


def census(s: pd.DataFrame) -> dict:
    """Rows, races, date range, duplicates, nulls in the key fields, and the join rate by source and year."""
    yr = _year(s["meeting_date"])
    held = {k: (s[c] == 1) if k == "hrn" else s[c].notna() for k, c in JOINED.items() if c in s}
    by_year = {}
    for y, idx in s.groupby(yr).groups.items():
        n = len(idx)
        by_year[str(y)] = {"rows": n, "races": int(s.loc[idx, "market_id"].nunique()),
                           **{f"{k}_rate": _share(v.loc[idx].sum(), n) for k, v in held.items()}}
    return {"rows": int(len(s)), "races": int(s["market_id"].nunique()),
            "date_range": [str(s["meeting_date"].min()), str(s["meeting_date"].max())] if len(s) else None,
            "duplicate_keys": int(s.duplicated(KEYS).sum()),
            "nulls_in_key_fields": {c: int(s[c].isna().sum()) for c in KEY_FIELDS if c in s},
            "race_no_null": int(s["race_no"].isna().sum()) if "race_no" in s else None,
            "with_a_bsp": int((s["bsp"] > 1).sum()) if "bsp" in s else None,
            "joined": {k: int(v.sum()) for k, v in held.items()},
            "columns": {r: [c for c in s.columns if COLUMN_SPEC[c]["available_from"] == r] for r in RULES},
            "by_year": by_year}


# --------------------------------------------------------------------------------------------------------------- CLI

def _hrn_from(arg: str) -> dict | None:
    if arg in ("", "none"):
        return None
    if arg == "s3":
        import tempfile

        from us import hrn_join
        path = tempfile.mkstemp(suffix=".sqlite")[1]
        if not hrn_join.fetch_db(path):
            raise SystemExit("no data found: the HRN database is not in the store")
        arg = path
    return read_hrn(arg)


def _parquet(arg: str, key: str) -> pd.DataFrame | None:
    if arg in ("", "none"):
        return None
    if arg == "s3":
        from sources.common import Store
        d = Store().get_parquet(key)
        if d is None:
            raise SystemExit(f"no data found: sources/{key} is not in the store")
        return d
    return pd.read_parquet(arg)


def main(argv=None) -> int:
    from us import config
    from us.us_data import CLEAN_KEY
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", default="s3", help=f"'s3' (sources/{config.TARGETS_KEY}) or a local parquet")
    ap.add_argument("--hrn-db", default="s3", help="'s3', a local HRN sqlite, or 'none'")
    ap.add_argument("--usdata", default="s3", help=f"'s3' (sources/{CLEAN_KEY}), a local parquet, or 'none'")
    ap.add_argument("--drf-db", default="none", help="a local drf_results.sqlite, or 'none'")
    ap.add_argument("--out", default="", help="a local folder for starters.parquet and starters_census.json")
    ap.add_argument("--store", action="store_true", help=f"write sources/{STARTERS_KEY} and sources/{CENSUS_KEY}")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.out and not a.store:
        raise SystemExit("say where: --out <folder> and/or --store")
    t = _parquet(a.targets, config.TARGETS_KEY)
    drf = None
    if a.drf_db not in ("", "none"):
        if not Path(a.drf_db).exists():
            raise SystemExit(f"no data found: {a.drf_db}")
        drf = read_drf(a.drf_db)
    s, rep = build(t, _hrn_from(a.hrn_db), _parquet(a.usdata, CLEAN_KEY), drf)
    rep["inputs"] = {"targets": a.targets, "hrn_db": a.hrn_db if a.hrn_db in ("s3", "none") else Path(a.hrn_db).name,
                     "usdata": a.usdata if a.usdata in ("s3", "none") else Path(a.usdata).name,
                     "drf_db": a.drf_db if a.drf_db == "none" else Path(a.drf_db).name}
    text = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        s.to_parquet(Path(a.out) / "starters.parquet", index=False)
        (Path(a.out) / "starters_census.json").write_text(text)
    if a.store:
        from sources.common import Store
        st = Store()
        st.put_parquet(STARTERS_KEY, s)
        st.put(CENSUS_KEY, text.encode())
    print(text)
    return 0 if rep["census"]["duplicate_keys"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
