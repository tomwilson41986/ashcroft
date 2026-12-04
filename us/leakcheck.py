"""The US model's own leak checks and point-in-time helpers, around au/features.py (which is not changed).

US review, 4 Dec 2026, items 18 and 21:

  clash_count          same-day horse-name clashes over a whole table. au/features.py follows a horse by its name and
                       reads "the horse's earlier rows"; two rows with one name on one day make the later row read the
                       earlier row's BSP and result OF THE SAME DAY. au's leak_check cannot see it: its cut keeps the
                       whole day.
  split_name_clashes   the fix, off by default (it moves M0's figures, so it is a choice): the second and later rows
                       of a name on a day get their own history key, so no row reads a same-day row. Which row is
                       "later" is the card's order (off time, market), known before the day.
  leak_check           scramble-a-day: everything after the chosen day is cut, and every BSP, result and matched
                       volume not known before that day's first off is replaced with noise. Every M0 feature, and
                       every M2 (HRN morning line) feature when the HRN entries are given, must be unchanged for that
                       day's runners. For M2 the day's HRN pages are scrambled as a late scratch changes them:
                       the scratch marks are redrawn and, in about half of the day's races, the printed line of one
                       or more runners is blanked on every page (a page that marks a scratch blanks the line). In
                       those races the morning-line features must go empty (NaN), never take another value; in the
                       races left alone they must not move.
  category_lists       the track and race-family lists behind au/features.py's integer codes (alphabetical over the
  apply_categories     whole table, so a code depends on which tracks the table holds), written out so a live scorer
                       encodes a new day with the codes the model was fitted on.

    python -m us.leakcheck --days 2019-06-15,2023-03-04,2026-09-12 --hrn      # S3 in, a report out, nothing fitted
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from au.features import build_features

#: today's market and result in the targets table: what a scramble replaces
OUTCOME_COLUMNS = ("bsp", "won", "pp_vol", "ip_vol", "ppwap", "ppmax", "ppmin", "ipmax", "ipmin", "morningwap",
                   "morningtradedvol")
#: au/features.py's integer codes and the column each encodes
CODE_COLUMNS = {"track_code": "track", "family_code": "race_family", "last_family_code": "h_last_family"}
CLASH_SEP = "#"


# ------------------------------------------------------------------------------------------------- name clashes (a)

def _later_same_day(t: pd.DataFrame) -> pd.Series:
    """For each row, how many rows with its name come before it on its day (0 for the first), in au/features.py's
    own order: off time, then market."""
    o = t[["horse_norm", "meeting_date", "off_uk", "market_id"]].assign(_i=np.arange(len(t)))
    o = o.sort_values(["horse_norm", "meeting_date", "off_uk", "market_id"], kind="mergesort")
    n = np.empty(len(t), dtype=int)
    n[o["_i"].to_numpy()] = o.groupby(["horse_norm", "meeting_date"]).cumcount().to_numpy()
    return pd.Series(n, index=t.index)


def clash_count(t: pd.DataFrame) -> dict:
    """Same-day horse-name clashes in ``t``: the rows au/features.py's shift(1) would give a same-day 'last run'."""
    n = _later_same_day(t)
    later = n > 0
    out = {"rows": int(len(t)), "clash_rows": int(later.sum()),
           "share_of_rows": round(float(later.mean()), 6) if len(t) else None,
           "name_days_with_a_clash": int(t.loc[later, ["horse_norm", "meeting_date"]].drop_duplicates().shape[0]),
           "markets_holding_a_clash_row": int(t.loc[later, "market_id"].nunique())}
    if later.any():
        g = t[t.duplicated(["horse_norm", "meeting_date"], keep=False)].groupby(["horse_norm", "meeting_date"])
        tracks = g["track"].nunique()
        out["name_days_on_one_track"] = int((tracks == 1).sum())            # one horse listed twice, most likely
        out["name_days_on_two_or_more_tracks"] = int((tracks > 1).sum())     # two horses with one name
        out["by_year"] = {str(k): int(v) for k, v in
                          t.loc[later].groupby(t.loc[later, "meeting_date"].astype(str).str[:4]).size().items()}
    return out


def split_name_clashes(t: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """``t`` with a history key (``horse_norm``) of its own for the second and later rows of a name on a day; the
    name itself is kept in ``horse_name_norm``. Returns the table and how many rows were given a key."""
    n = _later_same_day(t)
    out = t.copy()
    out["horse_name_norm"] = out["horse_norm"]
    later = (n > 0).to_numpy()
    if later.any():
        out.loc[later, "horse_norm"] = (out.loc[later, "horse_norm"].astype(str) + CLASH_SEP
                                        + out.loc[later, "meeting_date"].astype(str) + CLASH_SEP
                                        + n[later].astype(str))
    return out, int(later.sum())


# ------------------------------------------------------------------------------------------------ category codes (d)

def category_lists(d: pd.DataFrame) -> dict[str, list[str]]:
    """The lists behind au/features.py's codes on the built table ``d``: for each code column, the sorted distinct
    values of the column it encodes (pandas' own category order; a missing value is code -1)."""
    return {code: sorted(str(x) for x in d[col].dropna().unique()) for code, col in CODE_COLUMNS.items() if col in d}


def apply_categories(d: pd.DataFrame, cats: dict[str, list[str]]) -> tuple[pd.DataFrame, dict]:
    """Re-encode ``d``'s code columns from stored lists: a value's code is its place in the list, a missing value -1,
    and a value the list does not hold takes the next codes after the list (in sorted order) and is reported."""
    d = d.copy()
    unseen = {}
    for code, col in CODE_COLUMNS.items():
        if code not in cats or col not in d:
            continue
        known = [str(x) for x in cats[code]]
        new = sorted({str(x) for x in d[col].dropna().unique()} - set(known))
        place = {v: i for i, v in enumerate(known + new)}
        d[code] = d[col].map(lambda x: place[str(x)] if pd.notna(x) else -1).astype(float)
        if new:
            unseen[code] = new
    return d, unseen


def build(t: pd.DataFrame, split_clashes: bool = False,
          categories: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, list[str], dict]:
    """au.features.build_features with the US options. With both left off the table and the codes are au's own."""
    info: dict = {"split_name_clashes": bool(split_clashes), "frozen_categories": categories is not None}
    if split_clashes:
        t, info["rows_given_their_own_history"] = split_name_clashes(t)
    d, feats = build_features(t)
    if split_clashes:
        d["horse_history_key"] = d["horse_norm"]
        d["horse_norm"] = d["horse_name_norm"]                 # the name again, for joins on it (us/hrn_join.py)
        d = d.drop(columns=["horse_name_norm"])
    if categories is not None:
        d, info["values_not_in_the_stored_lists"] = apply_categories(d, categories)
    info["categories"] = category_lists(d) if categories is None else categories
    return d, feats, info


# ---------------------------------------------------------------------------------------------- scramble-a-day (b)

def scramble(t: pd.DataFrame, unknown: pd.Series, seed: int) -> pd.DataFrame:
    """``t`` with the outcome columns of the ``unknown`` rows replaced with noise: a BSP between 1.2 and 80, one
    random winner a market, random matched volumes. Row count, ids and everything known before the off are kept."""
    out = t.copy()
    idx = out.index[unknown.to_numpy()]
    if not len(idx):
        return out
    rng = np.random.default_rng(seed)
    out.loc[idx, "bsp"] = np.round(np.exp(rng.uniform(np.log(1.2), np.log(80.0), len(idx))), 2)
    r = pd.Series(rng.random(len(idx)), index=idx)
    out.loc[idx, "won"] = (r == r.groupby(out.loc[idx, "market_id"]).transform("max")).astype(float).to_numpy()
    for c in OUTCOME_COLUMNS:
        if c in out and c not in ("bsp", "won"):
            out.loc[idx, c] = np.round(rng.uniform(0.0, 1000.0, len(idx)), 2)
    return out


def scramble_hrn(raw: pd.DataFrame, day: str, seed: int, share: float = 0.3) -> tuple[pd.DataFrame, set]:
    """The HRN entries with everything after ``day`` cut and the day's pages changed as a scratch after the morning
    changes them. Every row's scratch mark is redrawn at random and its note blanked; and in about half of the day's
    races (at least one, and at least one left alone when the day has two) one or more runners with a printed line
    have it blanked on EVERY page kind of the day and are marked scratched: the real channel (HRN census, 4 Dec 2026:
    none of the 28 scratch-marked rows held carries ml_text). Returns the table and the (slug, race) pairs blanked."""
    from us import hrn_join
    out = raw[raw["race_date"] <= day].copy()
    m = (out["race_date"] == day).to_numpy()
    rng = np.random.default_rng(seed)
    out.loc[m, "scratched"] = rng.integers(0, 2, int(m.sum()))
    if "status_note" in out:
        out.loc[m, "status_note"] = ""
    blanked: set = set()
    if not m.any():
        return out, blanked
    d = out.loc[m, ["slug", "race", "horse", "ml_text"]].copy()
    d["name"] = d["horse"].map(hrn_join.norm)
    d["has"] = d["ml_text"].map(hrn_join.line_decimal).notna()
    races = sorted({(str(a), float(b)) for a, b in zip(d["slug"], d["race"])})
    pick = rng.random(len(races)) < 0.5
    if not pick.any():
        pick[int(rng.integers(len(races)))] = True
    if pick.all() and len(races) > 1:
        pick[int(rng.integers(len(races)))] = False
    for (slug, race), hit in zip(races, pick):
        if not hit:
            continue
        rr = d[(d["slug"].astype(str) == slug) & (d["race"].astype(float) == race)]
        lined = sorted(set(rr.loc[rr["has"] & (rr["name"] != ""), "name"]))
        if not lined:
            continue
        gone = [n for n in lined if rng.random() < share] or [lined[int(rng.integers(len(lined)))]]
        idx = rr.index[rr["name"].isin(gone)]
        out.loc[idx, "ml_text"] = ""
        out.loc[idx, "scratched"] = 1
        blanked.add((slug, race))
    return out, blanked


def leak_check(t: pd.DataFrame, days: list[str], hrn_raw: pd.DataFrame | None = None, track_map=None,
               split_clashes: bool = False, categories: dict[str, list[str]] | None = None, seed: int = 11) -> dict:
    """Scramble-a-day on the US model's features. For each day: rows after it are cut; every row of that day, and any
    earlier-dated row not off before the day's first off, has its BSP, result and volumes replaced with noise; with
    ``hrn_raw`` (us.hrn_join.read_entries) the HRN pages after the day are cut, the day's scratch marks redrawn and
    printed lines blanked in some of its races (``scramble_hrn``). The features of that day's runners are rebuilt and
    set against the unscrambled ones.

    A morning-line feature in a race the scramble blanked a line in may go empty (NaN): the join leaves such a race
    out because it cannot tell the blank from a line never printed (counted in ``hrn_cells_gone_empty``). It may not
    take another value, and in every other race it may not move at all.

    A feature that moves read something not known before the day's first off. Rows moved by a same-day name clash
    (``clash_count``) are named apart: they are a leak, explained, and gone with ``split_clashes``. ``ok`` is False
    when a row moved outside a market holding a clash row; ``nothing_moved`` is the strict reading.

    The integer codes (track, family) are compared only under stored ``categories``; au's own codes are re-made on
    the cut table and are left out, as in au.features.leak_check."""
    from us import hrn_join

    def features(tt: pd.DataFrame, raw: pd.DataFrame | None):
        d, names, _ = build(tt, split_clashes=split_clashes, categories=categories)
        if categories is None:
            names = [f for f in names if f not in CODE_COLUMNS]
        if raw is not None:
            d, _ = hrn_join.join(d, hrn_join.declared(raw), track_map)
            names = names + [c for c in hrn_join.HRN_FEATURES if c in d]
        return d, names

    full, names = features(t, hrn_raw)
    key = ["market_id", "selection_id"]
    later = _later_same_day(t) > 0
    out = {}
    for day in days:
        today = t["meeting_date"] == day
        if not today.any():
            out[day] = {"rows": 0, "ok": False, "why": "no rows on that day"}
            continue
        first_off = t.loc[today, "off_uk"].min()
        kept = t[t["meeting_date"] <= day]
        unknown = (kept["meeting_date"] == day) | (kept["off_uk"] >= first_off)
        s = seed + zlib.crc32(day.encode()) % 100_000
        raw_s, blanked = (None, set()) if hrn_raw is None else scramble_hrn(hrn_raw, day, s)
        var, _ = features(scramble(kept, unknown, s), raw_s)
        a = full[full["meeting_date"] == day].set_index(key)[names].sort_index()
        b = var[var["meeting_date"] == day].set_index(key)[names].sort_index()
        if len(a) != len(b) or not a.index.equals(b.index):
            out[day] = {"rows": int(len(a)), "rows_scrambled": int(len(b)), "ok": False, "why": "the day's rows changed"}
            continue
        x, y = a.to_numpy(float), b.to_numpy(float)
        same = np.isclose(x, y, rtol=0, atol=1e-9) | (np.isnan(x) & np.isnan(y))
        gone, rows_blanked = np.zeros_like(same), 0
        if blanked and "hrn_slug" in var:
            vb = var[var["meeting_date"] == day].set_index(key).sort_index()
            in_blank = np.array([(str(sl), float(rn)) in blanked if pd.notna(sl) and pd.notna(rn) else False
                                 for sl, rn in zip(vb["hrn_slug"], vb["race_no"])], dtype=bool)
            line_col = np.array([f in hrn_join.HRN_FEATURES for f in names], dtype=bool)
            gone = np.isnan(y) & ~np.isnan(x) & in_blank[:, None] & line_col[None, :]
            rows_blanked = int((in_blank & vb["hrn_row"].notna().to_numpy()).sum())
            same = same | gone
        moved_rows = ~same.all(axis=1)
        clash_markets = set(t.loc[today & later, "market_id"])
        in_clash = np.array([m in clash_markets for m in a.index.get_level_values("market_id")], dtype=bool)
        moved = {f: int(n) for f, n in zip(names, (~same).sum(axis=0)) if n}
        unexplained = int((moved_rows & ~in_clash).sum())
        out[day] = {"rows": int(len(a)), "first_off_uk": str(first_off),
                    "rows_scrambled": int(unknown.sum()),
                    "earlier_dated_rows_off_after_the_first_off": int((unknown & (kept["meeting_date"] < day)).sum()),
                    "features_checked": len(names), "hrn_rows_on_the_day": int(full.loc[full["meeting_date"] == day, "hrn_row"].notna().sum())
                    if "hrn_row" in full else None,
                    "hrn_races_with_a_line_blanked": len(blanked) if hrn_raw is not None else None,
                    "hrn_rows_in_those_races": rows_blanked if hrn_raw is not None else None,
                    "hrn_cells_gone_empty": int(gone.sum()) if hrn_raw is not None else None,
                    "name_clash_rows_on_the_day": int((today & later).sum()),
                    "rows_moved": int(moved_rows.sum()), "rows_moved_in_a_market_with_a_name_clash": int((moved_rows & in_clash).sum()),
                    "rows_moved_unexplained": unexplained, "features_that_moved": moved,
                    "nothing_moved": not moved, "ok": unexplained == 0}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--days", default="2019-06-15,2023-03-04,2026-09-12")
    ap.add_argument("--hrn", action="store_true", help="check the M2 features too (the HRN database from S3)")
    ap.add_argument("--hrn-db", help="a local HRN database in place of the S3 copy")
    ap.add_argument("--split-name-clashes", action="store_true")
    args = ap.parse_args(argv)
    from us import config
    if args.targets == "s3":
        from sources.common import Store
        full = Store().get_parquet(config.TARGETS_KEY)
    else:
        full = pd.read_parquet(args.targets)
    t = full[full["bsp"] > 1].copy()
    rep = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "fitted": "nothing: features only",
           "same_day_name_clashes": {"targets_table": clash_count(full), "rows_with_a_bsp": clash_count(t)}}
    raw = None
    if args.hrn or args.hrn_db:
        import tempfile

        from us import hrn_join
        path = args.hrn_db or tempfile.mkstemp(suffix=".sqlite")[1]
        if args.hrn_db or hrn_join.fetch_db(path):
            raw = hrn_join.read_entries(path)
            rep["hrn_entries_rows"] = int(len(raw))
            rep["hrn_card"] = hrn_join.incomplete_races(hrn_join.ml_features(hrn_join.declared(raw)))
        else:
            rep["hrn"] = "no HRN data found in S3"
    held = set(t["meeting_date"].astype(str))
    days = [x for x in args.days.split(",") if x in held]
    rep["days_not_held"] = [x for x in args.days.split(",") if x not in held]
    for split in ([True] if args.split_name_clashes else [False, True]):
        rep["leak_check_split_name_clashes" if split else "leak_check"] = leak_check(t, days, raw, split_clashes=split)
    print(json.dumps(rep, indent=1, default=str))
    worst = rep.get("leak_check") or rep["leak_check_split_name_clashes"]
    return 0 if all(v.get("ok") for v in worst.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
