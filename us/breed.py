"""Thoroughbreds only, under one name a track: the load-time filter for the US targets (US review, 4 Dec 2026;
reports/us_scorecard_1204.md: "The targets hold harness racing").

us/data.py drops harness on the RACE name (us.config.HARNESS_RE: Pace, Trot, Harness). Betfair also writes the breed
in the TRACK name, 'Meadow (Harness)' and 'Remp (Qh)', and those rows are in sources/us/bsp_targets.parquet. It also
writes one track several ways ('Charlt' to April 2021, 'Charles Town' after), so a horse's track record and the
track's code start again when the name changes. Nothing here rebuilds or rewrites the stored targets: a reader
(us/model.py, us/lay_study.py, us/score.py) passes the table through ``apply`` when it is asked to.

What is dropped, each with its own reason and count:

    the track name carries '(Harness)', or the word Harness without brackets      harness racing
    the track name carries '(Qh)'                                                 a quarter-horse meeting
    an unmarked spelling that us/track_canon.csv gives a breed                    proved on shared runners only
    an unmarked race at a spelling and distance band us/breed_distance.csv        proved on shared runners only
    gives a breed

What is renamed: a spelling that us/track_canon.csv merges into a canonical name. The file is written by
``python -m us.breed --evidence`` (us-breed.yml) from two things:

    us/track_canon_proposed.csv   every spelling held, and the track each is read as BY EYE (a proposal, no more)
    the targets                   for each spelling, the same horse's nearest other runs: where did its runners
                                  race just before and just after, within 90 days?

and a proposal becomes a merge only on one of two grounds, fixed before the evidence was read:

    abbreviation     the spelling, with Betfair's stray country tag '(Us)' taken off, is made from the canonical
                     name's words in order, each word giving its first letter and then any of its later letters
                     in order ('Charlt' = CHARLes Town, 'Prisled' = PResque ISLE Downs, 'Keenl' = KEENeLand), or
                     the canonical name is made that way from it, AND it is made that way from no other canonical
                     name in the file ('Sunp' fits Sunland Park and Sunray Park: not unambiguous)
    shared runners   of its runners' nearest runs at another spelling, half or more are at spellings of the proposed
                     track, on 20 or more such runs, in any of three reads: every run; the runs of the spelling's
                     first 60 days against the run before; the runs of its last 60 days against the run after

Everything else stays under Betfair's own spelling and is listed as unmerged. The evidence reads the horse's name,
the track, the day and the race's distance only: no price and no result.

The rule as first written (commit 18cb04f, us-breed.yml run 47336815973) took an abbreviation as the START of each
word only. That run left 'Keenl' out of Keeneland (a spring and autumn meeting: its runners' next runs are at other
tracks, 29% shared). The later-letters clause was added after reading that run, for that case and its misspelling
'Keenland'; the five other spellings it newly fits were already merged on shared runners. On the same run's
evidence the abbreviation ground was withdrawn for two spellings (runners_only in the proposals file): 'Sunrp' (its
runners' other runs are at 'Sunp', not at Sunray Park's spellings) and 'Turf' (Turfway's runners, 18 rows).

A breed is given to an unmarked spelling when half or more of its runners' nearest other runs (20 or more) are at
spellings Betfair marks with that breed, or at spellings that same rule has already given it (one further pass).
A breed is given to an unmarked spelling's races in a DISTANCE BAND under 850 metres when 90% or more of the
nearest other runs of the runners in them (20 or more) are under 800 metres or at a (Qh)-marked spelling:
thoroughbreds have no population that races only under half a mile, quarter horses race nowhere else. The read is
by spelling and band, so a short race at a track with no quarter horses (a two-year-old dash, a mistyped distance)
is kept. The first form of this read (run 47337862244) took a band across every track at once; it was replaced
before any model was fitted because it would have dropped 627 short rows at Mountaineer's spellings on other
tracks' evidence.

    python -m us.breed --evidence --out out/          # S3 in (read-only), out/track_canon.csv and the evidence
    python -m us.breed --evidence --targets t.parquet --out out/
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
CANON_FILE = HERE / "track_canon.csv"
DISTANCE_FILE = HERE / "breed_distance.csv"
PROPOSED_FILE = HERE / "track_canon_proposed.csv"

#: Betfair's own breed marks in a US track name
HARNESS_BRACKET_RE = re.compile(r"\(\s*harness\s*\)", re.I)
HARNESS_WORD_RE = re.compile(r"\bharness\b", re.I)
QH_RE = re.compile(r"\(\s*qh\s*\)", re.I)
#: the country tag that leaks into a few track names from Betfair's meeting name: '(Us)', '(Us', 'Us)', a last ' Us'
COUNTRY_TAG_RE = re.compile(r"\(\s*us\s*\)?|\bus\s*\)|\s+us\s*$", re.I)

R_HARNESS = "harness: the track name carries (Harness)"
R_HARNESS_WORD = "harness: the track name carries the word Harness without brackets"
R_QH = "quarter horse: the track name carries (Qh)"
R_HARNESS_FILE = "harness: an unmarked spelling of a harness track (shared runners, us/track_canon.csv)"
R_QH_FILE = "quarter horse: an unmarked spelling of a quarter-horse meeting (shared runners, us/track_canon.csv)"
R_QH_DISTANCE = "quarter horse: an unmarked race in a quarter-horse distance band (shared runners, us/breed_distance.csv)"
REASONS = (R_HARNESS, R_HARNESS_WORD, R_QH, R_HARNESS_FILE, R_QH_FILE, R_QH_DISTANCE)

#: the evidence rule (module docstring), fixed before the evidence run
NEIGHBOUR_DAYS = 90
EDGE_DAYS = 60
MIN_NEIGHBOURS = 20
MIN_SHARE = 0.5
TESTS = ("all", "head", "tail")
#: the distance bands (metres, from and up to) read for a breed, and the bar a band is given one on
DISTANCE_EDGES = [0, 250, 450, 700, 850, 950, 1100, 100000]
SHORT_M = 800
BAND_TOP_M = 850                 # no band above this is read for a breed: thoroughbreds race from 4 furlongs up
BAND_MIN_SHARE = 0.9
ALL_TRACKS = "*"                 # the row of us/breed_distance.csv that totals a band over every kept spelling


# ------------------------------------------------------------------------------------------------- names and marks

def marker(track) -> str | None:
    """The reason a track name is not thoroughbred racing by Betfair's own mark, or None."""
    s = str(track or "")
    if HARNESS_BRACKET_RE.search(s):
        return R_HARNESS
    if HARNESS_WORD_RE.search(s):
        return R_HARNESS_WORD
    if QH_RE.search(s):
        return R_QH
    return None


def clean(track) -> str:
    """A track name with the stray country tag and loose brackets taken off, single-spaced."""
    s = COUNTRY_TAG_RE.sub(" ", str(track or ""))
    s = re.sub(r"[()]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def abbreviates(short, full) -> bool:
    """True when ``short`` (letters only) is made from ``full``'s words in order: each word gives nothing, or its
    first letter and then any of its later letters in order; the first word must give its first letter.
    'Charlt' abbreviates 'Charles Town' and 'Keenl' abbreviates 'Keeneland'; 'Parx' does not abbreviate
    'Philadelphia', and 'Delaw' does not abbreviate 'Delta Downs' (the w is not the start of Downs). Three letters
    at least: a shorter text abbreviates too much."""
    s = _letters(clean(short))
    words = [w for w in (_letters(x) for x in clean(full).split()) if w]
    if len(s) < 3 or not words:
        return False
    reach = {0}                                    # the lengths of s that the words so far can spell
    for i, w in enumerate(words):
        new = set() if i == 0 else set(reach)      # the first word must give a letter
        for at in reach:
            if at >= len(s) or s[at] != w[0]:
                continue
            todo, seen = [(at + 1, 1)], set()      # (letters of s spelt, letters of w passed)
            while todo:
                a, p = todo.pop()
                if (a, p) in seen:
                    continue
                seen.add((a, p))
                new.add(a)
                if a < len(s):
                    todo += [(a + 1, q + 1) for q in range(p, len(w)) if w[q] == s[a]]
        reach = new
    return len(s) in reach


def related(a, b) -> bool:
    """One name abbreviates the other (either way round), or they are the same letters once cleaned."""
    return _letters(clean(a)) == _letters(clean(b)) or abbreviates(a, b) or abbreviates(b, a)


def unambiguous_abbreviation(spelling, canonical, canonicals) -> bool:
    """``spelling`` is related to ``canonical`` and to no other name in ``canonicals``."""
    if not related(spelling, canonical):
        return False
    return not any(related(spelling, c) for c in canonicals if c != canonical and c != spelling)


# ------------------------------------------------------------------------------------------------------ the map file

def read_csv(path: Path) -> list[dict]:
    text = "".join(ln for ln in Path(path).read_text().splitlines(keepends=True) if not ln.startswith("#"))
    return list(csv.DictReader(io.StringIO(text)))


def load_canon(path: Path | None = None) -> dict[str, dict]:
    """us/track_canon.csv as {Betfair's spelling: its row}. A missing file is an empty map: only Betfair's own
    marks are then used and no spelling is merged."""
    path = Path(path or CANON_FILE)
    if not path.exists():
        return {}
    return {r["betfair_track"]: r for r in read_csv(path)}


def load_distance_bands(path: Path | None = None) -> list[tuple[str, float, float, str]]:
    """us/breed_distance.csv's cells that carry a breed, as (Betfair's spelling, from, up to, breed). A missing
    file gives none."""
    path = Path(path or DISTANCE_FILE)
    if not path.exists():
        return []
    return [(r["betfair_track"], float(r["from_m"]), float(r["to_m"]), r["breed"]) for r in read_csv(path)
            if r.get("breed") and r["betfair_track"] != ALL_TRACKS]


def apply(t: pd.DataFrame, canon: dict[str, dict] | None = None,
          bands: list[tuple[str, float, float, str]] | None = None) -> tuple[pd.DataFrame, dict]:
    """The targets table -> thoroughbred rows under canonical track names, and the report.

    Dropped: a track name with Betfair's harness or quarter-horse mark, and a spelling the map gives a breed other
    than thoroughbred. Renamed: 'track' becomes the map's canonical name where the map merges the spelling;
    Betfair's own spelling is kept beside it as 'track_betfair'. A spelling the map does not hold is kept as it is
    and counted."""
    canon = load_canon() if canon is None else canon
    bands = load_distance_bands() if bands is None else bands
    d = t.copy()
    name = d["track"].astype("string")
    uniq = pd.Series(name.dropna().unique(), dtype="object")
    why = {}
    for s in uniq:
        m = marker(s)
        if m is None:
            b = (canon.get(s) or {}).get("breed", "")
            m = R_HARNESS_FILE if b == "harness" else R_QH_FILE if b == "quarter horse" else None
        why[s] = m
    reason = name.map(why).astype("object")
    if bands and "distance_m" in d:
        dist = pd.to_numeric(d["distance_m"], errors="coerce")
        for spelling, lo, hi, breed_name in bands:
            if breed_name == "quarter horse":
                reason = reason.where(~(reason.isna() & (name == spelling) & (dist >= lo) & (dist < hi)), R_QH_DISTANCE)
    has_bsp = (d["bsp"] > 1) if "bsp" in d else pd.Series(False, index=d.index)
    rep: dict = {"rows_in": int(len(d)), "rows_in_with_a_bsp": int(has_bsp.sum()),
                 "dropped": {}, "dropped_with_a_bsp": {}, "dropped_by_track": {}}
    for r in REASONS:
        m = reason == r
        rep["dropped"][r] = int(m.sum())
        rep["dropped_with_a_bsp"][r] = int((m & has_bsp).sum())
    gone = reason.notna()
    by = d.loc[gone].groupby([name[gone], reason[gone]]).size().sort_values(ascending=False)
    rep["dropped_by_track"] = [{"track": str(k), "reason": r, "rows": int(v)} for (k, r), v in by.items()]
    all_gone = set(name[gone].unique()) - set(name[~gone].dropna().unique())      # spellings with no row left
    d = d.loc[~gone].copy()
    d["track_betfair"] = d["track"]
    to = {s: r["canonical"] for s, r in canon.items() if r.get("merged") == "yes" and r.get("canonical")}
    renamed = d["track"].map(to)
    moved = renamed.notna() & (renamed != d["track"])
    d["track"] = renamed.where(renamed.notna(), d["track"])
    kept = pd.Series(d["track_betfair"].dropna().unique(), dtype="object")
    groups: dict[str, dict] = {}
    for s, n in d.loc[moved].groupby("track_betfair").size().items():
        groups.setdefault(to[s], {})[str(s)] = int(n)
    rep["rows_out"] = int(len(d))
    rep["rows_out_with_a_bsp"] = int(((d["bsp"] > 1).sum()) if "bsp" in d else 0)
    rep["rows_in_minus_out_equals_dropped"] = rep["rows_in"] - rep["rows_out"] == sum(rep["dropped"].values())
    rep["tracks"] = {"spellings_in": int(len(uniq)), "spellings_dropped": int(len(all_gone)),
                     "spellings_kept": int(len(kept)), "names_out": int(d["track"].nunique()),
                     "spellings_merged_into_another_name": int(sum(len(v) for v in groups.values())),
                     "rows_renamed": int(moved.sum())}
    rep["merged"] = {c: dict(sorted(v.items(), key=lambda kv: -kv[1])) for c, v in sorted(groups.items())}
    rep["unmerged_proposals"] = {str(s): {"proposed": canon[s].get("proposed_canonical"), "why": canon[s].get("basis"),
                                          "rows": int((d["track_betfair"] == s).sum())}
                                 for s in sorted(kept) if s in canon and canon[s].get("merged") != "yes"
                                 and canon[s].get("proposed_canonical") not in ("", None, s)}
    rep["spellings_not_in_the_map"] = sorted(str(s) for s in kept if s not in canon) if canon else "no map file"
    rep["map_file"] = {"spellings": len(canon), "merges": len(to), "distance_cells": len(bands)}
    return d, rep


# --------------------------------------------------------------------------------------------------- the evidence

def neighbours(t: pd.DataFrame, days: int = NEIGHBOUR_DAYS) -> pd.DataFrame:
    """One row a (run, nearest other run of the same name) where the other run is at ANOTHER spelling and within
    ``days``: track, other, side ('prev' or 'next'), date. A run is a name on a day at a track."""
    d = t[["horse_norm", "track", "meeting_date"]].dropna().copy()
    d["date"] = pd.to_datetime(d["meeting_date"])
    d = d.drop_duplicates(["horse_norm", "date", "track"]).sort_values(["horse_norm", "date", "track"], kind="mergesort")
    g = d.groupby("horse_norm", sort=False)
    out = []
    for side, k in (("prev", 1), ("next", -1)):
        o = pd.DataFrame({"track": d["track"], "date": d["date"], "other": g["track"].shift(k),
                          "gap": (d["date"] - g["date"].shift(k)).dt.days.abs()})
        o = o[o["other"].notna() & (o["other"] != o["track"]) & (o["gap"] <= days) & (o["gap"] > 0)]
        out.append(o.assign(side=side))
    return pd.concat(out, ignore_index=True)


def _read(nb: pd.DataFrame, span: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three reads of the neighbour table: every run; a spelling's first EDGE_DAYS against the run before; its
    last EDGE_DAYS against the run after."""
    first, last = nb["track"].map(span["first"]), nb["track"].map(span["last"])
    head = nb[(nb["side"] == "prev") & (nb["date"] <= first + pd.Timedelta(days=EDGE_DAYS))]
    tail = nb[(nb["side"] == "next") & (nb["date"] >= last - pd.Timedelta(days=EDGE_DAYS))]
    return {"all": nb, "head": head, "tail": tail}


def evidence(t: pd.DataFrame, proposed: list[dict]) -> tuple[list[dict], dict]:
    """Every spelling held with its marks, its proposal and the shared-runner reads: the rows of us/track_canon.csv."""
    prop = {r["betfair_track"]: (r.get("proposed_canonical") or r["betfair_track"]) for r in proposed}
    runners_only = {r["betfair_track"] for r in proposed if r.get("runners_only") == "yes"}
    d = t[t["track"].notna()].copy()
    d["date"] = pd.to_datetime(d["meeting_date"])
    span = d.groupby("track")["date"].agg(first="min", last="max")
    rows = d.groupby("track").size()
    with_bsp = d[d["bsp"] > 1].groupby("track").size() if "bsp" in d else pd.Series(dtype=int)
    nb = neighbours(d)
    group = lambda s: prop.get(s, s)
    nb["other_group"] = nb["other"].map(group)
    nb["other_mark"] = nb["other"].map(lambda s: "harness" if marker(s) in (R_HARNESS, R_HARNESS_WORD)
                                       else "quarter horse" if marker(s) == R_QH else "")
    reads = _read(nb, span)
    canonicals = sorted(c for c in set(prop.values()) if marker(c) is None)     # a marked name is no thoroughbred track
    out, proven = [], {}
    for s in sorted(rows.index):
        c = group(s)
        mk = marker(s)
        r = {"betfair_track": s, "proposed_canonical": c, "rows": int(rows[s]), "rows_with_a_bsp": int(with_bsp.get(s, 0)),
             "first_day": span.loc[s, "first"].date().isoformat(), "last_day": span.loc[s, "last"].date().isoformat(),
             "mark": {R_HARNESS: "harness", R_HARNESS_WORD: "harness", R_QH: "quarter horse"}.get(mk, "")}
        best = {"own": 0.0, "harness": 0.0, "quarter horse": 0.0}
        for name in TESTS:
            g = reads[name]
            g = g[g["track"] == s]
            n = int(len(g))
            own = int((g["other_group"] == c).sum())
            r[f"n_{name}"], r[f"own_{name}"] = n, own
            r[f"harness_{name}"] = int((g["other_mark"] == "harness").sum())
            r[f"qh_{name}"] = int((g["other_mark"] == "quarter horse").sum())
            top = g["other"].value_counts().head(3)
            r[f"top_{name}"] = "; ".join(f"{k} {int(v)}" for k, v in top.items())
            if n >= MIN_NEIGHBOURS:
                best["own"] = max(best["own"], own / n)
                best["harness"] = max(best["harness"], r[f"harness_{name}"] / n)
                best["quarter horse"] = max(best["quarter horse"], r[f"qh_{name}"] / n)
        r.update(decide(s, c, canonicals, best, abbreviation=s not in runners_only))
        r["_best_own"] = best["own"]
        if not mk and r["breed"]:
            proven[s] = r["breed"]
        out.append(r)
    # one further pass: a spelling the first pass gave a breed counts as that breed for its neighbours
    # ('Dover (Us) Downs': its runners' other runs are at 'Doverd', which the first pass proved harness)
    if proven:
        nb["other_mark2"] = nb["other_mark"].where(nb["other_mark"] != "", nb["other"].map(proven).fillna(""))
        reads2 = _read(nb, span)
        for r in out:
            s = r["betfair_track"]
            if r["mark"] or r["breed"]:
                continue
            best = {"own": r["_best_own"], "harness": 0.0, "quarter horse": 0.0}
            for name in TESTS:
                g = reads2[name]
                g = g[g["track"] == s]
                if len(g) >= MIN_NEIGHBOURS:
                    for breed_name in ("harness", "quarter horse"):
                        best[breed_name] = max(best[breed_name], float((g["other_mark2"] == breed_name).mean()))
            second = decide(s, r["proposed_canonical"], canonicals, best, abbreviation=s not in runners_only)
            if second["breed"]:
                second["basis"] = second["basis"].replace("spellings Betfair marks as", "spellings Betfair marks, or the first pass proved, as")
                r.update(second)
    for r in out:
        r.pop("_best_own", None)
    info = {"spellings": len(out), "neighbour_rows": int(len(nb)),
            "spellings_not_in_the_proposals": sorted(s for s in rows.index if s not in prop),
            "proposals_not_in_the_targets": sorted(s for s in prop if s not in rows.index)}
    return out, info


def decide(spelling: str, proposed: str, canonicals: list[str], best: dict, abbreviation: bool = True) -> dict:
    """The rule of the module docstring on one spelling: its breed, whether it is merged, and why.

    ``best`` holds, over the reads with MIN_NEIGHBOURS runs or more, the highest share of the spelling's nearest
    other runs that sit at the proposed track ('own'), at harness-marked spellings and at (Qh)-marked spellings."""
    mk = marker(spelling)
    if mk:
        return {"breed": "harness" if mk != R_QH else "quarter horse", "canonical": spelling, "merged": "no",
                "basis": "Betfair's own mark in the track name: dropped"}
    for breed in ("harness", "quarter horse"):
        if best[breed] >= MIN_SHARE:
            return {"breed": breed, "canonical": spelling, "merged": "no",
                    "basis": f"shared runners: {best[breed]:.0%} of its runners' nearest other runs are at "
                             f"spellings Betfair marks as {breed}: dropped"}
    if proposed == spelling:
        return {"breed": "", "canonical": spelling, "merged": "no", "basis": "its own name"}
    shared = best["own"] >= MIN_SHARE
    abbr = abbreviation and unambiguous_abbreviation(spelling, proposed, canonicals)
    if shared or abbr:
        why = []
        if abbr:
            why.append("unambiguous abbreviation")
        if shared:
            why.append(f"shared runners {best['own']:.0%}")
        elif best["own"] > 0:
            why.append(f"shared runners {best['own']:.0%}, below the bar")
        return {"breed": "", "canonical": proposed, "merged": "yes", "basis": "; ".join(why)}
    amb = related(spelling, proposed)
    return {"breed": "", "canonical": spelling, "merged": "no",
            "basis": ("UNMERGED: " + ("the abbreviation ground is withdrawn for this spelling (the proposals file)" if not abbreviation
                                      else "the abbreviation fits more than one track" if amb else "not an abbreviation")
                      + (f"; shared runners {best['own']:.0%}, below the bar" if best["own"] > 0
                         else f"; fewer than {MIN_NEIGHBOURS} nearest other runs, or none at the proposed track"))}


def distance_evidence(t: pd.DataFrame, canon: dict[str, dict]) -> list[dict]:
    """The rows of us/breed_distance.csv. For the rows left once the marked and proved spellings are out, by
    spelling and distance band: the same name's nearest runs before and after (any track, within NEIGHBOUR_DAYS),
    and how many of them are under SHORT_M or at a (Qh)-marked spelling. A spelling's band under BAND_TOP_M is
    given 'quarter horse' on BAND_MIN_SHARE of MIN_NEIGHBOURS runs or more. An ALL_TRACKS row totals each band."""
    d = t[["horse_norm", "track", "meeting_date", "distance_m"]].dropna(subset=["horse_norm", "track"]).copy()
    d["date"] = pd.to_datetime(d["meeting_date"])
    d["dist"] = pd.to_numeric(d["distance_m"], errors="coerce")
    d["qh"] = d["track"].map(lambda s: marker(s) == R_QH)
    out_spellings = {s for s in d["track"].unique() if marker(s) or (canon.get(s) or {}).get("breed")}
    d["kept"] = ~d["track"].isin(out_spellings)
    d = d.sort_values(["horse_norm", "date", "track"], kind="mergesort")
    g = d.groupby("horse_norm", sort=False)
    parts = []
    for k in (1, -1):
        o = pd.DataFrame({"track": d["track"], "dist": d["dist"], "kept": d["kept"], "o_dist": g["dist"].shift(k),
                          "o_qh": g["qh"].shift(k), "gap": (d["date"] - g["date"].shift(k)).dt.days.abs()})
        parts.append(o[o["kept"] & o["dist"].notna() & o["gap"].notna() & (o["gap"] > 0) & (o["gap"] <= NEIGHBOUR_DAYS)])
    nb = pd.concat(parts, ignore_index=True)
    nb["hit"] = (nb["o_dist"] < SHORT_M) | (nb["o_qh"] == True)                      # noqa: E712
    kept = d[d["kept"] & d["dist"].notna()].copy()
    labels = [f"{lo}-{hi}" for lo, hi in zip(DISTANCE_EDGES[:-1], DISTANCE_EDGES[1:])]
    for x in (kept, nb):
        x["band"] = pd.cut(x["dist"], DISTANCE_EDGES, right=False, labels=labels).astype(str)
    n_rows = kept.groupby(["track", "band"]).size()
    agg = nb.groupby(["track", "band"])["hit"].agg(["size", "sum"])

    def line(track, band, rows_, n, hit, read: bool) -> dict:
        lo, hi = (int(x) for x in band.split("-"))
        share = hit / n if n else 0.0
        return {"betfair_track": track, "from_m": lo, "to_m": hi, "rows": int(rows_), "nearest_other_runs": int(n),
                "under_800m_or_qh_marked": int(hit), "share": round(share, 4),
                "breed": "quarter horse" if read and hi <= BAND_TOP_M and n >= MIN_NEIGHBOURS and share >= BAND_MIN_SHARE else ""}
    rows = []
    for band in labels:                             # the totals first: every band, for the table
        k = kept["band"] == band
        m = nb[nb["band"] == band]
        rows.append(line(ALL_TRACKS, band, k.sum(), len(m), m["hit"].sum(), read=False))
    short = [b for b in labels if int(b.split("-")[1]) <= BAND_TOP_M]
    for (track, band), n in sorted(n_rows.items()):  # then each spelling's short bands
        if band in short:
            size, hit = (agg.loc[(track, band)] if (track, band) in agg.index else (0, 0))
            rows.append(line(track, band, n, size, hit, read=True))
    return rows


DISTANCE_COLUMNS = ["betfair_track", "from_m", "to_m", "rows", "nearest_other_runs", "under_800m_or_qh_marked", "share", "breed"]
DISTANCE_HEAD = """# Short races at spellings with no breed mark and no proved breed in the US targets, with the shared-runner read of
# each spelling and distance band (metres: from, and up to but not including). WRITTEN BY
# `python -m us.breed --evidence` ({run}); do not edit by hand.
# rows: the rows in the cell. nearest_other_runs: the same names' nearest runs before and after, within 90 days, at
# any track. under_800m_or_qh_marked: how many of those are under 800 metres or at a (Qh)-marked spelling. breed
# 'quarter horse': share 0.9 or more on 20 or more runs; us/breed.py drops those rows under --thoroughbred-only.
# Blank: kept. betfair_track '*': the band over every such spelling, for reference; never used to drop a row.
"""


def breed_profile(t: pd.DataFrame) -> dict:
    """What else in the table could mark a breed: the race names and distances under each of Betfair's marks, and
    the names that run both under a mark and without one. Descriptive: no rule is taken from it here."""
    d = t[t["track"].notna()].copy()
    d["mark"] = d["track"].map(lambda s: {R_HARNESS: "harness", R_HARNESS_WORD: "harness", R_QH: "quarter horse"}
                               .get(marker(s), "no mark"))
    out: dict = {}
    for m, g in d.groupby("mark"):
        dist = pd.to_numeric(g["distance_m"], errors="coerce")
        out[m] = {"rows": int(len(g)), "markets": int(g["market_id"].nunique()), "tracks": int(g["track"].nunique()),
                  "distance_missing": int(dist.isna().sum()),
                  "distance_m_quantiles": {q: (None if dist.notna().sum() == 0 else round(float(dist.quantile(p)), 1))
                                           for q, p in (("p01", .01), ("p10", .1), ("p50", .5), ("p90", .9), ("p99", .99))},
                  "distance_under_800m": int((dist < 800).sum()),
                  "distance_m_most_common": {str(k): int(v) for k, v in dist.round(0).value_counts().head(12).items()},
                  "race_type_most_common": {str(k): int(v) for k, v in g["race_type"].astype(str).value_counts().head(25).items()}}
    plain = d[d["mark"] == "no mark"]
    dist = pd.to_numeric(plain["distance_m"], errors="coerce")
    short = plain[dist < 800]
    out["no_mark_under_800m_by_track"] = {str(k): int(v) for k, v in short.groupby("track").size().sort_values(ascending=False).head(40).items()}
    names = {m: set(g["horse_norm"].dropna()) for m, g in d.groupby("mark")}
    tb = names.get("no mark", set())
    out["names_shared_with_unmarked_rows"] = {m: {"names": len(s), "also_run_unmarked": len(s & tb)}
                                              for m, s in names.items() if m != "no mark"}
    marked = set().union(*[s for m, s in names.items() if m != "no mark"]) if len(names) > 1 else set()
    out["unmarked_rows_whose_name_also_runs_under_a_mark"] = int(plain["horse_norm"].isin(marked).sum())
    return out


CANON_COLUMNS = ["betfair_track", "canonical", "merged", "breed", "basis", "proposed_canonical", "mark", "rows",
                 "rows_with_a_bsp", "first_day", "last_day"] + [f"{k}_{n}" for n in TESTS for k in ("n", "own", "harness", "qh", "top")]


def write_canon(rows: list[dict], path: Path, head: str) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CANON_COLUMNS, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    Path(path).write_text(head + buf.getvalue())


CANON_HEAD = """# Betfair's US track name, exactly as written in sources/us/bsp_targets.parquet 'track' -> the canonical name
# us/breed.py gives it, and its breed where it is not thoroughbred racing. WRITTEN BY `python -m us.breed --evidence`
# ({run}); do not edit by hand: change us/track_canon_proposed.csv or the rule in us/breed.py and run it again.
# merged: 'yes' = 'track' becomes 'canonical' under --thoroughbred-only. breed: 'harness' or 'quarter horse' = the
# rows are dropped; blank = kept. basis: the ground (us/breed.py's docstring). n_/own_/harness_/qh_/top_ columns:
# the shared-runner reads (all = every run; head = the spelling's first 60 days against the run before; tail = its
# last 60 days against the run after): nearest other runs within 90 days at another spelling, how many of them at
# the proposed track's spellings, at harness-marked and at (Qh)-marked spellings, and the three commonest.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evidence", action="store_true", help="read the targets and write track_canon.csv with its evidence")
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--out", default="out", help="a local folder for track_canon.csv and us_breed_evidence.json")
    ap.add_argument("--run", default="a local run", help="the run's name, written into the file's header")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not a.evidence:
        ap.error("nothing to do: pass --evidence")
    from us import config
    if a.targets == "s3":
        from sources.common import Store
        t = Store().get_parquet(config.TARGETS_KEY)
    else:
        t = pd.read_parquet(a.targets)
    if t is None:
        print(json.dumps({"error": f"no data found: {config.TARGETS_KEY}"}))
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, info = evidence(t, read_csv(PROPOSED_FILE))
    write_canon(rows, out / "track_canon.csv", CANON_HEAD.format(run=a.run))
    canon = {r["betfair_track"]: {k: str(v) for k, v in r.items()} for r in rows}
    dist_rows = distance_evidence(t, canon)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=DISTANCE_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(dist_rows)
    (out / "breed_distance.csv").write_text(DISTANCE_HEAD.format(run=a.run) + buf.getvalue())
    bands = [(r["betfair_track"], float(r["from_m"]), float(r["to_m"]), r["breed"]) for r in dist_rows if r["breed"]]
    _, applied = apply(t, canon, bands)
    kept_rows = [r for r in rows if not r["mark"] and not r["breed"]]
    residual = {"nearest_other_runs_at_harness_marked_spellings": int(sum(r["harness_all"] for r in kept_rows)),
                "nearest_other_runs_at_qh_marked_spellings": int(sum(r["qh_all"] for r in kept_rows)),
                "nearest_other_runs": int(sum(r["n_all"] for r in kept_rows)),
                "spellings_with_most_harness_neighbours": {r["betfair_track"]: [r["harness_all"], r["n_all"]] for r in
                                                           sorted(kept_rows, key=lambda r: -r["harness_all"])[:10]}}
    rep = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "run": a.run,
           "reads": "horse name, track, day, race name and distance only: no price and no result",
           "targets": {"rows": int(len(t)), "dates": [str(t["meeting_date"].min()), str(t["meeting_date"].max())]},
           "rule": {"neighbour_days": NEIGHBOUR_DAYS, "edge_days": EDGE_DAYS, "min_neighbours": MIN_NEIGHBOURS,
                    "min_share": MIN_SHARE},
           "evidence": info, "distance_bands": [r for r in dist_rows if r["betfair_track"] == ALL_TRACKS],
           "distance_cells_given_a_breed": len(bands),
           "short_rows_kept": {"rows": int(sum(r["rows"] for r in dist_rows if r["betfair_track"] != ALL_TRACKS and not r["breed"])),
                               "largest": [[r["betfair_track"], r["from_m"], r["to_m"], r["rows"], r["nearest_other_runs"], r["share"]]
                                           for r in sorted((r for r in dist_rows if r["betfair_track"] != ALL_TRACKS and not r["breed"]),
                                                           key=lambda r: -r["rows"])[:25]]},
           "applied": applied,
           "kept_spellings_residual": residual, "breed_profile": breed_profile(t)}
    (out / "us_breed_evidence.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
