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

What is renamed: a spelling that us/track_canon.csv merges into a canonical name. The file is written by
``python -m us.breed --evidence`` (us-breed.yml) from two things:

    us/track_canon_proposed.csv   every spelling held, and the track each is read as BY EYE (a proposal, no more)
    the targets                   for each spelling, the same horse's nearest other runs: where did its runners
                                  race just before and just after, within 90 days?

and a proposal becomes a merge only on one of two grounds, fixed before the evidence was read:

    abbreviation     the spelling, with Betfair's stray country tag '(Us)' taken off, is made of the starts of the
                     canonical name's words in order ('Charlt' = CHARLes Town, 'Prisled' = PResque ISLE Downs), or
                     the canonical name is made that way from it, AND it is made that way from no other canonical
                     name in the file ('Sunp' fits Sunland Park and Sunray Park: not unambiguous)
    shared runners   of its runners' nearest runs at another spelling, half or more are at spellings of the proposed
                     track, on 20 or more such runs, in any of three reads: every run; the runs of the spelling's
                     first 60 days against the run before; the runs of its last 60 days against the run after

Everything else stays under Betfair's own spelling and is listed as unmerged. The evidence reads the horse's name,
the track and the day only: no price and no result.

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
REASONS = (R_HARNESS, R_HARNESS_WORD, R_QH, R_HARNESS_FILE, R_QH_FILE)

#: the evidence rule (module docstring), fixed before the evidence run
NEIGHBOUR_DAYS = 90
EDGE_DAYS = 60
MIN_NEIGHBOURS = 20
MIN_SHARE = 0.5
TESTS = ("all", "head", "tail")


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
    """True when ``short`` (letters only) is the starts of ``full``'s words, in order: each word gives its first
    k letters, k of 0 or more, and the first word at least one. 'Charlt' abbreviates 'Charles Town'; 'Parx' does
    not abbreviate 'Philadelphia'. Three letters at least: a shorter text abbreviates too much."""
    s = _letters(clean(short))
    words = [w for w in (_letters(x) for x in clean(full).split()) if w]
    if len(s) < 3 or not words:
        return False
    reach = {0}                                    # the lengths of s that the words so far can spell
    for i, w in enumerate(words):
        new = set() if i == 0 else set(reach)      # the first word must give a letter
        for at in reach:
            k = 0
            while at + k < len(s) and k < len(w) and s[at + k] == w[k]:
                k += 1
                new.add(at + k)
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


def apply(t: pd.DataFrame, canon: dict[str, dict] | None = None) -> tuple[pd.DataFrame, dict]:
    """The targets table -> thoroughbred rows under canonical track names, and the report.

    Dropped: a track name with Betfair's harness or quarter-horse mark, and a spelling the map gives a breed other
    than thoroughbred. Renamed: 'track' becomes the map's canonical name where the map merges the spelling;
    Betfair's own spelling is kept beside it as 'track_betfair'. A spelling the map does not hold is kept as it is
    and counted."""
    canon = load_canon() if canon is None else canon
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
    has_bsp = (d["bsp"] > 1) if "bsp" in d else pd.Series(False, index=d.index)
    rep: dict = {"rows_in": int(len(d)), "rows_in_with_a_bsp": int(has_bsp.sum()),
                 "dropped": {}, "dropped_with_a_bsp": {}, "dropped_by_track": {}}
    for r in REASONS:
        m = reason == r
        rep["dropped"][r] = int(m.sum())
        rep["dropped_with_a_bsp"][r] = int((m & has_bsp).sum())
    gone = reason.notna()
    by = d.loc[gone].groupby(name[gone]).size().sort_values(ascending=False)
    rep["dropped_by_track"] = {str(k): {"rows": int(v), "reason": why[k]} for k, v in by.items()}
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
    rep["tracks"] = {"spellings_in": int(len(uniq)), "spellings_dropped": int(len(by)),
                     "spellings_kept": int(len(kept)), "names_out": int(d["track"].nunique()),
                     "spellings_merged_into_another_name": int(sum(len(v) for v in groups.values())),
                     "rows_renamed": int(moved.sum())}
    rep["merged"] = {c: dict(sorted(v.items(), key=lambda kv: -kv[1])) for c, v in sorted(groups.items())}
    rep["unmerged_proposals"] = {str(s): {"proposed": canon[s].get("proposed_canonical"), "why": canon[s].get("basis"),
                                          "rows": int((d["track_betfair"] == s).sum())}
                                 for s in sorted(kept) if s in canon and canon[s].get("merged") != "yes"
                                 and canon[s].get("proposed_canonical") not in ("", None, s)}
    rep["spellings_not_in_the_map"] = sorted(str(s) for s in kept if s not in canon) if canon else "no map file"
    rep["map_file"] = {"spellings": len(canon), "merges": len(to)}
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
    out = []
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
        r.update(decide(s, c, canonicals, best))
        out.append(r)
    info = {"spellings": len(out), "neighbour_rows": int(len(nb)),
            "spellings_not_in_the_proposals": sorted(s for s in rows.index if s not in prop),
            "proposals_not_in_the_targets": sorted(s for s in prop if s not in rows.index)}
    return out, info


def decide(spelling: str, proposed: str, canonicals: list[str], best: dict) -> dict:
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
    abbr = unambiguous_abbreviation(spelling, proposed, canonicals)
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
            "basis": ("UNMERGED: " + ("the abbreviation fits more than one track" if amb else "not an abbreviation")
                      + (f"; shared runners {best['own']:.0%}, below the bar" if best["own"] > 0
                         else f"; fewer than {MIN_NEIGHBOURS} nearest other runs, or none at the proposed track"))}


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
    _, applied = apply(t, canon)
    rep = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "run": a.run,
           "reads": "horse name, track, day, race name and distance only: no price and no result",
           "targets": {"rows": int(len(t)), "dates": [str(t["meeting_date"].min()), str(t["meeting_date"].max())]},
           "rule": {"neighbour_days": NEIGHBOUR_DAYS, "edge_days": EDGE_DAYS, "min_neighbours": MIN_NEIGHBOURS,
                    "min_share": MIN_SHARE},
           "evidence": info, "applied": applied, "breed_profile": breed_profile(t)}
    (out / "us_breed_evidence.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
