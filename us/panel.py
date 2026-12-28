"""The US forward panel: HRN Power Picks and Cramer's Projected Speed Rating beside the Betfair field, one row a
runner, built without a result (US review, 4 Dec 2026, roadmap item 9; ledger us-benter-hrn-psr-1205).

For each US race where we hold HRN Power Picks the panel holds every runner Betfair lists for the race, with

    hrn_rank, hrn_r1..hrn_r4, in_top4     HRN's four ranked picks as dummies (0 on every other runner)
    hrn_score, hrn_score_z                HRN's score (low is best) and its z within the four printed scores, signed
                                          so that above zero is the better pick; 0 outside the four
    hrn_lead, hrn_r1_lead                 rank 2's score less rank 1's; hrn_r1_lead is that lead in tens of points on
                                          the rank 1 row and 0 elsewhere (a race constant says nothing in a
                                          within-race logit, so the lead enters on the horse it speaks for)
    psr, psr_z, psr_rank, psr_fts         where a Cramer file is held for the card: the Projected Speed Rating, its z
                                          and rank within the race over the WHOLE field as the file lists it (every
                                          runner not marked scratched that has a figure); psr_fts is 1 for a
                                          first-time starter (no figure; z 0)

The join is on the meeting date, the track (us/track_map.csv, column hrn_code), the race number and the program
number, with the name checked (us.backtest_picks.cloth_key and us.benter.name_key, by import); a name HRN cut short
(name_truncated, or a trailing ellipsis) finds its horse by prefix, a name printed whole must be the whole name.
Betfair's US price files carry no cloth number, so against the targets the match is by name within the race. A pick that Betfair does not list (a scratch) is counted and the race kept while at least two
of the four picks are found; a program number that finds another horse drops the race.

Two rules are code:

  - the stamp: a file is used only when we can show we held it BEFORE the card's first post (the earlier of the
    first post time HRN prints and Betfair's first scheduled off for the meeting). The stamp is the row's
    fetched_at_utc (us/power_picks.py and us/cramer_parse.py write the time a file's bytes were first stored), else
    the S3 object's time (the earliest stored version with the same bytes, where the bucket keeps versions). Every
    row carries its stamp and where it came from; a file stamped later, or with no stamp, is dropped and counted;
  - no result: the builder reads SPINE_COLUMNS of the Betfair targets and nothing else, the frame it returns is
    checked against FORBIDDEN (no BSP, no result, no traded volume), and the report holds counts only. The BSP and
    the result are joined in outcomes(), the last step of the one registered read, and are never printed here.

    python -m us.panel --counts                      # S3 in; the panel by date to sources/us/panel/, counts out
    python -m us.panel --counts --no-store           # the same, nothing written
    python -m us.panel --read --tag us-benter-hrn-psr-1205 --block hrn      # the registered read of one block, once
    python -m us.panel --export-inputs <winchell_ea_ratings>/contests       # rebuild us/panel_inputs/

Cards before 5 Dec 2026 (FORWARD_FROM) are kept for the join-rate check and never enter a read: the Power Picks
parser was fixed on 4 Dec 2026 (us/power_picks_parse.py), and the registration is forward.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from us import benter

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "panel_inputs"
PP_HISTORY = INPUTS / "power_picks_history.csv.gz"
CRAMER_HISTORY = INPUTS / "cramer_history.csv.gz"
#: Cramer files parsed in winchell_ea_ratings from 4 Dec 2026, each row stamped with the first commit that held it.
#: Forward rows, apart from the history (us/panel_inputs/README.md): refreshed by --export-cramer-forward
CRAMER_FORWARD = INPUTS / "cramer_forward.csv.gz"
CRAMER_FORWARD_FROM = "2026-12-04"
TRACK_MAP = HERE / "track_map.csv"

PP_PARSED_PREFIX = "us/power_picks/parsed"
PP_RAW_PREFIX = "us/power_picks/raw"
CRAMER_PARSED_PREFIX = "us/cramer/parsed"
CRAMER_RAW_PREFIX = "us/cramer/raw"
PANEL_PREFIX = "us/panel"

#: the Power Picks parser fix was merged on this date; cards from FORWARD_FROM on are the registered sample
PARSER_FIX = "2026-12-04"
FORWARD_FROM = "2026-12-05"
#: a race is kept when at least this many of HRN's four picks are in the Betfair field. Betfair's US price files
#: carry no cloth number, so nothing but the names says the race is the same race: one name of four is not enough
#: (run 47330617522: MNR 15 Nov race 8 shared one name of four with a Betfair field of ten), two scratches of four
#: is rare but real
MIN_PICKS_FOUND = 2
#: all the builder reads from the Betfair targets: who runs where and the scheduled off. No price, no result.
SPINE_COLUMNS = ("market_id", "selection_id", "horse", "cloth", "track", "meeting_date", "race_no", "off_uk")
#: what the read's last step adds, and nothing before it may hold
OUTCOME_KEYS = ("market_id", "selection_id", "bsp", "won")
#: (a program number is a result in the DRF file us/benter.py guards against; here it is the printed card's)
FORBIDDEN = frozenset((benter.OUTCOME_COLUMNS - {"prog", "program"})
                      | {"bsp", "bsp_place", "place_bsp", "pp_vol", "ip_vol", "ipmin", "ipmax", "p_bsp", "ltp", "sp"})
PP_COLUMNS = ("file", "file_sha256_16", "track_code", "track_name", "date", "title_date", "race", "post_time_et",
              "program", "horse", "name_truncated", "ml", "pick_rank", "score")
CRAMER_COLUMNS = ("track", "date", "race", "program", "pp", "horse", "scratched", "dslr", "ml", "factors", "psr",
                  "post_time", "file")
RACE_REASONS = ("track not mapped", "date not in the Betfair targets", "meeting not on Betfair that day",
                "race not found", "more than one Betfair market for the race", "ranks 1 to 4 not held once each",
                "name disagrees (the program number finds another horse)", "fewer than two picks found in the Betfair field",
                "no stamp", "stamped at or after first post")
PANEL_COLUMNS = ("date", "track_code", "race", "bf_track", "market_id", "selection_id", "bf_horse", "cloth",
                 "forward", "first_post_utc", "first_post_source", "hrn_source", "hrn_stamp_utc", "hrn_stamp_source",
                 "hrn_rank", "hrn_r1", "hrn_r2", "hrn_r3", "hrn_r4", "in_top4", "hrn_score", "hrn_score_z",
                 "hrn_lead", "hrn_r1_lead", "hrn_matched_by", "cramer_stamp_utc", "cramer_stamp_source", "psr_held",
                 "psr_race_whole", "psr", "psr_fts", "psr_missing", "psr_z", "psr_rank", "psr_field",
                 "cramer_scratched")
ET, UK, UTC = ZoneInfo("America/New_York"), ZoneInfo("Europe/London"), timezone.utc
STAMP = "%Y-%m-%dT%H:%M:%SZ"


# ------------------------------------------------------------------------------------------------------------ guards

def assert_outcome_free(df: pd.DataFrame) -> pd.DataFrame:
    bad = sorted(c for c in df.columns if str(c).lower() in FORBIDDEN)
    if bad:
        raise ValueError(f"the panel may not hold {bad}: results and prices are joined in the read's last step only")
    return df


def spine(targets: pd.DataFrame) -> pd.DataFrame:
    """The targets with every column outside SPINE_COLUMNS dropped: the builder cannot read a price or a result."""
    t = targets[list(SPINE_COLUMNS)].copy()
    t["meeting_date"] = t["meeting_date"].astype(str)
    t["track_l"] = t["track"].astype(str).str.strip().str.lower()
    t["race_no"] = pd.to_numeric(t["race_no"], errors="coerce")
    return t


def outcomes(targets: pd.DataFrame) -> pd.DataFrame:
    """The read's last step, and the only place a BSP or a result is taken: one row a Betfair runner."""
    return targets[list(OUTCOME_KEYS)].drop_duplicates(["market_id", "selection_id"])


# ------------------------------------------------------------------------------------------------------------- times

def post_utc(day: str, hhmm: str) -> datetime | None:
    """A Power Picks post time ('12:40', '01:05', '07:30': US Eastern on a 12-hour clock with no AM or PM printed)
    as UTC. 11 and 12 are the morning and noon hours; 1 to 10 are the afternoon and evening."""
    try:
        h, m = (int(x) for x in str(hhmm).strip().split(":"))
        d = datetime.strptime(day, "%Y-%m-%d")
    except ValueError:
        return None
    if not (1 <= h <= 12 and 0 <= m < 60):
        return None
    h = h + 12 if h <= 10 else h
    return datetime(d.year, d.month, d.day, h, m, tzinfo=ET).astimezone(UTC)


def off_utc(off_uk) -> datetime | None:
    """A targets off time ('2026-12-03 17:40', UK clock: us.data.build_targets) as UTC."""
    try:
        return datetime.strptime(str(off_uk), "%Y-%m-%d %H:%M").replace(tzinfo=UK).astimezone(UTC)
    except ValueError:
        return None


def _stamp(x) -> datetime | None:
    try:
        return datetime.strptime(str(x), STAMP).replace(tzinfo=UTC)
    except ValueError:
        return None


# ---------------------------------------------------------------------------------------------------------- features

def hrn_features(pp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parsed Power Picks rows -> (one row a pick with its features, the races left out). A race that does not hold
    ranks 1, 2, 3 and 4 once each is left out, never re-ranked (us.power_picks.unusable, by import)."""
    from us.power_picks import unusable
    p = pp.copy()
    p["race"] = p["race"].astype(int)
    p["pick_rank"] = p["pick_rank"].astype(int)
    p["score"] = p["score"].astype(float)
    keep, bad = [], []
    for (d, code), g in p.groupby(["date", "track_code"], sort=True):
        out = unusable(g.to_dict("records"))
        for race in sorted(out):
            bad.append({"date": d, "track_code": code, "race": int(race), "why": out[race]})
        keep.append(g[~g["race"].isin(list(out))])
    p = pd.concat(keep, ignore_index=True) if keep else p.iloc[:0]
    grp = p.groupby(["date", "track_code", "race"])["score"]
    mean, sd = grp.transform("mean"), grp.transform(lambda s: float(np.std(s.to_numpy())))
    p["hrn_score_z"] = np.where(sd > 0, (mean - p["score"]) / sd.where(sd > 0, 1.0), 0.0)
    s1 = p[p["pick_rank"] == 1].set_index(["date", "track_code", "race"])["score"]
    s2 = p[p["pick_rank"] == 2].set_index(["date", "track_code", "race"])["score"]
    lead = (s2 - s1).rename("hrn_lead").reset_index()
    p = p.merge(lead, on=["date", "track_code", "race"], how="left")
    return p, pd.DataFrame(bad, columns=["date", "track_code", "race", "why"])


def psr_features(cr: pd.DataFrame) -> pd.DataFrame:
    """Parsed Cramer rows -> the same rows with psr (a number, or none), psr_fts, psr_missing, psr_z, psr_rank and
    psr_field. z and rank are within the race over every runner the file does not mark scratched that has a
    figure: the whole field, not a top four. A first-time starter and a runner with no figure read take z 0."""
    c = cr.copy()
    c["race"] = c["race"].astype(int)
    c["cramer_scratched"] = pd.to_numeric(c["scratched"], errors="coerce").fillna(0).astype(int)
    raw = c["psr"].astype(str).str.strip()
    c["psr_fts"] = (raw.str.upper() == "FTS").astype(int)
    c["psr"] = pd.to_numeric(raw, errors="coerce")
    c["psr_missing"] = (c["psr"].isna() & (c["psr_fts"] == 0)).astype(int)
    live = c["psr"].where(c["cramer_scratched"] == 0)
    keys = [c["date"], c["track"], c["race"]]
    mean = live.groupby(keys).transform("mean")
    sd = live.groupby(keys).transform(lambda s: float(np.std(s.dropna().to_numpy())) if s.notna().sum() > 1 else 0.0)
    z = (c["psr"] - mean) / sd.where(sd > 0, np.nan)
    c["psr_z"] = z.where(c["psr"].notna() & (sd > 0), 0.0)
    c["psr_rank"] = live.groupby(keys).rank(method="min", ascending=False)
    c["psr_field"] = (c["cramer_scratched"] == 0).groupby(keys).transform("sum").astype(int)
    return c


# -------------------------------------------------------------------------------------------------------- the inputs

def load_track_map(path=TRACK_MAP) -> dict[str, list[str]]:
    """HRN's Power Picks track code -> Betfair's track names (the one map: us/track_map.csv, column hrn_code)."""
    m = pd.read_csv(path, dtype=str, keep_default_na=False, comment="#")
    out: dict[str, list[str]] = {}
    for r in m.itertuples(index=False):
        if r.hrn_code.strip() and r.betfair_track.strip():
            out.setdefault(r.hrn_code.strip(), []).append(r.betfair_track.strip())
    return out


def stamp_rows(rows: pd.DataFrame, file_stamps: dict, table_stamp: tuple) -> pd.DataFrame:
    """stamp_utc and stamp_source on every row: the row's own fetched_at_utc, else what the caller found for the
    row's file in the store, else the store's time for the parsed table. Rows that already carry stamp_utc (the
    history files) keep it."""
    r = rows.copy()
    own = r["fetched_at_utc"].astype(str) if "fetched_at_utc" in r else pd.Series("", index=r.index)
    had = r["stamp_utc"].astype(str) if "stamp_utc" in r else pd.Series("", index=r.index)
    had_src = r["stamp_source"].astype(str) if "stamp_source" in r else pd.Series("", index=r.index)
    stamp, src = [], []
    for i, f in zip(r.index, r["file"].astype(str)):
        if _stamp(own[i]):
            stamp.append(own[i]); src.append("fetched_at_utc (first stored)")
        elif _stamp(had[i]):
            stamp.append(had[i]); src.append(had_src[i])
        elif file_stamps.get(f, ("", ""))[0]:
            stamp.append(file_stamps[f][0]); src.append(file_stamps[f][1])
        else:
            stamp.append(table_stamp[0]); src.append(table_stamp[1] if table_stamp[0] else "")
    r["stamp_utc"], r["stamp_source"] = stamp, src
    return r


def s3_stamp(store, key: str) -> tuple[str, str]:
    """(when the store first held this object's bytes, how we know) or ('', ''). On S3: the object's LastModified,
    or the earliest stored version with the same ETag where the bucket keeps versions (a later run that stores
    the same bytes again moves LastModified and nothing else). A local store gives the file's time."""
    if store.root:
        p = store.root / key
        if not p.exists():
            return "", ""
        return datetime.fromtimestamp(p.stat().st_mtime, UTC).strftime(STAMP), "file time (local store)"
    from sources.common import PREFIX
    full = f"{PREFIX}/{key}"
    try:
        head = store.s3.head_object(Bucket=store.bucket, Key=full)
    except Exception:
        return "", ""
    ts, etag, src = head["LastModified"], head.get("ETag"), "S3 LastModified"
    try:
        vs = store.s3.list_object_versions(Bucket=store.bucket, Prefix=full).get("Versions", [])
        same = [v["LastModified"] for v in vs if v.get("Key") == full and v.get("ETag") == etag]
        if same and min(same) < ts:
            ts, src = min(same), "S3 earliest version with the same bytes"
    except Exception as exc:                                  # no versions, or no right to list them
        log.info("%s: versions not read (%s)", key, type(exc).__name__)
    return ts.astimezone(UTC).strftime(STAMP), src


def _read_history(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False) if Path(path).exists() else pd.DataFrame()


def load_inputs(store, pp_history=PP_HISTORY, cramer_history=CRAMER_HISTORY, cramer_forward=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Every Power Picks and Cramer row held: the store's parsed tables by date, and the history files for the
    (date, track) cards the store does not hold. Each row comes back stamped (stamp_rows)."""
    rep: dict = {"power_picks": {}, "cramer": {}}
    if cramer_forward is None and Path(cramer_history) == CRAMER_HISTORY:       # the repository's two files go together
        cramer_forward = CRAMER_FORWARD
    out = {}
    for name, prefix, raw_prefix, hist, track_col in (
            ("power_picks", PP_PARSED_PREFIX, PP_RAW_PREFIX, pp_history, "track_code"),
            ("cramer", CRAMER_PARSED_PREFIX, CRAMER_RAW_PREFIX, cramer_history, "track")):
        frames = []
        keys = sorted(k for k in store.listing(prefix + "/") if k.endswith(".csv"))
        for key in keys:
            raw = store.get(key)
            if not raw:
                continue
            d = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
            if d.empty or "file" not in d or "date" not in d:
                continue
            own = d["fetched_at_utc"] if "fetched_at_utc" in d else [""] * len(d)
            need = sorted({(f, day) for f, day, o in zip(d["file"], d["date"], own) if not _stamp(o)})
            files = {f: s3_stamp(store, f"{raw_prefix}/{day}/{f}") for f, day in need}
            d = stamp_rows(d, files, s3_stamp(store, key) if need else ("", ""))
            d["source"] = "s3"
            frames.append(d)
        s3 = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        h = _read_history(hist)
        if name == "cramer" and cramer_forward is not None and Path(cramer_forward).exists():
            h = pd.concat([h, _read_history(cramer_forward)], ignore_index=True)
        if len(h):
            h = stamp_rows(h, {}, ("", ""))
            h["source"] = "history"
            if len(s3) and "file_sha256_16" in h and "file_sha256_16" in s3:
                # the same file and bytes held in both: the earlier stamp is when we first held it
                first = {(f, x): (t_, src) for f, x, t_, src in
                         zip(h["file"], h["file_sha256_16"], h["stamp_utc"], h["stamp_source"]) if _stamp(t_)}
                for i, k in zip(s3.index, zip(s3["file"], s3["file_sha256_16"])):
                    if k in first and (not _stamp(s3.at[i, "stamp_utc"]) or first[k][0] < s3.at[i, "stamp_utc"]):
                        s3.at[i, "stamp_utc"], s3.at[i, "stamp_source"] = first[k]
            if len(s3):
                held = set(zip(s3["date"], s3[track_col]))
                h = h[[k not in held for k in zip(h["date"], h[track_col])]]
        both = pd.concat([s3, h], ignore_index=True) if len(s3) or len(h) else pd.DataFrame()
        rep[name] = {"store_tables": len(keys), "rows_from_store": int(len(s3)), "rows_from_history": int(len(h)),
                     "dates": [both["date"].min(), both["date"].max()] if len(both) else None}
        out[name] = both
    return out["power_picks"], out["cramer"], rep


# ---------------------------------------------------------------------------------------------------------- the join

def _find(prog, name, runners: pd.DataFrame, cut: bool = False) -> tuple[int | None, str]:
    """One printed runner (program number, name) in a race's Betfair runners: (row position, how) where how is
    'program' (the program number finds one horse and the name agrees), 'disagrees' (it finds a horse with another
    name), 'name' (no program number to go by: the whole name finds one horse), 'name prefix' or 'absent'.
    'name prefix' is for a name the source cut short only (``cut``: HRN's name_truncated, or a trailing ellipsis):
    the 8 letters or more that were printed start exactly one Betfair name. A name printed whole must be the whole
    Betfair name: 'Northern Star' is not 'Northern Starlight', in either direction, and a Cramer name is never cut.
    Betfair's US price files carry no cloth number (us.data: the selection name is the horse's name alone), so
    against sources/us/bsp_targets.parquet every match is by name; the program path is for a source that has one."""
    from us.backtest_picks import cloth_key
    raw = str(name).strip()
    cut = bool(cut) or raw.endswith(("…", "..."))
    a = benter.name_key(raw.rstrip("….").strip() if cut else raw)
    ck = cloth_key(prog)
    hit = [i for i, c in enumerate(runners["cloth_k"]) if ck and c == ck]
    if len(hit) == 1:
        b = runners["nk"].iloc[hit[0]]
        if a and b and (b.startswith(a) if cut else b == a):
            return hit[0], "program"
        return hit[0], "disagrees"
    nk = list(runners["nk"])
    exact = [i for i, b in enumerate(nk) if a and b == a]
    if len(exact) == 1:
        return exact[0], "name"
    if cut and not exact and len(a) >= 8:
        pre = [i for i, b in enumerate(nk) if b.startswith(a)]
        if len(pre) == 1:
            return pre[0], "name prefix"
    return None, "absent"


def _is_cut(v) -> bool:
    return str(v).strip().lower() == "true"


def build(pp: pd.DataFrame, cramer: pd.DataFrame, targets: pd.DataFrame, track_map: dict[str, list[str]]
          ) -> tuple[pd.DataFrame, dict]:
    """The panel and its report. ``pp`` and ``cramer`` are stamped parsed rows (load_inputs); ``targets`` is read
    through spine() only. The report holds counts, stamps and names: no price and no result is read."""
    from us.backtest_picks import cloth_key
    t = spine(targets)
    t["cloth_k"] = t["cloth"].map(lambda c: "" if pd.isna(c) else cloth_key(c))
    t["nk"] = t["horse"].map(benter.name_key)
    t_dates = set(t["meeting_date"])
    t = t[t["meeting_date"].isin(set(pp["date"]) if len(pp) else set())].copy()
    by_meeting = {k: g for k, g in t.groupby(["meeting_date", "track_l"])}
    picks, bad = hrn_features(pp) if len(pp) else (pd.DataFrame(), pd.DataFrame(columns=["date", "track_code", "race", "why"]))
    cr = psr_features(cramer) if len(cramer) else pd.DataFrame()
    cr_cards = {k: g for k, g in cr.groupby(["date", "track"])} if len(cr) else {}
    rows, races = [], []
    for r in bad.itertuples(index=False):
        races.append({"date": r.date, "track_code": r.track_code, "race": int(r.race), "status": RACE_REASONS[5]})
    counts = {"picks_in": int(len(pp)), "betfair_runners_without_a_cloth_number": int((t["cloth_k"] == "").sum()),
              "betfair_runners_read": int(len(t)),
              "picks_matched_by_program": 0, "picks_matched_by_name": 0, "picks_matched_by_name_prefix": 0,
              "picks_not_in_the_betfair_field": 0, "cramer_rows_in": int(len(cr)),
              "cramer_races_dropped_name_disagrees": 0, "cramer_cards_stamped_late_or_unstamped": 0}
    disagree, cards, absent, by_found = [], [], [], {}
    for (d, code), card in (picks.groupby(["date", "track_code"], sort=True) if len(picks) else []):
        names = [n.lower() for n in track_map.get(code, [])]
        meet = [by_meeting[(d, n)] for n in names if (d, n) in by_meeting]
        m = pd.concat(meet) if meet else None
        posts = [x for x in (post_utc(d, v) for v in card["post_time_et"].unique()) if x]
        firsts = []
        if posts:
            firsts.append((min(posts), "HRN first post time"))
        if m is not None:
            offs = [x for x in (off_utc(v) for v in m["off_uk"].dropna().unique()) if x]
            if offs:
                firsts.append((min(offs), "Betfair first scheduled off"))
        first, first_src = min(firsts) if firsts else (None, "")
        hs = card["stamp_utc"].map(_stamp)
        h_stamp = max(hs) if hs.notna().all() and len(hs) else None        # the card's latest row: all must be early
        h_src = "; ".join(sorted(set(card["stamp_source"]) - {""}))
        cc = cr_cards.get((d, code))
        c_stamp, c_src, c_ok = None, "", False
        if cc is not None:
            cs = cc["stamp_utc"].map(_stamp)
            c_stamp = max(cs) if cs.notna().all() and len(cs) else None
            c_src = "; ".join(sorted(set(cc["stamp_source"]) - {""}))
            c_ok = bool(c_stamp and first and c_stamp < first)
        card_races = 0
        for race, g in card.groupby("race", sort=True):
            base = {"date": d, "track_code": code, "race": int(race)}
            if not names:
                races.append({**base, "status": RACE_REASONS[0]}); continue
            if d not in t_dates:
                races.append({**base, "status": RACE_REASONS[1]}); continue
            if m is None:
                races.append({**base, "status": RACE_REASONS[2]}); continue
            br = m[m["race_no"] == race]
            if br.empty:
                races.append({**base, "status": RACE_REASONS[3]}); continue
            if br["market_id"].nunique() > 1:
                races.append({**base, "status": RACE_REASONS[4]}); continue
            br = br.reset_index(drop=True)
            found, how = {}, {}
            for p in g.itertuples(index=False):
                i, h = _find(p.program, p.horse, br, _is_cut(getattr(p, "name_truncated", "")))
                if h == "disagrees":
                    disagree.append({**base, "program": p.program, "hrn": p.horse, "betfair": br["horse"].iloc[i]})
                how[p.pick_rank] = h
                if h == "absent" and len(absent) < 60:
                    absent.append({**base, "hrn": p.horse, "betfair_names": br["horse"].tolist()})
                if h in ("program", "name", "name prefix") and i not in found:
                    found[i] = p
            if "disagrees" in how.values():
                races.append({**base, "status": RACE_REASONS[6]}); continue
            by_found[str(len(found))] = by_found.get(str(len(found)), 0) + 1
            if len(found) < MIN_PICKS_FOUND:
                races.append({**base, "status": RACE_REASONS[7]}); continue
            if h_stamp is None:
                races.append({**base, "status": RACE_REASONS[8]}); continue
            if first is None or h_stamp >= first:
                races.append({**base, "status": RACE_REASONS[9]}); continue
            counts["picks_matched_by_program"] += sum(1 for v in how.values() if v == "program")
            counts["picks_matched_by_name"] += sum(1 for v in how.values() if v == "name")
            counts["picks_matched_by_name_prefix"] += sum(1 for v in how.values() if v == "name prefix")
            counts["picks_not_in_the_betfair_field"] += sum(1 for v in how.values() if v == "absent")
            cf, c_bad = {}, False
            crace = cc[cc["race"] == race] if (cc is not None and c_ok) else None
            if crace is not None and len(crace):
                for x in crace.itertuples(index=False):
                    i, h = _find(x.program, x.horse, br)          # a Cramer name is whole: no prefix
                    if h == "disagrees":
                        c_bad = True
                    elif i is not None and i not in cf:
                        cf[i] = x
                if c_bad:
                    counts["cramer_races_dropped_name_disagrees"] += 1
                    cf = {}
            whole = bool(cf) and len(cf) == len(br)
            lead = float(g["hrn_lead"].iloc[0])
            for i, b in br.iterrows():
                p, x = found.get(i), cf.get(i)
                rank = int(p.pick_rank) if p is not None else 0
                rows.append({
                    **base, "bf_track": b["track"], "market_id": b["market_id"], "selection_id": b["selection_id"],
                    "bf_horse": b["horse"], "cloth": b["cloth"], "forward": d >= FORWARD_FROM,
                    "first_post_utc": first.strftime(STAMP), "first_post_source": first_src,
                    "hrn_source": g["source"].iloc[0] if "source" in g else "",
                    "hrn_stamp_utc": h_stamp.strftime(STAMP), "hrn_stamp_source": h_src,
                    "hrn_rank": rank, **{f"hrn_r{k}": int(rank == k) for k in (1, 2, 3, 4)}, "in_top4": int(rank > 0),
                    "hrn_score": float(p.score) if p is not None else np.nan,
                    "hrn_score_z": float(p.hrn_score_z) if p is not None else 0.0,
                    "hrn_lead": lead, "hrn_r1_lead": lead / 10.0 if rank == 1 else 0.0,
                    "hrn_matched_by": how.get(rank, "") if rank else "",
                    "cramer_stamp_utc": c_stamp.strftime(STAMP) if (c_stamp and cf) else "",
                    "cramer_stamp_source": c_src if cf else "", "psr_held": x is not None, "psr_race_whole": whole,
                    "psr": float(x.psr) if x is not None else np.nan,
                    "psr_fts": float(x.psr_fts) if x is not None else np.nan,
                    "psr_missing": float(x.psr_missing) if x is not None else np.nan,
                    "psr_z": float(x.psr_z) if x is not None else np.nan,
                    "psr_rank": float(x.psr_rank) if x is not None else np.nan,
                    "psr_field": float(x.psr_field) if x is not None else np.nan,
                    "cramer_scratched": float(x.cramer_scratched) if x is not None else np.nan})
            races.append({**base, "status": "joined", "runners": int(len(br)), "psr_whole": whole,
                          "psr_any": bool(cf)})
            card_races += 1
        if cc is not None and not c_ok:
            counts["cramer_cards_stamped_late_or_unstamped"] += 1
        cards.append({"date": d, "track_code": code, "betfair_track": "; ".join(track_map.get(code, [])) or None,
                      "first_post_utc": first.strftime(STAMP) if first else None, "first_post_source": first_src or None,
                      "hrn_stamp_utc": h_stamp.strftime(STAMP) if h_stamp else None, "hrn_stamp_source": h_src or None,
                      "hrn_minutes_before_first_post":
                          round((first - h_stamp).total_seconds() / 60.0, 1) if (first and h_stamp) else None,
                      "cramer_held": cc is not None,
                      "cramer_stamp_utc": c_stamp.strftime(STAMP) if c_stamp else None,
                      "cramer_stamp_source": c_src or None,
                      "cramer_minutes_before_first_post":
                          round((first - c_stamp).total_seconds() / 60.0, 1) if (first and c_stamp) else None,
                      "cramer_used": c_ok and cc is not None})
    panel = assert_outcome_free(pd.DataFrame(rows, columns=list(PANEL_COLUMNS)))
    rc = pd.DataFrame(races, columns=["date", "track_code", "race", "status", "runners", "psr_whole", "psr_any"])
    rep = report(panel, rc, cards, counts, disagree, picks, cr, t, track_map)
    rep["races_on_betfair_by_picks_found"] = dict(sorted(by_found.items()))
    rep["picks_not_in_the_betfair_field_examples"] = absent
    return panel, rep


def report(panel, rc, cards, counts, disagree, picks, cr, t, track_map) -> dict:
    """Counts only: races and runners by date and track, the join rate, what was dropped and why, the stamps."""
    joined = rc["status"] == "joined"
    n_in = int(len(rc))
    stamp_drops = rc["status"].isin(RACE_REASONS[8:])
    found = joined | stamp_drops                              # the join found the race; the stamp rule came after
    rep: dict = {"races_in": n_in, "races_found_on_betfair": int(found.sum()),
                 "race_join_rate": round(float(found.sum()) / max(n_in, 1), 4),
                 "races_at_meetings_betfair_lists": int((~rc["status"].isin(RACE_REASONS[:3])).sum()),
                 "races_dropped_by_the_stamp_rule": int(stamp_drops.sum()),
                 "races_out": int(joined.sum()), "runners_out": int(len(panel)),
                 "races_dropped": {k: int((rc["status"] == k).sum()) for k in RACE_REASONS},
                 "races_in_minus_out_equals_dropped": None, **counts}
    rep["races_in_minus_out_equals_dropped"] = n_in - rep["races_out"] == sum(rep["races_dropped"].values())
    rep["duplicate_panel_runners"] = int(panel.duplicated(["market_id", "selection_id"]).sum())
    rep["nulls_in_key_fields"] = {c: int(panel[c].isna().sum()) for c in ("market_id", "selection_id", "hrn_stamp_utc",
                                                                         "first_post_utc")}
    rep["panel_dates"] = [panel["date"].min(), panel["date"].max()] if len(panel) else None
    fwd = rc["date"] >= FORWARD_FROM
    psr_whole = rc["psr_whole"].eq(True)
    rep["forward"] = {"from": FORWARD_FROM, "races_in": int(fwd.sum()), "races_out_hrn_block": int((joined & fwd).sum()),
                      "races_out_psr_block": int((joined & fwd & psr_whole).sum()),
                      "read_triggers": {"hrn": 2000, "psr": 3000}}
    rep["before_forward"] = {"note": f"cards before {FORWARD_FROM} (the parser fix was merged {PARSER_FIX}): for the "
                                     "join-rate check only, never in a read",
                             "races_in": int((~fwd).sum()), "races_found_on_betfair": int((found & ~fwd).sum()),
                             "races_out": int((joined & ~fwd).sum()),
                             "races_out_psr_whole": int((joined & ~fwd & psr_whole).sum())}
    by = []
    for (d, code), g in rc.groupby(["date", "track_code"], sort=True):
        j = g["status"] == "joined"
        by.append({"date": d, "track_code": code, "races_in": int(len(g)),
                   "races_found_on_betfair": int((j | g["status"].isin(RACE_REASONS[8:])).sum()),
                   "races_out": int(j.sum()), "runners_out": int(g.loc[j, "runners"].sum()),
                   "races_psr_whole": int((j & g["psr_whole"].eq(True)).sum()),
                   "races_psr_any": int((j & g["psr_any"].eq(True)).sum()),
                   "dropped": {k: int(v) for k, v in g.loc[~j, "status"].value_counts().items()}})
    rep["by_date_track"] = by
    rep["by_date"] = [{"date": d, "tracks": int(g["track_code"].nunique()), "races_in": int(len(g)),
                       "races_out": int((g["status"] == "joined").sum()),
                       "runners_out": int(g.loc[g["status"] == "joined", "runners"].sum())}
                      for d, g in rc.groupby("date", sort=True)]
    rep["stamps_by_card"] = cards
    if len(panel):
        rep["panel_feature_counts"] = {
            "runners_by_hrn_rank": {str(k): int(v) for k, v in panel["hrn_rank"].value_counts().sort_index().items()},
            "runners_with_a_cramer_row": int(panel["psr_held"].sum()),
            "first_time_starters": int((panel["psr_fts"] == 1).sum()),
            "cramer_row_without_a_figure": int((panel["psr_missing"] == 1).sum()),
            "runners_cramer_marks_scratched": int((panel["cramer_scratched"] == 1).sum())}
    rep["name_disagrees_examples"] = disagree[:100]
    rep["betfair_targets_dates"] = [t["meeting_date"].min(), t["meeting_date"].max()] if len(t) else None
    dates = set(rc["date"])
    seen = t[t["meeting_date"].isin(dates)]
    mapped = {n.lower() for v in track_map.values() for n in v}
    rep["betfair_tracks_on_our_dates"] = [
        {"track": k, "days": int(g["meeting_date"].nunique()), "markets": int(g["market_id"].nunique()),
         "mapped": k.strip().lower() in mapped} for k, g in seen.groupby("track", sort=True)]
    rep["track_suggestions"] = suggest_tracks(picks, cr, seen)
    return rep


def suggest_tracks(picks: pd.DataFrame, cr: pd.DataFrame, t: pd.DataFrame, top: int = 3) -> dict:
    """For each HRN track code, the Betfair tracks sharing the most runner names on the same date: the evidence for
    the map. Names only; no result is read."""
    parts = []
    if len(picks):
        parts.append(picks[["date", "track_code", "horse", "name_truncated"]].assign(
            full=lambda x: x["name_truncated"].astype(str).str.lower() != "true"))
    if len(cr):
        parts.append(cr[["date", "track", "horse"]].rename(columns={"track": "track_code"}).assign(full=True))
    if not parts or t.empty:
        return {}
    a = pd.concat(parts, ignore_index=True)
    a = a[a["full"]].assign(nk=lambda x: x["horse"].map(benter.name_key)).drop_duplicates(["date", "track_code", "nk"])
    b = t[["meeting_date", "track", "nk"]].drop_duplicates()
    h = a.merge(b, left_on=["date", "nk"], right_on=["meeting_date", "nk"])
    c = h.groupby(["track_code", "track"]).size().rename("names").reset_index()
    n = a.groupby("track_code").size()
    out = {code: {"names_held": int(n[code]), "same_day": []} for code in n.index}
    for code, g in c.sort_values("names", ascending=False).groupby("track_code"):
        out[code]["same_day"] = [{"betfair_track": r.track, "names": int(r.names)} for r in g.head(top).itertuples(index=False)]
    return out


# ---------------------------------------------------------------------------------------------------------- the read

def read_block(panel: pd.DataFrame, targets: pd.DataFrame, block: str, spec: dict) -> dict:
    """One block's registered read. The sample and its two halves are fixed from the panel's dates (no result);
    a read that is not due stops there. Only then are the BSP and the result joined (outcomes())."""
    p = assert_outcome_free(panel[panel["forward"].astype(bool)].copy())
    if block == "psr":
        p = p[p["psr_race_whole"].astype(bool)]
    sample = benter.block_sample(p[["market_id", "date"]], spec)
    out = {"block": block, "sample": sample}
    if not sample["due"]:
        raise SystemExit(f"block {block!r} is not due: {sample['joined_races']} joined forward races of "
                         f"{sample['trigger_races']}. Nothing was read.")
    p = p[(p["date"] >= sample["fit"][0]) & (p["date"] <= sample["score"][1])]
    rows = p.merge(outcomes(targets), on=["market_id", "selection_id"], how="left")       # the last step
    d, out["prepare"] = benter.prepare_block(rows, benter.block_columns(block))
    out["read"] = benter.evaluate_block(d, block, sample)
    return out


# ------------------------------------------------------------------------------------------------------- the exports

def _first_commit_time(repo: Path, rel: str, needle: str) -> tuple[str, str]:
    """(UTC time, short hash) of the first commit whose change to ``rel`` adds ``needle``."""
    out = subprocess.run(["git", "-C", str(repo), "log", "--reverse", "--format=%H %cI", "-S", needle, "--", rel],
                         capture_output=True, text=True, check=True).stdout.split("\n")[0].split()
    if len(out) != 2:
        return "", ""
    return datetime.fromisoformat(out[1]).astimezone(UTC).strftime(STAMP), out[0][:7]


def _gz_csv(df: pd.DataFrame, dst: Path) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))


def export_inputs(contests: str, inputs: Path = INPUTS) -> dict:
    """us/panel_inputs/ from winchell_ea_ratings contests/: the parsed Power Picks and Cramer rows with only the
    columns the panel reads, each row stamped with the latest moment we can show the file was held - the fetch time
    in data/source_manifest.csv, else the time of the first commit that holds the file's rows."""
    c = Path(contests)
    repo = Path(subprocess.run(["git", "-C", str(c), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                               check=True).stdout.strip())
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    rel = lambda p: str(p.resolve().relative_to(repo))       # noqa: E731
    out = {"source_commit": head}
    pp_src = c / "data" / "parsed" / "power_picks.csv"
    pp = pd.read_csv(pp_src, usecols=list(PP_COLUMNS), dtype=str, keep_default_na=False)[list(PP_COLUMNS)]
    man = pd.read_csv(c / "data" / "source_manifest.csv", dtype=str, keep_default_na=False)
    fetched = {Path(f).name: t for f, t in zip(man["local_file"], man["fetched_utc"]) if f.startswith("pdf/")}
    st = {}
    for f in sorted(pp["file"].unique()):
        if _stamp(fetched.get(f, "")):
            st[f] = (fetched[f], "winchell contests/data/source_manifest.csv fetched_utc")
        else:
            when, h = _first_commit_time(repo, rel(pp_src), f)
            st[f] = (when, f"first commit holding the file's rows ({h}): held no later than this" if when else "")
    pp["stamp_utc"] = pp["file"].map(lambda f: st[f][0])
    pp["stamp_source"] = pp["file"].map(lambda f: st[f][1])
    pp = pp.assign(_r=pp["race"].astype(int), _k=pp["pick_rank"].astype(int)).sort_values(
        ["date", "track_code", "_r", "_k"]).drop(columns=["_r", "_k"]).reset_index(drop=True)
    _gz_csv(pp, inputs / PP_HISTORY.name)
    out["power_picks"] = {"rows_in": int(len(pp)), "rows_out": int(len(pp)),
                          "races": int(pp.groupby(["date", "track_code", "race"]).ngroups),
                          "dates": [pp["date"].min(), pp["date"].max()], "tracks": int(pp["track_code"].nunique()),
                          "duplicates": int(pp.duplicated(["date", "track_code", "race", "program"]).sum()),
                          "rows_without_a_stamp": int((pp["stamp_utc"] == "").sum()),
                          "files_by_stamp_source": pd.Series([v[1].split(" (")[0] for v in st.values()]).value_counts().to_dict()}
    cr_src = c / "data" / "parsed" / "hrn_cramer.csv"
    cr = pd.read_csv(cr_src, usecols=list(CRAMER_COLUMNS), dtype=str, keep_default_na=False)[list(CRAMER_COLUMNS)]
    st = {f: _first_commit_time(repo, rel(cr_src), f) for f in sorted(cr["file"].unique())}
    cr["stamp_utc"] = cr["file"].map(lambda f: st[f][0])
    cr["stamp_source"] = cr["file"].map(
        lambda f: f"first commit holding the file's rows ({st[f][1]}): held no later than this" if st[f][0] else "")
    cr = cr.assign(_r=cr["race"].astype(int)).sort_values(["date", "track", "_r"], kind="stable").drop(
        columns="_r").reset_index(drop=True)
    _gz_csv(cr, inputs / CRAMER_HISTORY.name)
    out["cramer"] = {"rows_in": int(len(cr)), "rows_out": int(len(cr)),
                     "races": int(cr.groupby(["date", "track", "race"]).ngroups),
                     "dates": [cr["date"].min(), cr["date"].max()], "tracks": int(cr["track"].nunique()),
                     "duplicates": int(cr.duplicated(["date", "track", "race", "program"]).sum()),
                     "rows_without_a_stamp": int((cr["stamp_utc"] == "").sum()),
                     "first_time_starters": int((cr["psr"] == "FTS").sum()), "no_psr_read": int((cr["psr"] == "").sum())}
    return out


def export_cramer_forward(contests: str, dst: Path = CRAMER_FORWARD) -> dict:
    """The Cramer rows from CRAMER_FORWARD_FROM, stamped and written as export_inputs does, leaving the two history
    files alone. A row held after its card's first post keeps its late stamp, and the stamp rule drops the card."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        rep = export_inputs(contests, Path(tmp))
        d = _read_history(Path(tmp) / CRAMER_HISTORY.name)
    d = d[d["date"] >= CRAMER_FORWARD_FROM].reset_index(drop=True)
    _gz_csv(d, dst)
    return {"source_commit": rep["source_commit"], "rows_out": int(len(d)), "dates": d.groupby("date").size().to_dict(),
            "duplicates": int(d.duplicated(["date", "track", "race", "program"]).sum()),
            "rows_without_a_stamp": int((d["stamp_utc"] == "").sum())}


# ----------------------------------------------------------------------------------------------------------- the CLI

def _targets(arg: str, columns) -> pd.DataFrame:
    from us import config
    if arg == "s3":
        from sources.common import Store
        raw = Store().get(config.TARGETS_KEY)
        if raw is None:
            raise SystemExit("no data found: sources/us/bsp_targets.parquet is not in the store")
        return pd.read_parquet(io.BytesIO(raw), columns=list(columns))
    return pd.read_parquet(arg, columns=list(columns))


def store_panel(panel: pd.DataFrame, store) -> dict:
    """One parquet a date under sources/us/panel/. A rerun on the same inputs writes the same rows."""
    out = {}
    for d, g in panel.groupby("date", sort=True):
        store.put_parquet(f"{PANEL_PREFIX}/{d}.parquet", assert_outcome_free(g.reset_index(drop=True)))
        out[d] = int(len(g))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--counts", action="store_true", help="build the panel, print counts; no result is read")
    mode.add_argument("--read", action="store_true", help="the registered read of one block (needs --tag, --block)")
    mode.add_argument("--export-inputs", metavar="CONTESTS_DIR", help="rebuild us/panel_inputs/ from its source")
    mode.add_argument("--export-cramer-forward", metavar="CONTESTS_DIR", help="rebuild cramer_forward.csv.gz only")
    ap.add_argument("--tag")
    ap.add_argument("--block", choices=sorted(benter.BLOCKS))
    ap.add_argument("--targets", default="s3", help="'s3' (sources/us/bsp_targets.parquet) or a local parquet")
    ap.add_argument("--store-root", help="a local folder in place of S3 (tests, a dry run)")
    ap.add_argument("--no-store", action="store_true", help="write nothing to the store")
    ap.add_argument("--track-map", default=str(TRACK_MAP))
    ap.add_argument("--ledger", default=str(benter.LEDGER))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(timezone.utc).strftime(STAMP)
    if args.export_inputs:
        print(json.dumps(export_inputs(args.export_inputs), indent=1))
        return 0
    if args.export_cramer_forward:
        print(json.dumps(export_cramer_forward(args.export_cramer_forward), indent=1))
        return 0
    spec = None
    if args.read:
        if not (args.tag and args.block):
            raise SystemExit("--read needs --tag and --block")
        benter.read_guard()
        spec = benter.spec_for_block_read(args.tag, args.block, args.ledger)        # before anything is loaded
    from sources.common import Store
    store = Store(root=args.store_root) if args.store_root else Store()
    pp, cramer, inputs = load_inputs(store)
    panel, rep = build(pp, cramer, _targets(args.targets, SPINE_COLUMNS), load_track_map(args.track_map))
    out = {"built_at": now, "mode": "read" if args.read else "counts", "inputs": inputs, "panel": rep}
    if args.read:
        out["tag"], out["spec"] = args.tag, spec
        out.update(read_block(panel, _targets(args.targets, OUTCOME_KEYS), args.block, spec))
    elif not args.no_store:
        out["stored"] = {"prefix": f"sources/{PANEL_PREFIX}/", "rows_by_date": store_panel(panel, store)}
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
