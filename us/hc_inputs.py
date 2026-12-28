"""The three inputs of the HRN + Cramer model (us/hrn_cramer_model.py) for a run that has no local copy of them: the
HRN feed database, the Power Picks CSV and the Cramer CSV, built for a list of days and written as files whose paths
go to US_HRN_DB, US_PP_CSV and US_CRAMER_CSV.

Where each comes from, in order (a (date, track) card is taken from the first source that holds it):

    feed      s3 sources/us/hrn/morning_lines.sqlite (us/hrn_feed.py S3_KEY), its entries and results tables cut to
              the days asked and copied into a small database with the columns us.hrn_cramer_model.read_feed reads
    pp        s3 sources/us/power_picks/parsed/<date>.csv (us/power_picks.py), then EXTRACT_PP, then
              us/panel_inputs/power_picks_history.csv.gz
    cramer    s3 sources/us/cramer/parsed/<date>.csv (us/cramer_parse.py), then EXTRACT_CRAMER, then
              us/panel_inputs/cramer_history.csv.gz

The S3 parsed tables and the winchell_ea_ratings files share the columns the model reads (PP_NEEDS, CRAMER_NEEDS):
us/power_picks_parse.py and us/cramer_parse.py are ports of winchell's parsers. The S3 tables add fetched_at_utc
(and Cramer's tz and file_sha256_16); the winchell Cramer file adds status. Neither extra column is read. Each table
is checked for the columns the model needs before it is used.

The two extracts (us/hc_extracts/) are winchell_ea_ratings contests/data/parsed/power_picks.csv and hrn_cramer.csv
(commit a1ac351) cut to the days
the combo stage of us-tom-model-1209 reads (EXTRACT_FROM to EXTRACT_TO), kept because the S3 Cramer archive held no
parsed table when the read first ran (us-panel.yml run 48284626686, 9 Dec 2026: cramer store_tables 0).

    python -m us.hc_inputs --out hc_in                       # S3 in (read-only); the days default to the combo's
    python -m us.hc_inputs --export-extracts <winchell contests/>   # rebuild the two extracts

Read-only on S3. Prints the paths and a report as JSON.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXTRACTS = HERE / "hc_extracts"
EXTRACT_PP = EXTRACTS / "power_picks_winchell.csv.gz"
EXTRACT_CRAMER = EXTRACTS / "cramer_winchell.csv.gz"
EXTRACT_FROM, EXTRACT_TO = "2026-12-05", "2026-12-07"     # us.panel.FORWARD_FROM to us.hrn_cramer_model.TRAIN_CUT
#: the feed columns us.hrn_cramer_model.read_feed selects
ENTRIES_COLUMNS = ("slug", "race_date", "kind", "race", "program", "pp", "horse", "sire", "trainer", "jockey",
                   "ml_text", "scratched", "also_eligible", "last_speed", "fetched_at_utc")
RESULTS_COLUMNS = ("slug", "race_date", "race", "finish", "program", "horse", "speed")
#: the Power Picks and Cramer columns the model reads (us.panel.hrn_features, psr_features, us.hrn_cramer_model._match)
PP_NEEDS = ("date", "track_code", "race", "program", "horse", "name_truncated", "pick_rank", "score")
CRAMER_NEEDS = ("date", "track", "race", "program", "horse", "scratched", "psr")
PP_KEEP = ("file", "track_code", "date", "race", "program", "horse", "name_truncated", "ml", "pick_rank", "score")
CRAMER_KEEP = ("file", "track", "date", "race", "program", "pp", "horse", "scratched", "ml", "psr")


class SchemaError(ValueError):
    """A table without a column the model reads."""


# ------------------------------------------------------------------------------------------------------------ feed

def feed_columns(db) -> dict[str, list[str]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return {t: [r[1] for r in con.execute(f"pragma table_info({t})")] for t in ("entries", "results")}
    finally:
        con.close()


def check_feed(db) -> dict:
    """The feed database's entries and results hold every column read_feed selects, or SchemaError."""
    cols = feed_columns(db)
    missing = {t: [c for c in need if c not in cols[t]]
               for t, need in (("entries", ENTRIES_COLUMNS), ("results", RESULTS_COLUMNS))}
    if any(missing.values()):
        raise SchemaError(f"{Path(db).name}: missing {missing}")
    return {"entries_columns": len(cols["entries"]), "results_columns": len(cols["results"]), "missing": missing}


def slim_feed(src, dst, days: list[str]) -> dict:
    """``src``'s entries and results dated in ``days``, with read_feed's columns, written to a new database at
    ``dst`` (replaced if it exists). The source is opened read-only. Returns the row counts."""
    check_feed(src)
    dst = Path(dst)
    if dst.exists():
        dst.unlink()
    out = sqlite3.connect(f"file:{dst.resolve()}", uri=True)
    try:
        out.execute("attach database ? as s", (f"file:{Path(src).resolve()}?mode=ro",))
        rep = {}
        for t, cols in (("entries", ENTRIES_COLUMNS), ("results", RESULTS_COLUMNS)):
            c = ", ".join(cols)
            out.execute(f"create table {t} as select {c} from s.{t} where 0")
            q = ",".join("?" * len(days))
            out.execute(f"insert into {t} select {c} from s.{t} where race_date in ({q})", days)
            n_in = out.execute(f"select count(*) from s.{t} where race_date in ({q})", days).fetchone()[0]
            n_out = out.execute(f"select count(*) from {t}").fetchone()[0]
            by = dict(out.execute(f"select race_date, count(*) from {t} group by 1 order by 1").fetchall())
            rep[t] = {"rows_in_for_days": int(n_in), "rows_out": int(n_out), "by_date": by}
        out.commit()
        out.execute("detach database s")
    finally:
        out.close()
    return rep


# ------------------------------------------------------------------------------------------------- pp and cramer

def check_table(d: pd.DataFrame, needs, what: str) -> None:
    missing = [c for c in needs if c not in d.columns]
    if missing:
        raise SchemaError(f"{what}: missing {missing}")


def _read_csv(raw: bytes, gz: bool = False) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, compression="gzip" if gz else None)


def _file(path) -> pd.DataFrame:
    p = Path(path)
    return _read_csv(p.read_bytes(), p.suffix == ".gz") if p.exists() else pd.DataFrame()


def combine(sources: list[tuple[str, pd.DataFrame]], needs, track_col: str, days: list[str]) -> tuple[pd.DataFrame, dict]:
    """One table of the ``days`` rows: each (date, track) card from the first source that holds it. Every source is
    checked for ``needs`` before any of its rows is used. Returns the table (``needs`` first, then ``source``) and
    the counts."""
    held: set = set()
    parts, rep = [], {"by_source": {}, "cards_by_source": {}}
    for name, d in sources:
        if d is None or d.empty:
            rep["by_source"][name] = 0
            continue
        check_table(d, needs, name)
        d = d.loc[d["date"].astype(str).isin(days)]
        cards = set(zip(d["date"], d[track_col]))
        new = cards - held
        d = d.loc[[k in new for k in zip(d["date"], d[track_col])]].copy() if len(d) else d.copy()
        held |= new
        d["source"] = name
        parts.append(d)
        rep["by_source"][name] = len(d)
        rep["cards_by_source"][name] = len(new)
    keep = [*needs, "source"]
    out = pd.concat([p[[c for c in keep]] for p in parts], ignore_index=True) if parts else pd.DataFrame(columns=keep)
    rep["rows_out"] = len(out)
    rep["by_date"] = {k: int(v) for k, v in out.groupby("date").size().items()} if len(out) else {}
    rep["nulls_in_key_fields"] = {c: int((out[c].astype(str) == "").sum()) for c in needs if c in ("date", track_col,
                                                                                                    "race", "horse")}
    return out, rep


def to_pp(sources, days) -> tuple[pd.DataFrame, dict]:
    out, rep = combine(sources, PP_NEEDS, "track_code", days)
    rep["duplicates_date_track_race_rank"] = int(out.duplicated(["date", "track_code", "race", "pick_rank"]).sum())
    return out, rep


def to_cramer(sources, days) -> tuple[pd.DataFrame, dict]:
    out, rep = combine(sources, CRAMER_NEEDS, "track", days)
    rep["duplicates_date_track_race_program"] = int(out.duplicated(["date", "track", "race", "program"]).sum())
    return out, rep


# ------------------------------------------------------------------------------------------------------- gathering

def _s3_days(store, prefix: str, days: list[str]) -> tuple[pd.DataFrame, list[str]]:
    frames, held = [], []
    for day in days:
        raw = store.get(f"{prefix}/{day}.csv")
        if raw:
            frames.append(_read_csv(raw))
            held.append(day)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), held


def fetch_feed(store, path) -> int | None:
    """The S3 feed database streamed to ``path`` (us.hrn_census.fetch's way); its size, or None when absent."""
    from sources.common import PREFIX
    from us.hrn_feed import S3_KEY
    if store.root:
        p = store.root / S3_KEY
        if not p.exists():
            return None
        Path(path).write_bytes(p.read_bytes())
        return p.stat().st_size
    key = f"{PREFIX}/{S3_KEY}"
    try:
        size = int(store.s3.head_object(Bucket=store.bucket, Key=key)["ContentLength"])
    except Exception as exc:
        if "404" in str(exc) or "NoSuchKey" in str(exc) or "Not Found" in str(exc):
            return None
        raise
    store.s3.download_file(store.bucket, key, str(path))
    return size


def gather(store, days: list[str], out_dir, feed_src=None) -> tuple[dict, dict]:
    """The three files for ``days`` under ``out_dir``: ({'db', 'pp', 'cramer'} paths, the report). ``feed_src`` is a
    local feed database in place of the S3 copy. A path is absent when its input cannot be had."""
    from us import panel as P
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, rep = {}, {"days": days}
    # the feed
    full = Path(feed_src) if feed_src else out_dir / "morning_lines_full.sqlite"
    size = full.stat().st_size if feed_src else fetch_feed(store, full)
    if size is None:
        rep["feed"] = "no data found: sources/us/hrn/morning_lines.sqlite is not in the store"
    else:
        db = out_dir / "feed_days.sqlite"
        rep["feed"] = {"source": str(full) if feed_src else store.where("us/hrn/morning_lines.sqlite"),
                       "bytes": int(size), "schema": check_feed(full), **slim_feed(full, db, days)}
        if not feed_src:
            full.unlink()
        paths["db"] = str(db)
    # power picks and cramer
    for name, prefix, extract, hist, conv in (
            ("pp", P.PP_PARSED_PREFIX, EXTRACT_PP, P.PP_HISTORY, to_pp),
            ("cramer", P.CRAMER_PARSED_PREFIX, EXTRACT_CRAMER, P.CRAMER_HISTORY, to_cramer)):
        s3, held = _s3_days(store, prefix, days) if store is not None else (pd.DataFrame(), [])
        more = [(f"us/panel_inputs/{P.CRAMER_FORWARD.name}", _file(P.CRAMER_FORWARD))] if name == "cramer" else []
        srcs = [(f"s3 sources/{prefix}/<date>.csv", s3), (f"us/hc_extracts/{extract.name}", _file(extract)),
                (f"us/panel_inputs/{Path(hist).name}", _file(hist)), *more]
        t, r = conv(srcs, days)
        r["s3_days_held"] = held
        rep[name] = r
        if len(t) or name == "cramer":        # no Cramer file for the days is a file with no rows: every psr reads 0
            f = out_dir / f"{name}.csv"
            t.to_csv(f, index=False)
            paths[name] = str(f)
    return paths, rep


def export_extracts(contests, dst=EXTRACTS, start=EXTRACT_FROM, end=EXTRACT_TO) -> dict:
    """The two extracts from winchell_ea_ratings contests/: the rows dated ``start`` to ``end`` with PP_KEEP and
    CRAMER_KEEP, sorted, gzipped with no timestamp so a rerun writes the same bytes."""
    c = Path(contests) / "data" / "parsed"
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rep = {}
    for src, keep, f, sort in (("power_picks.csv", PP_KEEP, EXTRACT_PP.name, ["date", "track_code", "race", "pick_rank"]),
                               ("hrn_cramer.csv", CRAMER_KEEP, EXTRACT_CRAMER.name, ["date", "track", "race", "pp"])):
        d = pd.read_csv(c / src, dtype=str, keep_default_na=False)
        n_in = len(d)
        d = d[(d["date"] >= start) & (d["date"] <= end)][list(keep)]
        d = d.assign(**{f"_{k}": pd.to_numeric(d[k], errors="coerce") for k in sort[2:]}).sort_values(
            [sort[0], sort[1], *[f"_{k}" for k in sort[2:]]], kind="stable").drop(columns=[f"_{k}" for k in sort[2:]])
        buf = io.StringIO()
        d.to_csv(buf, index=False, lineterminator="\n")
        (dst / f).write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
        rep[f] = {"rows_in": int(n_in), "rows_out": len(d), "dates": d.groupby("date").size().to_dict()}
    return rep


def main(argv=None) -> int:
    from us import hrn_cramer_model as H
    from us import panel as P
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="hc_in")
    ap.add_argument("--from", dest="start", default=P.FORWARD_FROM)
    ap.add_argument("--to", dest="end", default=H.TRAIN_CUT)
    ap.add_argument("--feed", default="", help="a local feed database in place of the S3 copy")
    ap.add_argument("--store-root", default="", help="a local store folder in place of S3")
    ap.add_argument("--env-file", default="", help="append US_HRN_DB, US_PP_CSV, US_CRAMER_CSV here ($GITHUB_ENV)")
    ap.add_argument("--export-extracts", metavar="CONTESTS", default="")
    a = ap.parse_args(argv)
    if a.export_extracts:
        print(json.dumps(export_extracts(a.export_extracts), indent=1))
        return 0
    from sources.common import Store
    days = [x.strftime("%Y-%m-%d") for x in pd.date_range(a.start, a.end)]
    paths, rep = gather(Store(root=a.store_root or None), days, a.out, a.feed or None)
    rep["paths"] = paths
    names = {"db": "US_HRN_DB", "pp": "US_PP_CSV", "cramer": "US_CRAMER_CSV"}
    if a.env_file and set(paths) == set(names):
        with open(a.env_file, "a") as f:
            f.writelines(f"{v}={Path(paths[k]).resolve()}\n" for k, v in names.items())
        rep["env"] = sorted(names.values())
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
