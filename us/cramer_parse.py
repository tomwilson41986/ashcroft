"""HRN's Cramer full past performances (the "Go.aspx" PDFs), parsed into one row a runner a race, and archived.

Ported from winchell_ea_ratings contests/scripts/parse_cramer_pp.py (commit 5f01053) for the US panel (us/panel.py).
The PDFs arrive by hand today: there is no fetcher here, and none is built until the owner has answered whether the
subscription allows one (US review, 4 Dec 2026, decision 4).

From each race's summary table: program, post, horse, days since last race (DSLR), morning line, HRN's Factors
figure, the Projected Speed Rating (PSR; FTS for a first-time starter, who has no figure) and the scratch mark; from
the race header: post time and its time zone, conditions, distance and surface, purse and the race's pars. PSR rank
is within the race's runners not marked scratched that have a figure (1 = highest). Changed from the source: the
time zone of the post time is kept (the source read it and dropped it), and each row carries its file's sha256.

The archive (S3, under sources/):

    us/cramer/raw/<date>/<TRACK>_<date>_full_pp.pdf     the PDF as received, never rewritten with other bytes
    us/cramer/parsed/<date>.csv                         one row a runner, every track of the day, with
                                                        fetched_at_utc: when this archive FIRST held that file

A file is named <TRACK>_<YYYY-MM-DD>_full_pp.pdf (HRN's track code, the card's date). fetched_at_utc is the time of
the run that first stored a file with that name and sha256; a later run of the same bytes keeps the first stamp, and
new bytes under an old name take a new stamp. us/panel.py uses a card only when that stamp is before its first post.

    python -m us.cramer_parse PDF_DIR --out cramer.csv          # parse a folder, write a CSV, touch nothing else
    python -m us.cramer_parse PDF_DIR --store                   # parse, and archive raw and parsed to S3

Shells out to pdftotext (poppler-utils), as the source does. The PDFs are untrusted data: only their text is read.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RAW_PREFIX = "us/cramer/raw"
PARSED_PREFIX = "us/cramer/parsed"
FILE_RE = re.compile(r"([A-Z]{2,4})_(\d{4}-\d{2}-\d{2})_full_pp")

RACE = re.compile(r"^\s*([A-Z]{2,4})\s+(\w{3}) (\d{2})\s+Race (\d+)\s*$")
POST = re.compile(r"Post Time:\s*(\d{1,2}:\d{2} [AP]M) (\w+)\s+(.*)$")
DIST = re.compile(r"^\s*\d+\s+(\d+(?:\.\d+)? (?:Furlongs|Miles?|Mile)[^\n]*?(?:Dirt|Turf|Synthetic|All Weather|Inner Turf|Tapeta))", re.I)
PURSE = re.compile(r"^Purse \$([\d,]+)")
PARS = {"q_par": r"1/4 Par Time : ([\d:.]+)", "q_pace_par": r"1/4 Pace Rating Par : (\d+)",
        "h_par": r"1/2 Par Time : ([\d:.]+)", "h_pace_par": r"1/2 Pace Rating Par : (\d+)",
        "final_par": r"Final Time Par : ([\d:.]+)", "csr_par": r"CSR Par : (\d+)",
        "proj_time": r"Projected Winning Time : ([\d:.]+)", "proj_csr": r"Projected Winning CSR : (\d+)"}
ROW = re.compile(r"^\s{0,14}(?P<scr>SCR|Scr|AE|MTO)?\s*(?P<pgm>\d+[A-Z]?)\s+(?P<pp>\d+)\s+(?P<horse>\S.*?)\s{2,}"
                 r"(?:(?P<dslr>\d+)\s+)?(?P<ml>\d+/\d+)\s+(?P<factors>-?\d+)\s*(?P<psr>\d+|FTS)?\b")
HEADER = ("post_time", "tz", "conditions", "distance_surface", "purse", *PARS)
COLUMNS = ("track", "date", "race", "program", "pp", "horse", "scratched", "dslr", "ml", "factors", "psr", *HEADER,
           "file", "file_sha256_16", "psr_rank", "field")


def pdf_text(path) -> str:
    return subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True).stdout


def rank_psr(rows: list[dict]) -> list[dict]:
    """psr_rank and field on each row, within its race: the runners not marked scratched that have a figure, 1 = the
    highest PSR, ties sharing the better rank. A first-time starter (FTS), a scratched runner or a runner with no
    figure read has no rank. field = the runners not marked scratched."""
    by: dict = {}
    for x in rows:
        by.setdefault((x["track"], x["date"], x["race"]), []).append(x)
    for rs in by.values():
        vals = sorted({int(x["psr"]) for x in rs if str(x["psr"]).isdigit() and not int(x["scratched"])}, reverse=True)
        for x in rs:
            ok = str(x["psr"]).isdigit() and not int(x["scratched"])
            x["psr_rank"] = vals.index(int(x["psr"])) + 1 if ok else ""
            x["field"] = sum(1 for y in rs if not int(y["scratched"]))
    return rows


def parse_text(text: str, track: str, day: str, file: str = "", sha: str = "") -> list[dict]:
    """One card's rows from its pdftotext -layout text."""
    rows, race, hdr, in_table, seen = [], None, {}, False, set()
    for line in text.splitlines():
        r = RACE.match(line)
        if r:
            n = int(r.group(4))
            if n != race:
                race, hdr, in_table = n, {}, False
            continue
        if race is None:
            continue
        p = POST.search(line)
        if p and "post_time" not in hdr:
            hdr.update(post_time=p.group(1), tz=p.group(2), conditions=p.group(3).strip())
        d = DIST.match(line)
        if d and "distance_surface" not in hdr:
            hdr["distance_surface"] = d.group(1).strip()
        pu = PURSE.match(line.strip())
        if pu:
            hdr["purse"] = pu.group(1).replace(",", "")
        for k, pat in PARS.items():
            mm = re.search(pat, line)
            if mm:
                hdr[k] = mm.group(1)
        if re.match(r"^\s*Scr\s+Pgm\s+PP\s+Horse", line):
            in_table = True
            continue
        if in_table and line.strip().startswith("LT "):
            in_table = False
        if not in_table:
            continue
        mm = ROW.match(line)
        if not mm or (race, mm.group("pgm")) in seen:
            continue
        seen.add((race, mm.group("pgm")))
        rows.append(dict(track=track, date=day, race=race, program=mm.group("pgm"), pp=mm.group("pp"),
                         horse=mm.group("horse").strip(), scratched=int(bool(mm.group("scr"))),
                         dslr=mm.group("dslr") or "", ml=mm.group("ml"), factors=mm.group("factors"),
                         psr=mm.group("psr") or "", **{k: hdr.get(k, "") for k in HEADER},
                         file=file, file_sha256_16=sha))
    return rank_psr(rows)


def parse(path) -> list[dict]:
    path = Path(path)
    m = FILE_RE.match(path.stem)
    if not m:
        return []
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return parse_text(pdf_text(path), m.group(1), m.group(2), path.name, sha)


def parse_dir(src) -> tuple[list[dict], list[dict]]:
    """Every <TRACK>_<date>_full_pp.pdf in a folder: (rows, one report line a file). A file that cannot be read is
    reported and never stops the others."""
    rows, report = [], []
    for p in sorted(Path(src).glob("*.pdf")):
        if not FILE_RE.match(p.stem):
            report.append({"file": p.name, "parsed": "no", "why": "not named <TRACK>_<YYYY-MM-DD>_full_pp.pdf"})
            continue
        try:
            got = parse(p)
        except Exception as exc:
            report.append({"file": p.name, "parsed": "no", "why": f"{type(exc).__name__}: {str(exc)[:120]}"})
            continue
        report.append({"file": p.name, "parsed": "yes", "races": len({x["race"] for x in got}), "runners": len(got),
                       "first_time_starters": sum(1 for x in got if x["psr"] == "FTS"),
                       "no_psr_read": sum(1 for x in got if x["psr"] == ""),
                       "scratched": sum(1 for x in got if x["scratched"])})
        rows += got
    return rows, report


def to_csv(rows: list[dict], columns=COLUMNS) -> bytes:
    import pandas as pd
    return pd.DataFrame(rows, columns=list(columns)).to_csv(index=False, lineterminator="\n").encode()


def first_seen(rows: list[dict], stored: bytes | None, now: str) -> list[dict]:
    """fetched_at_utc on each row: the stamp the stored table already holds for the same file name and sha256, else
    ``now``. The same bytes parsed again keep their first stamp; new bytes take the time of this run."""
    import pandas as pd
    seen: dict = {}
    if stored:
        old = pd.read_csv(io.BytesIO(stored), dtype=str, keep_default_na=False)
        if {"file", "file_sha256_16", "fetched_at_utc"} <= set(old.columns):
            for f, s, t in old[["file", "file_sha256_16", "fetched_at_utc"]].itertuples(index=False):
                if t:
                    seen[(f, s)] = min(t, seen.get((f, s), t))
    return [{**r, "fetched_at_utc": seen.get((r.get("file"), r.get("file_sha256_16")), now)} for r in rows]


def archive(src, store, now: str) -> dict:
    """Raw PDFs and the day's parsed table to the store. A day's table keeps the tracks this run did not bring; a raw
    file already stored with other bytes is reported and not written over."""
    import pandas as pd
    rows, report = parse_dir(src)
    out = {"files": report, "days": {}, "raw_written": [], "raw_kept_different_bytes": []}
    for p in sorted(Path(src).glob("*.pdf")):
        m = FILE_RE.match(p.stem)
        if not m:
            continue
        key = f"{RAW_PREFIX}/{m.group(2)}/{p.name}"
        data, held = p.read_bytes(), store.get(key)
        if held is None:
            store.put(key, data)
            out["raw_written"].append(key)
        elif held != data:
            out["raw_kept_different_bytes"].append(key)
    kept_out = {f"{RAW_PREFIX}/{r['date']}/{r['file']}" for r in rows} & set(out["raw_kept_different_bytes"])
    rows = [r for r in rows if f"{RAW_PREFIX}/{r['date']}/{r['file']}" not in kept_out]
    for day in sorted({r["date"] for r in rows}):
        key = f"{PARSED_PREFIX}/{day}.csv"
        stored = store.get(key)
        fresh = pd.DataFrame(first_seen([r for r in rows if r["date"] == day], stored, now),
                             columns=[*COLUMNS, "fetched_at_utc"]).astype(str)
        if stored:
            old = pd.read_csv(io.BytesIO(stored), dtype=str, keep_default_na=False)
            fresh = pd.concat([fresh, old[~old["track"].isin(set(fresh["track"]))]], ignore_index=True)
        fresh = (fresh.assign(_r=fresh["race"].astype(int)).sort_values(["track", "_r"], kind="stable")
                 .drop(columns="_r").reset_index(drop=True))
        store.put(key, fresh.to_csv(index=False, lineterminator="\n").encode())
        out["days"][day] = {"rows": int(len(fresh)), "tracks": sorted(fresh["track"].unique().tolist())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="a folder of <TRACK>_<YYYY-MM-DD>_full_pp.pdf files (read-only)")
    ap.add_argument("--out", help="write the parsed rows here (CSV)")
    ap.add_argument("--store", action="store_true", help="archive raw and parsed to S3 (needs the bucket's keys)")
    a = ap.parse_args(argv)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if a.store:
        from sources.common import Store
        rep = archive(a.src, Store(), now)
    else:
        rows, report = parse_dir(a.src)
        rep = {"files": report, "rows": len(rows)}
        if a.out:
            Path(a.out).write_bytes(to_csv(rows))
    print(json.dumps({"built_at": now, **rep}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
