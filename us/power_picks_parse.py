"""Parse HRN Power Picks track PDFs and 'Horses to Single' PDFs into tidy CSVs.

Copied unchanged in its parsing from winchell_ea_ratings contests/scripts/parse_picks.py, for us/power_picks.py.
Usage: python -I -m us.power_picks_parse RAW_PDF_DIR OUT_DIR
Raw PDFs are read-only inputs; outputs are new CSVs. Idempotent.
"""
import csv, re, sys, hashlib
from pathlib import Path
import pdfplumber

RACE_HDR = re.compile(r"Race #(\d+)")
POST = re.compile(r"(\d{1,2}:\d{2}) ET - (.+)")
PICK = re.compile(r"^\s*(\d+[A-Z]?)\s+(.+?)\s+(\d+[/-]\d+)\s+(1st|2nd|3rd|4th)\s+(\d+)\s*$")
SINGLE = re.compile(r"^\s*(\d{1,2}:\d{2}) ET\s+([A-Z]{2,4})\s+(\d+)\s+(\d+[A-Z]?)\s+(.+?)\s+(\d+[/-]\d+)\s*$")
TITLE = re.compile(r"^\s*(.+?) - \w+day, (\w{3}) (\d{1,2}), (\d{4})")
MONTHS = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def column_lines(pdf):
    """Yield (column, line): left column then right column, page by page.

    Race cards are laid out in two columns (odd races left, even right) and a
    race's pick table can spill onto the next page, so race state is tracked
    per column across pages by the caller.
    """
    for page in pdf.pages:
        w = page.width
        for col, box in enumerate([(0, 0, w / 2, page.height), (w / 2, 0, w, page.height)]):
            txt = page.crop(box).extract_text(layout=False) or ""
            for line in txt.splitlines():
                yield col, line


def parse_track(path):
    m = re.match(r"([A-Z]{2,4})_(\d{4}-\d{2}-\d{2})", path.stem)
    code, date = m.group(1), m.group(2)
    rows, races = [], {}
    with pdfplumber.open(path) as pdf:
        first = pdf.pages[0].extract_text().splitlines()[0]
        tm = TITLE.match(first)
        track_name = tm.group(1).strip() if tm else ""
        title_date = f"{tm.group(4)}-{MONTHS[tm.group(2)]:02d}-{int(tm.group(3)):02d}" if tm else ""
        state = {0: [None, None, None], 1: [None, None, None]}
        for col, line in column_lines(pdf):
            st = state[col]
            h = RACE_HDR.search(line)
            if h and line.strip().startswith("Race #"):
                st[:] = [int(h.group(1)), None, None]; races.setdefault(int(h.group(1)), (None, None)); continue
            race, post, cond = st
            pm = POST.match(line.strip())
            if pm and race is not None and post is None:
                st[1], st[2] = pm.group(1), pm.group(2); races[race] = (st[1], st[2]); continue
            km = PICK.match(line)
            if km and race is not None:
                n_have = sum(1 for x in rows if x["race"] == race)
                if n_have >= 4:
                    # table spilled into the other column (seen in PRX_2026-11-19.pdf, race 6): give it to the
                    # earliest race whose header has been seen but which has no picks yet
                    seen = sorted({st[0] for st in state.values() if st[0] is not None} | set(races))
                    missing = [r_ for r_ in range(1, max(seen) + 1) if not any(x["race"] == r_ for x in rows)]
                    if missing:
                        race = missing[0]
                        post, cond = races.get(race, (None, None))
                        st[:] = [race, post, cond]  # the rest of this table belongs to the same race
                prog, name, ml, rank, score = km.groups()
                rows.append(dict(source="HRN Power Picks", file=path.name, file_sha256_16=sha(path),
                                 track_code=code, track_name=track_name, date=date, title_date=title_date,
                                 race=race, post_time_et=post, conditions=cond, program=prog,
                                 horse=name.strip(), name_truncated=name.strip().endswith("…"),
                                 ml=ml, pick_rank=int(rank[0]), score=int(score)))
    return rows


def parse_singles(path):
    date = re.search(r"(\d{4}-\d{2}-\d{2})", path.stem).group(1)
    rows = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                m = SINGLE.match(line)
                if m:
                    pt, trk, race, prog, horse, ml = m.groups()
                    rows.append(dict(source="Horses to Single", file=path.name, file_sha256_16=sha(path),
                                     track_code=trk, date=date, race=int(race), post_time_et=pt,
                                     program=prog, horse=horse.strip(), ml=ml))
    return rows


def write(rows, out):
    if not rows:
        return
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    picks, singles, report = [], [], []
    for p in sorted(raw.glob("*.pdf")):
        try:
            r = parse_singles(p) if p.stem.startswith("Horses-to-Single") else parse_track(p)
            (singles if p.stem.startswith("Horses-to-Single") else picks).extend(r)
            report.append(dict(file=p.name, parsed="yes", rows=len(r),
                               races=len({(x["track_code"], x["race"]) for x in r}),
                               horses=len({(x["track_code"], x["race"], x["program"]) for x in r}), error=""))
        except Exception as e:
            report.append(dict(file=p.name, parsed="no", rows=0, races=0, horses=0, error=repr(e)))
    write(picks, out / "power_picks.csv")
    write(singles, out / "singles.csv")
    write(report, out / "parse_report.csv")
    for r in report:
        print(r)
