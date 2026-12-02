"""Parse HRN entries-results pages (entries.horseracingnation.com) into tidy CSVs.

Copied from winchell_ea_ratings contests/scripts/parse_hrn_results.py for us/hrn_feed.py.
Usage: python -I -m us.hrn_parse RAW_HTML_DIR OUT_DIR
Inputs: hrn_<track-slug>_<YYYY-MM-DD>.html saved read-only. Outputs (new files):
  hrn_entries.csv  - one row per runner (program, PP, horse, last HRN speed fig, ML, scratched)
  hrn_results.csv  - finishers listed in the payouts table, with $2 win/place/show
  hrn_exotics.csv  - exotic pools, finish, $2 payout, total pool
Pages are untrusted data: only table cells are read, nothing is executed.
"""
import csv, re, sys
from pathlib import Path
from bs4 import BeautifulSoup

SLUG2CODE = {"mountaineer": "MNR", "mahoning-valley": "MVR", "parx-racing": "PRX", "belmont-park": "BEL",
             "laurel-park": "LRL", "gulfstream-park": "GP", "del-mar": "DMR", "woodbine": "WO",
             "finger-lakes": "FL", "zia-park": "ZIA", "tampa-bay-downs": "TAM", "charles-town": "CT",
             "penn-national": "PEN", "delta-downs": "DED", "churchill-downs": "CD", "aqueduct": "AQU",
             "fair-grounds": "FG", "evangeline-downs": "EVD", "remington-park": "RP",
             # added for the US BSP model (probed 2 Dec 2026: each slug answered with a card on a known race day)
             "santa-anita": "SA", "oaklawn-park": "OP", "saratoga": "SAR", "keeneland": "KEE", "delaware-park": "DEL",
             "presque-isle-downs": "PID", "horseshoe-indianapolis": "IND", "monmouth-park": "MTH", "ellis-park": "ELP",
             "kentucky-downs": "KD", "colonial-downs": "CNL", "turf-paradise": "TUP", "turfway-park": "TP"}


def money(s):
    s = s.strip().replace("$", "").replace(",", "")
    return float(s) if re.fullmatch(r"\d+(\.\d+)?", s) else None


def txt(el):
    return " ".join(el.get_text(" ", strip=True).split()) if el else ""


def parse(path):
    m = re.match(r"hrn_(.+)_(\d{4}-\d{2}-\d{2})", path.stem)
    return parse_html(path.read_text(errors="replace"), m.group(1), m.group(2), path.name)


def parse_html(html, slug, date, fname=""):
    """Parse one HRN entries-results page (already fetched) into (entries, results, exotics) rows."""
    code = SLUG2CODE.get(slug, slug.upper())
    path = type("P", (), {"name": fname})()
    chunks = html.split('<a class="race-header"')[1:]
    entries, results, exotics = [], [], []
    for ch in chunks:
        soup = BeautifulSoup('<a class="race-header"' + ch, "html.parser")
        hdr = txt(soup.find("a", class_="race-header"))
        rm = re.search(r"Race # (\d+)", hdr)
        if not rm:
            continue
        race = int(rm.group(1))
        base = dict(source_url=f"https://entries.horseracingnation.com/entries-results/{slug}/{date}",
                    file=path.name, track_code=code, date=date, race=race)
        et = soup.find("table", class_="table-entries")
        if et:
            for tr in et.find_all("tr"):
                tds = tr.find_all("td")
                if len(tds) < 6:
                    continue
                img = tds[0].find("img")
                prog = img["alt"] if img else txt(tds[0])
                a = tds[2].find("a", class_="horse-link")
                sp = tds[2].find("span", class_="small")
                spm = re.search(r"\((\d+)\)", txt(sp)) if sp else None
                tj = [txt(p) for p in tds[3].find_all("p")]
                sire_p = tds[2].find("p")
                ml = tds[5].find("p")
                scr_cell = txt(tds[4])
                entries.append(dict(base, program=prog, pp=txt(tds[1]), horse=txt(a) if a else txt(tds[2].find("h4")),
                                    sire=txt(sire_p) if sire_p else "",
                                    last_speed=int(spm.group(1)) if spm else "",
                                    trainer=tj[0] if tj else "", jockey=tj[1] if len(tj) > 1 else "",
                                    ml=txt(ml) if ml else "",
                                    scratched="scratch" in scr_cell.lower(),
                                    also_eligible="also-eligible" in scr_cell.lower(),
                                    status_note=scr_cell))
        pt = soup.find("table", class_="table-payouts")
        if pt:
            for pos, tr in enumerate(pt.find("tbody").find_all("tr"), 1):
                tds = tr.find_all("td")
                nm = re.match(r"(.+?)\s*\((\d+)\*?\)\s*$", txt(tds[0]))
                img = tds[1].find("img")
                results.append(dict(base, finish=pos, program=img["alt"] if img else "",
                                    horse=nm.group(1) if nm else txt(tds[0]),
                                    speed=int(nm.group(2)) if nm else "",
                                    speed_preliminary="*)" in txt(tds[0]),
                                    win=money(txt(tds[2])), place=money(txt(tds[3])), show=money(txt(tds[4]))))
        ar = soup.find("div", class_="race-also-rans")
        if ar:
            for nm in re.sub(r"^\s*Also rans:\s*", "", txt(ar)).split(","):
                if nm.strip():
                    results.append(dict(base, finish="also-ran", program="", horse=nm.strip(), speed="", speed_preliminary="",
                                        win=None, place=None, show=None))
        xt = soup.find("table", class_="table-exotic-payouts")
        if xt:
            for tr in xt.find("tbody").find_all("tr"):
                tds = [txt(t) for t in tr.find_all("td")]
                if len(tds) >= 4:
                    exotics.append(dict(base, pool=tds[0], finish=tds[1], payout_2=money(tds[2]), total_pool=money(tds[3])))
    return entries, results, exotics


def write(rows, out):
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    E, R, X = [], [], []
    for p in sorted(raw.glob("hrn_*_20*.html")):
        e, r, x = parse(p)
        E += e; R += r; X += x
        print(f"{p.name}: races={len({z['race'] for z in e})} runners={len(e)} scratched={sum(z['scratched'] for z in e)} AE={sum(z['also_eligible'] for z in e)} "
              f"races_with_results={len({z['race'] for z in r})} exotic_rows={len(x)}")
    write(E, out / "hrn_entries.csv"); write(R, out / "hrn_results.csv"); write(X, out / "hrn_exotics.csv")
