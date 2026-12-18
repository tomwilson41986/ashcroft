"""Extract official breeze splits for chosen lots from the sale timing workbook.

Source layout (Tattersalls Craven 2026 workbook, Google Sheet 1cxyYn67qlABoUBH6Nvm8FmTynpjGYb6e96SfpkqGbwo,
exported as .xlsx with File > Download):
  RAW(1)       row 2 headers: LOT, SEC1..SEC5, OT     -> segment times per lot
  RAW(2 CALC)  row 1 holds the segment distances in the SEC1..SEC5 columns of row 2 (10, 192.9, 10, 195.4, 73.5)
  MAIN         row 1 headers: LOT, OT, 1F, 2F, GO     -> published times, used as a cross-check

Usage:
  python -m breeze_ghost.sheet WORKBOOK.xlsx --lots 147 177 --out breeze_ghost/data/craven2026_lots_147_177.csv
The output CSV is what a comparison config points at. Raw workbook stays read-only; nothing is written beside it.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SEC = ["SEC1", "SEC2", "SEC3", "SEC4", "SEC5"]
FIELDS = ["lot", *[s.lower() for s in SEC], "raw_ot", "main_1f", "main_2f", "main_go", "main_ot",
          *[f"d{i}" for i in range(1, 6)], "source"]


def _rows(wb, name):
    if name not in wb.sheetnames:
        raise KeyError(f"workbook has no tab {name!r} (tabs: {wb.sheetnames})")
    return list(wb[name].iter_rows(values_only=True))


def _header_index(row, names):
    idx = {}
    for i, v in enumerate(row):
        if isinstance(v, str) and v.strip() in names and v.strip() not in idx:
            idx[v.strip()] = i
    missing = [n for n in names if n not in idx]
    if missing:
        raise KeyError(f"header row lacks {missing}")
    return idx


def _find_header(rows, names, within=5):
    for r, row in enumerate(rows[:within]):
        try:
            return r, _header_index(row, names)
        except KeyError:
            continue
    raise KeyError(f"no header row with {names} in the first {within} rows")


def _lot(v):
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return None


def extract(workbook: Path, lots: list[str], source: str) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    raw = _rows(wb, "RAW(1)")
    hr, hi = _find_header(raw, ["LOT", *SEC, "OT"])
    calc = _rows(wb, "RAW(2 CALC)")
    cr, ci = _find_header(calc, ["LOT", *SEC])
    if cr == 0:
        raise KeyError("RAW(2 CALC): expected the segment distances in the row above the header")
    dists = [float(calc[cr - 1][ci[s]]) for s in SEC]
    main = _rows(wb, "MAIN")
    mr, mi = _find_header(main, ["LOT", "OT", "1F", "2F", "GO"])

    raw_by_lot = {_lot(r[hi["LOT"]]): r for r in raw[hr + 1:] if _lot(r[hi["LOT"]])}
    main_by_lot = {_lot(r[mi["LOT"]]): r for r in main[mr + 1:] if _lot(r[mi["LOT"]])}
    out = []
    for lot in lots:
        if lot not in raw_by_lot:
            raise KeyError(f"lot {lot}: no data found in RAW(1)")
        if lot not in main_by_lot:
            raise KeyError(f"lot {lot}: no data found in MAIN")
        r, m = raw_by_lot[lot], main_by_lot[lot]
        rec = {"lot": lot}
        for s in SEC:
            rec[s.lower()] = round(float(r[hi[s]]), 3)
        rec["raw_ot"] = round(float(r[hi["OT"]]), 3)
        for k in ("1F", "2F", "GO", "OT"):
            rec[f"main_{k.lower()}"] = round(float(m[mi[k]]), 3)
        for i, d in enumerate(dists, 1):
            rec[f"d{i}"] = d
        rec["source"] = source
        out.append(rec)
    return out


def load(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["lot"]: r for r in csv.DictReader(f)}


def cross_check(rec: dict, tol: float = 0.011) -> list[str]:
    """RAW sections must add up to the published MAIN times (to the 0.01 s rounding). Returns failures."""
    s = [float(rec[k]) for k in ("sec1", "sec2", "sec3", "sec4", "sec5")]
    checks = [("1F = SEC1+SEC2", s[0] + s[1], float(rec["main_1f"])),
              ("2F = SEC3+SEC4", s[2] + s[3], float(rec["main_2f"])),
              ("GO = SEC5", s[4], float(rec["main_go"])),
              ("OT = sum(SEC)", sum(s), float(rec["main_ot"])),
              ("RAW OT = MAIN OT", float(rec["raw_ot"]), float(rec["main_ot"]))]
    return [f"lot {rec['lot']}: {name}: {a:.3f} v {b:.3f}" for name, a, b in checks if abs(a - b) > tol]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--lots", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", default="", help="where the workbook came from (sheet id / URL), written per row")
    a = ap.parse_args(argv)
    recs = extract(a.workbook, a.lots, a.source or a.workbook.name)
    bad = [e for r in recs for e in cross_check(r)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(recs)
    print(f"wrote {len(recs)} lots to {a.out}")
    for e in bad:
        print("MISMATCH", e)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
