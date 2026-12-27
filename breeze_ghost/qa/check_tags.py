"""racing² ghost overlay v26 - pass check for the fixed name tags and the footage gap, read from the render's log.
Usage: python check_tags.py racing2_ghost_overlay_actual_lines_v26.frames.csv"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
ov = [r["tag_overlap_px"] for r in rows]
pos = {(r["base_tag_x"], r["ghost_tag_x"], r["ghost_tag_y"]) for r in rows}
fg = [(int(r["frame"]), float(r["footage_gap_s"])) for r in rows if r["footage_gap_s"]]
step = max(abs(b[1] - a[1]) for a, b in zip(fg, fg[1:]))
print("frames", len(rows), "| tag overlap checked", sum(v != "" for v in ov),
      "| frames with any horse pixel under a tag", sum(v not in ("", "0") for v in ov))
print("tag positions (base x, ghost x, ghost y):", pos)
print("footage gap frames", fg[0][0], "-", fg[-1][0], "n", len(fg), "| largest (least negative)", max(v for _, v in fg),
      "| largest step", round(step, 4), "| held frames", [r["frame"] for r in rows if r.get("gap_held") == "1"])
ok = len(rows) == 651 and all(v == "0" for v in ov) and len(pos) == 1 and max(v for _, v in fg) < 0 and step <= 0.03
print("PASS" if ok else "FAIL")
