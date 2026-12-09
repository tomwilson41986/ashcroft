# Block inputs: report rows held in the repository

Inputs of the US feature blocks (us/feature_cache.py) that no S3 key holds.

## hrn_post_bias.csv.gz

- Source: `winchell_ea_ratings` `contests/data/parsed/hrn_post_bias.csv` at commit
  `527c5a931a4de3369f4871ec186c660150b49364` (sha256 `0ba8ce74...6c87f`), written by
  `contests/scripts/parse_hrn_reports.py` from HRN's Post-Position-Bias-YYYY-MM-DD.pdf.
- Copied unchanged by `python -m us.hrn_post_bias --export <that csv>`: the eleven parsed columns, rows sorted, gzip
  without a timestamp, so a rerun writes the same bytes.
- Rows: 2,848. Report days 29 Nov and 3 - 8 Dec 2026, 18 track codes.
- `us/hrn_post_bias.py` cleans it on load: 2,710 rows out, one a (report day, track, distance, surface, post). 69 keys
  printed with two different records in one report (GP on 4 Dec, LRL on 4 and 5 Dec, PRX on 8 Dec, all dirt) are
  dropped whole, not picked from. No row has an unread distance, surface or post.
- Read by `us/blocks/fresh_post.py` only for race days strictly after the report day.
