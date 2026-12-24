# Panel inputs: the history held before the S3 archive

Inputs of `us/panel.py` for the cards S3 does not hold. The two history files stop on 3 Dec 2026, before the forward sample
(cards from 5 Dec 2026), so no row here can enter the registered read `us-benter-hrn-psr-1205`. They are used for
the join-rate check only. Neither file holds a result, a price or a payoff.

Built by `python -m us.panel --export-inputs <winchell_ea_ratings>/contests` from `winchell_ea_ratings` at commit
`5f01053198f70039d01558f88274344ebddd9d46`. Only the named columns are read, rows are sorted, gzip carries no
timestamp: a rerun writes the same bytes.

## power_picks_history.csv.gz

- Source: `contests/data/parsed/power_picks.csv` (sha256 `bc09b86b...24ff04a`), written by
  `contests/scripts/parse_picks.py` from HRN's Power Picks track PDFs.
- Rows: 1,368 in, 1,368 out, 0 dropped. 342 races, 13 track codes, 15 Nov - 3 Dec 2026. No duplicate
  (date, track, race, program); every race holds ranks 1 to 4 once each.
- Columns kept: file, file_sha256_16, track_code, track_name, date, title_date, race, post_time_et, program, horse,
  name_truncated, ml, pick_rank, score. Dropped: source, conditions.
- Added: `stamp_utc` and `stamp_source`, the latest moment we can show the file was held. 12 files take
  `fetched_utc` from `contests/data/source_manifest.csv`; the other 29 are not in the manifest and take the time of
  the first commit whose `power_picks.csv` holds the file's rows (an upper bound: we held the file no later).
- These rows were parsed before the parser fix of 4 Dec 2026 (`us/power_picks_parse.py`: an "Even" or blank morning
  line dropped its row). On these 1,368 rows every line was a fraction, so none is known to be wrong.
- 100 rows (DED, FG and RP on 3 Dec) have no post time; for those cards first post is Betfair's scheduled off.
- By the stamp rule 8 of the 41 cards are stamped after their first post (15-17 Nov and 29 Nov, files fetched or
  committed after the day) and are dropped by the panel.

## cramer_history.csv.gz

- Source: `contests/data/parsed/hrn_cramer.csv` (sha256 `07d38cd3...523d9754`), written by
  `contests/scripts/parse_cramer_pp.py` from 15 Cramer full past-performance PDFs. The PDFs are not in the
  repository.
- Rows: 1,071 in, 1,071 out, 0 dropped. 125 races, 14 track codes, 1-3 Dec 2026. No duplicate
  (date, track, race, program). 55 first-time starters (FTS), 8 rows with no figure read, 25 rows marked scratched.
- Columns kept: track, date, race, program, pp, horse, scratched, dslr, ml, factors, psr, post_time, file. Dropped:
  the race header's conditions, distance, purse and pars, and psr_rank and field (the panel computes its own).
- Added: `stamp_utc` and `stamp_source`. All 15 files arrived in one commit (`00c8c82`, 3 Dec 2026 13:50:58 UTC),
  so that time is the stamp for every row: the 3 Dec cards are stamped before their first post, the 1 and 2 Dec
  cards after it (dropped by the stamp rule).

## cramer_forward.csv.gz

- Source: the same file and parser as `cramer_history.csv.gz`, rows dated 4 Dec 2026 or later. Added on 24 Dec 2026,
  when the fit of `us-tom-plus-1217` found no Cramer row in S3. Ledger amendments of that day under
  `us-benter-hrn-psr-1205` and `us-tom-plus-1217`.
- Forward rows: these can enter a registered read, under the panel's stamp rule. Each row's stamp is the time of the
  first commit that held its file, so a card committed after its first post is dropped.
- Rows: 8,244, 13 race days, 4-23 Dec 2026, 0 duplicates on (date, track, race, program), 0 without a stamp. No row is
  held for 5, 6, 13, 14, 17, 20 and 22 Dec.
- Refresh: `python -m us.panel --export-cramer-forward <winchell_ea_ratings>/contests` from a clone with its history.
