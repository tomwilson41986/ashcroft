# HRN + Cramer model - 9 December 2026

The HRN + Cramer model is frozen: `us/hrn_cramer_model_1209.json`, sha256
`906d9985aeeff1ea9fac36ef5893ec48ddc1031cc903124db1cab917cd727ae1`, registered as `us-hrn-cramer-model-1209` in
`reports/research_ledger.jsonl`. It gives one win chance a US runner (p_hc) from HRN's morning card, HRN Power Picks
and Cramer's PSR, with no Betfair price. It is scored only on races dated 9 Dec 2026 onward, by the comparison with
the Tom US Model.

The owner, 9 Dec 2026: "Lets have a HRN + Cramer Model. Then compare with a 'Tom US Model' using all of our historic
data and our Ashcroft Modelling techniques".

Every figure below is from `python -m us.hrn_cramer_model fit --report <file>` on the three input files in the
table, unless another source is named.

| Input | File | sha256 (first 16) | Rows | Dates |
|---|---|---|---:|---|
| HRN feed (cards, lines, results) | ml_1209_tup.sqlite | 033584fcc66964f5 | 29,363 entries, 10,007 results | 18 Nov - 8 Dec 2026 |
| HRN Power Picks | winchell_ea_ratings contests/data/parsed/power_picks.csv | 54a987aa902c6c30 | 3,080 | 15 Nov - 9 Dec 2026 |
| Cramer PSR | winchell_ea_ratings contests/data/parsed/hrn_cramer.csv | 04f3ba1df1cad470 | 2,679 | 1, 2, 3, 4, 7, 8 Dec 2026 |

## The model

A two-stage conditional logit within the race. The outcome is one winner a race, so this is the likelihood the data
has: race constants cancel, and a scratch is a renormalisation and nothing else. It has 12 coefficients for 1,304
races, and every one can be read.

- Stage 1, HRN, fitted on 18 Nov - 7 Dec: the log of the morning line's chance; HRN's last speed figure as the
  morning page prints it, z within the race, and a no-figure flag; the Power Picks rank 1-4 dummies, the score's z
  within the four and rank 1's lead in tens. Ridge 1 (a N(0, 1) prior).
- Stage 2, Cramer, fitted on the 202 Cramer races only, with stage 1's score held fixed as an offset: PSR z within
  the race, a PSR top-rank dummy and the first-time-starter flag. Ridge 4 (a N(0, 0.5^2) prior), because Cramer is
  held for five training days.
- A race with no Cramer file, or a file that does not hold every priced runner, takes the stage 1 chance and
  has_psr 0.

The speed figure is the one the morning page prints beside the name, from a page fetched before 16:30 UTC on the day.
The morning pages held were fetched 16:17-16:25 UTC; the earliest first post in the Power Picks files is 11:40 ET
(Belmont, 5 Dec), 16:40 UTC. The evening page's figure is never read: `us/hrn_feed.py` keeps none, since it can be
that race's own figure. I chose the card's figure over a history built from our result rows because the feed holds
results from 18 Nov only and prints a figure for the first four home only: built that way, 0 of 536 runners on
18 Nov had a figure and at most 78 a day by 4 Dec (an earlier fit on this branch, scratchpad `hc_fit1.json`). The
morning page carries one for 8,605 of the fit's 9,704 runners (75-96% a day).

## Rows in and out

| Step | Rows | Races |
|---|---:|---:|
| HRN result rows read | 10,007 | |
| Dropped: dated 8 Dec or later (lockbox) | 294 | |
| Result rows to 7 Dec | 9,713 | 1,305 |
| Dropped: a starter not on the card | | 1 |
| Dropped: slug out of scope, a starter with no line, no winner, dead heat, a name twice, under two starters | | 0 each |
| Fit sample | 9,704 runners | 1,304 |

The lockbox cut also dropped 686 entry rows, 464 Power Picks rows and 329 Cramer rows dated 8 Dec or later, before
anything was built. In-scope slugs are `us.hrn_parse.SLUG2CODE` plus `los-alamitos-day` as LRC (71 of its horse names
on 4 Dec are in the Cramer LRC file). Out of scope: Hong Kong, Japan, Camarero, Lone Star and the Los Alamitos night
card, 2,152 entry rows to 7 Dec. 1,745 in-scope card races to 7 Dec against 1,305 with a result held: the other 440
have no result in the feed and never enter.

Power Picks: 604 races 18 Nov - 7 Dec in the file, 455 used; the rest have no result held. 0 races with ranks not
1-4 once each, 0 with a program number that finds another horse; 213 picks were not among the starters. Cramer: 272
races to 7 Dec in the file, 202 matched to a race with a result, all 202 with every starter found.

## Fit sample by date

| Date | Races | Runners | With Power Picks | With Cramer | Runners with a figure |
|---|---:|---:|---:|---:|---:|
| 18 Nov | 74 | 536 | 34 | - | 507 |
| 19 Nov | 68 | 525 | 17 | - | 498 |
| 20 Nov | 86 | 666 | 9 | - | 632 |
| 21 Nov | 95 | 709 | 9 | - | 574 |
| 22 Nov | 76 | 599 | - | - | 473 |
| 23 Nov | 45 | 312 | - | - | 289 |
| 24 Nov | 51 | 388 | 25 | - | 349 |
| 25 Nov | 76 | 535 | 25 | - | 508 |
| 26 Nov | 48 | 360 | - | - | 334 |
| 27 Nov | 99 | 713 | - | - | 673 |
| 28 Nov | 97 | 743 | 9 | - | 593 |
| 29 Nov | 76 | 592 | 16 | - | 483 |
| 30 Nov | 32 | 219 | 22 | - | 210 |
| 1 Dec | 35 | 241 | 8 | 10 | 225 |
| 2 Dec | 49 | 358 | 33 | 33 | 345 |
| 3 Dec | 57 | 428 | 57 | 57 | 392 |
| 4 Dec | 66 | 503 | 66 | 66 | 483 |
| 5 Dec | 76 | 598 | 55 | - | 480 |
| 6 Dec | 62 | 444 | 34 | - | 335 |
| 7 Dec | 36 | 235 | 36 | 36 | 222 |
| **Total** | **1,304** | **9,704** | **455** | **202** | **8,605** |

## Coefficients

Both stages converged (Newton, gradient under 1e-6).

| Term | Stage | Coefficient | se |
|---|---|---:|---:|
| **ml_lp** | HRN | 1.0704 | 0.0605 |
| **spd_last_z** | HRN | 0.1231 | 0.0342 |
| **spd_none** | HRN | 0.0025 | 0.1604 |
| **pp_r1** | HRN | 0.3772 | 0.2668 |
| **pp_r2** | HRN | 0.3621 | 0.1566 |
| **pp_r3** | HRN | 0.0518 | 0.1803 |
| **pp_r4** | HRN | 0.0413 | 0.2821 |
| **pp_score_z** | HRN | 0.0760 | 0.1888 |
| **pp_r1_lead** | HRN | -0.0998 | 0.1417 |
| **psr_z** | Cramer | 0.1793 | 0.1146 |
| **psr_r1** | Cramer | 0.0958 | 0.2087 |
| **psr_fts** | Cramer | 0.6649 | 0.3522 |

The standard errors are from the penalised information matrix. Only ml_lp, spd_last_z and pp_r2 are more than two
standard errors from zero. The Cramer terms sit close to their prior on 202 races.

## In-sample fit

In-sample, not evidence: every race below was in the fit. Winner's log loss a race.

| Races | n | Uniform | Morning line alone | HRN stage | HRN + Cramer |
|---|---:|---:|---:|---:|---:|
| **All** | 1,304 | 1.9791 | 1.7609 | 1.7437 | - |
| **Cramer races** | 202 | - | 1.7238 | 1.6800 | 1.6510 |

The model's top choice won 33.6% of the 1,304 races, in-sample.

## Checks

- `tests/test_us_hrn_cramer_model.py`: chances sum to 1 a race; a race without Cramer takes the HRN-only chance and
  is flagged; a Cramer file missing a priced runner is not used; only an early morning page's figure is read; a card
  of day D reads no other day; scrambled results on or after D leave D's predictions unchanged; the fit never reads
  the lockbox; the fit is reproducible; the frozen file's sha256 matches the module and the ledger; a changed frozen
  file is refused; the local files refit to the frozen coefficients exactly.
- The leak check on the real files, cut at the lockbox: results on or after D scrambled (seed 7), predictions for
  3 Dec (781 runners, 89 races, 82 with Cramer) and 5 Dec (1,266 runners, 140 races) moved by 0.0.
- Predict on 7 Dec: 277 unscratched runners, 36 races, all 36 with Cramer, chances summing to 1 in every race.

## Not done, and not verified

- No Actions workflow for a fit on the S3 archive (Feb - Dec 2026). Power Picks start 15 Nov and Cramer 1 Dec, so
  the longer archive could only refit ml_lp and the two speed terms; ml_lp's se is already 0.06. Whether the
  archive's morning pages were fetched before first post in earlier months is not checked.
- The morning page's figure being the horse's last run's figure is not verified here: the check is registered as
  `us-hrn-backfig-1207` and no result line for it is in the ledger.
- Power Picks rows before 4 Dec 2026 were parsed before the parser fix of that date (`us/panel.py` PARSER_FIX).
  They are used here as the file holds them.
- p_hc is over the runners not marked scratched when predict runs. Late scratches are handled by renormalising over
  the starters, which the logit makes exact.
