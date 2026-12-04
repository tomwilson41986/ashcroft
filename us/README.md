# The US thoroughbred model

The owner's ask, 2 Dec 2026: "track these picks and build a US Betting Model using all of our data and existing
infrastructure", ashcroft, Blandford, the horse backend, the horse scraper and every relevant repository. The UK/IE
approach (market-blind metrics, walk-forward model, the closing-price model, backs at an early price laid at the SP)
rebuilt for US racing in its own package and jobs, like `au/`. The live UK/IE system is never changed for it
(CLAUDE.md, Rules; `tests/test_workflow_guards.py`): this package imports the UK/IE and AU code and never edits it.

Evidence before this: `reports/all_markets_priorities.md` (3 Oct 2026) dropped US win markets as too thin for a
GBP250-to-win rule; `reports/other_markets_and_stakes_1002.md` put a US runner's traded money at a few hundred pounds.
So the first gate is liquidity, at stakes far below the UK trader's.

## Stages and gates

Each gate is pass/fail. A fail stops the work, and the next stage costs nothing until the gate is passed.

| Stage | Who | What | Gate |
|---|---|---|---|
| 1. Data | Claude | BSP targets and the liquidity report from the US price files in our archive (`us/data.py`, workflow `us-data.yml`); joins with the US form we hold (below), with row counts | **A**: enough money trades before the off at a stake the owner names (the liquidity report, by track and price band) |
| 2. Paper tracking | Claude | Every pick of the HRN contest lines (winchell_ea_ratings `contests/`) scored at the BSP with commission, settled by the price files: profit, strike rate, CLV against the morning line | **B**: a line's paper return beats the BSP's own after commission over a period fixed before it is read |
| 3. Model | Claude | A walk-forward win model on the US form (morning line, speed figures, trainer and jockey records, HRN rank and reports, Beyers and sires) scored against the BSP, leak-tested | **C**: held-out error against the BSP beats the market-only model by a threshold the owner approves before it is read |
| 4. Books | Claude | US WIN books recorded on a runner free in US hours (a second runner, like `au-night`); the UK runner is the live trader's until 21:35 UK | **D**: stakes the owner names fill before the off |
| 5. Paper trading, then live | Claude, owner's go | Paper trading on the recorded books; live only with the owner's approval of stakes and limits, through `desk/` | Owner approves |

## The US data we hold (outside this repository)

| Source | Where | What |
|---|---|---|
| Betfair price files, USA win | `s3://$CAPTURE_BUCKET/betfair_prices_raw/` (this repo's archive) | BSP, result, matched money per runner, from 2018 |
| HRN Power Picks, Pro Reports, contest lines | `winchell_ea_ratings` `contests/` | HRN rank, score and lead; pace, post bias, first-timer ratings; our scored lines from 15 Nov 2026 |
| HRN entries and results feed | `winchell_ea_ratings` `contests/data/morning_lines.sqlite` | Morning line, last speed figure, trainer, jockey, sire, results and exotics, every HRN track from 18 Nov 2026 |
| DRF results archive | `usracingresultsdb` `data/drf_results.sqlite` | 10,988 races, 63 tracks, 14 Jun - 14 Sep 2026: Beyers, fractions, connections, claims, payoffs |
| Pedigree and sales | `HorseRacesBackend` | Sire and dam records (first-time starters) |
| Blandford sectionals, the horse scraper | this repo `blandford_*`, `daily-horse-scraper` | GB/IE only: not used for US races |

## What is here

- `config.py`: the jurisdiction's settings (price-file market, country codes, store keys, race times in UK hours,
  race-type families, US distance units).
- `data.py`: `--markets` lists the archived markets that look American; `--build` writes the BSP targets and the
  liquidity report to `s3://$CAPTURE_BUCKET/sources/us/`.

## Status (2 Dec 2026)

Stage 1 written, not yet run: the first `us-data.yml` run reads the archive and reports the market name, rows in and
out, drops and the liquidity by year, track and price band. No figure is claimed here until it has run.

## The Benter test (us/benter.py)

The one gate that defines an edge: a conditional logit of the winner on log BSP chance plus one candidate block,
fitted on one fold and scored on the next, read as the change in the winners' log loss per race with a 90% race
bootstrap. Only whitelisted columns enter the fit, the join reads no result, and a read needs its registration
in `reports/research_ledger.jsonl` and runs once. Candidates live in `us/benter_inputs/` (README there);
`us/track_map.csv` maps DRF track codes to Betfair's track names. Workflow `us-benter.yml`: `join-only` on a push,
`read` for the one registered run.

First read, `us-benter-drf-v2` (4 Dec 2026, run 47319600756): the DRF form model's chance beside the BSP.
Underpowered as registered (2,117 scored races, minimum 2,500). Beta alone 0.9677, the model's weight -0.1167
(se 0.076), delta log loss -0.000121 a race (90% -0.001444 to +0.001214). 4,080 of 7,149 races joined whole
(57.1%): Betfair listed 26 of the 53 DRF tracks in 15 Jul - 14 Sep 2026. Reports in `reports/us_benter/`.

## The forward panel (us/panel.py)

One row a Betfair runner for every US race where we hold HRN Power Picks: rank dummies, the score's z within the
four, the lead, and Cramer's Projected Speed Rating over the whole field where a Cramer file is held. A card is used
only when its file was held before first post, and the builder reads no price and no result. Workflow
`us-panel.yml` builds it daily to `sources/us/panel/<date>.parquet` and prints counts only. The two blocks are
registered as `us-benter-hrn-psr-1205`: block `hrn` is read once at 2,000 joined forward races (cards from 5 Dec
2026), block `psr` once at 3,000; nothing is read before. History for the join-rate check: `us/panel_inputs/`.

Cramer PDFs arrive by hand. `python -m us.cramer_parse <folder> --store` parses a folder of
`<TRACK>_<YYYY-MM-DD>_full_pp.pdf` files and archives them to `sources/us/cramer/raw/<date>/` and
`sources/us/cramer/parsed/<date>.csv`, each row stamped with the time its file was first stored. No fetcher is
built. `us/power_picks.py` now writes the same first-stored stamp (`fetched_at_utc`) into its parsed table; the
picks file the bettor reads is unchanged.
