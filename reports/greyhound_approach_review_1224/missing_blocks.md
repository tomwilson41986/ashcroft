# Greyhounds: which big feature blocks are missing (24 Dec 2026)

Read-only review at block level. No outcome test of a new feature was run (CLAUDE.md: a test is registered before its run); only coverage and power arithmetic. "Inference" marks my own reasoning. Paths are relative to the repo. Tags are in reports/research_ledger.jsonl.

## 1. Answer

1. The largest block missing from the LIVE residual is one already built: the pit tables. The residual reads 406 engine features and no pit table. With 37 tables it gained +0.002545 a race over the current arm (0.0022 to 0.0029; greyhound-residual-batch-1217, run 50047390916). It is not cleared of look-ahead, and which table carries it is unknown.
2. The largest block nobody has tested on the RESULT with enough races is the pre-off price path (T-60 min to T-1 min) as an input beside log BSP.
3. For the price model, the card-time blocks look close to exhausted: the last 13 "*2" rebuilds mostly landed within 0.0008 of zero against a run-to-run spread of 0.00038. Bigger moves need new information, not more folds of GBGB form.
4. Tonight's track, tonight's kennel, weigh-in, reserves, ownership: each is small, unserved by data, or both.

## 2. Inventory: engine groups and other blocks

Change against the stated comparator; negative is better.

| Block | Measured | Source |
|---|---|---|
| times | log-loss -0.00082 | batch 6, reports/greyhound_model.md 26.1 |
| etime | log-loss -0.00048 | same |
| ability | log-loss -0.00019, not significant | same |
| intent | log-loss +0.00004, nothing | same |
| times+etime+ability+intent | log-loss -0.00135 | same |
| parity | log-loss about -0.003 | greyhound_model.md:207 |
| hrb, lib | no stand-alone figure: no data found | - |
| race simulation (added to the four) | -0.00139 in all | batch 6 |
| Betfair forecast price (added again) | -0.00142 in all, almost no rows held | batch 6 |
| weigh-in | log-loss -0.0003 ns alone; -0.00044 at lr 0.05 | greyhound_model.md:743, 1036 |
| previous win-model price (wpred) | RMSE -0.0032 | batch 9, run 41834002314 |
| trainer and owner columns removed | RMSE +0.0058 worse (z 25.1) | batch 37 |
| 17 trainer features in the live residual | carry 0.000241 of 0.001003 a race | trainer-drop-1207 |
| served memory of the model's own misses | RMSE -0.0048, log-loss -0.00047 (z -4.7) | memory-live-1117 |

## 3. Inventory: pit tables, price model, RMSE of log(BSP)

| Table(s) | Change | Batch |
|---|---|---|
| figs (market-implied rating) | -0.027 | reports/greyhound_feature_review.md |
| trials | -0.0099 / -0.0107 | 28 / 26 |
| xtime | -0.0078 trees, -0.0067 stack | 23, 24 |
| speed + seq | -0.0062 | 41 |
| seq | -0.0037, -0.0030 on league | 38, 39 |
| league | -0.0029, -0.0030 | 33, 37 |
| optics | -0.0028 | 28 |
| speed | -0.0025 | 40 |
| irish | -0.0016, replicated live -0.00288 | 45, amendment 17 Nov |
| line, salience, lastrace | -0.0015 each | 30, 31 |
| debut | -0.0010 | 31 |
| fitness | -0.0009 | 28 |
| followed, readers | -0.0006 each | 30 |
| bends, secfig | -0.0003, -0.0002, not significant | 44, 49 |
| fear, ext, clock, litter, dyad, cycle, improve, pedigree, cells, world, irish_market, sectx | about 0 | 28, 30, 31, 46, 47, 50 |
| going, origin, irish_style | +0.0006, +0.0007, +0.0006 worse | 43, 51 |
| trials2 + ability2 | -0.00102 pass | 52-54 |
| draw2 + bend2 | -0.00108 pass; both -0.00167, released | 52-54 |
| speed2 | -0.00079, log-loss -0.00021 (z -3.4), not released | 52-54 |
| xtime2 | -0.00064 (own part -0.00032) | 52-54 |
| mrate, league2, breeding2, market2 | -0.0004, -0.0003, -0.0003, -0.0001 | 52-54 |
| trainer2, form2, pricepath | +0.0001 each | 52-54 |
| recency365, line2, cardread | +0.0002, +0.0003, +0.0003 | 52-54 |
| racectx, sim2, lastrace2, irish2 | +0.0005 to +0.0007 worse | 52-54 |

Run-to-run spread 0.00038. All families forward (pit-forward-1207, 7 Nov to 6 Dec): RMSE -0.0026 (90% -0.0042 to -0.0010), kept; win log-loss +0.00030 (-0.00085 to +0.00145), not established. Tables not listed (ability, trouble, connections, market, breeding, life, form, draw originals) were joined as one early set; a separate figure was not found in what I read.

Point: the price ranking does not transfer to the residual. A block that explains the BSP is by construction information the market already has. Only win log-loss given log BSP counts for the lay.

### The pit arm of the residual, by fold (gain over the BSP a race; run 50047390916 report.json)

| Fold | Current | Pit | Pit less current |
|---|---|---|---|
| 2024 | 0.000668 | 0.003767 | +0.003099 |
| 2025 | 0.001301 | 0.003725 | +0.002424 |
| Jan-May 2026 | 0.001147 | 0.003142 | +0.001994 (rounded) |
| Jun-Sep 2026 | 0.000120 | 0.001858 | +0.001738 |

The extra gain falls as the test nears the fetch date. Inference: that is what a value overwritten with today's state produces, and also what ordinary decay produces; it cannot be told apart here. Suspects not yet cleared: the irish / name_map link, constants fitted on whole history, corrected GBGB fields. Trainer cells are already excluded (greyhound/pit/cells.py:218).

## 4. How many races a new block needs

Calculated from the cadence study's per-race gains (scratchpad cadence-{2024,2025,2026}/races_*.parquet), day-clustered: SD a race 0.0467 over the BSP, 0.0274 for a paired comparison of two close residuals. Smallest gain found with 80% power, one-sided 5%:

| Races | Over the BSP | Paired against a close model |
|---|---|---|
| 6,000 | 0.00150 | 0.00088 |
| 20,000 | 0.00082 | 0.00048 |
| 34,000 | 0.00063 | 0.00037 |
| 143,000 | 0.00031 | 0.00018 |
| 250,000 | 0.00023 | 0.00014 |

Today's whole edge is 0.000905 (135,059 races). So anything held only since Oct/Nov 2026 cannot be judged on the result yet. A paired SD grows when the arms differ more, so for the price-path block use the first column as the cautious case.

## 5. Candidates, ranked

| # | Block | Held? | Known before the lay? | Tested? | Why the BSP could be wrong | Cost |
|---|---|---|---|---|---|---|
| 1 | Pit tables in the residual, by table | yes | yes, except CARD_UNSAFE | only as one lump of 37 | public form that few price on (trials, Irish form, sectional) | M |
| 2 | Pre-off price path and win/place gap | GB Jan-Sep 2026, WIN and PLACE | T-1 yes, needs a book read | path never on the result; the gap once, 28 days | late moves under- or over-react | M |
| 3 | Beaten-lengths surprise against the BSP | yes | yes | no result found | market slow to update on margins | S-M |
| 4 | Vacancy and field shape in the residual | yes | yes, bar late non-runners | on price only | five-runner races rose 9% to 43% | S |
| 5 | Tonight: track side, going, kennel | history yes, live partly | only with fast results | never | results at the same meeting ignored | M-L |
| 6 | Timeform ratings / fair odds | no | days before (their FAQ) | never | independent view | owner's decision |
| 7 | W/M seeding | no | on the card | never | constrains the draw | S if a source exists |
| 8 | Race-level uncertainty | yes | yes | price only (+0.0005) | market spread too tight in some races | S |
| 9 | Stream money flow | from 5 Nov | yes | closing price only | informed late money | L |
| 10 | Betfair forecast price, adjustment factor | from 6 Oct | yes | batch 6, no rows | crowd anchors on it | S |
| 11 | Trainer on the day | from about Oct 2025 | yes | trainer2 +0.0001 | recent kennel change | time only |
| 12 | Time-since features | yes | yes | recency365 +0.0002, fitness -0.0009, clock 0 | - | drop |
| 13 | Pairwise rivals | yes | yes | dyad about 0 | too few repeat meetings | drop |
| 14 | Weigh-in | history only | no live source | -0.0003 ns | - | drop |
| 15 | Sales / ownership moves | snapshots from 14 Nov 2026 | - | no | - | wait |
| 16 | Reserves | raw GreyhoundAPI lists, unbuilt | yes | never | late, less studied dog | S check first |

### 5.1 Pit tables into the residual
- Exact test: residual folds and 20 seeds as in residual_batch.py. (a) Provenance first: build each table twice, on the store cut at day D and on the full store, for several D, and require equal values for rows up to D; drop columns that move. A cut check only finds rows added later. Fields overwritten in place need a comparison of two raw fetches of the same old day. (b) Then grouped arms: each family added alone to current, and each removed from all, families fixed before the run: ability/figs, trials, times (xtime, speed, seq, secfig), line/bend/draw, irish, connections/breeding, readers/optics/salience. (c) Forward days after the fit as the referee.
- Reading: win log-loss against current, paired by day, interval above zero after a multiplicity correction, positive in each of four folds, and the gain on forward days not below the fold gain's lower bound.
- The pit arm also cut the place loss (-0.001836 against current), so read place as a guard, not a target.

### 5.2 Pre-off price path
- Held: Betfair Historic BASIC, January to September 2026, GB, every market type (sources/betfair_imports.json). betfair_historic.py keeps the last trade at T-1440, T-60, T-15, T-1 minutes and the close, WIN and PLACE; 34,174 GB races paired. BASIC is one-minute last traded price without volume, from 2016, free but must be "purchased" on the site (https://betfair-datascientists.github.io/data/usingHistoricDataSite).
- Already tested: the win/place gap. Run 41803082690 (greyhound_model.md:1245, research/greyhound/cross_market.py) found no gain in the result's log-loss at any mark: 50,886 runner-marks over 28 days. By section 4 a sample of that size could only have seen a large gain, so it rules out a big effect, not one of today's size. The place-against-Harville betting rules also failed (edge search family 6). So the gap is a secondary column here; the path is the new part.
- Never tested: the path beside log BSP, target the result.
- Columns, race-centred: log(p_T1 / p_T15), log(p_T15 / p_T60), sum of inverse prices at T-1, minutes since the last trade, count of dogs with no trade; second arm adds log(q_place / q_Harville) at T-1.
- Never put BSP against the T-1 price in as a feature: it is unknown at the lay.
- A subtlety (inference): given log BSP as offset, the path also enters through the unknown T-1 to BSP move. A fitted coefficient mixes "the BSP under-reacted" with nothing harmful to the bet, because the lay settles at the BSP. That is the quantity wanted. The live pick must however be made on a forecast BSP, or by the residual term alone, as now.
- External: Hanyu, Ishii, Otani, Teramoto 2025 (https://arxiv.org/html/2509.14645v1), 894,127 JRA observations: the 5-minute odds change has coefficient -0.3559 (SE 0.0381) at given final odds, -0.167, -0.105, -0.070 at 10, 15, 20 minutes; their ex-ante tests worked only sporadically. Parimutuel horses, so transfer to a BSP auction is a hypothesis.
- Exact test: conditional logit with offset log BSP and the three path terms, fit Jan-Apr, test May-Sep 2026, by-day bootstrap; then as columns in the tree residual. The May-Sep test is about 19,000 races (inference from 34,174 over nine months), so only a gain near 0.0008 is visible. Obtaining 2020-2025 BASIC files is the step that makes it decisive.
- Live need: a T-60 s book. Only 31 of 592 lays had a live-key book within 120 s (impact-1130), so capture must be fixed first. Lays are sent 600 s to 20 s before the off (greyhound/sp_lay.py CONFIG), so timing allows it.

### 5.3 Beaten-lengths surprise
- s = the dog's race-centred beaten lengths less what its BSP implied, the expectation fitted on earlier years only by track, distance, field size and log BSP.
- Columns: decayed mean of s by dog (half-lives 3 and 10 runs, shrunk), by dog x trap third, by sire x distance band, and its slope; exclude trainer.
- Different from gp_bsp_* (win-based A/E and order against the market) and from the served memory (the price model's own misses). It follows CLAUDE.md's rule on the most informative outcome.
- Exact test: one add-on arm in the residual folds; also a price arm. Expect overlap with figs and gp_ (inference).

### 5.4 Vacancy and field shape
- Races with six runners: 90% (2018) to 52% (2026); five runners 9% to 43% (reports/greyhound_data_audit.md finding 2). In served days 7 Nov to 6 Dec: 59% six, 38% five, 3% four.
- greyhound/metrics.py:348 uses an empty box only as room in the pace map. Explicit columns (ln_nb_vacant, nx_free_in, nx_free_out, vacant_room) sit in pit tables the residual does not read.
- External evidence on trap bias is mixed. Butler, Butler and Gaine (https://cora.ucc.ie/items/c61cab09-3ce2-447a-a4e0-54fd12428231) find a trap 4 disadvantage not in odds. Our own A/E at the BSP by trap, 2019-26, is 0.988, 1.004, 0.998, 1.009, 1.009, 0.994 (trap-residual-1116): trap 4 is not overbet at the BSP.
- Exact test: add four columns plus field size and (vacant inside) x running line; read on all races and, as a second registered number, on five-runner races.
- Caution: the field is the field as run. The price files show 2 withdrawn selections in 120,092 races, so a late scratch cannot be separated in the history.

### 5.5 Tonight
- All engine and pit features read earlier days only (greyhound/pit/core.py). At least 3 earlier races the same track and day: 76.4% of races; at least 5: 60.7% (served frame, 7 Nov to 6 Dec).
- Size (my arithmetic, assumed normal side bias; NOT data): if a track's inside/outside log-odds bias not in the price has a nightly SD of 0.10, a shrunk reading from winners alone gains about 0.00004 a race, from all beaten margins about 0.00016; at SD 0.20 about 0.0007 and 0.0023. The nightly SD of the bias beyond the BSP is the number that decides it, and it can be estimated from history cheaply.
- First test, therefore: a random-effects estimate of the track x day x side variance in results given the BSP, 2020-2026. If the SD is under about 0.15, stop.
- Kennel tonight: depends on trainer at the time, held only from about October 2025.
- Live data: greyhound/book_record.py learns winner and BSP inside about 30 minutes; no times or margins. GBGB's same-evening delay: no data found (at 08:25 UTC on 24 Dec the day's list was empty; 249 rows for 23 Dec by then).
- Serving writes each race once, at the first serve at least 10 minutes before the off, so an at-the-off step would be needed.
- Canfield, Fauman and Ziemba 1987 (search abstract only): post bias existed but the odds adjusted for it.

### 5.6 Outside data
- Timeform (https://api.timeform.com/greyhoundracingapi/FAQ): fair odds, ratings, sectionals about 10 minutes after a race. Cost and depth of history are not stated. Ask for the history first; without about 34,000 past races with values as published, it cannot be judged.
- Benter (1994) is the test to apply: the tipster composite had stand-alone R2 0.1014, the fundamental model 0.1016, yet they added 0.0002 and 0.0090 to the public's 0.1237. Judge a feed only by what it adds to the BSP.
- W/M seeding: GBGB rule 78 defines it and it is on the racecard; no table holds it.

### 5.7 Race-level uncertainty
- racectx was +0.0005 worse on price. A temper on the BSP by race has never been read on the result (discovery sp-02, sp-08).
- Exact test: P proportional to BSP chance ^ beta(x), beta linear in at most four card-time race terms (field size, debutants, spread of rating uncertainty, handicap flag). The live residual cannot do this well, since the BSP is not among its features.

## 6. Do not reopen
dyad, clock, cycle, weather (no 2026 source), origin, world, irish_market, sectx, bends, more time-since variants, weigh-in without a live source, sales. Reason to reopen one: new data, or inclusion as part of the residual family test in 5.1 (a different target).

## 7. Sources held but thin
- Forecast price: from 6 Oct 2026; whether adjustment_factor is populated for greyhounds is not verified; betfair_recorder.py:57 records it and nothing reads it.
- GreyhoundAPI carries the last Betfair back and lay price before the off for GB runners (sources/greyhoundapi.py:449). No GB use found in the code. The moment it was taken and its coverage by year must be checked before use; if timestamped before the off for several years, it is a second route to a T-1 history for 5.2.
- Stream: from 5 Nov 2026. Use for the closing forecast; about a year is needed for the result.

## 8. Not covered
Column-level review of every feature (other reviewers); S3 contents; per-table effect in the residual (does not exist); any result of a new feature.
