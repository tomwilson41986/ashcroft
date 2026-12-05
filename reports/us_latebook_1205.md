# racing² - the late US book in the Betfair Historic BASIC bundle, 4 Dec 2026

Ledger: us-latebook-step1-1205 (descriptive, zero trials) and us-latebook-1205 (registered, 2 rules, read once). Code: us/latebook.py, workflow us-latebook.yml. S3 read-only; nothing was bet and nothing in the live jobs changed.
Source of every figure: step 1 is run 47342604797 (push of 397b365, artifact 15846553905), stored as reports/us_latebook/us_latebook_step1_run47342604797.json. The read is run 47344315927 (workflow_dispatch, attempt 1, on 82a50f3, artifact 15844954745), stored as reports/us_latebook/us_latebook_read_run47344315927.json. The registration is commit 82a50f3 (13:29:35 UTC), pushed before the dispatch; the read started at 13:29:47 UTC.

**A last traded price is not a price anyone could take. BASIC holds no size, no offer and no spread. Nothing below is a rule and nothing below licenses a bet.**

## Result

- (a) The BSP forecast passes by its registered rule, and the gain is too small to matter. At T-1 on 27,425 scored races the blend p_ltp^a x p_m0^b misses the BSP by 0.20135 of log chance, the rescaled price by 0.20188 and the price as it stands by 0.20609. M0's weight is b = 0.029. Its gain over the rescaled price is 0.0005, which is 0.26% of the price's own error.
- (b) The winner fails. Beside log p_ltp at T-1 the M0 coefficient is -0.014 (se 0.012) on 32,954 fit races, and the winners' log loss moves by +0.006 mnats a race on 27,389 scored races (90% -0.056 to +0.063).
- About nine tenths of the blend's gain over the raw price is the rescaling, not M0. The fitted exponent on the price alone is 1.035: last traded prices are compressed against the BSP, favourites a little long and outsiders short.
- On fresh prices (every runner's price changed within 5 minutes of the mark, 22,695 scored races) the answer is the same: (a) 0.0004, (b) alpha -0.011. The AU result, an edge that lived in stale prices, is not what happened here; there was no edge to start with.
- The price does not move toward M0. At T-1 the slope of the move to the BSP on the M0-vs-price disagreement is -0.013 on the score fold, and of the runners M0 rates most above the price 41% moved its way.
- The sample is large. 89.2% of thoroughbred markets have a last traded price on every runner at T-1 (60,573 of 67,897); 33.2% at T-15; 0.7% at T-60. The US book in BASIC is a T-1 book.
- I would not carry this to the live book. A last traded print sits a median 3.3% under the BSP at scheduled T-1; on the one recorded stream day the best back was 8% under it at T-2 (us-b2l-stream-1203). The gap between a print and an offer is larger than anything M0 adds here.

## What was read

- 71,212 US WIN markets and 620,590 runner rows in the tables au/historic.py parsed from the bundle; 513,328 with a BSP above 1. All three match the census (run 47327060550).
- 511,545 runners that ran with a usable BSP, in 67,987 markets, 31 Dec 2023 to 3 Oct 2026. Dropped: 109,011 non-runners and 34 starters without a usable BSP. 25 rows carry a BSP of Infinity, which the first step-1 run (47340946648) counted as a price; fixed before the registration. No duplicates, no nulls in market, selection, date, BSP or result.
- 510,916 of those runners have an M0 chance (sources/us/model_report_oos.parquet); 67,892 markets have one on every runner. The bundle's result agrees with the M0 file's on 510,912 of 510,916.
- The thoroughbred filter by name set aside nothing. None of the 67,897 markets in the M0 file is marked "(Harness)" or "(Qh)" in 2024-2026, and none is named Pace or Trot. 90 markets (619 runners) are not in the M0 file and are left out.
- The tables hold no time of the trade. We read the age of each price from the bundle itself (904,002 files, read to the cut): minutes from the price's last change to the mark. The bundle pass gives the table's own price on 489,727 of 489,908 T-1 prices, 342,989 of 343,685 at T-15 and 66,810 of 66,925 at T-60; an age is kept only where they agree.

## Step 1: coverage

| mark | runners with a price | share of 510,926 | markets with a price on every runner | share of 67,897 | every price changed within 5 min | share |
|---|---:|---:|---:|---:|---:|---:|
| T-60 | 66,821 | 13.1% | 481 | 0.7% | 24 | 0.0% |
| T-15 | 343,276 | 67.2% | 22,549 | 33.2% | 12,717 | 18.7% |
| T-1 | 489,394 | 95.8% | 60,573 | 89.2% | 51,905 | 76.4% |

By month the T-1 full-book share runs from 77.9% to 96.3% and the T-15 share from 16.5% to 53.6%; the monthly table is in reports/us_latebook/us_latebook_step1_run47342604797.md.

The ten largest tracks, and the two thinnest of those with 1,000 markets or more:

| track (Betfair's name in the M0 file) | markets | runners with a price T-15 | T-1 | full book T-15 | full book T-1 |
|---|---:|---:|---:|---:|---:|
| Gulfstream Park | 5,155 | 74.4% | 98.6% | 36.8% | 95.0% |
| Philadelphia | 3,726 | 67.2% | 97.3% | 31.8% | 91.9% |
| Charles Town | 3,524 | 49.9% | 91.5% | 18.2% | 74.4% |
| Woodbine | 3,042 | 70.5% | 97.6% | 32.3% | 91.5% |
| Laurel Park | 2,948 | 70.5% | 93.3% | 37.9% | 87.4% |
| Horseshoe Indianapolis | 2,513 | 66.5% | 95.5% | 30.0% | 89.4% |
| Santa Anita Park | 2,445 | 79.5% | 99.2% | 49.2% | 96.9% |
| Tampa Bay Downs | 2,271 | 70.8% | 94.1% | 34.6% | 88.8% |
| Churchill Downs | 2,185 | 67.5% | 95.7% | 28.1% | 89.2% |
| Penn National | 2,081 | 69.6% | 96.3% | 39.7% | 89.6% |
| Delta Downs | 1,462 | 60.4% | 87.3% | 25.9% | 74.3% |

61 track names in all; several are one track under two spellings ("Mountaineer" and "Mountaineer Park", "Lone Star" and "Lone Star Park").

## Step 1: the age of the price

Minutes from the price's last change to the mark. A BASIC file carries a price when it changes, so this is the longest the price can have stood.

| mark | prices with an age | 10% | 25% | median | 75% | 90% | within 1 min | within 5 | within 15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T-60 | 66,706 | 4.75 | 14.73 | 39.81 | 89.41 | 170.94 | 2.8% | 10.4% | 25.4% |
| T-15 | 342,580 | 0.27 | 0.68 | 1.84 | 4.69 | 11.38 | 35.9% | 76.6% | 93.4% |
| T-1 | 489,213 | 0.13 | 0.34 | 0.68 | 1.19 | 2.51 | 72.1% | 96.3% | 99.4% |

The marks are before the scheduled off, and US races go off late. Of 67,817 markets with an in-play time the median turned in play 4.49 minutes after the scheduled off (a quarter over 8.13, a tenth over 14.4); 44.2% were more than 5 minutes late and 2.2% went early. "T-1" is about five and a half minutes before the real off.

## Step 1: the price over the BSP

Median last traded price / BSP by band of the BSP (us/lay_study.py bands). The bands are cut on the BSP itself, so a horse that drifted late lands in a higher band with a price that looks short: part of the slope down the table is that selection. "Fresh" is a price that changed within 5 minutes of the mark.

| BSP band | T-15 runners | T-15 median | T-15 fresh | T-1 runners | T-1 median | T-1 fresh |
|---|---:|---:|---:|---:|---:|---:|
| all | 343,276 | 0.956 | 0.980 | 489,394 | 0.967 | 0.971 |
| [1.0, 2.0) | 10,956 | 1.137 | 1.129 | 11,380 | 1.039 | 1.039 |
| [2.0, 3.0) | 28,824 | 1.105 | 1.098 | 30,724 | 1.030 | 1.030 |
| [3.0, 5.0) | 66,047 | 1.068 | 1.064 | 73,378 | 1.017 | 1.016 |
| [5.0, 8.0) | 68,129 | 1.030 | 1.032 | 80,527 | 1.000 | 1.000 |
| [8.0, 13.0) | 59,325 | 0.941 | 0.957 | 77,573 | 0.974 | 0.974 |
| [13.0, 21.0) | 40,785 | 0.787 | 0.822 | 67,253 | 0.947 | 0.949 |
| [21.0, 34.0) | 24,366 | 0.682 | 0.735 | 49,490 | 0.923 | 0.929 |
| [34.0, 55.0) | 16,575 | 0.588 | 0.652 | 36,412 | 0.880 | 0.887 |
| [55.0, 1001.0) | 28,269 | 0.395 | 0.448 | 62,657 | 0.727 | 0.740 |

At T-60 the median over all bands is 0.907 on 66,821 runners.

## Step 2: the registered read

Fit 1 Jan 2024 - 30 Jun 2025, score 1 Jul 2025 - 30 Sep 2026. Thoroughbred races where every runner that ran has a last traded price at the mark and an M0 chance; chances normalised within the race. T-1 is the primary mark and the only one judged.

- T-1: 60,570 races and 448,851 runners of 67,897 thoroughbred races. Dropped: 7,323 for a runner without a price, 3 for a starter without a usable BSP, 1 for a runner without an M0 chance. 4,693 of the races kept had a horse taken out after it held a T-1 price.
- T-15: 22,548 races and 152,961 runners of 67,897 thoroughbred races. Dropped: 45,346 for a runner without a price, 3 for a starter without a usable BSP, 0 for a runner without an M0 chance. 1,929 of the races kept had a horse taken out after it held a T-1 price.

### (a) The BSP forecast: mean absolute error of log chance against the BSP, score fold

| sample | scored races | price as it stands | price rescaled (a0) | blend | a | b (M0) | blend minus rescaled (90%) | blend minus raw (90%) | reading |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T-1 (primary) | 27,425 | 0.20609 | 0.20188 (1.035) | 0.20135 | 1.024 | 0.029 | -0.000524 (-0.000586 to -0.000458) | -0.004738 (-0.004960 to -0.004518) | pass |
| T-1, every price fresh | 22,695 | 0.19739 | 0.19383 (1.032) | 0.19343 | 1.022 | 0.026 | -0.000399 (-0.000460 to -0.000334) | -0.003957 (-0.004191 to -0.003737) | not judged |
| T-15 (secondary) | 11,821 | 0.35040 | 0.33883 (1.071) | 0.33599 | 1.012 | 0.141 | -0.002843 (-0.003340 to -0.002301) | -0.014405 (-0.015118 to -0.013555) | not judged |
| T-15, every price fresh | 7,278 | 0.33452 | 0.32210 (1.064) | 0.31999 | 1.014 | 0.120 | -0.002108 (-0.002671 to -0.001547) | -0.014532 (-0.015495 to -0.013643) | not judged |

For scale, at T-1 M0 alone misses the BSP by 0.74374 and a uniform field by 0.97048.

### (b) The winner: conditional logit, winners' log loss a race, score fold

| sample | scored races | beta, price alone | beta, with M0 | alpha, M0 (se) | stage B minus stage A (90%) | reading |
|---|---:|---:|---:|---:|---:|---|
| T-1 (primary) | 27,389 | 1.0215 | 1.0269 | -0.0137 (0.0123) | 0.000006 (-0.000056 to 0.000063) | fail |
| T-1, every price fresh | 22,667 | 1.0188 | 1.0232 | -0.0114 (0.0132) | -0.000013 (-0.000068 to 0.000042) | not judged |
| T-15 (secondary) | 11,803 | 1.0225 | 0.9802 | 0.0970 (0.0216) | -0.000311 (-0.000976 to 0.000328) | not judged |
| T-15, every price fresh | 7,268 | 0.9966 | 0.9762 | 0.0472 (0.0305) | 0.000112 (-0.000323 to 0.000530) | not judged |

Winners' log loss on the same scored races, each price as it stands: at T-1 the BSP 1.56412, the last traded price 1.58498, M0 1.82997; at T-15 1.49631, 1.54377 and 1.74174. The BSP beats the T-1 print by 20.9 mnats a race and the T-15 print by 47.5. 104 T-1 races and 43 T-15 races without exactly one winner are left out of (b).

At T-15 M0 has a positive coefficient on the fit fold (0.097, se 0.022) and does not help out of sample; on fresh T-15 prices the coefficient halves. I read that as M0 standing in for a price that had not yet formed, on the third of races that trade early.

## Step 3: the move from the price to the BSP, by fifth of the M0-vs-price disagreement

Descriptive, score fold. Disagreement = log(p_m0 / p_ltp): above zero, M0 makes the horse likelier than the price does. Move = log(p_bsp / p_ltp): above zero, the horse shortened into the BSP. No P&L is claimed.

| fifth | T-1 runners | median disagreement | mean move | moved toward M0 | T-15 runners | median disagreement | mean move | moved toward M0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 40,198 | -0.749 | -0.0300 | 52.5% | 15,728 | -0.732 | -0.1230 | 55.3% |
| 2 | 40,198 | -0.219 | -0.0361 | 53.4% | 15,728 | -0.240 | -0.1050 | 55.7% |
| 3 | 40,198 | 0.187 | -0.0493 | 45.2% | 15,727 | 0.118 | -0.1204 | 44.5% |
| 4 | 40,198 | 0.646 | -0.0740 | 42.0% | 15,728 | 0.508 | -0.1555 | 39.7% |
| 5 | 40,198 | 1.404 | -0.0743 | 40.9% | 15,728 | 1.156 | -0.1194 | 39.3% |

Slope of the move on the disagreement: T-1 -0.0128 on the score fold (-0.0153 on all 448,851 runners, -0.0121 on fresh prices); T-15 0.0274 (0.0511 on all 152,961, -0.0034 on fresh prices).

Every fifth has a mean move below zero, and at T-1 the two fifths M0 rates highest have the largest. M0 is compressed (us-scorecard-1204), so the runners it rates above the price are mostly outsiders, and outsiders' last prints sit short of the BSP. The table is the price's own favourite-longshot slope sorted by M0, not M0 calling the move. The spread caveat runs the other way and would flatter M0: a print on the wrong side of the spread shifts the disagreement and the move together. Even with that help the T-1 slope is below zero.

## Does it carry to the live book

- Clock. The marks are scheduled-off marks and the live bettor acts on the scheduled off too (T-2), so the clocks match. The real off is a median 4.49 minutes later.
- Price. Not like for like. A last traded price has no size and no side. The stream day's best back at T-2 was a median 0.92 of the BSP; the T-1 print here is 0.967. One day against 33 months, so I would not subtract them, but the direction is plain: the offer is worse than the print.
- Size of the effect. M0's gain in (a) is 0.0005 of log chance, about a twentieth of one percent of a price. On the stream day the best back at T-2 sat a median 8% under the BSP.
- Winner. M0 adds nothing on the winner beside the print, at T-1 or out of sample at T-15.
- By the registration, the pass on (a) licenses one paper test of the same two measures on the recorded stream, with best back, best lay and size. That test is already in the review as item 10 (M0 at T-10 beside the best back). On this evidence I expect a null and would not move it up the list.

## Not verified

- Whether a plain track name hides quarter-horse or mixed cards (Los Alamitos, Remington Park and others race both). The name filter found nothing to drop. A later step-1 run (47346751524, commit d75db69, artifact 15847809512; every other table identical to run 47342604797) lists Betfair's market names: none of the 67,897 gives a distance in yards, all are written in furlongs and miles ("R# #f Claim" 18,017, "R# #m Claim" 8,698, "R# #f Mdn Claim" 7,172). A quarter-horse sprint written as "2f" would not show, so this stays open.
- The account's commission rate. No P&L is computed here, so it does not enter.
- M0's known look-aheads (the final field in its within-race features, same-day name clashes: review section 2 items 18 and 19) are not corrected. Both lean toward M0, and M0 still fails (b).
- BASIC's resolution. The ages are of the price's last change as the files carry it; a trade at an unchanged price leaves no mark, so a price can be fresher than its age and never staler.
- The bundle is cut short at 3 Oct 2026 and the M0 file ends 30 Nov 2026; the score fold stops at 30 Sep 2026.
