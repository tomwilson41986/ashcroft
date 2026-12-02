# The greyhound model (the owner's ask, 5 Oct 2026)

Built as the horse model is: results data -> lag-safe metrics -> a market-blind model -> scored against the market.
Code: `greyhound/` (data, metrics, model); full-history run: `.github/workflows/greyhound-model.yml`; tests:
`tests/test_greyhound.py`. The feasibility study before it: `reports/greyhound_feasibility.md`.

## 1. Data

| Source | What | Held |
|---|---|---|
| GBGB results (`sources/gbgb.py`) | every GB run: trap, position, distances, sectional, run and calculated time, comment, weight, SP, grade, trainer, breeding | S3 from 2018 (853k races); locally Jul 2025-Sep 2026 for development |
| Betfair Historic Data (the owner's bundle) | GB/AU/NZ greyhound markets Jan-Sep 2026: first traded, T-1, closing price, BSP, result | S3 and locally |
| Betfair greyhound price files (`sources/greyhound_prices.py`) | BSP, morning and pre-play weighted average prices and traded volumes, 2018 on | built into tables in S3 by the CI run |

## 2. The metrics (`greyhound/metrics.py`, 135 features)

Each run gets its figures first; a dog's form is then those figures over its earlier DAYS (one row a dog a day,
lagged a day), and every group statistic comes from earlier days through `model.lagsafe`, the horse engine's rule.

| Metric | What it is |
|---|---|
| GSR, speed rating | the calculated time (GBGB's going-corrected) against the track and distance's standard winning time, in lengths (0.08 s), with our own meeting variant on top; a figure 40+ lengths off is a bad time in the source and dropped |
| ESR, early speed | the first sectional against the track and distance's standard |
| FSR, run-in speed | the time after the sectional against its standard |
| LBW | lengths behind the winner |
| From the comment | the break (very quick away +2 .. missed the break -2), led early, trouble (crowded, bumped, baulked, checked), running line (rails 1, middle 2, wide 3), finish (ran on +1, faded -1) |
| Trouble-adjusted and clear-run ratings | GSR credited 1.5 lengths a bump; GSR from clear runs only |
| Windows | last 1, 3, 6 runs (mean, best), recency-weighted, trend, consistency; at the track, the track and distance, from this trap |
| RvP | the dog's recent best against the par (winners' GSR) of today's track and grade |
| Trap | today's trap's bias at the track and distance (shrunk), the dog's running line against its trap |
| Trainer, sire | strike rates (shrunk), the trainer's A/E against the SP |
| Market history | the dog's past SP and its A/E against it |
| Freshness, condition, class | days since the last run, trials, age, sex, weight change, grade and distance change |
| Against the field | rank, gap to the best and z-score of the key figures; the pace map (early-speed order, squeezed between faster dogs, a faster dog drawn inside) |

The lag-safety test rewrites the last day's results (orders, times, comments) and requires every feature of that
day's races to be unchanged. It caught a real leak in the first version (a dog running twice in a day read its own
earlier result) before any number below was produced.

## 3. The model and the first result (development data, Jul 2025-Sep 2026)

LightGBM binary on "won", market-blind (no price of the race itself), normalised within the race; walk-forward:
fit from Oct 2025, test Jan-Mar, Apr-Jun, Jul-Sep 2026 each on everything before it. The fit window here is short
(3-9 months); the CI run fits on 2019 on.

| Jan-Sep 2026, 189,673 runners in 34,663 races | Log-loss |
|---|---|
| Uniform (1 / field) | 0.47435 |
| **The model** | **0.45357** |
| Betfair first traded price | 0.44111 |
| Betfair T-1 price | 0.43307 |
| Bookmakers' SP | 0.42963 |
| BSP | 0.42752 |

Calibrated by decile (predicted against actual win rate: 7.8% / 6.4% at the bottom, 33.7% / 35.0% at the top).
Blended with the BSP it takes almost no weight (0.03 against 0.98): **it does not add to the final price**.

Against the early market (Betfair's first traded price; the bundle gives no volume):

| Back at the first price where the model's edge there is | Bets/day | CLV vs BSP | Return at the first price (90%) |
|---|---|---|---|
| > 0 | 298 | +1.7% | +1.3% (-0.3 to +2.9) |
| > 0.1 | 240 | +2.6% | +2.9% (+1.1 to +4.7) |
| > 0.2 | 193 | +3.7% | +3.6% (+1.5 to +5.7) |
| > 0.3 | 154 | +4.9% | +4.7% (+2.2 to +7.2) |

The same picture as the feasibility study, with a better model: form predicts which dogs the market shortens, so the
first prices on them are worth more than their BSPs. Every threshold is shown, none chosen; the full-history run is
the test. A rank objective over the race (LightGBM xendcg, softmax with a fitted temperature) did worse (0.455-0.468
by fold) and is not used.

## 4. The full history (CI run 37308130136: GBGB 2018-2026, fit from 2019, test a year at a time 2021-2026)

**The model against the BSP, by year (price-file markets)**

| Year | Model | BSP |
|---|---|---|
| 2021 | 0.4357 | 0.4219 |
| 2022 | 0.4364 | 0.4218 |
| 2023 | 0.4414 | 0.4244 |
| 2024 | 0.4462 | 0.4265 |
| 2025 | 0.4481 | 0.4265 |
| 2026 | 0.4500 | 0.4275 |

Over the whole period it scores 0.44348 against the BSP's 0.42499, across 1.39m runners and 244,933 markets. In a
blend it takes a weight of 0.115 against the market's 0.946, and the blend scores the same as the market alone.
**The model does not add to the BSP**, and it falls further behind it every year. Whether that is the market
getting sharper or the model's inputs changing (GBGB's grading, sectionals, the number of meetings) is still to
be checked.

The strongest features are: the dog's last three SPs, the recency-weighted GSR against the field (z-score, gap and
rank), runs before, grade change, weight against its mean, A/E against the SP, GSR at the course and distance, and
age.

**The early market: the 2026 Betfair bundle**

The rule is to back at the first traded price where the model's edge there exceeds the threshold.

| Edge | Bets/day | Return at the first price (90%) | CLV vs BSP | The same bets at BSP |
|---|---|---|---|---|
| > 0.1 | 236 | +5.2% (+3.4 to +7.1) | +4.5% | +1.4% |
| > 0.2 | 186 | +7.9% (+5.7 to +10.0) | +6.0% | |
| > 0.3 | 147 | +10.0% (+7.5 to +12.6) | +7.6% | +3.1% (+0.4 to +5.9) |

At T-1 the same rule makes about nothing at the T-1 price, and +1.8% to +2.5% at BSP, with lower bounds just
above zero. The first traded price can be thin: the bundle shows no volume behind it, so these fills are unverified.

**The price files (2021-2026): morning WAP with its traded volume** (CI run 37316328027, the corrected scoring;
`reports/greyhound_model_ci_1005.json`)

The joins are sound: 244,933 markets matched GBGB's races, and the file's result disagrees with GBGB's in only 219
of them, which are dropped.

The prices are sparser than they looked:
- **The pre-play WAP is empty** in every greyhound file (0% of runners priced), so it cannot be scored.
- **The morning WAP prices 14.7% of runners**, and every runner in only 11.1% of markets. Morning volume per runner
  is £0 up to the 75th percentile and £259 at the 90th. Pre-play volume is £2,213 at the median.

Where the morning WAP prices the whole field, it is a real price. It scores 0.4315 against the model's 0.4438 on
the same markets, and the BSP's 0.4248 across all of them. The broken 1.78 in the first run came from normalising it
over part of a field.

The morning rules: back a dog at its morning WAP where the model's edge there exceeds the threshold.

| Morning rule | Bets/day | At the morning WAP (90%) | CLV vs BSP | The same bets at BSP (90%) |
|---|---|---|---|---|
| edge > 0.2, any volume | 17.7 | +5.4% (+2.9 to +7.9) | +2.3% | +6.4% (+1.0 to +11.8) |
| edge > 0.3, any volume | 13.5 | +8.1% (+5.1 to +11.1) | +4.7% | +7.4% (+0.5 to +14.3) |
| edge > 0.2, volume >= £20 | 11.2 | -15.1% | -19.6% | +10.4% (+2.0 to +18.8) |
| edge > 0.2, volume >= £100 | 10.7 | -18.6% | -23.1% | +6.2% (+2.0 to +10.5) |

The traded morning prices are about 20% shorter than the BSP on these dogs: they are dogs that drift, and backing
them in the morning loses. The positive at-BSP returns come with very wide intervals, because the BSP is uncapped and
a few long-priced winners carry them.

By year, the morning rule (edge > 0.2, any volume):

| Year | Bets/day | At the morning WAP (90%) | CLV | At BSP (90%) |
|---|---|---|---|---|
| 2021 | 24.1 | +3.4% (-2.3 to +9.1) | +5.1% | +0.5% (-5.9 to +6.8) |
| 2022 | 24.2 | +12.1% (+7.0 to +17.1) | +9.3% | +1.3% (-3.9 to +6.6) |
| 2023 | 22.4 | +14.5% (+9.1 to +19.8) | +7.3% | +8.6% (+2.7 to +14.5) |
| 2024 | 12.8 | -1.6% (-8.4 to +5.2) | -6.0% | +28.0% (-7.8 to +63.7) |
| 2025 | 11.6 | -8.3% (-15.4 to -1.2) | -5.4% | -5.9% (-13.9 to +2.2) |
| 2026 | 11.2 | -3.8% (-12.4 to +4.8) | -13.5% | +12.3% (+1.2 to +23.4) |

**The morning edge was there in 2021-2023 and has gone since 2024.** CLV turns negative, the bets fall to half as
many, and this is the same period in which the model falls further behind the BSP. In 2026 the first-traded-price
rule on the Betfair bundle still shows +7.9% at that price. It is a different price, though, often the first
matched bet of a thin market, and the price files say that a morning price which traded in volume did not beat the
BSP in 2024-2026.

**What the full history says**

- The model is not a better price than the BSP. Its value, if any, is in the early market: form predicts which
  dogs the market will shorten. In 2026 the first prices on those dogs beat the BSP by 4.5-7.6%, and the at-BSP
  returns are positive with lower bounds near zero.
- None of these thresholds was chosen out of sample. They are all reported, and none has yet been tested on a
  period it was not seen on.
- The at-BSP returns of a market-blind selection (+1.4% to +3% on the bundle) are worth a leak and robustness
  check before anything else. The lag-safety test covers the features, but it does not cover the joins.

## 5. The forward test (from 5 Oct 2026)

The first day with recorded greyhound books is 6 Oct, from about 10:25 UTC. On 5 Oct the trading day ran a version of
`live-trade.yml` that had no greyhound recorder yet, so the tracking run on 6 Oct priced 5 Oct's 136 races and found
no books to set them against.

Paper only (`greyhound/track.py`, `.github/workflows/greyhound-track.yml`, daily at 11:41 UTC once merged to the
default branch). What is fixed in advance:
- **The model:** fitted on every GBGB race before 5 Oct 2026 and frozen in S3 (`sources/greyhound/track/model.txt`)
  with its features and rules (`meta.json`). It is never refitted during the test.
- **The prices:** each day's GB races are priced from the dogs' earlier days only. The model is set against the
  recorded Betfair greyhound books (live-record.yml), at the first book recorded and at 60, 10 and 1 minutes before
  the off.
- **The bets:** a paper back of GBP2 on every dog whose edge at the best back price clears 0.1, 0.2 or 0.3, with no
  bet above 20. A bet counts as filled only if the book offered at least the stake. It is settled at that price and
  at the BSP, with CLV against the BSP.
- **The primary rule**, fixed before any tracked day: the first recorded price, edge > 0.2. The other marks and
  thresholds are reported, not judged.
- **The gate:** after 2,000 primary bets or 30 days, whichever is later, move to small real stakes only if the
  return at the taken price has a 90% lower bound above 0 and the mean CLV is above 0.
- **The ledger:** `sources/greyhound/track/days/<day>.parquet`; the priced runners and their marks,
  `pred/<day>.parquet`; the running summary, `summary.json` and each run's summary.

The limits of the test:
- The books come from the delayed key, so a price may be a few seconds old.
- A race's field is the one that ran, so a late non-runner is not seen as the market saw it.
- The first recorded book is the recorder's first snapshot (from 06:55 or 10:10 UTC), not the market's first trade.

## 6. The parity metrics on the full history (CI run 37458951248; `reports/greyhound_parity_ci_1006.json`)

The base 135 features and base + the parity block (267: the horse model's families on GBGB, `greyhound/parity.py`)
were fitted on the same 2.6m runs and the same folds (fit from 2019, test a year at a time 2021-2026).

| | Base | + parity |
|---|---|---|
| Log-loss against the SP (SP 0.42612) | 0.44210 | **0.43874** |
| By fold 2021 / 22 / 23 / 24 / 25 / 26 | .4355 / .4360 / .4408 / .4457 / .4478 / .4496 | **.4324 / .4324 / .4377 / .4424 / .4443 / .4459** |
| Blend weight beside the SP | 0.181 | 0.249 |
| Blend weight beside the BSP (2026 bundle) | 0.063 | 0.085 |
| 2026 first price, edge > 0.1: return (90%), CLV | +5.6% (+3.7 to +7.4), +4.6% | **+8.7% (+6.8 to +10.6), +7.1%** |
| 2026 first price, edge > 0.2 | +7.5% (+5.3 to +9.7), +6.0% | **+10.1% (+7.9 to +12.3), +9.0%** |
| 2026 first price, edge > 0.3 | +9.7% (+7.1 to +12.2), +7.5% | **+12.1% (+9.5 to +14.7), +11.1%** |
| Morning rule (edge > 0.2), 2022 / 23 / 24 / 25 / 26 | +13.8 / +14.5 / −0.1 / −5.1 / −3.3% | +17.6 / +17.1 / +2.4 / +2.6 / −3.9% |

The parity block is better in every year, by about 0.003 of log-loss, and the model now takes a quarter of the weight
in a blend with the SP. It is still well short of the BSP, and it still falls further behind it each year. The early
price is where it gains most: the first-price CLV rises from +6.0% to +9.0%. The morning price in volume still did not
beat the BSP from 2024. The top features now include the race-strength change (`gp_rs_vs_past`) and the dog's market
history against the field (`gp_mkt_w3`, `gp_mkt_w5`, `gp_mkt_l1`).

The paper forward test still runs on the base model frozen on 5 Oct; it is the pre-registered test and is not changed
mid-way. A second frozen model with the parity block would be a second track, run beside it.

## 7. The owner's normalised finishing position (6 Oct 2026)

The owner's formula, (N + 1 − 2P) / (3·√((N + 1) / (3(N − 1)))·(N − 1)), centres the finishing position on the middle
of the field and scales it so that every field size has the same spread (standard deviation 1/3). Ours runs from 1 for
the winner to 0 for last. Each was windowed as the parity block windows every measure, and fitted on the same features
and folds (local real GBGB, three 2026 folds; `reports/greyhound_nfpz_local_1006.json`):

| Finishing position | Log-loss | Jan / Apr / Jul 2026 | First price, edge > 0.2 | Edge > 0.3 |
|---|---|---|---|---|
| Ours (1 .. 0) | 0.45138 | 0.45402 / 0.44860 / 0.45145 | +5.2% | +7.4% |
| Both | 0.45113 | 0.45331 / 0.44842 / 0.45162 | +5.8% | +7.7% |
| **The owner's, in place of ours** | **0.45104** | 0.45352 / 0.44808 / 0.45145 | **+6.0%** | **+7.8%** |

It is better in two folds and level in the third. The gain is small, and the returns' ranges overlap, but it is the
best of the three on every summary, so the parity block now uses it in place of ours. Ours is still computed
beneath it, as the base of the shape and market-order measures.

## 8. HorseRaceBase's System Builder categories, converted (6 Oct 2026)

The owner's list (HRB's v4 System Builder) was converted to greyhounds where a greyhound version exists and the model
did not already have it: `greyhound/hrb.py`, the `hrb` block, 64 features.
- **Head to head** with today's field.
- **The field's make-up:** course-and-distance and track winners, won or placed last time, ran in the last 30 days.
- **The dog's record** at today's grade, trap, trip, going and with its trainer.
- **Class, trip and wins:** best grade raced and won, longest trip won, days and runs since a win, best of ten.
- **Weight** against its heaviest and lightest.
- **Trainer:** the last 7 and 14 days, at the track, its home-track share.
- **Breeding and owner:** sire by trip, dam, owner.
- **The race:** hour, card number, weekday, month, winner's prize, handicap.
- **Age** against the field, birth month, and days since a bitch's season.

Jockey, headgear, official ratings, fences, surface and the day's odds have no greyhound counterpart, or are left to
the market-blind design.

On real GBGB data, with three 2026 folds and the same features (`reports/greyhound_hrb_local_1006.json`):

| | Log-loss | Jan / Apr / Jul | First price, edge > 0.2 (CLV) |
|---|---|---|---|
| Base + parity | 0.45104 | .45352 / .44808 / .45145 | +6.0% (+5.7%) |
| + the HRB block | **0.44993** | **.45222 / .44781 / .44972** | **+6.8% (+6.2%)** |

Dropping one group at a time, the log-loss change (positive: the group helps):

| Group | Change | Verdict |
|---|---|---|
| Trainer | +0.00019 | helps |
| Head to head | +0.00015 | helps |
| Weight | +0.00013 | helps |
| Field | +0.00010 | helps |
| Record by condition | +0.00009 | helps |
| Age and season | +0.00008 | helps |
| Race | −0.00003 | neutral |
| Class, trip and wins | −0.00010 | slightly hurts |
| Breeding and owner | −0.00010 | slightly hurts |

The block now serves all but the last two groups. Those are still computed but are not features (`hrb.LEFT_OUT`).
`greyhound-model.yml --compare` scores base, base + parity and base + parity + HRB on the full history.

### 8.1 On the full history (CI run 37476323556; `reports/greyhound_hrb_ci_1006.json`)

GBGB 2018-2026, fitted from 2019, tested a year at a time 2021-2026, 1.64m runners. "All" is base + parity + HRB
(316 features).

| Log-loss | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | All years |
|---|---|---|---|---|---|---|---|
| Base | .43551 | .43596 | .44076 | .44572 | .44783 | .44955 | 0.44210 |
| Base + parity | .43240 | .43235 | .43775 | .44256 | .44430 | .44581 | 0.43876 |
| All | **.43163** | **.43155** | **.43664** | **.44153** | **.44311** | **.44429** | **0.43772** |
| SP | .42247 | .42258 | .42617 | .42831 | .42889 | .42957 | 0.42612 |

The HRB block is better in every year, by about a third as much as the parity block was. The model still falls behind
the market from 2023.

| | Base | Base + parity | All |
|---|---|---|---|
| Blend weight on the model (with SP) | 0.18 | 0.25 | **0.26** |
| Blend weight on the model (with BSP, 2026 Betfair bundle) | 0.06 | 0.09 | **0.12** |
| 2026 bundle, first traded price, edge > 0.2: ROI (CLV vs BSP) | +7.5% (+6.0%) | +10.2% (+9.0%) | **+13.2% (+10.0%)** |
| 2026 bundle, T-1 minute, edge > 0.2: ROI (CLV) | +1.2% (−1.3%) | +1.9% (−0.8%) | **+3.4% (−0.6%)** |
| 2026 bundle, the same bets at BSP | +2.3% | +2.2% | **+4.7%** (90%: +2.3 to +7.0) |
| Price files, morning price, edge > 0.2, all years: ROI (CLV) | +6.3% (+2.4%) | +10.8% (+7.3%) | **+13.0% (+8.4%)** |

Morning price, edge > 0.2, by year (all features): 2021 +8.9%, 2022 +20.7%, 2023 +23.2%, 2024 +2.0%, 2025 +3.4%,
2026 +1.1% (CLV −9.0%). The morning books with volume (≥ GBP20 matched) lose 11-16% at the morning price, as in §6.

**Verdict:** the HRB block (less class/trip/wins and breeding/owner) belongs in the live model (the card check, §8.4). Before it goes in,
its two weight features (`hb_weight_vs_max`, `hb_weight_vs_min`) must join `live.CARD_UNSAFE`: they read the day's
weigh-in, which the morning card does not have. Then the live training's engine takes `blocks=("parity", "hrb")`.

### 8.2 The model overrates the dogs it picks

On the first live paper day (§9), the edge > 0.2 bets at the first traded price had 3 winners where the prices
expected 6.9 and the model 10.5. The full history says the second half of that is not bad luck. On every test year,
for the dogs the model backs at the SP with edge > 0.2 (price up to 20, all features):

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | All |
|---|---|---|---|---|---|---|---|
| Bets | 29,209 | 27,160 | 30,315 | 31,589 | 31,104 | 23,800 | 173,177 |
| Winners | 3,079 | 2,865 | 3,130 | 3,063 | 2,928 | 2,321 | 17,386 |
| Model's expected | 5,470 | 5,137 | 5,805 | 5,926 | 5,916 | 4,522 | 32,775 |
| SP's expected (overround removed) | 2,975 | 2,813 | 3,164 | 3,204 | 3,169 | 2,380 | 17,705 |
| Winners / model | 0.56 | 0.56 | 0.54 | 0.52 | 0.50 | 0.51 | **0.53** |
| Winners / SP | 1.04 | 1.02 | 0.99 | 0.96 | 0.92 | 0.98 | **0.98** |

The dogs it picks win about half as often as it says, and about as often as the SP says. Some of that is built into
picking on the largest edges. But the model's probabilities, used raw, overstate every edge they select on.

The blend with the market (0.26 on the model) is calibrated on the same bets: 0.98 of its expected winners. Selecting
on the blended edge instead leaves few bets at the SP (481 over six years at edge > 0.02), but they made +4.8% at the
SP.

So the edge a live rule acts on should be the blended probability against the price, the blend fitted on Betfair
prices rather than the SP. The live trader's rule (raw model, edge > 0.2) is unchanged until that is tested on the
recorded books.

### 8.3 The edge on the blended chance, out of sample (CI run 37516339956; `reports/greyhound_blend_ci_1006.json`)

These use the 2026 Betfair bundle. The blend (both log-odds, normalised in the race) is fitted on 1 Jan to 16 May and
every rule is scored on 17 May to 29 Sep only. The model is the full-history "all" model, with weigh-in features.

| | First traded price | T-1 minute |
|---|---|---|
| Blend weights (price / model) | 0.66 / 0.55 | 0.82 / 0.26 |
| Test log-loss: price / model / blend | 0.4427 / 0.4453 / **0.4381** | 0.4315 / 0.4464 / 0.4316 |

The first traded price is a weak price, and the model adds a lot to it. A minute before the off, the price has taken
in almost everything the model knows.

| Rule (test half) | Bets | ROI at the price (90%) | CLV | At BSP | Winners: actual / price's / model's |
|---|---|---|---|---|---|
| First price, raw edge > 0.2 | 23,192 | +14.6% (+11.4, +17.8) | +11.6% | +4.2% | 3,611 / 3,043 / 4,784 |
| First price, blend edge > 0.05 | 23,980 | +16.0% (+13.2, +18.8) | +15.3% | +1.5% | 5,109 / 4,480 / 5,914 |
| First price, blend edge > 0.10 | 17,380 | +19.9% (+16.5, +23.3) | +19.7% | +0.9% | 3,628 / 3,133 / 4,378 |
| T-1, raw edge > 0.2 | 25,212 | **+4.6%** (+1.4, +7.7) | +0.3% | +4.6% | 3,272 / 3,059 / 4,793 |
| T-1, raw edge > 0.3 | 19,616 | +5.9% (+2.2, +9.6) | +0.5% | +6.0% | 2,384 / 2,198 / 3,696 |
| T-1, blend edge > 0.05 | 15,836 | +3.5% (−0.2, +7.1) | +0.9% | +2.8% | 2,493 / 2,397 / 3,686 |

Three readings:

- **Against Betfair's prices, the model's picks beat the price.** At T-1 they win 1.07 times the winners the price
  expects, and at the first traded price 1.19 times. The model still expects 1.5 times what they win. So the edge is
  real but about a third of the size the model says. Against the SP (§8.2) the picks only matched the price, because
  the SP is a bookmaker's price.
- **The blend does not beat the raw rule a minute before the off.** At the first traded price it buys more return at
  that price but less at BSP. It is finding the first price's mistakes (the price moves its way) more than the dog's.
  That is only worth having where the first traded price can really be taken.
- **The live rule is unchanged:** raw model, edge > 0.2. The blend is not wired into the trader. Today's recorded books
  (§9) showed the first-traded bets beating the last book by only 1-2%, against the bundle's 11.6%. Until the
  recorded books show the first traded price as takeable as the bundle says, the raw T-1 result (+4.6%, the same at
  BSP) is the one to trust.

### 8.4 The morning card against the results (6 Oct 2026; `greyhound.live --check-card`)

The live model prices the morning's card: Betfair's catalogue, each dog matched to its GBGB history by name. The
check prices a past day twice, once from its card and once from GBGB's results, and compares every feature for every
dog with a GBGB history. 6 Oct, 544 dogs:

| | Features agreeing (≥ 99% of dogs) | Field size agrees |
|---|---|---|
| First check | 236 of 316 | 87% |
| Removed runners left off the card | 255 | 91% |
| Betfair's HC read as GBGB's HP; every runner priced | **300** | **100%** |

Of the 16 that still differ:
- **Nine cannot be known in the morning** and are left out of the live model (`live.CARD_UNSAFE`):
  - the four weigh-in features;
  - the three going features;
  - the prize and the handicap mark.
- **Seven are race-relative and differ only where a dog in the race has no GBGB history in the morning:**
  - the trainer's z, gap and rank (89-96% agree);
  - age against the youngest (96%);
  - three of the lead features (99%).

  On 6 Oct that dog was a GBGB debutant or a dog its first run named differently, and the results know it while the
  card does not. That gap is the card's, not a bug.

The removed-runner and grade fixes help the current live model as much as the HorseRaceBase one. Their features were
the ones off. The HorseRaceBase live model is ready to fit (`greyhound-live.yml` task `train`) once these fixes reach
the default branch, where the morning prices run.

## 9. Through the day

`greyhound-track.yml` runs every hour from 11:11 to 21:11 UTC and again at 22:41 (`greyhound/track.py --intraday`).
Each run sets the races GBGB has already resulted against the greyhound books recorded so far. It reports:
- the paper bets of every rule, settled at the price taken on GBGB's result;
- the price taken against the last book before the off (the BSP arrives only the next morning);
- the primary rule's profit hour by hour, cumulative through the day.

The output is the run's summary and `sources/greyhound/track/intraday/<day>.json`. The next morning's run settles the
day properly, at BSP.

## 10. Next

0. **The first traded price, recorded against the bundle's** (§8.3): over the coming days, compare what the recorded books
   offered at the first match with the bundle's first traded price. The first-price rule and the blend only matter if
   the two agree.
1. **Why the model falls behind the BSP from 2023.** Check whether GBGB's data changed (the coverage of sectionals and
   calculated times, comments, grading, the meetings held). Refit on a rolling recent window rather than everything
   since 2019. Check the drift of the features that matter most.
2. **The first traded price, with its depth.** The recorded GB greyhound books (from 6 Oct) show what was on offer
   when a bet would have gone in. Only that can say whether the bundle's first-price returns could have been taken.
3. **The at-BSP returns:** cap the BSP, then check by price band and track before reading anything into them.
4. Only after all three, a paper forward test with thresholds fixed in advance.

## 11. The feature library and the race's own loss (CI run 37665090403; `reports/greyhound_lib_ci_1007.json`)

Three models were fitted on the same GBGB rows and folds (fit from 2019, tested a year at a time 2021-2026, 1.64m
runners), all with the weigh-in features, so none of them is the card-safe live model:
- **all:** base, parity and HRB, 316 features, fitted runner by runner (binary).
- **all+lib:** the same plus the `lib` block (Elo, Kalman rating, form lines, first-bend crossings, time since a
  break, the class-adjusted speed figure), 342 features.
- **all+lib:softmax:** the same features, fitted on the race's conditional logit (each race's runners in a softmax).

A run with five variants (the two above plus all:softmax and all+lib:pl2) reached the job's 340-minute limit on its
fourth and was re-run with these three.

**Log-loss (lower is better; SP 0.42613)**

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | All years |
|---|---|---|---|---|---|---|---|
| all | .43167 | .43162 | .43672 | .44141 | .44299 | .44435 | 0.43772 |
| all+lib | .43059 | .43087 | .43511 | .43948 | .44145 | .44262 | 0.43630 |
| all+lib:softmax | **.42992** | **.42960** | **.43398** | **.43848** | **.43986** | **.44121** | **0.43514** |
| SP | .42247 | .42258 | .42617 | .42831 | .42889 | .42964 | 0.42613 |

Both changes help in every year. The library is worth about 0.0014 and the race's loss another 0.0012, together
closing about a quarter of the gap to the SP. The model is still well behind the market and still falls further
behind it each year.

**On the 2026 Betfair bundle**

| | all | all+lib | all+lib:softmax |
|---|---|---|---|
| Log-loss (BSP 0.42752) | 0.44466 | 0.44292 | **0.44150** |
| Blend weight on the model, with the BSP | 0.119 | 0.123 | **0.130** |
| T-1, edge > 0.2: ROI at the price (90%) | +3.4% (+1.2, +5.5) | +4.1% (+1.9, +6.3) | **+4.6% (+2.4, +6.8)** |
| T-1, edge > 0.2: the same bets at BSP | +4.5% | +5.2% | **+5.3%** |
| T-1, edge > 0.3: ROI at the price (90%) | +3.7% (+1.2, +6.3) | +4.4% (+1.8, +7.0) | **+6.4% (+3.7, +9.1)** |
| T-1, edge > 0.2: CLV vs BSP | −0.6% | −0.5% | 0.0% |
| Test half only (17 May-29 Sep), T-1 raw edge > 0.2 | +3.6% (+0.4, +6.7) | +3.2% (+0.1, +6.4) | **+4.1% (+0.9, +7.3)** |
| Test half, T-1 blend edge > 0.02 | +2.5% (−0.3, +5.3) | +1.8% (−1.0, +4.5) | **+3.9% (+1.2, +6.6)** |
| Test half, T-1 raw edge > 0.2: winners / model's / price's | 3,214 / 4,776 / 3,044 | 3,147 / 4,615 / 2,986 | 3,273 / 4,681 / 3,071 |

- **The race's loss is the better model on every measure a minute before the off.** Its picks still win 1.07 times what
  the price expects and 0.70 of what the model expects: the softmax is better calibrated (the binary models' 0.67) but
  still overconfident.
- **The first traded price shows the largest numbers again** (+17% at that price for the softmax), but the live day
  of 7 Oct is why those are not to be trusted: early books are thin, and what fills there is not what the bundle
  records.
- **The poverty blend adds nothing.** The model's fitted weight runs from 0.23 for a debutant to 0.27 at 30 runs, and
  its test log-loss is the plain blend's.
- **The library's strongest features:** the class-adjusted speed figure's recency-weighted z in the race
  (`lb_cv_gsr_ewm_z`, now the model's first feature), the Kalman rating's z and gap in the race (`lb_kr_z`, `lb_kr_gap`).
  Elo, the form lines, the first-bend crossings and time since a break do not reach the top 30.

**Verdict.** all+lib:softmax is the research model from here. None of this goes live: every number above is the
model with the weigh-in, which the morning card does not have. The decisive check is still to come: the card-safe
model (no `CARD_UNSAFE` features) with the library and the race's loss, scored on the same Betfair test at T-1. Then
the library's card check (`greyhound.live --check-card`), and only then a paper test of the near-the-off rule with its
thresholds fixed in advance. Greyhound trading has been paper-only since 14:53 UTC on 7 Oct (the owner).

## 12. The forward test of 5 Oct retired; the trade-out (the owner, 2 Nov 2026)

**Why the 5 Oct test cannot pass.** Its primary rule (the first recorded price, edge > 0.2) placed no bet in 27 days
(6 Oct to 1 Nov; track run 41439030252). The first recorded book is an empty placeholder book: on 1 Nov it stood a
median 504.9 minutes before the off with a best back of 1.10 and the lay a median 533 times the back, no runner tight
(track run 41358499330). At 1.10 no dog clears 0.2, so the gate (2,000 primary bets) is never reached. The rules that
did fire chose by the chance to win and lost at the price taken: entry 1 minute before the off, edge > 0.1, 6,066 bets,
-4.86% (90% -10.87 to +1.16), the price taken 6.85% under the SP on average; first traded price, edge > 0.1, 4,255 bets,
-10.56% (-17.49 to -3.64), 12.21% under the SP. The model's log loss on 18,942 runners is 0.4513 against 0.4264 for the
BSP and 0.4307 for the book a minute out (lower is better). The paper trader (`greyhound.live`, a separate rule):
27 days, 5,091 bets, GBP24,740.31 staked, -GBP751.11 (-3.04%, 90% -10.05 to +3.98), CLV -1.15% (settle run
41440971389). The 5 Oct test keeps running (its priced runners feed the new test) but is no longer judged.

**The trade-out** (`greyhound/tradeout.py`). Take a price before the off and close it at the SP, as the horses' live
rule does: a back at the best back is worth `back / BSP - 1` a unit closed out, a lay at the best lay `1 - lay / BSP`,
whatever wins. The forecast of the SP is the horses' closing model (`model/race_book.py` ClosingModel, unchanged): a
conditional logit on the SP book from the market's price now, our price and the money matched. This is Benter's (1994)
second stage with the SP book, not the result, as the target (`reports/greyhound_literature.md` 3.3).

**The new forward test, fixed before its first day** (`greyhound/tradeout.py` RULES; `greyhound-track.yml`, the
daily run after the 5 Oct test's): frozen once on the recorded days from 6 Oct to the day before the freeze; first test
day the later of 4 Nov 2026 and the day after the freeze (amended the same day, section 13: the trader's live books,
frozen after 10 days of them); primary rule: entry at the book 1 minute before the off,
the horses' closing model, back where the expected CLV clears 0.03, a price up to 20 with the stake offered, GBP2 paper,
closed at the SP, 2% commission on each market's net. Reported, not judged: the first traded book and 3 and 5 minutes
out, the lay side, bars 0 and 0.05, the microstructure closing model, and the old edge-to-win selection closed at the
SP. Gate: after 30 test days and 1,000 primary trades, a pass only if the return per GBP staked has a 90% lower bound
above 0 (bootstrap by day); a pass goes to the owner. The win model is the 5 Oct one, never refitted, so every price
the closing model is fitted on is out of sample.

**The study** (`research/greyhound/tradeout_study.py`, `greyhound-research.yml`, read-only): the same panel, every
SP forecast walk-forward by day, the trade scored at every bar, the last 7 days a holdout read once, the learning
curve, a leak test (SPs shuffled within the race), the data audit. Results: section 13, from its CI run.

**The data.** The greyhound trader reads the books every 5 seconds in a race's last 3 minutes, where the money is
(T-3 GBP380, T-1 GBP1,993 matched a market at the median; reports/open_close/data.md 4.2), but kept none of them; the
recorder keeps a book a minute in the last hour (delayed key). From this change the trader's books are kept with
BETFAIR_RECORD=1 (`books_greyhound_trader.csv` beside the recorder's), for order-flow features the 60-second books
cannot give (literature tests 10 and 11).

## 13. The trade-out study: the first reading (greyhound-research.yml run 41447610128, 2 Nov 2026)

Panel: 70,014 runner-marks, 3,212 GB races, 26 days with priced runners and books (6 Oct to 1 Nov). Walk-forward by
day from the 8th day; development 14-25 Oct (12 days), holdout 26 Oct-1 Nov (7 days), read once. GBP2 a position,
2% commission on each market's net. Figures from the run's report (its artifact greyhound-research-1).

**1. The recorder's books are about a minute and a half old.** In a race's last 3 minutes the poll's time less the
market's last match is 77-92 seconds at the median and 162-215 seconds at the 90th percentile, on every one of the 27
days. Money matches every few seconds there (T-3 GBP380, T-1 GBP1,993 a market at the median; open_close data.md 4.2),
so this is the delayed key's delay, not a quiet market: the book stamped "1 minute before the off" shows the market
of about 2.5 minutes before it. The recorder polls a market every 60 seconds (5 polls in the last 5 minutes). The
earlier reading that a price "may be a few seconds old" (section 5) understated it. Every paper result read off these
books (the 5 Oct test's and this study's) prices a fill at a book that was already gone. No trader books exist yet
(the 5-second, live-key books are kept from this PR on). The runners' matched money appears to be empty in these books
(its features carried zero weight in every fit), so the horses' closing model runs here without its volume terms.

**2. How far each price is from the SP** (median absolute % error, all panel days): 1 minute out, best back 11.59%,
last traded 10.63%; 3 minutes out, best back 21.47%, last traded 14.16%; 5 minutes out, best back 41.43% (the book is
still hollow: the SP sits a mean 0.69 in log terms above the best back).

**3. Forecasting the SP.** Cross-entropy gain over the market's price, a race, holdout (Benter's measure, the SP book
as the target): 1 minute out, market alone 0.00073, the horses' closing model 0.00101, the market's microstructure
0.00433, with our price 0.00435, LightGBM 0.00544; 3 minutes out, LightGBM 0.02303; first traded, LightGBM 0.04116.
The leak test (SPs shuffled within the race) loses everywhere (-0.08 to -0.18). Our form model adds almost nothing
once the book is in: 1 minute out 0.00435 with it against 0.00433 without. The forecast's gain is in the spread and
the last traded price against a stale, wide book, which is not a price anyone can take.

**4. The trade closed at the SP fails.** Holdout, each rule at the bar its development days chose: all 52 rules
negative. The nearest to level: 3 minutes out, market, back, -0.19% (90% -1.01 to +0.90, 24.6 a day); 1 minute out,
market, back, -0.56% (-1.58 to +0.38, 40.6 a day). The three development rules whose interval cleared zero were
lays 1 minute out on 15-16 trades (about 2 a day); in the holdout the best of them made -2.13% (-4.82 to +0.61). The
old selection (edge to win over 0.2) closed at the SP: 1 minute out -10.17% (-11.63 to -8.75, 1,188 trades), first
traded -14.10%. The pre-registered primary rule (1 minute out, the horses' closing model, back, 0.03) in development:
34 trades, -0.70% (-5.55 to +3.62).

**5. More of the same data will not help** (the learning curve): fitted on the last 3, 7, 14 days or all of them,
the 1-minute microstructure model's gain is 0.00462, 0.00468, 0.00459, 0.00457 a race on the same scored days. The
limit is the books' age and cadence, not their number.

**The owner's decisions (2 Nov 2026).** Gather the live books first; the paper trader keeps the live key. So the
forward test of section 12 reads the trader's own books (live key, 5 seconds in the last 3 minutes, kept from this
change) at its entry marks, with the SP from the recorder's settled books, and freezes only once 10 days of them are
held (``MIN_FREEZE_DAYS``); until then the daily run reports how many days it has and writes nothing. Each test day
reports its books' feed lag, so a stale day shows. Its first test day is the later of 4 Nov and the day after that
freeze (mid-November at the earliest, if the trader runs every day).

**Next.** Once the trader's books exist, the study again on them (`greyhound-research.yml`, source `trader`): the
same tables on books that are current, then the literature's order-flow tests (reports/greyhound_literature.md
tests 10, 11, 14, 17), which only 5-second books can carry.

## 14. The card-safe full model and the log-BSP model in the trade-out study (greyhound-full-score.yml run 41450988359)

The owner (2 Nov 2026): score the card-safe full model, rerun the study, and add the horse model's log-BSP target.
`research/greyhound/score_full.py`: every GBGB run to 1 Nov (2,624,775 runs), base, parity, HRB and library blocks
(342 features built, 333 card-safe: the weigh-in features left out). One fit on every modelling race from 2019 to
5 Oct (2,018,463 + 224,278 early-stopping rows): the win model on the race's softmax (1,859 rounds), and beside it the
horse model's target, LightGBM L2 on log BSP (1,282,488 + 142,505 priced rows; it ran the full 3,000 rounds without
stopping, so it is not yet converged). Every race from 6 Oct to 1 Nov predicted: 19,038 runners, 3,440 races, all
out of sample. Then the trade-out study three times on the same days and books (the recorder's), our price from each.

**1. Against the result** (log-loss, the same 18,240 runners in 3,295 races, 26 days; lower is better):

| 5 Oct base model | Full win model | Log-BSP model | Betfair SP |
|---|---|---|---|
| 0.45140 | 0.44498 | 0.44458 | 0.42612 |

Both new models beat the base by about 0.0065, a quarter of its gap to the SP; both are still 0.018-0.019 behind it. On
the run's own SP comparison (GBGB's SP, 19,038 runners) the full win model's blend weight beside the SP is -0.172:
on these four weeks it adds nothing to the SP. The log-BSP model's predicted SP misses the BSP by 0.456 in log terms
(RMSE; 0.754 knowing only each race's average), a median 27.0%; the best back 1 minute out misses it by 11.6%
(section 13). Top features of both: the Kalman rating's z-score in the race (`lb_cv_gsr_ewm_z`), the race-strength
change, the dog's market history (`gp_mkt_w3`, and for the log-BSP model its BSP history `gp_bsp_mkt_w3`).

**2. Forecasting the SP from the book** (holdout, cross-entropy gain over the market a race; our price from each model):

| Mark | Model | Base | Full win | Log-BSP |
|---|---|---|---|---|
| 1 minute out | the horses' closing model | 0.00101 | 0.00147 | 0.00142 |
| 1 minute out | microstructure + our price | 0.00435 | 0.00451 | 0.00446 |
| 1 minute out | (microstructure alone: 0.00433) | | | |
| 3 minutes out | microstructure + our price | 0.01698 | 0.02040 | 0.02080 |
| 5 minutes out | microstructure + our price | 0.04191 | 0.05529 | 0.05645 |
| first traded | LightGBM | 0.04116 | 0.04428 | 0.04442 |

The full models forecast the SP better at every mark, most where the book is thinnest (5 minutes out, +32%). A minute
out, where the money is, our price still adds almost nothing to the book: 0.00451 with the full model against 0.00433
from the microstructure alone.

**3. The trade still fails.** Holdout (26 Oct-1 Nov), each rule at its development bar: with the full win model, one
rule of 44 has a positive point estimate, the first traded book, LightGBM, lay, bar 0.05: +2.06% (90% -1.77 to +5.45,
79 trades, 11.3 a day), its interval across zero and one of 44 tried; with the log-BSP model none of 43. The
pre-registered primary rule (1 minute out, the horses' closing model, back, 0.03) in development: base -0.70%
(34 trades), full -3.38% (90% -5.55 to -1.55, 164 trades), log-BSP -3.05% (-5.46 to -0.94, 131 trades). A better
price trades more often and loses more: its extra selections are dogs the market then lengthens.

**Reading.** The full feature set and the log-BSP target are real improvements to the model and to the SP forecast,
and they are what any greyhound trade should use from here. They do not make the trade-out pay on these books. The
limit remains the books themselves (about 90 seconds stale, a minute apart, section 13); the next test is the same
three models on the trader's live 5-second books once 10 days of them are held. The log-BSP model should be refitted
with more rounds (or a higher learning rate) before it is frozen, since it stopped at the 3,000-round cap.

## 15. The log-BSP model refitted with more rounds (greyhound-full-score.yml run 41460911545)

The owner (2 Nov 2026): refit the log-BSP model with more rounds. Same features (333 card-safe), rows (1,282,488 +
142,505 priced) and cutoff (5 Oct) as section 14; learning rate 0.03 unchanged; the cap raised from 3,000 to 20,000,
early stopping after 200 rounds without gain. The fit took about two hours on GitHub's runner.

**It ran to the cap again.** Best round 19,966 of 20,000; early stopping never fired. The early-stopping slice's RMSE of
log BSP by round: 1,000 0.4759; 3,000 0.4574; 5,000 0.4532; 10,000 0.4492; 15,000 0.4476; 20,000 0.4469. The last
5,000 rounds gained 0.0007, so the fit is close to flat; more rounds at this rate would add little, a higher learning
rate would get there faster.

**Against the result** (the same 18,240 runners, 3,295 races, 26 days; lower is better): the log-BSP model 0.44368
(0.44458 at 3,000 rounds); the full win model 0.44498, the 5 Oct base 0.45140, the Betfair SP 0.42612 (unchanged: the
same fits). The refit is now the best of the three, 0.0013 ahead of the win model and 0.0176 behind the SP. Its
predicted SP misses the BSP by 0.4451 in log terms (RMSE; 0.4560 before), a median 26.6% (27.0% before).

**Forecasting the SP from the book** (holdout, cross-entropy gain over the market a race, our price from the log-BSP
model, 3,000 then 20,000 rounds): 1 minute out, the horses' closing model 0.00142 then 0.00158, microstructure + our
price 0.00446 then 0.00450; 3 minutes out 0.02080 then 0.02164; 5 minutes out 0.05645 then 0.05874; first traded,
LightGBM 0.04442 then 0.04487. Better at every mark, a little.

**The trade still fails.** Holdout, each rule at its development bar: one rule of 43 positive, 1 minute out,
microstructure, lay, bar 0.05: +2.46% (90% -3.41 to +6.49) on 15 trades, its interval across zero; none with a lower
bound above zero. The primary rule in development: -3.11% (90% -5.85 to -0.53, 169 trades; -3.05% at 3,000 rounds).
The market-only models, which do not read our price, also moved a little between the two runs, so the recorder's day
files changed in between (the latest day's settled books); not every small difference here is the refit's.

**Reading.** The refit is the better log-BSP model and the one to freeze when the live books allow (section 13). It
does not change the trade-out's verdict on the recorder's books.

## 16. QA of sections 12-15 and the roadmap (2 Nov 2026)

A full QA and review (an independent read of the code, `reports/greyhound_roadmap.md` section 2) found no look-ahead
in the models, and these that bear on the sections above:
- **The forward test of section 12 cannot start as built**: since 2 Nov the greyhound trader runs in
  `paper-models.yml` on the delayed key without `BETFAIR_RECORD`, so the trader books it waits for are never written
  (and would be stale). The roadmap's Phase 0 replaces them.
- **The holdout of sections 13-15 was not read once**: it was recomputed on every run, three price models each. The
  verdicts stand, because every rule failed and selection on the holdout can only flatter.
- **"Closed at the SP" assumed a perfect green-up**; a BSP lay is sized by liability, so the realisable return has the
  same expectation only if the BSP is calibrated, and wider intervals than reported.
- **Trades a day counted active days only**, so the bar filter "at least once a day" did nothing.
The roadmap (`reports/greyhound_roadmap.md`) sets out the fixes, the feature and model work, and the gated path from
here.

## 17. Re-timed books and the horse model's settlement (greyhound-research.yml run 41508653282)

The study on the recorder's books placed at each snapshot's last match (`source="retimed"`, roadmap 0.1) with
positions taken and settled as the horse trader's (to win GBP100 down the three best prices, each back's winnings laid
at the SP, settled by the result; roadmap section 9). Panel: 53,460 runner-marks, 3,205 races, 26 days (fewer marks
than section 13's 70,014: a 60-second poll does not fall in every true one-minute window). Development 14-25 Oct,
holdout 26 Oct-1 Nov.

**At the true last minute the book is the SP.** One minute before the off the geometric mid of the best back and lay
sits a mean 0.14% from the BSP in log terms (-0.0014; section 13's stale stamps: -0.104), the best back a median 8.58%
from it (11.59% before). The forecast of the move to the SP gains nothing there: 0.0001 a race over the market for the
microstructure models, -0.00001 for the horses' closing model. Three and five minutes out a move remains (gain 0.0078
and 0.0308, LightGBM, holdout).

**The trade, holdout, each rule at its development bar** (trades a day and the bootstrap over every scored day):
3 of 44 rules positive, none with a 90% lower bound above zero. The nearest to level: the first traded book,
LightGBM, lay, +0.67% (90% -1.02 to +2.03, 40.6 a day); 1 minute out, microstructure, back, +0.03% (-1.17 to +1.31,
14.6 a day). The old selection (edge to win over 0.2) closed at the SP: 1 minute out -3.60% (-4.30 to -2.82),
first traded -15.40%. The pre-registered primary rule took 4 positions in 12 development days: at the true last
minute almost no dog's price clears 3% over the forecast SP.

**Reading.** Read on books that are current, the market a minute before the off has already found the SP, and
earlier, where a move is left to forecast, it does not pay after the spread and commission on these models. The
live-key books (roadmap 0.2) will say the same or not with 5-second books and volume; the levers left are the late
information (the weigh-in, roadmap L1) and the cross-market signals (M5).

## 18. The fast loop's first batch (greyhound-fastloop.yml run 41595386223, 3 Nov 2026)

**The loop's timings** (measured on the run): the feature cache built once in 20 minutes 24 seconds (every GBGB run to
2 Nov, every block, the weigh-in features and the BSP, from June 2020); then ten experiments side by side, each fitted
and scored in 46 to 167 seconds (the job, with the cache's download, 1 to 6 minutes); the whole batch from the cache to
the table in about 7 minutes. A batch on a cache already built: about 7 minutes, against two to three hours before.

**The batch** (quick recipe: fit January 2024 to May 2026 at a learning rate of 0.15; test every race from 1 June to
2 November 2026, out of sample; log-loss against the result, lower is better):

| Experiment | Features | Objective | Log-loss | vs baseline | On BSP races: model / BSP | Model's weight beside the BSP |
|---|---|---|---|---|---|---|
| base_card_safe (baseline) | 333 | softmax | 0.44687 | | 0.44749 / 0.42838 | -0.009 |
| with_weighin | 342 | softmax | 0.44581 | -0.00106 | 0.44640 / 0.42838 | 0.062 |
| plus_race_rel2 | 423 | softmax | 0.44736 | +0.00049 | 0.44803 / 0.42838 | -0.002 |
| plus_first_bend | 339 | softmax | 0.44685 | -0.00002 | 0.44745 / 0.42838 | 0.010 |
| plus_style_draw | 337 | softmax | 0.44692 | +0.00005 | 0.44752 / 0.42838 | 0.013 |
| plus_all_blocks | 433 | softmax | 0.44650 | -0.00037 | 0.44709 / 0.42838 | -0.005 |
| weighin_all_blocks | 442 | softmax | 0.44651 | -0.00036 | 0.44716 / 0.42838 | 0.024 |
| objective_pl2 | 333 | Plackett-Luce | 0.44647 | -0.00040 | 0.44712 / 0.42838 | -0.006 |
| objective_binary | 333 | binary | 0.44740 | +0.00053 | 0.44803 / 0.42838 | -0.008 |
| **objective_logbsp** | 333 | log BSP | **0.44343** | **-0.00344** | 0.44400 / 0.42838 | -0.018 |

**Reading.** The horse model's target, log BSP, is the best by a distance (0.0034, ten times the next). The weigh-in
helps (0.0011). The three new blocks add little on their own; together 0.0004; race_rel2 alone is worse. The
Plackett-Luce objective helps a little, the binary one hurts. No experiment adds to the BSP: every model's weight in a
blend with it is about zero, and the blend's log-loss on the second half of the test is the BSP's within 0.0001. These
differences were not yet given intervals; from the next batch the table carries a paired 90% interval against the
baseline by day.

**The trade-out study on three of them** (re-timed books, the horse model's settlement): on the log-BSP model's prices
one rule of 44 in the holdout has a 90% lower bound above zero, a lay at the first traded book at bar 0.08, +9.78%
(0.03 to 18.56) on 44 trades; one in 44 is about what chance gives at that level, so it is a lead to test on new days,
not a finding.

## 19. The fast loop's second batch (greyhound-fastloop.yml run 41598761809, 3 Nov 2026)

**The batch** (the cache of section 18, reused in 2 seconds; quick recipe unless marked; every race 1 June to
2 November 2026, out of sample; log-loss against the result, lower is better; the interval is the paired difference
from the baseline on the same runners, 90%, a bootstrap over days):

| Experiment | Features | Objective | Rounds | Log-loss | vs logbsp (90%) | On BSP races: model / BSP | Model's weight beside the BSP | Seconds |
|---|---|---|---|---|---|---|---|---|
| logbsp (baseline) | 333 | log BSP | 1,262 | 0.44343 | | 0.44400 / 0.42838 | -0.018 | 269 |
| logbsp_weighin | 342 | log BSP | 897 | 0.44310 | -0.00033 (-0.00071 to +0.00005) | 0.44364 / 0.42838 | -0.010 | 207 |
| logbsp_blocks (race_rel2, first_bend, style_draw) | 433 | log BSP | 1,336 | 0.44296 | -0.00047 (-0.00088 to -0.00007) | 0.44351 / 0.42838 | -0.000 | 431 |
| logbsp_fb_sd (first_bend, style_draw) | 343 | log BSP | 945 | 0.44301 | -0.00042 (-0.00081 to -0.00007) | 0.44362 / 0.42838 | 0.009 | 161 |
| **logbsp_weighin_fb_sd** | 352 | log BSP | 954 | **0.44286** | **-0.00057 (-0.00098 to -0.00020)** | 0.44341 / 0.42838 | 0.006 | 298 |
| softmax_ref | 333 | softmax | 101 | 0.44687 | +0.00343 (+0.00289 to +0.00401) | 0.44749 / 0.42838 | -0.009 | 47 |
| pl2_weighin | 342 | Plackett-Luce | 140 | 0.44553 | +0.00210 (+0.00150 to +0.00268) | 0.44610 / 0.42838 | 0.072 | 54 |
| logbsp_confirm (2021 on, 0.05) | 333 | log BSP | 8,000 (the cap) | **0.44247** | **-0.00096 (-0.00127 to -0.00066)** | 0.44306 / 0.42838 | -0.005 | 3,064 |

**Reading.**
- The log-BSP target's lead over softmax holds with an interval: 0.0034 (0.0029 to 0.0040).
- The first-bend and style-draw blocks help it (0.0004, the interval clear of zero). The weigh-in on its own is not
  clear of zero (-0.0003). Together they give 0.0006 (0.0002 to 0.0010). The weigh-in is published live at only 12
  tracks (greyhounds.today), so an experiment with it overstates what a live model would have elsewhere.
- The confirm recipe beats the quick one by 0.0010 (0.0007 to 0.0013). It ran into its 8,000-round cap, so a longer
  fit might gain more. It took 51 minutes and held the table back that long, which is fixed below.
- No experiment adds to the BSP. The Benter gain is between 0 and +0.00009 in every row, and the model's weight beside
  the BSP is between -0.018 and +0.072. The best model's log-loss on BSP races (0.44306) is 0.0147 behind the BSP's
  (0.42838).

**The trade-out study on the confirm model's prices** (re-timed books, the horse model's settlement; 27 panel days from
6 October to 2 November 2026, 20 scored: 13 development, 7 holdout):
- One minute before the off the book is the SP. Every closing model's cross-entropy gain over the market at off_1 is
  0.00013 a race or less, on development and holdout days alike.
- At the first traded book the forecast is strong: the GBM's gain is 0.044 a race on development and holdout days
  alike (R² against no change 0.77 and 0.79). The shuffled null model is negative everywhere (-0.12 at the first
  traded book), so the gain is not a leak.
- Of 52 rules read once on the holdout (40 without the shuffled null and the win-edge rule), one has its 90% lower
  bound above zero: a lay at the first traded book on the GBM's forecast at bar 0.03, +3.14% (+0.22 to +5.79) on 169
  trades over 7 days.
- Its mean CLV is negative (-1.37%) and its held return is -3.04%, so the profit came from the results, not from the
  price moving. One rule in 40 at the 90% level is what chance gives.
- Section 18's lead was the same kind of rule (a first traded lay, there at bar 0.08 on the quick log-BSP prices). Two
  readings on overlapping days are not two tests. Neither is a finding; both go to the forward test on new days.

**What changed in the loop** (greyhound/fastloop.py, greyhound-fastloop.yml):
- **Two lanes.** The quick experiments' table is written as soon as they finish. The slow lane (the confirm recipe and
  the study) gets its own table of every experiment after, so a slow job no longer holds up the quick answer.
- **A cheaper confirm recipe.** It now fits from 2022 at 0.08 with a 6,000-round cap and a 25-minute budget, stopping
  at the best round so far. Each result says what stopped it: early stopping, the cap or the time.
- **Batch 3** (research/greyhound/experiments/current.json) asks where the confirm recipe's gain comes from (the
  slower rate on the quick window, or the longer window at the quick rate), tests two tree sizes, and runs the best
  features on the new confirm recipe with the study.

## 20. The fast loop's third batch (greyhound-fastloop.yml run 41606065187, 3 Nov 2026)

**The two lanes worked.** The quick lane's six experiments and its table were done at 08:56 UTC, 7 minutes after the
push. The slow lane (best_confirm) was still fitting. In batch 2 the table waited 56 minutes on one slow job.

**The quick lane** (fitted on January 2024 to May 2026 unless marked; tested on every race from 1 June to 2 November
2026; log-loss against the result, lower is better; paired against the baseline, 90%, by day):

| Experiment | What changes | Rounds | Log-loss | vs logbsp (90%) | On BSP races: model / BSP | Seconds |
|---|---|---|---|---|---|---|
| logbsp (baseline) | quick recipe (learning rate 0.15, 63 leaves) | 1,262 | 0.44343 | | 0.44400 / 0.42838 | 262 |
| logbsp_weighin_fb_sd | + the weigh-in, first_bend, style_draw | 954 | 0.44286 | -0.00057 (-0.00096 to -0.00018) | 0.44341 / 0.42838 | 290 |
| **logbsp_lr08** | learning rate 0.08 | 2,675 | **0.44274** | **-0.00069 (-0.00100 to -0.00038)** | 0.44332 / 0.42838 | 324 |
| logbsp_from2021 | fitted from 2021 at 0.15 | 1,340 | 0.44323 | -0.00020 (-0.00055 to +0.00014) | 0.44381 / 0.42838 | 325 |
| logbsp_leaves127 | 127 leaves, 100 a leaf | 685 | 0.44361 | +0.00018 (-0.00018 to +0.00054) | 0.44417 / 0.42838 | 198 |
| logbsp_leaves31 | 31 leaves, 500 a leaf | 1,484 | 0.44318 | -0.00025 (-0.00055 to +0.00004) | 0.44376 / 0.42838 | 264 |

**Reading.**
- **Most of the confirm recipe's gain is the learning rate.** Batch 2's confirm recipe (2021 on, 0.05) gained 0.00096
  in 51 minutes. The quick window at 0.08 gains 0.00069 (72% of it) in 324 seconds. The longer window at the quick
  rate gains 0.00020, and its interval crosses zero.
- **Tree size:** neither change is clear of zero. Larger trees lean worse and smaller ones lean better.
- **The feature gain is repeatable.** The weigh-in plus first_bend and style_draw give the same 0.00057 as in batch 2,
  and the interval is still clear of zero.
- **No model adds to the BSP.** The Benter gain is between -0.00001 and +0.00002 in every row, and the model's weight
  beside the BSP is between -0.020 and +0.006.

**The slow lane: best_confirm** (the weigh-in, first_bend and style_draw on the new confirm recipe: fitted on 2022 to
May 2026 at 0.08 with a 25-minute budget). The table came at 09:20 UTC, 31 minutes after the push. In batch 2 the slow
job alone took 55 minutes.

| Experiment | Rounds | Log-loss | vs logbsp (90%) | On BSP races: model / BSP | Seconds |
|---|---|---|---|---|---|
| best_confirm | 5,438 | **0.44225** | **-0.00119 (-0.00153 to -0.00086)** | 0.44283 / 0.42838 | 1,534 |

- It is the best model so far.
- It took 1,534 seconds against a 1,500-second fit budget and stopped under the 6,000-round cap, so the budget most
  likely ended it. The result file records which.
- Its study (the same 27 days and the same development/holdout split as section 19):
  - Its price adds to the SP forecast much as batch 2's confirm price did: at first traded 0.0079 a race in
    development and 0.0049 in the holdout; at 5 minutes out 0.0131 and 0.0146.
  - No holdout rule of 52 has its 90% lower bound above zero.
  - Section 19's lead (a lay at first traded) comes in at bar 0.02 here: +2.07% (-0.02 to +3.85) on 213 trades, with a
    mean CLV of -1.69%. So it fades, as a result driven by the results rather than the prices would.

**The measure changes from batch 4** (the owner, 3 Nov 2026: "we are just trying to trade an earlier price vs. Betfair
SP ... get money on at higher prices that are expected to shorten at BFSP"):
- The SP is the market's best price. Whether a model beats it, the Benter column of sections 18-20, is not the
  trade-out's question, so the fast loop no longer ranks by it (the results JSON keeps it).
- What the trade-out needs from our price is how much it adds to the forecast of the SP from the book on offer. At
  each entry mark (first traded, 5 and 3 minutes out), the same conditional logit is fitted without and with our
  price, walk-forward by day on the recorded books from 6 October (re-timed). The table leads with the difference, a
  race, and its paired 90% interval against the baseline. Log-loss against the result comes second.
- **What it showed in batch 2's study** (the confirm log-BSP prices; the SP book's cross-entropy a race; "our price
  adds" is the conditional logit with our price less the same one without it):

| Mark | Days | Our price adds | Gain over the market price |
|---|---|---|---|
| First traded, development | 13 | 0.0076 | 0.0391 |
| First traded, holdout | 7 | 0.0048 | 0.0374 |
| 5 minutes out, development | 13 | 0.0127 | 0.0288 |
| 5 minutes out, holdout | 7 | 0.0141 | 0.0325 |
| 3 minutes out, development | 13 | 0.0002 | 0.0041 |
| 3 minutes out, holdout | 7 | 0.0003 | 0.0069 |
| 1 minute out, development and holdout | 13 and 7 | -0.00001 and 0.00000 | 0.0001 (the book is the SP) |

- So our price does help call which runners will shorten, at first traded and 5 minutes out. The trades have not yet
  made it pay. Of the 40 holdout rules, 37 have a negative mean CLV. The other three are lays 1 minute out (+0.29% to
  +0.62%), and all three still returned less than zero.
- The books before 1 minute out are the recorder's, about 90 seconds stale. The live-key recorder's 5-second books
  wait on the paper-models runner being registered.
- **Why calling the move has not paid: the price on offer to back is usually shorter than the SP.** From the studies'
  section 1 (all 27 panel days, re-timed books, best back price against the SP):

| Mark | Runners | Mean log(SP / best back price) | Median gap |
|---|---|---|---|
| First traded | 18,360 | +0.363 | 21.6% |
| 5 minutes out | 12,322 | +0.452 | 27.1% |
| 3 minutes out | 12,744 | +0.141 | 13.0% |
| 1 minute out | 12,290 | +0.045 | 8.6% |

  - A greyhound book before the last minutes is thin: most of its money is matched in the last three minutes:
    a median GBP380 matched at 3 minutes out and GBP1,993 at 1 minute out (reports/open_close/data.md 4.2). The best back price on offer is mostly well under the SP.
  - Taking it gives away more than our forecast of the move gains. The backs taken 5 minutes out on the micro forecast
    have a mean CLV of -6.18% in the holdout.
  - The horse trader takes the price because horse books are deep by the morning. For greyhounds, the test this
    points to is asking for the price: a back offered at our forecast SP plus a margin, left in the book to be
    matched, or not. It can be simulated on the live recorder's 5-second books with traded volume, and only roughly
    on the recorder's.

## 21. The fast loop's fourth batch: ranked by calling the move (greyhound-fastloop.yml run 41610771793, 3 Nov 2026)

**The first batch ranked by what the trade-out needs** (section 20's change of measure). Every experiment was fitted
on January 2024 to May 2026 on the new quick recipe (learning rate 0.08). Columns:
- **Our price adds:** how much the experiment's price adds to the forecast of the SP from the book at first traded,
  5 and 3 minutes out. It is the SP book's cross-entropy a race: the conditional logit without our price less the same
  with it. It is walk-forward by day on the recorded books from 6 October, re-timed. Higher is better.
- **vs logbsp:** the paired difference from the baseline over those three marks, 90% by day. Negative is better.
- **Log-loss:** against the result, every race from 1 June to 2 November 2026, paired the same way.

| Experiment | Rounds | Our price adds: first traded / 5 min / 3 min | vs logbsp (90%) | Log-loss | vs logbsp (90%) | Seconds |
|---|---|---|---|---|---|---|
| logbsp (baseline: card-safe, 63 leaves) | 2,675 | 0.00665 / 0.01304 / 0.00024 | | 0.44274 | | 521 |
| **logbsp_lr05** (learning rate 0.05) | 8,000 (the cap) | **0.00694 / 0.01363 / 0.00028** | **-0.00029 (-0.00040 to -0.00017)** | 0.44241 | -0.00032 (-0.00056 to -0.00009) | 1,241 |
| **logbsp_weighin_fb_sd** (+ the weigh-in, first_bend, style_draw) | 3,432 | **0.00691 / 0.01354 / 0.00028** | **-0.00026 (-0.00037 to -0.00015)** | 0.44240 | -0.00034 (-0.00063 to -0.00006) | 736 |
| logbsp_fb_sd_leaves31 | 5,270 | 0.00663 / 0.01332 / 0.00025 | -0.00008 (-0.00018 to +0.00002) | 0.44242 | -0.00032 (-0.00058 to -0.00005) | 878 |
| logbsp_fb_sd (+ first_bend, style_draw) | 2,944 | 0.00660 / 0.01330 / 0.00024 | -0.00005 (-0.00018 to +0.00008) | 0.44284 | +0.00011 (-0.00015 to +0.00036) | 701 |
| logbsp_ff05 (half the features a tree) | 4,080 | 0.00661 / 0.01324 / 0.00024 | -0.00003 (-0.00013 to +0.00006) | 0.44275 | +0.00002 (-0.00026 to +0.00030) | 514 |
| logbsp_ff09 (more features and rows a tree) | 2,613 | 0.00658 / 0.01322 / 0.00023 | -0.00002 (-0.00013 to +0.00009) | 0.44285 | +0.00012 (-0.00012 to +0.00036) | 740 |
| softmax_fb_sd (the win objective) | 170 | 0.00502 / 0.00981 / 0.00014 | +0.00163 (+0.00132 to +0.00192) | 0.44562 | +0.00289 (+0.00237 to +0.00338) | 137 |

**Reading.**
- **The two measures rank the experiments alike.** What forecasts the result better also calls the move better.
- **The log-BSP target matters most for the move.** The softmax model's price adds a quarter less at first traded
  (0.0050 against 0.0067) and the interval is well clear.
- **A slower learning rate helps.** At 0.05 the fit ran to its 8,000-round cap, so more rounds may help further. The
  weigh-in helps too.
- **The first-bend and style-draw blocks no longer help on their own** at 0.08. They did at 0.15 in batches 2 and 3,
  so their gain was partly making up for the fast rate.
- **Neither tree size nor subsampling changes anything.**
- **The run took 26 minutes.** The shortening score adds about 8 to 10 minutes a job (S3 reads and the walk-forward).
  The longest job was 24 minutes against a 30-minute limit, so the limit goes to 60 (batch 5 fits at 0.05 to 10,000 rounds).

## 22. The limit-order study (greyhound-limit-study.yml run 41613570934, 3 Nov 2026)

The owner (3 Nov 2026): "build the limit-order study ... take prices based on the behaviour of the greyhound market.
I am open to any strategy." (research/greyhound/limit_study.py)

**The setup.**
- **Orders:** at first traded, 5 and 3 minutes out, every runner gets each order. It rests in the book at its limit
  and lapses at the off unless matched. The orders are:
  - our forecast SP plus or minus 0/5/10/20% (`ask` backs above it, `bid` lays below it);
  - the head of the queue (`join`);
  - 1/3/5 ticks off the best price (`ticks`).
- **Gates:** all runners, those forecast to shorten, or those forecast to drift.
- **Closing:** at the SP, as the horse trader closes, with 2% commission on each market's net.
- **Books:** the recorder's, re-timed; our price is the 5 October model's.
- **Days:** 53,460 runner-marks. Scored days 14 October to 1 November: 12 development, 7 holdout. 2 November had no
  model prices.
- **Selection:** each family's best rule on the development days was read once on the holdout, 36 rules in all.
- **Two match rules:**
  - `through`: a later book offers the other side at the limit.
  - `traded`: a later last-traded price reaches the limit.

  For a lay resting at P, a trade at or below P means backers would have matched our offer first. So `traded` is
  sound for the price, but it says nothing about the size. The full stake is assumed matched, and the books are 60
  seconds apart.

**1. The market's behaviour: greyhound prices drift from the first book to the SP.**

| From | Runners drifting (SP above the mid then), by price band | The favourite | 6th and beyond |
|---|---|---|---|
| First traded | 66.3% to 93.9% (mean log SP/mid +0.24 to +0.80) | 81.7% | 76.2% |
| 3 minutes out | 49.2% to 76.5% (+0.01 to +0.29) | 53.3% | 75.3% |

- The shortest runners drift most from first traded: 93.9% of those under 2.0 drift, by a mean log of 0.80.
- By 3 minutes out the favourites are near their SP. Outsiders still drift: the 6th and beyond go off about 35% longer
  on average (mean log +0.30).
- The 5-minute books look thin: 67% to 91% drift, and the best lay is 3 to 11 times the SP (mean log 1.06 to
  2.36). They are often older than
  their time says, so read them as early books.

**2. Backing at higher prices loses. Every back rule is negative on the holdout.**
- The resting backs are matched when the dog drifts. Matched backs had a mean CLV between -1.7% and -8.8%. The same
  orders unmatched would have had +6% to +59% at their limit. That gap is the adverse selection.
- Asking for a price above the market gets matched only by the runners that keep drifting.

**3. Laying the early book: two rules hold their development result on the holdout.**

| Rule (first traded, runners forecast to drift, matched by the traded price) | Days | Trades a day | Return (90%) | Mean CLV | Held to the result |
|---|---|---|---|---|---|
| Lay at 80% of our forecast SP: development | 12 | 160 | +1.24% (+0.44 to +1.93) | +4.59% | +1.20% |
| Same: holdout | 7 | 150 | **+1.92% (+0.75 to +3.01)** | **+6.00%** | +1.20% |
| Lay at the best back price now (`join`): development | 12 | 120 | +0.92% (-0.21 to +2.80) | +0.63% | -0.25% |
| Same: holdout | 7 | 124 | +0.71% (+0.16 to +1.29) | +2.95% | +1.95% |

- These are the first trade-out rules whose CLV is positive as well as their return. Earlier leads came from the
  results, with a negative CLV.
- They fit the behaviour in section 1. Early greyhound backers take prices shorter than the SP. A layer resting
  slightly short of our forecast is matched by them and closes at a longer SP.
- **Not yet a finding:**
  - 2 of 36 holdout rules clear zero, and chance gives about 2. The development selection and the positive CLV make
    them more than that, but not proof.
  - Both rely on the `traded` match. With `through`, neither is in the development top 40.
  - The size matched is unknown. The early books are thin, and a GBP2 trade at our price does not mean our GBP25 stake
    (GBP100 liability) would have been matched.

**What it needs next:**
- **The traded volume at each price.** The live-key recorder (greyhound/book_record.py) asks Betfair for each
  runner's traded volume, and can keep the volume by price in a file of its own. It waits on the paper-models runner.
- **The best model's prices.** The study can run on them through the fast loop, as the trade-out study does.
- **A forward test fixed before its first day.** The two lay rules, frozen as written above, scored on each new day's
  recorded books, read only after enough days.

## 23. Every strategy: the full grid (greyhound-limit-study.yml run 41617988279, 3 Nov 2026)

The owner (3 Nov 2026): "I am also fine with a lay to back strategy. Evaluate all trading strategies, keep an open
mind."

**The setup.**
- **Entries:** take the price now; ask/bid at our forecast SP plus or minus 0/5/10/20%; join the queue; 1/3/5 ticks
  off the best price. Each as a back or a lay, at first traded, 5 or 3 minutes out.
- **Exits:** close at the SP, or green up at the market in the runner's last book before the off (`last`: lay then
  back, or back then lay).
- **Gates:** all runners; forecast to shorten or to drift; the favourite now; short-priced (mid under 3.0);
  long-priced (8.0 or more).
- **Fills:** `through` or `traded`.
- **Data:** the same 27 days, books, model (the 5 October one), development and holdout days as section 22.
- **Selection:** the best rule of each of 96 families (mark x order x side x fill x exit) on the development days,
  read once on the holdout.

**The verdict on the grid as a whole: nothing beyond chance.**
- 3 of the 96 holdout rules have their 90% lower bound above zero; chance alone gives about 4.8.
- Every back strategy but one loses: 47 of the 48 back families are at or below zero on the holdout. Whatever way in, the backs
  matched are the drifters.
- Lays do better: 10 of 48 above zero.

**One family is consistent: lay the short-priced runners in the first book, at 80% of our forecast SP.** It closes
the same whether it is greened up before the off (lay to back) or at the SP. Matched by the traded price:

| Rule (first traded, lay at 80% of forecast SP, traded fill) | Days | Trades a day | Return (90%) | Mean CLV | Held to the result |
|---|---|---|---|---|---|
| Short-priced, lay to back: development | 12 | 52.3 | +3.34% (+2.46 to +4.32) | +7.09% | +2.60% |
| **Short-priced, lay to back: holdout** | 7 | 37.9 | **+3.31% (+1.75 to +4.85)** | **+7.62%** | +7.10% |
| Short-priced, lay to SP: development | 12 | 52.3 | +2.76% (+1.61 to +3.81) | +7.09% | +2.60% |
| The favourite, lay to SP: development | 12 | 33.0 | +3.31% (+1.45 to +5.30) | +6.83% | +4.89% |
| The favourite, lay to SP: holdout | 7 | 28.7 | +2.19% (-1.43 to +7.13) | +5.56% | +8.21% |
| All runners, lay to back: development | 12 | 162.4 | +1.12% (+0.85 to +1.38) | +4.68% | +1.39% |

**Reading.**
- **It matches the market's behaviour** (section 22). From the first book, 93.9% of runners priced under 2.0 drift to
  the SP, by a mean log of 0.80. The shortest runners open shortest against their SP. A layer resting a little under
  our forecast is matched by the early backers, and the price runs out by the off.
- **Lay to back is as good as lay to SP, with less variance.** The greened-up return does not depend on the result,
  so its interval is about a third as wide on all runners (+0.85 to +1.38 against +0.42 to +1.90).
- **It still rests on the `traded` fill and on unknown size.**
  - Under `through` (a later book offering the price) this family is not among the best.
  - With most of a greyhound market's money arriving in its last three minutes, a trade at our price in the first
    book may be a few pounds against our GBP25 stake (GBP100 liability) to win GBP100.
  - The grid as a whole is at chance. This is a lead to test forward, not an edge.

**What decides it:**
1. **Size.** The live-key recorder's traded volume a runner, every 5 seconds from 15 minutes out, shows how much was
   matched at or below our price after we would have posted it. It waits on the paper-models runner (the Vultr
   server, being set up).
2. **A forward test fixed before its first day.**
   - The rule: at first traded, lay every runner priced under 3.0 at 80% of the forecast SP.
   - Exits: green up in the last book, and separately close at the SP.
   - Fills: matched by the traded price, and separately by the book, recorded both ways.
   - Scored on each new day's recorded books, read only after 20 days.
3. **The same grid on the best fast-loop model's prices** (batch 5's slow lane).

## 24. The fast loop's fifth batch, and the early lays on a better price (greyhound-fastloop.yml run 41614579036, 3 Nov 2026)

**The quick lane.** Fitted on January 2024 to May 2026; the measures as in section 21. Runs at 0.05 stopped by early
stopping, under the 10,000-round cap.

| Experiment | Rounds | Our price adds: first traded / 5 min / 3 min | vs logbsp (90%) | Log-loss | vs logbsp (90%) | Seconds |
|---|---|---|---|---|---|---|
| logbsp (baseline: card-safe, 0.08) | 2,675 | 0.00665 / 0.01304 / 0.00024 | | 0.44274 | | 531 |
| **weighin_lr05** (+ the weigh-in, 0.05) | 7,515 | **0.00708 / 0.01393 / 0.00029** | **-0.00044 (-0.00054 to -0.00034)** | **0.44207** | -0.00067 (-0.00094 to -0.00039) | 1,193 |
| weighin_fb_sd_lr05 (+ first_bend, style_draw) | 7,650 | 0.00703 / 0.01381 / 0.00029 | -0.00038 (-0.00049 to -0.00028) | 0.44207 | -0.00066 (-0.00094 to -0.00039) | 1,031 |
| card_lr05 (card-safe, 0.05) | 8,917 | 0.00694 / 0.01360 / 0.00028 | -0.00029 (-0.00042 to -0.00017) | 0.44238 | -0.00035 (-0.00059 to -0.00012) | 1,604 |

- **The best price yet** at calling the move to the SP is the weigh-in at 0.05. Its log-loss (0.44207) is the best of
  any fit so far, 0.0002 better than section 20's slow best_confirm (0.44225), in about 20 minutes.
- The first-bend and style-draw blocks add nothing on top of it.
- The weigh-in is published live at 12 tracks only. The card-safe model at 0.05 is the one to serve elsewhere.

**The slow lane: the weigh-in at 0.05 through both studies** (its prices on the same 27 days, re-timed books; this time
2 November is scored too: 13 development days, 7 holdout):
- **Trade-out study (taking the price):** no holdout rule of 52 has its 90% lower bound above zero.
- **Limit-order study:** run on the section 22 version (exit at the SP; gates all, shorten, drift). 2 of 36 holdout
  rules clear zero, against about 1.8 expected by chance. They are the same two as section 22, now on a better price:

| Rule (first traded, forecast-drift runners, traded fill, closed at the SP) | Days | Trades a day | Return (90%) | Mean CLV | Held |
|---|---|---|---|---|---|
| Lay at 80% of the forecast SP: development | 13 | 169.6 | +1.90% (+1.09 to +2.69) | +6.83% | +1.37% |
| Lay at 80% of the forecast SP: **holdout** | 7 | 158.7 | **+1.42% (+0.34 to +2.50)** | **+9.07%** | +0.80% |
| Lay at the best back price (join): development | 13 | 115.8 | +1.06% (-0.10 to +2.91) | +0.97% | -0.71% |
| Lay at the best back price (join): **holdout** | 7 | 119.9 | +0.76% (+0.19 to +1.40) | +3.29% | +0.32% |

- Compared with section 22 on the 5 October model (whose development days stop a day earlier, 12 against 13), the 80% lay's development return rises from +1.24% to +1.90%. Its
  holdout CLV rises from +6.0% to +9.1%, and its holdout return falls from +1.92% to +1.42%, both intervals clear of
  zero.
- Better prices make the early lay's prices better. The study is still at chance overall, and the size matched is
  still unknown (sections 22 and 23).
- The live-key recorder started on the new server on 3 November at about 10:41 UTC (`ashcroft-paper`,
  78.141.242.224). Its books, with each runner's traded volume, are what will measure the size.

## 25. Trading the move: green up, or take profit early (greyhound-limit-study.yml runs 41633779822 and 41635047467, 3 Nov 2026)

The owner, 3 Nov: "we want to trade out and take profit whenever we get the movement correct. I dont care if the dog
wins or not. We are trading the price move." The study now has three kinds of exit for every matched entry:

- `sp`: closed at the SP as the horse trader closes, settled by the result. In expectation this is the CLV, but the
  P&L of each race depends on the result.
- `last`: greened up in the runner's last recorded book before the off (a lay backed at the best back price there, a
  back laid at the best lay price). The P&L is the same whatever the result.
- `tp2`, `tp5`, `tp10` (take profit): once the entry is matched, a closing order 2, 5 or 10 ticks better than the
  entry price, matched where a later book reaches it by the same fill rule. Where the move never comes, it greens up
  as `last`. Each entry's fill time is read from the books' path: at the mark if taken, else the first later book
  that reaches the limit.

Panel: 55,635 runner-marks, 6 Oct to 2 Nov; development days 14 to 26 Oct (13), holdout 27 Oct to 2 Nov (7). That
holdout has now been read by several runs of this study, so it describes; it is no longer a clean test.

**The exits on the same entries** (run 41635047467, section 2b): 643 entry rules with a trade a day on the development
days, each exit's return against `last` on the same entries.

| exit | dev: median vs last (points) | dev: better than last | holdout: median vs last | holdout: better than last |
|---|---|---|---|---|
| sp | +0.76 | 89.9% | +0.98 | 88.2% |
| tp10 | -0.03 | 6.1% | -0.03 | 10.1% |
| tp5 | -0.10 | 6.2% | -0.11 | 7.9% |
| tp2 | -0.19 | 7.2% | -0.19 | 7.8% |

The early lay (first traded, lay the forecast drifters at 80% of the forecast SP, traded fill), return on the money at
risk:

| exit | development | holdout |
|---|---|---|
| sp | +1.44% | +1.62% |
| last | +1.06% | +1.25% |
| tp10 | -0.56% | -0.19% |
| tp5 | -1.12% | -0.82% |
| tp2 | -1.53% | -1.26% |

What this says:

- **Taking profit early loses.** It cuts the winners short and leaves the losers as they were. A drift that reaches 2
  ticks usually goes further, so closing there gives up the rest of the move, and the trades that go the wrong way
  still green up at the last book for a loss. Take profit did worse than `last` on about 90% of entry rules, in both
  halves, and the shorter the target the worse it did. It turned the early lay from a gain into a loss.
- **Greening up at the last book costs about 0.4 points against closing at the SP** on the early lay, and about 0.8
  to 1.0 points across all rules. Part of the move comes after the last book. One cause is the recorder's books, about
  90 seconds stale (section 13): live, the green-up would be placed in the last seconds and capture more of the move.
  The forward test's live-key books will show how much.
- The trade-off is return against variance. The SP close keeps the higher expectation, but each race's P&L swings
  with the result. The green-up locks the P&L at the off. The forward test runs both: green-up as the primary (the
  owner's way of trading), the SP close as `lay80_drift_sp`.
- Overall the grid is still at chance on this holdout: 3 of 240 chosen rules had the 90% interval's lower bound above
  zero, where about 12 are expected by chance alone (run 41633779822).

## 26. The BFSP model: the new features, the closing price, and the two together (3 Nov 2026)

The owner, 3 Nov: "we need to focus on improving our BFSP model. The final price / log of final price is key. Once
we can get the most accurate BFSP model then we can trade around it." Two models make the forecast of the SP:

- **The pre-race model** (the fast loop's `logbsp` objective): log(BSP) from form alone, before the market forms.
- **The closing model** (`research/greyhound/bfsp_close.py`): log(BSP) from the book at a mark, with the pre-race
  price among its inputs.

Accuracy is the RMSE of log(BSP): 0.30 is a typical miss of about 35% on the price.

### 26.1 Batch 6: the new feature blocks (greyhound-fastloop.yml run 41659861848)

Each block on its own on top of `core` (every block before 3 Nov, the weigh-in included), learning rate 0.05,
log-BSP objective. Test window 1 Jun to 2 Nov 2026; differences against core with 90% intervals by day.

| Experiment | Log-loss vs core | Adds to the SP forecast at first traded |
|---|---|---|
| core | 0 (0.44231) | 0.00704 |
| + F3 times (track-normalised, meeting variant) | -0.00082 (-0.00107 to -0.00057) | 0.00771 |
| + expected final time | -0.00048 (-0.00074 to -0.00022) | 0.00718 |
| + F6 ability with uncertainty | -0.00019 (-0.00045 to +0.00006) | 0.00725 |
| + F5 trainer intent | +0.00004 (-0.00021 to +0.00028) | 0.00711 |
| all four | -0.00135 (-0.00167 to -0.00102) | 0.00784 |
| all four + F2 race simulator | -0.00139 (-0.00171 to -0.00107) | 0.00812 |
| all four + F2 + L2 forecast price | -0.00142 (-0.00172 to -0.00111) | 0.00806 |

F3 and the expected time carry the gain. F5 adds nothing. L2 is almost absent from the 2024-on training window: it
was first recorded on 6 Oct 2026.

### 26.2 The closing price on the recorder's books (greyhound-bfsp.yml runs 41668293745, 41669591841)

At each mark, walk-forward by day over 20 scored days, 14 Oct to 2 Nov 2026 (2,464 races at first traded). Our price
is the 5 Oct forward test's model. RMSE of log(BSP):

| Mark | Market mid | Mid scaled to the SP book | Live trader's logit | Trees, per mark | Trees, pooled over marks |
|---|---|---|---|---|---|
| First traded | 0.635 | 0.492 | 0.356 | 0.321 | 0.320 |
| 5 min out | 0.709 | 0.529 | 0.414 | 0.369 | 0.370 |
| 3 min out | 0.337 | 0.299 | 0.244 | 0.231 | 0.225 |
| 1 min out | 0.158 | 0.157 | 0.146 | 0.149 | 0.144 |

- **The mid is biased early:** it sits about 35% short of the BSP at first traded (bias -0.35), because the early book
  carries a large overround and greyhound prices drift.
- **The trees lean on:** the last trade against the mid (22% of gain), the micro-price (17%), our price (20% in two
  forms) and the spread (10%).
- **Traded volume scores 0%:** the recorder's books never had it. The live-key books do, from 3 Nov.

### 26.3 Batch 7: the pre-race model's accuracy, and the closing model on its prices (run 41671443774)

The pre-race model, RMSE of log(BSP) on the test window. The paired intervals were not saved for this batch; they
are from batch 8.

| Pre-race model | RMSE log(BSP) |
|---|---|
| core | 0.4418 |
| best (all four new blocks and the simulator) | 0.4282 |
| best, fewer features a tree (0.6) | 0.4280 |
| best, 63 leaves | 0.4295 |
| best, rescaled to the SP book in each race | **0.4086** |

The closing model with each pre-race model as our price, trees pooled over marks, RMSE of log(BSP):

| Mark | With the 5 Oct model | With core | With best |
|---|---|---|---|
| First traded | 0.320 | 0.292 | **0.287** |
| 5 min out | 0.370 | 0.330 | **0.321** |
| 3 min out | 0.225 | 0.217 | **0.215** |
| 1 min out | 0.144 | 0.144 | 0.144 |

What this says:

- **The two models multiply.** A better pre-race price makes the closing forecast more accurate wherever the book
  still has something to learn.
- **The size of the gain:** at first traded, 0.320 with the old model's price, 0.287 with the best. The error is 55%
  below the market mid's (0.635).
- **At 1 minute out it makes no difference:** the market has found the SP.
- **Rescaling the pre-race prices** to the SP book's usual total cuts their error by 0.020 (0.4282 to 0.4086).

### 26.4 What comes next

1. **The live pre-race model:** retrain it on the best features (all four new blocks and the simulator, log-BSP,
   rescaled).
2. **The closing model on the live-key books:** refit it as the days build up, with traded volume and the order-flow
   features (M1 to M3) the dense books carry. This is the step that should close the gap between the recorded and
   the live forecasts (section 25 and the live trades of 3 Nov).
3. **Then put the pooled trees in the live trader,** in place of the logit, once the live-books evaluation confirms
   them on live books.

## 27. The corrected simulator, the staking grid, the retrain path and the PLACE book (4 Nov 2026)

The owner, 4 Nov: "implement all recommendations in order" (the closing model on the live-key books and a bookmaker
feed dropped), "I want to live trade today so let's get to the most profitable model", "Evaluating best staking
strategy; type and size".

**A look-ahead in the queue fills, fixed** (`greyhound/queue_fill.py`). The live-key recorder stamps a read's books
to the second and its traded ladder to the microsecond. An order priced on a book at second t read that read's
ladder row (t.xxx) as traded after it, so money matched before the order existed was credited to it. Found when a
1.5 s order latency turned quotes 5% around the mid on 3 Nov from +GBP154 to -GBP74; the ladder times are now floored
to the second. Every two-sided figure of 3 Nov's report (section 26 of the running day) was inflated by it.

**3 Nov's live-key books, corrected** (greyhound-profit-sim.yml runs 41791725404, 41801730008; 71 races):

| Strategy | Net after 2% | Races won / lost |
|---|---|---|
| Early lay as live (rest at 80% of the forecast, first traded) | -3.93 | 12 / 16 |
| Early lay, 10% margin | +3.82 (26 fills) | 16 / 8 |
| Early lay, 5%, 15%, 25%, 30% | 0.00, -1.50, -0.82, -1.85 | |
| Early lay decided 5 min out, resting or taking | 3-8 races only: the fields have not all traded by then | |
| Taking at the first traded books, lays / lays and backs | -7.08 / -9.51 | |
| Quotes around the mid 5% / 10% / 20% | -76.20 / -31.67 / -9.48 | |
| Quotes around the closing model 10% / 20% / 30% | -101.69 / -37.78 / -1.23 | |

The calibration against the live ledger holds (159 lays: simulated -GBP5.08 against -GBP3.59 live, matched or not the
same in 147). **The staking grid** (run 41788897608, quotes 5% around the mid, hard fills): every type and size loses
1.5% to 2.4% of matched money, GBP10 to GBP100 liability, fixed stakes, a share of the money shown, raised late; the
loss scales with size. Sizing follows a measured edge; none is measured.

**Today's live rule:** the early lay at a 10% margin, GBP20 liability a lay, the guard on: the best measured, within
noise. The quotes around the mid (`greyhound/quote_mid.py`, built for the owner's "go live") run on paper.

**The retrain path** (`greyhound/live.py`): the live model's train and serve path now fits every engine block plus
the race simulator on log(BSP) from 2024, rescaled to the SP book (section 26.3's best_rescaled). Gated on the card
check of a past day, and on refitting the early-lay forecast on the new model's prices.

**The WIN book against the PLACE book** (roadmap M5; `research/greyhound/cross_market.py`, greyhound-cross-market.yml
run 41803082690; 50,886 runner-marks over 28 days, walk-forward): the dislocation between the PLACE book's chance and
the Harville place chance from the WIN book correlates -0.03 to +0.05 with the move to the BSP; beside the last trade
it cuts the RMSE of log(BSP) by at most 0.001 (first traded, interval -0.0011 to -0.0001) and nothing at 3 or 1 minute;
the result's log-loss is not improved at any mark. **Nothing to trade: the two books agree.**

## 28. The BFSP plan, batch 11: the race fitted as a book (greyhound-fastloop.yml run 42792051707, 10 Nov 2026)

The plan of 10 Nov (reports/greyhound_bfsp_plan.md; the owner: "Fundamental is to improve our model to predict BFSP /
Closing Prices"), steps 0 and 1, registered before any result (`research/greyhound/experiments/done/batch11_bfsp.json`).
Test: every race from 1 June to 5 November 2026 (106,719 runners with a BSP), one fit on the data before 1 June, the
live recipe's card-safe features (425). Paired differences by day; z is the difference over its bootstrap standard
error; the bar is 3.

**The result: fitting the race as a book beats fitting each runner's price.** The `share` objective (a softmax over the
race fitted to each runner's share of the Betfair SP book) against the live recipe (squared error on log(BSP)):

| Experiment | RMSE log(BSP) | vs live_ref | z | Log-loss | vs live_ref | z |
|---|---|---|---|---|---|---|
| live_ref (the live recipe, learning rate 0.05) | 0.4090 | - | - | 0.44112 | - | - |
| live_ref + per-track stretch (what the live model serves) | 0.4017 | -0.0072 | - | 0.44124 | +0.00012 | - |
| **share** | **0.3849** | **-0.0241 (90% -0.0252 to -0.0229)** | **-33.8** | **0.43956** | **-0.00156 (-0.00197 to -0.00116)** | **-6.3** |
| mix (70% the SP shares, 30% the result) | 0.4092 | +0.0002 | +0.3 | 0.44084 | -0.00028 | -1.1 |
| history_hl365 (every year from June 2020, one-year half-life) | 0.4123 | +0.0034 | +8.1 | 0.44119 | +0.00007 | +0.5 |
| huber | 0.4096 | +0.0007 | +1.8 | 0.44113 | +0.00001 | 0.0 |

- `share` clears the bar on both targets, by far the largest single gain the greyhound model has had (earlier blocks
  moved the RMSE by 0.001 to 0.007). Against the stretched live price it is still 0.0168 better, unpaired.
- More old history hurts: the market of 2020-23 is not today's.
- The mixed target and the Huber loss add nothing.
- Not finished: three seeds, and the live and share models refitted through the window (each ran into the job's
  60-minute limit at this learning rate). Batch 12 refits share and runs at 0.08.

**Baselines** (the same test; each fitted on named features only):

| Knows only | RMSE log(BSP) | Share of the within-race spread explained |
|---|---|---|
| each race's average log(BSP) (no model) | 0.7649 | 0% |
| field size (base_field) | 0.8311 | 0% |
| the dog's past market (SP and BSP history, 42 columns) | 0.7089 | 26.9% |
| speed figures (118 columns) | 0.5491 | 55.1% |
| everything (live_ref) | 0.4090 | 75.1% |
| everything, the race as a book (share) | 0.3849 | 77.8% |

The race's level alone (whether a race's prices sit short or long overall) carries 0.1358 of share's error; the rest
is the order within the race.

**What the model relies on** (live_ref; each family shuffled within the race on 4,000 test races, the rise in RMSE):

| Family | Features | RMSE rise | SHAP (sum) |
|---|---|---|---|
| Library (Elo, Kalman rating, class-adjusted figure) | 26 | +0.178 | 0.46 |
| Base engine | 133 | +0.138 | 1.16 |
| Parity windows | 132 | +0.138 | 0.97 |
| Past market (a theme across families) | 55 | +0.076 | 0.39 |
| Record by condition | 42 | +0.075 | 0.45 |
| Expected time | 21 | +0.044 | 0.26 |
| Track-normalised times | 20 | +0.038 | 0.21 |
| Simulator | 6 | +0.015 | 0.08 |
| Ability with uncertainty | 13 | +0.012 | 0.12 |
| Weight forecast | 7 | +0.006 | 0.05 |
| Trainer intent | 25 | +0.006 | 0.06 |

Top features by mean absolute SHAP value: `lb_cv_gsr_ewm_z` 0.200 (the class-adjusted speed figure against the
field), `et_p_fastest` 0.072, `hb_age_vs_oldest` 0.065, `gp_rs_vs_past` 0.058, `hb_age_vs_youngest` 0.057,
`open_race` 0.056, `gsr_ewm_z` 0.053, `tn_var_last` 0.053, `gp_bsp_mkt_w3` 0.049, `gp_bsp_ae_w10_z` 0.047. For share
the leaders are the same family: `lb_cv_gsr_ewm_z` 0.119, `tn_var_last` 0.104, `gp_rs_vs_past` 0.102.

**Where the error sits** (share; bias is the mean of log forecast less log BSP, below 0 priced too short):

| BSP | Runners | RMSE | Bias |
|---|---|---|---|
| under 2 | 2,357 | 0.335 | +0.232 |
| 2 to 3 | 9,403 | 0.306 | +0.181 |
| 3 to 5 | 27,369 | 0.274 | +0.087 |
| 5 to 8 | 27,234 | 0.289 | -0.017 |
| 8 to 15 | 23,581 | 0.364 | -0.160 |
| 15 and over | 16,775 | 0.656 | -0.473 |

- The forecast is still compressed (favourites priced too long, outsiders too short), less than live_ref's (+0.303 and
  -0.506). Batch 12 tests the per-track stretch on top of share.
- Debutants (1,934 runners) carry an RMSE of 0.715 against 0.371 for dogs with 20 or more runs.

## 29. The BFSP plan, batch 12: the market-implied rating and the corrected figures (greyhound-fastloop.yml run 42802035088, 10 Nov 2026)

Registered after batch 11, before its own scores (`research/greyhound/experiments/batch12_figs.json`). The same test
(1 June to 5 November 2026, 106,719 runners), the race fitted as a book (`share`) at a learning rate of 0.08, and the
new figs table of the metrics database (`greyhound/pit/figs.py`, built over 3,966,248 GBGB runs from 2014: run
42794389155): corrected figures on their own standards and shrunk meeting variants, levels decayed in days and shrunk
by evidence, class in lengths, and a market-implied rating (each dog's race-relative log SP share, opponent-adjusted,
through a Kalman filter fitted on 2014-17).

| Experiment | RMSE log(BSP) | vs share08 | z | Log-loss | vs share08 | z | Within-race R2 |
|---|---|---|---|---|---|---|---|
| live08 (the live recipe at 0.08) | 0.4127 | +0.0244 | +32.4 | 0.44155 | +0.00164 | +6.4 | 74.7% |
| live08 + per-track stretch | 0.4062 | | | 0.44168 | | | |
| share08 | 0.3883 | - | - | 0.43990 | - | - | 77.4% |
| share08 + per-track stretch | 0.3815 | -0.0067 (calibration, same fit) | | 0.44021 | +0.00031 | | |
| share08 refitted on 1 Sep (two segments) | 0.3865 | -0.0018 | -5.0 | 0.43968 | -0.00022 | -1.6 | 77.6% |
| share08 + figs, figures only (no rating) | 0.3819 | -0.0064 | -13.4 | 0.43938 | -0.00052 | -2.8 | 78.1% |
| share08 + figs, the market rating only | 0.3612 | -0.0270 | -34.7 | 0.43839 | -0.00151 | -6.0 | 80.3% |
| **share08 + the whole figs table** | **0.3593** | **-0.0290 (90% -0.0302 to -0.0278)** | **-40.1** | **0.43806** | **-0.00184 (-0.00225 to -0.00147)** | **-7.8** | **80.6%** |

- **Every figs variant clears the bar on both targets.** The market-implied rating carries most of it; the corrected
  figures add 0.0064 on their own and a little more beside the rating.
- **The race as a book is confirmed at the faster learning rate:** share beats the live recipe by 0.0244 (z 32.4).
- **The gain survives a refit:** refitting on 1 September improves the score slightly (-0.0018, z -5.0).
- From the live price as served (0.4017 at 0.05, batch 11; 0.4062 at 0.08 here) to share with the figs table (0.3593)
  the error falls by about 11% at the same learning rate. The stretch on top of share and figs is not yet scored.
- With the figs table the model leans on the rating first: shuffled within the race, the figs family raises the RMSE
  by 0.347 (base 0.109, parity 0.082, library 0.046, the old market-history columns 0.043). Top features by mean
  absolute SHAP value: `fg_mr_vs_field` 0.159, `tn_var_last` 0.092, `fg_mr_share` 0.085, `fg_mr_lshare` 0.079,
  `gp_mkt_w10` 0.071, `lb_cv_gsr_ewm_z` 0.065.
- The compression is smaller still (short prices +0.21 in log, outsiders -0.40, against +0.30 and -0.51 for the live
  recipe). Debutants are no better (RMSE 0.72): they have no rating and no figures.

**Not adopted yet.** The test window has been read by earlier batches. The forward test, registered now
(`research/greyhound/experiments/bfsp_forward.json`), scores the same recipes on days after 10 November only.

## 30. The BFSP plan, batch 13: what adds on top (greyhound-fastloop.yml run 42808526186, 10 Nov 2026)

On share with the figs table, rebuilt with the market rating's wider drift grid (run 42794389155): RMSE of log(BSP)
0.3579 (batch 12's build: 0.3593). Paired against it:

| Experiment | RMSE log(BSP) | vs share08_figs | z | Log-loss | vs share08_figs | z |
|---|---|---|---|---|---|---|
| share08_figs | 0.3579 | - | - | 0.43789 | - | - |
| + per-track stretch (same fit) | 0.3533 | -0.0047 (-0.0053 to -0.0041) | | 0.43805 | +0.00017 | |
| three seeds averaged | 0.3542 | -0.0037 (-0.0042 to -0.0033) | -14.1 | 0.43770 | -0.00019 | -2.0 |
| refitted on 1 September | 0.3576 | -0.0003 | -0.9 | 0.43796 | +0.00007 | +0.8 |
| + every other metric table (ability, trouble, connections, market, breeding, life) | 0.3542 | -0.0038 (-0.0044 to -0.0032) | -9.8 | 0.43769 | -0.00019 | -1.2 |

- Seeds and the other metric tables each clear the bar; the stretch improves the price again at a small cost to the
  win chance (as on the live recipe), so it belongs on the BFSP forecast only.
- The refit changes nothing: the single fit at 1 June holds through November.
- With every table, the figs family still carries the model (shuffled within the race: +0.347 RMSE); of the other
  tables life (+0.010) and ability (+0.006) matter most.

The forward test (bfsp_forward.json) gains `share08_full`, these together, before any of its days exist.

## 31. The BFSP plan, batch 14: the Betfair-SP rating and the known-wrong fields (greyhound-fastloop.yml run 42818559765, 10 Nov 2026)

On share with the figs table (the figs table rebuilt with the rating read on the Betfair SP as well, run 42816936434:
259,857 races rated on the BSP). Paired against share08_figs:

| Experiment | RMSE log(BSP) | vs share08_figs | z | Log-loss | vs share08_figs | z |
|---|---|---|---|---|---|---|
| share08_figs | 0.3593 | - | - | 0.43806 | - | - |
| + the Betfair-SP rating (fg_bmr) | 0.3570 | -0.0023 (-0.0028 to -0.0017) | -6.5 | 0.43786 | -0.00020 | -1.4 |
| without hb_days_since_season | 0.3589 | -0.0004 | -1.1 | 0.43830 | +0.00025 | +1.6 |
| without ti_new_trainer | 0.3596 | +0.0003 | +1.0 | 0.43834 | +0.00028 | +2.2 |
| without every trainer column | 0.3625 | +0.0032 (+0.0025 to +0.0039) | +7.4 | 0.43840 | +0.00034 | +1.9 |

- The Betfair-SP rating adds a little beside the SP one.
- The two fields shown wrong in the review carry nothing; they are dropped from batch 15 on.
- The trainer columns stay: removing all of them (the 6 Nov test missed some) costs 0.0032, as the earlier test found.
  The trainer is the current one on every past run, so this is the yard's identity, not its form at the time.

**Run-to-run noise.** The same recipe scored 0.3593 here and in batch 12 (3,163 rounds) but 0.3579 in batch 13 (4,372
rounds): GitHub's runners differ and LightGBM's multithreaded fits were not deterministic. The day-level bootstrap does
not see that, so gains near 0.001-0.002 (the BSP rating, seeds, the other tables) are replicated in batch 15 with every
fit deterministic on four threads. The large gains (the race as a book, 0.024; the figs table, 0.029) are far beyond it.

## 32. The BFSP plan, batch 15: the replication and the best recipe (greyhound-fastloop.yml run 42824328816, 10 Nov 2026)

Every fit deterministic on four threads; the two wrong fields dropped. Paired against share08_figs (0.3598 here):

| Experiment | RMSE log(BSP) | vs share08_figs | z | Log-loss | vs share08_figs | z |
|---|---|---|---|---|---|---|
| share08_figs | 0.3598 | - | - | 0.43836 | - | - |
| + the Betfair-SP rating | 0.3586 | -0.0013 (-0.0019 to -0.0007) | -3.4 | 0.43816 | -0.00020 | -1.4 |
| three seeds | 0.3553 | -0.0045 (-0.0049 to -0.0041) | -19.2 | 0.43800 | -0.00036 | -4.3 |
| + every other metric table | 0.3561 | -0.0037 (-0.0044 to -0.0031) | -9.2 | 0.43809 | -0.00027 | -1.6 |
| **share08_best: all of these together** | **0.3510** | **-0.0088 (-0.0094 to -0.0083)** | **-25.6** | **0.43777** | **-0.00059 (-0.00084 to -0.00034)** | **-3.9** |
| share08_best + per-track stretch (same fit) | 0.3448 | -0.0061 more | | 0.43795 | +0.00017 | |

All three small gains replicate (the BSP rating only just). Together they add up.

**Where the plan's first day leaves the BFSP forecast** (the same test throughout, 106,719 runners):

| Step | RMSE log(BSP) | Within-race spread explained |
|---|---|---|
| Knowing only each race's average | 0.7649 | 0% |
| The live recipe as served (per-track stretch; batch 11) | 0.4017 | 75.1% before the stretch |
| The race fitted as a book (batch 11) | 0.3849 | 77.8% |
| + the figs table (batch 12) | 0.3593 | 80.6% |
| + the BSP rating, every other table, three seeds (batch 15) | 0.3510 | 81.5% |
| + per-track stretch (batch 15) | **0.3448** | |

From 0.4017 to 0.3448: 14% less error in log(BSP), and a better winner's log-loss at every step bar the stretch.

What the best recipe relies on (shuffled within the race): the figs table +0.339 (31 columns), base +0.094, parity
+0.078, library +0.046, track-normalised times +0.043. Top features by mean absolute SHAP value: `fg_bmr_vs_field`
0.186 (the Betfair-SP rating against the field), `tn_var_last` 0.092, `lb_cv_gsr_ewm_z` 0.068, `fg_mr_vs_field` 0.053.

Still compressed: short prices +0.20 in log, outsiders -0.40. Debutants unchanged (0.70).

The forward test (`bfsp_forward.json`, from 25 Nov 2026) now carries `share08_best` exactly as here, beside the live
recipe and share08_figs, on days after 10 November only. Adoption into the live pricing waits on it and on the owner.

## 33. The BFSP plan, batch 16: the better price down the clock (greyhound-fastloop.yml run 42842099498, 10 Nov 2026)

Step 5 of the plan: does share08_best's pre-race price (one seed here: 0.3555 against the live recipe's 0.4120 on the
June-November test, z -54.1; log-loss -0.00332, z -10.7) sharpen the forecasts nearer the off? Each price fed into the
closing-price study (`research/greyhound/bfsp_close.py`, recorded books re-timed, 22 scored days 14 Oct to 5 Nov,
walk-forward) and the limit-order study (`research/greyhound/limit_study.py`). share08_best's out-of-sample prices are
published to `greyhound/research/oos_prices_share_best`.

**The closing forecast, RMSE of log(BSP)** (the best model at each mark, pooled trees; the market mid beside it):

| Mark | Races | The mid | With the live price | With share08_best's price | Change |
|---|---|---|---|---|---|
| First traded | 2,685 | 0.6286 | 0.2852 | 0.2648 | -0.0204 |
| 5 minutes out | 1,792 | 0.7048 | 0.3214 | 0.2926 | -0.0288 |
| 3 minutes out | 1,869 | 0.3388 | 0.2155 | 0.2092 | -0.0063 |
| 1 minute out | 1,807 | 0.1566 | 0.1435 | 0.1434 | -0.0001 |

The better pre-race price carries through to 3 minutes out and is gone by the last minute, where the book knows what
we know. Our price is the model's largest input at first traded (59% of the boosted model's gain, `log_model_vs_mid`).
The two runs are not paired here, so no interval is given for the change.

**The early lay's rule** (lay the runners forecast to drift at 80% of the forecast SP, first traded book): the
forecast refitted on each price, development days (15):

| Exit | With the live price | With share08_best's price |
|---|---|---|
| Greened up at the last book | +1.49% a unit (90% 1.24 to 1.77), CLV +7.32% | +1.86% (1.63 to 2.11), CLV +10.03% |
| Closed at the SP | +1.88% (1.14 to 2.64) | +2.31% (1.62 to 3.03) |

2,536 and 2,453 matched lays, on paper with the study's fill rule. The better price makes the early lay's forecast
better: the lays beat the SP by 10.0% against 7.3%. The live early lay and its forward-test gate are unchanged; this
is a reading for the owner, who decides whether the early lay should move to the new price once the BFSP forward
test (`bfsp_forward.json`) has run.

## 34. The BFSP plan, steps 2.2-2.6: the form, draw and bend tables (greyhound-pit.yml runs 42842889301, 42848089525)

Three new point-in-time tables in the metrics database (`greyhound/pit/`), each passing the leak test (the last day's
results rewritten move no row: `tests/test_greyhound_pit.py`) and a mechanics test on planted data. 3,966,248 runs,
6 Jan 2014 to 9 Nov 2026. Every constant is fitted on the days before 2018 only.

**form (`fm_`, `greyhound/pit/form.py`)**:
- *Fitted decay and shrinkage (2.6)*: each figure's level (`fm_tot`, `fm_sec`, `fm_run`) on the half-life and prior
  weight that best predict the next figure (mean squared error, before 2018), in place of figs' guessed 90 days and
  2 runs. The first build chose 30 days for the whole-race and run-in figures, the grid's edge; the grid was widened
  (7-365 days x 0.5-8 runs) and rebuilt. Rebuilt: whole race 21 days / 1 run (MSE 14.23 against 14.63 at figs'
  90 days / 2 runs), sectional 60 / 1, run-in 21 / 1. Form is much shorter-lived than the old constants assumed.
- *Trend and age (2.2)*: a local-linear-trend Kalman filter on the whole-race figure (level and slope), the age curve
  as the slope's prior, readings beyond 3 standard deviations Huber-weighted, trials and troubled runs at double noise.
  Fitted: level drift 0.05 a day, slope drift 1e-7 (the first build's 1e-6 was the old edge; now inside), noise 12.06
  (the lowest of the three noise shares tried: an edge, left for the backlog). The age curve (figure lengths a month,
  dogs): +3.0 at 12 months, +1.7 at 18, -0.3 at 24, -0.6 at 36, -1.1 at 72; bitches +2.8, +1.6, +0.1, -0.5, -0.7.
  Columns `fm_level`, `fm_slope`, `fm_sd`, `fm_age_drift` and the two against the field; 97.7% covered.
- *The market's memory (2.5)*: each race's innovation of the market rating (`fg_mr`: the observed log share less
  the rating before it), decayed over 60 days: `fm_mr_innov`, `fm_mr_innov_n` (95.5% covered).

**draw (`dr_`, `greyhound/pit/draw.py`, step 2.3)**: each trap's bias at each track and distance (1,184 of them) as a
Kalman state over meeting days, on two readings: its winners less the SP's chances, and its first-bend leads less
1 / field. Rebuilt on a grid from 0 to 1e-4: the winners' state is static (q 0, the best one-step likelihood; the
market has no drifting trap bias to miss) and the leads' state drifts slowly (q 1e-6). Plus the dog's early pace
against its field and the product with the trap's lead bias (`dr_x_pace`, 85.6% covered).

**bend (`bd_`, `greyhound/pit/bend.py`, step 2.4)**: in place of the simulator's guessed settings, a conditional logit
on who leads at the first bend (early pace against the field and its spread, lead and break rates, trap, the
neighbours' pace) and a second on the winner given the bend utility and the finishing figures, both refitted each year
on earlier years (at most 50,000 races). The leading coefficients are stable from year to year (early pace against the
field about 0.21, lead rate 0.28, break rate 0.25, pace rank -0.28 on standardised inputs). The expected bend position
is Plackett-Luce on the bend utilities (100 draws). 92% covered.

## 35. The BFSP plan, batch 17: the new tables and the neural challenger (greyhound-fastloop.yml run 42847906843)

Registered before its scores (`research/greyhound/experiments/batch17_tables_nn.json`); baseline `best1`, share08_best
at one seed, deterministic fits; test 1 Jun to 5 Nov 2026 (106,719 runners); paired by day, the bar 3 standard errors.

| Experiment | RMSE log(BSP) | vs best1 (90%) | z | Log-loss vs best1 | z | Passes |
|---|---|---|---|---|---|---|
| best1 | 0.3555 | - | - | 0.43819 | - | - |
| + form | 0.3546 | -0.0009 (-0.0016 to -0.0002) | -2.0 | -0.00012 | -0.8 | no |
| + form without the innovations | 0.3543 | -0.0012 (-0.0018 to -0.0006) | -3.2 | -0.00020 | -1.3 | yes |
| + draw | 0.3542 | -0.0013 (-0.0020 to -0.0006) | -3.1 | -0.00024 | -1.4 | yes |
| + bend | 0.3562 | +0.0007 (+0.0001 to +0.0014) | +1.9 | -0.00037 | -2.6 | no (log-loss better) |
| + all three | 0.3532 | -0.0023 (-0.0029 to -0.0016) | -5.4 | -0.00033 | -2.2 | yes |
| neural set model alone (`nn_share`) | 0.3570 | +0.0015 (+0.0004 to +0.0026) | +2.3 | +0.00014 | +0.6 | no |
| trees + network stacked (`stack_share`) | **0.3442** | **-0.0113 (-0.0119 to -0.0106)** | **-28.5** | -0.00041 | -3.7 | **yes** |

- The three tables each add a little and more together (-0.0023). The market's memory alone does not pay its way
  (form with it -0.0009, without -0.0012), and the fitted bend improves the win probabilities (log-loss z -2.6) but
  not the price. The form and draw tables in this batch may be the first build or the rebuild: the rebuild finished
  while the batch's jobs were loading. Batch 18 reads the rebuild only.
- **The neural model (step 4)**: a DeepSets network over the field (`greyhound/nn.py`: each runner's 520 features
  rank-gauss transformed through a 128-64 MLP, the field's mean and maximum joined back, the race softmax fitted to the
  SP book's shares) trains in 74 seconds (17 epochs, early-stopped) and alone is nearly as good as 4,065 boosted
  rounds (0.3570 against 0.3555). Blended with the trees (weights fitted on the early-stopping rows: trees 0.50,
  network 0.54), the error falls by 0.0113, five times the three tables' gain: the two models are wrong in different
  places. It is the largest single step since the share objective (batch 11).
- Batch 18 confirms the passes together at three seeds, with three averaged networks (`nn_seeds`, new) and the
  per-track stretch.

## 36. The BFSP plan, batch 18: the winners confirmed at three seeds (greyhound-fastloop.yml run 42853398485)

Registered after batch 17 and before its own scores (`research/greyhound/experiments/batch18_confirm.json`), on the
rebuilt form and draw tables. Baseline `best3`: share08_best exactly (three seeds). Test 1 Jun to 5 Nov 2026,
106,719 runners, paired by day.

| Experiment | RMSE log(BSP) | vs best3 (90%) | z | Log-loss | vs best3 | z | + per-track stretch |
|---|---|---|---|---|---|---|---|
| best3 | 0.3510 | - | - | 0.43777 | - | - | 0.3448 |
| best3 + form, draw, bend | 0.3497 | -0.0013 (-0.0017 to -0.0009) | -5.5 | 0.43754 | -0.00024 | -2.3 | 0.3435 |
| three neural set models alone (nn3) | 0.3514 | +0.0004 (-0.0006 to +0.0014) | +0.6 | 0.43803 | +0.00026 | +1.4 | 0.3463 |
| trees + three networks (stack3) | 0.3420 | -0.0090 (-0.0096 to -0.0084) | -25.0 | 0.43759 | -0.00018 | -1.9 | 0.3389 |
| **stack + form, draw, bend (stack3_all3)** | **0.3396** | **-0.0114 (-0.0121 to -0.0107)** | **-26.8** | **0.43732** | **-0.00045** | **-3.5** | **0.3366** |

- Every addition passes and they add up: the tables -0.0013, the stack -0.0090, both -0.0114. The best, with the
  per-track stretch, is 0.3366 against the live recipe's 0.4017 as served (section 29): 16% less error.
- Three networks averaged (8 minutes in all) are as good as three seeds of 4,000 boosted rounds (43 minutes): 0.3514
  against 0.3510. The stack's weights stay near even (trees 0.49, networks 0.54).
- The stretch still lowers the RMSE (by 0.0030 on the stack, half what it does for the trees alone: the stack is
  less compressed) and still costs a little log-loss (+0.00011): it is for the price, not the win probability.
- **Where the error moved** (best3 -> stack3_all3): favourites under 2.0 0.3036 -> 0.2877 (bias +0.203 -> +0.186);
  outsiders 15.0 and over 0.5889 -> 0.5564 (bias -0.399 -> -0.342); seasoned dogs (20+ runs) 0.3367 -> 0.3240;
  debutants 0.6995 -> 0.7042, no better. The compression is smaller but not gone; the debutants are untouched by
  every step and are the clearest next target.
- **The forward test** (`research/greyhound/experiments/bfsp_forward_stack.json`, registered 10 Nov before any of its
  days): stack3_all3 fitted on the days before 11 Nov and scored on the days from 11 Nov, against live08 and beside
  share08_best, from 25 Nov. Its fit window rolls forward at the confirmed 29 months (from 11 Jun 2024) because
  batch 18's fit took 90 minutes and the forward fit on the default window would pass the job's 100-minute limit; a
  1,650-second cap on each tree seed is a safety stop, recorded if it binds.

## 37. The live greyhound price moves to the new model (10 Nov 2026)

The owner, 10 Nov 2026: "move the live greyhound pricing to the new model"; asked whether the early lay should keep the
old prices until its gate, the owner chose "switch everything now". Merged in PR 298.

- **The model** (`greyhound/stack_model.py`): batch 18's stack3_all3 (section 36). It prices the rows the fast loop
  scored the same (`tests/test_greyhound_stack_model.py`).
- **The card** (`greyhound/live.py card_tables`): the metrics tables are built from 2014 with the day's card as their
  last day. Every one of the ten tables gives a card row exactly the features its run gets once the result is in
  (`tests/test_greyhound_pit.py::test_a_card_gets_the_features_its_run_had`), and the card's price equals the price
  the nightly tables give (`tests/test_greyhound_live_stack.py`). Races under four runners are not priced (the model
  never fits them). The running table has its own concurrency group. **The first live price** (greyhound-live.yml run 42892339309, 10 Nov 20:08 UTC): 638 runners in 115 markets, every race priced, 98.6% of the dogs matched to their history; it took 70 minutes, 34 of them building the tables with the card, so the hourly price runs back to back (a run every 70 minutes or so, the first of the day ready about 08:30 UTC). Next: keep the history's table states from the nightly build and add only the card's day, which should bring a price back under 30 minutes.
- **The first fit** (greyhound-live.yml run 42875615352, 10 Nov, 91 minutes): 640,935 runners in 116,251 races from
  10 Jun 2024 to 9 Nov 2026; tree seeds stopped early at 4,512, 3,515 and 4,063 rounds; networks 15, 19 and 15
  epochs; stack weights trees 0.56, networks 0.46; SP book 1.0015; stretch b 1.037.
- **The early lay** reads the new prices and its forecast is fitted on the new model's out-of-sample prices of the
  recorded days (fast-loop batch 19, run 42872734443: the stack fitted on the 29 months before 6 Oct, 6 Oct to 5 Nov
  priced, RMSE of log(BSP) 0.3351, published to `greyhound/live/oos_prices_stack_all3`, 31 days).
- **Not moved:** the 5 Oct forward test's frozen model and the registered BFSP forward tests (`bfsp_forward.json`,
  `bfsp_forward_stack.json`) keep their own fits. The early lay's forward test was registered on the old prices; from
  11 Nov its days are priced by the new model, so its gate reads a mix (the owner's choice).

## 38. The strategy review on the new model (fast-loop batches 20 and 21, runs 42888391928 and 42892318999)

The owner, 10 Nov 2026: "Do a full review, open minded, on profitable trading and win betting or lay betting
strategies. Based on the new model." Every rule fixed before its scores (`research/greyhound/strategy_review.py`,
`research/greyhound/experiments/batch20_strategy_review.json`, `batch21_review_control.json`). The prices: batch 19's
saved out-of-sample prices, fitted before 1 Jun 2026 (the new model, and the old live recipe beside it). **Price
files** (Betfair's greyhound files: BSP, morning WAP and volume, place SP): 106,999 runners in 19,543 races joined,
development 1 Jun to 31 Aug, holdout 1 Sep to 5 Nov 2026. **Recorded books** (6 Oct to 5 Nov, development 15 days,
holdout 7): the limit-order and trade-out studies. A pass: development above zero and the holdout's 90% interval
(bootstrap over days) above zero; commission 2%.

**What the new model knows.** Its win chance adds nothing to the Betfair SP: Benter's blend weights the model 0.035
against the BSP's 0.95, and its log-loss is 0.43791 against the BSP's 0.42853. It does forecast the SP: on the 12,288
runners with a morning price, the model's RMSE of log(SP) is 0.3184 against the morning WAP's 0.4183, and on the
holdout the two together reach 0.2304 against the morning price alone's 0.2811.

| Family | Rules | Passing | What it says | Source |
|---|---|---|---|---|
| Back at the SP on the model's value (limit-on-close) | 10 | 0 | every holdout return negative (-2.9% to -7.6%) | batch 20, stack_rev |
| Lay at the SP on the model's value | 10 | 0 | -1.1% to +2.5%, no lower bound above zero | same |
| Back or lay at the SP on a BSP + model blend | 20 | 0 | too few bets: the blend is the BSP | same |
| Place SP, the model through Harville | 6 | 0 | -2.2% to -5.1% on the holdout | same |
| Morning move: back where the forecast is below the morning WAP | 48 | 0 | holdout -21.8% to +14.7%, none passing (a back early pays the drift) | same |
| **Morning move: lay where the forecast is above the morning WAP** | 48 | 48 | +6% to +13% greened at the SP; **but the no-model control (lay every runner with a morning price) makes +7.7% (90% 6.2 to 9.5) on its own**: 92% of those runners' SPs end above their morning WAP (mean log(SP / morning) 0.267). Over the control the model adds +1.3% to +5.8% a unit on the holdout (the old model +1.0% to +6.0%), 8 rules with the lift's lower bound above zero | batch 21 |
| Pre-play move | 96 | 0 | no pre-play WAP in the 2026 files: no bets | batch 20 |
| Limit orders on the recorded books (the 360-rule grid) | 360 | 11 | about 18 expected by chance; the early lay's own rule below | batch 20, stack_lim |
| Trade-out (take the price on offer, close at the SP) | 52 read on the holdout | 2 | one back rule of 61 trades (+5.3%, 1.4 to 8.9) and one lay at +0.6%: chance-level | batch 20, stack_out |

**The early lay's rule** (first traded, lay at 80% of the forecast SP where the forecast drifts, traded fill):

| Price | Development, greened at the last book | Development, at the SP | Holdout, last book | Holdout, at the SP | CLV (dev) |
|---|---|---|---|---|---|
| The old live recipe | +1.49% | +1.88% | +1.49% | +1.42% | +7.32% |
| The new model, fitted before 1 Jun | +1.96% (1.71 to 2.24) | +2.78% (2.05 to 3.55) | +1.60% | +1.82% | +10.75% |
| The new model, fitted before 6 Oct (the live inputs now) | +1.94% (1.68 to 2.24) | +2.74% (1.99 to 3.52) | +1.67% | +2.00% | +10.81% |

**The verdict.**
1. There is no win-betting edge at the SP and no place edge: the SP is efficient against our pre-race price, as
   in the edge search's families 4 and 5, with a better model.
2. The money in greyhound prices is the **drift from the early market to the SP**: early prices (the morning WAP,
   the first traded book) are shorter than the SP for 66% to 94% of runners (limit study section 1; batch 21). Laying
   early and closing at the SP earns that drift whatever the model says; the model adds a few per cent on top by
   choosing the runners that drift most. Backing early loses for the same reason.
3. That edge is a **fill question**, not a forecasting one: the morning WAP is a price that traded, and a lay there
   is a maker's order that has to be in the queue when a backer takes it. At 1 and 2 ticks worse the control still
   makes +6.8% and +6.2%, and with a GBP20 morning-volume floor +5.6% (5.3 to 5.8); the edge search's family 8b showed
   how far a fill assumption can mislead. Only a forward test on the live-key books, with our own orders' fills, can
   say how much of it we can take.
4. The early lay is the executable form of this drift on the recorded books; the new price lifts its CLV from 7.3% to
   10.8% and its returns by about 0.2 to 0.6 points a unit. It stays in its forward test (gate from about 24 Nov).

**Recommended (the owner's decision; nothing here bets):** a paper forward test of the morning lay on the live-key
books (`greyhound/book_record.py`): rest a lay at the morning book's best back price for runners whose forecast SP is
at least 10% above the morning price, close at the SP, fills read from Betfair's own traded volume at our price. Its
rule and gate fixed before its first day, as the early lay's were.

## 39. Back strategies: back and trade out at the SP, or back to win (fast-loop batch 22, run 42906178212)

The owner, 10 Nov 2026: "I want to back. Either back and trade out at BFSP, or back just to win. Research
strategies". The back study (`research/greyhound/back_study.py`, `batch22_back_study.json`, registered before its
scores) reads every back rule on the recorded books (6 Oct to 5 Nov; scored 14 Oct to 5 Nov: development 15 days,
holdout 7) on both periods alike. The orders are: take the best back price; join the backers' queue; rest 1, 3 or 5
ticks above the best back price; or rest at the forecast SP plus 0, 5, 10 or 20%. They are placed at the first traded
book, 5 and 3 minutes out, through ten gates (the model's favourite and the model's value among them), filled
'traded' or 'strict', and ended both ways the owner named: **traded out at the SP** and **held to win**. 3,054 rules
on each price; about 153 would pass by chance.

**Backing on its own loses, and loses a lot.** With no model, taking the best back price at the first traded book
and holding it loses 22% on the holdout (90% -23.2 to -20.9; traded out at the SP: -22.2%); 5 minutes out, -27%;
3 minutes out, -9.5% held. Joining the queue loses 4 to 6% traded out. The early book is short (section 38): a back
there buys a price the market will not pay at the off.

**Back to win: no rule.** 509 hold-to-result rules on the new model's prices: 4 pass (fewer than chance), none
survives a 10% false discovery rate; the passes are long-priced dogs with intervals from +1% to +93%. With section
38's finding that backing at the SP on the model's value loses (-2.9% to -7.6%), there is no back-to-win strategy
here.

**Back and trade out at the SP: one family, consistent.** Rest a back at the first traded book on the favourite
(the market's or the model's) at the forecast SP plus 20%; if a later trade goes through it (strict fill), close it at
the SP (the back's winnings laid at the SP: the profit P/SP - 1 a unit whatever wins).

| Price (our forecast's input) | Gate | Development (90%) | Holdout (90%) | Holdout trades (a day) | Survives FDR 10% |
|---|---|---|---|---|---|
| New model, fitted before 6 Oct (the live inputs) | market favourite | +6.30% (3.14 to 9.40) | **+10.50% (5.38 to 14.37)** | 157 (22) | yes |
| same | model's favourite | +8.34% (6.59 to 9.92) | +9.20% (3.95 to 14.11) | 169 (24) | yes |
| New model, fitted before 1 Jun | market favourite | +6.65% | +10.81% (5.77 to 14.82) | 165 (24) | yes |
| Old live recipe | market favourite | +2.99% | +7.51% (1.40 to 12.07) | 165 (24) | no |

- 27% of the orders were filled on the development days and 19% on the holdout. The matched backs beat the SP by
  3.5% and 4.8%; the unmatched would have beaten it by 28% and 25% (they never got there: the adverse selection
  is real but the matched still pay). Median price 4.2-4.3.
- The same entries greened in the last book make +4.7% / +6.2%; held to the result +2.5% / +17.5% (90% +0.9 to
  +36.3: positive, too noisy to rely on). Take-profit exits lose: the move to the SP is what pays, not a quick tick.
- The 10% margin version (+3.0% holdout, 1.8 to 4.1, 317 trades) and short-priced dogs (+9.2%) say the same thing
  more weakly. The new model's price is what makes it survive the false discovery rate; on the old price it does not.

**Caveats:** 22 scored days, 7 in the holdout; the recorded books are about 80 s stale (re-timed); the strict fill
needs a trade beyond our price but does not model the queue; stakes are to win GBP100 a dog. It is a candidate, not a
proven edge.

**Registered today, before any of its days** (`reports/preregistration_greyhound_fav_back.md`): the favourite back at
the forecast plus 20%, closed at the SP, scored on the days from 11 Nov 2026 with its gate fixed; on paper. Nothing
bets until the owner decides.

## 40. The favourite back on paper (11 Nov 2026)

The owner, 10 Nov 2026: "Yes build it". `greyhound/fav_back.py` runs section 39's rule live on paper in
paper-models.yml, beside the early lay, from the next run (05:45 UTC, 11 Nov). At each race's first traded book
(every runner traded, our prices on the field) it backs the market favourite at the forecast SP x 1.20 on the
ladder, staked to win GBP100. The forecast is the early lay's own: `laytest.live_fit` on the stack's prices. On the
live-key books it logs:

- **taken:** the best back price already reaches the limit;
- **strict** (the registered fill): a later trade beyond the limit;
- **through:** the best back price reaches the limit.

At the off a filled back is closed at the SP on paper, and an unfilled one lapses. `--settle` (each morning in the same job, the last 3 days)
reads the BSP and the winner from the settled books and writes the SP close and the back to win, net of 2%, to
`sources/greyhound/fav_back/paper/<day>/settled.csv` with a summary; the running table carries its section.

**Paper by construction:** the module has no call that sends or cancels an order. `tests/test_greyhound_fav_back.py`
and `tests/test_workflow_guards.py` fail if one is added, or if the job ever gives it `--live`. The registered gate
is unchanged: it is the study's procedure on the recorded books (the 2 Dec check-in). This trader is its execution
shadow on the live-key books, read beside it.

## 41. Back to the fundamental model: the expected time (11 Nov 2026)

racing² - greyhound. The owner, 11 Nov: "let's go back to the fundamental model. Can we improve it? Expected Time -
review all features that go into this. Are they engineered correctly? Can we create a specific Expected Time model
per dog per race... Research leading greyhound racing experts in the world. How do they handicap and rate races?"

### 41.1 The review: what the time features do now, and what is wrong

Read from the code (file and line in each case); nothing here is a score.

| Family | What it is | Faults found |
|---|---|---|
| Engine figures `gsr`, `esr`, `fsr` (`greyhound/metrics.py` `_per_run`, lines 156-189) | time against the all-history mean of winners at the track and trip, a meeting variant the median of the night's winners | trials are in the standard, the variant and the figures (the comment at line 183 says they are not); the variant is unshrunk, even from one winner; the run home is charged the whole going allowance and the sectional none; one standard for all history, so a re-laid track drifts the figure for good; hurdles share the flat standard |
| Track-normalised times `tn_` (`greyhound/times.py`) | rolling medians of winners over 28, 91 and 365 days, a shrunk variant | the variant is measured against the all-history standard and applied to the rolling one, so a track's drift is counted twice; a standard can rest on one winner (`min_periods=1`); trials in |
| Expected time `et_` (`greyhound/etime.py`) | the dog's time as a fraction of the standard: last, mean of 3, weighted 6, best 6, a career mean shrunk to the grade | the career mean has no decay (a puppy run weighs as last week's); "the same fraction at any trip" is assumed, not fitted; no trap, age, days off, weight or trouble term; trials dropped, so a debutant with three trials reads only its grade |
| Corrected figures `fg_` (`greyhound/pit/figs.py`) | the best of the four: own standard and own shrunk variant a figure, 90-day decay, shrunk to the grade's par | the variant still rests on the 10 to 14 winners of the night, in seconds over every trip; trials and troubled runs at half weight with no offset; hurdles and handicaps mixed in; no dog by track or dog by trip term |
| Trend and age `fm_` (`greyhound/pit/form.py`) | a local-trend Kalman filter on the whole-race figure with an age drift | the age curve is the unweighted mean of change over gap, which the 3 to 7 day gaps dominate; a debutant has no level |
| Kalman levels `kf_` (`greyhound/pit/ability.py`) | a local level on the engine's figures | inherits the engine's faults; days off enter the spread only, never the mean |

In every family: the standard is made of winners' times with no link between tracks (a dog's figure at one track is
assumed comparable with another's elsewhere), GBGB's `going` allowance is read by no time feature, handicap races
(staggered starts) are never set apart, and **nothing models the mean effect on the time** of the trap, the dog's age,
days off, a change of trip, a first run at a track, or its weight. Not checked on data: whether a loser's calculated
time is its own clock or the winner's plus lengths at 0.08 s (GBGB rule 139 says the latter).

### 41.2 How the experts rate a race

Web research of 11 Nov 2026; each line carries its source. Where no source was found it says so.

| Who | Method | What it means for a model |
|---|---|---|
| Timeform (UK) | each run rated from its calculated time against an expected time for the field, corrected for trouble, on a 0-140 scale fixed a track and trip; the expected rating the mean of the last 8 runs over the same number of bends; a going allowance of their own a race, scaled to the distance and adjusted for early or late in the meeting; the sectional rated apart on the same scale ([Timeform](https://www.timeform.com/GREYHOUND-RACING/beginners-guide/betting/ratings-and-sectionals-explained-1382020)) | an expected time a dog a race; a variant from the whole field against expectation, in proportion to the trip; trouble priced; early pace its own rating |
| GBGB | calculated time: the winner's time with the going allowance, the others by lengths at 0.08 s; handicaps 0.08 s a metre ([rule 139](https://rules.gbgb.org.uk/section-7-trials-meetings-and-race-meetings/rule-139-beaten-distance-calculated-time)); the allowance is the racing manager's ([rule 151](https://rules.gbgb.org.uk/section-7-trials-meetings-and-race-meetings/rule-151-records-of-trials-and-races-going-allowances/)); seeding as railer, middle or wide ([rule 78](https://rules.gbgb.org.uk/section-5-organisation-of-races-and-trials/rule-78-wide-middle-and-railer-definitions/)) | handicaps need their own handling; the official going is one man's estimate, so estimate our own |
| Track statisticians | going allowances differ by trip at one meeting (an example quoted: 15, 40, 55 and 80 hundredths slow for 2, 4, 6 and 8 bends), and a change of traps or timing moves a standard ([Greyhound Stats UK](https://greyhoundstats.co.uk/track_comparison_all.php)) | a variant in percent of the time, not in seconds; a standard that moves with the track |
| Form writers | bitches: at least 21 days off after a season, usually 8 to 10 weeks, said to peak 14 to 16 weeks after it and to come back around the fourth or fifth run ([Greyhound News UK](https://greyhoundnewsuk.com/article/season-dates-a-punters-point-of-view)); age: puppies under 24 months improving, veterans over 48 declining, peak commonly put at 30 to 36 months ([Towcester](https://towcester-racecourse.co.uk/?p=32841)) - practitioners' views, no study behind them | days off and runs since a layoff, by sex; an age curve by sex |
| Australia | box (trap) statistics a track ([GRV](https://www.grv.org.au/news/2020/10/06/four-wave-boxing-method-in-numbers/)); how a dog leaves the boxes and its running line against its box and its neighbours ([GRV Watchdog](https://www.grv.org.au/news/2020/12/22/race-patterns-revealed-giving-punters-an-inside-edge/)) | the trap's effect a track and trip; early pace against the dogs drawn either side |
| Academic | Chen 1994 and Schumaker 2008 used ten expert variables (fastest time, win and place rates over 7 races, break and finish averages, mean times over 7 and 3 races, grade and its moves); Lyons 2016 (10,986 races at Shelbourne Park) found age, weight, mean time and sectional over 5 runs, mean grade, break and bend positions, trap and field size; its models picked 18 to 19% winners against the track expert's 23.7% ([Schumaker's review](https://www.robschumaker.com/publications/JITIM%20-%20The%20Complete%20Effect%20of%20Race%20History%20on%20Prediction.pdf), [Lyons](https://norma.ncirl.ie/2527/1/alvalyons.pdf)) | the same list the experts give; short windows of 3 to 8 runs |

No published method was found for the Racing Post's greyhound ratings, for the size of Timeform's trouble
adjustments, or for any numeric adjustment for trap, age, layoff or a change of trip: those are fitted here, not
taken from a source. The American "speed, class, early speed, post position" books were found only in forum posts.

What the experts agree on, in the order a handicapper works (our synthesis, not a sourced ranking): the going-adjusted
time at the track and trip; early pace; the trap against the dog's style and its neighbours' pace; trouble taken out
of past runs; the move in class; recent runs over old ones; the run home; age; a bitch's season; trap bias and weight.

### 41.3 The expected-time model (`greyhound/pit/xtime.py`, columns `xt_`)

One model of the time itself, a dog a race, fitted walking forward a day at a time:

    100 x ln(time) = standard(track, trip, hurdles) + variant(meeting)
                     + the dog's level + its preference (this track and trip; this distance band)
                     + trap(track, trip, trap) + grade(track, trip, grade)
                     + adjustments (trial, field size, age by sex, days off by sex, runs since a layoff by sex,
                       experience, first run at the track or trip, change of track, change of trip, last weight
                       against the dog's own mean)
                     + trouble(the run's comment codes) + noise

| The owner's ask | How it is met |
|---|---|
| priors | a dog with no run has the mean level of the dogs it is graded to meet, else of its grade there; the level is a Kalman filter whose run noise, daily drift and new-dog spread are fitted on the years before 2018 |
| track adjusted | a standard a track and trip that moves with the track, linked across tracks by the dogs that move (the level is in percent, so it carries); hurdles apart; handicap races read by nothing |
| going adjusted | our own meeting variant from every runner's error against its expected time, shrunk by the evidence, in percent so it scales with the trip (Timeform's method) |
| distance adjusted | the level carries in percent; a fitted effect of going up or down in trip; the dog's own preference for the trip and for the distance band |
| age | an effect every 3 months of age from 12 to 66, dogs and bitches apart |
| recency, days off | the level's uncertainty grows a day off; a mean effect of days off in 10 bands, and of the first to fifth run back from 28 days off, by sex (the season, which GBGB's history does not date) |
| features | trap at the track and trip, the grade, field size, trial, first run at the track or trip, change of track, weight |
| trouble | each interference code (crowded, bumped, baulked, checked, hampered, stumbled) priced in the same regression, capped at 1.5% a run; a past run enters the level at what it would have run clear. Codes that say where the dog ran (led, ran on) are not priced: section 41.5 |

The three times (whole race, sectional, run home) are each modelled so. The experts' view is the race-relative
columns: lengths against the field on each time, the expected sectional against the dog one trap inside and one
outside, how clear of both, the expected leader's margin, and early pace less run home (front runner or closer).
The adjustments and code prices are refitted each year on the years before only; every column is from earlier days
(`tests/test_greyhound_xtime.py`: the last day's results move nothing, a card row gets what its run had, and a
planted trap effect, layoff effect, trouble cost and slow night are each found).

**Not in it yet:** the racing manager's seeding (railer, middle, wide: not in our GBGB fields), a within-meeting
drift of the going, the bitch's dated season (the day's cards carry it going forward), the predicted weigh-in.

### 41.4 The test (registered before its scores)

`research/greyhound/experiments/batch23_expected_time.json`: the live model's trees at one seed against the same
with the table added, with the older time families dropped (`et_`, `tn_`, `kf_`), and with the figs and form time
figures dropped too. The bar as before: 3 standard errors on the RMSE of log(BSP), the log-loss no worse beyond 1.
The table's own accuracy (the error of the expected time in lengths a year, out of sample by construction) is in
its build's meta.

### 41.5 The table on the real data (greyhound-pit.yml, 3,966,889 runs, 6 Jan 2014 to 10 Nov 2026)

**The first build failed its own check (run 43055884883).** The error of the expected whole-race time grew from 5.13
lengths in 2014 to 11.93 in 2026, and within a race the forecast was worse with the dog's level than without it
(3.72 against 3.15 lengths in 2026). Two faults, both fixed and each now under a test:

1. every comment code was priced, so "always led" took 3.9% off a fast run and "badly baulked 1st" added 4.3%:
   leading is what a fast run looks like, so the level never learnt the run. Only interference is priced now
   (crowded, bumped, baulked, checked, hampered, stumbled), never below 0 and 1.5% a run at most;
2. the standard was updated after the meeting variant, which hid every lasting error from it. It now reads the error
   before the variant.

**The third build (run 43059863822; the second, 43058158856, differs only in the filter's grid).** The error of the
forecast, in lengths, graded runs of dogs with a run behind them, each year priced only from earlier days:

| Time | Year | Runs | Error before the race | After the meeting variant | Within the race | Within the race, no dog term |
|---|---|---|---|---|---|---|
| Whole race | 2014 | 285,300 | 4.24 | 3.86 | 3.20 | 3.21 |
| Whole race | 2019 | 320,859 | 4.13 | 3.84 | 3.22 | 3.28 |
| Whole race | 2022 | 269,277 | 3.95 | 3.82 | 3.29 | 3.34 |
| Whole race | 2025 | 255,209 | 3.82 | 3.64 | 3.10 | 3.18 |
| Whole race | 2026 | 204,795 | 3.83 | 3.67 | 3.12 | 3.20 |
| Sectional | 2014 | 268,170 | 1.14 | 1.07 | 0.92 | 1.06 |
| Sectional | 2022 | 206,763 | 1.11 | 1.05 | 0.90 | 1.05 |
| Sectional | 2026 | 129,631 | 1.11 | 1.04 | 0.87 | 1.01 |
| Run home | 2014 | 266,449 | 4.11 | 3.49 | 2.90 | 3.01 |
| Run home | 2022 | 222,293 | 4.19 | 3.62 | 3.05 | 3.18 |
| Run home | 2026 | 137,855 | 4.08 | 3.57 | 2.97 | 3.10 |

The error no longer grows. The dog's level helps in every year, most on the sectional (14% within the race in 2026)
and least on the whole-race time (2%): a graded race is matched on ability, so most of what separates the runners'
times within it is the run itself. The filter's constants: whole race noise 1.6, drift 0.001 a day, new-dog spread
0.3 (inside the grid; the surface is flat, 0.8473 against 0.8478 for the next three).

**The fitted adjustments to the whole-race time** (percent of the time, the last yearly fit; 1% of a 29.5 s race is
about 3.7 lengths; below 0 is faster than the dog's level says):

| Factor | Effect |
|---|---|
| Age | fastest against its level at 18 to 24 months (dogs -0.44%, bitches -0.34%), level at about 39 months, +0.35% at 60 months, +0.43% (dogs) at 66 |
| Days off | -0.22% inside a week, -0.12% at 11 to 14 days, +0.03% at 22 to 35, +0.30% after 181 days |
| Bitches after a break | +0.21% after 36 to 60 days and +0.25% after 61 to 100, against +0.10% and +0.12% for dogs; the second run back +0.18% (dogs +0.07%), level by the fourth |
| Weight | more than 1 kg under its own mean +0.19%; 0.4 to 1 kg under +0.05%; over its mean, nothing |
| Trip | up in trip +0.12%, down -0.13% |
| Field | races of 2 to 4 runners 0.32% to 0.51% faster than a field of six |
| Experience | the first 9 runs about -0.2% (still improving on its level) |
| First run at the track | +0.05% |

The bitches' figures match the form writers' account of the season (slower on return, right by the fourth or fifth
run) without the season's date; the age curve puts the improving phase earlier than the practitioners' "peak at 30
to 36 months", because it is measured against the dog's own level, which is still catching up at 18 to 24 months.

### 41.6 Batch 23: the table on the live model's trees (greyhound-fastloop.yml run 43061572707)

Test 1 Jun to 5 Nov 2026, 106,719 runners, one seed, each against all1 (the live model's trees); z is the paired
difference over its bootstrap standard error by day; the registered bar is 3, with the log-loss no worse beyond 1.

| Experiment | Features | RMSE log(BSP) | With the per-track stretch | Against all1 (90%) | z | Log-loss | z |
|---|---|---|---|---|---|---|---|
| all1 (the live trees) | 541 | 0.3543 | 0.3490 | - | - | 0.43806 | - |
| all1_xtime (the table added) | 574 | 0.3465 | 0.3418 | -0.0078 (-0.0086 to -0.0070) | -16.4 | 0.43727 | -4.0 |
| all1_xtime_lean (et_, tn_, kf_ dropped) | 522 | 0.3519 | 0.3468 | -0.0024 (-0.0033 to -0.0016) | -4.6 | 0.43749 | -2.8 |
| all1_xtime_only (fg and fm time figures dropped too) | 494 | 0.3553 | 0.3506 | +0.0010 (+0.0001 to +0.0019) | +1.8 | 0.43799 | -0.3 |

**The table passes, added to what is there** (z -16.4). For scale, the form, draw and bend tables together were
worth -0.0023 on the same trees (batch 17). In all1_xtime the table is the second family the model leans on (the
RMSE rises 0.0742 when its columns are shuffled; the figs table, with the market ratings, 0.2879), and
`xt_tot_vs_field` (the expected whole-race time against the field) is the third feature by SHAP value, the expected
sectional against the dog drawn inside (`xt_sec_vs_in`) the seventh, today's adjustments (`xt_tot_adj`) and the last
run's surprise in the top 20. The gain is in every band of experience (dogs with 20 or more runs 0.3399 to 0.3314,
debutants 0.7056 to 0.6954) and at every track listed.

**It does not replace the older time features.** Dropping the engine's expected time, the track-normalised times and
the Kalman levels gives back two thirds of the gain; dropping the figs and form time figures as well loses all of
it. The faulty old figures still carry something the new one does not (the meeting variant of the last run,
`tn_var_last`, stays the second feature), so they stay until a later test says otherwise.

**Next (registered, `batch24_expected_time_stack.json`):** the same comparison in the live model itself, the stack
at three seeds. Nothing live has changed.

### 41.7 Batch 24: the table in the live model itself (greyhound-fastloop.yml run 43068025473)

The stack at three seeds (three seeds of trees, three neural set models, the stack's weights, the per-track
stretch), test 1 Jun to 5 Nov 2026, 106,719 runners.

| Experiment | RMSE log(BSP) | With the per-track stretch | Against the live model (90%) | z | Log-loss | z |
|---|---|---|---|---|---|---|
| stack3_all3 (the live model) | 0.3399 | 0.3368 | - | - | 0.43735 | - |
| stack3_all4 (with the expected-time table) | 0.3332 | 0.3305 | -0.0067 (-0.0072 to -0.0062) | -22.1 | 0.43686 | -4.2 |

**It passes** and is the candidate for the live price. **Against the market it is still behind**: on the 106,561
runners with a BSP the BSP's log-loss is 0.42859 and ours 0.43752 (0.43800 before); in a blend with the BSP our price
takes a weight of 0.040 (0.032 before) and the blend scores 0.42792 against the BSP's own 0.42784 on the second half.
The table closed 0.0005 of a 0.0094 gap. That gap, and the weight in the blend, are the scoreboard for "beating the
market" from here.

## 42. The day diagnostic, 11 Nov 2026 (greyhound-diagnostic.yml run 43074468127, read 18:06 UTC)

racing² - greyhound. The owner, 11 Nov: "do an exhaustive diagnostic on our greyhound results today. Do we have gaps
or issues with our model?" `research/greyhound/day_diagnostic.py`, read-only from S3: the day's predictions, the
settled books, the early lay's ledgers. The day was not over at the read (104 WIN races settled, 47 priced and still
to run).

**Coverage: no gap.** All 104 settled WIN races were priced, and every one of their 583 runners with an SP (the 104
settled markets the report lists as unpriced are the To Be Placed markets, which we do not price). The trader's
ledger has no gap over 12.6 minutes from 10:46 to 18:05 UTC and no last error.

**The price against the SP: inside the test's figure, with two known weaknesses.**

| Measure | Today (583 runners, 104 races) | The test (section 36) |
|---|---|---|
| RMSE of log(BSP), as served | 0.3093 | 0.3366 |
| RMSE of log(BSP), before the per-track stretch | 0.3147 | 0.3396 |
| Bias (above 0: priced too long) | -0.038 | - |
| Slope of log(BSP) on log(our price) within the race | 1.019 | - |
| Our favourite is the SP's favourite | 70.2% of races | - |
| Winners' log-loss: ours against the SP's | 1.567 against 1.513 | the SP better (section 38) |

- the ends of the book: dogs the SP put at 15 or more were priced 33% too short (bias -0.331, 80 runners, RMSE
  0.505), dogs under 3.0 about 15% too long (48 runners); between 3 and 8 the bias is under 6%.
  **Correction, 11 Nov evening:** that reading sorts the runners by the SP, the thing being forecast, and any
  forecast with error looks too flat when sorted by its target. Sorted by OUR price the bias is -0.035 (our price
  2 to 3, 47 runners), -0.037 (3 to 5), -0.040 (5 to 8), -0.013 (8 to 15) and -0.095 (15 or more, 72 runners), and
  the slope of log(SP) on log(our price) within the race is 1.019: the book is about 4% too short all over (its
  level), not flat at the ends. The ends are not a fault of the model's shape;
- Nottingham: RMSE 0.426 and bias -0.124 on 72 runners, 9 of the day's 20 worst misses; every other track between
  0.22 and 0.35. One day: to be read again on the nights that follow before it is called a fault.

**The early lay as traded: the forecast picks the drifters, and we are matched on the ones that do not drift.**

| | Lays | Liability | Mean log(SP / lay price) | Went out past our lay |
|---|---|---|---|---|
| Sent | 365 dogs in 102 races | GBP27,405 asked | +0.238 | - |
| Matched | 100 (27.4%) | GBP7,691 | +0.019 | 48.0% |
| Not matched | 265 | - | +0.321 | 96.2% |

Locked by the green-ups: GBP-42.70, -0.56% of the matched liability (97 greened, 3 held to the result under the
smallest SP back, 2 green-up retries). Closed at the SP instead the matched lays would have made GBP-59.05; had every
lay sent been filled at its price, GBP+1,469.70. From the change to GBP100 and no guard (13:46 UTC): 84 matched,
GBP7,383 liability, GBP-43.56.

The matched lays were priced 1.6% under the mid when sent, the unmatched 4.7% under (all lays 4.1%): we are filled
where the book is tight and already agrees with us, and left unfilled where the early book is wide and its mid is
below where the SP ends. The forecast's direction is right (the dogs it lays went out 24% on average); the rule as
tested took fills the live market does not give at those prices. That is an execution fault, not a pricing one.

**What the diagnostic could not read.** The same rule on paper beside the live orders (the paper ledger stopped at
10:42 UTC when the live run took over), so there is no like-for-like fill comparison today; the paper variants'
ledgers carry no fill rows; Betfair's own settled bets (the reconciliation runs the next morning).

## 43. The edge anatomy: can the greyhound edge be traded (11 Nov 2026)

racing² - greyhound. The owner, 11 Nov, after putting the early lay back on paper (18:16 UTC stop, 18:25 the job
restarted with `early_lay=paper`): "run thorough investigation, QA, cleaning. Exhaustive to identify how to make this
a profitable edge. Or other profitable trading strategies." `research/greyhound/edge_anatomy.py`, registered in the
ledger before its run; greyhound-edge-anatomy.yml runs 43076824352 and 43077986412 (the second fixes two descriptive
sections and adds 43.2's table; the grid is unchanged). Live-key books, GB WIN, 3 to 11 Nov 2026: 9 days, 1,017
races, about 5,700 runners a mark.

### 43.1 The market itself (QA)

| Seconds before the scheduled off | Median spread | Median matched in the race | Median money at the best lay / back price | Runners with a book under 15% wide |
|---|---|---|---|---|
| 600 | 341% | GBP6 | GBP2.47 / GBP2.35 | 0.9% |
| 300 | 204% | GBP219 | GBP2.21 / GBP3.69 | 26.2% |
| 180 | 6.6% (a tenth over 236%) | GBP1,290 | GBP4.57 / GBP5.08 | 70.9% |
| 120 | 4.7% | GBP2,669 | GBP5.90 / GBP7.36 | 91.0% |
| 60 | 3.6% | GBP5,218 | GBP9.90 / GBP12.28 | 97.4% |
| 15 | 3.2% | GBP9,171 | GBP11.73 / GBP15.58 | 98.0% |

The races go off a median 19 to 26 seconds after the scheduled time (a tenth by 38 to 64 seconds), so "15 seconds
before" is about 40 seconds before the traps open. The book does not exist five minutes out and is made in the last
three. The books are 0 to 3 seconds old at their mark, none crossed, 97.7% to 97.9% of runners have an SP, 91.4% to
91.7% a price from us (3 Nov had no predictions file).

### 43.2 Who knows more, and when

The error of log(price / SP) on the holdout days (9 to 11 Nov), on runners whose book is under 15% wide; the weight
on our price in the best blend with the book's mid is fitted on 3 to 8 Nov.

| Seconds before | Our price | The book's mid | The blend | Weight on our price |
|---|---|---|---|---|
| 300 | 0.263 | 0.161 | 0.156 | 0.124 |
| 180 | 0.308 | 0.148 | 0.149 | 0.058 |
| 120 | 0.311 | 0.134 | 0.134 | 0.042 |
| 60 | 0.320 | 0.124 | 0.124 | 0.022 |
| 15 | 0.323 | 0.106 | 0.105 | 0.011 |

**Once a real two-sided book exists it knows two to three times what we know, and our price adds nothing to it**
(a weight of 1% to 6%). Our price is the better one only where there is no book to trade against. Betfair's projected
SP (near) is worse than the mid at every mark (0.138 against 0.121 at 15 seconds).

### 43.3 Taking the price on offer, closed at the SP: 1,470 cells

A lay taken at the best price available to lay, or a back at the best price to back, for the money shown (GBP10 at
most), closed at the SP, 2% commission on a win; seven marks, no signal / our price / the projected SP near and far /
both, five margins, all prices and four bands.

| Taken with no signal | 120 s | 60 s | 30 s | 15 s |
|---|---|---|---|---|
| Lay, return a pound staked | -7.58% | -2.85% | -2.31% | -2.20% |
| Back | -2.38% | -1.76% | -2.00% | -1.96% |

Each with its 90% interval below zero and no day in profit in nine. With our price as the signal (margin 10%) the
lays lose 1.05% to 2.09% and the backs 1.18% to 1.87% at the same marks: the signal is worth about a point, the
spread and commission two to three. Of 754 cells with 100 bets, 21 had an interval above zero on the development days
(37.7 expected by chance); **none kept it on the holdout**, 3 were positive at all. The nearest thing to a signal is
Betfair's own projected SP: lays taken 10% under it made +1.64% at 60 seconds (144 bets, 7 days of 9 up, interval
-0.24 to 3.57) and +1.20% at 15 (124 bets): inside its noise, and worth pennies at the money on offer.

### 43.4 The live early lay's own orders against the book they went into

All three live days (3, 4 and 11 Nov), 717 lays, each matched to the book at most 15 seconds before it was sent.

| Where the lay sat | Lays | Matched | Locked | SP against our lay price, all | The same, matched only |
|---|---|---|---|---|---|
| Below the best lay offer on show (behind the queue) | 483 | 26.9% | GBP-23.60 | +0.234 | 0.000 |
| At the best offer (joins the queue) | 35 | 62.9% | GBP-13.81 | +0.124 | -0.007 |
| Inside the spread | 67 | 56.7% | GBP-1.95 | +0.197 | +0.071 |
| Crossing (taken at once) | 16 | 81.3% | GBP-4.70 | -0.023 | -0.083 |
| No book recorded within 15 s | 116 | 37.9% | GBP-32.55 | +0.232 | +0.018 |

| Day | Lays | Matched | Locked | SP against our price: matched | Unmatched |
|---|---|---|---|---|---|
| 3 Nov | 218 | 80 | GBP-19.35 | 0.000 | +0.358 |
| 4 Nov | 129 | 62 | GBP-23.56 | +0.001 | +0.305 |
| 11 Nov (to 18:28 UTC) | 370 | 105 | GBP-33.70 | +0.021 | +0.321 |

The same thing on every live day: the lays that match are the ones whose price does not move; the ones that would
have paid (a third of a log point) are never hit. Two thirds of the orders were sent into a book that was not yet
made (the offer to lay a full log point above our price, GBP2 to GBP3 on show). The tested rule's profit was the
fills it assumed there.

### 43.5 What it means

1. **The form model has no edge against the exchange at any time a trade can be had.** Twenty readings now say so
   (reports/greyhound_edge_search.md rows 1 to 19 and three live days). Better features move our error from 0.34
   toward 0.33; the book's is 0.11 to 0.15. No feature block closes that: the gap is money and information that
   arrive in the last three minutes.
2. **The size of the prize is small whatever the edge.** GBP9,171 is matched in the median race by 15 seconds out,
   about 110 to 150 GB races a day; the best price holds GBP10 to GBP20. Taking the whole top of the book on every
   runner at 60 seconds stakes about GBP4,700 a day a side at GBP10 a bet (GBP42,082 of lays and GBP45,701 of backs in
   9 days). A rule that picked a tenth of that with a true 2% would make about GBP10 a day.
3. **What is left on this exchange is making prices, not taking them**: the registered stream-lab trials (the resting
   test with queue-aware fills, the late family, the band test: rows 11 to 13), read once after their ten days. They
   are not looked at early.
4. **Where the model's knowledge is worth something is before the book exists**: hours ahead, against prices that
   can be taken then (bookmakers' early prices, no data held), or sold as prices and ratings; and on a market with
   the money to carry a stake (the horses, where the same expected-time method has not been tried; Australian
   greyhounds, where rows 6 and 7 left two candidates and we record no books).

## 44. The audit, the trials and the foundation (11 Nov 2026)

The owner, 11 Nov: "fix this ... fault fix: look for gaps and leakage in our model. Exhaustively improve our model.
Do not stop until we beat the market." An audit of the whole greyhound path (data, engine, tables, fit, evaluation,
serving) by eight reviewers, each finding checked by a second reader against the code and the GBGB runs held locally
(1 Jul 2025 to 5 Nov 2026, 461,799 rows), returned 60 findings. **None shows a race's own result reaching its
features.** What it found is a model reading a damaged picture of the sport: the trials missing, the class scale
wrong, the going variant measuring the card, and several columns that differ between training and the morning card.

### 44.1 The trials restored (greyhound/pit/trials.py; the expected-time table reads them)

GBGB serves a trial (classes T, T1 to T4) with no off time, and `data.clean` drops a row with no time: **every trial
was dropped before the engine saw it** (findings 1 and 46). What the code called a trial was the intertrack race
(IT), which is a race (327 of them in the local months, 93.9% of their runners with an SP). So a debutant came to
its first race with nothing behind it, although four in five had trialled.

- The trial rows are now read on their own channel (`trials.select`, 843,018 rows from 30 May 2014 to 10 Nov 2026,
  88,046 dogs; greyhound-pit.yml run 43098755104): a trials table (`tl_`, 24 columns: counts, days since, the
  trial figure against the graded standard, the sectional, solo or in company, the same track and trip, the
  weight, a level from the trials) and the expected-time table reads the trials as runs (flagged, with their own
  noise and their own trial and field-size adjustments: a trial runs 0.43% slower than a race for the same dog).
- 89.4% of race rows have a trial behind them; 24.5% a trial in the last 28 days; 9.0% come straight from one. Of
  89,238 first races, 80.3% follow a trial.
- A card debutant is matched to its trial rows, so it has its GBGB id, sire, dam, birth month, sex and trainer
  (finding 48: it had none).
- On the local runs (2026 runs with an SP, 65,489 trial runs read; scratch run probe_trial_placebo.py), the rank
  correlation of the expected time against the field with the race-centred log SP share, with two placebos - each
  trial given to another dog, and each trial moved a year later (it cannot be read before the dog's races):

| Races behind the dog | Runs | No trials | Trials read | Trials given to other dogs | Trials a year later |
|---|---|---|---|---|---|
| None | 3,895 | 0.046 | 0.554 | 0.054 | 0.049 |
| 1 to 2 | 7,669 | 0.494 | 0.620 | 0.351 | 0.508 |
| 3 or more | 197,643 | 0.557 | 0.597 | 0.484 | 0.568 |

  The gain is the dog's own trial form read before its races: a trial that is not the dog's, or comes too late,
  gives the debutant nothing (and a wrong dog's trial hurts the rest). The local store holds 16 months of history
  only.

### 44.2 Batch 25: the dyadic memory and the season cycle (run 43089770446) - not read as registered

The four arms ran to the end, but GitHub's artifact service failed from about 20:29 to 20:48 UTC and three of the
four result files were never stored. From the job logs and the one stored file (test 1 Jun to 10 Nov 2026, one seed):

| Arm | Features | RMSE log(BSP) | Log-loss |
|---|---|---|---|
| fix1 (the live trees with the expected-time table) | 574 | 0.3473 | 0.43705 |
| fix1_dyad | 582 | 0.3466 | 0.43694 |
| fix1_cycle | 588 | 0.3469 | 0.43681 |
| fix1_both | 596 | - | 0.43701 |

The paired reading could not be made (fix1's predictions were lost). The one pair that can be made: fix1_both
against batch 23's model on the same 106,719 runners, +0.0004 (z +1.0). Nothing passes. The fast loop now uploads
each arm up to three times, and both tables are scored again in batch 26.

### 44.3 The foundation: the audit's data and engine faults, fixed together

Each fix is set from a measurement on the GBGB runs held locally (1 Jul 2025 to 5 Nov 2026) and held by a test
(tests/test_greyhound_foundation.py). They change the engine's features, so they go in together: one feature-cache
rebuild, the metrics tables rebuilt beside the old ones (`greyhound/pit2`), one retrain.

| Fault (audit finding) | Measured | Fix |
|---|---|---|
| The meeting variant measured the class of the card (2) | Correlation with the card's mean grade 0.416 over 3,429 meetings; best and worst quarters of cards 1.95 lengths apart | Each winner read against the standard plus its class's par, the median shrunk: 0.015 and -0.03 lengths |
| The class scale (3, 53) | Winners against their track and trip's median, lengths: OR1 -8.5, OR2 -7.1, OR3 -5.4, IV -5.0, A1 -4.6, OR -4.4, A2 -3.3; B1 -4.5. OR1-3 were coded as A1-3, HP as the top grade, B two below A | OR1 -2, OR2 -1, OR3 0, OR and IV level with A1, B level with A; HP and IT off the ladder; a change of grade read on one ladder only |
| Intertrack races flagged as trials (6, 47) | 327 races, 93.9% of runners with an SP | A race: a target, priced live |
| Void races kept as runs (4, 50) | 207 races, every dog "placed", beaten 0 lengths | No run for any dog; a starter with no finishing position lost, position unknown |
| The short margins (55) | GBGB's clock: short head 0.01 s (4,638 races), head 0.02 s (3,208), neck 0.03 s (2,989); a neck was coded shorter than a head | 0.125, 0.25, 0.375 lengths |
| A missing distance summed as 0 (8, 54) | 4,210 runs took the lengths of the dog in front | Unknown stays unknown, read from the clock where there is one, the margin capped at its 99th percentile (15 lengths) |
| A mistyped going allowance (51) | 337 calculated times that are not run time + allowance (+ 0.08 s a metre of handicap start); going values of 2020 and 51430 | No time |
| Handicaps read as hurdles (3, 52) | HP is the handicap in 2,082 of 2,082 races; the 89 hurdle races are classed OR, IV and T | The handicap from the class, its start in metres, the hurdle flag from the race type |
| The comment parser (9) | Of 901,364 tokens: "Led 1/2" read as led at the first bend, "FcdTCk" (forced to check, 19,662 tokens) not read by the expected-time table, "SAw,EP" read as a fast break | Rewritten against GBGB's tokens: 79.5% of runs it marks as led had the race's fastest sectional (74.8% before) |
| The pace map (5) | 27.6% of runners given the frame's median early speed; 28.9% of races with an empty trap read as a neighbour | No early speed is no early speed; the boxes beside are trap - 1 and trap + 1 |
| One random stream down the frame (17, 29, 42) | A card race and its result row had different simulated chances | The same draws for every race |
| The card's race number (21, 58) | 8.2% of track-days have two meetings; the evening's first race was served as race 13 | A meeting is the offs within 120 minutes (within a meeting never over 75, between two never under 190); the number is the order within it, both sides |
| Card-unsafe columns (18, 27) | Three found in batch 14 lived only in the stack's own drop list | One list for every feature set, and each table's own |
| No canonical track (56) | Pelaw Grange became Star Pelaw inside the fit window | One name a track, on the results, the trials, the card and the price files |
| Tables not tied to the engine (34) | - | The fixed engine's tables at `greyhound/pit2`, each with the engine's code hash |

**What it does to the figures** (the old engine against the fixed one on the same 215,535 runs of 2026; rank
correlation of each pre-race column, centred on its race, with the race-centred log SP; scratch run
compare_engine.py):

| Column | Old | Fixed |
|---|---|---|
| Speed figure, recency-weighted (`gsr_ewm`) | 0.392 | 0.497 |
| Speed figure, last 6 (`gsr_mean6`) | 0.344 | 0.441 |
| Kalman rating (`lb_kr`) | 0.411 | 0.496 |
| Class-adjusted figure (`lb_cv_gsr_ewm`, the old engine's best column) | 0.500 | 0.508 |
| Grade change | 0.113 | 0.160 |
| Early-speed rank in the race | -0.173 | -0.211 |
| Led at the first bend, last 6 | 0.065 | 0.084 |
| Mean of the 381 shared columns (absolute) | 0.187 | 0.202 |

119 columns rise by more than 0.002 and 33 fall. The falls: the break (0.100 to 0.038), because early pace is now
its own column (0.076), and the distance-beaten windows under the first version of the fix (one "Dis" dog at the
old 40-length cap moved its whole race's mean), corrected before the release (the 6-run mean of the margin: -0.198
old rule, -0.176 with the cap at 40, -0.204 as released).

The old engine already held one class-adjusted figure (`lb_cv_gsr_ewm`), and the model leaned on it; what the fix
does is make every other figure-based column as good. So the model-level gain will be smaller than the columns'.

**A local read before the cloud batch** (scratch run local_model.py; not a score): gradient-boosted trees on each
engine's own card-safe columns, nothing else, target the race-centred log of the SP's share, fitted on the local
runs before 1 Jun 2026 (218,365 rows: eleven months, where the real fit has years and the metrics tables) and
scored on the 107,902 runners from then that both frames hold:

| | Old engine | Fixed engine |
|---|---|---|
| All | 0.3355 | 0.3204 (-0.0151, z -24.8 by day, 158 days) |
| A grades (56,745) | 0.3037 | 0.2923 |
| Sprints, D (30,421) | 0.3339 | 0.3187 |
| Open races, OR (11,438) | 0.4348 | 0.4026 |
| Handicaps, HP (3,241) | 0.4265 | 0.4232 |

(The old engine's fit ran to its 3,000-round cap, the fixed engine's stopped at 2,588, so the old one is slightly
flattered against.) In the real model the figures table and the expected-time table already carry class-aware
variants, so the gain there will be smaller: batch 28 reads it.

### 44.4 Where the error sits, and the handicap

The live candidate's squared error of log(BSP) (stack3_all4, batch 24, 1 Jun to 5 Nov 2026, 106,719 runners, RMSE
0.3332; scratch runs probe_error.py and group_split.py on the saved predictions):

| Runners | Share of runners | RMSE | Share of the squared error |
|---|---|---|---|
| No race behind the dog | 1.8% | 0.697 | 7.9% |
| 1 to 2 races | 3.6% | 0.365 | 4.3% |
| In a race with a dog under 3 races (any runner) | 24.3% | 0.386 | 32.6% |
| In a race with none | 75.7% | 0.314 | 67.4% |
| 3+ races and trialled since its last race | 6.7% of those | 0.486 | 15.4% of theirs |
| 3+ races, off the track 29 days or more | 4.2% of those | 0.50 to 0.57 | 10.9% of theirs |
| 3+ races, another track than last time | 4.9% of those | 0.456 | 10.0% of theirs |
| Open races (OR) | 10.5% of those | 0.406 | 16.7% of theirs |
| Handicaps (HP) | 3.0% of those | 0.481 | 6.7% of theirs |

A lightly raced dog costs its whole race: the experienced dogs beside one are priced at 0.340 against 0.314. And the
worst-priced experienced dogs are the ones that came back through a trial - the trials the model could not see.

**The handicap** (11,675 handicap runs, 2,030 races in the local months; scratch runs probe_hcap.py,
probe_hcp_xt.py):
- the trap is the handicap's order: trap 1 has the biggest start and trap 6 is scratch (mean start 12.4, 9.8, 7.2,
  4.8, 2.3, 0.0 m); in 99.1% of handicaps the start never rises with the trap number. The card gives the trap, so it
  gives the order, and the track's earlier handicaps give the metres. A dog's start at its last handicap correlates
  0.81 with today's;
- the handicapper's mark follows the expected times (within-race correlation 0.87, 13.3 m a second), and the SP in a
  handicap barely follows ability (rank correlation of the expected time against the field with the SP 0.20,
  against 0.58 in flat races);
- the expected-time table read no handicap run, so a dog with handicap form was priced worse in its FLAT races
  (0.313 with no handicap in its last ten runs, 0.353 with a fifth to a half, 0.400 with more). Reading the
  calculated time for the dog's level, with the handicap and its metres as fitted adjustments (+0.22% and +0.61% a
  10 m), lifts the expected time's rank correlation with the SP in those flat runs from 0.484 to 0.528 and from
  0.438 to 0.504, and leaves the rest where it was (0.590, 0.591).

### 44.5 Batch 26: the trials, and the floors (greyhound-fastloop.yml run 43102842816)

Registered before its scores (ledger `greyhound-trials-floors-batch26-1111`). The live model's tree recipe with the
expected-time table, one seed, test 1 Jun to 10 Nov 2026 (111,436 runners, 20,351 races).

**The trial-aware expected time** (t1, against batch 23's all1_xtime - the same recipe before the trials - on the
same 106,719 runners of 1 Jun to 5 Nov):

| | Before | With the trials | Difference |
|---|---|---|---|
| RMSE of log(BSP), all | 0.3465 | 0.3279 | -0.0185 (z -19.7) |
| Log-loss | 0.43792 | 0.43613 | -0.00179 (z -7.6) |
| 1 Jun - 31 Aug | 0.3498 | 0.3273 | -0.0225 (z -22.0) |
| 1 Sep - 5 Nov | 0.3419 | 0.3287 | -0.0132 (z -9.4) |
| No race behind the dog (1,934) | 0.6954 | 0.5905 | -0.1050 |
| 1 to 2 races (3,786) | 0.3783 | 0.3529 | -0.0255 |
| 3+ races, trialled since its last race (6,796) | 0.4968 | 0.4192 | -0.0777 |
| 3+ races, no trial since (94,203) | 0.3202 | 0.3114 | -0.0087 |
| Off the track 29 days or more (4,447) | 0.5350 | 0.4357 | -0.0993 |
| In a race with a dog under 3 races (25,908) | 0.3982 | 0.3650 | -0.0332 |
| In a race with none (80,811) | 0.3282 | 0.3151 | -0.0130 |
| Open races (11,350) | 0.4446 | 0.4132 | -0.0314 |

The gain is where a trial is the news - the debutant, the dog back from a break, the dog that trialled since it last
raced - and it spreads to every runner beside them. Two placebos on the local runs say it is the dog's own trial
form and nothing else: with each trial given to another dog, or moved a year later, the debutants' expected time
lines up with the SP no better than with no trials at all (0.054 and 0.049 against 0.046; 0.554 with the trials as
they are).

**The floors.** t1_placebo (ten columns of noise) scored 0.3258 against t1's 0.3279: -0.0021, z -5.2. The noise did
not help; it moved the early stopping. t1 stopped after 100 flat rounds at round 3,046; with the noise columns the
same recipe ran to round 5,154. So on one seed with this stopping rule a paired "gain" of 0.002 at z -5 is luck,
and every single-seed arm of the earlier batches is read against that: the expected-time table's -0.0078 (batch 23)
and the stack's -0.0067 (batch 24) stand; the lean arm's -0.0024 does not. From batch 28 the tree arms run a fixed
6,000 rounds.

**The trainer-at-the-time columns** (t1_notr): the price is the same on every one of 109,933 runners with the 16
columns dropped (they are empty throughout the fit window). They are empty on the morning card too, so they go.

**The dyadic memory and the season cycle** (batch 25's files were lost; read here paired):

| Arm | Rounds | RMSE | Against t1 | Against the noise arm |
|---|---|---|---|---|
| t1 | 3,046 | 0.3279 | | +0.0021 (z +5.2) |
| t1_placebo (ten noise columns) | 5,154 | 0.3258 | -0.0021 (z -5.2) | |
| t1_dyad | 5,618 | 0.3252 | -0.0027 (z -7.1) | -0.0005 (z -1.4) |
| t1_cycle | 4,860 | 0.3256 | -0.0023 (z -6.4) | -0.0002 (z -0.4) |

Both fail: neither table can be told from ten columns of noise. Their "gain" against t1 is the later stop.

### 44.6 Batch 26 finished: the trials table passes, the dyad and cycle tables fail

The last two arms (run 43102842816, 109,933 runners paired): the second seed 0.3260 and the noise arm 0.3258 agree
(+0.0002, z +0.5), so the floor of a properly trained arm is about 0.3259. The trials table against the noise arm:
0.3151, -0.0107 (z -15.9), log-loss -0.00061 (z -3.0); Jun-Aug -0.0075, Sep - 5 Nov -0.0145, after 5 Nov -0.0194.
The dyad (-0.0007, z -1.9) and cycle (-0.0004, z -1.0) tables fail against the seed arm. The gain of the trials
table grows through the window: 28% of it is debutants, whose baseline error rises from 0.50 (Jun-Aug) to 0.67
(Sep-Nov). Unexplained; the table reads trial days strictly before the race day and no leak was found on reading it.

### 44.7 Batch 28: the fixed engine, every table, the stack (greyhound-fastloop.yml run 43165731314)

Registered before its run (ledger `greyhound-foundation-batch28-1111`). Test 1 Jun - 10 Nov 2026, 110,788 runners,
tree arms at a fixed 6,000 rounds on the fixed engine and its rebuilt tables (no stale table in any arm).

| Arm | RMSE of log(BSP) | Against f0 | z | Log-loss diff (z) | Reading |
|---|---|---|---|---|---|
| f0 (baseline) | 0.3186 | - | - | - | |
| f0_placebo (ten noise columns) | 0.3190 | +0.0005 | +1.3 | -0.00040 (-2.9) | the floor |
| f_trials | 0.3087 | -0.0099 | -18.4 | -0.00091 (-5.3) | passes |
| f_optics | 0.3158 | -0.0028 | -8.0 | -0.00020 (-1.3) | passes |
| f_fitness | 0.3177 | -0.0009 | -2.4 | -0.00018 (-1.2) | fails (under 3 SE) |
| f_fear | 0.3181 | -0.0004 | -1.1 | -0.00025 (-1.8) | fails |
| f_ext | 0.3189 | +0.0003 | +0.7 | -0.00030 (-2.2) | fails |
| f_clock | 0.3187 | +0.0002 | +0.4 | +0.00001 (+0.1) | fails |
| f_litter | 0.3187 | +0.0002 | +0.5 | -0.00025 (-1.6) | fails |
| f_dyad | 0.3188 | +0.0002 | +0.8 | -0.00018 (-1.4) | fails |
| f_cycle | 0.3190 | +0.0004 | +1.2 | -0.00005 (-0.4) | fails |
| f_all6 (the six discovery tables) | 0.3145 | -0.0041 | -10.6 | -0.00034 (-2.2) | mostly optics |
| f_stack (batch 24's stack3_all4 recipe) | 0.3073 | -0.0113 | -29.1 | -0.00046 (-4.1) | |

- **A fault in the batch.** f0_seed returned f0's numbers to the last digit: the seed override did not reach the
  fit, so the second-seed floor is void here. The noise arm is the only floor of this batch.
- **The foundation.** f0 0.3186 against batch 26's old-engine arms at about 0.3258 on nearly the same runners:
  about -0.007. Two caches, so descriptive.
- **The stack.** Against batch 24's stack3_all4 (the live candidate before the trials and the foundation) on the
  same 106,719 runners: 0.3332 to 0.3070, -0.0262 (z -24.9), log-loss -0.00243 (z -11.7); both periods. It passes
  as registered. It does not yet read the trials or optics tables: against the single tree arm with the trials
  table it is only -0.0014 (z -2.4) with a worse log-loss (+0.00045, z +2.7). The next candidate is the stack with
  both tables.

### 44.8 The two new model forms, and the market

- **The residual memory** (ledger `greyhound-residual-memory-1111`; `research/greyhound/residual_memory.py`) on
  f_stack: fitted on 1 Jun - 31 Aug (K 3, b 0.516, c 0.277), scored on 1 Sep - 10 Nov (49,612 runners, 71 days):
  RMSE 0.3083 to 0.3049, -0.0034 (z -18.4); log-loss -0.00016 (z -2.8); after 5 Nov -0.0045 (z -7.3). It passes.
  The same races as its development reads: a confirmation, not independent evidence. Trainer, sire and
  track-and-trap memories add almost nothing to the dog's (0.3048 to 0.3042 in a scratch probe on batch 26).
- **The blend by market depth** (ledger `greyhound-depth-blend-1111`; `research/greyhound/depth_blend.py`) on
  f_stack, 20,192 races with Betfair's pre-off money (median GBP15,147 a race, the price files' pp_vol summed),
  fitted before 1 Sep, scored from it against the SP alone (SP log-loss 0.42701):

| Weighting | Chance | Blend less SP | 95% interval | Reading |
|---|---|---|---|---|
| One blend | as fitted | +0.00026 | +0.00008 to +0.00043 | worse than the SP |
| Realised-money bands | as fitted | +0.00029 | +0.00011 to +0.00047 | worse |
| Expected-money bands | as fitted | +0.00025 | +0.00007 to +0.00045 | worse |
| One blend | with the memory | +0.00025 | +0.00007 to +0.00042 | worse |
| Realised-money bands | with the memory | +0.00027 | +0.00010 to +0.00045 | worse |
| Expected-money bands (primary) | with the memory | +0.00024 | +0.00006 to +0.00043 | worse |

  The weight on our chance does fall with the money (0.23 in the thinnest third, 0.15, 0.08 in the deepest), as
  supposed, but no band beats the SP out of sample, the thinnest included (+0.00028, -0.00013 to +0.00069). The
  expected money ranks the realised money only weakly (rank correlation 0.37). All six readings fail.
- **The scoreboard.** The Betfair SP is not beaten. On the BSP races f_stack's log-loss is 0.43481 against the
  SP's 0.42825; every blend fitted on the earlier part is worse than the SP alone on the later part.
- **Discovery, second wave** (a screen, ledger `greyhound-discovery-wave2-screen-1112`): the drought since the
  last win is null; running-line drift and the later runs of rivals met carry rank correlations of about -0.015
  with the model's miss. Not built.

## 45. The release candidate: the stack with the trials and optics tables (batch 29, 12 Nov 2026)

Registered before its run (ledger `greyhound-release-batch29-1112`, amended before dispatch on the seed arm's
wording). greyhound-fastloop.yml run 43190857358, the same cache and tables as batch 28, 110,788 runners, 1 Jun -
10 Nov 2026, read against batch 28's saved predictions on the same runners.

| Arm | RMSE of log(BSP) | Log-loss |
|---|---|---|
| f_stack (batch 28) | 0.3073 | 0.43497 |
| g_stack_seed (f_stack's recipe, every seed moved) | 0.3063 | 0.43495 |
| g_stack_t (+ trials) | 0.2951 | 0.43428 |
| **g_stack_to (+ trials and optics): the candidate** | **0.2923** | 0.43438 |
| g_trees_t / g_trees_to (trees) | 0.3089 / 0.3061 | 0.43467 / 0.43468 |
| g_seed (f0 with another seed) | 0.3188 | 0.43521 |

- **Reading 1, the candidate against f_stack:** -0.0149 (z -26.1), log-loss -0.00060 (z -4.0); Jun-Aug -0.0132,
  Sep - 5 Nov -0.0168, after 5 Nov -0.0211. The stack's seed floor is 0.0010 (g_stack_seed against f_stack, z -6.2:
  larger than a tree arm's, and worth knowing). The gain is fifteen times the floor. Passes.
- **Reading 2, optics inside the stack:** g_stack_to against g_stack_t -0.0027 (z -12.4), log-loss +0.00008
  (z +0.9, within 1 standard error). Passes: the candidate keeps optics.
- **Reading 3, optics beside the trials in trees:** -0.0028 (z -7.2) against a tree seed floor of 0.0002 (g_seed
  against f0, z +0.7). Passes.
- **The residual memory on the candidate** (descriptive): fitted Jun-Aug (K 3, b 0.552, c 0.328), 1 Sep - 10 Nov:
  0.2912 to 0.2875 (-0.0038, z -20.9), log-loss -0.00017 (z -2.8).
- **Against the market** (descriptive): on the BSP races the candidate's log-loss is 0.43422 against the SP's
  0.42825. Every blend is worse than the SP alone on 1 Sep on: one blend +0.00027 (0.00010 to 0.00044), by
  realised money +0.00028, by expected money +0.00027; with the memory +0.00026, +0.00027, +0.00025. The Betfair
  SP is not beaten.
- **From batch 24 to here on the same test window:** 0.3332 (stack3_all4) to 0.3073 (the fixed engine) to 0.2923
  (trials and optics), 0.2875 on the later part with the memory.

## 46. Discovery wave 3: five market-perception tables (batch 30, 12 Nov 2026)

The only discovery table that had passed (optics) describes how the market reads a dog, not how fast it is. Wave 3
stayed in that vein: six ideas were screened on the local runs against what batch 28's stack still misses after the
residual memory (ledger `greyhound-discovery-wave3-screen-1112`); dated franking was null; the other five were
ported to point-in-time tables, each read for leaks by a second agent (none found), and scored as registered
(`greyhound-wave3-batch30-1112`). greyhound-fastloop.yml run 43210470932, 110,788 runners, 1 Jun - 10 Nov 2026,
trees at a fixed 6,000 rounds with the trials and optics tables in every arm.

| Arm | RMSE of log(BSP) | Against h0 | z | Log-loss diff (z) | Reading |
|---|---|---|---|---|---|
| h0 | 0.3061 | - | - | - | |
| h0_seed / h0_placebo | 0.3062 / 0.3062 | 0.0000 / 0.0000 | +0.1 / +0.1 | 0.00000 / -0.00003 | the floors |
| h_line (running line, neighbours' conflict) | 0.3046 | -0.0015 | -4.1 | -0.00003 (-0.3) | passes |
| h_salience (each printed attribute against the field) | 0.3046 | -0.0015 | -4.3 | -0.00004 (-0.3) | passes |
| h_followed (favourite history, over- and under-bet) | 0.3055 | -0.0006 | -2.0 | -0.00023 (-1.8) | fails (under 3 SE) |
| h_readers (six card-reading rules) | 0.3055 | -0.0006 | -1.8 | -0.00005 (-0.4) | fails |
| h_cells (the price's record by card cell) | 0.3063 | +0.0002 | +0.5 | -0.00006 (-0.4) | fails |
| h_all5 | 0.3036 | -0.0026 | -6.7 | -0.00007 (-0.4) | passes; every period |

- The line and salience tables pass and join the next stack candidate. The followed-dog and card-reader tables are
  each two standard errors: not passes, and not built into the candidate on their own.
- The five together are worth more than the two that pass (-0.0026 against about -0.0030 if the two added): the
  three that fail alone still carry something in company, but the registered bar is a table's own.
- Against the market: every arm's blend is worse than the SP alone on the later half (0.42754 to 0.42765 against
  0.42733). The Betfair SP is not beaten.

## 47. Discovery wave 4: the horse programmes applied to greyhounds (batch 31, 12 Nov 2026)

The owner, 12 Nov: "use these horse feature ideas on greyhounds where they might apply" - pedigree, improvement, the
last race, debutants, market metrics. Each was designed, built on the local runs with every prior, curve and market
map refitted from earlier days only, screened against what batch 29's candidate still misses (ledger
`greyhound-discovery-wave4-screen-1112`) and read for leaks by a second agent (none found). The market-metrics set
added nothing beyond the wave-3 tables and was not built. The other four were ported to tables and scored as
registered (`greyhound-wave4-batch31-1112`): greyhound-fastloop.yml run 43225538249, 110,788 runners, 1 Jun - 10 Nov
2026, trees at a fixed 6,000 rounds with the trials, optics, line and salience tables in every arm.

| Arm | RMSE of log(BSP) | Against k0 | z | Log-loss diff (z) | Under 3 races (5,984) | Reading |
|---|---|---|---|---|---|---|
| k0 | 0.3032 | - | - | - | 0.3862 | |
| k0_seed / k0_placebo | 0.3036 / 0.3037 | +0.0003 / +0.0005 | +1.0 / +1.5 | +0.00038 / +0.00008 | | the floors |
| k_lastrace | 0.3017 | -0.0015 | -4.2 | +0.00003 (+0.2) | 0.3876 | passes |
| k_debut | 0.3022 | -0.0010 | -2.7 | +0.00009 (+0.6) | 0.3813 | fails (under 3 SE) |
| k_improve | 0.3032 | 0.0000 | 0.0 | +0.00018 (+1.3) | 0.3865 | fails |
| k_pedigree | 0.3033 | +0.0001 | +0.2 | +0.00025 (+1.8) | 0.3855 | fails |
| k_all4 | 0.3009 | -0.0023 | -6.0 | 0.00000 (0.0) | 0.3785 | passes; Jun-Aug -0.0027, Sep - 5 Nov -0.0019 |

- The last-race table passes: how fancied the opposition was last time and whether the dog outran its market rank.
- The debutant table does what it was built for on dogs with under three races (0.3862 to 0.3813) but is 2.7
  standard errors over all runners: not a pass alone.
- The improvement table screened best on the local slice (-0.0013) and is worth nothing on the full history beside
  the line and salience tables: the screen's signal was already in them. Pedigree on the full history is null for
  the price: on greyhounds the market's past prices and the dog's own trials carry what the family would.
- Of nine tables screened in waves 3 and 4, three pass alone (line, salience, last race). The Betfair SP is not
  beaten by any arm (later-half blends 0.42754 to 0.42766 against 0.42733).

## 48. The candidate: the stack with the three discovery tables that passed (batch 32, 12 Nov 2026)

Registered as `greyhound-final-batch32-1112` before the run: greyhound-fastloop.yml run 43236900145, 110,788
runners, 1 Jun - 11 Nov 2026, batch 29's stack recipe (three tree seeds, three neural set models, stacked).

| Arm | Tables added to batch 29's stack | RMSE of log(BSP) | Against | Diff | z | Log-loss diff (z) |
|---|---|---|---|---|---|---|
| g_stack_to (batch 29) | - | 0.2923 | - | - | - | - |
| m_stack | line, salience, last race | 0.2885 | g_stack_to | -0.0038 | -18.1 | -0.00036 (-4.0) |
| m_stack_wide | those and readers, followed, cells, improve, debut, pedigree | 0.2874 | m_stack | -0.0011 | -4.4 | +0.00010 (+1.0) |

- Reading 1 passes: m_stack beats batch 29's candidate in every period (Jun-Aug -0.0037, Sep - 5 Nov -0.0041,
  after 5 Nov -0.0032 on 5 days), by more than the stack's seed floor of 0.0010, with a better log-loss.
- Reading 2 fails: the wide stack is 0.0011 better on the price (4.4 standard errors) but its win chance is worse
  (log-loss +0.00010, one standard error; +0.00025 in Sep - 5 Nov). The registered bar was the log-loss no worse.
  m_stack is the candidate.
- The memory that forgets (`greyhound-decay-memory-1112`, research/greyhound/residual_memory.py --decay): each
  earlier miss weighted by exp(-age / 17 days). On m_stack from 1 Sep (49,612 runners): no memory 0.2872, the
  count-shrunk memory 0.2839, the time-decay memory 0.2820 (against the count -0.0019, z -11.3; log-loss 0.43354
  against 0.43384). It passes and replaces the count-shrunk memory on the candidate.
- The day's path on the same test months: 0.3332 (batch 24, the price live until this morning) - 0.3073 (batch 28,
  the fixed engine) - 0.2923 (batch 29, trials and optics) - 0.2885 (batch 32), and 0.2820 with the memory on the
  later months.
- The Betfair SP is not beaten. On the 20,192 races the SP prices whole our log-loss is 0.43386 against the SP's
  0.42825. The later-half blend gives our price a weight of 0.17 and scores 0.42728 against the SP's 0.42701
  (+0.00027, interval +0.00009 to +0.00045); by market depth 0.42730 (realised) and 0.42727 (expected); with the
  memory 0.42727. Every blend is worse than the SP alone.
- Not released. A release needs the three tables added to `PIT_TABLES` in greyhound/stack_model.py, the card-mode
  check of the trials, optics, line, salience and last-race tables, a retrain, and the owner's word.
- Batch 33 (the league table, `greyhound-league-batch33-1112`) is registered and not run: the table's build failed
  twice on the hosted runners on 12 Nov (7.7 GB of memory) and was not retried.

## 49. The release of batch 32's stack to the live price (13 Nov 2026)

The owner, 13 Nov 2026: "Add the best performing model to live today and let's trade from that". `PIT_TABLES` in
greyhound/stack_model.py now lists the sixteen tables of batch 32's m_stack (section 48); the recipe is named
`stack_m`. The stored bundle of 12 Nov keeps pricing until the refit (greyhound-live.yml, task train) replaces it:
a bundle reads its own feature list.

- Checked before the merge: the card-mode test of each added table (tests/test_greyhound_pit.py, 6 passed) and the
  live stack's tests with sixteen tables (32 passed with the workflow guards).
- Not in the release: the residual memory of section 48 (research code, not in the live path).
- The early lay's forecast is fitted on the out-of-sample prices of the 10 Nov stack until the new model's are
  published; the new model's prices are sharper than those it was fitted on.
- The Betfair SP is not beaten by this model: the early lay trades the move to the SP, not a better win chance.

## 50. The league table passes (batch 33, 13 Nov 2026)

Registered as `greyhound-league-batch33-1112` on 12 Nov; run on 13 Nov once the runners could build the table
(greyhound-pit.yml run 43431640396; greyhound-fastloop.yml run 43462576916, 110,788 runners, 1 Jun - 11 Nov 2026).
The league table puts each track and grade on one scale by Hunter's MM, refitted every Monday from the 365 days
before, and gives the dog's class move, its strength of schedule and the market strength it has faced.

| Arm | RMSE of log(BSP) | Against n0 | z | Log-loss diff (z) |
|---|---|---|---|---|
| n0 (trees with trials, optics, line, salience, last race) | 0.3017 | - | - | - |
| n0_seed / n0_placebo | 0.3024 / 0.3022 | +0.0006 / +0.0004 | +1.8 / +1.3 | the floors |
| n_league | 0.2988 | -0.0029 | -7.2 | -0.00001 (-0.1) |

- It passes every part of the bar, in every period: Jun-Aug -0.0020 (z -3.9), Sep - 5 Nov -0.0039 (z -6.0), after
  5 Nov -0.0078 on 5 days. The largest gain of one table since the trials table.
- Not in the served model. The next test, to be registered before it runs: the released stack with the league table
  against the released stack.

## 51. A minimum lay price for the early lay: tested, not adopted (13 Nov 2026)

Registered as `greyhound-min-lay-price-1113` before its run (the owner, 13 Nov: "Yes run the minimum-lay-price
test"), after the first live day with fresh prices lost on its lays under 5. The forward test's own procedure
(research/greyhound/min_lay_price.py; greyhound-min-lay-price.yml run 43499151951): 14 Oct - 10 Nov 2026, 27 scored
days, 14,422 orders, 4,251 matched.

| Matched lays | Lays | At risk (GBP) | Net (GBP) | Return | 90% over days |
|---|---|---|---|---|---|
| All | 4,251 | 405,980.50 | 4,498.30 | 1.11% | 0.92 to 1.30 |
| Under 5 | 2,068 | 187,680.50 | 3,491.76 | 1.86% | 1.41 to 2.30 |
| 5 and over | 2,183 | 218,300.00 | 977.25 | 0.45% | 0.24 to 0.65 |

- FAIL: the lays under 5 made GBP129.32 a day (90% 96.84 to 160.85; up on 25 days of 27), and the rule without them
  returns 0.66 points less than the whole rule. No minimum lay price is adopted. The other cuts (3, 4, 6, 8),
  judged by nothing, say the same: the shorter the lay, the better the replayed return (under 3: 4.68%).
- The first live day said the opposite on 22 lays. One day cannot outweigh 27, but the two are not the same thing:
  the replay matches a lay when the recorder's re-timed book later trades at its price, and a live lay rests in a
  real queue. The question this leaves is how far the replay's fills at short prices differ from the live ones,
  to be read from the live ledger against the replay of the same days once there are enough of them.

## 52. The recorded-book strategy studies on the released stack (batch 35, 14 Nov 2026)

Registered as `greyhound-strategy-search-stack-m-1114` before its run. greyhound-fastloop.yml run 43570050651: the
studies of batches 20 to 22, code unchanged (research/greyhound/limit_study.py, tradeout_study.py, back_study.py), on
the released stack's out-of-sample prices (fitted before 6 Oct) and the recorded books 6 Oct - 11 Nov 2026; scored
14 Oct - 11 Nov, development 21 days to 4 Nov, holdout 5-11 Nov. A lead passes its study's bar and keeps its sign on
the 10 Nov stack (sections 38 and 39: batch 20 stackoos_lim and stack_out, batch 22 stack_back).

| Study | Rules (holdout read) | Pass | By chance | Leads | 10 Nov stack passes |
|---|---|---|---|---|---|
| Limit orders | 4,860 (360) | 12 (9 with development above zero) | 18.0 | 9 | 11 |
| Trade-out | 238 (52) | 2 | about 2.6 | 1 | 2 |
| Back study | 3,060 (3,060) | 44 (17 survive FDR 10%) | 153.0 | 23 | 27 |

| Rule | Development | Holdout (90%) | CLV | 10 Nov stack (dev / holdout) |
|---|---|---|---|---|
| Early lay primary: first traded, lay at 80% of the forecast on drifters, traded fill, greened at the last book | +2.12% (1.91 to 2.34) | +1.89% (no interval: not read) | +11.85% | +1.94% / +1.67% (CLV 10.81%) |
| same, closed at the SP | +2.91% (2.36 to 3.47) | +0.92% | | +2.74% / +2.00% |
| Favourite back: forecast SP x 1.20, strict fill, closed at the SP | +10.80% (8.35 to 13.26) | +5.44% (2.91 to 8.44), 186 trades | +2.35% | +6.30% / +10.50% |
| Best back: the model's favourite at forecast +20%, traded fill, closed at the SP | +10.81% | +10.21% (7.62 to 12.28), 234 trades | | +8.88% / +9.18% |
| Trade-out: first traded, take the back where the forecast is 8%+ longer, closed at the SP | +2.93% (-0.07 to 6.24) | +10.96% (4.41 to 18.66), 138 trades | +8.2% | +1.25% / +5.27% (1 Jun fit) |

- The leads fall in four families. The favourite back resting at the forecast SP +5-20% at the first traded book
  (all 23 back leads and 4 limit leads) is already in its registered forward test (read about 2 Dec). New: a lay at
  80% of the forecast on short-priced dogs (mid under 3; holdout +4.71%, 1.67 to 9.03, last book), joining the lay
  queue at the first traded book (drifters at the SP +1.13%, 0.62 to 1.59; short-priced at the last book +5.72%), and
  the first-traded trade-out back above.
- No back-to-win rule passes (0 of the hold-to-result rules); no control (no-model) rule passes.
- The confirmation is weak: the new development days contain the 10 Nov stack's holdout (29 Oct - 5 Nov), the two
  prices are close models on the same books, so only 5-11 Nov is fresh to both. No deflated Sharpe is computed here.
  The fills are the replay's (section 51: the first live day disagreed).
- The early lay reads about as on the 10 Nov stack: CLV 11.85% against 10.81% on development, +0.2 to +0.4 points;
  its holdout at the SP is lower (+0.92% against +2.00%, on different days).
- With the offline exploration (966 rules on the price files, none survived review): nothing at the SP; what pays is
  the early book's drift to the SP, taken by resting orders whose live fills are unproven. Nothing here changes a
  live rule; the new families go to a pre-registered forward paper test only on the owner's decision.

## 53. The early lay's live fills against the replay (14 Nov 2026)

Registered as `greyhound-fill-recon-1114` before the run (the owner: "may I build the live-against-replay fill
reconciliation - yes"). research/greyhound/fill_recon.py, greyhound-fill-recon.yml run 43587964956: the 1,483 lays
the live early lay placed on 3, 4, 11, 12 and 13 Nov, each replayed exactly (same market, dog, time, limit and
stake) through six fill models. P&L before commission; the gap is the replay less live.

| Fill model | Orders | Live fill | Replay fill | Live P&L | Replay P&L | Gap | Verdict |
|---|---|---|---|---|---|---|---|
| traded, re-timed books (the replay's) | 1,483 | 25.65% | 18.72% | -193.55 | -38.02 | +155.53 | not trusted |
| through, re-timed books | 1,483 | 25.65% | 12.26% | -193.55 | -269.00 | -75.45 | not trusted |
| traded, live-key books | 1,424 | 25.53% | 29.94% | -179.21 | +280.49 | +459.70 | not trusted |
| through, live-key books | 1,424 | 25.53% | 21.12% | -179.21 | -178.70 | +0.50 | **trusted** |
| queue position, live-key books | 1,424 | 25.53% | 28.17% | -179.21 | +96.04 | +275.25 | not trusted |
| queue position, stream | 1,132 | 24.96% | 26.14% | -154.41 | +28.92 | +183.33 | not judged (coverage) |

- The replay's own fill model credits fills live never got (phantom fills worth +180.98) and green-ups better than
  live achieved (+69.78). Every model's green-up part is positive: live green-ups cost more than any replay assumes.
- Adverse selection is strong: the lays live matched moved +0.0175 in log(SP / lay price) on average, the ones it
  did not +0.3511. The market fills our lays on the dogs that do not drift.
- The only model that reproduces live (matched only when the live-key book later offers our price) loses on these
  orders just as live does. The +1.1% replay return of the early lay is not real as traded, and the recorded-book
  leads of section 52 that rest on the same fill are unproven until rebuilt on the trusted model.

## 54. The trainer and owner columns, and the league table on the released stack (batch 37, 14 Nov 2026)

Registered as `greyhound-leak-league-batch37-1114` before the run; greyhound-fastloop.yml run 43579628199, 110,788
runners, 1 Jun - 11 Nov 2026, batch 32's m_stack recipe in every arm.

| Arm | RMSE of log(BSP) | Against | Diff | z | Log-loss diff (z) |
|---|---|---|---|---|---|
| s0 (the released stack) | 0.2885 | - | - | - | - |
| s_noleak (trainer and owner columns dropped) | 0.2943 | s0 | +0.0058 | +25.1 | +0.00023 (+2.5) |
| s_league (+ the league table) | 0.2854 | s0 | -0.0030 | -12.7 | -0.00011 (-1.4) |
| s_both | 0.2908 | s_noleak | -0.0034 | -14.4 | -0.00020 (-2.5) |

- The trainer and owner columns are worth 0.0058 to the price, in every period, so they stay. GBGB shows a dog's
  current trainer and owner on its past runs, so part of that may be a later yard's record read back into
  history; the trainer at the time is held only since the nightly fetch began, so the training years cannot be
  rebuilt on it. On the race card the field is today's trainer, as a bettor sees it.
- The league table passes in every period (Jun-Aug -0.0023, Sep - 5 Nov -0.0038, after 5 Nov -0.0060) with a better
  log-loss. The candidate becomes s_league, 0.2854, against 0.2885 served.
- The price-file strategy review on the released stack's prices (stackm_rev): 50 of 238 rules pass, all morning-move
  lays priced at the files' morning average price, which is not a price on offer in the morning. No lead.
- Not released. A release needs the league table in `PIT_TABLES`, its card-mode test, a retrain (about 165 minutes),
  a price run, and the owner's word.

## 55. The league table released to the live price (14 Nov 2026)

The owner, 14 Nov 2026: "Release the league table to the live price". Ledger `greyhound-release-league-1114`.

- `greyhound/stack_model.py`: `league` added to `PIT_TABLES` (seventeen tables), the recipe renamed `stack_ml`. Its
  figure is batch 37's (section 54): RMSE of log(BSP) 0.2885 -> 0.2854, z -12.7. It goes live with the retrain
  (greyhound-live.yml, task train) and the next price run after the merge.
- Its out-of-sample prices are `greyhound/live/oos_prices_stack_ml` (`greyhound/live.py STACK_OOS_BY_RECIPE`); until
  they are published the early lay's forecast reads `stack_m`'s (`greyhound/laytest.py NEAREST_PRICES`).
- The card build. The live price builds every table each hour with the day's card as the last day. A card row of the
  league table reads only its own week's refit, which depends on the weeks before only through the warm start, so the
  card build (`ctx["card_weeks"]`, set by `card_tables`; `league.CARD_WEEKS` = 26) refits from 26 Mondays before the
  card's week; everything else is still read over the whole history. The nightly build is unchanged.

| Card day | Card rows | Refits from | Largest difference on any lg_ column |
|---|---|---|---|
| 20 Sep 2026 | 513 | 8 / 13 / 26 / 52 weeks | 4e-8 / 7e-9 / 3e-17 / 1e-17 |
| 5 Nov 2026 | 443 | 8 / 13 / 26 / 52 weeks | 1.4e-6 / 7e-9 / 3e-17 / 1e-17 |

  The GBGB runs from 1 Jul 2025, against the full build; the track and market columns exact at every start. Time: the
  full build 10.7 s locally (71 weekly fits), the card build 5.7 s (27). From 2014 the full build took 92 s on GitHub
  (greyhound-pit.yml run 43431640396: 661 weekly fits, 87 s of them); the card build fits 27 whatever the history,
  about 8 s, so the hourly price run gains seconds, not minutes. `tests/test_greyhound_league.py` holds a planted card
  to the full build within 1e-3.

## 56. The early lay's green-up over-covered its lays (14 Nov 2026)

The owner: "Early lay live is at +3.5% CLV in the last 3 days. Diagnose why we are still losing money then", then
"Read the green-up orders from Betfair and fix the closing order". Ledger `greyhound-early-lay-green-cover-1114`.

- The CLV is a mean per lay (+3.23% in log terms on 11-13 Nov, 352 matched lays). Weighted by stake it is -0.26%:
  lays are sized by liability, so the stakes sit at short prices where the CLV is negative (1-3: -2.32% on
  GBP1,220; 3-5: -0.11% on GBP3,165; 5-8: +0.47%; 8+: +0.66%).
- The green-up is about 5 s before the off at the back price, 1.24% below the SP (stake-weighted), which takes the
  rest of the edge: closed at the SP the lays make GBP-17.83, at the green-up prices GBP-71.79.
- The green-up back was sized at the lowest of the three prices it took (value / limit), and Betfair fills the best
  prices first, so the backs were worth more than the lay: inferred cover median 1.008, the worst 1% about 1.18
  (479 green-ups, 3-13 Nov). The ledger's locked P&L is the worse of the two outcomes, so it read worse than the
  results: GBP-195.92 locked against GBP-122.64 settled by the result (flat green-up: GBP-91.29).
- Fixed (`greyhound/early_lay.py`): the stake sized level by level (`ladder_stake`); a fill this session saw and
  Betfair does not list yet counted, never backed again. The rule is unchanged. `research/greyhound/fill_recon.py`
  settles greened lays by the result. `greyhound-green-audit.yml` reads Betfair's settled bets to confirm.

Sources: `fill_recon_orders.csv` of run 43587964956; the figures are inferred from the ledger until the audit reads
Betfair's settled bets.

**Betfair's settled bets (greyhound-green-audit.yml run 43593264909) correct the inferred figures above.**
- On 3-13 Nov the early lay lost GBP84.49 gross on 495 dogs. A flat green-up at the same back prices gives GBP-91.52, and the ledger's locked figure GBP-195.92.
- The over-cover was small: median 1.0004 (not 1.008), worst 1% 1.047 (not 1.18). At the result it was worth GBP+3.97.
- So the ledger's worst-case figure doubled the reported loss. What remains is the green-up's own cost: the stake-weighted CLV, and the close at the back price before the off.
- 14 Nov, settled so far: GBP-130.05 on 151 dogs; 140 markets were not yet settled at the audit.
- The owner stopped the live early lay at 19:29 UTC, 14 Nov.

## 57. The early lay closed at the SP, on paper (14 Nov 2026)

The owner: "Can we trade at sp", then "Put this to paper". Ledger `greyhound-early-lay-sp-close-1114`, registered
before its first day.

- Two paper books beside the live rule from 15 Nov (`greyhound/early_lay.py PAPER_VARIANTS`): `spclose`, the live
  rule's lays each closed by a back at the SP for the lay's stake instead of the green-up; `spclose3`, the same with no
  lay under 3. A dog that wins pays stake x (SP - lay price); one that loses, nothing.
- Filled on the live-key books only once a later book offers our price (the fill the reconciliation trusts, section
  53), settled by the SP and the result. The live lays' own fills get the same close as a column
  (`fill_recon live_sp_close`), reported but not judged.
- Read once on 13 Dec 2026 (28 days): a pass needs net P&L after commission above zero with its 90% interval over days
  above zero, 300 matched lays, and the deflated Sharpe at least 0.95. The live close changes only on the owner's word.
- Prior, seen before registration (so not independent): the live lays of 3-13 Nov closed at the SP, by the result
  GBP-19.98 (-31.28 after commission), expected GBP-28.02; the loss in lays under 3.

## 58. The sequence table on the released stack (batch 38, 14 Nov 2026)

Registered as `greyhound-seq-batch38-1114` before the run; greyhound-fastloop.yml run 43591606125, 110,788 runners,
1 Jun - 11 Nov 2026, batch 32's m_stack recipe in both arms.

| Arm | RMSE of log(BSP) | Diff vs t0 (90%) | z | Log-loss diff (z) |
|---|---|---|---|---|
| t0 (m_stack) | 0.2885 | - | - | - |
| t_seq (+ the sequence table) | 0.2848 | -0.0037 (-0.0043 to -0.0031) | -10.4 | -0.00009 (-0.8) |

By period: Jun-Aug -0.0032 (z -7.2), Sep - 5 Nov -0.0044 (z -7.0), after 5 Nov -0.0018 (z -1.6, 5 days). A pass on
the registered bar; the table's settings were chosen after a look at an overlapping period, so this batch is the test.

Next, registered as `greyhound-league-seq-batch39-1114`: the two tables together against the league stack released as
stack_ml (u_ls against u_league), and stack_ml's out-of-sample prices from 6 Oct published for the early lay's forecast
(`batch39_league_seq.json`). A release of seq needs its monthly weights stored for the live card build, a retrain and
the owner's word.

## 59. The league and sequence tables together (batch 39, 14 Nov 2026)

Registered as `greyhound-league-seq-batch39-1114` before the run; greyhound-fastloop.yml run 43604383149, 110,788
runners, 1 Jun - 11 Nov 2026, batch 32's m_stack recipe in both arms.

| Arm | RMSE of log(BSP) | Diff vs u_league (90%) | z | Log-loss diff (z) |
|---|---|---|---|---|
| u_league (m_stack + league: the stack_ml recipe) | 0.2854 | - | - | - |
| u_ls (+ the sequence table) | 0.2825 | -0.0030 (-0.0035 to -0.0025) | -9.6 | -0.00011 (-0.9) |

By period: Jun-Aug -0.0028 (z -6.3), Sep - 5 Nov -0.0035 (z -7.4), after 5 Nov -0.0001 (5 days). A pass: the
sequence table keeps most of its gain (-0.0030 of batch 38's -0.0037) beside the league table. stack_ml's
out-of-sample prices from 6 Oct are published (`greyhound/live/oos_prices_stack_ml`, 37 days), so the early lay's
forecast reads its own model's prices. A release of the sequence table needs its monthly weights stored for the card
build, a retrain and the owner's word.

## 60. Expected times, standards, going, pars, class and speed figures: the audit (14 Nov 2026)

The owner: "Review the performance and accuracy of our expected times model. Can we improve it? Are our track +
distance standard times robust? Are our going allowances robust? Can we calculate track pars and over / under par for
each section? Class adjusted times? Create speed figures for each run. Research other ways." Ledger
`greyhound-times-audit-1114`. Code: `research/greyhound/times_audit/` (`GBGB_RUNS_DIR` = the GBGB runs by year).
Data: GBGB runs 1 Jul 2025 - 5 Nov 2026, 461,799 rows, 460,880 after dropping 919 duplicate (race, dog) rows.
Literature: `reports/greyhound_times_literature.md` (every claim with its URL).

**How a figure is judged.** Each definition makes a figure for every graded flat run (trials, handicaps and hurdles
out). The predictor is the dog's mean figure over its last 3 earlier days within 180 days. One conditional-logit
coefficient is fitted on races from 1 Oct 2025 to 28 Feb 2026, and scored on 25,431 races from 1 Mar 2026 by the
winner's log-loss (uniform 1.67985). Standards, pars and offsets come from runs to 28 Feb 2026 only. z is the
paired difference by day (2,000 bootstrap draws) against the convention the live time features use.

**The data facts behind it:**
- **Only the winner is timed.** A loser's time is the winner's plus 0.08 s for each length of the cumulative beaten
  distance: 62.5% within 0.003 s, track medians 0.0800 to 0.0820 s a length. GBGB's `beaten_lengths` is the gap to
  the dog in front, not to the winner.
- **Sectionals are timed for each runner** (they differ dog by dog in a race). 56% of runs have one, and the share
  varies by track from 35% (Harlow) upward.
- **GBGB's going.** The calculated time is the run time plus going/100 on 97.7% of rows; the rest are handicaps,
  where the start is added. Its sign is settled by fitting: scaling the allowance by 0.5 to 1.25, the night-to-night
  spread of winners (grade taken out) is smallest at x1.0. Going values beyond ±150 are typing errors (-300 to 51,432).

| Figure definition | Log-loss (eval) | Against the live convention | z |
|---|---|---|---|
| Raw time, no going, lengths | 1.64338 | - | - |
| Calculated time in lengths (the live `tn_`/`fg_` convention) | 1.63947 | 0 | - |
| Calculated time in percent | 1.63350 | -0.00597 | -7.6 |
| + standards linked across tracks and trips by the dogs that move, + the meeting variant | 1.63196 | -0.00751 | -7.0 |
| + beaten distance capped at 6 lengths | 1.62595 | -0.01352 | -9.1 |
| + beaten distance capped at 8 lengths | 1.62661 | -0.01286 | -10.0 |
| + cap 6 L + anchored on the field's strength (half time figure, half field) | 1.61832 | -0.02114 | -13.0 |
| + the same at 0.06 s a length | 1.61700 | -0.02246 | -12.6 |

Also scored, with no SE: going x0.5 1.63420, x1.25 1.63435; 0.10 s a length 1.63810; over or under the grade par
as the predictor 1.66256; last run only 1.65347; mean of last 6 1.63303.

**Answers:**
- **Standards are not comparable across tracks or trips.** Of 35 track pairs with 30 or more dogs moving each way
  within 28 days, about half are off by more than 2 standard errors (median 0.92 lengths, up to 6.18). Same track,
  different trips, in lengths: median 3.81 lengths off. Even in percent, 0.47% (about 1.7 lengths at 480 m).
  Linking the standards by the movers helps (above). 31 of 87 track-trips had fewer than 50 graded winners in 16
  months, and 5% of winners' 28-day standards rest on fewer than 20 winners.
- **The going allowance is robust.** It takes the night-to-night spread of winners' times, grade taken out, from
  1.71 to 0.67 lengths. Its best scaling is 1.0, it moves with the trip (its spread across a meeting's trips falls
  from 47% to 14% per metre), and it already changes within a meeting (in 14% of consecutive races at one trip).
  What it leaves, 0.67 lengths a night, is the variant's job; within-meeting drift after it is ±0.08 lengths.
- **Sectional pars** by track, trip and trap. Trap spread of the median sectional: median 0.05 s, up to 0.33 s; 70
  of 226 cells have fewer than 100 runs. A night moves the sectional 0.037 s against 0.098 s run to run. GBGB's going
  is not applied to it but correlates -0.24 with the night's sectional residual, so the sectional needs its own
  variant. A dog's sectional over par correlates 0.31 with its next.
- **Class.** The grade par is monotone from A1 to A8, about 0.35-0.40% a grade (about 1.3-1.5 lengths at 480 m),
  flat from A8 to A12. D1-D6 run 1.45% to -2.64%, opens +1.6 to +2.3%. Prize money adds nothing beyond grade (the
  correlation of the winner's pace with first prize, within track, trip and grade, is 0.03 on 34,580 winners).
  Anchoring a run on its field's prior strength is the largest single gain in the table.
- **Speed figures for each run**: the best definition above, in percent, read as lengths at the trip. Its
  ingredients are the calculated time, linked standards, the meeting variant, the beaten distance capped at 6 to
  8 lengths and half anchored on the field.

**Limits.** This is a one-predictor test on 16 months; the live model already holds the expected-time table
(`xt_`), which links standards and estimates its own variant. What carries over must be shown in the fast loop on
the live recipe, registered first. Post-race "form held up" re-rating and change-point standards (the literature's
top items) are not yet tested.

## 61. Pace and race shape: expected leader, run style, pace pressure, simulation (14 Nov 2026)

The owner: "Can we model and forecast race shape better? Expected leader, pace pressure, race shape, run styles,
early position, late position. Which race setup benefits which dogs? Recency in terms of sectionals, run style, early
position. Full simulations; Monte Carlo, Kalman, Black Scholes, Markov chains." Ledger `greyhound-pace-audit-1114`.
Same data, splits and rules as section 60. Races with every runner's sectional: 41,605. Early position is the rank
of the sectional, and the leader is the fastest sectional.

**The expected leader** (conditional logit on who leads; eval 20,661 races, uniform 1.66822):

| Model | Log-loss | Leader picked |
|---|---|---|
| Last sectional figure (par by track, trip, trap) | 1.57480 | 32.7% |
| Mean of last 3 | 1.52331 | 36.6% |
| Recency-weighted (half-life 2 runs) | 1.49682 | 38.8% |
| + trap | 1.46728 | 40.2% |
| + early-position history (weighted rank, lead rate) | 1.43936 | 40.8% |
| + break and early-pace comments | 1.43428 | 41.0% |
| + the neighbours' early pace | 1.43377 | 41.0% |

Recency matters: a half-life of 2 runs beats the mean of 3 (-0.026). Early-position history and the trap add as
much again. The neighbours add almost nothing.

**Does the shape decide who wins?** Leading is worth a great deal once it happens: the early leader wins 48.4% (the
early-rank to finish matrix below), from 40.8% at Dunstall Park to 57.1% at Star Pelaw (63.2% on 106 races at
Suffolk Downs). Forecasting it adds a little: on the finish (eval 20,555 races), the whole-race figure alone scores
1.62611 and with the expected-leader chance 1.62392.

| Early rank | Won | 2nd | 3rd | 4th | 5th | 6th |
|---|---|---|---|---|---|---|
| 1 | 48.4% | 21.7% | 12.6% | 8.6% | 6.3% | 2.5% |
| 2 | 22.8% | 27.1% | 19.4% | 14.5% | 11.8% | 4.5% |
| 3 | 13.0% | 20.4% | 22.5% | 20.5% | 17.0% | 6.7% |
| 6 | 4.2% | 9.1% | 15.0% | 20.0% | 24.5% | 27.2% |

Once the expected leader is in, these add almost nothing: the run-in figure, positions gained, the pace-pressure
interactions (1.62411), and the leader drawn on the rails or wide (1.62340; the leader's chance in trap 1 +0.27, in
trap 6 -0.23). Neither the expected leader's win rate (22.7% lone, 22.1% in a duel) nor the back-runners' (16.6%
against 16.9%) moves with how contested the lead is. **Pace pressure, as measured here, does not decide races in
greyhounds**; the first bend does.

**Run styles** (from earlier days, by weighted early rank): leaders win 21.2% and lead 39.8%; back-runners win 16.7%
and gain 0.85 places. A dog's early index correlates 0.59 with its own six runs later: the style is stable.

**Simulation.** A fitted Monte Carlo (the run to the bend, a check for arriving level with and behind a
neighbour, the run home, five settings fitted on the winners' likelihood) scores 1.64917 on the finish against the
logit's 1.62340, and 1.58609 on the leader against 1.43377. It loses: its run-home noise sat at the grid's top. A
Markov chain is the early-rank matrix above; there is no bend-by-bend position in GBGB's data to chain further.
Black-Scholes prices an option on a random walk. Its sound part here, a diffusion of each dog's position to the
line, is what the simulator already is; it has no further use.

**What follows:** the leader model (recency-weighted sectional, trap, early-position history, comments) is the
candidate pace table. It is to be registered and tested against the live recipe in the fast loop, where `bd_p_lead`
and `xt_` already carry part of it.

## 62. The speed-figure table (14 Nov 2026)

The owner: "Continue with expected times and speed work. Implement". `greyhound/pit/speed.py` (columns `sf_`) builds
section 60's best figure as a point-in-time table:
- the calculated time with the beaten distance capped at 6 lengths;
- against a rolling standard (winners over 365 days);
- less an empirical-Bayes meeting variant;
- plus monthly offsets that link the tracks and trips, fitted on the dogs that moved before the month;
- half anchored on the field's strength before the race.

The sectional and run home get their own pars (by track, trip and trap; by track and trip) and their own variants.
Each dog's columns are read from its earlier days. On the local 16 months the build takes 8.6 s for 460,880 runs:
it figures 326,262 runs and 226,135 sectionals.

Tests: `tests/test_greyhound_speed.py` checks that results rewritten from the last day, or from a middle day, move
nothing on or before that day; that a card row gets what its run had; the cap; and a planted strong league. The
generic card-row and cut-build tests in `tests/test_greyhound_pit.py` also pass (81 tests).

Registered as `greyhound-speed-batch40-1114` before its run (`batch40_speed.json`: v_speed against the live recipe
v_league). The table is built on the full history first (greyhound-pit.yml, tables=speed).

**Batch 40 (run 43623423021, 110,788 runners, 1 Jun - 11 Nov 2026): a pass.**

| Arm | RMSE of log(BSP) | Diff vs v_league (90%) | z | Log-loss diff (z) |
|---|---|---|---|---|
| v_league (the live recipe, stack_ml) | 0.2858 | - | - | - |
| v_speed (+ the speed table) | 0.2833 | -0.0025 (-0.0029 to -0.0021) | -10.0 | -0.00017 (-2.2) |

By period: Jun-Aug -0.0028 (z -8.7), Sep - 5 Nov -0.0020 (z -5.3), after 5 Nov -0.0033 (5 days). The figure against
the field (`sf_vs`) is the model's 4th feature by importance. A release needs a retrain with the table in
`stack_model.PIT_TABLES`, its out-of-sample prices published, and the owner's word. It can be combined with the
sequence table (batch 39) in one registered release arm.

## 63. The speed and sequence tables together on the live recipe (batch 41, 14 Nov 2026)

Registered as `greyhound-speed-seq-batch41-1114` before the run; greyhound-fastloop.yml run 43637725706, 110,788
runners, 1 Jun - 11 Nov 2026.

| Arm | RMSE of log(BSP) | Diff vs w_league (90%) | z | Log-loss diff (z) |
|---|---|---|---|---|
| w_league (the live recipe, stack_ml) | 0.2859 | - | - | - |
| w_speed (+ speed) | 0.2831 | -0.0028 | -11.1 | -0.00013 (-1.6) |
| w_both (+ speed + sequence) | 0.2797 | -0.0062 (-0.0068 to -0.0057) | -19.0 | -0.00026 (-2.1) |

w_both against w_speed: -0.0034 (z -11.2), Jun-Aug -0.0029, Sep - 5 Nov -0.0042, the log-loss no worse. Both registered
readings pass: the release candidate is w_both. For scale, the whole step from the stack released on 13 Nov
(stack_m, 0.2885 in batch 37) to w_both is about -0.009.

A release needs:
- the two tables added to `stack_model.PIT_TABLES`, under a new recipe name;
- the sequence table's monthly network weights stored, so the card build reads them rather than refitting;
- a retrain (about 2.5 hours) and its out-of-sample prices for the early lay's forecast;
- the card build's memory checked;
- the owner's word.

## 64. Backtest overfitting and online learning (15 Nov 2026)

The owner: "Anything that will help our greyhound model here?" (a quant reading list), then "Yes work on all these that
are viable". Two tests were registered before they ran; both are offline on the saved fast-loop predictions.

**The probability of backtest overfitting** (Bailey et al. 2017; `research/greyhound/pbo.py`, ledger
`greyhound-pbo-cscv-1115`). 71 arms from batches 23-41, scored day by day on 1 Jun - 5 Nov 2026 (157 days in 16
blocks, 12,870 splits):

| Family | Arms | PBO on log price | PBO on win log-loss |
|---|---|---|---|
| Every arm | 71 | 0.0000 | 0.0003 |
| Release stacks (batches 24-41) | 20 | 0.0000 | 0.023 |
| Batch 26 screen | 6 | 0.0000 | 0.0005 |
| Batch 28 screen | 12 | 0.0000 | 0.0117 |
| Batch 30 screen | 8 | 0.0058 | 0.41 |

Picking by the price error on this window is stable. Picking by log-loss alone is not, where the gaps are tiny. This is
a check within one window, not a forecast of drift.

**A daily update of the final layer** (`research/greyhound/online_recal.py`, ledger `greyhound-online-recal-1115`).
The price layer is a slope, an intercept and a shrunk per-track shift; the win layer is a softmax temperature. Each
is refitted every day on the days before it and compared with the same layer fitted on June and frozen. Test 1 Jul -
11 Nov 2026.

| Arm | Window (days) | RMSE diff | z | Log-loss diff |
|---|---|---|---|---|
| live recipe (w_league) | 28 (the reading) | -0.0007 | -2.8 | +0.00001 |
| candidate (w_both) | 28 (the reading) | -0.0005 | -2.3 | +0.00004 |
| w_league / w_both | 14 | -0.0010 / -0.0008 | -3.5 / -3.0 | +0.00004 / +0.00005 |

**A fail on the registered bar**: the gain is real but small, under 0.0010, and absent in Jul-Aug. The frozen
calibration already captures most of it: it beats the raw predictions by 0.0012-0.0017. Not released.

**Meta-labelling** (a second model deciding which early-lay signals to act on) is not yet viable. There are about 650
matched live lays, and the paper lays rest on replayed fills the reconciliation does not trust. It waits for the paper
books' trusted fills.

## 65. The speed and sequence tables released to the live price (15 Nov 2026)

The owner: "Release". This releases batch 41's candidate (section 63: 0.2797 against 0.2859, z -19.0) as the live
recipe **stack_mls**: nineteen tables, the league stack plus the speed figures and the sequence table.

**The sequence table on the card.** Its network is refitted each month on races before the month. Refitting every
month from 2024 in each hourly price run would take one to two hours, so the fitted networks are now cached in the
store:
- the key is `greyhound/pit2/seq_models/<code hash>-<engine hash>/s<seed>/<month>.pt`;
- a month's network never changes while the code and engine are unchanged;
- the nightly build (now including seq) fits only a month not yet cached;
- the live card build scores the card's month from its cached network, holding only that month's rows.

Tests: a cached build equals a refitted one, and the card-only build gives each card row what the full build gives it.

**Order:**
1. Seed the cache from the release branch (greyhound-pit.yml, tables=seq,speed).
2. Merge.
3. Retrain (task train).
4. Run the prices.
5. Publish stack_mls's out-of-sample prices; until then the early lay's forecast reads stack_ml's.

The swap is 32 GB (section 56's memory log); the first price runs are watched for memory.


## 66. The BFSP forward tests read (25 Nov 2026)

The two forward tests registered on 10 Nov 2026, before any of their days existed
(`research/greyhound/experiments/bfsp_forward.json`, `bfsp_forward_stack.json`), read once on their registered date.
Every recipe was fitted on the days before 11 Nov 2026 and scored only on 11-24 Nov: 9,321 runners with a BSP over 13
days (RMSE of log(BSP)), 9,996 runners over 14 days (log-loss). z is the paired difference over its bootstrap standard
error by day. The feature cache was rebuilt for the run (refresh). The metric tables these recipes read (figs, form,
draw, bend) were rebuilt on the morning of 25 Nov by greyhound-pit.yml run 45563302345: that run's runner was shut
down at the `line` table, but each table is written as it is built.

**bfsp_forward.json** (greyhound-fastloop.yml run 45588067707; baseline live08, RMSE 0.4241, log-loss 0.43718):

| Recipe | RMSE log(BSP) | vs live08 (90%) | z | + per-track stretch | Log-loss | vs live08 | z |
|---|---|---|---|---|---|---|---|
| share08 | 0.4027 | -0.0214 (-0.0236 to -0.0195) | -17.3 | 0.3975 | 0.43462 | -0.00256 | -3.4 |
| share08_figs | 0.3756 | -0.0485 (-0.0529 to -0.0442) | -18.5 | 0.3710 | 0.43350 | -0.00368 | -4.4 |
| share08_best | 0.3675 | -0.0566 (-0.0607 to -0.0525) | -22.5 | 0.3614 | 0.43341 | -0.00377 | -5.3 |

The rule: share08_figs is adopted if its RMSE gain is 3 standard errors or more and its log-loss no worse beyond 1.
**It passes** (z -18.5; log-loss better, z -4.4). share08_best, read beside it under the same rule, also passes,
with the larger gain.

**bfsp_forward_stack.json** (run 45603386409; the same baseline):

| Recipe | RMSE log(BSP) | vs live08 (90%) | z | + per-track stretch | Log-loss | vs live08 | z |
|---|---|---|---|---|---|---|---|
| share08_best | 0.3679 | -0.0562 (-0.0600 to -0.0524) | -24.5 | 0.3617 | 0.43353 | -0.00365 | -4.9 |
| stack3_all3 | 0.3568 | -0.0674 (-0.0713 to -0.0635) | -28.2 | 0.3525 | 0.43267 | -0.00451 | -6.2 |

stack3_all3 against share08_best directly, from the same run's predictions with the fast loop's own pairing
(`greyhound/fastloop.py paired_bsp_rmse`, `paired_vs_baseline`):
- RMSE -0.0112 (-0.0132 to -0.0092), z -9.1.
- Log-loss -0.00086 (-0.00152 to -0.00021), z -2.17.

The rule: stack3_all3 is adopted if its gain over live08 is 3 standard errors or more and its log-loss no worse
beyond 1; its gain over share08_best decides between the two if both pass. **Both pass, and stack3_all3 beats
share08_best** on RMSE (z -9.1) with log-loss no worse (better, z -2.2): **stack3_all3 is the forward test's
choice.**

Its tree seeds stopped on the 1,650-second safety cap (`stopped_by: "time"`, result_stack3_all3.json), not on early
stopping. It passed even so; a fit run to early stopping might score better, not worse.

**Against the live price.** The live greyhound price has been the stack since 10 Nov 2026 (the owner: "move the live
greyhound pricing to the new model"), now stack_mlsitd: stack3_all3's form with the league, speed, sequence, Irish,
trials, draw and bend tables added (sections 54, 63, 65). This forward test confirms, on days no fit had seen, the step
the live price already took: the stack against the old live recipe (live08) and against the best single tree model.
It does not test stack_mlsitd itself; its own out-of-sample record is the locked holdout from 19 Nov. No change to
`greyhound/live.py` follows from this reading; any change is the owner's decision.

Both tests price these days worse than batch 18's test window (1 Jun to 5 Nov 2026: stack3_all3 0.3396). live08's
error is biased short (-0.081) and is worst on the outsiders (BSP 15 and over: RMSE 0.729, bias -0.516).

## 67. The live SP lay reviewed (30 Nov 2026)

The owner, 30 Nov 2026: "all 8 items" (the SP lay review). Two studies were registered before their runs
(`reports/research_ledger.jsonl`: greyhound-sp-lay-review-1130, 2 rules; greyhound-sp-lay-impact-1130, descriptive),
and a read-only check of Betfair's settlement (greyhound-sp-lay-unsettled-1130). Nothing live changed.

**The backtest, re-read on the 20-seed residual** (run 46388754526; cache 296fa691e4b2; folds 2024, 2025, Jan-May
2026; 64,910 lay_bottom10 picks; 2% off a gain; deflated Sharpe at 38,051 trials):

| Rule | Lays | Return on liability | 90% by day | t | Deflated Sharpe | Folds positive |
|---|---|---|---|---|---|---|
| lay_sp | 64,910 | +1.195% | +0.902 to +1.489 | 6.71 | 0.994 | 3 of 3 |
| lay_place_sp | 64,799 | +2.354% | +1.837 to +2.870 | 7.50 | 0.9997 | 3 of 3 |
| lay_sp_withdrawn (registered) | 1 | - | - | - | - | not readable |
| lay_place_withdrawn (registered) | 1 | - | - | - | - | not readable |

- **Place lay (item 1).** Positive in every field size, place SP band, win SP band, strength tier and fold. One split
  loses: place markets paying 3 places, place lays -25.6% (184 lays, 90% -34.8 to -16.4, t -4.57). This is a
  descriptive split read after the fact, not a registered rule.
- **Withdrawn races (item 3).** Betfair's price files list a removed selection in 2 of 120,092 races, so the backtest
  cannot answer whether to lay in a race with a removal: no data found. The live skip stays.
- **Sizing by strength (item 5).** Liability 3/2/1 by tier at the same mean: win t 6.58 against flat 6.71, place 7.14
  against 7.50, with a wider day. No gain; keep flat.
- **Fair-price cap (item 2).** No card-time BSP forecast covers the folds (20 stores probed, the earliest from
  1 Jun 2026): no data found, no cap rule read.
- **A day at GBP50 a lay, every pick, no daily limit** (74 a day a market): win and place together mean GBP131.34, SD
  GBP484.18, 5th percentile day -GBP610.79, worst day -GBP1,434.90, 38.6% of days below zero, worst 3 days
  -GBP2,240.53. The live trader's GBP1,000 worst-case limit takes fewer lays than this.

**Price impact and capacity (item 4)** (run 46389202508; 21-29 Nov live records). Books at the lay time are thin
(31 of 592 win lays had a book within 120 s). The picks drift out after the lay (log BSP over the mid at the lay
+0.0974, 90% +0.0230 to +0.1578), almost all of it the exchange's own move before the off (+0.0910); BSP against the
last pre-off mid +0.0058 (-0.0169 to +0.0265): no measured SP impact. The SP pool (Exchange Stream SP_TRADED, 9 days):
win laid runners SP backs median GBP704.01, SP lays GBP97.17, our GBP50 a median 51.5% of the SP lays; place laid
runners SP backs median GBP128.69, SP lays GBP54.27, our share 92.1%. **The place lay is capacity-bound: a stake rise
there would be most of the place SP pool.**

**Back side (item 6)** is registered in the residual forward test (back_top10, read with lay_bottom10 at its dates).
**Refit challenger (item 7)**: greyhound-sp-offset-challenger-1130, paper only. Its first refit ran 1 Dec 2026 (run 46568782445, 04:00 to 04:43 UTC): 316,102 races, 20 seeds, 406 features, code and cache hash 296fa691e4b2, 47 touched races left out; the cutoff is 30 Nov but the last race with a BSP in the cache was 28 Nov (fit_to 2026-11-28; the 29 and 30 Nov BSPs were not yet joined). Its first serve (run 46602528819): 102 races, 572 runners, code_changed_since_freeze false; picks back_top10 49, back_top5 27, back_top2 13, lay_bottom10 53, lay_bottom5 30, lay_bottom2 7 (greyhound/sp_offset/challenger/served/2026-12-01.csv). The frozen forward model is unchanged.

**The markets never found settled (item 4)** (run 46389272387, read-only). Six markets in three races (22, 23 and
25 Nov) had every runner removed: Betfair lapsed the 22 Nov lays and voided the 23 and 25 Nov lays (profit 0.0).
Nothing is paid or owed and no money is missing; they read as unsettled only because the reconcile asks Betfair for
SETTLED bets alone.

**A future win stake step (registered, not started)** (the owner, 1 Dec 2026: "keep GBP50", "register anything needed if we wanted to increase in future"; ledger greyhound-sp-lay-size-step-1201). The win lay stays at GBP50. A step would be GBP50 to GBP100 on the win lay only, on the owner's word, with the daily limit set by the owner. Before it: a read-only check of the spare SP back money per pick (a GBP100 lay must fit on at least 90% of picks). After 20 racing days: the SP's move against the last pre-off mid on our lays, against the GBP50 reading (+0.0058, -0.0169 to +0.0265); keep GBP100 if the rise is under +0.005 and its 90% upper bound under +0.012, else back to GBP50. GBP200 only after a pass, the same way. The place lay stays at GBP50.

## 68. The favourite back's registered gate read (2 Dec 2026)

The forward test registered on 10 Nov 2026 (`reports/preregistration_greyhound_fav_back.md`; section 39) read once,
exactly as registered (`research/greyhound/fav_back_gate.py`, greyhound-api-research.yml task fav-back-gate, run
46855214861; ledger greyhound-fav-back-gate-1202, written before the run). The live model's prices
(`greyhound/live/predictions/<day>.csv`, the winner from the recorder's final book), the limit study's walk-forward
forecast at the first traded book (panel 7 Oct to 1 Dec, 55 days; forecast on 48), the recorder's books re-timed.
Test days: the first 20 from 11 Nov (11 to 30 Nov; every day had live prices).

| Rule | Matched backs | Return on the money at risk | 90% (by day) | Mean CLV vs the SP | Verdict |
|---|---|---|---|---|---|
| Market favourite, back at the forecast SP x 1.20, strict, closed at the SP (gated) | 777 (2,474 orders) | +2.89% | +0.79 to +4.90 | -0.085% (stake-weighted +2.70%) | **FAIL** |

**FAIL, as registered.** The return leg passes (above zero, interval above zero, 777 backs against the 300 needed),
but the registered CLV leg, the matched backs' mean CLV against the SP, is -0.085%, below zero. Stake-weighted
(stakes to win GBP100, larger on the shorter prices) the CLV is +2.70%: the short-priced favourites beat the SP and
the longer ones did not. The registered test reads the plain mean, so it fails. The deflated Sharpe (the ledger rule,
reported beside the verdict) cannot be computed on 20 daily periods (fewer than 30). 16 of the 20 days were positive
(the worst -GBP117.81 on 12 Nov, the best +GBP219.02 on 13 Nov).

Beside it, not gated (read as registered, decided nothing):

| Variant | Trades | Return | 90% |
|---|---|---|---|
| The model's favourite (forecast x 1.20, strict, closed at the SP) | 622 | +8.79% | +5.94 to +11.50 |
| The 10% margin | 1,368 | -0.91% | -2.23 to +0.36 |
| Greened in the last book | 777 | +0.28% | -0.94 to +1.42 |
| Held to win | 777 | -12.09% | -21.24 to -1.63 |

The model's favourite is the strongest line, as it was in the study (section 39: +9.20% on the holdout), but it was
not the gated rule; reading it now as a pass would be choosing after the fact. It can only be used through a new
pre-registration with its own forward days. Holding to win loses; greening in the last book makes nothing. Nothing
bets: any live back trader is the owner's decision.
