# racing² - Ante-post review and QA, 28 Dec 2026

The owner: "Perform a multi agent review and QA. Can we improve our antepost model and make it profitable?"

**Answer: the forecasts can be improved. The trade can't be made profitable with the data we hold.** Backing on Betfair
and laying off later earns about nothing before costs, so there is no profit for cheaper execution to uncover.

**How it was done.** Seven independent reviewers (data, leakage, trading simulator, economics, execution, model,
outside evidence), then two verifiers told to refute them with their own code. 61 defects and 42 ideas were checked.
Every finding, verdict and script is in `reports/antepost_review_1228/` (`findings.json`, `scripts/`). The data is the
artifact of [run 52258298161](https://github.com/tomwilson41986/ashcroft/actions/runs/52258298161). New ideas were
developed on races to 31 Dec 2025 only; 2026 was used only to audit the published tests. Intervals are 90%, resampling
whole races.

## 1. Why it doesn't make money

| Test | Return per GBP1 | Source |
|---|---|---|
| Trade-out rule, 2026, as published | -22.5% (registered), -22.9% (28 Dec spreads) | ledger `antepost-tradeout-1123`; `own_check.py` |
| Same 327 trades with **no costs at all** | **+1.1% (-3.0% to +5.5%)** | `own_check.py`, `verify_qa/v3.py` |
| Same rule, Jul-Dec 2025, no costs | -1.8% (-8.9% to +5.7%) | `verify_qa/v3.py` |
| Best "expected value" selection, prices up to 20, laid at the SP, no spread (Jul 2024 to Dec 2025) | -7.6% to +2.0% across builds, every interval but one covering zero | `verify_qa/v7.py`, `v7q.py`, `verify_edge/v2.py` |
| Same, at the measured best back | -10.1% to -1.2% | same |

- **Better forecasts didn't help.** Putting the improved models into the same rule moved it from -1.2% to -4.3%
  (`verify_edge/v2.py`). The difference is within noise, but the hoped-for gain didn't appear.
- **It is small.** At 206 to 427 bets a year and about GBP17 to GBP27 available a bet, a 5% edge, which nobody has
  found, would be worth roughly GBP200 to GBP600 a year (`verify_edge/v3.py`). Proving it would take 4 to 6 years.
- **One cell looked good and must not be used:** +16.9% on 67 bets, one of 18 read. It vanishes with another seed.

## 2. What was wrong in our work

None of these turns a losing rule into a winning one.

| Fault | Effect | Status |
|---|---|---|
| The -64% / -66% result for backing on expected value is not a real measure: 99 of its 130 bets were at a last price of 990 or more | At measured entry prices, without the wrong markets: -29.6% (-47.7% to -4.1%). Still a fail | Reported here |
| The last traded price sits at the best back, not mid-spread as the code assumed | Trade-out -18% to -20%, not -22.5%. Still a fail | Reported here |
| 7 place and "without the favourite" markets were treated as win markets, and 2 races with no winner were scored | One place market gives 45% of the price model's published gain. Its PASS is now doubtful: no gain over a simple line in Jul 2024 to Dec 2025 (-0.0014, -0.0064 to +0.0043) | Needs a new registration |
| The turn-up model stopped training too early, because balloted-out horses are settled differently by year | Most of the calibration failure. The skill is real but about 3% over the baseline on horses that can be backed, not 14% | Needs a new registration |
| The weekly look-back chose its exit day with hindsight, and marked-out picks dropped out of its total | See section 5 | **Fixed** |
| The weekly job rescored tests registered as "read once", so their numbers drifted | -66.0% became -63.8% | **Fixed**: they run only on request |
| The resting-order paper test was described as registered. It never was, and no job runs it | No forward test of it is running, and it could not reach a verdict: about 6 fills in 82 days against a bar of 100 | **Corrected** in `antepost/paper.py` |

What held up: the ran/lost labels (every one of the 452 winners found running), the 1.0-price fix, and the published
numbers, which reproduce exactly.

## 3. What improves the forecast

Checked by the verifier on 2024-25 races, walk-forward, on horses that can be backed (`verify_edge/v1.py`, `v2.py`):

| Turn-up model | AUC | Calibration error |
|---|---|---|
| Now | 0.772 | 0.024 |
| Predict "ran" on its own, add the horse's other ante-post entries, average with a simple model | 0.788 | 0.012 |

- Log loss falls by 0.017 (0.013 to 0.022). The biggest single gain is knowing where else the horse is entered.
- Next in line, unmeasured: the entry, forfeit and confirmation dates. On six races, 99 of 119 mark-outs fell on such
  a day or the day after. No source of the entry lists themselves has been confirmed.
- Worth building only if the forecasts have another use, such as knowing likely fields early.

## 4. Routes to a profit

| Route | Finding |
|---|---|
| Betfair back, lay in the ante-post market | Loses. Stop |
| Betfair back, lay at the SP | 10 to 17 points better than crossing the ante-post spread, still a loss |
| Resting orders inside the spread | Unproven. Filled orders tend to be the ones that then drift |
| Bookmaker back at Non Runner No Bet, lay on Betfair | The only structure that removes the non-runner loss. On 39 published quotes +3.7% (-8.6% to +10.4%), but -5.9% without one race. Quotes were typed from articles and not all rechecked. Needs unrestricted bookmaker accounts |

**Recommendation:** stop looking for entry and exit rules on this history. If the owner has bookmaker accounts that
can get on, log Non Runner No Bet prices for Cheltenham 2027 beside the Betfair book once firms offer them (in 2026
they started around 30 Jan to 3 Feb), and read that once under a new registration. If not, park the trading and keep
only the recording.

### Just backing the picks, with no lay

The owner, 28 Dec: "how about just backing these horses?" **No: it loses more than laying them off.** Registered before
the run (ledger `antepost-straight-back-1228`), read once, on `straight_back.json`. The picks are the look-back's (60 to
14 days out, P(ran) at least 0.6), at the measured best back.

| Races | Bets | Won | Backed and left to run | Same bets laid at the SP |
|---|---|---|---|---|
| Jul 2024 to Dec 2025 | 830 | 90 | -18.9% (-29.7% to -7.9%) | -9.5% |
| 2026 to 24 Oct | 326 | 40 | -31.0% (-45.6% to -14.9%) | -7.9% |

At prices up to 20 it lost 11.8% and 22.2%. The Non Runner No Bet quotes, backed and left to run, returned +27.8% on 39
quotes, but only 3 won and the range is -45% to +74%; at prices up to 20 they lost 39.1% on 26.

### The Cheltenham 2027 price log

`sources/cheltenham_nrnb.py`, daily job `cheltenham-nrnb.yml`: every firm's price for each Festival race beside
Betfair's and Matchbook's, from the owner's Oddschecker feed. First read, 28 Dec 2026: 26 races, 23 firms, 12,934
prices, no duplicates; Betfair's price was beside 69% of the bookmaker prices. The Arkle and the Plate were not listed.
- **Not running yet.** It needs the repository secret `PARSE_API_KEY`, which is missing, and its schedule starts once
  this branch is merged. Prices go to the private store, not to this public repository.
- **Terms.** The page doesn't say which prices are Non Runner No Bet. Those come from
  `data/antepost/nrnb_terms_2027.csv`, one sourced line a firm. It is empty: no 2027 offer was found on 28 Dec.
- **Unverified.** Betfair's price on that page looks to be net of 2% commission. Oddschecker's terms have not been read.
- **It is a log, not a bet.** The owner's rule of 1 Nov 2026 is no bookmaker bets (`research/queries/done/parse_horses_1102.py`).

## 5. The look-back, corrected

The exit is now the last look before the market closes (the snapshot 3 to 2 days out). If the horse can't be laid
there, the position is held to the SP. On the 9 settled picks (4 races) trading out returned -GBP0.22 (-2.4%, -42% to
+30%), not the -GBP1.14 (-12.6%) reported each week since 4 Dec. Holding is unchanged at +GBP0.37 (+4.1%, -39% to
+39%). Source: [run 52266194901](https://github.com/tomwilson41986/ashcroft/actions/runs/52266194901),
`antepost_recent.json`. Nine picks are too few to say anything about the rule.

## 6. Not checked

Anything needing the database or the raw stream files, real queue position or fills within a day, most bookmaker
quotes and web claims at source, and whether Betfair really changed how it settles ballots.
