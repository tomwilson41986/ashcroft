# Automated trading on the Betfair win markets

The owner asked (28 Sep 2026) for betting to be automated: predictions each morning, then trading the
UK and Irish horse-racing win markets on our prices and the market's liquidity, backing overlays and,
where it helps a race as a whole, runners at fair odds or a little under; and for a judgement between
Kelly and staking to win a set amount. This is where that stands.

## What the evidence says, in one paragraph

The model is not a better forecast of the result than Betfair's SP: against the market its Brier skill
is negative, and backing every runner at BSP loses about 3.4%. What it does forecast is **where the price
is going**. Beside the morning price it carries about half the weight in the best forecast of the BSP, so
a runner the model makes much shorter than its morning price tends to shorten. The money is in that move:
back early at the longer price, then close the position at BSP. That edge is established only on
out-of-sample research forecasts. It **has not yet been confirmed at bet time**: those forecasts are built
from result rows and may know race-day facts a 06:00 bettor does not (the final field, the going, the
jockey who rode), and the one live test so far ran on a broken pipeline (reports/clv_betfair_2026q1.md).

## Which staking: the backtest

`research/queries/staking_backtest.py` (research query run 36404629070) runs every strategy on the best
model's out-of-sample forecasts (the complete-careers pair gated with race_xent) against Betfair's real
morning prices, morning volumes, BSPs and results, 31 Dec 2025 to 31 Mar 2026: 2,551 races. Fills at the
morning price, each stake capped at a tenth of the runner's morning volume and £50, 5% commission.

| strategy | held to the result: ROI (90% CI), worst drawdown | traded out at BSP: ROI (90% CI), worst drawdown |
|---|---|---|
| rule (model ≥ 22% shorter than the morning price), level £10 | +8.1% (−3.4 to +19.8), bank ruined at its worst | **+12.7% (+11.2 to +14.1), 2.2%** |
| rule, stake to win £20 | +1.0% (−6.9 to +9.2), 32% | +7.5% (+6.3 to +8.7), 1.0% |
| value (pooled price ≥ 2% edge), level | +4.5% (−4.9 to +13.5), ruined | +9.9% (+8.8 to +11.1), 2.7% |
| owner's rule (value + favourite to 10% under fair), to win £20 | −0.9% (−5.6 to +3.5), 48% | +4.4% (+3.7 to +5.1), 1.5% |
| single-runner Kelly, a quarter | +7.0% (−1.2 to +15.8), 47% | +9.8% (+8.7 to +10.9), 2.3% |
| race-level Kelly (hedging underlays), a quarter | +2.9% (−2.8 to +8.7), 56% | +7.2% (+6.4 to +8.0), 2.4% |
| race-level Kelly on the raw model (not pooled), a quarter | −1.6% (−7.4 to +4.4), bank down 98% | +5.1% (+4.5 to +5.8), 3.1% |

What it says:

- **Trade out, don't hold.** Every strategy makes money when each position is closed at BSP, with
  drawdowns of 1-3% and about 6% of days losing. Held to the result, none is reliably positive and most
  have deep drawdowns. The owner's aim of limiting losing runs is met by trading out, far better than by
  backing favourites at fair or under-fair odds (which, held, turns the value strategy from +4.5% to −0.9%).
- **Level stakes on the tested rule** give the best return on turnover. Stake-to-win puts most money on
  favourites, where the move is smallest. Kelly grows a bank fastest in absolute terms only by staking far
  more, and only on the pooled price: Kelly on the model's raw probabilities ruins the bank held to the result.
- **Race-level Kelly** is the exact form of "back a slight underlay when it helps the race": it does so only
  when the underlay raises the bank's growth. It is available as a strategy, but it adds nothing here once
  positions are traded out.
- **Scale is set by liquidity** (research query `trading_capacity.py`, run 36412850300). On the runners the
  rule backs, a median of £504 trades all morning (10% of them under £149), and the long shots, where the
  edge per £ is largest, are the thinnest (£208 at 30+). The day's money comes later (median £11,963
  pre-play, the morning 4.6% of it), but by then the edge has gone: backed at the pre-play average price
  the same runners lose 11-13% per £. Realistic scale is a tenth of what trades on the runner all morning,
  capped at £25-£50 a bet: about £140-£210 profit a day on £1,200-£1,900 turnover (+11%); £100 caps about
  £310. Fills of hundreds of pounds a runner are not there.

## Other options tested (28 Sep): any price above the forecast, all the liquidity, smaller stakes on long shots

The owner asked about backing at any price above our forecast, taking all the liquidity, and staking
less on long shots. Research queries `trading_options.py` (1-3; runs 36410545194, 36411192738,
36411631298) score them on the same data, traded out at BSP.

**Where the edge is.** At £1 level stakes, by how far the morning price sat above the forecast:

| above the forecast | under 4.0 | 4-8 | 8-16 | 16-30 | 30+ | all prices |
|---|---|---|---|---|---|---|
| 0-5% | −0.4% | +0.8% | −3.5% | −4.8% | −12.3% | −2.3% |
| 5-10% | +2.6% | +2.4% | −2.7% | −3.6% | −3.0% | −0.3% |
| 10-22% | +3.3% | +2.7% | +0.1% | −3.3% | −1.0% | +0.7% |
| 22-42% | +7.0% | +5.6% | +3.4% | +3.7% | +9.0% | +5.1% |
| 42%+ | +7.7% | +10.3% | +10.5% | +14.8% | +34.2% | +19.1% |

Our forecast is not the break-even price: the morning price carries about half of what the BSP will
be, so a small overlay is mostly noise and loses to commission. It pays only on short prices, where
the forecast is sharpest.

- **Any price above the forecast** doubles the bets (8,692 against 4,476) for the same profit: +6.3%
  per £ against +12.7% for the 22% rule, 551 units against 566.
- **A threshold by price** (about 5% under 8.0, 22% from 8.0), chosen on one half of the window and
  scored on the other: +8.8% on 6,799 bets, 599 units: some 6% more profit for half as many bets
  again.
- **All the liquidity**: take every offer at or above the threshold price (a limit order at the
  forecast × 1.22, filled down the ladder), not down to the forecast itself: the offers between the
  two are the slices that lose. The historic files hold no order book, so how much that is can only
  be measured forward; a backtest's profit grows with the money taken only because it cannot see the
  price move that money would cause.
- **Long shots are not where the bank goes when trading out**: a big overlay on a long shot is the
  best bet of all; a small one is the worst. The cure is a larger threshold there, not a smaller
  stake. Tapering the stake by price (at £500 a runner, the 22% rule) cuts the profit from £186k to
  £114k (1/√price past 4.0), £72k (bands) or £55k (to win a set amount) over the 88 days, while
  halving the daily swings at best (the square-root taper: the best profit per unit of risk). Held
  to the result instead, long shots are where the bank goes, and the taper matters far more.

## The paper trader (built)

`auto_trade.py` with the `trading/` package reads Betfair's live markets and prices (read-only), plans each
race from the model's prices, and simulates every order against the order book as it stands: a back
fills at the prices offered at or above its limit, the rest lapses, and each fill is closed with a
simulated lay at BSP. Nothing is placed on the exchange: the package has no order-placing code.

- Non-runners: each race is planned over the runners still active on Betfair, the model's probabilities
  re-normalised over them, so a withdrawal shortens the model's fair prices as it shortens the market's. In the
  races that lost runners on 28 Sep that left the 06:00 prices about 5% from a full re-run's, against 15% left
  stale (research ledger, non-runners-0928).
- Settings: `trading/config.json` (strategy `rule`, level £5 stakes, trade out at BSP on the fill, window
  08:00-11:00 UK, limits), overridable by `TRADING_*` variables.
- Limits on every simulated order: stake, race, daily turnover and bets, daily stop-loss on settled
  results, price range, the market's matched volume, half the size offered at the price.
- Kill switch: the S3 object `trading/STOP` in the predictions bucket.
- Ledger: every simulated order and settlement, `out/trading/` and `s3://<bucket>/trading/paper/<date>/`.
- `python auto_trade.py --until 11:05` in the morning; `python auto_trade.py --settle` in the evening
  settles the day from the closed markets (winner, non-runner, BSP) and emails a summary.
- Tests: `tests/test_trading_bot.py`, `tests/test_trading_staking.py`.
- Schedule: `.github/workflows/paper-trade.yml` trades from 06:50 UTC (the trader waits for its window) and
  settles at 21:45 UTC (the live trader, live-trade.yml, at 22:25 UTC from 25 Oct), and either can be run by hand. GitHub runs scheduled and hand-run workflows only
  from the default branch, so it starts once this branch is merged. The ledger is also kept as the run's
  artifact. It needs the secrets the other Betfair jobs use (`BETFAIR_USERNAME`, `BETFAIR_PASSWORD`,
  `BETFAIR_APP_KEY`; the certificate secrets `BETFAIR_CERT` and `BETFAIR_KEY` if present) and the AWS ones.
- A delayed application key serves the paper trader, with two caveats: its prices lag the exchange (by
  up to a few minutes), so simulated fills are against a slightly old book; and it may leave out a
  market's matched volume, in which case that market is not held to the volume floor (the share of the
  size on offer still caps each stake). If the first ledgers show every market skipped as below the
  floor, set the repository variable `TRADING_MIN_MARKET_MATCHED` to 0.
- GitHub's runners are in the US; Betfair restricts access from some countries. The first scheduled run
  shows whether a runner can log in and read the markets; if not, the trader runs from a UK machine.

**The paper trader is the forward test.** It measures the edge at the prices actually on offer at the
moment of decision, on the card as known that morning. The criterion to go further, fixed now: after at
least three weeks and 1,000 simulated trades, the stake-weighted CLV and the settled traded-out return
both above zero with their 90% intervals clear of it.

## Live execution (the owner's decision, 30 Sep 2026)

The owner chose to trade live from the start, without a paper period, and set the limits; the session's
permission mode was changed by the owner to allow the work. `auto_trade.py --live` with
`trading/config_live.json` and the workflow `live-trade.yml` place real orders on the owner's account:

- **The rule** (`closing_clv`, trading/strategy.py): from 06:15 UK until 15 minutes before each race's off (the owner's
  decision of 1 Oct, kept on 7 Oct: "Let's not stop. We should just trade if we think the price is right"; 08:00-11:00
  UK before 1 Oct, the tested window; from 08:00 UK until 12 Oct) and never within 15 minutes of a race's off (the owner's limit), polled every
  minute, every runner of a race
  priced whole whose expected CLV at the best back price is at least +3% under the closing model
  (`model/race_book.py`; the model fitted without volume when the delayed key's feed carries none), with at least
  GBP100 matched on it when the feed reports matched money. Staked to win GBP400 before commission (the owner, 7 Oct;
  GBP250 until then).
- **From 9 Oct: the no-volume model, with top-ups under the GBP4,000 day limit** (the owner, 9 Oct). Every race is
  read by the closing model fitted without volume, whatever the feed carries (`closing_volume: false`), so no runner
  is held to the GBP100 floor; the ledger's reason reads "closing CLV, no-volume model" on the live key's feed. Each
  horse is topped up to win GBP400 (`topups: true`) and the day's stakes stop at GBP4,000 (`max_daily_turnover`),
  which keeps the top-ups in the morning. The owner first chose "No-volume model, first back only" (PR #142) on the
  live record; the replay of 1-7 Oct on the recorded books with GBP5,000 (research query
  `research/queries/done/strategy_replay_1009.py`, run 37900973153; ledger `strategy-replay-1009`) then put one back a
  horse well behind, and the owner switched (ledger `owner-rule-1009b`):

  | Rule, GBP400 to win, GBP5,000 | CLV x stake | After commission | CLV |
  |---|---|---|---|
  | **No-volume, top-ups, GBP4,000 a day (the rule)** | **GBP1,693** | **GBP1,425** | 6% |
  | As read (volume model on the live feed), top-ups, GBP4,000 a day | GBP1,637 | GBP1,398 | 6% |
  | No-volume, top-ups, no limit, nothing new after 12:00 | GBP1,502 | GBP1,379 | 6% |
  | No-volume, top-ups, no limit | GBP1,037 | GBP868 | 2% |
  | The rule of 7-8 Oct (as read, top-ups, no limit) | GBP892 | GBP827 | 2% |
  | No-volume, one back a horse, nothing new after 12:00 | GBP563 | GBP486 | 8% |
  | No-volume, one back a horse (PR #142) | GBP410 | GBP323 | 3% |

  One back a horse keeps the CLV but stakes a third as much (GBP13,500 against GBP27,000-46,000). The top-ups that
  lost in the live record were the late ones on the volume model; morning top-ups under the limit made +7% on 7 Oct.
  The no-volume model matches the trader on 1-5 Oct (the delayed feed) and leads on the live key's days (7 Oct: GBP312
  against GBP255 under the limit; GBP36 against -GBP103 without). With 8 Oct added (run 37996675992; ledger
  `strategy-replay-1009b`) the order holds: the rule GBP1,924 CLV x stake over 1-8 Oct (GBP1,602 after commission,
  6%; 8 Oct +GBP231), top-ups with no limit to 12:00 GBP1,681, top-ups with no limit GBP1,156, one back a horse
  GBP443. The recorded books carry no runner volume on most polls, so the replay reads the no-volume model either
  way; it cannot test the volume model the trader used live. With 9 Oct (ledger `strategy-replay-1010`) the rule reads GBP2,207
  over 1-9 Oct (GBP1,837 after commission); its first live day, 10 Oct, made +12.1% on the GBP4,000 (below).
- **From 13 Oct: predictions at 04:00 UTC, trading from 05:15 UTC** (the owner, 12 Oct: "can we start earlier?
  predictions at 04:00 UTC, trading at 05:15 UTC"). The Daily Predictions run moves from 06:00 to 04:00 UTC
  (predict.yml), the trading session from 06:50 to 05:15 UTC (live-trade.yml), and its window opens at 06:15 UK
  (`trade_from`; 05:15 UTC in summer time, 06:15 UTC once the clocks go back on 25 Oct). The night's price archive,
  which shares the UK runner, now stops by 04:50 UTC (betfair-prices.yml; 06:15 until then). Asked the morning GitHub's
  scheduler started the 06:50 session 33 minutes late (12 Oct, run 38217482072). No backtest covers backs before 08:00
  UK and the live record holds none (the earliest hour traded, 08:00 UK, made +11.7% on 10 Oct and +20.4% on 11 Oct);
  the evening-before books were too thin to trade (ledger `evening-before-1007`), so the earliest books may give few
  backs. The day limit of GBP4,000 bounds the stake, and the check-ins score the 06:15-07:59 backs on their own.
- **The owner's cap on the top-ups from 22 Nov: 3** ("Cap 3 top ups per horse", 21 Nov 2026): **a horse takes its first
  back and at most 3 top-ups** (`max_topups: 3`). Evidence (ledger `phase5-reductions-1119`): every live fill since 30 Sep
  scored after its horse's non-runner reductions, by the fill's number on the horse: 1st top-up +6.07%, 2nd +3.88%,
  3rd +1.94% (+0.68 to +3.25), 4th +0.43% (-1.15 to +1.90), 5th -1.46% (-3.07 to +0.10), each fill taking its horse's
  whole cut (a floor for the later fills). The 5 below stood from 22 Oct to 21 Nov.
- **The owner's cap on the top-ups from 22 Oct** ("cap the top-ups at 5", after research query replay_1020, ledger
  `replay-1020`): **a horse takes its first back and at most 5 top-ups** (`max_topups: 5`; the count is each horse's
  matched backs of the day, rebuilt from the ledger and from Betfair's own record of the orders when a session starts
  again). Replayed through the trader's code 12-19 Oct with the ladder: CLV x stake GBP3,091 (10.7%) against GBP2,711
  (9.0%) uncapped, GBP2,994 against GBP2,611 after commission, ahead on 6 of 8 days, the smallest spread of the arms
  (sd GBP213 a day): the day's money goes to more horses' first backs (1,110 horses against 870) instead of the 6th and
  later top-ups, which closed at -3% to -5% (`topups-1020`). The QA of 21 Oct (`qa-1021`) found the morning prices
  nearer the close since 14 Oct, so the first look at a price matters more.
- **The owner's maximum price from 21 Oct** ("set the max price to 200", after research query longshots_1020, ledger
  `longshots-1020`): **nothing is backed over 200** (`limits.max_price`, 1000 until then, Betfair's highest). The
  question came from GBP15 at 1000 on Cherry Amber (Yarmouth, 20 Oct; our price 328, the closing model's expected BSP
  853, expected CLV +17%, the GBP15 floor setting the stake). By the price backed at, 30 Sep - 19 Oct: under 5 GBP33,635
  (42% of the money) at +0.5% CLV, +GBP395; 21-50 +9.5%, +GBP550; 50-100 +26.7%, +GBP315; 100-200 +21.6%, +GBP68; over
  200 8 horses, GBP29, -5.1%. Over 200 the lay at the SP can outrun the SP's money: GBP15 at 1000 lays GBP14,985 of
  liability, and on 19 Oct (Suspect One, Gowran Park) the market matched GBP5,239 of SP lay liability, so a third of the
  lay filled and the loser cost GBP9.76. The long prices to 200 stay: they carry the best CLV.
- **The owner's ladder from 21 Oct** ("implement the ladder", after research queries depth_refill_1020,
  benter_blend_1020, blend_ladder_replay_1020 and day_limit_replay_1020, ledger `depth-refill-1020`,
  `benter-blend-1020`, `blend-ladder-replay-1020`, `day-limit-replay-1020`): **each back's limit is the lowest of the
  three best backs still at expected CLV >= 3% at its own price and at or over the guard** (`ladder: true`), so one
  order takes the levels below the best back too, each at its own price, up to the stake the horse still wants. The
  best back is thin (median GBP2.72 on a first back, GBP3.08 on a top-up) and taken whole in 83% of fills; after it is
  taken the best back is 2-2.5% lower at the next read and our price back at the top 30-43% of the time with a median
  GBP0 at it, and a fill that left money on the level got no better next price (so no drip feeding). Replayed through
  the trader's code, 12-18 Oct at GBP4,000 a day: CLV x stake GBP2,388 (9.0%) against GBP2,131 (8.0%) at the best
  back only, GBP2,206 against GBP2,002 after commission, ahead on all seven days. The same replays kept the served
  closing model (a blend refitted on the trader's books with weights by spread made GBP1,878; Benter's blend to the
  winner adds nothing beyond the BSP), no bar on the top-ups (6%: GBP1,822) and the GBP4,000 day limit (the owner asked
  whether to lift it: GBP6,000 GBP2,159 at 5.6%, no limit GBP2,085 at 4.2% on GBP49,509; the money past the first
  GBP4,000 goes on later races at about level CLV and the account's own money binds).
- **The owner's guard from 20 Oct** ("implement the guard now", after research queries liquidity_1020 and
  below_model_1020, ledger `liquidity-1020`, `below-model-1020`): **never back, first back or top-up, where the best back
  is under the model's own predicted BFSP** (`min_move: 0.0`, ln(best back / predicted BFSP) >= 0). Of 6,210 fills of
  10-19 Oct, 103 (GBP782, 2.1%) went in under the model's price: first backs GBP272 at +5.2% CLV, top-ups GBP510 at
  -1.8%, and the top-ups after a thin top price (the best back over 10% above the second) GBP31.53 at -29%. The same
  queries found the thin books themselves closed best (a lone better price on top +33.8% CLV, GBP5 or less offered
  +6.1%), so no guard on the size offered; and the larger leak in the top-ups at 10-50% over the model's price
  (GBP24,369 at about -1 to -2%), which the replay tests. Merged during the session of 20 Oct (started 05:25 UTC), so
  21 Oct is the first day on it.
- **The owner's staking from 17 Oct** ("implement these changes", after the review of that day, ledger
  `strategy-review-1017` and `stake-scheme-replay-1017`): to win GBP400 at the price now, **at least GBP15 and at most
  GBP200 a horse** (`stake_floor`, `limits.max_stake`), and **top-ups to that stake at the price now**
  (`topup_to: stake`): a horse that has shortened since it was backed is topped up to the stake that wins GBP400 at
  its new price, one that has drifted is not (until then the top-ups filled what was left to win at the prices
  matched, which bought more of the drifters). The review of 30 Sep - 17 Oct (2,270 horses, GBP72,348): the to-win
  stakes put the most money on the short prices, whose CLV was the weakest (stakes of GBP200-300, median price 2.4,
  -1.5%), and a few pounds on the long prices, the best band (21 and over +11.7%, GBP806 of the GBP1,686 before
  commission on 9% of the money); the replay of 1-15 Oct (GBP4,000 a day, the sizes recorded, Betfair's settled
  prices): this staking GBP5,776 after commission, sd GBP372 a day, worst day -GBP40, against the rule's GBP4,950
  (worst -GBP43); stakes in proportion to the expected CLV GBP5,649-5,748 (worst -GBP100 to -GBP180); level GBP25 /
  GBP40 a horse GBP3,804 / 4,735. The same review kept the rest: the lay at BSP (the backed horses win as the BSP says,
  A/E 1.02; the model adds nothing to the BSP once it is known; holding every horse GBP550 with a worst day of
  -GBP1,239), no lay before the off (the best lay 30 s before the off is 2.2% over the BSP: -GBP130 against GBP1,555),
  and no price cut-off (the long prices are the best band).
- **The owner's limits**: at most GBP300 a bet until 17 Oct (GBP200 a horse from then, above) (the day's whole stake on a horse), no limit per race, GBP4,000 of
  stakes a day from 9 Oct (above) and no stop time. From 7 to 9 Oct there was no day limit: the account's money was the
  only limit (the owner, 7 Oct, below). The day limit
  was GBP4,000 to 7 Oct; that day the owner lifted it, put it back with the bigger target, weighed a stop time in its
  place, and settled on neither. No limit on the number of bets (the owner, 2 Oct; a cap of 250 a day, set when the
  trader was built, stopped seven backs on 1 Oct).
  The to-win target stayed at GBP250 until 7 Oct (the owner asked, 2 Oct): 1 Oct replayed at GBP300-500, settled on every horse,
  was worth less with the account's money, since the funds bind before the book and a bigger target buys top-ups at
  a fraction of the CLV of the first fills (reports/other_markets_and_stakes_1002.md, ledger
  `stake-uplift-replay-1002`, `stake-uplift-replay-full-1002`).
  **Replayed on 1-5 Oct** (7 Oct, after the owner added funds and lifted the day limit; research-query run
  37588620637, ledger `stake-target-replay-1007`), the replay at each day's own balance came within GBP16 of the real
  days: GBP250 to win, +GBP482.51 after commission, against the real +GBP466.94. CLV x stake (the expected profit,
  before commission) over the five days:

  | GBP5,000 in the account | Staked | CLV x stake | Result after 2% | Ahead of GBP250 on |
  |---|---|---|---|---|
  | GBP250 to win, GBP4,000 a day | GBP18,981 | GBP899 | +GBP612 | |
  | GBP250, no day limit (GBP8,000 never reached) | GBP23,161 | GBP895 | +GBP535 | |
  | **GBP400, GBP4,000 a day** | GBP19,319 | **GBP1,314** | **+GBP1,061** | every day |
  | GBP400, GBP8,000 a day and GBP600 a bet | GBP34,302 | GBP1,011 | +GBP466 | |

  - Beyond GBP4,000 a day the stake goes on the afternoon's entries. At GBP250 the extra GBP4,180 earned nothing.
  - A bigger target under the limit spends the day's money on the morning's horses: the last back came at 10:34-14:19
    UK at GBP400, against 13:12-20:02 at GBP250.
  - At the account's own balance (the money binding), GBP250 was best: GBP670 against GBP563-620.
  - These are five days on the delayed key's books. 6 Oct (its afternoon at +4.7%) and the live key's days are added as
    their price files arrive.
  - **The owner's decision (7 Oct): GBP400 to win**, from the trader's next start, with no day limit and no stop time.
- **A stop time, weighed and not taken** (7 Oct). The owner asked "after what time should we stop betting or trading?
  I'd suggest that time is the decision point, not balance". The replay below put the best stop at 14:00 UK, and the
  owner decided against any stop: "Let's not stop. We should just trade if we think the price is right" (ledger
  `time-cutoff-replay-1007`, `stop-1400-1007`, `no-stop-1007`). The open question it leaves is whether the rule's
  expected CLV is as right in the afternoon as in the morning: entered after 14:00 the real backs closed +0.8% where
  the rule asked for +3% expected. Research-query runs 37607762394 and 37609290495: each recorded day (1-5 Oct; 6 Oct
  waits for its price file) replayed at
  GBP400 to win with each stop time and no money limit, at the account's own size: Betfair refused the first back for
  funds at 10:54 UK on 7 Oct with GBP3,572 open and no race yet run, so the account held about GBP3,578.

  | Stop new bets at (GBP400, GBP3,578, 1-5 Oct) | Staked | CLV x stake | Result after 2% |
  |---|---|---|---|
  | 11:00 | GBP14,093 | GBP1,022 | +GBP945 |
  | 12:00 | GBP16,120 | GBP1,019 | +GBP896 |
  | 13:00 | GBP17,194 | GBP1,190 | +GBP1,032 |
  | **14:00** | GBP19,569 | **GBP1,203** | **+GBP1,044** |
  | 15:00 | GBP23,438 | GBP1,017 | +GBP844 |
  | 16:00 | GBP26,100 | GBP989 | +GBP791 |
  | to the last race | GBP30,367 | GBP912 | +GBP662 |
  | to the last race, GBP4,000 a day | GBP19,331 | GBP1,165 | +GBP989 |
  | GBP250, GBP4,000 a day (the rule to 7 Oct) | GBP18,919 | GBP882 | +GBP599 |

  - The money binds in the morning (56 horses held for funds by 12:00 over the five days) and comes back as the first
    races are run; the backs it buys from 12:00 to 14:00 are the morning's horses it could not afford, still well
    priced. After 14:00 the value fades.
  - The real backs of 1-6 Oct (GBP250 to win, the CLV at the BSP the day settled at) agree: entered 08:00-11:59 UK
    +8.1% (GBP10,007 staked), 12:00-13:59 +9.1% (GBP2,305), after 14:00 +0.8% (GBP8,447).
  - With GBP5,000 in the account the best stop was 12:00-13:00 (GBP1,268 and GBP1,265 against GBP859 to the last
    race): with more money the morning buys more, and the afternoon is top-ups at worse prices.
- **Orders**: a back is a limit order at the price read, FILL_OR_KILL (at least GBP2), so nothing rests in the
  book; each matched back is laid at once at the Betfair SP for its winnings (MARKET_ON_CLOSE, liability stake x
  (price - 1)), so the price's move is kept whatever the result. A refused lay is sent again each minute, five
  times at most; nothing is ever cancelled (the open lays are the hedges).
- **Never twice**: every order is on record at once (the ledger, copied to S3 after each); a session that starts
  again takes up the day from the ledger and from Betfair's own list of the orders (listCurrentOrders), and a lost
  reply is settled by that list before anything else is sent. An order whose fate cannot be read stops the day.
- **The switches**: the repository variable `TRADING_LIVE` must be `yes` for any order; the job runs only on the UK
  runner named by `BETFAIR_RUNNER` (Betfair refuses GitHub's own runners). To stop at once: cancel the running
  "Live trading" run, or create the S3 object `trading/STOP` (no new bets within a minute). To restart (a new rule
  takes effect at the next start): cancel it and run "Live trading" again with mode `trade`; it takes up the day from
  its ledger. The market recorder may take the runner in between, but it gives way to the waiting run within a
  minute or two (from 7 Oct; that day both restarts waited behind it from 11:07 to 11:57 UTC).
- **Settlement**: each race is settled from Betfair's record of the settled bets (listClearedOrders): what Betfair
  paid on every back and every lay at SP, and the SP the lays matched at (the CLV), with commission at 2% of the
  race's net winnings, the account's rate (the owner, 2 Oct; on 1 Oct the day's settled result at 2% met the account's
  balance to the penny). Each back is scored at the price Betfair settled it: less, where a horse withdrawn after
  the bet brought a reduction factor, and so the price to set against the smaller field's BSP (from 2 Oct; on 1 Oct
  the price as matched overstated the day's CLV by about half a point). Betfair settles a race some minutes after
  it is run and the race waits until then: the
  delayed key's feed carries no SP, and on the first live evening (30 Sep) settling from the feed counted every
  lay as nothing. The evening job settles such a race again from Betfair's record; the old rows stay in the ledger
  as `unsettled`.
- **The record**: s3://$ULTRA_BETTING_S3_BUCKET/trading/live/<day>/ (ledger and summary), emailed after the
  morning session and after the evening settlement (each race's result, the BSP, the CLV, commission on the net).
- **Short of funds** (the owner, 1 Oct: "hold and then continue trading later when balance is back up"): a race's
  stakes come back only once it is run, so a morning's backs can use up the account's balance (on 1 Oct Betfair
  refused new backs from 10:19 UK, after GBP1,455 staked; a lay at SP on a horse already backed added no exposure).
  Refused for want of funds, the trader holds new bets for five minutes, reads the account's funds
  (getAccountFunds, read-only), and trades again once they are back, staking no more than the account has; the lays
  at SP that hedge the backs already matched still go. Each refused order is kept with Betfair's own reason, and the
  summary and email carry the funds at the start and the end of the session.
- **To 15 minutes before each off** (the owner, 1 Oct, and again 7 Oct: "We should just trade if we think the price is
  right"). The owner, 1 Oct: "You can trade right up until 15 minutes before race start. Just use what's in the
  balance": the session trades every race from 08:00 UK until 15 minutes before its off, with the
  balance as the races are run and their stakes come back. It is a choice made knowing the Jan-Mar test: entered near
  the off with the morning's closing model the rule lost (late-entry-0930: CLV -5.8% on the delayed key's feed, about
  GBP87 a day), against +5.3% for the morning's entries. The summary and email score the bets entered by 11:00 UK
  apart from the later ones (`clv_entered_by_11_uk`, `clv_entered_after_11_uk`), so the live record answers it. One
  runner serves both, so on a trading day the trading job runs the market recorder beside the trader (read-only; the
  trader's own books go to `books_trader.csv`), and the recorder's own run after the last race takes the evening's part.
- **Every back can be laid**: Betfair takes no lay at SP under GBP10 of liability, so no back is sent whose winnings,
  with what the horse has unhedged already, would be smaller, and every fill is at least that (minFillSize); on
  1 Oct two such fills, GBP15.37 of winnings between them, were left without a lay (one was laid with the afternoon's
  top-up; the other's horse won).

**The first live session** (30 Sep, a test the owner chose; ledger `live-first-session-0930`). The session ran at
Kempton, 19:00-20:30 UK, and entered 28 to 118 minutes before each off, a window the backtest never tested.

| Race (UK) | Horses | Staked | Result |
|---|---|---|---|
| 19:00 | 11 | GBP121.94 | +25.70 |
| 19:30 | 3 | GBP180.63 | -1.36 |
| 20:00 | 5 | GBP59.91 | +15.21 |
| 20:30 | 9 | GBP186.51 | -2.08 |
| **Total** | **28** | **GBP548.99** | **+37.47** |

- 38 of the 45 backs sent were matched, and every matched back was laid at the SP.
- The result is after GBP2.15 commission, at 5%; at the account's 2% it was GBP0.86 and +38.76.
- Our prices beat the Betfair SP by +18.4%, stake-weighted.
- Four of our horses won. A winner laid at the SP nets nothing, so the night kept about 40% of the roughly GBP100
  the price moves were worth at the SP.

**The first full day** (1 Oct; ledger `live-day-1001`). The morning session (08:07-11:06 UK), then from 12:19 UK every
race to 15 minutes before its off (the owner's decision of that morning). 250 backs were matched on 124 horses in 41
races and each horse was laid at the SP for its winnings; two of the horses were withdrawn and their bets were void.

| Horse first backed | Horses | Races | Staked | Result before commission | CLV |
|---|---|---|---|---|---|
| By 11:00 UK (the tested window) | 57 | 26 | GBP1,605.92 | +153.58 | +9.9% |
| After 11:00 UK | 65 | 29 | GBP1,085.65 | +40.99 | +8.2% |
| **Day** | **122** | **41** | **GBP2,691.57** | **+194.57** | **+9.2%** |

- **+GBP188.19 after commission.** Betfair charged 2% of each race's net winnings (GBP6.38): the account went from
  GBP1,480.11 at 12:19 UK, before the first race, to GBP1,668.30 with nothing at risk, the settled result at 2% to the
  penny. The ledger and the emails of the day applied 5% (GBP15.95, +178.62); 2% from 2 Oct.
- **By time to the off** at the horse's first back: three hours or more +9.2% (61 horses, GBP1,684, +148.64 before
  commission), one to three hours +17.8% (29, GBP536, +44.20), 15 to 60 minutes -0.4% (32, GBP472, +1.73). One day;
  the Jan-Mar test had entries near the off at -5.8%.
- **Funds.** The morning's backs used up the balance: Betfair refused 113 backs on 9 horses from 10:19 UK (its reason
  then shown only as ERROR_IN_ORDER). The afternoon began with GBP2.95 to bet; the trader held 25 times and traded
  again each time races were run and their stakes came back. Of the 91 horses held for funds, 28 were never backed.
  From 16:35 UK the balance was enough.
- **The number of bets.** The cap of 250 a day was reached at 17:41 UK and stopped seven backs in Newcastle's last
  four races (expected CLV +3.0% to +3.7%); no cap from 2 Oct.
- **Non-runners.** The afternoon session took the reduced prices from Betfair at its start (8 horses in three races).
  For races that lost a runner later the day's CLV sets the price as matched against the smaller field's BSP; from
  what Betfair paid on the lays, that is about half a point: some +8.7% on the day, +9.6% by 11:00, +7.5% after.
- **The two small fills** left without a lay in the morning: Louiescall's (GBP8.27 of winnings) was laid with the
  afternoon's top-up (the horse lost, +20.39); Crafty Gael's (GBP7.09) stood alone and the horse won, +7.09.
- 47 backs were killed (FILL_OR_KILL, the price had gone): 35 in the morning, 12 in the afternoon. Every race was
  settled from Betfair's record, with the BSP. The recorder ran beside the trader all afternoon (88 markets, 494
  polls), the trader kept 89,615 books, and the night's load took 10,956 marks and the 928 ledger rows.

**The second full day** (2 Oct; ledger `live-day-1002`). One session from 08:05 UK to 15 minutes before each off, the
last back at 19:30 UK. 281 backs were matched on 125 horses in 43 races, each laid at the SP for its winnings; four
horses were withdrawn and their GBP206.71 was void (GBP182.48 of it on Cranachan, Ascot 16:45).

| Horse first backed | Horses | Races | Staked | Result before commission | CLV |
|---|---|---|---|---|---|
| By 11:00 UK | 49 | 27 | GBP1,805.06 | +121.77 | +4.1% |
| After 11:00 UK | 72 | 30 | GBP1,677.84 | -72.64 | -4.5% |
| **Day** | **121** | **43** | **GBP3,482.90** | **+49.13** | **-0.1%** |

- **+GBP44.30 after commission** (GBP4.83 at 2%): the account went from GBP1,668.30 to GBP1,712.60. Thirteen of the
  121 horses won. At -0.1% CLV the day was worth about nothing beforehand (about -GBP2); the +44 is the results.
- **By time to the off** at the horse's first back: three hours or more +3.3% (58 horses, GBP2,099, +119.25 before
  commission), one to three hours -6.7% (38, GBP946, -66.86), 15 to 60 minutes -2.0% (25, GBP438, -3.26). Every horse
  first backed by 11:00 was three hours or more from its off.
- **The two days together** (243 horses, GBP6,174.47, CLV +4.0%, +243.70 before commission): first backed by 11:00 UK
  +6.8% (106 horses, GBP3,411), after 11:00 +0.5% (137, GBP2,763); three hours or more before the off +5.9% (119,
  GBP3,783), one to three hours +2.2% (67, GBP1,482), the last hour -1.2% (57, GBP910). The backtest put entries near
  the off at -1.8% to -5.8% (below); the live record agrees for the last hour.
- **First fills and top-ups.** Each horse's first fill made +6.1% against its BSP; the top-ups (152 fills, GBP1,923,
  55% of the stake) made nothing, at prices 2.2% shorter. On 1 Oct the figures were +13.8% and +6.0%. Over the two
  days: first fills +9.5% (GBP2,821), top-ups +2.6% (GBP3,354), a gap of 7.1 points (90% interval 2.1 to 12.0,
  resampled by horse). The closing model expected the same of both (+5.4% and +5.3%), since it does not know a horse
  is being topped up. Where it expected 3-6%, first fills made +8.9% and top-ups +1.3%. But the first fills are
  mostly the morning's and the top-ups come later, so the gap is largely the time of day. The replay of 1 Oct,
  settled on every horse (research-query run 37072291665, ledger `topup-policy-replay-1001`), found the live rule
  worth the most at the day's balance: CLV x stake GBP214. The variants were worth less:
  - no top-ups GBP84;
  - top-ups only at 6% GBP169;
  - new horses first, with GBP300 kept free, GBP158;
  - no backs in the last hour GBP185;
  - morning only GBP149.
  The money a variant frees goes to later, weaker horses (with no top-ups the first fills made only +4.4%). With
  GBP5,000 in the account (the day limit binding), no backs in the last hour was worth GBP184 against GBP159. 2 Oct
  is replayed once its price file is published. Any change to the rule is the owner's.
- **Funds.** Betfair refused one back for funds. The trader held new backs each time the funds it read were spent,
  from 09:54 to 17:31 UK: 76 horses were held, 16 of them never backed. The day's settled summary showed
  `held_for_funds` 0, because the settling run never holds. From 3 Oct the summary also counts the horses held, from
  the ledger (`horses_held_for_funds`, `horses_held_never_backed`).
- 68 backs were killed (fill-or-kill: the price had gone), against 47 on 1 Oct. Every race was settled from Betfair's
  record, with the BSP. The day staked GBP3,689.61 including the void bets, short of the GBP4,000 day limit.

**The third full day** (3 Oct, a Saturday; ledger `live-day-1003`). One session from 08:09 UK to 15 minutes before
each off, the last back at 19:43 UK. 286 backs were matched on 128 horses in 41 races, each laid at the SP for its
winnings; no horse was withdrawn. The day's stakes reached the GBP4,000 day limit at the last race (GBP3,999.99;
one horse at Southwell 20:00 was left with less than the minimum stake).

| Horse first backed | Horses | Races | Staked | Result before commission | CLV |
|---|---|---|---|---|---|
| By 11:00 UK | 55 | 26 | GBP2,094.51 | +291.25 | +9.6% |
| After 11:00 UK | 73 | 30 | GBP1,905.48 | +25.85 | +1.8% |
| **Day** | **128** | **41** | **GBP3,999.99** | **+317.10** | **+5.9%** |

- **+GBP307.16 after commission** (GBP9.94 at 2%): the account went from GBP1,712.60 to GBP2,019.76. Eleven of the
  128 horses won. At +5.9% CLV the day was worth about +GBP236 beforehand (CLV x stake); the results did the rest.
- **By time to the off** at the horse's first back:

  | Time to the off | Horses | Staked | Result | CLV |
  |---|---|---|---|---|
  | Three hours or more | 62 | GBP2,216 | +315.97 | +9.9% |
  | One to three hours | 46 | GBP1,353 | -37.46 | -1.8% |
  | The last hour | 20 | GBP431 | +38.59 | +9.7% |

- **The three days together**: 371 horses, GBP10,174.46 staked, CLV +4.7%, +560.80 before commission. After
  commission the account went from GBP1,480.11 to GBP2,019.76 (+GBP539.65).

  | Horse first backed | Horses | Staked | CLV |
  |---|---|---|---|
  | By 11:00 UK | 161 | GBP5,505 | +7.9% |
  | After 11:00 UK | 210 | GBP4,669 | +1.0% |
  | Three hours or more before the off | 181 | GBP5,999 | +7.4% |
  | One to three hours | 113 | GBP2,835 | +0.3% |
  | The last hour | 77 | GBP1,341 | +2.3% |

- **First fills and top-ups.** On 3 Oct the top-ups made more than the first fills: +8.4% (158 fills, GBP2,198, 55%
  of the stake) against +5.2% (GBP1,802). Over the three days the first fills made +7.8% (GBP4,623) and the top-ups
  +4.9% (GBP5,552). The gap is 3.0 points (90% interval -0.6 to 7.0, resampled by horse), so it is no longer
  resolved.
- **The replay of 1-2 Oct** (research-query run 37156819718, ledger `topup-policy-replay-1002`): settled on every
  horse, scored on CLV x stake before commission. At each day's balance the live rule earned GBP261 over the two days
  (GBP214 and GBP47), and no variant beat it on both days:

  | Variant | 1 Oct | 2 Oct | Two days |
  |---|---|---|---|
  | The live rule | 214 | 47 | 261 |
  | Morning only | 149 | 125 | 274 |
  | No top-ups | 84 | 166 | 250 |
  | Top-ups only at 6% | 169 | 74 | 243 |
  | No backs in the last hour | 185 | 57 | 242 |
  | No backs in the last three hours | 139 | 91 | 230 |
  | New horses first | 158 | 60 | 219 |
  | Top-ups at 6%, not in the last hour | 124 | 81 | 206 |
  | A horse under 4.0 only at 6% expected CLV | 164 | 26 | 190 |
  | A horse under 4.0 only at 10% expected CLV | 165 | 20 | 185 |

  The short-price variants did worst, as the five-month backtest said they would. With GBP5,000 in the account (the
  day limit binding), no backs in the last hour beat the live rule on both days, narrowly: GBP184 against GBP159,
  and GBP227 against GBP225. The live rule stays; any change to it is the owner's.
- **Funds.** Betfair refused one back for funds. The trader held new backs each time the funds it read were spent,
  from 09:29 to 16:55 UK: 86 horses were held, 23 of them never backed. 55 backs were killed (fill-or-kill: the price
  had gone). Every race was settled from Betfair's record, with the BSP. The 21:45 UTC settling run never started, so
  it was run by hand at 22:10 UTC (run 37157529273).

**The fourth full day** (4 Oct, a Sunday; ledger `live-day-1004`). GitHub's scheduler did not start the 06:50 UTC
session (it created the run at 08:50 UTC, too late), so the session was started by hand and traded from 09:39 UK: the
08:00-09:39 window, the best of the morning so far, was missed. The last back went on at 17:08 UK. 212 backs were
matched on 88 horses in 27 races at four meetings (Uttoxeter, Kelso, Curragh, Killarney), each laid at the SP for its
winnings; 7 of the horses were withdrawn (GBP363.80 void). GBP3,203 was staked, under the day limit, and the account
was never short.

| Horse first backed | Horses | Races | Staked | Result before commission | CLV |
|---|---|---|---|---|---|
| By 11:00 UK | 27 | 16 | GBP1,175.58 | -4.74 | +4.3% |
| After 11:00 UK | 54 | 21 | GBP1,663.97 | -126.76 | -4.7% |
| **Day** | **81** | **27** | **GBP2,839.55** | **-131.50** | **-1.0%** |

- **-GBP135.12 after commission** (GBP3.62 at 2%): the account went from GBP2,019.76 to GBP1,884.64. Twelve of the 81
  horses won.
- **Non-runners took the day.** Later withdrawals cut the settled price of 28% of the stake (GBP793 in nine races at
  Kelso, Uttoxeter, Curragh and Killarney) by 4% to 41%: at the fill prices the day's CLV was +6.9%, at Betfair's
  settled prices -1.0%. Over 1-3 Oct the same cost was 1.5 points. The closing model does not price it.
- **By time to the off** at the horse's first back:

  | Time to the off | Horses | Staked | Result | CLV |
  |---|---|---|---|---|
  | Three hours or more | 36 | GBP1,498 | -44.64 | +2.5% |
  | One to three hours | 27 | GBP809 | -97.25 | -10.9% |
  | The last hour | 18 | GBP532 | +10.39 | +4.5% |

- **The four days together**: 452 horses, GBP13,014.01 staked, CLV +3.5%, +429.30 before commission. After
  commission the account went from GBP1,480.11 to GBP1,884.64 (+GBP404.53; the four days' results +GBP394.96).

  | Horse first backed | Horses | Staked | CLV |
  |---|---|---|---|
  | By 11:00 UK | 188 | GBP6,681 | +7.3% |
  | After 11:00 UK | 264 | GBP6,333 | -0.5% |
  | Three hours or more before the off | 217 | GBP7,497 | +6.4% |
  | One to three hours | 140 | GBP3,644 | -2.2% |
  | The last hour | 95 | GBP1,873 | +2.9% |

- **First fills and top-ups, at the settled price** (the three-day figures above were at the fill price): over the
  four days the first fills made +5.7% (GBP5,687) and the top-ups +1.8% (GBP7,327, 56% of the stake); the gap is 3.9
  points (90% interval 0.3 to 7.8, resampled by horse). On 4 Oct the top-ups lost 4.1% (63% of the day's stake),
  the first fills made +4.2%.
- **Against the closing model** (`fill_calibration.py`, 1-4 Oct, 992 fills in 152 races, at the settled price): all
  fills +3.5% staked (90% +0.9% to +6.2%), 1.2 points under the expected CLV they were backed on (-3.8 to +1.5); first
  fills +5.7% (+3.1% to +8.5%), 0.4 points over; top-ups +1.8% (-2.0% to +5.3%), 2.5 points under (-6.1 to +1.0).
- **The replay of 1-3 Oct** (research-query run 37238310484, ledger `topup-policy-replay-1003`): settled on every
  horse, scored on CLV x stake before commission, at each day's balance. The live rule earned GBP487 over the three
  days and was best on 3 Oct; no variant beat it on all three days, nor over the three together:

  | Variant | 1 Oct | 2 Oct | 3 Oct | Three days |
  |---|---|---|---|---|
  | The live rule | 214 | 47 | 226 | 487 |
  | New horses first | 158 | 60 | 213 | 432 |
  | Morning only | 149 | 125 | 149 | 423 |
  | Top-ups only at 6% | 169 | 74 | 155 | 398 |
  | No backs in the last three hours | 139 | 91 | 167 | 397 |
  | No backs in the last hour | 185 | 57 | 145 | 387 |
  | Top-ups at 6%, not in the last hour | 124 | 81 | 145 | 351 |
  | A horse under 4.0 only at 6% expected CLV | 164 | 26 | 133 | 322 |
  | No top-ups | 84 | 166 | 72 | 322 |
  | A horse under 4.0 only at 10% expected CLV | 165 | 20 | 114 | 299 |

  At the account's money the top-ups still add (GBP165 over no top-ups): their CLV is lower than the first fills',
  but the money they use would mostly have sat idle. With GBP5,000 in the account no backs in the last hour was ahead
  on all three days, narrowly (GBP770 against GBP742). The live rule stays; any change to it is the owner's.
- **Funds and the scheduler.** No hold for funds (the session started late with the whole balance); 91 backs were
  killed (fill-or-kill: the price had gone). Every race was settled from Betfair's record, with the BSP; the 21:45 UTC
  settling run started at 21:52 UTC.

**The fifth full day** (5 Oct, a Monday; ledger `live-day-1005`). GitHub's scheduler created the 06:50 UTC session at
07:20 UTC; the 07:05 UTC watchdog had already started it (07:07 UTC), and it traded from 08:08 UK to the last back at
20:11 UK. The late scheduled run waited behind it and ran for a minute at 21:30 UK without trading. 299 backs were
matched on 139 horses in 52 races at seven meetings (Kempton, Wolverhampton, Pontefract, Yarmouth, Killarney,
Fairyhouse, Stratford), each laid at the SP for its winnings; one horse was withdrawn (GBP12.88 void).

| Horse first backed | Horses | Races | Staked | Result before commission | CLV |
|---|---|---|---|---|---|
| By 11:00 UK | 71 | 36 | GBP2,404.79 | +93.58 | +5.1% |
| After 11:00 UK | 68 | 37 | GBP1,477.70 | -15.10 | -2.9% |
| **Day** | **139** | **52** | **GBP3,882.49** | **+78.48** | **+2.1%** |

- **+GBP71.98 after commission** (GBP6.50 at 2%): the account went from GBP1,884.64 to GBP1,956.62. Ten of the 139
  horses won.
- **Non-runners.** Later withdrawals cut the settled price of 17% of the stake (GBP643 in nine races) by 2% to 13%: at
  the fill prices the day's CLV was +2.9%, at Betfair's settled prices +2.0%.
- **By time to the off** at the horse's first back:

  | Time to the off | Horses | Staked | Result | CLV |
  |---|---|---|---|---|
  | Three hours or more | 77 | GBP2,511 | +45.17 | +3.3% |
  | One to three hours | 34 | GBP844 | +33.45 | +0.1% |
  | The last hour | 28 | GBP527 | -0.14 | -0.6% |

- **The five days together**: 591 horses, GBP16,896.50 staked, CLV +3.2%, +507.78 before commission. After commission
  the account went from GBP1,480.11 to GBP1,956.62 (+GBP476.51; the five days' results +GBP466.94).

  | Horse first backed | Horses | Staked | CLV |
  |---|---|---|---|
  | By 11:00 UK | 259 | GBP9,086 | +6.7% |
  | After 11:00 UK | 332 | GBP7,811 | -0.9% |
  | Three hours or more before the off | 294 | GBP10,008 | +5.6% |
  | One to three hours | 174 | GBP4,488 | -1.8% |
  | The last hour | 123 | GBP2,401 | +2.2% |

- **First fills and top-ups, at the settled price.** On 5 Oct the top-ups made more than the first fills: +2.9% (160
  fills, GBP2,241, 58% of the stake) against +0.9% (GBP1,641). Over the five days the first fills made +4.6% (GBP7,328)
  and the top-ups +2.0% (GBP9,569); the gap is 2.6 points (90% interval -0.8 to 5.9, resampled by horse), no longer
  resolved.
- **Against the closing model** (`fill_calibration.py`, 1-5 Oct, 1,291 fills in 204 races, at the settled price): all
  fills +3.2% staked (90% +0.7% to +5.6%), 1.9 points under the expected CLV they were backed on (-4.2 to +0.5); first
  fills +4.6% (+2.2% to +7.1%), 0.4 points under (-3.4 to +2.6); top-ups +2.0% (-1.4% to +5.5%), 3.1 points under
  (-6.0 to +0.1). On 5 Oct the fills were backed at +5.1% expected and closed +2.0% staked.
- **The replay of 1-4 Oct** (research-query run 37379755993, ledger `topup-policy-replay-1004`): settled on every
  horse, scored on CLV x stake before commission, at each day's balance (4 Oct opened with GBP2,019.76). New horses
  first came out GBP4 ahead of the live rule over the four days but was behind it on 1 and 3 Oct; no variant beat the
  live rule on every day:

  | Variant | 1 Oct | 2 Oct | 3 Oct | 4 Oct | Four days |
  |---|---|---|---|---|---|
  | New horses first | 158 | 60 | 213 | 229 | 661 |
  | The live rule | 214 | 47 | 226 | 169 | 656 |
  | Morning only | 149 | 125 | 149 | 200 | 623 |
  | No backs in the last three hours | 139 | 91 | 167 | 213 | 610 |
  | No backs in the last hour | 185 | 57 | 145 | 222 | 609 |
  | Top-ups only at 6% | 169 | 74 | 155 | 137 | 535 |
  | Top-ups at 6%, not in the last hour | 124 | 81 | 145 | 143 | 494 |
  | A horse under 4.0 only at 6% expected CLV | 164 | 26 | 133 | 163 | 485 |
  | A horse under 4.0 only at 10% expected CLV | 165 | 20 | 114 | 136 | 435 |
  | No top-ups | 84 | 166 | 72 | 91 | 413 |

  On 4 Oct, the day the late backs lost, new horses first, morning only and both variants without late backs were
  ahead of the live rule, and the variants that cut the top-ups were behind it. With GBP5,000 in the account no
  backs in the last hour was ahead on all four days, narrowly (GBP1,044 against GBP998), and new horses first was
  the live rule (the order matters only when the money runs out). The live rule stays; any change to it is the
  owner's.
- **Funds and the limit.** The money bound, not the GBP4,000 day limit (turnover GBP3,895): the trader held new backs
  each time the funds it read were spent, from 13:43 to 16:55 UK; 97 horses were held, 30 of them never backed. Betfair
  refused one back for funds, and 73 were killed (fill-or-kill: the price had gone). Every race was settled from
  Betfair's record, with the BSP; the 21:45 UTC settling run started at 21:50 UTC.
- **The evening record.** For the first time the trader's job recorded tomorrow's markets from 17:00 to 21:30 UK:
  6 Oct's 35 GB/IE win markets, 18 polls, 6,102 rows; the late look after the last race added 5 polls (1,695 rows).
  The recorder's evening part ran once: the 10:10 UTC run waited for the session and ran from 20:31 to 21:22 UTC,
  and the 06:55 UTC run, which waited behind the trader all day, stood down by itself at 20:30 UTC. The census of 6
  Oct's racing found no new market type (win 35, place 35, other place 52, each way 34).
- **The first evening read** (`evening_entry_check.py`, research-query run 37382868223, ledger `evening-before-1005`;
  the replication and the coverage only, as one evening decides nothing). The replication is exact on the books the
  trader read at its first step: 2-5 Oct, 16, 19, 14 and 11 horses, the same expected CLV. 5 Oct's evening record (4
  Oct, 17:39 to 19:10 UK) held 54 win markets and 547 runners priced at 18:00 and at 19:00, 9% of whom were taken out
  before the off; the model priced every runner in 49 of the races. The rule chose no horse at either mark because the
  books had not formed: the best lay was a median 227 times the best back at 18:00 and 83 times at 19:00, against 1.4
  to 1.8 times at the trader's first step each morning, so no runner reached the 3% bar. The query now reads the
  evening's book without matched money, as the trader's feed does, and says why the rule chose what it did on each
  book. The trader's own evening record (17:00 to 21:30 UK, from 6 Oct's racing) shows whether the books form later in
  the evening.

**The sixth full day** (6 Oct, a Tuesday; ledger `live-day-1006`). The 06:50 UTC session started at 07:06 UTC and
traded from 08:00 UK until a GitHub internal error ended it at 10:47 UK (run 37427640563). The owner restarted it at
13:55 UK (run 37466865912) and again at 15:25 UK, after PR #117 (run 37478841166); the 15:25 UK session took up the
day's ledger (561 rows, GBP2,937.90 matched) and from then on read the live key's feed. It traded to 15 minutes before
the last off and stopped at 21:35 UK.

| Horse first backed | Staked | CLV |
|---|---|---|
| By 11:00 UK | GBP1,874.07 | +1.7% |
| After 11:00 UK | GBP1,989.09 | +4.7% |
| **Day** | **GBP3,886.75** | **+3.2%** |

- **+GBP119.52 after commission** on 307 backs in 33 races, CLV +3.2% at Betfair's settled price (the 21:45 UTC
  settling run started at 21:48 UTC, run 37536497358). The account opened at GBP1,956.62 and closed at GBP2,577.13.
  The other GBP500.99 is not from trading: a deposit, by its size.
- **For the first time the backs after 11:00 UK closed better than the morning's** (+4.7% against +1.7%). Over the
  five days before, the morning held +6.7% against -0.9%.
- **Funds and the limit.** The money bound again, not the GBP4,000 limit (turnover GBP3,886.75): 31 horses were held
  for funds, 6 of them never backed. At the 15:25 UK restart GBP706.47 was free and GBP1,828.47 at risk. Betfair
  refused one back for funds, and 55 were killed (fill-or-kill: the price had gone).
- **The six days** (1-6 Oct): GBP20,783.25 staked, CLV about +3.2%, +GBP586.46 after commission.
- **The records beside it**, from 15:25 UK:
  - the win and place markets: 44 markets, 309 polls, 27,238 rows;
  - the other-place markets: 59 markets, 37,763 rows;
  - the greyhounds: 130 markets, 64,102 rows;
  - the Tote: 35 races, 521 pool reads and 50 result reads, no errors;
  - and, for the first time over the whole window, the evening record of 7 Oct's 38 win markets from 17:00 to 21:30
    UK: 18 polls, 7,308 rows.

  The day record held no BSP. Betfair sends none in a closed market's book, and the recorder reads it at the off from
  7 Oct (ledger `recorder-bsp-1006`). The trader's CLV is unaffected: it takes the BSP from Betfair's cleared orders.
  On 7 Oct the reads at the off found none either, in 189 WIN markets (38 horse, 151 greyhound). Over 1-7 Oct (ledger
  `bsp-at-off-1007`):
  - on the delayed key, which the records use, no read after the off carried any Starting Price data at all;
  - on the live key, the trader's own reads of each race after the off, asked with SP_TRADED, carried the money taken
    at SP (backStakeTaken, layLiabilityTaken) but never the BSP.

  From 8 Oct both reads ask SP_AVAILABLE as well, and the nightly load takes a BSP from the trader's reads too. Until
  one is read, the day's BSPs come with Betfair's price files the next day.

**The seventh full day** (7 Oct, a Wednesday; ledger `live-day-1007`), the first whole day on the live key's feed.
The 06:50 UTC session started at 07:06 UTC (run 37585355891) on GBP250 to win under the GBP4,000 day limit. The owner
restarted it at 09:00 UK with no day limit (PR #122, run 37590881649), and at 13:00 UK on GBP400 to win, GBP300 a bet,
no day limit and no stop (PRs #128 and #131, run 37617919958). Nothing was sent from 12:07 to 13:00 UK: the market
recorder held the one runner (ledger `runner-give-way-1007`). Six more restarts followed for the greyhound trader's
changes, each costing a minute or two. The last (15:53 UK, run 37640369476) traded to 15 minutes before the last off
and had every race settled by 20:41 UK.

| Horse first backed | Staked | CLV |
|---|---|---|
| By 11:00 UK | GBP5,518.01 | -0.8% |
| After 11:00 UK | GBP1,887.27 | -8.3% |
| **Day** | **GBP7,405.28** | **-2.7%** |

- **-GBP52.18 after commission** on 923 backs in 38 races (GBP7,440.90 matched), CLV -2.7% at Betfair's settled
  price. The account opened at GBP2,577.13 and closed at GBP5,410.91. About GBP2,886 came in during the day not from
  trading (the owner's deposits).
- **The afternoon closed badly** (-8.3%) and the morning level (-0.8%). It was the first day with no day limit, and
  the first at GBP400 to win (from 13:00 UK).
- **Funds.** The day staked GBP7,405.28, nearly twice the old GBP4,000 limit, and the money still bound:
  - Betfair refused 16 backs for funds;
  - 106 horses were held for funds, 8 of them never backed;
  - 31 backs were killed (fill-or-kill);
  - at the 15:53 UK restart GBP2,473.74 was free and GBP3,100.30 at risk.
- **The seven days** (1-7 Oct): about GBP28,220 matched, +GBP534.28 after commission.
- **The records beside it** (the day files):
  - the win and place markets: 76 markets, 123,997 rows;
  - the other-place markets: 98 markets (62 2/3/4 TBP, 36 each way), 171,677 rows;
  - the greyhounds: 302 markets, 255,356 rows;
  - the trader's own books: 157,343 rows;
  - the Tote: 38 races, no errors;
  - the evening record of 8 Oct's 46 win markets from 17:00 UK: 18 polls, 8,442 rows.

  None held a BSP (above).
- **The replays with 6 Oct** (ledgers `stake-target-replay-1007b`, `time-cutoff-replay-1007b`), GBP400 to win with
  GBP5,000, as CLV x stake over 1-6 Oct:
  - the GBP4,000 day limit is still best, at GBP1,382;
  - a 12:00-13:00 stop comes next, at GBP1,288-1,335;
  - trading to the last race with no limit, the owner's rule from 7 Oct, comes last, at GBP995: about GBP65 a day
    behind.

  The value is in backs entered before noon and more than two hours before the off. The closing model's expected CLV
  is over-confident later in the day (ledger `closing-model-by-hour-1007`). A correction by time to the off and price
  is the candidate fix (task 233); the owner decides.

**The eighth full day** (8 Oct, a Thursday; ledger `live-day-1008`). This was the first whole day under the owner's
rule from 7 Oct: GBP400 to win, GBP300 a bet, no day limit and no stop, 08:00 UK to 15 minutes before each off, on the
live key's feed (the closing model fitted with volume).
- The 06:50 UTC session started at 07:09 UTC (run 37741708911) and was cancelled at 08:01 UTC.
- Run 37747028330 traded from 08:00 UTC to the last race (20:30 UTC).
- The 21:45 UTC settle ran at 21:51 UTC (run 37849621049): 42 of 43 markets were settled, and the 43rd held no
  exposure.

| Horse first backed | Staked | CLV |
|---|---|---|
| By 11:00 UK | GBP5,868.74 | -5.3% |
| After 11:00 UK | GBP2,220.03 | -6.7% |
| **Day** | **GBP8,088.77** | **-5.7%** |

- **-GBP459.25 after commission** on 1,172 backs (GBP8,241.41 matched), CLV -5.7% at Betfair's settled price. The
  account opened at GBP5,410.91 and closed at GBP4,951.66, with no deposits.
- **The day lost in the morning too.**
  - It backed 185 horses. Their first backs, GBP1,122.12, lost 5.4%; top-ups were 86% of the stake.
  - Betfair refused 62 backs for funds and 35 were killed (fill-or-kill).
  - 126 horses were held for funds, 31 of them never backed.
- **The eight days** (1-8 Oct): +GBP75.03 after commission, or +GBP112.50 from 30 Sep. The volume model has lost
  since 6 Oct 15:25 UK (CLV -3.9%); the no-volume model made +3.6% to 6 Oct (the live review, ledger
  `live-review-1008`). The owner has four proposed changes:
  - price with the no-volume model even on the live feed;
  - one back a horse, no top-ups;
  - GBP250 to win under the GBP4,000 day limit;
  - the +3% bar.

  The owner decides; the live rule is unchanged.
- **The BSP after the off is fixed** (ledger `bsp-at-off-1008`). With SP_AVAILABLE asked from 8 Oct:
  - the trader's live-key reads after the off carry the BSP (1,128 of 1,213 rows; 7 Oct none);
  - the recorder's delayed-key reads carry it too: 41 of 46 win markets were read at the off, and the 5 missed by
    the minute are in their settled books;
  - so did 115 of 121 greyhound win markets and 59 of 68 TBP markets. Each-way markets have no BSP.

  The nightly load then crashed. The final-mark BSP fill put a list of blanks into a float column, which pandas 3
  refuses, so 7 and 8 Oct were not loaded. Fixed in `betfair_recorder.marks`, with a test. The 9 Oct load (three
  days) loads 7-9 Oct.
- **The Tote** (ledger `tote-compare-1008`; `reports/tote_programme.md`). On 7 Oct (with its price file) and 8 Oct
  (with the BSPs read at the off) the winners' pool dividend was 0.80-0.83 of the BSP, and 0.89-0.90 with the
  guarantee. No gap survives to the result.
- **The other markets on 7 Oct** (ledger `all-markets-scan-1008`):
  - the arbitrages are pennies (median GBP0.47);
  - the model's flagged offers are negative at the BSP in nearly every market.

  Nothing to trade.
- **The replays with 7 Oct** (ledgers `stake-target-replay-1008`, `time-cutoff-replay-1008`), GBP400 to win with
  GBP5,000, CLV x stake over 1-7 Oct:

  | Rule | CLV x stake | CLV |
  |---|---|---|
  | The GBP4,000 day limit | GBP1,637 | 6% |
  | A 12:00-13:00 stop | GBP1,515-1,562 | |
  | To the last race, no limit (the owner's rule) | GBP892 | 2% |

  The order is unchanged: the owner's rule is about GBP100 a day behind. By the UK hour entered, backs at 08:00-09:59
  make +6-8% and backs from 12:00 lose (13:00 -6%). The replay's 7 Oct is positive under the day limit, where the
  real day lost: the replay fills once a minute at the recorded book, not as the live fills did.
- **Task 233: the closing model corrected** (ledger `closing-correction-1008`; `research/live/closing_correction/`).
  - The BSP of the horses we backed came out above the model's expected BSP: a mean 10% on the no-volume model, 18%
    on the volume model (22% on 8 Oct). Longer prices drift more.
  - A walk-forward correction by time to the off and price cuts the forecast's squared error by 12%.
  - The corrected rule (expected CLV still over 3% after the correction) would have kept 298 of 1,072 horses. Their
    CLV is +0.9% (+GBP176), against 0.0% (-GBP5) for all.
  - On 7 Oct it is -GBP66 against -GBP204, and on 8 Oct -GBP83 against -GBP459. With top-ups it still loses on
    both days. First backs alone: +6.1% kept against +5.2% for all.

  Shown to the owner; the owner decides.

**The ninth full day** (9 Oct, a Friday; ledger `live-day-1009`; the full review is
`reports/review_2026-10-09.md`). The trader started on 8 Oct's rule (the volume model on the live key's feed, top-ups,
no day limit) and the owner restarted it on the new rule at 10:19 UK.
- The 06:50 UTC session (run 37897398797) traded 07:09-09:19 UTC; the owner's dispatch on the merged rule (run
  37910495792) ran 09:19-20:30 UTC; the settle ran at 21:51 UTC (run 37995871473).
- **-GBP62.91 after commission** on 676 backs in 44 markets (GBP4,972.63 matched), CLV -0.6% on GBP4,878.39 staked.
  The account went from GBP4,951.66 to GBP4,888.75.
- **It was the old rule's morning.** All 124 horses were first backed by 10:15 UK. By the restart the day's stakes were
  past GBP4,000, so the new rule (which counts the day's stakes already placed) placed nothing.
- **First backs made money again; the top-ups lost it.** First backs GBP867.77 at +6.9% (+GBP60 CLV x stake); the
  top-ups, GBP4,010.62, -2.2% (-GBP89). The old rule spent GBP4,878 in 2 hours 19 minutes.
- **The model behind the prices** (ledgers `model-quality-1009`, `model-quality-1009b`): no change since 30 Sep and
  no loss of quality. Spearman against the BSP 0.91 (29 Sep-5 Oct) and 0.92 (6-8 Oct); runners priced 20%+ over our
  price in the morning made +3.9% and +8.9% CLV; 8 Oct, the worst trading day, +9.6%.
- **The marks** (ledger `marks-load-1009`): with PR #141 the nightly load took 7-9 Oct, and the final marks carry the
  BSP (7 Oct 768 of 811, 8 Oct 864 of 938, 9 Oct 1,030 of 1,130).
- **The price-match gap** (ledger `price-match-1009`): the nightly reload of the price files cleared the match of the
  oldest racing day in each reload, so 23-27 Sep and 29 Sep-1 Oct dropped out of the joined history. Fixed in
  `betfair_prices.match_days`, with a test; the next nightly load re-matches them.
- **The Tote** (ledgers `tote-compare-1009`, `tote-exotics-1009`): the win pool a median 25-27% under a Betfair lay's
  break-even before the off; the 47 winners paid 0.838 of the BSP (0.909 with the guarantee); exactas, trifectas and
  swingers 0.87-0.91 of fair at the median. Four days agree: no gap.
- **The other markets on 8 Oct** (ledger `all-markets-scan-1008`): arbitrages a median GBP0.37; nothing to trade.
- **The closing correction refitted with 9 Oct** (ledger `closing-correction-1009`): +0.4% against -0.1% overall, but
  -4.4% against -0.6% on 9 Oct. Not robust; not recommended.
- **The rule from 10 Oct**: the no-volume model, top-ups, GBP400 to win, GBP300 a bet, GBP4,000 a day, 08:00 UK to 15
  minutes before each off. Its replay over 1-8 Oct leads (GBP1,924 CLV x stake, above). It has not yet traded live.

**The tenth full day** (10 Oct, a Saturday; ledger `live-day-1010`), the first whole day of the owner's rule of 9 Oct:
the no-volume model on every book, top-ups, GBP400 to win, GBP300 a bet, GBP4,000 a day.
- The 06:12 UTC predictions failed at horseracebase.com's Cloudflare page ("One moment, please...", four logins). The
  morning watchdog re-ran them at 07:07 UTC (run 38033348739: 557 runners in 51 races, written 07:34 UTC). The trader
  (run 38033123413, started 07:04 UTC) waited for the file and sent its first orders at 08:36 UK.
- **+GBP584.11 after commission** (GBP16.43) on 692 backs on 170 horses in 51 markets, GBP4,000.00 staked, CLV +12.1%
  at Betfair's settled price: about GBP461 of CLV x stake, the most of any live day. The account went from
  GBP4,888.75 to GBP5,472.86. Every back's reason reads "closing CLV, no-volume model".
- **The day limit was spent in 47 minutes**: GBP1,000 by 08:41, GBP2,000 by 08:46, GBP3,000 by 09:01, the last back at
  09:23 UK. Nothing was traded after that.

  | At Betfair's settled price | 10 Oct staked | CLV | 9 Oct staked | CLV |
  |---|---|---|---|---|
  | First backs | GBP904.46 | +18.7% | GBP867.77 | +5.6% |
  | Top-ups | GBP2,903.29 | +10.0% | GBP4,010.62 | -1.9% |
  | **Day** | **GBP3,807.75** | **+12.1%** | **GBP4,878.39** | **-0.6%** |

  The top-ups made money under the no-volume model (08:00 UK +8.5%, 09:00 +13.2%), where 9 Oct's under the volume
  model lost (10:00 UK -11.2%). No change is put to the owner. Betfair reduced the price for a non-runner on 54 of the
  165 settled horses; at the matched price the day would have read +20.5%.
- **The eleven days** (30 Sep - 10 Oct): +GBP643.27 after commission.
- **The data** (ledger `price-match-1010`): the nightly load re-matched 23 Sep - 10 Oct (99.8%), so the price history
  the research joins has no gap from 23 Sep; 10 Oct's marks are in (1,057 of 1,131 final marks with a BSP).
- **The model** (ledger `model-quality-1010`, with the re-matched days): Spearman against the BSP 0.91 on 29 Sep - 5
  Oct and on 6-9 Oct; runners priced 20%+ over ours in the morning +5.5% and +10.7% CLV; 9 Oct +14.2%, its slope back
  to 1.06.
- **The Tote on 10 Oct** (ledger `tote-compare-1010`): no gap (winners 0.849 of the BSP, 0.913 with the guarantee;
  pairs negative at every mark). **The other markets on 9 Oct** (ledger `all-markets-scan-1009`): arbitrages a median
  GBP0.49; nothing to trade.

**The eleventh full day** (11 Oct, a Sunday; ledger `live-day-1011`), the second day of the owner's rule of 9 Oct.
The 06:12 UTC predictions ran first time and the trader traded from 08:00 UK (run 38120190873; settle 38178016765).
- **+GBP505.44 after commission** on 689 backs in 30 markets, GBP3,999.99 staked, CLV +9.9% at Betfair's settled price.
  The settle read GBP5,000.00 in the account: with the day's result, about GBP978.30 left it after 10 Oct's close of
  GBP5,472.86 (a withdrawal, presumably the owner's).
- **The limit bound late**: GBP1,000 by 08:17 UK, GBP2,000 by 08:41, GBP3,000 by 09:39, the last back at 11:50.

  | At Betfair's settled price, by UK hour entered | Staked | CLV |
  |---|---|---|
  | 08:00 (first backs +23.9%, top-ups +19.5%) | GBP2,253.60 | +20.4% |
  | 09:00 | GBP591.29 | +0.3% |
  | 10:00 | GBP633.79 | -10.7% |
  | 11:00 | GBP210.09 | -13.1% |
  | **Day** (first backs +13.6%, top-ups +9.2%) | **GBP3,688.77** | **+9.9%** |

  Top-ups made money again; no change is put to the owner. The 08:00 UK hour carried the day, as in the backtest by
  hour entered (backs at 08:00-09:59 +6-8%, from 12:00 negative); one day of backs at 10:00-11:59 losing is not yet a
  pattern.
- **A higher day limit?** (ledger `strategy-replay-1011`; asked because 10 Oct spent the GBP4,000 in 47 minutes). The
  replay of 1-10 Oct with GBP5,000, CLV x stake: GBP4,000 a day GBP2,984 (8%), GBP5,000 GBP2,956 (6%), GBP6,000
  GBP2,825 (5%), no limit GBP2,877 (4%), no limit with nothing new after 12:00 GBP2,932 (7%). The higher limits win on
  the good days (10 Oct GBP892 and GBP970 against GBP777) and lose more on the bad (5 Oct -GBP49 and -GBP259 against
  +GBP103). GBP4,000 a day stays the best over ten days.
- **The twelve days** (30 Sep - 11 Oct): +GBP1,148.71 after commission.
- **The data** (ledger `marks-load-1011`): 10 Oct's results (528 rows) and price file are in; the join holds every
  racing day 22 Sep - 10 Oct; 11 Oct's marks are in (594 of 635 final marks with a BSP). The model check (ledger
  `model-quality-1011`) had no 10 Oct: the query's end date was 9 Oct (corrected 12 Oct; 10 Oct's file was there).
- **The Tote on 11 Oct** (ledger `tote-compare-1011`): no gap (winners 0.840 of the BSP). **The other markets on 10
  Oct** (ledger `all-markets-scan-1010`): arbitrages a median GBP0.49; nothing to trade.

**The twelfth full day** (12 Oct, a Monday; ledger `live-day-1012`), the third day of the owner's rule of 9 Oct.
GitHub's scheduler created the 06:50 UTC session at 07:23 UTC (run 38217482072; settle 38313105651), so the first backs
were at about 08:24 UK, not 08:00. The owner asked the same morning for an earlier start; from 13 Oct predictions run at
04:00 UTC and the session at 05:15 UTC, trading from 06:15 UK (ledger `owner-earlier-start-1012`, PR #148).
- **+GBP159.15 after commission** on 632 backs on 135 horses, GBP3,908.41 staked at Betfair's settled price (GBP4,000.00
  matched), CLV +6.6% (the trader's horse-level figure; +7.2% order by order). A non-runner reduced the price on 23 of
  the 135 horses. The settle read GBP5,159.15 in the account: GBP5,000 plus the day.
- **The limit bound early**: GBP1,000 by 08:30 UK, GBP2,000 by 08:46, GBP3,000 by 09:23, the last back at 10:06.

  | At Betfair's settled price, by UK hour entered | Staked | CLV |
  |---|---|---|
  | 08:00 (first backs +22.1%, top-ups +4.0%) | GBP2,261.03 | +8.5% |
  | 09:00 (first backs +6.7%, top-ups +6.4%) | GBP1,466.70 | +6.4% |
  | 10:00 (first backs +28.5%, top-ups -5.9%) | GBP180.68 | -2.4% |
  | **Day** (first backs +19.6%, top-ups +4.5%) | **GBP3,908.41** | **+7.2%** |

  Top-ups made money for the third day running, if less than the first backs, so no cap is put to the owner. The 10:00
  hour lost again but on GBP181 (11 Oct: -10.7% on GBP634 and -13.1% at 11:00).
- **Stops at 10:00, 11:00 or 12:00 UK?** (ledger `strategy-replay-1012`; the replay of 1-11 Oct, GBP5,000 in the
  account; 12 Oct's price file is not in yet). CLV x stake and the result after commission: the rule GBP3,645 and
  GBP3,890; to 12:00 GBP3,422 and GBP3,751; to 11:00 GBP3,335 and GBP3,830; to 10:00 GBP3,277 and GBP3,722; GBP5,000 a
  day GBP3,554 and GBP3,786; one back a horse GBP1,003 and GBP1,012. A stop at 10:00 would have won on 11 Oct (GBP1,069
  against GBP988) and lost on 3 Oct (GBP304 against GBP409) and 5 Oct; over eleven days the full window is best on both
  measures. The rule stays as the owner set it.
- **The thirteen days** (30 Sep - 12 Oct): +GBP1,307.86 after commission.
- **The data** (ledger `marks-load-1012`): 11 Oct's results (297 rows) and price file are in; the join holds every
  racing day 28 Sep - 11 Oct; 12 Oct's marks are in (930 of 989 final marks with a BSP). The model check (ledger
  `model-quality-1012`, run 38318827579) with 10 and 11 Oct: 10 Oct mean absolute log error 0.408, rank
  correlation 0.911, rule CLV +2.1% (to win +4.7%); 11 Oct 0.391, 0.917, +10.1% (+5.2%); from 6 Oct 0.429, 0.912,
  +6.8% on 567 horses (to win +3.9%). The model holds; 12 Oct waits for its price file. The check had stopped at 9 Oct
  (its end date was fixed in the query), which is why 11 Oct's entry missed 10 Oct.
- **The Tote on 12 Oct** (ledger `tote-compare-1012`): no gap (47 winners, the pool 0.859 of the BSP, guaranteed
  0.900). **The other markets on 11 Oct** (ledger `all-markets-scan-1011`): 102 arbitrage polls, median GBP0.47, largest
  GBP5.93; nothing to trade.

**The thirteenth full day** (13 Oct, a Tuesday; ledger `live-day-1013`), the first under the owner's early start
(12 Oct): predictions at 04:00 UTC, the session at 05:15 UTC, trading from 06:15 UK.
- **The start.** GitHub created the 04:00 UTC predictions run at 04:17 (run 38345708274); its file was in S3 at 04:45:56
  UTC. It created the 05:15 UTC session at 05:30:58 (run 38351783965; settle 38473398044), and the first back went on at
  06:31 UK, 16 minutes into the window. The night's price archive (run 38317727386) had finished at 22:41 UTC on 12 Oct:
  Betfair's whole list is now archived (72,611 files, none left), so nothing held the UK runner in the morning.
- **+GBP416.62 after commission** on 811 backs on 137 horses in 38 races, GBP3,999.11 matched (GBP3,739.87 at Betfair's
  settled price), CLV +8.5% (the trader's horse-level figure; +8.9% order by order). A non-runner reduced the price on 49
  of the 137 horses. First backs +16.1%, top-ups +7.7%.
- **The account** read GBP5,469.67 at the settle: 12 Oct's close (GBP5,159.15) and the day make GBP5,575.77, so about
  GBP106.10 left the account (a withdrawal, presumably the owner's).
- **The limit bound by 09:34 UK**: GBP1,000 by 07:05 UK, GBP2,000 by 07:54, GBP3,000 by 08:35.

  | At Betfair's settled price, by UK hour entered | Staked | CLV |
  |---|---|---|
  | 06:00 (from 06:31; first backs +15.1%, top-ups +20.7%) | GBP778.91 | +18.9% |
  | 07:00 (first backs +33.4%, top-ups +9.1%) | GBP1,301.89 | +12.1% |
  | 08:00 (first backs -3.0%, top-ups +6.6%) | GBP1,144.92 | +5.7% |
  | 09:00 (first backs -8.1%, top-ups -7.6%) | GBP514.15 | -7.6% |
  | **Day** (first backs +16.1%, top-ups +7.7%) | **GBP3,739.87** | **+8.9%** |

  **The early window on its own**: 06:15-07:59 UK GBP2,080.80 on 109 horses at +14.7% (first backs +22.4%, top-ups
  +12.8%); 08:00-09:59 GBP1,659.07 on 73 horses at +1.6% (first backs -3.9%, top-ups +2.0%). One day, but the same
  shape as 10-12 Oct: the first hours of the window carry the day and the last hour before the limit binds loses (11 Oct
  10:00-11:59 -11%, 12 Oct 10:00 -2.4%, 13 Oct 09:00 -7.6%). The numbers are shown to the owner; the rule stays as set.
- **The replay with 12 Oct** (ledger `strategy-replay-1013`; 1-12 Oct, GBP5,000; 13 Oct's price file comes tomorrow).
  CLV x stake and the result after commission: the rule GBP4,056 and GBP4,158; a 10:00 stop GBP3,692 and GBP3,992;
  GBP5,000 a day GBP3,966 and GBP4,079; one back a horse GBP1,175 and GBP1,165. An 08:00 opening is the rule's twin
  before 13 Oct (no book was recorded earlier); 13 Oct is the first day the two can differ.
- **The fourteen days** (30 Sep - 13 Oct): +GBP1,724.48 after commission.
- **The data** (ledger `marks-load-1013`): 12 Oct's results (462 rows) and price file are in, the join holds every racing
  day 1-12 Oct (12 Oct 462 rows), 13 Oct's marks are in (750 final marks, 705 with a BSP). **The model** (ledger
  `model-quality-1013`) on 12 Oct: mean absolute log error 0.388, rank correlation 0.912, rule CLV +4.7% (to win +4.4%);
  from 6 Oct 0.422, 0.913, +6.5% on 658 horses. It holds.
- **The Tote on 13 Oct** (ledger `tote-compare-1013`): no gap (36 winners, the pool 0.814 of the BSP, guaranteed 0.905).
  **The other markets on 12 Oct** (ledger `all-markets-scan-1012`): the first read showed 477 arbitrage polls
  at a median GBP3.35 (to GBP15.37), all of the large ones Worcester 16:37's 4 TBP market. A bug in the scan, not money:
  three non-runners left five, the market showed 4 places to the off and was cut to 3 after the race (settled on 3), and
  the scan read every poll at the market's last record. Fixed to read the places each book showed at its poll
  (`research/queries/done/other_markets_scan.py`); re-run, 138 polls at a median GBP0.40, the largest GBP5.26. Nothing to
  trade.


**The fourteenth full day** (14 Oct, a Wednesday; ledger `live-day-1014`), the second early session.
- **The start.** GitHub created the predictions run at 04:13 UTC (run 38510259509), and its file was in S3 at 04:43:35
  UTC. It created the session at 05:24:32 UTC (run 38516469441; settle 38643081982), and the first back went on at 06:24
  UK, 9 minutes into the window (13 Oct: 16 minutes). The night's archive (run 38478642126) had finished at 22:38 UTC.
- **+GBP35.33 after commission** on 737 backs on 124 horses in 38 races, GBP4,000.00 matched (GBP3,891.51 at Betfair's
  settled price), CLV +1.0%. A non-runner reduced the price on 43 of the 124 horses. The account read GBP5,505.00, exactly
  13 Oct's GBP5,469.67 plus the day.
- **First backs +13.1%, top-ups -0.9%**: the first day top-ups lost while first backs won.
- **The limit bound by 09:13 UK**: GBP1,000 by 06:48 UK, GBP2,000 by 07:24, GBP3,000 by 08:21.

  | At Betfair's settled price, by UK hour entered | Staked | CLV |
  |---|---|---|
  | 06:00 (from 06:24; first backs +7.0%, top-ups +2.7%) | GBP1,200.96 | +3.8% |
  | 07:00 (first backs +22.6%, top-ups +0.5%) | GBP1,379.74 | +2.5% |
  | 08:00 (first backs +8.2%, top-ups -5.0%) | GBP1,111.67 | -3.9% |
  | 09:00 (first backs +53.8% on GBP25, top-ups -5.6%) | GBP199.14 | +2.0% |
  | **Day** (first backs +13.1%, top-ups -0.9%) | **GBP3,891.51** | **+1.0%** |

- **Five days by window entered** (Betfair's settled price; the session opened at 08:00 UK to 12 Oct, 06:15 from 13 Oct):

  | Day | 06:15-07:59 | 08:00-09:59 | 10:00 on | First backs | Top-ups |
  |---|---|---|---|---|---|
  | 10 Oct | - | GBP3,808 +12.1% | - | +18.7% | +10.0% |
  | 11 Oct | - | GBP2,845 +16.2% | GBP844 -11.3% | +13.6% | +9.2% |
  | 12 Oct | - | GBP3,728 +7.7% | GBP181 -2.4% | +19.6% | +4.5% |
  | 13 Oct | GBP2,081 +14.7% | GBP1,659 +1.6% | - | +16.1% | +7.7% |
  | 14 Oct | GBP2,581 +3.1% | GBP1,311 -3.0% | - | +13.1% | -0.9% |

  On each of 11-14 Oct the money staked last, as the GBP4,000 nears, made the least; first backs made money every day and
  top-ups on four days of five. The replay (below) still puts the rule ahead of one back a horse by a wide margin, so no
  change is proposed; the numbers are put to the owner, who decides.
- **06:15 against 08:00** (ledger `strategy-replay-1014`; 1-13 Oct, GBP5,000). 13 Oct, the first day the two openings
  differ: from 06:15 GBP663 after commission (CLV x stake GBP601), from 08:00 GBP410 (GBP313). Over 13 days: the rule
  (from 06:15) GBP4,821 and GBP4,657; from 08:00 GBP4,568 and GBP4,369; 06:15 to 10:00 GBP4,655 and GBP4,293; GBP5,000 a
  day GBP4,748 and GBP4,538; one back a horse GBP1,379 and GBP1,380. The early opening is the rule's best day yet in the
  replay; 14 Oct's price file comes tomorrow.
- **The fifteen days** (30 Sep - 14 Oct): +GBP1,759.81 after commission.
- **The data** (ledger `marks-load-1014`): 13 Oct's results (352 rows) and price file are in, the join holds every racing
  day 1-13 Oct, 14 Oct's marks are in (696 final marks, 638 with a BSP). **The model** (ledger `model-quality-1014`) on
  13 Oct: mean absolute log error 0.417, rank correlation 0.910, rule CLV -0.2% on 82 horses (to win +0.6%); from 6 Oct
  0.422, 0.912, +5.8% on 740. It holds; 13 Oct was its weakest day since 2 Oct on that measure.
- **The Tote on 14 Oct** (ledger `tote-compare-1014`): no gap (37 winners, the pool 0.795 of the BSP, guaranteed 0.909).
  **The other markets on 13 Oct** (ledger `all-markets-scan-1013`), the first day on the fixed scan: 113 arbitrage polls
  at a median GBP0.48, the largest GBP4.91; no large one came back. Nothing to trade.

**The fifteenth full day** (15 Oct, a Thursday; ledger `live-day-1015`; the audit of the evening, ledger
`audit-1015`), the third early session.
- **The start.** Predictions created 04:11 UTC (run 38680193629), file in S3 04:40:53 UTC; the session created 05:24:37
  UTC (run 38686627451; settle 38812659344), first back 06:24 UK.
- **-GBP315.66 after commission** on 606 backs on 103 horses in 38 markets (36 races settled at 21:48 UTC), GBP3,998.63
  matched, CLV -5.9%. The account read GBP5,189.34: 14 Oct's GBP5,505.00 less the day.
- **First backs +13.1%, top-ups -8.9%**, the second day running that top-ups lost while first backs won.
- **The limit bound by 08:53 UK**: GBP1,000 by 07:02, GBP2,000 by 07:38, GBP3,000 by 08:08.

  | At Betfair's settled price, by UK hour entered | Staked | CLV |
  |---|---|---|
  | 06:00 (from 06:24; first backs +12.4%, top-ups -4.1%) | GBP820.96 | +1.1% |
  | 07:00 (first backs +17.1%, top-ups -9.2%) | GBP1,813.96 | -5.9% |
  | 08:00 (first backs +0.8%, top-ups -10.7%) | GBP1,336.80 | -10.2% |
  | **Day** (first backs +13.1%, top-ups -8.9%) | **GBP3,971.72** | **-5.9%** |

- **The audit** (ledger `audit-1015`, runs 38795881426 and 38796296785). Nothing changed: the rule ran as set (the config
  identical since 12 Oct but for the 06:15 opening), the model is the one trained through 22 Sep, the predictions were
  on time; nothing went wrong: no execution error, every back's lay at the SP sent, 12 backs expired as on other days,
  the account agrees with the settle. The weakness is the top-ups, about 80% of the money, and their concentration:

  | Day | First backs | Top-ups | Horses | Ten largest horses' share | Staked under 5.0 |
  |---|---|---|---|---|---|
  | 10 Oct | +18.7% | +10.0% | 165 | 33% | 31% |
  | 11 Oct | +13.6% | +9.2% | 125 | 40% | 36% |
  | 12 Oct | +19.6% | +4.5% | 135 | 37% | 36% |
  | 13 Oct | +16.1% | +7.7% | 137 | 35% | 37% |
  | 14 Oct | +13.1% | -0.9% | 124 | 40% | 47% |
  | 15 Oct | +13.1% | -8.9% | 103 | 46% | 53% |

  The eight largest positions of 15 Oct were favourites at 2.0-3.4 with GBP140-300 each, most drifting 5-12% to the off.
  The expected edge at entry was 5-8% every day, today too. Top-ups into a horse that had drifted more than 5% since its
  first back lost 7.9% over 10-15 Oct (GBP1,153). Read as variance on a concentration that the 06:15 opening (the limit
  spent by about 09:00 UK, on fewer horses) has grown.
- **The stake a horse** (ledger `stake-per-horse-1015`, the owner's question; 1-14 Oct, GBP5,000): GBP400 to win with
  the cap a horse at GBP300 (the rule) GBP4,988, sd a day GBP331, worst day -GBP43; cap GBP200 GBP5,009, GBP326, +GBP14,
  no losing day; cap GBP150 GBP4,679, GBP304, +GBP23; cap GBP100 GBP4,365; cap GBP75 GBP4,002; GBP600 to win GBP5,442
  but sd GBP415 and worst -GBP125; GBP250 to win GBP3,582; no top-up after a 5% drift GBP4,784. A GBP200 cap matches the
  rule's profit with smaller swings; put to the owner, who decides.
- **06:15 against 08:00 again** (ledger `strategy-replay-1015`): 14 Oct in the replay, from 06:15 GBP168 after commission
  against GBP47 from 08:00 (13 Oct GBP663 against GBP410). Over 1-14 Oct: the rule GBP4,988, from 08:00 GBP4,615, cap
  GBP200 GBP5,009, cap GBP150 GBP4,679, GBP5,000 a day GBP4,950, one back a horse GBP1,498. The replay fills more kindly
  than live (14 Oct: GBP168 against the live GBP35).
- **The sixteen days** (30 Sep - 15 Oct): +GBP1,444.15 after commission.
- **horseracebase has paused the account's downloads until 22 Oct 10:42 UK** (ledger `hrb-pause-1015`): the night's
  results job (run 38811464015) was refused ("an unusually high number of data download requests"), and the scraper stops
  itself until then. Results in the database end at 13 Oct (the 14 Oct night run found 14 Oct not yet published, as
  usual). The pause began between 14 Oct 21:39 UTC and 15 Oct 04:13 UTC; our only requests in that time were the nightly
  results job (it re-asks the last 8 days each night) and the 04:00 card. The 06:00 card still comes from HRB's card page
  (15 Oct 04:13 and 11:59 UTC both scraped it), so the predictions run; but until the pause lifts the model prices each
  day without results after 13 Oct, a horse that ran on 14 Oct or later priced without that run. When it lifts the
  scraper takes up the gap itself. The model check against results (and the price join) waits for it.
- **The data** (ledger `marks-load-1015`): 15 Oct's marks are in (876 final marks, 814 with a BSP); 14 Oct's results and
  price file are not (above). **The Tote on 15 Oct** (ledger `tote-compare-1015`): no gap (38 winners, the pool 0.839 of
  the BSP, guaranteed 0.923). **The other markets on 14 Oct** (ledger `all-markets-scan-1014`): 104 arbitrage polls at a
  median GBP0.48, the largest GBP11.90 (Kempton 18:30, a 42.0 shot 1.1 minutes before the off, each way against win and
  place, 1.8% of the money at risk); no large one. Nothing to trade.

**The sixteenth full day** (16 Oct, a Friday; ledger `live-day-1016`; the audit of the evening, ledger `audit-1016`),
the fourth early session.
- **The start.** Predictions created 04:11 UTC (run 38849358297), file in S3 04:32:29 UTC (404 runners in 40 races, the
  card from HRB's card page, the CSV export being paused); the session created 05:24 UTC (run 38855606024; settle
  38971860990), first back 06:24 UK.
- **-GBP33.81 after commission** on 689 backs on 123 horses in 37 markets (35 races settled), GBP3,999.99 matched, CLV
  -3.0% at Betfair's settled price. The account read GBP5,155.53: 15 Oct's GBP5,189.34 less the day.
- **First backs +6.1%, top-ups -4.6%**, the third day running that top-ups lost, by less than on 15 Oct.
- **The limit bound at 10:36 UK**, later than any early session yet: GBP1,000 by 07:00, GBP2,000 by 08:09, GBP3,000 by
  09:30.

  | At Betfair's settled price, by UK hour entered | Staked | CLV |
  |---|---|---|
  | 06:00 (from 06:24; first backs +10.1%, top-ups +8.2%) | GBP943.04 | +8.7% |
  | 07:00 (first backs +4.0%, top-ups -4.4%) | GBP813.47 | -3.5% |
  | 08:00 (first backs +1.2%, top-ups -8.6%) | GBP747.08 | -7.1% |
  | 09:00 (first backs +7.5%, top-ups -10.7%) | GBP852.55 | -8.6% |
  | 10:00 (first backs -1.1%, top-ups -8.6%) | GBP588.81 | -7.9% |
  | **Day** (first backs +6.1%, top-ups -4.6%) | **GBP3,944.95** | **-3.0%** |

- **The shape** was back to 10-13 Oct's: 123 horses, the ten largest 35% of the money, 36% staked under 5.0 (15 Oct 46%
  and 53%). So the loss of the top-ups is not only concentration. As the audit found, the morning price's median margin
  over the BSP was +7%, against about +19% on 10-13 Oct. The first hour's money still earned (+8.7%, top-ups too); what
  was entered from 07:00 lost.

  | Day | First backs | Top-ups | Horses | Ten largest horses' share | Staked under 5.0 |
  |---|---|---|---|---|---|
  | 14 Oct | +13.1% | -0.9% | 124 | 40% | 47% |
  | 15 Oct | +13.1% | -8.9% | 103 | 46% | 53% |
  | 16 Oct | +6.1% | -4.6% | 123 | 35% | 36% |

- **The stake a horse again, 15 Oct in** (ledger `stake-per-horse-1016`, the owner's question; 1-15 Oct, GBP5,000,
  run 38979927725). After commission over the 15 days:

  | Rule | Total | SD a day | Worst day | Losing days |
  |---|---|---|---|---|
  | GBP400 to win, cap GBP300 (the rule) | GBP4,950 | GBP335 | -GBP43 | 2 |
  | cap GBP200 | GBP5,006 | GBP327 | -GBP4 | 1 |
  | cap GBP150 | GBP4,700 | GBP304 | +GBP21 | 0 |
  | cap GBP200, no top-up after a 5% drift | GBP4,842 | GBP323 | +GBP16 | 0 |
  | cap GBP300, no top-up after a 5% drift | GBP4,736 | GBP332 | -GBP48 | 2 |
  | top-ups only at 5% expected CLV (cap GBP300 / GBP200) | GBP3,916 / GBP4,002 | GBP325 / GBP311 | -GBP176 / -GBP133 | 2 |
  | GBP600 to win, cap GBP300 | GBP5,381 | GBP417 | -GBP125 | 2 |
  | one back a horse | GBP1,640 | GBP113 | -GBP125 | 1 |

  The GBP200 cap stays level with the rule, with smaller swings. The losing 15 Oct cost it GBP4 against the rule's
  GBP38. A higher bar for top-ups is worse: the money goes to more horses later in the morning, at prices that close
  less well. The replay fills more kindly than live (above), so these are comparisons, not forecasts. Put to the owner,
  who decides.
- **The replay with 15 Oct** (ledger `strategy-replay-1016`): the rule from 06:15 -GBP38 after commission on 15 Oct,
  against the live -GBP315.66 (first backs +19.8% and top-ups -3.7% in the replay, +13.1% and -8.9% live). The replay
  fills far more kindly than live, most of the gap in the top-ups' prices. From 08:00 -GBP377, cap GBP200 -GBP4, cap
  GBP150 +GBP21. Over 1-15 Oct: the rule GBP4,950, from 08:00 GBP4,239, cap GBP200 GBP5,006, cap GBP150 GBP4,700,
  GBP5,000 a day GBP4,883, one back a horse GBP1,640. 16 Oct waits for its price file.
- **The seventeen days** (30 Sep - 16 Oct): +GBP1,410.34 after commission.
- **The data** (ledger `marks-load-1016`): 16 Oct's marks are in (831 final marks, 782 with a BSP; 15 Oct 876 and 814).
  15 Oct's price file is archived (the replay read all 406 runners). Results and the price join stay at 13 Oct until
  horseracebase's pause lifts (22 Oct 10:42 UK); not a fault. **The model** (ledger `model-quality-1016`): unchanged,
  as nothing after 13 Oct has a result (from 6 Oct: Spearman 0.91 against Betfair, the top tenth +5.8% CLV).
  **The Tote on 16 Oct** (ledger `tote-compare-1016`): no gap (37 winners, the pool 0.820 of the BSP, guaranteed
  0.885). **The other markets on 15 Oct** (ledger `all-markets-scan-1015`): 124 arbitrage polls at a median GBP0.42,
  the largest GBP4.50 (Southwell 20:30, 1.0 minute before the off); nothing to trade.

**The seventeenth full day** (17 Oct, a Saturday, Champions Day at Ascot; ledger `live-day-1017`), the fifth early
session, tracked through the day at the owner's ask (research/queries/done/track_day.py, four check-ins).
- **The start.** Predictions created 04:10 UTC (run 39001593607), file in S3 04:36:46 UTC (567 runners in 60 races, the
  card from HRB's card page); the session created 05:22 UTC (run 39006043482; settle 39072519653), first back 06:23 UK.
- **+GBP71.81 after commission** on 567 backs on 148 horses in 58 markets (51 races settled), GBP4,000.00 matched, CLV
  +4.3% at Betfair's settled price. The account read GBP5,227.34: 16 Oct's GBP5,155.53 plus the day.
- **First backs +4.4%, top-ups +4.2%**: the top-ups made money for the first time since 13 Oct.
- **The limit bound at 08:00 UK**, the earliest yet (58 markets with money in them early on a Saturday): GBP1,000 by
  06:25, GBP2,000 by 06:29, GBP3,000 by 07:02. First backs were 41% of the money (about 15% on 15-16 Oct).

  | At Betfair's settled price, by UK hour entered | Staked | CLV |
  |---|---|---|
  | 06:00 (from 06:23; first backs +5.2%, top-ups +6.1%) | GBP2,832.63 | +5.6% |
  | 07:00 (first backs -0.7%, top-ups +1.3%) | GBP1,047.32 | +0.9% |
  | **Day** (first backs +4.4%, top-ups +4.2%) | **GBP3,886.51** | **+4.3%** |

- **The tracker against the settle**: at 17:17 UK the tracker read +8.6% on what had raced, at the books' BSP; the
  settle made +4.3%, because 31 of the horses backed had their price reduced for a non-runner (14 non-runners on the
  card's horses we backed), which the tracker does not apply. Champions Sprint: Almeraq GBP290 at 2.38, BSP 2.40.
- **The owner's review of 17 Oct** (ledger `strategy-review-1017`, `stake-scheme-replay-1017`, with the numbers): keep
  the lay at BSP (the backed horses win as the BSP says, A/E 1.02, and the model adds nothing to the BSP once it is
  known; holding every horse GBP550 with a worst day of -GBP1,239, against GBP1,555 laid), no lay before the off (the
  best lay 30 s before is 2.2% over the BSP: -GBP130), no price cut-off (21 and over is the best band, +11.7% CLV);
  stake to win GBP400 with a GBP15 floor and a GBP200 cap, top-ups to the stake at the price now (GBP5,776 over 1-15
  Oct in the replay against the rule's GBP4,950).
  The owner asked for it to be implemented; it is built and tested (a local commit), and the session's permission
  check held back its push to the live trader, so 18 Oct trades on the rule as before unless the owner lets it through.
- **The replay with 16 Oct** (ledger `strategy-replay-1017`): the rule from 06:15 +GBP366 after commission on 16 Oct
  against the live -GBP33.81 (15 Oct: -GBP38 against -GBP315.66); the replay fills far more kindly than live, two days
  running, so its sums are comparisons, not forecasts. Over 1-16 Oct: the rule GBP5,316, cap GBP200 GBP5,373, cap GBP150
  GBP5,031, from 08:00 GBP4,393, GBP5,000 a day GBP5,305, one back a horse GBP1,792.
- **The eighteen days** (30 Sep - 17 Oct): +GBP1,482.15 after commission.
- **The data** (ledger `marks-load-1017`): 17 Oct's marks are in (1,152 final marks, 1,082 with a BSP); Betfair's price
  files are loaded to 16 Oct; results and the price join stay at 13 Oct until horseracebase's pause lifts (22 Oct).
  **The model** (ledger `model-quality-1017`): nothing new until the results resume. **The Tote on 17 Oct** (ledger
  `tote-compare-1017`): no gap (58 winners, the pool 0.831 of the BSP, guaranteed 0.918). **The other markets on 16 Oct**
  (ledger `all-markets-scan-1016`): 123 arbitrage polls at a median GBP0.35, the largest GBP2.90; nothing to trade.

**The eighteenth full day** (18 Oct, a Sunday; ledger `live-day-1018`; the owner's QA of the afternoon, ledger
`qa-1018`), the sixth early session and **the last on the old staking**: the owner's staking (to win GBP400 at the
price now, at least GBP15 and at most GBP200 a horse, top-ups to that stake) was merged in PR #155 at about 07:00 UTC
("push the staking changes"), after the session had started at 05:22 UTC with the code of that time, so 18 Oct traded
on GBP300 a bet and top-ups to the winnings (the largest stake GBP300, every horse at 25.0 or longer under GBP15).
**19 Oct is the first day on the new staking.**
- **The start.** Predictions created 04:11 UTC (run 39096227647), file in S3 04:37:04 UTC (229 runners in 21 races, the
  card from HRB's card page); the session created 05:22 UTC (run 39100307210; settle 39169476837), first back 06:22 UK.
- **-GBP101.04 after commission** on 459 backs on 71 horses in 17 markets, GBP3,498.31 matched (a 21-race card: the
  day limit not reached; the last back 16:08 UK), CLV -3.1% at Betfair's settled price. The account read GBP5,126.30:
  17 Oct's GBP5,227.34 less the day.
- **First backs +3.4% (GBP435.05), top-ups -4.0% (GBP2,975.13)**: on a thin card the top-ups were 87% of the money, the
  ten largest horses 55% (Tommy Pickles GBP300 at 2.13), 58% under 5.0: the concentration the new staking caps.

  | At Betfair's settled price, by window entered | Staked | CLV |
  |---|---|---|
  | 06:15-07:59 (first backs +14.8%, top-ups -0.5%) | GBP394.29 | +2.1% |
  | 08:00-09:59 (first backs -12.2%, top-ups -11.2%) | GBP924.63 | -11.3% |
  | 10:00 on (first backs +5.2%, top-ups -1.3%) | GBP2,091.26 | -0.4% |
  | **Day** (first backs +3.4%, top-ups -4.0%) | **GBP3,410.18** | **-3.1%** |

- **The QA of the afternoon** (ledger `qa-1018`): no fault in the inputs or the trader; every market priced, 6 of 229
  runners had run since horseracebase's pause began (1 backed, GBP8); 5 backed horses non-runners, and 24 of the 66
  settled had their price reduced for a non-runner (the tracker read +2.2% before the reductions); the model against
  the BSP steady (median log -0.18; -0.22 to -0.35 on 10-17 Oct); the morning price's margin over the BSP +11.4%.
- **The nineteen days** (30 Sep - 18 Oct): +GBP1,381.11 after commission.
- **The data** (ledger `marks-load-1018`): 18 Oct's marks are in (476 final marks, 399 with a BSP); Betfair's price
  files to 17 Oct; results to 13 Oct until the pause lifts (22 Oct). **The model** (ledger `model-quality-1018`):
  nothing new. **The Tote on 18 Oct** (ledger `tote-compare-1018`): no gap (21 winners, the pool 0.825 of the BSP).
  **The other markets on 17 Oct** (ledger `all-markets-scan-1017`): 131 arbitrage polls at a median GBP0.54, the
  largest GBP5.16; nothing to trade.

**The nineteenth full day** (19 Oct, a Monday; ledger `live-day-1019`), the seventh early session and **the first
day on the owner's staking** (PR #155: to win GBP400 at the price now, at least GBP15 and at most GBP200 a horse,
top-ups to that stake).
- **The start.** Predictions created 04:12 UTC (run 39198318293), file in S3 04:34:04 UTC (489 runners in 47 races, the
  card from HRB's card page); the session created 05:25 UTC (run 39204506610; settle 39330378278), first back 06:26 UK.
- **+GBP339.39 after commission** on 820 backs on 140 horses in 45 markets (42 races settled), GBP4,000.00 matched, CLV
  +6.4% at Betfair's settled price. The account read GBP5,465.69: 18 Oct's GBP5,126.30 plus the day.
- **First backs +17.3%, top-ups +3.8%**; the limit bound at 08:55 UK (GBP1,000 by 06:53, GBP2,000 by 07:37, GBP3,000
  by 08:24); 06:15-07:59 +10.8% (GBP2,309.83), 08:00-09:59 -0.2% (GBP1,511.66).
- **The staking as built** (checked at 09:47 and 13:13 UK): every one of 1,049 targets was min(max(400 / (price - 1),
  15), 200); the largest horse GBP185.23 (Bass Hunter at 1.38); no horse past its target. Of the 49 horses first
  backed at 27.67 or longer (where the floor is above the to-win stake), 10 reached GBP15 (median GBP13.20): they fill
  from the sizes offered, a minute at a time, until the day limit.
- **The money moved to the long prices, and they closed best** (CLV at Betfair's settled price):

  | First price | Share 10-18 Oct (old) | Share 19 Oct (new) | CLV 10-18 Oct | CLV 19 Oct |
  |---|---|---|---|---|
  | under 3 | 17% | 8% | +2.0% | -4.0% |
  | 3-5 | 23% | 12% | +0.2% | +5.9% |
  | 5-8 | 23% | 31% | +2.0% | -7.4% |
  | 8-13 | 16% | 20% | +2.5% | +4.6% |
  | 13-21 | 11% | 12% | -2.0% | +17.3% |
  | 21 and over | 10% | 17% | +23.8% | +30.9% |
  | **All** | | | **+3.5%** | **+6.4%** |

  The ten largest horses took 31% of the money (35-55% on 14-18 Oct), 26% was staked under 5.0 (36-58%). One day: the
  bands swing widely from day to day.
- **The twenty days** (30 Sep - 19 Oct): +GBP1,720.50 after commission.
- **The data** (ledger `marks-load-1019`): 19 Oct's marks are in (996 final marks, 948 with a BSP); Betfair's price
  files to 18 Oct; results to 13 Oct until the pause lifts (22 Oct). **The model** (ledger `model-quality-1019`):
  nothing new. **The Tote on 19 Oct** (ledger `tote-compare-1019`): no gap (44 winners, the pool 0.815 of the BSP).
  **The other markets on 18 Oct** (ledger `all-markets-scan-1018`): 62 arbitrage polls at a median GBP0.42, the
  largest GBP7.94; nothing to trade.

**The twentieth full day** (20 Oct, a Tuesday; ledger `live-day-1020`), the eighth early session, the second day on
the owner's staking and **the last without the guard, the ladder and the maximum price of 200** (all three merged
during the day, live from 21 Oct; sections above).
- **The start.** Predictions created 04:11 UTC (run 39368258792), file in S3 04:30:01 UTC (318 runners, the card from
  HRB's card page); the session created 05:25 UTC (run 39374771718; settle 39503342099), first back 06:25 UK.
- **-GBP205.87 after commission** on 690 backs on 109 horses in 30 markets (29 races settled), GBP4,000.00 matched, CLV
  -3.85% at the fill prices after non-runners' reductions (24 horses' prices were cut; the trader's horse-level CLV
  -5.86%). The account read GBP5,259.81: 19 Oct's GBP5,465.69 less the day.
- **First backs +5.6% (GBP584), top-ups -5.6% (GBP3,166)**; the limit bound at 09:42 UK (GBP1,000 by 06:55, GBP2,000 by
  07:30, GBP3,000 by 08:23); 06:15-07:59 -3.0%, 08:00-09:59 -5.3%. Top-ups at a price above the horse's average closed
  -4.0% over 19-20 Oct (GBP1,097), the rest +1.2%.
- **The short and middle prices lost; the long ones held** (19-20 Oct): under 3 13% of the money at -5.4%, 3-5 13% at
  -6.4%, 5-8 26% at -8.4%, 8-13 +5.5%, 13-21 +3.2%, 21 and over 15% at +22.6%. The largest horses were GBP200 on Stay
  Hopeful (2.26, -9.4%) and Coded Welder (2.64, -2.1%) and GBP199.99 on Tralee Girl (3.15, -13.5%, won). Cherry Amber,
  GBP15 at 1000 (the owner's question), closed at 735 (+GBP1.47).
- **The owner's questions of the day, answered from the record** (ledger entries named): liquidity (`liquidity-1020`:
  thin books closed best, no size guard); the prices under our own (`below-model-1020`: 2% of the money, the guard
  now live); the top-ups in detail (`topups-1020`: the 6th and later, and those far from the first back, lose);
  drip feeding (`depth-refill-1020`: no, the levels are a few pounds and the price does not come back with money; the
  ladder instead, now live); the Benter blend (`benter-blend-1020`, `blend-ladder-replay-1020`: our blend to the BSP
  stays, a blend to the winner adds nothing to the BSP); the day limit (`day-limit-replay-1020`: keep GBP4,000, the
  money past it is about level); long prices (`longshots-1020`: the cap at 200, now live); the full review
  (`review-1020`, `rule-candidates-replay-1020`: results track CLV, 0.95; a 6% bar and the drift filters lose under
  the day limit).
- **The replay** (12-19 Oct; 20 Oct's price file not out; ledger `replay-1020`): the rule of 20 Oct GBP2,461 CLV x stake
  (GBP2,401 after commission); the ladder (the rule from 21 Oct) GBP2,711 (GBP2,611), ahead on 7 of 8 days; the ladder
  at GBP6,000 GBP2,816; **the ladder with at most 5 top-ups a horse GBP3,091 (GBP2,994)**, its money going to more
  horses' first backs (1,110 horses against 870), ahead of the ladder on 6 of 8 days: put to the owner.
- **Data.** Final marks with a BSP for 20 Oct 606 of 636; price files loaded to 19 Oct; results to 13 Oct (the pause,
  to 22 Oct). The Tote: no gap (the win pool 0.845 of the BSP); the other-markets scan of 19 Oct: arbitrage of a few
  pence a horse.

**The twenty-first full day** (21 Oct, a Wednesday; ledger `live-day-1021`), the ninth early session and **the first
on the guard, the ladder and the maximum price of 200**; the cap of 5 top-ups a horse merged during the day, live from
22 Oct.
- **The start.** Predictions created 04:12 UTC (run 39542749402), file in S3 04:34:53 UTC (375 runners, the card from
  HRB's card page); the session created 05:24 UTC (run 39549422005; settle 39681967928), first back 06:25 UK.
- **+GBP209.37 after commission** (Betfair's funds GBP5,469.18 against 20 Oct's GBP5,259.81; GBP214.44 settled before
  commission) on 597 backs on 97 horses in 36 markets, GBP3,999.99 matched; CLV +4.44% at Betfair's settled prices
  (19 horses' prices cut by a non-runner; the trader's horse-level +4.36%).
- **First backs +24.4% (GBP679), top-ups +0.3% (GBP3,245)**; the limit bound at 08:38 UK (GBP1,000 by 06:48, GBP2,000
  by 07:22, GBP3,000 by 07:53); 06:15-07:59 +6.0%, 08:00-09:59 -1.0%. The entry margin fell again: the first backs'
  price over the BSP, median log +4.4% (10-13 Oct +13.3%, 14-20 Oct +6.7%; `qa-1021`).
- **The three changes, first day** (`changes-1021`). The ladder: 110 fills, GBP1,312 (33% of the money), a median 1.2%
  below the best back (at most 6.0%); its first backs +31.3% against +19.3% at the best back, its top-ups +0.7%
  against +0.1%. The cap: nothing over 110 backed; 11 horses over 200 cleared the bar and were left (GBP15 each). The
  guard: 10 horses kept out at a read under the model's price; 5 of them were backed later over it, and at the
  reads it refused they would have closed -13.4% at the BSP.
- **The owner's questions of the day, answered from the record**: the last seven days (`qa-1021`: no change of code
  moved us; the market's morning margin over the BSP halved, the model held, HRB's stale form cost about GBP85); the
  hedge (`hedge-ratio-1021`: keep it, the even split is EV-neutral); the race types and the lay-off time
  (`review-1021`: wait for the BSP; beginners' chases -21% CLV, put to the owner); the model prototype
  (`move-model-1021`, `combo-replay-1021`: no gain in the full replay); **an accurate P&L** (`replay-vs-live-1021`,
  `execution-audit-1021`, `replay-sources-1021`): the P&L is Betfair's own, but every CLV at the fill (the trader's,
  the in-day EV, every replay to date) overstates, because Betfair cuts the price matched when a runner is withdrawn
  later: live 10-20 Oct +7.65% at the fill, +3.08% settled; the replays halve after the cuts, and live then runs at
  0.80 of them; the execution itself is clean (fills at or better than the price read, a median 0 s book, 152
  orders expired). A bar after the expected cut (`reductions-1021`, `replay-nr-bar-1021`) loses in the full replay
  (-GBP231 to -GBP481): not adopted. Replays are scored after the cuts from now on.
- **The replay** (12-20 Oct, scored after the cuts; 21 Oct's price file not out; ledger `replay-1021`), result after
  commission: the rule of 20 Oct GBP1,234; the ladder GBP1,419; **the ladder with at most 5 top-ups (from 22 Oct)
  GBP2,139** (CLV +6.1%, 1,233 horses against 967, ahead on 6 of 9 days); GBP6,000 with the cap GBP2,167 (GBP11,092
  more staked for GBP28: GBP4,000 stays). At live's 0.80 the cap is worth about GBP575 over the 9 days.
- **Data.** Final marks with a BSP for 21 Oct 706 of 757; price files loaded to 20 Oct; results to 13 Oct (the pause,
  to 22 Oct). The Tote: no gap (the winners' dividend 0.819 of the BSP); the other-markets scan of 20 Oct: arbitrage
  of GBP0.29 a horse (largest GBP2.68), the model's flagged backs negative at the BSP.

**The twenty-second full day** (22 Oct, a Thursday; ledger `live-day-1022`), the tenth early session and **the first
on the cap of 5 top-ups a horse**, with the guard, the ladder and the maximum price of 200.
- **The start.** Predictions run 39720997915 (04:11 UTC); the session created 05:25 UTC (run 39727897245; settle
  39860269291), first back 06:25 UK.
- **+GBP367.72 after commission** (Betfair's funds GBP5,836.90 against 21 Oct's GBP5,469.18, no exposure left) on 727
  fills on 155 horses, GBP3,999.93 matched; CLV +10.40% at Betfair's settled prices (45 horses' prices cut by a
  non-runner; the trader's horse-level +9.86%). The ledger settled all 38 markets it backed at GBP294.68 after its
  commission rows, GBP73.04 under the funds: no market is unsettled, so the gap is to reconcile against Betfair's
  cleared orders. The funds rule.
- **First backs +17.4% (GBP917), top-ups +8.1% (GBP2,860)**; the limit bound at 10:27 UK (GBP1,000 by 06:28, GBP2,000
  by 06:47, GBP3,000 by 08:14); 06:15-07:59 +12.9% (GBP2,609), 08:00-09:59 +5.8%, 10:00 on +0.3%. The entry margin
  recovered: the first backs' price over the BSP, median log +12.4% (21 Oct +4.4%).
- **The cap, first day** (`changes-1022`): 77 horses reached 6 fills and none went over; the trader's plan asked for
  GBP2,298 more on 71 of them, refused. The capped horses closed +4.8%, the rest +23.3%. The ladder: 47% of the money,
  its first backs +20.8% against +12.3% at the best back. The staking of 19-22 Oct: GBP15,273 at +4.37% against the
  old rule's +3.47% on the same books (`staking-1022`).
- **The replay** (12-21 Oct, scored after the cuts; 22 Oct's price file not out; `replay-1022`), result after
  commission: best back GBP1,378; the ladder GBP1,642; **the ladder with at most 5 top-ups GBP2,430** (CLV +6.1%,
  ahead on 9 of 10 days); GBP6,000 with the cap GBP2,486 (GBP12,181 more staked for GBP56: GBP4,000 stays). At live's
  0.80 the rule now is worth about GBP194 a day.
- **Data.** Final marks with a BSP for 22 Oct 782 of 866; price files loaded to 21 Oct; HRB's results back-filled
  14-21 Oct. The model's error through the stale-form days unchanged (14-21 Oct mean absolute log error 0.401, as
  10-13 Oct; `model-quality-1022`). The Tote: no gap (the winners' dividend 0.817 of the BSP); the other-markets scan
  of 21 Oct: arbitrage of GBP0.58 a horse-poll (largest GBP7.19), the model's flagged backs negative at the BSP.
- **The sectionals** (`iter111-sectionals-tf-pace`, `iter113-sectionals-served-blend`): the Blandford site's sectionals
  in every member of the served blend cut its error 0.0012 on the folds they cover (-0.0018 to -0.0006); the three
  members retrained to 13 Oct with them, to be priced on a card before they serve.

**The twenty-third full day** (23 Oct, a Friday; ledger `live-day-1023`), the eleventh early session, **cut at 07:53 UK**
when the UK runner received a shutdown signal (run 39905555613), restarted by the owner at 10:50 UK (run 39934745835).
- **The start.** Predictions run 39899030279 (04:11 UTC); the session created 05:24 UTC, first back 06:24 UK. Before the
  cut every back's lay at the SP was on Betfair (`hedge_check_1023`: 92 horses, GBP30,233.74 of winnings laid), so the
  cut left nothing open. The owner (23 Oct): "if trading ever drops, restart it yourself"; the morning watchdog now
  restarts a session that failed (never one the owner cancelled, nor with trading/STOP), and the dispatch needs the
  owner's permission rule.
- **+GBP174.56 after commission** (Betfair's funds GBP6,011.46 against 22 Oct's GBP5,836.90), the ledger's settled P&L to
  the penny, on 634 fills on 164 horses in 37 markets, GBP4,000.00 matched; CLV +4.84% at Betfair's settled prices (54
  horses' prices cut by a non-runner; the trader's horse-level +4.55%).
- **The cut's cost, by window**: before it (06:15-07:59) GBP1,701 at +9.6% (first backs +15.1%, top-ups +6.2%); after
  the restart (10:50 on) GBP2,054 at +0.9% (first backs +5.1%, top-ups -0.2%); nothing 08:00-10:49, a window that has
  run about +6% in the record. The limit bound at 13:31 UK. Entry margin: first backs' price over the BSP, median log
  +8.1%.
- **The changes** (`changes-1023`): the ladder 25% of the money, its first backs +19.8% against +6.1% at the best back;
  the cap: 49 horses at 6 fills, none over, 43 refused GBP984 more, the capped horses -3.9% against +10.0%; the guard
  kept 26 horses out under the model's price (17 backed later, +1.2% at the BSP). Staking 19-23 Oct: GBP19,028 at
  +4.46% against the old rule's +3.47% (`staking-1023`).
- **The replay** (12-22 Oct, scored after the cuts; `replay-1023`), result after commission: best back GBP1,592; the
  ladder GBP1,933; **the rule now GBP2,843** (CLV +6.5%); GBP6,000 GBP2,860 (GBP14,105 more staked for GBP17: GBP4,000
  stays). 22 Oct live ran at 0.89 of its replay. At 0.80 the rule is worth about GBP207 a day.
- **Data.** Final marks with a BSP for 23 Oct 812 of 914; price files loaded to 22 Oct (the night job of 22 Oct was
  refused by Betfair's file host, HTTP 302; the file came in later). The model's 22 Oct error 0.434. The Tote: no gap
  (the winners' dividend 0.821 of the BSP); the other-markets scan of 22 Oct: arbitrage GBP0.42 a horse-poll.
- **The sectionals serve from 24 Oct** (`serve-sectionals-1023`, PR #168): the three members retrained to 13 Oct with
  the sectionals block. The backend's sync (`blandford-sync-1023`) loaded At The Races' 107,744 runs (2020-2025) into
  sectional_runs; they are not read at serving until a model trained with them is tested. Racing TV fetched nothing
  (every request timed out after the paging): it now runs first.

**The twenty-fourth full day** (24 Oct, a Saturday; ledger `live-day-1024`), the twelfth early session and **the first
on the sectionals blend** (`serve-sectionals-1023`, PR #168).
- **The start.** Predictions run 40061334615 (04:11 UTC; the three members with 1,006 features, trained through 13 Oct,
  the sectionals table refreshed to 112,271 runs); the session created 05:23 UTC (run 40066046774; settle
  40135853173), first back 06:23 UK. No drop.
- **+GBP399.15 after commission** (Betfair's funds GBP6,410.61 against 23 Oct's GBP6,011.46; the ledger GBP399.16), the
  best day to date, on 528 fills on 130 horses in 31 markets, GBP3,999.99 matched; CLV +7.35% at Betfair's settled
  prices (37 horses' prices cut by a non-runner; the trader's horse-level +6.94%).
- **First backs +13.5% (GBP1,252), top-ups +4.3% (GBP2,526)**; GBP2,000 by 06:30 UK, the limit bound at 10:36 UK;
  06:15-07:59 +8.8% (GBP2,776), 08:00-09:59 +2.5%, 10:00 on +6.1%. Entry margin: first backs' price over the BSP,
  median log +10.9%.
- **The changes** (`changes-1024`): the ladder 46% of the money, its first backs +17.3% against +7.9% at the best back;
  the cap: 46 horses at 6 fills, none over, all 46 refused GBP1,562 more, the capped horses +0.4% against +14.3%; one
  fill matched at 205.36 on 200 asked (Betfair's better price). Staking 19-24 Oct: GBP22,806 at +4.94% against the
  old rule's +3.47% (`staking-1024`).
- **The replay** (12-23 Oct, after the cuts; `replay-1024`), result after commission: best back GBP1,734; the ladder
  GBP2,037; **the rule now GBP2,974** (+6.4%); GBP6,000 GBP3,060 (GBP16,037 more staked for GBP86: GBP4,000 stays). At
  0.80 the rule is worth about GBP198 a day.
- **Data.** Final marks with a BSP for 24 Oct 554 of 601; price files to 23 Oct (22 Oct's came in after the refused
  night). The model's 23 Oct error 0.406; the sectionals blend's first card is scored when 24 Oct's file lands. The
  Tote: no gap (the winners' dividend 0.792 of the BSP); the other-markets scan of 23 Oct: arbitrage GBP0.52 a
  horse-poll. The backend sync (`blandford-sync-1024`): Racing TV 210 horses on its first full try, At The Races
  complete (111,500 runs with sectionals); Racing TV now 100 minutes a night.

**The twenty-fifth full day** (25 Oct, a Sunday, the clocks back at 02:00; ledger `live-day-1025`), the thirteenth early
session and the second on the sectionals blend; Aintree's meeting was off after we had backed it.
- **The start.** Predictions run 40160950327 (04:11 UTC, now the same on the UK clock); the session created 05:23 UTC
  (run 40165337489), first back 06:15 UK, as before the clocks changed. The settle (run 40237211154) waited from 21:48
  to 22:17 UTC behind the recorder's evening books, which in GMT run to 22:15 UTC on the same runner: from 26 Oct the
  settle runs at 22:25 UTC.
- **+GBP308.96 after commission** by the ledger (settled from Betfair's record of the bets) on 571 fills on 123 horses in
  30 races, GBP3,609.20 matched, of which GBP710.64 void (Aintree's 7 races, GBP590.06 on 23 horses, every runner
  removed; and our own non-runners); CLV +3.69% at Betfair's settled prices (the trader's horse-level +2.96%). **The
  funds do not reconcile**: GBP6,410.61 at the session's start, GBP5,000.00 after the settle, where the day's result
  leaves about GBP6,719.57: GBP1,719.57 left the account during the day, put to the owner as a withdrawal to confirm.
- **First backs +12.4% (GBP540), top-ups +1.7% (GBP2,359)**; 06:15-07:59 +9.4% (GBP1,235), 08:00-09:59 -8.0%, 10:00 on
  +1.2% (GBP1,356): the void stakes counted to the GBP4,000 and the thin Sunday books spread the money through the day
  (the last back 16:05 UK). Entry margin +6.6%.
- **The changes** (`changes-1025`): the ladder 36% of the money, its first backs +20.5% against +6.4% at the best back;
  the cap: 74 of 123 horses at 6 fills, none over, 66 refused GBP3,258 more. Staking 19-25 Oct GBP25,705 at +4.80%
  against the old rule's +3.47%.
- **The replay** (12-24 Oct, after the cuts; `replay-1025`): the rule now GBP3,418 over 13 days (+6.5%); best back
  GBP2,134; the ladder GBP2,452; GBP6,000 GBP3,533 (GBP17,608 more staked for GBP115: GBP4,000 stays). At 0.80 about
  GBP210 a day.
- **The sectionals blend's first card** (`model-quality-1025`): 24 Oct mean absolute log error 0.382 (14-23 Oct
  0.367-0.435, about 0.40): within the range, no break; judged over the weeks to come.
- **Data.** Final marks with a BSP for 25 Oct 384 of 568; price files to 24 Oct (the night job refused by Betfair's
  file host for the second time in three nights). The Tote: no gap. Racing TV: 394 horses on the night (11,898 left).

**The twenty-sixth full day** (26 Oct, a Monday; ledger `live-day-1026`), the fourteenth early session, the first
measured from the GBP5,000.00 the owner left in the account on 25 Oct (`withdrawal-1025`).
- **The start.** Predictions run 40267953199 (04:13 UTC); the session created 05:28 UTC (run 40274377727), first back
  06:15 UK. The settle ran at 22:35 UTC on the new 22:25 schedule (run 40413626020), in settle mode and not queued.
- **+GBP240.79 after commission** (Betfair's funds GBP5,240.79 against GBP5,000.00; the ledger GBP240.80) on 664 fills
  on 162 horses in 48 races, GBP3,999.99 matched (GBP368.61 void on our own non-runners); CLV +8.04% at Betfair's
  settled prices (the trader's horse-level +7.30%). Redcar 12:25, one horse for GBP145, settled GBP+215.05: the largest
  race result to date.
- **First backs +14.0% (GBP996), top-ups +5.8% (GBP2,635)**; GBP2,000 by 06:58 UK, the limit bound at 09:30 UK;
  06:15-07:59 +9.3% (GBP2,675), 08:00-09:59 +4.5% (GBP957). Entry margin +8.3%.
- **The changes** (`changes-1026`): the ladder 47% of the money, its first backs +23.1% against +6.5% at the best back;
  the cap: 66 of 162 horses at 6 fills, none over, 62 refused GBP2,607 more. Staking 19-26 Oct GBP29,336 at +5.20%
  against the old rule's +3.47%.
- **The replay** (12-25 Oct, after the cuts; `replay-1026`): the rule now GBP3,696 over 14 days (+6.3%); at 0.80 about
  GBP211 a day. GBP6,000 adds GBP115 for GBP17,608 more staked: GBP4,000 stays.
- **The sectionals blend** (`model-quality-1026`): 24 Oct 0.382, 25 Oct 0.437 (a Sunday of small fields): 0.41 over
  two days against about 0.40 before, inside the noise.
- **Data.** Final marks with a BSP for 26 Oct 970 of 1,191; price files to 25 Oct (the night job's probe refused by
  Betfair's file host on 25 Oct too; the files came in by live-record.yml; the probe now retries). The Tote: no gap.
  Racing TV: 374 horses on the night (11,524 left).

**The twenty-seventh full day** (27 Oct, a Tuesday; ledger `live-day-1027`), the fifteenth early session, on a thin
card (Catterick, Newcastle, Wolverhampton).
- **The start.** Predictions run 40448372631 (04:11 UTC); the session created 05:26 UTC (run 40455286031), first back
  06:15 UK; the settle at 22:30 UTC (run 40595283961).
- **+GBP112.72 after commission** (Betfair's funds GBP5,353.51 against GBP5,240.79; the ledger the same) on 566 fills on
  117 horses in 29 races, GBP3,630.54 matched (GBP355.78 void): the GBP4,000 was not reached, the last back 18:43 UK;
  CLV +5.84% at Betfair's settled prices (the trader's horse-level +5.28%).
- **First backs +14.8% (GBP739), top-ups +3.2% (GBP2,535)**; 06:15-07:59 +14.6% (GBP1,401), 08:00-09:59 +0.1%, 10:00
  on -1.1% (GBP1,200): on a thin card the money after the morning made nothing. Entry margin +5.5%.
- **The changes** (`changes-1027`): the ladder 30% of the money, its first backs +24.8% against +10.3% at the best back;
  the cap: 69 of 117 horses at 6 fills, none over. Staking 19-27 Oct GBP32,611 at +5.27% against the old rule's +3.47%.
- **The replay** (12-26 Oct, after the cuts; `replay-1027`): the rule now GBP3,915 over 15 days (+6.5%); at 0.80 about
  GBP209 a day.
- **The sectionals blend** (`model-quality-1027`): 24-26 Oct 0.382, 0.437, 0.409: about 0.41 against 0.40 before, no
  change beyond the noise yet.
- **Data.** Final marks with a BSP for 27 Oct 560 of 803; price files to 26 Oct; the price-file probe passed at its first
  try (the archive holds 72,863 of Betfair's 72,875 files). The Tote: no gap. Racing TV: 387 horses (11,137 left).

**The twenty-eighth full day** (28 Oct, a Wednesday; ledger `live-day-1028`), the sixteenth early session and **the best
day to date**.
- **The start.** Predictions run 40630717411 (04:09 UTC); the session created 05:19 UTC (run 40637295622), first back
  06:15 UK; the settle at 22:29 UTC (run 40780359753).
- **+GBP530.62 after commission** (Betfair's funds GBP5,884.13 against GBP5,353.51; the ledger the same) on 788 fills on
  173 horses in 38 races, GBP4,000.00 matched (GBP159.22 void); CLV +9.95% at Betfair's settled prices (the trader's
  horse-level +9.56%).
- **First backs +15.4% (GBP870), top-ups +8.3% (GBP2,970)**; GBP2,000 by 07:36 UK, the limit bound at 13:40 UK;
  06:15-07:59 +16.0% (GBP2,034), 08:00-09:59 +0.2%, 10:00 on +4.6% (GBP1,194). Entry margin +13.1%, the widest since
  10-13 Oct.
- **The changes** (`changes-1028`): the ladder 26% of the money, its first backs +28.0% against +8.9% at the best back;
  the cap: 87 of 173 horses at 6 fills, none over. Staking 19-28 Oct GBP36,452 at +5.76% against the old rule's
  +3.47%.
- **The replay** (12-27 Oct, after the cuts; `replay-1028`): the rule now GBP4,029 over 16 days (+6.5%); at 0.80 about
  GBP201 a day.
- **The sectionals blend** (`model-quality-1028`): 24-27 Oct 0.382, 0.437, 0.409, 0.360: 0.396 over 1,231 runners
  against about 0.40 before, level to slightly better.
- **Data.** Final marks with a BSP for 28 Oct 690 of 748; price files to 27 Oct; the probe passed at its first try. The
  Tote: no gap. Racing TV: 361 horses (10,776 left).

**The twenty-ninth full day** (29 Oct, a Thursday; ledger `live-day-1029`), the seventeenth early session.
- **The start.** Predictions run 40816148131 (04:09 UTC); the session created 05:19 UTC (run 40822703292), first back
  06:15 UK; the settle at 22:29 UTC (run 40966260687).
- **+GBP294.50 after commission** (Betfair's funds GBP6,178.63 against GBP5,884.13; the ledger the same) on 716 fills on
  167 horses in 37 races, GBP4,000.00 matched (GBP113.92 void); CLV +6.60% at Betfair's settled prices (the trader's
  horse-level +6.41%). The record: 20 days, +GBP4,025.89, 16 up.
- **First backs +13.6% (GBP898), top-ups +4.5% (GBP2,988)**; GBP2,000 by 08:17 UK, the limit bound at 12:26 UK;
  06:15-07:59 +13.4% (GBP1,700), 08:00-09:59 -1.9% (GBP1,006), 10:00 on +4.0% (GBP1,179). Entry margin +10.6%.
- **The changes** (`changes-1029`): the ladder 28% of the money, its first backs +22.9% against +5.2% at the best back;
  the cap: 74 of 167 horses at 6 fills, none over; the capped horses +4.6%, the rest +10.4%. Staking
  19-29 Oct GBP40,338 at +5.84% against the old rule's +3.47%.
- **The replay** (12-28 Oct, after the cuts; `replay-1029`): the rule now GBP4,449 over 17 days (+6.7%); at 0.80 about
  GBP209 a day.
- **The sectionals blend** (`model-quality-1029`): 24-28 Oct 0.382, 0.437, 0.409, 0.360, 0.376: 0.392 over 1,576
  runners against 0.405 on 14-23 Oct, slightly better.
- **Data.** Final marks with a BSP for 29 Oct 778 of 826; price files to 28 Oct; the probe passed at its second try, the
  archive complete (72,907 files). The Tote: no gap. Racing TV: 317 horses (10,459 left), the backend timing out late
  in the run.

**The thirtieth full day** (30 Oct, a Friday; ledger `live-day-1030`), the eighteenth early session.
- **The start.** Predictions run 41001288644 (04:09 UTC); the session created 05:19 UTC (run 41007766826), first back
  06:15 UK; the settle at 22:29 UTC (run 41138471176; its email report failed, the connection closed).
- **+GBP257.90 after commission** (Betfair's funds GBP6,436.53 against GBP6,178.63; the ledger +GBP257.91, a penny of
  rounding) on 674 fills on 151 horses in 40 races, GBP4,000.00 matched (GBP188.36 void); CLV +8.50% at Betfair's
  settled prices (the trader's horse-level +8.10%). The record: 21 days, +GBP4,283.79, 17 up.
- **First backs +12.0% (GBP1,021), top-ups +7.2% (GBP2,791)**; GBP2,000 by 07:11 UK, the limit bound at 10:37 UK;
  06:15-07:59 +6.4% (GBP2,443), 08:00-09:59 +14.1% (GBP1,052), 10:00 on +5.9% (GBP316). Entry margin +14.6%.
- **The changes** (`changes-1030`): the ladder 33% of the money, its first backs +3.5% against +22.4% at the best back
  (behind the best back for the first time since 21 Oct); the cap: 71 of 151 horses at 6 fills, none over; the capped
  horses +9.3%, the rest +6.2%. Staking 19-30 Oct GBP44,149 at +6.07% against the old rule's +3.47%.
- **The replay** (12-29 Oct, after the cuts; `replay-1030`): the rule now GBP4,841 over 18 days (+6.8%); at 0.80 about
  GBP215 a day. It took 2 h 11 min; the query job's limit is raised from 180 to 330 minutes.
- **The sectionals blend** (`model-quality-1030`): 24-29 Oct 0.382, 0.437, 0.409, 0.360, 0.376, 0.402: 0.394 over 1,963
  runners against 0.405 on 14-23 Oct, slightly better.
- **Data.** Final marks with a BSP for 30 Oct 875 of 972; price files to 29 Oct; the probe passed at its first try. The
  Tote: no gap. Racing TV: 181 horses (10,278 left), 73 requests timed out.

**The thirty-first full day** (31 Oct, a Saturday; ledger `live-day-1031`), the nineteenth early session.
- **The start.** Predictions run 41167268550 (04:07 UTC); the session created 05:16 UTC (run 41171940492), first back
  06:15 UK; the settle at 22:29 UTC (run 41248406523; its email report failed again, the connection closed).
- **+GBP248.14 after commission** (Betfair's funds GBP6,684.67 against GBP6,436.53; the ledger the same) on 686 fills
  on 167 horses in 45 races, GBP3,999.99 matched (GBP889.21 void: Southwell's last five races, GBP482.12, voided); CLV
  +7.33% at Betfair's settled prices (the trader's horse-level +5.69%). The record: 22 days, +GBP4,531.93, 18 up.
- **First backs +10.7% (GBP928), top-ups +5.9% (GBP2,197)**; GBP2,000 by 06:59 UK, the limit bound at 09:19 UK, the
  earliest yet; 06:15-07:59 +8.5% (GBP2,351), 08:00-09:59 +3.8% (GBP774). Entry margin +17.4%, the widest yet.
- **The changes** (`changes-1031`): the ladder 34% of the money, its first backs +9.5% against +11.8% at the best back;
  the cap: 62 of 167 horses at 6 fills, none over; the capped horses +1.3%, the rest +10.7%. Staking 19-31 Oct
  GBP47,274 at +6.15% against the old rule's +3.47%.
- **The replay** (12-30 Oct, after the cuts; `replay-1031`): the rule now GBP5,441 over 19 days (+6.9%); at 0.80 about
  GBP229 a day.
- **The sectionals blend** (`model-quality-1031`): 24-30 Oct 0.382, 0.437, 0.409, 0.360, 0.376, 0.402, 0.389: 0.393 over
  2,399 runners against 0.405 on 14-23 Oct, slightly better over a week.
- **Data.** Final marks with a BSP for 31 Oct 740 of 914; price files to 30 Oct; the probe passed at its first try. The
  Tote: no gap. The last Racing TV night: 999 horses (9,279 left); At The Races added 555,760 rows; Racing TV off from
  1 Nov (the owner, PR #177).

**The thirty-second full day** (1 Nov, a Sunday; ledger `live-day-1101`), the twentieth early session.
- **The start.** Predictions run 41271883619 (04:08 UTC); the session created 05:16 UTC (run 41276321912), first back
  06:15 UK; the settle at 22:30 UTC (run 41357434066; its email report failed again, the connection closed, the third
  night).
- **+GBP468.36 after commission** (Betfair's funds GBP7,153.03 at the session's end against GBP6,684.67; the ledger the
  same) on 751 fills on 156 horses in 35 races, GBP4,000.00 matched (GBP110.04 void); CLV +7.99% at Betfair's settled
  prices (the trader's horse-level +7.77%). The record: 23 days, +GBP5,000.29, 19 up.
- **The funds after the day.** At the settle the account read GBP5,000.00 with nothing exposed: GBP2,153.03 left it
  between 16:39 and 22:30 UTC, the owner's withdrawal leaving GBP5,000 (confirmed 2 Nov, `withdrawal-1101`). The next
  day starts from GBP5,000.00; the GBP4,000 day limit is inside it. **The owner withdraws each Sunday** (2 Nov; 25 Oct
  and 1 Nov were both Sundays, each leaving GBP5,000.00): a Sunday's result is the funds at the session's end against
  the day before (the session's own funds_end, before the withdrawal), and the Monday is measured from what is left.
- **First backs +13.3% (GBP852), top-ups +6.5% (GBP3,038)**; GBP2,000 by 07:18 UK, the limit bound at 10:56 UK;
  06:15-07:59 +13.1% (GBP2,195), 08:00-09:59 -0.3% (GBP1,195), 10:00 on +5.1% (GBP500).
- **The changes** (`changes-1101`): the ladder 37% of the money, its first backs +22.8% against +3.5% at the best back;
  the cap: 86 of 156 horses at 6 fills, none over; the capped horses +8.6%, the rest +5.9%. Staking 19 Oct - 1 Nov
  GBP51,164 at +6.29% against the old rule's +3.47%.
- **The replay** (12-31 Oct, after the cuts; `replay-1101`): the rule now GBP5,624 over 20 days (+6.8%); at 0.80 about
  GBP225 a day.
- **The sectionals blend** (`model-quality-1101`): 31 Oct 0.411; 24-31 Oct 0.395 over 2,753 runners against 0.405 on
  14-23 Oct, still slightly better.
- **Data.** Final marks with a BSP for 1 Nov 765 of 807; price files to 31 Oct. The Tote: no gap. The first night with
  Racing TV off: At The Races complete (426 pages), nothing new; sectional_runs 153,426 rows.

**The thirty-third full day** (2 Nov, a Monday; ledger `live-day-1102`), the twenty-first early session, the first
measured from the GBP5,000.00 the owner left after the Sunday withdrawal (`withdrawal-1101`).
- **The start.** Predictions run 41386794685 (04:08 UTC); the session created 05:18 UTC (run 41393205485), first back
  06:15 UK; the settle at 22:29 UTC (run 41537729120; its email report failed again, the connection closed, the fourth
  night).
- **+GBP206.33 after commission** (Betfair's funds GBP5,206.33 against GBP5,000.00; the ledger the same) on 650 fills on
  139 horses in 30 races, GBP3,999.99 matched (GBP146.76 void); CLV +4.69% at Betfair's settled prices (the trader's
  horse-level +4.52%). A small Monday card (Plumpton, Southwell, Wolverhampton, Chelmsford): the limit reached only at
  15:46 UK. The record: 24 days, +GBP5,206.62, 20 up.
- **First backs +12.1% (GBP786), top-ups +2.8% (GBP3,067)**; GBP2,000 by 07:27 UK; 06:15-07:59 +11.2% (GBP2,152),
  08:00-09:59 -11.2% (GBP689), 10:00 on +1.7% (GBP1,012).
- **The changes** (`changes-1102`): the ladder 36% of the money, its first backs +20.7% against +4.9% at the best back,
  its top-ups +16.6% against -3.8%; the cap: 78 of 139 horses at 6 fills, none over; the capped horses +4.2%, the rest
  +5.6%. Staking 19 Oct - 2 Nov GBP55,017 at +6.18% against the old rule's +3.47%.
- **The replay** (12 Oct - 1 Nov, after the cuts; `replay-1102`): the rule now GBP6,195 over 21 days (+6.9%); at 0.80
  about GBP236 a day.
- **The sectionals blend** (`model-quality-1102`): 1 Nov 0.430, its weakest card; 24 Oct - 1 Nov 0.399 over 3,136
  runners against 0.405 on 14-23 Oct, the margin narrowing.
- **Data.** Final marks with a BSP for 2 Nov 540 of 569; price files to 1 Nov. The Tote: no gap. Sectionals: At The
  Races complete, nothing new.

**The trading watchdog** (3 Nov; the owner: "We need to prevent this from happening ... Or alert me if it does
happen"). On 3 Nov the UK runner received a shutdown signal at 06:09 UTC (run 41583026163), before the first back,
as on 23 Oct at 06:53 UTC; nothing traded until the restart at 07:16 UTC (run 41595221448). Both times fall in
Ubuntu's default window for the daily unattended upgrade (06:00 UTC plus up to an hour), after which needrestart can
restart the runner's service: `runner-diagnose.yml` (read-only, dispatched after the racing) reads the server's own
record to confirm it before anything on the server is changed. Meanwhile `trading-watchdog.yml` runs on GitHub's own
runners every 10 minutes from 05:00 to 09:59 UTC and every 30 minutes to 20:30 (`scripts/session_watchdog.py`): a
session that ended in failure, or none by 05:45 UTC, is restarted (mode trade, today; at most 3 times a day, never
with trading/STOP set or unreadable, never after 20:30 UK, never one the owner cancelled), a session waiting 20
minutes for the runner is reported, and each event goes to the owner in the day's GitHub issue "Live trading:
<day>". live-trade.yml is not changed.

**The thirty-fourth full day** (3 Nov, a Tuesday; ledger `live-day-1103`), the twenty-second early session, the first
day down since 27 Oct and the one the owner asked audited ("changed or broke something ... or just natural variance?").
- **The start.** Predictions run 41576320042 (04:08 UTC); the session created 05:17 UTC (run 41583026163) and killed at
  06:09 UTC by the server's unattended upgrade (below) before any back; restarted by hand at 07:16 UTC (run 41595221448),
  first back 07:16 UK; the settle at 22:30 UTC (run 41731346063; its email report failed again, the fifth night).
- **-GBP74.30 after commission** (Betfair's funds GBP5,132.03 against GBP5,206.33; the trader's own count -GBP60.44) on
  570 fills on 123 horses in 36 markets, GBP3,999.99 matched (GBP47.52 void; 28 prices cut by other non-runners, 13 of
  them in one Fairyhouse race); CLV +1.21% at Betfair's settled prices (the trader's horse-level +0.83%), the weakest
  day on the rule of 19 Oct (the record since: +3.7% to +10.4%). The limit reached 11:52 UK. One race made the day:
  Fairyhouse 13:45 -GBP49.12 on five horses. The record: 25 days, +GBP5,132.32, 20 up.
- **The audit's answer: nothing changed or broke.** The trader's code, model and predictions path are those of 27 Oct;
  the same config line as 1 and 2 Nov; the watchdog ran 36 times and acted on nothing (no issue opened). The one real
  difference is the lost 06:15-07:16 hour, the window where the record's +11% CLV sits: today's 06:15-07:59 window
  (from 07:16) made +5.1% on GBP2,075, 08:00-09:59 -4.2% (GBP1,052), 10:00 on -1.8% (GBP792); first backs +4.8%
  (GBP940), top-ups +0.1% (GBP2,979). Within one standard deviation of the record's day (GBP189 on a GBP241 mean from
  19 Oct). The edge was thin, not absent.
- **The changes** (`changes-1103`): the ladder 48% of the money (125 fills, GBP1,902), its first backs +5.2% against
  +4.2% at the best back, its top-ups +1.6% against -1.2%; the cap: 67 of 123 horses at 6 fills, none over; the capped
  horses -0.2%, the rest +4.8%; two ladder fills landed at 201.64 with the best back at 200.00 (the cap reads the best
  back). Staking 19 Oct - 3 Nov GBP58,936 at +5.85% against the old rule's +3.47%.
- **The replay** (12 Oct - 2 Nov, after the cuts; `replay-1103`): the rule now GBP6,311 over 22 days (+6.7%); at 0.80
  about GBP229 a day; 2 Nov GBP116; 3 Nov waits for its price file.
- **The sectionals blend** (`model-quality-1103`): 2 Nov 0.381; 24 Oct - 2 Nov 0.398 over 3,405 runners against 0.405
  on 14-23 Oct.
- **Data.** Final marks with a BSP for 3 Nov 629 of 682; price files to 2 Nov. The Tote (3 Nov): no gap, the pool's
  dividend under the BSP on all 36 winners (median 0.78 of it), the 5% pairs losing at every mark. The scan of 2 Nov:
  73 horse-polls of arbitrage across win, place, each-way and the TBP books (median GBP0.49, largest GBP10.76, 0.4% on
  the money at risk); the model's flagged offers in the other markets negative at the BSP across the board.
  Sectionals: At The Races complete, nothing new (run 41554562159).

**When to bet** (the owner, 4 Nov: "Evaluate when is the best time to bet; both on prices and market depth /
liquidity. Night before? At 4am? ... Model the optimal timing for profit"; `research/arms/timing.py`, run 41789073541,
22 days 12 Oct - 2 Nov, the live rule through the trader's own code, every back closed at the BSP, after the
non-runners' cuts, scale 1.0, live has run at 0.80; ledger `timing-1104`). The edge is in the first two hours and the
depth is not: priced at the hour each back was entered (no day limit), the CLV after the cuts runs 13.5% at 06 UK
(GBP1,388 a day taken), 6.1% at 07 (GBP659), 5.3% at 08 (GBP583), 1.7% at 09, 2.2% at 10, under 1% from 11, -2.0% at
13; by time to the off 18.4% at 12-18 hours, 9.3% at 8-12, 5.2% at 4-8, 1.2% at 2-4, -1.3% at 1-2. The books grow the
other way: the best back's size a median GBP2.79 at 06, GBP3.30 at 08, GBP5.30 at 11, GBP12-13 from 15; the spread
25% at 06, 12.5% at 08, 6% in the afternoon; a market's matched money GBP881 at 06, GBP10,180 at 13. So the day is
won before 09:00 UK: a start at 07:00 makes GBP98 a day at 0.80 against the rule's GBP228, at 08:00 GBP59 (the lost
hour of 3 Nov). Earlier than 06:15: from 05:15 (the GMT days only, 26 Oct - 2 Nov, when the trader's books exist
then) +GBP11 a day at 1.0 (GBP2,753 against GBP2,668 over 8 days; the 05 hour's book a 160% spread, GBP113 a day
taken at 15.7%); the evening before (17:00-21:30 UK, then the morning, one day limit) +GBP12 a day (GBP6,534 against
GBP6,262; money in the evening on 15 of 22 days, GBP178 a day at 16-19% after the cuts; the evening's books after 20
UK a median spread of 2,600-3,100% and GBP264-329 matched a market), read with the morning's predictions (a small
look-ahead the night-before run now removes). The day limit: the rule's own capacity is about GBP5,000 a day; GBP3,000
GBP248 a day, GBP4,000 GBP272, GBP5,000 GBP278, GBP6,000 GBP279 (1.0, 2% as an approximation): the limit is at the
knee. The one larger lever: GBP1,000 to win a horse (GBP500 a bet at most) puts more into the first hour (GBP1,655
against GBP1,388) and reaches GBP4,000 by 10:57 against 11:45: GBP298 a day at GBP4,000 against GBP272, GBP326 at
GBP6,000, with wider days (2 Nov GBP108 against GBP161, 24 Oct GBP745 against GBP446). 04:00 cannot be read: no book
was kept between the evening record and the trader's start; the overnight record (betfair-prices.yml, from 4 Nov)
keeps one every 10 minutes from 22:30 to 04:52 UTC, and predictions the night before (predict-evening.yml, 21:50 UTC,
predictions_evening/) are ready for a session then. Nothing in the live rule changes (the owner decides).

**No new bets after 10:00 UK** (the owner, 4 Nov: "stop betting after 10am, save this for other strategies"; from 5
Nov; ledger `live-by-hour-1104`). The live record by the time of the bet (10 Oct-4 Nov): before 10:00 UK GBP88,110
staked at +5.5% CLV after the non-runners' cuts and GBP+4,831; from 10:00 GBP14,518 at about 0% and GBP+155. The rule's
window is now 05:15-10:00 UK (`trading/config_live.json` trade_until), each race still to 15 minutes before its off at
the latest; the scheduled session stays on to 21:35 (`live-trade.yml`) to send again any lay at the SP that did not
go through and to settle every race. The money not staked by 10:00 is left for other strategies.

**Trading from 05:15 UK, and the upgrades kept off the trader** (the owner, 4 Nov: "fix the update issue. Trade from
05:15."). The window opens at 05:15 UK from 5 Nov (`trading/config_live.json` trade_from, 06:15 since 12 Oct): in GMT
the 05:17 UTC session trades from its start; in summer time its start is 06:17 UK, so nothing changes until the
clocks go back. The timing study put the books before 06:15 at 15.7% CLV after the cuts on the GMT days, GBP113 a day
taken, about GBP9 a day at the live scale (`timing-1104`). Nothing else in the rule changes. The update fix
(`runner-fix-upgrades.yml`, dispatched once, queued behind the day's session so it interrupts nothing): needrestart
never restarts the runner's service (`/etc/needrestart/conf.d/50-actions-runner.conf`), and the daily unattended
upgrade runs at 21:45 UTC plus up to 10 minutes, after the trading and before the 22:25 settle
(`/etc/systemd/system/apt-daily-upgrade.timer.d/override.conf`); it needs passwordless sudo for the runner's user and
changes nothing without it (the run says what to run as root instead). The watchdog stays as the second line.

**The horse paper agents, retired** (the owner, 4 Nov: "Keep the current live rule. Retire the others"; ledger
`paper-agents-retired-1104`). The live rule stays live as it is. The five paper agents (backs_floor50, backs_win1000,
lays, quotes_model3, quotes_mid2) and the control's replay are retired before their forward test began:
`paper-horses.yml` and `paper-horses-intraday.yml` run on dispatch only, and their tiles are off the traders
dashboard. Their last reading (12 Oct-2 Nov at 0.80, after the cuts, ledger `paper-agents-rescore-1104b`): the control
GBP+4,694 (21 of 22 days up), floor50 GBP+4,924 (ahead on 12), win1000 GBP+5,150 (ahead on 11; held by the depth, 38%
of its GBP1,000 winnings a horse against the live 68% of GBP400), lays GBP+579 (GBP+195 of it at the SP, all laid
before 07:00), quotes_model3 GBP-236, quotes_mid2 GBP-14,043. The code stays for the record.

**The paper agents on one book** (the owner, 4 Nov: "make these individual agents with the strategy attached, paper
trade them and track it in detail in the trading dashboard. We need to be careful that they dont conflict with each
other e.g. taking the price for one, removes the price for others"). Each strategy on the desk is an agent with its own
paper account and ledger, and its own tile on the traders dashboard (`dashboard/traders.py`, the horse-agent-* paper
traders, read from `paper/horses/shared/agents/<agent>/<day>/markets.csv`). All of them trade each day together on one
shared book (`research/arms/core.py` run_agents, SharedReplayData): the live trader's real fills are already out of
the recorded books; the live rule's replay steps first each minute, then the agents in an order that turns each
minute; whatever one takes from the backers' or the layers' side is gone for the rest, and two quotes at one price
queue one behind the other. So no two agents are credited with the same money, and none with what the live trader
took. The first, standalone run of the desk (each strategy alone on the book) is not used.

**The horse paper desk** (the owner, 4 Nov: "Keep the current proven profitable strategy as live. Let's paper trade
any others that look promising; Backs, Lays, High Volume Trading each side of the line"; `research/paper/horses.py`,
`paper-horses.yml` daily at 06:20 UTC; ledger `paper-desk-1104`). The live rule stays as it is. Five strategies are
paper traded beside a replay of the live rule (the control), each frozen on 4 Nov, on every racing day's recorded
books through the trader's own code once the day's price file is in (two days after), no order placed anywhere: the
rule with a GBP50 floor at 21 and over; the rule to win GBP1,000 (GBP500 a bet); the lays (3% under the expected
close, at 20 or under, GBP400 at risk a horse); and both sides of the line (`research/arms/quotes.py`), a resting back
above and a resting lay below a fair price on every runner, GBP10 a quote, GBP100 a runner a side, GBP4,000 a day,
around the closing model's expected BSP at 3% (quotes_model3) and around the market's mid at 2% (quotes_mid2), each
fill hedged at the SP. The horse books carry no traded ladder, so a resting order is matched only when the market
trades through its price or offers across it, or by half the money traded at its price beyond the queue shown ahead
of it. The gate, set before the first forward day (5 Nov) and read after 20 forward racing days: a backs variant's
day minus the control's, a paired bootstrap 90% interval wholly above zero and ahead on 12 of 20; the lays and the
quotes, the day at 0.80 with its interval wholly above zero, up on 12 of 20, no day worse than GBP-200. Promotion only
on the owner's word. The days before 5 Nov are scored apart (the backs and lays were chosen on them).

**The thirty-fifth full day** (4 Nov, a Wednesday; ledger `live-day-1104`), the twenty-third early session, the last
on the 06:15-21:30 window (from 5 Nov 05:15-10:00 UK, `window-1000`).
- **The start.** Predictions run 41771340924 (04:08 UTC); the session 05:17-19:15 UTC (run 41778286959), first back
  06:15 UK; it ran through the 06:53 upgrade timer; the watchdog green all day, no restart; the settle at 22:29 UTC in
  settle mode (run 41925718863; its email report failed again, "Connection unexpectedly closed", the sixth night).
- **+GBP74.86 after commission** (Betfair's funds GBP5,206.89 against GBP5,132.03; the ledger's settled +GBP81.01
  before commission) on 754 fills on 170 horses in 41 races, GBP3,999.99 matched; CLV +1.82% at Betfair's settled
  prices; 48 horses' prices cut by later non-runners. 06:15-07:59 +4.0% (GBP2,135), 08:00-09:59 +1.3% (GBP1,138),
  10:00 on -6.2% (GBP497). The record: 26 days, +GBP5,207.18, 21 up.
- **The replay** (`replay-1104`), 12 Oct - 3 Nov after the cuts: the rule +GBP6,000 over 23 days (about +GBP4,800 at
  the live scale). The runner fix failed for want of passwordless sudo (`runner-fix-1104`): nothing changed, the root
  commands are with the owner.

**The thirty-sixth full day** (5 Nov, a Thursday; ledger `live-day-1105`), the twenty-fourth early session and the
first on the 05:15-10:00 UK window (`window-1000`).
- **The start.** Predictions run 41965929557 (04:08 UTC); the 05:16 session (run 41973013527) first backed at 05:17 UK
  and was cancelled at 06:58:35 UTC by the upgrade timer again; the watchdog restarted it at 07:09:41 (run 41985245343,
  to 21:30 UTC), about 11 minutes without a read. The settle at 22:29 UTC in settle mode (run 42121936903; its email
  failed again, this time "421 server busy").
- **+GBP179.47 after commission** (Betfair's funds GBP5,386.36 against GBP5,206.89; the ledger's settled +GBP179.48) on
  681 fills on 155 horses in 44 races, GBP3,934.82 matched; CLV +4.62% at Betfair's settled prices; 31 horses' prices
  cut by later non-runners. 05:15-07:59 +5.1% (GBP2,874), 08:00-09:59 +3.3% (GBP1,004); one GBP2.44 top-up at 10:00:02
  (the window takes the whole 10:00 minute), nothing after. In line with the record before 10:00 (+5.5% after the
  cuts, `live-by-hour-1104`). The record: 27 days, +GBP5,386.65, 22 up.
- **The replay** (`replay-1105`), 12 Oct - 4 Nov after the cuts: the rule +GBP6,292 over 24 days (about +GBP5,030 at
  the live scale). The runner fix's root commands are still with the owner.

**The thirty-seventh full day** (6 Nov, a Friday; ledger `live-day-1106`), the twenty-fifth early session and the
second on the 05:15-10:00 UK window.
- **The start.** Predictions run 42160727669 (04:08 UTC); the session 05:16-21:30 UTC (run 42167481329) with no
  restart, first back 05:17 UK, last 09:57 UK; the settle at 22:29 UTC in settle mode (run 42305111106; its email failed
  again). The night-before run at 00:10 UK (42137966974, started 00:35 UTC) gave the same 332 prices as the 04:08 run
  (`night-before-1106`).
- **+GBP327.21 after commission** (Betfair's funds GBP5,713.57 against GBP5,386.36) on 462 fills on 103 horses in 33
  races, GBP2,942.70 matched; CLV +12.59% at Betfair's settled prices; 20 horses' prices cut by later non-runners.
  05:15-07:59 +14.3% (GBP2,364), 08:00-09:59 +4.2% (GBP490), nothing after 10:00. The record: 28 days, +GBP5,713.86,
  23 up.
- **The replay** (`replay-1106`), 12 Oct - 5 Nov after the cuts: the rule +GBP6,129 over 25 days (5 Nov -GBP163 in the
  replay against +GBP179 live). The runner fix's root commands are still with the owner.

**The thirty-eighth full day** (7 Nov, a Saturday; ledger `live-day-1107`), the twenty-sixth early session and the
third on the 05:15-10:00 UK window.
- **The start.** Predictions run 42337070938 (04:07 UTC); the session 05:16-21:30 UTC (run 42341990868) with no
  restart, first back 05:16 UK, the GBP4,000 day limit reached at 09:30 UK; the settle at 22:29 UTC in settle mode (run
  42420871486; its email failed again). The night-before run (42319060480, started 00:34 UTC) again gave the morning's
  prices exactly (`night-before-1107`).
- **+GBP282.19 after commission** (Betfair's funds GBP5,995.76 against GBP5,713.57) on 692 fills on 161 horses in 43
  races, GBP3,999.99 matched; CLV +4.52% at Betfair's settled prices; first backs +12.7%, top-ups +1.6%; 19 horses'
  prices cut by later non-runners. The record: 29 days, +GBP5,996.05, 24 up.
- **The replay** (`replay-1107`), 12 Oct - 6 Nov after the cuts: the rule +GBP6,441 over 26 days (6 Nov +GBP312 in the
  replay against +GBP327 live). The runner fix's root commands are still with the owner.

**The thirty-ninth full day** (8 Nov, a Sunday; ledger `live-day-1108`), the twenty-seventh early session and the
fourth on the 05:15-10:00 UK window.
- **The start.** Predictions run 42445547236 (04:07 UTC); the session 05:16-21:30 UTC (run 42450113187) with no
  restart, first back 05:16 UK; the settle at 22:29 UTC in settle mode (run 42530479876; its email failed again). The
  night-before run (42430730042, started 00:39 UTC) gave the morning's prices exactly for the third night.
- **+GBP270.38 after commission** (the session's funds GBP5,995.76 -> GBP6,266.14) on 353 fills on 82 horses in 21
  races, GBP2,474.27 matched; CLV +7.23% at Betfair's settled prices. After the session the owner withdrew GBP1,266.14
  (funds GBP5,000.00 at the settle), as on earlier Sundays. The record: 30 days, +GBP6,266.43, 25 up.
- **The replay** (`replay-1108`), 12 Oct - 7 Nov after the cuts: the rule +GBP6,540 over 27 days (7 Nov +GBP100 in the
  replay against +GBP282 live). The runner fix's root commands are still with the owner.

**The fortieth full day** (9 Nov, a Monday; ledger `live-day-1109`), the twenty-eighth early session and the fifth
on the 05:15-10:00 UK window.
- **The start.** Predictions run 42560152807 (04:08 UTC); the session 05:17-21:30 UTC (run 42566487165), first back
  05:18 UK, none after 10:00; the settle at 22:29 UTC in settle mode (run 42712340804; its email failed again).
- **+GBP30.72 after commission** (Betfair's funds GBP5,000.00 -> GBP5,030.72) on 329 fills on 70 horses in 21 races,
  GBP2,074.63 matched; CLV -0.37%, the first live day near zero. The first backs went in only 3.3% over the BSP (other
  days 5-12%) and closed +4.2%; the top-ups closed -1.5% and the capped horses -0.7%: the morning's prices held to the
  off. The record: 31 days, +GBP6,297.15, 26 up.
- **The replay** (`replay-1109`), 12 Oct - 8 Nov after the cuts: the rule +GBP6,722 over 28 days (8 Nov +GBP182 in the
  replay against +GBP270 live).

**The forty-first full day** (10 Nov, a Tuesday; ledger `live-day-1110`), the twenty-ninth early session and the sixth
on the 05:15-10:00 UK window.
- **The start.** Predictions run 42753868791 (04:08 UTC); the night-before run 42729389887 (00:34 UTC) gave the same
  prices as the morning (159 runners, mean difference 0.000); the session 05:17-21:30 UTC (run 42761248141), first back
  05:18 UK, the last order a GBP3.49 top-up at 10:00:27 UK (inside the 10:00 minute); the settle at 22:30 UTC in settle
  mode (run 42915105190; its email failed again).
- **+GBP17.25 after commission** (Betfair's funds GBP5,030.72 -> GBP5,047.97) on 237 fills in 18 races, GBP1,789.84
  matched; the trader's CLV -0.15%, a second flat day. The first backs closed +2.6% (06:15-07:59 +5.7%, 08:00-09:59
  -7.9%), the top-ups -1.2%; 28 horses reached the cap of 5 top-ups (GBP1,365.66, CLV -2.05% at the settled price),
  the other 26 +5.32%. The record: 32 days, +GBP6,314.40, 27 up.
- **The replay** (`replay-1110`) is unchanged to 9 Nov: 10 Nov's price file loads tonight.

**The forty-second full day** (11 Nov, a Wednesday; ledger `live-day-1111`), the thirtieth early session and the
seventh on the 05:15-10:00 UK window.
- **The start.** Predictions run 42957238013 (04:08 UTC); the night-before run 42932614232 (00:36 UTC) gave the same
  prices as the morning (211 runners, mean difference 0.000); the session 05:17-21:30 UTC in one run (42964749606: it
  came through the upgrade timer, the watchdog restarted nothing), first back 05:17 UK, the last order at 10:00:47 UK
  (inside the 10:00 minute); the settle at 22:29 UTC in settle mode (run 43112186658; its email failed again).
- **+GBP57.41 after commission** as Betfair settled the trader's own orders, on 187 fills in 17 races, GBP1,638.04
  matched; the trader's CLV +0.24%, a third flat day. The first backs closed +0.7%, the top-ups +0.2%; 05:15-07:59
  -3.3% (GBP1,219.80), 08:00-09:59 +11.4% (GBP367.64). 23 horses reached the cap of 5 top-ups (GBP1,097.28, +5.52% at
  the settled price), the other 16 -10.48%. The record: 33 days, +GBP6,371.81, 28 up.
- **The account's funds no longer isolate the trader.** They fell GBP5,047.97 -> GBP4,970.83 (-GBP77.14). The
  GBP134.55 beside the trader's result is on the greyhound early lay's side: it placed real orders on the same account
  from 10:46 to 18:18 UTC (its ledger: -GBP33.70 locked, GBP93.97 of lays left to the result; its check against
  Betfair's settled bets did not run), and no other trader left a live record of the day (ledger `account-day-1111`).
  From here the record takes Betfair's settled figure for the trader's own orders.
- **The trader's code changed for 12 Nov** (PR #316, merged 21:34 UTC, the owner: "Merge"): a lost Betfair reply is
  settled only by an order not seen before, and a top-up's failed lay is sent again (ledger `live-lost-reply-1111`,
  `live-topup-lay-retry-1111`, `live-lost-reply-unsynced-1111`). The settle ran on it; the first session on it is 12 Nov's.
- **The races left alone, counted** (ledger `skipped-races-1111`): by 10:00 UK 87 of 1,595 races read since 1 Oct
  were never whole, 86 of them Irish, for runners Betfair lists and the morning card does not (reserves by every
  sign); 4 of 191 since 5 Nov. No change.
- **The replay** (`replay-1111`) now reaches 10 Nov: the rule +GBP56.19 at the BSP, +GBP30.98 after the result.

**The forty-third full day** (12 Nov, a Thursday; ledger `live-day-1112`), the thirty-first early session and the
eighth on the 05:15-10:00 UK window; the first session on the lost-reply fix (PR #316).
- **The start.** Predictions run 43152760021 (04:08 UTC); the night-before run 43128632737 (00:37 UTC) differed from
  the morning for the first night in seven (201 runners, mean absolute log difference 0.087; ledger
  `night-before-1112`); the session 05:17-21:30 UTC in one run (43160416946), first back 05:17 UK, the last order at
  09:51:41 UK; the settle at 22:30 UTC in settle mode (run 43320446205; its email failed again).
- **+GBP25.31 after commission** as Betfair settled the trader's own orders, on 311 fills on 69 horses, GBP2,007.70
  matched; the trader's CLV +3.63%. The first backs closed +5.9%, the top-ups +3.1%; 05:15-07:59 +4.6%
  (GBP1,358.57), 08:00-09:59 +1.6% (GBP649.13). 33 horses reached the cap of 5 top-ups (GBP1,451.83, +0.80% at the
  settled price), the other 36 +11.03%. The record: 34 days, +GBP6,397.12, 29 up.
- **The account.** Funds GBP4,970.83 -> GBP4,959.75 (-GBP11.08), GBP36.39 beside the trader's result. The greyhound
  early lay placed real orders on the same account from 11:37 to 21:27 UTC (its own figure -GBP64.99 locked); the two
  records sum GBP28.60 below the account's move and are not reconciled (ledger `account-day-1112`).
- **The replay** (`replay-1112`) now reaches 11 Nov: the rule +GBP284.78 at the BSP, -GBP6.26 after the result.

**13 Nov: no prices until 07:48 UTC, and the served model changed for 14 Nov** (ledger `fallback-card-1113`,
`serve-market-rating-1113`).
- **The outage.** Both 04:08 UTC predictions runs died with "No space left on device" (GitHub's ubuntu-26.04 runner
  keeps the swap file on the root disk); the first fixed run was cut off by its 60-minute limit; the fourth
  (43380399981) wrote `predictions/2026-11-13.csv` at 07:48 UTC (219 runners), three hours late. The runner had 2
  cores and 7.7 GB of memory and built the features in 62 minutes (under 30 on 12 Nov). The trader (run 43371006084)
  waited from 05:17 UTC and read the file at its next 2-minute poll. No night-before card existed: that job was
  skipped after queueing behind the research loop's jobs. Fixes merged: disk space freed before the swap file
  (PR #324), a 150-minute limit on the three prediction jobs (PR #328).
- **The served model.** The owner, 07:27 UTC: "Use the best performing model in live." From 14 Nov's card the served
  blend is the market-rating blend (bfsp-model-60/61/62, trained through 9 Nov, the gate unchanged): on the locked
  holdout its error against the BSP was 0.3734 against the served blend's 0.3801 (iteration 116). The shadow week
  planned to 20 Nov was cut short. The trader's rule and stakes are unchanged.

**14 Nov: the stack blend served from 15 Nov** (ledger `serve-stack-1114`). The owner, 07:10 UTC: "Go live with
stack blend." From the 03:00 UTC predictions of 15 Nov the served blend is the market-rating blend with the day's ten
blocks in every member (bfsp-model-63/64/65, trained through 12 Nov, the gate unchanged): in development its error
against the BSP was 0.0083 below the market-rating blend's (-0.0088 to -0.0077), on the flat and over jumps alike.
The locked holdout was not read for it. The first dry run found one block (`pace_v2`) not asking the live path for
the race-shape columns it reads; fixed and tested, the second priced 299 runners in 36 races in 23 minutes. The
trader's rule and stakes are unchanged.

**From 14 Nov: predictions at 03:00 UTC** (the owner, 13 Nov: "move predictions to 03:00 UTC"; ledger
`predictions-0300-1113`). On 13 Nov GitHub's runner (2 cores, 7.7 GB) took 67 minutes to price the card; at 04:00 UTC
that lands at or after the 05:15 UTC session start. The session, its window and the rule are unchanged.

**The forty-fourth full day** (13 Nov, a Friday; ledger `live-day-1113`), a late start: no prices until 07:48 UTC.
- **The start.** Both scheduled predictions runs died on a full runner disk and the night-before file was missing
  (ledger `night-before-1113`); the 05:17 UTC session (43371006084) failed at 06:40 with no predictions; predictions
  run 43380399981 landed at 07:48 UTC and the restarted session (43380878643) ran 06:45-21:30 UTC, first back 07:49 UK,
  the last order at 09:59:56 UK; the settle at 22:29 UTC in settle mode (run 43519689383; its email failed again).
- **-GBP63.89 after commission** as Betfair settled the trader's own orders, on 337 fills on 90 horses, GBP2,950.77
  matched, CLV +1.06%: first backs +6.3% (GBP993.14), top-ups -1.8% (GBP1,792.80), the top-ups of the first ten
  minutes -8.0% (GBP747.41). 28 horses reached the cap of 5 top-ups (ledger `changes-1113`).
- **The account.** Funds GBP4,959.75 -> GBP4,867.87 (-GBP91.88): -GBP27.99 beside the trader. The greyhound early lay
  placed real orders on the same account (its own figure -GBP54.32 locked); GBP26.33 not reconciled (ledger
  `account-day-1113`).
- **The record:** 35 days, +GBP6,333.23, 29 up. From 14 Nov the served model is the market-rating blend and
  predictions run at 03:00 UTC.

**The forty-fifth full day** (14 Nov, a Saturday; ledger `live-day-1114`), the first on the 03:00 UTC predictions and
the market-rating blend.
- **The start.** Predictions run 43550179684 wrote the file at 03:34 UTC; the night-before run (00:34 UTC) and the
  morning agreed within races (rank correlation 0.994; ledger `night-before-1114`). The session (43560740264) began
  at 05:16 UTC and got the UK runner's shutdown signal at 06:21; it was restarted at 06:30 (43566641055) and ran to
  21:30. First back 05:16 UK, the last order 09:58:35 UK; the settle at 22:30 UTC in settle mode (run 43648358465;
  its email failed again).
- **+GBP16.48 after commission** as Betfair settled the trader's own orders, on 565 fills on 131 horses, GBP3,822.06
  matched, all 35 markets settled, CLV +2.45%: first backs +4.2%, top-ups +1.9%; the top-ups before 08:00 UK -1.3%
  on GBP1,986.31, after it +12.9% on GBP583.78 (ledger `changes-1114`).
- **The account.** Funds GBP4,867.87 -> GBP4,753.46 (-GBP114.41): -GBP130.89 beside the trader. The greyhound early
  lay placed real orders on the same account and puts its own day at -GBP196.49 locked, more than the gap; the two
  records together sit GBP65.60 below the account's move, not reconciled (ledger `account-day-1114`).
- **The record:** 36 days, +GBP6,349.71, 30 up. From 15 Nov the stack blend prices the card (ledger
  `serve-stack-1114`).

**The forty-sixth full day** (15 Nov, a Sunday; ledger `live-day-1115`), the first priced by the stack blend
(bfsp-model-63/64/65).
- **The start.** Predictions run 43671150524 wrote the file at 03:39 UTC (03:10-03:39), the stack blend's first. The
  night-before run failed (predict-evening.yml 43659284150, 00:39-00:50 UTC): horseracebase.com served a page titled
  'One moment, please...', the login failed four times, no file (ledger `night-before-1115`). The session
  (43680363676) ran 05:16-21:30 UTC in one piece. First back 05:16 UK, the last order 09:59:35 UK; the settle at
  22:29 UTC in settle mode (run 43769563751; its email failed again: "Connection unexpectedly closed").
- **+GBP263.90 after commission** as Betfair settled the trader's own orders, on 415 fills on 88 horses, GBP2,653.48
  matched, all 19 markets settled, CLV +14.84%: first backs +23.8%, top-ups +11.9%; entered before 08:00 UK +19.4% on
  GBP1,737.75, after it -2.2% on GBP467.16 (ledger `changes-1115`). One Sunday of 19 races: the last 12 days' CLV ran
  -0.37% to +12.59%.
- **The account.** Funds GBP4,753.46 -> GBP5,017.36 (+GBP263.90, read before any Sunday withdrawal): no gap beside
  the trader. The greyhound early lay ran live on 94 markets but placed nothing (ledger `account-day-1115`).
- **The holdout.** The stack blend held on the locked folds (28 Mar - 25 Sep 2026), read once: -0.0089 (-0.0098 to
  -0.0081) against the market-rating blend, CLV higher at the 0/3/5% bars (ledger HOLDOUT LOOK `iter125-stack-final`).
- **The record:** 37 days, +GBP6,613.61, 31 up.

**The forty-seventh full day** (16 Nov; ledger `live-day-1116`), the second priced by the stack blend
(bfsp-model-63/64/65).
- **The start.** Predictions run 43796742527 wrote the file at 03:45 UTC (03:12-03:45). The night-before run ran
  (predict-evening.yml 43781960568, 00:42-01:14 UTC): 15 Nov's bot check did not recur (ledger `night-before-1116`).
  The session (43809384502) ran 05:18-21:30 UTC in one piece. First back 05:18 UK, the last order 09:58:29 UK; the
  settle at 22:29 UTC in settle mode (run 43970526022; its email failed again: "Connection unexpectedly closed").
- **-GBP0.17 after commission** as Betfair settled the trader's own orders, on 266 fills on 62 horses, GBP1,661.04
  matched, all 16 markets settled, CLV +1.20%: first backs +9.5%, top-ups -2.1%; entered before 08:00 UK +5.3% on
  GBP1,137.47, after it -7.6% on GBP523.57 (ledger `changes-1116`). The last 12 days' CLV ran -0.37% to +14.84%.
- **The account.** Funds GBP5,017.36 -> GBP5,017.18 (-GBP0.18; the session opened at GBP5,017.36, so no Sunday
  withdrawal): -GBP0.01 beside the trader, a rounding. The greyhound early lay ran live on 136 markets and placed
  nothing (ledger `account-day-1116`).
- **The stack blend's first day against the BSP** (15 Nov, its price file now loaded): error 0.4071 on 234 runners,
  against 0.4786 on 14 Nov, the last day on the market-rating blend (ledger `model-quality-1116`). One day each.
- **Collateral form** (iteration 126) failed its registered reading: the price error -0.00072 (-0.00108 to -0.00033),
  but the rule's CLV lower at the 0% and 5% bars; retired (ledger `iter126-stack-collateral`).
- **The record:** 38 days, +GBP6,613.44, 31 up.

**The forty-eighth full day** (17 Nov; ledger `live-day-1117`), the third priced by the stack blend
(bfsp-model-63/64/65).
- **The start.** Predictions run 44008331279 wrote the file at 03:42 UTC (03:10-03:42). The night-before run failed
  again (predict-evening.yml 43989032946, 00:36-00:48 UTC): horseracebase.com's 'One moment, please...' page, the
  login refused four times, as on 15 Nov (ledger `night-before-1117`). The session (44022996660) ran 05:17-21:30 UTC in
  one piece. Every order 05:17-05:59 UK; the settle at 22:29 UTC in settle mode (run 44190562650; its email failed
  again: "Connection unexpectedly closed").
- **-GBP24.13 after commission** as Betfair settled the trader's own orders, on 76 fills on 24 horses, GBP639.04
  matched, 10 races settled in 11 markets (the 11th's only horse a non-runner, GBP11.70 void), CLV -3.64%: first backs
  +2.5%, top-ups -7.4% (ledger `changes-1117`). A small card; the last 12 days' CLV ran -3.64% to +14.84%.
- **The account.** Funds GBP5,017.18 -> GBP4,993.05 (-GBP24.13): no gap beside the trader. The greyhound early lay ran
  live on 101 markets and placed nothing (ledger `account-day-1117`).
- **The stack blend against the BSP** (16 Nov, its price file now loaded): error 0.3705 on 151 runners (15 Nov 0.4071;
  14 Nov, the last day on the market-rating blend, 0.4786; ledger `model-quality-1117`).
- **The stream late signal** (12-17 Nov, 144 markets to the off): no signal at T-5 (ledger `stream-late-signal-1117`).
- **The record:** 39 days, +GBP6,589.31, 31 up.

**The forty-ninth full day** (18 Nov; ledger `live-day-1118`), the fourth priced by the stack blend
(bfsp-model-63/64/65).
- **The start.** Predictions run 44228556587 wrote the file at 03:34 UTC (03:10-03:34). The night-before run ran this
  time (predict-evening.yml 44209318637, 00:37-01:01 UTC; it failed on 15 and 17 Nov on horseracebase.com's bot check):
  338 runners in both files, median rank correlation 1.000 (ledger `night-before-1118`). The session (44243210360) ran
  05:17-21:30 UTC in one piece; the settle at 22:29 UTC in settle mode (run 44412110862).
- **+GBP87.68 after commission** as Betfair settled the trader's own orders, on 382 fills on 92 horses, GBP2,132.02
  matched, 26 races settled in 26 markets, CLV +2.51%: first backs +3.7%, top-ups +2.1%; 37 horses reached the cap of 5
  top-ups (ledger `changes-1118`). One GBP2.00 top-up was entered at 10:00:53 UK, 53 seconds past the 10:00 limit.
- **The account.** Funds GBP4,993.05 -> GBP5,053.21 (+GBP60.16) against the trader's +GBP87.68: a gap of -GBP27.52
  that no trader's own record explains (the greyhound early lay placed nothing; no morning-model, football or greyhound
  trader record; the morning models' trade run sat queued all day). Open: the 19 Nov session's opening funds and
  Betfair's statement (ledger `account-day-1118`).
- **The stack blend against the BSP**: no new day; HRB's results stop at 16 Nov until the pause ends on 25 Nov
  (ledger `model-quality-1118`).
- **The record:** 40 days, +GBP6,676.99, 32 up.

**The fiftieth full day** (19 Nov; ledger `live-day-1119`), the fifth priced by the stack blend.
- **The start.** Predictions run 44449582401 wrote the file at 03:39 UTC (03:10-03:39). The night-before run ran again
  (predict-evening.yml 44430464346, 00:37-01:10 UTC): 364 runners in both files, median rank correlation 1.000 (ledger
  `night-before-1119`). The session (44464141034) ran 05:17-21:30 UTC in one piece; the settle at 22:29 UTC in settle
  mode (run 44629096717).
- **-GBP12.83 after commission** as Betfair settled the trader's own orders, on 450 fills on 110 horses, GBP2,888.25
  matched, 33 races settled in 33 markets, CLV +1.06%: first backs +2.2%, top-ups +0.7%; 46 horses reached the cap of 5
  top-ups, CLV -0.22% on the 41 refused more, +3.48% on the other 64 (ledger `changes-1119`). Two top-ups (GBP27.30)
  were entered in the 10:00 minute, the last at 10:00:53 UK, as on 18 Nov.
- **The account.** Funds GBP5,053.21 -> GBP5,040.38 (-GBP12.83), the trader's -GBP12.83: no gap. The session opened at
  GBP5,053.21, 18 Nov's closing figure, so 18 Nov's -GBP27.52 was no late settlement and stays unexplained (Betfair's
  statement, which only the owner's account can read). The greyhound early lay placed nothing; the morning models'
  trade run sat queued all day again (no 'morning' runner) (ledger `account-day-1119`).
- **The stack blend against the BSP**: no new day; HRB's results stop at 16 Nov until the pause ends on 25 Nov
  (ledger `model-quality-1119`).
- **The record:** 41 days, +GBP6,664.16, 32 up.

**The fifty-first full day** (20 Nov; ledger `live-day-1120`), the sixth priced by the stack blend.
- **The start.** Predictions run 44665920361 wrote the file at 03:43 UTC (03:10-03:43). The night-before run failed
  (predict-evening.yml 44646987906): the database changed in S3 while it downloaded (an ETag mismatch), not the
  bot check (ledger `night-before-1120`). The session (44680041563) ran 05:17-20:39 UTC in one piece; the settle at
  22:29 UTC in settle mode (run 44829358720).
- **+GBP96.34 after commission** as Betfair settled the trader's own orders, on 541 fills on 119 horses, GBP3,732.61
  matched, 35 races settled in 35 markets, CLV +1.88%: first backs +7.3%, top-ups +0.1%; 44 of 112 horses' prices
  were cut by a non-runner. 55 horses reached the cap of 5 top-ups (ledger `changes-1120`). Last order 09:59:37 UK.
- **The account.** Funds GBP5,040.38 -> GBP5,136.72 (+GBP96.34), the trader's +GBP96.34: no gap. The greyhound early
  lay placed nothing; the morning models' trade run sat queued again (ledger `account-day-1120`).
- **The stack blend against the BSP**: no new day; HRB's results stop at 16 Nov until 25 Nov
  (ledger `model-quality-1120`).
- **The record:** 42 days, +GBP6,760.50, 33 up.

**The fifty-second full day** (21 Nov; ledger `live-day-1121`), the seventh and last priced by the stack blend.
- **The start.** Predictions run 44859704086 wrote the file at 03:39 UTC (03:10-03:39); the night-before run
  (44844889534) succeeded. The session (44870153268) ran 05:17-21:30 UTC in one piece; the settle at 22:29 UTC in
  settle mode (run 44956991594).
- **+GBP116.21 after commission** as Betfair settled the trader's own orders, on 530 fills on 132 horses, GBP3,999.69
  matched, 42 races settled in 44 markets, CLV +2.78%; 34 horses' prices cut by a non-runner; 50 horses reached the
  cap of 5 top-ups (3 from 22 Nov) (ledger `changes-1121`).
- **The account.** Funds GBP5,136.72 -> GBP5,405.97 (+GBP269.25) against the trader's +GBP116.21: +GBP153.04, the
  greyhound lay at the SP, live from 21 Nov (its reconcile +GBP153.08 on 146 lays; ledger `account-day-1121` and its
  amendment).
- **The record:** 43 days, +GBP6,876.71, 34 up.

**The fifty-third full day** (22 Nov, a Sunday; ledger `live-day-1122`), the first priced by gate_stn.
- **The start.** Predictions run 44979398194 wrote the file at 03:45 UTC (03:10-03:45), gate_stn's first (3 members,
  1,263 features, 375 runners); the shadow (gate_st) priced the same card on the same database by 05:02 UTC. The
  session (44988696415) ran 05:16-21:30 UTC in one piece; the settle at 22:30 UTC in settle mode (run 45078026196).
- **+GBP83.09 after commission** as Betfair settled the trader's own orders, on 374 fills on 113 horses, GBP2,234.92
  matched, 32 races settled in 33 markets, CLV +4.66%; the cap of 3 top-ups held (78 horses at 4 fills, none over).
- **The account.** Funds GBP5,405.97 -> GBP5,634.76 (+GBP228.79): the horse trader +GBP83.09 and the greyhound lay at
  the SP +GBP145.67 (72 lays), 3p apart (ledger `account-day-1122`).
- **gate_stn against gate_st** on the same card: mean |log ratio| 0.070, largest 0.285 (ledger `shadow-1122`).
- **The record (the horse trader):** 44 days, +GBP6,959.80, 35 up.

**The fifty-fourth full day** (23 Nov, a Monday; ledger `live-day-1123`), the second priced by gate_stn.
- **The start.** Predictions run 45104536709 wrote the file at 03:50 UTC (03:11-03:50, 365 runners); the shadow
  (gate_st, run 45112453137) priced the same card on the same database. The session (45117053620) ran 05:19-21:30
  UTC; the settle at 22:29 UTC in settle mode (run 45280186592).
- **-GBP30.60 after commission** as Betfair settled the trader's own orders, on 534 fills on 154 horses, GBP3,114.49
  matched, 37 races settled in 38 markets, CLV -1.66% (first backs +0.7%, top-ups -2.6%); 6 backs refused EXPIRED.
  The cap of 3 top-ups held (114 horses at 4 fills, none over).
- **The account.** Funds GBP5,634.76 -> GBP6,300.40 (+GBP665.64): the horse trader -GBP30.60 and the greyhound lay at
  the SP +GBP696.19 (132 lays), 5p apart (ledger `account-day-1123`).
- **gate_stn against gate_st** on the same card: mean |log ratio| 0.059, largest 0.245 (ledger `shadow-1123`).
- **The price files** for 16-23 Nov were all loaded on 23 Nov; the model-quality join waits on HRB's results
  (paused to 25 Nov) (ledger `price-files-1123`).
- **The week** (ledger `week-drop-1123`): CLV +1.47% (+0.20 to +2.59) over 17-23 Nov against +4.97% over the 30
  autumn days, -3.50 points (-5.48 to -1.67).
- **The record (the horse trader):** 45 days, +GBP6,929.20, 35 up.

**The fifty-fifth full day** (24 Nov, a Tuesday; ledger `live-day-1124`), the third priced by gate_stn.
- **The start.** gate_stn's file was written at 03:47 UTC (369 runners); the shadow (gate_st) priced the same 369.
  The session (45332285513) ran 05:17-21:30 UTC; the settle at 22:30 UTC (run 45501460610) chose its day by the
  new rule (24 Nov, correct). The daily email failed (SMTP: connection closed).
- **-GBP43.14 after commission** on 383 fills on 117 horses, GBP2,440.31 matched, 29 races, CLV -3.29% (first backs
  -0.2%, top-ups -4.7%); 2 backs refused EXPIRED. The cap of 3 top-ups held (72 horses at 4 fills, none over).
- **The account.** Funds GBP6,300.40 -> GBP5,441.65 (-GBP858.75): the horse trader -GBP43.14 and the greyhound lay
  at the SP +GBP484.45 by its own status (116 lays). GBP1,300.06 is not explained by the ledgers read; to check against
  Betfair's account statement (ledger `account-day-1124`).
- **gate_stn against gate_st:** mean |log ratio| 0.069, largest 0.314 (ledger `shadow-1124`).
- **The record (the horse trader):** 46 days, +GBP6,886.06, 35 up.

**The fifty-sixth full day** (25 Nov, a Wednesday; ledger `live-day-1125`), the fourth priced by gate_stn and the
first on the execution fixes of 24 Nov (PR #501: no unknown order state, no kill-switch warning).
- **+GBP93.05 after commission** on 404 fills on 128 horses, GBP2,253.27 matched, 34 races, CLV +6.06% (first backs
  +9.2%, top-ups +4.8%); 8 backs refused EXPIRED. The cap of 3 top-ups held (78 horses at 4 fills, none over).
- **The account.** Funds GBP5,441.65 -> GBP6,159.88 (+GBP718.23): the horse trader +GBP93.05 and the greyhound lay at
  the SP +GBP625.19 (160 lays), 1p apart. So the GBP1,300.06 that left on 24 Nov was no trader's: a non-trading
  movement (ledger `account-day-1125`).
- **gate_stn against the BSP** (HRB results back to 24 Nov): 0.4046 on 22-25 Nov against the stack blend's 0.3791 on
  15-21 Nov (other days and cards); its shadow gate_st 0.0014 closer on the same runners over 21-25 Nov (0.0004 to
  0.0029; ledger `model-error-stn-1125`). The shadow runs to 5 Dec.
- **The record (the horse trader):** 47 days, +GBP6,979.11, 36 up.

**The fifty-seventh full day** (26 Nov, a Thursday; ledger `live-day-1126`), the fifth priced by gate_stn.
- **+GBP282.13 after commission** on 329 fills on 103 horses, GBP2,523.70 matched, 33 races, CLV +12.03% (first backs
  +20.0%, top-ups +8.8%); 2 backs refused EXPIRED. The cap of 3 top-ups held (66 horses at 4 fills, none over). The
  day report's forecast at 14:37 UTC was +GBP304.82 (+202.79 to +415.79): the settled figure is inside it.
- **The account.** Funds GBP6,159.88 -> GBP7,229.44 (+GBP1,069.56): the horse trader +GBP282.13 and the greyhound lay
  at the SP +GBP788.77 (136 lays); the football trader live but no bet; GBP1.34 not traced (ledger `account-day-1126`).
- **gate_stn against its shadow** over 21-26 Nov, the same 2,205 runners: the shadow 0.0003 closer to the BSP (-0.0023
  to +0.0020), no longer resolved (ledger `model-error-stn-1126`). The shadow runs to 5 Dec.
- **The record (the horse trader):** 48 days, +GBP7,261.24, 37 up.

**The fifty-eighth full day** (27 Nov, a Friday; ledger `live-day-1127`), the sixth priced by gate_stn.
- **+GBP31.38 after commission** on 341 fills on 101 horses, GBP2,557.68 matched, 34 races, CLV +1.47% (first backs
  +4.9%, top-ups -0.1%); 3 backs refused EXPIRED. The cap of 3 top-ups held (71 horses at 4 fills, none over).
- **The account.** Session start GBP7,225.44 (GBP4.00 under the night before) -> GBP7,159.89 (-GBP65.55): the horse
  trader +GBP31.38, the greyhound lay at the SP -GBP94.99 (142 lays), the football trader one GBP2 back; GBP1.94 and
  the GBP4.00 not otherwise traced (ledger `account-day-1127`).
- **gate_stn against its shadow** over 21-27 Nov (2,519 runners): the served price 0.0008 closer to the BSP (-0.0015
  to +0.0034), not resolved (ledger `model-error-stn-1127`).
- **The record (the horse trader):** 49 days, +GBP7,292.62, 38 up.

**The fifty-ninth full day** (28 Nov, a Saturday; ledger `live-day-1128`), the seventh priced by gate_stn.
- **+GBP153.01 after commission** on 522 fills on 165 horses, GBP3,999.99 matched (the GBP4,000 day limit, reached at
  09:06 UTC), 44 races, CLV +2.80% (first backs +6.9%, top-ups +0.6%); 4 backs refused EXPIRED. The cap of 3 top-ups
  held (94 horses at 4 fills, none over).
- **The account.** Session start GBP7,157.99 (GBP1.90 under the night before) -> GBP7,081.38 (-GBP76.61): the horse
  trader +GBP153.01 and the greyhound lay at the SP -GBP225.29 (160 lays); the football trader no bet. GBP4.33 untraced,
  and GBP13.51 since 26 Nov, which no trader's ledger explains (ledger `account-day-1128`).
- **gate_stn against its shadow:** 28 Nov not yet joined; to 27 Nov the served 0.0008 closer (not resolved).
- **The record (the horse trader):** 50 days, +GBP7,445.63, 39 up.

**The sixtieth full day** (29 Nov, a Sunday; ledger `live-day-1129`), the eighth priced by gate_stn.
- **+GBP58.05 after commission** on 342 fills on 100 horses, GBP2,139.08 matched, 21 races, CLV +2.45% (first backs
  +5.5%, top-ups +0.8%); 1 back refused EXPIRED. The cap of 3 top-ups held (71 horses at 4 fills, none over).
- **The account.** Session start GBP7,084.70 (+GBP3.32 overnight) -> GBP6,890.19 (-GBP194.51): the horse trader
  +GBP58.05 and the greyhound lay at the SP -GBP253.17 (108 lays), 61p apart. No withdrawal seen by 22:29 UTC. The small
  gaps since 26 Nov net to -GBP9.58, and the overnight credit points to settlement timing (ledger `account-day-1129`).
- **gate_stn against its shadow** over 21-29 Nov (3,148 runners): the served price 0.0010 closer to the BSP (-0.0010 to
  +0.0033), not resolved (ledger `model-error-stn-1129`).
- **The record (the horse trader):** 51 days, +GBP7,503.68, 40 up.

**The sixty-first full day** (30 Nov, a Monday; ledger `live-day-1130`), the ninth priced by gate_stn.
- **+GBP155.55 after commission** on 345 fills on 106 horses, GBP2,028.30 matched, 32 races, CLV +9.61% at the settled
  price (+10.49% at the fill: first backs +10.7%, top-ups +10.4%); 3 backs refused EXPIRED. The cap of 3 top-ups held
  (70 horses at 4 fills, none over).
- **The account.** Session start GBP6,890.24 (+GBP0.05 overnight) -> GBP5,707.37 (-GBP1,182.87): the horse trader
  +GBP155.55 and the greyhound lay at the SP +GBP550.58 (144 lays); the gap of -GBP1,889.00, to the penny, is read as
  the Sunday withdrawal (inferred, not confirmed from Betfair's statement; ledger `account-day-1130`).
- **gate_stn against its shadow** over 21-30 Nov (3,381 runners): the served price 0.0017 closer to the BSP (-0.0005 to
  +0.0043), not resolved (ledger `model-error-stn-1130`).
- **The week** (24-30 Nov, ledger `week-drop-1130`): +GBP104.29 a day, CLV +3.99% (+1.33 to +7.08), against +GBP45.11
  and +1.47% the week before.
- **The record (the horse trader):** 52 days, +GBP7,659.23, 41 up.

**The sixty-second full day** (1 Dec, a Tuesday; ledger `live-day-1201`), the tenth priced by gate_stn.
- **+GBP65.02 after commission** on 372 fills on 106 horses, GBP2,474.80 matched, 35 races, CLV +2.14% at the settled
  price (+2.37% at the fill: first backs +8.1%, top-ups -0.0%); 6 backs refused EXPIRED, 1 MARKET_SUSPENDED. The cap of
  3 top-ups held (83 horses at 4 fills, none over).
- **The account.** Session start GBP5,707.37 (no overnight change) -> GBP6,004.93 (+GBP297.56): the horse trader
  +GBP65.02 and the greyhound lay at the SP +GBP233.76 (94 lays), GBP1.22 apart (ledger `account-day-1201`).
- **gate_stn against its shadow** over 21 Nov-1 Dec (3,741 runners): the served price 0.0021 closer to the BSP (-0.0000
  to +0.0044), at the edge, not resolved (ledger `model-error-stn-1201`).
- **The record (the horse trader):** 53 days, +GBP7,724.25, 42 up.

**The sixty-third full day** (2 Dec, a Wednesday; ledger `live-day-1202`), the eleventh priced by gate_stn.
- **+GBP186.71 after commission** on 343 fills on 103 horses, GBP2,824.45 matched, 36 races, CLV +4.86% at the settled
  price (+5.13% at the fill: first backs +12.2%, top-ups +1.2%); 2 backs refused EXPIRED. The cap of 3 top-ups held
  (69 horses at 4 fills, none over).
- **The account.** Session start GBP6,004.93 (no overnight change) -> GBP5,669.76 (-GBP335.17): the horse trader
  +GBP186.71 and the greyhound lay at the SP -GBP515.94 (148 lays), GBP5.94 apart; the football trader 1 back of GBP2,
  not yet settled (ledger `account-day-1202`). The settle email failed for the third night ("Connection unexpectedly
  closed"); the settle itself completed.
- **gate_stn against its shadow** over 21 Nov-2 Dec (4,079 runners): the served price 0.0020 closer to the BSP
  (+0.0001 to +0.0041), resolved at 90% for the first time (ledger `model-error-stn-1202`).
- **The record (the horse trader):** 54 days, +GBP7,910.96, 43 up.

**The sixty-fourth full day** (3 Dec, a Thursday; ledger `live-day-1203`), the twelfth priced by gate_stn.
- **+GBP41.38 after commission** on 361 fills on 109 horses, GBP2,708.30 matched, 37 races, CLV +1.43% at the settled
  price (+1.44% at the fill: first backs -0.0%, top-ups +2.1%); nothing refused. The cap of 3 top-ups held (74 horses
  at 4 fills, none over).
- **The session.** The 05:24 session died at 06:13 UTC on a runner shutdown signal (run 47042295373), as on 23 Oct and
  3 Nov; the repo's watchdog restarted it at 06:31 (run 47050691108, to 21:30).
- **The account.** Session start GBP5,669.76 (no overnight change); at the settle GBP5,633.21 available and GBP250 in
  open bets (inferred the US bettor's): the horse trader +GBP41.38 and the greyhound lay at the SP +GBP166.59 (122
  lays), GBP5.48 apart counting the GBP250 as stakes held (ledger `account-day-1203`). The settle email failed a fourth
  night.
- **gate_stn against its shadow** over 21 Nov-3 Dec (4,444 runners): the served price 0.0016 closer to the BSP
  (-0.0002 to +0.0037), back to the edge after 3 Dec (ledger `model-error-stn-1203`).
- **The record (the horse trader):** 55 days, +GBP7,952.34, 44 up.

**The sixty-fifth full day** (4 Dec, a Friday; ledger `live-day-1204`), the thirteenth priced by gate_stn.
- **+GBP53.23 after commission** on 394 fills on 112 horses, GBP2,716.20 matched, 32 races, CLV +4.16% at the settled
  price (+4.34% at the fill: first backs +8.2%, top-ups +2.8%); 13 backs refused EXPIRED. The cap of 3 top-ups held
  (86 horses at 4 fills, none over).
- **The account.** Overnight the GBP250 open at the 3 Dec settle came back -GBP98.78 (inferred the US bettor's).
  Session start GBP5,784.43 -> GBP4,947.63 available and GBP10 in open bets: the horse trader +GBP53.23 and the
  greyhound lay at the SP -GBP787.59 (134 lays), GBP92.44 apart (inferred the US bettor's day, not read; ledger
  `account-day-1204`). The settle email failed a fifth night. The night-before predictions run failed (no evening file).
- **gate_stn against its shadow** over 21 Nov-4 Dec (4,802 runners): the served price 0.0017 closer to the BSP
  (-0.0001 to +0.0036), at the edge (ledger `model-error-stn-1204`).
- **The record (the horse trader):** 56 days, +GBP8,005.57, 45 up.

**The sixty-sixth full day** (5 Dec, a Saturday; ledger `live-day-1205`), the fourteenth priced by gate_stn.
- **+GBP149.68 after commission** on 479 fills on 151 horses, GBP3,999.99 matched (the GBP4,000 day limit), 43 races,
  CLV +4.27% at the settled price (+4.33% at the fill: first backs +9.4%, top-ups +1.2%); nothing refused. The cap of 3
  top-ups held (88 horses at 4 fills, none over).
- **The account.** Session start GBP4,948.37 (-GBP9.26 overnight on the GBP10 open, inferred the US bettor's) ->
  GBP4,056.80 available and GBP2 in open bets: the horse trader +GBP149.68 and the greyhound lay at the SP -GBP998.74
  (149 lays, GBP1.26 inside its GBP1,000 day limit), GBP40.51 apart (inferred the US bettor's day, not read; ledger
  `account-day-1205`). The greyhound lay at the SP over 2-5 Dec: -GBP515.94, +GBP166.59, -GBP787.59, -GBP998.74. The
  settle email failed a sixth night.
- **The shadow week read (ledger `shadow-decision-1205`): gate_stn stays served.** Over 21 Nov-5 Dec (5,232 runners)
  the shadow's error against the BSP was 0.0012 worse (-0.0005 to +0.0031): not resolved better. The shadow ended
  on 5 Dec as data/models/shadow.json sets (corrected 7 Dec: the 5 Dec note said it carried on).
- **The record (the horse trader):** 57 days, +GBP8,155.25, 46 up.

**The sixty-seventh full day** (6 Dec, a Sunday; ledger `live-day-1206`), the fifteenth priced by gate_stn.
- **-GBP98.92 after commission** on 242 fills on 69 horses, GBP1,708.23 matched, 18 races, CLV -7.23% at the settled
  price (-7.46% at the fill: first backs -5.0%, top-ups -9.0%), the worst CLV since 22 Nov; 1 back refused EXPIRED.
  The first backs were taken at a median 0.28% over the BSP. The cap of 3 top-ups held.
- **The account.** Session start GBP4,047.60 (-GBP11.20 overnight, inferred the US bettor's; no Sunday withdrawal) ->
  GBP4,345.32 (+GBP297.72): the horse trader -GBP98.92 and the greyhound lay at the SP +GBP396.66 (88 lays), GBP0.02
  apart (ledger `account-day-1206`). The settle email failed a seventh night.
- **The record (the horse trader):** 58 days, +GBP8,056.33, 46 up.

**The sixty-eighth full day** (7 Dec, a Monday; ledger `live-day-1207`), the sixteenth priced by gate_stn.
- **-GBP95.06 after commission** on 440 fills on 133 horses, GBP2,685.97 matched, 30 races, CLV -4.84% at the settled
  price (-4.86% at the fill: first backs -3.7%, top-ups -5.4%), the second day below zero after 6 Dec's -7.23%; 12 backs
  refused EXPIRED. The cap of 3 top-ups held (88 horses at 4 fills, none over).
- **The account.** Session start GBP4,345.32 (no overnight change) -> GBP4,807.03 (+GBP461.71): the horse trader
  -GBP95.06 and the greyhound lay at the SP +GBP553.77 (146 lays), GBP3.00 apart (ledger `account-day-1207`). The settle
  email failed an eighth night.
- **The week** (ledger `week-drop-1207`; the record loaded to 5 Dec): CLV +3.62% (+2.57 to +4.49) against +3.99% the week
  before and +4.97% in the autumn, not resolved apart; gate_stn's top-ups realise 4.00 points under their expected CLV
  (-5.39 to -2.43).
- **The record (the horse trader):** 59 days, +GBP7,961.27, 46 up.

**The sixty-ninth full day** (8 Dec, a Tuesday; ledger `live-day-1208`), the seventeenth priced by gate_stn, the first
with the all-weather correction.
- **+GBP253.95 after commission** on 369 fills on 113 horses, GBP1,963.88 matched, 32 races, CLV +10.37% at the settled
  price (first backs +11.9%, top-ups +9.7%), back above zero after 6 Dec's -7.23% and 7 Dec's -4.84%; 4 backs refused
  EXPIRED. The cap of 3 top-ups held (74 horses at 4 fills, none over).
- **The all-weather correction's first day** (ledger `aw-served-1208`): 185 of 332 runners corrected (Southwell 93,
  Wolverhampton 92), factor median 1.070; the all-weather backs 109 horses, GBP996.76, CLV +6.76%. The guard kept 8
  horses out at a read under the model's price (7 backed later), all venues.
- **The account.** Session start GBP4,814.17 (overnight +GBP7.14) -> GBP5,123.35 (+GBP309.18): the horse trader
  +GBP253.95 and the greyhound lay at the SP +GBP35.77, GBP19.46 apart (ledger `account-day-1208`). The settle email
  failed a ninth night.
- **Data.** The results load failed on 6 and 7 Dec (horseracebase login); 8 Dec's predictions were built on results to 4
  Dec. The morning-models runner has not taken a job since at least 4 Dec (each trade and settle run queued, then
  cancelled).
- **The record (the horse trader):** 60 days, +GBP8,215.22, 47 up.

**The seventieth full day** (9 Dec, a Wednesday; ledger `live-day-1209`), the eighteenth priced by gate_stn, the second
with the all-weather correction.
- **+GBP99.33 after commission** on 355 fills on 114 horses, GBP2,096.62 matched, 35 races, CLV +4.06% at the settled
  price (first backs +8.5%, top-ups +2.1%); 2 backs refused EXPIRED. The UK runner received a shutdown signal at 06:08
  UTC and the watchdog's restart took over at 06:21. The cap of 3 top-ups held (70 horses at 4 fills, none over).
- **The all-weather correction's second day** (ledger `aw-served-1209`): 293 of 400 runners corrected (Dundalk 107,
  Kempton 101, Lingfield 85), factor median 1.102; the all-weather backs 139 horses, GBP1,346.62, CLV +7.71%.
- **The account.** Session start GBP5,120.04 (overnight -GBP3.31) -> GBP5,303.38 (+GBP183.34): the horse trader
  +GBP99.33 and the greyhound lay at the SP +GBP68.67, GBP15.34 apart, GBP4.00 exposure open (ledger
  `account-day-1209`). The settle email failed a tenth night.
- **Data.** The results load recovered (3 new days, 1 not published yet); the serving checks flagged track_draw_bias
  empty for every runner and 25 runners' headgear outside the vocabulary, no short results. The morning-models runner
  still takes no job (trade queued since 08:31 UTC).
- **The record (the horse trader):** 61 days, +GBP8,314.55, 48 up.

**The seventy-first full day** (10 Dec, a Thursday; ledger `live-day-1210`), the nineteenth priced by gate_stn, the third
with the all-weather correction.
- **+GBP242.59 after commission** on 402 fills on 114 horses, GBP2,597.77 matched, 29 races, CLV +9.31% at the settled
  price (first backs +13.7%, top-ups +7.3%; 06:15-07:59 +13.1%, 08:00-09:59 -5.3%); 2 backs refused. The cap of 3
  top-ups held (85 horses at 4 fills, none over).
- **The all-weather correction's third day** (ledger `aw-served-1210`): 81 of 287 runners corrected, all at Chelmsford
  City, factor median 1.078; the all-weather backs 92 horses, GBP1,112.10, CLV +17.43%.
- **The account.** Session start GBP5,287.94 (overnight -GBP15.44) -> GBP5,642.09 (+GBP354.15): the horse trader
  +GBP242.59 and the greyhound lay at the SP +GBP113.57, -GBP2.01 apart (ledger `account-day-1210`). The settle email
  failed an eleventh night.
- **Data.** The serving checks flagged 31 runners with the trip missing on the card (8 trip features read as 0), beside
  track_draw_bias empty for every runner and 20 runners' headgear outside the vocabulary. The results load added 2 days
  (1 not published yet). The morning-models runner still takes no job.
- **The record (the horse trader):** 62 days, +GBP8,557.14, 49 up.

**The seventy-second full day** (11 Dec, a Friday; ledger `live-day-1211`), the twentieth priced by gate_stn, the fourth
with the all-weather correction.
- **+GBP440.61 after commission** on 332 fills, GBP3,036.48 matched, 33 markets (32 settled at the settle run), CLV
  +14.51% at the settled price (first backs +17.5%, top-ups +13.3%; 06:15-07:59 +15.7%, 08:00-09:59 +10.1%); 5 backs
  refused (4 EXPIRED, 1 MARKET_SUSPENDED). The ladder took 47% of the money.
- **The all-weather correction's fourth day** (ledger `aw-served-1211`): 168 of 350 runners corrected (Dundalk 91,
  Southwell 77), factor median 1.087; the all-weather backs 55 horses, GBP541.30, CLV +13.98%.
- **The account.** Session start GBP5,642.09 (overnight GBP0.00) -> GBP6,058.50 (+GBP416.41): the horse trader
  +GBP440.61 and the greyhound lay at the SP +GBP10.32, -GBP34.52 apart, GBP4.00 exposure open with one market
  unsettled (ledger `account-day-1211`). The settle email failed a twelfth night.
- **Data.** The card's 7½f trips are read from 12 Dec (PR #649; 31 runners on 10 Dec were priced with no trip). The
  serving checks flagged hca_penalty_edge_lbs and track_draw_bias empty for every runner and 28 runners' headgear
  outside the vocabulary. The morning-models runner still takes no job.
- **The record (the horse trader):** 63 days, +GBP8,997.75, 50 up.

**The seventy-third full day** (12 Dec, a Saturday; ledger `live-day-1212`), the twenty-first priced by gate_stn, the
fifth with the all-weather correction.
- **+GBP107.96 after commission** on 459 fills, GBP3,403.23 matched, 38 markets (37 settled at the settle run), CLV
  +3.71% at the settled price (first backs +5.6%, top-ups +2.7%; 06:15-07:59 +4.6%, 08:00-09:59 +0.8%); 1 back refused
  (EXPIRED). The ladder took 41% of the money.
- **The all-weather correction's fifth day** (ledger `aw-served-1212`): 154 of 462 runners corrected (Newcastle 84,
  Wolverhampton 70), factor median 1.065; the all-weather backs 153 horses, GBP1,571.22, CLV +3.36%.
- **Doncaster** (ledger `donc-card-1212`): the trader priced and traded its 7 races, but no result, BSP or Tote dividend
  came for any of them; the meeting looks not to have run after the morning (not confirmed from a racing source), its
  bets void. No change to the trader.
- **The account.** Overnight GBP6,058.50 -> GBP6,067.20 (+GBP8.70 of the 11 Dec gap); session start GBP6,067.20 ->
  GBP6,252.99 (+GBP185.79): the horse trader +GBP107.96 and the greyhound lay at the SP +GBP71.23, +GBP6.60 apart,
  no exposure open (ledger `account-day-1212`). The settle email failed a thirteenth night.
- **Data.** The serving checks flagged hca_penalty_edge_lbs and track_draw_bias empty for every runner and 30 runners'
  headgear outside the vocabulary; no runner without a trip. The morning-models runner still takes no job.
- **The record (the horse trader):** 64 days, +GBP9,105.71, 51 up.

**The seventy-fourth full day** (13 Dec, a Sunday; ledger `live-day-1213`), the twenty-second priced by gate_stn, the
sixth with the all-weather correction.
- **+GBP31.77 after commission** on 380 fills, GBP2,323.57 matched, 27 markets (all settled), CLV -0.12% at the
  settled price (first backs +4.7%, top-ups -2.2%; 06:15-07:59 +0.8%, 08:00-09:59 -6.3%); 1 back refused (EXPIRED).
  The ladder took 25% of the money.
- **The all-weather correction's sixth day** (ledger `aw-served-1213`): 0 of 286 runners corrected, no all-weather
  race on the card by the member's code (a jumps Sunday; the query's venue list counts Southwell, not confirmed).
- **The account.** Overnight GBP6,252.99 unchanged; session start GBP6,252.99 -> GBP6,959.94 (+GBP706.95): the horse
  trader +GBP31.77 and the greyhound lay at the SP +GBP698.12, -GBP22.94 apart with GBP4 exposure open (ledger
  `account-day-1213`). The settle email failed a fourteenth night.
- **Data.** The morning serving check flagged 16 draw features empty for every runner (the evening run 2), 32 runners'
  headgear outside the vocabulary; no runner without a trip. The morning-models trade job queued and never ran.
- **The record (the horse trader):** 65 days, +GBP9,137.48, 52 up.

**The seventy-fifth full day** (14 Dec, a Monday; ledger `live-day-1214`), the twenty-third priced by gate_stn, the
seventh with the all-weather correction.
- **+GBP311.69 after commission** on 405 fills, GBP2,530.41 matched, 33 markets (all settled), CLV +9.98% at the
  settled price (first backs +9.7%, top-ups +10.4%; to 07:59 UK +12.0%, 08:00-09:59 -2.9%); 8 backs refused
  (EXPIRED). The ladder took 36% of the money at CLV +31% (ledger `changes-1214`).
- **The all-weather correction's seventh day** (ledger `aw-served-1214`): 151 of 343 runners corrected (median 1.089);
  all-weather backs CLV +18.21% on GBP1,198.35, turf/jumps about +2%. From 14 Dec the all-weather split reads each
  race's own surface (`research/surface.py`), not the course list, which had counted jumps races at Southwell and
  the other mixed courses as all-weather (ledger `aw-surface-1214`).
- **The account.** 13 Dec settle GBP6,959.94 -> 14 Dec start GBP6,963.95 -> settle GBP5,300.30 (-GBP1,663.65),
  exposure 0: the horse trader +GBP311.69 and the greyhound lay at the SP -GBP29.09; GBP1,946.25 is not in any
  trader's record (no US bettor record for the day; a withdrawal is the likeliest reading, unverified; ledger
  `account-day-1214`).
- **The settle email** failed again, now at login on both ports (STARTTLS and SSL 465): the server closes the
  connection at the login, so the app password needs renewing (ledger `settle-email-result-1214`).
- **Fixed on the day:** the results load's BSPs from the archived price files, not a Betfair login from GitHub's runner
  (PR 669); the morning models' trade and settle jobs on the football runner (PR 671).
- **The record (the horse trader):** 66 days, +GBP9,449.17, 53 up.

**The seventy-sixth full day** (15 Dec, a Tuesday; ledger `live-day-1215`), the twenty-fourth priced by gate_stn, the
eighth with the all-weather correction, the first with the morning models live.
- **+GBP96.24 after commission** on 89 fills, GBP641.82 matched, 9 markets (8 settled), CLV +11.13% at the settled
  price (first backs +12.0%, top-ups +10.8%; 06:15-07:59 UK +12.2%, 08:00-09:59 +9.2%). Wolverhampton only.
- **The session.** The 05:22 run died at 06:55 on a runner shutdown; the 07:01 restart landed on the US server and
  was cancelled at 09:20. Every live-runner job now stops unless it is on the UK server (PR 678); the restart at 09:43
  ran on ashcroft to 21:30. Every back was laid at the SP (hedge check, no shortfall; ledger `runner-guard-1215`).
- **The all-weather correction's eighth day** (ledger `aw-served-1215`): 94 of 94 runners corrected (median 1.077);
  all-weather backs CLV +11.18% on GBP587.28.
- **The morning models' first live day** (ledger `morning-live-1215`): one real back, the steamer's GBP8.62, laid at
  the SP, -GBP1.27; two selections left to the live trader.
- **The account.** Start GBP5,300.30 -> settle GBP4,932.88 (-GBP367.42), exposure 0: the horse trader +GBP96.24, the
  greyhound lay at the SP -GBP473.42, the morning steamer -GBP1.27; +GBP11.03 in no trader's record (ledger
  `account-day-1215`).
- **The results load failed** (the HRB login; ledger `results-load-hrb-login-1215`); the settle email failed at login.
- **The record (the horse trader):** 67 days, +GBP9,545.41, 54 up.

**The seventy-seventh full day** (16 Dec, a Wednesday; ledger `live-day-1216`), the twenty-fifth priced by gate_stn,
the ninth with the all-weather correction, the second with the morning models live.
- **+GBP130.63 after commission** on 391 fills, GBP2,395.53 matched, 36 markets (all settled), CLV +7.04% at the
  settled price (first backs +7.6%, top-ups +6.8%; 06:15-07:59 UK +8.4%, 08:00-09:59 +0.5%); 5 backs refused
  (EXPIRED). The scheduled session landed on the US server and the guard stopped it; the 05:25 run traded on ashcroft.
- **The all-weather correction's ninth day** (ledger `aw-served-1216`): 272 of 399 runners corrected (median 1.084);
  all-weather backs CLV +3.35% on GBP1,244.26, turf/jumps about +11%.
- **The morning models' second day** (ledger `morning-live-1216`): 8 backs, GBP108.06, each laid at the SP, -GBP7.22.
- **The account.** Start GBP4,932.88 -> settle GBP4,496.42 (-GBP436.46), exposure 0: the horse trader +GBP130.63,
  the greyhound lay at the SP -GBP550.81, the morning models -GBP7.22; -GBP9.06 in no trader's record (ledger
  `account-day-1216`).
- **The results load is back** (ledger `results-load-1216`); the settle email failed at login again.
- **The record (the horse trader):** 68 days, +GBP9,676.04, 55 up.

**The seventy-eighth full day** (17 Dec, a Thursday; ledger `live-day-1217`), the twenty-sixth priced by gate_stn,
the tenth with the all-weather correction, the third with the morning models live.
- **+GBP228.38 after commission** on 541 fills, GBP3,054.90 matched, 43 markets (42 settled), CLV +7.19% at the
  settled price (first backs +8.8%, top-ups +6.5%; 06:15-07:59 UK +8.3%, 08:00-09:59 +4.4%); 3 backs refused
  (EXPIRED). The scheduled session landed on the US server again; the 05:25 run traded on ashcroft.
- **The all-weather correction's tenth day** (ledger `aw-served-1217`): 137 of 452 runners corrected (median 1.091);
  all-weather backs CLV +6.95% on GBP1,108.42.
- **The morning models' third day** (ledger `morning-live-1217`): 13 backs, GBP111.52, each laid at the SP, -GBP8.86.
- **The account.** GBP4,496.42 -> GBP4,833.36 (+GBP336.94): the horse trader +GBP228.38, the greyhound lay at the SP
  +GBP144.53, the morning models -GBP8.86; -GBP27.11 in no trader's record (ledger `account-day-1217`).
- **The recorder job's runs 16-18 Dec** went to the US server and the guard stopped them; the day's books were still
  recorded by the trader's own job (correction of 18 Dec, ledger `runner-guard-1217`). The settle email failed again.
- **The record (the horse trader):** 69 days, +GBP9,904.42, 56 up.

**The seventy-ninth full day** (18 Dec, a Friday; ledger `live-day-1218`), the twenty-seventh priced by gate_stn,
the eleventh with the all-weather correction, the fourth with the morning models live, the first with the headgear and
NaN fixes.
- **-GBP40.17 after commission** on 436 fills, GBP2,247.96 matched, 36 markets (all settled), CLV -1.09% at the
  settled price (first backs +1.2%, top-ups -2.3%; 06:15-07:59 UK -2.0%, 08:00-09:59 +1.7%; the 05 UK hour's top-ups
  -11.1% on GBP395.89); 10 backs refused (EXPIRED). The scheduled session started on ashcroft at 05:16.
- **The all-weather correction's eleventh day** (ledger `aw-served-1218`): 272 of 435 runners corrected (median 1.064);
  all-weather backs CLV +0.81% on GBP921.92.
- **The morning models' fourth day** (ledger `morning-live-1218`): 8 backs, GBP49.66, each laid at the SP, -GBP4.88.
- **The account.** GBP4,833.36 -> GBP4,954.78 (+GBP121.42): 17 Dec's last race +GBP14.73, the horse trader -GBP40.17,
  the greyhound lay at the SP +GBP151.72, the morning models -GBP4.88; +GBP0.02 in no trader's record (ledger
  `account-day-1218`).
- **The serving fixes' first day** (ledger `serving-fixes-1218`): 36 runners' headgear rewritten, no headgear flag.
- **The record (the horse trader):** 70 days, +GBP9,864.25, 56 up.

**The eightieth full day** (19 Dec, a Saturday; ledger `live-day-1219`), the twenty-eighth priced by gate_stn, the
twelfth with the all-weather correction, the fifth with the morning models live.
- **+GBP29.98 after commission** on 511 fills, GBP3,640.50 matched, 43 markets (all settled), CLV +1.91% at the
  settled price; 3 backs refused (EXPIRED). The 05:16 schedule landed on the US runner; its retry job started the
  session on ashcroft at 05:17, the retry's first working use (ledger `runner-guard-1219`).
- **The all-weather correction's twelfth day** (ledger `aw-served-1219`): 170 of 454 runners corrected (median 1.066);
  all-weather backs CLV +3.01% on GBP1,015.18.
- **The morning models' fifth day** (ledger `morning-live-1219`): 22 backs, GBP236.30, each laid at the SP, -GBP4.57.
- **The account.** GBP4,954.78 -> GBP4,501.36 (-GBP453.42): the horse trader +GBP29.98, the greyhound lay at the SP
  -GBP479.02, the morning models -GBP4.57; +GBP0.19 in no trader's record (ledger `account-day-1219`).
- **The record (the horse trader):** 71 days, +GBP9,894.23, 57 up.

**The eighty-first full day** (20 Dec, a Sunday; ledger `live-day-1220`), the twenty-ninth priced by gate_stn, the
thirteenth with the all-weather correction, the sixth with the morning models live.
- **-GBP34.36 after commission** on 134 fills, GBP1,191.63 matched, 16 markets (all settled), CLV +2.19% at the
  settled price; 1 back refused (EXPIRED). Trading and the settle ran on ashcroft.
- **The all-weather correction's thirteenth day** (ledger `aw-served-1220`): 86 of 127 runners corrected (median 1.073);
  all-weather backs CLV +3.31% on GBP690.79.
- **The morning models' sixth day** (ledger `morning-live-1220`): 6 backs, GBP65.92, each laid at the SP, -GBP5.10.
- **The account.** GBP4,501.36 -> GBP3,608.91 (-GBP892.45): the horse trader -GBP34.36, the greyhound lay at the SP
  -GBP827.49, the morning models -GBP5.10; -GBP25.50 in no trader's record, GBP2.00 of it open exposure (ledger
  `account-day-1220`).
- **The record (the horse trader):** 72 days, +GBP9,859.87, 57 up.

**The eighty-second full day** (21 Dec, a Monday; ledger `live-day-1221`), the thirtieth priced by gate_stn, the
fourteenth with the all-weather correction, the seventh with the morning models live.
- **+GBP69.71 after commission** on 319 fills, GBP2,125.55 matched, 29 markets (all settled), CLV +5.28% at the
  settled price; 3 backs refused (2 EXPIRED, 1 MARKET_SUSPENDED). The 05:18 schedule and two retries landed on the US
  runner; the third retry traded on ashcroft from 05:22 (ledger `runner-guard-1221`).
- **The all-weather correction's fourteenth day** (ledger `aw-served-1221`): 76 of 257 runners corrected (median 1.067);
  all-weather backs CLV +8.50% on GBP423.25.
- **The morning models' seventh day** (ledger `morning-live-1221`): 11 backs, GBP98.29, each laid at the SP, -GBP13.81.
- **The account.** GBP3,607.37 -> GBP3,068.03 (-GBP539.34): the horse trader +GBP69.71, the greyhound lay at the SP
  -GBP590.84, the morning models -GBP13.81; -GBP4.40 in no trader's record (ledger `account-day-1221`).
- **The record (the horse trader):** 73 days, +GBP9,929.58, 58 up.

**The eighty-third full day** (22 Dec, a Tuesday; ledger `live-day-1222`), the thirty-first and last priced by gate_stn,
the fifteenth and last with the first all-weather correction, the eighth with the morning models live.
- **+GBP39.79 after commission** on 235 fills, GBP1,759.14 matched, 23 markets (all settled), CLV -0.94% at the
  settled price; 1 back refused (EXPIRED). The first run traded on ashcroft, from 05:17.
- **The all-weather correction's fifteenth day** (ledger `aw-served-1222`): 76 of 176 runners corrected (median 1.065);
  all-weather backs CLV -4.71% on GBP520.53, its first day down. Its window is complete, read on 7-8 Jan.
- **The morning models' eighth day** (ledger `morning-live-1222`): 9 backs, GBP151.01, each laid at the SP, +GBP2.60.
- **The account.** GBP3,068.03 -> GBP3,086.37 (+GBP18.34): the horse trader +GBP39.79, the morning models +GBP2.60, the
  greyhound lay at the SP no lays; -GBP24.05 the US picks bettor, live at GBP2 a bet: the evening query had
  read its ledger at the wrong path (ledger `us-bettor-correction-1222`, `account-day-1222-closed`).
- **The record (the horse trader):** 74 days, +GBP9,969.37, 59 up.

**23 Dec: no racing** (ledger `no-racing-1223`). The card page still showed 22 Dec's card, so the morning's prices were
for races already run; Betfair had no markets and nothing was bet. The new price model's first racing day is still to come.

**24 and 25 Dec: no racing.**

**The eighty-fourth full day** (26 Dec, Boxing Day, a Saturday; ledger `live-day-1226`), the first priced by gate_fxhm with
the miss memory in the price, the ninth with the morning models live.
- **+GBP277.05 after commission** on 317 fills, GBP3,607.21 matched on 123 horses, 64 races (all settled), CLV +10.54% at
  the settled price; first backs +14.4%, top-ups +6.2%. 3 backs refused. One day, so no reading of the new price.
- **Short of funds.** GBP3,000 was on by 05:38 and the funds ran out at 06:06: 109 horses the rule wanted were never backed.
- **The all-weather correction refitted on the memory's price, its first day** (ledger `aw-served-1226`): 122 of 723 runners
  corrected (Lingfield median 1.088, Wolverhampton 1.038); all-weather backs CLV +2.12% on GBP638.02.
- **The morning models' ninth day** (ledger `morning-live-1226`): 20 orders, none matched, the funds being out; no bet.
- **The account** (changes only from 26 Dec 2026: this file is public; ledger `account-day-1226`). +GBP269.11 since 25 Dec's
  settle: the horse trader +GBP277.05, the greyhound lay at the SP -GBP67.70, +GBP59.76 the US picks bettor's evening so
  far, settled tomorrow. 23 to 25 Dec: +GBP453.40, of which the greyhound lay +GBP475.73.
- **The record (the horse trader):** 75 days, +GBP10,246.42, 60 up.

**The eighty-fifth full day** (27 Dec, a Sunday; ledger `live-day-1227`), the second on the new price, the tenth with the
morning models live, the first with the lay book live.
- **+GBP229.31 after commission** on 442 fills, GBP3,396.73 matched on 138 horses, 35 races (all settled), CLV +7.20% at the
  settled price; first backs +8.8%, top-ups +6.2%. 3 backs refused, none held for funds.
- **The lay book's first live day** (ledger `lay-book-1227`): 2 horses, GBP120.83 of liability, each backed at the SP; both
  lost, so 0.00 (-GBP2.96 closed evenly, the test's figure). The account's money stopped or cut lays on 68 horses. Its runs
  ended red on a false alarm, repaired the same morning (ledger `lay-book-forward-1227`).
- **The all-weather correction** (ledger `aw-served-1227`): 82 of 472 runners corrected (Wolverhampton, median 1.064);
  all-weather backs CLV +14.15% on GBP284.55.
- **The morning models' tenth day** (ledger `morning-live-1227`): 12 backs, GBP105.79, each laid at the SP, -GBP16.09.
- **The account** (ledger `account-day-1227`): +GBP317.93, to the penny: the horse trader +GBP229.31, the greyhound lay at the
  SP +GBP104.71, the morning models -GBP16.09. 26 Dec's +GBP59.76 was the US picks' last real night.
- **The record (the horse trader):** 76 days, +GBP10,475.73, 61 up.

**The eighty-sixth full day** (28 Dec, a Monday; ledger `live-day-1228`), the third on the new price, the eleventh with the
morning models live, the second with the lay book.
- **+GBP124.08 after commission** on 400 fills, GBP3,960.38 matched on 136 horses, 40 races, CLV +5.04% at the settled price;
  first backs +9.6%, top-ups +1.5%. 5 backs refused; the funds ran out at 08:07, 13 horses never backed.
- **The lay book's second day** (ledger `lay-book-1228`): 5 horses, GBP228.61 of liability, each backed at the SP; 3 won:
  -GBP5.42 as paid, +GBP10.37 closed evenly (the test's figure). Its runs ended green.
- **The all-weather correction** (ledger `aw-served-1228`): 90 of 502 runners corrected (Southwell, median 1.049);
  all-weather backs CLV +11.57% on GBP450.68.
- **The morning models' eleventh day** (ledger `morning-live-1228`): 10 orders, none matched, the funds being out; no bet.
- **The account** (ledger `account-day-1228`): +GBP88.91: the horse trader +GBP124.08, the greyhound lay at the SP -GBP29.74,
  the lay book -GBP5.42.
- **The week** (22-28 Dec, 4 racing days; ledger `week-drop-1228`): CLV +6.38% (+3.26 to +8.99), +GBP167.56 a day; the week
  before +4.17%, +GBP68.63.
- **The record (the horse trader):** 77 days, +GBP10,599.81, 62 up.

**The eighty-seventh full day** (29 Dec, a Tuesday; ledger `live-day-1229`), the fourth on the new price, the twelfth with
the morning models live, the third with the lay book. Written on 31 Dec with the day after: the session was down.
- **+GBP50.82 after commission** on 408 fills, GBP3,712.71 matched on 133 horses, 42 races, CLV +3.73% at the settled price;
  first backs +7.6%, top-ups +1.5%. 3 backs refused; the funds ran out at 07:51, 23 horses never backed.
- **The lay book's third day** (ledger `lay-book-1229`): 6 horses, GBP722.82 of liability, each backed at the SP; 3 won:
  -GBP117.56 as paid, -GBP45.24 closed evenly (the test's figure).
- **The all-weather correction** (ledger `aw-served-1229`): 60 of 461 runners corrected (Wolverhampton, median 1.044);
  all-weather backs CLV +3.48% on GBP306.19.
- **The morning models' twelfth day** (ledger `morning-live-1229`): 29 orders, none matched, the funds being out; no bet.
- **The account** (ledger `account-day-1229`): -GBP252.58: the horse trader +GBP50.82, the greyhound lay at the SP
  -GBP186.06, the lay book -GBP117.56, 22p over.
- **The record (the horse trader):** 78 days, +GBP10,650.63, 63 up.

**The eighty-eighth full day** (30 Dec, a Wednesday; ledger `live-day-1230`), the fifth on the new price, the thirteenth with
the morning models live, the fourth with the lay book.
- **+GBP230.80 after commission** on 198 fills, GBP1,553.01 matched on 68 horses, 23 races, CLV +12.23% at the settled price;
  first backs +23.9%, top-ups +5.3%. No back refused and none held for funds. One small day.
- **The lay book's fourth day** (ledger `lay-book-1230`): 5 horses, GBP999.95 of liability, its whole limit within a minute;
  1 won: +GBP1.47 as paid, +GBP28.64 closed evenly. Four days: -GBP121.51 as paid, -GBP9.19 closed evenly.
- **The all-weather correction** (ledger `aw-served-1230`): 87 of 229 runners corrected (Newcastle, median 1.046);
  all-weather backs CLV +23.64% on GBP317.11.
- **The morning models' thirteenth day** (ledger `morning-live-1230`): 5 backs, GBP75.24, each laid at the SP, +GBP0.95.
- **The account** (ledger `account-day-1230`): +GBP322.54: the horse trader +GBP230.80, the greyhound lay at the SP
  +GBP89.27, the lay book +GBP1.50, the morning models +GBP0.97, the last two before commission.
- **The record (the horse trader):** 79 days, +GBP10,881.43, 64 up.

**The eighty-ninth full day** (31 Dec, a Thursday; ledger `live-day-1231`), the sixth on the new price, the fourteenth with
the morning models live, the fifth with the lay book.
- **+GBP85.98 after commission** on 373 fills, GBP2,420.10 matched on 118 horses, 28 races, CLV +1.21% at the settled price;
  first backs +4.0%, top-ups -0.6%. 1 back refused, none held for funds.
- **The lay book's fifth day** (ledger `lay-book-1231`): 15 horses, GBP999.64 of liability, its whole limit within a minute;
  2 won: -GBP4.59 as paid, +GBP7.49 closed evenly. Five days: -GBP126.10 as paid, -GBP1.70 closed evenly.
- **The all-weather correction** (ledger `aw-served-1231`): 82 of 347 runners corrected (Lingfield, median 1.109);
  all-weather backs CLV +6.98% on GBP601.00.
- **The morning models' fourteenth day** (ledger `morning-live-1231`): 10 backs, GBP178.13, each laid at the SP, -GBP2.91.
- **The account** (ledger `account-day-1231`): +GBP144.17: the horse trader +GBP85.98, the greyhound lay at the SP
  +GBP65.52, the lay book -GBP4.59, the morning models -GBP2.91, 17p over.
- **The record (the horse trader):** 80 days, +GBP10,967.41, 65 up.

**The ninetieth full day** (1 Jan 2027, a Friday; ledger `live-day-0101`), the seventh on the new price, the fifteenth with
the morning models live, the sixth with the lay book.
- **+GBP134.34 after commission** on 468 fills, GBP3,960.06 matched on 146 horses, CLV +5.30% at the settled price; first
  backs +10.3%, top-ups +2.7%. None of our horses at Cheltenham (28) or Catterick (16) ran: with 7 others GBP1,724.50 of
  bets were void, so the day's result is 95 horses on GBP2,235.56.
- **The lay book's sixth day** (ledger `lay-book-0101`): 5 horses, GBP404.29 of liability, 4 did not run: +GBP0.73 as paid,
  +GBP0.38 closed evenly. Six days: -GBP125.37 as paid, -GBP1.32 closed evenly.
- **The all-weather correction** (ledger `aw-served-0101`): 138 of 517 runners corrected (Newcastle, median 1.051;
  Southwell, 1.070); all-weather backs CLV +14.05% on GBP671.68.
- **The morning models' fifteenth day** (ledger `morning-live-0101`): 17 backs, GBP173.82, each laid at the SP, -GBP18.22.
- **The spare price run read Betfair's list** (ledger `night-before-0101`): horseracebase.com refused its logins at 00:42.
  The 03:10 run read the full card, and its prices are the ones traded.
- **The account** (ledger `account-day-0101`): +GBP140.90: the horse trader +GBP134.34, the greyhound lay at the SP
  +GBP23.92, the lay book +GBP0.73, the morning models -GBP18.22, 13p over.
- **The record (the horse trader):** 81 days, +GBP11,101.75, 66 up.

**22 Dec: the retrained price model served from the next predictions** (ledger `serve-fxhm-1222`). The owner, 22 Dec:
"Implement all model improvements". All three members retrained through 20 Dec with the seven feature fixes and the HRB
ratings block, without track_draw_bias (bfsp-model-74/75/76, 1,335 features, the gate unchanged; the fixes are switched
on by the model's own metadata, so a roll back switches them off). Evidence, out of sample 28 Dec 2024 to 31 Mar 2026 on
143,075 runners: the fixes -0.0009 in error against the BSP (-0.0012 to -0.0005; `feature-fixes-1130`), the ratings
-0.0016 more (-0.0020 to -0.0013; `iter135-fx-hrb-machine`); Brier skill and concordance not resolved worse in either.
The locked holdout was not read, so the evidence is from the window that has chosen the recipe before. The all-weather
correction passed again on the new prices (-0.0026, -0.0034 to -0.0018; `aw-confirm-1222`) and is refitted
(`aw-fit-1222`; the serving code matched exactly on 1,012 runners, `aw-parity-1222`). The refit ends the windows of
`aw-served-reading-1209` and `aw-topup-guard-forward-1208` on 22 Dec, as they were registered; the 08:00 cutoff, top-up
cap and spread-aware tests run on. The dry run priced 22 Dec's card, 167 runners in 23 races, in 26 minutes with no
flag. The trader's closing model, rule and stakes are unchanged; the spread-aware forecast is built and off.
Off: revert the merge (data/models as at e0868a48).

**7 Dec: the all-weather correction served from 8 Dec** (ledger `serve-aw-member-1207`). The owner, 7 Dec: "serve
the all-weather correction". On all-weather runners only, the served price is multiplied by the price level (+0.0759 in
log, factor 1.079) and the all-weather member's correction (model/aw_member.py; files in data/models/aw_member/), from
the predictions of 8 Dec (the night-before run and the 03:00 UTC run); other codes are unchanged. Evidence: against the
levelled price -0.0023 in error against the BSP (-0.0032 to -0.0014), Brier skill and concordance not resolved worse
(`aw-confirm-1207`); the serving code matched the research path exactly on 1,012 runners (`aw-member-parity-1207`).
The trader's closing model reads our price normalised within the race, so only the member's within-race changes reach
it; the guard reads the price itself, and all-weather prices come out 6-10% longer (median factors 1.06-1.10 on
20-27 Mar), so fewer all-weather backs pass it. The price before the correction (predicted_bfsp_pre_aw) and the factor
(aw_factor) are written beside it. Off: remove AW_MEMBER_FILE from predict.yml and predict-evening.yml.

**21 Nov: gate_stn served from 22 Nov** (ledger `serve-stn-1121`). The owner, 21 Nov: "Serve the Phase 6 result."
From the 03:00 UTC predictions of 22 Nov the served blend is the stack blend with collateral, future_form and
nbl_rating in all three members (bfsp-model-72/73/71, 1,263 features, trained through 16 Nov, the gate unchanged).
The locked holdout, read once (ledger `iter132-final`), passed all five gates: error against the BSP -0.0027
(-0.0031 to -0.0022) on 83,712 runners and -0.0019 (-0.0030 to -0.0009) on the fold no research run had seen; net CLV
at the 3% bar +8.58% against +8.26%. The gain is on the Flat and all-weather; over jumps it is level. The dry run
priced 440 runners in 46 races in 26 minutes. The previous blend is priced beside it each morning to 5 Dec
(predict-shadow.yml). The trader's rule and stakes are unchanged.

**The runner's shutdowns, diagnosed** (3 Nov evening; `runner-diagnose.yml` run 41733018025, read-only; ledger
`runner-diagnosis-1103`). The server's own record settles it: on 3 Nov Ubuntu's unattended upgrade ran at 06:09:29 UTC
(six package runs to 06:11:25) and at 06:09:33 the runner's service was told to stop ("Shutting down runner listener",
SIGINT then SIGKILL), the listener gone at 06:09:50 and started again at 06:09:50 as a fresh service; the job it was
running (the 05:17 session) was cancelled with it. 23 Oct is the same to the second: the upgrade at 06:53:48, the
shutdown at 06:53:52 ("Runner will be shutdown for UserCancelled", the job cancelled). The upgrade timer is
`apt-daily-upgrade.timer`, 06:00 UTC plus a random delay of up to an hour, so it fires inside the trading window every
morning (next: 4 Nov 06:53 UTC); it only kills the session on the mornings a package lands that needrestart decides the
runner's service depends on (22 and 28 Oct upgraded without a restart). The fix is the owner's to say yes to (nothing
on the server is changed without it): a needrestart override that leaves the runner's service alone
(`/etc/needrestart/conf.d/runner.conf`: `$nrconf{override_rc}{qr(^actions\.runner)} = 0;`), and the upgrade timer
moved to after the racing (a systemd drop-in for `apt-daily-upgrade.timer`, `OnCalendar=*-*-* 22:45`,
`RandomizedDelaySec=10m`). Until then the watchdog restarts a killed session within 10 minutes (it has done nothing
yet: 36 runs on 3 Nov, all "ok", no issue opened).

**The strategy arms** (the owner, 3 Nov: "Run; 1 2 3 4 5 6"; `research/arms/`, read-only; the full run
41703469250, 113 minutes, 4 processes; ledger `arms-full-1103`; the probe `arms-probe-1103`). Six ways to earn more
from the same model on the recorded books, each replayed through the live trader's own code on 12 Oct - 1 Nov (21
days; 2 Nov had no price file yet), every back closed at the BSP, 2% on the winnings, after the non-runners' cuts
("reduced"), at the replay's scale 1.0 (live is 0.80). The rule itself: GBP6,101 (GBP291 a day; CLV 11.2% at the fill,
6.9% at the settled price). The arms:
- **The rule's parameters** (1): a GBP30 stake floor at 21 and over GBP6,440 (+GBP339 over 21 days, +5.6%); GBP50
  GBP6,504 (+GBP403, ahead on 13 of 21 days); GBP30 from 11 GBP6,448. A bar rising 1%/hour GBP5,766 and 2%/hour
  GBP5,402 (higher CLV, 9.8% and 13.3%, on much less money); a stop at 09:00 GBP5,457; no top-ups GBP2,583; two
  top-ups GBP4,999. The money is in the top-ups and the full window: nothing earns more by backing less.
- **Lays** (2): the rule mirrored on the horses the model has shorter than the market (edge 3%, lay at 20 or under,
  GBP400 at risk a horse, GBP4,000 a day, closed by a back at the BSP): +GBP827 over 21 days (GBP39 a day) on
  GBP75,509 of liability (0.44% on the liability; 15 of 21 days up); at 10 or under +GBP772. A real but thin second
  book.
- **The race book** (3; `race_book.py`, Kelly at the close, theta and delta 3%, GBP600 a race, GBP4,000 a day,
  re-planned every 5 minutes, filled at no worse than the planned price): backs only GBP3,779 (GBP180 a day) on
  GBP78,153 of exposure, with lays GBP3,804, from 08:00 with lays GBP1,591; held to the result instead of the SP
  GBP766, GBP1,467, GBP1,690. Less than the rule on the same money: the Kelly sizing spreads the stake over more horses
  at thinner edges.
- **Exits before the off** (6; the trader's own 13,065 fills, GBP77,917): every rule loses against the lay at the BSP
  (GBP6,620 net): a lay at T-1 -GBP1,683, T-5 -GBP2,238, T-15 -GBP2,148; take-profit at 12% -GBP3,934, at 3% -GBP5,618;
  stop-losses -GBP16,618 to -GBP18,777 (they fire on 76-96% of fills, a median 7.5 hours before the off, on drift the
  SP then recovers). Hold to the SP.
- **The place market** (4; Harville place chances from the win model, a place closing model fitted walk-forward on the
  recorded place books): at a 3% bar -GBP3,204 (-GBP153 a day; CLV -5.7% at the settled price), at 6% -GBP4,082. The
  win model's edge does not carry to the place book as priced.
- **The evening before** (5; the win books from 17:00 UK, the rule's bar): +GBP600 over 21 days on GBP3,911 staked
  (CLV 17.6%), fills on 13 of 21 days, GBP10-145 a day; the evening books carry a 25-226% spread and GBP18-330 matched
  a market. Nothing to scale.
Nothing here changes the live rule (the owner decides). The one candidate for a pre-registered test is the stake floor
at the long prices (+5-7% on 21 days, ahead 13 of 21: not yet significant); the lays would be a second book of their
own, GBP3,600 a day of liability for about GBP39.

**Why the morning only.** Entered near the off (Betfair's pre-play average price) the same rule loses, because the
closing model was fitted on morning prices and still trusts our price once the market is sharp. February-March 2026,
walk-forward, at a backer's price, the +3% bar, staked to win GBP250 (ledger `late-entry-0930`):

| Entry | Bets a day | CLV (90%) | GBP a day |
|---|---|---|---|
| Morning, with matched money (the tested case) | 56.6 | +6.8% (+5.8 to +7.8) | +173 |
| Morning, no matched money (the delayed key) | 63.9 | +5.3% (+4.3 to +6.2) | +131 |
| Near the off, the morning model | 21.9 | -1.8% (-2.6 to -1.2) | -19 |
| Near the off, the morning model, no matched money | 44.9 | -5.8% (-6.5 to -5.1) | -87 |
| Near the off, a model fitted on late prices | 4.8 | +2.9% (+2.0 to +3.8) | +16 |

**The delayed key's feed, seen live** (the first snapshot on the owner's UK runner, 30 Sep 15:10 UK, live-odds run
36726881232): the login from London works, and each market's matched money is reported (median GBP12,407) but each
runner's is not (0 on all 274 priced runners). The trader then reads the model fitted without volume, the best of
what that feed allows. Estimating each runner's volume as the race's total times its share of the book (as the
hourly list does) gives the same CLV for fewer pounds (ledger `delayed-key-volume-0930`):

| Runner volume read by the closing model | Bets a day | CLV (90%) | GBP a day |
|---|---|---|---|
| The runner's own (not on the delayed key) | 56.6 | +6.7% (+5.8 to +7.7) | +172 |
| None, the model fitted without volume (the trader) | 63.8 | +5.3% (+4.3 to +6.2) | +132 |
| Estimated from the race's total, fitted on the estimate | 52.2 | +5.3% (+4.3 to +6.3) | +115 |
| Estimated, read by the model fitted on the runner's own (the hourly list) | 58.9 | +5.3% (+4.3 to +6.3) | +110 |

Still the owner's to supply: a live application key restores the matched money the delayed key leaves out
(worth about a quarter of the backtested CLV), and a certificate (`BETFAIR_CERT`, `BETFAIR_KEY`) makes the login
non-interactive. The backtest behind the rule covered February-March 2026. Since 3 Oct it covers five months,
November 2025 to March 2026 (4,342 races, 2% commission). Research query runs 37115884197 and 37134803377; ledger
`to-win-five-months-1003` and `to-win-five-months-novol-1003`.

**The live key (the owner's, 6 Oct).** The owner bought Betfair's live application key on 6 Oct. It goes in the GitHub
secret `BETFAIR_LIVE_APP_KEY`, and only a trader's own process reads it (this trader in `live-trade.yml`, and from
PR #117 the greyhound trader). The market records beside the trader, and every other workflow, keep the delayed key
(`BETFAIR_APP_KEY`), because Betfair permits no read-only use of live data (`tests/test_workflow_guards.py` holds the
split). On the live key the feed reports each runner's matched money, so the trader reads the closing model fitted
with volume (`data/models/closing_model.json`) and holds each runner to the GBP100 matched floor, as the backtest
below did. Its log then says "The trader reads the live key's feed", and its backs stop saying "feed without volume".
A lost session is logged into again, once (`trading/exchange.py`); a trading day is far inside Betfair's 24-hour
session.

Until 15:25 UK on 6 Oct the trader read the delayed key's feed (every back on 1-2 Oct logged "feed without volume"),
so it read the closing model fitted without matched volume and held no runner to the GBP100 floor. Since the owner's
restart at 15:25 UK on 6 Oct (run 37478841166, with the secret set) it reads the live key's feed, and its log says so.
The live key's feed carries the volume.

| GBP of CLV a day, best expected CLV first (the session's order) | Delayed key (to 6 Oct) | Live key |
|---|---|---|
| CLV, money unconstrained | +6.6% (+6.1 to +7.1), 73 bets a day | +8.2% (+7.7 to +8.7), 63 bets a day |
| GBP a day, money unconstrained | 214 | 240 |
| GBP1,500 committed a day, nothing recycled | 144 | 162 |
| GBP3,000 a day | 196 | 220 |
| GBP5,000 a day | 212 | 240 |

- Every month was positive both ways: +4.6% to +8.5% now, +6.8% to +10.2% with the live key. Held to the result,
  the live-key rule made +9.2% (+5.6 to +12.7).
- Under 4.0 the backs took +5.6% to +8.2% CLV (with volume), so the short prices are not the leak that 1-2 Oct
  (-0.3%) suggests.
- Taking the day's races in order instead of best first, GBP1,500 earns GBP125 a day (with volume).

The live record is the test now.

**Does the expected CLV come true? (ledger `closing-model-forward-1004`).** On the 804 settled live fills of 1-3 Oct
(125 races), at Betfair's settled price (the fill price cut by the reduction factors of non-runners taken out after
it) against the BSP, the CLV was +4.7% staked (90% +2.1% to +7.6%), within a third of a point of the expected CLV
the fills were backed on (-0.3 points, -3.2 to +2.8): first fills +6.0% (+3.2% to +9.1%), top-ups +3.7% (0.0% to
+7.3%). The more expected, the more came true (first fills: 3-4% expected +2.4% level, 6-8% +7.6%, 8-10% +24%), so
nothing says the +3% bar is too low. Non-runners are a cost the closing model does not price: the reductions cut
about one fill in ten and took 1.5 points (+6.2% at the fill price). At the delayed feed's own book price the same
horses look worse (2 Oct: +1.2% staked): the book is stale, so a back sent at it fills better on a drifter and
misses a steamer; the fills are the result. `research/queries/done/fill_calibration.py` re-reads it as days come
in.

**Betting the evening before (the owner's question, 4 Oct: "even betting at 7pm the evening before?").** No history
holds an evening price (Betfair's price files start on the morning of the race), so it cannot be backtested; it is
being recorded instead, read-only: tomorrow's win markets after the last race from 4 Oct, and from 17:00 to 21:30 UK
from 5 Oct (table below). What argues for it: the live rule's earliest backs closed best (08:00 UK fills +11.4%
CLV, 09:00 +7.7%, 10:00 +4.8%, 1-3 Oct). What argues against: the books are thinner the earlier the hour (the best
back held a median of about GBP13 at 08:00), every non-runner taken out overnight cuts a back matched before it by
its reduction factor (the lay at SP is cut with it, not left whole as this line said until 17 Dec: on 263 reduced winners the lay's loss was 0.991 of matched x (settled price - 1), ledger `hedge-trueup-1217`), and the model would price the evening's card, before the
morning's non-runners and going. The non-runners' cost is measured (1-3 Oct, 135 races, `nonrunner_timing.py`):
most are taken out between 08:00 and 12:00 on the day, so a back already carries it in the morning (a mean cut of
4.0% of the price matched at 08:00, 2.2% at 11:00); one matched at 19:00 the evening before carries 4.75%, 0.8%
more than at 08:00. `evening_entry_check.py` reads each recorded evening: every runner's evening price
against its BSP, the trader's own plan at 17:00-21:00 on the evening's book (what the size on offer would have
matched, and its CLV before and after the later reductions), and the same day's morning as traded. Its replication
of the plan is exact: on the books the trader read at its first step it picks the same horses with the same expected
CLV (2 Oct 16 of 16, 3 Oct 19 of 19; run 37191766228). A few evenings decide nothing; the owner decides whether the
trader ever bets the evening before.

**The market record (the owner's ask, 30 Sep: keep all of it for the models).** Read-only, on the UK runner:

| What | How often | Kept in S3 | Loaded nightly into horse_racing.db |
|---|---|---|---|
| Every book the trader reads (`BETFAIR_RECORD=1`) | each minute, from 08:00 UK to 15 minutes before each off | `betfair_live/<day>/books_trader.csv.gz` (its own files: the recorder runs beside it) | `betfair_live_marks` |
| The day's GB/IE win and place markets (live-record.yml) | every 5 minutes, each minute in the last hour, to 21:30 UK | the same | `betfair_live_marks` |
| The catalogue: cloth, stall, jockey, trainer, age, weight, rating, form, headgear, forecast price | once a market | `betfair_live/<day>/markets.csv.gz` | `betfair_live_markets` (matched to race_results) |
| The settled books: BSP, winners, removals and reduction factors | after racing and next morning | in `books.csv.gz` (source `final`) | `betfair_live_marks`, mark `final` |
| Betfair's daily price files (morning and pre-play prices and volumes, BSP, in-play range), which Betfair refuses to GitHub's runners: every file it lists, all markets (72,443 on 1 Oct 2026), one at a time | nightly from 22:30 UTC, stopping by 06:15 (betfair-prices.yml: the last week, then UK/IE racing from 2018, then the other markets from 2018, then the older files, newest first, several nights for the backfill); the UK/IE files after the last race (live-record.yml) | `betfair_prices_raw/` | `betfair_prices`: UK/IE win and place from 2018, at most 2,500 files a night; other markets stay in S3 |
| The live trader's ledger | each order | `trading/live/<day>/ledger.csv` | `live_orders` |
| Tomorrow's GB/IE win markets, the evening before (the owner's question of 4 Oct) | every 15 minutes from 17:00 to 21:30 UK beside the trader, then every 10 minutes for 45 minutes after the last race (live-record.yml) | `betfair_live/<day>/books_evening.csv.gz` (its own files, under the racing day) | not yet: read by `research/queries/evening_entry_check.py` |

`betfair_live_marks` keeps, for each runner, the book nearest to 08:00-12:00 UK and to 120, 60, 30, 15, 10, 5, 3
and 1 minutes before the off, the last book before the off, and the settled one. The full-resolution books stay in
S3. One runner serves both jobs, so the recorder gives way to the trader: its 06:55 UTC run records the whole day
only when the trader is not live, and with the trader live its 21:31 UTC run (27 Dec 2026; the 10:10 UTC one until
then) takes the evening's part. Whenever the recorder holds the runner while a Live trading run waits for it (a restart), it stops its records
within a minute or two, ends and queues again behind the trader (`scripts/give_way.py`; the trader's job records the
same files on the same server, so nothing is lost).
daily-results.yml, the one job that writes the database, does the loading; a failed load never costs the night's
results.

The old `execute.yml` workflow (disabled by hand on 19 Aug) places live bets by default and has known
faults (real bets never settle, the stop-loss never counts them, the timing window is unused, the
certificate path is never expanded). It should stay disabled.

## The miss memory, in the served price from 26 December 2026

The owner, 24 Dec 2026: "Use it from 26 December". Both prediction jobs now move our price by our own past misses on the horse, on the
rivals it has met and on the jockey (`model/miss_memory.py`, `data/models/miss_memory.json`), and the trader reads that price
(`predicted_bfsp`). There is no racing on 25 December, so 26 December's card is the first it prices. The price before it is kept in
`predicted_bfsp_pre_memory`, and the misses are always read against that one, so the correction never learns from itself.

The evidence is in the ledger: `memory-layer-1224` (an unseen year), `memory-layer-live-1224` and `memory-as-served-1224` (the
trader's own code on 29 Oct to 21 Dec: +GBP24.56 a day, 90% 14.51 to 35.24, deflated Sharpe 0.753, under the 0.95 bar). The replay runs
about GBP38 a day above the real account (`execution-fill-and-sizing-1224`), so plan on less.

- The all-weather correction refitted on this price (`data/models/aw_member_memory/`) goes on with it by itself.
- The trader's rule is unchanged: the same window, 3% bar, guard, cap, stakes and SP lay. The guard now reads the new price.
- **To take it off**, remove `MISS_MEMORY_REPLACE: 'yes'` from predict.yml and predict-evening.yml.
- A day it fails, the prices are what they always were; the run's log says `miss memory NOT applied`.
- `predict-now.yml`, the by-hand run, carries neither this nor the all-weather correction: its prices are the model's own.

## The residual member, in shadow (24 Dec 2026)

Both prediction jobs also write `predicted_bfsp_residual` (`model/residual_member.py`, `data/models/residual_member/`): small trees that
read 118 of the model's own features and move the price, memory included, by what it still tends to get wrong. **It changes no served
price and no bet.** On 29 Oct to 21 Dec: error 0.3899 to 0.3833, +GBP10.12 a day in the replay (90% 2.72 to 17.61), deflated Sharpe
0.145, far under the 0.95 bar (`residual-live-1224`, `residual-money-check-1224`). On eight stored morning cards it reads as it did on the
results table (`residual-member-parity-1224`: card less table -0.0005, the two shifts correlate 0.981). It belongs to the price model it was
fitted on: a retrain needs a new one, and it refuses features built under another setting. To take it off, remove `RESIDUAL_MEMBER_FILE`.
