# racing² - Football: strategy review and the stop/continue call (4 Dec 2026)

## 1. The call

- **Stop football as a betting and funded research line now. Keep only the free recording and warehouse.** All three judges voted the same way (STOP_BETTING_KEEP_RECORDING).
- **Chance of a profitable football model inside 6 months: about 3-4%** (judges' figures 0.04, 0.03, 0.03 - judgement, not a measurement).
- **This week, all your decisions:** cancel Sportmonks before the 8 Dec charge (EUR 1,159 a month, `football/cost_base.json`); set `FOOTBALL_LIVE` to `no` (the 4 Dec stop covers back-to-lay only - GBP 2 value bets can still go out, `.github/workflows/football-trade.yml` line 114; first confirm no `b2l-` back is open, section 4.5); decline the Opta, StatsBomb, Wyscout and Betfair ADVANCED quotes.
- **One decision needed:** with betting off, the football trader's process and its all-games feed (football/live.py --trade --all-games, football/exchange_feed.py) still read on the live key the horse trader uses; the betfair_recorder.py book records and the line-ups collector are already on the delayed key, and Betfair may deactivate a live key read without the intention to bet (`football-trade.yml` lines 3-5). "Move it to the delayed key" is not a real option for the two trials that score at that feed; the decision is made below.
- **Hard stop 31 Mar 2027** for any paper trial still running; no new football rule, feature or model meanwhile. Under the decision below the two live-key trials are withdrawn now; the older paper trials scored at the delayed-key books (EV, stack, stack-resting; section 6) need your decision - run to 31 Mar 2027 or withdraw now.

**The open decision, decided, with its cost.**
- Setting `FOOTBALL_LIVE` to `no` does not move the football feed off the live key. `.github/workflows/football-trade.yml` line 113 gives the trader's process the live key whenever the secret exists; line 114 only adds `--live`. `docs/RUNNERS.md` line 91 still says the job "stays on paper, on the delayed key" until the variable is `yes` - out of date.
- The variable is read when the daily run starts (cron 05:40 UTC, line 32), so the change bites at the next run. To stop new bets within a minute use the S3 object `football/STOP` (line 26).
- The delayed key cannot carry the two trials the report first proposed to keep. It has "no full ladder or traded volume" (`research/horse_stream_record.py` line 18; `reports/open_close/markets_sources.md` line 14: 1-180 s snapshots, no totalMatched). `football-inplay-leader-maker-1112` fills on money traded at a price, and `football-b2l-paper-1124` is registered at the all-games record of `football/exchange_feed.py` (ledger lines 727 and 1187). "Move it to the delayed key" therefore ends both trials as registered (the second would be scored at delayed snapshots, not the record it was registered at).
- One job runs the live-key feed, the delayed-key book records and both line-up collectors (`football-trade.yml` lines 109-171). Stopping only the feed needs an edit under `.github/`, which `.github/CODEOWNERS` routes to you.
- Decision that follows from the report's own evidence (3-4% chance; no busy-market lead for the cells the back-to-lay paper test scores, ledger `football-b2l-busy-1202`; the in-play leader +0.01% a tick worse): stop the live-key football feed now and mark both trials "withdrawn, not failed" in the ledger. The stop is then effective this week, not on 31 Mar 2027, and no football read is left on the horse trader's key.
- Cost of that decision: the two trials are never read, and the depth and in-play record of football ends. The BASIC warehouse and the delayed-key book records are unaffected, provided the feed is stopped by that workflow edit and not by disabling the whole job.
- The alternative (feed kept on the live key, betting off, to 31 Jan and 31 Mar 2027) is the read-only use you already accepted for the greyhound paper trader and book recorder on 2 Nov 2026 (`CLAUDE.md`, `BETFAIR_LIVE_APP_KEY` row). It is defensible only if you accept it for football too. Whether Betfair would act on it: unverified.

## 2. High-level strategy: where money can and cannot be made

The evidence says one thing consistently. Forecasting is not the constraint; cost is.

- **The Betfair close is right.** Slope 0.992 (se 0.009) on 47,088 matches (ledger `football-bf-efficiency-1111`); 1.003-1.010 in every liquidity tier on 86,602 matches (ledger `football-close-tier-1204`). The largest outside study agrees: unbiased prices on 200,622 matches; on 902,568 pre-play bets in 152,102 matches takers -2.5% and makers +0.6% after commission (Whelan 2025, MPRA 126351, read by the outside reviewer; web page, untrusted). The paper itself calls the makers' post-commission returns "close to zero and statistically insignificant".
- **A trade costs more than our forecast is worth.** Round trip at recorded books: -2.26% crossing (-2.38 to -2.15), -1.54% resting; 38% of match-odds lines tradable; median best-back depth GBP 219 (`reports/football_model_rethink.md`, "Every strategy so far", run 42462237480).
- **Skill sits where nobody can trade.** Move skill is 3.84% on runners with under 20 price updates and -1.40% (-3.52 to +0.66) at 150+ (ledger `football-bf-close-model-1111`). Live, 122 of 147 signals were in books under GBP 5,000 matched (ledger `football-b2l-busy-1202`).
- **The repository's own reading:** "No strategy is profitable yet" and "The binding constraint is cost, not signal" (`reports/football_model_rethink.md` lines 677-681).

Rule count: 601 at the last test (`reports/football_runs/deep_rest_1204.json`, `n_rules`); `desk/trials.py count_rules` returns 629 today; 186 sit on registration lines; a fair football-only count including unlogged scans is roughly 1,030-1,165 (reviewers' arithmetic, not a repository figure). No verdict changes with the count.

| Family | Rules tried | Best result | Status |
|---|---|---|---|
| 1. Result model, value bets to the result | 29 registered plus unregistered | Price + move forecast saves 0.000163 log loss a match; value bets -3.82% on 17,983 (ledger `football-win-prob-1124`, `football-win-bets-1112`) | Dead |
| 2. Model-free price rules, calibration | 656 + 12 + 20 + 46 cells | No rule confirmed a tick worse: the one first-half pass (+20.0% on 539 bets) read +7.9% on 629 bets on the second half, 95% -7.7% to +23.8% (rethink, run 42208953721) | Dead |
| 3. Move model traded out (back-to-lay, EV) | 74 registered, about 100-120 earlier | +5.87% on 2,323 bets, deflated Sharpe 0.9998 (ledger `football-strategy-100-1124`; rethink line 1376) - a stale-print artefact (ledger `football-b2l-refine-1130`); no cell leads on busy markets (ledger `football-b2l-busy-1202`) | Failed where tradable; paper test `football-b2l-paper-1124` unread |
| 4. Resting orders | 12 + paper trials | Best +2.08% (90% -3.0 to +7.0), deflated Sharpe 0.008 (ledger `football-deep-rest-1204`) | No rule leads or passes (best +2.08%, interval across zero); paper-book and forward resting reads negative; two-sided making untested |
| 5. In-play | 13 cells + 1 paper test | Half-time leader +1.16% at last traded price and +0.27% a tick worse on 2,865 bets (ledger `football-strategy-scan-1112`; `reports/football_runs/strategy_scan_1112.json`); +0.01% a tick worse on 5,420 bets in the re-run (rethink line 1432, `football-strategy-100-1124`) | No lead; `football-inplay-leader-maker-1112` unread |
| 6. Line-ups and team news | 12 read, 2 running | Slope 0.100 (0.065 to 0.134); +1.4% at last traded prices, -1.4% a tick worse, 557 bets (rethink, run 42463318516) | Real signal on two months of data, below cost; adds nothing in the registered walk-forward (ledger `football-b2l-teamnews-1130`); trial unread |
| 7. Cross-market | 126 + 16 + 4 | +3.3% on last traded prices charged a tick worse each end (515 bets, rethink, run 42210625430); -2.2% to -2.7% at the recorded books (rethink line 674) | Dead |
| 8. Features and paid data | 12 feature tests | Sportmonks xG +0.21 points of skill, still -1.33% costed (ledger `football-sportmonks-xg-1124-monthly`) | More skill, never more money |
| 9. Staking | 4 | Stakes by forecast +6.4% (DSR 0.956) and +11.0% (DSR 0.957) at last traded prices, on the long, quiet rows - the same artefact (ledger `football-b2l-refine-1130`) | Closed until a rule passes |
| 10. Cup ties across divisions | 1 rule, unregistered | +3.5% at last traded prices, -0.2% a tick worse, 480 bets (rethink, run 42204367947) | Read twice on the same 480 ties (runs 42204367947 and 42273275138; form added nothing); the resting-order and larger-sample follow-ups: no data found |
| Live record | - | 17 trades, -GBP 6.41 locked (ledger `football-b2l-busy-1202`), plus at least three GBP 2 value-bet backs whose results are not in the repository (ledger `account-day-1127`, `-1129`, `-1202`); not reconciled to Betfair's statement | Stopped 4 Dec |

Rows the scoreboard omitted:

| Family | Result | Status |
|---|---|---|
| Pre-registered team-feature move rule, holdout Jul 2025 - Nov 2026 | 1,926 bets on 239 days: -1.11% a tick worse (90% -1.67 to -0.61); +2.22% at quoted prices, +3.29% at the mid; gate failed (`reports/football_runs/team_move_holdout.json`, `result.spread`, `gate.passed` false) | Failed its registered gate - the largest pre-registered holdout in football |
| Trade-out at the Betfair SP, a real reconciled exit in the top liquidity tier | Every row -1.74% on 11,797 bets (-1.94 to -1.54); forecast over 0.03: -0.54% on 441 (-1.02 to +0.02); over 0.05: -0.94% on 88; the same signals at last traded prices +6.37% (ledger `football-tradeout-bsp-1112`, line 701) | Dead; shows the gap between a print and an executable price |
| Sharp-bookmaker and bookmaker-gap rules (ideation idea 4, tested on history) | In Betfair books of 1.05 or under the Pinnacle gap rule loses 3.6-11.6% a tick worse; the bookmaker proxy -3.9% to -4.4% (ledger lines 543 `football-exchange-1102` and 538 `open-close-football-1101`) | Dead on untimed history; these two lines carry no sport field, so the football filter misses them |
| Asian handicap | Blind at the close: home -1.7% [-3.1, -0.0], away -1.6% [-3.3, -0.2], n 9,349 (`reports/football_market_strategies.md` s.2); main half line, shorter side -1.59% (-2.20 to -1.00) on 47,747 (rethink line 1455) | Dead |
| Second-tier markets (roadmap Phase 4: corners, cards, correct score, alternative totals) | Never modelled. The census parks or rules out each: correct score "a tick is 3-7% of the price"; corner and card props on 5-10 matches a day; derivatives "never" (`reports/open_close/all_markets.md` lines 185-197). Alternative totals and the Asian handicap were left out of the 656-rule scan after a data bug (rethink lines 402-408) | Untested, and too thin by the repository's own census |

- Family 6, "Real signal, below cost", needs a qualifier. The registered walk-forward on 278,958 rows found the line-up surprise adds +0.00004 of move skill (95% -0.00022 to +0.00032) and "by the registered reading no arm keeps its place" (ledger `football-b2l-teamnews-1130`, line 1277). The slope of 0.100 comes from two months (Aug and Sep 2026, run 42463318516).

Family 10, cup ties - correction and addition:
- The lead was re-read once: with each club's form from the feed added, rating-only +3.8% (+0.6 to +7.1) at last traded prices and +0.1% a tick worse; rating plus form +3.5% and -0.1%; only 20% of the test ties had form for both sides (rethink, "The history backfill, and cup ties", run 42273275138).
- Never done: the two steps the rethink set before any registration - the rule at the recorded books (the feed records TO_QUALIFY and cup match odds from 5 Nov) and a larger sample (rethink lines 388-392). The first read used 11,565 markets of 30 Jul - 30 Sep 2026; the warehouse now holds 101,522 events from April 2025 to November 2026 (rethink, run 45384655567).
- Why it does not change the call: a tick worse the interval is -2.9 to +2.7, the measured crossing cost is 2.26%, and the rethink's own reading is that the edge "needs resting orders". No resting read leads or passes. A larger BASIC sample has no quotes, so it can rank the lead but cannot pass a gate.
- Cost if you want it anyway: one research job on held data, one registered rule (630 by `desk/trials.py count_rules`), no cash.

Forward scores after 10 Nov for the paper trials: no data found in the repository (they are in S3).

## 3. Strategy options considered

Three strategies were built, one per angle, and each was attacked by three independent challengers. All nine challenges refuted.

| Strategy | Thesis | Expected edge | Capacity | Cost and time to proof | Probability after challenge |
|---|---|---|---|---|---|
| Team-sheet shock (information) | Trade the confirmed eleven in the minute after release, liquid books only | Strategist: about -0.5% a trade, range -1.5% to +1.0% (judgement) | GBP 19-42 a month central, GBP 254 at the top (arithmetic on assumptions) | About GBP 3,879 of Sportmonks to 31 Mar 2027 (4 x GBP 969.77) plus 3-5 days of code | 0.04 before; 0.01-0.02 after |
| Passive maker (microstructure) | Earn the spread with two-sided resting quotes in 2+ tick books | About 0.0%, range -0.5% to +0.5%; a resting entry closed at the close measured -1.54% back and -2.32% lay (rethink, run 42462237480); a two-sided quote that also exits passively: not measured - no data found | GBP 100-600 a month if it works (assumed) | No data spend; a stream machine (cost: no data found); 4-5 weeks to a census, 15-25 days in all | 0.06 before; 0.02-0.03 after |
| Soft-book value (contrarian) | Use Betfair's price as the model; back longer prices at bookmakers | +1% to +4% a bet (judgement); not measured - no data found | GBP 150 a month central, ends in account limits | One research job; 8-10 weeks; needs your "exchange trades only" rule lifted | 0.12 before; 0.03-0.04 after |

Why each fell:

- **Team-sheet.** Sportmonks' flag is a median 59 minutes before kick-off, so the "new clock" is the T-60 entry already tested. The strategist's proposed stage-1 gate (not a repository figure) asks for 2.3% still to come, when the measured return of the T-60 entry is +1.4% at last traded prices (557 bets, +0.6 to +2.2) and -1.4% a tick worse (rethink, run 42463318516). The one read at recorded books, at API-Football's release about 28 minutes before kick-off (not the Sportmonks flag), was -2.5% on 49 bets and -3.6% on 13 bets, 86 matches of 3-8 Nov (rethink, run 42464673010). The gate at 300 trades needs about +2.7% net (challengers' arithmetic).
- **Maker.** The greyhound census cell of about +1% (ledger `greyhound-maker-census-1120`) and the paper early lay's +1.387% became -0.157% under the calibrated fill and -0.394% for our own live orders as settled (ledger `greyhound-paper-vs-live-1120`). Two-sided quoting has already lost in horses and greyhounds (`docs/agent_desk.md` lines 154-155). The census needs a football stream on the horse trader's live key, where "Betfair permits no read-only use of live data" (`TRADING.md` line 2216).
- **Soft-book.** Barred by your rule of 1 Nov 2026 (`reports/open_close/parse_odds.md` item 5), and its own first test cannot pass the deflated Sharpe gate at the edge it claims (challengers' simulations with `research/overfit.py`).

Additions:

- **Maker.** "No football maker return measured" was incomplete. Resting one tick inside at the recorded books, closed at the close: back -1.54% (-1.89 to -1.20), lay -2.32% (-2.73 to -1.95), 85-89% filled (rethink, run 42462237480). All 46 tradable paper-book cells were below zero greened (same section). What has not been measured is a two-sided quote that also exits passively.
- The one published football maker return above 1% is in total goals: makers +2.0%, takers -2.2% on 2.09m bets (Whelan, as cited in `reports/open_close/all_markets.md`, ALT_TOTAL_GOALS row; not re-read by me). That census set "read the maker return at T-60" as its next step and it was never done. The feed records OVER_UNDER_25, not ALT_TOTAL_GOALS (`football/exchange_feed.py` lines 10-12 and 63), where the recorded median spread is 4 ticks, depth GBP 236 and tradable share 31%. Any maker census, if ever run, belongs there first.
- **Team-sheet.** The verdict must not rest on the GBP 3,879. Cheaper Sportmonks tiers are unverified, so the price is not fixed. The reason that holds at any price is the gate arithmetic: +1.4% at last traded prices at T-60, -1.4% a tick worse, and -2.5% on 49 bets at recorded books (rethink, runs 42463318516 and 42464673010). If you withdraw the trial, the ledger line should say "withdrawn, not failed" without naming cost as the only reason.
- **Betfair ADVANCED.** It is the only route to a maker census that does not put a stream on the horse trader's key, and its price is "no data found", so the decline is a default, not a costed decision. Using the report's own judgement figures, the prize is GBP 100-600 a month at a 2-3% chance, an expected GBP 2-18 a month (arithmetic on judgements, not a measurement). A sample month is not covered at any price above a few tens of pounds. Decline stands.

**Is any worth one test?** The judges say no, unanimously. Reviewers disagree in part: the scoreboard, data and models reviewers would allow one zero-spend maker census with a fixed kill date, and the case to continue asks for a cup-tie test on held data and a one-off read of the 1-8 Dec line-up flags. One judge would allow that single descriptive line-up read (0 trials); the other two would not.

## 4. Detailed review and improvements

### 4.1 Data

**State.** Betfair BASIC history: 305,485 market files, 101,522 events, April 2025 to November 2026, last traded price only (rethink, run 45384655567). About one month of our own polled books (from 3-4 Nov). football-data, API-Football, Sportmonks, a two-hourly Pinnacle poll. The warehouse passes 50 quality checks with 0 failed (`docs/football_data_platform.md` s.1).

**Findings, by severity.**
1. Critical - BASIC has no quotes, volume or depth, so every historic "edge" is a stale print.
2. Critical - quote-level data is a month old and too coarse for queues; the football stream "has never been run" (`reports/football_ideation_1202.md` idea 1).
3. High - Sportmonks is not earning its cost: +0.21 points of skill, every costed arm below zero.
4. High - the Pinnacle poll (`parse-odds.yml`) is read by no football script.
5. Medium - no result supports buying Opta, StatsBomb or Wyscout.
6. Low - `sources/betfair_imports.json` still carries download links to two licensed bundles (one greyhound, one soccer); the cost base has three null items.

**Held or free sources not in the inventory above, and what each showed.**
- Pinnacle, timed. The ideation report calls a timestamped sharp feed "Not held", but `parse-odds.yml` has polled Pinnacle soccer every two hours since 1 Nov 2026 (cron `5 6-22/2 * * *`; first snapshot 1,716 soccer matchups, median maximum stake 375, currency unverified; `reports/open_close/parse_odds.md` s.2). No football script reads it. Two hours is too coarse for a lead measured in seconds, and the historic analogue failed (ledger line 543). Stopping the soccer poll saves about 45 Parse credits a day (9 polls x 5 credits; arithmetic on `parse_odds.md` s.1). Whether the runs succeeded: in S3, unverified.
- Event data. The Wyscout public set is held (3,251,294 events, 1,941 matches, CC BY 4.0) with our own xG model on it (log loss 0.278 against 0.287 for distance and angle; `reports/football_runs/event_models.json`). API-Football already supplies xG on 29,884 side rows (`reports/football_xg_features.md` s.1). The rethink's own rule is "A paid feed with pitch positions only if its coverage of our matches matches API-Football's, and its metrics beat ours on the two targets" (rethink lines 582-583). With Sportmonks xG at +0.21 points and -1.33% costed, the Opta, StatsBomb and Wyscout decline is supported three times over.
- Cross-league history: 1,140,887 senior club matches behind `football/cross_league.py` (rethink line 289). It produced the cup-tie lead only.
- The every-market Soccer BASIC bundle of 4 Nov (1,757,844,992 bytes, first market 3 Sep 2025) sits outside the warehouse, which holds match odds, over/under 2.5 and the Asian handicap only (`sources/betfair_imports.json`; `football/warehouse/bundles.json`).
- The back years 2016-2024: described as free (`reports/football_quant_approach.md` s.6.1 row 2) and not held. The platform document says "One year cannot separate a 1% effect from noise in busy markets". They would cost about 20 GB of S3, an hour or two of runner and a reshaped model script (22 GB against a 16 GB runner; `docs/football_data_platform.md` lines 346-348 and 432). Being BASIC they carry no quotes, so they cannot produce a tradable result. Not worth ingesting for betting.
- Fan sentiment (behaviouralmachines, ideation idea 6): no data collected, nothing joined to prices. Untested; expected to echo the news.
- Confirmed, not "reported": `sources/betfair_imports.json` holds 2 Google Drive download links (one Soccer bundle, one greyhound) and `au-historic.yml` holds a Drive download link on lines 17 and 56, in a public repository (`docs/football_data_platform.md` s.12 item 3). Turn off link sharing on those files whatever you decide about football.
- Licence. football-data.co.uk is "intended for private individuals only" and "Written permission is needed before any model trained on it stakes the business's money" (`reports/football_model.md` lines 187-188). No record of permission is in the repository, and the value-bet model is trained on that data.

**Improvements.**
- Worth doing even if betting stops (asset value): move the bundle links to secrets; fill the cost base; keep the warehouse and its tests. Minutes to an hour each.
- Only if football continues: freeze new rules on last traded prices; load recorded books into the silver schema; ingest the 2016-2024 bundles for one registered test; sample one month of ADVANCED only against a registered test (price: no data found).

### 4.2 Features

**State.** About 40 feature families, 29 lab blocks, nearly all tested with lag tests and paired intervals. Only 44 price-path columns and Dixon-Coles ratings ever reached a trader.

**Findings.**
1. Critical - nothing predicts the result beyond the close: best family +0.17 per thousand log loss against the 3.4 the close adds (`reports/football_team_features.md`).
2. Critical - features forecast the move only where the price is stale: 1.1% (-0.6 to +2.6) on liquid linked leagues (ledger `football-bf-lab-join-1124`).
3. High - the acceptance test rewards skill on untimed snapshots, not costed return on busy rows.
4. High - order-book features (`football/feed_features.py`) are built and never tested.
5. Low - `sm_pred` is an upper bound (no timestamps); margin removal is still proportional although the power method scored better (ledger `football-buchdahl-1124`).

**Improvements.**
- Asset value: regenerate `docs/football_metric_library.md` with each entry's ledger tag and verdict (under a day).
- Only if football continues: change the gate to costed return on busy rows at timed checkpoints (about a day). Expected effect: almost every current "keep" fails. Build no injury, weather, referee or manager features.

### 4.3 Code

**State.** Above-average engineering: point-in-time warehouse, fail-safe STOP, train/serve parity. Local run by the code reviewer: 481 passed, 1 failed in 127.40 s.

**Findings.**
1. Critical - the live back-to-lay trader priced from a book up to about 30 minutes old at the 360-minute checkpoint (`football/b2l_trader.py` lines 273-276; reviewer's simulation, median 22.5 minutes). It did not execute the researched trade.
2. High - the lay at the close is one attempt; an unhedged back's result is not in the "locked" total (lines 277-280, 389-397).
3. High - the value-bet trader loses its state on restart and overwrites the day's ledger (`football/live.py` lines 243-253, 368-380).
4. High - 33 of 64 football test files run in no workflow (reviewer's count; `tests/test_football_*.py` matches 63 files on disk today, and the 33 was not reproduced - the workflow selects by glob).
5. Medium - 51 research scripts (12,125 lines) duplicate the ladder, commission and scoring; the warehouse research loop has no cache.

**Improvements.**
- Asset value: run the whole football suite in `football-tests.yml` (half a day); reconcile the 17 `b2l-` trades (each back and its `b2l-x` lay, and the two 27 Nov backs never laid) to Betfair's settled bets once.
- Only if football continues: checkpoint-scheduled reads and a 90-second book-age limit, a retried exit, restart-safe state, one shared execution module - about 7-10 working days (reviewer's estimate), a precondition for any further real order. Every defect found flatters research or hurts fills; corrected, the evidence gets more negative.

### 4.4 Models

**State.** Dixon-Coles pooled with the market; a move model (ridge and LightGBM) on Betfair checkpoints; honest walk-forward validation with placebo and planted-leak checks.

**Findings.**
1. Critical - the result model is 0.0149 of log loss behind the open on 92,766 matches; its pooled weight is negative; CLV -2.49% (`reports/football_model.md` s.3).
2. Critical - move skill shrinks where a trade is possible (nil at 150+ updates, -1.40%, -3.52 to +0.66; 2.4% on the busiest third of markets) and no cell leads there a tick worse each side.
3. Critical - the strongest tenth of forecasts is worth about 1-3 ticks against a 2-tick round trip plus commission (models reviewer's arithmetic).
4. High - the deflated Sharpe bar (t of about 4.8 at 601 rules, reviewers' computation) guards against luck, not against a biased return measure; four cells cleared it and were artefacts. Forward tests at 300 trades are under-powered against it.
5. Medium - the rule count includes 374 lines with no sport (two of them football by tag), counts 43 rules twice where the result line repeats n_rules, and omits about 820 pre-ledger football trials (reviewers' arithmetic).

**Improvements.**
- Asset value: fix `count_rules` and append one ledger line per unlogged scan (656, 126, 46, about 120) - an hour or two.
- Only if football continues: tradability first (returns only at recorded two-sided quotes), then the deflated Sharpe; calibrate forecast slope before thresholding. No state-space, Bayesian or in-play model build.

### 4.5 Bet execution and staking

**State.** REST polling on a 60-second loop, each market's book read every 30 minutes (360+ minutes out) down to every 60 seconds (inside 15 minutes and in play); GBP 2 stakes; single fill-or-kill exit. Back-to-lay stopped (`LIVE_NEW_BACKS = False`, `football/b2l_trader.py` line 60).

**Findings.**
1. Critical - no execution design clears its break-even: 2.26-2.58% crossing, 1.54-2.32% resting, about 1.8-2.8% held to the result (execution reviewer's arithmetic), against an edge of about zero where there is liquidity.
2. Critical - 83% of live signals were untradable (122 of 147).
3. High - resting fills are adversely selected: filled orders right 45%, unfilled 60% (rethink, run 42769049818).
4. High - the value-bet trader still bets live when `FOOTBALL_LIVE` is `yes`, on a model that loses 3.0-9.5% at the close (`reports/football_market_strategies.md` s.1). Whether the switch is on today: no data found in the repository; it was `yes` through at least 2 Dec (live back-to-lay orders need it) and the 4 Dec stop was made in code, not by the variable.
5. Medium - capacity by time to kick-off has never been summarised: no data found.

**What the ledger shows about the live switch and the live record.**
- The switch was on at least from 26 Nov to 2 Dec: "football trader live but no bet (5 rows, skip:edge)" on 26 Nov; one matched GBP 2 back on 27 Nov, on 29 Nov and on 2 Dec (ledger `account-day-1126`, `-1127`, `-1129`, `-1202`, lines 1223, 1235, 1257, 1326). The 4 Dec stop was made in code (`LIVE_NEW_BACKS = False`), not by the variable, so the working assumption is that `FOOTBALL_LIVE` is still `yes`.
- Those rows ("skip:edge") come from the value-bet trader's ledger. The same lines report no bet on 26 Nov, the day back-to-lay placed four GBP 2 backs (ledger line 1233), so the account-day read does not include the back-to-lay trades. The live football record is therefore the 17 back-to-lay trades (-GBP 6.41 locked) plus at least three GBP 2 value-bet backs whose results are not in the repository. The untraced account gap for 26-29 Nov was -GBP 9.58 net (line 1257) and "one look at Betfair's account statement would settle it".
- Size of what is left: the pooled 5% rule "fired 6 times in 14 seasons of backtest" (`reports/football_model.md` line 154) and is capped at GBP 2 a bet and GBP 20 a day (`football/live_config.json` `live_limits`). The exposure is small. The reasons to switch it off are the football-data.co.uk terms and a model that loses at the close, not the money.
- Order of actions: the lay that closes a back-to-lay position is a live order from the same process (`football/b2l_trader.py` lines 277-280 and 396). Backs stopped on 4 Dec and the longest checkpoint is 360 minutes, so none should be open now, but confirm no open `b2l-` back before the variable goes to `no`.
- After the switch, set both entries in `desk/strategies/football/` to stage `retired` ("no orders", `desk/registry.py` line 14). Stages are yours to set.

**Improvements.**
- Do now: `FOOTBALL_LIVE` to `no`.
- Only if a gate ever passes: quarter Kelly on the lower bound of fill CLV, orders capped at 10-25% of displayed size, through `desk/risk.py`. Staking scales an edge and none is shown.

## 5. Economics

**Cost base.** One known item: Sportmonks EUR 1,159 a month, first charge 8 Dec 2026, GBP 969.77 at the file's rate of 0.83673 (`football/cost_base.json`; conversion is arithmetic). API-Football, Betfair Historic Data, AWS and runner costs are "not known" in that file; API-Football is recorded elsewhere as US$19 a month "to re-check" (`reports/football_quant_approach.md` line 513). Owner and agent time: no data found.

**Break-even (arithmetic, not a forecast).**
- Covering GBP 969.77 a month needs about GBP 48,500 of monthly turnover at a 2% net edge, GBP 97,000 at 1%.
- At the live rate of about 74 trades a month (17 in 7 days) that is about GBP 655 a bet at a 2% net edge (about GBP 1,310 at 1%), against a median depth of GBP 219.
- The two positive busy-market cells, taken at face value, are worth about GBP 83 a month at GBP 219 a bet (economics reviewer's arithmetic on `reports/football_runs/b2l_busy_1202.json`) - under 9% of the bill.
- Once the Expert Fee starts, football keeps about 80% of gross (`research/expert_fee.py`; terms unverified).

**Expected value of 3 more months (arithmetic on sourced inputs).**
- Funded (Sportmonks kept): about -GBP 2,910, since the registered readings fall after the window and trading revenue is nil.
- Optimistic funded case (both busy cells real, every bet filled at GBP 219): +GBP 249 against GBP 2,909 of charges.
- Zero-cash hold (Sportmonks cancelled): about nil.

**Opportunity cost.** The horse trader: 55 days, +GBP 7,952.34 (`TRADING.md` line 2123), about GBP 4,400 a month by arithmetic. Recent weeks ran below that mean (ledger `week-drop-1130`).

**Additions to the cost base and the ceiling.**
- Capacity ceiling from your own roadmap: the registered rule gave 1,926 signals in 16 holdout months in takeable books, about 1,450 a year (`reports/football_review_and_roadmap.md` line 197). At the recorded median depth of GBP 219 a signal and a 2% net edge that is about GBP 6,351 a year, GBP 529 a month - about 55% of the Sportmonks bill of GBP 969.77 (arithmetic: 1,450 x 219 x 0.02; the 2% edge is an assumption no test supports).
- Sportmonks to date: the cost file names a "Pro trial" with a first charge on 8 Dec 2026 and records no earlier charge (`football/cost_base.json`). Cancelling before that date leaves the recorded Sportmonks spend at nil.
- Missing from the cost base: the Parse plan behind the Pinnacle poll (Team plan, 20,000 credits; price: no data found; `reports/open_close/parse_odds.md` line 47); the football self-hosted runner on the UK server (cost: no data found); the live application key, recorded as a one-off GBP 299 and then "the fee has moved: re-check" (`reports/open_close/markets_sources.md` line 14; `reports/open_close/data.md` line 321) - shared with the horse trader, so not a football saving.
- Conflict to resolve: Betfair Historic BASIC is "bought" with no figure in `football/cost_base.json` and "free" in `reports/football_quant_approach.md` s.6.1 row 2 and `reports/football_model.md` s.6.
- Cost of the "keep" list: the warehouse refreshes nightly from the football runner (05:12 UTC fetch, `football-warehouse.yml`) and links to API-Football fixtures (92.5% of events; rethink line 1246). Keeping it keeps the runner and API-Football (US$19 a month as recorded, "to re-check"). S3 and runner costs: "not known" in the cost file.

## 6. The final call in full

**Votes.** Three of three judges: stop betting, keep recording. Probabilities 0.04, 0.03, 0.03. None recommended a last paid test.

**Reasoning.** The failure is structural, not unlucky. The close is calibrated in every tier, move skill is not above zero on the busiest runners (150+ updates: -1.40%, -3.52 to +0.66) and the 2.4% left on the busiest third of markets gives no leading cell a tick worse each side, and the measured cost exceeds the forecast where depth exists. The negatives need no multiple-testing correction; the only positives were scored at last traded prices, and on busy rows none leads or passes (two cells stay positive: +5.8% on 53 bets, deflated Sharpe 0.31, and +2.3% on 145 bets with odd months -0.4%). The live loss of GBP 6.41 and the 11 paper fills are noise and carry no weight. Your roadmap's own kill criterion reads "If by the end of Phase 3 no rule passes at takeable prices, football stops as a trading line" (`reports/football_review_and_roadmap.md` line 193); Phase 3's gate is 300 trades and 90 days and that date has not arrived, so the criterion is not yet met and this is an early stop on other evidence - your call to make. What is met is the Phase 2 kill line for crossing (line 188; detail under "Kill criteria and deadline" below).

**The case for continuing (the dissent, fairly put).** Two routes that attack cost are unread, not failed: the line-up release at recorded quotes and two-sided making. The line-up signal is real. Three ledger-registered forward tests have no result line (`football-lineup-trader-1130`, `football-b2l-paper-1124`, `football-inplay-leader-maker-1112` - verified in the ledger today); the expected-value, stack and stack-resting paper trials (`reports/preregistration_football_ev.md`, `_stack.md`, `_stack_resting.md`) are also still running in `football-trials.yml`, gate "running" until the later of 300 trades and 90 days, capped at 365 days. A fourth pre-registration (the exchange paper trial, `reports/preregistration_football_exchange.md`) has the same shape, capped at 12 months; no step that scores it was found in any workflow, and no final reading of any of the four was found in the repository. The cup-tie lead was re-read once with form added, but its resting-order and larger-sample follow-ups were never run. Its own author puts the combined chance at one in fifteen to twenty, for a prize of GBP 100-600 a month.

**The case against.** The intervals do not prove zero edge on liquid markets; they rule out one large enough to clear a 2.3% round trip. A real 0.5-1% edge is below cost and not provable before the season ends. The line-up trial costs about GBP 3,879 to read and cannot pass its gate at the measured gross. The maker census puts the horse trader's key at some risk for a low-odds line.

**Where the judges differ.** Judge 1 would record only if it does not breach Betfair's terms and would withdraw the line-up trial outright. Judge 2 keeps the recorder and would permit one descriptive read of the flags collected 1-8 Dec. Judge 3 asks you to choose: delayed key or stop the feed, noting the back-to-lay paper trial scores at that feed.

**Kill criteria and deadline.** No last test is recommended. For what stays: `football-inplay-leader-maker-1112` reads once at 300 fills or 31 Jan 2027; `football-b2l-paper-1124` once per cell at 300 trades at GBP 10 or 31 Mar 2027. Both score at the live-key feed, so these two readings happen only under the alternative in section 1 (feed kept on the live key); under the section 1 decision both are withdrawn now. The EV, stack and stack-resting paper trials are also still scored (windows capped at 365 days) and need the owner's decision: run to their registered end or withdraw with a ledger line. If none passes, football closes for good on 31 Mar 2027.

Four more registered trials, and the kill criterion stated correctly:
- Omitted trials: the expected-value rule (`reports/preregistration_football_ev.md`), the stacked move rule (`preregistration_football_stack.md`), its resting variant (`preregistration_football_stack_resting.md`) and the exchange paper trial (`preregistration_football_exchange.md`). Each runs to the later of 300 trades and 90 days, capped at 365 days or 12 months. `CLAUDE.md` says the trials already registered "run to their end and are read once".
- They need neither the live key nor Sportmonks. They score at the delayed-key recorder's books (`betfair_live/<day>/books_football_<C>`; `football-trade.yml` lines 16-18; `research/open_close/football_paper_trial.py` line 6). The EV, stack and stack-resting trials are scored on GitHub's runners, Tuesday and Friday (`football-trials.yml` lines 69-76); a scoring step for the exchange paper trial: no data found in any workflow. They do read API-Football history (`football-trials.yml`, steps "API-Football history tables" and "Inputs").
- Their only scores in the repository are the first window of 6-9 Nov: EV rule -2.9% on 11 fills of 22 signals (95% -5.6 to +0.9), crossing variant -1.2% on 21, stack -3.7% on 8, stack resting -7.0% on 6 (rethink, "First forward scores", run 42769049818). Later scores: no data found.
- At the first window's rate (arithmetic on one window, a rough guide only) the EV rule reaches 300 fills in about 109 days and its 90 days on about 4 Feb 2027; the stack needs about 150 days and the resting variant about 200. The resting preregistration itself expects to "end at the cap, short of 300 fills" (line 111). A 31 Mar 2027 closure therefore cuts at least two of them short.
- Decision needed: if anything is kept to a registered reading, these are the cheap ones (delayed key, no paid feed beyond API-Football). Keep them to 31 Mar 2027 and write "withdrawn at closure, not failed" for any not at its gate, or withdraw all four now with a ledger line each. Silence leaves `football-trials.yml` running with no end date.
- The kill criterion: the roadmap's reads "by the end of Phase 3", and Phase 3's gate is 300 trades and 90 days (`reports/football_review_and_roadmap.md` lines 189 and 193). That date has not arrived, so the criterion is not yet "met"; the stop is an early stop on other evidence, which is your call to make. What is met is the Phase 2 kill line for crossing: "If the median early spread in takeable books is over 2 ticks, or capacity is under about GBP 50 a signal, crossing the spread cannot pay: only resting orders remain" (line 188). The recorded median spread is 3 ticks on match odds and 4 on over/under 2.5 (rethink, run 42462237480), and no resting read since leads or passes (the paper-book and forward resting reads are negative; the best historic rule is +2.08% with its interval across zero).

**What would reopen it (free information only).** A greyhound resting gate passing under the trusted fill (due on or after 19 Dec 2026); Betfair's written confirmation that a read-only stream is permitted.

**Keep.** The warehouse and its tests; the BASIC bundles; the two paper trials above only if you keep the live-key feed (section 1; otherwise withdrawn now), and a decision on the EV, stack and stack-resting paper trials still scored in `football-trials.yml`; API-Football only if the warehouse link or club analytics needs it.

The keep list made concrete:
- API-Football: keep while the warehouse refreshes. The nightly link ties events to its fixtures (`football/warehouse/link.py`; 93,866 of 101,522 linked, rethink line 1246), and the older paper trials scored in `football-trials.yml` read its history. Cancel it only on the day the warehouse refresh and those trials stop. US$19 a month as recorded, to re-check.
- By workflow, under the report's call: `football-warehouse.yml` (nightly) keep; `football-tests.yml` keep; `football-trials.yml` (Tue and Fri) keep or stop with the older trials; `football-model.yml` (daily; fits and settles the value-bet model) stop once `FOOTBALL_LIVE` is `no` and the last live bets are settled, unless the older trials still need its gold tables; `football-trade.yml` (24 hours a day on the football runner) is the one that carries the live-key feed - see section 1; `football-research.yml` (by hand) leave unused; the soccer part of `parse-odds.yml` stop.
- Sportmonks cancelled: `football/lineup_watch.py` then exits with a warning only and does not fail the daily job (`football-trade.yml` lines 176-178).
- Why the warehouse is worth keeping, and its limit: it was built for two businesses, betting and club analytics (`docs/football_data_platform.md` lines 3-4 and s.11). The club line is blocked until Betfair's commercial data licence is answered in writing - "the largest open risk in the club plan: get a written answer from Flutter's data services team before the first sale" - and API-Football's resale terms are unverified (s.12 items 1-2). Without that answer the kept warehouse is a research asset only. The stop call covers betting; whether to pursue club analytics is a separate decision this review did not test.

**Cancel or switch off (your actions; nothing was changed by this review).** Sportmonks before 8 Dec, with an append-only ledger line marking `football-lineup-trader-1130` "withdrawn, not failed" (cost is not the only reason: the gate arithmetic holds at any price); the Opta, StatsBomb, Wyscout and ADVANCED quotes; the football part of the Pinnacle poll; `FOOTBALL_LIVE`; the live-key football feed, with `football-b2l-paper-1124` and `football-inplay-leader-maker-1112` marked "withdrawn, not failed" (section 1), unless you accept the read-only alternative; all new football rules, features and models. Redirect the research time to the horse top-ups and the morning models.

## 7. Sources

**Verified in the repository for this report (4 Dec 2026).**
- `football/cost_base.json` - Sportmonks EUR 1,159, first charge 2026-12-08, rate 0.83673, three null items.
- `reports/research_ledger.jsonl` - 1,364 lines, 67 football, 38 tags (lines 538 `open-close-football-1101` and 543 `football-exchange-1102` are football research with no sport field, so this undercounts by two lines and two tags); the three open trials carry a preregistration only; `football-b2l-busy-1202` has preregistration, result and decision lines.
- `reports/football_runs/deep_rest_1204.json`, `draw_total_1204.json` (`n_rules` 601); `b2l_busy_1202.json` (`n_rules` 558, `any_busy_lead` false, `busy_skill.pooled` 0.02437, 0.01846 to 0.03093, 113,580 rows); `strategy_scan_1112.json`; `team_move_holdout.json`.
- `desk/trials.py count_rules` - returns 629 for football today: 229 (football `n_rules`, 186 on preregistration lines + 43 on result lines) + 26 football trial lines without `n_rules` + 374 trial lines with no sport.
- `TRADING.md` lines 2123 and 2216; `reports/football_review_and_roadmap.md` lines 188-197; `reports/football_model_rethink.md` lines 677-681 and the runs cited above.
- `football/b2l_trader.py` lines 43, 48-52 and 60; `football/exchange_feed.py` lines 63, 65 and 77; `football/live_config.json` `live_limits` (GBP 2, GBP 2, GBP 20) and `poll_seconds` 60; `.github/workflows/football-trade.yml` lines 3-5, 16-18, 26, 32, 102, 113, 114, 171; `.github/workflows/football-trials.yml` lines 69-88; `.github/CODEOWNERS`; `docs/RUNNERS.md` line 91.
- `sources/betfair_imports.json` - 2 entries (greyhound_basic_2026_01_09, soccer_basic_2026_11_04), each with a `url` download link; `football/warehouse/bundles.json` contains none.
- `reports/preregistration_football_ev.md`, `_stack.md`, `_stack_resting.md`, `_exchange.md` (gate blocks); `reports/preregistration_football_lineup_trader.md` lines 40-47.
- Ledger lines 696, 701, 704, 727, 1022, 1029, 1178, 1186, 1187, 1223, 1233, 1235, 1257, 1272, 1275, 1277, 1326, 1350, 1351, 1364.
- `tests/test_football_*.py` - 63 files on disk.
- https://mpra.ub.uni-muenchen.de/126351/1/MPRA_paper_126351.pdf sections 6 and 7.1 (fetched 4 Dec 2026; web page, untrusted): 200,622 matches and 601,866 bets in the unbiasedness regression; 902,568 bets in 152,102 matches for the taker -2.5% and maker +0.6% returns.

**Relied on through the reviewers' reads (not re-opened by me).**
- Reports: `reports/football_model.md`, `football_market_strategies.md`, `football_team_features.md`, `football_xg_features.md`, `football_player_ratings.md`, `football_ideation_1202.md`, `football_quant_approach.md`, `football_strategy_candidates.md`, `preregistration_football_lineup_trader.md`, `edge_investigation_1111.md`, `reports/open_close/` (`parse_odds.md`, `model_football_exchange.md`, `all_markets.md`, `data.md`), `reports/greyhound_model.md`.
- Docs: `docs/football_data_platform.md`, `docs/FOOTBALL_FAST_LOOP.md`, `docs/football_metric_library.md`, `docs/RUNNERS.md`, `docs/agent_desk.md`.
- Code: `football/live.py`, `exchange_feed.py`, `paper_book.py`, `live_features.py`, `feed_features.py`, `lineup_watch.py`, `warehouse/gold_move.py`; `research/overfit.py`; `research/expert_fee.py`; `model/uncertainty.py`; `sources/sportmonks.py`.
- Ledger tags: `football-bf-efficiency-1111`, `football-bf-close-model-1111`, `football-robust-close-1112`, `football-win-bets-1112`, `football-strategy-scan-1112`, `football-tradeout-bsp-1112`, `football-win-prob-1124`, `football-feature-batch-1124`, `football-sportmonks-xg-1124-monthly`, `football-sportmonks-pred-1124-monthly`, `football-eu-form-1124-monthly`, `football-sm-feat2-1124`, `football-bf-lab-join-1124`, `football-buchdahl-1124`, `football-b2l-live-model-1125`, `football-b2l-live-1125`, `football-b2l-refine-1130`, `football-b2l-teamnews-1130`, `football-b2l-cadence-1130`, `football-close-tier-1204`, `football-draw-total-1204`, `football-exchange-1102`, `football-warehouse-1111`, `greyhound-maker-census-1120`, `greyhound-paper-vs-live-1120`, `horse-maker-1130`, `expert-fee-projection-1109`, `week-drop-1130`.
- URLs (outside reviewer; web pages are untrusted): https://mpra.ub.uni-muenchen.de/126351/1/MPRA_paper_126351.pdf ; https://mpra.ub.uni-muenchen.de/116925/1/MPRA_paper_116925.pdf ; https://mpra.ub.uni-muenchen.de/117244/1/ComplexBets.pdf ; https://arxiv.org/abs/1710.02824 ; https://www.racingpost.com/news/britain/betfair-exchange-to-introduce-new-commission-system-for-2025-as-premium-charge-is-dropped-a7wbg0v4GCAJ ; https://www.gamblingcommission.gov.uk/blog/post/commercial-restrictions-by-betting-operators ; https://www.sportmonks.com/football-api/plans-pricing/

**Unverified.**
- Everything held only in S3: paper-trial counts, line-up watcher records since 1 Dec, days of recorded books, the value-bet trader's live record (at least three matched GBP 2 backs appear in the ledger's account-day lines; their results are not in the repository).
- Whether `FOOTBALL_LIVE` is `yes` today (its value is not readable from the repository; the ledger shows the football trader live with matched GBP 2 backs on 27 Nov, 29 Nov and 2 Dec - lines 1235, 1257, 1326 - and the 4 Dec stop was made in code).
- The -GBP 6.41 against Betfair's own statement (not reconciled in the repository).
- Probabilities, prizes and "my arithmetic" figures from strategists, challengers and judges - judgements, not measurements; the fair rule count of 1,030-1,165.
- The deflated Sharpe bar of t about 4.8 (reviewers' computation, not a repository figure).
- Betfair's Expert Fee terms, bet delay, transaction charge, stream limits, and whether traded volume counts both sides.
- Sportmonks' cheaper tiers (a challenger read EUR 29, 99 and 249 on the public pricing page; "Expected Lineups" add-on unpriced; not in the repository).
- Quotes for Opta, StatsBomb, Wyscout and ADVANCED: no data found. The EUR 40,000+ event-data estimate is third-party and marked "to re-check".
- Pinnacle and SBOBET availability in Great Britain in 2026; the Business Insider Starlizard figures.
- The "33 football test files in no workflow" figure (not reproduced; the workflow selects by glob).
- Whether a workflow scores the exchange paper trial (`research/open_close/football_paper_trial.py`): no step found.
- Whether football-data.co.uk permission was ever sought (no record found); the Parse plan's price; whether Betfair Historic BASIC was paid for; whether Betfair would act on a read-only football feed on the live key.
