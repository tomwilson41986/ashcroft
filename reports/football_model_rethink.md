# racing² football: rethinking the model before it trades

4 Nov 2026. For the owner, before the football model goes live: what to change fundamentally, and why.

**Sources.** Our own evidence: `reports/football_runs/model_diagnostics.json`, `stack_betfair_read.json`, `improve.json`,
`market_scan.json`. Ted Knutson's lessons: his own published pieces, linked below.

## What our evidence says

1. **Results are priced efficiently.**
   - Our Dixon-Coles team model is worse than Betfair's price: its value bets lose more than backing blind.
   - xG adds to forecasting the move, not to forecasting the result.
2. **The price's path is partly forecastable.**
   - The stacked team-feature model explains about 4% of the early-to-close move on Betfair 2025/26.
   - Its strongest calls are right 68-74% of the time.
   - The edge sits only in the strongest 1-2% of signals.
3. **What the model leans on** (gain share, home move):

   | Feature | Share |
   |---|---|
   | The league | 20% |
   | Our price against the early price (`dis_open`) | 12% |
   | Shot-on-target difference, last 5 | 10% |
   | Market-implied team strength | 5% |
   | Points against the market's expectation | 5% each window |

4. **Where the signal works** (signals above 0.03, Betfair 2025/26):

   | Tier | Bets | Right way | Sym | Tick |
   |---|---|---|---|---|
   | Top five leagues | 324 | 56% | -1.3% | -4.5% |
   | Other top flights and second tiers | 802 | 67% | +1.1% | -0.1% |
   | Lower leagues | 185 | 70% | -0.2% | -0.2% |

   - **The top five leagues are where the model is weakest.**
   - Lay-first trades (the price drifts) beat back-first: 66% right way against 61%.
5. **A model trained on Betfair's own two seasons fits better and trades worse.** It learns the early book's noise.
   Football-data holds only two Betfair snapshots a match, and only from 2024/25.

## What Ted Knutson's published lessons add

- **Combine the models with football knowledge.** The edge has moved to people who understand "what the models might
  not know" and play "the holes the robots leave behind". xG alone is now used by "pretty much every professional
  gambler, bookie and team", so it is the baseline, not the edge. ([Fitzdares, "Modelling Citizens"](https://members.fitzdares.com/times/articles/modelling-citizens-ted-knutson/))
- **Home advantage moves, and models built on its history suffer.** Premier League home goal difference fell from
  0.41 (2022-23) to 0.09 (2024-25), while the Championship's stayed strong.
- **Priors are a weak point.** A model that "grossly overrate[d] the promoted teams and never really adjusted" lost
  over a season.
- **Bet selectively.** His Championship bets returned +6.2% (194 bets) and his Premier League bets -1.6% (145). A
  test that bet every match lost. ([The Transfer Flow, 22 Jul 2025](https://www.thetransferflow.com/p/learning-how-to-get-better-at-betting-on-football-2144))
- **Background.** He designed betting products at Pinnacle, then was head of player analytics at Smartodds, working on
  Brentford and Midtjylland. ([The Power Rank podcast](https://thepowerrank.com/2022/12/09/podcast-ted-knutson-on-betting-soccer-and-american-football/), [Unofficial Partner](https://unofficialpartner.substack.com/p/the-ted-knutson-question-doing-a))

**Not found:** any published detail of Smartodds' model design. Nothing here assumes it.

Knutson's lessons are about beating the result's price. Ours is a price-path model on an exchange. What carries over is
his view of where models are blind (home advantage drift, promoted sides, early season, team news) and how to
select (where the market is softer, only when the edge is clear).

## The plan: seven fundamental changes, in order

| # | Change | Why | Data | Effort |
|---|---|---|---|---|
| 1 | **Get Betfair's own price history: Historic Data, BASIC soccer** (free; the last traded price each minute, every soccer market, years back) | Two snapshots for two seasons is too little to learn Betfair's price path. With minute paths we can model the move from any moment, choose the entry time, and train on Betfair, not Pinnacle | Owner: request the BASIC soccer plan on the Betfair account; `betfair_historic.py` is already built | Owner: minutes. Us: a day to load and rebuild the move target |
| 2 | **Model what the market does not know yet: team news** | Line-up features take the move's R2 from about 5% to 9%: team news is the largest single driver of the move. Forecast it before it is public (injuries, suspensions, rotation after midweek games, congestion, a new manager) and trade before the sheets | API-Football injuries and line-ups (held from 2020); fixture congestion from all competitions | 1-2 weeks |
| 3 | **Fix the blind spots Knutson names** | Home advantage drifting by league and season; promoted and relegated sides; early season | Results we hold | Days: blocks in the lab, lag-tested |
| 4 | **Player-based team strength** | Today's ratings are team-level. A side is its available players: strength from players' minutes and xG contribution, recomputed for the expected XI | API-Football players and xG (held from 2023 for top flights, 2025 more) | 1-2 weeks |
| 5 | **Train for the decision we make** | We pick the strongest few signals, so train to rank (a learning-to-rank or top-k objective), with the cost of trading in the label. Fit per tier: the league already carries 20% of the model | The lab matrix | Days |
| 6 | **Concentrate where the market is softer** | Our signal holds in second tiers and other top flights, not the top five. Knutson's profits came from the Championship and Champions League, not the Premier League | Already held | Hours: a tier filter, pre-registered |
| 7 | **Order-book features from the live feed** | Spread, depth, money flow and price velocity: what moves next, and what it costs to trade | The football runner (`football/feed_features.py` is ready) | Weeks of recording first |

**What stays:**
- the discipline: lag tests, walk-forward, every variant in the ledger, a pre-registration before forward data;
- the fast lab;
- the order: no real money until a rule passes its gate on the recorder's books.

**Suggested start:**
- **Now:** 3 and 6 on data we hold.
- **This week:** 2 (team news).
- **Two owner actions** unlock the rest, 1 and 7:
  - request Betfair Historic Data BASIC for soccer;
  - register the football runner.

## Results: items 2-6 (4 Nov 2026)

**Sources.** `research/open_close/football_improve.py --rethink`; figures from `reports/football_runs/rethink.json`.

**What was built (every new feature lag-tested):**
- **Item 3.** `football/blocks/home_adv.py`: the competition's rolling home advantage and its drift, promoted and
  relegated sides, the early season.
- **Items 2 and 4.** `team_news` in `football/player_ratings.py`. From each side's matches before the early price:
  - the expected eleven's rating;
  - rating-weighted regulars missing from the latest match;
  - players sent off;
  - rotation.
  It covers 61% of matches from 2020, wherever API-Football's line-ups link.
- **Item 5.** Cost-aware direction classifiers (P(the move clears the cost) up minus down), and stacks fitted apart for
  the top five leagues and the rest.
- **Item 6.** The candidates outside the top five leagues.

**How it was scored.** Betfair match odds, tuned on 2024/25 and read on 2025/26 to date (read by earlier rules:
development evidence). About 100 variants have now been read on 2025/26.

**The strongest 5 forecasts a week on 2025/26** (285 bets each):

| Features | Model | All leagues: tick / sym | Outside the top five: tick / sym | Right way (outside) |
|---|---|---|---|---|
| Team features (base) | Stack | +1.20% [-0.3] / +3.64% [+2.1] | +1.53% [+0.1] / +3.35% [+1.9] | 75% |
| + home advantage | Stack | +1.11% / +3.51% | +2.10% [+0.6] / +3.88% [+2.4] | 76% |
| + team news | Stack | +1.42% [-0.0] / +3.86% [+2.5] | +1.91% [+0.4] / +3.85% [+2.4] | 77% |
| **+ both** | **Stack** | **+1.97% [+0.5] / +4.24% [+2.8]** | **+2.64% [+1.1] / +4.36% [+2.8]** | **77%** |
| + both | Cost classifiers | +1.23% / +2.02% | +0.93% / +1.57% | 73% |
| + both | Stack per tier | +1.70% [+0.0] / +4.00% | +2.37% [+0.7] / +4.34% | 78% |

(Brackets: the 90% lower bound. "tick" = a tick off fair at each end; "sym" = a book symmetric about fair.)

**The same rule on 2024/25** (both blocks, stack, outside the top five, top 5 a week): +5.33% a tick off fair
[+3.4], +7.26% at a symmetric book [+5.2], 75% right way. At top 10 a week on 2025/26 it is +0.63% / +2.14%.

**Read:**
- **Each block helps a little, and the two together most.** The rule is now above zero a tick off fair in both
  seasons, with the lower bound above zero. The base model was not.
- **The softer leagues help, as Knutson's record suggests.**
- **Training for the decision as built here does not help.** The cost classifiers fall short of the stack, and per-tier
  fits match it without beating it. A learning-to-rank objective is untried.
- **Caveat.** With about 100 variants read on 2025/26, part of the edge over the base is selection. The rule
  must be pre-registered and judged forward on the recorder's books before any money goes on it.

**Candidate for pre-registration:**
- the stack on team features plus `home_adv` plus `team_news`;
- its strongest 5 forecasts a week outside the top five leagues;
- back first where the chance is forecast up, lay first where down;
- greened at the close.

## Results: fatigue, short form, schedule-adjusted xG, territory (4 Nov 2026)

**Sources.** `research/open_close/football_improve.py --fatigue`; figures from
`reports/football_runs/rethink_fatigue.json`. The same harness, seasons and costing as above; each feature group is
added on top of the candidate's features (team features + `home_adv` + `team_news`, "both"). The "both" row reproduces
the figures above exactly.

**What was built (every new feature lag-tested):**
- `football/blocks/fatigue.py` (`fat_`): league matches in the last 7 and 10 days, turnarounds of 3 days or fewer,
  days to the next match. With `rest_days` (days since the last match, matches in 14 and 28 days).
- `team_news` minutes load (`ld_`): the expected eleven's league minutes in the 7 and 14 days before the early price.
  61% of 2024/25 and 2025/26 matches.
- `football/blocks/form_short.py` (`fs_`): the last 2 and 3 matches, and the last 5 and 10 weighted linearly by
  recency, of points, goal difference, shots on target, points and goals against the closing market (form adjusted
  for opponent and venue), the same against our Dixon-Coles prices, and the opponents' strength (schedule).
- xG stage: xG against what each opponent usually concedes and makes (`x_sos`), short xG windows (`x_short`), and
  territory proxies (`x_territory`: possession, pass completion, corner share, share of shots inside the box, shot
  share). 28% (2024/25) and 38% (2025/26) of matches have the schedule-adjusted xG; 52% the territory measures.

**No data found:**
- **Player and squad age:** API-Football's history we hold has no birth dates. A players fetch would add them; it
  costs API quota.
- **xThreat and other location-based metrics:** no event locations. The territory measures are proxies.
- **Cup and European congestion:** our fixture history is the 22 league competitions only.

**Outside the top five leagues, a tick off fair / symmetric book [90% lower bound], right way:**

| Features | 2024/25 top 5 a week | 2024/25 top 10 a week | 2025/26 top 5 a week | 2025/26 top 10 a week |
|---|---|---|---|---|
| Both (candidate) | +5.33% [+3.4] / +7.26% | +2.55% [+1.2] / +4.20% | +2.64% [+1.1] / +4.36%, 77% | +0.63% [-0.4] / +2.14% |
| + fatigue | +5.08% / +6.95% | +2.56% / +4.22% | +2.34% [+0.7] / +4.20%, 78% | +0.90% [-0.3] / +2.32% |
| **+ short form** | **+5.34% [+3.5] / +7.36%** | **+3.69% [+2.5] / +5.31%** | **+3.38% [+1.8] / +5.33%, 80%** | **+1.79% [+0.7] / +3.37%** |
| + xG schedule + territory | +3.96% / +6.33% | +3.03% / +4.97% | +2.26% [+0.6] / +4.36%, 78% | +1.23% [+0.1] / +2.90% |
| + all new | +5.54% [+3.6] / +7.71% | +3.60% [+2.3] / +5.20% | +3.49% [+2.0] / +5.32%, 80% | +1.60% [+0.6] / +3.25% |

(285 bets a season at top 5 a week on 2025/26, 225 on 2024/25; double at top 10.)

**Higher volume, short form, outside the top five:** top 20 a week +2.11% [+1.2] (2024/25) and +0.79% [+0.1]
(2025/26) a tick off fair; the strongest 5 a day +0.69% and -0.06%: still not a daily rule.

**Read:**
- **Short and recency-weighted form is the one that adds.** It lifts every rule in both seasons, and the top 10 a week
  now clears zero a tick off fair in both seasons with the lower bound above zero: about 570 bets a season, twice the
  candidate's volume.
- **Fatigue does not add** to the move forecast here. The market seems to price congestion it can see in the fixture
  list; the minutes load needs line-ups the model does not yet weight well.
- **Schedule-adjusted xG and territory are mixed:** better at top 10, worse at top 5, on a third to a half of the
  matches. Not enough to keep alone.
- **All new together** matches short form alone: the extra 38 columns add nothing reliable.
- **Caveat.** About 120 variants have now been read on 2025/26. The gain from short form is consistent across both
  seasons and every cut-off, which makes chance less likely, but the rule must still be pre-registered and judged
  forward.

**Updated candidate for pre-registration:** the stack on team features + `home_adv` + `team_news` + `form_short` +
`x_short`; its strongest 10 forecasts a week outside the top five leagues (or 5, at higher return); back first where
the chance is forecast up, lay first where down; greened at the close.

## Expected-value rule, trade types and staking (4 Nov 2026)

**Sources.** `reports/football_runs/ev_rule.json`, `staking.json` (`research/open_close/football_staking.py`) and
`bf_historic_test.json` (`research/open_close/football_bf_historic_test.py`). Features: the candidate's plus short
form. 2024/25 and 2025/26 on football-data's two Betfair snapshots, a tick off fair at each end; Aug-Sep 2026 on Betfair's own
traded prices from the owner's Historic Data bundle.

**The rule.** Every selection whose expected value after costs clears a margin, not a fixed count:
- the forecast calibrated into an expected move on the season before;
- the expected CLV at fair, less commission;
- less the round trip's cost at the early book.

| Expected value above | 2024/25 | 2025/26 | Aug-Sep 2026, Betfair prices: a tick worse each end / at the traded price |
|---|---|---|---|
| 0 | +0.68% (46 a window) | -0.19% (68) | -0.40% / +1.83% |
| 1% | +1.25% (22) | +0.51% (34) | +0.06% / +2.36% |
| **2%** | **+2.30% (12)** | **+0.99% (17)** | **+0.74% [-0.3] / +3.19% [+2.1]** (454 bets, 62% right way) |

(Returns at level stakes, all leagues, all selections; windows are collection windows, two a week.)

**Trade types** (expected value above 2%):
- **Greened at the close beats held to the result** in every season. Held, the same selections lost 50-99% of the
  bank in the simulations: holding swaps a small, steady CLV for the result's variance and pays commission on the
  whole win.
- **Home and away carry the edge.** The draw's forecast move (implied by home and away) barely predicts: slope
  0.2-0.3, almost never selected. Over/under 2.5 adds trades at lower return (+0.4% / +0.2% greened in 2025/26).
- **Lay-to-back is most of the trades** (about 80%) and pays in both seasons; back-to-lay too.

**Staking** (expected value above 2%, greened; the bank simulated window by window, capital tied up from the
collection moment to the close: a back's stake, a lay's liability):

| Stakes | Capital at work | 2024/25 bank, worst drawdown | 2025/26 bank, worst drawdown |
|---|---|---|---|
| Level | 25% of the bank | x1.23, 1.8% | x1.18, 4.1% |
| **In proportion to expected value** | **25%** | **x1.27, 1.9%** | **x1.23, 4.0%** |
| Kelly under the capital limit | 25% | x1.42, 4.1% | x1.39, 8.2% |
| In proportion to expected value | 100% | x2.16, 3.7% | x1.87, 5.1% |

- **Stakes in proportion to expected value** give the best return for the risk: the highest window Sharpe and the
  shallowest drawdowns in both seasons.
- Kelly under the capital limit makes more on the capital but doubles the drawdowns: its risk estimates are noisy.
- **The binding limit is capital, not the edge.** Every trade of a window is open at once, and a lay ties up its
  liability, so a lay at a long price costs far more capital for the same expected value.

**Execution decides it.** On Betfair's own prices the rule makes +3.19% at the traded price and +0.74% paying a tick
each end: the spread is worth more than the edge. Resting orders at the traded price, not crossing, is the
difference. That is the resting-order pre-registration's question, answered on the recorder's books.

**Caveats:**
- 2025/26 and Aug-Sep 2026 were read before, on other prices: development evidence.
- The bank figures assume fills at the stakes they imply. The early-price liquidity in lower leagues is unknown
  until the recorder runs.

## The Massey power rating (5 Nov 2026)

**Source:** the owner pointed to markstats.club's Massey rating (75% xG, 25% goals, opponent-adjusted).
- The site shows only today's table, for the top five leagues and the Champions League, so it cannot be tested
  without look-ahead.
- The same construction is fitted on our data instead, point in time, in every league we hold, with goals alone
  where there is no xG (`football/xg_features.py massey_ratings`, family `x_massey`).

**Does it predict results better than raw xG difference?** Yes. Out of sample 2023-2026, on 12,387 matches, its R2 on
the goal difference is 0.177 against 0.154; early in the season it is 0.201 against 0.130
(`reports/football_runs/massey_check.json`). It does not beat the opening price, at 0.203 (early season 0.229).

**Does it add to the price-path model?** Not reliably (`reports/football_runs/massey.json`). Added to the paper
trader's features, outside the top five leagues, a tick off fair:

| Rule | Without | With |
|---|---|---|
| Top 5 a week, 2024/25 | +5.34% | +5.45% |
| Top 5 a week, 2025/26 | +3.38% | +4.10% |
| Top 10 a week, 2024/25 | +3.69% | +3.64% |
| Top 10 a week, 2025/26 | +1.79% | +1.90% |
| Top 20 a week, 2024/25 | +2.11% | +2.26% |
| Top 20 a week, 2025/26 | +0.79% | +0.42% |

Across all leagues it is worse at top 5 a week in 2024/25 (+4.43% against +4.87%).

**Read:** a better result rating, but the market already prices what it knows. It is kept in the lab for later
reads. The frozen paper trader stays as registered.

## Evaluation standard (the owner, 6 Nov 2026)

Every football test is scored against two targets, side by side:

1. **The closing price** (the football counterpart of the horses' BFSP): Betfair's last price before the off, and
   its SP where Betfair offers one. Asks whether the call beats the close (CLV, and the greened return).
2. **Winning the bet**: the same selection held to the result. Asks whether it makes money on the outcome.

The staking study already reports both (greened against held). Cross-league strength, the next piece of work, is
judged the same way.

## Cross-league strength, first read (6 Nov 2026)

**Source:** `football-research.yml` job `cross_league_check`, run 42202323657.

**What was built:** `football/cross_league.py`, a goal-weighted Elo run through 1,140,887 senior club matches (leagues,
cups, continental competitions), point in time. It is scored out of sample from 2018 on the result target (winning
the bet); the price target follows once the live record holds these markets.

| Ties | Cross-league Elo | Competition-only Elo | No information |
|---|---|---|---|
| Cup ties across divisions (25,321) | **0.960 log loss, 55.1% right** | 0.998, 50.6% | 1.057, 40.0% |
| Continental ties across countries (9,641) | 1.025, 49.6% | **1.009, 50.9%** | 1.049, 48.0% |
| League matches (918,434; a sanity check) | 1.012, 50.2% | 1.011, 50.3% | 1.069, 44.2% |

(The competition-only baseline rates each club inside each competition apart. In Europe that is a club's own record
in that competition, an informative baseline.)

**Read:**
- **Across divisions it works.** Cup ties are called right 55% of the time, against 51% without the cross information.
- **Across countries it does not yet.** It falls short of a club's own European record. The league ranking shows why:
  Denmark is second and Slovakia sixth, and Albania and Kosovo sit above Switzerland. Champions of small leagues bank
  rating in early qualifiers against minnows, and their leagues inherit it.

**Next (v2):**
- a club's rating split into its league's level plus its place within the league, the league level learned from
  cross-border results with a larger step;
- the European-competition record kept as its own feature beside it.

## Cross-league strength v2 (6 Nov 2026)

**Source:** `football-research.yml` job `cross_league_check`, run 42203212585 (commit 97d9f9b). Same matches, same
walk-forward from 2018, the result target. v2 = a league level (moved only by matches between clubs of different
leagues) plus a place within the league (centred on zero). Its step sizes were fixed before any result was read.

| Ties (log loss, share right) | v1 cross-league | v2 level + place | v2 + competition record | Competition-only | No information |
|---|---|---|---|---|---|
| Cup ties across divisions (25,321) | 0.960, 55.1% | 0.950, 56.2% | **0.945, 56.5%** | 0.998, 50.6% | 1.057, 40.0% |
| Continental ties across countries (9,641) | 1.025, 49.6% | 0.993, 53.0% | **0.982, 53.2%** | 1.009, 50.9% | 1.049, 48.0% |
| League matches (918,434) | 1.012, 50.2% | 1.018, 49.8% | **1.010, 50.4%** | 1.011, 50.3% | 1.069, 44.2% |

**Read:**
- **v2 fixes Europe.** Across countries it now beats the club's own European record: 0.993 against 1.009 log loss,
  53.0% right against 50.9%. With that record beside it, the best is 0.982 and 53.2%.
- **Across divisions it improves again,** to 56.5% right against 50.6% without the cross information.
- **Within leagues** v2 alone is slightly worse than a plain league Elo (1.018 against 1.011), as expected: a place
  in the league moves only on league results, at the same step. With both, it is level or better (1.010).
- **The league ranking is now sane:** Premier League (2,199), Ligue 1, Bundesliga, La Liga, Serie A, then Belgium,
  Denmark, Czechia, Sweden, Austria. Two oddities remain: Denmark seventh, and the Eredivisie nineteenth below Slovakia.

**What this is and is not:**
- It is a result-target gain, out of sample.
- It is not yet a betting edge. The market prices cup and European ties with far more information than a rating. The
  closing-price target, and the betting return held to the result, need Betfair prices for these matches.
- Those come from two places: the Aug-Sep 2026 Historic bundle (cup and UEFA markets in it) and the live record
  (UEFA and cup markets recorded from 5 Nov). That test comes next. Until it passes, nothing here goes near the
  frozen paper trader.

## Cross-league strength against Betfair's prices (6 Nov 2026)

**Source:** `football-research.yml` job `cross_league_price`, run 42204367947 (commit dde63b4,
`research/open_close/football_cross_league_price.py`). The rules were committed before the run.

**Data:**
- 11,565 Betfair MATCH_ODDS markets from the owner's Historic Data bundle in S3, kicking off 30 Jul to 30 Sep 2026.
- 9,279 of them linked to an API-Football fixture. 2 were dropped where the two sources disagreed on the result.
- Linked by group: 480 cup ties across divisions, 226 continental ties across countries, 7,793 league matches.
- The rating's chances come from v2 plus the competition record, fitted on matches before 1 Aug 2025, so every one
  of these matches is out of sample.

**Rule:** back a home or away side when the rating's expected value at the price is above 2%. The early price is the
last trade 24 h before the off.

| Group | Rating gap vs the move (corr) | Closing price: at the last traded prices | Closing price: a tick worse each end | Held to the result, early price | Held to the result, chosen at the close |
|---|---|---|---|---|---|
| Cup ties across divisions (480 bets) | **0.24** | **+3.5%** (+0.7 to +6.6) | -0.2% (-2.9 to +2.7) | +9.8% (-18.7 to +51.6) | +18.2% (-21.5 to +70.0) |
| Continental ties (231 bets) | 0.09 | +1.5% (-0.9 to +3.9) | -2.4% (-4.7 to -0.1) | -14.4% (-37.4 to +10.3) | -15.6% (-37.3 to +9.3) |
| League matches, the control (7,268 bets) | 0.12 | +1.3% (+0.5 to +2.2) | -1.6% (-2.3 to -0.7) | -2.6% (-6.4 to +1.4) | -4.4% (-8.0 to -0.4) |

(Return on a GBP1 stake after 2% commission; 95% intervals by market in brackets.)

**Log loss of the result** (lower is better):

| Group | The close | The early price | The rating |
|---|---|---|---|
| Cup ties across divisions | 0.813 | 0.840 | 0.876 |
| Continental ties | 0.939 | 0.950 | 0.996 |
| League matches | 0.986 | 0.994 | 1.016 |

**Read:**
- **Cup ties across divisions are where the market is slowest.** There the rating's gap to the early price points the
  way the price moves twice as strongly as in league matches (0.24 against 0.12). On target 1 (the closing price),
  the 2% rule earns +3.5% at the traded prices, with the interval above zero.
- **Nothing survives paying the spread.** A tick worse at each end takes the cup edge to -0.2%. Continental and
  league trades lose (-2.4% and -1.6%). Captured at all, the edge needs resting orders at the early price, as the EV
  paper trader already uses, not crossing the spread.
- **Target 2 (winning the bet) is too noisy at this size.** Cup backs held to the result return +9.8% and +18.2%, but
  the intervals run from about -20% to above +50%. The control is clean: rating-only backs chosen against the close
  lose 4.4% in league matches. The close is the better price.
- **The rating is no price.** It is worse than the early price on log loss in every group. Its use is as a pointer
  to where the early market is wrong, mainly in domestic cups.
- **Draws are not read.** The draw's early last trade is often stale and far from fair, so its returns (+14% in
  leagues, on 44% right-way moves) are artefacts of that, not edge.

**Next:**
- The cup signal with resting orders. Score the cup-tie rule at the recorded books (queue position, fills) once the
  live record holds enough cup rounds; it records TO_QUALIFY and cup match odds from 5 Nov.
- A larger cup sample from more Historic Data months. 480 ties is one window.
- Pre-register a cup-tie paper trial only after both. The frozen EV trader is unchanged.

## Price discovery and a model-free rule scan (6 Nov 2026)

The owner: "keep an open mind, we are looking at price discovery and discovery of profitable trading strategies."

**Source:** `football-research.yml` job `price_discovery`, run 42208953721 (commit 00aa580,
`research/open_close/football_price_discovery.py`). Betfair's own prices only, no model. The Historic Data soccer
tables in S3 hold 263,468 markets (684,807 runners with a result), kicking off 30 Jul to 30 Sep 2026.

**A data bug found first:**
- The first run (42207392243) showed rules returning above +29,000%.
- The cause: in Asian handicap and alternative-totals markets, the tables gave every handicap line of a runner one
  line's prices, against its own result.
- Those markets are now left out of the scan.
- `betfair_historic.py` is fixed to key prices by runner and line. The S3 tables need a rebuild
  (`--build --force`) to pick the fix up: the owner's call, since it overwrites them.

**Where the price is found** (mean absolute move in log price, all market types; how often a mark has a price in
brackets):

| Window | Mean move |
|---|---|
| first trade to 24 h before (9% of runners priced at 24 h) | 0.028 |
| 24 h to 60 min (66% priced at 60 min) | 0.074 |
| 60 to 15 min (84%) | 0.038 |
| 15 to 1 min (96%) | 0.027 |
| last minute to the close | 0.012 |

- The price moves most in the last day before the hour before the off.
- Correct score and half-time markets move most (0.12 to 0.15 in that window).
- Double chance moves least (0.035).
- Moves reverse slightly in the next window (correlation -0.07 to -0.11). With last traded prices that is mostly the
  price flipping between the back and lay sides, not tradable reversal.

**The rule scan:**
- 656 rules tried: momentum and fade on four windows at three thresholds, and back or lay held to the result in eight
  price bands at three marks, across the 12 largest market types and all of them together.
- Each rule was charged a tick worse each end plus 2% commission.
- **One rule passed on the first half:** lay first-half over 0.5 goals at 5.0-10.0 at the close, +20.0% on 539 bets.
- **On the second half it did not hold:** +7.9% on 629 bets, 95% interval -7.7% to +23.8%.
- **No rule is confirmed.**

**Read:**
- At Betfair's traded prices, after paying a tick each way, no simple model-free rule pays in this window. That
  covers buying or selling price bands, following steam and fading drift.
- One month a half is short, so a small edge would not show. But nothing large and simple is there.
- An edge has to come from one of two places:
  - **information** the price does not yet hold: a model, as in the cup-tie signal, where the rating's gap to the
    early price points the way the price moves;
  - **execution**: resting orders that earn the spread instead of paying it.
- Both need the recorded books (depth and queue), not the BASIC last-traded-price files.

**Next leads:**
1. **Spread capture on the recorded books.** Resting orders at the best back and lay through the last 24 h: how
   often they fill, and whether they were run over by the move.
2. **Cross-market consistency.** At the same moment, compare the chances implied by related markets: match odds
   against double chance and draw no bet, over/under against correct score. Do gaps close, and which market moves
   to close them? Which market leads price discovery?
3. The cup-tie signal with resting orders.

## Cross-market consistency: who leads, and a lag to test on the books (6 Nov 2026)

**Source:** `football-research.yml` job `cross_market`, run 42210625430 (commit 08e94bb,
`research/open_close/football_cross_market.py`). Last traded prices from the Historic Data tables: 12,233 events,
30 Jul to 30 Sep 2026.

**Method:** the chances in one market are compared with the same chances worked out from a related market of the
same event, at 60, 15 and 1 minute before the off:
- match odds against double chance (home or draw = home + draw, and so on);
- match odds against draw no bet;
- correct score summed into over/under 2.5, against over/under 2.5.

A market's chances count at a mark only when every runner of it has a price there. The first run (42210118169) did
not check this, and showed gaps of about 30 points: those came from part of a book normalised over itself.

**Agreement:** the related markets disagree by about one point of chance on average.
- Double chance: 0.8-1.3 points.
- Draw no bet: 1.5-1.6 points.
- Over/under 2.5 against correct score: 0.6 points.

**Who leads:**
- **Match odds leads.** When double chance or draw no bet disagrees with it 60 minutes out, the smaller market makes
  up 46-62% of the gap by the close, while match odds barely moves (-8% to -12%). At 15 minutes the follower makes up
  27-41%; in the last minute, 5-14%.
- **Over/under 2.5 leads correct score, weakly.** Correct score makes up 6-13% of the gap; over/under 2.5 moves 4-7%.

**The rule scan:**
- Rule: trade the follower towards the leader when the gap is over 1, 2 or 4 points.
- 126 rules tried; 18 passed on the first half; 9 held on the second half with the 95% interval above zero.
- Every confirmed rule closes at the close (the closing-price target). None of the held-to-result versions held:
  target 2 (winning the bet) shows nothing.
- The strongest:

| Rule (closed at the close, a tick worse each end) | First half | Second half |
|---|---|---|
| Draw no bet, away, 60 min, gap over 2 points | +4.3% on 407 | **+3.3%** on 515 (+2.3 to +4.4) |
| Draw no bet, away, 60 min, gap over 1 point | +2.6% on 840 | +2.1% on 975 (+1.3 to +2.8) |
| Draw no bet, home, 60 min, gap over 2 points | +1.4% on 407 | +1.6% on 515 (+0.6 to +2.7) |
| Double chance, draw or away, 60 min, gap over 1 point | +1.8% on 414 | +1.6% on 629 (+1.0 to +2.2) |
| Double chance, home or draw, 60 min, gap over 1 point | +0.9% on 373 | +1.3% on 575 (+0.7 to +2.0) |
| Double chance, draw or away, 15 min, gap over 2 points | +1.8% on 349 | +1.1% on 454 (+0.7 to +1.6) |
| Double chance, home or draw, 15 min, gap over 1 point | +0.8% on 645 | +0.7% on 799 (+0.4 to +1.1) |
| Draw no bet, home, 15 min, gap over 2 points | +1.4% on 647 | +0.6% on 747 (+0.1 to +1.1) |
| Double chance, draw or away, 15 min, gap over 1 point | +0.9% on 750 | +0.4% on 903 (+0.1 to +0.6) |

**Why this is not yet an edge:**
- Double chance and draw no bet trade far less than match odds, so their last traded price at a mark can be hours
  old.
- A gap to match odds then partly measures how long ago the small market last traded. The book itself may already
  have been in line with match odds, with no stale price left to take.
- The pattern fits that: it pays at the closing price, decays from 60 to 15 minutes, and has no edge held to the
  result. That is what a recording lag would look like, and also what a real lag would look like.
- Last traded prices cannot tell the two apart. The books can.

**The test:** the live feed now records double chance and draw no bet books beside match odds
(`football/exchange_feed.py DEFAULT_TYPES`), read-only, under the same Throttle. The paper book then gives every
selection in those markets executable prices, depth and resting-order fills at 60 and 15 minutes.

The rule, fixed now for that test:
1. At 60 and 15 minutes, take the gap between match odds' mid chances and the follower's mid chances.
2. Over 1 or 2 points, take the follower's best offered price towards match odds.
3. Close at the close, crossing the spread.

It is scored once 30 match days of these books are held.

## Data: a regular feed with broad coverage of our matches (6 Nov 2026)

The owner wants the most advanced set of football metrics, but only from data that is a regular, updated feed with
broad coverage of the matches we trade.

**API-Football's coverage of our Betfair matches**

**Source:** `football-research.yml` job `feed_coverage`, runs 42238710317 and 42239864493
(`research/open_close/football_feed_coverage.py`). The live record covered 4-6 Nov 2026: 301 match-odds markets,
GBP 28.2m matched.

| | Share of markets | Share of money matched |
|---|---|---|
| Linked to an API-Football fixture | 83.7% | 98.7% |
| The feed has events | 82.1% | 98.7% |
| The feed has line-ups | 72.4% | 98.1% |
| The feed has team statistics | 44.5% | 95.7% |
| The feed has player statistics | 41.9% | 95.6% |
| The feed has injuries | 14.6% | 85.9% |
| Expected goals in its team statistics (one finished fixture read a league, 103 leagues) | 35.9% | 93.5% |
| **History we held: the 22 main divisions** | **7.6%** | **3.6%** |

- On the Historic Data bundle (12,730 markets, 30 Jul - 30 Sep 2026), 87.6% link and 38.2% have team statistics.
- The Europa League and Champions League carried GBP 21.4m of the GBP 28.2m. Neither is among the 22.

**Done:**
- `sources/api_football_leagues.json` lists 361 leagues (339 beyond the 22): every league our markets linked into
  that the feed covers with team statistics or line-ups. They are ordered by money matched.
- `sources/api_football_history.py` fetches the 22 first, then the list in its order.
- `source-data.yml` now fetches this history every night (this season and last), within the plan's quota. It leaves
  1,500 of the day's 7,500 requests for the line-up collector. Before this, history was fetched only by hand.
- The estimate is about 4,400 requests a season, so a two-season backfill takes about two nights.

**Location-based metrics: our own models as a benchmark, not a feed**

**Source:** `reports/football_runs/event_models.json` (`football/event_models.py`).
- The data is the Wyscout public match events (Pappalardo et al. 2019, CC BY 4.0, which allows commercial use with
  attribution): 3,251,294 events from 1,941 matches, 2017/18 and 2018.
- It is one fixed release, not a feed, so it serves only as a yardstick for judging any paid feed with pitch
  positions.
- StatsBomb's open data is not used: its agreement forbids commercial use.

**xG,** each competition predicted by a model fitted on the other six (45,287 non-penalty shots):

| Model | Log loss | AUC |
|---|---|---|
| Base rate | 0.330 | - |
| Distance and angle | 0.287 | 0.756 |
| Our features (logistic regression) | 0.278 | 0.779 |
| Our features (gradient-boosted model) | 0.278 | 0.779 |

- Our features add body part, direct free kick, counter-attack, cross, through ball, set piece and rebound.
- The model is calibrated across deciles: predicted 0.381 against 0.378 scored in the top tenth.
- Penalties are scored at their own rate, 72.5% (of 658).

**At match level:**
- Our xG summed per side has a correlation of 0.51 with goals; shots alone have 0.32.
- xG difference has a correlation of 0.58 with goal difference.
- Expected threat (16 x 12 grid, value iteration) added per side has a correlation of 0.19 with goals.

**Next:**
1. The two-night backfill, then the lab rebuilt with the held history for every covered league.
2. Re-score the cup-tie signal and the EV rule with team and player features now available for cups and UEFA
   matches (the leagues with the money).
3. A paid feed with pitch positions only if its coverage of our matches matches API-Football's, and its metrics beat
   ours on the two targets.

## The history backfill, and cup ties with each club's form from the feed (6 Nov 2026)

**The backfill** (`source-data.yml` run 42241092940, API-Football history for the 22 divisions and the 361-league
list, the 2025 and 2026 seasons):
- 5,928 requests; 101,301 matches fetched.
- It stopped at the quota floor as designed, with 1,481 requests left for the line-up collector.
- 594 of 722 league-seasons done; the nightly fetch takes the rest.
- Held now: 127,107 matches complete (line-ups and events); 141,046 team-statistics rows, 56,206 of them with xG.

**The check** (`football-research.yml` job `cup_form_check`, run 42273275138,
`research/open_close/football_cup_form_check.py`; rules fixed before the run):
- Each club's mean over its last 10 matches (any competition) of shots-on-target difference, shots difference and
  xG difference, before the match.
- Added to the v2 rating and competition record.
- Fitted on 2025/26 (1 Aug 2025 - 31 Jul 2026), tested on the Historic Data bundle's matches from 1 Aug 2026.
- The first run (42271884840) was invalid: the form was joined to the wrong rows, and no test match had any. It is
  fixed and covered by a test.

| Group (test matches, share with form) | Rating-only: log loss / gap-move corr / closed at close (LTP) / a tick worse | Rating plus form: the same |
|---|---|---|
| Cup ties across divisions (480, 20%) | 0.885 / 0.224 / +3.8% (+0.6 to +7.1) / +0.1% | 0.897 / 0.219 / +3.5% (+0.3 to +7.0) / -0.1% |
| Continental ties (226, 85%) | 0.999 / 0.098 / +1.3% / -2.6% | 1.000 / 0.102 / +1.5% / -2.4% |
| League matches (7,790, 42%) | 1.016 / 0.114 / +1.3% (+0.6 to +2.2) / -1.7% | 1.014 / 0.134 / +1.6% (+0.9 to +2.6) / -1.3% |

(Held to the result, every group's interval spans zero for both models.)

**Read:**
- **Form from the feed adds nothing to the cup and continental signal.**
  - Cup ties: only 20% of the test ties (7.5% of the fitting ones) have form for both sides. The lower-division
    clubs that make a cup tie cross divisions are the ones the feed's statistics miss, so the feature is mostly
    empty where it matters.
  - Continental ties: 85% have form, and still no gain. The v2 rating already holds what recent shots and xG say
    about these clubs.
- **In league matches it helps a little.** The rating's gap to the early price points the way the price moves more
  strongly (0.114 to 0.134). At the traded prices the closing-price rule goes from +1.3% to +1.6%. A tick worse each
  end it still loses (-1.3%).
- **Nothing here clears the spread when crossing.** The leads stay as they were:
  - the cup-tie signal, and the double chance / draw no bet lag, both with resting orders on the recorded books;
  - the frozen EV paper trader (first scored run Tue 10 Nov).
- **The data work stands on its own.** The feed's history now covers the leagues that carry our money, and is kept
  current nightly once PR 268 is merged. Every later model on these matches can use it.

## Every strategy so far, and the bar a closing-line model must clear (8 Nov 2026)

The owner: "Evaluate all possible strategies. Any profitable so far? Any edge." Then: "improving our closing line
model ... a profitable, automated, trading solution".

**The real cost, measured at the recorded books** (`football-research.yml` job `paper_lines_scan`, run 42462237480,
`research/open_close/football_paper_lines_scan.py`):
- The paper book, 4-8 Nov 2026: 2,517 markets, 39,138 lines.
- Only tradable lines are counted: entry spread at most 3 ticks, a two-sided close (lay within 5% of back), price at
  most 20. Untradable books at the close (a 1.01 back against a 1,000 lay) otherwise turn a GBP1 lay into thousands
  of per cent: the unfiltered first run, 42462017662, is not usable.

**How much of the record a trader can use:**

| Market | Tradable share | Median spread | Median back depth |
|---|---|---|---|
| Match odds | 38% | 3 ticks | GBP 219 |
| Over/under 2.5 | 31% | 4 ticks | GBP 236 |
| Double chance | 6% | 7 ticks | GBP 80 |
| Draw no bet | 6% | 8 ticks | GBP 71 |

**The unconditional cost of a trade closed at the close (tradable lines, after 2% commission):**

| Entry | Back | Lay |
|---|---|---|
| Crossing the spread (2,939 lines each side) | -2.26% (-2.38 to -2.15) | -2.58% (-2.73 to -2.44) |
| Resting one tick inside (85-89% filled) | -1.54% (-1.89 to -1.20) | -2.32% (-2.73 to -1.95) |

- Every match day sits in the same range (-1.9% to -2.9% crossing).
- Resting saves under a point: its fills are adversely selected. They come mostly when the price is about to move
  through the order.
- **The bar:** a selection is worth trading only when its forecast move to the close beats about 2.3% crossing, or
  1.5-2.3% resting.

**Every strategy tested to date:**

| Strategy | Target 1: closing price | Target 2: held to the result | Verdict |
|---|---|---|---|
| EV rule (model move > 2% after costs), football-data snapshots | +2.3% (2024/25), +1.0% (2025/26), a tick off fair | loses (the bank fell 50-99% in simulation) | best lead; forward test from Tue 10 Nov |
| EV rule on Betfair's Aug-Sep 2026 traded prices | +3.2% at the traded price; +0.7% a tick worse each end (interval below zero) | - | edge about the size of the spread |
| Stacked move rule (strongest 5 a week, outside the top five) | +2.0% / +2.6% a tick off fair (2025/26, about 100 variants read) | - | in forward trial |
| Cup ties, cross-league rating | +3.8% at LTP; +0.1% a tick worse | +11%, interval -21% to +55% | lead, not tradable crossing |
| Continental ties, cross-league rating | +1.3%; -2.6% a tick worse | -13% | no |
| League matches, cross-league rating | +1.3%; -1.7% | -4% | no |
| Club form from the feed added (cups, UEFA, leagues) | no gain in cups or UEFA; +0.3 points in leagues | no gain | no |
| Massey rating | no gain on the price path | - | no |
| 656 model-free price rules (momentum, fade, price bands) | none confirmed on the second half | none | no |
| Double chance / draw no bet lag (match odds leads) | +3.3% on last traded prices; **-2.2% to -2.7% at the real books** | no | dead: stale prices |
| Every paper-book cell (46 tradable cells) | all below zero greened | one cell above zero held (over/under lay at 60 min, 92 lines), noise at 46 cells | no |

**Read:**
- **No strategy is profitable yet.**
- **The EV rule is the only lead whose edge is larger than zero after a realistic cost on two seasons.** Its forward
  test starts with the recorded books (first scored run Tue 10 Nov).
- **The binding constraint is cost, not signal.** The round trip is about 2.3%, and our best forecasts are worth 2-4%
  of price before it.

## Closing-line model: line-up news and the late move (8 Nov 2026)

**Source:** `football-research.yml` job `lineup_late_move`, run 42463318516
(`research/open_close/football_lineup_late_move.py`; rules fixed before the run).
- The first run (42462495893) stopped on fixtures whose line-ups tag both teams with one side; those are left out.

**Data:**
- Betfair match odds from the Historic Data bundle (12,437 markets, 30 Jul - 30 Sep 2026), at 24 h, 60 and 15 minutes
  before the off and at the close.
- 8,473 linked to an API-Football fixture; 3,190 have a line-up surprise and a full price path.
- The surprise: the confirmed eleven's goals plus-minus less the expected eleven's, home less away.
- Ratings were refitted monthly on earlier matches only: 813,148 stints, about 120,000 players rated.

**Does the surprise point the way the price moves?** (the price is the home side's log chance ratio)

| Move | Correlation with the surprise | Slope (95% interval) |
|---|---|---|
| Early: 24 h to 60 min | 0.069 | 0.094 (0.043 to 0.147) |
| **Late: 60 min to the close** | **0.099** | **0.100 (0.065 to 0.134)**; 0.103 given the early move |
| Last: 15 min to the close | 0.026 | - |

**Trades** (back the side the surprise favours, closed at the close):

| At | Surprise above | Bets | At the last traded prices | A tick worse each end |
|---|---|---|---|---|
| 60 min | 0.1 | 1,464 | +0.5% (0.0 to +0.9) | -2.2% |
| **60 min** | **0.2** | **557** | **+1.4% (+0.6 to +2.2); Aug +1.6%, Sep +1.2%** | -1.4% |
| 15 min | 0.1 | 1,464 | -0.4% | -3.0% |
| 15 min | 0.2 | 557 | -0.3% | -3.0% |

**Read:**
- **Line-up news is real signal the market prices late.** The surprise predicts the move from 60 minutes to the
  close, in both months, and beyond the early move. Part of it is already in the price by 60 minutes (the early
  slope), and it is gone by 15 minutes: the market absorbs the line-ups within the hour.
- **At the 60-minute mark it is too small for the spread.** +1.4% at traded prices, -1.4% paying a tick each way.
  The bar measured at the recorded books is about 2.3%.
- **The timing is the opportunity.** The line-ups come out about 60-75 minutes before the off. The 60-minute mark is
  already after part of the reaction. A trader acting within a minute or two of the release catches more of the move.
  The line-up collector records when each eleven is confirmed, and the feed records the books every minute near the
  off, so that move can be measured from now on.

**The forward trials:** the scheduled run of 8 Nov (42461905728) reports "no matches in the window yet" for all
three. The window opened Friday 6 Nov, and the lab only holds those matches once their football-data rows arrive.
The first scored run is Tuesday 10 Nov.

**The closing-line model, next:**
1. **Line-up timing:** measure the move from each confirmed eleven to the close at the recorded books, and the price
   available within 1-2 minutes of the release. Pre-register a line-up trader if the move clears the bar.
2. **Surprise as a feature:** add the expected-eleven and surprise features to the move model's late horizon (60
   minutes and nearer). The early horizon already has the expected eleven (team news).
3. **A spread-aware gate:** trade only where expected value beats each book's own round trip (spread and depth at
   that moment), not a flat tick.
4. **The recorded books as training data:** retrain the move model on recorded checkpoints, with book features
   (spread, depth imbalance, drift so far), as weeks of records build up.

**Line-up release at the recorded books** (`football-research.yml` job `lineup_release`, run 42464673010,
`research/open_close/football_lineup_release.py`):
- The stored line-up tables are only rebuilt at the end of a full football-trade.yml day, and the cancelled days had
  left them behind. They were rebuilt here from the collector's raw replies, in memory: 2,815 polls, 105 matches,
  90 with both elevens, 3-8 Nov.
- **API-Football has the elevens about 28 minutes before kick-off,** every match (10th-90th percentile 27.7-28.7
  minutes).
- That is half an hour after the official team sheets (about 60-75 minutes before kick-off), and after the market has
  priced them. The Historic Data read above shows the line-up move is spent by 15 minutes.
- At the books, 86 matches:
  - the surprise's correlation with the move from release to close is -0.03 (after entry: -0.01);
  - backing the favoured side at the release (median 2.9 minutes after it) and closing at the close: -2.5% (49 bets,
    12% right way) and -3.6% (13 bets);
  - small numbers, but no sign of a move left to take.

**Read:**
- The line-up signal is real (60 minutes to the close, both months), but **our feed brings the elevens too late to
  trade it.** A line-up trader needs the team sheets at release (about an hour before kick-off), from a faster
  source than API-Football.
- Until then, line-up news stays where the move model already has it: the expected eleven, known at the early price.

## Closing-line model on the recorded books, first read (8 Nov 2026)

**Source:** `football-research.yml` job `close_model_books`, run 42481445610
(`research/open_close/football_close_model_books.py`).

**Data and method:**
- 1,574 rows: every tradable match-odds and over/under 2.5 checkpoint (24 h, 6 h, 2 h, 60 min, 15 min) of 515
  markets, 4-8 Nov.
- Features: book only (spread, depth, imbalance, overround, drift so far).
- Target: the move of the mid chance to the close.
- LightGBM, walk-forward by match day: 937 rows scored, on 7-8 Nov.

**Results:**
- The forecast does not yet track the move: correlation 0.009, out-of-sample R2 -0.15. By checkpoint it ranges
  from 0.20 at 60 minutes to -0.25 at 6 hours, on a few hundred rows each.
- Trades closed at the close crossing, after commission:

| Entry rule | Trades | Return |
|---|---|---|
| Spread-aware gate (forecast beats the book's own round trip) | 109 | -2.35% (-3.35 to -1.42) |
| The older flat-tick gate | 472 | -2.70% (-3.18 to -2.23) |
| Every tradable line in those days | 1,874 | -2.59% (-2.70 to -2.48) |

**Read:**
- The spread-aware gate already does what it is for: it trades a quarter as often as the flat-tick gate and loses
  less.
- With five days and book features alone there is no forecast skill: these returns are the cost of the round trip,
  not an edge. That is expected. The book's own path carried nothing in the 656-rule scan either.
- The skill has to come from the fundamentals: our fair price, team news, the cross-league rating.
- **Next for the model:** join each recorded checkpoint to our model's fair price (the EV model's forecast, the lab
  features for the 22 divisions) and train on both.
- The scorer runs with every trials job (Tuesday and Friday, `football-trials.yml`), so the training set grows
  every week.

**Faster line-ups:**
- Sportmonks says its line-ups arrive 60-75 minutes before kick-off, with a confirmed-or-predicted flag; API-Football
  says 20-40 minutes, and we measured 28.
- These are vendor claims, with no independent timing test found.
- Sportmonks' free plan reportedly covers the Danish Superliga and the Scottish Premiership, both of which we
  record. That is enough to measure its real release times against the Betfair price move, at no cost, once the
  owner opens an account and adds its key as a repository secret.

**With our model's forecast joined** (`football-trials.yml` run 42483643138; the first try, 42481887157, stopped on a
selection-id type mismatch, now fixed with a test):
- The join runs, but has nothing to join yet: the lab holds 5 matches in 4-8 Nov, and none link to a recorded
  market.
- The lab takes its matches from football-data.co.uk's rows. The weekend's rows arrive after the matches (usually by
  Monday), so the Tuesday trials run is the first that can join them.
- Until then the model is the book-only one: 1,588 rows, correlation 0.010, the spread-aware gate -2.35% on 109
  trades, every line -2.59%.
- From Tuesday on, each trials run (Tuesday and Friday) adds the week's matches with the model's forecast.

## First forward scores at the recorded books (Tuesday 10 Nov 2026)

**Source:** `football-trials.yml` scheduled run 42769049818, matches of 6-9 Nov (the first window).

| Trial | Bets | Return | Notes |
|---|---|---|---|
| **EV rule** (pre-registered: resting entry, greened at the close) | 11 filled of 22 signals posted | **-2.9%** (95% -5.6% to +0.9%) | CLV -1.7%; paper bank GBP 1,000 to GBP 997.30; 45% right way |
| EV rule, crossing variant | 21 | -1.2% | CLV +0.1%; 52% right way |
| Stacked move rule | 8 | -3.7% | 50% right way |
| Stacked rule, resting | 6 | -7.0% | 33% right way |

- 314 forecasts, 29 signals; skipped: 11 unfilled by the deadline, 3 books too wide.
- **Adverse selection again:** of the EV rule's resting orders, the filled ones went the right way 45% of the time and
  the unfilled ones 60%. A resting order is filled mostly when the market is about to move through it.
- Eleven bets is noise. The gate needs 300 bets over 90 days, and nothing is decided before it.

**The closing-line model on the books, with our forecast joined:**
- 2,155 rows, 4-10 Nov; 321 rows carry the EV model's forecast (162 lab matches in the window).
- What is left of the model's forecast move does not yet track the move to the close: correlation -0.02 (321 rows).
- The walk-forward model: correlation 0.06 overall (0.10 at 60 minutes), out-of-sample R2 -0.10.

| Entry rule | Trades | Return |
|---|---|---|
| Spread-aware gate | 212 | -1.9% (-2.6 to -1.2) |
| Flat-tick gate | 680 | -2.5% |
| Every tradable line | 3,036 | -2.5% |

**Read:**
- No trial makes money in its first window. Nothing is decided at 6-21 bets.
- Two patterns repeat from the research:
  - **resting fills are adversely selected:** the crossing variant beat resting here;
  - **the spread-aware gate loses about a quarter less** than trading every line.
- The model's forecast and the recorded books are joined now. That link needs weeks of matches before it can say
  whether the forecast holds at real prices.

## Model review: feature importance and the first repairs (10 Nov 2026)

The owner's ask (10 Nov): improve the model that predicts the closing price; review every feature, its calculation
and its statistics. The full review and plan are in the PR description of this change. Two runs on this branch, both
read on Betfair's own early-to-close moves of 2025/26. Those seasons were read by earlier rules, so this is
**development evidence, not a holdout**; the holdout is the matches from 10 Nov 2026, which nothing here reads.

### What the features are worth (`football_feature_report`, run 42792047861)

- Expected-value model's arm (115 features), refitted on 82,735 same-book moves 2013/14-2024/25; tested on 9,436
  Betfair matches.
- Skill against "no move": home 5.2%, away 6.9%.

| Family | Gain share | Skill lost, shuffled (points) | Skill change, left out and refitted |
|---|---|---|---|
| Short form `fs_` (32) | 21.3% | 7.2 | -0.49 |
| Team windows `d_` (33) | 26.0% | 2.2 | -0.04 |
| `dis_open` (model vs opening price) | 10.1% | 2.1 (8.2 in the top five) | -1.39 |
| xG `x_` (28) | 12.6% | 1.7 (0.5 in lower leagues) | -0.49 |
| League label | 15.0% | 0.7 | - |
| `r_diff` (market rating) | 3.9% | 0.5 | +0.00 |
| Team news `tn_` (9) | 6.7% | 0.3 | -0.31 |
| Home advantage `ha_` (11) | 4.3% | 0.0 | +0.13 |

- `dis_open` is the most valuable single feature.
- The team windows are redundant once short form is in; the home-advantage columns add nothing.
- The margin's removal (review finding A4) is not a problem. Under the three methods, the mean drift of the chance by
  early-price band is smallest for the proportional split we use (bias score 0.00042; Shin 0.00052; power 0.00063).

### Each change against the current model (`football_review_arms`, run 42793342988)

- Paired by match day; the 95% interval is from 1,000 resamples of days.
- A change keeps its place only if its interval on Betfair excludes zero.

| Change | Features | Betfair skill | vs current | 95% interval | Pinnacle 2016-24 vs current | Keeps its place |
|---|---|---|---|---|---|---|
| Current model | 115 | 6.28% | - | - | - | - |
| All changes together | 137 | 8.29% | +2.01 | +1.57 to +2.45 | +1.54 | yes |
| Move memory (`mm_`) | 120 | 7.77% | +1.49 | +1.14 to +1.85 | +1.24 | yes |
| League effects, label kept (`lf_`) | 120 | 6.61% | +0.32 | +0.18 to +0.48 | +0.32 | yes |
| Kalman form replacing raw points/goal windows (`kf_`) | 105 | 6.44% | +0.16 | +0.05 to +0.25 | +0.03 | yes |
| Kalman form added | 121 | 6.43% | +0.15 | +0.04 to +0.25 | +0.05 | yes |
| League effects, label removed | 120 | 6.43% | +0.15 | -0.04 to +0.36 | +0.23 | no |
| Early price added | 117 | 6.37% | +0.09 | -0.03 to +0.21 | +0.04 | no |
| Shrunk xG and Massey ratings | 119 | 6.35% | +0.07 | -0.04 to +0.17 | -0.06 | no |
| Early price + logit target | 117 | 6.29% | +0.00 | -0.16 to +0.18 | +0.22 | no |
| Logit target | 115 | 6.25% | -0.03 | -0.15 to +0.09 | +0.19 | no |
| League label removed | 115 | 5.89% | -0.39 | -0.54 to -0.25 | -0.21 | no (worse) |

What this says:

- **Move memory is the large gain.** Next check before it is trusted: split the side's own record from the
  price-band record, and cost the trades at real prices. The band part could be reading how the margin sits in the
  normalised chance rather than a move that can be traded.
- **The Kalman form can replace the raw window ladder.** It does so with 10 fewer columns and no loss.
- **Three of the review's findings are not supported on Betfair moves:**
  - A4: margin removal;
  - A5: a logit target or the price level as a feature;
  - A1: shrinking the xG and Massey ratings. The fault is real in the code (a test shows a side with two matches rated
    four goals above average), but the fix adds nothing measurable to this model.
- Nothing here changes the frozen models or the paper trials. Any new model is frozen and pre-registered before it is
  scored on the forward data.

### Move memory split, and the leading arms at Betfair's prices (run 42814920136)

**Move memory, split into its two parts.**

| Arm | Betfair vs current | 95% interval | Pinnacle 2016-24 vs current |
|---|---|---|---|
| Move memory, both parts | +1.49 | +1.14 to +1.85 | +1.24 |
| The side's own record (`mm_team_*`) | +0.85 | +0.52 to +1.20 | +1.21 |
| The price band's record (`mm_band_*`) | +0.83 | +0.68 to +0.96 | +0.05 |

- **The side's own record holds on both books:** a side whose price kept shortening (or drifting) late keeps doing so.
- **The price band's record helps on Betfair only, not on Pinnacle.** That points to something particular to Betfair's
  snapshot prices, such as how their margin sits in the normalised chance, rather than to the price discovery the model
  is for. It stays out until it is tested at the recorded books.

**Costed on Betfair 2025/26.** Back early and lay at the close (or the reverse), takeable books only, 2% commission.

| Arm | Threshold | Bets | A tick off fair | 90% interval | Symmetric book | Right way |
|---|---|---|---|---|---|---|
| Current model | 0.03 | 2,496 | -0.46% | -0.95% to +0.04% | +1.07% | 68.7% |
| Current model | 0.05 | 544 | +1.59% | +0.44% to +2.69% | +4.03% | 76.3% |
| Move memory | 0.03 | 3,404 | -0.93% | -1.36% to -0.52% | +0.59% | 67.4% |
| Move memory | 0.05 | 1,026 | +0.25% | -0.57% to +1.08% | +2.48% | 72.6% |
| Side's record only | 0.05 | 847 | +0.34% | -0.62% to +1.22% | +2.46% | 72.7% |
| Band's record only | 0.05 | 778 | +0.54% | -0.39% to +1.48% | +3.13% | 73.9% |
| All changes | 0.03 | 3,562 | -0.74% | -1.15% to -0.33% | +0.76% | 68.1% |
| All changes | 0.05 | 1,105 | +0.35% | -0.46% to +1.15% | +3.56% | 73.4% |

What it says:

- **More skill has not yet bought a better return per bet.** The new arms forecast larger moves, so more matches clear
  a fixed threshold (1,105 bets against 544 at 0.05), and the extra bets are weaker. A fixed threshold is therefore not
  a fair comparison between arms. The next read ranks each arm's forecasts and costs the same number of bets for every
  arm.
- **Treat these returns as an upper bound.** They come from football-data's two Betfair snapshots, and those were
  kinder than the recorded books: the round trip measured at the recorded books is about 2.3%, and the forward EV rule
  is -2.9% so far on 11 fills.
- **Kept for the candidate model:** the side's own move record, the league effects with the label kept, and the Kalman
  form in place of the raw window ladder. The price band's record waits for the recorded books.

## The football data warehouse, and what the 2026 Betfair files show (11 Nov 2026)

The owner, 11 Nov: database the 2026 football data in a structure fit for leading analysis, plan the metrics, use it in modelling, and architect the end to end for two aims: the betting model and analytics for clubs. The design, the tables, the metric catalogue, the licensing position and the roadmap are in `docs/football_data_platform.md`; every table and column is in `docs/football_data_dictionary.md`. This section is the evidence. Nothing here trades; `FOOTBALL_LIVE` is untouched.

**What was built** (`football/warehouse/`, run [43112672668](https://github.com/tomwilson41986/ashcroft/actions/runs/43112672668)). The owner's 2026 Betfair Historic Data download as tables in the capture bucket: 165,734 raw market files (bronze), every published price with the market's state and clock (26,486,634 price updates: silver), and analysis tables on top (gold): matches, a checkpoint grid, implied goals, price-path features, the move to the close, inferred goals, the match minute by minute, market-implied team ratings, the link to API-Football, and club tables. 25 tables, Parquet on S3, DuckDB over them, idempotent builds.

**Checks.**

| Check | Result | Source |
|---|---|---|
| Files in against files stored | 165,734 in, 0 unreadable, 0 superseded; every file's SHA-256 equals the download's | quality report; review round one |
| Independent recount of silver | a second parser over all 165,734 files: 19,294,729 lines, 3,922,641 runners, 26,486,634 price updates, 0 differences | review round one |
| Keys | market, event and every table's key unique; every row's market exists | quality report |
| Quality report | 50 checks, 0 failed | `python -m football.warehouse check` |
| Idempotent | the bundle reads "already ingested"; a second build skips every partition whose inputs and code are unchanged | ingest and build reports |
| Date range | kick-offs 2025-03-22 to 2026-11-05; 55,015 matches, 52,635 in play, 53,530 with a result, 1,467 void | facts |
| Nulls in keys | none (required columns are checked at write); 5,641 matches have no country code (cups, internationals) | contracts; facts |
| Link to API-Football | 50,823 of 55,015 matches (92.4%); result agrees 50,380 of 50,386; over/under 50,383 of 50,387 | link report |
| Local build against the bucket's | the same files built on another machine: every number of the model, the efficiency study and the facts identical (0 differences; and at an earlier state of the code, run 43104131683) | run 43112672668 against the local build |
| Tests | 175 pass; run on every pull request (`football-tests.yml`) | pytest |
| Review | two rounds, seven independent reviewers, every defect reproduced before its fix | `docs/football_data_platform.md` section 8 |

**Is the closing price right?** (`football_bf_efficiency.py`: 47,088 matches with a fresh close.)

| Selection | Rows | Mean closing chance | Won | Back at the close, return | se |
|---|---|---|---|---|---|
| away | 42,931 | 0.3143 | 0.3137 | -0.95% | 1.01 |
| draw | 42,931 | 0.2481 | 0.2503 | +0.88% | 0.88 |
| home | 42,931 | 0.4376 | 0.4360 | -0.51% | 0.74 |
| over | 34,095 | 0.5309 | 0.5290 | -0.57% | 0.54 |
| under | 34,095 | 0.4691 | 0.4710 | +0.59% | 0.66 |

Slope of results on closing log odds 0.992 (se 0.009, clustered by match); every selection backed at its closing last traded price returns -0.12% (se 0.21) before commission.

**Can the move to the close be forecast from Betfair's own prices?** (`football_bf_close_model.py`.) One row a match-odds runner a checkpoint (360, 120, 60 and 15 minutes before the scheduled kick-off); the target is the move of its chance to the close, in log odds; features are what was known at the checkpoint; ridge and LightGBM, walk-forward by month (2026-04 to 2026-10 forecast from earlier matches only); scored against "no move" on 140,949 reliable rows over 214 match days, intervals from resampled days.

| Features | Skill against no move | 95% interval | Added to the level features |
|---|---|---|---|
| Level only (price, book, activity, time) | 0.81% | 0.54 to 1.11 | - |
| + price path (37) | 2.04% | 1.58 to 2.50 | +1.22 (+0.84 to +1.60) |
| + implied goals and cross-market (9) | 2.05% | 1.67 to 2.44 | +1.23 (+0.99 to +1.49) |
| + market ratings against the price (26) | 2.16% | 1.74 to 2.59 | +1.35 (+1.04 to +1.67) |
| + move memory (6) | 1.16% | 0.85 to 1.49 | +0.35 (+0.17 to +0.52) |
| **All families** | **3.47%** | **2.96 to 4.00** | +2.66 (+2.23 to +3.14) |

Where the skill is, by how much the runner had traded by the checkpoint:

| Price updates by the checkpoint | Rows | Skill | 95% interval |
|---|---|---|---|
| under 20 | 66,326 | 3.84% | 3.23 to 4.50 |
| 20-59 | 48,085 | 3.42% | 2.42 to 4.37 |
| 60-149 | 18,860 | 2.14% | 0.82 to 3.55 |
| 150+ | 7,678 | -1.40% | -3.52 to 0.66 |
| The same model fitted on rows with 60+ updates alone | 26,538 | 0.57% | -0.75 to 1.80 |

By checkpoint: T-360 3.25% (2.44 to 4.13); T-120 3.54% (2.76 to 4.37); T-60 3.74% (2.74 to 4.68); T-15 3.52% (2.20 to 4.81).
By runner: away 3.45% (2.71 to 4.16); draw 7.66% (6.60 to 8.76); home 2.00% (1.40 to 2.62).
Large moves: 195 rows move more than 1 in log odds and carry 15.3% of the sum of squares; without them the skill is 3.50% (3.00 to 4.02).
Rows whose schedule was not yet set at the checkpoint (kept out of the headline): 1,665, skill -0.95% (-5.05 to 2.87).

Trades at last traded prices (an upper bound: a last traded price is not a quote), a unit staked a bet: back at the checkpoint and lay at the close where the forecast says the chance rises, the reverse where it falls; net of a 2.3% round trip and 2% commission; forecasts of at least 0.05. The move captured is in log price; the cash column is what the hedged trades won over the money they put at risk (a back's stake; a lay's liability):

| Price updates by the checkpoint | Bets | Backs / lays | Move captured, log price x 100 (90% interval) | Cash on the money at risk (90% interval) | Right way |
|---|---|---|---|---|---|
| under 20 | 8,512 | 2,874 / 5,638 | +3.54 (+3.12 to +3.98) | +0.87% (+0.60 to +1.15) | 61.7% |
| 20-59 | 2,731 | 965 / 1,766 | +2.80 (+2.18 to +3.39) | +0.39% (+0.27 to +0.51) | 62.2% |
| 60-149 | 643 | 223 / 420 | +2.23 (+0.87 to +3.67) | +0.20% (+0.01 to +0.38) | 59.9% |
| 150+ | 228 | 82 / 146 | -0.65 (-2.03 to +0.78) | -0.11% (-0.28 to +0.04) | 49.6% |
| All | 12,114 | 4,144 / 7,970 | +3.22 (+2.90 to +3.57) | +0.66% (+0.48 to +0.85) | 61.5% |
| Busy-rows model, 60+ updates | 944 | 415 / 529 | +0.47 (-0.55 to +1.46) | +0.00% (-0.13 to +0.13) | 55.5% |

Median price laid: 5.6; cash a unit staked +3.37%.

Gain share in the last fold by family: level 11%, path 43%, implied 15%, rating 23%, memory 8%; leading features: `imp_rho` 7.6%, `path_last_dx` 7.6%, `cp_min` 3.3%, `cp_book_sum` 3.0%, `path_x` 2.7%, `rate_mk_p_draw` 2.6%, `path_jump_abs_2h` 2.3%, `path_ret_2h` 2.1%.

**The other reads.**

| Read | Result | Where |
|---|---|---|
| Market-implied ratings, even months, forecasts of the closing rate ratio | R2 0.64 over 25,234 matches; 0.82 with 5 to 14 earlier matches; 0.84 with 15 or more; 0.76 across countries (765) | local; `gold_rating.py` |
| Goals inferred from prices, even months, usable matches | exact score 94.4% of 2,681 (API-Football events), 94.1% of 4,201 (football-data.co.uk); across every linked league 92.9% of 38,758 | local; link report |
| In-play chances against results | minute 15: 0.4443 read, 0.4422 won; minute 75: 0.4300 read, 0.4289 won; minute 105: 0.3845 read, 0.3859 won (home) | facts |
| A team's later points | go with the market's expectation so far (0.47) more than with its points so far (0.36); weights in one regression 0.63 and 0.01 (1,436 teams) | facts |
| Performance and luck against the price | do not persist: first half of a team's matches against the second +0.01 and +0.01 | facts |

What it says:

- **The closing price is a sound target.** Its chances are the results' rates to within a quarter of a point on 42,928 matches, with no favourite-longshot slope. It agrees with the largest published study of Betfair football (Whelan 2026, 200,622 matches).
- **The move can be forecast a little, and so far only where it cannot be traded.** Skill against "no move" is 3.47% (2.96 to 4.00); on rows with 150 or more price updates it is -1.40% (-3.52 to 0.66), and a model fitted on busy rows alone scores 0.57% (-0.75 to 1.80). In a thin market the last traded price is a noisy reading, and most of what is forecast is that noise correcting.
- **In cash the upper bound is small.** At the 0.05 threshold the trades capture +3.22 in log price x 100 but win +0.66% of the money at risk (+0.48 to +0.85): 7,970 of 12,114 are lays at a median price of 5.6. And these are last traded prices, not quotes.
- **Market-implied ratings are the most useful new feature family** (largest addition to the level features) and give every team in the world a strength on one scale within a pool; they are the base of the club tables.
- **For clubs:** the price is the best single summary of a side; results against it are mostly how the matches fell, not form. The tables say how good (strength, from one solve) and how a run of matches went (performance, luck), and do not claim to forecast beyond the price. The change in a club's rating over time was withdrawn after review: on one year it measured the scale being learned.
- **Next, in order:** the back years (2016 to 2025) as the download completes; the same model at quotes on our recorded books; maker-side execution; division-level club tables from the link. Before any club report is sold: Betfair's and API-Football's terms on commercial use (the platform document, section 12).
- **Evidence standard:** one year of data, development evidence. Nothing is frozen or pre-registered from it. The ledger holds the reads (`football-bf-efficiency-1111`, `football-bf-close-model-1111`, `football-market-ratings-1111`, `football-goal-inference-1111`), written after their runs because the ledger's rule reached this branch at the merge.

## Two trading targets: the trade-out at the Betfair SP, and win bets (12 Nov 2026)

The owner, 12 Nov: a quantitative trading model for football with two targets, an early back laid off at the BFSP, and win bets. Both were registered in the ledger before the run (`football-tradeout-bsp-1112`, `football-win-bets-1112`) and are read here as registered. `research/open_close/football_trade_model.py` on the 2026 warehouse, run [43167168711](https://github.com/tomwilson41986/ashcroft/actions/runs/43167168711); 212,721 match-odds rows with a fresh checkpoint book and a known schedule; walk-forward by month, 2026-04 to 2026-10; returns a unit staked, 90% intervals from resampled match days; 1.15% charged on the entry (a last traded price is not a quote), 2% commission on a win; 329 football trials counted for the deflated Sharpe. Nothing trades.

**Target 1: back early, lay at the SP.** Betfair reconciles an SP on few football markets: 20,635 of the 212,721 rows have one (11,797 in the test months, 1,054 matches, the top liquidity tier). The hedged result is price / SP - 1 whatever the match does.

| Backs, closed at the SP | Bets | Return a unit staked (90%) | Share that gained |
|---|---|---|---|
| Every row, no model | 11,797 | -1.74% (-1.94 to -1.54) | 35% |
| Forecast move at least 0.03 | 441 | -0.54% (-1.02 to +0.02) | 33% |
| Forecast move at least 0.05 | 88 | -0.94% (-1.81 to -0.20) | 32% |
| Forecast move at least 0.08 | 12 | too few to read | - |

The same rule closed at the last traded price before the off (full 2.3% round trip), every row:

| Backs, closed at the last traded price | Bets | Return a unit staked (90%) | Share that gained |
|---|---|---|---|
| Every row, no model | 140,949 | -2.33% (-2.40 to -2.25) | 30% |
| Forecast move at least 0.03 | 10,622 | +1.83% (+1.09 to +2.65) | 43% |
| Forecast move at least 0.05 | 3,751 | +6.37% (+4.26 to +8.64) | 51% |
| Forecast move at least 0.08 | 1,105 | +16.60% (+10.30 to +24.08) | 55% |
| ... at 0.05, 150+ price updates by the checkpoint | 82 | -1.78% (-2.38 to -1.21) | 21% |
| ... at 0.05, 20-59 price updates by the checkpoint | 936 | +1.91% (+1.03 to +2.83) | 48% |
| ... at 0.05, 60-149 price updates by the checkpoint | 233 | +0.44% (-0.78 to +1.62) | 43% |
| ... at 0.05, under 20 price updates by the checkpoint | 2,500 | +8.87% (+5.73 to +12.25) | 54% |

**Target 2: win bets.** A model of the result started from the market's own chance. Log loss on 149,376 rows: model 0.56898, market 0.56825, model less market +0.00072 (95% +0.00038 to +0.00107): the model is worse than the price it started from.

| Backs left to the result (price 20 or less) | Bets | Return a unit staked (90%) | Share that won |
|---|---|---|---|
| Every row, no model | 147,861 | -2.96% (-3.54 to -2.33) | 34% |
| Model edge at least 0.02 | 34,360 | -2.17% (-4.17 to -0.15) | 29% |
| Model edge at least 0.05 | 17,983 | -3.82% (-6.69 to -0.94) | 26% |
| Model edge at least 0.1 | 6,397 | -6.45% (-12.41 to -0.40) | 23% |
| ... at 0.05, away | 4,647 | -6.92% (-14.98 to +0.69) | 22% |
| ... at 0.05, draw | 10,353 | -1.65% (-5.69 to +2.89) | 25% |
| ... at 0.05, home | 2,983 | -6.55% (-12.65 to -0.35) | 36% |

What it says:

- **Neither target passes its registered reading.** Trade-out at the SP, headline (0.05): -0.94% (-1.81 to -0.20) on 88 bets, deflated Sharpe 0.0. Win bets, headline (0.05): -3.82% (-6.69 to -0.94) on 17,983 bets, deflated Sharpe 1.6e-05.
- **The forecast does pick better backs than no model, but not profitable ones where the exit is real.** At the SP the selected backs lose less than every row (-1.74%), and still lose. The SP exists only in busy markets, which is where the closing-price model has no skill.
- **The large returns at the last traded price are not tradable.** They sit in runners with under 20 price updates, where the close is a stale print and no SP exists; on rows with 150 or more updates the same rule loses. This is the thin-market artefact the platform document describes, now measured in cash.
- **Win bets: the features add nothing to the price.** The model's log loss is worse than the market's and its selected bets lose more than backing everything. The closing price is efficient (section above), and one year of price-derived features does not beat it on results.
- **Where an edge could still be:** the entry, not the exit. A back needs to be taken at a real quote before the market has moved (our recorded books, maker-side orders), with information the price lacks (team news timing, the back years for the ratings). The SP is a fair exit; it is not a source of edge.
- **Decision:** development evidence, no trader reads it, nothing frozen. The script stays in the warehouse job so both targets are re-read as the back years arrive (each a new ledger line).

## Strategy scan: 25 model-free rules on the 2026 files (12 Nov 2026)

Registered as `football-strategy-scan-1112` before the run; `research/open_close/football_strategy_scan.py`; output
`reports/football_runs/strategy_scan_1112.json` (local build of the 2026 warehouse). The full table and the ranked
candidates are in `reports/football_strategy_candidates.md`.

- **No lead** by the registered reading (both halves of the year the same sign, the even months' 90% interval above
  zero one tick worse than the last trade). 25 cells, 0 leads.
- The in-play leader is priced a little long at the last traded price (half time, chance 0.85-0.95: +1.16%
  (+0.20 to +2.18) on 2,865 bets; minutes 75-90: +0.33% (+0.00 to +0.68) on 30,420) and the edge is gone one tick
  worse (-0.80% (-1.30 to -0.31), even months). A maker's edge at most; it needs in-play books, which are not recorded.
- Backers of pre-match drifters (out by 0.10 in log odds from T-360 to T-60) lost 8.83% (-14.36 to -2.81) on 2,539
  bets, in both halves. The lay was not a registered cell and the literature points the other way: a test on the
  back years decides it.
- Four ideas went to `desk/backlog/football.jsonl`, each needing its own registered test. Nothing trades.


## Is the closing-price model's skill print noise? (12 Nov 2026)

Registered as `football-robust-close-1112` before the run; `research/open_close/football_bf_robust_close.py`; output
`reports/football_runs/robust_close_1112.json` (local build of the 2026 warehouse). The robust close is the median
of a runner's last prints (up to 5, in the 10 minutes before the off, at least 3). 99,791 rows have
one; 56,908 reliable rows do not and are left out. Skill against "no move", 95% interval:

| Score | Every row (99,791) | Busy rows, 150+ updates (7,166) |
|---|---|---|
| The model as it is, against the last print | +2.93% (+2.35 to +3.53) | -1.18% (-3.28 to +0.87) |
| The same forecasts, against the robust close | +2.65% (+2.06 to +3.28) | -1.22% (-3.45 to +0.89) |
| Trained on the robust close, against it | +2.42% (+1.92 to +2.97) | -0.35% (-2.34 to +1.56) |

- **Not print noise.** Against the de-noised close the skill keeps most of its size.
- **Still not tradable.** On busy runners it is zero against either close. By the registered reading the skill sits
  in thin runners.
- No model variant follows. The next reads are at quotes (the recorded books) and on the back years.


## The 24 Nov feature batch: eight new blocks (24 Nov 2026)

Registered as `football-feature-batch-1124` before the run; `research/open_close/football_feature_batch.py`; run
45345511629; output `reports/football_runs/feature_batch_1124.json`. The base is the expected-value arm plus the three
blocks kept on 10 Nov (131 features; skill on Betfair's moves 8.22%).
9,677 Betfair matches of 2025/26, fitted on 82,735 earlier moves; Pinnacle
walk-forward on 60,805 rows. Change in skill against the base, points, 95% interval by match day:

| Block | Features | Betfair skill | Betfair vs base | Pinnacle vs base | Keeps its place |
|---|---|---|---|---|---|
| Market xG / xGA / xGD / xPts as form (`mkt_xg`) | 8 | 8.31% | +0.10 (-0.00 to +0.20) | +0.04 (-0.04 to +0.12) | no |
| Time-decayed form (`decay_form`) | 10 | 8.30% | +0.08 (-0.03 to +0.20) | +0.12 (+0.05 to +0.19) | no |
| Record against better and worse sides (`sos_split`) | 4 | 8.17% | -0.05 (-0.13 to +0.03) | +0.00 (-0.05 to +0.06) | no |
| Team home and away effect (`venue_fx`) | 3 | 8.27% | +0.05 (-0.03 to +0.12) | +0.07 (+0.01 to +0.13) | no |
| Form normalised within the league's round (`norm_rank`) | 6 | 8.32% | +0.10 (+0.03 to +0.17) | -0.04 (-0.10 to +0.02) | yes |
| Style and style matchups (`style`) | 9 | 8.59% | +0.37 (+0.20 to +0.56) | +0.42 (+0.31 to +0.53) | yes |
| Referee record (`referee`) | 3 | 8.25% | +0.03 (-0.05 to +0.10) | +0.09 (+0.03 to +0.14) | no |
| Scoreline simulation against the open (`sim`) | 4 | 8.61% | +0.40 (+0.26 to +0.56) | +0.36 (+0.27 to +0.44) | yes |
| All eight together (`all_new`) | 47 | 9.14% | +0.92 (+0.68 to +1.20) | +0.86 (+0.72 to +1.00) | yes |

- **Three blocks keep their place**: the scoreline simulation, style and style matchups, and form normalised within
  the round. The first two are confirmed on Pinnacle; the normalised form is not (its Pinnacle change is below zero),
  so it is the weakest of the three. With nine arms about 0.2 false keeps are expected.
- **All eight together lift the skill from 8.22% to 9.14%.**
- **It is still not a trading edge.** Costed a tick off fair, 2% commission, on the 2025/26 prices: the base at a 0.03
  forecast move -0.83% (-1.26 to -0.42) on 3,604 bets; with all eight -0.50% (-0.93 to -0.10) on 3,672 bets. At 0.05: +0.38% (-0.37 to +1.14) on 1,076 bets against
  +0.67% (-0.14 to +1.42) on 1,111 bets. The intervals at 0.05 span zero.
- Development evidence: every season here was read by earlier rules. No frozen model changes; the kept blocks are
  candidates for the next frozen model.


## Match simulator and formation matchups (24 Nov 2026)

Registered as `football-tactics-batch-1124` before the run; `football_feature_batch.py --batch tactics`; run
45359783497 (the same arms as run 45358679271, re-run to add each feature's coverage; the scores agree to 0.02
points); output `reports/football_runs/tactics_batch_1124.json`. Base: the model with `sim` and `style` added
(skill on Betfair's moves 8.98%).

| Block | Betfair vs base | Pinnacle vs base | Keeps its place |
|---|---|---|---|
| Formation matchups (`formation`) | -0.02 (-0.10 to +0.07) | +0.03 (-0.01 to +0.06) | no |
| Match simulator with game states (`match_sim`) | -0.03 (-0.10 to +0.05) | +0.02 (-0.02 to +0.05) | no |
| Both together (`all_new`) | -0.05 (-0.13 to +0.03) | +0.02 (-0.02 to +0.06) | no |

- **Neither block keeps its place.** Both are zero on both books.
- **Not for want of data in the test.** From 2025 the simulator has a value on 100% of rows and the
  formation block on 84%. In the seasons the models are fitted on, 42% and
  35% (line-ups and events start in 2020), so a model with more history could weigh them
  differently; as built, they add nothing.
- Reading: the score-state effect is real in football, but the closing price already carries it; the coarse
  shape (back three, four or five) carries no information the price lacks.


## Betfair handicap and goals prices, handicap line moves, book counts (24 Nov 2026)

Registered as `football-fd-lines-1124` before the run; run 45371459928; output `reports/football_runs/fd_lines_1124.json`.
Base: the model with `sim` and `style` (Betfair skill 8.98%).

- **`fd_lines` does not keep its place.** Betfair -0.04 (-0.12 to +0.04); Pinnacle +0.06 (-0.00 to +0.13).
- Coverage (fitted seasons / from 2025): fl_bfe_ah_gap 7% / 79%; fl_bfe_ou_gap 8% / 93%; fl_n_books 100% / 100%; fl_n_ah 50% / 0%; fl_line_move_diff 49% / 100%; fl_ah_price_move_diff 49% / 100%; fl_line_moved_share 49% / 100%. Betfair's own handicap and goals prices are in football-data's files
  only in recent seasons (under 10% of the fitted rows), so those two features were learnt from little; the line-move
  and book-count features cover every season and add nothing.

## Sportmonks xG on Betfair's own moves, walk-forward by month (24 Nov 2026)

Registered as `football-sportmonks-xg-1124-monthly` before the run. Source: football-research.yml run 45383917388,
`reports/football_runs/sportmonks_xg_monthly_1124.json`. Development evidence.

- Rows: 17,268 Betfair early-to-close moves (home and away), August 2024 to November 2026. Tested: 13,578 rows over
  22 months (January 2025 to November 2026; no June 2026 rows), 481 match days.
- Coverage of the 12 `sx_` features on the tested rows: 83% (xG measures) to 90% (dangerous attacks, box shots, passes).

| Arm | Features | Skill vs no move | vs base (points) | 95% interval |
|---|---|---|---|---|
| base | 144 | 15.19% | - | - |
| sm_xg | 156 | 15.40% | +0.21 | +0.002 to +0.40 |

Costed a tick off fair (return a unit staked, 90% interval):

| Threshold | base bets | base return | sm_xg bets | sm_xg return |
|---|---|---|---|---|
| 0.03 | 10,033 | -1.40% (-1.64 to -1.15) | 9,771 | -1.33% (-1.56 to -1.05) |
| 0.05 | 5,568 | -1.32% (-1.64 to -0.97) | 5,296 | -1.23% (-1.60 to -0.86) |

Reading: `sm_xg` keeps its place by the registered rule, with the lower bound only just above zero. It is a
candidate, not a pass, because these Betfair rows also tested earlier rules. Both arms lose when costed a tick off fair.
The xG narrows that loss by about 0.1 point. On this evidence the data adds a little skill but does not by itself
earn the subscription (EUR1,159 a month, `football/cost_base.json`).

## Sportmonks predictions on Betfair's own moves, walk-forward by month (24 Nov 2026)

Registered as `football-sportmonks-pred-1124-monthly` before the run. Source: football-research.yml run 45387653032,
`reports/football_runs/sportmonks_pred_monthly_1124.json`. Same rows and design as the xG test above (13,578 tested
rows, 481 match days); the 5 `sp_` features are present on 90.6% of them.

| Arm | Features | Skill vs no move | vs base (points) | 95% interval |
|---|---|---|---|---|
| base | 144 | 15.19% | - | - |
| sm_pred | 149 | 15.52% | +0.33 | +0.03 to +0.61 |

Costed a tick off fair: at 0.03, 10,157 bets, -1.36% (base -1.40%); at 0.05, 5,641 bets, -1.15% (base -1.32%).

Reading: it keeps its place by the registered rule, but as an upper bound. Sportmonks' stored predictions carry no
timestamp, so some may have been made after the early price. The clean test is the nightly timestamped snapshots,
which began on 24 Nov. Costed, it still loses.

## The 2025 Betfair files in the warehouse (24 Nov 2026)

Source: football-research.yml run 45384655567 (job warehouse), `reports/football_runs/warehouse_2025_1124/`.
The 2025 bundle (`owner_drive_2025`) was ingested to bronze in run 45377346250; this run rebuilt gold after the
`gold_event` fix.

- Quality: PASS, 50 checks, 0 hard and 0 soft failures (`warehouse_quality.md`).
- Held now: 305,485 market files (0 unreadable), 101,522 events, 20 monthly partitions from April 2025 to November 2026.
  Five events carry placeholder kick-offs (1970, 2021, 2024, 2030, 2050) and sit outside those months.
- Markets: match odds 101,834, over/under 2.5 101,853, Asian handicap 101,798. Ticks: 47.5m (17.8m before the off).
- Events with a result: 99,082. A full closing 1X2: 98,341. Closing chances against results (78,830 matches with a fresh
  full book): home 43.7% vs 43.5%, draw 24.8% vs 24.9%, away 31.5% vs 31.7%.
- Linked to API-Football fixtures: 93,866 of 101,522 (92.5%); results agree on 93,107 of 93,127. Teams mapped: 75.9%.
- Move rows the closing-price model reads: 1,017,903, of which 388,203 are usable (fresh book, schedule known).

## European form on Betfair's own moves, walk-forward by month (24 Nov 2026)

Registered as `football-eu-form-1124-monthly` before the run. Source: football-research.yml run 45392434689,
`reports/football_runs/eu_form_monthly_1124.json`. Same rows and design as the two Sportmonks tests above.

| Arm | Features | Skill vs no move | vs base (points) | 95% interval |
|---|---|---|---|---|
| base | 144 | 15.19% | - | - |
| eu_form | 149 | 15.15% | -0.04 | -0.16 to +0.08 |

Costed a tick off fair: at 0.03, 10,046 bets, -1.39% (base -1.42%); at 0.05, 5,573 bets, -1.33% (base -1.36%).
The features are zero when a side played no European match, so the share of matches with European involvement is not
in the output.

Reading: null. European form is dropped from the base.

### The three tests together, for the Sportmonks decision (subscription EUR1,159 a month, first charge 8 Dec)

| Test | vs base (points) | 95% interval | Costed at 0.03 |
|---|---|---|---|
| xG and match statistics (sm_xg) | +0.21 | +0.002 to +0.40 | -1.33% |
| Predictions (sm_pred, an upper bound) | +0.33 | +0.03 to +0.61 | -1.36% |
| European form (eu_form) | -0.04 | -0.16 to +0.08 | -1.39% |

Two blocks add a little skill and one adds none; no arm makes money once costed. As a model input, Sportmonks has not
earned its cost on this evidence. The clean test of the predictions is the timestamped nightly snapshots.

## The Betfair-native model joined to the lab's features (24 Nov 2026)

Registered as `football-bf-lab-join-1124` before the run. Source: football-research.yml run 45401483958,
`reports/football_runs/bf_lab_join_1124.json`. Development evidence; last traded prices.

- Rows: 409,806 Betfair checkpoint rows (69,943 events). 76,110 rows (8,881 events) link to one of our canonical
  matches with the lab's features, outside football-data's collection day; 65,448 scored (241 match days, July 2025
  to October 2026). The lab's 161 columns are present on 94.6% of the joined rows.

| Arm | Features | Skill vs no move | vs bf (points) | 95% interval |
|---|---|---|---|---|
| bf | 87 | 1.10% (-0.62 to +2.56) | - | - |
| bf + lab | 248 | 0.75% | -0.36 | -1.30 to +0.57 |

By checkpoint (reported, not used to select): 360 minutes +0.82 (-0.11 to +1.83); 120 minutes +1.20 (+0.18 to
+2.14); 60 minutes -0.68 (-1.95 to +0.50); 15 minutes -9.73 (-12.15 to -7.43).

Reading:
- Not kept. The lab's raw columns do not improve the Betfair-native model overall.
- The 15-minute loss is overfitting: 161 extra columns on about 7,000 rows a role, against a move that is mostly noise.
- Two to six hours out the team features may help (+0.8 to +1.2 points).
- On these matches, our football-data leagues and the liquid ones, the Betfair-native model's own skill is only 1.1%,
  against 4.6% on every Betfair match. The big leagues' prices are already close to efficient; most of the
  forecastable move is in the smaller markets.
- Next: the lab's out-of-sample forecast as a single feature (stacking), read at 360 and 120 minutes, registered before
  it runs.

## Sportmonks feature batch 2: opposition-adjusted xG, finishing and luck, more statistics (24 Nov 2026)

Registered as `football-sm-feat2-1124` before the run. Source: football-research.yml run 45401499736,
`reports/football_runs/sm_feat2_monthly_1124.json`. Betfair's own moves, walk-forward by month; 13,578 tested rows,
481 match days. The base now carries sm_xg and sm_pred: 15.71% skill against no move (15.19% without them).

| Arm | Features | vs base (points) | 95% interval | Coverage | Costed at 0.03 |
|---|---|---|---|---|---|
| sm_adj (xG against what each opponent usually allows) | 4 | -0.05 | -0.17 to +0.08 | 83% | -1.27% |
| sm_luck (finishing, shot quality, goalkeeping, luck, shrunk) | 5 | -0.01 | -0.14 to +0.12 | 83% | -1.26% |
| sm_style2 (shots on target, saves, crosses, tackles, duels, long passes, corners) | 8 | -0.06 | -0.18 to +0.08 | 83-90% | -1.29% |
| all three | 17 | -0.01 | -0.17 to +0.15 | | -1.28% |

The base costed at 0.03 returns -1.25%.

Reading: null on every arm, so none joins the base. The market's move to the close already reflects what these
transformations of the same match data carry. The Sportmonks value is in the raw xG form (sm_xg) and its prediction
(sm_pred), not in further transformations of them.

## The most accurate win probability, scored on results (24 Nov 2026)

The owner, 24 Nov: the target is the most accurate win probability for each team, then trading around it.
Registered as `football-win-prob-1124` before the run. Source: football-research.yml run 45405707003,
`reports/football_runs/win_prob_1124.json`. Every warehouse match with a result and a fresh book at the checkpoint:
69,027 events; 113,570 scored event-checkpoints over 488 match days (July 2025 to October 2026).

Log loss against the result (lower is better). The change is against Betfair's price at the same checkpoint, paired by day:

| Forecast | Log loss | Saved a match | 95% interval |
|---|---|---|---|
| Betfair's price at the checkpoint | 0.97198 | - | - |
| Recalibrated price | 0.97203 | -0.00005 | -0.00019 to +0.00008 |
| **Price plus the move model's forecast** | **0.97181** | **+0.00016** | **+0.00005 to +0.00028** |
| Benter (LightGBM on the result, from the price) | 0.97438 | -0.00241 | -0.00312 to -0.00173 |
| Betfair's close, the same matches (the ceiling) | 0.96961 | +0.00237 | +0.00176 to +0.00298 |

The price plus the move model's forecast, by checkpoint (saved a match): 360 minutes +0.00006 (-0.00017 to +0.00029);
120 +0.00027 (+0.00004 to +0.00052); 60 +0.00021 (-0.00002 to +0.00044); 15 +0.00015 (+0.00003 to +0.00027).

Reading:
- Only one forecast beats the price you can bet at: the price corrected by the move model. It wins about 7% of what
  the close knows over the checkpoint price.
- Betfair's normalised prices carry no favourite-longshot bias to remove.
- A correction learned from results directly overfits: a year and a half of results is too noisy for 87 features.
- So the win-probability model is "Betfair's price, moved by the forecast of where it closes". It gets better as the
  move model gets better, and with more seasons of Betfair data (the 2016-2024 bundles).

## More Betfair price-file features for the move model (24 Nov 2026)

Registered as `football-bf-features2-1124`. Source: run 45402661206, `reports/football_runs/bf_features2_1124.json`.
338,781 scored rows, 518 days; the model with every family reads 4.60% skill on the move (4.21 to 5.00).

| Family added | Coverage | vs full (points) | 95% interval |
|---|---|---|---|
| over 2.5 runner's path | 91% | -0.01 | -0.05 to +0.03 |
| **implied changes into the checkpoint** | 88% | **+0.12** | **+0.07 to +0.18** |
| trading pace | 96% | +0.01 | -0.02 to +0.04 |
| all three | | +0.09 | +0.02 to +0.16 |

The implied changes add most at 15 minutes (+0.51 points). They join the move model, and so the win probability.

## Up to 100 trading strategies on Betfair's prices and the results (24 Nov 2026)

The owner, 24 Nov: test all possible trading strategies, up to 100. Registered as `football-strategy-100-1124`
(97 cells, n_rules 97) before the run. Source: football-research.yml run 45407764718,
`reports/football_runs/strategy_100_1124.json`. One-unit bets at last traded prices, read at a tick worse each side,
2% commission. Odd months find, even months confirm; a pass also needs a deflated Sharpe of 0.95 with all 471
football rules in the ledger counted.

**Four cells pass, all one strategy: back-to-lay when the move model forecasts the chance rising.**

| Pass | Trades | Days | Return a unit staked (worse price) | 90% interval | Odd months | Even months | Deflated Sharpe |
|---|---|---|---|---|---|---|---|
| forecast over 5%, 360 minutes | 2,323 | 500 | +5.87% | +4.23 to +7.79 | +4.85% | +6.84% | 0.9998 |
| forecast over 3%, 360 minutes | 5,781 | 517 | +2.26% | +1.62 to +3.15 | +1.83% | +2.67% | 0.954 |
| forecast over 5%, 15 minutes | 3,347 | 508 | +4.29% | +2.22 to +7.03 | +3.00% | +5.48% | 0.973 |
| forecast over 8%, 15 minutes | 1,117 | 423 | +14.08% | +8.10 to +21.72 | +9.58% | +18.45% | 0.971 |

Reading:
- The only edge in the scan is the move model's, taken as a trade-out. Back where it forecasts the chance shortening
  and lay at the close.
- The mirror (lay-to-back on a forecast drift) is close to zero.
- Every value bet held to the result fails, whether against the win model or the move model, at every edge. So does
  every model-free cell at the close (favourites, draws, longshots, home underdogs, away favourites), steam and drift,
  the handicap-against-1X2 cells, and the 25 in-play and close cells of 12 Nov.
- **This is not yet tradable.** The prices are last traded, not quotes. The checkpoint price may not have been there to
  back, nor the close to lay. A last trade can also sit on one side of the spread and bounce back, which a move model
  can learn and no trader can bank.
- The next test is the four cells as a paper forward test on the recorded live books: the best back and lay with
  their sizes, from 25 Nov 2026. It will be registered before it runs.

Every cell, sorted by its return at the worse price:

| Strategy | Bets | Return at the worse price | 90% interval | |
|---|---|---|---|---|
| C back-to-lay t0.08 cp120 | 588 | +28.06% | +13.65% to +47.03% | lead |
| B move value lay e0.05 cp360 | 449 | +20.08% | -3.01% to +45.80% |  |
| B move value back e0.05 cp360 | 815 | +17.18% | -2.68% to +39.99% |  |
| C back-to-lay t0.08 cp15 | 1,117 | +14.08% | +8.10% to +21.72% | PASS |
| C back-to-lay t0.08 cp60 | 504 | +13.99% | +7.68% to +21.85% | lead |
| C back-to-lay t0.08 cp360 | 799 | +13.48% | +9.21% to +18.88% | lead |
| C back-to-lay t0.05 cp120 | 1,820 | +9.33% | +4.55% to +15.91% | lead |
| B move value lay e0.05 cp60 | 299 | +7.24% | -10.95% to +26.47% |  |
| A win value lay e0.1 cp360 | 403 | +7.22% | -14.01% to +34.46% |  |
| E steamer lay | 205 | +6.79% | -8.77% to +21.64% |  |
| E drifter back | 176 | +6.47% | -14.74% to +27.48% |  |
| B move value back e0.02 cp360 | 2,592 | +5.99% | -2.90% to +14.96% |  |
| C back-to-lay t0.05 cp360 | 2,323 | +5.87% | +4.23% to +7.79% | PASS |
| C back-to-lay t0.05 cp60 | 1,627 | +4.94% | +2.85% to +7.32% | lead |
| C back-to-lay t0.05 cp15 | 3,347 | +4.29% | +2.22% to +7.03% | PASS |
| G Asian handicap main half line close | the longer side | 47,747 | +3.63% | -2.34% to +11.26% |  |
| C back-to-lay t0.03 cp120 | 4,596 | +3.61% | +1.74% to +5.94% | lead |
| C back-to-lay t0.03 cp360 | 5,781 | +2.26% | +1.62% to +3.15% | PASS |
| G price jump | back the gainer | gainer the pre-match favourite | 33,879 | +1.96% | -0.43% to +4.96% |  |
| B move value lay e0.02 cp360 | 1,882 | +1.72% | -4.47% to +8.65% |  |
| C lay-to-back t0.08 cp120 | 1,268 | +1.58% | +0.71% to +2.74% |  |
| C back-to-lay t0.03 cp60 | 4,435 | +1.47% | +0.68% to +2.38% | lead |
| C lay-to-back t0.08 cp360 | 1,811 | +0.95% | +0.48% to +1.43% | lead |
| C lay-to-back t0.05 cp120 | 3,821 | +0.56% | +0.20% to +0.98% |  |
| A win value back e0.05 cp360 | 8,406 | +0.48% | -2.97% to +3.98% |  |
| C back-to-lay t0.03 cp15 | 9,361 | +0.48% | -0.28% to +1.47% |  |
| C lay-to-back t0.08 cp60 | 1,034 | +0.42% | -0.08% to +0.96% |  |
| A win value back e0.1 cp360 | 3,115 | +0.35% | -4.94% to +5.66% |  |
| G over/under 2.5 close | outsider (chance under 0.40) | tiers C-D | 18,188 | +0.34% | -1.60% to +2.12% |  |
| C lay-to-back t0.05 cp360 | 5,552 | +0.26% | +0.07% to +0.46% |  |
| D longshot lay | 11,239 | +0.11% | -0.35% to +0.55% |  |
| C lay-to-back t0.05 cp60 | 3,326 | +0.10% | -0.14% to +0.34% |  |
| C lay-to-back t0.03 cp120 | 8,777 | +0.07% | -0.11% to +0.28% |  |
| C lay-to-back t0.03 cp360 | 12,621 | +0.05% | -0.07% to +0.17% |  |
| G in-play leader | half time | chance 0.85-0.95 | 5,420 | +0.01% | -0.72% to +0.71% |  |
| C lay-to-back t0.03 cp60 | 7,967 | -0.15% | -0.27% to -0.02% |  |
| G in-play leader | half time | chance 0.95-0.99 | 2,137 | -0.33% | -0.96% to +0.28% |  |
| C lay-to-back t0.08 cp15 | 1,404 | -0.39% | -0.88% to +0.12% |  |
| G over/under 2.5 close | outsider (chance under 0.40) | tiers A-B | 7,530 | -0.46% | -3.13% to +2.32% |  |
| C lay-to-back t0.05 cp15 | 4,902 | -0.54% | -0.71% to -0.38% |  |
| D favourite back 1.01-1.5 | 8,800 | -0.55% | -1.53% to +0.47% |  |
| D draw back 1.01-3.2 | 5,419 | -0.60% | -3.53% to +2.36% |  |
| B move value lay e0.02 cp60 | 1,032 | -0.61% | -7.05% to +6.55% |  |
| G in-play leader | minutes 75-90 | chance 0.95-0.99 | 32,487 | -0.62% | -0.78% to -0.45% |  |
| C lay-to-back t0.03 cp15 | 14,202 | -0.64% | -0.71% to -0.57% |  |
| G in-play leader | minutes 75-90 | chance 0.70-0.85 | 51,932 | -0.66% | -1.07% to -0.26% |  |
| A win value lay e0.02 cp360 | 10,061 | -0.68% | -2.30% to +1.00% |  |
| G in-play leader | minutes 75-90 | chance 0.85-0.95 | 56,252 | -0.69% | -0.93% to -0.46% |  |
| G in-play leader | half time | chance 0.70-0.85 | 9,064 | -0.83% | -1.79% to +0.11% |  |
| D favourite lay 1.5-2.2 | 25,374 | -0.90% | -1.99% to +0.21% |  |
| D favourite lay 2.2-3.0 | 20,331 | -1.00% | -1.98% to -0.07% |  |
| D draw lay 3.8-1000.0 | 30,173 | -1.07% | -1.58% to -0.53% |  |
| G in-play leader | minutes 60-75 | chance 0.95-0.99 | 10,355 | -1.10% | -1.39% to -0.79% |  |
| G price jump | back the gainer | gainer the pre-match outsider | 23,459 | -1.24% | -3.48% to +1.46% |  |
| D draw lay 3.2-3.8 | 19,313 | -1.30% | -2.00% to -0.59% |  |
| G in-play leader | minutes 60-75 | chance 0.70-0.85 | 29,040 | -1.41% | -1.95% to -0.86% |  |
| G in-play leader | minutes 60-75 | chance 0.85-0.95 | 16,088 | -1.47% | -1.91% to -1.06% |  |
| G Asian handicap main half line close | the shorter side | 47,747 | -1.59% | -2.20% to -1.00% |  |
| A win value back e0.1 cp15 | 6,322 | -1.72% | -6.54% to +3.50% |  |
| A win value back e0.05 cp15 | 17,688 | -1.73% | -4.04% to +0.57% |  |
| A win value lay e0.02 cp60 | 8,975 | -1.87% | -3.42% to -0.27% |  |
| F handicap other lay | 1,426 | -1.99% | -7.32% to +3.56% |  |
| A win value back e0.02 cp15 | 34,825 | -2.06% | -3.54% to -0.55% |  |
| D draw lay 1.01-3.2 | 5,419 | -2.27% | -3.80% to -0.79% |  |
| D away favourite lay | 18,448 | -2.28% | -3.51% to -0.95% |  |
| A win value lay e0.02 cp15 | 19,494 | -2.31% | -3.52% to -1.10% |  |
| D favourite back 1.5-2.2 | 25,374 | -2.42% | -3.33% to -1.57% |  |
| D draw back 3.2-3.8 | 19,313 | -2.45% | -4.23% to -0.68% |  |
| A win value back e0.05 cp60 | 7,776 | -2.47% | -5.49% to +0.57% |  |
| D favourite back 2.2-3.0 | 20,331 | -2.53% | -3.88% to -1.11% |  |
| G over/under 2.5 close | favourite (chance over 0.60) | tiers C-D | 18,188 | -2.55% | -3.34% to -1.62% |  |
| B move value back e0.02 cp60 | 1,738 | -2.69% | -12.14% to +6.84% |  |
| G over/under 2.5 close | favourite (chance over 0.60) | tiers A-B | 7,530 | -2.71% | -4.19% to -1.33% |  |
| A win value back e0.1 cp60 | 3,015 | -2.89% | -8.38% to +2.58% |  |
| G rating gap at T-60 | back the side the ratings favour | 60+ price updates | 3,307 | -2.99% | -8.20% to +2.12% |  |
| A win value back e0.02 cp360 | 16,328 | -3.02% | -5.02% to -0.77% |  |
| G rating gap at T-60 | back the side the ratings favour | all rows | 9,628 | -3.15% | -6.47% to +0.27% |  |
| A win value lay e0.05 cp60 | 2,340 | -3.19% | -6.95% to +0.98% |  |
| D draw back 3.8-1000.0 | 30,173 | -3.26% | -5.31% to -1.30% |  |
| B move value back e0.05 cp60 | 475 | -3.26% | -23.38% to +18.47% |  |
| G pre-match momentum T-360 to T-60 | back the drifter | all rows | 5,493 | -3.72% | -7.81% to +0.57% |  |
| E steamer back | 205 | -3.73% | -14.40% to +7.84% |  |
| A win value back e0.02 cp60 | 14,769 | -3.78% | -5.80% to -1.62% |  |
| G pre-match momentum T-360 to T-60 | back the drifter | 60+ price updates | 2,033 | -4.01% | -10.74% to +2.97% |  |
| A win value lay e0.05 cp360 | 2,438 | -4.20% | -8.77% to +1.07% |  |
| G price jump | back the other side | gainer the pre-match outsider | 23,459 | -4.31% | -11.81% to +5.03% |  |
| A win value lay e0.05 cp15 | 4,801 | -5.04% | -7.87% to -1.85% |  |
| D home underdog back | 18,815 | -5.71% | -8.23% to -3.14% |  |
| E drifter lay | 176 | -6.66% | -15.05% to +2.17% |  |
| D favourite lay 1.01-1.5 | 8,800 | -6.83% | -10.19% to -3.55% |  |
| G pre-match momentum T-360 to T-60 | back the steamer | all rows | 5,044 | -7.78% | -11.27% to -4.37% |  |
| G pre-match momentum T-360 to T-60 | back the steamer | 60+ price updates | 2,092 | -7.98% | -12.99% to -3.05% |  |
| A win value lay e0.1 cp60 | 368 | -8.25% | -22.79% to +6.51% |  |
| D longshot back | 11,239 | -11.00% | -16.52% to -5.11% |  |
| F handicap side back | 1,426 | -13.51% | -23.00% to -2.95% |  |
| A win value lay e0.1 cp15 | 771 | -14.77% | -25.15% to -2.71% |  |
| G price jump | back the other side | gainer the pre-match favourite | 33,879 | -19.20% | -25.25% to -11.99% |  |

## Buchdahl's tests: margin removal, move retention, football-data's xG (24 Nov 2026)

Registered as `football-buchdahl-1124`. Source: football-research.yml run 45408038115,
`reports/football_runs/buchdahl_1124.json`.

**Margin removal**: log loss saved a match against proportional removal, with its 95% interval (resampled days):

| Closing prices | Matches | Overround | Additive | Power | Shin | Odds ratio |
|---|---|---|---|---|---|---|
| Pinnacle | 160,867 | 3.1% | +0.00022 (0.00014 to 0.00030) | +0.00022 (0.00014 to 0.00030) | +0.00019 | +0.00016 |
| Market average | 119,877 | 6.8% | +0.00068 (0.00052 to 0.00086) | +0.00067 | +0.00059 | +0.00052 |
| Bet365 | 61,529 | 6.7% | +0.00054 | +0.00055 (0.00025 to 0.00083) | +0.00049 | +0.00048 |

Proportional removal gives the outsiders too much of the margin back. Additive and power do best everywhere. The
power method will replace proportional for bookmaker prices in the lab's targets, as its own registered test.

**Move retention on Betfair**: the share of the move into a checkpoint that survives to the close.
- The last hour's move: 93% overall (92 to 94%). By checkpoint: 87% at 360 minutes, 79% at 120, 91% at 60, 97% at 15.
- By price updates before the checkpoint: 90% under 20, 97% at 20-59, 99% at 60-149, 101% at 150 and over (99 to 104%).
- Moves in thin markets partly revert; moves in busy ones hold. That is the stale-price noise the move model can learn
  and no trader can bank. The back-to-lay paper test reports its trades by activity for that reason.

**football-data's xG columns (HxG, AxG)**: 2,196 matches in 18 divisions since August 2026. Correlation 0.92 with
Sportmonks' xG on the same matches, 0.05 lower on average. A candidate feature once a full season is held.

## Back-to-lay with a model that reads only what the live feed sees (25 Nov 2026)

The owner, 25 Nov: back-to-lay live at GBP 2 a bet and GBP 50 a day. Registered as `football-b2l-live-model-1125`.
Source: football-research.yml run 45689634838, `reports/football_runs/b2l_live_model_1125.json`. The live model has
44 features: the price path from the history thinned to the live feed's polling times (present on 93% of rows), no
tick-only features, no Asian handicap, no ratings, and move memory delayed 7 days. Its move skill is 3.5% (3.2 to 3.8)
against the full model's 4.7% on the same 338,781 rows.

| Cell | Model | Trades | Return a unit (tick worse) | 90% interval | Odd months | Even months | Deflated Sharpe | |
|---|---|---|---|---|---|---|---|---|
| 360 min, over 0.05 | live | 1,665 | +4.9% | +2.8 to +7.3 | +3.2% | +6.3% | 0.32 | lead |
| 360 min, over 0.05 | full | 2,640 | +5.3% | +3.9 to +7.1 | +4.4% | +6.2% | 0.92 | lead |
| 360 min, over 0.03 | live | 4,535 | +1.8% | +1.1 to +2.9 | +0.9% | +2.7% | 0.41 | lead |
| 360 min, over 0.03 | full | 6,261 | +2.2% | +1.6 to +2.9 | +1.8% | +2.6% | 0.99 | pass |
| 15 min, over 0.05 | live | 2,371 | +6.4% | +3.5 to +10.0 | +4.2% | +8.6% | 0.85 | lead |
| 15 min, over 0.05 | full | 3,475 | +4.4% | +2.4 to +7.1 | +2.9% | +5.8% | 0.98 | pass |
| 15 min, over 0.08 | live | 771 | +20.5% | +12.2 to +31.5 | +14.0% | +27.1% | 0.94 | lead |
| 15 min, over 0.08 | full | 1,173 | +13.9% | +8.1 to +21.3 | +9.2% | +18.3% | 0.83 | lead |

The full model's figures differ a little from 24 Nov's (one more month of rows, and the implied-changes family
added). Reading: with the live model every cell stays profitable in both halves, but none clears the deflated Sharpe of
0.95 with all 475 football rules counted, so by the registered reading nothing goes live. The nearest is 15 minutes
with a forecast over 0.08 (0.94). All prices are last traded; the paper test at the recorded quotes is the next
evidence.

## Back-to-lay refinements on history: price cap, stakes, feed cadence, team news (30 Nov 2026)

These are three registered studies (`football-b2l-refine-1130`, `football-b2l-cadence-1130`,
`football-b2l-teamnews-1130`). Each was in the ledger before its run.
- **Rows:** the live-feed model and the four live cells on 403,245 Betfair checkpoint rows, scored on 518 match days.
- **Prices:** last traded prices, a tick worse each side, with 2% commission.
- **Leads and passes:** odd months find and even months confirm. A pass also needs a deflated Sharpe of at least 0.95
  with all 543 football rules counted.
- **Sources:** football-research.yml runs 46387038862, 46387060520 and 46388648541; outputs in
  `reports/football_runs/b2l_*_1130.json`.

**Price cap and stakes (refine).** Return a bet, a tick worse:

| Cell | All | Under 3 | 3-10 | 10-20 | 20 and over | Cap 10 | Pass? |
|---|---|---|---|---|---|---|---|
| 360 over 0.05 | +4.9% (1,665) | +0.8% | +3.0% | +4.8% | +34.7% | +1.7%, lead | stakes by forecast |
| 360 over 0.03 | +1.8% (4,535) | +0.1% | +1.1% | +5.0% | +24.2% | +0.5%, lead | stakes by forecast |
| 15 over 0.05 | +6.4% (2,371) | -0.6% | +1.7% | +4.1% | +35.2% | +1.2%, no lead | - |
| 15 over 0.08 | +20.5% (771) | +2.1% | +7.0% | +7.2% | +64.0% | +6.2%, **pass** | cap 10, cap 20 |

- **Where the history's returns come from:** the longest prices and the quietest runners. In the busiest third of
  runners the cells make -0.6% to +3.1%.
- **That contradicts the live record.** The first live days lost £3.88 on the four backs priced over 20. This matches
  the artefact found on 12 Nov: in a quiet runner the last traded price is a stale print, not a price anyone could
  have taken.
- **Decision:** cap the live back at a price of 10 (`football/b2l_trader.py MAX_BACK_PRICE`).
  - With the cap, both 360-minute cells still lead and 15 over 0.08 passes.
  - 15 over 0.05 does not hold with the cap (even months' 90% interval below zero).
  - Stakes by forecast pass on the 360-minute cells, but lean harder on the same long, quiet rows. Not adopted.

**Feed cadence.**
- Polling every 10 minutes from 24 hours out raises the model's skill by +0.005 points (95% -0.029 to +0.037), at 182
  polls a market a day against 110.
- Polling every 5 minutes from 12 hours out raises it by +0.029 points (-0.022 to +0.080), at 242 polls.
- Not worth the request budget. The feed's cadence stays as it is.

**Team news in the move model** (318,738 linked rows):

| Arm | Skill change (points) | 95% interval |
|---|---|---|
| Team news (5 columns) | +0.024 | -0.047 to +0.100 |
| Line-up surprise (15-minute checkpoint) | +0.004 | -0.022 to +0.032 |
| Both | +0.040 | -0.032 to +0.116 |

- No arm keeps its place and no cell passes.
- The team news the market already knows does not explain the move to the close.
- The line-up signal is about the moment of release. The paper test (`football-lineup-trader-1130`, from 1 Dec) reads
  that at real quotes.
- The live model stays price-only.

**Also changed today:**
- No back is left unlaid: open backs are carried into the next run, and no back is placed for a kick-off between
  04:50 and 06:00 UTC.
- Sportmonks' elevens are recorded every minute beside the trader.

## Back-to-lay on busy markets only (2 Dec 2026)

Registered as `football-b2l-busy-1202` before its run (football-research.yml run 46944033651,
`reports/football_runs/b2l_busy_1202.json`). The question: do the live cells make money on the markets the trader can
trade? Live, 122 of 147 cleared cells from 26 Nov to 2 Dec were skipped for under GBP 5,000 matched.
- **Busy:** the top third of markets by price updates on all runners up to the checkpoint, cut on the first three
  months (never scored). Betfair's BASIC files carry no matched money, so this is a proxy.
- **Prices:** backs capped at 10, last traded prices a tick worse each side, 2% commission; 558 football rules counted.

| Cell | All rows | Busy, pooled model | Busy, busy-trained model | Busiest fifth |
|---|---|---|---|---|
| 360 over 0.05 | +1.7% (1,416), lead | +2.3% (145), 90% -0.2 to +5.1, odd months -0.4% | +1.2% (185) | -1.1% (56) |
| 360 over 0.03 | +0.5% (4,133), lead | -0.0% (733) | -0.3% (982) | -1.1% (360) |
| 15 over 0.05 | +1.2% (1,753) | -0.2% (259) | -0.2% (177) | -0.6% (121) |
| 15 over 0.08 | +6.2% (466), pass | +5.8% (53), too few to split | 10 bets | +3.1% (27) |

- **No cell leads on busy markets.** Training on busy markets alone does not help (move skill -0.13 points, 95%
  -0.44 to +0.16).
- **Returns fall as activity rises.** The historic edge sits in quiet markets, where the last traded price is a stale
  print, not a price anyone could take. This matches the live record (-GBP 6.41 on 17 trades).
- Only 15 over 0.08 stays positive in every fifth, on too few busy bets to read.
- **Reading, as registered:** the history gives no edge where the trader can trade. Recommendation: stop live
  back-to-lay (the owner's decision).
