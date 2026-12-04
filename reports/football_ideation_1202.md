# racing² football - ideation for a profitable model (2 Dec 2026)

The owner, 2 Dec 2026: "Run a full ideation. Explore new techniques from quantitative finance, other Ashcroft repos to
try and make a profitable model." Three read-only surveys: the owner's other repositories, the methods that work
elsewhere in this repository, and quantitative finance and microstructure. Nothing here has been tested yet. Every
test below is registered in `reports/research_ledger.jsonl` before its run.

## Where football stands

- **The close is efficient.** Betfair's normalised prices carry no favourite-longshot bias. The best win probability
  beats the price you can bet at by 0.000163 of log loss a match (95% 0.000048 to 0.000283; `football-win-prob-1124`).
- **The move model has real skill (3.5-4.7% of the move) but less than the cost.** A round trip costs about 2.3%
  crossing the spread and 1.5% resting (rethink, "Every strategy so far").
- **The historic back-to-lay edge lives in quiet markets with stale prints.** On busy markets no cell leads
  (`football-b2l-busy-1202`). Live: -GBP 6.41 on 17 trades (26 Nov to 2 Dec).
- **Resting fills are adversely selected.** The EV rule's filled resting orders went the right way 45% of the time,
  the unfilled ones 60% (rethink, "First forward scores").

So the binding constraint is cost, not forecasting. The realistic routes are: pay less to trade, or bring in
information Betfair's price does not yet hold. More features on Betfair's own price path are unlikely to help.

## What works elsewhere in Ashcroft, and why it mostly does not transfer

| Method | Evidence | Football |
|---|---|---|
| Horse closing-price trader (take the back, lay at the BSP) | Real fills 12-29 Nov: +GBP 1,132.49 on GBP 44,753 (+2.53%) (`horse-maker-1130`) | Same idea as back-to-lay; it works for horses because a fundamentals model beats a thin morning market. Football has no such market, and fundamentals add nothing (`football-b2l-teamnews-1130`, `football-bf-lab-join-1124`) |
| Morning steamer, traded out at the SP | +GBP 16,385, +11.3% out of sample 2022-26 (`morning-exit-bsp-1116`) | As above |
| Greyhound residual lay at the SP | +1.2% (90% +0.9 to +1.5) (`greyhound-sp-lay-review-1130`) | Needs a card the market misprices; football's close is calibrated |
| Greyhound favourite: back resting at the forecast SP x 1.20, closed at the SP | +2.89% return on 777 backs but FAILED its gate on CLV (`greyhound-fav-back-gate-1202`) | **Not tried in football** (idea 2) |
| Greyhound maker census | Resting lays 900-300 s before the off +1.0% (90% +0.1 to +1.9); the average maker earns nothing (`greyhound-maker-census-1120`) | **Not tried in football** (idea 1) |

Resting orders have lost elsewhere too: horse resting backs lost GBP 35-72 a day against taking, filling on the
drifters (`horse-maker-1130`).

## The owner's other repositories

- **behaviouralmachines:** a tested football-text sentiment scorer (`sentiment.py`, 81% on 70 hand-labelled
  comments), a free Reddit collector (`arctic.py`, Arctic Shift) and a lead-lag test with block-bootstrap intervals
  (`influencer_timing.py`). One club (r/reddevils), no data committed, nothing joined to prices.
- **ecl_sportsdata, gkpro, ultra-analytics:** nothing relevant (US horse sectionals, a goalkeeper training app, a
  bloodstock site).

## Ideas, ranked by the chance of an edge that survives costs

| # | Idea | Origin | Data | Cheapest test | Kill |
|---|---|---|---|---|---|
| 1 | **Earn the spread:** two-sided resting quotes with an order-book-imbalance cancel filter | Avellaneda-Stoikov (2008); Cont, Kukanov and Stoikov (2014); greyhound maker census | **Not held.** The all-sports Exchange Stream (`sports-stream.yml`) has never been run; it records only from 2 hours before the start. The football feed's 3-level snapshots every 1-30 minutes are too coarse for queues | Run the stream recorder for 2-3 weeks, then a descriptive maker census by spread and time to the off (0 trials), then a registered selector | Every cell at a spread of 3+ ticks at or below zero after commission |
| 2 | **Deep resting back held to the result:** a back at the forecast close x 1.10 or 1.20, posted 24 h or 6 h before | Greyhound favourite back; limit orders against stale prints | Held: warehouse silver ticks (2025-26). Fills are an upper bound (no volume in BASIC files) | Historic pass on the tick table: fill when a later trade prints at or above the order; CLV against the close and return against results | Fill-weighted CLV at or below zero, or the return's 90% interval spans zero |
| 3 | **Match odds against over/under 2.5** through a Dixon-Coles score matrix: trade the follower | Cross-market no-arbitrage | Held: `gold_implied`, `gold_checkpoint`; the feed polls both markets together | Busy third of history: regress the follower's move to the close on the gap | The follower's move is below the crossing cost |
| 4 | **A sharp bookmaker leading Betfair** in lower leagues | Hasbrouck information share; inter-market arbitrage | **Not held.** football-data.co.uk has open and close only, untimed. A timestamped odds feed must be bought (owner decision, costs money) | One month of timestamped odds for mid-tier leagues: Betfair's catch-up time and remaining gap | Median catch-up under 30 s, or the gap under 2 ticks |
| 5 | Meta-labelling the move model's trades on the recorded quotes | Lopez de Prado (2018) | Held from 3 Nov (recorded books) | After enough recorded months (about Feb 2027) | Out-of-sample AUC under 0.55 |
| 6 | Fan sentiment before kick-off | behaviouralmachines | Must be collected (Arctic Shift, free; terms not checked) | Lead-lag of fixture-adjusted sentiment against the move to the close, one league | No lead over the move; expected to echo the news |
| 7 | Calibration of the close by liquidity tier | Greyhound SP lay | Held (`football-bf-efficiency` output) | Re-read by activity tier, descriptive | Every tier calibrated |

**Rejected:** more price-path features or faster polling (tried, nothing; `football-b2l-cadence-1130`); pairs or
statistical arbitrage across matches (no common factor); value bets held to the result and result-trained
corrections (every edge failed; `football-win-bets-1112`).

## Recommendation

1. Run ideas 2, 3 and 7 now: data held, one research job each, registered first.
2. Start the all-sports stream recorder (read-only) so idea 1 has data. It is the route most likely to beat the cost,
   and it has the most evidence against it elsewhere.
3. Idea 4 needs a priced data quote: the owner's decision.
4. Expect most of these to fail. Football's pre-match close is efficient and cheap to trade only for the fastest
   players. The horse closing-price trader is where the repository's proven edge is today.

Citations to the finance literature are from memory and were not re-checked here.
