# Greyhounds: execution and the market blend (review, 24 Dec 2026)

Read-only. Nothing was run on GitHub, nothing placed. New tables come from scripts/eb1.py to eb6.py in this folder, on the
runner-level OUT-OF-SAMPLE residuals of run 50046514508 (refit recipe: monthly walk-forward refits, 791,155 runners, 142,789
wholly priced races, 1,059 days, 1 Jan 2024 - 30 Nov 2026; the FULL recipe is the one that goes live 1 Jan 2027). Commission
2% on a race's net gain. Intervals 90%, bootstrap over days. My flat rule reproduces the run's own +1.508% (75,764 lays).
STATUS: exploratory. About 70 cells were looked at here; none is registered. A pass needs a ledger line first. Known caveat:
the features carry the trainer look-ahead (about a quarter of the backtest gain, ledger greyhound-trainer-drop-1207).

## 0. The point that outranks every execution change: the edge is absent in Aug-Oct 2026
| Half | Gain over BSP a race, full | 90% | Lay return on liability | 90% | A/E |
|---|---|---|---|---|---|
| 2024H1 | +0.00126 | 0.00078, 0.00172 | +1.37% | 0.74, 1.98 | 0.918 |
| 2024H2 | +0.00120 | 0.00068, 0.00174 | +1.63% | 1.06, 2.20 | 0.915 |
| 2025H1 | +0.00158 | 0.00108, 0.00209 | +1.55% | 0.85, 2.25 | 0.915 |
| 2025H2 | +0.00149 | 0.00101, 0.00196 | +1.88% | 1.24, 2.52 | 0.904 |
| 2026H1 | +0.00113 | 0.00063, 0.00164 | +1.85% | 1.15, 2.53 | 0.903 |
| 2026 Jul-Nov | -0.00016 | -0.00061, 0.00029 | +0.28% | -0.58, 1.15 | 0.973 |

Jul-Nov 2026 against everything before: difference z -4.8 (eb6.py; found by looking at halves). Aug -0.00085, Sep -0.00023,
Oct -0.00117, Nov +0.00067 a race. The refit report's 2026 line (+0.000544) averages this away. Live win lays 21 Nov - 21 Dec:
+GBP1,298.36 on GBP99,950 = +1.30% (greyhound_edge_search.md:2553), so November-December looks better.
Cause not known. INFERENCE, two candidates: real decay; or part of the older edge is look-ahead that disappears as the archive
becomes point-in-time (the per-run trainer is today's trainer before about Oct 2025). The trainer-drop test stopped at May 2026,
so it does not speak to this. All GBP figures below are therefore given at three rates.

## a. Benter
- The two-input blends: price model weight 0.196, market 0.808, blend 0.42759 against market 0.42733
  (greyhound_baseline_v0_card.md:38). Depth-weighted blends: six readings, all worse (ledger greyhound-depth-blend-1111).
  At the decision book, 977 races, -0.00044 (90% -0.0099 to +0.0087) (greyhound-edge-models-1118). Those fitted a
  stand-alone model; Benter's lesson that the second stage must see out-of-sample first-stage scores was respected.
- The residual is Benter's combined model fitted in one step: log q = 1.0 x log p(BSP) + s(card), coefficient on the market 1.
- The correct second stage, log q = a log p + b s, fitted on out-of-sample s:

| Sample | a (se) | b (se) |
|---|---|---|
| all | 1.000 (0.005) | 1.037 (0.058) |
| 2024 | 0.996 (0.008) | 1.046 (0.093) |
| 2025 | 1.013 (0.008) | 1.203 (0.097) |
| 2026 | 0.992 (0.009) | 0.798 (0.114) |

  Walk-forward, refitted monthly, 116,530 races from Jul 2024, gain over the plain offset: a and b free -0.000016
  (-0.000039, 0.000007); b by five price bands -0.000025 (-0.000074, 0.000024); quadratic in log p -0.000017; band intercepts
  -0.000024; s x log p -0.000018. No version helps. The market coefficient of 1 and the residual coefficient of 1 are right.
- Third input, a price-free softmax (run base_softmax, Nov 2026, 3,045 races): weight on it -0.095 (se 0.060), s 1.80 (0.82).
  On the Jun-Sep picks, log(BSP / stack forecast) adds slope 0.046 (se 0.043) on 8,107 picks. No sign the price stack belongs
  in the second stage. Small sample; the wanted sample (stack out of sample Jun-Nov on every runner) is in S3 only.
- What can be used live: q/p depends on the prices only through the race's normaliser: q_i/p_i = exp(s_i) / sum_j p_j exp(s_j).
  A projected price (the T-60 s book, or none) gives it almost exactly - see b.
- LIMIT_ON_CLOSE: matched for a lay only when the SP is under the limit; at the limit it may be matched, part matched or not
  (Betfair cancelOrders/placeOrders docs, search extract). A cap in price lost money: SP cap 10 +46.92 a day against 53.94
  uncapped (GBP50); all price bands are positive. An EV-zero limit off a price with 6% noise gave daily Sharpe 0.345 against
  0.364 for market-on-close. Keep MARKET_ON_CLOSE. (LOC also needs the BSP minimum: GBP10 liability in Betfair's currency
  table as the search returned it; not read on the live page.)

## b. Selection
Fixed cut, flat GBP50, full recipe:

| Rule | Lays/day | Return | Daily Sharpe | GBP/day |
|---|---|---|---|---|
| bottom 5% | 36 | 1.70% | 0.235 | 30.8 |
| bottom 10% | 72 | 1.54% | 0.284 | 55.5 |
| bottom 20% | 145 | 1.24% | 0.324 | 90.0 |
| slice 10-15% | 36 | 1.04% (0.61, 1.45) | 0.127 | 18.9 |
| slice 15-20% | 37 | 0.74% (0.34, 1.15) | 0.093 | 13.7 |
| slice 25-30% | 38 | 0.06% | 0.008 | 1.1 |

The present cut (a tenth) is not where the edge stops. The edge stops where 1 - q/p meets the commission (2%).
Why s alone is the wrong yardstick: s is centred on the race's unweighted mean, so it ignores that a rival with a big price share
moves the race. Races with 1 pick return 1.77%, with 2 picks 0.87%, with 3 -0.89% (flat 10% rule).

**Edge rule**: e = 1 - exp(s_i) / sum_j p_j exp(s_j); lay when e >= 0.03; liability in proportion to e - 0.02.

| Rule | Lays/day | Return | Daily Sharpe | Less the live rule (90%) | GBP/day at the live rule's day SD (GBP196) |
|---|---|---|---|---|---|
| live rule, GBP50 flat | 72 | 1.51% | 0.276 | | 53.9 |
| e >= 0.03 flat | 199 | 1.06% | 0.350 | +0.074 (0.025, 0.122) | 68.4 |
| e >= 0.03, liability ~ e - 0.02 | 199 | 1.22% | 0.371 | +0.095 (0.060, 0.130) | 72.5 |
| the same, prices known only to 15% | 199 | 1.19% | 0.363 | +0.087 (0.052, 0.124) | 71.0 |
| the same, no price at all (equal shares) | 195 | 1.31% | 0.350 | +0.074 (0.041, 0.106) | 68.4 |
| backs and lays, e beyond 0.03 | 383 | 2.07% of money at risk | 0.414 | +0.138 (0.093, 0.183) | 80.9 |

At the same day SD the mean lay is GBP30 (median GBP24, largest GBP92 with a cap of 3x the mean), about GBP6,000 of liability a
day. Largest fall 1,758 against 2,359; losing months 2 of 35 against 3 of 35. Aug-Oct 2026 lost under both. Jul-Nov Sharpe
0.061 against 0.043: neither is tradeable at that rate.

Backs at the SP, top 10%: +7.56% (5.83, 9.34), t 7.05; but Jul-Nov 2026 -1.46%, and the registered readings fail the deflated
Sharpe (0.77, ledger 1107). Beside the lays they add nothing in 2026 (year Sharpe 0.25 with, 0.26 without). Paper only.

## c. Sizing
For a lay at the SP with chance p and edge d (q = p(1 - d)): mean per GBP1 of liability is p d / (1 - p), variance about
p / (1 - p), so Kelly liability / bank = d - commission, whatever the price. So:
- a flat LIABILITY across prices is right (flat stake is much worse: Sharpe 0.149);
- sqrt(price - 1) sizing (greyhound-sp-lay-equal-risk-1217, failed) was the wrong target: it equalises risk, not edge per risk;
- the only thing to scale on is the edge net of commission. Inside the live 10% that is worth little (0.276 to 0.285), which is
  why the 3/2/1 tiers showed nothing (ledger 1289). It pays when the rule widens, because the thin edges get small stakes.
Bank: full-Kelly bank for the live flat rule = variance / mean = 196^2 / 53.9 = GBP711 at the backtest rate; at a third of the
edge GBP2,100, so quarter Kelly wants about GBP8,500 behind GBP50 lays. Bank size: no data found.
Same-race lays offset each other (one winner), so many picks a race is cheap in risk; e already prices that.
Daily limit: a win-only day has SD GBP196, worst backtest day -GBP576, so GBP1,000 does not bind at GBP50 (it did with place
lays: 3 days of 29, GBP231.87 gross forgone, loss audit). At GBP100 it would hold lays on the worst days.

## d. Impact, capacity, costs
- SP money on 570 laid win picks, 21-29 Nov (stream, run 46389202508 artifact): backers' SP money in liability terms less the
  other SP lays: median GBP3,816, 10th percentile GBP578. An extra GBP50 of liability fits on 98.2%, GBP100 on 97.9%, GBP200 on
  96.8% (the "extra" is the lay less the GBP50 already in). Our stake is 1.3% of the SP backs at GBP50, 2.6% at GBP100.
  The "51.5% of the SP lays" figure in ledger 1288 is against other layers, not against the backers who match us.
- Price impact breakeven: moving our own SP out by x costs: x 0.5% -> 1.39%, 1% -> 1.28%, 2% -> 1.05%, 3% -> 0.84%, 5% -> 0.42%,
  about 7% -> 0. The registered size step (greyhound-sp-lay-size-step-1201) stops at an upper bound of +0.012 in log price
  "the win lay's backtest edge, +1.195% of liability": it compares a price move with a return on liability. In the same units
  the edge is about 0.07, so 0.012 costs about a sixth of the profit while the size doubles. The rule is about six times too
  strict and, at 31 observations with an interval 0.043 wide, cannot pass.
- Commission: 2.0% base rate, no discount, 2.008% taken (run 42353884684; greyhound/costs.py). Netting within a market is done.
- Expert Fee: 20% of a charged week over GBP25,000 of 52-week gross (ledger 649, repository's reading). This strategy's profit
  counts towards the whole account's threshold; the horses reach it around week 17 from 8 Nov at the mean week. After that a
  greyhound pound nets up to 20% less. Not a reason to change a pick.
- Near-side matching and the projected SP: a market-on-close lay has no queue; only the SP matters.

## e. Timing, STOP and withdrawals
- **A placed SP lay cannot be cancelled.** Betfair's cancelOrders page: "Only LIMIT orders can be cancelled or partially
  cancelled once placed". sp_lay.py:55 and cancel_open() say STOP cancels the SP lays. On 21 Dec the four cancels were FAILURE
  and the lays stood (edge_search.md:2480, "why they were refused was not read"). The unit test passes against a fake exchange.
  So a STOP leaves up to 10 minutes of lays live. Laying from 120 s instead of 600 s cuts that by about four fifths.
- Laying later also gives usable prices for e, and fewer races broken by a withdrawal after the lay.
- 5-12 picks a day are skipped because a runner was removed (edge_search table, 9-20 Dec). e can be recomputed over the runners
  left. Betfair's files list almost no withdrawals (ledger 1289), so only a paper leg can test it.

## Ranking by expected GBP a month (30 days, win only)
Rates: B = backtest pooled; L = live win rate (+1.30%/1.51% = 0.86 of B); H = Jul-Nov 2026.

| Change | B | L | H | Test |
|---|---|---|---|---|
| now (GBP50 flat, bottom 10%) | +1,618 | +1,392 | +215 | |
| edge rule at the same day SD | +535 | +460 | +82 | register one rule, confirm on the 20-seed folds, then paper from January |
| GBP100 step (flat) | +1,618 | +1,392 | +215 | corrected threshold; doubles the swings, not the skill |
| edge rule and the step together | +2,683 | +2,307 | +377 | after both |
| recompute after a withdrawal (about 8 more lays a day at the average rate) | +180 | +155 | +24 | paper leg |
| backs beside lays | +250 more than lays | not known | below 0 | paper only |
| second-stage coefficients, price caps, LOC, sqrt sizing | 0 or below | | | do not build |

Order of work: 0 (find why Jul-Nov is flat) decides whether any scaling is worth doing.

Deflated Sharpe at 38,140 trials (research/overfit.py): edge rule 1.000 (daily Sharpe 0.366 against a bar of 0.128), live rule
0.99999. That test corrects for the number of rules tried, not for look-ahead in the features or for the flat Jul-Nov 2026.
