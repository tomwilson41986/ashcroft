---
name: market-quant-checks
description: Checklist of price-math methods for Betfair racing and greyhound markets - log odds, Shin de-vig, blending a model with the market, extremizing combined forecasts, and win/place/TBP consistency checks. Use when building or reviewing a pricing model, a combined forecast, a margin removal, or a cross-market arbitrage check, a day's tail risk, order-flow clustering or a trader's edge update, even if the owner only says "is this price fair" or "combine these models".
---

# Market quant checks (racing²)

Adapted from a third-party prediction-market explainer (@jasperbellx, Dec 2026). Its worked examples are
illustrative and its cited figures are unverified here, so none of its numbers are carried over. Use only
the methods, and test each on our own data under the CLAUDE.md rules: race-centred pounds beaten first,
error against the BFSP, and a ledger entry before the run.

## 1. Work in log odds, not price
- L = ln(p/(1-p)). Evidence with likelihood ratio LR moves L by ln(LR) at any price.
- Compare moves across races and prices in L, never in ticks or in percentage points.
- Clip p to [0.005, 0.995] before taking logs. Near the edges, a small quote error becomes a large error in L.

## 2. Margin removal - already built, reuse it
- `model/odds_metrics.py`: `shin_probabilities`, `shin_z`, `shin_book`. Use these for bookmaker prices
  (industry SP, early prices). Shin loads the margin onto longshots; proportional division does not.
- Betfair exchange books after commission can sum below 1. `shin_z` returns 0 then, so the result is
  plain normalisation. Do not apply Shin to the BSP book expecting a longshot correction.
- Greyhounds: `greyhound/pit/core.py debiased_probs(method="shin")`.

## 3. Blend model with market - already built, reuse it
- `L_final = w*L_model + (1-w)*L_market`. Fit w on history; never set it by feel.
- Our version is `model/race_book.py fit_closing_model` (a conditional logit on the market price and our
  price). Size from the blended price, never from the raw model.
- Refit w by segment (code, class, field size). A weight that suits handicaps can be wrong for maidens.

## 4. Extremize when combining several independent views (new)
- t(p) = p^a / (p^a + (1-p)^a). This is the same as multiplying L by a.
- Use it only when averaging separate models or sources (for example, our BFSP model, a ratings model
  and the ABM). Never use it on the market price itself, which already aggregates.
- Fit a on held-out data with walk-forward folds. If the sources share inputs (same form, same ratings),
  they are not independent, so expect a close to 1.
- Within a race, extremize in L and then renormalise the race to sum to 1.

## 5. Consistency between linked markets (new)
These rules must hold. A breach is a data error or a trade, so check the data first.
- WIN vs PLACE (and TBP or each-way): P(win) <= P(place) for every runner. Sum of place probabilities =
  number of places paid.
- Forecast/reverse forecast and match bets: implied joint probabilities must respect
  max(0, P(A)+P(B)-1) <= P(A and B) <= min(P(A), P(B)).
- Full book: sum of best backs < 1 (after commission on net winnings) means back all;
  sum of best lays > 1 means lay all. Already in `race_book.dutch_book`.
- Count commission and depth on every leg. Legs are not atomic, so one can fill and the next can move.
- Read the rules: non-runner Rule 4 deductions and dead heats change payouts, so a logical link is not
  always a settlement link.

## 6. Uncertainty pulls fair prices toward the middle
- The further off the event and the less certain the inputs (early prices, ante-post), the flatter the
  honest book should be. Be suspicious of very short ante-post favourites. Test this on
  `betfair_live_marks` (08:00 vs T-1 vs BSP) before acting.

## 7. Favourite-longshot bias depends on venue and horizon
- The source gives Kalshi, Polymarket and US racing figures, none of them verified. Do not port them
  to Betfair.
- Measure the bias on our own data, split by time to the off (08:00, T-60, T-1, BSP) and by price band.
  Use calibration of implied vs won in log odds.
- Don't assume "lay longshots" works. Test it by code and by horizon.

## 8. Makers vs takers, and adverse selection
- On Betfair a resting order is the maker and crossing the spread is the taker. Commission is the same
  for both, but the taker pays the spread.
- Score every strategy split by fill type (resting vs crossing) from `live_orders`.
- Glosten-Milgrom: a resting order is filled more often when the other side knows more. Measure
  post-fill drift (price at fill vs BSP) for resting fills. If they drift against us, the spread we
  earn is being paid back.
- Widen or pull resting orders in the last minutes when informed money arrives, and on non-runner
  news.

## 9. Price impact
- Impact is roughly linear in log odds. LMSR gives shares to move p0 to p1 = b * (L(p1) - L(p0)).
- Estimate our own impact from the stream data (`research.horse_stream_record`) before raising stakes:
  slippage per pound matched against depth at the top three levels.
- In thin greyhound and small-field books, our own order can use up the whole edge.

## 10. Fade only noise: estimate the half-life first
- Model the gap x between price and fair value (in log odds) as Ornstein-Uhlenbeck. Fit
  x(t) = a + b*x(t-1), then theta = -ln b and half-life = ln 2 / theta.
- This applies to the morning steamer and drifter question: a move that reverts by the off is
  pressure, and a move that holds to the BSP is information.
- Fit the half-life on `betfair_live_marks` by code and by liquidity before fading any move.

## 11. Size by information (Kelly = KL divergence)
- Kelly growth per bet G* = p*ln(p/c) + (1-p)*ln((1-p)/(1-c)), which is KL(p||c). Bets to double are
  about ln 2 / G*.
- Rank candidate bets by G*, not by points of edge. A small edge on a short price can ask for a huge
  stake and give little growth.
- Use a quarter to a half of Kelly, never more than full Kelly. Half Kelly keeps about 75% of the
  growth (a property of the growth curve, not a sourced figure).
- Cross-check against the owner's fixed staking rules in TRADING.md. These do not replace them.

## 12. Correlated bets: limit the group, not the bet
- Bets in the same race are mutually exclusive, and bets on one day share going, draw bias and the
  model's errors.
- Simulate the day's book as one bet, using a Gaussian copula with a shared shock rho fitted from
  daily P&L. Set limits so the 1 in 20 bad day is survivable.
- Compare the result with the day loss limits (`DESK_*`, the GBP1,000 greyhound limit). Changing a
  limit is the owner's decision.

## 13. Tail risk of a day: Monte Carlo expected shortfall (new)
- ES at 97.5% = the average loss over the worst 2.5% of simulated days. Simulate each race in a day's
  book from the model's own probabilities (winners drawn per race, so runners in one race are not
  independent), sum the day's P&L, repeat 10,000+ times.
- Use it to test whether a day loss limit (the GBP1,000 greyhound limit, `DESK_*`) sits inside the real
  tail. Check the simulation against the realised daily P&L in the trader dashboard before trusting it.
- Nothing in the repo computes ES yet; `model/abm` is race simulation only.

## 14. Self-exciting order flow: Hawkes process (new)
- lambda(t) = mu + sum alpha * exp(-beta (t - t_i)): each matched trade raises the chance of the next.
  Branching ratio alpha/beta near 1 means a steam feeds itself; well below 1 means a burst that fades.
- Fit on the matched trades from `research.horse_stream_record` (raw stream in S3), by code and liquidity,
  and read it beside the half-life in section 10.

## 15. Bayesian update of a trader's edge (new)
- Keep a posterior on each trader's edge (normal on per-bet CLV or ROI, or beta-binomial on beat-the-SP
  rate) updated daily; report P(edge > 0) and its interval, with a sceptical prior centred on zero.
- It is a monitoring signal, not a pass: the deflated Sharpe gate (`research/overfit.py`) still decides.
  Any stop or stake change from it is the owner's decision.

## 16. Fair value through the noise: Kalman filter - already built, reuse it
- theta_t = theta_{t-1} + K_t e_t: a local-level filter on log odds from the morning book to the off.
- Reuse `model.state_space` (`kalman_filter_runs`, `fit_kalman_params`; see `football/blocks/kalman_form.py`).
  Candidate input to the closing model in `model/race_book.py`; judged on error against the BFSP.

## 17. Order flow imbalance - already built, reuse it
- Delta P = beta * OFI + e: changes in size at the best back and lay predict the next tick.
- `research/micro/features.py` (`_ofi`, `build`) has it. Test it as a guard on top-ups before a new feature.

## Not applicable to us
The following do not apply to us:
- Polymarket's parabolic taker fee and its liquidity-reward score.
- Digital-option implied volatility for crypto strikes.
- Breeden-Litzenberger strike ladders.
- GARCH on tick prices (irregular ticks; sections 10 and 14 cover it), hidden Markov regimes (too few
  independent days per regime), Almgren-Chriss scheduling (our stakes are too small), Kyle lambda (covered
  by section 9).
- Avellaneda-Stoikov inventory quoting (we do not make two-sided markets; revisit only if we do). Betfair charges commission on net market winnings, so use `race_book._net`.

## Definition of done for any use of this skill
- A ledger line in `reports/research_ledger.jsonl` before the run.
- Held-out score against the current baseline: paired error vs BFSP, Brier skill, concordance, with CLV
  reported. Deflated Sharpe at least 0.95 for any staking rule (`research/overfit.py`).
- Nothing here changes `auto_trade.py`, `trading/` or `model/` without the owner's say-so.
