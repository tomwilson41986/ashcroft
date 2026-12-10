# Tom US Model at the early price: design

The owner, 9 Dec 2026: "how would our Tom US model if we had been betting it? Look at available prices vs our BFSP
prediction", and later the same day: "look at straight backs using our model too. 10 mins out, 8 mins out, 5 mins
out, 2 mins out." Registered as us-tom-earlyprice-1209 (reports/research_ledger.jsonl) before any figure was read.
No result is in this file; the read runs once on us-tom-early.yml.

We take the Tom US Model's walk-forward prices (tom_oos, run 48313733267, scored folds only, nothing refitted) and
join them to the Betfair Historic BASIC tables on market and selection. The forecast BSP is 1 / p_tom_blind as stored.

| mark | price from | back where | lay where |
|---|---|---|---|
| T-60, T-15 | parsed table, age from the bundle | price > (1 + t) x forecast | price < (1 - t) x forecast |
| T-10, T-8, T-5, T-2 | the bundle pass itself | price > (1 + t) x forecast | price < (1 - t) x forecast |

Thirty-six rules: 6 marks x 3 thresholds (10%, 20%, 30%) x 2 sides. Backs are GBP1 straight backs. Lays are
backer-staked GBP1, so the liability is price - 1. The parsed tables hold no price at 10, 8, 5 or 2 minutes, so we
read it from the bundle with latebook's step-1 pass at the new marks. That pass costs the same as latebook's, so no
fallback mark is used.

A price is taken only if it sits in 1.01-1000 and last changed within 5 minutes of the mark (us/latebook.py's
FRESH_MIN). An unknown age is not taken. A race where a non-runner was trading at the mark is not traded at that mark,
because BASIC holds no reduction factor. Dead heats are dropped.

We measure each rule on CLV (back o / BSP - 1, lay 1 - o / BSP), P&L at the taken price after 5% commission on each
market's net, and the trade (take at the mark, hedge at the BSP). Intervals are 90% over whole markets. Year, price
band, track and the pp_vol liquidity shares (markets under GBP 500 and GBP 2,000) are descriptive. Backing the
model's top-rated runner at each mark is a descriptive baseline, not a rule. Every mark sits in one table, T-60 to T-2.

A rule passes only with CLV and P&L intervals both above zero, a deflated Sharpe of 0.95 or more with every US trial
counted (us/gate.py), and Holm across the 36 rules. A pass is a candidate for paper trading, not a bet.

A last traded price is not proof that a stake could have been matched. BASIC holds no volume and no offer, so the
price may be on either side of the spread. I expect T-60 to hold few bets: only 13% of runners had a T-60 price in
us-latebook-step1-1205, with a median age of 40 minutes.

The live GBP2 bettor's prices (us/review/bets_2026-12-03 to 07) cannot be set against the T-2 price: BASIC ends on
3 Oct 2026. The run checks the dates and reports the overlap either way.

    gh api -X POST repos/tomwilson41986/ashcroft/actions/workflows/us-tom-early.yml/dispatches -f ref=claude/us-tom-early-1209
