# Verdict on the residual member and the second stage - racing², 24 Dec 2026

Both findings stand offline. Neither is yet a reason to change a price or a bet. No leak was found by anyone, or by me.
The largest gap was missed by all four reviewers: the live days were priced by older models, not by the one served now.
Folder R = rev. My scripts and outputs are in R/atk_judge (jd, ss, st, nocurve; .py and .txt).
At 12:40 UTC both live runs were still going (51573577764 residual, 51578005422 second stage). I read no live result.
Sample A is Apr 2025 to Mar 2026 (the served recipe); B is 2024. Ranges are 90% intervals. Cross-entropy (CE) is x1000 a race. Lower error and lower CE are better.

## What stands
- **The residual member is real and survives age.** My own frozen fits on the 118 served features and the price's shape, less the memory price (st.txt):
  - 4-6 months old: error -0.0064 (-0.0074 to -0.0056). Beyond the curve -0.0034.
  - 7-9 months old: -0.0090 (Jan-Mar 2026) and -0.0059 (Oct-Dec 2025). Beyond the curve -0.0036 and -0.0031.
- **It does not need inputs the morning lacks.** The 85 inputs held in the same form at 03:00 keep 92% to 98% of the gain in the three fits that include 2024 (st.txt).
- **The second stage's forecast gain is real.** My read of the scored files (ss.txt), less the two-weight model: G1 -3.06 (A), -3.98 (B); G2 -3.50, -4.43.
- **The second-stage live script is now fair to run.** The first run hung after its fit; the ledger's 11:44 amendment records it and nothing was read.
  I checked the repair in the code: spawned workers, plan cache emptied for each arm, facts matched to the plan's own runner order, history two days back, same draws for both arms.
- **The draft serving code matches the research prices** to 2e-16 (R/draft_serve/check/rehearse.txt). It is off by default.

## What is weaker than stated, and by how much
1. **Size of the residual gain.** The headline is -0.0065 (A) and -0.0084 (B). Much of it is a refitted price curve.
   The information part is about -0.003 in A and -0.005 to -0.006 in B on the served features. In A that is 35% to 55% of the gain. Quote it against the curve control.
2. **The curve part does not help the market blend.** On its own it made CE worse in all four of my frozen reads: +0.30, +0.31, +0.96, +0.44 (st.txt).
   So the whole frozen member moves CE by only -0.49, -0.33, +0.22 and -0.02. Expect the live price reading to pass more easily than the morning or money readings.
3. **Winners.** Brier skill is flat, not better. One reviewer found it resolved worse against the control in A (-0.00071), from fits that began with four months of history.
   In my four frozen fits in st.txt no Brier difference between the full member and either the memory or the control was resolved. I read it as neutral.
4. **The "price level fault" under 4 is mostly not the member's.** The memory price already has it: 0.966 and 0.974 in A against 0.963 and 0.976 with RH (R/atk_rebuild/level2.log).
   The member does make prices of 64 and up too long: 1.121 to 1.160 in A at 64-200.
5. **GBP76 and GBP89 a day are not forecasts of income.** They are entered at a morning average nobody was offered. Use them only to compare arms.
6. **"The facts work" needs the shape arm.** The prices' shape alone gave a fifth of G1's gain offline (G0 -0.67 of -3.06) and about a third in the reviewer's frozen form.
7. **The two gains overlap.** RH takes about 19% (A) to 35% (B) of G1's money gain (reviewer's figure, not re-run). Do not add them.
8. **118 inputs, not 120.** Two were listed twice.

## The gap nobody raised: which price the live days used
- The current recipe (gate_fxhm) was served only from the runs after its merge on 22 Dec, 13:49 UTC (ledger serve-fxhm-1222). Every day in both live tests is before that.
- The recipes were: sectionals from 24 Oct (an older one before), market rating on 14 Nov's card, stack from 15 Nov, gate_stn from 22 Nov, and the all-weather correction on top from 8 Dec.
  (Ledger serve-sectionals-1023, serve-market-rating-1113, serve-stack-1114, serve-stn-1121, serve-aw-member-1207.) So the fits meet a price they were not fitted on.
- I measured it by fitting on gate_fxhm to Sep 2025 and reading Oct 2025 to Mar 2026 on three prices of the same runners (jd.txt, ss.txt):

| read on | residual: error | beyond curve | CE | second stage (stand-in): CE | beyond shape |
|---|---|---|---|---|---|
| gate_fxhm (now served) | -0.0086 | -0.0032 | -0.64 | -2.00 | -1.13 |
| gate_fx (one change earlier) | -0.0088 | -0.0032 | -0.70 | -1.95 | -1.16 |
| base (an older blend, error 0.3896 against 0.3643) | -0.0073 | -0.0028 | -0.27 | -0.96 | -1.05 |

- The error gain and the facts carry over. The CE gain about halves on the oldest price. By this measure the live tests are not flattered; if anything they are harder, most of all in the early weeks.
- This settles a contradiction. One reviewer said a member cannot move between base prices. That was a 2024 fit on another recipe. Small recipe changes are harmless; large ones are not.
- Not measured: the all-weather correction sitting inside the live price from 8 Dec. It fixes part of the same miss, so the member could correct it twice.

## What must be fixed or printed before the live results are believed
1. Print both live results by served recipe: to 13 Nov, 14-21 Nov, 22 Nov to 7 Dec, 8-21 Dec (second stage also to 23 Oct). In the last, split all-weather from the rest. Descriptive; the registered readings stay.
2. Judge the residual test on each form less the control, and on CE. Error less the layer alone is not enough.
3. `resid` reads "Irish race" from Betfair's price file, published after racing. Checked in the code: a fault for serving, not a result leak. `resid_srv` does not use it.
   So prefer `resid_srv`. If `resid` is ever served, take Ireland from the track, and leave out the calendar month.
   Its history also counts yesterday's results, which the 03:00 run lacks. One reviewer found about 0.0001 to 0.0002 of cost in the memory; the features were not measured.
4. Say now that the residual placebo rule can fail on noise: offline, placebo less control was -0.0001 in B, resolved. A miss of that size is not a leak, but the registered verdict must still be recorded.
5. In the second-stage result, claim the facts only if learned beats shape. Run its placebo through the money rule too, as memory-as-served-1224 did; today it tests the forecast only.
6. These days have been read before (memory, spread, forecast price). A pass is support, not a clean confirmation. The deflated Sharpe bar of 0.95 still stands for adoption.
Already repaired in the repository today: the hang (427fb9c4) and the raw price in non-runner updates (29a54320).

## What to serve first if the live results pass
1. **The miss memory first**, with its own all-weather refit. It already passed as the morning would hold it: error -0.0067, GBP+24.56 a day, deflated Sharpe 0.753 (memory-as-served-1224). It needs the owner's word.
2. **Then the residual member, in shadow only**, as `resid_srv` on the 85 inputs, fitted on the served recipe's own out-of-sample prices, with a year or more of history.
   Write a second shadow column with its curve taken off. In my reads that kept CE (-0.64, -0.24, -0.48, -0.54) for a smaller error gain of about -0.002 (nocurve.txt). Register the choice first.
   Replace the price only after the stored-card parity check and a refitted all-weather correction.
3. **Then the second stage, as a forward shadow** on the price then served. Fit it on that price, not on today's. Refit both when the price recipe changes; quarterly otherwise is a judgement, not a tested result.
- Any price replaced before 28 Feb changes what the spread-aware forward test replays (R/draft_serve/SERVE.md). The owner should accept that or wait.

## What would change my mind
- Against the residual member: `resid_srv` less control not below zero live, or its CE gain missing from 22 Nov on, when the served price was close to today's.
- For replacing the price: the card build keeps most of the table's gain on stored cards, and CE and money pass, not error alone.
- Against the second stage: learned no better than shape, or fills 2.4 (A) to 3.1 (B) points worse than the live rule's on all its money (reviewer's break-even).
- For the second stage: both readings pass, the gain holds from 22 Nov on, and a money placebo earns nothing.
- Back to doubt on everything: any input found to differ between the 03:00 card and the table in a way that carries the gain.

## Not checked
The live results, stored-card parity, the feature code's timing (read by a reviewer, not re-run by me), and the money figures. My second stage used nine stand-in facts, not G1's 23, and no jockey in the memory.
