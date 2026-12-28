# racing² - Greyhound SP lay: loss audit and Q&A (21 Nov - 19 Dec 2026)

Asked by the owner, 20 Dec 2026: "What is causing all the losses? Run full audit and Q&A. Did anything change".
Ledger `greyhound-sp-lay-loss-audit-1220` (descriptive, 0 trials). Read-only: S3 reads only, no Betfair key, nothing
placed or changed.

**Sources.** Every figure below comes from `research/queries/done/sp_lay_loss_audit_1220.py` on research-query.yml:
- Sections 1-12: run 50664317333, job 156333897776.
- Section 13 (the control): run 50665486711, job 156337596667. That run's sections 1-12 match the first run line for line.

The inputs are:
- the live ledgers and Betfair's settled profit (`sources/greyhound/sp_lay/live/<day>/ledger.csv`, `reconcile.json`);
- the recorder's books (`betfair_live/<day>/books_greyhound*.csv`);
- the served residuals (`sources/greyhound/sp_offset/served/`, `challenger/served/`).

The backtest benchmark (net ROI win +1.195%, place +2.354%; a day mean +GBP131, SD GBP484) is from
`reports/greyhound_model_review_1207.md`, run 46388754526.

## The answer

1. **The place lays are making the losses; the win lays are not.**
   - Over 29 days the account made +GBP1,680.58:
     - win: +GBP1,594.06
     - place: +GBP86.50
   - Since 8 Dec it is -GBP238.41:
     - win: +GBP387.95
     - place: -GBP626.37
   - On all six days that lost more than GBP450, the place book lost more than the win book.
   - On the eight worst days, place lost GBP3,612 gross and win lost GBP458 gross.
2. **Inside the place book, the shortest prices did the most damage.**
   - Place lays at a place SP under 1.5 were 62 lays (3% of place lays). They cost GBP1,058.77 gross.
   - Those dogs placed 50 times against the 44.3 their SPs implied.
   - Without them the place book is +GBP1,590.60 gross instead of +GBP531.83.
   - This split was found by looking at results, so it is a lead to test, not a rule. The registered test of it reads on 23 Jan 2027.
3. **Most of the rest is the swing this bet carries, not a fault.**
   - On each day, each market lost or won about what the SP's own chances say it should.
   - Across the 58 day-market results, the z scores average +0.20 with an SD of 0.96; a z score of about 1 is the size of swing the SP prices predict.
   - The place book carries 73% of the strategy's variance but made 5% of its profit.
   - Against the backtest, the place shortfall over 29 days is z -1.27, and the whole of the time since 8 Dec is z -1.26. That is roughly a 1-in-10 result if the backtest's edge were real. It is not proof either way.
4. **Nothing in the execution is wrong.** There were no duplicate lays, no lays inside 20 s of the off, no lays on removed runners, and no place lays in markets paying 3 places. Every lay was GBP50 and every lay came from the day's model. There were no block or alert rows. One lay row has status FAILURE; the reconciliation does not count it.

## Did anything change?

The changes to the live trader since it went live, from git history:

| Date | Commit | Change | Effect on what is laid |
|---|---|---|---|
| 7 Dec | cb8342f9 (PR 605) | Place lays only in markets paying 2 places | The books show no place lay in a 3-place market on any of the 29 days |
| 8 Dec | e9498438 (PR 612) | Monthly-refit model in place of the frozen model; cut -0.04647 (frozen -0.04179) | Different picks: about two-thirds to three-quarters of the monthly model's win picks also the frozen model's each day (section 9) |
| 14 Dec | ea3bfa53 | The challenger serve survives a GBGB outage | Serve path only |
| 17 Dec | d42f4da2 (PR 702) | Serve-path guards; voided lays free the limit | No block or alert row since |
| 18 Dec | b9c37969 (PR 715) | Full refit recipe | Takes effect with the January model; nothing changed in December |

Unchanged throughout:
- GBP50 liability a lay
- the GBP1,000 daily limit
- 2% commission
- the laying window (median 592 s before the off, earliest 32 s)
- lays a day
- the pick share of served runners (8.4% to 12.0% each day since 1 Dec)

The mean laid SP rose on 16-19 Dec (win 18.6 to 26.6 against 9 to 16 before). The median barely moved (win 6.6 to 8.0), so a few very long prices raised the mean, not a shift in what is laid.

**Did the model switch cause the losses?** Not in the win market:
- Both models' win picks were scored on paper (every pick at its cut, GBP50, before commission).
- On the days since 8 Dec that both models served: monthly +GBP908.19 against frozen +GBP731.92. The frozen model served nothing on 14 Dec.
- On 1-7 Dec, before the switch: monthly +GBP241.89 against frozen -GBP318.70.
- Their A/E is the same: frozen 0.91 (0.82 to 1.01), monthly 0.93 (0.85 to 1.02).

The place market could not be scored on paper here. The live place A/E moved from 0.96 (0.87 to 1.04) on frozen days to 1.00 (0.94 to 1.06) on monthly days. The difference in return a lay has Welch t -0.78, which is inside the noise.

## The record (Betfair's settled profit, net of commission)

| Period | Days | Net | Win | Place | Net / liability | Losing days | Day mean | Day SD |
|---|---|---|---|---|---|---|---|---|
| 21 Nov - 7 Dec (frozen model) | 17 | +1,918.99 | +1,206.11 | +712.87 | +1.748% | 6 | +112.9 | 525.5 |
| 8 - 19 Dec (monthly model) | 12 | -238.41 | +387.95 | -626.37 | -0.296% | 4 | -19.9 | 344.9 |
| All | 29 | +1,680.58 | +1,594.06 | +86.50 | +0.883% | 10 | +58.0 | 457.1 |

19 Dec is now reconciled: -479.02 (win -48.12, place -430.90).

The books reproduce Betfair's gross to within GBP0.40 on every day-market but four:
- 21 Nov place: GBP28.80
- 23 Nov place: GBP55.28
- 25 Nov win: GBP28.95
- 14 Dec place: GBP43.20

These are the 18 lays with no settled BSP in the books. Betfair's figure is the one used.

## Edge against luck

A/E is the laid dogs' winners (placers) against the chance their SP gave; below 1 is the edge. The interval is 90%, by day.

| Period | Market | Lays | A/E | 90% | Gross | Gross / liability | z vs backtest |
|---|---|---|---|---|---|---|---|
| Frozen days | win | 1,106 | 0.90 | 0.80 - 0.99 | +1,369.95 | +2.48% | +0.63 |
| Frozen days | place | 1,078 | 0.96 | 0.87 - 1.04 | +967.69 | +1.80% | -0.47 |
| Monthly days | win | 806 | 0.94 | 0.86 - 1.02 | +520.69 | +1.29% | -0.13 |
| Monthly days | place | 798 | 1.00 | 0.94 - 1.06 | -435.86 | -1.09% | -1.42 |
| All | win | 1,912 | 0.91 | 0.85 - 0.98 | +1,890.64 | +1.98% | +0.40 |
| All | place | 1,876 | 0.97 | 0.92 - 1.03 | +531.83 | +0.57% | -1.27 |

What the table shows:
- **Win:** the edge shows (interval below 1) and the book is running ahead of its backtest.
- **Place:** no edge is visible live. The backtest said +2.43% a lay on 64,613 two-place picks (ledger `greyhound-sp-lay-place-short-1216` result). Live it is +0.57% gross.

## Where the place losses sit (place SP bands)

| Band | Frozen days: lays, A/E, gross | Monthly days: lays, A/E, gross |
|---|---|---|
| 1.0 - 1.5 | 36, 1.04, -231.06 | 26, 1.25 (1.12 - 1.38), -827.71 |
| 1.5 - 2 | 183, 1.00, -77.80 | 120, 0.90, +833.53 |
| 2 - 3 | 355, 0.94, +765.62 | 258, 1.08 (0.94 - 1.21), -816.53 |
| 3 - 5 | 286, 0.89, +551.90 | 213, 0.93, +269.76 |
| 5+ | 218, 1.03, -40.97 | 181, 0.91, +105.09 |

**Why short place lays hurt.** At a fixed GBP50 liability, every dog that places costs GBP50. At a place SP of 1.3, the SP says the dog places 77% of the time. These dogs placed 88% of the time on monthly days (23 of 26).

The win book's monthly losses sit at 3-5 (-279.53, A/E 1.10) and 12-20 (-242.71, A/E 1.69). Both are inside their intervals. Tracks, traps and hours (section 6) show the spread that chance gives across 16 tracks; none is read as a cause.

## The daily limit

| Day | Lays held, never laid | Gross they would have made | Effect |
|---|---|---|---|
| 4 Dec | 14 | +66.02 | Cost money |
| 5 Dec | 29 | -296.63 | Saved money |
| 19 Dec | 24 | +462.48 | Cost money |

- The limit holds the next lay once the settled net, less every open lay at its full liability, would pass -GBP1,000. A dog laid in both markets counts at GBP100, so holds start when the day is about GBP500 down.
- On 19 Dec the held picks would have turned -455.21 gross into +7.27 gross.
- Across all three days the holds gave up +GBP231.87 gross. This is the limit working as designed.

## Is our own money moving the SP?

- **Win markets: not shown.**
  - Laid dogs' SPs finish further from the last book than unpicked runners' do (+0.041 in log against the best back).
  - The other model's picks that were never laid drift the same way: laid less never-laid picks is -0.013 (SE 0.013) against the best back.
  - So the drift comes from which dogs the model picks, not from our lay. Against the mid price the gap is +0.057 (SE 0.017), but the mid depends on the lay side's spread. The two measures disagree, so no effect is claimed.
- **Place markets: not measurable with what is recorded.**
  - The only never-laid place picks are the held and skipped ones, which come from removed-runner races and bad days. They are no control.
  - The money taken at SP (`sp_lay_taken`) is empty in the books: no data found.

## Q&A

**Is the strategy broken?** No.
- The win lay's edge shows live (A/E 0.91, interval below 1).
- The place lay's edge does not show live.
- Neither result is the registered reading. That comes on 23 Jan 2027 (`greyhound-sp-lay-place-forward-1207`, days 8 Dec - 21 Jan).

**Is it just bad luck?** The day-to-day swings are what this bet always carries. The place shortfall against the backtest is about a 1-in-10 result if its edge were real. That is unlucky, or the place edge is thinner live than in the backtest. Twelve days cannot tell these apart.

**Did the switch to the monthly model on 8 Dec cause it?**
- Not in the win market: the monthly model's paper win picks did as well as the frozen model's or better, on the same days.
- In the place market: unknown, and the change in place A/E is inside the noise.
- The registered switch check reads on 8 Jan 2027 (`greyhound-challenger-switch-1207`, with its revert branch).

**Why did 19 Dec lose GBP479?**
- The place book lost GBP430.90: 25 placers against 20.5 expected.
- The limit then held 24 picks that would have won GBP462.

**Why are the losing days so large?** Fixed GBP50 liability on short prices. A place lay at 2.0 risks GBP50 to win GBP50. Five extra placers in a day is GBP250-500.

**Is there a bug?** None found in 3,807 lay rows (section 11).

**What could cut the volatility?** These are options for the owner. Each is found by looking at live results, so each would need its own registered test before a change:
- **Pause the place lays.** Over these 29 days that removes 73% of the variance for 5% of the profit. The backtest says place carried the larger edge, so this is a judgement on the live evidence against the backtest.
- **Skip place prices under 1.5.** The registered test (`greyhound-sp-lay-place-short-1216`) found no pre-off place price in Betfair's files. Its stream-data version (`greyhound-sp-lay-place-short-stream-1216`) and Part B (23 Jan) are the route.
- **Lower the place liability only.** Variance falls with the square of the stake.

**What happens next without any change?**
- 23 Jan 2027: the place lay's forward read, and the skip-short Part B.
- 8 Jan 2027: the switch check.
- 1 Jan 2027: the first full-recipe refit.
- The live lay carries on as it is.
