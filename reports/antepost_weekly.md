# racing² - Ante-post weekly look-back

How the turn-up model's ante-post picks would have done on GB/IE races run since 25 Oct 2026. These are races the
models never saw: the Historic Data bundle's last race is 24 Oct. Rerun every Monday at 08:37 UK by a scheduled task
(the owner, 4 Dec 2026: "add the spread filter and rerun it weekly"). Code: `antepost/recent.py`.

**The picks:**
- A pick is a horse's first daily snapshot between 60 and 14 days out with P(ran) of at least 0.6.
- Its book must be two-sided and no wider than 20% (best lay / best back).
- Each pick is backed GBP1 at the best back.

**Each pick is scored two ways:**
- **Hold:** laid at the SP if it ran; the stake is lost if it didn't run, and void if Betfair removed it.
- **Trade out:** laid back at the best lay on the last look before the market closes, the daily snapshot 3 to 2 days
  out. If the horse can't be laid there, it is held and scored as hold. If there is no snapshot there (a recording gap),
  the trade-out is not scored.

**The exit rule was corrected on 28 Dec 2026** (`reports/antepost_review_1228.md`). Rows marked "old exit" used the last
snapshot on which the horse could be laid, which is known only afterwards. Their trade-out figures are superseded by
the "corrected" row; their hold figures are unchanged.

**The comparison:**
- The field is every eligible horse, with no P(ran) bar.
- The resting-order replay is `antepost/paper.py`.

**This is a look back, not a test.** The sample is small, and nothing here is registered or traded.

| Run date | Run | Races in window | Picks (races) | Picks: hold | Picks: trade out | Field: hold | Field: trade out | Resting orders |
|---|---|---|---|---|---|---|---|---|
| 2026-12-04 (old exit) | [47335433916](https://github.com/tomwilson41986/ashcroft/actions/runs/47335433916) | 11 | 9 (4) | +GBP0.37 (+4.1%; -39% to +39%) | -GBP1.14 (-12.6%; -46% to +14%) | -GBP1.67 (-12.9%) on 13 | -GBP3.94 (-30.3%) on 13 | 9 placed, 3 filled, -GBP0.98 (-32.6%) |
| 2026-12-07 (old exit) | [47782153205](https://github.com/tomwilson41986/ashcroft/actions/runs/47782153205) | 13 | 9 (4), no new picks | +GBP0.37 (+4.1%; -39% to +39%) | -GBP1.14 (-12.6%; -46% to +14%) | -GBP1.67 (-12.9%) on 13 | -GBP3.94 (-30.3%) on 13 | 9 placed, 3 filled, -GBP0.98 (-32.6%) |
| 2026-12-14 (old exit) | [49245986617](https://github.com/tomwilson41986/ashcroft/actions/runs/49245986617) | 14 | 9 (4), no new picks | +GBP0.37 (+4.1%; -39% to +39%) | -GBP1.14 (-12.6%; -46% to +14%) | -GBP1.67 (-12.9%) on 13 | -GBP3.94 (-30.3%) on 13 | 9 placed, 3 filled, -GBP0.98 (-32.6%) |
| 2026-12-21 (old exit) | [50762000628](https://github.com/tomwilson41986/ashcroft/actions/runs/50762000628) | 16 | 9 (4), no new picks | +GBP0.37 (+4.1%; -39% to +39%) | -GBP1.14 (-12.6%; -46% to +14%) | -GBP1.67 (-12.9%) on 13 | -GBP3.94 (-30.3%) on 13 | 9 placed, 3 filled, -GBP0.98 (-32.6%) |
| 2026-12-28 (old exit) | [52258298161](https://github.com/tomwilson41986/ashcroft/actions/runs/52258298161) | 24 | 16 (8): 9 settled, 7 new on Christmas races not yet scorable | +GBP0.37 (+4.1%; -39% to +39%) on the 9 settled | -GBP1.14 (-12.6%; -46% to +14%) on the 9 settled | -GBP1.67 (-12.9%) on 13 | -GBP3.94 (-30.3%) on 13 settled | 16 placed, 3 filled and settled, -GBP0.98 (-32.6%) |
| 2026-12-28 (corrected) | [52266194901](https://github.com/tomwilson41986/ashcroft/actions/runs/52266194901) | 24 | 16 (8): 9 settled, 7 pending | +GBP0.37 (+4.1%; -39% to +39%) on 9 | -GBP0.22 (-2.4%; -42% to +30%) on 9 | -GBP1.67 (-12.9%) on 13 | -GBP3.02 (-23.2%; -56% to +22%) on 13 | 16 placed, 3 filled and settled, -GBP0.98 (-32.6%) |

Note 2026-12-07: the weekend's two ante-post races gave no picks and no field horses.
- Betfair Tingle Creek Chase (5 Dec): its ante-post market was first recorded inside 14 days of the race, so there was no snapshot 60-14 days out.
- Becher Chase (5 Dec): 9 snapshot days 60-14 days out (351 active runner-days), but no horse ever had a lay on offer, so none had a two-sided book.

Note 2026-12-14: the December Gold Cup (Cheltenham, 12 Dec) gave no picks and no field horses. Its ante-post market was first recorded 17.7 days out (24 Nov), leaving 4 snapshot days in the 60-14 day window. Over those days only 2 of its 124 active runner-days had a two-sided book, both at a spread of about 109%, far wider than the 20% filter.

Note 2026-12-21: the two Ascot races of 19 Dec gave no picks and no field horses. Both ante-post markets were first recorded about 17.7 days out (1 Dec), leaving 4 snapshot days in the 60-14 day window.
- Howden Silver Cup: 104 active runner-days in the window, a lay on offer on only 2 of them, and no two-sided book with a traded price.
- Ascot Rotary Club Festive Handicap Hurdle: 160 active runner-days in the window, 6 two-sided books, spreads 65% to 367% (median 231%), none within the 20% filter.

Note 2026-12-28 (corrected the same day: 4 races, not 3, and the runner detail): 7 new picks in 4 races, none of them scorable yet. The totals above cover the 9 settled picks; the run's own totals (trade out -GBP0.90 on 14 picks, field -GBP3.33 on 22) include the Christmas exits below and are not used.
- New picks: King George Chase (26 Dec): Kitzbuhel, Lulamba, Banbridge, Final Demand. Paddy Power Chase (27 Dec): Shuffle The Deck. Future Champions Novice Hurdle (27 Dec): Love Me Tender. Paddys Rewards Club Chase (27 Dec): Kopek Des Bordes.
- Recording gap: no ante-post snapshots from 15 to 24 Dec. from 10:19 UTC on 15 Dec to 24 Dec, and twice on 26 Dec, live-record.yml's jobs were given to another runner (vultr-us-paper) and its UK-server guard stopped them (the runner name read on 12 of those failed runs); the runs on 25 Dec, the evening of 26 Dec and 27 Dec were on the UK server and took the snapshot. The 07:01 run on 15 Dec succeeded, but the morning run doesn't take it. So every new pick's exit is its 14 Dec snapshot, 12-13 days before the race, not the last day its market was open. Its trade-out return is not scored here.
- No outcomes: the race-day prices (betfair_prices) end on 22 Dec, so all 8 Christmas races are unjoined and the hold returns are unknown. They should settle in a later run.
- Picks were not affected by the gap: every pick day is on or before 12 Dec. Picks for races in early to mid January may start later than they would have, as their first eligible days fall in the gap.

Note 2026-12-28, corrected run: of the 9 settled picks, 7 were laid on the last look and 2 (Blueking D'oroux, Salver) could not be and were held. Of the 7 pending, the 4 King George picks have no snapshot 3 to 2 days out (the recording gap), so their trade-out will never be scored; the 3 picks of 27 Dec could not be laid on 25 Dec and will be scored as hold. Nine picks in 4 races say nothing about whether the rule works.
