# racing² football - preregistration: the line-up trader at the recorded books

Registered 30 Nov 2026 before any score: `football-lineup-trader-1130` in `reports/research_ledger.jsonl`.
The owner, 30 Nov 2026: "register the line-up trader paper test". Paper only; nothing reaches Betfair.

## Why
- Line-up news is real signal. The confirmed eleven's goals plus-minus against the expected one predicts Betfair's
  move from 60 minutes to the close (slope 0.10, 0.065 to 0.134, both months; `football_lineup_late_move`, run
  42463318516).
- Our old line-up feed was too late: API-Football holds the elevens about 28 minutes before kick-off (389 matches,
  10th-90th percentile 27.7-28.6; `football_news_timing`, run 45782310215).
- Sportmonks holds them earlier: confirmed elevens a median 59 minutes before kick-off (69 in the Premier League, 64
  in the Championship), 30 minutes ahead of API-Football on 57 paired matches. It also has a predicted eleven 3 hours
  or more out in the bigger leagues (82% of its predicted starters start). Source: run 46142978116, 28 Nov.

## Data
- `football/lineup_watch.py` runs beside the football trader (football-trade.yml). Every minute it reads each match
  in Sportmonks' plan kicking off within 120 minutes, and keeps a record whenever the eleven or the
  `lineup-confirmed` flag changes.
- The football feed's recorded Betfair books (`football/exchange/<day>/`), the same books the other football trials
  are scored at.

## Rule (frozen)
1. **Surprise.** For each side: the confirmed eleven's summed goals plus-minus minus the baseline's.
   - The baseline is Sportmonks' last predicted eleven before the flag, or, where it has none, the share of starts
     in the side's previous five matches.
   - Players are matched to API-Football by name within the team. An unmatched player counts as 0, the average.
   - Ratings come from `fit_gpm`, using matches before the month.
   - The match's surprise is home minus away.
2. **Entry.** The first recorded book at least 1 minute after the flag first shows. Back the side the surprise
   favours, at its best back price.
3. **Exit.** Lay it at the last recorded book before the off, at the best lay price. The result is greened:
   back / lay - 1. Commission is 2% on a gain.
4. **Cells.**
   - |surprise| > 0.2 (headline);
   - |surprise| > 0.1.

   Two rules are counted in the ledger.

## Reading (once)
- **When:** at 300 headline trades or on 31 Mar 2027, whichever is first. Until then only the counts and the
  descriptive correlations are shown; no return is reported.
- **Pass needs all of:**
  - the mean return above zero;
  - its 95% interval, resampled by match day, above zero;
  - both halves (odd and even ISO weeks) above zero;
  - the deflated Sharpe of the daily returns at least 0.95, with every football rule in the ledger counted.
- **If it passes:** it becomes a candidate for small real stakes, the owner's decision.

## Scored
`research/open_close/football_lineup_trial.py`, in `football-trials.yml` (Tuesday and Friday). From 1 Dec 2026.
