# racing² - US form block from the HRN results, read once beside the BSP

Ledger `us-benter-hrnform-1205`, one trial. Read 4 Dec 2026, run 47348315647 (us-hrnform.yml, MODE read, attempt 1,
commit d95ca7c). Every figure below is from `us-benter-hrnform-1205_read_run47348315647.json` in this folder.

**Result: fail. The block adds nothing to the BSP.** The winners' log loss is 0.45 millinats a race worse with the
ten form columns than with the BSP alone, on 5,846 scored races (90% interval -0.44 to +1.32). The prior was a null:
HRN's speed figure is public and the price already holds it.

## The read

| | Fit fold, 1 May - 31 Aug 2026 | Score fold, 1 Sep - 30 Nov 2026 |
|---|---:|---:|
| Races | 7,170 | 5,846 |
| Runners | 51,979 | 44,133 |
| Log loss, stage A (beta x log BSP chance) | 1.56758 | 1.60921 |
| Log loss, stage B (stage A + the block) | 1.56681 | 1.60966 |
| Block likelihood ratio (10 df) | 10.98 (p 0.36) | -5.23 |

- Beta alone: 0.9959 (se 0.016). The BSP as it stands scores 1.60912; a uniform field 1.98817.
- Delta log loss per race, stage B minus stage A: +0.000447, 90% whole-race bootstrap -0.000441 to +0.001318,
  one-sided p 0.791. Pass needed the interval wholly below zero and the out-of-sample likelihood ratio above zero.
- Shuffled control (the block's rows dealt again within each race, seeds 11 and 12): +0.002785 a race, 90% 0.001356
  to 0.004289, out-of-sample likelihood ratio -32.6. No gain, as it must be. Its fit-fold likelihood ratio is 26.8
  on 10 df, a 1-in-350 draw for noise. It is one seed, as registered, and was not drawn again. The same shuffle on
  fixture races gives a mean of 9.9 over 200 seeds, so the shuffle is a fair null.

| Column | Coefficient | se | Coefficient / se |
|---|---:|---:|---:|
| log p_bsp | 1.0003 | 0.0186 | 53.8 |
| spd_last_z | 0.0056 | 0.0230 | 0.2 |
| spd_best3_z | -0.0015 | 0.0237 | -0.1 |
| spd_none | 0.0804 | 0.0516 | 1.6 |
| days_since | 0.0416 | 0.0300 | 1.4 |
| runs | 0.0555 | 0.0402 | 1.4 |
| fin_last | -0.0643 | 0.0662 | -1.0 |
| surf_switch | 0.0322 | 0.0438 | 0.7 |
| dist_switch | 0.0661 | 0.0361 | 1.8 |
| tr_wr | -0.0577 | 0.0438 | -1.3 |
| jk_wr | 0.0279 | 0.0431 | 0.6 |

## The data behind it

History (us/form_history.py), 6 Feb - 30 Nov 2026: 154,042 HRN result rows in, 154,042 starters out, none dropped.
20,564 races on 2,311 track-days at 32 tracks, 37,313 horse names. 82,184 placed rows, 74,993 with a speed figure
(91.3% of the placed, 48.7% of all: the also-rans line carries no figure and no position). Trainer on 153,893
rows, jockey on 153,848, surface on 153,528, distance and class on all. 2 names appear twice on one day.

Join to Betfair on date, track, race number and horse name:

| | Races | Runners with a BSP |
|---|---:|---:|
| Betfair, 6 Feb - 30 Nov 2026 | 20,014 | 146,259 |
| At the 15 track spellings with no HRN slug | 2,302 | 14,978 |
| At the 32 spellings with a slug | 17,712 | 131,281 |
| - two Betfair markets for one race | 2 | 15 |
| - race not on the HRN card | 7 | 59 |
| - a runner not on the HRN card | 8 | 62 |
| Joined whole | 17,695 | 131,145 |
| - no winner in the Betfair result | 1 | |
| - dead heat | 33 | |
| In the logit | 17,661 | 130,871 |

Every mapped track-day had an HRN card, and 99.94% of runners there were found by name. The join by track is in
the run file (`join.by_track`). The 2,302 races without a slug: Belterra Park 369, Louisiana Downs 351, Belmont At
The Big A 257, Fort Erie 211, Canterbury Park 195, Will Rogers Downs 193, Prairie Meadows 205 (two spellings),
Hawthorne 155, Sunland Park 136, Los Alamitos 100, Emerald Downs 67, Lone Star Park 57 (two spellings), Far Hills 6.

Coverage of the joined runners (before the one-winner filter):

| | Before the fit fold | Fit fold | Score fold |
|---|---:|---:|---:|
| Races | 4,656 | 7,179 | 5,860 |
| Runners | 34,844 | 52,050 | 44,251 |
| With an earlier run held | 54.1% | 83.7% | 88.7% |
| With a last speed figure | 35.6% | 68.3% | 75.9% |
| With a figure in the last 3 runs | 35.6% | 66.5% | 72.0% |
| Median earlier runs | 1 | 2 | 4 |
| Trainer with an earlier run | 93.3% | 99.0% | 99.4% |
| Median trainer runs | 15 | 57 | 103 |

Leak check, before any Betfair price or result was loaded: the HRN results of 14 Mar, 13 Jun and 17 Oct 2026 were
replaced with noise. 0 of 863, 979 and 986 card runners moved on the day; 14,039, 16,278 and 17,734 moved in the 45
days after, so the scramble was live.

## What it closes and what it does not

- Closed: this block on this history. HRN's figure, last finish, days off, the two switches and ten months of
  trainer and jockey records say nothing the BSP does not. Nothing is bet on it.
- Not closed: form in general. A figure exists only for the placed, the median runner had 2 earlier runs in the fit
  fold, and no class, pace or sire term was in the ten columns.
- Longer history: the interval's half-width is 0.88 millinats on 5,846 races. A gain of 0.2 millinats a race needs
  about 113,000 scored races, roughly five years at the 21,700 joined races a year this join gives. Depth for the
  features is nearer: the archive now reaches back to 6 Sep 2025 (76,841 result rows before 6 Feb 2026). They were
  not used here, as registered. A second block on that longer history is a new registration and a new trial.
- December 2026 onward was dropped at load and is unread.

Not verified: HRN's terms of use; that the evening page's jockey and surface equal the morning page's (held together
on 17 track-days only, in December); whether two horses share a name in the archive (the horse is its name).
