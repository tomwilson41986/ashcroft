# Serving the residual member (draft, 24 Dec 2026; nothing here is switched on)

**What it is.** `model/residual_member.py` applies the arm `resid_srv` of residual-live-1224 to the price with the miss memory. It has 118 served features (the script's own count; the brief says 120, two were chosen twice) and 6 numbers of the race's price shape. Features are the served model's own, so the card's frame already holds them all (118 of 118: `check/one_card.py`).
**Switches.** `RESIDUAL_MEMBER_FILE` (the meta file) writes `predicted_bfsp_residual` beside the price. `RESIDUAL_MEMBER_REPLACE=yes` puts it in `predicted_bfsp`, the price before it in `predicted_bfsp_pre_residual`, and only where `MISS_MEMORY_REPLACE=yes` too. Both unset: nothing changes. Set them in predict.yml, predict-evening.yml and predict-now.yml together.
**Apply.** `patch -p1 < hook.patch`, then the two new files. `raw_price.patch` is a separate fix to an older fault (last section).
**Same as the research.** Fitted on Apr 2025 to Jan 2026 and applied to 1 Feb to 27 Mar 2026, the draft's prices equal the research code's to 2e-16 (`check/rehearse.txt`; 13,325 runners, 1,557 races). Error there 0.3534 to 0.3435. Those months were read before: this checks the code, it is not a new result.

## Where the card differs from the results table
Fit rows come from the results table. Which of the 118 inputs each card field reaches was traced by changing one field at a time on a made-up history (`check/trace.txt`; mechanics only). Gain shares are the rehearsal fit's.

| Card field | How it differs (ledger) | Inputs reached | Gain |
|---|---|---|---|
| Weight before the claim | differs by the claim on 21.3% of runners (card-inputs-swap-1110) | `weight_vs_avg`, `et_win`, `et_rank` | 2.3% |
| Same, against the mark | none: the fit adds the claim back, the card is read as printed (feature fixes 1130) | `hca_wt_vs_mark` | 0.6% |
| Stall over jumps | the card numbers every runner, the table has 0; closed by `CARD_AS_TABLE=stall`, set in all four predict jobs | `draw_x_style`, `et_win`, `et_rank` | 2.5% |
| Class blank in Ireland | 1,331 of 1,361 Irish runners (card-inputs-swap-1110) | none | 0 |
| Rider changed after 03:00 | jockey text differed on 23%, mostly the claim after the name, which is stripped (card-vs-results-1110); real changes: no data found | 12, with `db_pred`, `cr_sum_m`, `rTJNFP`, `jockeyWOArank` | 9.2% |
| Going changed in the day | 27% (card-vs-results-1110) | 10, with `hm_fig_avg_going`, `im_level` | 6.4% |
| Runners withdrawn later | 351 of 5,932 (morning-card-gap-1110) | 39, and the shape's `n`, `rk`, `ent` | 28.9% |
| Results a day late | a horse that ran yesterday reads its run before (memory-as-served-1224) | every history input of that horse | not measured |

- Worst case, not size: dealing the three weight inputs at random inside the race moved the error by -0.0002, the stall ones by 0.0000, the rider ones by -0.0010 (`check/worst_case.py`; no interval). The claim and the stall cannot cost the member much.
- Dealing ALL 118 at random cost 0.0052 of its 0.0098: the rest, about half in these months, is the price curve. Judge the live reading against the control.
- `race_type_cat`: the matrix counts one level more than the served vocabulary, so 'Seller Hurdle' is 37 in the fit and 36 on the card (43 runners in both samples: `check/check_codes.py`). A retrain could move more. The draft codes it from the text with its own levels; `residual_live_1224.py` reads the matrix's code on both sides, so its result stands.

## The parity check, before any switch (not run: it needs the stored cards)
1. A read-only research-query, 29 Oct to 21 Dec 2026, never a day from 22 Dec. For about 8 days (each engine build is long; the job stops at 330 minutes) take the first card of the day, S3 `racecards/<day>_HHMM.csv`, as `memory_as_served_1224.py` does.
2. Build each day twice through `prepare_and_predict` with `ASHCROFT_FEATURE_FIXES=1130` and `CARD_AS_TABLE=stall`: from the card, and from the table's rows with the results blanked. History to two days before, as at 03:00. Save the 118 inputs and three prices. One process a day, nothing under `out/` but totals (artifacts are public).
3. Print, over runners in both: the share of runners each input differs on, sorted by gain; |log| between the two member prices; the member's gain over the memory on the card and on the table, error against the BSP, by day.
4. PASS: the card's gain at least 0.0007 with its 90% day interval below zero, and at least 80% of the table's gain kept. Register it in the ledger first. The 80% is my proposal, for the owner to fix.
5. As a code check also run 25 and 28 March 2026 blanked against the matrix (`matrix_live_parity.py`): prices must agree to 1e-9 where the features do.

## Cost at 03:00
- One card of 406 runners: 0.3 s and 11 MB on a loaded machine (`check/one_card.py`). The model text is 1.9 MB. The job's peak (15.5 GB, predict.yml) is the engine's and is over by then.
- The fit: 471 s with 2 threads on a loaded machine, 1.2 GB (`check/rehearse.txt`), plus the matrix. It belongs in a research-query, never in the 03:00 job.

## Fitting and refitting
- First file: `fit()` on `oos_gate_fxhm.csv` (28 Dec 2024 to 27 Mar 2026) with the memory added by `miss_memory.backtest` and the frozen coefficients, features from the 1130 matrix, `choose_from="2026-02-01"`, then `save()` to `data/models/residual_member/`. The holdout stays unread. Out-of-sample prices only: on in-sample prices the misses are not the ones it will meet.
- The rehearsal chose 1,200 trees, the most allowed; leave the limit alone, it is the frozen form.
- Refit when the price model's recipe or features change, or the memory's coefficients do: the member is the leftover of that one price. The meta keeps the feature-fix setting (1130) and the member refuses a card built under another; a model served under the new 1224 repairs therefore needs a new member (its D7 also closes the weight gap above). Between them, no calendar refit: no test has asked for one. A price model retrained on the same recipe keeps the member. Pass `levels=None` and the new file makes its own.
- Every refit repeats the parity check and a week in shadow: `predicted_bfsp_residual` against `predicted_bfsp_memory`, both before the all-weather correction.

## What must follow it
- **All-weather correction: refit before replacing.** The served file has level +0.0745 (our price alone), the one refitted on the memory +0.0598 (`data/models/aw_member_memory/`, aw-fit-1224). On the same 28,343 all-weather runners the level is 0.0732 on our price, 0.0599 with the memory, 0.0538 with the 144-input member (`check/aw_level.py`). So with today's file all-weather prices come out about 2% too long, with the memory's about 0.6%, and either way its trees correct again part of what the member has. Repeat `aw_fit_1224.py`, `aw_on_memory_1224.py` (does it still pay?) and `aw_parity_1222.py` on the member's price.
- **Closing model: works unchanged, weights then too low if anything.** 0.774 market and 0.263 ours were fitted on the older price. Serve with them; a refit is its own registered test. `closing_spread.json` is not touched before its reading on 28 Feb, and a replaced price in that window changes what the test reads: keep the member in shadow until then, or have the owner accept it. `research/forward/aw_topup_guard_0108.py` calls its days void once the all-weather file is refitted.
- **The memory** keeps measuring misses on `predicted_bfsp_pre_memory`, so the member never feeds back into it (tested).

## Tests and one older fault
- `tests/test_residual_member.py`: 28 passed. With both patches, the 20 test files that touch this path: 270 passed, 1 skipped (`check/tests_wide.txt`), on the repository as of commit 11cf1486.
- **Fault in the repository today, not from this draft:** `--output-csv` writes `predicted_bfsp_raw`, the booster's price before the race's book; `--non-runners` takes that column for the price level's and puts it in `predicted_bfsp` in every race that lost no runner (`check/raw_column.py`: a book of 0.603 where it was 0.935). `raw_price.patch` drops the column. The 03:00 file and the trader never pass through it.
