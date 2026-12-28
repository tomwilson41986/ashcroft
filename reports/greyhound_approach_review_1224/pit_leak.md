# pit_leak: is the pit arm of greyhound-residual-batch-1217 a leak?

24 Dec 2026. Read-only. Repo at wt b5806bd4. Scripts: review1224/scripts (local.py, second.py, time.py, fwd.py, future.py, future2.py, future3.py, engine.py). Artifacts: review1224/artifacts/pit (run 50047390916, 47792845343, 49994657315).

## Verdict

No leak found, and the two facts that made it look like one do not hold up.
- "Place worse" is a scoring artefact (Harville with no discount).
- "Outside the forward reading" compares a per-runner figure with a per-race one, for a different arm (6 tables, not 37).
- 35 of the 37 tables pass a future-mutation test on synthetic runs; irish and seq were read, not run. What code tests cannot rule out is the data as served (a GBGB field rewritten later). That needs the run in section 6.
My judgement (inference): more likely real than leak. Not enough to serve: the saved-card check and the untouched window come first.

## 1. The place loss is Harville

Registered place metric: Harville top-2 from the race softmax (residual_batch.py harville_top2). Harville overstates favourites' place chances, so any arm that sharpens the win price is penalised. I replaced it with a one-parameter discount (second place drawn with p^lam). lam was chosen on fold 2024 from the BSP alone (0.65) and read on 2025 to Sep 2026. Place outcome: position <= 2 (reproduces the registered -0.001836 as -0.001802).

| Place log-loss gain a race, pit less current | Value | 90% half-width |
|---|---|---|
| Harville, all folds | -0.001802 | 0.000589 |
| lam 0.65, 2025 to Sep 2026 | +0.002151 | 0.000570 |
| lam 0.65, 2024 (fold lam was chosen on) | +0.002928 | 0.000787 |
| lam 0.65, 2025 | +0.002250 | 0.000792 |
| lam 0.65, Jan-May 2026 | +0.002263 | 0.001112 |
| lam 0.65, Jun-Sep 2026 | +0.001683 | 0.001123 |

The place picks said so already: place lay A/E 0.8843 against 0.9458, place lay return 4.662% against 2.315% (report.md, artifact 17150114433).
The same bias explains most of top2's "place gain" of +0.0206: discounting the BSP alone gains +0.01949 a race (0.00135). With each arm on its own lam (0.75), top2 still gains +0.00579 (0.00094) on the BSP over 2025 to Sep 2026, so a separate place model has something in it.
This is a post-hoc reading. It does not reverse the registered fail.

## 2. The forward reading is not in conflict

- fastloop.paired_vs_baseline divides by runners and uses binary log-loss (fastloop.py:996-1012; model.py:75). The batch reads the winner's log-loss a race.
- Batch gain in fastloop's unit: -0.000567 a runner (5.54 runners a race). Forward interval: -0.00085 to +0.00145. Inside.
- Forward in the batch's unit: -0.00117 a race, 90% -0.00613 to +0.00379, 3,843 winners. +0.0025 is inside.
- The forward arm had 6 tables (ability, trouble, connections, market, breeding, life; pit_forward.json), one seed, no BSP offset. It is not a test of the 37-table residual, and had no power for it.

## 3. What the signal looks like

Conditional logit at each finishing stage (133,688 races), log BSP chance beside each centred residual (se):

| Stage | current | pit |
|---|---|---|
| wins | 0.934 (0.059) | 0.949 (0.031) |
| 2nd given the winner is out | 0.215 (0.059) | 0.395 (0.030) |
| 3rd | 0.170 (0.060) | 0.294 (0.031) |
| 4th | 0.259 (0.066) | 0.322 (0.033) |
| 5th | 0.406 (0.090) | 0.353 (0.045) |

- A leak of the winner alone would give zero after the first stage. It does not.
- A direct leak of the race's time, position or SP would give a very large gain, not 0.0034 of a race loss. The gain is calibrated (slope 0.920 against current's 0.922) and similar across price bands and all but one track (Henlow, 29 races).
- What remains possible is a small diffuse look-ahead: an attribute as served today, or a table row changed after the race. That would show as a gain larger in older folds. The win gain does fall: 0.0031, 0.0024, 0.0020, 0.0017. The market getting sharper would look the same, so this is not evidence either way.
- The current arm has itself weakened: the refit's gain is below the BSP in Mar, Aug, Sep and Oct 2026 (greyhound-refit-cadence-1207). pit in Q3 2026 is +0.00143 over the BSP, current -0.00023.
- Importances: no data found. The batch did not save any.

## 4. Table by table

Test: tests/test_greyhound_pit.py synth, 120 days. Results, times, comments, SPs, BSPs, weights, going, beaten distance, market rank and some non-finishers rewritten from day 80 on, and separately every later day removed; rows up to and including day 80 must not move. "Pass" = both. Synthetic data tests code only, not GBGB's data.

Applies to all 37: strictly earlier days; no BSP or SP of the same race or the same day; a row for every run in the engine's frame, so a missing value never means "did not run".

| Table | Constants and fits | Result |
|---|---|---|
| ability | q, r, prior, race noise before 2018 | pass |
| trouble | code prices refitted yearly on earlier years | pass |
| connections, market, cells | none; trainer columns left out of the arm | pass |
| breeding, life | none; weigh-in and season left out | pass |
| figs, form | grids before 2018 | pass |
| draw, draw2 | drift before 2018 | pass |
| bend, bend2 | refitted yearly on earlier years | pass |
| xtime | filter before 2018, covariates yearly | pass |
| dyad, ext, fitness, fear, clock, optics, litter | read xtime; own fits walk forward | pass |
| readers, followed, salience, line, optics, lastrace | fixed rules | pass |
| improve, debut, pedigree, league | walk forward (debut monthly, league weekly) | pass |
| cycle | early slice; the season field used in a note only | pass |
| speed, ability2 | constants before 2018 | pass on mutation; move on removal only because the synthetic data has nothing before 2018 and the code falls back to the first fifth of days. Production has it (rows from 2014) |
| trials | none | three columns (tl_same_track, tl_same_trip, tl_fig_here) move on about 2% of rows. Cause (inference): two trials on one day in my synthetic data and an unstable sort by day (trials.py). A tie-break fault, not a look-ahead |
| trials2 | trial-to-race offset walk forward | pass |
| irish | Irish standards from earlier days; the name link uses the whole history (a name held by one dog) | read, not run; identity only |
| seq | monthly networks on races before the month, cached by code hash; empty before 2024 | read, not run (no torch). It cannot drive the 2024 gain: the 2024 fold's fit never saw it |

Engine (the live residual's 408 card-safe columns): none moves except et_sd_rel, et_sd_s, et_p_fastest, by rounding-size amounts on the first three days of history only. Immaterial.

## 5. What is not ruled out

1. GBGB fields rewritten after the race (sire, dam, born, sex, class, trap, trial rows). The base arm reads several of them too.
2. The card differs from the result: non-runners, late class changes. The only card check read (12 Nov, run 44730736615) covers the 435 engine features, not the tables.
3. _stale_tables compares the engine hash only, not each table's own code hash.
4. Tables were chosen on 2026 windows (on the BSP forecast), so 2026 folds are not pure.

## 6. The test

Register first. Needs new code; nothing here was run.

**Step A, about an hour, decides most of it.** live.py saves the card's table rows before racing: greyhound/live/card_tables/<day>/<base>/<key>.parquet, 24 of the 37 tables. For each day held (inference: from about 24 Nov; not verified in S3) take the last file written before the first race and compare each column with the nightly pit2 table for the same race and dog. Report agreement a column, with and without races that had a non-runner.
- 99% or more agree in races with no non-runner: those columns are point-in-time in production.
- A column below that: look at it, and drop it in arm 3.

**Step B, the arms,** on residual_batch.py's folds, rows and 20 seeds:
1. pit24: the 24 served tables only.
2. pit13: the other 13 only (dyad, cycle, ext, fitness, fear, clock, litter, readers, followed, cells, improve, debut, pedigree).
3. pit_clean: pit less anything Step A fails.
4. pit_missing: each pit column replaced by 1 if present, 0 if not.
5. pit_shuffle: each race's pit rows dealt at random among its runners.
6. pit_lag: tables rebuilt with each dog's latest race day hidden (a true one-day lag changes almost nothing, as few dogs run on consecutive days).
7. pit_asof: tables built to 31 Dec 2024 only, compared with today's on rows to that date. Exact equality expected outside seq.

**Step C, the untouched window.** pit and current on 1 Oct to 23 Dec 2026. About 11,400 races at 135 a day; standard error about 0.0007 (day-clustered sd 0.0771), so +0.0025 would be t 3.5 and +0.0017 t 2.4.

| Result | Meaning |
|---|---|
| pit_missing or pit_shuffle gains more than 0.0003 | leak through presence, or a bug in the harness: stop |
| pit_asof rows differ | later data reaches earlier rows: name the column, drop it, rerun |
| pit_lag keeps half or more of the gain | not a leak of the latest results |
| pit_lag loses nearly all | not proof of a leak (fresh form is real information): go to Step A's columns |
| pit24 passes A and holds most of the gain | candidate: these are already built on the card |
| the gain sits in pit13 | needs card builds before any claim |
| Step C at or above +0.0010 with a 90% lower bound above 0 | real: put to the owner as a paper challenger |
| Step C at or below 0 | not usable, leak or not |

Cost: a pit fold took 2h30 to 3h49 (run 50047390916), and one lost its runner. Use 5 seeds for arms 4 to 6. Save importances.

Hazards: python -m greyhound.pit --build writes to the served store (STORE_PREFIX pit2), so an as-of build needs its own prefix or it overwrites the live tables. runs_through reads whole year files, so a mid-year --last does not cut the later rows: use 31 Dec, or cut the frame. It also fetches the last day again and rewrites its raw file, which moves the fetch lag the trainer columns depend on.
