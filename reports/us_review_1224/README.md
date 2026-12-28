# Scripts behind reports/us_model_tourney_review_1224.md

Exploratory scripts, kept so every figure can be traced. Not a pipeline: nothing schedules or imports them. Paths
under `scratch/` stand for the local copies they read: the us-tom-model artifact (run 48313733267), the
us-starters and us-review-diag artifacts, the HRN feed `morning_lines.sqlite`, winchell's `contests/data`
(as `scratch/wc`) and the saved HorseTourneys boards (`scratch/raw`).

| Script | What it gives |
|---|---|
| lib.py | loader, conditional logit, bootstrap |
| a1, a2, a3 | calibration, curve and Benter blends, BSP bias |
| ml, mlr | morning line, speed and rating beside Tom |
| feat, ev, feature_scores.csv | rebuilt history features and each one's score |
| rat, rat2, leak, repro | the rating: tuning, extra versions, leak check, the block against the research |
| gbm, stk, abl, gap | refits, stacks, ablation, where the gaps are |
| pts, sim, val, pick | contest points, contest simulation, its check against actual points, model picks |

val.py's simulated points are the uncalibrated model's: its price-band ratios are the KV0 values sim.py corrects by.
