# The lab: what runs, in what order

One matrix (`build.py`), one contract (`core.py`), one report (`score.py`), one file an experiment. A push that touches
`research/lab/` runs EVERY file in `exp/`, seven at a time: move a file to `done/` once its job has started or it runs
again, and move the next ones from `next/` to `exp/`. A push that changes nothing in the feature code, the blocks or
`build.py` finds the matrix in the cache. Register a test in `reports/research_ledger.jsonl` before its run.

Read first, in the first run's `lab_matrix.txt`: the `folds:` line says THE SAME and gate_fxhm reads 0.3643 on 141,867.

First wave (`exp/`, seven files), by what it is expected to add to cx2 (0.3559); prices in brackets, each a rule to be counted.
Minutes are estimates, none measured on a runner; "clock" is the limit the file keeps itself:

| file | why here | minutes |
| --- | --- | --- |
| `tree_race` (1) | trees on the miss after the race is normalised, the error the owner reads | up to 285, clock |
| `tree_hub` (0) | its control: the served loss at the same settings | up to 285, clock |
| `net_mlp` (1) | the first model of another kind; errs elsewhere, so it should blend | 220, clock |
| `tree_race_lin` (1) | the cross-fitted ridge of every feature as one column more | up to 285, clock |
| `lin_ridge` (5) | cheap; what a plain sum holds, with and without composite and class_move, under three losses | 60 to 100 |
| `tree_race_nocm` (1) | what class_move adds beside the composite | up to 285, clock |
| `wf_history` (0) | raw material: a price of ours for every runner from July 2021 | 90 to 150 |

Next (`next/`), in this order:

1. `net_on_cx` (1): the composite's line and a line over every column, then the net. 220, clock.
2. `net_set` (1): the runner read against its actual rivals; twice net_mlp's time an epoch, so one or two seeds. 220, clock.
3. `lin_hinge` (2): how far a sum gets once the 300 strongest features may bend; worth its slot if lin_ridge blends. 80 to 130.
4. `tree_deep` (2): every cut searched, smaller leaves; folds 2 and 4. 180, clock.
5. `tree_on_lin` (3): trees started from the ridge's forecast; folds 2 and 4. After tree_race_lin: a pilot had the ridge better as a column
   than as the start. 180, clock.
6. `tree_linear` (2): a line in every leaf; a round costs several times a plain tree's; folds 2 and 4. 180, clock.
7. `net_embed` (1): the matrix holds course, race type, surface, sex and headgear codes only. 220, clock.

`LAB_MINUTES` moves the clock of the nets and the trees. A file on folds 2 and 4 is compared with cx2 on those rows, as the report does.
Every price is saved in `out/lab/<tag>.csv` (the job's artifact) for a stack of the best.
