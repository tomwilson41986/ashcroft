# The lab: what runs, in what order

One matrix (`build.py`), one contract (`core.py`), one report (`score.py`), one file an experiment. A push that touches
`research/lab/` runs EVERY file in `exp/`, seven at a time: move a file to `done/` once its job has started or it runs
again, and move the next ones from `next/` to `exp/`. A push that changes nothing in the feature code, the blocks or
`build.py` finds the matrix in the cache. Register a test in `reports/research_ledger.jsonl` before its run.

Read first, in the first run's `lab_matrix.txt`: the `folds:` line says THE SAME and gate_fxhm reads 0.3643 on 141,867.

First wave, by what it is expected to add to cx2 (0.3559); prices in brackets, each a rule to be counted:

| file | why here | minutes (estimate, not measured on a runner) |
| --- | --- | --- |
| `net_mlp` (1) | the first model of another kind; errs elsewhere, so it should blend | 180, set by the clock |
| `tree_on_lin` (3) | the sums done by the ridge, bends and interactions by the served trees | 180, set by the clock |
| `lin_ridge` (5) | cheap; says what a plain sum holds, with and without composite and class_move, under three losses | 70 to 100 |
| `net_set` (1) | the runner read against its actual rivals | 180, set by the clock |
| `net_on_cx` (1) | the composite's line and a line over everything, then the net | 180, set by the clock |
| `lin_hinge` (2) | how far a sum gets once the strongest features may bend | 80 to 120 |
| `tree_deep` (2) | are the served trees too stiff? | 180, set by the clock |

Next, in `next/`: `tree_linear` (2: a round costs several times a plain tree's), `net_embed` (1: the matrix holds course, race type,
surface, sex and headgear codes only).

`LAB_MINUTES` moves the clock of the nets and the trees. The tree files read folds 2 and 4 only: compare them with cx2 on
those rows, as the report does. Every price is saved in `out/lab/<tag>.csv` (the job's artifact) for a stack of the best.
