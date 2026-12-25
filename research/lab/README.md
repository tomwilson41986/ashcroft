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

## A fold a job

A line `# folds: 0 1 2 3 4` in an experiment makes it a job a fold (`LAB_FOLD`), named `<tag>_f<fold>`, each writing `out/lab/<tag>_f<fold>.csv`; the
workflow's last job puts the folds together (`collect.py`; a fold or a tag that failed is said and the rest is read), and so does a laptop:
`GITHUB_TOKEN=... python -m research.lab.collect --run <run id>`.

`members.py` is the served recipe at learning rate 0.04 and 6,000 rounds (8,000 for `mem_rx`), one seed, its five files in `next/`. They ask at full length what
`tree_hub`, `tree_rel`, `race_ce` and `tree_race_nocm` ask short, so read those first and start only what is still open: 25 jobs, seven at a time, take the
night. In order: `mem_rel` and `mem_logit` (one reads the other), `mem_rx`, `mem_own`, `mem_logit_nocm`. Rounds are fixed and the last 60 training days are
in the fit, which cx2 and rx16 kept back to stop on: against those two that is a small help, between the members none.

| file | what | minutes a fold, typical and on the slowest runner seen (from runs 51574094428, 51585097199 and 50990998426) |
| --- | --- | --- |
| `mem_logit`, `mem_logit_nocm`, `mem_rel` | the main member; without class_move; squared error with the race's mean off the residual | 110, 155 |
| `mem_rx` | the race cross-entropy member with the composite, the seven blocks and class_move | 100, 155 |
| `mem_own` | mem_rel's rule on handicaps (65.5% of the scored runners) and on the rest apart | 120, 175 |

## The candidate (`candidate.json`, `candidate.py`)

`final_long` (a fold a job) -> its run number into `runs` -> `cand_pool` (reads it on the folds, writes the frozen file and its ledger line to its artifact) ->
`folds_2024` (two half-years no choice of the night was made on) -> `live_once`, which opens 1 October to 21 December 2026 only for a frozen, registered and
unread text. A line `# parts: h1 h2` is a job a part (`LAB_FOLD`), named `<tag>_<part>`, which the experiment reads itself; `# live: yes` opens the live days
and belongs to `live_once`, `stage2_live` and `leftover_export` alone (`tests/test_lab_candidate.py`).

## The recorded books (`stage2_live`)

A line `# needs: books` gives an experiment the read-only S3 of the trader's recorded books. `next/stage2_live.py` asks for it, for the database and for the live
days: the market blend on every feature (stage2_all, stage2_long) frozen on the development rows and replayed through the trader's own Session, 1 October to
21 December 2026. One read, registered as stage2-all-live-1224: it refuses without that line in the ledger, and after its result. Set `FORM` by stage2_long's
verdict first. A runner the lab has no row for (one withdrawn since the morning) is held level in every arm. About 2.5 to 3 hours: the fit, then 244 days of an arm at the
earlier replay's pace (second-stage-facts-1224: 250 in 127 minutes).

## The sum on the live record (`leftover_export`)

`leftover.py`'s sum on the price live from 26 December (leftover-live-1224), in two parts. Freeze `PRIMARY` and `SETS` in `next/leftover_export.py` and in the
ledger's line (they must agree, or it refuses), move the file to `exp/`: it fits once on the rows to 27 March 2026 and writes the frozen form
(`leftover_form_<set>.txt`, enough to make the numbers again) and one number a runner of 1 October to 21 December 2026. Then set its run in `RUN` of
`research/queries/pending/leftover_live_1224.py` and move that to `research/queries/`: the price and the money, read once.

## The sum on the morning's card (`sum_card`)

`next/sum_card.py`, a job a day for eight days (`# parts: a b c d e g h i`, about 80 minutes each: two builds of the lab's 1,460 features through the live path): does
the first stored card give the frozen sum the number the results table gave it? Register sum-card-1225 first, or it refuses. The lab's live days stay shut: the table's
side is leftover_export's artifact, and the columns that differ are found by sending the day's `race_results` rows, their results taken away, through the same path.
A line that starts with `!!` is a fault to look at before the reading: a block silent or much emptier on the card than in the lab, the sectionals not refreshed, no memory.
Then the reading, by hand, on the parts' artifacts in one folder (it prints those lines first): `PYTHONPATH=. python research/lab/next/sum_card.py read <folder>`.
