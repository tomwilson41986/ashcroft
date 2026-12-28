# Benter test inputs

Candidate columns for `us/benter.py`. A file here holds `date, track, race, horse, p_model` and nothing else:
`us.benter.load_preds` refuses any other column, so a result cannot ride in beside a model's chance.

## drf_form_preds_v2.csv.gz

- Source: `winchell_ea_ratings` `contests/model/runner_preds_v2.csv` at commit
  `5f01053198f70039d01558f88274344ebddd9d46` (the file itself was last written in commit `b0d06bf`, 17 Nov 2026;
  sha256 `792c400b3c5a72e91ad48364865aa72073dd8e2be5572116dcd3cf15e9f7b997`). Made by
  `contests/scripts/us_form_model_v2.py` from `usracingresultsdb` `data/drf_results.sqlite` (commit
  `b4bff08ec3fae008f699a51fc4db3e0c62debe4d`).
- Built by `python -m us.benter --export-inputs <source csv>`: only the five columns are read, rows are sorted by
  date, track, race, horse (the source's row order is dropped), gzip with no timestamp. Rerun gives the same bytes
  (sha256 `dc43685f5630914d953761fcfd547eb39cb026c938ca53ffcd1b390e014402b9`).
- Rows: 51,591 in, 51,591 out, 0 dropped. 7,149 races, 53 DRF track codes, 15 Jul - 14 Sep 2026. No duplicate
  (date, track, race, horse), no empty field, `p_model` sums to 1 in every race.
- Not copied: `race_id`, `field`, `pos`, `won`, `win_pay`, `place_pay` and `prog`. The first four after `field`
  are results. `prog` is one too in this file: the DRF source gives a program number to the first three home only
  (21,447 of the 21,447 rows placed 1-3 carry one, 26 of the 30,144 others), so it is left behind and the join is
  on names alone, with no program-number fallback.

### Is each prediction out-of-sample for its race date?

Yes for the model's parameters and for every feature, checked in `us_form_model_v2.py`:

- Two folds, 15 Jul - 14 Aug and 15 Aug - 14 Sep 2026. Each fold's logit and LightGBM are fitted on races dated
  before the fold's first day (`tr = dates < lo`); 3,755 and 7,289 training races. The logit's scaling comes from
  the training rows, the LightGBM round count from an inner time split of the training rows, and the two are
  averaged at a fixed 0.5 / 0.5.
- A runner's history holds races on earlier dates only (the day's results are appended after the whole day), and
  the time pars behind the speed figures use races before the fold's first day.
- The source lists starters in finishing order. The script shuffles each race with a seed before any feature is
  built (the leak fixed 17 Nov 2026). We checked the file: the mean within-race correlation of row order with
  finishing position is -0.002 (standard error 0.005), and the winners' log loss recomputed from the file is
  1.8713 and 1.8315, the two figures in `contests/model/model_eval_v2.json`.

What it is not:

- A forecast made before the day. `field`, the within-race ranks and the softmax use the starters in the result,
  so the final field. Purse, claiming price, distance and surface are the result record's. All of these are known
  at the off, which is when the BSP is struck, so the test against the BSP stands; a morning use would not.
- Blind to these two windows. The v2 features were chosen with both windows scored against v1
  (`model_eval_v2.json`), so the choice of features has seen the dates this test scores. That leans towards the
  model, never against it.
- One model across the test. The first window's chances come from a model with one month of history behind it,
  the second from one with two months. The Benter weight is fitted on the first and applied to the second.
- Refitted inside a window: the parameters are up to 31 days old on the last day.
