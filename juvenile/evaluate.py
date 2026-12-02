"""The 2yo model's walk-forward arms, on the full Ashcroft evaluation (evaluate_oos.py), unchanged.

    A0  the full model, fitted on every race, its predictions kept for 2yo races only (the baseline)
    A1  the full feature set, fitted on 2yo races only, scored on 2yo races
    A2  A1 with the four 2yo blocks (juv_sales, juv_trainer, juv_track, juv_race)
    A3  the full model fitted on every race with the four blocks (missing off 2yo rows), 2yo predictions kept:
        the pooled version, after run b9105e0 found the blocks add (A2 vs A1) but a 2yo-only fit loses more
    A4  A3 with the stud fee at conception (juv_studfee) and the homebred value (juv_value): the owner, 1 Dec 2026
    A5  A3 with the trainer blocks (runs, intent, pedigree, improvement, the trainer juvenile rating): 1 Dec 2026
    A6  A5 with the pedigree block (juv_pedigree: sire, dam, damsire with 2yos, first time out, improvement, the
        age in days from the foaling date): the owner, 1 Dec 2026
    A7  A6 with the pedigree juvenile rating (juv_pedigree_rating): the owner, 1 Dec 2026
    A9  A5 with A4's blocks (stud fee, homebred value): do the two served passes stack (the owner, 2 Dec 2026)
    A10 A5 with the sale block (juv_sale: the sale's strength with 2yos, price against its markets): 2 Dec 2026
    A11 A5 with the vendor block (juv_vendor: the consignor's graduates by sale, sire, dam, price, run): 2 Dec 2026
    A12 A5 with the vendor juvenile rating (juv_vendor_rating, without the vd_ block): 2 Dec 2026
    A13 A5 with the breeze-up times (juv_breeze: the owner's breeze benchmark sheet): 2 Dec 2026
    A14 A5 with the sale juvenile rating (juv_sale_rating, without the sa_ block): 2 Dec 2026
    A15 A5 with the breeze-up juvenile rating (juv_breeze_rating, without the bz_ block): 2 Dec 2026

A 2yo race is one whose every runner is two (horse_age_num). The feature matrix is built on the whole
history as always (every as-of feature reads all earlier races); the arm only chooses which rows a fold is
fitted on and which predictions are kept. Folds are anchored at one date for every arm (--fold-anchor), so
a 2yo row is priced by models fitted to the same day in each. evaluate_oos.py is not edited: this wraps its
walk_forward_predict for the run.

    python -m juvenile.evaluate --arm A0 -- --feature-cache .feature_cache --output-csv out/juv_A0.csv
    python -m juvenile.evaluate --arm A2 -- --feature-cache .feature_cache --output-csv out/juv_A2.csv
    python scripts/compare_oos_runs.py --base out/juv_A0.csv --variant out/juv_A2.csv --json-out out/juv_A2_vs_A0.json
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import pandas as pd

log = logging.getLogger("juvenile.evaluate")

BLOCKS = ("juv_sales", "juv_trainer", "juv_track", "juv_race")
NEW_BLOCKS = ("juv_studfee", "juv_value")
TRAINER_BLOCKS = ("juv_trainer_runs", "juv_trainer_intent", "juv_trainer_ped", "juv_trainer_imp",
                  "juv_trainer_rating")
PEDIGREE_BLOCKS = ("juv_pedigree",)
ARM_BLOCKS = {"A4": NEW_BLOCKS, "A5": TRAINER_BLOCKS, "A6": TRAINER_BLOCKS + PEDIGREE_BLOCKS,
              "A7": TRAINER_BLOCKS + PEDIGREE_BLOCKS + ("juv_pedigree_rating",),
              "A9": TRAINER_BLOCKS + NEW_BLOCKS,
              "A10": TRAINER_BLOCKS + ("juv_sale",),
              "A11": TRAINER_BLOCKS + ("juv_vendor",),
              "A12": TRAINER_BLOCKS + ("juv_vendor_rating",),
              "A13": TRAINER_BLOCKS + ("juv_breeze",),
              "A14": TRAINER_BLOCKS + ("juv_sale_rating",),
              "A15": TRAINER_BLOCKS + ("juv_breeze_rating",)}
POOLED = ("A0", "A3", "A4", "A5", "A6", "A7", "A9", "A10", "A11", "A12", "A13", "A14", "A15")
FOLD_ANCHOR = "2016-01-01"
JUV_AGE = 2


def two_year_old_races(df: pd.DataFrame, age: int = JUV_AGE) -> np.ndarray:
    """True on every row of a race whose runners are all `age`."""
    from model.race_shape import race_key
    col = "horse_age_num" if "horse_age_num" in df.columns else "horse_age"
    a = pd.to_numeric(df[col], errors="coerce")
    return (a == age).groupby(race_key(df).to_numpy()).transform("all").to_numpy()


def wrap(arm: str):
    import evaluate_oos
    original = evaluate_oos.walk_forward_predict

    def walk(df, feature_cols, *args, **kwargs):
        juv = two_year_old_races(df)
        log.info("2yo races: %d of %d rows (%d races)", int(juv.sum()), len(df),
                 int(pd.Series(juv).groupby(df["race_date"].astype(str).to_numpy()).any().sum()))
        if arm in POOLED:
            oos = original(df, feature_cols, *args, **kwargs)
            keep = two_year_old_races(oos)
            log.info(arm + ": kept %d of %d out-of-sample rows (2yo races)", int(keep.sum()), len(oos))
            return oos[keep]
        return original(df[juv].copy(), feature_cols, *args, **kwargs)

    evaluate_oos.walk_forward_predict = walk
    return evaluate_oos


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A9", "A10", "A11", "A12", "A13", "A14", "A15"])
    a = ap.parse_args(own)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if "--fold-anchor" not in rest:
        rest += ["--fold-anchor", FOLD_ANCHOR]
    if a.arm in ("A2", *POOLED[1:]):
        add = BLOCKS + ARM_BLOCKS.get(a.arm, ())
        if "--blocks" in rest:
            i = rest.index("--blocks")
            rest[i + 1] = ",".join([rest[i + 1], *add])
        else:
            rest += ["--blocks", ",".join(add)]
    evaluate_oos = wrap(a.arm)
    log.info("arm %s: evaluate_oos.py %s", a.arm, " ".join(rest))
    sys.argv = ["evaluate_oos.py", *rest]
    evaluate_oos.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
