"""The two-year-old race's kind and how exposed its field is (2yo model, docs/juvenile_model_plan.md).

From the card alone: the race's kind parsed from its name and type (maiden, novice, auction or median
auction, sales race, conditions, nursery, Listed/Group), how many of the field have never run, and how much
racing the field has had. A debutant in a field of debutants faces a different task to one in a field of
exposed winners, and the market's read of an unraced horse leans on the race it was entered for.

    jr_maiden, jr_novice, jr_auction, jr_sales, jr_conditions, jr_nursery, jr_stakes   0/1, 2yo races only
    jr_debut_share     share of the field with no run before
    jr_field_runs      the field's mean career runs before the race (log1p)
    jr_runs_vs_field   the horse's log1p career runs less the field's mean

Juvenile rows only (horse_age == JUV_AGE); missing elsewhere. Card readings: nothing here reads a result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from juvenile.common import is_juvenile, num, subtypes
from model.race_shape import race_key

FEATURES = ["jr_maiden", "jr_novice", "jr_auction", "jr_sales", "jr_conditions", "jr_nursery", "jr_stakes",
            "jr_debut_share", "jr_field_runs", "jr_runs_vs_field"]
POST_RACE: set[str] = set()
READS_RESULTS = False
READS = ["race_date", "race_time", "track", "horse_name", "horse_age", "career_runs", "race_name", "race_type",
         "major", "race_class"]
JUV_AGE = 2
# The synthetic block-test history holds no two-year-olds; its youngest are three.
TEST_REACH = {"JUV_AGE": 3}


def build(df: pd.DataFrame) -> pd.DataFrame:
    juv = is_juvenile(df, JUV_AGE)
    rk = race_key(df).to_numpy()
    st = subtypes(df)
    runs = num(df, "career_runs")
    lr = np.log1p(np.where(runs >= 0, runs, np.nan))
    debut = np.where(np.isfinite(runs), (runs == 0).astype(float), np.nan)
    g = lambda v: pd.Series(v).groupby(rk).transform("mean").to_numpy()   # noqa: E731
    field = g(lr)
    cols = {f"jr_{k}": st[k] for k in ("maiden", "novice", "auction", "sales", "conditions", "nursery", "stakes")}
    cols.update({"jr_debut_share": g(debut), "jr_field_runs": field, "jr_runs_vs_field": lr - field})
    new = pd.DataFrame({k: np.where(juv, v, np.nan) for k, v in cols.items()}, index=df.index)[FEATURES]
    return pd.concat([df.drop(columns=[c for c in FEATURES if c in df.columns]), new], axis=1)
