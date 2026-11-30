"""Readings the 2yo blocks share: who is a juvenile, a debutant, each run's outcomes and the race's kind.

Outcomes (post-race, history only, never features of their own row):
    lbsc  race-centred pounds beaten (model/form_windows.run_measures), the primary outcome (owner, 18 Nov 2026)
    nfp   normalised finishing position, beside it
    ae    won less the market's probability (the Betfair SP book normalised within the race): actual vs expected
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from model.connections import is_black_type
from model.freshness_features import _col
from model.race_shape import _codes, race_key


def num(df: pd.DataFrame, name: str) -> np.ndarray:
    return pd.to_numeric(_col(df, name), errors="coerce").to_numpy(dtype=float)


def codes(*parts) -> np.ndarray:
    """Integer codes per combination; -1 where any part is empty (no key, no history)."""
    strs = [pd.Series(p).fillna("").astype(str).str.strip().str.lower().to_numpy() for p in parts]
    c = _codes(*strs)
    empty = np.zeros(len(c), dtype=bool)
    for s in strs:
        empty |= (s == "") | (s == "nan")
    return np.where(empty, -1, c)


def is_juvenile(df: pd.DataFrame, age: int) -> np.ndarray:
    return num(df, "horse_age") == age


def is_debut(df: pd.DataFrame, max_runs: int = 0) -> np.ndarray:
    """No run before this one (career_runs counts runs before the race; card-safe). `max_runs` widens it for
    the block tests' synthetic history, which holds few unraced horses."""
    return num(df, "career_runs") <= max_runs


def outcomes(df: pd.DataFrame) -> dict[str, np.ndarray]:
    from model.form_windows import run_measures
    m = run_measures(df)
    race = pd.factorize(race_key(df))[0]
    sp = num(df, "bfsp")
    inv = np.where(sp > 1.0, 1.0 / sp, np.nan)
    book = pd.Series(inv).groupby(race).transform("sum").to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        p_mkt = inv / book
    won = m["win"]
    return {"lbsc": m["lbsc"], "nfp": m["nfp"], "won": won, "ae": won - p_mkt, "p_mkt": p_mkt}


_SUBTYPES = [
    ("nursery", r"\bnursery\b"),
    ("auction", r"\bauction\b|\bmedian\b"),
    ("sales", r"\bsales\b"),
    ("maiden", r"\bmaiden\b"),
    ("novice", r"\bnovice"),
    ("conditions", r"\bconditions\b"),
]


def subtypes(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """0/1 per race kind from the race's name and type (card-safe), plus black type (Listed/Group)."""
    text = (_col(df, "race_name", "").fillna("").astype(str) + " " + _col(df, "race_type", "").fillna("").astype(str)).str.lower()
    out = {k: text.str.contains(rx, flags=re.I, regex=True).to_numpy(dtype=float) for k, rx in _SUBTYPES}
    out["stakes"] = is_black_type(df).to_numpy(dtype=float)
    return out
