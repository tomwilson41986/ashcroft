"""Readings the 2yo blocks share: who is a juvenile, a debutant, each run's outcomes and the race's kind.

Outcomes (post-race, history only, never features of their own row):
    lbsc  race-centred pounds beaten (model/form_windows.run_measures), the primary outcome (owner, 18 Nov 2026)
    nfp   normalised finishing position, beside it
    ae    won less the market's probability (the Betfair SP book normalised within the race): actual vs expected
    perf  the rating-scale performance figure (the run's official rating less pounds beaten): the "ratings
          improvement" measure, read as a change between a horse's runs
Card readings (known before the race):
    run_no  the run's place in the horse's career (career_runs + 1), binned 1, 2, 3, 4, 5 = 5th and later
    orc     today's official rating less the horse's mark at its previous rated run (the handicapper's move)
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
    return {"lbsc": m["lbsc"], "nfp": m["nfp"], "won": won, "ae": won - p_mkt, "p_mkt": p_mkt, "perf": m["perf"]}


def run_no(df: pd.DataFrame, cap: int = 5, div: int = 1) -> np.ndarray:
    """The run's number in the horse's career, 1 = debut, capped at ``cap`` (5th and later). ``div`` folds runs
    together for the block tests' synthetic history only (there, one age holds only even run counts)."""
    r = np.floor(num(df, "career_runs") / div) + 1.0
    return np.where(np.isfinite(r), np.minimum(r, cap), np.nan)


def cell_mean(key, hist, value, day, qkey, prior, k: float, halflife: float = 730.0):
    """The decayed mean of ``value`` over the history rows of each key (``hist`` True) on days strictly before the
    query's, shrunk toward ``prior`` with the weight of ``k`` runs. Returns (shrunk mean, effective runs)."""
    from model.race_shape import asof_decayed_mean
    from model.shrinkage import shrunk_mean
    hk = np.where(hist, key, -1)
    m, n = asof_decayed_mean(hk, day, value, qkey, day, halflife)
    return shrunk_mean(np.nan_to_num(m) * n, n, prior, k), n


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


def level_mean(level, hist, value, day, qlevel, halflife: float = 730.0) -> np.ndarray:
    """The plain decayed mean of ``value`` per level (e.g. all yards at run number k) over history rows on earlier
    days: the prior a finer cell is shrunk toward."""
    from model.race_shape import asof_decayed_mean
    m, _ = asof_decayed_mean(np.where(hist, level, -1), day, value, qlevel, day, halflife)
    return m
