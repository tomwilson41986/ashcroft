"""Three blocks of new point-in-time columns for the live greyhound residual (ledger greyhound-overnight-lab-1224; the
ideas list of 24 Dec 2026, ideas 2, 3 and 5), made from the raw runs and written to files for
research/greyhound/residual_lab.py.

- ``fp_`` (rival news): how the dogs met in the dog's last three race days have run since, against what the Betfair SP
  asked of them. A rival that beats its price later says the race it came from was better than it looked.
- ``rr_`` (rivals' trouble): the places a dog was given by the trouble of the others in its past races, less what a
  finish of that kind is usually given. A gifted run flatters the dog.
- ``te_`` (expected trouble): the trouble the actual neighbours, their early pace and running lines promise today,
  against what the dog usually faces, and the trouble it has met beyond the forecasts (its luck).

**The surprise s** the blocks are read against is residual_swaps.new_signals' beaten-lengths figure: the race-centred
lengths (more is better) less what the BSP implied, each year's map fitted on the years before it. 2018 has none.

**What is known when.** A row reads runs of earlier DAYS only. The yearly parts (the maps, the trouble prices, the cell
means, the trouble forecast) are fitted on the years before the row's. Constants (half-lives, shrinkages) are chosen
once on runs before residual_swaps.CONST_TO; the ability filter's on 2018 alone. tests/test_greyhound_night_columns.py
changes the results from a day on and cuts the runs after a day, and asks for the same rows up to that day. A row's own
field is the field as run; a card has the field as declared.

**The early screen** (``screen``): on days before CONST_TO only, for each main column, race-centred with a missing
value at its race's mean, the slope of s on it with a by-day z, and the winner's slope with the BSP's log chance as
offset, with its by-day z. A column goes on when |z| on s is ``SCREEN_Z`` or more and the winner's slope has the same
sign. It is reported, never a stop here: the caller decides. The constants of fp_news, rr_gift_dec were chosen for
their correlation with s on these same runs, so their z on s is a little flattered.

    python -m research.greyhound.night_columns --blocks fp,rr,te --last 2026-05-31 --out out/columns

writes columns_<block>.parquet (race_id, dog_id, the block's columns, float32, a row a runner) and notes_<block>.json
as each block finishes; a block that fails is reported and the others still run (exit 1). Read-only: S3 in, files out.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_swaps as rs

log = logging.getLogger(__name__)

KEY = rs.KEY
CONST_TO = rs.CONST_TO
LAST = "2026-05-31"                     # the default: the days after it belong to the last fold, unread
SCREEN_Z = 3.0
FIT_FROM_YEAR = 2020                    # the residual's fit starts in June 2020
FORM = {"path_mean6": ("path", 6), "esr_mean3": ("esr", 3), "brk_mean6": ("brk", 6)}

# fp_: the last race days read, the later runs of each rival read, and the shrinkage's grid
RACES_BACK, NEXT_RUNS, NEWS_K = 3, 3, (2.0, 6.0, 20.0)
UNIT = 1e6                              # s is summed in whole millionths of a length, so exactly
# rr_
MIN_FIELD = 4
MIN_KEPT = 0.5                          # of a fit year's races, those the re-rank must hold
KF_FIT_BEFORE = "2019-01-01"            # the first year trouble is priced for
# te_
TE_PARAMS = {"objective": "regression", "num_leaves": 31, "min_child_samples": 2000, "learning_rate": 0.05, "seed": 0,
             "deterministic": True, "force_row_wise": True, "num_threads": 4, "verbose": -1}
TE_ROUNDS = 300
TE_CHECK = ("2020-01-01", CONST_TO)     # the forecast's out-of-year days read against the cells
TE_MARGIN = 0.05
#: what a yearly fit needs behind it (the tests make them small)
SIZES = {"map_runs": rs.MAP_MIN, "cost_runs": 100_000, "code_runs": 200, "cell_runs": 100, "te_runs": 100_000}

COLUMNS = {
    "fp": {"fp_news": "the surprises of the rivals of the dog's last 3 race days in their next 3 runs, those after "
                      "the dog's last race day and before today: sum / (n + k); 0 with none",
           "fp_n": "how many such runs (n)",
           "fp_news_vs_field": "fp_news less the mean of the race's other runners"},
    "rr": {"rr_gift_last": "the dog's last race day: the share of places the rivals' trouble gave it, less the usual "
                           "share for its position, finishers and lengths beaten",
           "rr_gift_dec": "the same over its earlier days, decayed and shrunk to 0",
           "rr_rivcost_last": "its last race day: the mean lengths trouble cost its rivals, less the usual for the "
                              "field and track"},
    "te": {"te_today": "the trouble count forecast for today from the box, the track and the neighbours' form",
           "te_shift": "te_today less the mean forecast of the dog's last 6 race days",
           "te_luck": "its trouble beyond the forecasts on earlier days, decayed and shrunk to 0",
           "te_today_vs_field": "te_today less the mean of the race's other runners"},
}
#: the columns screened (fp_news_vs_field and te_today_vs_field are twins once centred on the race; fp_n is a count)
SCREENED = {"fp": ("fp_news",), "rr": ("rr_gift_last", "rr_gift_dec", "rr_rivcost_last"),
            "te": ("te_today", "te_shift", "te_luck")}
#: te_luck is read beside the block's rule, not in it
RULE = {"fp": ("fp_news",), "rr": SCREENED["rr"], "te": ("te_today", "te_shift")}
EXPECTED_SIGN = {"fp_news": 1, "rr_gift_last": -1, "rr_gift_dec": -1}


# --------------------------------------------------------------------------------------------------------------------
# The frame every block reads
# --------------------------------------------------------------------------------------------------------------------

def make_frame(runs: pd.DataFrame, prices: pd.DataFrame | None) -> pd.DataFrame:
    """residual_swaps.repaired_frame's per-run frame and its path_mean6, esr_mean3 and brk_mean6, without the engine's
    other families (the test holds the two equal): only the columns the blocks read, in time order."""
    from greyhound.metrics import DogDays
    from greyhound.parity import attach_bsp
    df = attach_bsp(runs, prices).sort_values(["t", "race_id", "trap"], kind="stable").reset_index(drop=True)
    df = rs.RepairedEngine(blocks=())._per_run(df)
    dd = DogDays(df, sorted({c for c, _ in FORM.values()}), [])
    form = {name: dd.back(dd.window(c, n)) for name, (c, n) in FORM.items()}
    keep = [*KEY, "raceid", "race_date", "race_time", "t", "trap", "track", "distance_m", "field", "position", "won",
            "handicap", "comment", "trouble", "lbw", "gsr", "bsp_p_norm"]
    return df[keep].assign(**form)


def surprise(df: pd.DataFrame, min_map: int = rs.MAP_MIN) -> tuple[pd.Series, dict]:
    """s: the race-centred lengths less what the BSP implied (residual_swaps.new_signals, 'lbsc')."""
    race, year = race_codes(df), years(df)
    cell = rs.map_cell(df.field, df.distance_m)
    p, v, field = df.bsp_p_norm.to_numpy(float), -df.lbw.to_numpy(float), df.field.to_numpy(float)
    known = np.isfinite(v) & np.isfinite(p)
    known &= (np.bincount(race, weights=known) >= 3)[race]
    B, yc = rs.basis(p, field, race, known), rs._centred(v, race, known)
    maps = rs.fit_maps(year, cell, B, yc, min_map)
    s = pd.Series(yc - rs.map_value(maps, year, cell, B), index=df.index)
    return s, {"map_years": sorted(maps), "runs_with_s": int(s.notna().sum())}


def race_codes(df: pd.DataFrame) -> np.ndarray:
    return pd.factorize(df.race_id)[0]


def years(df: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(df.race_date).dt.year.to_numpy()


def early_days(df: pd.DataFrame) -> np.ndarray:
    return (df.race_date.astype(str) < CONST_TO).to_numpy()


def others_mean(x, race: np.ndarray) -> np.ndarray:
    """The mean of the race's OTHER runners that have a value; NaN with none."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    n = np.bincount(race, weights=ok)[race] - ok
    s = np.bincount(race, weights=np.where(ok, x, 0.0))[race] - np.where(ok, x, 0.0)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def places(race: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Where each row sits in a table of one line a race: (line, place in it, lines, width)."""
    line = pd.factorize(race)[0]
    slot = pd.Series(line).groupby(line).cumcount().to_numpy()
    return line, slot, int(line.max()) + 1 if len(line) else 0, int(slot.max()) + 1 if len(slot) else 0


# --------------------------------------------------------------------------------------------------------------------
# fp_: the news of the rivals
# --------------------------------------------------------------------------------------------------------------------

def rival_news(df: pd.DataFrame, s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """For each row, the sum and count of the surprises of every runner of the dog's last ``RACES_BACK`` race days (the
    last race of each) in its next ``NEXT_RUNS`` race days, those run AFTER the dog's last race day and BEFORE today.

    The window is strict on both sides: a rival's run before the dog's last race day, or on it, may have been against
    this dog, whose own form already says it; between its last race day and today it did not run, so none of its races,
    and none of its own surprises, can enter."""
    dog = pd.factorize(df.dog_id)[0].astype(np.int64)
    day = pd.to_datetime(df.race_date)
    day = (day - day.min()).dt.days.to_numpy(np.int64)
    span = int(day.max()) + 2
    race = race_codes(df).astype(np.int64)
    # one line a dog a day: its mean surprise, its last race
    order = np.lexsort((df.t.to_numpy(), day, dog))
    k = dog[order] * span + day[order]
    first = np.r_[True, k[1:] != k[:-1]]
    line = np.empty(len(df), np.int64)
    line[order] = np.cumsum(first) - 1
    last = order[np.r_[np.flatnonzero(first)[1:] - 1, len(order) - 1]]
    l_dog, l_day, l_race = dog[last], day[last], race[last]
    ok = s.notna().to_numpy()
    n = np.bincount(line, weights=ok)
    l_s = np.bincount(line, weights=np.where(ok, s.fillna(0.0), 0.0)) / np.maximum(n, 1)
    whole = np.where(n > 0, np.rint(l_s * UNIT), 0).astype(np.int64)
    # events: every race a dog ran, with each of its next race days
    keys, vals = [], []
    for j in range(1, NEXT_RUNS + 1):
        to = line + j
        i = np.flatnonzero(to < len(last))
        i = i[(l_dog[to[i]] == dog[i]) & (n[to[i]] > 0)]
        keys.append(race[i] * span + l_day[to[i]])
        vals.append(whole[to[i]])
    keys, vals = np.concatenate(keys), np.concatenate(vals)
    o = np.argsort(keys, kind="stable")
    keys, total = keys[o], np.r_[0, np.cumsum(vals[o])]
    # each line's window, race day by race day back
    news, count = np.zeros(len(last)), np.zeros(len(last))
    at = np.arange(len(last))
    for back in range(1, RACES_BACK + 1):
        i = at[back:]
        i = i[l_dog[i - back] == l_dog[i]]
        r = l_race[i - back] * span
        a, b = np.searchsorted(keys, r + l_day[i - 1], "right"), np.searchsorted(keys, r + l_day[i], "left")
        news[i] += (total[b] - total[a]) / UNIT
        count[i] += b - a
    return news[line], count[line]


def block_fp(df: pd.DataFrame, s: pd.Series, sizes: dict) -> tuple[pd.DataFrame, dict]:
    total, n = rival_news(df, s)
    y, e = s.to_numpy(float), early_days(df) & s.notna().to_numpy()
    grid = {k: _corr((total / (n + k))[e], y[e]) for k in NEWS_K}
    if not any(np.isfinite(v) for v in grid.values()):
        raise SystemExit("no data found: no rival ran again before a run with a surprise, so no shrinkage to choose")
    k = max(grid, key=lambda g: grid[g] if np.isfinite(grid[g]) else -np.inf)
    news = total / (n + k)
    out = pd.DataFrame({"fp_news": news, "fp_n": n, "fp_news_vs_field": news - others_mean(news, race_codes(df))},
                       index=df.index)
    none = pd.Series(n == 0).groupby(years(df)).mean()
    return out, {"constants": {"k_runs": k, "corr_with_s": {f"{g:g}": round(v, 5) for g, v in grid.items()}},
                 "checks": {"no_rival_news_share_by_year": {str(a): round(float(v), 5) for a, v in none.items()}}}


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan


# --------------------------------------------------------------------------------------------------------------------
# rr_: what the rivals' trouble gave the dog
# --------------------------------------------------------------------------------------------------------------------

def trouble_cost(df: pd.DataFrame, sizes: dict) -> tuple[np.ndarray, dict]:
    """Each run's lengths lost to trouble: greyhound/pit/trouble.py's prices (its yearly loop; its table keeps the cost
    private), each year's fitted on the years before it. NaN for a blank comment, which is not a clean run."""
    from greyhound.pit import ability, core, trouble
    o = df[["dog_id", "t", "race_date", "gsr"]].sort_values(["dog_id", "t"], kind="stable")
    prm = ability.estimate(o[(o.race_date.astype(str) < KF_FIT_BEFORE).to_numpy()], "gsr", before=KF_FIT_BEFORE)
    dayn = (core.day(o) - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    lev = ability.filter_dog_states(o.dog_id.to_numpy(), dayn, o.gsr.to_numpy(float), np.zeros(len(o), bool), prm)[0]
    miss = (o.gsr - lev).reindex(df.index).to_numpy(float)
    text, words = pd.factorize(df.comment.fillna("").astype(str))
    codes = [trouble.codes(c) for c in words]                   # far fewer comments than runs
    year = years(df)
    cost, fits = np.full(len(df), np.nan), {}
    for y in np.unique(year):
        prior = np.flatnonzero((year < y) & np.isfinite(miss))
        if len(prior) < sizes["cost_runs"]:
            fits[str(y)] = {"fit_runs": int(len(prior)), "note": "too few earlier runs: no prices"}
            continue
        price = trouble.fit_costs([codes[i] for i in text[prior]], np.clip(miss[prior], -20, 20), sizes["code_runs"])
        lose = lambda ts: sum(max(-price.get(c, 0.0), 0.0) for c in sorted(set(ts)))                # noqa: E731
        lost = np.array([min(lose(ts), trouble.COST_CAP) for ts in codes])
        here = year == y
        cost[here] = lost[text[here]]
        fits[str(y)] = {"fit_runs": int(len(prior)), "codes": len(price)}
    cost[rs.blank_comment(df.comment).to_numpy()] = np.nan
    return cost, {"ability": {k: v for k, v in prm.items() if k != "grid"}, "prices": fits}


def reranked(df: pd.DataFrame, cost: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(gift, finishers, kept): each finisher's places lost when every rival is given its trouble back and the dog
    itself is not, over the finishers less one. Kept: not a handicap, ``MIN_FIELD`` or more ran, every finisher's
    lengths and cost known. Both ranks are on the lengths with ties averaged, so a place is never gained."""
    race = race_codes(df)
    lbw, ran = df.lbw.to_numpy(float), df.position.notna().to_numpy()
    any_of = lambda v: (np.bincount(race, weights=v) > 0)[race]                                     # noqa: E731
    finishers = np.bincount(race, weights=ran)[race]
    kept = ~any_of(df.handicap.to_numpy(bool)) & (df.field.to_numpy(float) >= MIN_FIELD) & (finishers >= 2)
    kept &= ~any_of(ran & ~(np.isfinite(lbw) & np.isfinite(cost)))
    gift = np.full(len(df), np.nan)
    i = np.flatnonzero(kept & ran)
    if len(i):
        line, slot, m, w = places(race[i])
        L, A = np.full((m, w), np.nan), np.full((m, w), np.nan)
        L[line, slot], A[line, slot] = lbw[i], lbw[i] - cost[i]
        before = lambda T, own: (T < own).astype(float) + 0.5 * (T == own)                          # noqa: E731
        lost = np.zeros((m, w))
        for a in range(w):
            d = before(A, L[:, a:a + 1]) - before(L, L[:, a:a + 1])
            d[:, a] = 0.0                                       # the dog itself keeps its run
            lost[:, a] = d.sum(1)
        gift[i] = lost[line, slot] / (finishers[i] - 1.0)
    return gift, finishers, kept


def less_usual(x: np.ndarray, year: np.ndarray, fine: np.ndarray, coarse: np.ndarray, min_runs: int) -> np.ndarray:
    """``x`` less its mean in the ``fine`` cell over EARLIER years, or in the ``coarse`` one where the fine has under
    ``min_runs`` behind it; NaN where neither has them."""
    ok = np.isfinite(x)
    y = year - year.min()
    out = np.full(len(x), np.nan)
    for cell in (fine, coarse):
        width = int(cell.max()) + 1
        at, shape = y * width + cell, (int(y.max()) + 1, width)
        size = shape[0] * shape[1]
        tot = lambda v: np.cumsum(np.bincount(at, weights=v, minlength=size).reshape(shape), 0)     # noqa: E731
        s, n = tot(np.where(ok, x, 0.0)), tot(ok.astype(float))
        s, n = (np.vstack([np.zeros(width), v[:-1]])[y, cell] for v in (s, n))
        use = np.isnan(out) & ok & (n >= min_runs)
        out[use] = x[use] - s[use] / n[use]
    return out


def gift_figures(df: pd.DataFrame, sizes: dict) -> tuple[pd.DataFrame, dict]:
    """Each run's own gift and rivals' cost with what is usual taken out (no constant is chosen here)."""
    cost, notes = trouble_cost(df, sizes)
    gift, finishers, kept = reranked(df, cost)
    race, year = race_codes(df), years(df)
    fin, pos = np.minimum(finishers, 9).astype(int), np.minimum(df.position.fillna(0), 9).astype(int).to_numpy()
    band = np.digitize(np.nan_to_num(df.lbw.to_numpy(float)), [1.0, 3.0, 6.0], right=True)
    field = np.minimum(df.field, 9).astype(int).to_numpy()
    track = pd.factorize(df.track)[0] + 1                       # 0: no track given
    riv = np.where(kept, others_mean(cost, race), np.nan)
    fig = pd.DataFrame({
        "gift": less_usual(gift, year, (pos * 10 + fin) * 4 + band, pos * 10 + fin, sizes["cell_runs"]),
        "rivcost": less_usual(riv, year, track * 10 + field, field, sizes["cell_runs"])}, index=df.index)
    by = pd.DataFrame({"race": race, "year": year, "kept": kept, "hp": df.handicap.to_numpy(bool)})
    by = by.drop_duplicates("race")
    share = by.groupby("year").kept.mean()
    notes["races_kept_share_by_year"] = {str(y): round(float(v), 5) for y, v in share.items()}
    notes["handicap_share_by_year"] = {str(y): round(float(v), 5) for y, v in by.groupby("year").hp.mean().items()}
    fit = share[share.index >= FIT_FROM_YEAR]
    notes["kept_enough"] = {"min_share": MIN_KEPT, "from_year": FIT_FROM_YEAR,
                            "passes": bool(len(fit) and (fit >= MIN_KEPT).all())}
    g = gift[np.isfinite(gift)]
    notes["runs_given_a_place_share"] = round(float((g > 0).mean()), 5) if len(g) else None
    return fig, notes


def choose_against(df: pd.DataFrame, x: pd.Series, s: pd.Series) -> dict:
    """residual_swaps.choose for a figure that should predict a BAD surprise: the half-life and shrinkage whose level of
    ``x`` before a run has the most negative correlation with that run's ``s`` (its persistence is not the question)."""
    if len(df) and str(df.race_date.max()) >= CONST_TO:
        raise ValueError(f"constants are chosen on runs before {CONST_TO}, got {df.race_date.max()}")
    grid = {}
    for h in rs.DOG_HL:
        sums = rs.dog_sums(df, x, h)
        for k in rs.DOG_K:
            c = _corr(rs.level(sums, k).to_numpy(float), s.to_numpy(float))
            if np.isfinite(c):
                grid[(h, k)] = c
    if not grid:
        raise SystemExit("no data found: no earlier run to choose a constant on")
    best = min(grid, key=grid.get)
    return {"half_life_days": best[0], "k_runs": best[1], "corr_with_s": round(grid[best], 5),
            "grid": {f"{h:g}/{k:g}": round(v, 5) for (h, k), v in grid.items()}}


def block_rr(df: pd.DataFrame, s: pd.Series, sizes: dict) -> tuple[pd.DataFrame, dict]:
    from greyhound.pit import core
    fig, checks = gift_figures(df, sizes)
    e = early_days(df)
    c = choose_against(df[e], fig.gift[e], s[e])
    d = df[["dog_id", "race_date"]].join(fig)
    out = pd.DataFrame({"rr_gift_last": core.dog_lagged(d, "gift", 1),
                        "rr_gift_dec": rs.level(rs.dog_sums(df, fig.gift, c["half_life_days"]), c["k_runs"]),
                        "rr_rivcost_last": core.dog_lagged(d, "rivcost", 1)}, index=df.index)
    return out, {"constants": {"gift": c, "ability": checks.pop("ability")}, "checks": checks}


# --------------------------------------------------------------------------------------------------------------------
# te_: the trouble the neighbours promise
# --------------------------------------------------------------------------------------------------------------------

def neighbour_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """What the forecast reads, a row a runner: the box, the track and trip, the dog's own form and its nearest runners'
    inside and outside (NaN with none), the empty boxes beside it, and how many run its early pace. No history of
    trouble is among them: the question is what the neighbours add."""
    race, trap = race_codes(df), df.trap.to_numpy(float)
    x = {"track": pd.factorize(df.track)[0].astype(float),      # numbered as they come: a later track moves no code
         "trip": rs.map_cell(np.full(len(df), 4), df.distance_m).astype(float), "trap": trap,
         "field": df.field.to_numpy(float)}
    form = {c: df[c].to_numpy(float) for c in FORM}
    form["conflict"] = 2.5 * form["path_mean6"] - 1.5 - trap   # the box its line asks for (1 to 6) less its own
    o = np.lexsort((trap, race))
    same = race[o][1:] == race[o][:-1]
    boxes = np.maximum(6.0, pd.Series(trap).groupby(race).transform("max").to_numpy())
    x.update(form)
    for side, me, other in (("in", o[1:][same], o[:-1][same]), ("out", o[:-1][same], o[1:][same])):
        gap = np.full(len(df), np.nan)
        gap[me] = np.abs(trap[other] - trap[me])
        for c, v in form.items():
            z = np.full(len(df), np.nan)
            z[me] = v[other]
            x[f"{c}_{side}"] = z
        x[f"esr_diff_{side}"] = form["esr_mean3"] - x[f"esr_mean3_{side}"]
        there = trap > 1 if side == "in" else trap < boxes       # the rail has no box inside it, the last none outside
        x[f"empty_{side}"] = (there & ~(gap == 1)).astype(float)
    line, slot, m, w = places(race)
    E = np.full((m, w), np.nan)
    E[line, slot] = form["esr_mean3"]
    near = sum((np.abs(E - E[:, a:a + 1]) < 1.0).astype(np.int8) for a in range(w)) if w else E
    own = form["esr_mean3"]
    x["same_pace"] = np.where(np.isfinite(own), near[line, slot] - 1.0, np.nan)
    return pd.DataFrame(x, index=df.index).astype(np.float32)


def trouble_target(df: pd.DataFrame) -> pd.Series:
    """The run's trouble count, 3 at most; missing on a blank comment (residual_swaps.RepairedEngine)."""
    return df.trouble.astype(float).clip(0.0, 3.0)


def expected_trouble(df: pd.DataFrame, sizes: dict, params: dict | None = None,
                     rounds: int | None = None) -> tuple[pd.Series, dict]:
    """Each run's trouble forecast by trees fitted on the years before it; NaN in a year with too few behind it."""
    import lightgbm as lgb
    X, T, year = neighbour_inputs(df), trouble_target(df).to_numpy(float), years(df)
    names = list(X.columns)
    X = X.to_numpy(np.float32)
    out, fits = np.full(len(df), np.nan), {}
    for y in range(int(year.min()) + 1, int(year.max()) + 1):
        i, here = np.flatnonzero((year < y) & np.isfinite(T)), year == y
        if len(i) < sizes["te_runs"] or not here.any():
            fits[str(y)] = {"fit_runs": int(len(i)), "note": "too few earlier runs, or none to forecast"}
            continue
        rows = lgb.Dataset(X[i], T[i], feature_name=names, categorical_feature=["track"])
        m = lgb.train({**TE_PARAMS, **(params or {})}, rows, rounds or TE_ROUNDS)
        out[here] = m.predict(X[here])
        gain = pd.Series(m.feature_importance("gain"), names).sort_values(ascending=False)
        gain = gain / max(gain.sum(), 1e-9)
        fits[str(y)] = {"fit_runs": int(len(i)), "top_gain": {k: round(float(v), 4) for k, v in gain.head(8).items()}}
    return pd.Series(out, index=df.index), fits


def forecast_check(df: pd.DataFrame, That: pd.Series) -> dict:
    """The forecast's out-of-year R2 on 2020-2023 against residual_swaps' cells (track, trip, trap, field;
    updated daily, so not a soft opponent), on the same runs. The bar: the forecast's at least ``TE_MARGIN`` better."""
    day = df.race_date.astype(str)
    e = df[early_days(df)]
    e = e.assign(_T=trouble_target(e))
    st = rs._cell_stats(e, "_T")
    sse = {k: float(((e._T - rs.expected_from(st, k)) ** 2).mean()) for k in rs.CELL_K}
    k = min(sse, key=sse.get)
    cells, f = rs.expected_from(st, k), That[e.index]
    use = ((day[e.index] >= TE_CHECK[0]) & e._T.notna() & cells.notna() & f.notna()).to_numpy()
    if use.sum() < 2:
        return {"runs": int(use.sum()), "passes": None, "note": "no data found: no forecast run in the check's days"}
    t = e._T.to_numpy(float)[use]
    r2 = lambda v: float(1 - ((t - v.to_numpy(float)[use]) ** 2).sum() / ((t - t.mean()) ** 2).sum())   # noqa: E731
    a, b = r2(f), r2(cells)
    return {"runs": int(use.sum()), "days": list(TE_CHECK), "r2_forecast": round(a, 6), "r2_cells": round(b, 6),
            "cells_k": k, "margin": TE_MARGIN, "passes": bool(a >= b + TE_MARGIN * abs(b))}


def block_te(df: pd.DataFrame, s: pd.Series, sizes: dict, params: dict | None = None,
             rounds: int | None = None) -> tuple[pd.DataFrame, dict]:
    from greyhound.pit import core
    That, fits = expected_trouble(df, sizes, params, rounds)
    check = forecast_check(df, That)
    log.info("te: the forecast against the cells %s", check)
    x, e = trouble_target(df) - That, early_days(df)
    c = rs.choose(df[e], x[e], rs.dog_sums, rs.DOG_HL, rs.DOG_K)
    before = core.dog_lagged(df[["dog_id", "race_date"]].assign(_h=That), "_h", 6)
    out = pd.DataFrame({"te_today": That, "te_shift": That - before,
                        "te_luck": rs.level(rs.dog_sums(df, x, c["half_life_days"]), c["k_runs"]),
                        "te_today_vs_field": That - others_mean(That, race_codes(df))}, index=df.index)
    return out, {"constants": {"luck": c}, "checks": {"forecast_beats_cells": check, "fits": fits}}


BLOCKS = {"fp": block_fp, "rr": block_rr, "te": block_te}


# --------------------------------------------------------------------------------------------------------------------
# The early screen
# --------------------------------------------------------------------------------------------------------------------

def _by_day_se(score: np.ndarray, day: np.ndarray, info: float) -> float:
    return float(np.sqrt((np.bincount(day, weights=score) ** 2).sum()) / info) if info > 0 else np.nan


def _filled(x: np.ndarray, race: np.ndarray, use: np.ndarray) -> np.ndarray:
    """``x`` less its race's mean over the ``use`` rows, a missing value at that mean."""
    return np.nan_to_num(rs._centred(x, race, np.isfinite(x) & use))


def screen(df: pd.DataFrame, s: pd.Series, cols: pd.DataFrame, names, rule=None) -> dict:
    """By column, on days before CONST_TO: the slope of s, and of the winner on top of the BSP, each with its by-day z
    (a day's scores summed before they are squared)."""
    from research.greyhound.residual_lab import fit_slopes, groups, softmax, win_nll
    i = np.flatnonzero(early_days(df))
    d = df.iloc[i][["race_id", "race_date", "bsp_p_norm", "won"]]
    race = race_codes(d)
    o = np.argsort(race, kind="stable")                     # a race's rows together, as the lab's functions read them
    d, race, i = d.iloc[o], race[o], i[o]
    day = pd.factorize(d.race_date)[0]
    y, won, p = s.to_numpy(float)[i], np.nan_to_num(d.won.to_numpy(float)), d.bsp_p_norm.to_numpy(float)
    has = np.isfinite(y)
    priced = np.isfinite(p)
    full = (np.bincount(race, weights=~priced) == 0) & (np.bincount(race, weights=won) > 0)
    w = full[race] if len(race) else np.zeros(0, bool)
    out: dict = {"days": f"before {CONST_TO}",
                 "rule": f"|z| on s at least {SCREEN_Z:g} and the winner's slope of the same sign",
                 "columns": {}}
    for c in names:
        x = cols[c].to_numpy(float)[i]
        r: dict = {"in_the_rule": c in (rule or names), "expected_sign": EXPECTED_SIGN.get(c)}
        a = _filled(x, race, has)[has]
        info = float((a * a).sum())
        if info > 0:
            b = float((a * y[has]).sum() / info)
            se = _by_day_se(a * (y[has] - b * a), day[has], info)
            r.update(runs=int(has.sum()), runs_with_a_value=int((has & np.isfinite(x)).sum()),
                     sd_in_race=round(float(a.std()), 6), s_slope=float(f"{b:.6g}"),
                     s_slope_z=round(b / se, 3) if se > 0 else None)
        a = _filled(x, race, w)[w]
        sd = float(a.std()) if len(a) else 0.0
        if sd > 0:
            a = a / sd
            st, n = groups(race[w])
            base, wn = np.log(np.clip(p[w], 1e-9, 1.0)), won[w]
            b = float(fit_slopes(a[:, None], base, wn, st, n)[0])
            q = softmax(base + a * b, st, n)
            dealt = wn / np.repeat(np.add.reduceat(wn, st), n)
            info = float((np.add.reduceat(q * a * a, st) - np.add.reduceat(q * a, st) ** 2).sum())
            se = _by_day_se(a * (dealt - q), day[w], info)
            gain = (win_nll(base, wn, st, n) - win_nll(base + a * b, wn, st, n)).mean()
            r.update(races=int(len(st)), win_slope=float(f"{b / sd:.6g}"),
                     win_slope_z=round(b / se, 3) if se > 0 else None,
                     win_gain_a_race_in_sample=round(float(gain), 7))
        z, v = r.get("s_slope_z"), r.get("win_slope")
        r["goes_on"] = bool(z is not None and v is not None and abs(z) >= SCREEN_Z and z * v > 0)
        out["columns"][c] = r
    return out


# --------------------------------------------------------------------------------------------------------------------
# The job
# --------------------------------------------------------------------------------------------------------------------

def write_block(name: str, df: pd.DataFrame, s: pd.Series, last: str, out: Path, sizes: dict | None = None,
                info: dict | None = None, **kw) -> dict:
    """One block made, checked, screened and written; its notes."""
    if str(df.race_date.max()) > last:
        raise SystemExit(f"no reading: the runs reach {df.race_date.max()}, after {last}")
    clock = time.monotonic()
    cols, notes = BLOCKS[name](df, s, {**SIZES, **(sizes or {})}, **kw)
    if list(cols.columns) != list(COLUMNS[name]):
        raise SystemExit(f"no reading: {name} made {list(cols.columns)}, not {list(COLUMNS[name])}")
    cols = cols.astype(np.float32)
    tab = pd.concat([df[KEY], cols], axis=1)
    one = tab.drop_duplicates(KEY)
    null = cols.isna().groupby(years(df)).mean()
    notes = {"block": name, "last": last, "first_day": str(df.race_date.min()), "last_day": str(df.race_date.max()),
             "rows": int(len(one)), "duplicate_keys_dropped": int(len(tab) - len(one)), "columns": COLUMNS[name],
             "null_share_by_year": {c: {str(y): round(float(v), 5) for y, v in null[c].items()} for c in cols}, **notes}
    # the columns first: a fault in the screen loses the screen, not the block
    out.mkdir(parents=True, exist_ok=True)
    one.to_parquet(out / f"columns_{name}.parquet", index=False)
    try:
        notes["screen"] = screen(df, s, cols, SCREENED[name], RULE[name])
    except Exception as e:                                      # noqa: BLE001
        log.exception("%s: the screen failed", name)
        notes["screen"] = {"error": repr(e)}
    notes.update(seconds=round(time.monotonic() - clock, 1), **(info or {}))
    (out / f"notes_{name}.json").write_text(json.dumps(notes, indent=1, default=str))
    return notes


def run_blocks(blocks, df: pd.DataFrame, s: pd.Series, last: str, out: Path, sizes: dict | None = None,
               info: dict | None = None, kw: dict | None = None) -> list[str]:
    """Every block in turn, each written as it finishes; the names of those that failed."""
    failed = []
    for b in blocks:
        try:
            n = write_block(b, df, s, last, out, sizes, info, **(kw or {}).get(b, {}))
            brief = {k: n[k] for k in ("block", "rows", "checks", "screen", "seconds")}
            print(json.dumps(brief, indent=1, default=str), flush=True)
        except (Exception, SystemExit) as e:                    # noqa: BLE001
            log.error("%s failed: %s\n%s", b, e, traceback.format_exc())
            failed.append(b)
        gc.collect()
    return failed


def load_frame(store, last: str) -> tuple[pd.DataFrame, dict]:
    """The runs and the win market's prices of 2018 to ``last``, nothing later."""
    from greyhound.model import load_prices
    runs, notes = rs.load_study_runs(store, last=last)
    prices = load_prices(store, f"{rs.FIRST_YEAR}-{last[:4]}")
    if prices is None:
        raise SystemExit("no data found: no greyhound price files in the store")
    prices = prices[(prices.race_date.astype(str) <= last).to_numpy()]
    df = make_frame(runs, prices)
    if str(df.race_date.max()) > last:
        raise SystemExit(f"no reading: the runs reach {df.race_date.max()}, after {last}")
    return df, notes


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blocks", default="fp,rr,te", help=f"of {','.join(BLOCKS)}, made in this order")
    ap.add_argument("--last", default=LAST, help="the last day read (YYYY-MM-DD)")
    ap.add_argument("--store", default=None, help="the sources store root (default S3)")
    ap.add_argument("--out", default="out/columns")
    a = ap.parse_args(argv)
    blocks = [b for b in a.blocks.split(",") if b]
    if not blocks or set(blocks) - set(BLOCKS):
        raise SystemExit(f"unknown block in {a.blocks!r}: {sorted(BLOCKS)}")
    a.last = pd.Timestamp(a.last).strftime("%Y-%m-%d")
    from sources.common import Store
    clock = time.monotonic()
    df, runs = load_frame(Store(root=a.store), a.last)
    s, about = surprise(df)
    gc.collect()
    log.info("the frame: %d runs, %d with a surprise, in %.0f s", len(df), about["runs_with_s"],
             time.monotonic() - clock)
    failed = run_blocks(blocks, df, s, a.last, Path(a.out), info={"runs": runs, "surprise": about})
    if failed:
        log.error("failed blocks: %s", ",".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
