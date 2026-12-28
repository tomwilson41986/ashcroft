"""Repaired and new engine columns in the live residual, as swaps (ledger greyhound-residual-swaps-1224; tests 4 and 5 of
reports/greyhound_approach_review_1224/critique.md section 4).

The recipe is the live residual's (research/greyhound/residual_batch.py ``run_fold``, the ``win`` objective): a
winner-only race softmax on the BSP's log chance, the card-safe features of the fast-loop cache less
``gp_bsp_ae_car`` and ``gp_bsp_mkt_car``, wholly priced races less the twin-touched ones, the mean of 20 seeds, four
folds. Only the features differ. The arms, each against ``current``:

- ``dedup``: less the 11 exact duplicates (``DUPLICATES``, engine_core.md section 7).
- ``repair``: dedup, and every column a coded fault reaches swapped for the same column with the fault fixed, under a
  new name (``rp_<name>``, ``REPAIRED``). The faults: the meeting variant of times.py (``tn_``, ``et_``) read without
  the class term; P(best) on one fixed set of draws (``ab_p_best``, ``et_p_fastest``: the exact integral instead); a blank
  comment read as no trouble, not led, no finish (missing instead); the sire's record with the dog's own runs in it and
  the unknown sires pooled as one (left out; missing); a tie at the first sectional leaving no leader (the lead shared);
  a handicap's sectional, run over other ground from each start (missing). ``lb_fl1_wins`` stays as it is.
- ``trouble``: ``trouble_mean3`` and ``trouble_mean6`` replaced by ``xs_trouble``, the dog's decayed excess trouble: the
  engine's trouble count (a blank comment missing) less the one its track, trip, trap and field expected; ``trouble_mean1``
  kept.
- ``surprise``: ``xs_bl_dog`` and ``xs_bl_sire`` added: the decayed race-centred beaten lengths less what the BSP implied,
  of the dog, and of its sire's other progeny.
- ``both``: trouble and surprise.

**What is known when.** The new columns are made here from the raw runs, never by editing greyhound/. A run enters a
column only on a later DAY (greyhound.metrics DogDays, model/lagsafe.py, greyhound/pit/figs.py ``decayed``). The
expectation of beaten lengths given the BSP is refitted each year on the years before it; the half-lives and shrinkages
are chosen once, on runs before 2024 (``CONST_TO``), the first scored fold's first day, by the correlation of the level
before a run with that run's own figure (no price, no scored race). The engine is run on the runs to the last fold's last
day only, and the columns no fault reaches are compared with the cache's (``CONTROLS``): under ``MIN_AGREE`` of runners
alike there is no reading.

The reading (``read``), every arm less current on the same races, 90% intervals from 10,000 draws of the race days (seed 0):

1. the winner's log-loss gain a race over the BSP: the rule;
2. beside it, never in the rule: the place log-loss gain (first two of 2-place races) with one discount on the second place
   (p^lambda), fitted on the BSP alone over the races before each fold and used for every arm; the race-centred beaten
   lengths and the owner's normalised finishing position, each squared error against the expectation its year's map gives
   the arm's chances; the lay_bottom10 picks' A/E.

The rule. ``dedup`` and ``repair`` pass if the win gain's 90% lower bound is above ``TOL`` (-0.00005: not worse); ``repair`` is
a gain only if that bound is above 0. ``trouble``, ``surprise`` and ``both`` pass if the one-sided 95% bound is above 0
after Holm over the three, and the gain is positive in at least 3 of the 4 folds.

    python -m research.greyhound.residual_swaps --build --out out/columns
    python -m research.greyhound.residual_swaps --arm repair --folds 2024-01-01:2024-12-31 --columns out/columns --out out/arms
    python -m research.greyhound.residual_swaps --read out/arms --columns out/columns --out out/study

Read-only: S3 in, files out; nothing reaches Betfair, nothing live changes.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from greyhound.metrics import GreyhoundMetricsEngine
from research.greyhound import residual_batch as rb

log = logging.getLogger(__name__)

TAG = "greyhound-residual-swaps-1224"
FOLDS = rb.FOLDS
SEEDS = rb.SEEDS
STUDY_TO = FOLDS[-1][1]
CONST_TO = "2024-01-01"                 # every constant is chosen on runs before this day
KEY = ["race_id", "dog_id"]
FIRST_YEAR = 2018                       # the cache's own first year (greyhound/track.py runs_through)
ARMS = ("current", "dedup", "repair", "trouble", "surprise", "both")
NON_INFERIOR = ("dedup", "repair")
SIGNAL = ("trouble", "surprise", "both")
TOL, ALPHA, MIN_FOLDS = -0.00005, 0.05, 3
N_BOOT, BOOT_SEED = rb.N_BOOT, rb.BOOT_SEED
NEW = "rp_"

DUPLICATES = ("gsr_max1", "gp_gsr_l1", "gp_gsr_m3", "gsr_trouble_adj_max1", "esr_max1", "gp_lbw_l1", "gp_lbw_m3", "early_rank",
              "rating_vs_par_rank", "rating_vs_par_gap", "rating_vs_par_z")
_W = ("car", "l1", "m3", "m5", "w3", "w5", "w10")
#: every column a repaired fault reaches (tests/test_greyhound_residual_swaps.py checks the list against the engine)
REPAIRED = tuple(
    [f"{c}_mean{n}" for c in ("trouble", "led", "fin", "gsr_clean", "esr", "fsr") for n in (1, 3, 6)]
    + ["esr_max3", "esr_max6", "esr_ewm", "squeeze", "faster_inside", "sire_win"]
    + [f"{c}_{r}" for c in ("led_mean6", "esr_mean3", "esr_max3", "fsr_mean3") for r in ("rank", "gap", "z")]
    + [f"gp_{m}_{w}" for m in ("ep", "lead", "gain", "shape") for w in _W]
    + [f"gp_{m}_w5_{r}" for m in ("shape", "gain") for r in ("rank", "z")]
    + ["gp_proj_ep", "gp_proj_ep_rank", "gp_proj_ep_gap", "gp_leader_clarity", "gp_n_pace", "gp_lead_rate", "gp_lead_share",
       "gp_lead_comp", "gp_lead_value", "gp_pos_value"]
    + [f"tn_{g}_{s}" for g in ("gsr", "t28", "t91", "t365") for s in ("last", "mean3", "mean6", "best6")]
    + ["tn_var_last", "tn_var_rel_last", "tn_t91_mean3_z", "tn_t91_mean3_gap"]
    + [f"et_{e}_{u}" for e in ("last", "mean3", "wmean6", "best6", "eb") for u in ("rel", "s")]
    + ["et_sec_eb_s", "et_runin_eb_s", "et_split_s", "et_sd_rel", "et_sd_s", "et_n", "et_gap_best_len",
       "et_gap_second_len", "et_rank", "et_z", "et_p_fastest"]
    + ["lb_fb_cross", "lb_fb_cross_w", "lb_fb_esr_nearest", "ab_p_best"])
#: re-made with their families though a fault seldom or never moves them: lb_fb_cross reads the running line alone, et_n
#: counts the runs within 10% of standard, which the variant moves only at that line
UNMOVED = ("lb_fb_cross", "et_n")
TROUBLE_OUT = ("trouble_mean3", "trouble_mean6")
XS_TROUBLE, XS_DOG, XS_SIRE = "xs_trouble", "xs_bl_dog", "xs_bl_sire"
SIGNAL_COLS = (XS_TROUBLE, XS_DOG, XS_SIRE)
#: columns no fault reaches: the rebuild must give the cache's own values
CONTROLS = ("gsr_mean1", "gsr_mean3", "gsr_ewm", "days_since", "runs_before", "position_mean3", "lbw_mean3", "path_mean6",
            "trap_bias", "grade_par", "gp_nfpz_w5", "gp_lbsc_l1", "gp_gsr_w5", "gp_mkt_w5", "gp_rs_w5")
MIN_AGREE, AGREE_TOL = 0.99, 1e-3       # of runners, within a thousandth (a run corrected since moves a mean a little)
MIN_MATCH = 0.995                       # of the study's rows, those the rebuild must hold

# the constants' grids (chosen on runs before CONST_TO)
CELL_K = (20.0, 50.0, 100.0, 200.0, 500.0)
DOG_HL, DOG_K = (15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 960.0), (1.0, 3.0, 10.0, 30.0, 100.0)
SIRE_HL, SIRE_K = (90.0, 180.0, 365.0, 730.0, 1460.0), (30.0, 100.0, 300.0, 1000.0)
OUTCOMES = ("lbsc", "nfpz")
MAP_MIN, MAP_CELL_MIN = 5_000, 2_000    # runners behind a year's map, and behind a cell's own


# --------------------------------------------------------------------------------------------------------------------
# The repaired engine
# --------------------------------------------------------------------------------------------------------------------

def p_best_exact(m, sd, race, sims=None, seed=None, chunk: int = 20_000, nodes: int = 141) -> np.ndarray:
    """greyhound.ability.p_best without the draws: the chance that a runner's normal(m, sd) is its race's highest,
    integral of phi(z) prod over rivals of Phi((m_i + sd_i z - m_j) / sd_j), the trapezium rule on z in [-7, 7]. A runner
    without a rating is NaN and left out; one rated runner alone gets 1. ``sims`` and ``seed`` are taken and unused."""
    from scipy.special import ndtr
    m, sd, race = np.asarray(m, float), np.asarray(sd, float), np.asarray(race)
    out = np.full(len(m), np.nan)
    idx = np.flatnonzero(np.isfinite(m) & np.isfinite(sd))
    if not len(idx):
        return out
    codes, r = np.unique(race[idx], return_inverse=True)
    order = np.argsort(r, kind="stable")
    rs = r[order]
    starts = np.r_[0, np.flatnonzero(np.diff(rs)) + 1]
    sizes = np.diff(np.r_[starts, len(order)])
    pos = np.arange(len(order)) - np.repeat(starts, sizes)
    width = int(sizes.max())
    M, S = np.full((len(codes), width), -np.inf), np.ones((len(codes), width))
    M[rs, pos], S[rs, pos] = m[idx][order], np.maximum(sd[idx][order], 1e-6)
    z = np.linspace(-7.0, 7.0, nodes)
    w = np.exp(-0.5 * z * z)
    w /= w.sum()
    P = np.zeros((len(codes), width))
    for a in range(0, len(codes), chunk):
        mm, ss = M[a:a + chunk, :, None], S[a:a + chunk, :, None]
        for i in range(width):
            here = np.isfinite(mm[:, i, 0])
            x = np.where(here[:, None], mm[:, i], 0.0) + ss[:, i] * z
            f = np.ones_like(x)
            for j in range(width):
                if j != i:                                     # an empty place is -inf: the chance of beating it is 1
                    f *= ndtr((x - mm[:, j]) / ss[:, j])
            P[a:a + chunk, i] = np.where(here, f @ w, 0.0)
    P /= P.sum(1, keepdims=True)
    out[idx[order]] = P[rs, pos]
    return out


def blank_comment(comment: pd.Series) -> pd.Series:
    return comment.isna() | comment.astype(str).str.strip().str.lower().isin(["", "nan", "none"])


def unknown_sire(sire: pd.Series) -> pd.Series:
    return sire.isna() | sire.astype(str).str.strip().str.lower().isin(["", "unknown", "nan", "none", "n/a", "-"])


def sire_win(df: pd.DataFrame, k: float = 50.0) -> pd.Series:
    """The engine's sire strike rate (earlier days, shrunk to the population by ``k`` runs) over the sire's OTHER
    progeny; missing where the sire is unknown."""
    from model.lagsafe import race_lagged_expanding_count, race_lagged_expanding_mean, race_lagged_expanding_sum
    unknown = unknown_sire(df.sire)
    d = df[["race_id", "raceid", "race_date", "race_time", "dog_id", "won"]].assign(
        _sire=df.sire.astype(object).where(~unknown, "?").astype(str), _pop=0)
    tot = lambda keys: (race_lagged_expanding_sum(d, keys, "won").fillna(0.0),        # noqa: E731
                        race_lagged_expanding_count(d, keys, "won"))
    (w, n), (wo, no) = tot(["_sire"]), tot(["_sire", "dog_id"])
    pop = race_lagged_expanding_mean(d, "_pop", "won")
    return ((w - wo + k * pop) / (n - no + k)).where(~unknown)


class RepairedEngine(GreyhoundMetricsEngine):
    """The base engine with the per-run faults fixed: handicap sectionals out (of the runs and of their standards), a
    blank comment's trouble, led and finish missing (so its rating is no clear run's), the sire without the dog."""

    def _per_run(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.assign(sectional=df.sectional.where(~df.handicap.astype(bool)))
        df = super()._per_run(df)
        blank = blank_comment(df.comment)
        for c in ("trouble", "led", "fin", "gsr_clean"):     # gsr_trouble_adj keeps the rating: no credit is known
            df[c] = df[c].where(~blank)
        return df

    def _groups(self, df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
        out = super()._groups(df, feats)
        out["sire_win"] = sire_win(df)
        return out


def shared_lead(df: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """parity.per_run's measures with a tie at the first sectional shared: ``lead`` 1 over the dogs tied for the
    fastest, and ``shape`` read in the band of the better place (a tied leader was read as mid pack)."""
    from model.lagsafe import race_lagged_expanding_mean
    race, sec = df.race_id, df.sectional
    first = sec == sec.groupby(race).transform("min")
    lead = (first / first.groupby(race).transform("sum").replace(0, np.nan)).where(sec.notna())
    rank = sec.groupby(race).rank(method="min")
    pace = df.esr.groupby(race).transform("mean")
    tmp = df[["raceid", "race_date", "race_time", "track", "distance_m"]].assign(_pace=pace)
    pace = pace - race_lagged_expanding_mean(tmp, ["track", "distance_m"], "_pace")
    known = pace.notna() & sec.notna()
    nfp = (df.field - df.position) / (df.field - 1.0).where(df.field > 1)
    tmp = tmp.assign(_nfp=nfp.where(known), _pb=np.where(known, np.select([pace < -0.75, pace > 0.75], [0.0, 2.0], 1.0), -1.0),
                     _eb=np.where(known, np.select([rank == 1, rank == 2, rank <= 4], [0.0, 1.0, 2.0], 3.0), -1.0))
    expect = race_lagged_expanding_mean(tmp, ["track", "distance_m", "_eb", "_pb"], "_nfp", min_races=20)
    return m.assign(lead=lead.astype(float), shape=(nfp - expect).where(known))


def lead_values(df: pd.DataFrame, lead: pd.Series, share: pd.Series) -> tuple[pd.Series, pd.Series]:
    """parity's gp_lead_value and gp_pos_value with a shared lead counted by its share: the leaders' win rate at the track
    and trip on earlier days, the others', and today's mix of the two."""
    from model.lagsafe import race_lagged_expanding_mean
    t = df[["raceid", "race_date", "race_time", "track", "distance_m"]].assign(_lw=df.won * lead, _l=lead,
                                                                                _ow=df.won.where(lead == 0))
    mean = lambda c: race_lagged_expanding_mean(t, ["track", "distance_m"], c, min_races=20)       # noqa: E731
    lv, ov = mean("_lw") / mean("_l").replace(0, np.nan), mean("_ow")
    return lv, share * lv + (1 - share) * ov


@contextmanager
def fixes(keep: dict):
    """The block functions with their faults fixed, while the study calls them (restored after, the files untouched):
    the meeting variant against the standard PLUS the class's par (the engine's own fix of 11 Nov 2026), the exact
    P(best), the shared lead (``keep['m']`` holds the per-run measures parity read)."""
    from greyhound import ability, parity, times
    mv, pb, pr = times.meeting_variant, ability.p_best, parity.per_run

    def per_run(df):
        keep["m"] = shared_lead(df, pr(df))
        return keep["m"]
    times.meeting_variant = lambda df, standard: mv(df, standard + df.class_par_s)
    ability.p_best, parity.per_run = p_best_exact, per_run
    try:
        yield
    finally:
        times.meeting_variant, ability.p_best, parity.per_run = mv, pb, pr


def repaired_frame(runs: pd.DataFrame, prices: pd.DataFrame | None, names) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The repaired engine on ``runs`` (cleaned): the per-run frame, and the ``names`` it makes as float32 (the engine's
    own names, aligned to the frame; ``ab_p_best`` is made on the cache's rating, ``build``)."""
    from greyhound import etime, lib, parity, times
    from greyhound.metrics import DogDays
    eng = RepairedEngine(blocks=())
    df = parity.attach_bsp(runs, prices).sort_values(["t", "race_id", "trap"], kind="stable").reset_index(drop=True)
    df = eng._per_run(df)
    base = list(df.columns)
    got: dict[str, np.ndarray] = {}

    def take(frame):
        for c in frame.columns:
            if c in names:
                got[c] = pd.to_numeric(frame[c], errors="coerce").to_numpy(np.float32)
    feats: list[str] = []
    for step in (eng._dog_form, eng._groups, eng._race_relative):
        df = df.join(step(df, feats))
    take(df)
    keep: dict = {}
    with fixes(keep):
        cols, _ = parity.calculate(df, DogDays)
        cols["gp_lead_value"], cols["gp_pos_value"] = lead_values(df, keep["m"]["lead"], cols.gp_lead_share)
        take(cols)
        del cols
        take(times.calculate(df, DogDays)[0])
        take(etime.calculate(df, DogDays)[0])
    take(lib.first_bend(df).add_prefix(lib.PREFIX))
    df = df[base].assign(nfpz=keep["m"]["nfpz"])
    gc.collect()
    return df, pd.DataFrame(got, index=df.index)


# --------------------------------------------------------------------------------------------------------------------
# The new signals
# --------------------------------------------------------------------------------------------------------------------

def _cell_stats(df: pd.DataFrame, value: str) -> list[tuple[pd.Series, pd.Series]]:
    """Earlier days' mean and count of ``value``: everyone, the track and trip, its trap, its field."""
    from model.lagsafe import race_lagged_expanding_count, race_lagged_expanding_mean
    d = df[["raceid", "race_date", "race_time", "track", "distance_m", "trap", "field", value]].assign(_pop=0)
    keys = (["_pop"], ["track", "distance_m"], ["track", "distance_m", "trap"], ["track", "distance_m", "trap", "field"])
    return [(race_lagged_expanding_mean(d, k, value), race_lagged_expanding_count(d, k, value)) for k in keys]


def expected_from(stats, k: float) -> pd.Series:
    """Each level's mean shrunk to the level above it by ``k`` runs."""
    e = stats[0][0]
    for m, n in stats[1:]:
        e = (m.fillna(0.0) * n + k * e) / (n + k)
    return e


def level(sums: pd.DataFrame, k: float) -> pd.Series:
    """The decayed sums (figs.decayed's sw, swx) shrunk to 0 by ``k`` runs; missing with nothing behind it."""
    return (sums.swx / (sums.sw + k)).where(sums.sw > 1e-3)


def dog_sums(df: pd.DataFrame, x: pd.Series, half_life: float) -> pd.DataFrame:
    from greyhound.pit.figs import decayed
    return decayed(df, x, pd.Series(1.0, index=df.index), half_life)


def sire_sums(df: pd.DataFrame, x: pd.Series, half_life: float) -> pd.DataFrame:
    """The sire's OTHER progeny: its decayed sums less the dog's own; nothing where the sire is unknown."""
    from greyhound.pit.figs import decayed
    unknown = unknown_sire(df.sire)
    s = pd.factorize(df.sire.astype(object).where(~unknown, "?").astype(str))[0].astype(np.int64)
    own = pd.factorize(pd.MultiIndex.from_arrays([s, df.dog_id]))[0].astype(np.int64)
    one = pd.Series(1.0, index=df.index)
    d = df[["race_date"]]
    a, b = decayed(d.assign(dog_id=s), x, one, half_life), decayed(d.assign(dog_id=own), x, one, half_life)
    out = a - b
    return out.where(~unknown, 0.0).assign(sw=lambda t: t.sw.clip(lower=0.0))


def choose(df: pd.DataFrame, x: pd.Series, sums, half_lives, ks) -> dict:
    """The half-life and shrinkage whose level before a run correlates best with the run's own figure (``df`` holds the
    runs before CONST_TO only). The grid beside it."""
    if len(df) and str(df.race_date.max()) >= CONST_TO:
        raise ValueError(f"constants are chosen on runs before {CONST_TO}, got {df.race_date.max()}")
    grid = {}
    for h in half_lives:
        s = sums(df, x, h)
        for k in ks:
            v = level(s, k)
            ok = (v.notna() & x.notna()).to_numpy()
            if ok.sum() > 2 and v[ok].std() > 0:
                grid[(h, k)] = float(np.corrcoef(v[ok], x[ok])[0, 1])
    if not grid:
        raise SystemExit("no data found: no earlier run to choose a constant on")
    best = max(grid, key=grid.get)
    return {"half_life_days": best[0], "k_runs": best[1], "corr": round(grid[best], 5),
            "grid": {f"{h:g}/{k:g}": round(v, 5) for (h, k), v in grid.items()}}


def _centred(v: np.ndarray, race: np.ndarray, known: np.ndarray) -> np.ndarray:
    """``v`` less its mean over the race's ``known`` rows (NaN elsewhere). ``race``: codes 0.."""
    n = int(race.max()) + 1 if len(race) else 0
    c = np.bincount(race, weights=known, minlength=n)
    s = np.bincount(race, weights=np.where(known, v, 0.0), minlength=n)
    return np.where(known, v - (s / np.maximum(c, 1))[race], np.nan)


def basis(p: np.ndarray, field: np.ndarray, race: np.ndarray, known: np.ndarray) -> np.ndarray:
    """x, x^2 and x^3 of x = log(field x chance), held to [-4, 2], each centred on the race's known runners."""
    x = np.clip(np.log(np.clip(field * p, 1e-9, None)), -4.0, 2.0)
    return np.column_stack([_centred(x ** j, race, known) for j in (1, 2, 3)])


def map_cell(field, distance) -> np.ndarray:
    """Field (4 or fewer, 5, 6 or more) by trip (under 400 m, to 550 m, over)."""
    f, d = np.asarray(field, float), np.asarray(distance, float)
    return (np.clip(f, 4, 6).astype(int) - 4) * 3 + np.where(d < 400, 0, np.where(d <= 550, 1, 2))


def fit_maps(year: np.ndarray, cell: np.ndarray, B: np.ndarray, y: np.ndarray, min_rows: int = MAP_MIN,
             min_cell: int = MAP_CELL_MIN) -> dict:
    """{year: {cell: coefficients}}: ``y`` (race-centred) on the basis, least squares, each year on the years BEFORE it; a
    cell with too few runners uses the whole field's. A year with too little behind it has no map."""
    ok = np.isfinite(y) & np.isfinite(B).all(1)
    ridge = 1e-6 * np.eye(B.shape[1])
    out = {}
    for yr in range(int(year.min()) + 1, int(year.max()) + 1):
        past = ok & (year < yr)
        if past.sum() < min_rows:
            continue
        solve = lambda i: np.linalg.solve(B[i].T @ B[i] + ridge * i.sum(), B[i].T @ y[i])      # noqa: E731
        whole = solve(past)
        out[yr] = {}
        for c in range(9):
            i = past & (cell == c)
            out[yr][c] = (solve(i) if i.sum() >= min_cell else whole).tolist()
    return out


def map_value(maps: dict, year: np.ndarray, cell: np.ndarray, B: np.ndarray) -> np.ndarray:
    out = np.full(len(B), np.nan)
    for yr, cells in maps.items():
        for c, beta in cells.items():
            i = (year == int(yr)) & (cell == int(c))
            out[i] = B[i] @ np.asarray(beta)
    return out


def new_signals(df: pd.DataFrame, min_map: int = MAP_MIN) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The three new columns for the per-run frame; the outcome rows (race-centred lengths and normalised finish, the
    map's cell); and what was fitted (constants, yearly maps)."""
    early = (df.race_date.astype(str) < CONST_TO).to_numpy()
    e = df[early]
    fitted: dict = {}
    # trouble over what the track, trip, trap and field expected
    st_e = _cell_stats(e, "trouble")
    sse = {k: float(((e.trouble - expected_from(st_e, k)) ** 2).mean()) for k in CELL_K}
    kc = min(sse, key=sse.get)
    fitted["trouble_cell"] = {"k_runs": kc, "mse": {f"{k:g}": round(v, 6) for k, v in sse.items()}}
    x = df.trouble - expected_from(_cell_stats(df, "trouble"), kc)
    fitted["trouble_dog"] = c = choose(e, x[early], dog_sums, DOG_HL, DOG_K)
    cols = {XS_TROUBLE: level(dog_sums(df, x, c["half_life_days"]), c["k_runs"])}
    # beaten lengths over what the BSP implied, the whole field priced
    race = pd.factorize(df.race_id)[0]
    year = pd.to_datetime(df.race_date).dt.year.to_numpy()
    cell = map_cell(df.field, df.distance_m)
    p = df.bsp_p_norm.to_numpy(float)
    y = {"lbsc": -df.lbw.to_numpy(float), "nfpz": df.nfpz.to_numpy(float)}
    fitted["maps"] = {}
    for name, v in y.items():
        known = np.isfinite(v) & np.isfinite(p)
        known &= (np.bincount(race, weights=known) >= 3)[race]
        B, yc = basis(p, df.field.to_numpy(float), race, known), _centred(v, race, known)
        maps = fit_maps(year, cell, B, yc, min_map)
        fitted["maps"][name] = maps
        y[name] = yc
        if name == "lbsc":
            s = pd.Series(yc - map_value(maps, year, cell, B), index=df.index)
    fitted["surprise_dog"] = c = choose(e, s[early], dog_sums, DOG_HL, DOG_K)
    cols[XS_DOG] = level(dog_sums(df, s, c["half_life_days"]), c["k_runs"])
    fitted["surprise_sire"] = c = choose(e, s[early], sire_sums, SIRE_HL, SIRE_K)
    cols[XS_SIRE] = level(sire_sums(df, s, c["half_life_days"]), c["k_runs"])
    fitted["runs_before_const_to"] = int(early.sum())
    fitted["runs_with_a_surprise"] = int(s.notna().sum())
    outcomes = df[KEY].assign(y_lbsc=y["lbsc"], y_nfpz=y["nfpz"], cell=cell)
    return pd.DataFrame(cols, index=df.index).astype(np.float32), outcomes, fitted


# --------------------------------------------------------------------------------------------------------------------
# The place read: one discount, on the BSP alone
# --------------------------------------------------------------------------------------------------------------------

def fit_discount(d: pd.DataFrame, before: str) -> dict:
    """lambda of the second place: P(j second | i first) = p_j^lambda / sum over k != i of p_k^lambda, by maximum
    likelihood on the BSP's chances over the study's races before ``before`` with one first and one second."""
    from scipy.optimize import minimize_scalar
    t = d[(d.day < before).to_numpy()]
    pos = t.position.to_numpy(float)
    r = pd.factorize(t.race_id)[0]
    n = int(r.max()) + 1 if len(r) else 0
    ok = (np.bincount(r, weights=pos == 1, minlength=n) == 1) & (np.bincount(r, weights=pos == 2, minlength=n) == 1)
    lp = np.log(np.clip(t.bsp_p_norm.to_numpy(float), 1e-9, 1.0))
    rest = ok[r] & (pos != 1)
    if not rest.any():
        raise SystemExit(f"no data found: no race before {before} to fit the place discount on")
    g, x, second = r[rest], lp[rest], pos[rest] == 2

    def nll(lam):
        s = np.bincount(g, weights=np.exp(lam * x), minlength=n)[ok]
        return (np.log(s).sum() - lam * x[second].sum()) / ok.sum()
    f = minimize_scalar(nll, bounds=(0.2, 2.0), method="bounded", options={"xatol": 1e-6})
    return {"lambda": round(float(f.x), 6), "races": int(ok.sum()), "before": before, "nll": round(float(f.fun), 6),
            "nll_undiscounted": round(float(nll(1.0)), 6)}


def discounted_top2(p, race, lam) -> np.ndarray:
    """Each runner's chance of the first two: p_i + sum over j != i of p_j p_i^lambda / sum over k != j of p_k^lambda
    (``lam`` a value or one a row; 1: residual_batch.harville_top2)."""
    p = np.clip(np.asarray(p, float), 1e-12, 1.0 - 1e-12)
    e = p ** lam
    tot = lambda v: pd.Series(v).groupby(np.asarray(race)).transform("sum").to_numpy()        # noqa: E731
    t = p / np.maximum(tot(e) - e, 1e-300)
    return np.clip(p + e * (tot(t) - t), 0.0, 1.0)


# --------------------------------------------------------------------------------------------------------------------
# The columns job
# --------------------------------------------------------------------------------------------------------------------

def load_study_runs(store, last: str = STUDY_TO) -> tuple[pd.DataFrame, dict]:
    """The GBGB runs of 2018 to ``last`` from the year tables, cleaned as the cache's (greyhound/track.py runs_through,
    which fetches and STORES the last days: not used here, this study writes nothing to the store)."""
    from greyhound.data import clean
    frames = [store.get_parquet(f"gbgb/runs_{y}.parquet") for y in range(FIRST_YEAR, int(last[:4]) + 1)]
    held = [f for f in frames if f is not None and len(f)]
    if not held:
        raise SystemExit("no data found: no gbgb/runs_<year>.parquet in the store")
    raw = pd.concat(held, ignore_index=True)
    raw = raw[raw.race_date.astype(str) <= last]
    one = raw.drop_duplicates(["race_id", "trap", "dog_id"], keep="last")
    out = clean(one)
    return out, {"year_tables": len(held), "rows_in": int(len(raw)), "duplicates_dropped": int(len(raw) - len(one)),
                 "dropped_by_clean": int(len(one) - len(out)),
                 "dropped_by_clean_why": "no dog, race, date or off time (the trials), or a race with no winner",
                 "rows_out": int(len(out)), "first_day": str(out.race_date.min()), "last_day": str(out.race_date.max())}


def agreement(cache: pd.DataFrame, rebuilt: pd.DataFrame, names) -> dict:
    """The share of runners on whom the rebuild and the cache agree (both missing, or within AGREE_TOL), by column."""
    j = cache[[*KEY, *names]].merge(rebuilt[[*KEY, *names]].drop_duplicates(KEY), on=KEY, suffixes=("", "_new"))
    by = {}
    for c in names:
        x, y = j[c].to_numpy(float), j[f"{c}_new"].to_numpy(float)
        same = (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= AGREE_TOL * np.maximum(1.0, np.abs(x)))
        by[c] = round(float(same.mean()), 5) if len(j) else 0.0
    return {"runners": int(len(j)), "tolerance": AGREE_TOL, "min_agree": MIN_AGREE, "by_column": by, "worst": min(by.values())}


def faults(df: pd.DataFrame) -> dict:
    """How many runs each fault touches (the review found no figure for them)."""
    share = lambda v: round(float(np.mean(v)), 5) if len(v) else None                         # noqa: E731
    sec = df.sectional[~df.handicap.astype(bool)]
    first = sec == sec.groupby(df.race_id).transform("min")
    led = first.groupby(df.race_id).sum()
    blank = blank_comment(df.comment)
    return {"blank_comment": share(blank), "blank_comment_by_year": {
                str(k): round(float(v), 5) for k, v in blank.groupby(pd.to_datetime(df.race_date).dt.year).mean().items()},
            "handicap_runs": share(df.handicap.astype(bool)), "races_with_a_first_sectional": int((led > 0).sum()),
            "races_led_by_a_tie": share(led[led > 0] > 1), "unknown_sire": share(unknown_sire(df.sire))}


def build(out: Path) -> int:
    """The new columns for every study row, the fitted constants, maps and discounts, and the data report, to files."""
    from greyhound import fastloop as fl
    from greyhound.model import load_prices
    from research.greyhound import sp_offset as so
    from sources.common import Store
    store = Store()
    cache, meta = fl.load_cache(store)
    if str(meta.get("last_day")) < STUDY_TO:
        raise SystemExit(f"no reading: the cache ends {meta.get('last_day')}, before {STUDY_TO}")
    missing = sorted((set(REPAIRED) | set(DUPLICATES) | set(TROUBLE_OUT) | set(CONTROLS)) - set(cache.columns))
    if missing:
        raise SystemExit(f"no reading: the cache lacks {missing}")
    base = rb.base_features(cache, meta)
    for a in ARMS:                                             # refuse here, not in 24 fit jobs, a column no arm can swap
        arm_features(a, base)
    cache = cache.assign(day=pd.to_datetime(cache.t).dt.strftime("%Y-%m-%d"))
    keep, touched = so.study_rows(cache, True)
    priced = cache.bsp_p_norm.notna().to_numpy()
    upto = (cache.day <= STUDY_TO).to_numpy()
    data = {"cache_rows": int(len(cache)), "cache_rows_to_study_end": int(upto.sum()),
            "dropped_not_wholly_priced": int((upto & ~priced).sum()), "dropped_twin_touched": int((upto & priced & ~keep).sum()),
            "twin_touched_races_whole_cache": touched}
    best = p_best_exact(cache.lb_kr, cache.lb_kr_sd, cache.race_id).astype(np.float32)
    cols = list(dict.fromkeys([*rb.KEEP_COLS, *CONTROLS]))
    d = cache.loc[keep & upto, [c for c in cols if c in cache.columns]].reset_index(drop=True)
    d = d.assign(**{f"{NEW}ab_p_best": best[keep & upto]})
    del cache, best
    gc.collect()
    data.update({"study_rows": int(len(d)), "study_races": int(d.race_id.nunique()), "first_day": d.day.min(),
                 "last_day": d.day.max(), "duplicate_keys": int(d.duplicated(KEY).sum()),
                 "null_keys": int(d[KEY].isna().any(axis=1).sum())})
    if data["duplicate_keys"]:
        raise SystemExit(f"no reading: {data['duplicate_keys']} duplicate runners in the study's rows")
    discounts = {lo: fit_discount(d, lo) for lo, _ in FOLDS}
    runs, data["runs"] = load_study_runs(store)
    data["faults"] = faults(runs)
    df, made = repaired_frame(runs, load_prices(store, fl.PRICE_YEARS), set(REPAIRED) | set(CONTROLS))
    del runs
    gc.collect()
    lack = sorted((set(REPAIRED) | set(CONTROLS)) - set(made.columns) - {"ab_p_best"})
    if lack:
        raise SystemExit(f"no reading: the repaired engine did not make {lack}")
    sig, outcomes, fitted = new_signals(df)
    rebuilt = pd.concat([df[KEY], made[list(CONTROLS)]], axis=1)
    controls = agreement(d, rebuilt, CONTROLS)
    del rebuilt
    frame = pd.concat([df[KEY], made.drop(columns=list(CONTROLS)).add_prefix(NEW), sig], axis=1).drop_duplicates(KEY)
    del made, sig, df
    gc.collect()
    j = d[[*KEY, f"{NEW}ab_p_best"]].merge(frame, on=KEY, how="left", indicator="_m")
    data["study_rows_matched"] = round(float((j._m == "both").mean()), 6)
    j = j.drop(columns="_m")
    data["null_share_of_new_columns"] = {c: round(float(j[c].isna().mean()), 5) for c in j.columns if c not in KEY}
    scored = d[["race_id", "dog_id"]][(d.day >= FOLDS[0][0]).to_numpy()]
    out.mkdir(parents=True, exist_ok=True)
    j.to_parquet(out / "columns.parquet", index=False)
    scored.merge(outcomes, on=KEY, how="left").to_parquet(out / "outcomes.parquet", index=False)
    info = {"tag": TAG, "cache": {k: meta.get(k) for k in ("hash", "last_day", "built_utc")}, "study_to": STUDY_TO,
            "data": data, "controls": controls, "discounts": discounts, "fitted": fitted}
    (out / "columns.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({k: v for k, v in info.items() if k != "fitted"}, indent=1, default=str))
    if controls["worst"] < MIN_AGREE or data["study_rows_matched"] < MIN_MATCH:
        raise SystemExit(f"no reading: the rebuild is not the cache's runs (worst control {controls['worst']}, matched "
                         f"{data['study_rows_matched']})")
    return 0


# --------------------------------------------------------------------------------------------------------------------
# One arm on its folds
# --------------------------------------------------------------------------------------------------------------------

def arm_features(arm: str, base: list[str]) -> list[str]:
    """The arm's features from the current recipe's, a swapped column in its old one's place."""
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}: {ARMS}")
    swap: dict[str, str | None] = {}
    add: list[str] = []
    if arm in ("dedup", "repair"):
        swap.update({c: None for c in DUPLICATES})
    if arm == "repair":
        swap.update({c: NEW + c for c in REPAIRED})
    if arm in ("trouble", "both"):
        swap.update({TROUBLE_OUT[0]: XS_TROUBLE, TROUBLE_OUT[1]: None})
    if arm in ("surprise", "both"):
        add += [XS_DOG, XS_SIRE]
    absent = sorted(set(swap) - set(base))
    if absent:
        raise SystemExit(f"no reading: arm {arm} swaps columns the recipe does not read: {absent}")
    return [f for f in (swap.get(c, c) for c in base) if f is not None] + add


def fit_arm(arm: str, folds, seeds, columns: Path, out: Path, params: dict | None = None) -> int:
    from greyhound import fastloop as fl
    from research.greyhound import sp_offset as so
    from sources.common import Store
    info = json.loads((columns / "columns.json").read_text())
    df, meta = fl.load_cache(Store())
    if meta["hash"] != info["cache"]["hash"]:
        raise SystemExit(f"no reading: the columns were made beside cache {info['cache']['hash']}, this is {meta['hash']}")
    base = rb.base_features(df, meta)
    df = df.assign(day=pd.to_datetime(df.t).dt.strftime("%Y-%m-%d"))
    keep, dropped = so.study_rows(df, True)
    feats = arm_features(arm, base)
    new = [f for f in feats if f not in df.columns]
    m = df.loc[keep & (df.day <= max(hi for _, hi in folds)).to_numpy(), :]
    del df
    gc.collect()
    A = np.empty((len(m), len(feats)), dtype=np.float32)
    matched = j = None
    if new:
        t = pd.read_parquet(columns / "columns.parquet", columns=KEY + new)
        j = m[KEY].merge(t, on=KEY, how="left", indicator="_m", validate="many_to_one")
        matched = float((j._m == "both").mean())
        if matched < MIN_MATCH:
            raise SystemExit(f"no reading: the new columns cover {matched:.4f} of the study's rows")
        del t
    for i, f in enumerate(feats):
        A[:, i] = (j[f] if f in new else m[f]).to_numpy(np.float32, na_value=np.nan)
    j = None
    m = m[[c for c in rb.KEEP_COLS if c in m.columns]].reset_index(drop=True)
    gc.collect()
    log.info("%s: %d rows, %d features (%d new)", arm, len(m), len(feats), len(new))
    out.mkdir(parents=True, exist_ok=True)
    notes = {"arm": arm, "cache": {k: meta.get(k) for k in ("hash", "last_day", "built_utc")}, "touched_races_left_out": dropped,
             "base_features": len(base), "features": len(feats), "new_features": new, "matched": matched, "folds": []}
    for lo, hi in folds:
        r, fn = rb.run_fold(A, m, lo, hi, "win", seeds, params)
        log.info("%s fold %s..%s: %s", arm, lo, hi, {k: v for k, v in fn.items() if k != "seeds"})
        r.to_parquet(out / f"runners_{arm}_{lo}.parquet", index=False)
        notes["folds"].append(fn)
    (out / f"notes_{arm}_{'_'.join(f[0] for f in folds)}.json").write_text(json.dumps(notes, indent=1, default=str))
    return 0


# --------------------------------------------------------------------------------------------------------------------
# The reading
# --------------------------------------------------------------------------------------------------------------------

def race_table(r: pd.DataFrame, lam: dict, maps: dict) -> pd.DataFrame:
    """One arm's runners (``z``, ``won``, ``bsp_p_norm``, ``placed``, ``two_place``, ``y_lbsc``, ``y_nfpz``, ``cell``) to a
    race table: the loss under the BSP less the loss under the model, of the winner, of the first two (2-place races), and
    the mean squared error a runner of the race-centred lengths and normalised finish against the map's expectation."""
    race = r.race_id.to_numpy()
    code = pd.factorize(race)[0]
    p = {"b": rb._softmax(np.log(np.clip(r.bsp_p_norm.to_numpy(float), 1e-9, 1.0)), race), "m": rb._softmax(r.z.to_numpy(float), race)}
    won, two = r.won.to_numpy(float), r.two_place.to_numpy(bool)
    y = np.where(two, r.placed.to_numpy(float), 0.0)
    ll = r.fold.map(lam).to_numpy(float)
    n = r.groupby("race_id").race_id.transform("size").to_numpy(float)
    year = pd.to_datetime(r.day).dt.year.to_numpy()
    t = {"race_id": race, "day": r.day.to_numpy(), "fold": r.fold.to_numpy(), "two": two}
    for k, q in p.items():
        t[f"win_{k}"] = np.where(won > 0, -np.log(np.clip(q, 1e-12, 1.0)), 0.0)
        s = np.clip(discounted_top2(q, race, ll), 1e-12, 1 - 1e-12)
        t[f"place_{k}"] = np.where(two, -(y * np.log(s) + (1 - y) * np.log(1 - s)), 0.0)
        for o in OUTCOMES:
            v = r[f"y_{o}"].to_numpy(float)
            known = np.isfinite(v)
            e = map_value(maps[o], year, r.cell.fillna(-1).to_numpy(float), basis(q, n, code, known))
            t[f"{o}_{k}"] = (v - e) ** 2
    g = pd.DataFrame(t).groupby("race_id", sort=False)
    tab = g.agg(day=("day", "first"), fold=("fold", "first"), two=("two", "all"))
    for s in ("win", "place"):
        tab[f"{s}_gain"] = g[f"{s}_b"].sum() - g[f"{s}_m"].sum()
    tab["place_gain"] = tab.place_gain.where(tab.two)
    for o in OUTCOMES:
        tab[f"{o}_gain"] = g[f"{o}_b"].mean() - g[f"{o}_m"].mean()
    return tab


STATS = ("win_gain", "place_gain", "lbsc_gain", "nfpz_gain", "ae_win")


def paired(tabs: dict, picked: dict, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[dict, dict]:
    """Every statistic of every arm on one set of day draws, each arm less current on current's races. Returns the
    reading and the draws of each arm's win gain less current's."""
    cur = tabs["current"]
    days = pd.Index(sorted(set(cur.day)), name="day")
    num, den, names = [], [], []

    def add(name, a: pd.Series, b: pd.Series):
        names.append(name)
        num.append(a.groupby(level=0).sum().reindex(days, fill_value=0.0).to_numpy(float))
        den.append(b.groupby(level=0).sum().reindex(days, fill_value=0.0).to_numpy(float))
    for a, t in tabs.items():
        if len(t) != len(cur) or not t.index.sort_values().equals(cur.index.sort_values()):
            raise ValueError(f"arm {a}: not the races of current")
        for s in STATS[:-1]:
            v = t.set_index("day")[s].dropna()
            add(f"{s}:{a}", v, pd.Series(1.0, index=v.index))
        w = picked[a][picked[a].bsp > 1].set_index("day")
        add(f"ae_win:{a}", w.won.astype(float), 1.0 / w.bsp)
    N, D = np.column_stack(num), np.column_stack(den)
    draws = rb.day_bootstrap(N, D, n_boot, seed)
    tot = D.sum(0)
    point = N.sum(0) / np.where(tot > 0, tot, np.nan)
    at = {n: i for i, n in enumerate(names)}
    r6 = lambda v: round(float(v), 6) if np.isfinite(v) else None                              # noqa: E731
    res = {"days": len(days), "races": int(len(cur)), "two_place_races": int(cur.two.sum()), "arms": {}}
    diffs = {}
    for a in tabs:
        x = {"lays": int((picked[a].bsp > 1).sum())}
        for s in STATS:
            i, c = at[f"{s}:{a}"], at[f"{s}:current"]
            x[s] = {"value": r6(point[i]), "90%": rb.interval(draws[:, i])}
            if a != "current":
                dd = draws[:, i] - draws[:, c]
                x[s]["less_current"] = {"value": r6(point[i] - point[c]), "90%": rb.interval(dd)}
                if s == "win_gain":
                    diffs[a] = dd
        res["arms"][a] = x
    return res, diffs


def verdicts(pooled: dict, by_fold: dict, diffs: dict) -> dict:
    """The registered rules: not worse than current for dedup and repair; above current after Holm over the three signal
    arms, and in at least MIN_FOLDS folds, for the rest. p: the share of the day draws at or below 0 (plus one)."""
    out = {}
    raw_low = lambda a: float(np.quantile(diffs[a], 0.05))                                     # noqa: E731
    for a in [a for a in NON_INFERIOR if a in diffs]:
        lo = raw_low(a)
        out[a] = {"rule": "not worse", "lower_90": round(lo, 7), "tolerance": TOL, "passed": bool(lo > TOL)}
        if a == "repair":
            out[a]["a_gain"] = bool(lo > 0)
    sig = [a for a in SIGNAL if a in diffs]
    p = {a: (float((diffs[a] <= 0).sum()) + 1) / (len(diffs[a]) + 1) for a in sig}
    alive = True
    for i, a in enumerate(sorted(sig, key=lambda k: p[k])):
        lev = ALPHA / (len(SIGNAL) - i)
        alive = alive and p[a] < lev
        gains = [f["arms"][a]["win_gain"]["less_current"]["value"] for f in by_fold.values()]
        pos = sum(1 for g in gains if g is not None and g > 0)
        out[a] = {"rule": "above current", "p_one_sided": round(p[a], 5), "holm_level": round(lev, 5),
                  "holm_lower_bound": round(float(np.quantile(diffs[a], lev)), 7), "holm_passed": bool(alive),
                  "folds_positive": pos, "folds": len(gains), "passed": bool(alive and pos >= MIN_FOLDS)}
    return out


def assemble(runners: dict, cuts: dict, prices: pd.DataFrame, outcomes: pd.DataFrame, info: dict, n_boot: int = N_BOOT) -> dict:
    from research.greyhound.residual_strategies import join_prices
    base = runners["current"]
    key = lambda r: r[KEY].sort_values(KEY).reset_index(drop=True)                             # noqa: E731
    for a, r in runners.items():
        if len(r) != len(base) or not key(r).equals(key(base)):
            raise ValueError(f"arm {a}: not the runners of current")
    side = rb.place_flags(join_prices(base, prices))[KEY + ["placed", "two_place"]].merge(
        outcomes.drop_duplicates(KEY), on=KEY, how="left", validate="one_to_one")
    lam = {f: x["lambda"] for f, x in info["discounts"].items()}
    tabs, picked = {}, {}
    for a, r in runners.items():
        r = r.merge(side, on=KEY, how="left", validate="one_to_one")
        tabs[a], picked[a] = race_table(r, lam, info["fitted"]["maps"]), rb.picks(r, cuts[a])
    pooled, diffs = paired(tabs, picked, n_boot)
    folds = {}
    for f in sorted(set(tabs["current"].fold)):
        folds[f], _ = paired({a: t[t.fold == f] for a, t in tabs.items()}, {a: q[q.fold == f] for a, q in picked.items()}, n_boot)
    v = verdicts(pooled, folds, diffs)
    return {"tag": TAG, "n_boot": n_boot, "seed": BOOT_SEED, "passed": [a for a in v if v[a]["passed"]],
            "failed": [a for a in v if not v[a]["passed"]], "verdicts": v,
            "coverage": {"runners": int(len(base)), "races": pooled["races"], "days": pooled["days"],
                         "two_place_races": pooled["two_place_races"], "first_day": str(base.day.min()),
                         "last_day": str(base.day.max()),
                         "runners_without_beaten_lengths": int(side.y_lbsc.isna().sum())},
            "pooled": pooled, "by_fold": folds}


def markdown(res: dict) -> str:
    c, info = res["coverage"], res["columns"]
    cell = lambda x: f"{x['value']} ({x['90%'][0]} to {x['90%'][1]})"                          # noqa: E731
    md = [f"## Repaired and new columns in the residual ({res['tag']})", "",
          f"Passed: {', '.join(res['passed']) or 'none'}. Failed: {', '.join(res['failed']) or 'none'}.", "",
          f"{c['runners']:,} runners of {c['races']:,} races on {c['days']} days, {c['first_day']} to {c['last_day']}; every arm on "
          f"the same races and seeds; 90% from {res['n_boot']:,} draws of the days (seed {res['seed']}).", "",
          "| Arm | Rule | Lower bound | Needed | p | Folds above 0 | Passed |", "|---|---|---|---|---|---|---|"]
    for a, v in res["verdicts"].items():
        if v["rule"] == "not worse":
            extra = "" if a != "repair" else f"; a gain: {'yes' if v['a_gain'] else 'no'}"
            md.append(f"| {a} | {v['rule']} | {v['lower_90']} (90%) | above {v['tolerance']} |  |  | "
                      f"{'yes' if v['passed'] else 'no'}{extra} |")
        else:
            md.append(f"| {a} | {v['rule']} | {v['holm_lower_bound']} (Holm, level {v['holm_level']}) | above 0, {MIN_FOLDS} folds | "
                      f"{v['p_one_sided']} | {v['folds_positive']} of {v['folds']} | {'yes' if v['passed'] else 'no'} |")
    md += ["", "### Gain over the BSP a race (90%)", "",
           "Win: the winner's log-loss, the rule. Beside it: place, the first two of 2-place races with one discount fitted on the "
           "BSP; lengths and finish, the squared error of the race-centred beaten lengths and of the normalised finish.", "",
           "| Arm | Win | Place | Lengths | Finish | Lay picks' win A/E |", "|---|---|---|---|---|---|"]
    for a, x in res["pooled"]["arms"].items():
        md.append(f"| {a} | " + " | ".join(cell(x[s]) for s in STATS) + " |")
    md += ["", "### Each arm less current (90%)", "", "| Fold | Arm | Win | Place | Lengths | Finish | Lay picks' win A/E |",
           "|---|---|---|---|---|---|---|"]
    for f, r in {"All": res["pooled"], **res["by_fold"]}.items():
        for a, x in r["arms"].items():
            if a != "current":
                md.append(f"| {f} | {a} | " + " | ".join(cell(x[s]["less_current"]) for s in STATS) + " |")
    d, f = info["data"], info["fitted"]
    md += ["", "### Data", "",
           f"- Cache {info['cache']['hash']} to {info['cache']['last_day']}: {d['cache_rows_to_study_end']:,} rows to {info['study_to']}, "
           f"{d['dropped_not_wholly_priced']:,} dropped (race not wholly priced), {d['dropped_twin_touched']:,} dropped (twin or short gap), "
           f"{d['study_rows']:,} kept in {d['study_races']:,} races, {d['first_day']} to {d['last_day']}; {d['duplicate_keys']} duplicate and "
           f"{d['null_keys']} null keys.",
           f"- GBGB runs for the new columns: {d['runs']['rows_in']:,} in, {d['runs']['duplicates_dropped']:,} duplicates and "
           f"{d['runs']['dropped_by_clean']:,} by cleaning ({d['runs']['dropped_by_clean_why']}), {d['runs']['rows_out']:,} out, "
           f"{d['runs']['first_day']} to {d['runs']['last_day']}; {d['study_rows_matched']:.4%} of the study's rows matched.",
           f"- Cache builds read by the jobs (UTC): {', '.join(res['cache_builds'])}.",
           f"- Untouched columns against the cache: the worst agrees on {info['controls']['worst']:.4%} of {info['controls']['runners']:,} "
           "runners.",
           f"- The faults: {json.dumps({k: v for k, v in d['faults'].items() if k != 'blank_comment_by_year'})}",
           f"- Constants, on {f['runs_before_const_to']:,} runs before {CONST_TO}: " + "; ".join(
               f"{k} half-life {f[k]['half_life_days']:g} days, shrinkage {f[k]['k_runs']:g} runs (correlation {f[k]['corr']})"
               for k in ("trouble_dog", "surprise_dog", "surprise_sire")) + f"; trouble cells {f['trouble_cell']['k_runs']:g} runs.",
           "- Place discount by fold: " + ", ".join(f"{k} {v['lambda']} ({v['races']:,} races)" for k, v in info["discounts"].items()),
           f"- {c['two_place_races']:,} races with a whole 2-place market; {c['runners_without_beaten_lengths']:,} scored runners with no "
           "beaten lengths (left out of that column only)."]
    return "\n".join(md)


def read_dir(folder: Path) -> tuple[dict, dict, list]:
    """Every arm's runners, cuts and notes under ``folder``; no reading on a missing or doubled fold, two caches, or arms
    fitted on different rows."""
    runners, cuts, notes = {a: {} for a in ARMS}, {a: {} for a in ARMS}, []
    for p in sorted(folder.rglob("notes_*.json")):
        n = json.loads(p.read_text())
        notes.append(n)
        for f in n["folds"]:
            lo = f["test"][0]
            if "cuts" not in f:
                raise SystemExit(f"no reading: {n['arm']} {lo}: {f.get('note')}")
            if lo in cuts[n["arm"]]:
                raise SystemExit(f"no reading: {n['arm']} {lo} is there twice")
            cuts[n["arm"]][lo] = f["cuts"]
            runners[n["arm"]][lo] = pd.read_parquet(p.parent / f"runners_{n['arm']}_{lo}.parquet")
    want = {lo for lo, _ in FOLDS}
    lack = {a: sorted(want - set(v)) for a, v in runners.items() if want - set(v)}
    if lack:
        raise SystemExit(f"no reading: folds missing {lack}")
    hashes = {n["cache"]["hash"] for n in notes}
    if len(hashes) != 1:
        raise SystemExit(f"no reading: the arms read different caches {sorted(map(str, hashes))}")
    for lo in want:
        rows = {(f["fit_rows"], f["test_rows"], tuple(f["seeds"]), f["es_from"]) for n in notes for f in n["folds"]
                if f["test"][0] == lo}
        if len(rows) != 1:
            raise SystemExit(f"no reading: fold {lo} was fitted on different rows or seeds {sorted(map(str, rows))}")
    return {a: pd.concat([v[lo] for lo in sorted(v)], ignore_index=True) for a, v in runners.items()}, cuts, notes


def read(folder: Path, columns: Path, out: Path) -> int:
    from research.greyhound.sp_lay_review import load_prices
    from sources.common import Store
    runners, cuts, notes = read_dir(folder)
    info = json.loads((columns / "columns.json").read_text())
    if info["cache"]["hash"] != notes[0]["cache"]["hash"]:
        raise SystemExit("no reading: the columns and the arms read different caches")
    res = assemble(runners, cuts, load_prices(Store(), "2024-2026"), pd.read_parquet(columns / "outcomes.parquet"), info)
    # one hash, but a nightly rebuild under it can fall between the jobs: the fit rows are checked, the builds listed
    res["cache_builds"] = sorted({str(n["cache"].get("built_utc")) for n in notes} | {str(info["cache"].get("built_utc"))})
    res.update({"folds": [list(f) for f in FOLDS], "columns": info, "fits": notes})
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(markdown(res))
    print(markdown(res))
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true", help="make the new columns, constants, maps and discounts (files, not S3)")
    ap.add_argument("--arm", choices=ARMS, help="fit one arm on --folds and write its test runners")
    ap.add_argument("--read", help="the folder holding every arm's fit files: the registered reading")
    ap.add_argument("--columns", help="the --build job's folder")
    ap.add_argument("--folds", default="", help="lo:hi,... (YYYY-MM-DD); default the four registered folds")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--out", default="out/residual_swaps")
    a = ap.parse_args(argv)
    if a.build:
        return build(Path(a.out))
    if not a.columns or not (a.arm or a.read):
        raise SystemExit("--build, or --columns with --arm or --read")
    if a.read:
        return read(Path(a.read), Path(a.columns), Path(a.out))
    return fit_arm(a.arm, rb.parse_folds(a.folds), tuple(range(1, a.seeds + 1)), Path(a.columns), Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
