"""
Custom Racing Metrics Engine.

Calculates 19 proprietary performance metrics for horse racing prediction.
All calculations are lag-safe — every feature uses ONLY data available
BEFORE that race (shift(1) pattern). No lookahead bias.

Metrics include: NFP, RB, WIV, WAX, WOA, CWO, ORR2, EPF, FSS, FCS,
PFD, WPMRF, PMW, OFS, DSLR, LRP, race strength, pace, trainer-jockey combos,
and within-race rankings.
"""

import re

import numpy as np
import pandas as pd

from model.lagsafe import (race_lagged_expanding_count, race_lagged_expanding_mean,
                           race_lagged_expanding_sum)
from model.perf_figures import MARGIN_WORDS
from model import feature_fixes

from model.draw_curve import add_draw_curve
from model.draw_metrics import DrawMetricsEngine
from model.form_windows import add_form_windows
from model.freshness_features import add_freshness_features
from model.intent_features import add_intent_features
from model.pace_metrics import PaceMetricsEngine
from model.race_shape import add_race_shape_features, asof_decayed_mean, day_index, race_code
from model.shape_form import add_shape_form
from model.shrinkage import shrunk_mean


# ---------------------------------------------------------------------------
# Vectorized helpers — replace slow groupby().apply(lambda ...) patterns
# ---------------------------------------------------------------------------

def _lag_expand_mean(df: pd.DataFrame, group_col, val_col: str) -> pd.Series:
    """Expanding mean of the group's EARLIER RACES, not its earlier rows.

    The obvious implementation lags by one row. That is correct only when the
    group runs once per race, which is true of a horse and of nothing else. A
    trainer, a jockey, a sire or a damsire regularly has two runners in the same
    race, and then the previous row is a rival in that race and its result is
    read straight into the feature.

    Thirty-six deployed features were doing exactly that. Routing every caller
    through the race-safe helper fixes them at once and stops the next one being
    written, which editing twenty call sites would not."""
    return race_lagged_expanding_mean(df, group_col, val_col)


def _lag_race_runs(df: pd.DataFrame, group_col) -> pd.Series:
    """How many runners the group had in EARLIER races.

    `grp.cumcount()` counts earlier rows, which for a sire or a trainer means
    counting its own other runners in today's race. It was the denominator of
    every shrunk sire rate, so the shrinkage weight itself carried the leak."""
    keys = [group_col] if isinstance(group_col, str) else list(group_col)
    cols = keys + ["race_date"] + [c for c in ("race_time", "raceid") if c in df.columns]
    # A slice of the columns the count needs, not `df.copy()`: the frame this
    # runs on is five hundred columns wide and this helper is called for every
    # sire, damsire and connection cell.
    d = df.loc[:, cols].copy()
    d["_one"] = 1.0
    return race_lagged_expanding_count(d, group_col, "_one")


def _lag_population_mean(df: pd.DataFrame, val_col: str, default: float) -> pd.Series:
    """Mean of `val_col` over every race that finished before this one.

    This is the prior the pedigree shrinkage pulls a thin sire towards, and it
    was `df[val_col].expanding().mean().shift(1)`: one whole-frame expanding
    mean lagged by a single ROW. Every runner's prior therefore contained the
    results of the rivals listed above it in its own race, and because the
    frame is re-sorted after the prior is built the values were also carried
    onto the wrong rows. Aggregating to races first removes both."""
    d = df.copy()
    d["_pop_key"] = 0
    return race_lagged_expanding_mean(d, "_pop_key", val_col).fillna(default)


def _lag_expand_std(df: pd.DataFrame, group_col, val_col: str) -> pd.Series:
    """Vectorized expanding std of lagged values within groups."""
    grp_key = group_col if isinstance(group_col, (list, tuple)) else [group_col]
    shifted = df.groupby(grp_key, sort=False)[val_col].shift(1)
    g = shifted.groupby([df[c] for c in grp_key], sort=False)
    return g.expanding().std().droplevel(list(range(len(grp_key)))).sort_index()


def _lag_expand_max(df: pd.DataFrame, group_col, val_col: str) -> pd.Series:
    """Vectorized expanding max of lagged values within groups."""
    grp_key = group_col if isinstance(group_col, (list, tuple)) else [group_col]
    shifted = df.groupby(grp_key, sort=False)[val_col].shift(1)
    return shifted.groupby([df[c] for c in grp_key], sort=False).cummax()


def _lag_cumsum(df: pd.DataFrame, group_col, val_col: str) -> pd.Series:
    """Running total over the group's earlier races. See `_lag_expand_mean`."""
    return race_lagged_expanding_sum(df, group_col, val_col)


def _lag_rolling_mean(df: pd.DataFrame, group_col, val_col: str,
                      window: int, min_periods: int = 1) -> pd.Series:
    """Vectorized: grp[col].apply(lambda x: x.shift(1).rolling(w, min_periods).mean())."""
    grp_key = group_col if isinstance(group_col, (list, tuple)) else [group_col]
    shifted = df.groupby(grp_key, sort=False)[val_col].shift(1)
    return shifted.groupby(
        [df[c] for c in grp_key], sort=False
    ).rolling(window, min_periods=min_periods).mean().droplevel(
        list(range(len(grp_key)))
    ).sort_index()


def _lag_rolling_std(df: pd.DataFrame, group_col, val_col: str,
                     window: int, min_periods: int = 2) -> pd.Series:
    """Vectorized: grp[col].apply(lambda x: x.shift(1).rolling(w, min_periods).std())."""
    grp_key = group_col if isinstance(group_col, (list, tuple)) else [group_col]
    shifted = df.groupby(grp_key, sort=False)[val_col].shift(1)
    return shifted.groupby(
        [df[c] for c in grp_key], sort=False
    ).rolling(window, min_periods=min_periods).std().droplevel(
        list(range(len(grp_key)))
    ).sort_index()


def _time_window_prior_stats(
    df: pd.DataFrame, entity_col: str, window_days: int, closed: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per-entity wins/runs over EARLIER DAYS within a trailing calendar window.

    For each row, considers the entity's runs on days strictly before this
    row's race date and within `window_days` of it. Today is excluded in full,
    not merely the current row: a trainer saddles several runners across a card
    and two in a single race, and a row-wise lag left those in the window, so
    the feature carried results from races that had not been run when the bet
    was struck. Rows with no in-window prior run get NaN for both outputs.
    `closed` is accepted for compatibility and no longer varies the right edge,
    which is always open.

    Returns (wins, runs) arrays aligned to df's positional order.
    """
    n = len(df)
    wins = np.full(n, np.nan)
    runs = np.full(n, np.nan)
    valid = df[entity_col].notna().values
    if valid.any():
        tmp = pd.DataFrame({
            "_won": df["won"].values.astype(float),
            "_one": 1.0,
            "_dt": pd.to_datetime(df["race_date"]).values,
            "_entity": df[entity_col].values,
            "_pos": np.arange(n),
        })[valid]
        # Make entity blocks contiguous (stable, so within-entity order is
        # kept): the group-concatenated rolling output then lines up 1:1
        # with tmp's rows. Rolling by index label is not an option here —
        # with `on=` the result is indexed by (_entity, _dt), and race
        # dates are not unique.
        tmp = tmp.sort_values("_entity", kind="stable")
        # Aggregate to days, then roll with the right edge open, so the window is
        # [d - window, d) and today is excluded entirely.
        #
        # Subtracting only the current ROW was not enough. A yard runs two in the
        # same race and several across a card, so a row-wise lag left the other
        # runners of today in the window: the feature then carried results from
        # races that had not been run when the bet was struck, including the one
        # being predicted.
        day = (tmp.groupby(["_entity", "_dt"], sort=False)[["_won", "_one"]]
                  .sum().reset_index().sort_values(["_entity", "_dt"], kind="stable"))
        rolled = (day.groupby("_entity", sort=False)
                     .rolling(f"{window_days}D", on="_dt", closed="left", min_periods=1)
                     [["_won", "_one"]].sum().reset_index(drop=True))
        day["_pw"] = rolled["_won"].values
        day["_pr"] = rolled["_one"].values
        merged = tmp.merge(day[["_entity", "_dt", "_pw", "_pr"]], on=["_entity", "_dt"], how="left")
        pos = merged["_pos"].values
        wins[pos] = merged["_pw"].values
        runs[pos] = merged["_pr"].values
    no_prior = runs <= 0
    wins[no_prior] = np.nan
    runs[no_prior] = np.nan
    return wins, runs


# ---------------------------------------------------------------------------
# The repairs of the 24 Dec 2026 feature review: read under the 1224 switch only
# (model/feature_fixes.py), never with it off or at 1130
# ---------------------------------------------------------------------------

#: a jockey's prior, in rides at a random runner's rate: fitted on the rides before FIT_UNTIL, the default where
#: the frame holds fewer than MIN_FIT_RIDES of them
FIT_UNTIL, MIN_FIT_RIDES = "2023-01-01", 3000
JOCKEY_K, JOCKEY_K_BOUNDS, WINS_A_RIDE = 60.0, (10.0, 300.0), 0.1
#: a strike rate's prior: 10% at 20 runs, half-life two years (model/blocks/shrunk_rates.py's constants)
RATE_PRIOR, RATE_K, RATE_HALFLIFE = 0.1, 20.0, 730.0
FORM_DELTA_K = 40.0             # runs at the usual rate added to a 14-day record
LBS_CAP = 30.0                  # pounds beaten are capped here (model/blocks/nbl_rating.py)


def published_weight(df: pd.DataFrame) -> pd.Series:
    """D7: the weight as the card prints it. The results table's is after the jockey's claim, so its rows get the claim
    back; the card's rows (feature_fixes.CARD_ROW, set by the live path) are read as printed (FA-02's rule)."""
    wt = pd.to_numeric(df["pounds"], errors="coerce")
    if "jockeys_claim" not in df.columns:
        return wt
    claim = pd.to_numeric(df["jockeys_claim"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if feature_fixes.CARD_ROW in df.columns:
        claim = claim.where(~(pd.to_numeric(df[feature_fixes.CARD_ROW], errors="coerce") > 0), 0.0)
    return wt + claim


def _past_year(cell: np.ndarray, day: np.ndarray, value, least: int = 30) -> np.ndarray:
    """The mean of `value` over the cell's rows of the 365 days before each row's own day (NaN under `least` of them)."""
    m1, n1 = asof_decayed_mean(cell, day, value, cell, day)
    m0, n0 = asof_decayed_mean(cell, day, value, cell, day - 365)
    n = n1 - n0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= least, (np.nan_to_num(m1) * n1 - np.nan_to_num(m0) * n0) / n, np.nan)


def _run_worth(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """D2: each run's worth and its race's class, on scales that do not move with the year, the code or the currency.

    class   log prize less the mean log prize of the races of its code and country over the 365 days before
    worth   class + the run's pounds beaten against its race's average, over their usual size (root mean square, the
            same cell and 365 days). A horse pulled up, refused, ran or carried out takes the mean of those finishing
            80-90% down the field there (D3's rule); a fall, an unseat or a brought down says nothing of the form."""
    from model.blocks.jumps_form import FALL_RX, PU_RX
    from model.blocks.travel import COURSES, course_name
    from model.perf_figures import lbs_per_length, parse_beaten_lengths
    day, race = day_index(df), df["raceid"]
    irish = course_name(df["track"]).map({c: v[2] for c, v in COURSES.items()}).fillna(0).astype(int)
    cell = pd.factorize(race_code(df) + irish.astype(str), sort=True)[0].astype(np.int64)

    prize = np.log(df["prize_money"].where(df["prize_money"] > 0))
    once = prize.where(~race.where(prize.notna()).duplicated())                  # a race counts once
    klass = prize.to_numpy(float) - _past_year(cell, day, once)

    pos, n = df["placing_numerical"].where(df["placing_numerical"] >= 1), df["number_of_runners"]
    beaten = df["total_dst_bt"] if "total_dst_bt" in df.columns else np.nan * pos
    lengths = beaten.map({m: parse_beaten_lengths(m) for m in beaten.dropna().unique()}).astype(float)
    lbs = (lengths * lbs_per_length(df["dist_furlongs"].fillna(8.0))).clip(upper=LBS_CAP).where(pos != 1, 0.0).where(pos.notna())
    rel = (lbs.groupby(race).transform("mean") - lbs).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        perf = rel / np.sqrt(_past_year(cell, day, rel ** 2))
        down = ((pos - 1) / (n - 1)).to_numpy(float)
    perf[~np.isfinite(perf)] = np.nan
    if "comment" in df.columns:
        text = df["comment"].where(pos.isna()).fillna("").astype(str).str.lower()       # non-finishers' comments only
        stopped = (text.str.contains(PU_RX, regex=True) & ~text.str.contains(FALL_RX, regex=True)).to_numpy(bool)
        perf = np.where(stopped, _past_year(cell, day, np.where((down >= 0.8) & (down <= 0.9), perf, np.nan)), perf)
    return klass + perf, klass


def _jockey_prior(df: pd.DataFrame) -> tuple[float, float]:
    """The jockeys' prior weight in rides, and the wins a random runner has a ride: the variance of (won - 1/N) within
    jockeys over the variance between them (one-way ANOVA, by moments), on the rides before FIT_UNTIL."""
    early = df[(df["race_date"] < pd.Timestamp(FIT_UNTIL)) & df["xWINRAND"].notna()]
    if len(early) < MIN_FIT_RIDES:
        return JOCKEY_K, WINS_A_RIDE
    g = (early["won"] - early["xWINRAND"]).groupby(early["jockey_name"]).agg(["size", "mean", "var"])
    g = g[g["size"] >= 2]
    n, total, groups = g["size"].astype(float), float(g["size"].sum()), len(g)
    within = float((g["var"] * (n - 1)).sum() / max(total - groups, 1.0))
    ssb = float((n * (g["mean"] - (n * g["mean"]).sum() / total) ** 2).sum())
    spread = total - float((n ** 2).sum()) / total
    between = (ssb - (groups - 1) * within) / spread if spread > 0 else 0.0
    k = within / between if between > 1e-9 else JOCKEY_K_BOUNDS[1]
    return float(np.clip(k, *JOCKEY_K_BOUNDS)), float(early["xWINRAND"].mean())


def _strike_rates(df: pd.DataFrame, name_col: str, place_col: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A name's strike rate (won) over earlier days, half-life two years, pulled to RATE_PRIOR by RATE_K runs; with
    `place_col`, its rate there, pulled to that rate by RATE_K runs. Returns the (decayed) runs and the rate they
    make. A name with no earlier run has no rate."""
    day, name = day_index(df), pd.factorize(df[name_col], sort=True)[0].astype(np.int64)
    m, n = asof_decayed_mean(name, day, df["won"], name, day, halflife_days=RATE_HALFLIFE)
    rate = np.where(n > 0, shrunk_mean(np.nan_to_num(m) * n, n, RATE_PRIOR, RATE_K), np.nan)
    if place_col is None:
        return n, rate
    place = pd.factorize(df[place_col], sort=True)[0].astype(np.int64)
    cell = np.where((name >= 0) & (place >= 0), name * (place.max() + 1) + place, -1)
    m, n = asof_decayed_mean(cell, day, df["won"], cell, day, halflife_days=RATE_HALFLIFE)
    return n, shrunk_mean(np.nan_to_num(m) * n, n, rate, RATE_K)


# Harmonic recency weights for last 10 runs
RECENCY_WEIGHTS = {
    1: 1.0,
    2: 0.5,
    3: 1 / 3,
    4: 0.25,
    5: 0.2,
    6: 1 / 6,
    7: 1 / 7,
    8: 0.125,
    9: 1 / 9,
    10: 0.1,
}


#: Columns derived from THIS race's result or in-running comment. They are
#: legitimate inputs to a lagged feature and must never be features themselves.
#: train_bfsp.py asserts that no feature list intersects this set.
POST_RACE_ONLY = frozenset({
    "EPF", "EPF2", "EPF3", "placing_numerical", "comment", "NFP",
    # Per-run descriptors of the race being predicted. Each exists to feed a
    # lagged career figure and each was, at one point, also handed to the model.
    # win_surprise is the clearest: it is `won` multiplied by the price.
    "NFP_residual", "win_surprise", "FSALB", "LB", "expected_NFP",
    "early_pos", "mid_move", "late_move", "finishing_effort",
    "was_keen", "had_trouble", "led_at_furlong", "total_move", "early_pos_pct",
})


# Early-position vocabulary: (figure, pattern). Every pattern is anchored on
# word boundaries. The spec's patterns were not, so "led to" matched inside
# "failed to" and "struggled to", and "led," inside "pulled," and "travelled,":
# a horse "held up in rear, failed to pick up" was scored a front-runner.
_EPF_VOCAB = [
    (6.0, r"\bmade (?:virtually |almost |nearly )?all\b|\bmade most\b|\bmade the running\b"
          r"|\bsoon led\b|\bled\b|\bset (?:a |the )?(?:\w+ )?pace\b|\bwent clear early\b"),
    (5.5, r"\bdisputed (?:the )?lead\b|\bdisputed\b|\bwith leaders?\b|\bjoint[- ]lead\b"
          r"|\bupsides (?:the )?leaders?\b"),
    (5.0, r"\b(?:chased|tracked|pressed|chasing|tracking|pressing) (?:the )?(?:clear |runaway )?(?:leader|winner)\b"),
    (4.0, r"\b(?:chased|tracked|pressed|chasing|tracking|pressing) (?:the )?"
          r"(?:leaders|leading (?:pair|trio|group|quartet|bunch))\b"
          r"|\bprominent\b|\bclose up\b|\bhandy\b|\bclose to (?:the )?pace\b|\bnear (?:the )?(?:lead|pace)\b"
          r"|\bin touch\b|\bin-touch\b|\btracked\b|\bchased\b"),
    (3.0, r"\bmid[- ]?(?:division|field)\b|\bmidfield\b|\bheld up in touch\b"),
    (1.0, r"\bheld up\b|\bin rear\b|\btowards (?:the )?rear\b|\bat (?:the )?rear\b|\bin last\b"
          r"|\blast pair\b|\bdropped out\b|\balways rear\b|\bslowly away\b|\bdwelt\b"
          r"|\bmissed the break\b|\bstarted slowly\b|\bbadly away\b|\bwell behind\b|\brear\b"),
]
_EPF_COMPILED = [(v, re.compile(p)) for v, p in _EPF_VOCAB]


def _calculate_epf(comment: str) -> float:
    """Early Position Figure (1-6) from an in-running comment.

    Comments narrate the race in order, so the FIRST positional phrase is the
    early position: "tracked leaders, led over 1f out" is a tracker (4), "held up
    in rear, led final 100yds" a hold-up horse (1). The spec took the first
    CLASS that matched anywhere, which scored every horse that ever led at any
    stage a front-runner. On a tie at the same position the longer phrase wins
    ("held up in touch" is 3, not "held up" 1). No positional phrase: 3.0.
    """
    if not comment or not isinstance(comment, str):
        return 3.0
    c = comment.lower()
    best = None
    for value, rx in _EPF_COMPILED:
        m = rx.search(c)
        if m is None:
            continue
        key = (m.start(), -(m.end() - m.start()))
        if best is None or key < best[0]:
            best = (key, value)
    return 3.0 if best is None else best[1]


class CustomMetricsEngine:
    """Calculate all custom racing performance metrics.

    All metrics use the group-then-lag pattern:
    1. Group by entity (horse, jockey, trainer, or combination)
    2. Sort by date within each group
    3. Compute expanding/rolling statistics
    4. Shift by 1 to prevent lookahead bias

    Args:
        windows: Lookback windows for rolling metrics (default: [3, 5, 10]).
        race_shape: Build the run-style, race-shape, position-value and
            draw-curve features (model/race_shape.py, model/draw_curve.py).
        intent: Build the connections' choices and each trainer's record with
            them against the price (model/intent_features.py).
        freshness: Build days since the last run in context
            (model/freshness_features.py).
        form_windows: Build every per-run measure over the same seven windows:
            career, last run, last 3, last 5, last 3/5/10 weighted by recency
            (model/form_windows.py).
        shape_form: Build past form read against the pace and draw each run
            met, and the speed drawn near each runner today
            (model/shape_form.py). Needs race_shape: built only with it.
        Each is on by default; the live path turns off what the model it
        serves does not read (see `model.bfsp_features.blocks_needed`).
    """

    def __init__(self, windows: list[int] | None = None, gp_draw_surface: bool = False,
                 race_shape: bool = True, intent: bool = True, freshness: bool = True,
                 form_windows: bool = True, shape_form: bool = True):
        self.windows = windows or [3, 5, 10]
        self.max_window = max(self.windows)
        self.race_shape = race_shape
        self.intent = intent
        self.freshness = freshness
        self.form_windows = form_windows
        self.shape_form = shape_form
        #: Per-stall Gaussian-process draw surface. Off by default: it costs one
        #: GP fit per course per year, and the closed-form shrunk cells already
        #: resolve single stalls. Enable it to let the surface borrow strength
        #: between neighbouring stalls as well as across time.
        self.gp_draw_surface = gp_draw_surface

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all custom metrics and append as new columns.

        Args:
            df: Raw matched race data with columns: race_date, track,
                race_time, horse_name, placing_numerical, jockey_name,
                trainer, bfsp, number_of_runners, official_rating,
                prize_money, going_description, dist_furlongs, race_class,
                comment, horse_age, headgear, etc.

        Returns:
            DataFrame with all original columns plus ~100+ metric columns.
        """
        df = df.copy()

        # Ensure date is datetime and sorted
        df["race_date"] = pd.to_datetime(df["race_date"])
        df = df.sort_values(["race_date", "race_time"]).reset_index(drop=True)

        # Create race ID if missing
        if "raceid" not in df.columns:
            df["raceid"] = (
                df["race_date"].dt.strftime("%Y-%m-%d")
                + "_"
                + df["track"].astype(str)
                + "_"
                + df["race_time"].astype(str)
            )

        # Ensure numeric columns
        df["placing_numerical"] = pd.to_numeric(
            df["placing_numerical"], errors="coerce"
        )
        df["number_of_runners"] = pd.to_numeric(
            df["number_of_runners"], errors="coerce"
        )
        df["bfsp"] = pd.to_numeric(df.get("bfsp", pd.Series(dtype=float)), errors="coerce")
        df["official_rating"] = pd.to_numeric(
            df.get("official_rating", pd.Series(dtype=float)), errors="coerce"
        )
        df["prize_money"] = pd.to_numeric(
            df.get("prize_money", pd.Series(dtype=float)), errors="coerce"
        )
        df["dist_furlongs"] = pd.to_numeric(
            df.get("dist_furlongs", pd.Series(dtype=float)), errors="coerce"
        )

        # Binary outcomes
        df["won"] = (df["placing_numerical"] == 1).astype(float)
        df["placed"] = (df["placing_numerical"] <= 3).astype(float)

        # Core metrics (order matters — some depend on earlier ones)
        df = self._calc_nfp(df)
        df = self._calc_rb(df)
        df = self._calc_xwinrand_wiv(df)
        df = self._calc_wax_woa_cwo(df)
        df = self._calc_orr2(df)
        df = self._calc_epf(df)
        df = self._calc_fss(df)
        df = self._calc_fcs(df)
        df = self._calc_pfd(df)
        df = self._calc_prize_money(df)
        df = self._calc_ofs(df)
        df = self._calc_dslr(df)
        df = self._calc_lrp(df)
        df = self._calc_pace(df)
        df = self._calc_trainer_jockey(df)
        df = self._calc_race_strength(df)
        df = self._calc_recency_and_confidence(df)

        # Defragment — the column insertions above cause internal fragmentation
        df = df.copy()

        # --- New research-backed metrics (Benter/Woods/Ziemba/syndicate) ---
        df = self._calc_exponential_decay_form(df)
        df = self._calc_expectation_residuals(df)
        df = self._calc_unexposure(df)
        df = self._calc_class_movement(df)
        df = self._calc_distance_aptitude(df)
        df = self._calc_going_preference(df)
        df = self._calc_draw_bias(df)
        df = self._calc_form_trajectory(df)
        df = self._calc_consistency(df)
        df = self._calc_weight_differential(df)
        df = self._calc_pedigree(df)
        df = self._calc_speed_figures(df)
        df = self._calc_actual_lengths_beaten(df)
        df = self._calc_equipment_changes(df)
        df = self._calc_surface_preference(df)
        df = self._calc_track_preference(df)
        df = self._calc_or_trajectory(df)
        df = self._calc_hot_form(df)

        # Defragment again before financial features
        df = df.copy()

        # --- Financial-style features (RSI, MACD, z-score, Sharpe, etc.) ---
        from model.financial_features import calculate_financial_features
        df = calculate_financial_features(df)

        # --- Pace prediction & running position features ---
        df = PaceMetricsEngine().calculate(df)

        # --- Draw bias & stall position features ---
        df = DrawMetricsEngine(gp_draw_surface=self.gp_draw_surface).calculate(df)

        # --- Run style, race shape, position value, draw curves ---
        # Each runner's style projected from the comments on its earlier runs,
        # the shape of the race the field's styles imply, what the projected
        # position has been worth in that shape at this course and trip, and
        # what the draw has been worth here in finishing position and pounds.
        # Every statistic reads earlier days only, so a card row gets these
        # from the history before it and adds nothing to it. Shape first: the
        # draw's by-style cells read the projected style.
        if self.race_shape:
            df = df.copy()                     # defragment before ~40 more columns
            df, _ = add_race_shape_features(df)
            df, _ = add_draw_curve(df)
            # Each past run read against the pace and draw it met, and today's
            # speed drawn near each runner (the remodel: what the price may miss
            # is the past race as it was run, not today's race).
            if self.shape_form:
                df, _ = add_shape_form(df)

        # --- Intent and freshness ---
        # The connections' choices today and each trainer's record with them
        # against the price, and days since the last run against what is usual
        # for the horse, its yard and its rivals. Earlier days only, like the
        # blocks above; a card row reads the history and adds nothing to it.
        if self.intent:
            df = df.copy()
            df, _ = add_intent_features(df)
        if self.freshness:
            df = df.copy()
            df, _ = add_freshness_features(df)

        # --- Form windows ---
        # Every per-run measure (win, place, position, pounds beaten, rating
        # figure, speed, the market's view and the result against it) over the
        # same windows: career, last run, last 3, last 5, last 3/5/10 weighted by
        # recency. Earlier days only; reads the engine's LB and RSR above.
        if self.form_windows:
            df, _ = add_form_windows(df)

        df = self._calc_within_race_ranks(df)

        return df

    # ------------------------------------------------------------------
    # NFP — Normalised Finishing Position
    # ------------------------------------------------------------------
    def _calc_nfp(self, df: pd.DataFrame) -> pd.DataFrame:
        """NFP: 1.0 for winner, 0.0 for last, normalised by field size."""
        if "NFP" not in df.columns:
            denom = (df["number_of_runners"] - 1).replace(0, np.nan)
            df["NFP"] = (df["number_of_runners"] - df["placing_numerical"]) / denom

        # Sort for horse grouping
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Career expanding mean (lagged)
        df["preracehorsecareerNFP"] = _lag_expand_mean(df, "horse_name", "NFP")

        # Last run NFP
        df["LRNFP"] = grp["NFP"].shift(1)

        # Rolling window means
        for w in self.windows:
            df[f"LR{w}NFPtotal"] = _lag_rolling_mean(df, "horse_name", "NFP", w)

        return df

    # ------------------------------------------------------------------
    # RB — Race Beaten (lengths-behind proxy)
    # ------------------------------------------------------------------
    def _calc_rb(self, df: pd.DataFrame) -> pd.DataFrame:
        """RB: 1.0 for winner, 0.0 for last. FSARB adjusts for field size."""
        if "RB" not in df.columns:
            denom = (df["number_of_runners"] - 1).replace(0, np.nan)
            df["RB"] = 1 - (df["placing_numerical"] - 1) / denom

        median_fs = df["number_of_runners"].median()
        if pd.isna(median_fs) or median_fs == 0:
            median_fs = 10.0
        df["FSARB"] = df["RB"] * (df["number_of_runners"] / median_fs)

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        df["preracehorsecareerRB"] = _lag_expand_mean(df, "horse_name", "RB")
        df["preracehorsecareerFSARB"] = _lag_expand_mean(df, "horse_name", "FSARB")
        df["_FSARB_sq"] = df["FSARB"] ** 2
        df["preracehorsecareerFSARB2"] = _lag_expand_mean(df, "horse_name", "_FSARB_sq")
        df.drop(columns=["_FSARB_sq"], inplace=True)

        return df

    # ------------------------------------------------------------------
    # xWINRAND and WIV — Expected Wins and Win Index Value
    # ------------------------------------------------------------------
    def _calc_xwinrand_wiv(self, df: pd.DataFrame) -> pd.DataFrame:
        """WIV: cumulative wins / cumulative expected wins under random chance."""
        df["xWINRAND"] = 1.0 / df["number_of_runners"].replace(0, np.nan)

        for entity, col, prefix in [
            ("horse_name", "horse_name", "preracehorsecareer"),
            ("trainer", "trainer", "preracetrainercareer"),
            ("jockey_name", "jockey_name", "preracejockeycareer"),
        ]:
            df = df.sort_values(
                [col, "race_date", "race_time"]
            ).reset_index(drop=True)
            grp = df.groupby(col, group_keys=False)

            cum_wins = _lag_cumsum(df, col, "won")
            cum_xwin = _lag_cumsum(df, col, "xWINRAND")

            df[f"{prefix}Wins"] = cum_wins
            # Earlier runners on earlier days (model.lagsafe), not earlier rows:
            # a row count gives a trainer credit for his other runners today.
            df[f"{prefix}Runs"] = _lag_race_runs(df, col)
            df[f"{prefix}Places"] = _lag_cumsum(df, col, "placed")
            if feature_fixes.review() and col == "jockey_name":
                # 24 Dec review: pulled to 1, a random runner's rate; raw, one win from one ride in a field of 10 is 10
                k, a_ride = _jockey_prior(df)
                df[f"{prefix}WIV"] = (cum_wins + k * a_ride) / (cum_xwin + k * a_ride)
            else:
                df[f"{prefix}WIV"] = cum_wins / cum_xwin.replace(0, np.nan)

        return df

    # ------------------------------------------------------------------
    # WAX, WOA, CWO
    # ------------------------------------------------------------------
    def _calc_wax_woa_cwo(self, df: pd.DataFrame) -> pd.DataFrame:
        """WAX: wins above expected. WOA: wins over average. CWO: cumulative WAX."""
        df["WAX_raw"] = df["won"] - df["xWINRAND"]

        # Field average win rate (each runner has 1/N chance, so avg = 1/N)
        # WOA = win_flag - (1/number_of_runners) which equals WAX
        # But conceptually WOA compares to actual field average
        df["WOA_raw"] = df["WAX_raw"]  # same for individual runners

        for entity, col, prefix in [
            ("horse_name", "horse_name", "preracehorsecareer"),
            ("trainer", "trainer", "preracetrainercareer"),
            ("jockey_name", "jockey_name", "preracejockeycareer"),
        ]:
            df = df.sort_values(
                [col, "race_date", "race_time"]
            ).reset_index(drop=True)
            grp = df.groupby(col, group_keys=False)

            df[f"{prefix}WAX"] = _lag_expand_mean(df, col, "WAX_raw")
            df[f"{prefix}WOA"] = _lag_expand_mean(df, col, "WOA_raw")
            df[f"{prefix}CWO"] = _lag_cumsum(df, col, "WAX_raw")
            if feature_fixes.review() and col == "jockey_name":
                # 24 Dec review: pulled to 0 by the same rides as WIV; WOA is WAX's copy and stays its copy
                rides = race_lagged_expanding_count(df, col, "WAX_raw")
                df[f"{prefix}WAX"] = df[f"{prefix}CWO"] / (rides + _jockey_prior(df)[0])
                df[f"{prefix}WOA"] = df[f"{prefix}WAX"]

        return df

    # ------------------------------------------------------------------
    # ORR2 — Odds-to-Runner Ratio
    # ------------------------------------------------------------------
    def _calc_orr2(self, df: pd.DataFrame) -> pd.DataFrame:
        """ORR2: market probability / random probability. >1 means above average."""
        bf_prob = 1.0 / df["bfsp"].replace(0, np.nan)
        fs_prob = 1.0 / df["number_of_runners"].replace(0, np.nan)
        df["ORR2"] = bf_prob / fs_prob.replace(0, np.nan)

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Career expanding mean
        df["preracehorsecareerORR2"] = _lag_expand_mean(df, "horse_name", "ORR2")

        # Last run ORR2
        df["LR_ORR2"] = grp["ORR2"].shift(1)

        # Recency-weighted ORR2 for each window
        for w in self.windows:
            weighted_col = f"LR{w}_ORR2"
            rwo_col = f"LR{w}_RWO"
            weights = [RECENCY_WEIGHTS[i] for i in range(1, w + 1)]

            # Get lagged ORR2 values and apply weights
            lagged_vals = pd.DataFrame(
                {f"lag{i}": grp["ORR2"].shift(i) for i in range(1, w + 1)}
            )
            weight_arr = np.array(weights)

            # Weighted sum
            weighted_sum = (lagged_vals * weight_arr).sum(axis=1)
            # Weight sum (only where data exists)
            weight_mask = lagged_vals.notna().astype(float) * weight_arr
            wsum = weight_mask.sum(axis=1).replace(0, np.nan)

            df[weighted_col] = weighted_sum
            df[rwo_col] = weighted_sum / wsum

        return df

    # ------------------------------------------------------------------
    # EPF — Early Position Figure
    # ------------------------------------------------------------------
    def _calc_epf(self, df: pd.DataFrame) -> pd.DataFrame:
        """EPF from NLP parsing of race comments."""
        comment_col = "comment" if "comment" in df.columns else None
        if comment_col is None:
            df["EPF"] = 3.0
        else:
            df["EPF"] = df[comment_col].apply(_calculate_epf)

        # Derived EPF metrics
        nr = df["number_of_runners"].replace(0, np.nan)
        denom = (nr - 1).replace(0, np.nan)
        df["EPF2"] = -0.74 + (df["EPF"] * 0.8637) + (nr * 0.09375)
        df["EPF3"] = df["EPF"] * (nr - df["placing_numerical"]) / denom

        # Race-level pace metrics.
        #
        # These are built from EPF_expected, not EPF. EPF is parsed from this
        # row's in-running comment, so it describes how the horse ACTUALLY ran
        # today; a race aggregate of it tells the model who went forward in the
        # race it is being asked to predict, and it is identically 3.0 (the
        # default) when a real card is priced, because there is no comment yet.
        # EPF_expected is the horse's own lag-safe career EPF, which is what is
        # knowable before the off.
        df = df.sort_values(["horse_name", "race_date", "race_time"]).reset_index(drop=True)
        df["EPF_expected"] = (
            df.groupby("horse_name", group_keys=False)["EPF"]
            .apply(lambda x: x.shift(1).expanding().mean())
            .fillna(3.0)
        )
        df["RPS"] = df.groupby("raceid")["EPF_expected"].transform("sum")
        df["pace_pressure"] = (
            df.groupby("raceid")["EPF_expected"].transform(lambda x: (x > 4).sum())
            / nr
            * 100
        )
        df["prom_runner"] = (df["EPF_expected"] > 4).astype(int)

        # Lagged EPF per horse
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        for i in range(1, 6):
            df[f"LR{'' if i == 1 else i}_EPF"] = grp["EPF"].shift(i)
            df[f"LR{'' if i == 1 else i}_EPF2"] = grp["EPF2"].shift(i)
            df[f"LR{'' if i == 1 else i}_EPF3"] = grp["EPF3"].shift(i)

        # Career EPF averages (lagged) for horse, jockey, trainer
        for entity_col, prefix in [
            ("horse_name", "Horse_Career_EPF"),
            ("jockey_name", "Jockey_Career_EPF"),
            ("trainer", "trainer_Career_EPF"),
        ]:
            df = df.sort_values(
                [entity_col, "race_date", "race_time"]
            ).reset_index(drop=True)
            egrp = df.groupby(entity_col, group_keys=False)
            df[prefix] = _lag_expand_mean(df, entity_col, "EPF2")

        return df

    # ------------------------------------------------------------------
    # FSS — Field Size Stability
    # ------------------------------------------------------------------
    def _calc_fss(self, df: pd.DataFrame) -> pd.DataFrame:
        """FSS: RMSD of field size variation across recent runs."""
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        today_runners = df["number_of_runners"]

        # Compute field size deltas squared for last 10 runs
        delta_sq_sum = pd.Series(0.0, index=df.index)
        count = pd.Series(0.0, index=df.index)

        for i in range(1, 11):
            lag_runners = grp["number_of_runners"].shift(i)
            delta = today_runners - lag_runners
            delta_sq = delta ** 2
            valid = lag_runners.notna()
            delta_sq_sum += delta_sq.fillna(0)
            count += valid.astype(float)

        count = count.replace(0, np.nan)
        df["FSS"] = np.sqrt(delta_sq_sum / count)

        return df

    # ------------------------------------------------------------------
    # FCS — Field Class Strength
    # ------------------------------------------------------------------
    def _calc_fcs(self, df: pd.DataFrame) -> pd.DataFrame:
        """FCS: RMSD of race-level mean official rating variation."""
        df["Race_avgOR"] = df.groupby("raceid")["official_rating"].transform(
            "mean"
        )

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        today_avg_or = df["Race_avgOR"]
        delta_sq_sum = pd.Series(0.0, index=df.index)
        count = pd.Series(0.0, index=df.index)

        for i in range(1, 11):
            lag_avg_or = grp["Race_avgOR"].shift(i)
            delta = today_avg_or - lag_avg_or
            delta_sq = delta ** 2
            valid = lag_avg_or.notna()
            delta_sq_sum += delta_sq.fillna(0)
            count += valid.astype(float)

        count = count.replace(0, np.nan)
        df["FCS"] = np.sqrt(delta_sq_sum / count)

        return df

    # ------------------------------------------------------------------
    # PFD — Probability-Field Difference
    # ------------------------------------------------------------------
    def _calc_pfd(self, df: pd.DataFrame) -> pd.DataFrame:
        """PFD: market probability minus random probability."""
        bf_prob = 1.0 / df["bfsp"].replace(0, np.nan)
        fs_prob = 1.0 / df["number_of_runners"].replace(0, np.nan)
        df["PFD"] = bf_prob - fs_prob

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        for w in self.windows:
            weights = [RECENCY_WEIGHTS[i] for i in range(1, w + 1)]
            lagged = pd.DataFrame(
                {f"lag{i}": grp["PFD"].shift(i) for i in range(1, w + 1)}
            )
            weight_arr = np.array(weights)
            weighted_sum = (lagged * weight_arr).sum(axis=1)
            wsum = (lagged.notna().astype(float) * weight_arr).sum(
                axis=1
            ).replace(0, np.nan)
            df[f"PFD{w}"] = weighted_sum / wsum

        return df

    # ------------------------------------------------------------------
    # Prize Money Metrics (WPMRF, PMW)
    # ------------------------------------------------------------------
    def _calc_prize_money(self, df: pd.DataFrame) -> pd.DataFrame:
        """WPMRF: recency-weighted prize money raced for. PMW: performance-adjusted."""
        if feature_fixes.review():
            # D2 (review 24 Dec): the race's class and the run's worth added on like-for-like scales, not raw pounds
            # times position squared; today's race on the same scale, not its prize times its runners
            df["PMW_raw"], df["RACE_WPMRF"] = _run_worth(df)
            raced_for = "RACE_WPMRF"
        else:
            prize = df["prize_money"].fillna(0)
            df["PMW_raw"] = (prize / 100.0) * (df["RB"].fillna(0) ** 2)

            df["RACE_WPMRF"] = df.groupby("raceid")["prize_money"].transform("sum")
            raced_for = "prize_money"

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        for w in self.windows:
            weights = [RECENCY_WEIGHTS[i] for i in range(1, w + 1)]
            weight_arr = np.array(weights)

            # WPMRF
            lagged_prize = pd.DataFrame(
                {f"lag{i}": grp[raced_for].shift(i) for i in range(1, w + 1)}
            )
            ws = (lagged_prize.fillna(0) * weight_arr).sum(axis=1)
            wt = (lagged_prize.notna().astype(float) * weight_arr).sum(
                axis=1
            ).replace(0, np.nan)
            df[f"WPMRF{w}"] = ws / wt

            # PMW
            lagged_pmw = pd.DataFrame(
                {f"lag{i}": grp["PMW_raw"].shift(i) for i in range(1, w + 1)}
            )
            ws = (lagged_pmw.fillna(0) * weight_arr).sum(axis=1)
            wt = (lagged_pmw.notna().astype(float) * weight_arr).sum(
                axis=1
            ).replace(0, np.nan)
            df[f"PMW{w}"] = ws / wt

        return df

    # ------------------------------------------------------------------
    # OFS — Odds x Field Size
    # ------------------------------------------------------------------
    def _calc_ofs(self, df: pd.DataFrame) -> pd.DataFrame:
        """OFS: (1/BFSP) * number_of_runners."""
        df["OFS"] = (1.0 / df["bfsp"].replace(0, np.nan)) * df["number_of_runners"]

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        df["OFS1"] = grp["OFS"].shift(1)

        for w in self.windows:
            weights = [RECENCY_WEIGHTS[i] for i in range(1, w + 1)]
            lagged = pd.DataFrame(
                {f"lag{i}": grp["OFS"].shift(i) for i in range(1, w + 1)}
            )
            weight_arr = np.array(weights)
            ws = (lagged * weight_arr).sum(axis=1)
            wt = (lagged.notna().astype(float) * weight_arr).sum(
                axis=1
            ).replace(0, np.nan)
            df[f"OFS{w}"] = ws / wt

        return df

    # ------------------------------------------------------------------
    # DSLR — Days Since Last Run (enhanced with rate of change)
    # ------------------------------------------------------------------
    def _calc_dslr(self, df: pd.DataFrame) -> pd.DataFrame:
        """DSLR: enhanced days-since-last-run with acceleration/deceleration trend."""
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Days between consecutive runs
        if feature_fixes.active():
            # CMB-1 (audit 24 Nov): real days whatever the datetime unit. The line below assumes nanoseconds; under
            # pandas 3 the dates are microseconds, so it counts 1,000-day periods and DSLR1-4 read 0 almost always.
            df["_date_num"] = (pd.to_datetime(df["race_date"]).to_numpy().astype("datetime64[D]")
                               .astype(np.int64))
        else:
            df["_date_num"] = df["race_date"].astype(np.int64) // 10**9 // 86400
        for i in range(1, 5):
            lag_date = grp["_date_num"].shift(i)
            df[f"DSLR{i}"] = df["_date_num"] - lag_date

        # Rate of change with harmonic weights
        df["DSLR12diff"] = (df.get("DSLR2", np.nan) - df.get("DSLR1", np.nan)) * 1.0
        df["DSLR23diff"] = (df.get("DSLR3", np.nan) - df.get("DSLR2", np.nan)) * 0.5
        df["DSLR34diff"] = (df.get("DSLR4", np.nan) - df.get("DSLR3", np.nan)) * 0.33

        df["WgtDSLR"] = (
            df["DSLR12diff"].fillna(0)
            + df["DSLR23diff"].fillna(0)
            + df["DSLR34diff"].fillna(0)
        )

        # LR3COUNT for this specific calculation
        lr3_count = sum(
            grp["_date_num"].shift(i).notna().astype(float)
            for i in range(1, 4)
        ).replace(0, np.nan)
        df["FinalDSLR"] = df["WgtDSLR"] / lr3_count

        df.drop(columns=["_date_num"], inplace=True)

        return df

    # ------------------------------------------------------------------
    # LRP — Last Run Placed Index (jockey momentum)
    # ------------------------------------------------------------------
    def _calc_lrp(self, df: pd.DataFrame) -> pd.DataFrame:
        """LRP: position-weighted jockey momentum score."""
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        h_grp = df.groupby("horse_name", group_keys=False)

        lr_placed = h_grp["placed"].shift(1)
        lr_pos = h_grp["placing_numerical"].shift(1)

        df["LRP1Score"] = np.where(
            (lr_placed == 1) & (lr_pos == 1), 17.41, 0.0
        )
        df["LRP2Score"] = np.where(
            (lr_placed == 1) & (lr_pos == 2), 14.77, 0.0
        )
        df["LRP3Score"] = np.where(
            (lr_placed == 1) & (lr_pos == 3), 12.62, 0.0
        )
        df["LRPTotalScore"] = (
            df["LRP1Score"] + df["LRP2Score"] + df["LRP3Score"]
        )

        # Per-jockey cumulative LRP index
        df = df.sort_values(
            ["jockey_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        j_grp = df.groupby("jockey_name", group_keys=False)

        df["totaljockeyLRPscore"] = _lag_cumsum(df, "jockey_name", "LRPTotalScore")
        # D18 (review 24 Dec): rides on earlier days, as the score is; a row count holds today's earlier rides
        df["totaljockeyrides"] = (_lag_race_runs(df, "jockey_name") if feature_fixes.review()
                                  else j_grp.cumcount())  # 0-indexed
        rides = df["totaljockeyrides"].replace(0, np.nan)
        df["totalLRPjockeyindex"] = (df["totaljockeyLRPscore"] / rides) * 10

        return df

    # ------------------------------------------------------------------
    # Pace Metrics
    # ------------------------------------------------------------------
    def _calc_pace(self, df: pd.DataFrame) -> pd.DataFrame:
        """Pace indices for horse, trainer, jockey using EPF as proxy for RunStyle."""
        # Expected run style, not the style the horse turned out to show today --
        # see the note on EPF_expected in _calc_epf.
        run_style = df["EPF_expected"] if "EPF_expected" in df.columns else df["EPF"]
        df["_run_style"] = run_style

        df["racepacescore"] = df.groupby("raceid")["_run_style"].transform("sum")
        df["racepaceindex"] = df["racepacescore"] / df[
            "number_of_runners"
        ].replace(0, np.nan)

        for entity_col, prefix in [
            ("horse_name", "horsepaceindex"),
            ("trainer", "trainerpaceindex"),
            ("jockey_name", "jockeypaceindex"),
        ]:
            df = df.sort_values(
                [entity_col, "race_date", "race_time"]
            ).reset_index(drop=True)
            grp = df.groupby(entity_col, group_keys=False)
            cum_pace = _lag_cumsum(df, entity_col, "EPF")
            # D18 (review 24 Dec): runs on earlier days, as the sum is
            cum_runs = (_lag_race_runs(df, entity_col) if feature_fixes.review()
                        else grp.cumcount()).replace(0, np.nan)
            df[prefix] = cum_pace / cum_runs

        df = df.drop(columns=["_run_style"], errors="ignore")
        return df

    # ------------------------------------------------------------------
    # Trainer-Jockey Combination Metrics
    # ------------------------------------------------------------------
    def _calc_trainer_jockey(self, df: pd.DataFrame) -> pd.DataFrame:
        """Joint trainer-jockey performance metrics."""
        df = df.sort_values(
            ["trainer", "jockey_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        tj_grp = df.groupby(["trainer", "jockey_name"], group_keys=False)

        tj_key = ["trainer", "jockey_name"]
        cum_wins = _lag_cumsum(df, tj_key, "won")
        cum_xwin = _lag_cumsum(df, tj_key, "xWINRAND")

        df["trainerjockeycareerWIV"] = cum_wins / cum_xwin.replace(0, np.nan)
        df["trainerjockeycareerNFP"] = _lag_expand_mean(df, tj_key, "NFP")

        # WAX, WOA, CWO for combination
        df["trainerjockeyWAX"] = _lag_expand_mean(df, tj_key, "WAX_raw")
        df["trainerjockeyWOA"] = _lag_expand_mean(df, tj_key, "WOA_raw")
        df["trainerjockeyCWO"] = _lag_cumsum(df, tj_key, "WAX_raw")

        return df

    # ------------------------------------------------------------------
    # Race Strength Metrics
    # ------------------------------------------------------------------
    def _calc_race_strength(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-race averages of pre-race horse career metrics."""
        for metric in [
            "preracehorsecareerRB",
            "preracehorsecareerWIV",
            "preracehorsecareerNFP",
            "preracehorsecareerWins",
            "preracehorsecareerWOA",
        ]:
            race_col = f"RACE_{metric.replace('preracehorsecareer', '')}"
            if metric in df.columns:
                df[race_col] = df.groupby("raceid")[metric].transform("mean")

        # Lag race strength per horse (quality of last race's opposition)
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        for col in df.columns:
            if col.startswith("RACE_") and col != "RACE_WPMRF":
                df[f"LR_{col}"] = grp[col].shift(1)

        return df

    # ------------------------------------------------------------------
    # Recency Weights and Confidence Intervals
    # ------------------------------------------------------------------
    def _calc_recency_and_confidence(self, df: pd.DataFrame) -> pd.DataFrame:
        """Recency weight sums and data confidence intervals."""
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Count how many of last N runs exist
        for w in self.windows:
            exists = pd.DataFrame(
                {f"e{i}": grp["race_date"].shift(i).notna().astype(float)
                 for i in range(1, w + 1)}
            )
            df[f"LR{w}COUNT"] = exists.sum(axis=1)

            # Weight sums
            weights = [RECENCY_WEIGHTS[i] for i in range(1, w + 1)]
            df[f"LR{w}wsum"] = (exists * np.array(weights)).sum(axis=1)

        # Confidence intervals
        nr = df["number_of_runners"].replace(0, np.nan)
        for w in self.windows:
            df[f"CIL{w}"] = (df[f"LR{w}COUNT"] / (nr * w)) * 100

        return df

    # ==================================================================
    # NEW RESEARCH-BACKED METRICS (Benter/Woods/Ziemba/Syndicate)
    # ==================================================================

    # ------------------------------------------------------------------
    # Exponential Decay Form (Benter/Woods preferred over harmonic)
    # ------------------------------------------------------------------
    def _calc_exponential_decay_form(self, df: pd.DataFrame) -> pd.DataFrame:
        """Exponential decay weighting for recent form (alpha=0.85).

        Research basis: Benter (1994) and modern syndicates use exponential
        decay rather than harmonic weights. More recent runs get
        exponentially more weight, with alpha controlling the decay rate.
        """
        alpha = 0.85
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        for metric, prefix in [
            ("NFP", "EXP_NFP"),
            ("RB", "EXP_RB"),
            ("ORR2", "EXP_ORR2"),
        ]:
            if metric not in df.columns:
                continue
            for w in [3, 5, 10]:
                exp_weights = np.array([alpha ** i for i in range(w)])
                lagged = pd.DataFrame(
                    {f"lag{i}": grp[metric].shift(i + 1) for i in range(w)}
                )
                valid = lagged.notna().astype(float)
                weighted_sum = (lagged.fillna(0) * exp_weights).sum(axis=1)
                weight_sum = (valid * exp_weights).sum(axis=1).replace(0, np.nan)
                df[f"{prefix}{w}"] = weighted_sum / weight_sum

        return df

    # ------------------------------------------------------------------
    # Expectation Residuals (Woods/Ziemba — beating/underperforming market)
    # ------------------------------------------------------------------
    def _calc_expectation_residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Market-expected performance vs actual performance residuals.

        Research basis: Woods and Ziemba emphasized that the key signal is
        not raw performance but performance RELATIVE TO EXPECTATION.
        A horse finishing 3rd at 50/1 outperformed; a favourite finishing
        2nd underperformed. These residuals are predictive of future form.
        """
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)

        # Expected NFP from market position (rank by BFSP within race)
        df["_market_rank"] = df.groupby("raceid")["bfsp"].rank(
            method="min", na_option="bottom"
        )
        nr = df["number_of_runners"].replace(0, np.nan)
        df["expected_NFP"] = (nr - df["_market_rank"]) / (nr - 1).replace(0, np.nan)

        # Residual: actual - expected (positive = outperformed market)
        df["NFP_residual"] = df["NFP"] - df["expected_NFP"]

        grp = df.groupby("horse_name", group_keys=False)

        # Career average residual (lagged)
        df["career_residual"] = _lag_expand_mean(df, "horse_name", "NFP_residual")

        # Recent residuals (exponential decay)
        alpha = 0.85
        for w in [3, 5]:
            exp_weights = np.array([alpha ** i for i in range(w)])
            lagged = pd.DataFrame(
                {f"lag{i}": grp["NFP_residual"].shift(i + 1) for i in range(w)}
            )
            valid = lagged.notna().astype(float)
            ws = (lagged.fillna(0) * exp_weights).sum(axis=1)
            wt = (valid * exp_weights).sum(axis=1).replace(0, np.nan)
            df[f"residual_exp{w}"] = ws / wt

        # Win surprise: won when market didn't expect (high BFSP winner)
        df["win_surprise"] = df["won"] * np.log1p(
            df["bfsp"].clip(lower=1) - 1
        )
        df["career_win_surprise"] = _lag_expand_mean(df, "horse_name", "win_surprise")

        df.drop(columns=["_market_rank", "expected_NFP"], inplace=True)

        return df

    # ------------------------------------------------------------------
    # Unexposure Features (Novel conditions detection)
    # ------------------------------------------------------------------
    def _calc_unexposure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features for horses facing novel conditions.

        Research basis: Modern syndicates weight unexposure heavily.
        A horse's first time at a distance, going, course, or class
        introduces uncertainty. Debut runners have maximum unexposure.
        """
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Career run count (already exists but we need it for debut flag)
        df["_career_count"] = grp.cumcount()  # 0-indexed
        df["is_debut"] = (df["_career_count"] == 0).astype(int)

        # Distance experience: count of prior runs at same distance band
        df["_dist_band"] = df["dist_furlongs"].round(0)
        df["dist_experience"] = df.groupby(
            ["horse_name", "_dist_band"]
        ).cumcount()
        df["first_at_distance"] = (df["dist_experience"] == 0).astype(int)

        # Going experience: count of prior runs on same going
        df["_going_cat"] = df["going_description"].fillna("unknown").str.lower().str.strip()
        df["going_experience"] = df.groupby(
            ["horse_name", "_going_cat"]
        ).cumcount()
        df["first_at_going"] = (df["going_experience"] == 0).astype(int)

        # Course experience
        df["_track_lower"] = df["track"].fillna("unknown").str.lower().str.strip()
        df["course_experience"] = df.groupby(
            ["horse_name", "_track_lower"]
        ).cumcount()
        df["first_at_course"] = (df["course_experience"] == 0).astype(int)

        # Course-distance combo
        df["_cd_combo"] = df["_track_lower"] + "_" + df["_dist_band"].astype(str)
        df["cd_experience"] = df.groupby(
            ["horse_name", "_cd_combo"]
        ).cumcount()
        df["first_at_cd"] = (df["cd_experience"] == 0).astype(int)

        # Composite unexposure score (0=fully exposed, 4=maximum novelty)
        df["unexposure_score"] = (
            df["first_at_distance"]
            + df["first_at_going"]
            + df["first_at_course"]
            + df["first_at_cd"]
        )

        # Performance at this distance (lagged)
        df["_dist_nfp"] = df["NFP"]
        dist_grp = df.groupby(["horse_name", "_dist_band"], group_keys=False)
        df["dist_avg_nfp"] = _lag_expand_mean(
            df, ["horse_name", "_dist_band"], "_dist_nfp"
        )

        # Performance at this going (lagged)
        df["going_avg_nfp"] = _lag_expand_mean(
            df, ["horse_name", "_going_cat"], "NFP"
        )

        # Performance at this course (lagged)
        df["course_avg_nfp"] = _lag_expand_mean(
            df, ["horse_name", "_track_lower"], "NFP"
        )

        # Clean up temp columns
        df.drop(columns=[
            "_career_count", "_dist_band", "_going_cat", "_track_lower",
            "_cd_combo", "_dist_nfp"
        ], inplace=True)

        return df

    # ------------------------------------------------------------------
    # Class Movement (Ziemba — class drop/rise signal)
    # ------------------------------------------------------------------
    def _calc_class_movement(self, df: pd.DataFrame) -> pd.DataFrame:
        """Class rise/drop indicators relative to recent races.

        Research basis: Ziemba showed class drops are one of the strongest
        positive signals. A horse dropping in class is competing against
        weaker opposition. Conversely, class rises indicate tougher tests.
        """
        # Extract numeric class from strings like "Class 4"
        df["race_class_num_raw"] = (
            df["race_class"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
            .pipe(pd.to_numeric, errors="coerce")
        )

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Last race class
        df["lr_class"] = grp["race_class_num_raw"].shift(1)

        # Class change (positive = dropping in class = easier, since higher class number = lower quality)
        df["class_change"] = df["race_class_num_raw"] - df["lr_class"]

        # Average class over last 3 races
        df["avg_class_3"] = _lag_rolling_mean(df, "horse_name", "race_class_num_raw", 3)
        df["class_vs_avg"] = df["race_class_num_raw"] - df["avg_class_3"]

        # Is dropping in class? (higher class number = lower quality)
        df["is_class_drop"] = (df["class_change"] > 0).astype(int)
        df["is_class_rise"] = (df["class_change"] < 0).astype(int)

        return df

    # ------------------------------------------------------------------
    # Distance Aptitude (Benter fundamental variable)
    # ------------------------------------------------------------------
    def _calc_distance_aptitude(self, df: pd.DataFrame) -> pd.DataFrame:
        """Distance preference derived from performance at various distances.

        Research basis: Benter identified distance as a key fundamental
        variable. Horses have optimal distance ranges. Performance degrades
        at non-optimal distances. The delta from optimal is predictive.
        """
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Weighted average distance of best performances
        df["_weighted_dist"] = df["dist_furlongs"] * df["NFP"].fillna(0)

        cum_weighted_dist = _lag_cumsum(df, "horse_name", "_weighted_dist")
        cum_nfp = _lag_cumsum(df, "horse_name", "NFP").replace(0, np.nan)

        df["preferred_distance"] = cum_weighted_dist / cum_nfp

        # Distance from preferred (absolute)
        df["dist_from_preferred"] = (
            df["dist_furlongs"] - df["preferred_distance"]
        ).abs()

        # Signed distance change: positive = going longer
        df["dist_change_signed"] = (
            df["dist_furlongs"] - df["preferred_distance"]
        )

        # Last run distance change
        lr_dist = grp["dist_furlongs"].shift(1)
        df["dist_change_lr"] = df["dist_furlongs"] - lr_dist

        df.drop(columns=["_weighted_dist"], inplace=True)

        return df

    # ------------------------------------------------------------------
    # Going Preference (Benter fundamental variable)
    # ------------------------------------------------------------------
    def _calc_going_preference(self, df: pd.DataFrame) -> pd.DataFrame:
        """Going ground preference based on historical performance.

        Research basis: Benter's ~20 fundamental variables included going
        preference. Some horses are "mud lovers" or need fast ground.
        """
        going_map = {
            "heavy": 1.0, "soft": 2.0, "yielding": 2.5,
            "good to soft": 3.0, "good": 4.0, "good to firm": 5.0,
            "firm": 6.0, "hard": 7.0, "standard": 4.0,
            "standard to slow": 3.0, "slow": 2.0,
        }

        def encode_going(g):
            if not g or not isinstance(g, str):
                return 4.0
            gl = g.lower().strip()
            for key, val in going_map.items():
                if key in gl:
                    return val
            return 4.0

        # CMB-3 (audit 24 Nov): under the switch, the going by exact name (feature_fixes.going_code); the map above
        # matched by substring in its own order, so Good to Soft read as Soft and Good to Firm as Good
        df["_going_num"] = df["going_description"].apply(
            feature_fixes.going_code if feature_fixes.active() else encode_going)

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Performance-weighted preferred going
        df["_weighted_going"] = df["_going_num"] * df["NFP"].fillna(0)

        cum_wg = _lag_cumsum(df, "horse_name", "_weighted_going")
        cum_nfp = _lag_cumsum(df, "horse_name", "NFP").replace(0, np.nan)

        df["preferred_going"] = cum_wg / cum_nfp

        # Delta from preferred going
        df["going_from_preferred"] = (
            df["_going_num"] - df["preferred_going"]
        ).abs()

        # Going change from last run
        lr_going = grp["_going_num"].shift(1)
        df["going_change_lr"] = df["_going_num"] - lr_going

        df.drop(columns=["_going_num", "_weighted_going"], inplace=True)

        return df

    # ------------------------------------------------------------------
    # Draw Bias (Benter/Woods — post-position effect)
    # ------------------------------------------------------------------
    def _calc_draw_bias(self, df: pd.DataFrame) -> pd.DataFrame:
        """Draw/stall position relative to field and track bias.

        Research basis: Benter identified post-position as a key variable.
        Draw bias varies by track and distance. The relative position
        (stall / runners) matters more than absolute stall number.
        """
        df["stall_num_raw"] = pd.to_numeric(df["stall"], errors="coerce")
        nr = df["number_of_runners"].replace(0, np.nan)

        # Relative draw position (0=inside, 1=outside)
        df["draw_relative"] = (df["stall_num_raw"] - 1) / (nr - 1).replace(0, np.nan)

        # Draw quartile (1=inner, 4=outer)
        df["draw_quartile"] = pd.cut(
            df["draw_relative"],
            bins=[0, 0.25, 0.5, 0.75, 1.0],
            labels=[1, 2, 3, 4],
            include_lowest=True,
        )
        df["draw_quartile"] = pd.to_numeric(df["draw_quartile"], errors="coerce")

        return df

    # ------------------------------------------------------------------
    # Form Trajectory (Syndicate — improvement/decline detection)
    # ------------------------------------------------------------------
    def _calc_form_trajectory(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect improving/declining form trajectories.

        Research basis: Modern syndicates use form trajectory analysis.
        A horse that's improved across its last 3 runs is on an upward
        trajectory. Linear regression slope of recent NFP is predictive.
        """
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Get last 3 and 5 NFP values
        for w in [3, 5]:
            lagged = pd.DataFrame(
                {f"lag{i}": grp["NFP"].shift(i + 1) for i in range(w)}
            )
            # Simple linear regression slope: trend direction
            # x = [0, 1, 2, ...], y = [most_recent, ..., oldest]
            x = np.arange(w, dtype=float)
            x_mean = x.mean()
            x_var = ((x - x_mean) ** 2).sum()

            y_vals = lagged.values  # shape: (n_rows, w)
            y_mean = np.nanmean(y_vals, axis=1, keepdims=True)

            # Slope = Σ((x - x_mean)(y - y_mean)) / Σ((x - x_mean)²)
            numerator = np.nansum(
                (x - x_mean) * (y_vals - y_mean), axis=1
            )
            slope = numerator / x_var

            # Positive slope = improving (most recent is better)
            df[f"form_slope_{w}"] = slope

            # Also: variance of recent form (consistency signal)
            df[f"form_var_{w}"] = np.nanvar(y_vals, axis=1)

        # Is improving? (slope > threshold)
        df["is_improving"] = (df["form_slope_3"] > 0.05).astype(int)
        df["is_declining"] = (df["form_slope_3"] < -0.05).astype(int)

        return df

    # ------------------------------------------------------------------
    # Consistency (Ziemba — reliability measure)
    # ------------------------------------------------------------------
    def _calc_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Consistency metrics: how reliable is this horse's form?

        Research basis: Ziemba emphasized that consistent performers are
        more predictable and thus better model inputs. High-variance
        horses need different treatment.
        """
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # Career standard deviation of NFP (lagged)
        df["career_nfp_std"] = _lag_expand_std(df, "horse_name", "NFP")

        # Recent consistency (std of last 5 NFP)
        df["recent_nfp_std"] = _lag_rolling_std(df, "horse_name", "NFP", 5, 2)

        # Place rate (top 3 finish rate)
        df["career_place_rate"] = _lag_expand_mean(df, "horse_name", "placed")

        # Win rate
        df["career_win_rate"] = _lag_expand_mean(df, "horse_name", "won")

        # Recent win rate (last 10)
        df["recent_win_rate"] = _lag_rolling_mean(df, "horse_name", "won", 10)

        # Recent place rate (last 10)
        df["recent_place_rate"] = _lag_rolling_mean(df, "horse_name", "placed", 10)

        return df

    # ------------------------------------------------------------------
    # Weight Differential (Benter fundamental variable)
    # ------------------------------------------------------------------
    def _calc_weight_differential(self, df: pd.DataFrame) -> pd.DataFrame:
        """Weight carried relative to field and own history.

        Research basis: Benter identified weight carried as a key variable.
        What matters is relative weight (vs field) not absolute weight.
        Weight changes between runs also carry information.
        """
        # D7 (review 24 Dec): the weight before the claim, in training as on the card
        df["pounds_raw"] = (published_weight(df) if feature_fixes.review()
                            else pd.to_numeric(df["pounds"], errors="coerce"))

        # Weight relative to field
        race_avg_wt = df.groupby("raceid")["pounds_raw"].transform("mean")
        race_min_wt = df.groupby("raceid")["pounds_raw"].transform("min")
        race_max_wt = df.groupby("raceid")["pounds_raw"].transform("max")

        df["weight_vs_avg"] = df["pounds_raw"] - race_avg_wt
        df["weight_vs_min"] = df["pounds_raw"] - race_min_wt
        df["weight_range"] = race_max_wt - race_min_wt

        # Weight change from last run
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)
        lr_weight = grp["pounds_raw"].shift(1)
        df["weight_change_lr"] = df["pounds_raw"] - lr_weight

        return df

    # ------------------------------------------------------------------
    # Pedigree Features (Sire / Dam / Damsire)
    # ------------------------------------------------------------------
    def _calc_pedigree(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sire, dam, and damsire performance metrics with Bayesian shrinkage.

        Research basis: Pedigree is a major factor for (1) debut/lightly-raced
        horses with limited form, (2) first-time going/distance changes,
        (3) inherited aptitude patterns. Sire influence on going preference
        and distance aptitude is well-documented.

        Uses Bayesian shrinkage: adjusted = (n * sire_stat + k * pop_stat) / (n + k)
        to handle sires with few runners.
        """
        SHRINKAGE_K = 20  # prior strength

        # Population-level stats (lagged, expanding) for shrinkage
        df = df.sort_values(
            ["race_date", "race_time"]
        ).reset_index(drop=True)
        df["_pop_win_rate"] = _lag_population_mean(df, "won", 0.1)
        df["_pop_place_rate"] = _lag_population_mean(df, "placed", 0.3)
        df["_pop_nfp"] = _lag_population_mean(df, "NFP", 0.5)

        # --- Sire career stats ---
        if "stallion" in df.columns:
            df["_stallion_clean"] = (
                df["stallion"].fillna("unknown").str.strip().str.lower()
            )

            df = df.sort_values(
                ["_stallion_clean", "race_date", "race_time"]
            ).reset_index(drop=True)
            s_grp = df.groupby("_stallion_clean", group_keys=False)

            # Raw expanding stats (lagged)
            raw_sire_runs = _lag_race_runs(df, "_stallion_clean")
            raw_sire_wins = _lag_cumsum(df, "_stallion_clean", "won")
            raw_sire_places = _lag_cumsum(df, "_stallion_clean", "placed")
            raw_sire_nfp = _lag_expand_mean(df, "_stallion_clean", "NFP")

            sire_n = raw_sire_runs.replace(0, np.nan)

            # Bayesian-shrunk sire win rate
            raw_win_rate = raw_sire_wins / sire_n
            df["sire_win_rate"] = (
                (sire_n * raw_win_rate + SHRINKAGE_K * df["_pop_win_rate"])
                / (sire_n + SHRINKAGE_K)
            )

            # Bayesian-shrunk sire place rate
            raw_place_rate = raw_sire_places / sire_n
            df["sire_place_rate"] = (
                (sire_n * raw_place_rate + SHRINKAGE_K * df["_pop_place_rate"])
                / (sire_n + SHRINKAGE_K)
            )

            # Bayesian-shrunk sire NFP
            df["sire_avg_nfp"] = (
                (sire_n * raw_sire_nfp + SHRINKAGE_K * df["_pop_nfp"])
                / (sire_n + SHRINKAGE_K)
            )

            # Sire WIV: cumulative progeny wins / expected wins
            raw_sire_xwin = _lag_cumsum(df, "_stallion_clean", "xWINRAND")
            df["sire_wiv"] = raw_sire_wins / raw_sire_xwin.replace(0, np.nan)

            # --- Sire going aptitude ---
            df["_going_cat_ped"] = (
                df["going_description"].fillna("unknown").str.lower().str.strip()
            )
            df = df.sort_values(
                ["_stallion_clean", "_going_cat_ped", "race_date", "race_time"]
            ).reset_index(drop=True)
            sg_grp = df.groupby(
                ["_stallion_clean", "_going_cat_ped"], group_keys=False
            )

            sg_runs = _lag_race_runs(df, ["_stallion_clean", "_going_cat_ped"])
            sg_n = sg_runs.replace(0, np.nan)
            raw_sg_nfp = _lag_expand_mean(df, ["_stallion_clean", "_going_cat_ped"], "NFP")
            raw_sg_win = _lag_cumsum(df, ["_stallion_clean", "_going_cat_ped"], "won")
            raw_sg_win_rate = raw_sg_win / sg_n

            df["sire_going_nfp"] = (
                (sg_n * raw_sg_nfp + SHRINKAGE_K * df["_pop_nfp"])
                / (sg_n + SHRINKAGE_K)
            )
            df["sire_going_win_rate"] = (
                (sg_n * raw_sg_win_rate + SHRINKAGE_K * df["_pop_win_rate"])
                / (sg_n + SHRINKAGE_K)
            )

            # --- Sire distance aptitude ---
            df["_dist_band_ped"] = df["dist_furlongs"].round(0)
            df = df.sort_values(
                ["_stallion_clean", "_dist_band_ped", "race_date", "race_time"]
            ).reset_index(drop=True)
            sd_grp = df.groupby(
                ["_stallion_clean", "_dist_band_ped"], group_keys=False
            )

            sd_runs = _lag_race_runs(df, ["_stallion_clean", "_dist_band_ped"])
            sd_n = sd_runs.replace(0, np.nan)
            raw_sd_nfp = _lag_expand_mean(df, ["_stallion_clean", "_dist_band_ped"], "NFP")
            raw_sd_win = _lag_cumsum(df, ["_stallion_clean", "_dist_band_ped"], "won")
            raw_sd_win_rate = raw_sd_win / sd_n

            df["sire_dist_nfp"] = (
                (sd_n * raw_sd_nfp + SHRINKAGE_K * df["_pop_nfp"])
                / (sd_n + SHRINKAGE_K)
            )
            df["sire_dist_win_rate"] = (
                (sd_n * raw_sd_win_rate + SHRINKAGE_K * df["_pop_win_rate"])
                / (sd_n + SHRINKAGE_K)
            )

            # Sire progeny count (useful signal on its own)
            df["sire_runners"] = raw_sire_runs
        else:
            for col in [
                "sire_win_rate", "sire_place_rate", "sire_avg_nfp",
                "sire_wiv", "sire_going_nfp", "sire_going_win_rate",
                "sire_dist_nfp", "sire_dist_win_rate", "sire_runners",
            ]:
                df[col] = np.nan

        # --- Damsire career stats ---
        if "dam_stallion" in df.columns:
            df["_damsire_clean"] = (
                df["dam_stallion"].fillna("unknown").str.strip().str.lower()
            )

            df = df.sort_values(
                ["_damsire_clean", "race_date", "race_time"]
            ).reset_index(drop=True)
            ds_grp = df.groupby("_damsire_clean", group_keys=False)

            raw_ds_runs = _lag_race_runs(df, "_damsire_clean")
            ds_n = raw_ds_runs.replace(0, np.nan)
            raw_ds_nfp = _lag_expand_mean(df, "_damsire_clean", "NFP")
            raw_ds_wins = _lag_cumsum(df, "_damsire_clean", "won")
            raw_ds_win_rate = raw_ds_wins / ds_n

            df["damsire_avg_nfp"] = (
                (ds_n * raw_ds_nfp + SHRINKAGE_K * df["_pop_nfp"])
                / (ds_n + SHRINKAGE_K)
            )
            df["damsire_win_rate"] = (
                (ds_n * raw_ds_win_rate + SHRINKAGE_K * df["_pop_win_rate"])
                / (ds_n + SHRINKAGE_K)
            )

            # Damsire going aptitude
            df = df.sort_values(
                ["_damsire_clean", "_going_cat_ped", "race_date", "race_time"]
            ).reset_index(drop=True)
            dsg_grp = df.groupby(
                ["_damsire_clean", "_going_cat_ped"], group_keys=False
            )
            dsg_runs = _lag_race_runs(df, ["_damsire_clean", "_going_cat_ped"])
            dsg_n = dsg_runs.replace(0, np.nan)
            raw_dsg_nfp = _lag_expand_mean(df, ["_damsire_clean", "_going_cat_ped"], "NFP")
            df["damsire_going_nfp"] = (
                (dsg_n * raw_dsg_nfp + SHRINKAGE_K * df["_pop_nfp"])
                / (dsg_n + SHRINKAGE_K)
            )

            # Damsire distance aptitude
            df = df.sort_values(
                ["_damsire_clean", "_dist_band_ped", "race_date", "race_time"]
            ).reset_index(drop=True)
            dsd_grp = df.groupby(
                ["_damsire_clean", "_dist_band_ped"], group_keys=False
            )
            dsd_runs = _lag_race_runs(df, ["_damsire_clean", "_dist_band_ped"])
            dsd_n = dsd_runs.replace(0, np.nan)
            raw_dsd_nfp = _lag_expand_mean(df, ["_damsire_clean", "_dist_band_ped"], "NFP")
            df["damsire_dist_nfp"] = (
                (dsd_n * raw_dsd_nfp + SHRINKAGE_K * df["_pop_nfp"])
                / (dsd_n + SHRINKAGE_K)
            )

            df["damsire_runners"] = raw_ds_runs
        else:
            for col in [
                "damsire_avg_nfp", "damsire_win_rate",
                "damsire_going_nfp", "damsire_dist_nfp", "damsire_runners",
            ]:
                df[col] = np.nan

        # --- Debut interaction features ---
        # For debut runners, sire/trainer quality are primary predictors
        # The frame is sorted by damsire and distance band here, so a cumcount
        # over it flagged the first run in the lowest distance band, not the
        # debut. Count the horse's earlier runs instead.
        is_debut = (_lag_race_runs(df, "horse_name") == 0).astype(float)
        df["debut_x_sire_nfp"] = is_debut * df["sire_avg_nfp"]
        df["debut_x_sire_wiv"] = is_debut * df.get("sire_wiv", 0)
        df["debut_x_trainer_wiv"] = is_debut * df.get(
            "preracetrainercareerWIV", 0
        )

        # Clean up temp columns
        temp_cols = [
            c for c in df.columns
            if c.startswith("_") and c.endswith(("_clean", "_ped"))
        ] + ["_pop_win_rate", "_pop_place_rate", "_pop_nfp"]
        df.drop(columns=temp_cols, errors="ignore", inplace=True)

        return df

    # ------------------------------------------------------------------
    # Speed Figures (Benter/Mordin — normalized race times)
    # ------------------------------------------------------------------
    def _calc_speed_figures(self, df: pd.DataFrame) -> pd.DataFrame:
        """Speed ratings from completion times, adjusted for track/distance/going.

        Research basis: Benter (1994) used normalized times as a key variable.
        Mordin pioneered speed figures for European racing. Speed figures
        consistently rank among the top predictors in academic literature.

        RSR = (standard_time - actual_time) / standard_time * 100
        Positive RSR = faster than standard.
        """
        if "comptime_numeric" not in df.columns:
            for col in [
                "RSR", "preracehorsecareerRSR", "LR_RSR",
                "LR3_RSR", "LR5_RSR", "best_RSR", "RSR_gap",
                "SFI", "SFI_3",
            ]:
                df[col] = np.nan
            return df

        df["_comptime"] = pd.to_numeric(
            df["comptime_numeric"], errors="coerce"
        )
        if feature_fixes.review():
            # D16 (review 24 Dec): a time of 0 is no time; read as one it is the fastest race ever run (RSR 100)
            df["_comptime"] = df["_comptime"].where(df["_comptime"] > 0)

        # Standard time per (track, distance, going) — median of all times
        df["_going_lower"] = (
            df["going_description"].fillna("unknown").str.lower().str.strip()
        )
        df["_dist_round"] = df["dist_furlongs"].round(0)
        df["_track_lower_sf"] = (
            df["track"].fillna("unknown").str.lower().str.strip()
        )

        # Standard time from EARLIER races only. A groupby-median over the whole
        # frame would set the 2024 standard using 2026 race times, and every
        # lagged RSR feature would inherit that look-ahead. Fall back to the
        # track+distance cell when the going cell is still thin.
        std_g = race_lagged_expanding_mean(
            df, ["_track_lower_sf", "_dist_round", "_going_lower"], "_comptime", min_races=5
        )
        std_td = race_lagged_expanding_mean(
            df, ["_track_lower_sf", "_dist_round"], "_comptime", min_races=5
        )
        std_times = std_g.fillna(std_td)

        # RSR: positive = faster than standard
        df["RSR"] = (
            (std_times - df["_comptime"]) / std_times.replace(0, np.nan) * 100
        )
        # Null out RSR where comptime is missing
        df.loc[df["_comptime"].isna(), "RSR"] = np.nan

        # Horse career and rolling RSR (lagged)
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        df["preracehorsecareerRSR"] = _lag_expand_mean(df, "horse_name", "RSR")
        df["LR_RSR"] = grp["RSR"].shift(1)

        for w in [3, 5]:
            df[f"LR{w}_RSR"] = _lag_rolling_mean(df, "horse_name", "RSR", w)

        # Best career RSR (lagged)
        df["best_RSR"] = _lag_expand_max(df, "horse_name", "RSR")
        df["RSR_gap"] = df["best_RSR"] - df.get("LR3_RSR", np.nan)

        # Speed Figure Improvement
        lr1 = grp["RSR"].shift(1)
        lr2 = grp["RSR"].shift(2)
        df["SFI"] = lr1 - lr2

        # Average improvement over last 3
        lr3 = grp["RSR"].shift(3)
        df["SFI_3"] = (
            (lr1 - lr2).fillna(0) + (lr2 - lr3).fillna(0)
        ) / 2

        df.drop(
            columns=["_comptime", "_going_lower", "_dist_round",
                     "_track_lower_sf"],
            errors="ignore", inplace=True,
        )

        return df

    # ------------------------------------------------------------------
    # Actual Lengths Beaten (Benter — real margins vs approximation)
    # ------------------------------------------------------------------
    def _calc_actual_lengths_beaten(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse total_dst_bt to get actual lengths beaten from winner.

        Research basis: Our RB metric approximates beaten distances from
        finishing position. actual beaten-lengths data is far more
        informative — a horse beaten a neck in 2nd is vastly different
        from one beaten 20 lengths in 2nd.
        """
        if "total_dst_bt" not in df.columns:
            for col in [
                "LB", "preracehorsecareerLB", "LR_LB",
                "LR3_LB", "LR5_LB", "FSALB",
            ]:
                df[col] = np.nan
            return df

        # perf_figures' parser, not a local one: the local copy read a blank as
        # 0 lengths (a win), "3/4" as 3 lengths and "1½" as 1.
        from model.perf_figures import parse_beaten_lengths
        lb = df["total_dst_bt"].map(parse_beaten_lengths).astype(float)
        placing = pd.to_numeric(df.get("placing_numerical"), errors="coerce")
        df["LB"] = lb.where(placing != 1, 0.0)          # a winner is beaten by nothing

        # Career and rolling LB averages (lagged)
        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        df["preracehorsecareerLB"] = _lag_expand_mean(df, "horse_name", "LB")
        df["LR_LB"] = grp["LB"].shift(1)

        for w in [3, 5]:
            df[f"LR{w}_LB"] = _lag_rolling_mean(df, "horse_name", "LB", w)

        # Field-Size Adjusted Lengths Beaten
        median_fs = df["number_of_runners"].median()
        if pd.isna(median_fs) or median_fs == 0:
            median_fs = 10.0
        df["FSALB"] = df["LB"] * (df["number_of_runners"] / median_fs)

        return df

    # ------------------------------------------------------------------
    # Equipment Changes (German model / Mordin — first-time blinkers)
    # ------------------------------------------------------------------
    def _calc_equipment_changes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect equipment changes, especially first-time headgear.

        Research basis: First-time blinkers is one of the most well-known
        and exploitable signals in UK racing. Equipment changes indicate
        trainer intent to improve performance.
        """
        if "headgear" not in df.columns:
            for col in [
                "headgear_change", "first_time_headgear",
                "headgear_removed", "has_headgear",
            ]:
                df[col] = 0
            return df

        df["_hg_clean"] = df["headgear"].fillna("").str.strip().str.lower()
        df["has_headgear"] = (df["_hg_clean"] != "").astype(int)

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        lr_hg = grp["_hg_clean"].shift(1)

        # Headgear changed from last run
        df["headgear_change"] = (
            (df["_hg_clean"] != lr_hg) & lr_hg.notna()
        ).astype(int)

        # First time EVER wearing headgear
        cum_hg = _lag_cumsum(df, "horse_name", "has_headgear").fillna(0)
        df["first_time_headgear"] = (
            (df["has_headgear"] == 1) & (cum_hg == 0)
        ).astype(int)

        # Headgear removed (wore last time, not today)
        df["headgear_removed"] = (
            (df["has_headgear"] == 0)
            & (lr_hg.fillna("") != "")
            & lr_hg.notna()
        ).astype(int)

        df.drop(columns=["_hg_clean"], errors="ignore", inplace=True)

        return df

    # ------------------------------------------------------------------
    # Surface Preference (Benter — turf vs all-weather)
    # ------------------------------------------------------------------
    def _calc_surface_preference(self, df: pd.DataFrame) -> pd.DataFrame:
        """Horse performance on different surfaces (turf vs all-weather).

        Research basis: Benter's fundamental variables included surface
        preference. Some horses clearly prefer one surface. AW vs turf
        is a major factor in UK racing.
        """
        if "surface_type" not in df.columns:
            for col in [
                "surface_nfp", "surface_win_rate", "surface_runs",
                "first_on_surface",
            ]:
                df[col] = np.nan
            return df

        df["_surface_clean"] = (
            df["surface_type"].fillna("unknown").str.lower().str.strip()
        )

        df = df.sort_values(
            ["horse_name", "_surface_clean", "race_date", "race_time"]
        ).reset_index(drop=True)

        surf_grp = df.groupby(
            ["horse_name", "_surface_clean"], group_keys=False
        )

        df["surface_runs"] = surf_grp.cumcount()  # 0-indexed
        df["first_on_surface"] = (df["surface_runs"] == 0).astype(int)

        surf_n = df["surface_runs"].replace(0, np.nan)

        df["surface_nfp"] = _lag_expand_mean(
            df, ["horse_name", "_surface_clean"], "NFP"
        )

        cum_wins = _lag_cumsum(df, ["horse_name", "_surface_clean"], "won")
        df["surface_win_rate"] = cum_wins / surf_n

        df.drop(columns=["_surface_clean"], errors="ignore", inplace=True)

        return df

    # ------------------------------------------------------------------
    # Track Preference (Benter — course specialist detection)
    # ------------------------------------------------------------------
    def _calc_track_preference(self, df: pd.DataFrame) -> pd.DataFrame:
        """Horse, trainer, and jockey performance at specific tracks.

        Research basis: Benter included specific track preference in his
        fundamental variables. Course specialists are well-documented
        in UK racing — some trainers have phenomenal records at specific tracks.
        """
        df["_track_clean"] = (
            df["track"].fillna("unknown").str.lower().str.strip()
        )

        # Horse at track
        df = df.sort_values(
            ["horse_name", "_track_clean", "race_date", "race_time"]
        ).reset_index(drop=True)
        ht_grp = df.groupby(
            ["horse_name", "_track_clean"], group_keys=False
        )
        # D18 (review 24 Dec), all three: runs on earlier days, as the wins are; a row count reads today's other
        # runners as losers. The yard's and the rider's rates are pulled to their own two-year rate
        review = feature_fixes.review()
        df["horse_track_runs"] = (_lag_race_runs(df, ["horse_name", "_track_clean"]) if review
                                  else ht_grp.cumcount())
        ht_n = df["horse_track_runs"].replace(0, np.nan)
        df["horse_track_nfp"] = _lag_expand_mean(
            df, ["horse_name", "_track_clean"], "NFP"
        )
        ht_wins = _lag_cumsum(df, ["horse_name", "_track_clean"], "won")
        df["horse_track_win_rate"] = ht_wins / ht_n

        # Trainer at track
        df = df.sort_values(
            ["trainer", "_track_clean", "race_date", "race_time"]
        ).reset_index(drop=True)
        tt_grp = df.groupby(
            ["trainer", "_track_clean"], group_keys=False
        )
        if review:
            df["trainer_track_runs"], df["trainer_track_win_rate"] = _strike_rates(df, "trainer", "_track_clean")
        else:
            df["trainer_track_runs"] = tt_grp.cumcount()
            tt_n = df["trainer_track_runs"].replace(0, np.nan)
            tt_wins = _lag_cumsum(df, ["trainer", "_track_clean"], "won")
            df["trainer_track_win_rate"] = tt_wins / tt_n

        # Jockey at track
        df = df.sort_values(
            ["jockey_name", "_track_clean", "race_date", "race_time"]
        ).reset_index(drop=True)
        jt_grp = df.groupby(
            ["jockey_name", "_track_clean"], group_keys=False
        )
        if review:
            df["jockey_track_runs"], df["jockey_track_win_rate"] = _strike_rates(df, "jockey_name", "_track_clean")
        else:
            df["jockey_track_runs"] = jt_grp.cumcount()
            jt_n = df["jockey_track_runs"].replace(0, np.nan)
            jt_wins = _lag_cumsum(df, ["jockey_name", "_track_clean"], "won")
            df["jockey_track_win_rate"] = jt_wins / jt_n

        df.drop(columns=["_track_clean"], errors="ignore", inplace=True)

        return df

    # ------------------------------------------------------------------
    # OR Trajectory (Ziemba — handicap mark changes)
    # ------------------------------------------------------------------
    def _calc_or_trajectory(self, df: pd.DataFrame) -> pd.DataFrame:
        """Official Rating changes between runs and vs career best.

        Research basis: Ziemba showed that OR changes are among the most
        predictive features in handicaps. A dropping OR means the horse
        is 'well-handicapped'. OR vs career best identifies value.
        """
        df["_or_num"] = pd.to_numeric(
            df["official_rating"], errors="coerce"
        )

        df = df.sort_values(
            ["horse_name", "race_date", "race_time"]
        ).reset_index(drop=True)
        grp = df.groupby("horse_name", group_keys=False)

        # OR change from last run
        lr_or = grp["_or_num"].shift(1)
        df["or_change"] = df["_or_num"] - lr_or

        # OR change from 3 runs ago
        lr3_or = grp["_or_num"].shift(3)
        df["or_change_3"] = df["_or_num"] - lr3_or

        # Career best OR (lagged)
        df["career_best_or"] = _lag_expand_max(df, "horse_name", "_or_num")

        # OR vs career best (negative = below peak = potentially well-handicapped)
        df["or_vs_best"] = df["_or_num"] - df["career_best_or"]

        # Is racing off peak OR? (dropped 5+ lbs)
        df["or_off_peak"] = (
            (df["career_best_or"] - df["_or_num"]) > 5
        ).astype(int)

        # OR vs last winning OR
        df["_winning_or"] = df["_or_num"].where(df["won"] == 1)
        df["last_winning_or"] = grp["_winning_or"].shift(1).groupby(
            df["horse_name"], sort=False
        ).ffill()
        df["or_vs_last_win"] = df["_or_num"] - df["last_winning_or"]

        df.drop(
            columns=["_or_num", "_winning_or"],
            errors="ignore", inplace=True,
        )

        return df

    # ------------------------------------------------------------------
    # Hot Form — Trainer/Jockey Recent Form (14/30 day rolling)
    # ------------------------------------------------------------------
    def _calc_hot_form(self, df: pd.DataFrame) -> pd.DataFrame:
        """Trainer and jockey recent form using time-windowed rolling stats.

        Research basis: Trainers go through hot and cold streaks due to
        yard illness, horse fitness, travel patterns. Jockey confidence
        and booking patterns also matter. 14-day strike rate >25% is
        considered 'red hot form'.
        """
        df = df.sort_values(
            ["race_date", "race_time"]
        ).reset_index(drop=True)

        df["_date_ordinal"] = df["race_date"].astype(np.int64) // 10**9 // 86400

        for entity_col, prefix in [
            ("trainer", "trainer"),
            ("jockey_name", "jockey"),
        ]:
            df = df.sort_values(
                [entity_col, "race_date", "race_time"]
            ).reset_index(drop=True)

            # 14-day and 30-day rolling win rate using time-aware rolling
            for window_days, suffix in [(14, "14d"), (30, "30d")]:
                wins_arr, runs_arr = _time_window_prior_stats(
                    df, entity_col, window_days, closed="right"
                )
                df[f"{prefix}_wins_{suffix}"] = wins_arr
                df[f"{prefix}_runs_{suffix}"] = runs_arr
                df[f"{prefix}_sr_{suffix}"] = (
                    df[f"{prefix}_wins_{suffix}"]
                    / df[f"{prefix}_runs_{suffix}"].replace(0, np.nan)
                )

            # Form delta: recent form vs career
            career_wiv = df.get(
                f"prerace{prefix}careerWIV"
                if prefix == "trainer"
                else f"prerace{prefix.replace('jockey', 'jockey')}careerWIV",
                0,
            )
            if prefix == "trainer":
                career_col = "preracetrainercareerWIV"
            else:
                career_col = "preracejockeycareerWIV"

            if feature_fixes.review():
                # D18 (review 24 Dec): the last 14 days' wins above the name's own long rate, a run; the line below
                # takes a WIV (about 1) from a strike rate (about 0.1), so it read as minus the WIV
                _, usual = _strike_rates(df, entity_col)
                runs = df[f"{prefix}_runs_14d"].fillna(0)
                df[f"{prefix}_form_delta"] = (
                    (df[f"{prefix}_wins_14d"].fillna(0) - runs * usual) / (runs + FORM_DELTA_K)
                )
            elif career_col in df.columns:
                df[f"{prefix}_form_delta"] = (
                    df[f"{prefix}_sr_14d"] - df[career_col]
                )
            else:
                df[f"{prefix}_form_delta"] = np.nan

        df.drop(columns=["_date_ordinal"], errors="ignore", inplace=True)

        return df

    # ------------------------------------------------------------------
    # Within-Race Rankings
    # ------------------------------------------------------------------
    def _calc_within_race_ranks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rank every horse within its race on continuous metrics."""
        # Restore date sort for race grouping
        df = df.sort_values(
            ["race_date", "race_time", "track"]
        ).reset_index(drop=True)

        rank_configs = {
            # Horse-level
            "rNFP": "preracehorsecareerNFP",
            "rNFPLR3": "LR3NFPtotal",
            "rNFPLR5": "LR5NFPtotal",
            "rNFPLR10": "LR10NFPtotal",
            "horseRBrank": "preracehorsecareerRB",
            "horseFSARBrank": "preracehorsecareerFSARB",
            "horseFSARB2rank": "preracehorsecareerFSARB2",
            "horseNFPrank": "preracehorsecareerNFP",
            "horseWIVrank": "preracehorsecareerWIV",
            "horseWAXrank": "preracehorsecareerWAX",
            "horseWOArank": "preracehorsecareerWOA",
            "horseCWOrank": "preracehorsecareerCWO",
            "horseRunsrank": "preracehorsecareerRuns",
            "horseWinsrank": "preracehorsecareerWins",
            "horsePlacesrank": "preracehorsecareerPlaces",
            # ORR2/RWO
            "rORR2LR": "LR_ORR2",
            "rRWOLR3": "LR3_RWO",
            "rRWOLR5": "LR5_RWO",
            "rRWOLR10": "LR10_RWO",
            # EPF
            "rEPF_LR": "LR_EPF",
            "rEPF2_LR": "LR_EPF2",
            "rEPF3_LR": "LR_EPF3",
            "rJockeyEPF": "Jockey_Career_EPF",
            "rTrainerEPF": "trainer_Career_EPF",
            "rHorseCareerEPF": "Horse_Career_EPF",
            # Other
            "rDSLR": "FinalDSLR",
            "rFSS": "FSS",
            "rFCS": "FCS",
            "rPFD3": "PFD3",
            "rPFD5": "PFD5",
            "rPFD10": "PFD10",
            "rWPMRF3": "WPMRF3",
            "rWPMRF5": "WPMRF5",
            "rWPMRF10": "WPMRF10",
            "rPMW3": "PMW3",
            "rPMW5": "PMW5",
            "rPMW10": "PMW10",
            "rOFS3": "OFS3",
            "rOFS5": "OFS5",
            "rOFS10": "OFS10",
            "rTJWIV": "trainerjockeycareerWIV",
            "rTJNFP": "trainerjockeycareerNFP",
            # Trainer
            "trainerRBrank": "preracetrainercareerRB"
            if "preracetrainercareerRB" in df.columns
            else None,
            "trainerNFPrank": "preracetrainercareerNFP"
            if "preracetrainercareerNFP" in df.columns
            else None,
            "trainerWIVrank": "preracetrainercareerWIV",
            "trainerWAXrank": "preracetrainercareerWAX",
            "trainerWOArank": "preracetrainercareerWOA",
            "trainerCWOrank": "preracetrainercareerCWO",
            # Jockey
            "jockeyNFPrank": "preracejockeycareerNFP"
            if "preracejockeycareerNFP" in df.columns
            else None,
            "jockeyWIVrank": "preracejockeycareerWIV",
            "jockeyWAXrank": "preracejockeycareerWAX",
            "jockeyWOArank": "preracejockeycareerWOA",
            "jockeyCWOrank": "preracejockeycareerCWO",
            "jockeyLRIrank": "totalLRPjockeyindex",
            # New research-backed rankings
            "rEXP_NFP5": "EXP_NFP5",
            "rEXP_RB5": "EXP_RB5",
            "rResidual": "career_residual",
            "rFormSlope3": "form_slope_3",
            "rConsistency": "career_nfp_std",
            "rDistApt": "dist_from_preferred",
            "rGoingPref": "going_from_preferred",
            "rWeightVsAvg": "weight_vs_avg",
            "rUnexposure": "unexposure_score",
            # Pedigree rankings
            "rSireNFP": "sire_avg_nfp",
            "rSireWIV": "sire_wiv",
            "rSireGoingNFP": "sire_going_nfp",
            "rSireDistNFP": "sire_dist_nfp",
            "rDamsireNFP": "damsire_avg_nfp",
            # Speed / lengths / new feature rankings
            "rRSR": "preracehorsecareerRSR",
            "rLB": "preracehorsecareerLB",
            "rSurfaceNFP": "surface_nfp",
            "rHorseTrackNFP": "horse_track_nfp",
            "rORChange": "or_change",
            "rTrainerSR14d": "trainer_sr_14d",
            "rJockeySR14d": "jockey_sr_14d",
        }

        for rank_name, source_col in rank_configs.items():
            if source_col is None or source_col not in df.columns:
                continue
            df[rank_name] = df.groupby("raceid")[source_col].rank(
                ascending=False, method="min", na_option="bottom"
            )

        return df
