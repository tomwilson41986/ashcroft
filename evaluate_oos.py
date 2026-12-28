#!/usr/bin/env python3
"""
Out-of-Sample Model Evaluation & Profitability Analysis.

Performs a proper walk-forward evaluation where, for each test period,
the model is trained ONLY on data before that period. This ensures every
prediction is genuinely out-of-sample — the model has never seen the
race data it's predicting on.

Evaluates:
    - Prediction accuracy: MAE, RMSE, R², MdAPE, correlation
    - Ranking ability: top-pick win rate, top-3 accuracy, favourite strike rate
    - Profitability: 5 staking strategies on overlay bets
    - Breakdowns: by month, price band, overlay band, race type, going

Usage:
    python evaluate_oos.py
    python evaluate_oos.py --start-date 2025-01-01
    python evaluate_oos.py --min-overlay 10 --min-train-days 365
    python evaluate_oos.py --output-csv oos_predictions.csv
"""

import argparse
import gc
import json
import logging
import os
import sqlite3
import sys
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from model import feature_cache
from model.bfsp_model import (
    DEFAULT_PARAMS,
    OBJECTIVES,
    RECIPES,
    TARGETS,
    TrainConfig,
    all_nan_columns,
    fit_bfsp,
    fold_masks,
    parse_param_overrides,
    predict_prices,
    resolve_feature_columns,
)
from model import feature_fixes
from model.bfsp_features import (CATEGORICAL_COLS, INTENT_CARD_UNSAFE, PRODUCTION_BLOCKS, RESEARCH_BLOCKS,
                                 categorical_vocab, encode_categoricals)
from model.custom_metrics import CustomMetricsEngine
from train_bfsp import (
    ALL_FEATURE_COLS,
    BFSPTrainer,
    build_context_features,
    load_data,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(SCRIPT_DIR, "horse_racing.db")

BETFAIR_COMMISSION = 0.05


def build_feature_frame(db_path: str, start_date: str | None = None) -> pd.DataFrame:
    """The feature matrix every evaluation starts from, and the one the feature
    cache stores. Module-level so other readers of the cache
    (scripts/residual_screen.py) build exactly the same frame on a miss."""
    log.info("Loading data...")
    d = load_data(db_path, start_date=start_date)
    log.info(f"  {len(d):,} rows loaded")
    log.info("Computing custom metrics (this may take a few minutes)...")
    d = CustomMetricsEngine().calculate_all(d)
    log.info(f"  {len(d.columns)} columns after metrics")
    d = build_context_features(d)
    d["bfsp"] = pd.to_numeric(d["bfsp"], errors="coerce")
    # The rows with a BSP, in race order, taken in one pass. Masking, copying and sorting as three statements held
    # three copies of the matrix at once, and on the history from 2018 (1.05m rows, about 1,000 columns) that is where
    # a standard runner ran out of memory and swap (22 Oct: 16 GB and 16 GB, the shutdown signal at the build's end).
    keep = (d["bfsp"].notna() & (d["bfsp"] > 1.0)).to_numpy()
    order = np.lexsort((pd.factorize(d["race_time"], sort=True)[0], pd.factorize(d["race_date"], sort=True)[0]))
    d = d.take(order[keep[order]])
    d.reset_index(drop=True, inplace=True)
    d["log_bfsp"] = np.log(d["bfsp"])
    return d


def drop_in_blocks() -> list[str]:
    """The blocks in model/blocks, which --blocks computes on the cached matrix."""
    from model import blocks
    return blocks.names()


# ---------------------------------------------------------------------------
# Walk-Forward Out-of-Sample Predictions
# ---------------------------------------------------------------------------

def evaluated_folds(dates, min_train_days: int = 365, val_window_days: int = 30,
                    step_days: int = 30, cfg: TrainConfig | None = None,
                    eval_from: str | None = None, eval_until: str | None = None,
                    fold_anchor: str | None = None, train_from: str | None = None,
                    partial_last: bool = False):
    """The walk-forward schedule: every fold a run scores, in order.

    Yields (k, val_start, val_end, train_mask, val_mask), where k counts the
    folds that are scored. The walk is anchored at the first date and steps by
    `step_days`; `eval_from` skips folds without re-keying the rest and
    `eval_until` ends the walk and cuts the last fold short. One generator
    serves the serial walk and the parallel one (`--fold k`, `--list-folds`),
    so a fold fitted on its own is the fold the serial run would have fitted.

    `fold_anchor` anchors the walk at that date instead of the first row's, so a
    matrix built from an earlier start scores exactly the folds a later-starting
    one does; `train_from` keeps a fold's training rows on or after that date
    while the features still see every earlier row. Together they separate what
    a longer history gives the features from what its rows give the fit.

    A fold is scheduled only when its whole window fits inside the data, so the newest weeks (under one window) are
    never scored. `partial_last` (with `eval_until`) adds that last, shorter fold: it starts where the last whole
    fold ended and scores the rows up to `eval_until`. Off by default: every earlier run's folds are unchanged
    (the Phase 6 read of 20 Nov 2026 announced the fold 26 Sep - 16 Nov and the schedule left it out)."""
    cfg = cfg or TrainConfig()
    dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    max_date = dates.max()
    anchor = pd.Timestamp(fold_anchor) if fold_anchor is not None else dates.min()
    train_end = anchor + timedelta(days=min_train_days)
    since = (dates >= pd.Timestamp(train_from)).to_numpy() if train_from is not None else None
    until = pd.Timestamp(eval_until) if eval_until is not None else None
    k = 0
    while (train_end + timedelta(days=val_window_days) <= max_date
           or (partial_last and until is not None and train_end <= max_date and train_end < until)):
        val_start = train_end
        val_end = val_start + timedelta(days=val_window_days)
        train_end += timedelta(days=step_days)
        if until is not None and val_start >= until:
            break
        if eval_from is not None and val_start < pd.Timestamp(eval_from):
            # Fold skipped, not re-keyed: --eval-from shortens a run without
            # changing the feature matrix, so variants still share one cache.
            continue
        # Purged and embargoed by the shared helper. A strict date split left
        # trailing-window features (30-day trainer form, rolling strike rates)
        # straddling the boundary.
        tr_mask, va_mask = fold_masks(dates, val_start, val_end, cfg)
        if since is not None:
            tr_mask = tr_mask & since
        if until is not None:
            va_mask = va_mask & (dates < until).to_numpy()
        if tr_mask.sum() < 200 or va_mask.sum() < 5:
            continue
        yield k, val_start, val_end, tr_mask, va_mask
        k += 1


def fold_plan(dates, **kwargs) -> list[dict]:
    """The scored folds as plain records, for a caller that fans them out."""
    return [{"fold": k, "val_start": str(a.date()), "val_end": str(b.date()),
             "n_train": int(tr.sum()), "n_val": int(va.sum())}
            for k, a, b, tr, va in evaluated_folds(dates, **kwargs)]


def walk_forward_predict(
    df: pd.DataFrame,
    feature_cols: list[str],
    min_train_days: int = 365,
    val_window_days: int = 30,
    step_days: int = 30,
    cfg: TrainConfig | None = None,
    eval_from: str | None = None,
    eval_until: str | None = None,
    only_fold: int | None = None,
    fold_anchor: str | None = None,
    train_from: str | None = None,
    train_code: str | None = None,
    release_frame: bool = False,
    partial_last: bool = False,
) -> pd.DataFrame:
    """Train and predict in walk-forward fashion.

    `release_frame` (with `only_fold`): drop this function's name on `df` once the fold's rows are copied out,
    before the fit. It frees the matrix only where the caller holds no other name on it; the predictions are the
    same either way (tests/test_parallel_loop.py).

    `train_code` ("jumps" or "flat") fits each fold on that code's rows only (hurdles, chases and
    bumpers; or the Flat and all-weather) and still prices every validation row: a specialist model,
    to be scored on its own code's races (the owner's question of 11 Nov 2026).

    `eval_until` stops the walk at that date: no fold starts on or after it and
    no row on or after it is scored, so a development run never touches a
    locked holdout (training rows are before each fold in any case).

    For each validation window, train a fresh model on all data before it,
    then predict on the validation window. This guarantees every prediction
    is out-of-sample.

    Returns a DataFrame of all out-of-sample predictions with columns:
        - All original columns
        - predicted_log_bfsp, predicted_bfsp
        - predicted_win_prob, predicted_win_prob_norm
        - fold_idx (which fold produced this prediction)

    `only_fold` fits and scores that one fold of the schedule and no other,
    keeping its index: the parallel loop runs each fold as its own job.
    """
    # The recipe, recorded and shared with train_bfsp.py. These used to be two
    # different models: plain L2 here, profit-weighted plus recency decay there.
    cfg = cfg or TrainConfig()
    fold_fits: list = []
    all_oos = []
    released = False

    if train_code:
        from model.race_shape import race_code as _race_code
        is_jumps = _race_code(df).isin(["hurdle", "chase", "nhflat"]).to_numpy()
        if train_code not in ("jumps", "flat"):
            raise ValueError(f"train_code {train_code!r}: jumps or flat")
        code_rows = is_jumps if train_code == "jumps" else ~is_jumps
        log.info("  --train-code %s: fitting on %d of %d rows", train_code, int(code_rows.sum()), len(df))
        if code_rows.sum() < 0.05 * len(df):
            raise ValueError(f"--train-code {train_code}: only {int(code_rows.sum())} rows of that code; "
                             "race_type does not name the code")

    for fold_idx, val_start, val_end, tr_mask, va_mask in evaluated_folds(
            df["race_date"], min_train_days, val_window_days, step_days, cfg,
            eval_from, eval_until, fold_anchor, train_from, partial_last):
        if only_fold is not None and fold_idx != only_fold:
            continue
        if train_code:
            tr_mask = tr_mask & code_rows
        # Copied only for a fold that is fitted: the skipped folds of a
        # development window used to copy the whole history each, for nothing.
        val_df = df[va_mask].copy()

        log.info(
            f"  Fold {fold_idx + 1}: train {int(tr_mask.sum()):,} rows "
            f"(< {val_start.date()}), predict {len(val_df):,} rows "
            f"({val_start.date()} to {val_end.date()})"
        )

        # The fold's rows with only the columns the fit reads, and no name held
        # on them here: fit_bfsp sorts its own copy and lets this one go. With a
        # history from 2018 (50% more rows) the matrix, the fold's rows, their
        # sorted copy and the feature array no longer fit in a runner's memory
        # (iteration 82's first run). The rows and their order are unchanged.
        fit_cols = list(dict.fromkeys(list(feature_cols) + [
            c for c in ("race_date", "race_time", "track", "raceid", "bfsp") if c in df.columns]))
        rows = [df.loc[tr_mask, fit_cols]]
        if feature_fixes.active():
            # BF-1 / MT-1 (1130 switch, off by default): as the trainer under the switch, the codes of the fold's
            # training rows' own vocabulary (what a model fitted on them stores and the card is served with); the
            # fold's scored rows encoded with it, a level the fit never saw as -1, as on the card
            cat_src = [c for c in CATEGORICAL_COLS if c in df.columns]
            lacking = [c for c in CATEGORICAL_COLS if f"{c}_cat" in feature_cols and c not in df.columns]
            if lacking:
                raise ValueError(f"1130 fixes: the fold re-encodes the category codes but the frame lacks {lacking}")
            vocab = categorical_vocab(df.loc[tr_mask, cat_src])
            for col, codes in encode_categoricals(df.loc[tr_mask, cat_src], vocab).items():
                if col in rows[0].columns:
                    rows[0][col] = codes.to_numpy()
            for col, codes in encode_categoricals(val_df, vocab).items():
                if col in val_df.columns:
                    val_df[col] = codes.to_numpy()
        if release_frame and only_fold is not None:
            # One fold is fitted and its rows are copied out (val_df, rows): the matrix itself is not read again.
            # Where the caller handed over its only name on it (main, a loop job), dropping it here frees 5 GB before
            # the fit builds its own copies; with it held, a long fit still went 4.7 GB into swap (run 44715810929).
            del df
            feature_cache.release_memory()
            released = True
        fit = fit_bfsp(rows.pop(), feature_cols, cfg)
        model = fit.booster
        if not fold_fits:
            log.info(
                "    early stopping on the %d days before the fold (%d rows, from %s), "
                "not on the fold being scored",
                cfg.holdout_days, fit.n_holdout,
                pd.Timestamp(fit.holdout_start).date(),
            )
        log.info("    best_iteration %d%s, holdout mae %.4f",
                 fit.best_iteration,
                 "" if fit.early_stopped else " (CAP, not a stop)",
                 fit.holdout_metrics["mae"])
        fold_fits.append(fit)

        # One price, one probability, book = 1 by construction. The quantile
        # calibrator used to overwrite the price here, fitted on the
        # un-normalised column, which left per-race books between 0.16 and 1.85
        # and made `1 / predicted_bfsp` disagree with `predicted_win_prob_norm`
        # by a median 13%. It is a research diagnostic now: `research_lab.py
        # price-cal` fits it against `predicted_bfsp_raw`, which this exports.
        val_df = predict_prices(model, val_df.copy(), feature_cols, race_col="raceid",
                                target=cfg.target, num_iteration=fit.best_iteration,
                                offset=fit.init_offset)
        val_df["fold_idx"] = fold_idx

        all_oos.append(val_df)
        if released:
            break

    if not all_oos:
        log.error("No walk-forward folds produced. Need more data.")
        return pd.DataFrame()

    combined = pd.concat(all_oos, ignore_index=True)
    # Per-fold fit facts travel with the frame rather than in a module global.
    combined.attrs["fold_fits"] = [
        {"best_iteration": f.best_iteration, "early_stopped": f.early_stopped,
         "holdout_mae": f.holdout_metrics["mae"], "n_holdout": f.n_holdout}
        for f in fold_fits
    ]

    # Deduplicate: if a runner appears in multiple folds (overlapping windows),
    # keep the prediction from the latest fold (most training data).
    id_cols = ["race_date", "race_time", "horse_name", "track"]
    available_id = [c for c in id_cols if c in combined.columns]
    if available_id:
        combined = combined.sort_values("fold_idx").drop_duplicates(
            subset=available_id, keep="last"
        )

    log.info(f"\nTotal OOS predictions: {len(combined):,} across {len(all_oos)} folds")
    return combined


# ---------------------------------------------------------------------------
# The figure member (the owner's model brief, Phase 3, 19 Nov 2026)
# ---------------------------------------------------------------------------

#: the figure model's settings: those of the Phase 3 screen that passed (ledger phase3-nbl-target-1119)
FIGURE_PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 500,
                 "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 5, "lambda_l2": 1.0, "seed": 42,
                 "deterministic": True, "force_col_wise": True, "verbose": -1}
FIGURE_ROUNDS = 800


def figure_label(df: pd.DataFrame) -> np.ndarray:
    """Each run's normalised beaten-lengths figure (model/blocks/nbl_rating.py): race-centred pounds beaten over the
    field-size spread s(n), plus GAMMA x class (log prize less the code's median), GAMMA the block's own choice on the
    races before its FIT_UNTIL. Post-race: a label, never a feature. NaN for a run with no margin (a non-finisher)."""
    from model.blocks import nbl_rating as nb
    # The label is read from the results' own columns, so it is built before the frame is cut down to the model's
    # inputs. Iteration 131's first run built it after: with the margins and the prize gone every finisher's figure
    # was missing, every winner's was 0, the member learned 0 and predicted 0.0 for every runner (20 Nov 2026).
    lacking = [c for c in ("placing_numerical", "prize_money", "dist_furlongs") if c not in df.columns]
    if "LB" not in df.columns and "total_dst_bt" not in df.columns:
        lacking.append("LB or total_dst_bt")
    if lacking:
        raise ValueError(f"the figure label reads the results' columns and the frame lacks {lacking}: "
                         "build it before the frame is cut to the model's inputs")
    reads = [c for c in nb.READS if c in df.columns]
    gamma = nb.build(df[reads].copy()).attrs.get("nb_gamma", nb.GAMMA_DEFAULT)
    p = nb.run_parts(df)
    s = nb._s_of(p["n"], nb.spread_by_field(p["rel"], p["n"], p["race"], p["early"]))
    med = {}
    for j in (False, True):
        sel = p["early"] & (p["jumps"] == j)
        med[j] = np.nanmedian(p["prize"][sel]) if sel.any() else np.nanmedian(p["prize"])
    cls = np.nan_to_num(p["prize"] - np.where(p["jumps"], med[True], med[False]), nan=0.0)
    label = p["rel"] / s + gamma * cls
    have = np.isfinite(label)
    beaten = have & (p["rel"] != 0)
    log.info("figure label: GAMMA %s; %d of %d runs with a figure, %d of them not a race's level, sd %.3f",
             gamma, int(have.sum()), len(label), int(beaten.sum()), float(np.nanstd(label)) if have.any() else 0.0)
    if have.mean() < 0.5 or beaten.sum() < 0.5 * have.sum() or not np.nanstd(label) > 0:
        raise ValueError("the figure label is degenerate (too few runs with a margin): nothing to learn")
    return label


def figure_walk_forward(df: pd.DataFrame, feature_cols: list[str], label: np.ndarray, schedule: dict,
                        only_fold: int | None = None) -> pd.DataFrame:
    """The figure member: for each fold of the schedule (the same folds, purge and training window as a price arm),
    LightGBM regression on the figure of the training rows that have one, every validation row priced
    (predicted_figure). No price: a blend ensemble (scripts/research_loop.py) mixes it into a price arm's."""
    out = []
    for fold_idx, val_start, val_end, tr_mask, va_mask in evaluated_folds(df["race_date"], **schedule):
        if only_fold is not None and fold_idx != only_fold:
            continue
        tr = tr_mask & np.isfinite(label)
        log.info("  figure fold %d: train %d runs with a figure (< %s), predict %d rows (%s to %s)",
                 fold_idx, int(tr.sum()), val_start.date(), int(va_mask.sum()), val_start.date(), val_end.date())
        X = df.loc[tr, feature_cols].to_numpy(dtype=np.float32)
        model = lgb.train(FIGURE_PARAMS, lgb.Dataset(X, label[tr], free_raw_data=True), FIGURE_ROUNDS)
        del X
        val = df.loc[va_mask].copy()
        val["predicted_figure"] = model.predict(val[feature_cols].to_numpy(dtype=np.float32))
        if not val["predicted_figure"].std() > 0:
            raise ValueError(f"figure fold {fold_idx}: every prediction is {val['predicted_figure'].iloc[0]!r}")
        val["fold_idx"] = fold_idx
        out.append(val)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------------------
# Accuracy Metrics
# ---------------------------------------------------------------------------

def compute_accuracy(df: pd.DataFrame) -> dict:
    """Compute prediction accuracy metrics."""
    y_true = df["log_bfsp"].values
    y_pred = df["predicted_log_bfsp"].values

    log_mae = mean_absolute_error(y_true, y_pred)
    log_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    log_r2 = r2_score(y_true, y_pred)
    correlation = np.corrcoef(y_true, y_pred)[0, 1]

    bfsp_true = df["bfsp"].values
    bfsp_pred = df["predicted_bfsp"].values
    bfsp_mae = mean_absolute_error(bfsp_true, bfsp_pred)
    ape = np.abs(bfsp_true - bfsp_pred) / np.clip(bfsp_true, 1e-7, None)
    median_ape = np.median(ape) * 100
    mean_ape = np.mean(ape) * 100

    return {
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "log_r2": round(log_r2, 4),
        "correlation": round(correlation, 4),
        "bfsp_mae": round(bfsp_mae, 2),
        "median_ape_pct": round(median_ape, 1),
        "mean_ape_pct": round(mean_ape, 1),
    }


def compute_ranking_metrics(df: pd.DataFrame) -> dict:
    """Evaluate how well the model ranks horses within races."""
    race_col = "raceid"
    if race_col not in df.columns:
        return {}

    df["placing_numerical"] = pd.to_numeric(
        df["placing_numerical"], errors="coerce"
    )
    df["won"] = df["placing_numerical"] == 1

    total_races = 0
    top1_wins = 0
    top2_wins = 0
    top3_wins = 0
    fav_at_shorter_wins = 0  # model favourite that was shorter than market

    for _, race in df.groupby(race_col):
        if race["won"].sum() == 0:
            continue
        total_races += 1

        ranked = race.sort_values("predicted_bfsp")
        if ranked.iloc[0]["won"]:
            top1_wins += 1
        if ranked.head(2)["won"].any():
            top2_wins += 1
        if ranked.head(3)["won"].any():
            top3_wins += 1

        # Model favourite that market underrates
        fav = ranked.iloc[0]
        if (
            fav["won"]
            and pd.notna(fav.get("bfsp"))
            and fav["bfsp"] > fav["predicted_bfsp"]
        ):
            fav_at_shorter_wins += 1

    if total_races == 0:
        return {}

    return {
        "total_races": total_races,
        "top1_win_rate": round(top1_wins / total_races * 100, 1),
        "top2_win_rate": round(top2_wins / total_races * 100, 1),
        "top3_win_rate": round(top3_wins / total_races * 100, 1),
        "fav_overlay_wins": fav_at_shorter_wins,
    }


# ---------------------------------------------------------------------------
# Profitability Simulation
# ---------------------------------------------------------------------------

def simulate_staking(bets: pd.DataFrame) -> dict:
    """Run all 5 staking strategies on overlay bets.

    Returns dict of strategy_name -> summary dict.
    """
    n = len(bets)
    if n == 0:
        return {}

    results = {}

    # 1. Level Stakes (£1 per bet)
    stakes = np.ones(n)
    gross_returns = np.where(bets["won"], bets["bfsp"].values, 0.0)
    net_returns = np.where(
        bets["won"],
        stakes + (gross_returns - stakes) * (1 - BETFAIR_COMMISSION),
        0.0,
    )
    results["Level Stakes"] = _flat_summary(stakes, net_returns, bets)

    # 2. Variant Staking (stake proportional to edge)
    edge = bets["overlay_pct"].values / 100.0
    stakes = np.clip(edge * 10, 0.5, 5.0)
    gross_returns = np.where(bets["won"], bets["bfsp"].values * stakes, 0.0)
    net_returns = np.where(
        bets["won"],
        stakes + (gross_returns - stakes) * (1 - BETFAIR_COMMISSION),
        0.0,
    )
    results["Variant Staking"] = _flat_summary(stakes, net_returns, bets)

    # 3-5. Kelly / Half Kelly / Quarter Kelly
    p = 1.0 / bets["predicted_bfsp"].values
    b = bets["bfsp"].values - 1.0
    kelly_f = np.where(b > 0, (p * b - (1 - p)) / b, 0)
    kelly_f = np.clip(kelly_f, 0, 0.25)

    for label, fraction in [
        ("Kelly", 1.0),
        ("Half Kelly", 0.5),
        ("Quarter Kelly", 0.25),
    ]:
        bankroll = 1000.0
        history = [bankroll]
        total_staked = 0.0
        total_returned = 0.0

        for i in range(n):
            f = kelly_f[i] * fraction
            if f <= 0 or bankroll <= 1.0:
                history.append(bankroll)
                continue

            stake = bankroll * f
            total_staked += stake

            if bets.iloc[i]["won"]:
                gross_profit = stake * (bets.iloc[i]["bfsp"] - 1)
                net_profit = gross_profit * (1 - BETFAIR_COMMISSION)
                bankroll += net_profit
                total_returned += stake + net_profit
            else:
                bankroll -= stake

            history.append(bankroll)

        results[label] = {
            "n_bets": n,
            "total_staked": round(total_staked, 2),
            "total_returned": round(total_returned, 2),
            "profit": round(total_returned - total_staked, 2),
            "roi_pct": round(
                (total_returned - total_staked) / max(total_staked, 1) * 100, 2
            ),
            "win_rate_pct": round(bets["won"].sum() / n * 100, 1),
            "final_bankroll": round(bankroll, 2),
            "growth_pct": round((bankroll - 1000) / 1000 * 100, 1),
            "peak_bankroll": round(max(history), 2),
            "min_bankroll": round(min(history), 2),
            "max_drawdown_pct": round(
                _max_drawdown_pct(history), 1
            ),
        }

    return results


def _flat_summary(stakes, net_returns, bets):
    """Summary for flat/variant staking."""
    n = len(stakes)
    total_staked = stakes.sum()
    total_returned = net_returns.sum()
    profit = total_returned - total_staked

    # Cumulative P&L for drawdown
    cumulative = np.cumsum(net_returns - stakes)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = cumulative - running_max
    max_dd = drawdowns.min()

    return {
        "n_bets": n,
        "total_staked": round(total_staked, 2),
        "total_returned": round(total_returned, 2),
        "profit": round(profit, 2),
        "roi_pct": round(profit / max(total_staked, 1) * 100, 2),
        "win_rate_pct": round(bets["won"].sum() / n * 100, 1),
        "avg_winner_bfsp": round(
            bets.loc[bets["won"], "bfsp"].mean() if bets["won"].any() else 0, 2
        ),
        "max_drawdown": round(max_dd, 2),
    }


def _max_drawdown_pct(history):
    """Maximum drawdown as a percentage of peak."""
    arr = np.array(history)
    peak = np.maximum.accumulate(arr)
    dd_pct = (arr - peak) / np.where(peak > 0, peak, 1) * 100
    return dd_pct.min()


# ---------------------------------------------------------------------------
# Breakdown Analysis
# ---------------------------------------------------------------------------

def breakdown_by_price(bets: pd.DataFrame) -> pd.DataFrame:
    """Level-stakes profitability by predicted price band."""
    bands = [
        (1.0, 3.0, "1-3 (Short)"),
        (3.0, 6.0, "3-6 (Medium)"),
        (6.0, 11.0, "6-11 (Mid)"),
        (11.0, 21.0, "11-21 (Long)"),
        (21.0, 51.0, "21-51 (Big)"),
        (51.0, 1000.0, "51+ (Outsider)"),
    ]
    rows = []
    for lo, hi, label in bands:
        mask = (bets["predicted_bfsp"] >= lo) & (bets["predicted_bfsp"] < hi)
        b = bets[mask]
        if len(b) == 0:
            continue
        n = len(b)
        wins = int(b["won"].sum())
        staked = n
        gross_ret = b.loc[b["won"], "bfsp"].sum()
        net_ret = wins + (gross_ret - wins) * (1 - BETFAIR_COMMISSION) if wins else 0
        profit = net_ret - staked
        rows.append({
            "Price Band": label,
            "Bets": n,
            "Wins": wins,
            "Win%": round(wins / n * 100, 1),
            "P&L": round(profit, 2),
            "ROI%": round(profit / staked * 100, 1),
            "Avg Edge%": round(b["overlay_pct"].mean(), 1),
        })
    return pd.DataFrame(rows)


def breakdown_by_overlay(bets: pd.DataFrame) -> pd.DataFrame:
    """Level-stakes profitability by overlay band."""
    bands = [
        (5, 10, "5-10%"),
        (10, 15, "10-15%"),
        (15, 20, "15-20%"),
        (20, 30, "20-30%"),
        (30, 50, "30-50%"),
        (50, 100, "50-100%"),
        (100, 9999, "100%+"),
    ]
    rows = []
    for lo, hi, label in bands:
        mask = (bets["overlay_pct"] >= lo) & (bets["overlay_pct"] < hi)
        b = bets[mask]
        if len(b) == 0:
            continue
        n = len(b)
        wins = int(b["won"].sum())
        staked = n
        gross_ret = b.loc[b["won"], "bfsp"].sum()
        net_ret = wins + (gross_ret - wins) * (1 - BETFAIR_COMMISSION) if wins else 0
        profit = net_ret - staked
        rows.append({
            "Overlay Band": label,
            "Bets": n,
            "Wins": wins,
            "Win%": round(wins / n * 100, 1),
            "P&L": round(profit, 2),
            "ROI%": round(profit / staked * 100, 1),
            "Avg BFSP": round(b["bfsp"].mean(), 1),
        })
    return pd.DataFrame(rows)


def breakdown_monthly(bets: pd.DataFrame) -> pd.DataFrame:
    """Monthly level-stakes P&L."""
    bets = bets.copy()
    bets["month"] = bets["race_date"].dt.to_period("M")

    rows = []
    for month, g in bets.groupby("month"):
        n = len(g)
        wins = int(g["won"].sum())
        gross_ret = g.loc[g["won"], "bfsp"].sum()
        net_ret = wins + (gross_ret - wins) * (1 - BETFAIR_COMMISSION) if wins else 0
        profit = net_ret - n
        rows.append({
            "Month": str(month),
            "Bets": n,
            "Wins": wins,
            "Win%": round(wins / n * 100, 1),
            "P&L": round(profit, 2),
            "ROI%": round(profit / n * 100, 1),
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        result["Cumulative"] = result["P&L"].cumsum().round(2)
    return result


def breakdown_by_field(
    bets: pd.DataFrame, col: str, label: str
) -> pd.DataFrame:
    """Profitability breakdown by a categorical column."""
    if col not in bets.columns:
        return pd.DataFrame()

    rows = []
    for val, g in bets.groupby(col):
        n = len(g)
        if n < 10:
            continue
        wins = int(g["won"].sum())
        gross_ret = g.loc[g["won"], "bfsp"].sum()
        net_ret = wins + (gross_ret - wins) * (1 - BETFAIR_COMMISSION) if wins else 0
        profit = net_ret - n
        rows.append({
            label: val,
            "Bets": n,
            "Wins": wins,
            "Win%": round(wins / n * 100, 1),
            "P&L": round(profit, 2),
            "ROI%": round(profit / n * 100, 1),
        })

    return pd.DataFrame(rows).sort_values("Bets", ascending=False)


# ---------------------------------------------------------------------------
# Report Printing
# ---------------------------------------------------------------------------

def print_report(
    oos_df: pd.DataFrame,
    accuracy: dict,
    ranking: dict,
    staking: dict,
    price_bd: pd.DataFrame,
    overlay_bd: pd.DataFrame,
    monthly_bd: pd.DataFrame,
    min_overlay: float,
    n_overlays: int,
):
    """Print the full evaluation report."""
    date_min = oos_df["race_date"].min().date()
    date_max = oos_df["race_date"].max().date()
    n_folds = oos_df["fold_idx"].nunique()

    print("\n" + "=" * 78)
    print("  OUT-OF-SAMPLE MODEL EVALUATION")
    print("=" * 78)
    print(f"  Period:            {date_min} to {date_max}")
    print(f"  Walk-forward folds:{n_folds}")
    print(f"  Total predictions: {len(oos_df):,}")
    n_races = oos_df["raceid"].nunique() if "raceid" in oos_df.columns else "?"
    print(f"  Total races:       {n_races:,}")

    # --- Accuracy ---
    print("\n" + "-" * 78)
    print("  PREDICTION ACCURACY (all OOS predictions)")
    print("-" * 78)
    print(f"  Log MAE:           {accuracy['log_mae']}")
    print(f"  Log RMSE:          {accuracy['log_rmse']}")
    print(f"  Log R²:            {accuracy['log_r2']}")
    print(f"  Correlation:       {accuracy['correlation']}")
    print(f"  BFSP MAE:          £{accuracy['bfsp_mae']}")
    print(f"  Median APE:        {accuracy['median_ape_pct']}%")
    print(f"  Mean APE:          {accuracy['mean_ape_pct']}%")

    # --- Ranking ---
    if ranking:
        print("\n" + "-" * 78)
        print("  RANKING ABILITY (per-race)")
        print("-" * 78)
        print(f"  Races evaluated:   {ranking['total_races']:,}")
        print(f"  Top-1 win rate:    {ranking['top1_win_rate']}%")
        print(f"  Top-2 hit rate:    {ranking['top2_win_rate']}%")
        print(f"  Top-3 hit rate:    {ranking['top3_win_rate']}%")
        print(f"  Fav overlay wins:  {ranking['fav_overlay_wins']}")

    # --- Overlay Selection ---
    print("\n" + "-" * 78)
    print(f"  OVERLAY SELECTION (>= {min_overlay}% edge)")
    print("-" * 78)
    print(f"  Qualifying bets:   {n_overlays:,} "
          f"({n_overlays / len(oos_df) * 100:.1f}% of runners)")

    if n_overlays == 0:
        print("  No overlays found.")
        print("=" * 78)
        return

    # --- Staking Strategies ---
    print("\n" + "-" * 78)
    print("  STAKING STRATEGY RESULTS (5% Betfair commission applied)")
    print("-" * 78)

    for name in ["Level Stakes", "Variant Staking"]:
        if name not in staking:
            continue
        r = staking[name]
        print(f"\n  {name}:")
        print(f"    Bets:          {r['n_bets']:,}")
        print(f"    Staked:        £{r['total_staked']:,.2f}")
        print(f"    Returned:      £{r['total_returned']:,.2f}")
        print(f"    Profit:        £{r['profit']:+,.2f}")
        print(f"    ROI:           {r['roi_pct']:+.2f}%")
        print(f"    Win Rate:      {r['win_rate_pct']:.1f}%")
        if "avg_winner_bfsp" in r:
            print(f"    Avg Winner SP: {r['avg_winner_bfsp']:.2f}")
        if "max_drawdown" in r:
            print(f"    Max Drawdown:  £{r['max_drawdown']:,.2f}")

    for name in ["Kelly", "Half Kelly", "Quarter Kelly"]:
        if name not in staking:
            continue
        r = staking[name]
        print(f"\n  {name} (£1,000 start):")
        print(f"    Bets:          {r['n_bets']:,}")
        print(f"    Staked:        £{r['total_staked']:,.2f}")
        print(f"    Profit:        £{r['profit']:+,.2f}")
        print(f"    ROI:           {r['roi_pct']:+.2f}%")
        print(f"    Final Bank:    £{r['final_bankroll']:,.2f}")
        print(f"    Growth:        {r['growth_pct']:+.1f}%")
        print(f"    Peak:          £{r['peak_bankroll']:,.2f}")
        print(f"    Trough:        £{r['min_bankroll']:,.2f}")
        print(f"    Max Drawdown:  {r['max_drawdown_pct']:.1f}%")

    # --- Price Band ---
    if not price_bd.empty:
        print("\n" + "-" * 78)
        print("  PROFITABILITY BY PREDICTED PRICE BAND (Level Stakes, after commission)")
        print("-" * 78)
        print(price_bd.to_string(index=False))

    # --- Overlay Band ---
    if not overlay_bd.empty:
        print("\n" + "-" * 78)
        print("  PROFITABILITY BY OVERLAY BAND (Level Stakes, after commission)")
        print("-" * 78)
        print(overlay_bd.to_string(index=False))

    # --- Monthly ---
    if not monthly_bd.empty:
        print("\n" + "-" * 78)
        print("  MONTHLY P&L (Level Stakes, after commission)")
        print("-" * 78)
        print(monthly_bd.to_string(index=False))
        total_pl = monthly_bd["P&L"].sum()
        total_bets = monthly_bd["Bets"].sum()
        print(f"\n  TOTAL: {total_bets:,} bets, £{total_pl:+,.2f}, "
              f"{total_pl / total_bets * 100:+.1f}% ROI")

    print("\n" + "=" * 78)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _cpu_model() -> str | None:
    """The runner's CPU, recorded with each run: fits on different hardware can
    differ in the last bits, which a replicate check has to be able to see."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


#: the columns the prediction file carries beside the features (main() keeps these and the features, nothing else)
CARRY = ("race_date", "race_time", "track", "horse_name", "raceid", "bfsp", "log_bfsp", "placing_numerical", "won",
         "race_type", "race_code", "surface_type", "going_description", "dist_furlongs", "number_of_runners",
         "race_class")


def float32_plan(args) -> tuple[tuple, set | None]:
    """With --float32: (the engine features to read in single precision straight from the cache, the columns the
    requested blocks read) - or ((), None), which keeps every column in double precision until the cast, as before.

    Every model input is cast to float32 before the fit either way, and the cast gives the same value whenever it is
    made. What must stay double until then is whatever a block computes from: each drop-in block's READS (and those
    of the blocks it reads). So an engine feature no requested block reads is read as float32 from the start, and a
    block's feature no later block reads is stored as float32 as it is built (blocks.attach single_unless). Left in
    double: the columns the prediction file carries and any feature the run drops (neither is cast today), and
    everything when a requested block is not a drop-in block that declares READS (its reads are not known)."""
    from model import blocks as drop_in
    requested = [b.strip() for b in (args.blocks or "").split(",") if b.strip()]
    if any(b not in drop_in.names() for b in requested):
        return (), None
    reads = drop_in.reads_of(requested)
    if reads is None:
        return (), None
    if args.drop_feature_list or args.withhold:
        return (), reads                      # names dropped by file or by block: left to the cast, as before
    prefixes = tuple(p.strip() for p in (args.drop_features or "").split(",") if p.strip())
    keep = reads | set(CARRY)
    if getattr(args, "figure_target", False):
        from model.blocks import nbl_rating as nb
        keep |= set(nb.READS)                 # the figure label is built from these, in double precision
    return tuple(c for c in ALL_FEATURE_COLS if c not in keep and not (prefixes and c.startswith(prefixes))), reads


def main():
    import time
    started = time.time()
    parser = argparse.ArgumentParser(
        description="Out-of-sample model evaluation with walk-forward predictions"
    )
    parser.add_argument("--db", default=DB_PATH, help="Database path")
    parser.add_argument(
        "--start-date", default=None,
        help="Load data from this date (for memory; metrics warmup is automatic)",
    )
    parser.add_argument(
        "--min-train-days", type=int, default=365,
        help="Minimum training window in days (default: 365)",
    )
    parser.add_argument(
        "--val-window", type=int, default=30,
        help="Validation window in days (default: 30)",
    )
    parser.add_argument(
        "--step-days", type=int, default=30,
        help="Step between folds in days (default: 30)",
    )
    parser.add_argument(
        "--min-overlay", type=float, default=5.0,
        help="Minimum overlay %% to trigger a bet (default: 5)",
    )
    parser.add_argument(
        "--max-bfsp", type=float, default=100.0,
        help="Maximum BFSP to consider for betting (default: 100)",
    )
    parser.add_argument(
        "--feature-cache", default=None, metavar="DIR",
        help="Reuse a cached feature matrix in DIR, building and storing it on a "
             "miss. The key covers the feature source files and the database, so "
             "a model-only change reuses it and a feature change rebuilds it",
    )
    parser.add_argument(
        "--drop-features", default=None, metavar="PREFIXES",
        help="Comma-separated name prefixes to withhold from the model. Applies to "
             "the feature list, not the cached matrix, so a variant costs a model "
             "fit and no rebuild — which is how you bisect a suspected leak",
    )
    parser.add_argument(
        "--refresh-cache", action="store_true",
        help="Rebuild the feature matrix even if a cached one matches",
    )
    # --- the training recipe (shared with train_bfsp.py) -------------------
    parser.add_argument(
        "--objective", default="l2", choices=list(OBJECTIVES),
        help="l2 = squared error on the target, every runner weighted equally "
             "(default). profit_weighted weights by 1/sqrt(BFSP) and penalises "
             "under-prediction 1.5x, which tells the model most of the field "
             "does not matter",
    )
    parser.add_argument(
        "--float32", action="store_true",
        help="Store the model's input columns and fit in single precision: half the memory of the "
             "fold's copies (a history from 2018 needs it). Compare only with float32 fits",
    )
    parser.add_argument(
        "--decay-rate", type=float, default=0.0,
        help="Exponential recency weight exp(-rate*days/365); 0 disables it "
             "(default). 1.0 gives a three-year-old race 5%% of today's weight",
    )
    parser.add_argument(
        "--share-weight", type=float, default=0.0,
        help="Weight each training row by its share of its race's Betfair SP book to this "
             "power, normalised to a mean of 1; 0 disables it (default). 1 counts a runner "
             "for its share of the race, as race_xent does",
    )
    parser.add_argument(
        "--target", default=TrainConfig.target, choices=list(TARGETS),
        help=f"logit_norm_prob (default: logit of the race-normalised "
             f"probability), log_bfsp (the log price), demeaned_log "
             f"(within-race differences only) or race_xent (the within-race "
             f"probabilities by their cross-entropy against the Betfair SP book)",
    )
    parser.add_argument(
        "--holdout-days", type=int, default=60,
        help="Days at the end of the training window used for early stopping. "
             "Stopping on the scored fold picks the iteration count with "
             "knowledge of the test set",
    )
    parser.add_argument("--purge-days", type=int, default=30,
                        help="Drop training rows within N days of the fold")
    parser.add_argument("--embargo-days", type=int, default=0,
                        help="Drop the fold's first N days")
    parser.add_argument("--refit", action="store_true",
                        help="Refit on the full training window at the chosen "
                             "iteration count (what the published model does)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--recipe", default="served", choices=list(RECIPES),
        help="served: the recipe the 06:00 model is trained with (default). quick: the "
             "screening recipe (model/bfsp_model.py QUICK_PARAMS), about seven times "
             "faster a fit, for ranking feature blocks; confirm on served before promoting",
    )
    parser.add_argument(
        "--num-boost-round", type=int, default=None,
        help="Boosting rounds cap per fit (early stopping on the holdout still applies). "
             "Default: the recipe's (served 3000, quick 1000). The served recipe's fits "
             "stop at or near 3000, the cap, not converged",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=None,
        help="LightGBM learning rate (default: the recipe's; served 0.03, quick 0.1)",
    )
    parser.add_argument(
        "--param", action="append", default=None, metavar="KEY=VALUE",
        help="Any other LightGBM setting on top of the recipe, e.g. --param num_leaves=255 "
             "--param min_child_samples=20 (repeatable; a recipe iteration)",
    )
    parser.add_argument(
        "--fold", type=int, default=None, metavar="K",
        help="Fit and score only the K-th scored fold of the schedule (0-based, after "
             "--eval-from/--eval-until), keeping its index. The parallel research loop "
             "runs each fold as its own job; the predictions are the serial run's",
    )
    parser.add_argument(
        "--list-folds", default=None, metavar="FILE",
        help="Write the scored folds (index, window, row counts) to FILE as JSON and "
             "stop. Reads only the dates from a cached matrix",
    )
    parser.add_argument("--native-categoricals", action="store_true",
                        help="Declare the _cat columns to LightGBM as categorical "
                             "rather than letting it split them as ordered integers")
    parser.add_argument(
        "--eval-from", default=None, metavar="DATE",
        help="Skip folds whose validation window starts before DATE. Shortens a "
             "run without changing the feature matrix, so variants share a cache",
    )
    parser.add_argument(
        "--tag", default=None,
        help="Name this variant; outputs become *_<tag>.csv / *_<tag>.json",
    )
    parser.add_argument(
        "--drop-feature-list", default=None, metavar="FILE",
        help="Withhold the exact feature names listed in FILE (one per line). "
             "--drop-features matches prefixes; this matches names",
    )
    parser.add_argument(
        "--allow-missing-features", action="store_true",
        help="Proceed when the feature build did not produce every expected "
             "column, dropping them. Without this the run stops: training on a "
             "missing feature as NaN reports a feature count the model never saw",
    )
    parser.add_argument(
        "--build-cache-only", action="store_true",
        help="Build (or reuse) the feature matrix and stop, without fitting a "
             "single fold. Lets a caller persist the cache the moment the "
             "expensive half is done, instead of at the end of a run that may "
             "never reach its end",
    )
    parser.add_argument(
        "--fold-anchor", default=None, metavar="DATE",
        help="Anchor the walk-forward schedule at DATE instead of the first row's date, so a "
             "matrix from an earlier --start-date scores the same folds as a later one",
    )
    parser.add_argument(
        "--figure-target", action="store_true",
        help="Fit the normalised beaten-lengths figure (model/blocks/nbl_rating.py) instead of the price: a figure "
             "member for the research loop's blend ensemble; writes predicted_figure, no price",
    )
    parser.add_argument(
        "--train-code", default=None, choices=["jumps", "flat"],
        help="Fit each fold on this code's rows only (jumps: hurdles, chases, bumpers; flat: turf and "
             "all-weather); every validation row is still priced",
    )
    parser.add_argument(
        "--train-from", default=None, metavar="DATE",
        help="Train each fold only on rows on or after DATE; the features still see the whole "
             "history from --start-date",
    )
    parser.add_argument(
        "--eval-until", default=None, metavar="DATE",
        help="Score only validation windows before DATE (exclusive). With "
             "--eval-from, a development window that never reads the holdout",
    )
    parser.add_argument(
        "--partial-last-fold", action="store_true",
        help="With --eval-until: also score the last fold whose window runs past the data (the newest weeks), "
             "up to --eval-until. Off by default, so every earlier run's folds stand",
    )
    parser.add_argument(
        "--blocks", default="",
        help="Blocks to add to the served features: shape_draw and shape_form (built "
             "by the engine, not served: model/bfsp_features.py RESEARCH_BLOCKS), "
             "intent_unsafe (the four intent features the 06:00 card cannot know), ae "
             "(model/ae_features.py, pre-off entities), or any drop-in block in "
             "model/blocks (computed on the cached matrix, no rebuild). Intent, freshness "
             "and the form windows are served; see --withhold",
    )
    parser.add_argument(
        "--withhold", default="", metavar="BLOCKS",
        help="Production blocks to fit the model without, by exact feature name: "
             "shape_draw, intent, freshness, form_windows (model/bfsp_features.py "
             "PRODUCTION_BLOCKS). "
             "Measures what a block adds to the served model on the same matrix and folds",
    )
    parser.add_argument(
        "--output-csv", default=None,
        help="Save all OOS predictions to CSV",
    )
    parser.add_argument(
        "--output-json", default=None,
        help="Save evaluation summary to JSON",
    )
    args = parser.parse_args()

    if not os.path.exists(args.db):
        log.error(f"Database not found: {args.db}")
        sys.exit(1)

    # The recipe. Built before the data, so the fold plan can use its purge.
    recipe_params, recipe_rounds = RECIPES[args.recipe]
    params = {**DEFAULT_PARAMS, **recipe_params, **parse_param_overrides(args.param)}
    if args.learning_rate:
        params["learning_rate"] = args.learning_rate
    cfg = TrainConfig(
        objective=args.objective,
        decay_rate=args.decay_rate,
        share_weight=args.share_weight,
        target=args.target,
        holdout_days=args.holdout_days,
        purge_days=args.purge_days,
        embargo_days=args.embargo_days,
        refit_on_full=args.refit,
        seed=args.seed,
        native_categoricals=args.native_categoricals,
        num_boost_round=args.num_boost_round or recipe_rounds,
        params=params,
        float32=args.float32,
    )
    schedule = dict(min_train_days=args.min_train_days, val_window_days=args.val_window,
                    step_days=args.step_days, cfg=cfg, eval_from=args.eval_from,
                    eval_until=args.eval_until, fold_anchor=args.fold_anchor,
                    train_from=args.train_from, partial_last=args.partial_last_fold)

    if args.list_folds:
        # Only the dates are needed, and a cached matrix gives them without the
        # other seven hundred columns.
        dates = None
        if args.feature_cache and not args.refresh_cache:
            hit = feature_cache.load(args.feature_cache,
                                     feature_cache.cache_key(args.db, args.start_date),
                                     columns=["race_date"])
            dates = hit[0]["race_date"] if hit else None
        if dates is None:
            dates = build_feature_frame(args.db, args.start_date)["race_date"]
        plan = fold_plan(dates, **schedule)
        with open(args.list_folds, "w") as f:
            json.dump(plan, f, indent=2)
        log.info("%d scored folds: %s", len(plan),
                 ", ".join(f"{p['fold']}: {p['val_start']}..{p['val_end']} ({p['n_val']:,})" for p in plan))
        return

    # Build the feature matrix, or reload it from cache.
    #
    # This is the hours-long half of the job and it is identical every time the
    # feature code is unchanged, so an experiment that only alters the model
    # should not pay for it. See model/feature_cache.py for how staleness is
    # prevented.
    early32, block_reads = float32_plan(args) if args.float32 else ((), None)
    df, cache_info = feature_cache.build_or_load(
        lambda: build_feature_frame(args.db, args.start_date), args.db, start_date=args.start_date,
        cache_dir=args.feature_cache, refresh=args.refresh_cache, float32=early32,
    )
    if early32 and cache_info.get("cached"):
        log.info("float32: %d engine features no block reads were read in single precision", len(early32))
    if cache_info.get("cached"):
        log.info("  reused a cached feature matrix built at %s", cache_info.get("built_at", "?"))

    if args.build_cache_only:
        # The feature build is hours and the fold loop is not. Splitting them
        # means a job that dies in the fold loop — a timeout, a runner loss —
        # does not also throw away the build, because the caller has already
        # stored it. Without this the cache is only written when the whole run
        # succeeds, which is exactly the run that did not need it.
        log.info(
            "Feature matrix ready: %d rows x %d columns (%s). Stopping before the folds.",
            len(df), len(df.columns),
            "from cache" if cache_info.get("cached") else "freshly built",
        )
        return

    # Determine available features
    prefixes = tuple(p.strip() for p in (args.drop_features or "").split(",") if p.strip())
    names = ()
    if args.drop_feature_list:
        # one name per line; '#' starts a comment
        names = tuple(
            n for line in open(args.drop_feature_list)
            for n in line.split("#", 1)[0].split() if n.strip()
        )
    # By name, not by prefix: pred_epf is a prefix of the older pred_epf_norm.
    standard_blocks = PRODUCTION_BLOCKS
    for block in [b.strip() for b in (args.withhold or "").split(",") if b.strip()]:
        if block not in standard_blocks:
            raise SystemExit(f"unknown production block {block!r} ({', '.join(standard_blocks)})")
        names += tuple(standard_blocks[block])
        log.info("withholding production block %s: %d features", block, len(standard_blocks[block]))

    extra: list[str] = []
    for block in [b.strip() for b in (args.blocks or "").split(",") if b.strip()]:
        if block in ("shape", "drawcurve"):
            # Built by the metrics engine on every row; rebuilt here they would be
            # computed on the priced rows alone and replace the engine's values.
            raise SystemExit(f"{block!r} is built by the metrics engine now: shape_draw adds "
                             "the built shape and draw columns")
        elif block in PRODUCTION_BLOCKS and block not in RESEARCH_BLOCKS:
            raise SystemExit(f"{block!r} is served: its features are in the production list "
                             "already, and --withhold measures what it adds")
        elif block in RESEARCH_BLOCKS or block == "intent_unsafe":
            cols = list(RESEARCH_BLOCKS[block]) if block in RESEARCH_BLOCKS else list(INTENT_CARD_UNSAFE)
            absent = [c for c in cols if c not in df.columns]
            if absent:
                raise SystemExit(f"{block}: {len(absent)} columns not in the matrix ({absent[:3]}...); "
                                 "the engine builds them -- refresh the feature cache")
        elif block == "ae":
            # how the market has priced each trainer, jockey, sire and horse on earlier
            # days; the pre-off entities only, since the forecast's target is today's price
            from model.ae_features import PRE_OFF_ENTITIES, add_ae_features
            df, cols = add_ae_features(df, entities=PRE_OFF_ENTITIES)
        elif block in drop_in_blocks():
            # a drop-in block (model/blocks): computed here on the cached matrix, so
            # adding or changing one costs its own seconds, not a rebuild
            from model import blocks as drop_in
            import time as _t
            t0 = _t.time()
            df, cols = drop_in.attach(df, [block], single_unless=block_reads)
            log.info("block %s built on the cached matrix in %.0fs", block, _t.time() - t0)
        else:
            raise SystemExit(f"unknown block {block!r} ({', '.join(RESEARCH_BLOCKS)}, intent_unsafe, ae, "
                             f"or a drop-in block: {', '.join(drop_in_blocks()) or 'none'})")
        log.info("block %s: %d features", block, len(cols))
        extra += cols

    wanted = list(dict.fromkeys(list(ALL_FEATURE_COLS) + extra))
    feature_cols_full = resolve_feature_columns(
        df, wanted, drop_prefixes=prefixes, drop_names=names,
        strict=not args.allow_missing_features, log=log,
    )
    missing_features = [c for c in wanted if c not in df.columns]

    # the figure member's label, from the results' own columns, before they are cast or cut away
    figure = figure_label(df) if args.figure_target else None

    if args.float32:
        # The model's float64 inputs to single precision now, before the folds copy
        # them: the matrix itself halves too.
        cast = [c for c in feature_cols_full if df[c].dtype == np.float64]
        df = df.astype({c: np.float32 for c in cast}, copy=False)
        feature_cache.release_memory()
        log.info("float32: %d of %d model inputs cast to single precision now (the others were held so already)",
                 len(cast), len(feature_cols_full))

    if prefixes or names:
        dropped = [c for c in wanted if c in df.columns and c not in set(feature_cols_full)]
        log.info("Withholding %d features (%s%s)", len(dropped),
                 f"prefixes {list(prefixes)}" if prefixes else "",
                 f" {len(names)} names" if names else "")
        for c in sorted(dropped)[:20]:
            log.info("    - %s", c)
        if len(dropped) > 20:
            log.info("    ... and %d more", len(dropped) - 20)

    # Built, but built empty: a block that ran and produced nothing is as
    # useless as one that did not run, and just as silent.
    empty = all_nan_columns(df, feature_cols_full)
    if empty:
        log.warning("%d feature columns are entirely NaN across the whole frame: %s",
                    len(empty), ", ".join(empty[:20]))

    log.info(f"  {len(feature_cols_full)} features, {len(missing_features)} missing, "
             f"{len(df):,} valid rows")

    # Ensure raceid exists
    if "raceid" not in df.columns:
        df["raceid"] = (
            df["race_date"].dt.strftime("%Y-%m-%d")
            + "_" + df["track"].astype(str)
            + "_" + df["race_time"].astype(str)
        )

    # Walk-forward predictions
    log.info("\nRunning walk-forward out-of-sample evaluation...")
    log.info("Training recipe: %s, objective=%s target=%s decay=%.2f holdout=%dd "
             "purge=%dd embargo=%dd refit=%s seed=%d rounds<=%d lr=%.3f%s",
             args.recipe, cfg.objective, cfg.target, cfg.decay_rate, cfg.holdout_days,
             cfg.purge_days, cfg.embargo_days, cfg.refit_on_full, cfg.seed,
             cfg.num_boost_round, cfg.params["learning_rate"],
             "" if args.fold is None else f", fold {args.fold} only")

    # Only what the folds and the report read: the features, the race keys, the
    # price and result, and the race metadata the prediction file carries. Every
    # other column of the matrix is carried into each fold's copies for nothing
    # (a history from 2018 did not fit in a runner's memory with them).
    carry = list(CARRY) + (list(CATEGORICAL_COLS) if feature_fixes.active() else [])   # MT-1: the folds re-encode
    df = df[list(dict.fromkeys(list(feature_cols_full) + [c for c in carry if c in df.columns]))]
    feature_cache.release_memory()

    if args.figure_target:
        oos = figure_walk_forward(df, feature_cols_full, figure, schedule, only_fold=args.fold)
        if oos.empty:
            log.error("No out-of-sample predictions generated.")
            sys.exit(1)
        tag = args.tag
        if args.output_csv:
            stem, dot, ext = args.output_csv.rpartition(".")
            path = f"{stem}_{tag}{dot}{ext}" if (tag and dot) else args.output_csv
            cols = [c for c in ("race_date", "race_time", "track", "horse_name", "predicted_figure", "bfsp",
                                "placing_numerical", "fold_idx", "race_type", "race_code", "surface_type",
                                "number_of_runners") if c in oos.columns]
            oos[cols].to_csv(path, index=False)
            log.info("Saved the figure member's predictions to %s", path)
        if args.output_json:
            stem, dot, ext = args.output_json.rpartition(".")
            path = f"{stem}_{tag}{dot}{ext}" if (tag and dot) else args.output_json
            with open(path, "w") as f:
                json.dump({"kind": "figure", "n_predictions": len(oos), "n_folds": int(oos["fold_idx"].nunique()),
                           "n_features_used": len(feature_cols_full), "fold": args.fold, "tag": tag,
                           "figure_params": FIGURE_PARAMS, "figure_rounds": FIGURE_ROUNDS,
                           "elapsed_seconds": round(time.time() - started, 1), "cpu": _cpu_model(), "cpu_count": os.cpu_count(),
                           "missing_features": missing_features}, f, indent=2, default=str)
        return

    frames = [df]
    del df                      # one name on the matrix, handed over: a one-fold run frees it before its fit
    oos = walk_forward_predict(frames.pop(), feature_cols_full, cfg=cfg, only_fold=args.fold,
                               train_code=args.train_code, release_frame=args.fold is not None,
                               **{k: v for k, v in schedule.items() if k != "cfg"})

    if oos.empty:
        log.error("No out-of-sample predictions generated.")
        sys.exit(1)

    # Determine winners
    oos["placing_numerical"] = pd.to_numeric(
        oos["placing_numerical"], errors="coerce"
    )
    oos["won"] = oos["placing_numerical"] == 1

    # Overlay calculation
    oos["overlay_pct"] = (
        (oos["bfsp"] - oos["predicted_bfsp"]) / oos["predicted_bfsp"] * 100
    )

    # =====================================================================
    # Accuracy on ALL predictions
    # =====================================================================
    accuracy = compute_accuracy(oos)
    ranking = compute_ranking_metrics(oos.copy())

    # =====================================================================
    # Profitability on overlay bets
    # =====================================================================
    bettable = oos[oos["bfsp"] <= args.max_bfsp].copy()
    overlays = bettable[bettable["overlay_pct"] >= args.min_overlay].copy()

    # Sort chronologically for Kelly simulation
    overlays = overlays.sort_values(["race_date", "race_time"]).reset_index(
        drop=True
    )

    staking = simulate_staking(overlays)
    price_bd = breakdown_by_price(overlays) if len(overlays) > 0 else pd.DataFrame()
    overlay_bd = breakdown_by_overlay(overlays) if len(overlays) > 0 else pd.DataFrame()
    monthly_bd = breakdown_monthly(overlays) if len(overlays) > 0 else pd.DataFrame()

    # Print report
    print_report(
        oos, accuracy, ranking, staking,
        price_bd, overlay_bd, monthly_bd,
        args.min_overlay, len(overlays),
    )

    # Save outputs
    def _tagged(path):
        if not path or not args.tag:
            return path
        stem, dot, ext = path.rpartition(".")
        return f"{stem}_{args.tag}{dot}{ext}" if dot else f"{path}_{args.tag}"

    if args.output_csv:
        out_cols = [
            "race_date", "race_time", "track", "horse_name",
            "predicted_bfsp", "bfsp", "overlay_pct",
            "predicted_win_prob_norm", "placing_numerical", "won",
            "fold_idx",
            # The booster's own output, before the race book is normalised.
            # Exported so `research_lab.py price-cal` can fit the calibrator
            # against the raw price instead of against already-normalised
            # output -- the previous report compared calibrated with calibrated.
            "predicted_bfsp_raw",
            # Race metadata for downstream profitability analysis
            "race_type", "race_code", "surface_type", "going_description",
            "dist_furlongs", "number_of_runners", "race_class",
        ]
        avail = [c for c in out_cols if c in oos.columns]
        out_csv = _tagged(args.output_csv)
        oos[avail].to_csv(out_csv, index=False)
        log.info(f"Saved OOS predictions to {out_csv}")

    if args.output_json:
        summary = {
            "period": {
                "start": str(oos["race_date"].min().date()),
                "end": str(oos["race_date"].max().date()),
            },
            "n_predictions": len(oos),
            "n_folds": int(oos["fold_idx"].nunique()),
            "n_features_used": len(feature_cols_full),
            "train_config": cfg.describe(),
            "recipe": args.recipe,
            "fold": args.fold,
            "history": {"start_date": args.start_date, "fold_anchor": args.fold_anchor,
                        "train_from": args.train_from},
            "elapsed_seconds": round(time.time() - started, 1),
            "cpu": _cpu_model(), "cpu_count": os.cpu_count(),
            "fold_fits": oos.attrs.get("fold_fits", []),
            "folds_early_stopped": sum(
                1 for f in oos.attrs.get("fold_fits", []) if f["early_stopped"]
            ),
            "tag": args.tag,
            "missing_features": missing_features,
            "accuracy": accuracy,
            "ranking": ranking,
            "min_overlay_pct": args.min_overlay,
            "n_overlay_bets": len(overlays),
            "staking": staking,
        }
        out_json = _tagged(args.output_json)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        log.info(f"Saved summary to {out_json}")


if __name__ == "__main__":
    main()
