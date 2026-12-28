"""The US form block: ten columns a runner, from its earlier HRN runs (us/form_history.py). Fixed before any outcome
of the registered read (ledger us-benter-hrnform-1205) is loaded.

Point-in-time rule: a feature for a race on day D reads only results dated strictly before D (the US racing day,
the date of the HRN page). It is held by construction, not by a shift: a horse's runs are looked up by a search for
the first run dated D or later, and everything before that index is its history; the trainer's and jockey's records
come from model.lagsafe (imported, never edited), which steps back a whole day.

``raw`` gives each card runner its history figures; ``block`` turns them into the ten columns within a race:

  spd_last_z    HRN's speed figure of its most recent earlier run that carries one, as a z score within the race
                over the runners that have one; 0 for a runner without one
  spd_best3_z   the best figure of its last three earlier runs, the same way
  spd_none      1 when no earlier run held carries a figure (a first-time starter, or never placed: HRN prints a
                figure for the placed only)
  days_since    log of the days since its last run, less the race's mean over the runners with a run; 0 without one
  runs          log(1 + its earlier runs held). 0 is a runner with no earlier run in the archive
  fin_last      its last finishing position as a share of that field (us.form_history fin_share), less the race's
                mean; 0 without a run
  surf_switch   1 when today's surface and its last run's are both printed and differ
  dist_switch   1 when today's distance and its last run's are both printed and differ by a furlong or more
  tr_wr, jk_wr  log of the trainer's and the jockey's win rate over every earlier day held, shrunk towards PRIOR_WIN
                with the weight of PRIOR_K runs (model.shrinkage.shrunk_mean)

The window is the archive: every result from its first day (6 Feb 2026) to the day before the race. It grows with
the date, so 'no earlier run' is a stronger statement in November than in May; the read reports coverage by fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from us import config
from us.form_history import KEY

#: the block, in the order the logit reads it. Ten columns; a change is a ledger amendment before the read.
COLUMNS = ("spd_last_z", "spd_best3_z", "spd_none", "days_since", "runs", "fin_last", "surf_switch", "dist_switch",
           "tr_wr", "jk_wr")
RAW = ("n_runs", "spd_last", "spd_best3", "days", "fin_last_raw", "last_surface", "last_distance_m",
       "tr_wins", "tr_runs", "jk_wins", "jk_runs")
#: the shrinkage of a trainer's or jockey's win rate: one win in eight (a field of eight), the weight of 20 runs.
#: Constants, set before any result of the read: no rate is estimated on the sample.
PRIOR_WIN = 0.125
PRIOR_K = 20.0
_BIG = 1_000_000


def _day(s) -> np.ndarray:
    return (pd.to_datetime(pd.Series(s).astype(str)) - pd.Timestamp("1970-01-01")).dt.days.to_numpy()


def _connection(runners: pd.DataFrame, hist: pd.DataFrame, who: str) -> tuple[np.ndarray, np.ndarray]:
    """Wins and runs of each card runner's trainer or jockey on earlier DAYS (model.lagsafe, LAG_UNIT 'day'). The
    card rows are stacked under the history with no result of their own, so a card row reads only what was run on
    days before its own."""
    from model import lagsafe
    if lagsafe.LAG_UNIT != "day":
        raise AssertionError("model.lagsafe must lag by day: a trainer's record cannot hold the day's own races")
    h = pd.DataFrame({"who": hist[who].to_numpy(), "race_date": hist["race_date"].astype(str).to_numpy(),
                      "raceid": (hist["slug"].astype(str) + "|" + hist["race_date"].astype(str) + "|"
                                 + hist["race"].astype(str)).to_numpy(),
                      "won": hist["won"].astype(float).to_numpy()})
    c = pd.DataFrame({"who": runners[who].fillna("").to_numpy(), "race_date": runners["race_date"].astype(str).to_numpy(),
                      "raceid": (runners["slug"].astype(str) + "|" + runners["race_date"].astype(str) + "|"
                                 + runners["race"].astype(str)).to_numpy(),
                      "won": np.nan})
    both = pd.concat([h[h["who"] != ""], c], ignore_index=True)
    wins = lagsafe.race_lagged_expanding_sum(both, "who", "won").to_numpy()[-len(c):] if len(c) else np.array([])
    runs = lagsafe.race_lagged_expanding_count(both, "who", "won").to_numpy()[-len(c):] if len(c) else np.array([])
    known = (c["who"] != "").to_numpy()
    return np.where(known, np.nan_to_num(wins), 0.0), np.where(known, np.nan_to_num(runs), 0.0)


def raw(runners: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """``runners`` (us.form_history.today: one row a card runner, with today's surface and distance) with the RAW
    columns from ``hist`` (us.form_history.history). Each runner reads only history rows dated before its race."""
    out = runners.reset_index(drop=True).copy()
    h = hist.sort_values(["horse_norm", "race_date", "slug", "race"], kind="mergesort")
    h = h.drop_duplicates(["horse_norm", "race_date"])            # one run a name a day: a same-day row is never read
    names = pd.Index(pd.concat([h["horse_norm"], out["horse_norm"]]).unique()).sort_values()
    hk = names.get_indexer(h["horse_norm"]).astype(np.int64) * _BIG + _day(h["race_date"])
    order = np.argsort(hk, kind="mergesort")
    hk, h = hk[order], h.iloc[order]
    speed = h["speed"].to_numpy(float)
    # the most recent figure up to and including each run of the horse
    last_fig = pd.Series(speed).groupby(names.get_indexer(h["horse_norm"])).ffill().to_numpy()
    hday, fin = _day(h["race_date"]), h["fin_share"].to_numpy(float)
    surf, dist = h["surface"].to_numpy(object), h["distance_m"].to_numpy(float)

    code = names.get_indexer(out["horse_norm"]).astype(np.int64)
    cday = _day(out["race_date"])
    start = np.searchsorted(hk, code * _BIG, "left")
    pos = np.searchsorted(hk, code * _BIG + cday, "left")         # the first run dated D or later: never read
    n = pos - start
    has = n > 0
    i1 = np.where(has, pos - 1, 0)

    def take(a, idx, ok, fill=np.nan):
        if not len(a):
            return np.full(len(idx), fill, dtype=a.dtype if a.dtype == object else float)
        return np.where(ok, a[idx], fill)

    out["n_runs"] = n.astype(float)
    out["spd_last"] = take(last_fig, i1, has)
    lag = [take(speed, np.where(n >= k, pos - k, 0), n >= k) for k in (1, 2, 3)]
    best = np.fmax.reduce(np.stack(lag, 1), axis=1) if len(out) else np.array([])   # NaN when all three are
    out["spd_best3"] = best
    out["days"] = np.where(has, cday - take(hday.astype(float), i1, has, 0.0), np.nan)
    out["fin_last_raw"] = take(fin, i1, has)
    out["last_surface"] = take(surf, i1, has, None)
    out["last_distance_m"] = take(dist, i1, has)
    for who, p in (("trainer", "tr"), ("jockey", "jk")):
        out[f"{p}_wins"], out[f"{p}_runs"] = _connection(out, hist, who)
    return out


def _z(x: pd.Series, g) -> pd.Series:
    m, s = x.groupby(g).transform("mean"), x.groupby(g).transform("std", ddof=0)
    return ((x - m) / s.where(s > 0)).fillna(0.0)


def _centred(x: pd.Series, g) -> pd.Series:
    return (x - x.groupby(g).transform("mean")).fillna(0.0)


def block(d: pd.DataFrame, by) -> pd.DataFrame:
    """``d`` (raw()'s rows) with the ten COLUMNS, each race being the rows that share ``by`` (the HRN race key for a
    card, the Betfair market for the read: the z scores are then over the runners with a BSP). Every column is a
    number on every row."""
    from model.shrinkage import shrunk_mean
    out = d.copy()
    g = [out[c] for c in ([by] if isinstance(by, str) else list(by))]
    out["spd_last_z"] = _z(out["spd_last"].astype(float), g)
    out["spd_best3_z"] = _z(out["spd_best3"].astype(float), g)
    out["spd_none"] = out["spd_last"].isna().astype(float)
    out["days_since"] = _centred(np.log(out["days"].astype(float).clip(lower=1.0)), g)
    out["runs"] = np.log1p(out["n_runs"].astype(float))
    out["fin_last"] = _centred(out["fin_last_raw"].astype(float), g)
    s0, s1 = out["surface"], out["last_surface"]
    out["surf_switch"] = (s0.notna() & s1.notna() & (s0.astype(object) != s1.astype(object))).astype(float)
    gap = (pd.to_numeric(out["distance_m"], errors="coerce") - out["last_distance_m"].astype(float)).abs()
    out["dist_switch"] = (gap >= config.FURLONG_M - 0.5).astype(float)       # NaN (either unread) compares False
    out["tr_wr"] = np.log(shrunk_mean(out["tr_wins"], out["tr_runs"], PRIOR_WIN, PRIOR_K))
    out["jk_wr"] = np.log(shrunk_mean(out["jk_wins"], out["jk_runs"], PRIOR_WIN, PRIOR_K))
    bad = [c for c in COLUMNS if not np.isfinite(out[c].to_numpy(float)).all()]
    if bad:
        raise AssertionError(f"a block column is not a number on every runner: {bad}")
    return out


def coverage(d: pd.DataFrame) -> dict:
    """What the raw columns hold, counted (no price, no result)."""
    n = len(d)
    share = lambda m: round(float(m.mean()), 4) if n else None      # noqa: E731
    return {"runners": int(n),
            "share_with_an_earlier_run": share(d["n_runs"] > 0),
            "share_with_a_last_figure": share(d["spd_last"].notna()),
            "share_with_a_figure_in_the_last_3": share(d["spd_best3"].notna()),
            "share_today_surface_printed": share(d["surface"].notna()),
            "share_today_distance_printed": share(pd.to_numeric(d["distance_m"], errors="coerce").notna()),
            "share_last_surface_known": share(d["last_surface"].notna()),
            "share_trainer_with_an_earlier_run": share(d["tr_runs"] > 0),
            "share_jockey_with_an_earlier_run": share(d["jk_runs"] > 0),
            "median_earlier_runs": float(d["n_runs"].median()) if n else None,
            "median_trainer_runs": float(d["tr_runs"].median()) if n else None,
            "median_jockey_runs": float(d["jk_runs"].median()) if n else None}
