"""The US_Data feature block: ten point-in-time columns a runner, from US_Data rows dated strictly before its day.

The owner, 8 Dec 2026: "use this data where we can trust it and use it." The cleaned table is us/us_data.py's
(sources/us/us_data/clean.parquet); its trust rules decide which wins, positions and prices are read. Registered as
us-usdata-block-1208 in reports/research_ledger.jsonl before any read, and read only through us/block_batch.py.

THE JOIN. A target runner (sources/us/bsp_targets.parquet: meeting_date, horse_norm, market_id, selection_id) is
found in US_Data by its normalised name (betfair_prices.normalise_horse, both sides) among rows dated strictly before
its meeting date D. US_Data carries no track and no race number, so the name is the whole key. A name used by more
than one horse is split by birth year in US_Data (horse_id = name + BirthYear); a target takes the horse_id of the
most recent earlier row under its name. The same-day row is never read for a feature: it is counted in the report
only (the join rate, and the agreement of US_Data's trusted win with Betfair's result).

THE COLUMNS (linear-safe: every runner of a race inside the valid window has all ten, so the Benter read keeps it):

  ud_runs       log(1 + runs held before D)
  ud_wins       log(1 + trusted wins before D)                      (won == 1; a win in an untrusted race is not one)
  ud_wr         trusted wins over runs with a trusted result, shrunk to us.form_features.PRIOR_WIN with the weight of
                PRIOR_K runs (model.shrinkage.shrunk_mean); the prior itself with none
  ud_days       log(1 + days since the last run held), 0 with none
  ud_debut      1 when no run is held before D
  ud_odds3      mean odds_prob over the last three runs held (those with one), 0 with none
  ud_purse_chg  log(purse of the last run / purse of the run before it), 0 with fewer than two runs: the class move
                INTO the last run. Today's purse is on the same-day row, which is never read
  ud_tr_ae      the trainer's sum of (won - p_norm) over rows dated D-365 to D-1 with both known, shrunk to 0 with the
                weight of AE_K runs; the trainer is the one on the horse's last run held (today's is on the same-day
                row)
  ud_jk_ae      the same for the jockey of the horse's last run held
  ud_sire_ae    the sire's (won - p_norm) over every earlier row that was one of its runner's first EARLY_RUNS runs
                held, shrunk to 0 with AE_K; set only for a runner with 1 or 2 earlier runs held (a debut runner has no
                earlier row, so no sire from this file), 0 otherwise. Crop-safe: only rows dated before D, so no result
                of a crop-mate on or after D

THE VALID WINDOW: D from a year after US_Data's first day (a year of history behind every feature) to the day after
its last (2026-07-17 for the file of 8 Dec 2026). Outside it the ten columns are NaN. After the file's last day the
history stops while the horses kept running elsewhere: days since and the records go stale, so those rows are NaN
and counted as stale in the report, never filled.

    python -m us.blocks_usdata --clean s3 --targets s3 --store --out out/       # us-data-ingest.yml
    python -m us.blocks_usdata --clean out/clean.parquet --targets t.parquet --out out/ --leak-days 2025-03-14
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from us.form_features import PRIOR_K, PRIOR_WIN

log = logging.getLogger(__name__)

BLOCK_KEY = "us/us_data/block_usdata.parquet"
REPORT_KEY = "us/us_data/block_usdata_report.json"
COLS = ["ud_runs", "ud_wins", "ud_wr", "ud_days", "ud_debut", "ud_odds3", "ud_purse_chg", "ud_tr_ae", "ud_jk_ae",
        "ud_sire_ae"]
KEYS = ["market_id", "selection_id"]
#: the weight, in runs, that shrinks a trainer's, jockey's or sire's A-E to 0 (fixed before any read)
AE_K = 50.0
#: the trailing window of the trainer and jockey A-E, days
AE_DAYS = 365
#: a sire's "early" runs: a runner's first three runs held
EARLY_RUNS = 3
#: a year of history before the first valid day
WARMUP_DAYS = 365


def _dt(s) -> pd.Series:
    return pd.to_datetime(pd.Series(s), format="%Y-%m-%d")


def history(clean: pd.DataFrame) -> pd.DataFrame:
    """One row a run, with the horse's state AFTER that run (cumulative over its own runs up to and including it)."""
    h = clean[["date", "race_key", "horse_norm", "birth_year", "trainer", "jockey", "sire", "won", "odds_prob",
               "p_norm", "purse_usd"]].copy()
    h["dt"] = _dt(h["date"]).to_numpy()
    h["horse_id"] = h["horse_norm"] + "|" + h["birth_year"].astype("string").fillna("na")
    h = h.sort_values(["horse_id", "dt", "race_key"], kind="mergesort").reset_index(drop=True)
    g = h.groupby("horse_id", sort=False)
    h["idx"] = g.cumcount()
    h["cum_runs"] = h["idx"] + 1
    h["cum_wins"] = (h["won"] == 1).astype(int).groupby(h["horse_id"]).cumsum()
    h["cum_known"] = h["won"].notna().astype(int).groupby(h["horse_id"]).cumsum()
    o = pd.concat([h["odds_prob"], g["odds_prob"].shift(1), g["odds_prob"].shift(2)], axis=1)
    h["odds3"] = o.mean(axis=1, skipna=True)
    prev = g["purse_usd"].shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h["purse_chg"] = np.log(h["purse_usd"] / prev)
    h.loc[~np.isfinite(h["purse_chg"]), "purse_chg"] = np.nan
    return h


def _cum_by(rows: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per ``by`` and day: the running sums of (won - p_norm) and of rows, over rows with both known."""
    r = rows[rows["won"].notna() & rows["p_norm"].notna() & rows[by].notna()]
    a = (r.assign(ae=r["won"] - r["p_norm"], n=1).groupby([by, "dt"], sort=True)[["ae", "n"]].sum().reset_index())
    a[["cum_ae", "cum_n"]] = a.groupby(by)[["ae", "n"]].cumsum()
    return a[[by, "dt", "cum_ae", "cum_n"]].sort_values("dt", kind="mergesort")


def _asof(left: pd.DataFrame, on: str, right: pd.DataFrame, by: str, cols: list[str]) -> pd.DataFrame:
    """Each left row: ``cols`` of the right's latest row for its ``by`` dated STRICTLY before left[on]."""
    lf = left[["_i", on, by]].dropna(subset=[by]).sort_values(on, kind="mergesort")
    if lf.empty or right.empty:
        return pd.DataFrame(np.nan, index=left["_i"], columns=cols)
    m = pd.merge_asof(lf, right.rename(columns={"dt": on}), on=on, by=by, direction="backward",
                      allow_exact_matches=False)
    return m.set_index("_i")[cols].reindex(left["_i"])


def features(clean: pd.DataFrame, targets: pd.DataFrame, date_col: str = "meeting_date",
             name_col: str = "horse_norm") -> pd.DataFrame:
    """The ten columns for each target row (same index and order as ``targets``), from ``clean`` rows dated strictly
    before the row's date. Also returns ud_held (an earlier run held) and ud_valid (inside the valid window)."""
    from model.shrinkage import shrunk_mean
    h = history(clean)
    first, last = h["dt"].min(), h["dt"].max()
    valid_from, valid_to = first + pd.Timedelta(days=WARMUP_DAYS), last + pd.Timedelta(days=1)
    t = pd.DataFrame({"_i": np.arange(len(targets)), "D": _dt(targets[date_col]).to_numpy(),
                      "horse_norm": targets[name_col].astype(str).to_numpy().astype(object)})
    horse = _asof(t, "D", h[["dt", "horse_norm", "cum_runs", "cum_wins", "cum_known", "odds3", "purse_chg",
                             "trainer", "jockey", "sire"]].assign(last_dt=h["dt"]).sort_values("dt", kind="mergesort"),
                  "horse_norm", ["cum_runs", "cum_wins", "cum_known", "odds3", "purse_chg", "trainer", "jockey",
                                 "sire", "last_dt"])
    t = t.join(horse.reset_index(drop=True))
    held = t["cum_runs"].notna()
    out = pd.DataFrame(index=t.index)
    runs = t["cum_runs"].fillna(0).astype(float)
    out["ud_runs"] = np.log1p(runs)
    out["ud_wins"] = np.log1p(t["cum_wins"].fillna(0).astype(float))
    out["ud_wr"] = shrunk_mean(t["cum_wins"].fillna(0), t["cum_known"].fillna(0), PRIOR_WIN, PRIOR_K)
    days = (t["D"] - t["last_dt"]).dt.days
    out["ud_days"] = np.log1p(days.fillna(0).astype(float))
    out["ud_debut"] = (~held).astype(float)
    out["ud_odds3"] = t["odds3"].fillna(0).astype(float)
    out["ud_purse_chg"] = t["purse_chg"].fillna(0).astype(float)

    t["D_lo"] = t["D"] - pd.Timedelta(days=AE_DAYS)
    for who, col in (("trainer", "ud_tr_ae"), ("jockey", "ud_jk_ae")):
        cum = _cum_by(h, who)
        hi = _asof(t, "D", cum, who, ["cum_ae", "cum_n"]).reset_index(drop=True)
        lo = _asof(t, "D_lo", cum, who, ["cum_ae", "cum_n"]).reset_index(drop=True)
        ae = hi["cum_ae"].fillna(0) - lo["cum_ae"].fillna(0)
        n = hi["cum_n"].fillna(0) - lo["cum_n"].fillna(0)
        out[col] = shrunk_mean(ae, n, 0.0, AE_K)
    early = h[h["idx"] < EARLY_RUNS]
    cum = _cum_by(early, "sire")
    s = _asof(t, "D", cum, "sire", ["cum_ae", "cum_n"]).reset_index(drop=True)
    sire_ae = shrunk_mean(s["cum_ae"].fillna(0), s["cum_n"].fillna(0), 0.0, AE_K)
    out["ud_sire_ae"] = np.where(held & (runs < EARLY_RUNS), sire_ae, 0.0)

    valid = (t["D"] >= valid_from) & (t["D"] <= valid_to)
    out.loc[~valid, COLS] = np.nan
    out["ud_held"] = held.astype(bool)
    out["ud_valid"] = valid.astype(bool)
    out["ud_stale_days"] = (t["D"] - valid_to).dt.days.clip(lower=0)
    out.index = targets.index
    return out[COLS + ["ud_held", "ud_valid", "ud_stale_days"]]


def join_report(clean: pd.DataFrame, targets: pd.DataFrame, feats: pd.DataFrame, date_col: str = "meeting_date",
                name_col: str = "horse_norm") -> dict:
    """Counts only. The same-day match (target day and name found in US_Data that day, and on the day before and
    after as the date check), the earlier run held, staleness, and US_Data's trusted win against the target's result
    where both are known. The same-day rows enter this report and no feature."""
    day = clean[["date", "horse_norm", "won"]].drop_duplicates(["date", "horse_norm"])
    keyset = set(zip(day["date"], day["horse_norm"]))
    D = _dt(targets[date_col])
    names = targets[name_col].astype(str).to_numpy()
    rep: dict = {"rows": len(targets)}
    hit = {}
    for lab, off in (("same_day", 0), ("day_before", -1), ("day_after", 1)):
        ds = (D + pd.Timedelta(days=off)).dt.strftime("%Y-%m-%d").to_numpy()
        hit[lab] = np.array([(a, b) in keyset for a, b in zip(ds, names)], dtype=bool)
        rep[f"match_{lab}"] = int(hit[lab].sum())
    # a name found the day before and not on the day: US_Data may date that race a day early, and then its own result
    # would sit in the history of D. Counted, not removed (the leak bound of the join)
    rep["match_day_before_not_same_day"] = int((hit["day_before"] & ~hit["same_day"]).sum())
    tk = pd.DataFrame({"date": D.dt.strftime("%Y-%m-%d").to_numpy(), "horse_norm": names,
                       "year": D.dt.year.to_numpy(), "held": feats["ud_held"].to_numpy(),
                       "valid": feats["ud_valid"].to_numpy(), "stale": (feats["ud_stale_days"] > 0).to_numpy()})
    if "won" in targets.columns:
        tk["won_target"] = pd.to_numeric(targets["won"], errors="coerce").to_numpy()
    m = tk.merge(day.rename(columns={"won": "won_usd"}), on=["date", "horse_norm"], how="left", indicator=True)
    tk["same_day"] = (m["_merge"] == "both").to_numpy()
    rep["duplicate_day_name_in_targets"] = int(tk.duplicated(["date", "horse_norm"]).sum())
    rep["date_range"] = [str(D.min().date()), str(D.max().date())] if len(D) else None
    rep["usdata_date_range"] = [clean["date"].min(), clean["date"].max()]
    rep["valid_rows"] = int(tk["valid"].sum())
    rep["stale_rows"] = int(tk["stale"].sum())
    rep["before_warmup_rows"] = int((~tk["valid"] & ~tk["stale"]).sum())
    rep["held_rows_in_valid"] = int((tk["held"] & tk["valid"]).sum())
    rep["block_nulls_in_valid"] = {c: int(feats.loc[feats["ud_valid"], c].isna().sum()) for c in COLS}
    by = tk.groupby("year").agg(rows=("held", "size"), same_day=("same_day", "sum"), held=("held", "sum"),
                                valid=("valid", "sum"), stale=("stale", "sum"))
    rep["by_year"] = {str(y): {"rows": int(r.rows), "same_day_match": _share(r.same_day, r.rows),
                               "earlier_run_held": _share(r.held, r.rows), "valid": int(r.valid),
                               "stale": int(r.stale)} for y, r in by.iterrows()}
    if "won_target" in tk.columns:
        both = m["won_usd"].notna() & pd.Series(tk["won_target"]).isin([0, 1]).to_numpy()
        agree = (m.loc[both, "won_usd"].to_numpy() == tk.loc[both.to_numpy(), "won_target"].to_numpy())
        rep["trusted_win_vs_target"] = {"rows_both_known": int(both.sum()), "agree": int(agree.sum()),
                                        "share": _share(agree.sum(), both.sum())}
    return rep


def _share(a, b):
    return round(float(a) / float(b), 4) if b else None


def leak_check(clean: pd.DataFrame, targets: pd.DataFrame, days: list[str], date_col: str = "meeting_date",
               name_col: str = "horse_norm", seed: int = 11) -> dict:
    """For each day X: every US_Data row dated on or after X is scrambled (results dealt again, odds and purses
    redrawn, trainers and jockeys swapped, one row in five removed) and the targets dated X are built again. The
    features of X must not move at all; those of the later targets should (the check is not vacuous)."""
    rng = np.random.default_rng(seed)
    base = features(clean, targets, date_col, name_col)
    out = {}
    D = targets[date_col].astype(str)
    for x in days:
        c = clean.copy()
        c["purse_usd"] = c["purse_usd"].astype(float)
        late = c["date"] >= x
        n = int(late.sum())
        c.loc[late, "won"] = rng.permutation(c.loc[late, "won"].to_numpy())
        c.loc[late, "odds_prob"] = rng.uniform(0.01, 0.9, n)
        c.loc[late, "p_norm"] = rng.uniform(0.01, 0.9, n)
        c.loc[late, "purse_usd"] = rng.uniform(1e3, 1e6, n)
        c.loc[late, "trainer"] = rng.permutation(c.loc[late, "trainer"].to_numpy())
        c.loc[late, "jockey"] = rng.permutation(c.loc[late, "jockey"].to_numpy())
        keep = ~late | (rng.random(len(c)) >= 0.2)
        c = c[keep]
        new = features(c, targets, date_col, name_col)
        on = (D == x).to_numpy()
        after = (D > x).to_numpy()
        diff = ~np.isclose(base[COLS].to_numpy(float), new[COLS].to_numpy(float), equal_nan=True).all(axis=1)
        out[x] = {"rows_on_day": int(on.sum()), "moved_on_day": int((diff & on).sum()),
                  "rows_after": int(after.sum()), "moved_after": int((diff & after).sum()),
                  "usdata_rows_scrambled": n}
    out["pass"] = all(v["moved_on_day"] == 0 for k, v in out.items() if k != "pass")
    return out


def _load(arg: str, key: str) -> pd.DataFrame:
    if arg == "s3":
        from sources.common import Store
        d = Store().get_parquet(key)
        if d is None:
            raise SystemExit(f"no data found: sources/{key} is not in the store")
        return d
    return pd.read_parquet(arg)


def main(argv=None) -> int:
    from us import config
    from us.us_data import CLEAN_KEY
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clean", default="s3", help=f"'s3' (sources/{CLEAN_KEY}) or a local parquet")
    ap.add_argument("--targets", default="s3", help=f"'s3' (sources/{config.TARGETS_KEY}) or a local parquet")
    ap.add_argument("--out", default="", help="a local folder for block_usdata.parquet and its report")
    ap.add_argument("--store", action="store_true", help=f"write sources/{BLOCK_KEY} and sources/{REPORT_KEY}")
    ap.add_argument("--leak-days", default="", help="comma-separated YYYY-MM-DD days for the scramble check")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    clean = _load(a.clean, CLEAN_KEY)
    t = _load(a.targets, config.TARGETS_KEY)
    f = features(clean, t)
    rep = {"tag": "us-usdata-block-1208", "columns": COLS, "join": join_report(clean, t, f),
           "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if a.leak_days:
        rep["leak_check"] = leak_check(clean, t, [x.strip() for x in a.leak_days.split(",") if x.strip()])
    keep = [k for k in KEYS if k in t.columns]
    block = pd.concat([t[keep + ["meeting_date", "horse_norm"]].reset_index(drop=True), f.reset_index(drop=True)],
                      axis=1)
    if keep == KEYS:
        rep["duplicate_keys"] = int(block.duplicated(KEYS).sum())
    text = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        block.to_parquet(Path(a.out) / "block_usdata.parquet", index=False)
        (Path(a.out) / "block_usdata_report.json").write_text(text)
    if a.store:
        from sources.common import Store
        s = Store()
        s.put_parquet(BLOCK_KEY, block)
        s.put(REPORT_KEY, text.encode())
    print(text)
    return 0 if rep.get("leak_check", {}).get("pass", True) else 1


if __name__ == "__main__":
    sys.exit(main())
