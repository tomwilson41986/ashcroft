"""The Tom US Model bet early: how would it have done taking the last traded price before the off against its own
BSP forecast? (The owner, 9 Dec 2026: "how would our Tom US model if we had been betting it? Look at available
prices vs our BFSP prediction". Ledger us-tom-earlyprice-1209.)

The UK method, by import and unedited (us/model.py's "early trade", model/clv.py): forecast the BSP, back early where
the early price is longer than the forecast, lay where it is shorter, and measure the closing-line value, the profit
at the taken price after commission, and the trade (take early, hedge at the BSP).

INPUTS, read-only:
  - the Tom US Model's walk-forward prices, sources/us/tom_model/1209/tom_oos.parquet (us/tom_model.py, run
    48313733267): every row priced by members, weights and calibrator fitted on earlier folds only. Nothing is refit
    here. Only rows with scored = true (the warm-up fold is not scored);
  - the Betfair Historic BASIC tables, sources/betfair_historic/horse_racing_win_<year>.parquet (us/latebook.py's
    build, by import): the last traded price standing 60 and 15 minutes before the scheduled off, the BSP and the
    result; and the BASIC bundle itself (stream_marks: latebook's bundle pass at this module's marks), which gives
    each price's age at T-60 and T-15 and both the price and its age at T-10, T-8, T-5 and T-2 (the owner, 9 Dec
    2026: "look at straight backs using our model too. 10 mins out, 8 mins out, 5 mins out, 2 mins out.");
  - pp_vol from sources/us/bsp_targets.parquet (us/data.py), for the liquidity table only. pp_vol is the whole
    pre-play volume, so it is never a price or a filter, only a description.

THE FORECAST: the forecast BSP is 1 / p_tom_blind, as stored (p_tom_blind is already normalised within the race over
the runners the Tom model priced). Fixed before the read; no renormalisation over the joined book.

THE RULES (RULES below; backs at 6 marks x 3 thresholds, lays at T-60 and T-15 x 3 thresholds = 24 trials; amended
from 36 before any read, the owner 9 Dec 2026: "backs only at 10, 8, 5, 2"): at mark m in {T-60, T-15, T-10, T-8, T-5,
T-2} and threshold t in {10%, 20%, 30%}, with o the mark's last traded price and f the forecast BSP:
  back GBP1 at o where o > (1 + t) x f (the straight back);
  lay at o where o < (1 - t) x f, BACKER-STAKED: the backer's stake is GBP1, so the liability is o - 1 (us/settle.py's
  convention and us/model.early_trade's).
Beside them, descriptive and not a rule: the race's top-rated runner (highest p_tom_blind) backed at each mark.
A price is takeable only if it lies in 1.01-1000 and last changed no more than latebook.FRESH_MIN (5) minutes before
the mark (us/latebook.py's age rule, the stricter of the two: us/model.py's M1 early read had no age rule). A price of
unknown age (the bundle pass did not give the very price the table holds) is not takeable.

A LAST TRADED PRICE IS NOT PROOF THAT A STAKE COULD HAVE BEEN MATCHED. BASIC holds no volume and no offer, and the
price sits on whichever side of the spread the last trade hit. The pp_vol table shows how thin these markets were.
A pass is a candidate for paper trading, never a bet. Nothing here reaches Betfair.

THE FOLLOW-UP (DESIGNS[TAG2], ledger us-tom-earlyprice-2-1210; the owner, 9 Dec 2026: "how about if we back horses at
a certain time point, but only if the price is over a certain % threshold vs. our model price", and 10 Dec 2026: "what
about 5% above"): the same sample, forecast, takeable rule and pass rule; backs only, GBP1, at T-60, T-30 and T-15, where
o > (1 + t) x f for t in {5, 10, 20, 30, 40, 50, 75, 100%}: 3 x 8 = 24 rules, Holm across these 24. T-30 is not in the
parsed tables, so its price and age come from the bundle pass, as T-10 to T-2 do. Commission at the confirmed 2%
(us.config.COMMISSION_US) on market net, with each rule's ROI at the earlier 5% shown beside it (descriptive). The
T-60 and T-15 backs at 10, 20 and 30% were already read at 5% in us-tom-earlyprice-1209: re-reading them at 2% is not
a fresh test. us-tom-earlyprice-1209 keeps its registered 5% (COMMISSION below, frozen), so its spec still matches.

    python -m us.tom_early --read --tag us-tom-earlyprice-1209 --bundle s3 --store-prefix us/tom_early/1209 --out out/
    python -m us.tom_early --read --tag us-tom-earlyprice-2-1210 --bundle s3 --store-prefix us/tom_early/1210 --out out/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from us import config, latebook, settle

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / "reports" / "research_ledger.jsonl"
TAG = "us-tom-earlyprice-1209"
OOS_KEY = "us/tom_model/1209/tom_oos.parquet"
STORE_PREFIX = "us/tom_early/1209"
KEYS = ["market_id", "selection_id"]
FORECAST = "p_tom_blind"
#: the marks traded, in minutes before the scheduled off. T-60 and T-15 are in the parsed tables (their age from the
#: bundle, kept only where the bundle gives the very price the table holds, latebook's rule); T-10, T-8, T-5 and T-2
#: (the owner, 9 Dec 2026: "look at straight backs using our model too. 10 mins out, 8 mins out, 5 mins out, 2 mins
#: out.") are not in the tables, so their price and its age come from the bundle pass itself (bundle_marks). T-30 is
#: the follow-up's (us-tom-earlyprice-2-1210), also from the bundle pass. The pass reads every mark here at once.
MARK_MIN = {"t_60": 60, "t_30": 30, "t_15": 15, "t_10": 10, "t_8": 8, "t_5": 5, "t_2": 2}
ALL_MARKS = tuple(MARK_MIN)
#: us-tom-earlyprice-1209's marks, as registered
MARKS = ("t_60", "t_15", "t_10", "t_8", "t_5", "t_2")
TABLE_MARKS = ("t_60", "t_15")
LIVE_BETS_GLOB = "bets_2026-12-*.csv"
THRESHOLDS = (0.10, 0.20, 0.30)
SIDES = ("back", "lay")
#: the owner, 9 Dec 2026: "run it, backs only at 10, 8, 5, 2": lays only at the table marks (amendment before any read)
LAY_MARKS = ("t_60", "t_15")
PRICE_MIN, PRICE_MAX = 1.01, 1000.0
FRESH_MIN = latebook.FRESH_MIN
#: us-tom-earlyprice-1209's rate, FROZEN at the 5% it was registered and read at (ledger: "commission": 0.05 in its
#: spec and result), so its spec and guard still match the ledger after the 2% was confirmed on 10 Dec 2026
COMMISSION = config.COMMISSION_US_UNCONFIRMED
#: the 90% interval; a one-sided bootstrap p at (1 - CI) / 2 is the same bar, and Holm is run at that family level
CI = 0.90
HOLM_ALPHA = (1.0 - CI) / 2.0
BOOT_N, BOOT_SEED = 1000, 7
LIQUIDITY_GBP = (500.0, 2000.0)
MIN_TRACK_BETS = 200
NONE = "no data found"

RULES = [{"rule": f"{m}_{side}_t{int(round(t * 100)):02d}", "mark": m, "threshold": t, "side": side}
         for m in MARKS for t in THRESHOLDS for side in SIDES if side == "back" or m in LAY_MARKS]
#: what the registration fixes; the read refuses to run if the ledger's spec differs
SPEC = {"marks": list(MARKS), "thresholds": list(THRESHOLDS), "sides": list(SIDES), "lay_marks": list(LAY_MARKS), "n_rules": len(RULES),
        "forecast": f"1 / {FORECAST}, as stored", "lay_sizing": "backer-staked GBP1 (liability = price - 1)",
        "price_range": [PRICE_MIN, PRICE_MAX], "fresh_min": FRESH_MIN, "commission": COMMISSION,
        "ci": CI, "holm_alpha_one_sided": HOLM_ALPHA, "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "unit": "markets"},
        "liquidity_gbp": list(LIQUIDITY_GBP),
        "mark_sources": {"t_60": "parsed table", "t_15": "parsed table", "t_10": "bundle pass", "t_8": "bundle pass",
                         "t_5": "bundle pass", "t_2": "bundle pass"},
        "descriptive_not_rules": ["top_rated: back GBP1 the runner with the highest p_tom_blind in the race at each mark, "
                                  "whatever the price, where its price is takeable"]}

# ------------------------------------------------------------------- the follow-up: us-tom-earlyprice-2-1210
TAG2 = "us-tom-earlyprice-2-1210"
STORE_PREFIX2 = "us/tom_early/1210"
MARKS2 = ("t_60", "t_30", "t_15")
#: the owner, 9 Dec 2026 ("only if the price is over a certain % threshold vs. our model price") and 10 Dec 2026
#: ("what about 5% above")
THRESHOLDS2 = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00)
#: the confirmed rate (us.config.COMMISSION_US, run 48525682868)
COMMISSION2 = config.COMMISSION_US
RULES2 = [{"rule": f"{m}_back_t{int(round(t * 100)):02d}", "mark": m, "threshold": t, "side": "back"}
          for m in MARKS2 for t in THRESHOLDS2]
#: the follow-up's rules already read at 5% in us-tom-earlyprice-1209 (its T-60 and T-15 backs at 10, 20 and 30%)
ALREADY_READ2 = [r["rule"] for r in RULES2 if r["mark"] in MARKS and r["threshold"] in THRESHOLDS]
SPEC2 = {"marks": list(MARKS2), "thresholds": list(THRESHOLDS2), "sides": ["back"], "lay_marks": [],
         "n_rules": len(RULES2), "stake_gbp": 1, "forecast": f"1 / {FORECAST}, as stored",
         "sample": f"sources/{OOS_KEY} scored rows joined to the BASIC WIN tables, the overlap of their dates "
                   "(Jul 2024 - Oct 2026 expected), as us-tom-earlyprice-1209",
         "price_range": [PRICE_MIN, PRICE_MAX], "fresh_min": FRESH_MIN, "skip_races_with_a_non_runner_trading": True,
         "commission": COMMISSION2, "commission_charged_on": "market net (us/settle.py)",
         "ci": CI, "holm_alpha_one_sided": HOLM_ALPHA, "holm_family": len(RULES2),
         "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "unit": "markets"},
         "liquidity_gbp": list(LIQUIDITY_GBP),
         "mark_sources": {"t_60": "parsed table", "t_30": "bundle pass", "t_15": "parsed table"},
         "already_read_at_5pct_in_us-tom-earlyprice-1209": ALREADY_READ2,
         "descriptive_not_rules": ["top_rated: back GBP1 the runner with the highest p_tom_blind in the race at each mark, "
                                   "whatever the price, where its price is takeable",
                                   "by year, by taken-price band, by track (200 or more bets), liquidity shares",
                                   "each rule's ROI at the taken price at 5% (the earlier unconfirmed rate) beside the 2%"]}

#: every registered design this module reads, by tag: its marks, rules, spec, rate and the rates shown beside it
DESIGNS = {
    TAG: {"tag": TAG, "marks": MARKS, "rules": RULES, "spec": SPEC, "commission": COMMISSION, "shown_rates": (),
          "store_prefix": STORE_PREFIX},
    TAG2: {"tag": TAG2, "marks": MARKS2, "rules": RULES2, "spec": SPEC2, "commission": COMMISSION2,
           "shown_rates": tuple(config.COMMISSIONS_SHOWN), "store_prefix": STORE_PREFIX2},
}


def _r(x, n: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ------------------------------------------------------------------------------------------------------- the sample

def bundle_marks(item: tuple[str, bytes]) -> list[dict] | None:
    """One stream file -> a row for each runner of each US WIN market in it, at every mark of MARK_MIN: the last
    traded price standing before the mark and how many minutes before the mark it last changed. us/latebook.py's
    marks_of_file, with this module's marks: a mark the market reached already in play has no price."""
    import bz2
    name, raw = item
    try:
        text = bz2.decompress(raw) if raw[:3] == b"BZh" else raw
        if not latebook.WIN_RE.search(text) or not latebook.US_RE.search(text):
            return []
        state: dict[str, dict] = {}
        for line in text.splitlines():
            if not line.strip():
                continue
            msg = json.loads(line)
            pt = msg.get("pt", 0) / 1000.0
            for mc in msg.get("mc") or []:
                mid = mc.get("id")
                if mid is None:
                    continue
                st = state.setdefault(mid, {"defn": {}, "hist": {}, "inplay": None})
                d = mc.get("marketDefinition")
                if d:
                    st["defn"] = d
                    if d.get("inPlay") and st["inplay"] is None:
                        st["inplay"] = pt
                for rc in mc.get("rc") or []:
                    if "ltp" in rc:
                        st["hist"].setdefault(int(rc["id"]), []).append((pt, float(rc["ltp"])))
        rows = []
        for mid, st in state.items():
            d = st["defn"]
            if d.get("marketType") != "WIN" or d.get("countryCode") not in config.COUNTRIES or not d.get("marketTime"):
                continue
            off = datetime.fromisoformat(d["marketTime"].replace("Z", "+00:00")).timestamp()
            for r in d.get("runners") or []:
                sid = int(r["id"])
                hist = st["hist"].get(sid, [])
                row = {"market_id": mid, "selection_id": sid}
                for k, minutes in MARK_MIN.items():
                    mark = off - minutes * 60
                    before = [(t, p) for t, p in hist if t < mark]
                    if not before or (st["inplay"] is not None and st["inplay"] < mark):
                        row[f"seen_{k}"], row[f"age_{k}_min"] = None, None
                    else:
                        t, p = before[-1]
                        row[f"seen_{k}"], row[f"age_{k}_min"] = p, round((mark - t) / 60.0, 2)
                rows.append(row)
        return rows
    except Exception:
        return None


def stream_marks(path: str, chunk: int = 4000) -> tuple[pd.DataFrame, dict]:
    """bundle_marks over every stream file in the tar (us/latebook.stream_bundle's stream, this module's marks)."""
    import tarfile
    from concurrent.futures import ProcessPoolExecutor
    rep = {"files": 0, "unreadable": 0, "rows": 0}
    frames, batch = [], []

    def members():
        try:
            with tarfile.open(path, mode="r|*") as t:
                for m in t:
                    if m.isfile() and m.name.endswith(".bz2") and "PaxHeaders" not in m.name:
                        yield m.name, t.extractfile(m).read()
        except (tarfile.ReadError, EOFError) as exc:
            rep["truncated"] = str(exc)

    with ProcessPoolExecutor() as pool:
        def flush():
            for rows in pool.map(bundle_marks, batch, chunksize=64):
                if rows is None:
                    rep["unreadable"] += 1
                elif rows:
                    frames.append(pd.DataFrame(rows))
                    rep["rows"] += len(rows)
        for item in members():
            batch.append(item)
            rep["files"] += 1
            if len(batch) >= chunk:
                flush()
                batch = []
        if batch:
            flush()
    cols = KEYS + [f"{p}_{k}{s}" for k in ALL_MARKS for p, s in (("seen", ""), ("age", "_min"))]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    df = df.drop_duplicates(KEYS, keep="last")
    rep["runners"], rep["markets"] = int(len(df)), int(df["market_id"].nunique())
    return df, rep


def attach_marks(rows: pd.DataFrame, hist: pd.DataFrame, ages: pd.DataFrame | None) -> tuple[pd.DataFrame, dict, dict]:
    """latebook.build's runner rows with every mark's price and age. T-60 and T-15: the table's price, its age kept
    only where the bundle gives that very price. The bundle-only marks: the bundle's price and age. Also, per mark,
    the markets where a runner that did not run was trading at the mark (struck)."""
    r = rows.drop(columns=[c for c in rows if c.startswith("age_") or c.startswith("seen_")], errors="ignore")
    cols = KEYS + [f"{p}_{k}{s}" for k in ALL_MARKS for p, s in (("seen", ""), ("age", "_min"))]
    a = ages.copy() if ages is not None and len(ages) else pd.DataFrame(columns=cols)
    a = a.reindex(columns=list(dict.fromkeys(list(a.columns) + cols)))      # a mark the pass did not give: no price
    a["market_id"] = latebook._market_int(a["market_id"])
    a["selection_id"] = pd.to_numeric(a["selection_id"], errors="coerce").astype("Int64")
    a = a.drop_duplicates(KEYS, keep="last")
    r = r.merge(a.assign(_in_pass=True), on=KEYS, how="left", validate="one_to_one")
    rep: dict = {"runners": int(len(r)), "runners_in_the_bundle_pass": int(r["_in_pass"].eq(True).sum())}
    r = r.drop(columns="_in_pass")
    for k in ALL_MARKS:
        seen, age = pd.to_numeric(r[f"seen_{k}"], errors="coerce"), pd.to_numeric(r[f"age_{k}_min"], errors="coerce")
        if k in TABLE_MARKS:
            p = pd.to_numeric(r[f"ltp_{k}"], errors="coerce")
            same = (p > 1) & ((seen - p).abs() < 1e-9)
            r[f"age_{k}_min"] = age.where(same)
            rep[k] = {"source": "parsed table, age from the bundle", "prices": int((p > 1).sum()),
                      "bundle_agrees": int(same.sum())}
        else:
            r[f"ltp_{k}"], r[f"age_{k}_min"] = seen, age
            rep[k] = {"source": "bundle pass", "prices": int((seen > 1).sum())}
    # non-runners trading at the mark: tables for T-60 and T-15, the bundle for the rest
    h = hist.copy()
    h["mi"] = latebook._market_int(h["market_id"])
    h["si"] = pd.to_numeric(h["selection_id"], errors="coerce").astype("Int64")
    nr = h[~h["runner_status"].isin(latebook.RAN)]
    nr = nr.merge(a.rename(columns={"market_id": "mi", "selection_id": "si"}), on=["mi", "si"], how="left")
    struck = {}
    for k in ALL_MARKS:
        p = pd.to_numeric(nr[f"ltp_{k}"] if k in TABLE_MARKS else nr[f"seen_{k}"], errors="coerce")
        struck[k] = set(nr.loc[p > 1, "mi"].dropna().astype(int))
    return r, rep, struck


def join(oos: pd.DataFrame, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """tom_oos's scored rows joined to latebook.build's runner rows on market and selection, inside the overlap of
    their dates. Every row out is counted with its reason."""
    o = oos.copy()
    rep: dict = {"tom_oos_rows": int(len(o)), "tom_oos_races": int(o["market_id"].nunique())}
    scored = o["scored"].astype(bool)
    rep["dropped_not_scored_warm_up_fold"] = int((~scored).sum())
    o = o[scored].copy()
    o["market_id"], o["selection_id"] = latebook._market_int(o["market_id"]), o["selection_id"].astype("Int64")
    o["meeting_date"] = pd.to_datetime(o["meeting_date"]).dt.strftime("%Y-%m-%d")
    dup = o.duplicated(KEYS)
    rep["dropped_duplicate_market_selection"] = int(dup.sum())
    o = o[~dup]
    bad = ~(pd.to_numeric(o[FORECAST], errors="coerce") > 0)
    rep["dropped_no_forecast"] = int(bad.sum())
    o = o[~bad]
    rep["scored_rows"] = int(len(o))
    rep["scored_dates"] = [str(o["meeting_date"].min()), str(o["meeting_date"].max())] if len(o) else None
    rep["basic_runner_rows"] = int(len(rows))
    rep["basic_dates"] = [str(rows["date"].min()), str(rows["date"].max())] if len(rows) else None
    if o.empty or rows.empty:
        rep["joined_rows"] = 0
        return o.iloc[0:0], rep
    lo, hi = max(rep["scored_dates"][0], rep["basic_dates"][0]), min(rep["scored_dates"][1], rep["basic_dates"][1])
    rep["overlap"] = [lo, hi]
    inside = (o["meeting_date"] >= lo) & (o["meeting_date"] <= hi)
    rep["dropped_outside_overlap"] = int((~inside).sum())
    o = o[inside]
    keep = (["market_id", "selection_id", "date", "bsp", "won", "market_key"]
            + [c for k in ALL_MARKS for c in (f"ltp_{k}", f"age_{k}_min")])
    b = rows[[c for c in keep if c in rows]].rename(columns={"bsp": "bsp_basic", "won": "won_basic"})
    j = o.merge(b, on=KEYS, how="left", validate="one_to_one", indicator=True)
    found = j["_merge"] == "both"
    rep["dropped_not_in_basic"] = int((~found).sum())
    j = j[found].drop(columns="_merge").copy()
    both = j["bsp"].notna()
    rep["bsp_agrees_within_1pct"] = [int(((j["bsp"] / j["bsp_basic"] - 1).abs() < 0.01)[both].sum()), int(both.sum())]
    rep["result_agrees"] = [int((j["won"] == j["won_basic"]).sum()), int(len(j))]
    # settled on the BASIC table's own BSP and result: the bundle the prices come from
    winners = (j["won_basic"] == 1).groupby(j["market_id"]).transform("sum")
    dead = winners != 1
    rep["dropped_race_not_exactly_one_winner"] = {"rows": int(dead.sum()), "races": int(j.loc[dead, "market_id"].nunique())}
    j = j[~dead].copy()
    j["forecast_bsp"] = 1.0 / j[FORECAST]
    j["year"] = j["meeting_date"].str[:4]
    rep["joined_rows"] = int(len(j))
    rep["joined_races"] = int(j["market_id"].nunique())
    rep["joined_dates"] = [str(j["meeting_date"].min()), str(j["meeting_date"].max())] if len(j) else None
    rep["nulls_in_key_fields"] = {c: int(j[c].isna().sum()) for c in ("market_id", "selection_id", "meeting_date",
                                                                      "bsp_basic", "won_basic", FORECAST)}
    rep["rows_in_minus_out_equals_dropped"] = (
        rep["tom_oos_rows"] - rep["joined_rows"] == rep["dropped_not_scored_warm_up_fold"]
        + rep["dropped_duplicate_market_selection"] + rep["dropped_no_forecast"] + rep["dropped_outside_overlap"]
        + rep["dropped_not_in_basic"] + rep["dropped_race_not_exactly_one_winner"]["rows"])
    return j.reset_index(drop=True), rep


def takeable(j: pd.DataFrame, mark: str, struck: set | None = None) -> tuple[pd.Series, dict]:
    """The rows whose price at ``mark`` could be taken by the registered rule, and the count of each reason not."""
    p, age = j[f"ltp_{mark}"].astype(float), j[f"age_{mark}_min"].astype(float)
    no_price = ~(p > 1)
    out_range = ~no_price & ~((p >= PRICE_MIN) & (p <= PRICE_MAX))
    stale = ~no_price & ~out_range & ~(age <= FRESH_MIN)        # NaN age (unknown) is not fresh
    reduced = j["market_id"].isin(struck or set()) & ~no_price & ~out_range & ~stale
    ok = ~(no_price | out_range | stale | reduced)
    rep = {"rows": int(len(j)), "no_price_at_the_mark": int(no_price.sum()),
           f"price_outside_{PRICE_MIN}_{int(PRICE_MAX)}": int(out_range.sum()),
           f"price_older_than_{int(FRESH_MIN)}_min_or_of_unknown_age": int(stale.sum()),
           "race_with_a_non_runner_trading_at_the_mark": int(reduced.sum()),
           "takeable": int(ok.sum()), "takeable_races": int(j.loc[ok, "market_id"].nunique())}
    return ok, rep


# ----------------------------------------------------------------------------------------------------- the rules

def select(j: pd.DataFrame, ok: pd.Series, rule: dict) -> pd.DataFrame:
    """The bets of one rule: the takeable rows whose price clears the threshold on the rule's side."""
    o, f, t = j[f"ltp_{rule['mark']}"], j["forecast_bsp"], rule["threshold"]
    hit = (o > (1 + t) * f) if rule["side"] == "back" else (o < (1 - t) * f)
    b = j[ok & hit].copy()
    b["price"] = b[f"ltp_{rule['mark']}"]
    b["side"] = rule["side"]
    b["stake"] = 1.0
    b["won"] = b["won_basic"].astype(int)
    b["day"] = b["meeting_date"]
    ratio = b["price"] / b["bsp_basic"]
    b["clv"] = ratio - 1 if rule["side"] == "back" else 1 - ratio      # the hedged profit per GBP1 backer stake
    return b


def hedge_legs(b: pd.DataFrame) -> pd.DataFrame:
    """The trade: each bet and its opposite at the BSP, stake o / b, so the pair locks the same amount (the bet's CLV
    per GBP1) whatever the result, before commission."""
    if b.empty:
        return b
    h = b.copy()
    h["side"] = np.where(b["side"] == "back", "lay", "back")
    h["price"] = b["bsp_basic"]
    h["stake"] = b["price"] / b["bsp_basic"]
    return pd.concat([b, h], ignore_index=True)


def _draws(per: pd.DataFrame, num: str, den: str, n: int = BOOT_N, seed: int = BOOT_SEED) -> np.ndarray:
    """Bootstrap draws of sum(num) / sum(den), whole markets resampled."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n, len(per)))
    a, d = per[num].to_numpy(float), per[den].to_numpy(float)
    return a[idx].sum(1) / d[idx].sum(1)


def _ci(draws: np.ndarray) -> list:
    lo, hi = (1 - CI) / 2 * 100, (1 + CI) / 2 * 100
    return [_r(np.percentile(draws, lo), 5), _r(np.percentile(draws, hi), 5)]


def _p_above_zero(draws: np.ndarray) -> float:
    """One-sided bootstrap p for 'above zero': the share of draws at or below zero, (k + 1) / (n + 1)."""
    return float((np.sum(draws <= 0) + 1) / (len(draws) + 1))


def _cut(b: pd.DataFrame, rate: float) -> dict:
    """Bets, races, mean CLV, net P&L at the taken price and its ROI, for a descriptive slice."""
    if b.empty:
        return {"bets": 0}
    s = settle.summary(b[["market_id", "side", "price", "stake", "won"]], rate)
    return {"bets": int(len(b)), "races": int(b["market_id"].nunique()), "mean_clv": _r(b["clv"].mean(), 5),
            "net": s["net"], "roi": _r(s["net"] / s["stake"], 5)}


def measure(b: pd.DataFrame, pp_vol: pd.Series | None = None, ledger=None, rate: float | None = None,
            design: dict | None = None) -> dict:
    """Every registered measure of one rule's bets, for ``design`` (us-tom-earlyprice-1209's unless given) at its rate
    unless ``rate`` is given."""
    from us import gate
    d = design or DESIGNS[TAG]
    rate = d["commission"] if rate is None else float(rate)
    out: dict = {"bets": int(len(b)), "races": int(b["market_id"].nunique()) if len(b) else 0}
    if b.empty:
        out.update(verdict_input=NONE, p_value=1.0)
        return out
    legs = b[["market_id", "side", "price", "stake", "won", "day"]]
    mk = settle.by_market(legs, rate)
    clv = b.groupby("market_id").agg(clv_sum=("clv", "sum"), n=("clv", "size"))
    per = mk.set_index("market_id").join(clv)
    if b["side"].iloc[0] == "lay":
        per["liability"] = b.assign(l=b["stake"] * (b["price"] - 1)).groupby("market_id")["l"].sum()
    d_clv, d_roi = _draws(per, "clv_sum", "n"), _draws(per, "net", "stake")
    s = settle.summary(legs, rate)
    out["clv"] = {"mean": _r(b["clv"].mean(), 5), "ci90": _ci(d_clv), "p_one_sided": _r(_p_above_zero(d_clv), 5)}
    out["pnl_taken"] = {"stake": s["stake"], "gross": s["gross"], "commission": s["commission"], "net": s["net"],
                        "roi": _r(s["net"] / s["stake"], 5), "roi_ci90": _ci(d_roi),
                        "p_one_sided": _r(_p_above_zero(d_roi), 5), "commission_rate": rate,
                        "charged_on": "market net (us/settle.py)", "win_rate": _r(b["won"].mean())}
    if d["shown_rates"]:                                  # descriptive: the ROI at each rate shown, the working one too
        out["pnl_taken"]["roi_at_rates_shown"] = {
            str(c): _r(settle.summary(legs, c)["net"] / s["stake"], 5) for c in d["shown_rates"]}
    if "liability" in per:
        out["pnl_taken"]["liability"] = _r(per["liability"].sum(), 2)
        out["pnl_taken"]["roi_on_liability"] = _r(s["net"] / per["liability"].sum(), 5)
    tr = hedge_legs(b)[["market_id", "side", "price", "stake", "won"]]
    tm = settle.by_market(tr, rate).set_index("market_id")
    tm["stake_early"] = b.groupby("market_id")["stake"].sum()
    ts = settle.summary(tr, rate)
    out["trade_take_early_hedge_at_bsp"] = {
        "net": ts["net"], "commission": ts["commission"], "per_gbp1_early_stake": _r(ts["net"] / len(b), 5),
        "ci90": _ci(_draws(tm, "net", "stake_early")),
        "note": "the bet at the mark and its opposite at the BSP, stake price / BSP: assumes the BSP leg is matched in full"}
    out["by_year"] = {y: _cut(g, rate) for y, g in sorted(b.groupby("year"))}
    from us.lay_study import BANDS
    band = pd.cut(b["price"], BANDS, right=False).astype(str)
    out["by_taken_price_band"] = {k: _cut(g, rate) for k, g in b.groupby(band, sort=False)}
    tracks = b["track"].fillna("-").astype(str) if "track" in b else pd.Series("-", index=b.index)
    out["by_track"] = {k: _cut(g, rate) for k, g in sorted(b.groupby(tracks), key=lambda kv: -len(kv[1]))
                       if len(g) >= MIN_TRACK_BETS}
    out["by_track_rule"] = f"tracks with {MIN_TRACK_BETS} or more bets; descriptive"
    if pp_vol is not None:
        v = b["market_id"].map(pp_vol)
        out["liquidity"] = {"bets_with_no_market_pp_vol": int(v.isna().sum()),
                            **{f"share_of_bets_in_markets_pp_vol_under_{int(c)}": _r((v < c).mean())
                               for c in LIQUIDITY_GBP},
                            "median_market_pp_vol": _r(v.median(), 1)}
    days = settle.by_day(legs, rate)
    g = gate.gate(days["net"], ledger=ledger, extra_trials=0 if _registered(ledger, d["tag"]) else len(d["rules"]))
    out["gate"] = {k: g[k] for k in ("passed", "days", "sharpe_daily", "sharpe_needed", "dsr", "dsr_pass", "n_trials",
                                     "reason")}
    out["p_value"] = max(out["clv"]["p_one_sided"], out["pnl_taken"]["p_one_sided"])
    return out


def _registered(ledger, tag: str = TAG) -> bool:
    from us import gate
    return tag in gate.us_trials(ledger)["by_tag"]


def holm(p: dict[str, float], alpha: float = HOLM_ALPHA) -> dict[str, bool]:
    """Holm's step-down: True for each hypothesis rejected at family level ``alpha``."""
    order = sorted(p, key=lambda k: p[k])
    m, out, going = len(order), {}, True
    for i, k in enumerate(order):
        going = going and p[k] <= alpha / (m - i)
        out[k] = going
    return out


def verdicts(res: dict) -> dict:
    """The registered pass rule: CI-positive CLV, CI-positive P&L at the taken price, DSR at the bar and Holm."""
    rej = holm({k: v.get("p_value", 1.0) for k, v in res.items()})
    out = {}
    for k, v in res.items():
        if not v.get("bets"):
            out[k] = {"verdict": f"fail ({NONE}: no bets)"}
            continue
        c = {"clv_ci_above_zero": bool(v["clv"]["ci90"][0] is not None and v["clv"]["ci90"][0] > 0),
             "pnl_ci_above_zero": bool(v["pnl_taken"]["roi_ci90"][0] is not None and v["pnl_taken"]["roi_ci90"][0] > 0),
             "dsr_passed": bool(v["gate"]["passed"]), "holm_rejected": bool(rej[k])}
        c["verdict"] = ("pass: a candidate for paper trading, not a bet" if all(c.values()) else "fail")
        out[k] = c
    return out


def top_rated(j: pd.DataFrame, ok: pd.Series, mark: str) -> pd.DataFrame:
    """The descriptive baseline (not a rule): the race's top p_tom_blind runner backed GBP1 at the mark, whatever the
    price, where that runner's price is takeable."""
    top = j[FORECAST] == j.groupby("market_id")[FORECAST].transform("max")
    first = top & ~j[top].duplicated("market_id").reindex(j.index, fill_value=True)      # a tie: the first row
    return select(j, ok & first, {"mark": mark, "threshold": -np.inf, "side": "back"})


def mark_table(res: dict, base: dict, marks=MARKS) -> list[dict]:
    """Every mark in one table, in order from the earliest: each rule's bets, CLV and ROI with their intervals, and
    the top-rated baseline beside them."""
    rows = []
    for m in marks:
        for name, v in [(k, r) for k, r in res.items() if r["mark"] == m] + [(f"{m}_top_rated", base[m])]:
            rows.append({"mark": m, "minutes_before_off": MARK_MIN[m], "line": name,
                         "kind": "descriptive baseline" if name.endswith("top_rated") else "rule",
                         "bets": v.get("bets", 0), "races": v.get("races", 0),
                         "mean_clv": (v.get("clv") or {}).get("mean"), "clv_ci90": (v.get("clv") or {}).get("ci90"),
                         "net": (v.get("pnl_taken") or {}).get("net"), "roi": (v.get("pnl_taken") or {}).get("roi"),
                         "roi_ci90": (v.get("pnl_taken") or {}).get("roi_ci90")})
            shown = (v.get("pnl_taken") or {}).get("roi_at_rates_shown")
            if shown is not None:
                rows[-1]["roi_at_rates_shown"] = shown
    return rows


def run(j: pd.DataFrame, struck: dict, pp_vol: pd.Series | None = None, ledger=None, design: dict | None = None) -> dict:
    d = design or DESIGNS[TAG]
    out: dict = {"design": d["tag"], "commission": d["commission"], "takeable": {}, "rules": {},
                 "top_rated_descriptive": {}}
    oks = {}
    for m in d["marks"]:
        oks[m], out["takeable"][m] = takeable(j, m, struck.get(m))
    for rule in d["rules"]:
        out["rules"][rule["rule"]] = dict(rule, **measure(select(j, oks[rule["mark"]], rule), pp_vol, ledger, design=d))
    for m in d["marks"]:
        v = measure(top_rated(j, oks[m], m), pp_vol, ledger, design=d)
        v.pop("p_value", None)
        out["top_rated_descriptive"][m] = dict(v, note="descriptive baseline, not a rule: not in Holm, no verdict")
    out["verdicts"] = verdicts(out["rules"])
    out["passed"] = sorted(k for k, v in out["verdicts"].items() if v["verdict"].startswith("pass"))
    out["by_mark"] = mark_table(out["rules"], out["top_rated_descriptive"], d["marks"])
    return out


def live_bets_check(j: pd.DataFrame, folder: Path = HERE / "review") -> dict:
    """The live GBP2 bettor's taken prices (us/review/bets_<date>.csv, placed 2 minutes before the scheduled off)
    against the T-2 last traded price, where their dates meet the sample's. Descriptive only."""
    files = sorted(folder.glob(LIVE_BETS_GLOB))
    if not files:
        return {"note": f"{NONE}: no us/review/{LIVE_BETS_GLOB}"}
    lb = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    lb = lb[lb["kind"].astype(str).str.lower() == "win"].copy()
    lb["date"] = lb["time_utc"].astype(str).str[:10]
    out = {"files": [f.name for f in files], "bets": int(len(lb)),
           "bet_dates": [str(lb["date"].min()), str(lb["date"].max())] if len(lb) else None,
           "sample_dates": [str(j["meeting_date"].min()), str(j["meeting_date"].max())] if len(j) else None}
    if not len(lb) or not len(j):
        out["overlap"] = f"{NONE}: an input is empty"
        return out
    both = j[j["meeting_date"].isin(set(lb["date"]))]
    if both.empty:
        out["overlap"] = (f"none: the live bets are dated {out['bet_dates'][0]} to {out['bet_dates'][1]}, the joined "
                          f"sample {out['sample_dates'][0]} to {out['sample_dates'][1]}; no comparison is possible")
        return out
    key = lambda d, h: d.astype(str) + "|" + h.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    lb["k"] = key(lb["date"], lb["horse"])
    b = both.assign(k=key(both["meeting_date"], both["horse"]))
    m = lb.merge(b[["k", "ltp_t_2", "age_t_2_min", "bsp_basic"]], on="k", how="inner")
    m = m[(pd.to_numeric(m["price"], errors="coerce") > 1) & (m["ltp_t_2"] > 1)]
    r = pd.to_numeric(m["price"]) / m["ltp_t_2"]
    out.update(overlap="joined by date and horse name", matched=int(len(m)),
               median_taken_over_ltp_t_2=_r(r.median()) if len(m) else None,
               share_taken_longer_than_ltp_t_2=_r((r > 1).mean()) if len(m) else None)
    return out


def markdown(rep: dict) -> str:
    out = [f"Tom US Model at the early price ({rep.get('tag', TAG)}). Every mark in one table.", "",
           "A last traded price is not proof a stake could have been matched: BASIC holds no volume.", "",
           "| mark | line | bets | races | mean CLV | CLV 90% | net GBP | ROI | ROI 90% |",
           "|---|---|---:|---:|---:|---|---:|---:|---|"]
    for x in rep["read"]["by_mark"]:
        f = lambda v: "-" if v is None else v
        out.append(f"| {x['mark']} | {x['line']} | {x['bets']} | {x['races']} | {f(x['mean_clv'])} | "
                   f"{f(x['clv_ci90'])} | {f(x['net'])} | {f(x['roi'])} | {f(x['roi_ci90'])} |")
    out += ["", "Passed: " + (", ".join(rep["read"]["passed"]) or "none"), ""]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------- the CLI

def guard(tag: str, ledger) -> tuple[dict, dict]:
    """Before anything is loaded: on Actions only a first manual dispatch (us.benter.read_guard); the tag registered
    with the spec of its design (DESIGNS; a tag not there must carry one design's spec exactly); no result line yet.
    Returns the registration and the design."""
    from us import benter
    benter.read_guard()
    reg, results = benter.registration(tag, ledger)
    if reg is None:
        raise SystemExit(f"{tag}: not registered in the ledger: no read before the registration")
    if results:
        raise SystemExit(f"{tag}: the ledger already holds its result: a registered read is read once")
    spec = reg.get("spec")
    for raw in Path(ledger or benter.LEDGER).read_text().splitlines():
        if tag in raw:
            d = json.loads(raw)
            if d.get("tag") == tag and d.get("kind") == "preregistration-amendment" and isinstance(d.get("spec"), dict):
                spec = d["spec"]                          # the latest amendment before the read fixes the spec
    design = DESIGNS.get(tag) or next((d for d in DESIGNS.values() if spec == json.loads(json.dumps(d["spec"]))),
                                      DESIGNS[TAG])
    if spec != json.loads(json.dumps(design["spec"])):
        raise SystemExit(f"{tag}: the registered spec is not the code's: {spec} against {design['spec']}")
    return {**reg, "spec": spec}, design


def load(store, bundle: str | None, tmp: str) -> tuple[pd.DataFrame, dict, pd.Series | None, dict]:
    import io
    src: dict = {}
    oos = store.get_parquet(OOS_KEY)
    if oos is None:
        raise SystemExit(f"{NONE}: {store.where(OOS_KEY)}")
    src["tom_oos"] = store.where(OOS_KEY)
    tables = sorted(k for k in store.listing("betfair_historic/") if latebook.TABLE_RE.fullmatch(k))
    if not tables:
        raise SystemExit(f"{NONE}: no horse_racing_win table in the store")
    hist = pd.concat([latebook.us_rows(store.get_parquet(k)) for k in tables], ignore_index=True)
    src["tables"] = tables
    ages = None
    if bundle:
        path = bundle
        if bundle == "s3":
            path = str(Path(tmp) / "bundle.tar")
            store.s3.download_file(store.bucket, latebook.BUNDLE_KEY, path)
            src["bundle"] = f"s3://{store.bucket}/{latebook.BUNDLE_KEY}"
        ages, src["bundle_pass"] = stream_marks(path)
        if bundle == "s3":
            Path(path).unlink(missing_ok=True)
    rows, src["build"] = latebook.build(hist, None, None)
    rows, src["marks"], struck = attach_marks(rows, hist, ages)
    src["markets_with_a_non_runner_trading_at_the_mark"] = {m: len(v) for m, v in struck.items()}
    j, src["join"] = join(oos, rows)
    pp = None
    raw = store.get(config.TARGETS_KEY)
    if raw is None:
        src["pp_vol"] = f"{NONE}: {config.TARGETS_KEY}"
    else:
        t = pd.read_parquet(io.BytesIO(raw), columns=["market_id", "selection_id", "pp_vol"])
        t["market_id"] = latebook._market_int(t["market_id"])
        t = t[t["market_id"].isin(set(j["market_id"].dropna()))]
        pp = pd.to_numeric(t["pp_vol"], errors="coerce").groupby(t["market_id"]).sum(min_count=1)
        src["pp_vol"] = {"key": store.where(config.TARGETS_KEY), "markets": int(len(pp)),
                         "definition": "a market's pp_vol = the sum of its runners' pp_vol (PPTRADEDVOL)"}
    return j, src, pp, struck


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--read", action="store_true", required=True, help="the registered read, once")
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--ledger", default=str(LEDGER))
    ap.add_argument("--bundle", help="'s3' or a local tar: the price ages (about 4.4 GB from S3)")
    ap.add_argument("--store-root", help="a local folder in place of S3 (tests)")
    ap.add_argument("--store-prefix", help="also write the report under sources/<prefix>/")
    ap.add_argument("--tmp", default=".")
    ap.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    reg, design = guard(a.tag, a.ledger)                  # before anything is loaded
    from sources.common import Store
    store = Store(a.store_root) if a.store_root else Store()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tag": a.tag,
                 "registered_when": reg.get("when"), "spec": design["spec"],
                 "caveat": "A last traded price is not proof a stake could have been matched: BASIC holds no volume."}
    j, rep["sources"], pp, struck = load(store, a.bundle, a.tmp)
    rep["read"] = run(j, struck, pp, a.ledger, design)
    rep["live_bets_t_2"] = live_bets_check(j)
    text = json.dumps(rep, indent=1, default=str)
    (out / "us_tom_early.json").write_text(text)
    (out / "us_tom_early.md").write_text(markdown(rep))
    if a.store_prefix:
        store.put(f"{a.store_prefix}/us_tom_early.json", text.encode())
        store.put(f"{a.store_prefix}/us_tom_early.md", markdown(rep).encode())
    print(json.dumps({"join": rep["sources"]["join"], "takeable": rep["read"]["takeable"],
                      "verdicts": rep["read"]["verdicts"], "live_bets_t_2": rep["live_bets_t_2"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
