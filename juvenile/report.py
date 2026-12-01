"""How the 2yo model does: per rank in the race, on debutants, at level and to-win stakes, and as back-to-lay trades.

The owner's ask (1 Dec 2026): "how does our 2yo model do on Debutants, Back to Lay, Variable Staking (stake to win
set amount each bet), statistics and metrics per rank in the race"; on back-to-lay: "any type of back to lay
strategy. evaluate multiple". Research only: every reading is on an arm's out-of-sample predictions
(juvenile/evaluate.py) before the locked holdout (1 Apr 2026), and nothing here places a bet.

Money goes through the 100-strategy harness's own settlement (research/strat100/core.py: check_bets, daily_series;
2% commission on a market's positive net, K2; pre-off prints taken 2% worse, K4), so a trade here is settled
exactly as every other strategy the desk has read. Fill rule for a resting in-play lay at L: filled only if the
race's in-play low traded a full tick under L (K8, core.tick_under). Each strategy reports bets, fill rate,
P&L, return per GBP risked with its 90% interval by race day (core.day_bootstrap), the daily Sharpe and the
deflated Sharpe with every strategy in the grid counted (research/overfit.dsr_check).

Inputs: the arm CSV (race_date, race_time, track, horse_name, predicted_bfsp, bfsp, won, placing_numerical,
predicted_win_prob_norm) joined to race_results (career_runs, race_name, race_type) and the Betfair price files
(betfair_prices: morningwap, ppwap, bsp, ipmin) on race_results_id; optional runner_lots (juvenile/match.py) for
the sale status of a debutant.

    python -m juvenile.report --arm-csv out/juv_A3.csv --db horse_racing.db --runner-lots data/juvenile/runner_lots.parquet \\
        --out reports/juvenile/report_A3
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3

import numpy as np
import pandas as pd

from research import overfit
from research.strat100 import core

HOLDOUT_FROM = "2026-04-01"            # juvenile-arms-1130: the locked holdout is never read
LEVEL_STAKE = 10.0
TO_WIN = 100.0
RANK_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"), (5, 7, "5-7"), (8, 99, "8+")]
RUN_BINS = [(0, 0, "debut"), (1, 1, "2nd run"), (2, 2, "3rd run"), (3, 999, "4th run +")]
PCT_EXITS = (0.20, 0.35, 0.50, 0.65)
TICK_EXITS = (2, 4, 8)
ENTRIES = {"bsp": ("bsp", "sp"), "ppwap": ("ppwap", "wap"), "morning": ("morningwap", "wap")}


# ------------------------------------------------------------------------------------------------- the frame

def load(arm_csv: str, db: str, runner_lots: str | None = None) -> pd.DataFrame:
    p = pd.read_csv(arm_csv, dtype={"race_date": str, "race_time": str, "track": str, "horse_name": str})
    p = p[p["race_date"].astype(str).str[:10] < HOLDOUT_FROM].copy()
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rr = pd.read_sql_query(
            "SELECT id AS rr_id, race_date, race_time, track, horse_name, career_runs, race_name, race_type, major, "
            "race_class FROM race_results WHERE race_date >= ? AND race_date < ?", con,
            params=(str(p["race_date"].min())[:10], HOLDOUT_FROM))
        bf = pd.read_sql_query(
            "SELECT race_results_id AS rr_id, bsp AS bf_bsp, ppwap, morningwap, ipmin, morning_vol, pp_vol, ip_vol "
            "FROM betfair_prices WHERE race_results_id IS NOT NULL AND race_date >= ? AND race_date < ? "
            "AND LOWER(market_type) NOT LIKE '%place%'", con,
            params=(str(p["race_date"].min())[:10], HOLDOUT_FROM))
    finally:
        con.close()
    bf = bf.dropna(subset=["rr_id"]).drop_duplicates("rr_id")
    key = ["race_date", "race_time", "track", "horse_name"]
    for k in key:
        p[k], rr[k] = p[k].astype(str), rr[k].astype(str)
    rr = rr[key + [c for c in rr.columns if c not in p.columns]]       # the CSV's own race fields win
    p = p.merge(rr, on=key, how="left").merge(bf, on="rr_id", how="left")
    if runner_lots and os.path.exists(runner_lots):
        rl = pd.read_parquet(runner_lots)
        st = rl.assign(s=rl["status"].eq("sold")).groupby(key)["s"].any().rename("ever_sold").reset_index()
        for k in key:
            st[k] = st[k].astype(str)
        p = p.merge(st, on=key, how="left")
        p["sale_status"] = np.where(p["ever_sold"].isna(), "never offered",
                                    np.where(p["ever_sold"].astype(bool), "sold", "bought back"))
    else:
        p["sale_status"] = "unknown"
    return enrich(p)


def enrich(p: pd.DataFrame) -> pd.DataFrame:
    """Race keys, ranks, the market's chance and the outcome columns every table reads."""
    p = p.copy()
    if "bsp" not in p.columns and "bfsp" in p.columns:          # evaluate_oos.py writes the SP as bfsp
        p["bsp"] = p["bfsp"]
    p["race_key"] = p["race_date"].astype(str) + "|" + p["race_time"].astype(str) + "|" + p["track"].astype(str)
    p["day"] = p["race_date"].astype(str).str[:10]
    p["won"] = pd.to_numeric(p["won"], errors="coerce")
    pos = pd.to_numeric(p.get("placing_numerical"), errors="coerce")
    p["placed"] = np.where(pos > 0, (pos <= 3).astype(float), 0.0)
    p["bsp"] = pd.to_numeric(p["bsp"], errors="coerce")
    p["model_rank"] = p.groupby("race_key")["predicted_bfsp"].rank(method="first")
    p["market_rank"] = p.groupby("race_key")["bsp"].rank(method="first")
    inv = (1.0 / p["bsp"]).where(p["bsp"] > 1.0)
    p["p_mkt"] = inv / inv.groupby(p["race_key"]).transform("sum")
    if "predicted_win_prob_norm" not in p.columns:
        q = 1.0 / p["predicted_bfsp"]
        p["predicted_win_prob_norm"] = q / q.groupby(p["race_key"]).transform("sum")
    p["career_runs"] = pd.to_numeric(p.get("career_runs"), errors="coerce")
    return p


def _bin(v, bins) -> pd.Series:
    out = pd.Series("", index=v.index, dtype=object)
    for lo, hi, name in bins:
        out[(v >= lo) & (v <= hi)] = name
    return out


# --------------------------------------------------------------------------------------------- the metrics

def metrics(g: pd.DataFrame, commission: float = core.COMMISSION) -> dict:
    """One row of a table: what the runners in the group did and what backing all of them at the BSP returned."""
    ok = g[g["bsp"] > 1.0]
    won = ok["won"].fillna(0.0).to_numpy()
    bsp = ok["bsp"].to_numpy()
    level = np.where(won == 1, (bsp - 1.0) * LEVEL_STAKE * (1 - commission), -LEVEL_STAKE)
    tw = core.to_win_stake(TO_WIN, bsp)
    towin = np.where(won == 1, (bsp - 1.0) * tw * (1 - commission), -tw)
    err = np.abs(np.log(ok["predicted_bfsp"] / ok["bsp"]))
    clv = (ok["morningwap"] / ok["bsp"] - 1.0) if "morningwap" in ok.columns else pd.Series(dtype=float)
    q = ok["predicted_win_prob_norm"].to_numpy(float)
    return {"runners": int(len(g)), "races": int(g["race_key"].nunique()),
            "win_pct": round(100 * float(np.nanmean(g["won"])), 2) if len(g) else None,
            "place_pct": round(100 * float(np.nanmean(g["placed"])), 2) if len(g) else None,
            "mean_bsp": round(float(np.mean(bsp)), 2) if len(bsp) else None,
            "ae_vs_bsp": round(float(won.sum() / ok["p_mkt"].sum()), 3) if ok["p_mkt"].sum() > 0 else None,
            "model_err": round(float(err.mean()), 4) if len(err) else None,
            "brier": round(float(np.mean((q - won) ** 2)), 4) if len(q) else None,
            "level_roi_pct": round(100 * level.sum() / (LEVEL_STAKE * len(bsp)), 2) if len(bsp) else None,
            "towin_roi_pct": round(100 * towin.sum() / tw.sum(), 2) if len(bsp) and tw.sum() > 0 else None,
            "clv_morning_pct": round(100 * float(clv.mean()), 2) if clv.notna().any() else None}


def table(p: pd.DataFrame, by: pd.Series, order=None) -> list[dict]:
    rows = []
    keys = order or sorted(by.dropna().unique())
    for k in keys:
        g = p[by == k]
        if len(g):
            rows.append({"group": str(k), **metrics(g)})
    return rows


def tables(p: pd.DataFrame) -> dict:
    rank_names = [b[2] for b in RANK_BINS]
    mr = _bin(p["model_rank"], RANK_BINS)
    kr = _bin(p["market_rank"], RANK_BINS)
    top = p["model_rank"] == 1
    agree = np.where(p["market_rank"] == 1, "model top = market fav", "model top, not market fav")
    runs = _bin(p["career_runs"], RUN_BINS)
    from juvenile.common import subtypes
    st = subtypes(p)
    kind = pd.Series("other", index=p.index, dtype=object)
    for k in ("maiden", "novice", "auction", "nursery", "stakes"):
        kind[st[k] == 1] = k
    deb = p[runs == "debut"]
    return {
        "by_model_rank": table(p, mr, rank_names),
        "by_market_rank": table(p, kr, rank_names),
        "model_top_vs_market": table(p[top], pd.Series(agree, index=p.index)[top]),
        "by_runs": table(p, runs, [b[2] for b in RUN_BINS]),
        "debut_by_model_rank": table(deb, mr[deb.index], rank_names),
        "debut_by_sale_status": table(deb, deb["sale_status"]),
        "debut_by_race_kind": table(deb, kind[deb.index]),
    }


# ------------------------------------------------------------------------------------------- the strategies

def selections(p: pd.DataFrame) -> dict[str, pd.Series]:
    """Which runners each strategy backs (entry-price value rules read the entry inside the builder)."""
    deb = p["career_runs"] == 0
    return {"top1": p["model_rank"] == 1, "top2": p["model_rank"] <= 2, "all": pd.Series(True, index=p.index),
            "debut_top1": (p["model_rank"] == 1) & deb, "debut_all": deb,
            "value10": "value:0.10", "value20": "value:0.20"}


def lay_target(entry, rule) -> np.ndarray:
    kind, x = rule
    if kind == "pct":
        return core.tick_floor(np.maximum(1.01, np.asarray(entry, float) * (1.0 - x)))
    return core.tick_move(np.asarray(entry, float), -int(x))


def bets_for(p: pd.DataFrame, sel, entry: str, staking: str, exit_rule=None, unfilled: str = "result") -> pd.DataFrame:
    """The bets frame of one strategy. exit_rule None: a back held to the result; ('bsp', 0): traded out at the BSP;
    ('pct', x) or ('ticks', n): a resting in-play lay, greened if filled (K8), else held to the result or closed at
    the BSP (``unfilled``)."""
    col, etype = ENTRIES[entry]
    price = pd.to_numeric(p[col] if col != "bsp" else p["bf_bsp"].fillna(p["bsp"]), errors="coerce")
    if isinstance(sel, str):                                   # value: the model price at least x shorter
        x = float(sel.split(":")[1])
        mask = price >= p["predicted_bfsp"] * (1.0 + x)
    else:
        mask = sel
    g = p[mask & (price > 1.0)].copy()
    entry_price = price[g.index].to_numpy(float)
    stake = (np.full(len(g), LEVEL_STAKE) if staking == "level" else core.to_win_stake(TO_WIN, entry_price))
    b = pd.DataFrame({"race_date": g["day"].to_numpy(), "race_key": g["race_key"].to_numpy(),
                      "selection": g["horse_name"].astype(str).to_numpy(), "side": "back", "stake": stake,
                      "entry_price": entry_price, "entry_type": etype, "won": g["won"].to_numpy(float),
                      "exit": "result", "exit_price": np.nan, "void": False})
    bsp = pd.to_numeric(g["bf_bsp"].fillna(g["bsp"]), errors="coerce").to_numpy(float)
    b["filled"] = np.nan
    if exit_rule is None:
        return b
    if exit_rule[0] == "bsp":
        b["exit"], b["exit_price"] = "bsp", bsp
        return b
    target = lay_target(entry_price, exit_rule)
    ipmin = pd.to_numeric(g["ipmin"], errors="coerce").to_numpy(float)
    filled = np.isfinite(target) & np.isfinite(ipmin) & (ipmin <= core.tick_under(target))
    b["filled"] = filled.astype(float)
    b["exit"] = np.where(filled, "inplay", "bsp" if unfilled == "bsp" else "result")
    b["exit_price"] = np.where(filled, target, bsp if unfilled == "bsp" else np.nan)
    return b


def inplay_check(p: pd.DataFrame) -> dict:
    """Can the in-play low support a back-to-lay reading? A winner trades to about 1.01 in running, so a lay at any
    target under its BSP should fill on (nearly) every winner; where it does not, ipmin is missing or thin."""
    bsp = pd.to_numeric(p["bf_bsp"].fillna(p["bsp"]), errors="coerce").to_numpy(float)
    ipmin = pd.to_numeric(p["ipmin"], errors="coerce").to_numpy(float)
    won = p["won"].to_numpy(float) == 1
    out = {"runners": int(len(p)), "ipmin_null_pct": round(100 * float(np.mean(~np.isfinite(ipmin))), 2),
           "ipmin_at_or_over_bsp_pct": round(100 * float(np.mean(np.isfinite(ipmin) & (ipmin >= bsp))), 2)}
    if "ip_vol" in p.columns:
        v = pd.to_numeric(p["ip_vol"], errors="coerce")
        out["ip_vol_quantiles"] = {str(q): (None if not np.isfinite(x) else round(float(x), 2))
                                   for q, x in zip((0.1, 0.25, 0.5, 0.75), v.quantile([0.1, 0.25, 0.5, 0.75]))}
        out["ip_vol_zero_or_null_pct"] = round(100 * float(((v.fillna(0)) <= 0).mean()), 2)
    fills = {}
    for rule in [("pct", x) for x in PCT_EXITS] + [("ticks", n) for n in TICK_EXITS]:
        t = lay_target(bsp, rule)
        u = core.tick_under(t)
        f = np.isfinite(t) & np.isfinite(ipmin) & (ipmin <= u)
        # a target at the foot of the ladder (no full tick under it) can never fill under K8: it says nothing about
        # the data, so the winners' check reads only the fillable targets
        able = np.isfinite(u) & (u >= 1.01)
        key = f"{rule[0]}{rule[1]}"
        fills[key] = {"winners_pct": round(100 * float(f[won].mean()), 2) if won.any() else None,
                      "losers_pct": round(100 * float(f[~won].mean()), 2) if (~won).any() else None,
                      "winners_fillable_pct": round(100 * float(f[won & able].mean()), 2) if (won & able).any() else None,
                      "unfillable_pct": round(100 * float((~able).mean()), 2)}
    out["fill_at_bsp_entry"] = fills
    w = [v["winners_fillable_pct"] for v in fills.values() if v["winners_fillable_pct"] is not None]
    out["supports_back_to_lay"] = bool(w) and min(w) >= 95.0
    return out


def grid() -> list[dict]:
    """Every strategy the reading counts (the trial count of juvenile-report-1201)."""
    out = []
    for sname in ("top1", "top2", "value10", "value20", "all", "debut_top1", "debut_all"):
        for staking in ("level", "towin"):
            for entry in ENTRIES:
                out.append(dict(sel=sname, staking=staking, entry=entry, exit=None, unfilled="result"))
                if entry != "bsp":
                    out.append(dict(sel=sname, staking=staking, entry=entry, exit=("bsp", 0), unfilled="result"))
                for rule in [("pct", x) for x in PCT_EXITS] + [("ticks", n) for n in TICK_EXITS]:
                    # an unfilled in-play lay runs to the result: closing it at the BSP instead would need to know
                    # before the off that the lay will not fill (a look-ahead; attempt 2, job 142528325637)
                    out.append(dict(sel=sname, staking=staking, entry=entry, exit=rule, unfilled="result"))
    return out


def name_of(s: dict) -> str:
    ex = "hold" if s["exit"] is None else ("out@BSP" if s["exit"][0] == "bsp" else
                                          (f"lay-{int(s['exit'][1] * 100)}%" if s["exit"][0] == "pct"
                                           else f"lay-{s['exit'][1]}t"))
    tail = ""
    return f"{s['sel']}|{s['staking']}|{s['entry']}|{ex}{tail}"


def score_all(p: pd.DataFrame, draws: int = core.DRAWS, n_trials: int | None = None) -> list[dict]:
    sels = selections(p)
    specs = grid()
    days = sorted(p["day"].unique())
    rows, sharpes = [], []
    for s in specs:
        b = bets_for(p, sels[s["sel"]], s["entry"], s["staking"], s["exit"], s["unfilled"])
        chk = core.check_bets(b.drop(columns=["filled"]))
        live = ~chk["void"]
        d = core.daily_series(chk, days=days)
        roi, lo, hi = core.day_bootstrap(d["pnl"].to_numpy(), d["stake"].to_numpy(), draws=draws)
        sr = core.daily_sharpe(d["pnl"].to_numpy())
        sharpes.append(sr)
        fill = b.loc[live.to_numpy(), "filled"]
        rows.append({"strategy": name_of(s), "bets": int(live.sum()),
                     "fill_rate_pct": round(100 * float(fill.mean()), 1) if fill.notna().any() else None,
                     "pnl": round(float(d["pnl"].sum()), 2), "staked": round(float(d["stake"].sum()), 2),
                     "roi_pct": None if not np.isfinite(roi) else round(100 * roi, 2),
                     "roi_ci90": [None if not np.isfinite(lo) else round(100 * lo, 2),
                                  None if not np.isfinite(hi) else round(100 * hi, 2)],
                     "daily_sharpe": None if not np.isfinite(sr) else round(sr, 4), "_daily": d["pnl"].to_numpy()})
    n = max(len(rows), n_trials or 0)
    finite = [x for x in sharpes if np.isfinite(x)]
    for r in rows:
        res = overfit.dsr_check(r.pop("_daily"), n, finite or None)
        r["dsr"] = None if res.get("dsr") is None else round(float(res["dsr"]), 4)
        r["passes"] = bool(res.get("passed")) and r["roi_ci90"][0] is not None and r["roi_ci90"][0] > 0
    return rows


# ------------------------------------------------------------------------------------------------ the output

def to_markdown(rep: dict) -> str:
    def tab(rows, cols):
        h = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        return h + "".join("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |\n"
                           for r in rows)
    mcols = ["group", "runners", "races", "win_pct", "place_pct", "mean_bsp", "ae_vs_bsp", "model_err", "brier",
             "level_roi_pct", "towin_roi_pct", "clv_morning_pct"]
    out = [f"# racing² - 2yo model, {rep['arm']}: ranks, debutants, staking, back-to-lay\n",
           f"Source: {rep['source']}. {rep['rows']} runners in {rep['races']} races, {rep['date_min']} to "
           f"{rep['date_max']}; the locked holdout (from {HOLDOUT_FROM}) not read. Commission 2% (K2).\n"]
    for k, title in (("by_model_rank", "By the model's rank in the race"), ("by_market_rank", "By the market's rank"),
                     ("model_top_vs_market", "The model's top pick, with and against the market"),
                     ("by_runs", "By runs before the race"), ("debut_by_model_rank", "Debutants by model rank"),
                     ("debut_by_sale_status", "Debutants by sale status"),
                     ("debut_by_race_kind", "Debutants by race kind")):
        out.append(f"\n## {title}\n\n" + tab(rep["tables"][k], mcols))
    ic = rep.get("inplay_check", {})
    out.append(f"\n## In-play data check (back-to-lay)\n\n```\n{json.dumps(ic, indent=1)}\n```\n")
    if not ic.get("supports_back_to_lay", False):
        out.append("\n**The in-play lows do not support a back-to-lay reading for these races** (winners do not fill "
                   "at every target): back-to-lay rows below are not a result.\n")
    scols = ["strategy", "bets", "fill_rate_pct", "pnl", "staked", "roi_pct", "roi_ci90", "daily_sharpe", "dsr",
             "passes"]
    best = sorted(rep["strategies"], key=lambda r: -(r["roi_pct"] if r["roi_pct"] is not None else -1e9))
    out.append(f"\n## Strategies ({len(rep['strategies'])} counted; the 25 best by ROI, all in the JSON)\n\n"
               + tab(best[:25], scols))
    out.append(f"\nStrategies passing (deflated Sharpe >= 0.95 and 90% interval above 0): "
               f"{sum(r['passes'] for r in rep['strategies'])} of {len(rep['strategies'])}.\n")
    return "".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm-csv", required=True)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--db", default="horse_racing.db")
    ap.add_argument("--runner-lots", default="data/juvenile/runner_lots.parquet")
    ap.add_argument("--source", default="", help="the run this reading cites (commit, job)")
    ap.add_argument("--out", required=True, help="path stem: writes <out>.json and <out>.md")
    ap.add_argument("--n-trials", type=int, default=None,
                    help="strategies counted for the deflated Sharpe (default: this arm's grid)")
    a = ap.parse_args(argv)
    p = load(a.arm_csv, a.db, a.runner_lots)
    arm = a.arm or os.path.basename(a.arm_csv).rsplit(".", 1)[0]
    rep = {"arm": arm, "source": a.source or a.arm_csv, "rows": int(len(p)), "races": int(p["race_key"].nunique()),
           "date_min": str(p["day"].min()), "date_max": str(p["day"].max()),
           "with_betfair_prices": int(p["bf_bsp"].notna().sum()), "with_ipmin": int(p["ipmin"].notna().sum()),
           "with_morningwap": int(p["morningwap"].notna().sum()),
           "n_trials": max(len(grid()), a.n_trials or 0), "inplay_check": inplay_check(p), "tables": tables(p),
           "strategies": score_all(p, n_trials=a.n_trials)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    with open(a.out + ".md", "w") as f:
        f.write(to_markdown(rep))
    print(to_markdown(rep)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
