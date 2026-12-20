"""The live greyhound SP lay's losses, audited (read-only; the owner, 20 Dec 2026: "What is causing all the losses? Run
full audit and Q&A. Did anything change"; ledger greyhound-sp-lay-loss-audit-1220, descriptive, 0 trials).

Every live lay from 21 Nov 2026 to ``AUDIT_TO`` (default 2026-12-19), read from S3 only (no Betfair key, nothing
written to S3, nothing reaches Betfair):

- sources/greyhound/sp_lay/live/<day>/ledger.csv and reconcile.json (Betfair's settled profit, the truth);
- betfair_live/<day>/books_greyhound(_live).csv and markets_greyhound(_live).csv (the recorder's books: the BSP, the
  winner, the last book before the off, the money taken at SP, the places a PLACE market pays);
- sources/greyhound/sp_offset/served/<day>.csv (the frozen residual) and challenger/served/<day>.csv/.json (the monthly
  refit and its day's cut).

Sections: the record against Betfair; luck against edge (A/E, the backtest's expectation and the spread a lay at the SP
carries, L^2 / (BSP - 1) under the SP's own chance); frozen days against monthly days; SP bands, pick tiers, tracks,
traps, hours; the worst days; picks held and never laid; the frozen and monthly models' win picks on paper side by
side; the BSP against the last book before the off for laid and unlaid runners (our own lay moving the SP); the
execution checks; and what changed day by day. Prints markdown; writes out/sp_lay_loss_audit/ (per-lay CSV, JSON).
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import traceback
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("CAPTURE_BUCKET", os.environ.get("PRED_BUCKET") or "ashcroft")
os.environ.setdefault("CAPTURE_REGION", os.environ.get("PRED_REGION") or "eu-west-2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from betfair_recorder import _read_day_csv, s3_client  # noqa: E402
from research.greyhound.sp_lay_calibration import ae  # noqa: E402
from sources.common import Store  # noqa: E402

FIRST = date(2026, 11, 21)
LAST = date.fromisoformat(os.environ.get("AUDIT_TO") or "2026-12-19")
SWITCH = "2026-12-08"                    # the first monthly day (ledger greyhound-sp-lay-monthly-1207)
COMM = 0.02                              # greyhound/costs.py COMMISSION
BENCH = {"win": 0.01195, "place": 0.02354}   # reports/greyhound_model_review_1207.md, run 46388754526 (net ROI)
WIN_BANDS = (1.0, 3.0, 5.0, 8.0, 12.0, 20.0, np.inf)
PLACE_BANDS = (1.0, 1.5, 2.0, 3.0, 5.0, np.inf)
LAY = "greyhound/sp_lay/live"
SERVED = "greyhound/sp_offset/served"
CH = "greyhound/sp_offset/challenger/served"
OUT = Path("out/sp_lay_loss_audit")
T0 = time.time()


def say(*a):
    print(*a, flush=True)


def _ids(d):
    d = d.copy()
    d["market_id"] = d.market_id.astype(str)
    d["selection_id"] = pd.to_numeric(d.selection_id, errors="coerce")
    return d


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def band(bsp, kind):
    """Each price's SP band: the place bands in a PLACE market, the win bands otherwise."""
    bsp, kind = pd.Series(np.asarray(bsp, float)), pd.Series(np.asarray(kind, object)).fillna("win").astype(str)
    out = pd.Series("no BSP", index=bsp.index, dtype=object)
    for k, edges in (("place", PLACE_BANDS), ("win", WIN_BANDS)):
        m = (kind == "place") if k == "place" else (kind != "place")
        lab = [f"[{a:g},{b:g})" for a, b in zip(edges[:-1], edges[1:])]
        c = pd.cut(bsp[m], edges, right=False, labels=lab).astype(object)
        out[m & bsp.notna() & (bsp > 1)] = c[m & bsp.notna() & (bsp > 1)]
    return out.to_numpy()


def by(df, keys):
    """summ() for each group of ``keys``, the keys as columns (no groupby.apply: pandas 3 drops the keys)."""
    keys = [keys] if isinstance(keys, str) else list(keys)
    return pd.DataFrame([{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **summ(g).to_dict()}
                         for k, g in df.groupby(keys, dropna=False)])


def day_books(d, s3):
    """The day's settled BSP and winner, the last book before the off, the money taken at SP, the places paid."""
    closes, pres = [], []
    for bn, mn in (("books_greyhound.csv", "markets_greyhound.csv"),
                   ("books_greyhound_live.csv", "markets_greyhound_live.csv")):
        b, m = _read_day_csv(d, bn, s3=s3), _read_day_csv(d, mn, s3=s3)
        if b is None or m is None or not len(b):
            continue
        keep = [c for c in ("polled_utc", "source", "market_id", "status", "inplay", "selection_id", "runner_status",
                            "back1", "lay1", "sp_near", "sp_far", "sp_actual", "sp_back_taken", "sp_lay_taken",
                            "number_of_winners", "market_total_matched") if c in b]
        b = _ids(b[keep])
        m = m.drop_duplicates("market_id").assign(market_id=lambda x: x.market_id.astype(str))
        off = m.set_index("market_id").market_start_utc
        mtype = m.set_index("market_id").market_type if "market_type" in m else pd.Series(dtype=str)
        b["polled"] = pd.to_datetime(b.polled_utc, utc=True, errors="coerce")
        b["off"] = pd.to_datetime(b.market_id.map(off), utc=True, errors="coerce")
        b["sp_actual"] = _num(b.sp_actual)
        fin = b[b.source.astype(str) == "final"] if "source" in b else b.iloc[0:0]
        winners = fin[fin.runner_status.astype(str) == "WINNER"][["market_id", "selection_id"]].drop_duplicates()
        settled = set(winners.market_id)
        sp = (b[b.sp_actual > 1].sort_values("polled").groupby(["market_id", "selection_id"]).sp_actual.last()
              .rename("bsp").reset_index())
        sp = sp[sp.market_id.isin(settled)].merge(winners.assign(won=1), on=["market_id", "selection_id"], how="left")
        sp["won"] = sp.won.fillna(0).astype(int)
        taken = b.groupby(["market_id", "selection_id"]).agg(sp_lay_taken=("sp_lay_taken", lambda x: _num(x).max()),
                                                            sp_back_taken=("sp_back_taken", lambda x: _num(x).max()))
        rs = fin.groupby(["market_id", "selection_id"]).runner_status.last()
        nw = b.groupby("market_id").number_of_winners.apply(lambda x: _num(x).max()) if "number_of_winners" in b \
            else pd.Series(dtype=float)
        sp = (sp.merge(taken.reset_index(), on=["market_id", "selection_id"], how="left")
              .merge(rs.rename("final_status").reset_index(), on=["market_id", "selection_id"], how="left"))
        sp["places_paid"] = sp.market_id.map(nw)
        sp["market_type"] = sp.market_id.map(mtype)
        closes.append(sp)
        live = b[(b.polled < b.off) & (b.source.astype(str) != "final")]
        if "inplay" in live:
            live = live[~live.inplay.astype(str).str.lower().isin(["1", "true"])]
        last = live.sort_values("polled").groupby(["market_id", "selection_id"]).last()
        last = last.assign(secs_before_off=(last.off - last.polled).dt.total_seconds())[
            ["back1", "lay1", "sp_near", "sp_far", "secs_before_off"]].reset_index()
        pres.append(last)
    cat = (lambda xs: pd.concat(xs, ignore_index=True).drop_duplicates(["market_id", "selection_id"]) if xs
           else pd.DataFrame(columns=["market_id", "selection_id"]))
    return cat(closes), cat(pres)


def kind_of(led):
    k = led.get("kind", pd.Series("win", index=led.index))
    return k.fillna("win").replace("", "win").astype(str)


def load():
    store, s3 = Store(), s3_client()
    meta = store.get("greyhound/sp_offset/meta.json")
    frozen_cut = json.loads(meta)["cuts"]["lay_bottom10"] if meta else None
    frozen_cuts = json.loads(meta)["cuts"] if meta else None
    lays, rows, recs, paper, impact, days, closes = [], [], [], [], [], [], []
    d = FIRST
    while d <= LAST:
        ds = f"{d:%Y-%m-%d}"
        raw = store.get(f"{LAY}/{ds}/ledger.csv")
        rec = store.get(f"{LAY}/{ds}/reconcile.json")
        pin = store.get(f"{CH}/{ds}.json")
        pin = json.loads(pin) if pin else {}
        close, pre = day_books(d, s3)
        if len(close):
            closes.append(close[["market_id", "selection_id", "bsp", "won", "market_type", "places_paid"]]
                          .merge(pre, on=["market_id", "selection_id"], how="left").assign(day=ds))
        info = {"day": ds, "ledger": raw is not None, "reconcile": rec is not None, "books_runners": int(len(close)),
                "pin_model_month": pin.get("model_month") or pin.get("month"), "pin_cut":
                (pin.get("cuts") or {}).get("lay_bottom10")}
        if rec:
            r = json.loads(rec)
            r["day"] = ds
            recs.append(r)
        if raw:
            led = _ids(pd.read_csv(io.BytesIO(raw), dtype={"market_id": str, "race_id": str}))
            led["kind"] = kind_of(led)
            led["day"] = ds
            rows.append(led)
            lay = led[led.action.astype(str) == "lay"].copy()
            lay = lay.merge(close, on=["market_id", "selection_id"], how="left").merge(
                pre, on=["market_id", "selection_id"], how="left")
            lays.append(lay)
            # every runner in the markets laid, for the BSP against the last book (laid and not laid)
            mk = set(lay.market_id)
            allr = close[close.market_id.isin(mk)].merge(pre, on=["market_id", "selection_id"], how="left")
            laid_keys = set(zip(lay.market_id, lay.selection_id))
            allr["laid"] = [(a, b) in laid_keys for a, b in zip(allr.market_id, allr.selection_id)]
            allr["kind"] = allr.market_id.map(lay.drop_duplicates("market_id").set_index("market_id").kind)
            allr["day"] = ds
            impact.append(allr)
        # the two models' win picks on paper: the frozen cut, and the day's pin cut for the monthly refit
        for name, key, cut in (("frozen", f"{SERVED}/{ds}.csv", frozen_cut),
                               ("monthly", f"{CH}/{ds}.csv", (pin.get("cuts") or {}).get("lay_bottom10"))):
            sraw = store.get(key)
            if not sraw or cut is None or not len(close):
                continue
            sv = _ids(pd.read_csv(io.BytesIO(sraw), dtype={"market_id": str, "race_id": str}))
            sv["s"] = _num(sv.s)
            pk = sv[sv.s <= cut][["market_id", "selection_id", "race_id", "s"]].merge(
                close[["market_id", "selection_id", "bsp", "won"]], on=["market_id", "selection_id"], how="inner")
            paper.append(pk.assign(model=name, day=ds, served=int(len(sv)), cut=cut))
        days.append(info)
        say(f"[{time.time() - T0:6.0f}s] {ds}: ledger={info['ledger']} reconcile={info['reconcile']} "
            f"books={info['books_runners']} pin={info['pin_model_month']} {info['pin_cut']}")
        d += timedelta(days=1)
    cat = lambda xs: pd.concat([x for x in xs if len(x)], ignore_index=True) if any(len(x) for x in xs) \
        else pd.DataFrame()
    return {"lays": cat(lays), "rows": cat(rows), "recs": recs, "paper": cat(paper), "impact": cat(impact),
            "days": days, "frozen_cut": frozen_cut, "frozen_cuts": frozen_cuts, "closes": cat(closes)}


def prep(lays):
    x = lays.copy()
    x["liability"] = _num(x.liability)
    x["bsp"] = _num(x.bsp)
    x["status"] = x.status.astype(str)
    x["period"] = np.where(x.day < SWITCH, "frozen (21 Nov-7 Dec)", "monthly (8 Dec on)")
    ok = (x.status == "PENDING") & (x.bsp > 1)
    x["ok"] = ok
    L, b, w = x.liability, x.bsp, _num(x.won).fillna(0)
    x["gross"] = np.where(ok, np.where(w > 0, -L, L / (b - 1)), np.nan)
    x["var"] = np.where(ok, L ** 2 / (b - 1), np.nan)          # under the SP's own chance 1/BSP
    x["p_sp"] = np.where(ok, 1 / b, np.nan)
    x["band"] = band(x.bsp, x.kind)
    off = pd.to_datetime(x.off_utc, utc=True, errors="coerce")
    x["hour_uk"] = off.dt.tz_convert("Europe/London").dt.hour
    return x


def table(df, cols, floatfmt=2):
    if df is None or not len(df):
        return "no data found"
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].round(floatfmt)
    return "```\n" + (df[cols] if cols else df).to_string(index=False) + "\n```"


def summ(g):
    """A group of lays: n, liability, winners A against E, A/E with its 90% interval by day, gross, ROI, the spread."""
    a = ae(g.day.to_numpy(), _num(g.won).fillna(0).to_numpy(), g.p_sp.to_numpy())
    n, liab, gross = len(g), float(g.liability.sum()), float(g.gross.sum())
    sd = float(np.sqrt(g["var"].sum()))
    return pd.Series({"lays": n, "liability": liab, "A": a.get("A"), "E": a.get("E"), "A_minus_E":
                      (a.get("A") or 0) - (a.get("E") or 0), "ae": a.get("ae"), "ae_lo": a.get("lo"),
                      "ae_hi": a.get("hi"), "gross": gross, "roi_pct": 100 * gross / liab if liab else np.nan,
                      "sd_at_sp": sd, "z_vs_zero": gross / sd if sd else np.nan, "mean_bsp": float(g.bsp.mean())})


def section(title, fn):
    say(f"\n## {title}\n")
    try:
        fn()
    except Exception:
        say("section failed:\n```\n" + traceback.format_exc() + "```")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = load()
    lays = prep(D["lays"]) if len(D["lays"]) else pd.DataFrame()
    rows, paper, imp = D["rows"], D["paper"], D["impact"]
    good = lays[lays.ok] if len(lays) else lays
    lays.to_csv(OUT / "lays.csv", index=False)
    say(f"\n# SP lay loss audit, {FIRST} to {LAST} (greyhound-sp-lay-loss-audit-1220)\n")
    say(f"frozen lay_bottom10 cut {D['frozen_cut']}; days {len(D['days'])}; ledger rows {len(rows)}; lay rows "
        f"{len(lays)}; lays PENDING with a BSP {int(lays.ok.sum()) if len(lays) else 0}")

    def s_record():
        r = pd.DataFrame([{"day": x["day"], "lays": x.get("lays"), "settled": x.get("settled"), "markets":
                           x.get("markets"), "unsettled": len(x.get("unsettled") or []), "net": x.get("profit_net"),
                           "gross": x.get("profit_gross"),
                           "win_net": (x.get("by_kind") or {}).get("win", {}).get("profit_net"),
                           "place_net": (x.get("by_kind") or {}).get("place", {}).get("profit_net"),
                           "win_gross": (x.get("by_kind") or {}).get("win", {}).get("profit_gross"),
                           "place_gross": (x.get("by_kind") or {}).get("place", {}).get("profit_gross"),
                           "liability": x.get("liability_laid")} for x in D["recs"]])
        mine = good.groupby(["day", "kind"]).gross.sum().unstack().add_suffix("_gross_books").reset_index()
        r = r.merge(mine, on="day", how="left")
        r["win_gap"] = r.win_gross - r.get("win_gross_books")
        r["place_gap"] = r.place_gross - r.get("place_gross_books")
        say(table(r, None))
        r.to_csv(OUT / "record.csv", index=False)
        for lab, m in (("all", r.day >= ""), ("frozen days", r.day < SWITCH), ("monthly days", r.day >= SWITCH)):
            s = r[m]
            say(f"\n{lab}: days {len(s)}, net {s.net.sum():.2f} (win {s.win_net.sum():.2f}, place "
                f"{s.place_net.sum():.2f}), liability {s.liability.sum():.0f}, net/liability "
                f"{100 * s.net.sum() / max(s.liability.sum(), 1):.3f}%, losing days {(s.net < 0).sum()}, day mean "
                f"{s.net.mean():.1f}, SD {s.net.std():.1f}")
        say("\n(gap: Betfair's gross less the books' gross for the same lays; near 0 means the books explain the record)")

    def s_luck():
        rows_ = []
        for (per, k), g in good.groupby(["period", "kind"]):
            s = summ(g)
            exp = BENCH[k] * s.liability
            net_books = s.gross - COMM * g.groupby("market_id").gross.sum().clip(lower=0).sum()
            rows_.append({"period": per, "kind": k, **s.to_dict(), "net_books": net_books, "bench_net": exp,
                          "shortfall": net_books - exp, "z_vs_bench": (net_books - exp) / s.sd_at_sp})
        for k, g in good.groupby("kind"):
            s = summ(g)
            exp = BENCH[k] * s.liability
            net_books = s.gross - COMM * g.groupby(["day", "market_id"]).gross.sum().clip(lower=0).sum()
            rows_.append({"period": "all", "kind": k, **s.to_dict(), "net_books": net_books, "bench_net": exp,
                          "shortfall": net_books - exp, "z_vs_bench": (net_books - exp) / s.sd_at_sp})
        t = pd.DataFrame(rows_)
        say(table(t, None))
        t.to_csv(OUT / "luck.csv", index=False)
        say("\nA/E: the laid dogs' winners (placings) against the chances their SP gave; under 1 is the edge. sd_at_sp: "
            "the spread of the period's gross if every dog won at its SP's own chance (L^2/(BSP-1) a lay). z_vs_bench: "
            "the shortfall against the backtest's net ROI (win +1.195%, place +2.354%) in those SDs.")
        # two periods compared: per lay gross over liability, Welch t
        for k, g in good.groupby("kind"):
            a = g[g.day < SWITCH]
            b = g[g.day >= SWITCH]
            ra, rb = a.gross / a.liability, b.gross / b.liability
            se = np.sqrt(ra.var() / len(ra) + rb.var() / len(rb)) if len(ra) > 1 and len(rb) > 1 else np.nan
            say(f"{k}: ROI a lay frozen days {100 * ra.mean():.3f}% (n {len(ra)}) vs monthly days {100 * rb.mean():.3f}% "
                f"(n {len(rb)}); difference {100 * (rb.mean() - ra.mean()):.3f} pts, Welch t {(rb.mean() - ra.mean()) / se:.2f}")

    def s_bands():
        for k in ("win", "place"):
            g = good[good.kind == k]
            t = by(g, ["band", "period"])
            t["share_of_var_pct"] = 100 * t.sd_at_sp ** 2 / t.groupby("period").sd_at_sp.transform(lambda x: (x ** 2).sum())
            say(f"\n### {k}\n")
            say(table(t, ["band", "period", "lays", "A", "E", "ae", "ae_lo", "ae_hi", "gross", "roi_pct",
                          "sd_at_sp", "share_of_var_pct"]))

    def s_tiers():
        g = good.copy()
        g["s"] = _num(g.s)
        # strength within the day's picks: the bottom third, middle, top third of s among the day's lays
        g["strength"] = g.groupby(["day", "kind"]).s.transform(
            lambda x: pd.qcut(x.rank(method="first"), 3, labels=["strongest third", "middle", "weakest third"]))
        t = by(g, ["kind", "period", "strength"])
        say(table(t, ["kind", "period", "strength", "lays", "ae", "ae_lo", "ae_hi", "gross", "roi_pct"]))
        say("\n(strength: the residual s among each day's own lays, lowest s = strongest lay signal)")

    def s_cuts():
        t = pd.DataFrame(D["days"])
        say(table(t, None, 5))

    def s_where():
        for col, top in (("track", 20), ("trap", 8), ("hour_uk", 16)):
            t = by(good, ["kind", col])
            t = t.sort_values(["kind", "lays"], ascending=[True, False]).groupby("kind").head(top)
            say(f"\n### by {col}\n")
            say(table(t, ["kind", col, "lays", "A", "E", "ae", "gross", "roi_pct"]))

    def s_worst():
        r = pd.DataFrame([{"day": x["day"], "net": x.get("profit_net")} for x in D["recs"]])
        worst = r.sort_values("net").head(8).day.tolist()
        t = by(good[good.day.isin(worst)], ["day", "kind"])
        t = t.merge(r, on="day")
        say(table(t.sort_values(["net", "kind"]), ["day", "net", "kind", "lays", "A", "E", "A_minus_E", "gross",
                                                   "sd_at_sp", "z_vs_zero", "mean_bsp"]))
        say("\nEach winner of a lay costs the full liability (GBP50); A_minus_E is the winners beyond the SP's chances.")
        allz = by(good, ["day", "kind"])
        say(f"\nday-kind z_vs_zero over all {len(allz)} day-markets: mean {allz.z_vs_zero.mean():.2f}, SD "
            f"{allz.z_vs_zero.std():.2f}, under -2: {(allz.z_vs_zero < -2).sum()}, over 2: {(allz.z_vs_zero > 2).sum()}")
        allz.to_csv(OUT / "day_kind.csv", index=False)

    def s_holds():
        r = rows.copy()
        r["key"] = list(zip(r.day, r.kind, r.market_id, r.selection_id))
        laid = set(r[r.action == "lay"].key)
        skipped = set(r[r.action == "skip"].key)
        held = r[(r.action == "hold") & ~r.key.isin(laid) & ~r.key.isin(skipped)].drop_duplicates("key")
        say(f"hold rows {int((r.action == 'hold').sum())}; picks held and never laid {len(held)}; skip rows "
            f"{int((r.action == 'skip').sum())}")
        say("\nhold notes (first 60 characters):")
        say(table(r[r.action == "hold"].note.astype(str).str[:60].value_counts().rename_axis("note")
                  .reset_index(name="rows").head(12), None))
        say("\nskip notes:")
        say(table(r[r.action == "skip"].note.astype(str).str[:70].value_counts().rename_axis("note")
                  .reset_index(name="rows").head(12), None))
        # what the held picks would have done: their BSP and result from the books of every runner seen
        ib = D["closes"][["market_id", "selection_id", "bsp", "won"]].drop_duplicates(["market_id", "selection_id"]) \
            if len(D["closes"]) else pd.DataFrame(columns=["market_id", "selection_id", "bsp", "won"])
        h = held.merge(ib, on=["market_id", "selection_id"], how="left")
        h["liability"] = _num(h.liability).fillna(50.0)
        h["bsp"] = _num(h.bsp)
        h = h[h.bsp > 1]
        h["gross"] = np.where(_num(h.won) > 0, -h.liability, h.liability / (h.bsp - 1))
        say(f"\nheld, never laid, with a BSP in a laid market: {len(h)}; gross had they been laid "
            f"{h.gross.sum():.2f}; by kind:")
        say(table(h.groupby(["day", "kind"]).agg(n=("gross", "size"), winners=("won", "sum"), gross=("gross", "sum"))
                  .reset_index(), None))

    def s_paper():
        p = paper.copy()
        p["bsp"] = _num(p.bsp)
        p = p[p.bsp > 1]
        p["liability"] = 50.0
        p["gross"] = np.where(p.won > 0, -50.0, 50.0 / (p.bsp - 1))
        p["var"] = 2500.0 / (p.bsp - 1)
        p["p_sp"] = 1 / p.bsp
        p["period"] = np.where(p.day < SWITCH, "frozen (21 Nov-7 Dec)", "monthly (8 Dec on)")
        t = by(p, ["model", "period"])
        lw = by(good[good.kind == "win"], "period").assign(model="LIVE win lays")
        say(table(pd.concat([t, lw]), ["model", "period", "lays", "A", "E", "ae", "ae_lo", "ae_hi", "gross",
                                       "roi_pct", "sd_at_sp", "mean_bsp"]))
        say("\nPaper: every win pick at the model's cut with a BSP, GBP50 liability, before commission, no holds or "
            "race_intact skips. The live win lays are the trader's own.")
        dd = p.groupby(["day", "model"]).agg(picks=("gross", "size"), gross=("gross", "sum"), served=("served", "max"),
                                             cut=("cut", "first")).unstack("model")
        dd.columns = [f"{a}_{b}" for a, b in dd.columns]
        both = p.pivot_table(index=["day", "market_id", "selection_id"], columns="model", values="gross",
                             aggfunc="size").fillna(0)
        if {"frozen", "monthly"} <= set(both.columns):
            ov = both.groupby(level=0).apply(lambda x: pd.Series({
                "both": int(((x.frozen > 0) & (x.monthly > 0)).sum()), "frozen_only": int(((x.frozen > 0) & (x.monthly == 0)).sum()),
                "monthly_only": int(((x.frozen == 0) & (x.monthly > 0)).sum())}))
            dd = dd.join(ov)
        say("\n" + table(dd.reset_index(), None, 5))

    def s_impact():
        x = imp.copy()
        for c in ("bsp", "back1", "lay1", "sp_near", "sp_lay_taken", "sp_back_taken", "secs_before_off"):
            x[c] = _num(x.get(c))
        x = x[(x.bsp > 1) & (x.back1 > 1) & (x.lay1 > 1)]
        x["mid"] = np.sqrt(x.back1 * x.lay1)
        x["log_bsp_mid"] = np.log(x.bsp / x.mid)
        x["log_bsp_back"] = np.log(x.bsp / x.back1)
        x["band"] = band(x.bsp, x.kind)
        t = x.groupby(["kind", "band", "laid"]).agg(n=("bsp", "size"), log_bsp_over_mid=("log_bsp_mid", "mean"),
                                                   log_bsp_over_back=("log_bsp_back", "mean"),
                                                   secs_before_off=("secs_before_off", "median")).reset_index()
        say(table(t, None, 4))
        say("\n(above 0: the SP longer than the last book's mid; a lay at the SP pays more when the SP is longer. "
            "Laid against not laid in the same markets and SP band.)")
        lx = good.copy()
        lx["sp_lay_taken"] = _num(lx.sp_lay_taken)
        lx["share"] = lx.liability / lx.sp_lay_taken
        s = lx[lx.sp_lay_taken > 0].groupby(["kind", "band"]).agg(n=("share", "size"), median_share=("share", "median"),
                                                                 p90_share=("share", lambda v: v.quantile(0.9))).reset_index()
        say("\nour liability as a share of the liability Betfair took at SP on that runner (ours included):")
        say(table(s, None, 3))

    def s_checks():
        r = rows.copy()
        lay = r[r.action == "lay"].copy()
        say(f"lay rows {len(lay)}; by status: {lay.status.astype(str).value_counts().to_dict()}")
        p = lay[lay.status.astype(str) == "PENDING"]
        dup = p.duplicated(["day", "kind", "market_id", "selection_id"], keep=False)
        say(f"the same runner laid twice in one market: {int(dup.sum())} rows")
        sto = _num(p.seconds_to_off)
        say(f"lays under 20 s before the off: {int((sto < 20).sum())}; seconds before the off, min {sto.min():.0f}, "
            f"median {sto.median():.0f}")
        say(f"liabilities laid: {_num(p.liability).value_counts().to_dict()}")
        L = lays
        pl = L[(L.kind == 'place') & (L.status == 'PENDING')]
        say(f"place lays in markets paying 3 or more places: {int((_num(pl.places_paid) >= 3).sum())} "
            f"(by day: {pl[_num(pl.places_paid) >= 3].day.value_counts().sort_index().to_dict()})")
        rem = L[(L.status == 'PENDING') & L.final_status.astype(str).isin(["REMOVED", "REMOVED_VACANT"])]
        say(f"lays on runners removed at the off: {len(rem)}")
        say(f"lays with no settled BSP in the books: {int(((L.status == 'PENDING') & ~(L.bsp > 1)).sum())}")
        say(f"models in the lay rows: {p.groupby('model').day.agg(['min', 'max', 'size']).reset_index().to_dict('records')}")
        blocks = r[r.action.isin(["block", "alert"])]
        say(f"block/alert rows: {len(blocks)} {blocks[['day', 'action', 'note']].to_dict('records')[:10]}")
        if len(blocks):
            first_block = blocks[blocks.action == 'block'].groupby('day').time_utc.min()
            after = p[p.day.map(first_block).notna() & (p.time_utc > p.day.map(first_block))]
            say(f"lays after a block row on its day: {len(after)}")
        mism = p[(p.day >= SWITCH) & ~p.model.astype(str).str.startswith("monthly")]
        say(f"lays on monthly days not from the monthly model: {len(mism)}")

    def s_changes():
        g = good.copy()
        r = rows.copy()
        t = g.groupby(["day", "kind"]).agg(lays=("gross", "size"), mean_bsp=("bsp", "mean"),
                                           med_bsp=("bsp", "median"), A=("won", "sum"), E=("p_sp", "sum"),
                                           gross=("gross", "sum"), mean_s=("s", lambda v: _num(v).mean())).reset_index()
        t["A_minus_E"] = t.A - t.E
        t = t.pivot(index="day", columns="kind")
        t.columns = [f"{b}_{a}" for a, b in t.columns]
        h = r.groupby("day").action.value_counts().unstack().fillna(0)
        t = t.join(h[[c for c in ("hold", "skip", "block", "alert") if c in h]])
        pl = g[g.kind == "place"]
        t["place_share_under_1.5"] = pl.groupby("day").bsp.apply(lambda v: (v < 1.5).mean())
        t["cum_A_minus_E_win"] = t.get("win_A_minus_E").cumsum()
        t["cum_A_minus_E_place"] = t.get("place_A_minus_E").cumsum()
        say(table(t.reset_index(), None, 3))
        t.to_csv(OUT / "changes_by_day.csv")
        pk = paper[paper.model == "monthly"].groupby("day").agg(picks=("s", "size"), served=("served", "max"))
        pk["share"] = pk.picks / pk.served
        say("\nmonthly model's picks with a BSP as a share of its served runners:")
        say(table(pk.reset_index(), None, 4))

    section("1. The record against Betfair (reconcile.json) and the books", s_record)
    section("2. Luck against edge, by period and market", s_luck)
    section("3. SP bands", s_bands)
    section("4. Pick strength", s_tiers)
    section("5. The day's model and cut", s_cuts)
    section("6. Tracks, traps, hours", s_where)
    section("7. The worst days", s_worst)
    section("8. Holds and skips", s_holds)
    section("9. Frozen against monthly win picks on paper", s_paper)
    section("10. The BSP against the last book (our lay moving the SP)", s_impact)
    section("11. Execution checks", s_checks)
    section("12. What changed, day by day", s_changes)

    def s_control():
        # Section 10 compares laid runners with every other runner, so the model's choice of dog and our own money
        # are mixed. Here the laid picks are set against picks the trader never laid (the other model's picks on
        # paper, WIN markets; and the ledger's held or skipped picks, both markets), in the same SP band: a gap
        # between them is our lay moving the SP, not the selection.
        c = D["closes"].copy()
        for col in ("bsp", "back1", "lay1"):
            c[col] = _num(c[col])
        c = c[(c.bsp > 1) & (c.back1 > 1) & (c.lay1 > 1)]
        c["kind"] = np.where(c.market_type.astype(str).str.upper() == "PLACE", "place", "win")
        c["lbm"] = np.log(c.bsp / np.sqrt(c.back1 * c.lay1))
        c["lbb"] = np.log(c.bsp / c.back1)
        c["band"] = band(c.bsp, c.kind)
        r = rows.copy()
        laid = set(zip(r[r.action == "lay"].day, r[r.action == "lay"].market_id, r[r.action == "lay"].selection_id))
        notlaid = r[r.action.isin(["hold", "skip"])]
        notlaid = set(zip(notlaid.day, notlaid.market_id, notlaid.selection_id)) - laid
        pp = set(zip(paper.day, paper.market_id, paper.selection_id)) - laid
        key = list(zip(c.day, c.market_id, c.selection_id))
        c["group"] = np.select([pd.Series(key).isin(laid).to_numpy(), pd.Series(key).isin(pp).to_numpy(),
                                pd.Series(key).isin(notlaid).to_numpy()],
                               ["laid", "picked, not laid (paper)", "picked, held or skipped"], "not picked")
        t = c.groupby(["kind", "band", "group"]).agg(n=("bsp", "size"), log_bsp_over_mid=("lbm", "mean"),
                                                    log_bsp_over_back=("lbb", "mean")).reset_index()
        say(table(t, None, 4))
        for k in ("win", "place"):
            x = c[c.kind == k]
            for g in ("picked, not laid (paper)", "picked, held or skipped", "not picked"):
                for col, lab in (("lbm", "log(BSP / mid)"), ("lbb", "log(BSP / best back)")):
                    # band-matched difference: laid less the group, weighted by the laid lays in each band
                    a = x[x.group == "laid"].groupby("band")[col].agg(["mean", "size"]).add_suffix("_laid")
                    b = x[x.group == g].groupby("band")[col].agg(["mean", "size", "std"]).add_suffix("_ctl")
                    j = a.join(b, how="inner")
                    j = j[j["size_ctl"] >= 5]
                    if not len(j):
                        say(f"{k}: laid against '{g}': no data found")
                        continue
                    w = j["size_laid"] / j["size_laid"].sum()
                    diff = float((w * (j["mean_laid"] - j["mean_ctl"])).sum())
                    se = float(np.sqrt((w ** 2 * (j["std_ctl"] ** 2 / j["size_ctl"])).sum()))
                    say(f"{k}: laid less '{g}', {lab} band-matched {diff:+.4f} (control-side SE {se:.4f}; "
                        f"laid {int(j['size_laid'].sum())}, control {int(j['size_ctl'].sum())})")

    section("13. Control: laid picks against picks never laid (our lay moving the SP)", s_control)
    say(f"\n[done in {time.time() - T0:.0f}s]")


if __name__ == "__main__":
    main()
