"""The live SP lay and the residual behind it, against the result (read-only; the owner, 7 Dec 2026: "add the
calibration check"; ledger greyhound-sp-lay-calibration-1207, descriptive, 0 trials).

The sharpest test of the lay's edge is not its profit but whether the dogs it lays win less often than their SP says.
Profit at GBP50 a lay swings by a few hundred pounds a day; the count of winners against the SP's own chances is the
same question with less noise, and the residual can be scored on every runner it priced, not only the tenth it lays.

For each completed UK day from ``--from`` (default 21 Nov 2026, the first live day) to ``--to`` (default yesterday):

1. **The live lays** (S3 sources/greyhound/sp_lay/live/<day>/ledger.csv, rows ``lay`` with status PENDING, win and
   place apart) against the settled books (greyhound/fav_back.py ``closing``: the recorder's, else the live-key
   record's final BSP and WINNER): A, the winners (placed, in a place market); E, the sum of 1/BSP, the chance the SP
   gives; A/E with its 90% interval by day (research/greyhound/sp_harness.py ``ratio_t``) and the binomial z,
   (A - E) / sqrt(sum p(1 - p)). Below 1, the laid dogs win less often than the SP says: the edge. Split by day
   (running), by SP band and by pick strength (the bottom 2%, 2-5%, 5-10% of the frozen residual: its own cuts). Beside
   it the gross return of a lay risking 1 at the SP (-1 if it wins, else 1 / (BSP - 1); before commission). Split by
   the model the ledger names too (greyhound/sp_lay.py CONFIG model): the overnight blend, the monthly refit or the
   frozen model. The blend has one cut, so its lays carry no pick-strength tier.
2. **The residual on every runner it served** (sources/greyhound/sp_offset/served/<day>.csv, the frozen model; and
   challenger/served/<day>.csv, the monthly refit, from 1 Dec), in races wholly priced at the SP with one winner: the
   SP's chance normalised in the race, p, and the model's, q = the race softmax of log p + s (sp_offset.py: the
   residual is a score on top of the BSP's log chance, so centring it changes nothing). Per race the winner's
   log-loss gain, -log p - (-log q) (above 0, the residual adds to the SP; the study's three test folds read +0.000577,
   +0.00114 and +0.000959 a race, ledger greyhound-residual-strategies-1121), with its 90% interval by day; A/E by
   decile of s against p and against q (a residual that works has A/E under 1 in the low deciles and over 1 in the
   high, and q closer to A than p); the paper picks (s at or under the frozen lay_bottom10 cut) whatever was laid.
3. **Frozen against challenger** on the races both served and both had wholly priced: each one's gain a race and the
   difference, with its 90% interval by day. A monitor beside greyhound-sp-offset-challenger-1130, not a gate.

S3 reads only (no Betfair key, nothing written to S3). Writes ``--out``/{report.json, report.md}.

    python -m research.greyhound.sp_lay_calibration --out out/sp_lay_calibration
"""

from __future__ import annotations

import argparse
import io
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TAG = "greyhound-sp-lay-calibration-1207"
FIRST_DAY = "2026-11-21"
LAY_PREFIX = "greyhound/sp_lay/live"
SERVED = "greyhound/sp_offset/served"
CH_SERVED = "greyhound/sp_offset/challenger/served"
META_KEY = "greyhound/sp_offset/meta.json"
SP_BANDS = (1.0, 3.0, 5.0, 8.0, 12.0, 20.0, np.inf)        # research/greyhound/sp_lay_review.py WIN_BANDS
PLACE_BANDS = (1.0, 1.5, 2.0, 3.0, 5.0, np.inf)            # sp_lay_review.py PLACE_BANDS
TIERS = (("bottom2", "lay_bottom2"), ("2-5", "lay_bottom5"), ("5-10", "lay_bottom10"))
Z90 = 1.6448536


def _ids(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(market_id=d.market_id.astype(str), selection_id=pd.to_numeric(d.selection_id, errors="coerce"))


def ae(day, won, p) -> dict:
    """Winners against the chances given: n, A, E, A/E with its 90% interval by day, and the binomial z."""
    from research.greyhound.sp_harness import ratio_t
    won, p = np.asarray(won, float), np.asarray(p, float)
    if not len(p):
        return {"n": 0}
    v = float((p * (1 - p)).sum())
    r = ratio_t(day, won, p)
    return {"n": int(len(p)), "A": int(won.sum()), "E": round(float(p.sum()), 2),
            "ae": None if r["ratio"] is None else round(r["ratio"], 4),
            "lo": None if r["lo"] is None else round(r["lo"], 4), "hi": None if r["hi"] is None else round(r["hi"], 4),
            "z": round(float((won.sum() - p.sum()) / np.sqrt(v)), 2) if v > 0 else None, "days": r["days"]}


def lay_gross(bsp, won) -> np.ndarray:
    """A lay risking 1 at the SP, before commission: -1 if the dog wins (or places), else the stake 1 / (BSP - 1)."""
    bsp, won = np.asarray(bsp, float), np.asarray(won, float)
    return np.where(won > 0, -1.0, 1.0 / (bsp - 1.0))


def tier(s: pd.Series, cuts: dict) -> pd.Series:
    """The pick-strength tier of each residual at or under the lay_bottom10 cut (None above it)."""
    out = pd.Series(None, index=s.index, dtype=object)
    for name, key in reversed(TIERS):                       # the widest first, the narrowest overwrites
        out[s <= cuts[key]] = name
    return out


def live_frame(ledger: pd.DataFrame, close: pd.DataFrame, day: str,
               action: str = "lay", status: str = "PENDING") -> tuple[pd.DataFrame, dict]:
    """The day's laid runners (status PENDING) with their settled SP and result; and the lays with no settled book.
    ``action`` 'paper_place', ``status`` 'PAPER': the place lays kept on paper from 21 Dec 2026 (the owner; ledger
    greyhound-sp-lay-place-paper-1221), no order sent, read the same way."""
    if ledger is None or not len(ledger):
        return pd.DataFrame(), {"lays": 0, "no_book": 0}
    lays = ledger[(ledger.action.astype(str) == action) & (ledger.status.astype(str) == status)].copy()
    if not len(lays):
        return pd.DataFrame(), {"lays": 0, "no_book": 0}
    lays["kind"] = lays.get("kind", pd.Series("win", index=lays.index)).fillna("win").replace("", "win").astype(str)
    lays = _ids(lays)
    cl = _ids(close)[["market_id", "selection_id", "bsp", "won"]]
    j = lays.merge(cl, on=["market_id", "selection_id"], how="left")
    j["bsp"] = pd.to_numeric(j.bsp, errors="coerce")
    ok = j.bsp > 1
    cols = [c for c in ("kind", "market_id", "selection_id", "track", "s", "bsp", "won", "model") if c in j]
    return (j[ok][cols].assign(day=day, s=pd.to_numeric(j[ok].get("s"), errors="coerce")),
            {"lays": int(len(j)), "no_book": int((~ok).sum())})


def model_frame(served: pd.DataFrame, close: pd.DataFrame, day: str) -> tuple[pd.DataFrame, dict]:
    """The served runners in races wholly priced at the SP with one winner: the SP's chance p normalised in the race
    and the model's q, the race softmax of log p + s."""
    from greyhound.model import _race_softmax, _starts
    if served is None or not len(served) or close is None or not len(close):
        return pd.DataFrame(), {"races_served": 0, "races_scored": 0}
    s = _ids(served.assign(race_id=served.race_id.astype(str)))
    j = s.merge(_ids(close)[["market_id", "selection_id", "bsp", "won"]], on=["market_id", "selection_id"], how="left")
    j["bsp"] = pd.to_numeric(j.bsp, errors="coerce")
    j["won"] = pd.to_numeric(j.won, errors="coerce")
    g = j.groupby("race_id")
    keep = g.bsp.transform(lambda x: bool((x > 1).all())).astype(bool) & g.won.transform("sum").eq(1)
    k = j[keep.to_numpy()].sort_values(["race_id", "trap"] if "trap" in j else ["race_id"]).reset_index(drop=True)
    counts = {"races_served": int(j.race_id.nunique()), "races_scored": int(k.race_id.nunique())}
    if not len(k):
        return pd.DataFrame(), counts
    inv = 1.0 / k.bsp.to_numpy(float)
    k["p"] = inv / k.groupby("race_id").bsp.transform(lambda x: (1.0 / x).sum()).to_numpy(float)
    starts = _starts(k.race_id.to_numpy())
    k["q"] = _race_softmax(np.log(k.p.to_numpy(float)) + k.s.to_numpy(float), starts)
    cols = [c for c in ("race_id", "market_id", "selection_id", "track", "s", "bsp", "won", "p", "q") if c in k]
    return k[cols].assign(day=day), counts


def race_gain(frame: pd.DataFrame) -> pd.DataFrame:
    """Per race the winner's log-loss under the SP and under the model, and the gain (SP's less the model's)."""
    w = frame[frame.won > 0]
    return pd.DataFrame({"day": w.day.to_numpy(), "race_id": w.race_id.to_numpy(),
                         "gain": (-np.log(w.p.to_numpy(float))) - (-np.log(w.q.to_numpy(float)))})


def mean_by_day(day, x) -> dict:
    from research.greyhound.sp_harness import ratio_t
    x = np.asarray(x, float)
    r = ratio_t(day, x, np.ones_like(x))
    rnd = (lambda v: None if v is None else round(float(v), 6))
    return {"races": int(len(x)), "days": r["days"], "mean": rnd(r["ratio"]), "lo": rnd(r["lo"]), "hi": rnd(r["hi"]),
            "t": None if r["t"] is None else round(float(r["t"]), 2)}


def deciles(frame: pd.DataFrame, q: int = 10) -> list[dict]:
    """A/E against the SP (p) and against the model (q) by decile of the residual, pooled over the days."""
    if not len(frame):
        return []
    b = pd.qcut(frame.s.rank(method="first"), q, labels=False)
    out = []
    for i, g in frame.groupby(b):
        out.append({"decile": int(i) + 1, "s_from": round(float(g.s.min()), 4), "s_to": round(float(g.s.max()), 4),
                    **{k: v for k, v in ae(g.day, g.won, g.p).items() if k in ("n", "A", "E", "ae", "lo", "hi", "z")},
                    "E_model": round(float(g.q.sum()), 2),
                    "ae_model": round(float(g.won.sum() / g.q.sum()), 4) if g.q.sum() > 0 else None})
    return out


def live_read(frame: pd.DataFrame, cuts: dict | None) -> dict:
    """The live lays' A/E, win and place apart: overall, by day (running), by SP band, by pick tier."""
    out: dict = {}
    for kind, g in frame.groupby("kind"):
        bands = PLACE_BANDS if kind == "place" else SP_BANDS
        r = {"all": ae(g.day, g.won, 1.0 / g.bsp)}
        r["gross_per_lay"] = round(float(lay_gross(g.bsp, g.won).mean()), 4)
        run = []
        for d in sorted(g.day.unique()):
            upto = g[g.day <= d]
            one = g[g.day == d]
            run.append({"day": d, "n": int(len(one)), "A": int(one.won.sum()), "E": round(float((1 / one.bsp).sum()), 2),
                        "running_ae": round(float(upto.won.sum() / (1 / upto.bsp).sum()), 4)})
        r["by_day"] = run
        band = pd.cut(g.bsp, bands, right=False)
        r["by_sp_band"] = [{"band": str(k), **ae(x.day, x.won, 1.0 / x.bsp),
                            "gross_per_lay": round(float(lay_gross(x.bsp, x.won).mean()), 4)}
                           for k, x in g.groupby(band, observed=True)]
        if "model" in g:
            who = g["model"].fillna("").astype(str).str.split(" ").str[0].replace("", "frozen")   # none: before 8 Dec
            r["by_model"] = [{"model": k, **ae(x.day, x.won, 1.0 / x.bsp),
                              "gross_per_lay": round(float(lay_gross(x.bsp, x.won).mean()), 4)} for k, x in g.groupby(who)]
        if "tier" in g:                                # each day's own cuts (the monthly refit's from 8 Dec 2026)
            t = g["tier"]
            r["by_tier"] = [{"tier": k, **ae(x.day, x.won, 1.0 / x.bsp)} for k, x in g.groupby(t) if len(x)]
        elif cuts and "s" in g and g.s.notna().any():
            t = tier(g.s, cuts)
            r["by_tier"] = [{"tier": k, **ae(x.day, x.won, 1.0 / x.bsp)} for k, x in g.groupby(t) if len(x)]
        out[kind] = r
    return out


def model_read(frame: pd.DataFrame, cuts: dict | None) -> dict:
    if not len(frame):
        return {"races": 0}
    g = race_gain(frame)
    res = {"gain": mean_by_day(g.day, g.gain), "all_runners": ae(frame.day, frame.won, frame.p),
           "deciles": deciles(frame)}
    if cuts:
        pk = frame[frame.s <= cuts["lay_bottom10"]]
        res["paper_lay_picks"] = {**ae(pk.day, pk.won, pk.p), "gross_per_lay": round(float(lay_gross(pk.bsp, pk.won).mean()), 4)
                                  if len(pk) else None}
    return res


def paired(frozen: pd.DataFrame, chall: pd.DataFrame) -> dict:
    """Frozen against challenger on the races both scored: each one's gain a race and the difference."""
    if not len(frozen) or not len(chall):
        return {"races": 0}
    a, b = race_gain(frozen), race_gain(chall)
    j = a.merge(b, on=["day", "race_id"], suffixes=("_frozen", "_challenger"))
    if not len(j):
        return {"races": 0}
    return {"frozen": mean_by_day(j.day, j.gain_frozen), "challenger": mean_by_day(j.day, j.gain_challenger),
            "difference": mean_by_day(j.day, j.gain_challenger - j.gain_frozen)}


def _csv(store, key: str) -> pd.DataFrame | None:
    raw = store.get(key)
    return pd.read_csv(io.BytesIO(raw), dtype={"market_id": str, "race_id": str}) if raw else None


def run(store, first: date, last: date, s3=None, closing=None) -> dict:
    from greyhound.fav_back import closing as fav_closing
    closing = closing or fav_closing
    meta_raw = store.get(META_KEY)
    cuts = json.loads(meta_raw)["cuts"] if meta_raw else None
    lives, papers, frozen, chall, days = [], [], [], [], []
    d = first
    while d <= last:
        ds = f"{d:%Y-%m-%d}"
        close = closing(d, s3=s3)
        row: dict = {"day": ds, "settled_runners": int(len(close))}
        if len(close):
            led = _csv(store, f"{LAY_PREFIX}/{ds}/ledger.csv")
            lf, lc = live_frame(led, close, ds)
            if len(lf) and "s" in lf:
                # the day's lays came from the model its ledger names: the monthly refit (the owner, 7 Dec 2026) is
                # tiered by that day's own cuts (its pin), the frozen model by the frozen cuts; the blend has no tiers
                monthly = led is not None and "model" in led and led.model.astype(str).str.startswith("monthly").any()
                pin = store.get(f"{CH_SERVED}/{ds}.json") if monthly else None
                blend = led is not None and "model" in led and led.model.astype(str).str.startswith("blend").any()
                day_cuts = json.loads(pin)["cuts"] if pin else (None if monthly or blend else cuts)
                lf = lf.assign(tier=tier(lf.s, day_cuts) if day_cuts else pd.Series(pd.NA, index=lf.index))
            ff, fc = model_frame(_csv(store, f"{SERVED}/{ds}.csv"), close, ds)
            cf, cc = model_frame(_csv(store, f"{CH_SERVED}/{ds}.csv"), close, ds)
            pf, pc = live_frame(led, close, ds, action="paper_place", status="PAPER")
            row.update({"live": lc, "place_paper": pc, "frozen": fc, "challenger": cc})
            lives.append(lf)
            papers.append(pf)
            frozen.append(ff)
            chall.append(cf)
        else:
            row["note"] = "no data found: no settled books"
        days.append(row)
        d += timedelta(days=1)
    cat = (lambda xs: pd.concat([x for x in xs if len(x)], ignore_index=True) if any(len(x) for x in xs)
           else pd.DataFrame())
    live, fz, ch, pp = cat(lives), cat(frozen), cat(chall), cat(papers)
    return {"tag": TAG, "from": f"{first}", "to": f"{last}", "days": days, "cuts": cuts,
            "live": live_read(live, cuts) if len(live) else {},
            "place_paper": live_read(pp, None).get("place", {}) if len(pp) else {}, "frozen": model_read(fz, cuts),
            "challenger": model_read(ch, cuts), "paired": paired(fz, ch)}


def _ae_line(r: dict) -> str:
    if not r or not r.get("n"):
        return "no data found"
    return (f"n {r['n']:,}, winners {r['A']:,} against {r['E']:,} expected: A/E **{r['ae']}** "
            f"(90% {r['lo']} to {r['hi']}, {r['days']} days), z {r['z']}")


def markdown(res: dict) -> str:
    L = [f"## The SP lay and its residual against the result ({res['from']} to {res['to']}; {res['tag']})", "",
         "A/E is the winners (placed, in a place market) over the chances the SP gave: under 1, the dogs win less "
         "often than the SP says, the lay's edge. Gain is the winner's log-loss a race, the SP's less the model's "
         "(study folds +0.000577, +0.00114, +0.000959).", ""]
    for kind in ("win", "place"):
        r = res.get("live", {}).get(kind)
        if not r:
            L += [f"**Live {kind} lays**: no data found", ""]
            continue
        L += [f"**Live {kind} lays**: {_ae_line(r['all'])}; gross a lay risking 1 {r['gross_per_lay']:+.4f}", "",
              "| SP band | n | A | E | A/E | 90% | gross a lay |", "|---|---|---|---|---|---|---|"]
        L += [f"| {b['band']} | {b['n']} | {b['A']} | {b['E']} | {b['ae']} | {b['lo']} to {b['hi']} | {b['gross_per_lay']:+.4f} |"
              for b in r["by_sp_band"]]
        if r.get("by_model"):
            L += ["", "| Model | n | A | E | A/E | 90% | gross a lay |", "|---|---|---|---|---|---|---|"]
            L += [f"| {m['model']} | {m['n']} | {m['A']} | {m['E']} | {m['ae']} | {m['lo']} to {m['hi']} | "
                  f"{m['gross_per_lay']:+.4f} |" for m in r["by_model"]]
        if r.get("by_tier"):
            L += ["", "| Tier | n | A | E | A/E | 90% |", "|---|---|---|---|---|---|"]
            L += [f"| {t['tier']} | {t['n']} | {t['A']} | {t['E']} | {t['ae']} | {t['lo']} to {t['hi']} |" for t in r["by_tier"]]
        L += ["", "| Day | n | A | E | running A/E |", "|---|---|---|---|---|"]
        L += [f"| {x['day']} | {x['n']} | {x['A']} | {x['E']} | {x['running_ae']} |" for x in r["by_day"]]
        L += [""]
    r = res.get("place_paper")
    if r:
        L += [f"**Paper place lays** (no order sent from 21 Dec 2026, the owner; the trader's own place decisions at the "
              f"settled place SP): {_ae_line(r['all'])}; gross a lay risking 1 {r['gross_per_lay']:+.4f}", "",
              "| SP band | n | A | E | A/E | 90% | gross a lay |", "|---|---|---|---|---|---|---|"]
        L += [f"| {b['band']} | {b['n']} | {b['A']} | {b['E']} | {b['ae']} | {b['lo']} to {b['hi']} | {b['gross_per_lay']:+.4f} |"
              for b in r["by_sp_band"]]
        L += ["", "| Day | n | A | E | running A/E |", "|---|---|---|---|---|"]
        L += [f"| {x['day']} | {x['n']} | {x['A']} | {x['E']} | {x['running_ae']} |" for x in r["by_day"]]
        L += [""]
    else:
        L += ["**Paper place lays** (from 21 Dec 2026): no data found", ""]
    for name in ("frozen", "challenger"):
        m = res.get(name) or {}
        if not m.get("gain"):
            L += [f"**The {name} residual, every runner served**: no data found", ""]
            continue
        g = m["gain"]
        L += [f"**The {name} residual, every runner served**: gain a race {g['mean']:+.6f} (90% {g['lo']} to {g['hi']}, "
              f"t {g['t']}; {g['races']:,} races, {g['days']} days); all runners {_ae_line(m['all_runners'])}"]
        if m.get("paper_lay_picks"):
            L += [f"; paper lay picks {_ae_line(m['paper_lay_picks'])}"]
        L += ["", "| Decile of s | s | n | A | E (SP) | A/E (SP) | 90% | E (model) | A/E (model) |",
              "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {x['decile']} | {x['s_from']} to {x['s_to']} | {x['n']} | {x['A']} | {x['E']} | {x['ae']} | "
              f"{x['lo']} to {x['hi']} | {x['E_model']} | {x['ae_model']} |" for x in m["deciles"]]
        L += [""]
    p = res.get("paired") or {}
    if p.get("difference"):
        L += [f"**Frozen against challenger, the same races** ({p['difference']['races']:,} races, "
              f"{p['difference']['days']} days): gain a race frozen {p['frozen']['mean']:+.6f}, challenger "
              f"{p['challenger']['mean']:+.6f}, difference {p['difference']['mean']:+.6f} "
              f"(90% {p['difference']['lo']} to {p['difference']['hi']})", ""]
    missing = [x["day"] for x in res["days"] if x.get("note")]
    if missing:
        L += [f"Days with no settled books: {', '.join(missing)}", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    from zoneinfo import ZoneInfo
    from sources.common import Store
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="first", default=FIRST_DAY, help="first UK day, YYYY-MM-DD")
    ap.add_argument("--to", dest="last", help="last UK day, YYYY-MM-DD (default yesterday)")
    ap.add_argument("--out", default="out/sp_lay_calibration")
    a = ap.parse_args(argv)
    yday = datetime.now(ZoneInfo("Europe/London")).date() - timedelta(days=1)
    last = min(date.fromisoformat(a.last), yday) if a.last else yday
    res = run(Store(), date.fromisoformat(a.first), last)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = markdown(res)
    (out / "report.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "report.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
