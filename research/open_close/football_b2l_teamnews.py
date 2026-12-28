"""Team news and the line-up surprise in the live back-to-lay move model.

racing² football research, 30 Nov 2026 (the owner: "work on all items"; items: team news in the move model, the
line-up surprise in the 15-minute cell). Registered as ``football-b2l-teamnews-1130`` in reports/research_ledger.jsonl
before its run. The live-feed move model (``football_b2l_live_model``) reads prices only. The lab's 161 team columns
overfitted it (``football-bf-lab-join-1124``: -0.36 points overall, +0.8 to +1.2 at 2-6 hours); this tries the lean
team-news set and the one line-up number instead, on the Betfair events linked to an API-Football fixture
(``gold/link``):

- ``teamnews`` (every checkpoint): the expected eleven's goals plus-minus, the regulars missing from the last
  match, how many, the rotation, the expected eleven's minutes in the last 7 days; home less away, as known on the
  match's collection day (``football.player_ratings.team_news``, goals plus-minus ratings fitted on matches before
  the month);
- ``surprise`` (the 15-minute checkpoint only, when the elevens are out on either feed): the confirmed eleven's goals
  plus-minus less the expected eleven's, home less away (``football.player_ratings.surprise``);
- ``both``.

Each arm walk-forward by month on the same linked rows as the price-only model; the change in move skill paired by
day (overall and by checkpoint), and the four live cells' returns (a tick worse each side, 2% commission; odd months
find, even months confirm; the deflated Sharpe with every football rule counted). An arm keeps its place only if
its skill change's 95% interval is above zero.

    python -m research.open_close.football_b2l_teamnews --out-json out/b2l_teamnews.json
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TAG = "football-b2l-teamnews-1130"
TEAMNEWS = ["tn_gpm_exp_diff", "tn_absent_gpm_diff", "tn_absent_n_diff", "tn_rotation_diff", "ld_load7_diff"]
SURPRISE = ["lu_gpm_surprise"]
SURPRISE_CP = 15


def team_tables(store, months_from: str) -> tuple[pd.DataFrame, dict]:
    """Per API-Football fixture: the team-news columns and the line-up surprise (home less away)."""
    from football import player_ratings as pr
    hm = store.get_parquet("api_football/history_matches.parquet")
    hp = store.get_parquet("api_football/history_players.parquet")
    he = store.get_parquet("api_football/history_events.parquet")
    if any(x is None for x in (hm, hp, he)):
        return pd.DataFrame(), {"status": "no data found (api_football history tables)"}
    m = hm[["apif_fixture_id", "kickoff_utc"]].copy()
    m["date"] = pd.to_datetime(m["kickoff_utc"], utc=True, errors="coerce").dt.tz_localize(None)
    m = m.dropna(subset=["date"])
    sti = pr.stints(hp, he).merge(m[["apif_fixture_id", "date"]], on="apif_fixture_id")
    gpm = pr.monthly(m, functools.partial(pr.fit_gpm, sti), months_from)
    recent = m[m["date"] >= pd.Timestamp(months_from)]
    tn = pr.team_news(recent, hp, he, {}, gpm)
    from research.open_close.football_lineup_late_move import clean_sides
    st = clean_sides(pr.starters(hp)[lambda x: x["apif_fixture_id"].isin(recent["apif_fixture_id"])])
    s = pr.surprise(recent[recent["apif_fixture_id"].isin(st["apif_fixture_id"])], st, gpm, "gpm")
    s = s.rename(columns={"gpm_surprise": "lu_gpm_surprise"})[["apif_fixture_id", "lu_gpm_surprise"]]
    t = tn[["apif_fixture_id"] + TEAMNEWS].merge(s, on="apif_fixture_id", how="outer")
    return t, {"fixtures_teamnews": int(len(tn)), "fixtures_surprise": int(len(s)),
               "players_rated_last_month": len(gpm[max(gpm)]) if gpm else 0}


def join(d: pd.DataFrame, link: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    """Betfair rows of linked events with their fixture's columns, each turned the event's way round (``swapped``:
    the fixture lists the sides the other way), the surprise blanked before the 15-minute checkpoint."""
    lk = link[link["linked"].astype(bool)][["event_id", "apif_fixture_id", "swapped"]].drop_duplicates("event_id")
    out = d.merge(lk, on="event_id", how="inner").merge(t, on="apif_fixture_id", how="inner")
    flip = np.where(out["swapped"].astype(bool).to_numpy(), -1.0, 1.0)
    for c in TEAMNEWS + SURPRISE:
        out[c] = out[c].astype(float) * flip
    out.loc[out["cp_min"] > SURPRISE_CP, SURPRISE] = np.nan
    return out.reset_index(drop=True)


def run(store) -> dict:
    from research.open_close import football_b2l_live_model as lm
    from research.open_close import football_bf_close_model as bf
    from research.open_close.football_strategy_100 import rules_counted
    d, _full, live = lm.frame(store)
    link = bf.read_rows(store, "gold/link", ["event_id", "linked", "apif_fixture_id", "swapped"], horizons=False)
    if link is None:
        return {"tag": TAG, "status": "no data found: gold/link is not built"}
    first = pd.to_datetime(d["kickoff"], utc=True).min().strftime("%Y-%m")
    t, meta = team_tables(store, first)
    if t.empty:
        return {"tag": TAG, **meta}
    j = join(d, link.to_pandas(), t)
    n_rules = rules_counted()
    res = {"tag": TAG, **meta, "rows_all": int(len(d)), "rows_linked": int(len(j)),
           "events_linked": int(j["event_id"].nunique()), "n_rules": n_rules,
           "coverage": {c: round(float(j[c].notna().mean()), 4) for c in TEAMNEWS + SURPRISE},
           "note": "development evidence: last traded prices; nothing is traded", "arms": {}}
    if j["month"].nunique() < 4:
        res["status"] = "no data found: fewer than four months of linked rows"
        return res
    arms = {"price_only": live, "teamnews": live + TEAMNEWS, "surprise": live + SURPRISE,
            "both": live + TEAMNEWS + SURPRISE}
    preds = {k: bf.walk_forward(j, cols)[0] for k, cols in arms.items()}
    ok = np.ones(len(j), bool)
    for p in preds.values():
        ok &= np.isfinite(p)
    ok &= j["usable"].to_numpy(bool)
    sc = j[ok]
    y, day = sc["y_logit"].to_numpy(float), sc["day"].to_numpy()
    p0 = preds["price_only"][ok]
    for k, p in preds.items():
        arm = {"skill": bf.skill_ci(day, y, p[ok], base=None if k == "price_only" else p0),
               "cells": lm.score_cells(j, p, n_rules)}
        if k != "price_only":
            arm["by_checkpoint"] = {str(cp): bf.skill_ci(s["day"].to_numpy(), s["y_logit"].to_numpy(float),
                                                         p[ok][(sc["cp_min"] == cp).to_numpy()],
                                                         base=p0[(sc["cp_min"] == cp).to_numpy()])
                                    for cp, s in sc.groupby("cp_min") if len(s) >= 500}
            arm["keeps_its_place"] = bool((arm["skill"].get("vs_base_lo95") or -1) > 0)   # the change, not the level
        res["arms"][k] = arm
    res["passes"] = sorted(f"{a} / {c}" for a, v in res["arms"].items() for c, x in v["cells"].items() if x["pass"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from sources.common import Store
    res = run(Store(root=a.root) if a.root else Store())
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "arms"} | {
        a: {"skill": v["skill"], "keeps": v.get("keeps_its_place")} for a, v in res.get("arms", {}).items()},
        indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
