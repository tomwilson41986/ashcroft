"""card-race-facts-1225 (read-only): does the morning's card say what the race is? sum-card-1225's first day put four Musselburgh races of 21 December far from the results table.

For every first card stored 1 October to 21 December 2026: the race facts the served path would hold after model/card_enrich.enrich_card (type, code, trip, surface), against race_results' own of the
same race, joined by its horses. Printed: how many races and runners are wrong in each, by code; every race whose code or trip is wrong, with the card's own words; and the served price's miss
(mean |log(share of our book / share of the BSP book)|) on the races that are wrong and on the others of the same code and month. Public: races, never a runner's price.
"""
import io
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from model import card_enrich as ce  # noqa: E402
from model import miss_memory as mm  # noqa: E402
from model.race_shape import race_code  # noqa: E402
from research.strat100 import data_b  # noqa: E402

FIRST, LAST = "2026-10-01", "2026-12-21"
FACTS = ["race_name", "race_type", "race_class", "surface_type", "going_description", "dist_furlongs"]
pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 500)


def csv_of(key):
    raw = data_b._get(key)
    return pd.read_csv(io.BytesIO(raw), dtype={"race_time": str}, low_memory=False) if raw else pd.DataFrame()


def day(d, H, R):
    keys = sorted(k for k in data_b._ls(f"racecards/{d}_") if k.endswith(".csv"))
    c = csv_of(keys[0]) if keys else pd.DataFrame()
    if c.empty:
        return None
    c["race"], c["k"] = c["track"].astype(str) + "|" + c["race_time"].astype(str), c["horse_name"].map(mm.horse_key)
    raw = [x for x in ("race_date", "race_time", "track", "race_name", "race_type", "race_class", "race_distance", "dist_furlongs", "going_description", "surface_type") if x in c]
    one = c.drop_duplicates("race")[["race", *raw]].reset_index(drop=True)
    one["race_date"] = d
    h = H[H["race_date"] <= str((pd.Timestamp(d) - pd.Timedelta(days=2)).date())]
    e = ce.enrich_card(one.drop(columns="race"), h, as_table="stall").assign(race=one["race"])
    e["code"] = race_code(e).to_numpy()
    r = R[R["race_date"] == d]
    j = c[["race", "k"]].merge(r[["k", "rrace", *[f"t_{x}" for x in FACTS], "t_code", "bfsp"]].drop_duplicates("k", keep=False), on="k", how="inner")
    main = j.groupby("race")["rrace"].agg(lambda v: v.mode().iloc[0]).rename("rrace").reset_index()
    t = r.drop_duplicates("rrace")[["rrace", *[f"t_{x}" for x in FACTS], "t_code"]]
    e = e.merge(main, on="race").merge(t, on="rrace")
    e["ran"] = e["race"].map(j[j["bfsp"] > 1].groupby("race").size()).fillna(0).astype(int)
    e["said_type"] = one.set_index("race")["race_type"].reindex(e["race"]).to_numpy() if "race_type" in one else ""
    p = csv_of(f"predictions/{d}.csv")
    if {"runner_name", "predicted_bfsp"} <= set(p.columns):
        p = p.assign(k=p["runner_name"].map(mm.horse_key), p=pd.to_numeric(p["predicted_bfsp"], errors="coerce")).drop_duplicates("k", keep=False)
        x = j[j["bfsp"] > 1].merge(p[["k", "p"]], on="k")
        x = x[x["p"] > 1]
        g = x.groupby("race")
        miss = (np.log((1 / x["p"]) / g["p"].transform(lambda v: (1 / v).sum())) - np.log((1 / x["bfsp"]) / g["bfsp"].transform(lambda v: (1 / v).sum()))).abs()
        e["miss"], e["priced"] = e["race"].map(miss.groupby(x["race"]).mean()), e["race"].map(g.size())
    return e.assign(day=d)


def main():
    with sqlite3.connect(f"file:{os.path.abspath('horse_racing.db')}?mode=ro", uri=True) as c:
        H = pd.read_sql_query("SELECT DISTINCT race_date, race_time, track, race_name, race_type, race_class, surface_type, track_direction, going_description, dist_furlongs FROM race_results "
                              "WHERE race_date >= '2018-01-01' AND race_date <= ?", c, params=(LAST + "~",))
        R = pd.read_sql_query(f"SELECT race_date, race_time, track, horse_name, bfsp, {', '.join(FACTS)} FROM race_results WHERE race_date >= ? AND race_date <= ?", c, params=(FIRST, LAST + "~"))
    for x in (H, R):
        x["race_date"] = x["race_date"].astype(str).str[:10]
    R["k"], R["rrace"], R["t_code"], R["bfsp"] = R["horse_name"].map(mm.horse_key), R["track"].astype(str) + "|" + R["race_time"].astype(str), race_code(R), pd.to_numeric(R["bfsp"], errors="coerce")
    R = R.rename(columns={x: f"t_{x}" for x in FACTS})
    got = [x for d in pd.date_range(FIRST, LAST).strftime("%Y-%m-%d") if (x := day(d, H, R)) is not None]
    e = pd.concat(got, ignore_index=True)
    e["dist"], e["t_dist"] = pd.to_numeric(e["dist_furlongs"], errors="coerce"), pd.to_numeric(e["t_dist_furlongs"], errors="coerce")
    say = lambda s: "" if pd.isna(s) else str(s).strip().lower()  # noqa: E731
    e["code wrong"] = e["code"] != e["t_code"]
    e["type wrong"] = e["race_type"].map(say) != e["t_race_type"].map(say)
    e["trip missing"], e["trip off"] = e["dist"].isna() & e["t_dist"].notna(), (e["dist"] - e["t_dist"]).abs() > .5
    e["class wrong"] = e["race_class"].map(say).str.extract(r"(\d)")[0].fillna("") != e["t_race_class"].map(say).str.extract(r"(\d)")[0].fillna("") if "race_class" in e else False
    print(f"{e['day'].nunique()} days with a card, {len(e):,} races, {e['ran'].sum():,} runners that ran; the card itself names the type in {e['said_type'].map(say).ne('').mean():.3f} of the races")
    W = ["code wrong", "type wrong", "trip missing", "trip off", "class wrong"]
    t = e.groupby("t_code")[W].sum().astype(int)
    t.insert(0, "races", e.groupby("t_code").size())
    print("\nraces wrong, by the race's true code\n" + t.to_string())
    print("\nraces wrong, by month\n" + e.groupby(e["day"].str[:7])[W].agg(["sum", "mean"]).round(3).to_string())
    say2 = e.groupby(["race_type", "t_race_type"])["ran"].agg(["size", "sum"]).reset_index()
    print("\nthe 40 commonest wrong types: the card's, the table's, races, runners\n" + say2[say2["race_type"].map(say) != say2["t_race_type"].map(say)].nlargest(40, "size").to_string(index=False))
    for w in ("code wrong", "trip missing", "trip off"):
        x = e[e[w]]
        print(f"\n{w.upper()}: {len(x)} races, {x['ran'].sum()} runners\n" + x[["day", "race", "race_name", "race_distance", "dist", "t_dist", "race_type", "t_race_type", "code", "t_code"]].head(120).to_string(index=False))
    if "miss" in e:
        e["m"] = e["day"].str[:7]
        ok = e[e["priced"] > 1]
        for w in W:
            a, b = ok[ok[w]], ok[~ok[w]]
            if len(a):
                base = b.groupby(["t_code", "m"])[["miss", "priced"]].apply(lambda v: np.average(v["miss"], weights=v["priced"])).rename("base")
                a = a.merge(base.reset_index(), on=["t_code", "m"], how="left").dropna(subset="base")
                print(f"served price's miss where {w}: {np.average(a['miss'], weights=a['priced']):.4f} on {int(a['priced'].sum()):,} runners in {len(a)} races; "
                      f"other races of the same code and month {np.average(a['base'], weights=a['priced']):.4f}")


main()
