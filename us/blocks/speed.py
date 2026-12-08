"""The speed block: HRN speed figures as the horse's next card printed them, and Cramer's Projected Speed Rating,
point in time (US model plan of 7 Dec 2026, reports/us_model_review_1207.md section 3 block table; batch 2).

HRN FIGURES (source ``hrn_lastfig``: us/hrn_lastfig.py, s3 sources/us/hrn/derived/hrn_lastfig.parquet). Each run's
figure is the one printed beside the horse's name on its NEXT card (``backfig``), also-rans included. It is known
from ``available_from``, the fetch time of that card's page. ``lastfig_events`` keeps one row a run with a backfig and
dates it ``known_date`` = the UTC date of available_from. A row is read for a race on day X only when known_date < X
and the run's race_date < X. A UTC date is never earlier than the US date of the same moment, so known_date < X
puts the fetch before day X began in the US.

  The figure printed in the payouts table on the race night is NOT used. HRN marks it preliminary ('*'), and in the
  database held on 8 Dec 2026 (18 Nov - 7 Dec 2026) every printed figure carries the mark: 4,846 of 4,846 placed
  runs with a figure, and it equals the next card's figure on 41 of 498 runs that have both (us/hrn_lastfig.py
  placed_match). The count of printed figures left out is in the loader's report.

  Consequence of the strictly-before rule: the figure of a horse's LATEST run is first printed on the card of the
  race being built for (fetched that morning), so it is read only from the next day on. sp_last is the latest
  figure KNOWN before the day, which is often the second-latest run's.

  sp_last          the latest figure known before the day (runs within LOOKBACK_DAYS)
  sp_best3         the best of the latest three figures known
  sp_mean4         the mean of the latest four figures known
  sp_*_z           each of the three scaled within the race (market_id) over the starter rows that have one:
                   (x - mean) / sd, sd over the race's values (ddof 0); 0 when two or more values are all equal;
                   NaN with fewer than two values
  sp_n_figs        figures known before the day within LOOKBACK_DAYS (0 when none)

CRAMER (source ``cramer``: us/cramer_parse.py parsed tables, s3 sources/us/cramer/parsed/<date>.csv, and the history
file us/panel_inputs/cramer_history.csv.gz, both through us.panel.load_inputs, which stamps every row with when we
first held its file). ``cramer_events`` dates a row by the UTC date of that stamp (known_date) and maps HRN's track
code to Betfair's spelling through us/track_map.csv (column hrn_code). A card is read for day X only when
known_date < X: a file first held on the race day itself is NOT used under this contract, even when it arrived
before the first post (a same-day pre-off rule would need the spine to carry the stamp against off_uk).

  sp_has_cramer    1 when a Cramer file known before the day holds the race (date, track, race number), else 0
  sp_psr           the runner's Projected Speed Rating (NaN for a first-time starter, FTS, or a figure not read)
  sp_psr_rank      its rank within the race over the runners the file does not mark scratched that have a figure,
                   1 = the highest, ties sharing the better rank

The Cramer runner is found by the normalised name within the race; a name twice in one race is left out. Missing
data stays NaN; nothing is imputed.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PREFIX = "sp_"
COLUMNS = ["sp_last", "sp_best3", "sp_mean4", "sp_last_z", "sp_best3_z", "sp_mean4_z", "sp_n_figs",
           "sp_has_cramer", "sp_psr", "sp_psr_rank"]
SOURCES = ("hrn_lastfig", "cramer")
KEYS = ["market_id", "selection_id"]

#: runs older than this before the race day are not read (a stale figure, and a name reused by another horse)
LOOKBACK_DAYS = 730
LASTFIG_KEY = "us/hrn/derived/hrn_lastfig.parquet"
TRACK_MAP = Path(__file__).resolve().parents[1] / "track_map.csv"
LASTFIG_COLUMNS = ["known_date", "race_date", "slug", "race", "horse_norm", "fig"]
CRAMER_COLUMNS = ["known_date", "date", "track_betfair", "race", "horse_norm", "psr", "psr_rank", "scratched"]


def _norm(name) -> str:
    import betfair_prices as bp
    return bp.normalise_horse(name)


# ------------------------------------------------------------------------------------------------------ the sources

def lastfig_events(lf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """us/hrn_lastfig.py rows -> one row a run with a next-card figure, dated known_date (UTC date of
    available_from). Printed payout figures are counted and left out (module doc)."""
    rep = {"runs_in": len(lf)}
    printed = pd.to_numeric(lf.get("printed_speed"), errors="coerce") if "printed_speed" in lf else pd.Series(dtype=float)
    pre = lf["printed_preliminary"] if "printed_preliminary" in lf else pd.Series(dtype=object)
    rep["printed_figures_left_out"] = int(printed.notna().sum())
    rep["printed_figures_left_out_preliminary"] = int((printed.notna() & (pre == True)).sum())
    fig = pd.to_numeric(lf["backfig"], errors="coerce")
    av = lf["available_from"].astype("string")
    ok = fig.notna() & av.notna() & (av.str.len() >= 10)
    out = pd.DataFrame({"known_date": av[ok].str[:10].astype(str), "race_date": lf.loc[ok, "race_date"].astype(str).str[:10],
                        "slug": lf.loc[ok, "slug"].astype(str), "race": pd.to_numeric(lf.loc[ok, "race"], errors="coerce"),
                        "horse_norm": lf.loc[ok, "horse_norm"].astype(str), "fig": fig[ok].astype(float)})
    out = out[out["horse_norm"] != ""].reset_index(drop=True)
    rep["runs_with_a_card_figure"] = len(out)
    rep["runs_without_a_card_figure"] = int(len(lf) - len(out))
    rep["known_before_the_run_day"] = int((out["known_date"] <= out["race_date"]).sum())
    return out[LASTFIG_COLUMNS], rep


def load_track_map(path=TRACK_MAP) -> dict[str, list[str]]:
    """HRN track code -> Betfair's track names (us/track_map.csv, columns hrn_code and betfair_track)."""
    m = pd.read_csv(path, dtype=str, keep_default_na=False, comment="#")
    out: dict[str, list[str]] = {}
    for code, bf in zip(m["hrn_code"], m["betfair_track"]):
        if code.strip() and bf.strip():
            out.setdefault(code.strip(), []).append(bf.strip())
    return out


def cramer_events(cr: pd.DataFrame, track_map: dict[str, list[str]] | None = None) -> tuple[pd.DataFrame, dict]:
    """Stamped parsed Cramer rows (us.panel.load_inputs, or a parsed CSV with fetched_at_utc) -> one row a runner
    a Betfair track spelling, dated known_date (UTC date of the stamp), with psr and psr_rank within the race."""
    tm = load_track_map() if track_map is None else track_map
    c = cr.copy()
    rep: dict = {"rows_in": len(c)}
    stamp = c["stamp_utc"] if "stamp_utc" in c else c.get("fetched_at_utc", pd.Series("", index=c.index))
    c["stamp"] = stamp.astype(str).where(stamp.astype(str).str.match(r"^\d{4}-\d{2}-\d{2}"), "")
    unstamped = c["stamp"] == ""
    rep["dropped_no_stamp"] = int(unstamped.sum())
    c = c[~unstamped].copy()
    c["race"] = pd.to_numeric(c["race"], errors="coerce")
    c = c[c["race"].notna()].copy()
    # the same card held twice (the store and the history file): the earliest stamp is when we first held it
    c = c.sort_values("stamp", kind="mergesort").drop_duplicates(["date", "track", "race", "program"])
    c["scratched"] = pd.to_numeric(c["scratched"], errors="coerce").fillna(0).astype(int)
    c["psr"] = pd.to_numeric(c["psr"].astype(str).str.strip(), errors="coerce")
    live = c["psr"].where(c["scratched"] == 0)
    c["psr_rank"] = live.groupby([c["date"], c["track"], c["race"]]).rank(method="min", ascending=False)
    c["horse_norm"] = c["horse"].map(_norm)
    c["known_date"] = c["stamp"].str[:10]
    unmapped = ~c["track"].isin(tm)
    rep["rows_track_not_on_betfair"] = int(unmapped.sum())
    rep["tracks_not_on_betfair"] = sorted(c.loc[unmapped, "track"].unique().tolist())
    c = c[~unmapped].copy()
    c["track_betfair"] = c["track"].map(tm)
    c = c.explode("track_betfair")
    out = c[CRAMER_COLUMNS].reset_index(drop=True)
    out["date"] = out["date"].astype(str).str[:10]
    rep["rows_out"] = len(out)
    rep["known_before_the_card_day"] = int((out["known_date"] < out["date"]).sum())
    return out, rep


def load_hrn_lastfig(arg: str) -> pd.DataFrame:
    if arg == "s3":
        from sources.common import Store
        lf = Store().get_parquet(LASTFIG_KEY)
        if lf is None:
            raise SystemExit(f"no data found: sources/{LASTFIG_KEY} is not in the store")
    else:
        lf = pd.read_parquet(arg)
    out, rep = lastfig_events(lf)
    log.info("hrn_lastfig source: %s", rep)
    return out


def load_cramer(arg: str) -> pd.DataFrame:
    if arg == "s3":
        from sources.common import Store
        from us import panel
        _, cr, _ = panel.load_inputs(Store())
    else:
        p = Path(arg)
        if not p.exists():
            raise SystemExit(f"no data found: {arg}")
        raw = p.read_bytes()
        cr = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False,
                         compression="gzip" if p.suffix == ".gz" else None)
    out, rep = cramer_events(cr)
    log.info("cramer source: %s", rep)
    return out


# ------------------------------------------------------------------------------------------------------- the block

def _z_in_race(x: pd.Series, race: pd.Series) -> pd.Series:
    g = x.groupby(race)
    n, mean, sd = g.transform("count"), g.transform("mean"), g.transform(lambda v: float(np.std(v.dropna())))
    z = (x - mean) / sd.where(sd > 0)
    z = z.where(~((sd == 0) & (n >= 2)), 0.0)
    return z.where(x.notna() & (n >= 2))


def _figures(s: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """sp_last, sp_best3, sp_mean4 and sp_n_figs on s's rows (index _i) from the figure rows known before each day."""
    out = pd.DataFrame(index=s.index, columns=["sp_last", "sp_best3", "sp_mean4"], dtype=float)
    out["sp_n_figs"] = 0.0
    if not len(f):
        return out
    m = s.loc[s["horse_norm"] != "", ["horse_norm", "_day", "_from"]].reset_index(names="_i").merge(
        f[["horse_norm", "known_date", "race_date", "slug", "race", "fig"]], on="horse_norm")
    m = m[(m["known_date"] < m["_day"]) & (m["race_date"] < m["_day"]) & (m["race_date"] >= m["_from"])]
    if not len(m):
        return out
    m = m.sort_values(["_i", "race_date", "slug", "race"], kind="mergesort")
    m["_back"] = m.groupby("_i").cumcount(ascending=False)            # 0 = the latest run
    g = m.groupby("_i")
    out.loc[m.loc[m["_back"] == 0, "_i"].to_numpy(), "sp_last"] = m.loc[m["_back"] == 0, "fig"].to_numpy()
    b3 = m[m["_back"] < 3].groupby("_i")["fig"].max()
    out.loc[b3.index, "sp_best3"] = b3.to_numpy()
    m4 = m[m["_back"] < 4].groupby("_i")["fig"].mean()
    out.loc[m4.index, "sp_mean4"] = m4.to_numpy()
    n = g.size()
    out.loc[n.index, "sp_n_figs"] = n.astype(float).to_numpy()
    return out


def _cramer(s: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"sp_has_cramer": 0.0, "sp_psr": np.nan, "sp_psr_rank": np.nan}, index=s.index)
    if not len(c):
        return out
    c = c[c["known_date"] < c["date"]]                     # a card read only when held before its day
    if not len(c):
        return out
    rk = ["date", "track_betfair", "race"]
    races = c[rk].drop_duplicates().assign(_has=1.0)
    left = s[["_day", "track_betfair", "race_no", "horse_norm"]].reset_index(names="_i").rename(
        columns={"_day": "date", "race_no": "race"})
    left["race"] = pd.to_numeric(left["race"], errors="coerce")
    left["track_betfair"] = left["track_betfair"].astype(str)
    h = left.merge(races, on=rk, how="inner")
    out.loc[h["_i"].to_numpy(), "sp_has_cramer"] = 1.0
    one = c[c["horse_norm"] != ""]
    one = one[~one.duplicated(rk + ["horse_norm"], keep=False)]   # a name twice in one race: left out
    j = left.merge(one[rk + ["horse_norm", "psr", "psr_rank"]], on=rk + ["horse_norm"], how="inner")
    out.loc[j["_i"].to_numpy(), "sp_psr"] = j["psr"].astype(float).to_numpy()
    out.loc[j["_i"].to_numpy(), "sp_psr_rank"] = j["psr_rank"].astype(float).to_numpy()
    return out


def build(starters: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    s = starters[KEYS + ["meeting_date", "horse_norm", "track_betfair", "race_no"]].reset_index(drop=True).copy()
    s["horse_norm"] = s["horse_norm"].fillna("").astype(str)
    s["_day"] = s["meeting_date"].astype(str).str[:10]
    s["_from"] = (pd.to_datetime(s["_day"]) - pd.Timedelta(days=LOOKBACK_DAYS)).dt.strftime("%Y-%m-%d")
    src = ctx["sources"]
    f = src["hrn_lastfig"]
    f = f.assign(known_date=f["known_date"].astype(str).str[:10], race_date=f["race_date"].astype(str).str[:10],
                 fig=pd.to_numeric(f["fig"], errors="coerce"), horse_norm=f["horse_norm"].astype(str))
    f = f[f["fig"].notna()]
    figs = _figures(s, f)
    for c in ("sp_last", "sp_best3", "sp_mean4"):
        figs[f"{c}_z"] = _z_in_race(figs[c].astype(float), s["market_id"])
    c = src["cramer"]
    c = c.assign(known_date=c["known_date"].astype(str).str[:10], date=c["date"].astype(str).str[:10],
                 race=pd.to_numeric(c["race"], errors="coerce"), psr=pd.to_numeric(c["psr"], errors="coerce"),
                 psr_rank=pd.to_numeric(c["psr_rank"], errors="coerce"), horse_norm=c["horse_norm"].astype(str),
                 track_betfair=c["track_betfair"].astype(str))
    cr = _cramer(s, c)
    out = pd.concat([s[KEYS], figs, cr], axis=1)
    return out[KEYS + COLUMNS].astype({k: float for k in COLUMNS}).reset_index(drop=True)
