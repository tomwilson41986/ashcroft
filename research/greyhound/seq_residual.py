"""A sequence network that starts from the Betfair SP and learns only what the price misses: block ``rn`` of the
residual lab (research/greyhound/residual_lab.py).

greyhound/pit/seq.py's network forecasts the SP and the result; what it holds beyond the price is the small gap between
two large forecasts. This one is given today's BSP as a fixed offset inside the race's softmax and an output layer that
starts at zero, so before it learns anything it is the BSP, and each step is spent on the price's misses.

**Inputs.** Each of the dog's last ``L`` runs on earlier days: greyhound/pit/seq.py's facts of a run, its BSP share
(log, race-centred), the winner's surprise (won less the BSP's chance), and its finish and lengths beaten less what the
BSP implied. Today: the card's facts, the BSP share and rank. The field it meets: the mean code of the race's runners.

**What it learns.** The winner's cross-entropy, and beside it (weights ``AUX``) the finish less the BSP's expectation,
the lengths less the BSP's expectation and the time against standard. The expectations are residual_swaps.fit_maps'
yearly maps, each fitted on the years before its own. Only races priced throughout, of at most ``SLOTS`` runners and
with one winner are fitted; races priced throughout are scored; every other row is null.

**Point in time.** The calendar is seq_backfill's: a refit every 3 months from April 2020, warm-started, on races before
the first of its month; early stopping on the month before, which the refit does not fit on. It stops on the whole
objective, not on the winner's part alone: a month holds some 4,000 races, one winner each, and the paired
difference of two epochs' winner loss there is mostly luck, while the other parts are read on every runner. The model
of the refit before (no epoch) is always a candidate. ``--check-cut`` builds again without the later runs and asks for
the same rows. The settings below were set once, before any run on real data.

**The notes** give the winner's gain over the BSP of ``rn_win`` as it stands, by year, for 2020 to 2023 only: later
days are the lab's to read.

    python -m research.greyhound.seq_residual --seed 0 --last 2026-05-31 --out out/columns [--check-cut 2022-08-15]
    python -m research.greyhound.seq_residual --merge out/columns --out out/columns          # the seeds' mean

Read-only (seq_backfill.ReadOnlyStore). Networks are kept in ``networks_rn_seed<k>/`` as they are fitted; past
``--max-minutes`` no refit starts, the exit code is 3 and the same command goes on. Needs torch==2.5.1 (not the merge).

**Time and memory**, on 3.9 million made-up runs: 0.13 ms a race an epoch on ``THREADS`` threads, 10 GB at the peak of
the set-up. About 25 million race-epochs if no refit stops early: an hour a seed there, up to 1.5 on a GitHub runner.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research.greyhound import residual_swaps as rs
from research.greyhound import seq_backfill as sb

log = logging.getLogger(__name__)

KEY = sb.KEY
RN = ["rn_win", "rn_pos", "rn_len", "rn_time"]
FIRST_YEAR = 2014                                        # the first GBGB year held; prices from whenever they begin
CHECK_YEARS = ("2020", "2021", "2022", "2023")
CUT_TOL = 5e-5                                           # a race scored in a batch of another size, in lengths too
MAX_NULL = 0.2                                           # a year with more rows unscored is refused
CFG = {"START": "2020-04-01", "STEP_MONTHS": 3, "FIT_FROM": "2018-01-01", "L": 12, "SLOTS": 6, "HIDDEN": 48, "EMB": 16,
       "DROP": 0.2, "DECAY": 1e-2, "BATCH": 512, "EPOCHS0": 15, "PATIENCE0": 3, "LR0": 1e-3, "EPOCHS": 4, "PATIENCE": 1,
       "LR": 3e-4, "MIN_FIT": 2000, "MIN_VAL": 500, "MAP_MIN": rs.MAP_MIN, "THREADS": 3, "AUX_X": 1.0}   # AUX_X: AUX times this
AUX = {"pos": 0.3, "len": 0.3, "time": 0.1}
SCALE = {"pos": 0.3, "len": 5.0, "time": 1.0}            # about one spread of each target


# --------------------------------------------------------------------------------------------------------------------
# The runs, with their Betfair SP and what each did against it
# --------------------------------------------------------------------------------------------------------------------

def load(store, last: str) -> tuple[pd.DataFrame, dict]:
    """The runs of ``FIRST_YEAR`` to ``last`` with the GB win markets' BSP, nothing later."""
    from greyhound.data import clean
    from greyhound.model import load_prices
    from greyhound.parity import attach_bsp
    frames, rows_in = [], 0
    for y in range(FIRST_YEAR, int(last[:4]) + 1):
        f = store.get_parquet(f"gbgb/runs_{y}.parquet")
        if f is None or not len(f):
            raise SystemExit(f"no data found: gbgb/runs_{y}.parquet")
        f = f[f.race_date.astype(str) <= last]
        rows_in += len(f)
        frames.append(f.drop(columns=[c for c in sb.UNREAD if c in f]))
    raw = pd.concat(frames, ignore_index=True).drop_duplicates(["race_id", "trap", "dog_id"], keep="last")
    del frames
    one = len(raw)
    runs = clean(raw)
    del raw
    runs = runs[[c for c in [*sb.READ, "race_time"] if c in runs]]
    gc.collect()
    prices = load_prices(store, f"{FIRST_YEAR}-{last[:4]}")
    if prices is None:
        raise SystemExit("no data found: no greyhound price files in the store")
    prices = prices[(prices.race_date.astype(str) <= last).to_numpy()]
    rows = len(runs)
    runs = attach_bsp(runs, prices)
    if len(runs) != rows:
        raise SystemExit("the price join changed the rows")
    day = str(runs.race_date.max())
    if (pd.Timestamp(last) - pd.Timestamp(day)).days > 7:
        raise SystemExit(f"the runs held end on {day}, more than a week before {last}")
    whole = runs.bsp_p_norm.notna()
    if not whole.any():
        raise SystemExit("no data found: no race priced throughout")
    return runs, {"rows_in": int(rows_in), "duplicates_dropped": int(rows_in - one), "dropped_by_clean": int(one - rows),
                  "rows_out": int(rows), "first_day": str(runs.race_date.min()), "last_day": day,
                  "first_priced_day": str(runs.race_date[whole].min()),
                  "priced_share_by_year": {k: round(float(v), 4) for k, v in
                                           whole.groupby(runs.race_date.astype(str).str[:4]).mean().items()}}


def lengths_behind(df: pd.DataFrame) -> pd.Series:
    """Lengths behind the winner, as greyhound/metrics.py _per_run (``lbw``) reads them."""
    from greyhound.metrics import LBW_CAP, LENGTH_S
    o = df.sort_values(["race_id", "position"], kind="stable")
    step = o.beaten_lengths.where(o.position > 1, 0.0).where(o.position.notna())
    unknown = step.isna().groupby(o.race_id).cummax()
    lbw = step.fillna(0.0).groupby(o.race_id).cumsum().where(~unknown).reindex(df.index)
    by_time = (df.run_time - df.groupby("race_id").run_time.transform("min")) / LENGTH_S
    return lbw.where(lbw.notna() & (lbw < LBW_CAP), by_time).clip(lower=0.0, upper=LBW_CAP)


def against_price(df: pd.DataFrame, min_map: int) -> tuple[pd.DataFrame, dict]:
    """Each run against its BSP: log share race-centred, won less chance, and the race-centred normalised finish and
    lengths (more is better) less what the BSP implied, by maps fitted on earlier years. NaN where not priced."""
    race = pd.factorize(df.race_id)[0]
    year = pd.to_datetime(df.race_date).dt.year.to_numpy()
    p, field = df.bsp_p_norm.to_numpy(float), df.field.to_numpy(float)
    cell = rs.map_cell(field, df.distance_m)
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    ok = np.isfinite(lp)
    out = {"lp": lp, "lp_c": rs._centred(lp, race, ok), "won_less": np.where(ok, df.won.fillna(0).to_numpy(float) - p, np.nan)}
    pos = pd.to_numeric(df.position, errors="coerce").to_numpy(float)
    years = {}
    for name, v in (("pos", (field - pos) / np.maximum(field - 1, 1)), ("len", -lengths_behind(df).to_numpy(float))):
        known = np.isfinite(v) & ok
        known &= (np.bincount(race, weights=known) >= 3)[race]
        B, y = rs.basis(p, field, race, known), rs._centred(v, race, known)
        maps = rs.fit_maps(year, cell, B, y, min_map)
        out[name] = (y - rs.map_value(maps, year, cell, B)) / SCALE[name]
        years[name] = sorted(maps)
    return pd.DataFrame(out, index=df.index), {"map_years": years}


class Races:
    """Everything the network reads, as tensors: runs in time order, their histories, races as rows of ``SLOTS``."""

    def __init__(self, runs: pd.DataFrame, cfg: dict):
        import torch

        from greyhound.pit import seq
        L, S = cfg["L"], cfg["SLOTS"]
        real = ~runs.is_trial.fillna(False).to_numpy(bool)
        if "is_card" in runs:
            real &= ~runs.is_card.fillna(False).to_numpy(bool)
        df = runs[real].copy()
        df["_dn"] = seq._day(df.race_date)
        sec = df.t.to_numpy("datetime64[s]").astype(np.int64)
        df = df.iloc[np.lexsort((df.trap.to_numpy(), df.race_id.to_numpy(np.int64), sec, df._dn.to_numpy()))].reset_index(drop=True)
        self.df, dn = df, df._dn.to_numpy(np.int64)
        F, lab = seq._token_facts(df)
        a, self.about = against_price(df, cfg["MAP_MIN"])
        own = [np.clip(np.nan_to_num(a.lp_c), -3, 3), np.nan_to_num(a.won_less), np.clip(np.nan_to_num(a.pos), -3, 3),
               np.clip(np.nan_to_num(a["len"]), -3, 3), a.lp_c.isna(), a.pos.isna(), a["len"].isna()]
        F = np.column_stack([F, *own]).astype(np.float32)
        # each run's history: its dog's runs on earlier days, right-aligned, the newest last
        dog = df.dog_id.to_numpy(np.int64)
        o = np.lexsort((df.t.to_numpy("datetime64[s]").astype(np.int64), dn, dog))
        big = np.int64(1) << 21
        keys = dog[o] * big + dn[o]
        end, start = np.searchsorted(keys, dog * big + dn, "left"), np.searchsorted(keys, dog * big, "left")
        at = end[:, None] - L + np.arange(L)[None, :]
        ok = at >= start[:, None]
        h = o[np.where(ok, at, 0)]
        assert (dn[h] < dn[:, None])[ok].all() and (dog[h] == dog[:, None])[ok].all()
        ago = np.where(ok, dn[:, None] - dn[h], 0)
        gap = np.where(ok[:, 1:] & ok[:, :-1], ago[:, :-1] - ago[:, 1:], 0)
        trk, dist = pd.factorize(df.track)[0], df.distance_m.to_numpy(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            trip = np.clip(np.nan_to_num(np.log(dist[h] / dist[:, None]), nan=0.0, posinf=0.0, neginf=0.0), -1, 1)
        rel = np.empty((*ok.shape, 5), np.float32)
        for j, x in enumerate((np.log1p(ago) / 3, np.pad(np.log1p(gap) / 3, ((0, 0), (1, 0))), trk[h] == trk[:, None], trip, ok)):
            rel[..., j] = x * ok
        del gap, trip
        scale = {s: i + 1 for i, s in enumerate(seq.SCALES)}
        gs = df.grade_scale.map(scale).fillna(0).to_numpy(np.int64) if "grade_scale" in df else np.zeros(len(df), np.int64)
        nh = ok.sum(1)
        lp_c = a.lp_c.to_numpy(float)
        rank = a.lp.groupby(df.race_id).rank(ascending=False, method="average").to_numpy(float)
        field = df.field.to_numpy(float)
        card = np.column_stack([field - 5.5, (df.grade.fillna(5) - 5) / 3, df.grade.isna(), np.log(df.distance_m.fillna(450) / 450),
                                df.distance_m.isna(), np.log1p(np.where(nh > 0, ago[:, -1], 0)) / 3, nh / L, nh == 0,
                                np.clip(np.nan_to_num(lp_c), -4, 3), np.nan_to_num((rank - (field + 1) / 2) / field)]
                               + [df.trap.to_numpy() == k for k in range(1, 7)])
        # races: priced throughout (attach_bsp leaves a race's share null unless every runner has a BSP)
        new = np.r_[True, df.race_id.to_numpy()[1:] != df.race_id.to_numpy()[:-1]]
        st = np.flatnonzero(new)
        n = np.diff(np.r_[st, len(df)])
        r_of = np.repeat(np.arange(len(st)), n)
        priced = np.minimum.reduceat(np.isfinite(lp_c).astype(int), st) == 1
        self.race_ok = priced & (n <= S) & (n >= 2)
        won = df.won.fillna(0).to_numpy(float)
        self.fit_ok = self.race_ok & (np.add.reduceat(won, st) == 1)
        self.day, self.n, self.st, self.r_of = dn[st], n, st, r_of
        rows = np.where(np.arange(S) < n[:, None], st[:, None] + np.arange(S), -1)
        aux = np.column_stack([a.pos, a["len"], lab["time"] / SCALE["time"]])
        T = lambda x, t=np.float32: torch.from_numpy(np.array(x, dtype=t, order='C'))                       # noqa: E731
        self.F, self.h, self.ok, self.rel = T(F), T(h, np.int64), T(ok, bool), T(rel)
        self.gs, self.card, self.rows = T(gs, np.int64), T(card), T(rows, np.int64)
        self.lp, self.won = T(np.nan_to_num(a.lp.to_numpy(float), neginf=0.0)), T(won)
        self.aux, self.aux_ok = T(np.clip(np.nan_to_num(aux), -4, 4)), T(np.isfinite(aux))
        self.width, self.card_width, self.scales = F.shape[1] + rel.shape[2] + 4, card.shape[1] + 4, len(scale) + 1

    def batch(self, races):
        r = self.rows[races]
        m = r >= 0
        q = r.clamp(min=0)
        v = (self.ok[q] & m[..., None]).unsqueeze(-1)
        h = self.h[q]
        return q, m, self.F[h] * v, self.rel[q] * v, self.gs[h] * v.squeeze(-1), self.card[q], self.gs[q]


# --------------------------------------------------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------------------------------------------------

def make_net(d: Races, cfg: dict):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            H, E, p = cfg["HIDDEN"], cfg["EMB"], cfg["DROP"]
            s.se = nn.Embedding(d.scales, 4)
            s.inp = nn.Sequential(nn.Linear(d.width, H), nn.ReLU(), nn.Dropout(p))
            s.gru = nn.GRU(H, H, batch_first=True)
            s.card = nn.Sequential(nn.Linear(d.card_width, 24), nn.ReLU())
            s.mix = nn.Sequential(nn.Dropout(p), nn.Linear(H + 24, 48), nn.ReLU(), nn.Dropout(p), nn.Linear(48, E), nn.Tanh())
            s.ctx = nn.Sequential(nn.Linear(2 * E, 24), nn.ReLU())
            s.out = nn.Linear(E + 24, 4)                 # win, finish, lengths, time
            nn.init.zeros_(s.out.weight)                 # the BSP itself, until it learns otherwise
            nn.init.zeros_(s.out.bias)

        def forward(s, m, xs, rel, hg, xc, g):
            b, k = m.shape
            x = s.inp(torch.cat([xs, rel, s.se(hg)], -1).view(b * k, cfg["L"], -1))
            z = s.mix(torch.cat([s.gru(x)[1][0], s.card(torch.cat([xc, s.se(g)], -1)).view(b * k, -1)], -1)).view(b, k, -1)
            w = m.unsqueeze(-1).float()
            mean = (z * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
            return s.out(torch.cat([z, s.ctx(torch.cat([z, mean.expand_as(z)], -1))], -1))
    return Net()


def objective(net, d: Races, races, aux_x: float = 1.0):
    """(what is minimised, the winner's part), means over the races."""
    import torch
    q, m, *x = d.batch(races)
    o = net(m, *x)
    lp = torch.log_softmax((d.lp[q] + o[..., 0]).masked_fill(~m, -1e9), 1)
    win = -(d.won[q] * m * lp.clamp(min=-50)).sum(1).mean()
    ok = d.aux_ok[q] * m[..., None]
    sq = ((o[..., 1:] - d.aux[q]) ** 2 * ok).sum((0, 1)) / ok.sum((0, 1)).clamp(min=1)
    return win + aux_x * sum(w * sq[j] for j, w in enumerate(AUX.values())), win


def forecasts(runs: pd.DataFrame, seed: int, folder: Path, deadline: float | None = None, **more):
    """The kept rows (race, dog, race_date, rn_*) and the notes: seq_backfill's calendar, one seed."""
    import torch
    cfg = {**CFG, **more}
    stamp = {"runs": sb.fingerprint(runs), "prices": hashlib.sha256(np.ascontiguousarray(runs.bsp_p_norm.to_numpy(float)).tobytes()).hexdigest()[:16],
             "code": code_hash(), "torch": str(torch.__version__), "SEED": int(seed), "AUX": AUX, "SCALE": SCALE, **cfg}
    nets = sb.Networks(folder, stamp, deadline)
    d = Races(runs, cfg)
    month = d.day.astype("datetime64[D]").astype("datetime64[M]")
    first = lambda mo: int(mo.astype("datetime64[D]").astype(np.int64))                                       # noqa: E731
    M = np.timedelta64(1, "M")
    refits = np.arange(np.datetime64(cfg["START"], "M"), month.max() + M, M * cfg["STEP_MONTHS"])
    from_day = int(np.datetime64(cfg["FIT_FROM"], "D").astype(np.int64))
    sets = {}
    for mo in refits:
        a, v0 = first(mo), first(mo - M)
        sets[mo] = (np.flatnonzero(d.fit_ok & (d.day >= from_day) & (d.day < v0)), np.flatnonzero(d.fit_ok & (d.day >= v0) & (d.day < a)),
                    np.flatnonzero(d.race_ok & (d.day >= a) & (d.day < first(mo + M * cfg["STEP_MONTHS"]))))
    if thin := {str(mo): [len(f), len(v)] for mo, (f, v, _) in sets.items() if len(f) < cfg["MIN_FIT"] or len(v) < cfg["MIN_VAL"]}:
        raise SystemExit(f"refits with too few priced races to fit or to stop on: {thin}")
    threads, det = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(cfg["THREADS"])
    torch.use_deterministic_algorithms(True)
    out, folds, net = np.full((len(d.df), 4), np.nan, np.float32), {}, None

    def over(races, size=2048):
        net.eval()
        with torch.no_grad():
            for b in range(0, len(races), size):
                yield torch.from_numpy(races[b:b + size])

    def score(races):
        t = np.zeros(2)
        for r in over(races):
            t += np.array([float(x) for x in objective(net, d, r, cfg["AUX_X"])]) * len(r)
        return t / len(races)
    try:
        for mo, (fit, val, sc) in sets.items():
            t0, warm = time.time(), net is not None
            note = {"fit_races": len(fit), "val_races": len(val), "scored_races": len(sc),
                    "fit_from": str(d.day[fit].min().astype("datetime64[D]")), "fit_to": str(d.day[fit].max().astype("datetime64[D]"))}
            assert d.day[fit].max() < d.day[val].min() and d.day[val].max() < first(mo)
            held = nets.get(f"{mo}.pt")
            if not warm:
                torch.manual_seed(int(seed) * 100003)
                net = make_net(d, cfg)
            if held is not None:
                net.load_state_dict(torch.load(io.BytesIO(held), weights_only=True))
            else:
                torch.manual_seed(int(seed) * 100003 + int(mo.astype(np.int64)))
                rng = np.random.default_rng([int(seed), int(mo.astype(np.int64))])
                epochs, patience, lr = (cfg["EPOCHS"], cfg["PATIENCE"], cfg["LR"]) if warm else (cfg["EPOCHS0"], cfg["PATIENCE0"], cfg["LR0"])
                opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=cfg["DECAY"])
                copy = lambda: {k: x.clone() for k, x in net.state_dict().items()}                            # noqa: E731
                curve = [score(val)]
                best, bad = (curve[0][0], copy()), 0
                for _ in range(epochs):
                    net.train()
                    perm = rng.permutation(fit)
                    for b in range(0, len(perm), cfg["BATCH"]):
                        opt.zero_grad()
                        objective(net, d, torch.from_numpy(perm[b:b + cfg["BATCH"]]), cfg["AUX_X"])[0].backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                    curve.append(score(val))
                    if curve[-1][0] < best[0]:
                        best, bad = (curve[-1][0], copy()), 0
                    else:
                        bad += 1
                        if bad >= patience:
                            break
                net.load_state_dict(best[1])
                buf = io.BytesIO()
                torch.save(net.state_dict(), buf)
                nets.put(f"{mo}.pt", buf.getvalue())
                note.update({"val_objective": [round(float(c[0]), 5) for c in curve], "val_winner": [round(float(c[1]), 5) for c in curve]})
            for r in over(sc):
                q, m, *x = d.batch(r)
                out[q[m].numpy()] = net(m, *x)[m].numpy()
            folds[str(mo)] = {**note, "seconds": round(time.time() - t0, 1)}
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(det)
    out[:, 0] -= (np.add.reduceat(out[:, 0], d.st) / d.n)[d.r_of]          # a race is scored whole or not at all
    out[:, 1:] *= np.array([SCALE[k] for k in AUX], np.float32)            # back to shares of the field, lengths
    tab = d.df[[*KEY, "race_date"]].assign(race_date=d.df.race_date.astype(str), **{c: out[:, j] for j, c in enumerate(RN)})
    keep = (tab.race_date >= sb.KEEP_FROM).to_numpy()
    dup = tab.duplicated(KEY, keep="last").to_numpy()
    lp = d.lp.numpy().astype(float)
    by_year, by_race = gains(out[:, 0].astype(float), lp, d.won.numpy(), d, month)
    notes = {"refits": folds, "networks": {"fitted": nets.fitted, "loaded": nets.loaded}, "settings": stamp,
             "maps": d.about, "duplicate_keys_dropped": int((dup & keep).sum()),
             "gain_over_bsp": by_year, "race_gain": by_race}
    return tab[keep & ~dup].sort_values(KEY).reset_index(drop=True), notes


def gains(s, lp, won, d: Races, month) -> tuple[dict, pd.DataFrame]:
    """The winner's log-loss gain a race over the BSP of the residual as it stands, by year and race by race,
    ``CHECK_YEARS`` only."""
    ok = np.isfinite(np.add.reduceat(s, d.st)) & d.fit_ok & (d.day >= int(np.datetime64(sb.KEEP_FROM, "D").astype(np.int64)))
    z = np.where(np.isfinite(s), lp + s, lp)
    total = np.log(np.add.reduceat(np.exp(z), d.st))
    g = np.add.reduceat(np.where(won == 1, z - lp, 0.0), d.st) - total + np.log(np.add.reduceat(np.exp(lp), d.st))
    year, out = month.astype(str), {}
    for y in (*CHECK_YEARS, "all"):
        i = ok & (np.isin([m[:4] for m in year], CHECK_YEARS if y == "all" else [y]))
        if i.sum() > 1:
            out[y] = {"races": int(i.sum()), "gain": round(float(g[i].mean()), 6), "se": round(float(g[i].std() / np.sqrt(i.sum())), 6)}
    i = ok & np.isin([m[:4] for m in year], CHECK_YEARS)
    return out, pd.DataFrame({"race": d.df.race_id.to_numpy()[d.st][i], "day": d.day[i].astype("datetime64[D]").astype(str), "gain": g[i]})


def designs(text: str) -> dict:
    """``HIDDEN=96,L=24`` as settings, each of the type it has in ``CFG``."""
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, _, v = part.partition("=")
        if k not in CFG or k in ("START", "STEP_MONTHS", "SLOTS", "THREADS"):
            raise SystemExit(f"not a setting a design may change: {part}")
        out[k] = type(CFG[k])(v)
    return out


def code_hash() -> str:
    """This file, and the code whose figures it reads."""
    from greyhound.pit import seq
    files = [__file__, sb.__file__, rs.__file__, seq.__file__]
    return hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()[:12]


def compare(full: pd.DataFrame, cut: pd.DataFrame, day: str) -> dict:
    """The rows up to ``day`` of the whole build against the build that never saw a later run."""
    a, b = full[full.race_date <= day].reset_index(drop=True), cut[cut.race_date <= day].reset_index(drop=True)
    if len(a) != len(b) or not (a[KEY].to_numpy() == b[KEY].to_numpy()).all():
        return {"day": day, "rows": [len(a), len(b)], "pass": False, "why": "other rows"}
    x, y = a[RN].to_numpy(float), b[RN].to_numpy(float)
    nulls = bool((np.isnan(x) == np.isnan(y)).all())
    worst = float(np.nanmax(np.abs(x - y)))
    return {"day": day, "rows": len(a), "same_nulls": nulls, "largest_gap": worst, "tolerance": CUT_TOL,
            "pass": bool(nulls and worst <= CUT_TOL)}


def run(runs: pd.DataFrame, seed: int, out: Path, loaded: dict | None = None, check_cut: str | None = None,
        started: float | None = None, max_minutes: float = sb.MAX_MINUTES, **more) -> dict:
    """One seed's file and its notes; the cut check, when asked, after the file is safe."""
    started = started or time.time()
    deadline, out = started + 60 * max_minutes, Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tab, built = forecasts(runs, seed, out / f"networks_rn_seed{seed}", deadline, **more)
    built.pop("race_gain").to_parquet(out / f"races_rn_seed{seed}.parquet", index=False)     # to compare designs on
    nulls = tab.rn_win.isna().groupby(tab.race_date.str[:4]).mean().round(5).to_dict()
    if bad := {y: v for y, v in nulls.items() if v > MAX_NULL}:
        raise SystemExit(f"more than {MAX_NULL:.0%} of a year's rows not scored: {bad}")
    tab[[*KEY, *RN]].to_parquet(out / f"columns_rn_seed{seed}.parquet", index=False)
    notes = {"seed": int(seed), "rows": len(tab), "first_day": str(tab.race_date.min()), "last_day": str(tab.race_date.max()),
             "null_share_by_year": nulls, "runs": loaded or {}, **built, "cut_check": None,
             "minutes": round((time.time() - started) / 60, 1)}
    path = out / f"notes_rn_seed{seed}.json"
    path.write_text(json.dumps(notes, indent=1))
    if check_cut:
        early = runs[runs.race_date.astype(str) <= check_cut].reset_index(drop=True)
        cut, _ = forecasts(early, seed, out / f"networks_rn_cut_seed{seed}", deadline, **more)
        notes["cut_check"] = compare(tab, cut, check_cut)
        notes["minutes"] = round((time.time() - started) / 60, 1)
        path.write_text(json.dumps(notes, indent=1))
        if not notes["cut_check"]["pass"]:
            raise SystemExit(f"later runs change earlier rows: {notes['cut_check']}")
    return notes


def merge(folder: Path, out: Path) -> dict:
    """The seeds' files, anywhere under ``folder``, averaged. Refused: missing notes, one seed twice, a failed cut
    check, other runs or settings, other rows or missing values."""
    files = sorted(Path(folder).rglob("columns_rn_seed*.parquet"))
    if len(files) < 2:
        raise SystemExit(f"{len(files)} seed file(s) under {folder}: a mean needs two or more")
    first, total, settings, seeds, checks, gain = None, None, None, [], {}, {}
    for f in files:
        seed = int(re.fullmatch(r"columns_rn_seed(\d+)", f.stem).group(1))
        n = f.with_name(f"notes_rn_seed{seed}.json")
        if not n.exists():
            raise SystemExit(f"no notes beside {f}")
        notes = json.loads(n.read_text())
        if seed in seeds or notes["seed"] != seed:
            raise SystemExit(f"{f}: seed {seed} is there twice, or its notes are another seed's")
        if (notes.get("cut_check") or {}).get("pass") is False:
            raise SystemExit(f"{f}: its cut check failed")
        own = {k: v for k, v in notes["settings"].items() if k != "SEED"}
        tab = pd.read_parquet(f)
        if list(tab.columns) != [*KEY, *RN] or tab.duplicated(KEY).any():
            raise SystemExit(f"{f}: other columns, or a race and dog twice")
        tab = tab.sort_values(KEY).reset_index(drop=True)
        v = tab[RN].to_numpy(np.float64)
        if first is None:
            first, total, settings = tab, v.copy(), own
        else:
            if len(tab) != len(first) or not (tab[KEY].to_numpy() == first[KEY].to_numpy()).all():
                raise SystemExit(f"{f}: its rows are not those of {files[0]}")
            if not (np.isnan(v) == np.isnan(first[RN].to_numpy(np.float64))).all():
                raise SystemExit(f"{f}: its missing values are not those of {files[0]}")
            if own != settings:
                raise SystemExit(f"{f}: built on other runs, code or settings than {files[0]}")
            total += v
        seeds.append(seed)
        checks[str(seed)], gain[str(seed)] = notes.get("cut_check"), notes.get("gain_over_bsp")
    res = first[KEY].copy()
    res[RN] = (total / len(seeds)).astype(np.float32)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_parquet(out / "columns_rn.parquet", index=False)
    notes = {"seeds": sorted(seeds), "rows": len(res), "settings": settings, "cut_checks": checks, "gain_over_bsp_by_seed": gain,
             "null_share": {c: round(float(res[c].isna().mean()), 5) for c in RN}}
    (out / "notes_rn.json").write_text(json.dumps(notes, indent=1))
    return notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--last", default="2026-05-31", help="the last day read (YYYY-MM-DD)")
    ap.add_argument("--out", default="out/columns")
    ap.add_argument("--check-cut", metavar="DAY", help="build again on the runs up to DAY and require the same rows")
    ap.add_argument("--set", default="", help="another design: settings of CFG, e.g. HIDDEN=96,L=24")
    ap.add_argument("--max-minutes", type=float, default=sb.MAX_MINUTES, help="no refit starts after this")
    ap.add_argument("--merge", metavar="FOLDER", help="average the seeds' files under FOLDER instead")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.merge:
        print(json.dumps(merge(Path(a.merge), Path(a.out)), indent=1))
        return 0
    for day in (a.last, a.check_cut):
        if day and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            ap.error(f"not a day (YYYY-MM-DD): {day}")
    if a.check_cut and not sb.KEEP_FROM <= a.check_cut < a.last:
        ap.error(f"--check-cut must lie between {sb.KEEP_FROM} and {a.last}")
    started = time.time()
    runs, loaded = load(sb.ReadOnlyStore(), a.last)
    log.info("runs: %s", json.dumps(loaded))
    try:
        notes = run(runs, a.seed, Path(a.out), loaded, a.check_cut, started, a.max_minutes, **designs(a.set))
    except sb.OutOfTime as exc:
        log.error("stopped: %s. Run the same command with %s in place to go on", exc, a.out)
        return sb.STOPPED
    print(json.dumps({k: notes[k] for k in ("seed", "rows", "null_share_by_year", "gain_over_bsp", "networks", "cut_check", "minutes")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
