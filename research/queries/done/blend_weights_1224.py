"""Two blend tests on held out-of-sample files. Read-only; nothing is served. Register both in the ledger first.

PART A, blend-price-weight: the served gate gives race_xent (rx) weight 1 at the pair's ranks 1-3, 0.5 at 4-7 and 0
from 8, set by hand on 28 Sep for other members. The variant gives it w = a + b (ln(the pair's price) - 2.5), clamped
to 0-1, a and b fitted on earlier folds by the race-normalised log-price error (fold 0 keeps the served gate).
Reading, on gate_fxhm (run 50990998426, folds 1 on): PASS if the paired error is at least 0.0007 below the served
gate's with the 90% race interval below zero on all races and below zero on the flat/AW and over jumps, and neither
Brier skill nor concordance is resolved worse. Beside, not readings: the same on gate_fx (same run) and gate_stn
(run 44715810929); the owner's staking CLV (scripts/clv_betfair.py) for both blends. Known before the run: Part A was
read on this window on 24 Dec (-0.0012), so this confirms the arithmetic and adds the CLV; it is not fresh evidence.

PART B, figure-by-price: iteration 131's figure member failed on Brier skill (resolved worse) with one weight for every
runner. A plain stretch of the blend (power 1.03 on the within-race log deviation, no model) already gives the same
reading on this window (-0.0037, Brier skill -0.00029 resolved worse: stretch.py, 24 Dec), so the question is whether the
figure knows anything beyond stretch. On gate_stn's members, base = Part A's blend; three arms, walk-forward, weights
linear in ln(price): FIG adds the figure (less its race's mean), STR adds the base's own log deviation (stretch), BOTH
adds the two. The loss is the error + LAM x race cross-entropy with LAM = 15, where stretch alone earns nothing (the best
power is 0.99-1.01), so a weight that buys the outsiders with the front of the market is not chosen.
The one reading: FIG against Part A's blend, same pass rule, and race cross-entropy not resolved worse. BOTH against STR
says what the figure adds. If FIG fails, the figure member is closed for good.

    python research/queries/blend_weights_1224.py            # in research-query.yml (artifacts, horse_racing.db)
    STRAT100_OOS_DIR=<dir with the oos_*.csv> BLEND_NO_CLV=1 python blend_weights_1224.py      # local
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO = Path(os.environ.get("ASHCROFT_REPO", os.getcwd()))
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
import compare_oos_runs as C  # noqa: E402

HOLDOUT_FROM = "2026-03-28"
KEY = ["race_date", "race_time", "track", "horse_name"]
OUT = Path(os.environ.get("BLEND_OUT", "out/blend_weights_1224"))
IT135, IT131 = (50990998426, "research-iter135"), (44715810929, "research-iter131")
SETS = {"fxhm": (IT135, "gate_fxhm", ["fxhm_stn", "fxhm_dml_stn", "fxhm_rx16_stn"]),
        "fx": (IT135, "gate_fx", ["fx_stn", "fx_dml_stn", "fx_rx16_stn"]),
        "stn": (IT131, "gate_stn", ["stn", "dml_stn", "rx16_stn"])}
SERVED = np.array([1, 1, 1, .5, .5, .5, .5, 0])
CENTRE, EPS, LAM = 2.5, .03, 15.
_zips: dict = {}


def say(*a):
    print(*a, flush=True)


def _artifacts(run, prefix):
    if run not in _zips:
        import requests
        token, repo = os.environ.get("GITHUB_TOKEN"), os.environ["GITHUB_REPOSITORY"]
        hd = {"Authorization": f"Bearer {token}"}
        arts, page = [], 1
        while True:
            r = requests.get(f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100&page={page}",
                             headers=hd, timeout=60)
            r.raise_for_status()
            got = r.json()["artifacts"]
            arts += got
            if len(got) < 100:
                break
            page += 1
        _zips[run] = []
        for a in [a for a in arts if a["name"].startswith(prefix)]:
            z = requests.get(a["archive_download_url"], headers=hd, timeout=900)
            z.raise_for_status()
            _zips[run].append(zipfile.ZipFile(io.BytesIO(z.content)))
    return _zips[run]


def oos(src, name):
    """One arm's file, the locked holdout dropped before anything else."""
    f, local = f"oos_{name}.csv", os.environ.get("STRAT100_OOS_DIR")
    buf = Path(local) / f if local and (Path(local) / f).exists() else None
    if buf is None:
        for zf in _artifacts(*src):
            hit = [n for n in zf.namelist() if os.path.basename(n) == f]
            if hit:
                buf = io.BytesIO(zf.read(hit[0]))
                break
    if buf is None:
        raise SystemExit(f"no data found: {f} in run {src[0]}")
    d = pd.read_csv(buf, dtype={"race_time": str}, low_memory=False)
    d["race_date"] = d["race_date"].astype(str).str[:10]
    return d[d["race_date"] < HOLDOUT_FROM].reset_index(drop=True)


class Set:
    def __init__(s, src, gate, members, figure=None):
        d = oos(src, gate)
        cols = {}
        for m in members + ([figure] if figure else []):
            v = oos(src, m).drop_duplicates(KEY).set_index(KEY)
            cols[m] = v["predicted_figure" if m == figure else "predicted_bfsp"].reindex(pd.MultiIndex.from_frame(d[KEY])).to_numpy(float)
        ok = (pd.to_numeric(d["predicted_bfsp"], errors="coerce") > 1).to_numpy().copy()
        for v in cols.values():
            ok &= np.isfinite(v)
        if (~ok).any():
            raise SystemExit(f"{gate}: {(~ok).sum()} runners lack a member's price")
        s.d = d
        s.r = pd.factorize(d["race_date"] + "|" + d["track"].astype(str) + "|" + d["race_time"])[0]
        s.R = s.r.max() + 1
        s.fold = pd.to_numeric(d["fold_idx"]).to_numpy(int)
        b = pd.to_numeric(d["bfsp"], errors="coerce").to_numpy(float)
        s.has = np.isfinite(b) & (b > 1)
        s.y = np.log(np.where(s.has, b, 1.))
        ip = np.where(s.has, np.exp(-s.y), 0.)
        s.p = ip / np.bincount(s.r, ip)[s.r]
        s.g = np.log(d["predicted_bfsp"].to_numpy(float))
        h, dm, x = (s.nz(np.log(cols[m])) for m in members)
        s.pair, s.x = s.nz((h + dm) / 2), x
        rk = pd.Series(s.pair).groupby(s.r).rank(method="first").to_numpy(int)
        w = SERVED[np.minimum(rk, 8) - 1]
        off = np.abs(s.nz(w * x + (1 - w) * s.pair) - s.g).max()
        say(f"{gate}: {len(d):,} runners, {s.R:,} races, {d.race_date.min()} to {d.race_date.max()}; "
            f"the served gate rebuilt from its members, largest difference {off:.1e}")
        if off > 1e-6:
            raise SystemExit("the served gate is not reproduced: the members or the weights are not the file's")
        s.fig = s.dev(cols[figure]) if figure else None

    def nz(s, lp):
        return lp + np.log(np.bincount(s.r, np.exp(-lp)))[s.r]

    def dev(s, v):
        return v - (np.bincount(s.r, v) / np.bincount(s.r))[s.r]

    def fit(s, ref, X, rows, lam):
        """theta of lp = ref + X theta, the book renormalised: smooth |log error| a runner + lam x race cross-entropy."""
        i = np.flatnonzero(rows)
        r = np.unique(s.r[i], return_inverse=True)[1]
        R, N = r.max() + 1, s.has[i].sum()
        ref, X, y, p, ok = ref[i], X[i], s.y[i], s.p[i], s.has[i]

        def f(th):
            lp = ref + X @ th
            e = np.exp(-lp)
            S = np.bincount(r, e, minlength=R)
            q, n = e / S[r], lp + np.log(S)[r]
            t = np.where(ok, n - y, 0.)
            h = np.sqrt(t * t + EPS * EPS)
            G = t / h / N + lam * p / R
            return h[ok].mean() + lam * (p * n).sum() / R, X.T @ (G - q * np.bincount(r, G, minlength=R)[r])
        return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x

    def forward(s, ref, X, start, lam, clamp=None):
        """Fold k by a fit on folds before k; the first fold keeps `start`."""
        out, th = start.copy(), {}
        for k in sorted(set(s.fold))[1:]:
            t = s.fit(ref, X, s.fold < k, lam)
            m = s.fold == k
            th[int(k)] = t.round(3).tolist()
            out[m] = (ref[m] + np.clip(clamp[0][m] @ t, 0, 1) * clamp[1][m]) if clamp else (ref + X @ t)[m]
        return s.nz(out), th

    def write(s, lp, name):
        o = s.d.copy()
        o["predicted_bfsp"] = np.exp(lp)
        if "overlay_pct" in o:
            o["overlay_pct"] = (o["bfsp"] / o["predicted_bfsp"] - 1) * 100
        o.to_csv(OUT / f"oos_{name}.csv", index=False)
        return OUT / f"oos_{name}.csv"


def read(title, base, var, xent=False):
    """The standing readings, on the folds the weights were fitted for (1 on)."""
    b, v = C.load(str(base), {1, 2, 3, 4, 5}), C.load(str(var), {1, 2, 3, 4, 5})
    m = C.paired(b, v)
    lo, hi = C.race_bootstrap(m.delta.to_numpy(), m.raceid.to_numpy())
    k, x, f, c = C.paired_skill_deltas(b, v, m.raceid.to_numpy()), C.race_xent(m), C.fold_reading(m), C.by_code(m, b)
    rk = C.by_rank(m)
    ok = (m.delta.mean() <= -.0007 and hi < 0 and k["brier_skill_ci"][1] >= 0 and k["concordance_ci"][1] >= 0
          and len(c) == 2 and (c["ci_hi"] < 0).all() and (not xent or x["ci"][0] <= 0))
    say(f"\n== {title}: {len(m):,} runners, {m.raceid.nunique():,} races")
    say(f"error {m.err_b.mean():.4f} -> {m.err_v.mean():.4f}, paired {m.delta.mean():+.4f} ({lo:+.4f} to {hi:+.4f}); by fold "
        + ", ".join(f"{i}: {d:+.4f}" for i, d in f["by_fold"].items()))
    say(f"Brier skill {k['brier_skill']:+.5f} ({k['brier_skill_ci'][0]:+.5f} to {k['brier_skill_ci'][1]:+.5f}); concordance "
        f"{k['concordance']:+.5f} ({k['concordance_ci'][0]:+.5f} to {k['concordance_ci'][1]:+.5f}); race cross-entropy "
        f"{x['delta']:+.5f} ({x['ci'][0]:+.5f} to {x['ci'][1]:+.5f})")
    say(c.round(4).to_string(index=False))
    say(rk.round(4).to_string(index=False))
    say("PASS" if ok else "FAIL", "at the reading")
    return ok


def clv(path):
    if os.environ.get("BLEND_NO_CLV"):
        return
    r = subprocess.run([sys.executable, "scripts/clv_betfair.py", "--predictions", str(path), "--db", "horse_racing.db",
                        "--until", HOLDOUT_FROM], capture_output=True, text=True)
    (OUT / f"clv_{path.stem}.txt").write_text(r.stdout)
    say(f"\n== CLV {path.stem}\n" + "\n".join(l for l in r.stdout.splitlines() if "expected CLV" in l or "beside" in l)
        + (r.stderr[-1500:] if r.returncode else ""))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    say("PART A: race_xent's weight linear in the pair's log price")
    keep = {}
    for tag, (src, gate, members) in SETS.items():
        if os.environ.get("STRAT100_OOS_DIR") and not (Path(os.environ["STRAT100_OOS_DIR"]) / f"oos_{gate}.csv").exists():
            say(f"{gate}: not in STRAT100_OOS_DIR, skipped")
            continue
        s = Set(src, gate, members, "fig" if tag == "stn" else None)
        Z = np.stack([np.ones(len(s.g)), s.pair - CENTRE], 1)
        gap = s.x - s.pair
        lin, th = s.forward(s.pair, Z * gap[:, None], s.g, 0., clamp=(Z, gap))
        say("weights by fold (a, b):", th)
        b, v = s.write(s.g, gate), s.write(lin, f"{gate}_linear")
        read(f"A {gate}_linear against {gate}" + (" (THE READING)" if tag == "fxhm" else " (beside)"), b, v)
        full = s.fit(s.pair, Z * gap[:, None], np.ones(len(s.g), bool), 0.)
        say(f"fitted on every development fold (for serving, not a result): w_rx = {full[0]:.4f} {full[1]:+.4f} (ln price - {CENTRE})")
        if tag == "fxhm":
            clv(b), clv(v)
        keep[tag] = (s, lin, v)
    if "stn" not in keep:
        return
    say("\nPART B: the figure member, by price, against stretch")
    s, lin, base = keep["stn"]
    Z = np.stack([np.ones(len(lin)), lin - CENTRE], 1)
    own = s.dev(lin)
    out = {}
    for n, X in {"fig": Z * s.fig[:, None], "str": Z * own[:, None],
                 "both": np.c_[Z * s.fig[:, None], Z * own[:, None]]}.items():
        lp, th = s.forward(lin, X, lin, LAM)
        say(f"{n}: weights by fold {th}")
        out[n] = s.write(lp, f"gate_stn_linear_{n}")
        read(f"B {n} against gate_stn_linear" + (" (THE READING)" if n == "fig" else " (beside)"), base, out[n], xent=True)
    read("B both against str: what the figure knows beyond stretch (beside)", out["str"], out["both"])
    clv(out["fig"])


if __name__ == "__main__":
    main()
