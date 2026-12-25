"""The fold files of a run (<tag>_f<k>.csv, a job a fold) as one price a tag, read with the lab's own report.

    python -m research.lab.collect --dir folds [--tags mem_rel mem_rx]     every fold file under a folder (the workflow's last job)
    GITHUB_TOKEN=... python -m research.lab.collect --run <run id>         the run's own lab-<tag>_f<k> artifacts

With the lab's matrix in LAB_DIR the report is an experiment's, money and all. Without it the runners, the results and the BSP are those of
gate_fxhm's public file (LAB_BASE_DIR, or GitHub): the same readings but the money, whose morning prices no public file holds.
Each tag is read against gate_fxhm, cx2, stn2 and its own control among the tags read (a control that lacks a fold: apart, on the folds both have); then
side by side, and each less its control curve matched. out/lab/<tag>.csv holds every fold the tag has. A tag that cannot be read is said, the others are
read, exit 1.
"""
from __future__ import annotations

import argparse
import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from research.lab import core, pool, score
from research.lab.core import HOLDOUT, KEY, SCORED, out_dir, say

#: what each tag has to beat (its docstring): another tag of the run, or an earlier run's price
CONTROL = {"long_race": "fxhm_rx16_stn", "long_ce": "fxhm_rx16_stn", "mem_logit": "mem_logit_nocm", "mem_rel": "mem_logit", "mem_own": "mem_rel", "mem_rx": "fxhm_rx16_stn"}
FOLD = re.compile(r"(.+)_f([0-4])\.csv$")
AGAINST = ("gate_fxhm", "cx2", "stn2")


class PublicLab(core.Lab):
    """What the report reads of a lab, from the served gate's out-of-sample file: no features, no morning prices."""

    def __init__(self):
        from model.race_shape import race_code
        o = core._base_frame("gate_fxhm")
        o = o[pd.to_numeric(o["bfsp"], errors="coerce") > 1].drop_duplicates(KEY, keep="last").sort_values(["race_date", "race_time", "track"], kind="stable").reset_index(drop=True)
        assert o["race_date"].max() < HOLDOUT
        m = o[KEY].astype(str)
        pos = pd.to_numeric(o["placing_numerical"], errors="coerce").to_numpy(float)
        m["race"] = pd.factorize(m["race_date"] + "|" + m["race_time"] + "|" + m["track"])[0].astype(np.int64)
        m["code"], m["n"] = race_code(o).astype(str), np.bincount(m["race"])[m["race"]]
        m["bfsp"], m["won"], m["placing"] = o["bfsp"].astype(float), (pos == 1).astype(float), np.where(pos > 0, pos, np.nan)
        m["dist"], m["fold"] = pd.to_numeric(o["dist_furlongs"], errors="coerce"), o["fold_idx"].astype(int)
        for c in ("lbsc", "nfp", "wap", "wap_vol", "wap_bsp"):
            m[c] = np.nan
        self.dir, self.info, self.names, self._group, self.live, self.meta = Path("no-matrix"), {}, [], {}, False, m
        self.n, self.race, self.fold = len(m), m["race"].to_numpy(), m["fold"].to_numpy()
        self.R, self._bases = int(self.race.max()) + 1, {}
        self.y = self.race_softmax(-np.log(m["bfsp"].to_numpy()))


def files(folder=None, run=None) -> dict:
    """{tag: {fold: its frame}} of a folder, or of a run's artifacts (a fold run again: its last artifact)."""
    got: dict = {}

    def add(name, read):
        name = os.path.basename(name)
        if re.search(r"_f[0-4]\.txt$", name):                    # a fit the clock cut short is said beside its price
            for x in read().decode(errors="replace").splitlines():
                if "NOT THE RULE" in x:
                    say(f"  {name}: {x.strip()}")
        if hit := FOLD.search(name):
            if int(hit[2]) in got.setdefault(hit[1], {}):
                raise ValueError(f"{name} is there twice")
            got[hit[1]][int(hit[2])] = pd.read_csv(io.BytesIO(read()), dtype={c: str for c in KEY})
    if run:
        from research.strat100 import data_a as da
        for z in dict(reversed(da._artifact_zips(int(run), "lab-", {}))).values():     # GitHub lists the newest first: of two by one name, that one
            for n in z.namelist():
                add(n, lambda z=z, n=n: z.read(n))
    else:
        for f in sorted(Path(folder).rglob("*.*")):
            add(f.name, f.read_bytes)
    return got


def join(lab, tag, parts) -> np.ndarray:
    """One tag's log share over the folds it has, each file held to its own fold's runners."""
    f = pd.concat([d.assign(k=k) for k, d in sorted(parts.items())], ignore_index=True)
    if f.duplicated(KEY).any():
        raise ValueError(f"{tag}: {int(f.duplicated(KEY).sum())} runners priced twice")
    idx = pd.MultiIndex.from_frame(lab.meta[KEY].astype(str))
    at = pd.Series(np.arange(lab.n), index=idx)[(lab.fold >= 0) & ~idx.duplicated(keep="last")].reindex(pd.MultiIndex.from_frame(f[KEY])).to_numpy()
    if np.isnan(at).any() or (lab.fold[at.astype(int)] != f["k"]).any():
        raise ValueError(f"{tag}: {int(np.isnan(at).sum())} runners are not scored ones, or a file holds another fold's")
    for k, d in sorted(parts.items()):
        if len(d) != (n := int((lab.fold == k).sum())):
            say(f"  {tag}: fold {k} has {len(d):,} of {n:,} runners")
    if lacks := [k for k in SCORED if k not in parts]:
        say(f"  {tag}: no file for folds {lacks}: read on the others")
    u = np.full(lab.n, np.nan)
    u[at.astype(int)] = -np.log(f["predicted_bfsp"].to_numpy(float))
    return lab.race_softmax(u)


def read(lab, tag, u) -> dict:
    """The lab's report of one tag, {name: its numbers}: against the earlier runs, and its control. A control that lacks a fold of the tag's is read
    apart: beside it in one report it would take that fold's runners out of every reading, and out of the tag's own file."""
    c, has = CONTROL.get(tag), np.isfinite(u[tag])
    both = has & np.isfinite(u[c]) if c in u else has
    whole = c in core.BASES or (c in u and both.sum() == has.sum())
    out = {tag: lab.report(tag, u[tag], against=(*AGAINST, c) if whole else AGAINST)}
    if c in u and not whole and both.any():
        out[f"{tag}_by_{c}"] = lab.report(f"{tag}_by_{c}", u[tag], rows=np.flatnonzero(both), against=(c,))
    return out


def matched(lab, tag, u) -> None:
    """The tag less its control, both with the miss memory (a miss two days old) and both with their curve redrawn on the earlier folds (CHAIN.md: a loss
    that only stretches the curve lowers the error and earns nothing; score._matched reads the tag against the earlier runs, not against another tag)."""
    if (c := CONTROL.get(tag)) not in u and c not in core.BASES:
        return
    try:
        b = lab.base(c)
    except Exception as e:  # noqa: BLE001 - as the report: a base that cannot be fetched is said, no more
        return say(f"{tag} less {c}, curve matched: not read ({type(e).__name__}: {e})")
    rows = np.flatnonzero(np.isfinite(u[tag]) & np.isfinite(b))
    if len(f := np.unique(lab.fold[rows])) < 2:
        return
    R, Q = score.Races(lab, rows), score.Races(lab, late := rows[lab.fold[rows] > f[0]])
    M, at = pool.Memory(R.m, lag=2), np.searchsorted(rows, late)
    s = [Q.stats(Q.soft(pool.curve(M.on(R.soft(x[rows])), R.lb, R.g, R.fold, first=f[1])[at])) for x in (u[tag], b)]
    say(f"{tag} less {c}, both with the memory and curve matched, {len(late):,} runners of folds {', '.join(map(str, f[1:]))}:")
    say(score._pair(f"error {Q.level(s[0])['error']:.4f} and {Q.level(s[1])['error']:.4f}", Q.paired(*s)))


def table(got: dict) -> None:
    iv = lambda t, f="+.4f": f"{t[0]:{f}} ({t[1]:{f}} to {t[2]:{f}})"  # noqa: E731
    say("\nSide by side (error mean |log(price / BSP)|; CE race cross-entropy to the BSP x1000; differences with 90% race intervals; the blend's weight from earlier folds)")
    for tag, r in got.items():
        lv = r["level"][tag]
        say(f"{tag}: {r['runners']:,} runners, error {lv['error']:.4f}, CE {lv['ce']:.2f}, Brier skill {lv['brier_skill']:+.4f}, concordance {lv['concordance']:.4f}")
        for a, x in r["paired"].items():
            b = r["blend"][a]
            say(f"    less {a:16s} error {iv(x['error'])}  CE {iv(x['ce'], '+.2f')}   | blend {b['level']['error']:.4f}, less {a} {iv(b['less_base']['error'])}  CE {iv(b['less_base']['ce'], '+.2f')}")
        for a, x in (r.get("matched") or {}).get("paired", {}).items():
            if tag in a:
                say(f"    with the memory, curve matched: {a}: error {iv(x['error'])}  CE {iv(x['ce'], '+.2f')}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir")
    ap.add_argument("--run")
    ap.add_argument("--tags", nargs="*")
    a = ap.parse_args(argv)
    if bool(a.dir) == bool(a.run):
        ap.error("one of --dir and --run")
    got = {t: p for t, p in files(a.dir, a.run).items() if not a.tags or t in a.tags}
    if not got:
        raise SystemExit("no data found: no <tag>_f<fold>.csv there")
    lab = core.open_lab() if (core.lab_dir() / "names.json").exists() else PublicLab()
    say("folds:", ", ".join(f"{t} {sorted(p)}" for t, p in got.items()))
    u, out, bad = {}, {}, []

    def each(tags, do):                                          # one tag that cannot be read never costs the others
        for t in tags:
            try:
                do(t)
            except Exception as e:  # noqa: BLE001
                bad.append(t)
                say(f"  {t} NOT READ: {type(e).__name__}: {e}")

    def held(t):                                                 # every price it has, whatever a report leaves out
        ok = np.isfinite(u[t])
        lab.meta.loc[ok, KEY].assign(predicted_bfsp=np.exp(-u[t][ok])).to_csv(out_dir() / f"{t}.csv", index=False)

    each(got, lambda t: u.update({t: join(lab, t, got[t])}))
    lab._bases.update(u)                                         # a tag can be read against another
    each(list(u), held)
    each(list(u), lambda t: out.update(read(lab, t, u)))
    each(list(u), held)                                          # again: a report writes the runners it read, no more
    table(out)
    each(list(u), lambda t: matched(lab, t, u))
    if bad:
        raise SystemExit(f"not read: {', '.join(dict.fromkeys(bad))}")


if __name__ == "__main__":
    main()
