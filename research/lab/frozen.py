"""A fitted member of the lab kept as text, and its price made again from it on any frame of the lab's features (25 Dec 2026).

    save_booster(b, path)          a LightGBM booster as the lines its forecast needs, compressed, in letters (the lab's artifacts hold no binary file)
    load_booster(path)             the booster again: the same forecast to the last digit
    form(d, weights)               a weighted sum of linear.frame's columns, a line a column: where it is winsorised, its spread, a weight for each group of runners
    number(x, race, who, f, of)    its number on a plain frame, as linear.frame and linear.predict (or cells.cross) make it. who: each runner's group
    price(x, race, code, m, of, cats)   the member's log share a runner: x the lab's features by name, a race's runners anywhere in the frame

The extra columns a member may read are "ridge" (race_trees.ridge_columns: groups flat, all-weather, jumps) and "sum" (cells.sum_columns: 50 cells; the trees start from it).
A category's code is the lab's: the frame has to be built with the lab's vocabulary (Lab.info["cats"]), as research/lab/done/sum_card.py builds the card's.
"""
from __future__ import annotations

import base64
import json
import lzma
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from research.lab import cells, linear as ln

IDLE = ("split_gain=", "leaf_weight=", "leaf_count=", "internal_value=", "internal_weight=", "internal_count=", "tree_sizes=")     # a forecast reads none of them


def save_booster(b, path) -> None:
    text = b.model_to_string().split("\nfeature_importances")[0]
    text = "\n".join(x for x in text.split("\n") if not x.startswith(IDLE)) + "\n"
    Path(path).write_bytes(base64.b85encode(lzma.compress(text.encode(), preset=6)))


def load_booster(path):
    import lightgbm as lgb
    return lgb.Booster(model_str=lzma.decompress(base64.b85decode(Path(path).read_bytes())).decode())


def form(d, weights: dict) -> pd.DataFrame:
    """d: the frame the sum was fitted on; weights: {group: a weight a column}, "pooled" for a group without one of its own."""
    how = np.array(d.how, float)
    return pd.DataFrame({"column": d.cols, "block": d.groups, "low": how[:, 0], "high": how[:, 1], "spread": how[:, 2], **{f"weight_{k}": w for k, w in weights.items()}})


def number(x: pd.DataFrame, race, who, f: pd.DataFrame, of: dict) -> np.ndarray:
    """of: {block: its features}, for the counts of what a block lacks."""
    g = np.unique(np.asarray(race), return_inverse=True)[1]
    m, out = g.max() + 1, np.zeros(len(x))
    groups, at = np.unique(np.asarray(who).astype(str), return_inverse=True)
    W = np.stack([f[f"weight_{k}" if f"weight_{k}" in f else "weight_pooled"].to_numpy(np.float32) for k in groups], 1)
    col = lambda n: np.where(np.isfinite(v := x[n].to_numpy(np.float32).astype(np.float64)), v, np.nan)  # noqa: E731
    for c, w in zip(f.itertuples(index=False), W):
        name, is_level, k = c.column.partition("=")
        if c.column.startswith("missing:"):
            v = np.sum([np.isnan(col(n)) for n in of[c.block]], axis=0, dtype=float)
        else:
            v = col(name)
            v = np.where(np.isnan(v), np.nan, v == float(k)) if is_level else np.clip(v, c.low, c.high) if np.isfinite(c.low) else v
        out += w[at] * np.nan_to_num(np.clip(ln.centre(v, g, m) / c.spread, -ln.CLIP, ln.CLIP)).astype(np.float32)
    return out


def groups(kind, x, code, cats) -> np.ndarray:
    if kind == "ridge":
        return pd.Series(np.asarray(code)).map(ln.POOL).fillna(0).to_numpy().astype(int)
    return cells.cells(SimpleNamespace(meta=pd.DataFrame({"code": np.asarray(code)}), info={"cats": cats}, col=lambda n: x[n].to_numpy(float)))


def keeper(kind, held) -> object:
    """What race_trees.ridge_columns or cells.sum_columns hands over, as a form in held["form"]."""
    return lambda d, w: held.update(form=form(d, dict(enumerate(w)) if kind == "ridge" else w))


def save(folder, name, booster, columns, kind=None, f=None, **said) -> None:
    to = Path(folder)
    to.mkdir(parents=True, exist_ok=True)
    save_booster(booster, to / f"frozen_{name}.txt")
    if kind:
        f.to_csv(to / f"frozen_{name}_{kind}.csv", index=False)
    (to / f"frozen_{name}.json").write_text(json.dumps({"columns": list(columns), "kind": kind, **said}))


def load(folder, name) -> dict:
    to = Path(folder)
    m = json.loads((to / f"frozen_{name}.json").read_text())
    m["booster"] = load_booster(to / f"frozen_{name}.txt")
    m["form"] = pd.read_csv(to / f"frozen_{name}_{m['kind']}.csv", keep_default_na=False, na_values={"low": [""], "high": [""]}) if m["kind"] else None
    return m


def price(x: pd.DataFrame, race, code, m: dict, of: dict, cats: dict, fill=None) -> np.ndarray:
    """fill(frame of the trees' own features, the race's number, m) -> the frame: what a card has to do with a value no training runner was ever without; the sums
    read the frame as it came, where a missing value weighs nothing."""
    g = np.unique(np.asarray(race), return_inverse=True)[1]
    more, start = {}, 0.0
    if m["kind"]:
        s = number(x, g, groups(m["kind"], x, code, cats), m["form"], of)
        more = {"ridge": s} if m["kind"] == "ridge" else cells.three(s, g)
        start = 0.0 if m["kind"] == "ridge" else s
    names = m["columns"][:len(m["columns"]) - len(more)]
    if m["columns"][len(names):] != list(more):
        raise ValueError(f"the booster's last columns are {m['columns'][len(names):]}, not {list(more)}")
    X = np.column_stack([(fill(x[names], g, m) if fill else x[names]).to_numpy(np.float32), *[c.astype(np.float32) for c in more.values()]])
    return ln.logshare(start + m["booster"].predict(X, raw_score=True), g)
