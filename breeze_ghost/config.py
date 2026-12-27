"""Comparison config: two clips, two lots, the splits file and how each clip is locked to the official clock."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from . import sheet
from .official import ClipSync, Splits


@dataclass(frozen=True)
class Runner:
    role: str
    lot: str
    name: str
    label: str
    clip: str
    splits: Splits
    sync: ClipSync


@dataclass(frozen=True)
class Comparison:
    id: str
    title: str
    path: Path
    splits_path: Path
    fps: float
    frames: tuple[int, int]
    base: Runner
    ghost: Runner

    def clip_path(self, runner: Runner, clips_dir: Path | None) -> Path:
        p = Path(runner.clip)
        if not p.is_absolute():
            if clips_dir is None:
                raise ValueError("relative clip paths need --clips DIR")
            p = clips_dir / p
        return p


def load(path: str | Path) -> Comparison:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    splits_path = (path.parent / cfg["splits"]).resolve()
    rows = sheet.load(splits_path)
    points = tuple(cfg["timing_points"])
    fps = float(cfg["fps"])
    runners = {}
    for role in ("base", "ghost"):
        r = cfg[role]
        lot = str(r["lot"])
        if lot not in rows:
            raise KeyError(f"{path}: lot {lot}: no data found in {cfg['splits']}")
        row = rows[lot]
        bad = sheet.cross_check(row)
        if bad:
            raise ValueError("official splits do not add up: " + "; ".join(bad))
        sp = Splits(lot=lot, name=r["name"], points=points,
                    seg_dist=tuple(float(row[f"d{i}"]) for i in range(1, 6)),
                    seg_time=tuple(float(row[f"sec{i}"]) for i in range(1, 6)),
                    source=row.get("source", ""))
        # parallax_frames: the measured crossing is along the camera's line of sight to the post, not square to the
        # track; a horse running nearer the camera crosses that line early. Added to the measured frame.
        sync = ClipSync(sp, point=r["sync"]["point"],
                        frame=float(r["sync"]["frame"]) + float(r["sync"].get("parallax_frames", 0.0)), fps=fps)
        runners[role] = Runner(role, lot, r["name"], r.get("label", f"Lot {lot}"), r["clip"], sp, sync)
    f0, f1 = cfg["frames"]
    return Comparison(cfg["id"], cfg.get("title", ""), path, splits_path, fps, (int(f0), int(f1)), runners["base"], runners["ghost"])
