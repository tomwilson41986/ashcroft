"""The residual lab's own fits (residual_lab.py ``fit``, unchanged) on pit_confirm's frozen snapshot, whose rows run to
23 December 2026; the lab's cache ends on 6 December (ledger greyhound-blend-newest-1225). S3 is only read.

    python -m research.greyhound.blend_newest --snapshot 51745211161 --arms cur --fold 2026-12-06:2026-12-31 \
        --seeds 13-18 --holdout --out out/arms
"""
from __future__ import annotations

import sys

from research.greyhound import blend_forward as bf
from research.greyhound import pit_confirm as pc
from research.greyhound import residual_lab as lab


def loader(run: str, store=None):
    """A stand-in for ``residual_lab.load``: the same six values, from the snapshot."""
    def load(want_pit: bool, extra=None, want: tuple[str, ...] = ()):
        from sources.common import Store
        if want:
            raise SystemExit(f"the snapshot holds no made block: {want}")
        A, names, m, meta = bf.snapshot(store or Store(), run)
        table = set(meta["table_columns"])
        source = ["pit" if c in table else "engine" for c in names]
        m = m[[c for c in lab.KEEP if c in m.columns]].reset_index(drop=True)
        notes = {"snapshot": str(run), "engine": meta["hash"], "rows": int(len(m)), "last_day": str(m.day.max()),
                 "columns": {s: source.count(s) for s in ("engine", "pit")}}
        return A, names, source, source, m, notes
    return load


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    i = argv.index("--snapshot")
    run = argv[i + 1]
    if not run.isdigit():
        raise SystemExit("--snapshot: a run id")
    del argv[i:i + 2]
    lab.load = loader(run)
    return lab.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
