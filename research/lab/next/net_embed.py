"""net_embed: net_mlp with a learned vector for each category code the matrix holds (columns *_cat), each runner's code dropped 40% of the time.

Idea: a course, a yard or a sire has a price habit no rate column states. Known before the run: the engine's matrix holds course, race type, surface, sex and
headgear codes (model/bfsp_features.py CONTEXT_FEATURES) and NO trainer, jockey, sire or horse code, so those four are skipped, and said so
below; levels with fewer than 50 runners before the first scored fold are one level, "other". With no code at all nothing is fitted.
PASS: better than net_mlp on the same rows by at least 0.0007 with the 90% race interval below zero (scripts/compare_quick.py on the two files);
the blend with cx2 is read as net_mlp's.
"""
# pip: torch==2.16.0
import os
import sys

sys.path.insert(0, os.getcwd())
from research.lab import core, nets  # noqa: E402

WANTED = {"trainer": ("trainer",), "jockey": ("jockey",), "sire": ("sire",), "course": ("track", "course"), "horse": ("horse_name", "horse_id")}


def run(lab=None):
    lab = lab or core.open_lab()
    held = [c for c in lab.names if c.endswith("_cat")]
    nets.say("codes held:", ", ".join(held) or "none", "; not held, skipped:",
             ", ".join(w for w, keys in WANTED.items() if not any(c.startswith(keys) for c in held)) or "none")
    if not held:
        return nets.say("net_embed: SKIPPED, the matrix holds no *_cat column")
    I = nets.Inputs(lab, cats=True)
    nets.say("levels embedded:", I.levels)
    if not I.levels:
        return nets.say("net_embed: SKIPPED, no code has two levels with 50 runners")
    return nets.run_net(lab, "net_embed", lambda I, pos: nets.Net(I.P, levels=I.levels), inputs=I)


if __name__ == "__main__":
    core.main(run)
