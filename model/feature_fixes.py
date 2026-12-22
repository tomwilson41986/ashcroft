"""The feature fixes of 30 Nov 2026, behind one switch, off by default.

The model audit of 24 Nov (reports/model_audit_1124.md) confirmed seven defects in features the served model reads.
Each fix changes served values, so none is served without a registered test and the owner's word (the owner, 30 Nov
2026: "fix all of these"). Until then every fix sits behind this one switch, and with it off every feature is
computed exactly as before, bit for bit (tests/test_feature_fixes_1130.py):

    ASHCROFT_FEATURE_FIXES=1130     on: the fixes below
    unset, empty or "0"             off: the features as served today (the default)

Any other value is refused, so a typo never builds a matrix nobody asked for.

    FA-01   model/blocks/handicap_angles.py  hca_wt_vs_mark against the race's mode of (weight - rating), not the
            top weight less the top rating taken from different runners
    FA-02   model/blocks/handicap_angles.py  the weight as the card prints it (before the claim) in training as live
    PED-1   model/blocks/pedigree_bayes.py   the prior strength by the one-way ANOVA moment estimator
    BF-1/MT-1  train_bfsp.py, evaluate_oos.py  the category codes fitted are the ones the stored vocabulary makes
    FS-1/CONN-1  model/race_shape.py         asof_decayed_mean exact past 1,000 half-lives (no silent cap)
    CMB-3   model/custom_metrics.py, model/bfsp_features.py  the going read by exact name, not substring order
    CMB-1   model/custom_metrics.py          the DSLR family in real days whatever the datetime unit

The switch is read where each feature is computed, so it reaches the feature build, a drop-in block built on the
cached matrix, the trainer and the live path alike. The feature cache keys a matrix built with it on apart
(model/feature_cache.cache_key), and the research loop runs an arm with it on (research/loop.json "env").
"""

from __future__ import annotations

import os
import re

FLAG = "ASHCROFT_FEATURE_FIXES"
VALUE = "1130"
_OFF = ("", "0")

#: the column the live path sets on rows that come from the 06:00 card (not the results table): their weight is
#: as printed, before the claim (FA-02)
CARD_ROW = "_card_row"


def setting() -> str:
    v = os.environ.get(FLAG, "").strip()
    if v not in _OFF and v != VALUE:
        raise ValueError(f"{FLAG}={v!r}: set it to {VALUE!r} for the fixes, or leave it unset")
    return "" if v in _OFF else v


def active() -> bool:
    """True when the 1130 fixes are on."""
    return setting() == VALUE


def adopt(metas) -> str:
    """Set the switch to the one the model being served was trained under (its metadata's "feature_fixes"; none for a
    model from before 22 Dec 2026), so a model and its features always go together, forward and on a roll back. The
    members of an averaged model must agree. A switch already set to another value is said and replaced. Called by
    predict_bfsp_today.load_bfsp_model only: training and research set the switch themselves."""
    want = {str(m.get("feature_fixes") or "") for m in metas}
    if len(want) > 1:
        raise ValueError(f"the model's members were trained under different feature fixes: {sorted(want)}")
    v = next(iter(want), "")
    if v not in _OFF and v != VALUE:
        raise ValueError(f"the model was trained under feature fixes {v!r}, which this code does not have")
    if setting() != ("" if v in _OFF else v):
        import logging
        logging.getLogger(__name__).info("feature fixes: %s, as the served model was trained", v or "off")
    if v in _OFF:
        os.environ.pop(FLAG, None)
    else:
        os.environ[FLAG] = v
    return v


def key_extra() -> str:
    """What the switch adds to the feature cache key: nothing when off, so the key is the one it always was."""
    v = setting()
    return f"{FLAG}={v}" if v else ""


# ---------------------------------------------------------------------------
# CMB-3: the going by exact name
# ---------------------------------------------------------------------------

#: the scale the engine always used, plus the Irish intermediate goings between their neighbours on it
GOING_CODES = {
    "heavy": 1.0, "soft to heavy": 1.5, "soft": 2.0, "yielding to soft": 2.25, "yielding": 2.5,
    "good to yielding": 3.25, "good to soft": 3.0, "good": 4.0, "good to firm": 5.0, "firm": 6.0, "hard": 7.0,
    "standard": 4.0, "standard to slow": 3.0, "slow": 2.0,
}
GOING_DEFAULT = 4.0                     # missing or unrecognised, as before


def going_code(g) -> float:
    """The going on the engine's scale, by its exact name. A longer description ('Good to Soft, Soft in places')
    reads as the name it starts with: the earliest name in the text, the longest at that position, so 'Good to Soft'
    is good to soft (3.0), never soft (2.0); 'Good to Firm' good to firm (5.0), never good (4.0)."""
    if not g or not isinstance(g, str):
        return GOING_DEFAULT
    gl = re.sub(r"\s+", " ", g.lower().strip())
    if gl in GOING_CODES:
        return GOING_CODES[gl]
    best = None
    for name, val in GOING_CODES.items():
        i = gl.find(name)
        if i >= 0 and (best is None or (i, -len(name)) < (best[0], -len(best[1]))):
            best = (i, name, val)
    return best[2] if best is not None else GOING_DEFAULT

