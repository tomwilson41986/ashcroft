"""The day the blocks with a calendar of their own count from (shared by them; not a block).

A block that refits every so many days (closed_form, mm_ratings, time_projection) or numbers a sire's seasons
(sire_season) counted from the first day of whatever frame it was given, so a history that started a week later moved
every snapshot and the live card no longer matched the matrix (the review of 24 Dec 2026). They count from ORIGIN, the
first day of the history the models are trained on, whichever day the frame starts, after it or before: another start
changes a value only by the runs it lacks or adds.
"""

from __future__ import annotations

import numpy as np

ORIGIN = int(np.datetime64("2018-01-01", "D").astype(np.int64))         # a day number as race_shape.day_index gives it


def snapshots(day: np.ndarray, step: int) -> range:
    """The days ORIGIN + k x step from the first with a row before it to the frame's last day. day: day_index's (-1 no
    date)."""
    ok = day >= 0
    if not ok.any():
        return range(0)
    return range(ORIGIN + step * ((int(day[ok].min()) - ORIGIN) // step + 1), int(day[ok].max()) + 1, step)
