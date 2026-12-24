"""The miss memory moved to model/miss_memory.py on 24 Dec 2026, when its serving hook was written; the research queries that
imported it from here read the same code."""
from model import miss_memory as _m
from model.miss_memory import *  # noqa: F401,F403
from model.miss_memory import _Book, _centred, _clean  # noqa: F401

CODE = _m
