"""D19 of the 1224 repairs: the results table's race type "Non-Handicap" is not a handicap (toy text, mechanics only)."""

import pandas as pd
import pytest

from model import feature_fixes as ff

TEXT = pd.Series(["non-handicap", "handicap", "handicap nursery", "novices hurdle", "non-handicap betway handicap", "handicap chase", "h'cap stakes", ""])


@pytest.mark.parametrize("value, want", [
    ("", [True, True, True, False, True, True, False, False]),          # as served: the word is in the text
    ("1130", [True, True, True, False, True, True, False, False]),
    ("1224", [False, True, True, False, True, True, False, False])])    # a race whose NAME says handicap still counts
def test_non_handicap_is_not_a_handicap(monkeypatch, value, want):
    monkeypatch.setenv(ff.FLAG, value)
    assert ff.says_handicap(TEXT).tolist() == want


def test_the_three_places_read_it(monkeypatch):
    import inspect

    from model import intent_features
    from model.blocks import handicap_angles, hrb_machine
    for m in (intent_features, handicap_angles, hrb_machine):
        assert "says_handicap(" in inspect.getsource(m)
