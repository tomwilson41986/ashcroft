"""The 2yo model's sale-lot matching and calendar (juvenile/). Hand-made rows: mechanics only, never scored."""

import pandas as pd

from juvenile.calendar import availability, rule_for
from juvenile.match import match
from juvenile.sources.sale_lots import dam_key


def _lots(rows):
    cols = ["dam_key", "year", "sale", "type", "lot", "sire", "sex", "foaled", "vendor", "buyer", "status",
            "price", "currency", "price_gbp", "read_at"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows], columns=cols)


def _runner(dam, sire, date, age=2):
    return {"horse_name": "X", "dam": dam, "stallion": sire, "race_date": date, "horse_age": age}


def test_dam_key_matches_the_store():
    assert dam_key("Million Spirits (IRE)") == "MILLION SPIRITS"
    assert dam_key("Zoë's Dream") == "ZOES DREAM"


def test_calendar_longest_pattern_and_conservative_month():
    assert rule_for("Goffs Orby Book 2").pattern == "goffs orby book 2"
    assert rule_for("Goffs Orby").pattern == "goffs orby"
    a = availability(pd.DataFrame({"sale": ["Tattersalls Guineas Breeze-Up", "Unknown Sale"], "year": [2024, 2024]}))
    assert a.loc[0, "available_from"] == pd.Timestamp("2024-06-01")      # latest month (May) + 1
    assert a.loc[0, "sale_end"] == pd.Timestamp("2024-05-31")
    assert a.loc[1, "available_from"] == pd.Timestamp("2025-01-01")      # unknown sale: hidden until next year
    assert pd.isna(a.loc[1, "sale_end"])


def test_breeze_up_hidden_before_it_is_public_and_yearling_seen():
    lots = _lots([
        ("MUM", 2023, "Goffs Orby", "yearling", "1", "Sea The Stars", "colt", 2022, "V1", "B1", "sold", 1, "EUR", 100000, ""),
        ("MUM", 2024, "Tattersalls Craven Breeze-Up", "2yo", "2", "Sea The Stars", "colt", 2022, "V2", "B2", "sold", 1, "GNS", 200000, ""),
    ])
    runners = pd.DataFrame([_runner("Mum (IRE)", "Sea The Stars (IRE)", "2024-04-20"),
                            _runner("Mum (IRE)", "Sea The Stars (IRE)", "2024-05-02")])
    out, counts = match(runners, lots)
    first = out[out["row"] == 0]
    second = out[out["row"] == 1]
    assert list(first["type"]) == ["yearling"]                            # Craven not public until 1 May
    assert sorted(second["type"]) == ["2yo", "yearling"]
    assert counts["lot_rows_hidden_until_public"] == 1


def test_clashing_sires_are_dropped_unless_the_runner_sire_picks_one():
    lots = _lots([
        ("MUM", 2023, "Goffs Orby", "yearling", "1", "Frankel", "colt", 2022, "V", "B", "sold", 1, "EUR", 1, ""),
        ("MUM", 2023, "Goffs Orby", "yearling", "9", "Dubawi", "filly", 2022, "V", "B", "sold", 1, "EUR", 2, ""),
    ])
    runners = pd.DataFrame([_runner("Mum", "Frankel (GB)", "2024-06-01"), _runner("Mum", "", "2024-06-01"),
                            _runner("Mum", "Kingman", "2024-06-01")])
    out, counts = match(runners, lots)
    assert list(out.loc[out["row"] == 0, "sire"]) == ["Frankel"]
    assert 1 not in set(out["row"]) and 2 not in set(out["row"])
    assert counts["rows_ambiguous_dropped"] == 1                          # row 1 (no sire); row 2 matches none


def test_withdrawn_and_other_foals_ignored():
    lots = _lots([
        ("MUM", 2023, "Goffs Orby", "yearling", "1", "Frankel", "colt", 2022, "V", "", "withdrawn", None, "EUR", None, ""),
        ("MUM", 2022, "Goffs Orby", "yearling", "2", "Frankel", "colt", 2021, "V", "B", "sold", 1, "EUR", 5, ""),
    ])
    out, _ = match(pd.DataFrame([_runner("Mum", "Frankel", "2024-06-01")]), lots)
    assert out.empty
