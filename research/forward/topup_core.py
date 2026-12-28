"""research/queries/done/topup_real_fills_1207.py as the forward readings run it: its days replaced, and from 14 Dec 2026
its all-weather split (R9 and the 'surface' table) read by race (research/surface.py), not by course (the owner,
14 Dec 2026: "apply the race-based surface to the other all-weather queries"; ledger
topup-cap2-forward-1207-amend-1214). The rules, their scoring and the reading are otherwise unchanged."""
import os

PATH = os.path.join(os.getcwd(), "research", "queries", "done", "topup_real_fills_1207.py")
_DAYS = 'DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-10-10", "2026-12-06")]'
_AW = 'f["aw"] = venue.str.contains("|".join(AW))'
_RACE_AW = '''from research import surface as _sf  # noqa: E402


def _preds(day):
    try:
        return pd.read_csv(io.BytesIO(s3.get_object(Bucket=bucket, Key=f"predictions/{day}.csv")["Body"].read()),
                           low_memory=False)
    except Exception:  # noqa: BLE001
        return None


f["surface_race"] = _sf.frame_surface(f, predictions_for=_preds)
f["aw"] = f["surface_race"] == "aw"
_by_mkt = f.drop_duplicates(["day", "market_id"])["surface_race"].value_counts().to_dict()
_by_course = int(venue.str.contains("|".join(AW)).sum())
say(f"the race's surface (research/surface.py), markets: {_by_mkt}; the course list would have marked {_by_course:,} "
    f"fills all-weather, the race marks {int(f['aw'].sum()):,}")'''
_LABEL = 'T["surface"] = np.where(T["aw"], "all-weather venue", "other")'


def source(first: str, last: str) -> str:
    src = open(PATH).read()
    for old in (_DAYS, _AW, _LABEL):
        assert old in src, old
    src = src.replace(_DAYS, f'DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("{first}", "{last}")]')
    src = src.replace(_AW, _RACE_AW)
    return src.replace(_LABEL, 'T["surface"] = np.where(T["aw"], "all-weather race", "other")')
