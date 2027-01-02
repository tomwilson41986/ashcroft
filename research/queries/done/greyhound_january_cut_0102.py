"""Read only (S3): why the January 2027 monthly greyhound model picks about 3 lays a day against 39 to 76 in late
December. The served residuals' spread by day, the share of runners under each stored cut, and each refit's rounds.
Summary figures only: no runner, race or price is printed."""
import io
import json
import os
import sys

import boto3
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from research.greyhound import sp_offset_challenger as ch  # noqa: E402

S3 = boto3.client("s3", region_name=os.environ.get("PRED_REGION") or None)
BUCKET = os.environ["PRED_BUCKET"]


def get(key):
    try:
        return S3.get_object(Bucket=BUCKET, Key=f"sources/{key}")["Body"].read()
    except S3.exceptions.NoSuchKey:
        return None


METAS = {"2026-12": ch.meta_key("2026-12"), "2026-12 rehearsal": ch.meta_key("2026-12", True),
         "2027-01": ch.meta_key("2027-01"), "frozen": ch.fw.META_KEY}
cuts = {}
for name, key in METAS.items():
    raw = get(key)
    if raw is None:
        print("meta", name, "no data found")
        continue
    m = json.loads(raw)
    print("meta", name, json.dumps({k: m.get(k) for k in ("recipe", "rounds", "full_rounds", "cuts",
                                                          "cuts_early_stop", "cut_source", "early_stop_from")}))
    cuts[name] = m["cuts"]["lay_bottom10"]
    if m.get("cuts_early_stop"):
        cuts[name + " early-stop"] = m["cuts_early_stop"]["lay_bottom10"]
print("cuts", json.dumps(cuts))
for d in pd.date_range("2026-12-26", "2027-01-02").strftime("%Y-%m-%d"):
    for arm, key in (("monthly", ch.served_key(d)), ("frozen", f"{ch.fw.PREFIX}/served/{d}.csv")):
        raw = get(key)
        if raw is None:
            print(d, arm, "no data found")
            continue
        df = pd.read_csv(io.BytesIO(raw))
        col = next((c for c in ("s", "score", "residual", "s_full") if c in df.columns), None)
        if col is None:
            print(d, arm, "columns", list(df.columns))
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        v = s.dropna().to_numpy()
        print(d, arm, f"n {len(s)} null {int(s.isna().sum())} sd {v.std():.5f} q02 {np.quantile(v, .02):.5f} "
              f"q10 {np.quantile(v, .1):.5f} q90 {np.quantile(v, .9):.5f} under",
              json.dumps({k: int((v <= c).sum()) for k, c in cuts.items()}))
