"""model-improvements-1222: this morning's served prices against the new blend's dry run, the same card.

s3 predictions/2026-12-22.csv (gate_stn, 03:00 UTC run 50960429488; the price before the all-weather correction)
against predict-now run 51066206800's artifact (the new blend, no correction). Horses in both, each race's book
renormalised over them (the day's non-runners). Descriptive; no result of the day is read.
"""
import io
import os
import zipfile

import boto3
import numpy as np
import pandas as pd
import requests

R = os.environ.get("GITHUB_REPOSITORY", "tomwilson41986/ashcroft")
H = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"}
a = requests.get(f"https://api.github.com/repos/{R}/actions/runs/51066206800/artifacts", headers=H, timeout=60).json()["artifacts"][0]
z = zipfile.ZipFile(io.BytesIO(requests.get(a["archive_download_url"], headers=H, timeout=300).content))
new = pd.read_csv(z.open("predictions.csv"), dtype={"race_time": str})
s3 = boto3.client("s3", region_name=os.environ["PRED_REGION"])
old = pd.read_csv(io.BytesIO(s3.get_object(Bucket=os.environ["PRED_BUCKET"], Key="predictions/2026-12-22.csv")["Body"].read()), dtype=str)
print("served columns:", list(old.columns))
hc = next(c for c in ("horse_name", "horse", "selection_name", "runner_name") if c in old.columns)
pc = "predicted_bfsp_pre_aw" if "predicted_bfsp_pre_aw" in old.columns else "predicted_bfsp"
norm = lambda s: s.str.lower().str.replace(r"\(.*?\)", "", regex=True).str.replace(r"[^a-z]", "", regex=True)
new["k"], old["k"] = norm(new["horse_name"]), norm(old[hc])
old["p_old"] = pd.to_numeric(old[pc], errors="coerce").fillna(pd.to_numeric(old["predicted_bfsp"], errors="coerce"))
m = new.merge(old[["k", "p_old"]].drop_duplicates("k"), on="k", how="inner")
print(f"served {len(old)}, new {len(new)}, in both {len(m)}; served price read: {pc}")
r = [m["track"], m["race_time"]]
for c in ("predicted_bfsp", "p_old"):
    m[c + "_n"] = m[c] * (1 / m[c]).groupby(r).transform("sum")
m["d"] = np.log(m["predicted_bfsp_n"] / m["p_old_n"])
for t, g in [("all", m)] + list(m.groupby("track")):
    print(f"{t}: {len(g)} runners, median ratio new/served {np.exp(g['d'].median()):.3f}, mean |log| {g['d'].abs().mean():.3f}, "
          f"correlation of logs {np.corrcoef(np.log(g['predicted_bfsp_n']), np.log(g['p_old_n']))[0, 1]:.4f}")
top = (m.groupby(r)["predicted_bfsp_n"].idxmin() == m.groupby(r)["p_old_n"].idxmin())
print(f"same top pick in {int(top.sum())} of {len(top)} races")
print(m.reindex(m["d"].abs().sort_values(ascending=False).index)[["track", "race_time", "horse_name", "p_old_n", "predicted_bfsp_n"]].head(10).round(2).to_string(index=False))
