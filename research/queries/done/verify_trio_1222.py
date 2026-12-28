"""model-improvements-1222: the retrain's gate, read on the three new members served together.

Runs 50993898340 (main), 50993916725 (dml) and 50993935480 (rx) each checked its new booster in the main slot beside
the two members served now. Those were fitted on the codes from before the 1130 fixes, so scripts/verify_model.py
failed each run on dml and rx, the old members, and never read the set that would be served. Here the three artifacts
are laid out as data/models is served (the same gate weights) and the same script, unchanged, reads them against the
served three. Nothing is written to data/models. ASHCROFT_FEATURE_FIXES=1130: research-query.yml restores that matrix.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

REPO = os.environ.get("GITHUB_REPOSITORY", "tomwilson41986/ashcroft")
HEAD = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"}
RUNS = [("main", 50993898340, "."), ("dml", 50993916725, "members/dml"), ("rx", 50993935480, "members/rx")]
WANT = {"main": "logit_norm_prob", "dml": "demeaned_log", "rx": "race_xent"}
new = Path("/tmp/trio")
shutil.rmtree(new, ignore_errors=True)
for name, run, sub in RUNS:
    r = requests.get(f"https://api.github.com/repos/{REPO}/actions/runs/{run}/artifacts", headers=HEAD, timeout=60)
    r.raise_for_status()
    art = next(a for a in r.json()["artifacts"] if a["name"].startswith("bfsp-model-"))
    z = requests.get(art["archive_download_url"], headers=HEAD, timeout=600)
    z.raise_for_status()
    sha = hashlib.sha256(z.content).hexdigest()
    assert art["digest"] == f"sha256:{sha}", (art["digest"], sha)
    d = new / sub
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(z.content)) as zf:
        for n in zf.namelist():
            if Path(n).name in ("bfsp_model.lgb", "bfsp_model_meta.json", "bfsp_training_summary.json"):
                (d / Path(n).name).write_bytes(zf.read(n))
    m = json.loads((d / "bfsp_model_meta.json").read_text())
    print(f"{name}: run {run}, {art['name']}, sha256 {sha[:16]} matches GitHub's digest; target {m['target']}, "
          f"{len(m['feature_cols'])} features, rounds {m.get('best_iteration')}, trained through "
          f"{m.get('trained_through')}, feature_fixes {m.get('feature_fixes')!r}", flush=True)
    assert m["target"] == WANT[name] and m.get("feature_fixes") == "1130"
    assert not any("track_draw_bias" == c for c in m["feature_cols"])
vocabs = [json.loads((new / s / "bfsp_model_meta.json").read_text())["categorical_vocab"] for _, _, s in RUNS]
print("one category vocabulary across the three members:", all(v == vocabs[0] for v in vocabs), flush=True)
shutil.copy("data/models/bfsp_ensemble.json", new / "bfsp_ensemble.json")
r = subprocess.run([sys.executable, "scripts/verify_model.py", "--model-dir", str(new), "--served-dir", "data/models",
                    "--feature-cache", ".feature_cache", "--db", "horse_racing.db", "--start-date", "2018-01-01",
                    "--out", "out/verify_trio_1222.md"], env={**os.environ, "ASHCROFT_FEATURE_FIXES": "1130"})
print("verify_model exit code", r.returncode)
