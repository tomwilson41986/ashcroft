#!/usr/bin/env bash
# racing2 ghost overlay, running lines on GPU (Colab). Outputs go to Drive if it is mounted, else /content/out.
# Usage: bash run_lines.sh [STAGES] [FORCE]    e.g. bash run_lines.sh lines,render lines
set -euo pipefail
BRANCH=${BRANCH:-claude/breeze-ghost-gpu-lines}
STAGES=${1:-frames,segment,steps,cross,track,lines,render}
FORCE=${2:-}
if [[ -d /content/drive/MyDrive ]]; then OUT=${OUT:-/content/drive/MyDrive/racing2_ghost_gpu/lines}; else OUT=${OUT:-/content/out/lines}; fi
echo "outputs -> $OUT"
CFG=breeze_ghost/configs/craven2026_147_v_177.yaml
python -c "import torch; assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > GPU'; print('GPU', torch.cuda.get_device_name(0))"
python -m pip -q install romatch==0.1.2 kornia==0.9.2 ultralytics==8.3.230 gdown==5.2.0 2>&1 | grep -v -i warning || true
rm -rf /content/ashcroft
git clone -q --depth 1 --filter=blob:none --sparse -b "$BRANCH" https://github.com/tomwilson41986/ashcroft /content/ashcroft
cd /content/ashcroft && git sparse-checkout set breeze_ghost && git log --oneline -1
mkdir -p "$OUT"
# re-use frames + masks saved to Drive by an earlier runtime (Colab wipes /content on reset)
CACHE=$(dirname "$OUT")/scratch_cache.tar
if [[ -f "$CACHE" && ! -d /content/r2/scratch/frames/A ]]; then mkdir -p /content/r2 && tar -xf "$CACHE" -C /content/r2 && echo "restored scratch from $CACHE"; fi
python -u -m breeze_ghost.gpu_lines "$CFG" --clips /content/r2 --work "$OUT" --stages "$STAGES" --force "$FORCE" \
  --fetch 15tpyDlRIpcLrp1i3lnuQqZF2Q_gMV6Iz Senorita 1IwignhgdWmYxBWw8MlRLOKobzlNjf4Qm 2>&1 | grep --line-buffered -v -E "Warning|warn\(" | tee "$OUT/run.log"
if [[ ",$STAGES," == *",render,"* ]]; then
  V=${VERSION:-v1}
  python -u -m breeze_ghost.gpu_render "$CFG" --clips /content/r2 --work "$OUT" --out "$OUT/render_$V/racing2_ghost_overlay_actual_lines_$V.mp4" 2>&1 | grep --line-buffered -v -E "Warning|warn\(" | tee "$OUT/render_$V.log"
  ls -la "$OUT/render_$V"
fi
