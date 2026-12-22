#!/usr/bin/env bash
# racing2 ghost overlay on a rented Vast.ai GPU. The Vast twin of colab/run_lines.sh: no Colab, no Drive mount.
# Started by the runner (project files gpu-runner/vast/vast_drive.py) from the bundle root, with OUT set.
#
# Env:
#   OUT      required: folder the runner copies back to Drive
#   CACHE    folder holding a copy of Drive racing2_ghost_gpu (scratch_cache.tar, lines/). Finished stages are reused;
#            empty or missing = compute everything from the clips
#   WORKDIR  local scratch (default: next to OUT)
#   STAGES   gpu_lines stages, plus "cold", "render" and "qa"
#   VERSION  render name (default vast1); REF_VERSION an earlier render in CACHE to return and compare with
#   SKIP_SETUP=1  skip installs and the GPU check (local plumbing tests)
set -euo pipefail
: "${OUT:?set OUT}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE/../.."
CACHE=${CACHE:-}
WORKDIR=${WORKDIR:-$(dirname "$OUT")/ghost}
STAGES=${STAGES:-frames,segment,steps,cross,track,lines,cold,render,qa}
VERSION=${VERSION:-vast1}
REF_VERSION=${REF_VERSION:-}
COLD_FROM=${COLD_FROM:-560}
ID=craven2026_147_v_177
CFG=breeze_ghost/configs/$ID.yaml
CLIPS=$WORKDIR/r2; SCRATCH=$CLIPS/scratch; WORK=$WORKDIR/lines
mkdir -p "$OUT" "$SCRATCH" "$WORK"
REF=$CACHE/lines/render_$REF_VERSION
if [[ -n "$REF_VERSION" && ! -d "$REF" ]]; then echo "no data found: $REF"; exit 4; fi  # before any paid work
# finished stages come back even if a later one fails or the time limit hits
save() { [[ -d "$WORK/$ID" ]] && mkdir -p "$OUT/stages" && cp -r "$WORK/$ID" "$OUT/stages/" || true; }
trap save EXIT; trap 'exit 143' TERM
has() { [[ ",$STAGES," == *",$1,"* ]]; }
quiet() { grep --line-buffered -v -E "Warning|warn\(|it/s\]" || true; }

if [[ -z "${SKIP_SETUP:-}" ]]; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get -qq update >/dev/null && apt-get -qq install -y ffmpeg fonts-dejavu-core >/dev/null
  python - <<'PY' > /tmp/torch_pin.txt
import torch, torchvision
print(f"torch=={torch.__version__.split('+')[0]}\ntorchvision=={torchvision.__version__.split('+')[0]}")
PY
  python -m pip -q install --root-user-action=ignore -r breeze_ghost/vast/requirements.txt -c /tmp/torch_pin.txt
  # romatch and ultralytics pull the desktop OpenCV, which needs libGL; the image has none
  python -m pip -q uninstall -y --root-user-action=ignore opencv-python opencv-python-headless
  python -m pip -q install --root-user-action=ignore opencv-python-headless==4.12.0.88
  python -c "import torch, cv2, romatch, ultralytics; assert torch.cuda.is_available(), 'no GPU'; print('GPU', torch.cuda.get_device_name(0), 'torch', torch.__version__, 'cv2', cv2.__version__)"
fi

if [[ -n "$CACHE" && -f "$CACHE/scratch_cache.tar" ]]; then
  tar -xf "$CACHE/scratch_cache.tar" -C "$CLIPS"; echo "restored frames, masks and clips from the cache"
fi
if [[ -n "$CACHE" && -d "$CACHE/lines/$ID" ]]; then
  cp -r "$CACHE/lines/$ID" "$WORK/"; echo "restored stages:"; (cd "$WORK/$ID" && find . -type f -size +0 | sort)
fi

LINES=$(tr ',' '\n' <<<"$STAGES" | grep -vxE 'cold|render|qa' | paste -sd, || true)
if [[ -n "$LINES" ]]; then
  FETCH=(); [[ -f "$CLIPS/sb.mp4" && -f "$CLIPS/lib.mp4" ]] || FETCH=(--fetch 15tpyDlRIpcLrp1i3lnuQqZF2Q_gMV6Iz Senorita 1IwignhgdWmYxBWw8MlRLOKobzlNjf4Qm)
  python -u -m breeze_ghost.gpu_lines "$CFG" --clips "$CLIPS" --work "$WORK" --scratch "$SCRATCH" --stages "$LINES" "${FETCH[@]}" 2>&1 | quiet
fi
if has cold && [[ ! -s "$WORK/$ID/cold/cross.npz" ]]; then
  python -u -m breeze_ghost.gpu_cold "$CFG" --clips "$CLIPS" --work "$WORK" --scratch "$SCRATCH" 2>&1 | quiet
fi
MP4=$OUT/render_$VERSION/racing2_ghost_overlay_actual_lines_$VERSION.mp4
if has render; then
  python -u -m breeze_ghost.gpu_render "$CFG" --clips "$CLIPS" --work "$WORK" --scratch "$SCRATCH" --cold-from "$COLD_FROM" --out "$MP4" 2>&1 | quiet
  python - "$MP4" "$CFG" "$CLIPS" <<'PY'
import sys
from pathlib import Path
from breeze_ghost import config as C
from breeze_ghost.video import frames, info
c = C.load(sys.argv[2]); n = sum(1 for _ in frames(Path(sys.argv[1])))
clip = info(c.clip_path(c.base, Path(sys.argv[3])))[0]
want = min(c.frames[1], clip - 1) - c.frames[0] + 1
print(f"CHECK rendered frames {n}, expected {want}"); sys.exit(n != want)
PY
fi
if has qa; then
  python -m breeze_ghost.gpu_qa_pages "$MP4" "$OUT/qa_pages_$VERSION" --full 60 200 330 420 470 500 544 560 600 620 640
fi
if [[ -n "$REF_VERSION" ]]; then
  cp -r "$REF" "$OUT/"
  RMP4=$(find "$REF" -name '*.mp4' | head -1)
  python -m breeze_ghost.gpu_qa_pages "$RMP4" "$OUT/qa_pages_$REF_VERSION" --full 60 200 330 420 470 500 544 560 600 620 640
  if [[ -f "$MP4" ]]; then ffmpeg -hide_banner -i "$MP4" -i "$RMP4" -lavfi "psnr=stats_file=$OUT/psnr_vs_$REF_VERSION.txt" -f null - 2>&1 | grep -E "PSNR" ; fi
fi
echo "DONE"; du -sh "$OUT"
