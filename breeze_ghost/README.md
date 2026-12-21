# Breeze ghost overlay (racing²)

Two breeze-up clips plus the official sale timing in, a ghost overlay MP4 out: one horse solid, the other drawn as a
ghost where it was at the same moment on the official clock.

**The rule this pipeline is built on:** the along-track gap comes from the official splits (MAIN / RAW tabs), never
from the footage. The footage supplies placement on screen, the lateral line and the sync only. The first overlay
inferred the gap from a camera model and got it wrong (Libertango about 0.58 s ahead late on; the official splits
have her 0.14 s ahead at the line and 0.02 s behind at the end of the gallop out), because matching across clips on the side-on pass locks onto the wrong rail post: they all look the same.

## Stages

| Stage | Module | Needs video | Output |
|---|---|---|---|
| Official splits | `sheet` | no | `data/<sale>_lots_<a>_<b>.csv` from the timing workbook |
| Timeline | `timeline` | no | per-frame official clock, both distances, gap, ghost anchor frame |
| Segment | `segment` | yes | horse + rider masks, ground point and height per frame (YOLOv8-seg) |
| Camera | `camera` | yes | base clip frame-to-frame homographies, background only |
| Render | `render` | yes | `OUT.mp4` and `OUT.gaps.csv` (the gap printed on every frame) |
| Reconcile | `reconcile` | no | exit 1 unless the gaps equal the official splits at every timing point |
| Dense-match test | `colab/dense_matching_A400_A560.ipynb` | GPU | RoMa / LoFTR registration of the side-on pass, lateral CSV |

`python -m breeze_ghost.run CONFIG --clips DIR --work DIR --out OUT.mp4` runs them in order and skips any stage whose
output already exists (`--force` redoes them). Each stage also runs alone; see the module docstrings.

## A new comparison

1. Download the sale's timing workbook as .xlsx (File > Download in Google Sheets) and extract the two lots:
   `python -m breeze_ghost.sheet WORKBOOK.xlsx --lots 147 177 --out breeze_ghost/data/<name>.csv --source "<sheet id>"`.
   It fails if RAW sections do not add up to MAIN 1F / 2F / GO / OT.
2. Copy `configs/craven2026_147_v_177.yaml`. Set the lots, names, clip file names and, for each clip, the frame where
   the nose crosses a timing point (`sync`). The winning post is the easiest to see; the line is `point: line`.
3. `python -m breeze_ghost.reconcile configs/<name>.yaml` (CI runs this on every config).
4. Run the pipeline. For the actual line each horse ran, pass `--lateral` with the notebook's `lateral_roma.csv`.

## What the overlay can and cannot claim

- Gaps are exact at the timing points and assume constant speed between them (segments of 10 m to 195 m).
- Before the timed start and after the last timing point positions are extrapolated; the clock says so on screen.
- Without `--lateral`, the ghost runs the base horse's line. Lateral offsets are in base-horse heights, not metres.
- The Craven 2026 sync is on the winning-post crossing. The start crossing has not been checked on video.

## Files

- `configs/craven2026_147_v_177.yaml`: Senorita Bonita (lot 147) v Libertango (lot 177), Tattersalls Craven 2026.
- `data/craven2026_lots_147_177.csv`: their RAW(1) sections, MAIN times and RAW(2 CALC) distances, with the source.
- Videos and model weights are never committed (`.gitignore`). CI needs only `requirements-ci.txt`.

## Running on a rented Vast.ai GPU
`vast/run_ghost.sh` is the Vast twin of `colab/run_lines.sh`: same stages, no Colab paths and no Drive mount. The runner
(project files `gpu-runner/vast/vast_drive.py`) copies Drive `racing2_ghost_gpu` in as `CACHE`, so finished stages are
reused, and copies `OUT` back. `REF_VERSION=v14` also returns that earlier render, its QA pages and a PSNR comparison.
Pins: `vast/requirements.txt`, on the image's own torch.
