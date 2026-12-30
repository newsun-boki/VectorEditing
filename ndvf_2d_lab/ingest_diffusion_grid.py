"""Drop-in ingestion script for any newly generated 3x3 Diffusion raster sheet (PNG/JPG).

Usage:
  MPLCONFIGDIR=/Users/wuzhu/Documents/ChatGPT/Vector_Editing/obamify_svg_lab/.cache/matplotlib \
  /Users/wuzhu/Documents/ChatGPT/Vector_Editing/obamify_svg_lab/.venv/bin/python \
  /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/ingest_diffusion_grid.py \
      --case balloon_deflate --image /path/to/balloon_3x3.png --align bottom_anchor

Actions:
  1. Clears stale `cache_grid9/bank.json` and `cache_grid9/prior_5x5.npz` so old Codex caches are never reused.
  2. Slices the 3x3 sheet and aligns all 9 cells cleanly into `data/<case>/gt_3x3/cell_r_c.png` (320x320)
     and `data/<case>/aligned_3x3.png`.
  3. Computes and caches the 5x5 Flow-SDF intermediate prior lattice (`cache_grid9/prior_5x5.npz` & `.png`).
"""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from prepare_2d_cases import slice_3x3
from prior_2d import synthesize_prior_lattice
import tempfile
import shutil

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
GT_COORDS_9 = np.array([[c * 0.5, r * 0.5] for r in range(3) for c in range(3)], dtype=np.float32)


def white_sheet(case, image, mode, threshold, verify):
    """Expose the slicer's existing near-white background normalization at source resolution."""
    bgr = cv.imread(str(image))
    if bgr is None or bgr.shape != (1024, 1024, 3):
        raise ValueError('Expected a square 1024px diffusion sheet')
    bgr[np.linalg.norm(255.0 - bgr.astype(np.float32), axis=2) < threshold] = 255
    with tempfile.TemporaryDirectory(dir=image.parent) as tmp:
        white = Path(tmp) / image.name
        if not cv.imwrite(str(white), bgr):
            raise OSError(white)
        if verify:
            cells, _ = slice_3x3(case, white, mode, threshold, output_root=tmp)
            data = ROOT / 'data' / case
            with np.load(data / 'cache_grid9/prior_5x5.npz') as cached:
                if not np.array_equal(np.stack(cells), cached['prior'][::2, ::2].reshape(9,320,320,3)):
                    raise ValueError('Normalized source would change the training anchors')
            print(f'{case}: all nine re-sliced anchors are pixel-identical')
        raw = image.parent / 'native' / (case + '_1024.png')
        raw.parent.mkdir(exist_ok=True)
        if not raw.exists():
            shutil.copy2(image, raw)
        white.replace(image)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', required=True, help='Case ID (e.g. balloon_deflate, tree_wilt, wine_glass)')
    ap.add_argument('--image', required=True, help='Path to generated 3x3 diffusion grid PNG/JPG')
    ap.add_argument('--align', default='bottom_anchor', choices=['circle', 'bottom_anchor', 'center'],
                    help='Use `circle` for circular medallion scenes, `bottom_anchor` for standing objects/containers')
    ap.add_argument('--bg_thresh', type=float, default=12.0)
    ap.add_argument('--white-sheet', action='store_true', help='Save the same white-point normalization used in the aligned cells, preserving the source in native/')
    ap.add_argument('--verify-white-only', action='store_true', help='Publish a normalized copy only if the existing training targets match exactly, without rewriting caches')
    args = ap.parse_args()
    if args.white_sheet or args.verify_white_only:
        white_sheet(args.case, Path(args.image), args.align, args.bg_thresh, args.verify_white_only)
        if args.verify_white_only:
            return

    # Clear stale caches so downstream train_2d / train_hybrid_v2 never load old Codex SVG priors/banks
    cache_dir = ROOT / 'data' / args.case / 'cache_grid9'
    if cache_dir.exists():
        for stale in ('bank.json', 'prior_5x5.npz', 'prior_5x5.png'):
            (cache_dir / stale).unlink(missing_ok=True)

    gt_rgbs, out_dir = slice_3x3(args.case, Path(args.image), align_mode=args.align, bg_thresh=args.bg_thresh)
    cache_dir = out_dir / 'cache_grid9'
    cache_dir.mkdir(exist_ok=True)
    lat, unc, comm, warp, _ = synthesize_prior_lattice(GT_COORDS_9, gt_rgbs, grid_n=5)
    prior_5x5 = np.stack([np.stack(row, axis=0) for row in lat], axis=0)
    np.savez_compressed(cache_dir / 'prior_5x5.npz', prior=prior_5x5, unc=unc, comm=comm, warp=warp)
    grid_img = np.vstack([np.hstack([prior_5x5[iy, ix] for ix in range(5)]) for iy in range(5)])
    cv.imwrite(str(cache_dir / 'prior_5x5.png'), cv.cvtColor(grid_img, cv.COLOR_RGB2BGR))
    print(f'[OK] Ingested Diffusion 3x3 grid for [{args.case}] -> {out_dir / "aligned_3x3.png"} & {cache_dir / "prior_5x5.png"}')


if __name__ == '__main__':
    main()
