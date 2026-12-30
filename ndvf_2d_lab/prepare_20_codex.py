"""Sandbox-only SVG rasterizer, contact sheet builder, and 5x5 Flow-SDF prior cacher for the 20 Codex cases."""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0, '/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
from codex_20_specs import CODEX_20_CASES, rasterize_svg_to_rgb
from prior_2d import synthesize_prior_lattice

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/data')
GT_COORDS_9 = np.array([[c * 0.5, r * 0.5] for r in range(3) for c in range(3)], dtype=np.float32)


def prep_single_case(spec: dict):
    cid = spec['id']
    cdir = ROOT / cid
    svg_dir = cdir / 'codex_svgs'
    gt_dir = cdir / 'gt_3x3'
    gt_dir.mkdir(parents=True, exist_ok=True)
    med = bool(spec['medallion'])

    gt_rgbs = []
    for r in range(3):
        for c in range(3):
            sp = svg_dir / f'cell_{r}_{c}.svg'
            assert sp.exists(), f'Missing {sp}'
            im = rasterize_svg_to_rgb(sp, size=320, medallion=med)
            cv.imwrite(str(gt_dir / f'cell_{r}_{c}.png'), cv.cvtColor(im, cv.COLOR_RGB2BGR))
            gt_rgbs.append(im)

    grid_img = np.vstack([np.hstack(gt_rgbs[r * 3:(r + 1) * 3]) for r in range(3)])
    cv.imwrite(str(cdir / 'aligned_3x3.png'), cv.cvtColor(grid_img, cv.COLOR_RGB2BGR))

    cache_dir = cdir / 'cache_grid9'
    cache_dir.mkdir(exist_ok=True)
    lat, unc, comm, warp, _ = synthesize_prior_lattice(GT_COORDS_9, gt_rgbs, grid_n=5)
    prior_5x5 = np.stack([np.stack(row, axis=0) for row in lat], axis=0)
    np.savez_compressed(cache_dir / 'prior_5x5.npz', prior=prior_5x5, unc=unc, comm=comm, warp=warp)
    p5_img = np.vstack([np.hstack([prior_5x5[iy, ix] for ix in range(5)]) for iy in range(5)])
    cv.imwrite(str(cache_dir / 'prior_5x5.png'), cv.cvtColor(p5_img, cv.COLOR_RGB2BGR))
    return cid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['ref', 'grid'])
    ap.add_argument('--cases', nargs='*', default=None)
    args = ap.parse_args()

    specs = [s for s in CODEX_20_CASES if not args.cases or s['id'] in args.cases]
    t0 = time.monotonic()

    if args.stage == 'ref':
        tiles = []
        for spec in specs:
            cid = spec['id']
            cdir = ROOT / cid
            sp = cdir / 'codex_svgs' / 'cell_1_1.svg'
            gt_dir = cdir / 'gt_3x3'
            gt_dir.mkdir(parents=True, exist_ok=True)
            im = rasterize_svg_to_rgb(sp, size=320, medallion=bool(spec['medallion']))
            cv.imwrite(str(gt_dir / 'cell_1_1.png'), cv.cvtColor(im, cv.COLOR_RGB2BGR))
            th = cv.resize(im, (180, 180), interpolation=cv.INTER_AREA)
            cv.putText(th, cid, (6, 172), cv.FONT_HERSHEY_SIMPLEX, 0.45, (30, 41, 59), 1, cv.LINE_AA)
            tiles.append(th)
            print(f'  [RASTER REF] {cid:16s} OK', flush=True)
        # 4 rows x 5 cols contact sheet of all 20 refs
        while len(tiles) < 20:
            tiles.append(np.full((180, 180, 3), 255, dtype=np.uint8))
        sheet = np.vstack([np.hstack(tiles[r * 5:(r + 1) * 5]) for r in range(4)])
        out = ROOT.parent / 'codex20_refs_contact.png'
        cv.imwrite(str(out), cv.cvtColor(sheet, cv.COLOR_RGB2BGR))
        print(f'Saved 20-ref contact sheet: {out} ({time.monotonic()-t0:.1f}s)', flush=True)
    else:
        for spec in specs:
            t1 = time.monotonic()
            cid = prep_single_case(spec)
            print(f'  [PREP 3x3 + 5x5 PRIOR] {cid:16s} OK ({time.monotonic()-t1:.1f}s)', flush=True)
        print(f'ALL {len(specs)} CODEX CASES PREPARED in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
