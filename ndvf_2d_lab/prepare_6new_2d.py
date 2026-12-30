"""Slice, sub-pixel align, and build 5x5 Flow-SDF priors for the 6 brand-new 2D multi-attribute cases:
  - hourglass     (Sand Flow u x Elemental Theme v)        -- frame-locked
  - coffee_mug    (Coffee Fill u x Temperature/Style v)    -- bottom-mug locked
  - campfire      (Fire Intensity u x Time of Day v)       -- circular medallion locked
  - volcano_time  (Eruption Activity u x Time of Day v)    -- circular medallion locked
  - rocket_sky    (Launch Altitude u x Day-to-Space Sky v) -- circular medallion locked
  - aquarium      (Water Level u x Reef Lighting v)        -- bottom-bowl locked
"""
from pathlib import Path
import cv2 as cv
import numpy as np

from prepare_2d_cases import slice_3x3
from prior_2d import synthesize_prior_lattice

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
ART = Path('/Users/wuzhu/.gemini/antigravity/brain/9f6f71c5-607e-45d2-9d00-c6a65af040aa')
GT_COORDS_9 = np.array([[c * 0.5, r * 0.5] for r in range(3) for c in range(3)], dtype=np.float32)


def main():
    specs = [
        ('hourglass',    ART / 'hourglass_2d_grid_1798527385232.jpg',    'bottom_anchor', 12.0),
        ('coffee_mug',   ART / 'coffee_mug_2d_grid_1798527375350.jpg',   'bottom_anchor', 10.0),
        ('campfire',     ART / 'campfire_2d_grid_1798527379816.jpg',     'circle',        12.0),
        ('volcano_time', ART / 'volcano_time_2d_grid_1798527374739.jpg', 'circle',        12.0),
        ('rocket_sky',   ART / 'rocket_sky_2d_grid_1798527389156.jpg',   'circle',        12.0),
        ('aquarium',     ART / 'aquarium_2d_grid_1798527376925.jpg',     'bottom_anchor', 10.0),
    ]
    for name, spath, mode, thresh in specs:
        gt_rgbs, out_dir = slice_3x3(name, spath, align_mode=mode, bg_thresh=thresh)
        # Pre-compute and cache 5x5 Flow-SDF prior for grid9 so both Bottom-Up and Hybrid share identical prior!
        cache_dir = out_dir / 'cache_grid9'
        cache_dir.mkdir(exist_ok=True)
        lat, unc, comm, warp, _ = synthesize_prior_lattice(GT_COORDS_9, gt_rgbs, grid_n=5)
        prior_5x5 = np.stack([np.stack(row, axis=0) for row in lat], axis=0)
        np.savez_compressed(cache_dir / 'prior_5x5.npz', prior=prior_5x5, unc=unc, comm=comm, warp=warp)
        grid_img = np.vstack([np.hstack([prior_5x5[iy, ix] for ix in range(5)]) for iy in range(5)])
        cv.imwrite(str(cache_dir / 'prior_5x5.png'), cv.cvtColor(grid_img, cv.COLOR_RGB2BGR))
        print(f'Prepared & cached 5x5 prior for [{name}]!')


if __name__ == '__main__':
    main()
