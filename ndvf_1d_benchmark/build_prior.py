"""Automatic 5-keyframe intermediate visual prior via Bidirectional Optical Flow + SDF Silhouette Morphing.

Uses ONLY the 5 observed sparse keyframes (indices 0, 5, 10, 15, 20) -- NEVER accesses the 16 held-out frames!
For each interval [k, k+1], synthesizes smooth, crisp, non-ghosting intermediate raster priors at
t = (k + s) / 4 for s in {0.2, 0.4, 0.6, 0.8} (matching frames 1,2,3,4; 6,7,8,9; 11,12,13,14; 16,17,18,19)
by combining:
1. Dense bidirectional optical flow (OpenCV DIS) between adjacent keyframes.
2. Flow-warped Signed Distance Field (SDF) silhouette interpolation (produces crisp evolving foreground mask).
3. Foreground-validity-weighted color compositing (prevents white background bleed / cross-fade ghosting).
"""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


def fg_mask(rgb: np.ndarray, thresh: float = 15.0) -> np.ndarray:
    dist = np.linalg.norm(255.0 - rgb.astype(np.float32), axis=2)
    m = (dist > thresh).astype(np.uint8)
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return m


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Negative inside foreground, positive outside."""
    dist_out = cv.distanceTransform(1 - mask, cv.DIST_L2, 5)
    dist_in = cv.distanceTransform(mask, cv.DIST_L2, 5)
    return dist_out - dist_in


def warp_img(img: np.ndarray, flow: np.ndarray, scale: float, border_val) -> np.ndarray:
    """Backward-remap img using flow * scale: dst(x) = src(x - scale * flow_approx)."""
    H, W = img.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_x = grid_x + flow[..., 0] * scale
    map_y = grid_y + flow[..., 1] * scale
    return cv.remap(
        img,
        map_x,
        map_y,
        interpolation=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=border_val,
    )


def synthesize_interval(rgb_a: np.ndarray, rgb_b: np.ndarray, alphas=(0.2, 0.4, 0.6, 0.8)):
    """Synthesize intermediate frames between rgb_a and rgb_b using bidirectional DIS flow + SDF mask."""
    H, W = rgb_a.shape[:2]
    gray_a = cv.cvtColor(rgb_a, cv.COLOR_RGB2GRAY)
    gray_b = cv.cvtColor(rgb_b, cv.COLOR_RGB2GRAY)

    # Combine luminance + foreground SDF cue for stronger silhouette alignment on flat-colored vector graphics
    ma = fg_mask(rgb_a)
    mb = fg_mask(rgb_b)
    sdf_a = signed_distance(ma)
    sdf_b = signed_distance(mb)

    # Normalize SDF into [0, 255] image to guide DIS optical flow cleanly even on solid-color shapes (like balloon!)
    def sdf_u8(s):
        return np.clip(128.0 + s * 2.5, 0, 255).astype(np.uint8)

    cue_a = cv.addWeighted(gray_a, 0.55, sdf_u8(sdf_a), 0.45, 0.0)
    cue_b = cv.addWeighted(gray_b, 0.55, sdf_u8(sdf_b), 0.45, 0.0)

    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    # flow_ab[y,x] points from a -> b; flow_ba[y,x] points from b -> a
    flow_ab = dis.calc(cue_a, cue_b, None)
    flow_ba = dis.calc(cue_b, cue_a, None)

    # Smooth flows slightly to avoid jagged warps
    flow_ab = cv.GaussianBlur(flow_ab, (7, 7), 1.5)
    flow_ba = cv.GaussianBlur(flow_ba, (7, 7), 1.5)

    rgb_a_f = rgb_a.astype(np.float32)
    rgb_b_f = rgb_b.astype(np.float32)

    out = []
    for s in alphas:
        # Approximate midpoint-to-endpoint backward flows:
        # To sample I_a at midpoint s, look along flow_ba * s (approx inverse of flow_ab)
        # Better symmetric approximation: blend inverse cues
        wa = warp_img(rgb_a_f, flow_ba, s, (255.0, 255.0, 255.0))
        wb = warp_img(rgb_b_f, flow_ab, 1.0 - s, (255.0, 255.0, 255.0))

        sa = warp_img(sdf_a, flow_ba, s, 40.0)
        sb = warp_img(sdf_b, flow_ab, 1.0 - s, 40.0)

        # Flow-warped SDF silhouette interpolation -> crisp, non-ghosting intermediate mask!
        sdf_s = (1.0 - s) * sa + s * sb
        # Soft antialiased foreground coverage in [0, 1]
        cov_s = np.clip(0.5 - sdf_s * 0.65, 0.0, 1.0)[..., None]

        # Foreground validity of each warped source prevents white background from washing out colors!
        va = np.clip(0.5 - sa * 0.5, 0.0, 1.0)[..., None]
        vb = np.clip(0.5 - sb * 0.5, 0.0, 1.0)[..., None]

        w_a = (1.0 - s) * (va + 0.05)
        w_b = s * (vb + 0.05)
        fg_rgb = (w_a * wa + w_b * wb) / (w_a + w_b + 1e-6)

        comp = cov_s * fg_rgb + (1.0 - cov_s) * 255.0
        out.append(np.clip(np.round(comp), 0, 255).astype(np.uint8))
    return out


def build_case_prior(case: str):
    case_dir = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark/data') / case
    key_indices = [0, 5, 10, 15, 20]
    kf_rgbs = [
        cv.cvtColor(cv.imread(str(case_dir / 'ref_frames' / f'frame_{i:02d}.png')), cv.COLOR_BGR2RGB)
        for i in key_indices
    ]

    prior_dir = case_dir / 'prior_frames_5kf'
    prior_dir.mkdir(exist_ok=True)

    all_21 = [None] * 21
    for k, idx in enumerate(key_indices):
        all_21[idx] = kf_rgbs[k]

    for k in range(4):
        mids = synthesize_interval(kf_rgbs[k], kf_rgbs[k + 1], alphas=(0.2, 0.4, 0.6, 0.8))
        for j, im in enumerate(mids, start=1):
            all_21[key_indices[k] + j] = im

    for i, im in enumerate(all_21):
        cv.imwrite(str(prior_dir / f'frame_{i:02d}.png'), cv.cvtColor(im, cv.COLOR_RGB2BGR))

    grid = np.vstack([np.hstack(all_21[r * 7:(r + 1) * 7]) for r in range(3)])
    cv.imwrite(str(case_dir / 'prior_5kf_contact_21.png'), cv.cvtColor(grid, cv.COLOR_RGB2BGR))

    # Measure honest quality of this automatic prior against the 16 held-out ground-truth frames
    held_idx = [i for i in range(21) if i not in key_indices]
    ious, psnrs = [], []
    for idx in held_idx:
        gt = cv.cvtColor(cv.imread(str(case_dir / 'ref_frames' / f'frame_{idx:02d}.png')), cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
        pr = all_21[idx].astype(np.float32) / 255.0
        mse = float(np.mean((pr - gt) ** 2))
        psnrs.append(-10.0 * np.log10(max(mse, 1e-8)))
        fg_p = np.linalg.norm(1.0 - pr, axis=-1) > 0.08
        fg_g = np.linalg.norm(1.0 - gt, axis=-1) > 0.08
        ious.append(float((fg_p & fg_g).sum()) / float((fg_p | fg_g).sum() + 1e-6))
    print(f'[{case}] Auto Flow+SDF Prior (from 5-KF ONLY) vs 16 held-out GT: PSNR={np.mean(psnrs):.2f} dB, Fg IoU={np.mean(ious):.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', default='all')
    args = parser.parse_args()
    data_root = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark/data')
    cases = sorted(p.name for p in data_root.iterdir() if p.is_dir()) if args.case == 'all' else [args.case]
    for c in cases:
        build_case_prior(c)
