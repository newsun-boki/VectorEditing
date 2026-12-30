"""Prepare the 6 fancy SIGGRAPH showcase cases:
  4 brand-new 5-keyframe flat-vector sequences: popsicle, volcano, lotus, candle
  2 workspace 21-frame gems: castle_night (svg_076_expert), bookshelf (svg_064_expert)

For each 1x5 horizontal sheet:
  - Detect the 5 foreground intervals via vertical projection (zero manual coordinates).
  - Preserve exact true relative scale across all 5 frames (so smoke grows, candle shrinks, lotus blooms!).
  - Anchor the horizontal center and bottom baseline across all 5 frames on a clean 320x320 white canvas.
  - Run class-agnostic init_bank + automatic 5-keyframe Flow-SDF intermediate prior.
"""
import base64
import json
import re
from pathlib import Path
import cv2 as cv
import numpy as np

from init_bank import build_unified_bank, render_preview_cv
from build_prior import synthesize_interval

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark')
ARTIFACT_DIR = Path('/Users/wuzhu/.gemini/antigravity/brain/9f6f71c5-607e-45d2-9d00-c6a65af040aa')
ARCHIVE = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/svg_attribute_runs/run_003_astra/trajectories_20261028/players')


def slice_and_align_1x5(sheet_path: Path, out_case_dir: Path, size: int = 320, pad: int = 24):
    bgr = cv.imread(str(sheet_path), cv.IMREAD_COLOR)
    assert bgr is not None, f'Could not read {sheet_path}'
    H, W = bgr.shape[:2]

    # Clean foreground mask (handle mild JPEG compression near white)
    dist = np.linalg.norm(255.0 - bgr.astype(np.float32), axis=2)
    fg = (dist > 18.0).astype(np.uint8)
    fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Find 5 horizontal intervals by projecting foreground onto x-axis
    col_sum = fg.sum(axis=0)
    active = col_sum > 4
    spans = []
    in_seg = False
    start = 0
    for x in range(W):
        if active[x] and not in_seg:
            start = x; in_seg = True
        elif not active[x] and in_seg:
            if x - start > W * 0.03:
                spans.append((start, x))
            in_seg = False
    if in_seg and W - start > W * 0.03:
        spans.append((start, W))

    # If tiny floating embers/droplets split a single column into >5 pieces, merge nearest gaps until 5 spans remain
    while len(spans) > 5:
        gaps = [spans[i + 1][0] - spans[i][1] for i in range(len(spans) - 1)]
        m = int(np.argmin(gaps))
        spans[m] = (spans[m][0], spans[m + 1][1])
        spans.pop(m + 1)
    assert len(spans) == 5, f'Expected 5 spans in {sheet_path.name}, got {len(spans)}: {spans}'

    # Compute tight bbox of each of the 5 objects (and shared scale across all 5!)
    boxes = []
    for x0, x1 in spans:
        sub_fg = fg[:, x0:x1]
        ys, xs = np.where(sub_fg > 0)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = x0 + int(xs.min()), x0 + int(xs.max()) + 1
        # Use median x of bottom 25% of foreground for rock-solid anchor alignment (saucer/stick/base/lilypad!)
        bot_cut = y0 + int(0.75 * (y1 - y0))
        bot_xs = xs[ys >= bot_cut]
        cx = x0 + float(np.median(bot_xs)) if len(bot_xs) > 10 else 0.5 * (bx0 + bx1)
        boxes.append({'x0': bx0, 'x1': bx1, 'y0': y0, 'y1': y1, 'cx': cx, 'w': bx1 - bx0, 'h': y1 - y0})

    # Shared uniform scale so all 5 frames fit cleanly inside (size - 2*pad) with exact relative sizes preserved!
    max_half_w = max(max(b['cx'] - b['x0'], b['x1'] - b['cx']) for b in boxes)
    max_h = max(b['h'] for b in boxes)
    avail = float(size - 2 * pad)
    scale = min(avail / (2.0 * max_half_w), avail / float(max_h))

    # Place bottom baseline consistently near size - pad (vertically centered using tallest frame)
    base_y = int(round(size - pad - 0.5 * (avail - max_h * scale)))
    center_x = size * 0.5

    ref_dir = out_case_dir / 'ref_frames'
    ref_dir.mkdir(parents=True, exist_ok=True)
    key_indices = [0, 5, 10, 15, 20]
    kf_rgbs = []

    for b, idx in zip(boxes, key_indices):
        crop = bgr[b['y0']:b['y1'], b['x0']:b['x1']].copy()
        # Clean near-white JPEG artifacts outside object to pure white (255,255,255)
        cdist = np.linalg.norm(255.0 - crop.astype(np.float32), axis=2)
        crop[cdist < 14.0] = 255

        nw = max(1, int(round(b['w'] * scale)))
        nh = max(1, int(round(b['h'] * scale)))
        resized = cv.resize(crop, (nw, nh), interpolation=cv.INTER_AREA)

        canvas = np.full((size, size, 3), 255, dtype=np.uint8)
        anchor_x_in_crop = (b['cx'] - b['x0']) * scale
        dx = int(round(center_x - anchor_x_in_crop))
        dy = int(round(base_y - nh))

        # Safe clipped paste
        sx0 = max(0, -dx); sy0 = max(0, -dy)
        tx0 = max(0, dx);  ty0 = max(0, dy)
        cw = min(nw - sx0, size - tx0)
        ch = min(nh - sy0, size - ty0)
        canvas[ty0:ty0 + ch, tx0:tx0 + cw] = resized[sy0:sy0 + ch, sx0:sx0 + cw]

        cv.imwrite(str(ref_dir / f'frame_{idx:02d}.png'), canvas)
        kf_rgbs.append(cv.cvtColor(canvas, cv.COLOR_BGR2RGB))

    # Build automatic Flow-SDF intermediate prior for all 21 slots (0..20)
    prior_dir = out_case_dir / 'prior_frames_5kf'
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
        # Also populate ref_frames/frame_XX.png with prior ONLY for unseen slots so evaluation script works uniformly
        # (We clearly mark these cases as 5-KF-only synthetic showcase, NOT held-out GT!)
        if i not in key_indices:
            cv.imwrite(str(ref_dir / f'frame_{i:02d}.png'), cv.cvtColor(im, cv.COLOR_RGB2BGR))

    # Save contact preview of aligned 5-KF + 21-frame prior
    cv.imwrite(str(out_case_dir / 'aligned_5kf.png'), cv.cvtColor(np.hstack(kf_rgbs), cv.COLOR_RGB2BGR))
    grid21 = np.vstack([np.hstack(all_21[r * 7:(r + 1) * 7]) for r in range(3)])
    cv.imwrite(str(out_case_dir / 'prior_5kf_contact_21.png'), cv.cvtColor(grid21, cv.COLOR_RGB2BGR))

    # Build unified primitive bank
    paths = [ref_dir / f'frame_{i:02d}.png' for i in key_indices]
    key_ts = [i / 20.0 for i in key_indices]
    bank, per_frame = build_unified_bank(paths, key_ts, K=12, max_primitives=160, n_colors=9)
    top = [cv.imread(str(p), cv.IMREAD_COLOR) for p in paths]
    bot = [render_preview_cv(pf, size=size) for pf in per_frame]
    cv.imwrite(str(out_case_dir / 'init_preview.png'), np.vstack([np.hstack(top), np.hstack(bot)]))

    save_data = {
        'case': out_case_dir.name,
        'source_type': '5kf_only',
        'key_indices': key_indices,
        'key_ts': key_ts,
        'K': 12,
        'primitives': [
            {
                'pts': b['pts'].tolist(),
                'color': b['color'].tolist(),
                'area': b['area'],
                'origin_frame': b['origin_frame'],
                'presence': b['presence'].tolist(),
                'kf_color': {str(k): v.tolist() for k, v in b['kf_color'].items()},
            }
            for b in bank
        ],
    }
    (out_case_dir / 'init_bank.json').write_text(json.dumps(save_data))
    print(f'Prepared fancy 5-KF case [{out_case_dir.name}]: {len(bank)} primitives')


def prepare_workspace_21(case_name: str, tid: str):
    out_case_dir = ROOT / 'data' / case_name
    ref_dir = out_case_dir / 'ref_frames'
    ref_dir.mkdir(parents=True, exist_ok=True)
    xml = (ARCHIVE / f'{tid}.svg').read_text()
    raw = base64.b64decode(re.search('data:image/png;base64,([^"]+)', xml).group(1))
    atlas = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    frames = np.split(atlas, 21)
    for i, f in enumerate(frames):
        cv.imwrite(str(ref_dir / f'frame_{i:02d}.png'), f)

    key_indices = [0, 5, 10, 15, 20]
    key_ts = [i / 20.0 for i in key_indices]
    kf_rgbs = [cv.cvtColor(frames[i], cv.COLOR_BGR2RGB) for i in key_indices]

    prior_dir = out_case_dir / 'prior_frames_5kf'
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

    paths = [ref_dir / f'frame_{i:02d}.png' for i in key_indices]
    bank, per_frame = build_unified_bank(paths, key_ts, K=12, max_primitives=160, n_colors=9)
    top = [cv.imread(str(p), cv.IMREAD_COLOR) for p in paths]
    bot = [render_preview_cv(pf, size=320) for pf in per_frame]
    cv.imwrite(str(out_case_dir / 'init_preview.png'), np.vstack([np.hstack(top), np.hstack(bot)]))

    save_data = {
        'case': case_name,
        'source_type': 'workspace_21',
        'key_indices': key_indices,
        'key_ts': key_ts,
        'K': 12,
        'primitives': [
            {
                'pts': b['pts'].tolist(),
                'color': b['color'].tolist(),
                'area': b['area'],
                'origin_frame': b['origin_frame'],
                'presence': b['presence'].tolist(),
                'kf_color': {str(k): v.tolist() for k, v in b['kf_color'].items()},
            }
            for b in bank
        ],
    }
    (out_case_dir / 'init_bank.json').write_text(json.dumps(save_data))
    print(f'Prepared workspace 21-frame case [{case_name} ({tid})]: {len(bank)} primitives')


def main():
    sheets = [
        ('popsicle', ARTIFACT_DIR / 'popsicle_sheet_1798450532976.jpg'),
        ('volcano', ARTIFACT_DIR / 'volcano_sheet_1798450573702.jpg'),
        ('lotus', ARTIFACT_DIR / 'lotus_sheet_crisp_1798450562318.jpg'),
        ('candle', ARTIFACT_DIR / 'candle_sheet_1798450526646.jpg'),
    ]
    for cname, spath in sheets:
        slice_and_align_1x5(spath, ROOT / 'data' / cname)

    prepare_workspace_21('castle_night', 'svg_076_expert')
    prepare_workspace_21('bookshelf', 'svg_064_expert')


if __name__ == '__main__':
    main()
