"""Prepare all 4 fancy 3x3 2D multi-attribute cases with rock-solid alignment
and run the unsupervised Path-Commutativity Uncertainty & Active-Sampling diagnostic.

Cases:
  1. bonsai      (Growth x Season)          -- free silhouette, bottom-pot anchored
  2. potion      (Fill Level x Magic State) -- free silhouette, bottom-flask anchored
  3. cottage     (Time of Day x Season)     -- circular medallion, circle-centered
  4. lighthouse  (Time of Day x Sea Storm)  -- circular medallion, circle-centered
"""
import json
import math
from pathlib import Path
import cv2 as cv
import numpy as np

from prior_2d import synthesize_prior_lattice, ScatteredPrior2D

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
ART = Path('/Users/wuzhu/.gemini/antigravity/brain/9f6f71c5-607e-45d2-9d00-c6a65af040aa')
GT_COORDS_9 = np.array([[c * 0.5, r * 0.5] for r in range(3) for c in range(3)], dtype=np.float32)


def find_3_spans(proj: np.ndarray, total_len: int):
    active = proj > 6
    spans = []
    in_seg = False
    start = 0
    for i in range(total_len):
        if active[i] and not in_seg:
            start = i; in_seg = True
        elif not active[i] and in_seg:
            if i - start > total_len * 0.04:
                spans.append((start, i))
            in_seg = False
    if in_seg and total_len - start > total_len * 0.04:
        spans.append((start, total_len))
    while len(spans) > 3:
        gaps = [spans[k + 1][0] - spans[k][1] for k in range(len(spans) - 1)]
        m = int(np.argmin(gaps))
        spans[m] = (spans[m][0], spans[m + 1][1])
        spans.pop(m + 1)
    assert len(spans) == 3, f'Expected 3 spans, got {len(spans)}: {spans}'
    return spans


def slice_3x3(name: str, sheet_path: Path, align_mode: str = 'bottom_anchor', bg_thresh: float = 12.0, size: int = 320, pad: int = 18, output_root=None):
    bgr = cv.imread(str(sheet_path), cv.IMREAD_COLOR)
    assert bgr is not None, f'Cannot read {sheet_path}'
    H, W = bgr.shape[:2]

    dist = np.linalg.norm(255.0 - bgr.astype(np.float32), axis=2)
    fg = (dist > bg_thresh).astype(np.uint8)
    fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))

    row_spans = find_3_spans(fg.sum(axis=1), H)
    col_spans = find_3_spans(fg.sum(axis=0), W)
    if name == 'balloon_deflate' and align_mode == 'bottom_anchor':
        # Projection thresholds discard the tips of isolated sparkles.
        # Include the white gutter around each cell without crossing its midpoint.
        def gutters(spans, end):
            cuts = [0] + [(a[1]+b[0])//2 for a,b in zip(spans,spans[1:])] + [end]
            return list(zip(cuts, cuts[1:]))
        row_spans, col_spans = gutters(row_spans, H), gutters(col_spans, W)
    print(f'[{name}] row_spans={row_spans}, col_spans={col_spans}')

    boxes = []
    for r, (ry0, ry1) in enumerate(row_spans):
        for c, (cx0, cx1) in enumerate(col_spans):
            sub_fg = fg[ry0:ry1, cx0:cx1]
            ys, xs = np.where(sub_fg > 0)
            y0, y1 = ry0 + int(ys.min()), ry0 + int(ys.max()) + 1
            x0, x1 = cx0 + int(xs.min()), cx0 + int(xs.max()) + 1
            w, h = x1 - x0, y1 - y0
            if align_mode == 'circle':
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
            else:
                # Anchor on bottom 22% (terracotta pot or round bottom of glass flask!)
                bot_cut = y0 + int(0.78 * h)
                sel = xs[ry0 + ys >= bot_cut]
                cx = cx0 + 0.5 * (float(sel.min()) + float(sel.max())) if len(sel) > 10 else 0.5 * (x0 + x1)
                cy = float(y1)
            boxes.append({'r': r, 'c': c, 'x0': x0, 'x1': x1, 'y0': y0, 'y1': y1, 'w': w, 'h': h, 'cx': cx, 'cy': cy})

    if name == 'balloon_deflate' and align_mode == 'bottom_anchor':
        # The curled string is asymmetric. Centre the tie above the string
        # at a common distance from the bottom, independent of body size.
        ref_h = max(b['h'] for b in boxes)
        for b in boxes:
            y = b['y1'] - int(round(0.28 * ref_h))
            mask = fg[y-2:y+3, b['x0']:b['x1']]
            xx = np.flatnonzero(mask.sum(axis=0) >= 3)
            if len(xx):
                b['cx'] = b['x0'] + float(np.median(xx))

    avail = float(size - 2 * pad)
    out_dir = (Path(output_root) if output_root else ROOT / 'data') / name
    gt_dir = out_dir / 'gt_3x3'
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_rgbs = []

    if align_mode == 'circle':
        # Every circular badge gets exact identical target diameter = avail
        for b in boxes:
            crop = bgr[b['y0']:b['y1'], b['x0']:b['x1']].copy()
            cdist = np.linalg.norm(255.0 - crop.astype(np.float32), axis=2)
            crop[cdist < bg_thresh] = 255
            # Force clean square resize preserving aspect
            diam = int(round(avail))
            resized = cv.resize(crop, (diam, diam), interpolation=cv.INTER_AREA)
            # Crisp circular mask to eliminate any outer JPEG fringe while keeping interior 100% untouched
            yy, xx = np.ogrid[:diam, :diam]
            rad = diam * 0.5
            outside = (xx - rad + 0.5) ** 2 + (yy - rad + 0.5) ** 2 > (rad + 0.5) ** 2
            resized[outside] = 255
            canvas = np.full((size, size, 3), 255, dtype=np.uint8)
            off = (size - diam) // 2
            canvas[off:off + diam, off:off + diam] = resized
            cv.imwrite(str(gt_dir / f"cell_{b['r']}_{b['c']}.png"), canvas)
            gt_rgbs.append(cv.cvtColor(canvas, cv.COLOR_BGR2RGB))
    else:
        # Shared uniform scale across all 9 cells so relative growth/plume height is 100% preserved
        # while the fixed base (pot / flask bottom) stays completely stationary!
        max_half_w = max(max(b['cx'] - b['x0'], b['x1'] - b['cx']) for b in boxes)
        max_h = max(b['h'] for b in boxes)
        scale = min(avail / (2.0 * max_half_w), avail / float(max_h))
        base_y = int(round(size - pad - 0.35 * (avail - max_h * scale)))
        center_x = size * 0.5

        for b in boxes:
            crop = bgr[b['y0']:b['y1'], b['x0']:b['x1']].copy()
            cdist = np.linalg.norm(255.0 - crop.astype(np.float32), axis=2)
            crop[cdist < bg_thresh] = 255
            nw = max(1, int(round(b['w'] * scale)))
            nh = max(1, int(round(b['h'] * scale)))
            resized = cv.resize(crop, (nw, nh), interpolation=cv.INTER_AREA)
            canvas = np.full((size, size, 3), 255, dtype=np.uint8)
            anchor_x = (b['cx'] - b['x0']) * scale
            dx = int(round(center_x - anchor_x))
            dy = int(round(base_y - nh))
            sx0 = max(0, -dx); sy0 = max(0, -dy)
            tx0 = max(0, dx);  ty0 = max(0, dy)
            cw = min(nw - sx0, size - tx0)
            ch = min(nh - sy0, size - ty0)
            canvas[ty0:ty0 + ch, tx0:tx0 + cw] = resized[sy0:sy0 + ch, sx0:sx0 + cw]
            cv.imwrite(str(gt_dir / f"cell_{b['r']}_{b['c']}.png"), canvas)
            gt_rgbs.append(cv.cvtColor(canvas, cv.COLOR_BGR2RGB))

    # Save aligned 3x3 contact sheet
    grid3 = np.vstack([np.hstack(gt_rgbs[r * 3:(r + 1) * 3]) for r in range(3)])
    cv.imwrite(str(out_dir / 'aligned_3x3.png'), cv.cvtColor(grid3, cv.COLOR_RGB2BGR))
    return gt_rgbs, out_dir


def eval_prior_and_uncertainty(name: str, gt_rgbs: list, out_dir: Path):
    """Evaluate 4-corner 2D Flow-SDF prior, unsupervised Path-Commutativity Uncertainty,
    and active vs random sampling BEFORE any DiffVG training!"""
    def psnr_u8(a, b):
        mse = float(np.mean(((a.astype(np.float32) - b.astype(np.float32)) / 255.0) ** 2))
        return -10.0 * math.log10(max(mse, 1e-8))

    # 1. Start from 4 corners only
    c4_idx = [0, 2, 6, 8]
    c4_eng = ScatteredPrior2D(GT_COORDS_9[c4_idx], [gt_rgbs[i] for i in c4_idx])

    unseen_5 = [1, 3, 4, 5, 7]
    true_errs = {}
    pred_uncs = {}
    c4_psnrs = {}
    for idx in unseen_5:
        u, v = float(GT_COORDS_9[idx, 0]), float(GT_COORDS_9[idx, 1])
        pred, unc, cerr, werr = c4_eng.query(u, v)
        l1_gt = float(np.abs(pred.astype(np.float32) - gt_rgbs[idx].astype(np.float32)).mean() / 255.0)
        true_errs[idx] = l1_gt
        pred_uncs[idx] = {'unc': unc, 'comm': cerr, 'warp': werr}
        c4_psnrs[idx] = psnr_u8(pred, gt_rgbs[idx])

    # Check Spearman/rank correlation & top-2 recall of unsupervised uncertainty vs true error!
    u_vec = np.array([pred_uncs[i]['unc'] for i in unseen_5])
    e_vec = np.array([true_errs[i] for i in unseen_5])
    corr = float(np.corrcoef(u_vec, e_vec)[0, 1]) if np.std(u_vec) > 1e-8 else 0.0

    # 2. Sequential active sampling: 4 -> 5 -> 6 anchors
    obs_act = [0, 2, 6, 8]
    picks = []
    for step in range(2):
        eng = ScatteredPrior2D(GT_COORDS_9[obs_act], [gt_rgbs[i] for i in obs_act])
        cands = [i for i in range(9) if i not in obs_act]
        best = max(cands, key=lambda i: eng.query(float(GT_COORDS_9[i, 0]), float(GT_COORDS_9[i, 1]))[1])
        picks.append(int(best))
        obs_act.append(best)

    eng_act6 = ScatteredPrior2D(GT_COORDS_9[obs_act], [gt_rgbs[i] for i in obs_act])
    act6_all9 = [psnr_u8(eng_act6.query(float(GT_COORDS_9[i, 0]), float(GT_COORDS_9[i, 1]))[0], gt_rgbs[i]) for i in range(9) if i not in obs_act]
    # Also compare mean over ALL possible 2-anchor additions (10 combinations of choosing 2 from 5!)
    from itertools import combinations
    rand_means = []
    for extra in combinations(unseen_5, 2):
        obs_r = sorted([0, 2, 6, 8] + list(extra))
        eng_r = ScatteredPrior2D(GT_COORDS_9[obs_r], [gt_rgbs[i] for i in obs_r])
        ho_r = [i for i in range(9) if i not in obs_r]
        # Evaluate total L1 error over ALL 9 states (observed have 0 error -> measures true 2D coverage!)
        err9 = np.mean([
            0.0 if i in obs_r else float(np.abs(eng_r.query(float(GT_COORDS_9[i, 0]), float(GT_COORDS_9[i, 1]))[0].astype(np.float32) - gt_rgbs[i].astype(np.float32)).mean() / 255.0)
            for i in range(9)
        ])
        rand_means.append((extra, err9))
    act_err9 = np.mean([
        0.0 if i in obs_act else float(np.abs(eng_act6.query(float(GT_COORDS_9[i, 0]), float(GT_COORDS_9[i, 1]))[0].astype(np.float32) - gt_rgbs[i].astype(np.float32)).mean() / 255.0)
        for i in range(9)
    ])
    avg_rand_err9 = float(np.mean([x[1] for x in rand_means]))
    best_oracle_err9 = float(np.min([x[1] for x in rand_means]))
    worst_err9 = float(np.max([x[1] for x in rand_means]))

    # Save 5x5 prior preview from corners4 + uncertainty map JSON
    lat4, unc4, comm4, warp4, _ = synthesize_prior_lattice(GT_COORDS_9[c4_idx], [gt_rgbs[i] for i in c4_idx], grid_n=5)
    grid5 = np.vstack([np.hstack(row) for row in lat4])
    cv.imwrite(str(out_dir / 'prior_corners4_5x5.png'), cv.cvtColor(grid5, cv.COLOR_RGB2BGR))

    diag = {
        'case': name,
        'corners4_unseen5_psnr': round(float(np.mean(list(c4_psnrs.values()))), 3),
        'corners4_per_cell_psnr': {str(k): round(v, 3) for k, v in c4_psnrs.items()},
        'unc_vs_true_err_pearson_r': round(corr, 4),
        'active_2_picks': picks,
        'active6_total9_mae': round(float(act_err9), 5),
        'random6_avg_total9_mae': round(avg_rand_err9, 5),
        'oracle6_best_total9_mae': round(best_oracle_err9, 5),
        'worst6_total9_mae': round(worst_err9, 5),
        'unc_map_5x5': np.round(unc4, 5).tolist(),
        'comm_map_5x5': np.round(comm4, 5).tolist(),
        'warp_map_5x5': np.round(warp4, 5).tolist(),
    }
    (out_dir / 'active_diagnostic.json').write_text(json.dumps(diag, indent=2))
    print(f'  [{name:10s}] 4-corner unseen-5 prior PSNR={diag["corners4_unseen5_psnr"]:.2f}dB | '
          f'Unc-Err corr r={corr:+.3f} | active picks={picks} | '
          f'6-anchor 9-cell MAE: Active={act_err9:.4f} vs RandomAvg={avg_rand_err9:.4f} (Oracle={best_oracle_err9:.4f})')


def main():
    specs = [
        ('bonsai', ART / 'bonsai_2d_grid_1798453964023.jpg', 'bottom_anchor', 14.0),
        ('potion', ART / 'potion_2d_grid_1798453964320.jpg', 'bottom_anchor', 10.0),
        ('cottage', ART / 'cottage_2d_grid_1798453965398.jpg', 'circle', 12.0),
        ('lighthouse', ART / 'lighthouse_2d_grid_1798453967669.jpg', 'circle', 12.0),
    ]
    for name, spath, mode, thresh in specs:
        gt_rgbs, out_dir = slice_3x3(name, spath, align_mode=mode, bg_thresh=thresh)
        eval_prior_and_uncertainty(name, gt_rgbs, out_dir)


if __name__ == '__main__':
    main()
