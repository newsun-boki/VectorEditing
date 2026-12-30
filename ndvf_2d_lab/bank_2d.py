"""Class-agnostic Multi-Anchor 2D Primitive Bank Initialization (v2: Contrast-Aware + Color-Invariant Merging).

Key improvements discovered from 2D diagnostics:
1. Color-invariant geometric merging: primitives sharing the same silhouette/location across anchors
   (e.g., sky, walls, hillside, liquid) merge into ONE persistent identity even under drastic lighting/season color shifts!
2. Contrast-aware detail preservation: scores primitives by area^0.55 * local_contrast instead of raw area alone,
   preventing small salient details (windows, stars, moon, snowflakes, bubbles, lightning) from being pruned away.
3. Clean per-anchor coverage guarantee: ensures every anchor retains its core salient shapes before merging to budget.
"""
import sys
from pathlib import Path
import cv2 as cv
import numpy as np

sys.path.insert(0, '/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark')
from init_bank import decompose_frame, mask_iou


def compute_local_contrast(rgb_f: np.ndarray, mask: np.ndarray) -> float:
    """Measure RGB contrast between a primitive and its immediate 5px neighborhood."""
    dil = cv.dilate(mask, np.ones((7, 7), np.uint8))
    ring = (dil > 0) & (mask == 0)
    if ring.sum() < 5 or (mask > 0).sum() < 5:
        return 0.5
    fg_col = rgb_f[mask > 0].mean(axis=0)
    bg_col = rgb_f[ring].mean(axis=0)
    return float(np.linalg.norm(fg_col - bg_col))


def build_2d_bank(anchor_coords: np.ndarray, anchor_rgbs: list, K: int = 12, max_primitives: int = 240, n_colors: int = 8):
    M = len(anchor_rgbs)
    coords = np.asarray(anchor_coords, dtype=np.float32)

    per_anchor = []
    for m in range(M):
        rgb_f = anchor_rgbs[m].astype(np.float32) / 255.0
        bgr = cv.cvtColor(anchor_rgbs[m], cv.COLOR_RGB2BGR)
        prims = decompose_frame(bgr, K=K, n_colors=n_colors)
        # Slightly expand each contour radially by 2.5% around its centroid to seal sub-pixel jigsaw seams cleanly
        for pr in prims:
            c = pr['pts'].mean(axis=0, keepdims=True)
            pr['pts'] = np.clip(c + 1.035 * (pr['pts'] - c), 0.0, 1.0).astype(np.float32)
            pr['contrast'] = compute_local_contrast(rgb_f, pr['mask'])
        per_anchor.append(prims)

    def corner_priority(idx):
        u, v = coords[idx]
        is_origin = (u < 1e-3 and v < 1e-3)
        is_corner = (u < 1e-3 or u > 1 - 1e-3) and (v < 1e-3 or v > 1 - 1e-3)
        return (0 if is_origin else (1 if is_corner else 2), idx)

    order = sorted(range(M), key=corner_priority)
    bank = []
    for ai in order:
        for pr in per_anchor[ai]:
            matched = None
            best_score = 0.0
            for idx, b in enumerate(bank):
                iou = mask_iou(pr['mask'], b['mask'])
                if iou < 0.38:
                    continue
                cdist = float(np.linalg.norm(pr['color'] - b['color']))
                # Color-invariant geometric merging: strong spatial overlap (IoU > 0.52) merges even across
                # drastic lighting/season color changes (Day->Sunset->Night, Pink->Green->White)!
                if iou > 0.52 or (iou > 0.38 and cdist < 0.28):
                    score = iou - 0.15 * cdist
                    if score > best_score:
                        best_score = score
                        matched = idx
            if matched is not None:
                bank[matched]['presence'][ai] = 1.0
                bank[matched]['anchor_pts'][ai] = pr['pts']
                bank[matched]['anchor_color'][ai] = pr['color']
                bank[matched]['contrast'] = max(bank[matched]['contrast'], pr['contrast'])
            else:
                pres = np.zeros(M, dtype=np.float32)
                pres[ai] = 1.0
                bank.append({
                    'pts': pr['pts'],
                    'color': pr['color'],
                    'area': pr['area'],
                    'contrast': pr['contrast'],
                    'mask': pr['mask'],
                    'origin_anchor': ai,
                    'presence': pres,
                    'anchor_pts': {ai: pr['pts']},
                    'anchor_color': {ai: pr['color']},
                })

    if len(bank) > max_primitives:
        corner_mask = np.array([
            1.0 if ((c[0] < 1e-3 or c[0] > 1 - 1e-3) and (c[1] < 1e-3 or c[1] > 1 - 1e-3)) else 0.0
            for c in coords
        ], dtype=np.float32)

        def importance(b):
            c_bonus = 1.25 if (b['presence'] * corner_mask).sum() > 0 else 1.0
            freq_bonus = 0.65 + 0.55 * (b['presence'].sum() / max(M, 1))
            salience = (b['area'] ** 0.55) * (0.35 + b['contrast'])
            return salience * freq_bonus * c_bonus

        # Stratified guarantee: keep top primitives per anchor first so no single state loses its details!
        selected = set()
        per_anchor_quota = max(12, max_primitives // (M + 1))
        for ai in range(M):
            cands = [i for i, b in enumerate(bank) if b['presence'][ai] > 0.5]
            cands.sort(key=lambda i: importance(bank[i]), reverse=True)
            for i in cands[:per_anchor_quota]:
                selected.add(i)

        rem = [i for i in range(len(bank)) if i not in selected]
        rem.sort(key=lambda i: importance(bank[i]), reverse=True)
        for i in rem:
            if len(selected) >= max_primitives:
                break
            selected.add(i)

        chosen = [bank[i] for i in selected]
        if len(chosen) > max_primitives:
            chosen.sort(key=importance, reverse=True)
            chosen = chosen[:max_primitives]
        bank = chosen

    # Generic area-based back-to-front painter's order
    bank.sort(key=lambda b: -b['area'])
    return bank, per_anchor
