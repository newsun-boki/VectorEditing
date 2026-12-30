"""Class-agnostic multi-keyframe vector primitive bank initialization.

Identical pipeline and hyperparameters across all object categories (tree, orchid, balloon, ...).
"""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from sklearn.cluster import MiniBatchKMeans


def resample_closed_contour(cnt: np.ndarray, K: int = 12):
    pts = cnt.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return None
    area2 = np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area2 < 0:
        pts = pts[::-1]
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = seg.sum()
    if total < 1e-4:
        return None
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, K, endpoint=False)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    out = np.stack([xs, ys], axis=1)
    start = int(np.lexsort((out[:, 0], out[:, 1]))[0])
    return np.roll(out, -start, axis=0)


def decompose_frame(img_bgr: np.ndarray, K: int = 12, n_colors: int = 8, seed: int = 42):
    H, W = img_bgr.shape[:2]
    rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)
    blur = cv.GaussianBlur(rgb, (3, 3), 0.5)

    bg_dist = np.linalg.norm(255.0 - blur.astype(np.float32), axis=2)
    fg = (bg_dist > 15.0).astype(np.uint8)
    fg = cv.morphologyEx(fg, cv.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    ys_fg, xs_fg = np.where(fg > 0)
    if len(ys_fg) < 20:
        return []

    lab = cv.cvtColor(blur, cv.COLOR_RGB2LAB).astype(np.float32)
    feats = lab[ys_fg, xs_fg].copy()
    feats[:, 0] *= 0.75
    feats[:, 1:] *= 1.25

    k_eff = min(n_colors, max(2, len(ys_fg) // 120))
    km = MiniBatchKMeans(n_clusters=k_eff, random_state=seed, n_init=8, batch_size=2048)
    labels_fg = km.fit_predict(feats)
    label_map = np.full((H, W), -1, dtype=np.int32)
    label_map[ys_fg, xs_fg] = labels_fg

    primitives = []
    kernel3 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))

    for c_idx in range(k_eff):
        cmask = (label_map == c_idx).astype(np.uint8)
        cmask = cv.morphologyEx(cmask, cv.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        num_cc, cc_map, stats, _ = cv.connectedComponentsWithStats(cmask, connectivity=8)

        for cc in range(1, num_cc):
            area = int(stats[cc, cv.CC_STAT_AREA])
            if area < 10:
                continue
            sub = (cc_map == cc).astype(np.uint8)
            cnts, _ = cv.findContours(sub, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            main_cnt = max(cnts, key=cv.contourArea)
            perim = cv.arcLength(main_cnt, True)
            c_area = max(cv.contourArea(main_cnt), 1.0)
            complexity = (perim * perim) / (4.0 * np.pi * c_area)

            # Only split geometrically complex shapes (e.g. thin branching skeletons, multi-lobe clusters).
            # Keep compact single-body shapes (complexity <= 2.35) intact to prevent artificial seam cracks!
            n_parts = 1
            if complexity > 2.35:
                n_parts = int(np.clip(round(complexity / 1.45), 2, 16))
                n_parts = min(n_parts, max(2, area // 160))

            if n_parts == 1:
                sub_masks = [sub]
            else:
                py, px = np.where(sub > 0)
                coords = np.stack([px, py], axis=1).astype(np.float32)
                skm = MiniBatchKMeans(n_clusters=n_parts, random_state=seed + cc, n_init=5, batch_size=1024)
                plabs = skm.fit_predict(coords)
                kernel5 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
                sub_masks = []
                for p in range(n_parts):
                    pm = np.zeros((H, W), dtype=np.uint8)
                    sel = plabs == p
                    if sel.sum() < 10:
                        continue
                    pm[py[sel], px[sel]] = 1
                    # Generous overlap inside parent mask eliminates hairline cracks between split children
                    pm = cv.dilate(pm, kernel5) & cv.dilate(sub, np.ones((2, 2), np.uint8))
                    n2, m2, s2, _ = cv.connectedComponentsWithStats(pm, connectivity=8)
                    for j in range(1, n2):
                        if s2[j, cv.CC_STAT_AREA] >= 10:
                            sub_masks.append((m2 == j).astype(np.uint8))

            for sm in sub_masks:
                scnts, _ = cv.findContours(sm, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
                if not scnts:
                    continue
                sc = max(scnts, key=cv.contourArea)
                a = cv.contourArea(sc)
                if a < 8:
                    continue
                pts = resample_closed_contour(sc, K=K)
                if pts is None:
                    continue
                col = np.median(rgb[sm > 0], axis=0) / 255.0
                primitives.append({
                    'pts': (pts / np.array([[W, H]], dtype=np.float64)).astype(np.float32),
                    'color': col.astype(np.float32),
                    'area': float(a / (H * W)),
                    'mask': sm,
                })

    primitives.sort(key=lambda d: -d['area'])
    return primitives


def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = np.logical_and(m1 > 0, m2 > 0).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(m1 > 0, m2 > 0).sum()
    return float(inter) / float(max(union, 1))


def build_unified_bank(frame_paths, key_ts, K=12, max_primitives=150, n_colors=8):
    per_frame = []
    for p in frame_paths:
        im = cv.imread(str(p), cv.IMREAD_COLOR)
        prims = decompose_frame(im, K=K, n_colors=n_colors)
        per_frame.append(prims)
        print(f'  {Path(p).name}: {len(prims)} raw primitives')

    bank = []
    M = len(frame_paths)
    order = [0, M - 1] + [i for i in range(1, M - 1)]
    for fi in order:
        for pr in per_frame[fi]:
            matched = None
            best_score = 0.0
            for idx, b in enumerate(bank):
                iou = mask_iou(pr['mask'], b['mask'])
                if iou < 0.42:
                    continue
                cdist = float(np.linalg.norm(pr['color'] - b['color']))
                if iou > 0.62 or (iou > 0.42 and cdist < 0.25):
                    score = iou - 0.3 * cdist
                    if score > best_score:
                        best_score = score
                        matched = idx
            if matched is not None:
                bank[matched]['presence'][fi] = 1.0
                bank[matched]['kf_pts'][fi] = pr['pts']
                bank[matched]['kf_color'][fi] = pr['color']
            else:
                pres = np.zeros(M, dtype=np.float32)
                pres[fi] = 1.0
                bank.append({
                    'pts': pr['pts'],
                    'color': pr['color'],
                    'area': pr['area'],
                    'mask': pr['mask'],
                    'origin_frame': fi,
                    'presence': pres,
                    'kf_pts': {fi: pr['pts']},
                    'kf_color': {fi: pr['color']},
                })

    if len(bank) > max_primitives:
        def importance(b):
            ep_bonus = 1.35 if (b['presence'][0] > 0 or b['presence'][-1] > 0) else 1.0
            return b['area'] * (0.7 + 0.3 * b['presence'].sum()) * ep_bonus
        bank.sort(key=importance, reverse=True)
        bank = bank[:max_primitives]

    # Generic area-based back-to-front ordering
    bank.sort(key=lambda b: -b['area'])
    print(f'Unified primitive bank: {len(bank)} primitives (budget={max_primitives})')
    return bank, per_frame


def render_preview_cv(prims, size=320):
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    for pr in prims:
        pts = np.round(pr['pts'] * size).astype(np.int32).reshape(-1, 1, 2)
        col = tuple(int(np.clip(round(c * 255), 0, 255)) for c in pr['color'][::-1])
        cv.fillPoly(canvas, [pts], col, lineType=cv.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=str, required=True)
    parser.add_argument('--max_primitives', type=int, default=150)
    args = parser.parse_args()

    case_dir = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark/data') / args.case
    key_indices = [0, 5, 10, 15, 20]
    key_ts = [i / 20.0 for i in key_indices]
    paths = [case_dir / 'ref_frames' / f'frame_{i:02d}.png' for i in key_indices]

    print(f'=== Initializing bank for [{args.case}] ===')
    bank, per_frame = build_unified_bank(paths, key_ts, K=12, max_primitives=args.max_primitives, n_colors=8)

    top = [cv.imread(str(p), cv.IMREAD_COLOR) for p in paths]
    bot = [render_preview_cv(pf, size=320) for pf in per_frame]
    cv.imwrite(str(case_dir / 'init_preview.png'), np.vstack([np.hstack(top), np.hstack(bot)]))

    save_data = {
        'case': args.case,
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
    (case_dir / 'init_bank.json').write_text(json.dumps(save_data))


if __name__ == '__main__':
    main()
