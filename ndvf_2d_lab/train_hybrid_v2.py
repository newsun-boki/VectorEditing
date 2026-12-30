"""Training pipeline for Hybrid v2 (Macro-Guided High-Precision Layered Vector Field).

Key upgrades over Hybrid v1 (`train_hybrid_2d.py`):
  1. High-resolution `256x256` residual extraction with EXP 03's complexity subdivision (`complexity > 2.35`,
     5px overlap), `k_eff <= 7`, `diff_thresh = 0.085`, NO 18%-area cap (up to 48%), `max_res = 160`.
  2. Automatic 3-band depth assignment (`0: bg`, `1: mid`, `2: fg`) relative to the scaffold's hero layers.
  3. Full 2D bilinear interaction (`mode='ndvf2d'`) in the residual bank.
  4. EXP-03-calibrated 360-step schedule (6 views/step: 4 obs + 2 prior), high precision LRs,
     differential contour Laplacian preservation on BOTH scaffold & residuals, and final 256x2 polish!
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

sys.path.insert(0, '/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark')
from init_bank import resample_closed_contour, mask_iou

from hybrid_v2 import HybridKinematicNDVFv2
from agent_plans import build_scene_program
from model_2d import polygon_signed_area, loop_laplacian
from train_2d import pyramid_image_loss, anti_ghosting_loss, regularize_2d, resize_tensor
from train_hybrid_2d import load_case_supervision, COORDS_5x5, COARSE9_IDX25

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')


def compute_scaffold_hero_mask(scaf: HybridKinematicNDVFv2, size: int = 256) -> np.ndarray:
    """Rasterize union mask of non-backdrop hero scaffold layers at center (0.5, 0.5) for auto depth-band tagging."""
    mask = np.zeros((size, size), dtype=np.uint8)
    with torch.no_grad():
        for idx in range(scaf.bg_end_idx, scaf.fg_start_idx):
            lt, lid = scaf.layer_order[idx]
            if lt == 'fill':
                fl = scaf.fills[lid]
                items, _ = fl.build_primitives(0.5, 0.5)
                for pts, _, _, _ in items:
                    poly = np.round(pts.numpy() * size).astype(np.int32)
                    cv.fillPoly(mask, [poly], 1)
            else:
                res = scaf.parts[lid].build_primitive(0.5, 0.5, {})
                if res is not None:
                    poly = np.round(res[0].numpy() * size).astype(np.int32)
                    cv.fillPoly(mask, [poly], 1)
    return mask


def extract_residual_primitives_v2(
    target_rgb: np.ndarray,
    scaf_rgb: np.ndarray,
    hero_mask: np.ndarray,
    has_bg_layers: bool,
    K: int = 12,
    diff_thresh: float = 0.085,
    max_per_anchor: int = 28,
    seed: int = 42,
):
    """EXP-03-grade complexity-subdivided residual extractor at 256x256 with auto depth-band tagging."""
    H, W = target_rgb.shape[:2]
    t_f = target_rgb.astype(np.float32) / 255.0
    s_f = scaf_rgb.astype(np.float32) / 255.0
    err = np.linalg.norm(t_f - s_f, axis=2)
    mask = (err > diff_thresh).astype(np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    ys, xs = np.where(mask > 0)
    if len(ys) < 24:
        return []

    lab = cv.cvtColor(target_rgb, cv.COLOR_RGB2LAB).astype(np.float32)
    feats = lab[ys, xs].copy()
    feats[:, 0] *= 0.80
    feats[:, 1:] *= 1.25
    k_eff = min(7, max(2, len(ys) // 180))
    km = MiniBatchKMeans(n_clusters=k_eff, random_state=seed, n_init=6, batch_size=2048)
    labs = km.fit_predict(feats)
    lmap = np.full((H, W), -1, dtype=np.int32)
    lmap[ys, xs] = labs

    kernel5 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    prims = []
    for ci in range(k_eff):
        cm = (lmap == ci).astype(np.uint8)
        cm = cv.morphologyEx(cm, cv.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        ncc, cc_map, stats, _ = cv.connectedComponentsWithStats(cm, connectivity=8)
        for cc in range(1, ncc):
            area = int(stats[cc, cv.CC_STAT_AREA])
            if area < 14 or area > int(0.48 * H * W):
                continue
            sub = (cc_map == cc).astype(np.uint8)
            cnts, _ = cv.findContours(sub, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            main_cnt = max(cnts, key=cv.contourArea)
            c_area = max(cv.contourArea(main_cnt), 1.0)
            perim = cv.arcLength(main_cnt, True)
            complexity = (perim * perim) / (4.0 * math.pi * c_area)

            # EXP-03 complexity subdivision (cleanly splits branching trees, wrinkled folds, intricate roofs!)
            n_parts = 1
            if complexity > 2.35 and area >= 180:
                n_parts = int(np.clip(round(complexity / 1.55), 2, 8))
                n_parts = min(n_parts, max(2, area // 160))

            if n_parts == 1:
                sub_masks = [sub]
            else:
                py, px = np.where(sub > 0)
                coords = np.stack([px, py], axis=1).astype(np.float32)
                skm = MiniBatchKMeans(n_clusters=n_parts, random_state=seed + cc, n_init=4, batch_size=1024)
                plabs = skm.fit_predict(coords)
                sub_masks = []
                for p in range(n_parts):
                    pm = np.zeros((H, W), dtype=np.uint8)
                    sel = plabs == p
                    if sel.sum() < 12:
                        continue
                    pm[py[sel], px[sel]] = 1
                    pm = cv.dilate(pm, kernel5) & cv.dilate(sub, np.ones((2, 2), np.uint8))
                    n2, m2, s2, _ = cv.connectedComponentsWithStats(pm, connectivity=8)
                    for j in range(1, n2):
                        if s2[j, cv.CC_STAT_AREA] >= 12:
                            sub_masks.append((m2 == j).astype(np.uint8))

            for sm in sub_masks:
                scnts, _ = cv.findContours(sm, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
                if not scnts:
                    continue
                sc = max(scnts, key=cv.contourArea)
                a_px = float(cv.contourArea(sc))
                if a_px < 10.0:
                    continue
                pts = resample_closed_contour(sc, K=K)
                if pts is None:
                    continue
                sm_pix = int((sm > 0).sum())
                col = np.median(t_f[sm > 0], axis=0)
                area_frac = float(sm_pix / (H * W))
                hero_ov = float(((sm > 0) & (hero_mask > 0)).sum()) / max(sm_pix, 1)

                # Automatic 3-band depth classification
                if has_bg_layers and area_frac > 0.035 and hero_ov < 0.28:
                    band = 0  # Background (sky, horizon glow, clouds, snow ground behind hero)
                elif area_frac >= 0.0065:
                    band = 1  # Midground structural body/foliage/folds
                else:
                    band = 2  # Crisp foreground micro-details (leaves, highlights, sparkles, stars)

                score = float(err[sm > 0].mean()) * (float(sm_pix) ** 0.55)
                prims.append({
                    'pts': (pts / np.array([[W, H]], dtype=np.float64)).astype(np.float32),
                    'color': col.astype(np.float32),
                    'area': area_frac,
                    'depth_band': band,
                    'score': score,
                    'mask': sm,
                })
    prims.sort(key=lambda d: -d['score'])
    return prims[:max_per_anchor]


def build_residual_bank_v2(scaf_model: HybridKinematicNDVFv2, obs_coords: np.ndarray, obs_rgbs: list, max_res: int = 160):
    M = len(obs_rgbs)
    scaf_model.eval()
    hero_mask = compute_scaffold_hero_mask(scaf_model, size=256)
    has_bg = scaf_model.bg_end_idx > 0
    per_anchor = []
    with torch.no_grad():
        for m in range(M):
            u, v = float(obs_coords[m, 0]), float(obs_coords[m, 1])
            im_s, _, _ = scaf_model.render(u, v, size=256, samples=1, seed=7, include_residual=False)
            scaf_u8 = (im_s.numpy() * 255).clip(0, 255).astype(np.uint8)
            tgt_256 = cv.resize(obs_rgbs[m], (256, 256), interpolation=cv.INTER_AREA)
            per_anchor.append(extract_residual_primitives_v2(
                tgt_256, scaf_u8, hero_mask, has_bg, K=12, diff_thresh=0.085, max_per_anchor=28, seed=42 + m,
            ))

    bank = []
    for ai in range(M):
        for pr in per_anchor[ai]:
            matched = None
            best = 0.0
            for idx, b in enumerate(bank):
                if b['depth_band'] != pr['depth_band']:
                    continue
                iou = mask_iou(pr['mask'], b['mask'])
                if iou > 0.42 and iou > best:
                    best = iou; matched = idx
            if matched is not None:
                bank[matched]['presence'][ai] = 1.0
                bank[matched]['anchor_color'][str(ai)] = pr['color'].tolist()
                bank[matched]['score'] += pr['score']
            else:
                pres = np.zeros(M, dtype=np.float32)
                pres[ai] = 1.0
                bank.append({
                    'pts': pr['pts'].tolist(),
                    'color': pr['color'].tolist(),
                    'area': pr['area'],
                    'depth_band': pr['depth_band'],
                    'score': pr['score'],
                    'mask': pr['mask'],
                    'presence': pres,
                    'anchor_color': {str(ai): pr['color'].tolist()},
                })

    bank.sort(key=lambda b: -b['score'])
    bank = bank[:max_res]
    # Painter's order within each depth band (largest area first)
    bank.sort(key=lambda b: (b['depth_band'], -b['area']))
    return {
        'anchor_coords': obs_coords.tolist(),
        'primitives': [
            {
                'pts': b['pts'], 'color': b['color'], 'area': b['area'],
                'depth_band': b['depth_band'], 'presence': b['presence'].tolist(),
                'anchor_color': b['anchor_color'],
            }
            for b in bank
        ],
    }


def train_hybrid_v2(case: str, steps: int = 360, max_res: int = 160):
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    rng = np.random.default_rng(42)

    prior_5x5, obs_idx, accepted, sup_source = load_case_supervision(case)
    obs_coords = COORDS_5x5[obs_idx]
    obs_rgbs = [prior_5x5[i // 5, i % 5] for i in obs_idx]

    prog = build_scene_program(case)
    scaf_only = HybridKinematicNDVFv2(prog, residual_bank=None)
    res_bank = build_residual_bank_v2(scaf_only, obs_coords, obs_rgbs, max_res=max_res)
    bands = [p['depth_band'] for p in res_bank['primitives']]
    print(f'[{case}] Hybrid v2 bank: {len(bands)} high-prec prims (bg={bands.count(0)}, mid={bands.count(1)}, fg={bands.count(2)}) + {len(prog["layers"])} scaffold layers', flush=True)

    model = HybridKinematicNDVFv2(prog, residual_bank=res_bank)

    scaf_color_params, scaf_geom_params = [], []
    for name, p in model.named_parameters():
        if name.startswith('residual_ndvf.'):
            continue
        if 'rgb' in name:
            scaf_color_params.append(p)
        else:
            scaf_geom_params.append(p)

    # Calibrated for 4-term ANOVA sum (base + main_u + main_v + interact) to avoid early overshoot!
    param_groups = [
        {'params': scaf_color_params, 'lr': 0.018},
        {'params': scaf_geom_params, 'lr': 0.008},
    ]
    if model.has_residual:
        r = model.residual_ndvf
        param_groups += [
            {'params': list(r.scale_logit.parameters()), 'lr': 0.018},
            {'params': list(r.drgb.parameters()), 'lr': 0.018},
            {'params': list(r.alpha_logit.parameters()), 'lr': 0.0030},
            {'params': list(r.dcenter.parameters()) + list(r.rot.parameters()) + list(r.harm.parameters()), 'lr': 0.0085},
            {'params': [r.base_center, r.base_local], 'lr': 0.0032},
            {'params': list(r.warp_net.parameters()), 'lr': 0.0022},
        ]

    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0015)

    sup_by_size = {sz: [[resize_tensor(prior_5x5[iy, ix], sz) for ix in range(5)] for iy in range(5)] for sz in (128, 160, 192, 256)}
    obs_lat = [(i % 5, i // 5) for i in obs_idx]
    obs_set = set(obs_lat)
    prior_lat = [(ix, iy) for iy in range(5) for ix in range(5) if (ix, iy) not in obs_set]

    out_dir = ROOT / 'runs' / case / 'hybrid_v2'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'program.json').write_text(json.dumps(prog))
    (out_dir / 'residual_bank.json').write_text(json.dumps(res_bank))

    t0 = time.monotonic()
    print(f'=== HYBRID v2 TRAINING [{case}] (scaffold={len(prog["layers"])} + res={len(bands)}, steps={steps}) ===', flush=True)
    for step in range(1, steps + 1):
        frac = step / max(steps, 1)
        if frac > 0.88:
            sz, samples = 256, 2
        elif frac > 0.60:
            sz, samples = 192, 2
        elif frac > 0.32:
            sz, samples = 160, 1
        else:
            sz, samples = 128, 1

        sup_grid = sup_by_size[sz]
        opt.zero_grad()
        n_obs_pick = min(4, len(obs_lat))
        n_pr_pick = min(2, len(prior_lat))
        o_pick = rng.choice(len(obs_lat), size=n_obs_pick, replace=False)
        p_pick = rng.choice(len(prior_lat), size=n_pr_pick, replace=False) if n_pr_pick > 0 else []
        batch = [(obs_lat[k], 1.0) for k in o_pick] + [(prior_lat[k], 0.42) for k in p_pick]
        w_sum = sum(w for _, w in batch)

        loss_img = torch.tensor(0.0)
        loss_ghost = torch.tensor(0.0)
        loss_lap = torch.tensor(0.0)
        for (ix, iy), fw in batch:
            u_val, v_val = ix / 4.0, iy / 4.0
            im, _, res_aux = model.render(u_val, v_val, size=sz, samples=samples, seed=step * 53 + iy * 5 + ix)
            loss_img = loss_img + (fw / w_sum) * pyramid_image_loss(im, sup_grid[iy][ix])
            if res_aux is not None:
                r_pts, _, r_alpha, _, r_local = res_aux
                loss_ghost = loss_ghost + (fw / w_sum) * anti_ghosting_loss(r_pts, r_alpha)
                loss_lap = loss_lap + (fw / w_sum) * (loop_laplacian(r_local) - model.residual_ndvf.init_local_lap).square().mean()

        scaf_lap = model.scaffold_laplacian_loss()
        scaf_reg = sum(p.square().mean() for p in scaf_geom_params) * 0.004 + sum(p.square().mean() for p in scaf_color_params) * 0.002 + 4.0 * scaf_lap
        res_reg = regularize_2d(model.residual_ndvf, inter_weight=0.03) * 0.004 if model.has_residual else 0.0
        w_ghost = 0.055 * (0.5 + 0.5 * frac)
        loss = loss_img + w_ghost * loss_ghost + 8.0 * loss_lap + scaf_reg + res_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % 60 == 0 or step == steps:
            print(f'  [{step:3d}/{steps}] s={sz}x{samples} img={loss_img.item():.5f} ghost={loss_ghost.item():.5f} ({time.monotonic()-t0:.1f}s)', flush=True)

    torch.save(model.state_dict(), out_dir / 'model.pt')

    # Full 256x256 Evaluation + 5x5 grids + 21-step horizontal jump
    model.eval()
    def eval_set(idxs, inc_res=True):
        if not idxs:
            return None, None
        psnrs, ious = [], []
        with torch.no_grad():
            for idx25 in idxs:
                u, v = float(COORDS_5x5[idx25, 0]), float(COORDS_5x5[idx25, 1])
                p, _, _ = model.render(u, v, size=256, samples=2, seed=7, include_residual=inc_res)
                g = resize_tensor(prior_5x5[idx25 // 5, idx25 % 5], 256)
                mse = float((p - g).square().mean().item())
                psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
                fp = (1.0 - p).norm(dim=-1) > 0.08
                fg = (1.0 - g).norm(dim=-1) > 0.08
                ious.append(float((fp & fg).sum().item()) / float((fp | fg).sum().item() + 1e-6))
        return round(float(np.mean(psnrs)), 3), round(float(np.mean(ious)), 4)

    rows_full, rows_scaf = [], []
    ghosts, active_cnts = [], []
    with torch.no_grad():
        for iy in range(5):
            rf, rs = [], []
            for ix in range(5):
                im_f, prims_f, _ = model.render(ix / 4.0, iy / 4.0, size=224, samples=2, seed=7, include_residual=True)
                im_s, _, _ = model.render(ix / 4.0, iy / 4.0, size=224, samples=2, seed=7, include_residual=False)
                rf.append((im_f.numpy() * 255).clip(0, 255).astype(np.uint8))
                rs.append((im_s.numpy() * 255).clip(0, 255).astype(np.uint8))
                tot_a, gh_a, act = 1e-6, 0.0, 0
                for pts, _, alpha, _, is_res in prims_f:
                    a_v = float(alpha.item())
                    if a_v < 0.03:
                        continue
                    act += 1
                    ar = float(polygon_signed_area(pts.unsqueeze(0)).abs().item())
                    tot_a += ar
                    if is_res and (0.15 < a_v < 0.85):
                        gh_a += ar
                ghosts.append(gh_a / tot_a)
                active_cnts.append(act)
            rows_full.append(np.hstack(rf))
            rows_scaf.append(np.hstack(rs))
    cv.imwrite(str(out_dir / 'pred_grid_5x5.png'), cv.cvtColor(np.vstack(rows_full), cv.COLOR_RGB2BGR))
    cv.imwrite(str(out_dir / 'macro_only_5x5.png'), cv.cvtColor(np.vstack(rows_scaf), cv.COLOR_RGB2BGR))

    h_frames = []
    with torch.no_grad():
        for k in range(21):
            im, _, _ = model.render(k / 20.0, 0.50, size=160, samples=2, seed=7, include_residual=True)
            h_frames.append(im)
    ht = torch.stack(h_frames, dim=0)
    h_diff = (ht[1:] - ht[:-1]).abs().mean(dim=(1, 2, 3)).numpy()
    h_jump = round(float(h_diff.max() / (h_diff.mean() + 1e-6)), 3)

    all_psnr, all_iou = eval_set(obs_idx, inc_res=True)
    mac_psnr, _ = eval_set(obs_idx, inc_res=False)
    c9_psnr, _ = eval_set(list(COARSE9_IDX25), inc_res=True)
    gap_psnr, _ = eval_set(accepted, inc_res=True)

    metrics = {
        'case': case,
        'version': 'hybrid_v2',
        'sup_source': sup_source,
        'n_anchors': len(obs_idx),
        'n_scaffold_layers': len(prog['layers']),
        'n_residual_primitives': len(bands),
        'band_counts': {'bg': bands.count(0), 'mid': bands.count(1), 'fg': bands.count(2)},
        'macro_only_all_obs_psnr': mac_psnr,
        'hybrid_all_obs_psnr': all_psnr,
        'residual_gain_db': round(all_psnr - mac_psnr, 2),
        'coarse9_psnr': c9_psnr,
        'refined_gaps_psnr': gap_psnr,
        'all_obs_iou': all_iou,
        'mean_ghost_area_ratio': round(float(np.mean(ghosts)), 4),
        'mean_active_paths': round(float(np.mean(active_cnts)), 1),
        'horiz_21_peak_to_mean_jump': h_jump,
        'train_seconds': round(time.monotonic() - t0, 2),
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(f'  DONE HYBRID v2 [{case}] ({metrics["train_seconds"]}s): Macro={mac_psnr:.2f}dB -> FullHybridV2={all_psnr:.2f}dB (+{metrics["residual_gain_db"]:.2f}dB) | Ghost={metrics["mean_ghost_area_ratio"]*100:.2f}%, Jump21={h_jump:.2f}, Paths={metrics["mean_active_paths"]:.1f}', flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', nargs='+', required=True)
    ap.add_argument('--steps', type=int, default=360)
    ap.add_argument('--max_res', type=int, default=160)
    args = ap.parse_args()
    for c in args.cases:
        train_hybrid_v2(c, steps=args.steps, max_res=args.max_res)


if __name__ == '__main__':
    main()
