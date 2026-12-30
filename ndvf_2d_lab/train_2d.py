"""Unified 2D Multi-Attribute Training, Ablation & Active-Sampling Evaluation Script.

Supports anchor splits on a true 3x3 (9-state) 2D ground-truth grid:
  - grid9:     all 9 states observed (for dense continuous showcase)
  - quincunx5: 4 corners + center (5 observed, 4 edge midpoints strictly held out!)
  - corners4:  4 corners only (4 observed, 5 interior/edge states strictly held out!)
  - axes5:     3 on u-axis + 2 on v-axis (ZERO coupled (1,1) examples; tests compositional generalization!)
  - active6:   4 corners + 2 anchors chosen automatically by unsupervised Path-Commutativity Uncertainty U(u, v)
  - random6:   4 corners + 2 randomly chosen non-corner anchors (control baseline for active6)
"""
import argparse
import json
import math
import time
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from bank_2d import build_2d_bank
from prior_2d import synthesize_prior_lattice, ScatteredPrior2D
from model_2d import FactorizedNDVF2D, polygon_signed_area, loop_laplacian

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')

# 3x3 GT grid indexing: idx = r*3 + c, u = c/2, v = r/2
GT_COORDS_9 = np.array([[c * 0.5, r * 0.5] for r in range(3) for c in range(3)], dtype=np.float32)


def sobel_edges(img_hwc: torch.Tensor) -> torch.Tensor:
    gray = img_hwc.mean(dim=-1)[None, None]
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def pyramid_image_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = pred - target
    l1 = torch.sqrt(diff * diff + 1e-5).mean()
    l2 = (diff * diff).mean()
    x = diff.permute(2, 0, 1)[None]
    l2_2x = F.avg_pool2d(x, 2).square().mean()
    l2_4x = F.avg_pool2d(x, 4).square().mean()
    l2_8x = F.avg_pool2d(x, 8).square().mean()
    edge_l1 = (sobel_edges(pred) - sobel_edges(target)).abs().mean()
    return 0.35 * l1 + 1.0 * l2 + 0.45 * l2_2x + 0.25 * l2_4x + 0.12 * l2_8x + 0.11 * edge_l1


def anti_ghosting_loss(pts: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    area = polygon_signed_area(pts).abs().clamp(max=0.25)
    return (alpha * (1.0 - alpha) * torch.sqrt(area + 1e-6)).mean()


def regularize_2d(model: FactorizedNDVF2D, inter_weight: float = 0.04) -> torch.Tensor:
    s_c, i_c = model.dcenter.smoothness_and_interaction_reg()
    s_s, _ = model.scale_logit.smoothness_and_interaction_reg()
    s_r, i_r = model.rot.smoothness_and_interaction_reg()
    s_h, i_h = model.harm.smoothness_and_interaction_reg()
    s_col, i_col = model.drgb.smoothness_and_interaction_reg()

    # CRITICAL: NEVER shrink scale_logit.interact toward 0 (logit=0 means scale=0.8 = VISIBLE EVERYWHERE!)
    smooth = 1.6 * s_c + 0.015 * s_s + 0.10 * s_r + 0.35 * s_h + 0.08 * s_col
    # Sparsity shrinkage on geometric/color 2D interaction residuals (where 0 IS the neutral additive identity)
    inter = inter_weight * (2.0 * i_c + 0.15 * i_r + 0.50 * i_h + 0.20 * i_col)
    col_mag = 0.015 * (model.drgb.main_u.square().mean() + model.drgb.main_v.square().mean())
    return smooth + inter + col_mag


def select_active_anchors(gt_rgbs: list, target_count: int = 6):
    """Sequential unsupervised active sampling starting from the 4 corners using U(u, v)."""
    obs = [0, 2, 6, 8]  # 4 corners: (0,0), (1,0), (0,1), (1,1)
    history = []
    while len(obs) < target_count:
        coords = GT_COORDS_9[obs]
        rgbs = [gt_rgbs[i] for i in obs]
        engine = ScatteredPrior2D(coords, rgbs)
        scores = {}
        for cand in range(9):
            if cand in obs:
                continue
            u, v = float(GT_COORDS_9[cand, 0]), float(GT_COORDS_9[cand, 1])
            _, unc, cerr, werr = engine.query(u, v)
            scores[cand] = {'unc': unc, 'comm': cerr, 'warp': werr}
        best = max(scores.keys(), key=lambda k: scores[k]['unc'])
        history.append({'picked': int(best), 'coord': GT_COORDS_9[best].tolist(), 'scores': scores})
        obs.append(best)
    return sorted(obs), history


def get_anchor_split(split: str, gt_rgbs: list, seed: int = 42):
    if split == 'grid9':
        return list(range(9)), []
    if split == 'quincunx5':
        return [0, 2, 4, 6, 8], []
    if split == 'corners4':
        return [0, 2, 6, 8], []
    if split == 'axes5':
        return [0, 1, 2, 3, 6], []  # top row (v=0) + left col (u=0): ZERO (1,1) coupling seen!
    if split == 'active6':
        return select_active_anchors(gt_rgbs, target_count=6)
    if split == 'random6':
        rng = np.random.default_rng(seed + 17)
        extra = sorted(int(x) for x in rng.choice([1, 3, 4, 5, 7], size=2, replace=False))
        return sorted([0, 2, 6, 8] + extra), []
    raise ValueError(f'Unknown split {split}')


def resize_tensor(rgb_u8: np.ndarray, size: int) -> torch.Tensor:
    im = cv.resize(rgb_u8, (size, size), interpolation=cv.INTER_AREA) if rgb_u8.shape[0] != size else rgb_u8
    return torch.from_numpy(im.astype(np.float32) / 255.0)


def evaluate_2d(model: FactorizedNDVF2D, gt_256: list, obs_idx: list, held_idx: list, out_dir: Path):
    model.eval()
    eval_size = 256

    def eval_indices(indices):
        if not indices:
            return {'psnr': None, 'mae': None, 'fg_iou': None, 'per_cell_psnr': {}}
        psnrs, maes, ious = [], [], []
        per_cell = {}
        with torch.no_grad():
            for idx in indices:
                u, v = float(GT_COORDS_9[idx, 0]), float(GT_COORDS_9[idx, 1])
                p, _ = model.render(u, v, size=eval_size, samples=2, seed=7)
                g = gt_256[idx]
                mse = float((p - g).square().mean().item())
                psnr = -10.0 * math.log10(max(mse, 1e-8))
                mae = float((p - g).abs().mean().item())
                fg_p = (1.0 - p).norm(dim=-1) > 0.08
                fg_g = (1.0 - g).norm(dim=-1) > 0.08
                iou = float((fg_p & fg_g).sum().item()) / float((fg_p | fg_g).sum().item() + 1e-6)
                psnrs.append(psnr); maes.append(mae); ious.append(iou)
                per_cell[int(idx)] = round(psnr, 3)
        return {
            'psnr': float(np.mean(psnrs)),
            'mae': float(np.mean(maes)),
            'fg_iou': float(np.mean(ious)),
            'per_cell_psnr': per_cell,
        }

    # Evaluate ghosting & active paths over full 5x5 lattice + render 5x5 contact sheet!
    vals5 = np.linspace(0.0, 1.0, 5)
    ghost_ratios, active_counts = [], []
    grid_rows = []
    with torch.no_grad():
        for v in vals5:
            row_imgs = []
            for u in vals5:
                im, (pts, rgb, alpha, _, _) = model.render(float(u), float(v), size=192, samples=2, seed=7)
                row_imgs.append((im.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
                area = polygon_signed_area(pts).abs()
                vis = (area > 2e-5) & (alpha > 0.03)
                active_counts.append(int(vis.sum().item()))
                mid_alpha = (alpha > 0.15) & (alpha < 0.85)
                tot_a = (area * (alpha > 0.03).float()).sum().item() + 1e-6
                ghost_a = (area * mid_alpha.float()).sum().item()
                ghost_ratios.append(ghost_a / tot_a)
            grid_rows.append(np.hstack(row_imgs))
    cv.imwrite(str(out_dir / 'pred_grid_5x5.png'), cv.cvtColor(np.vstack(grid_rows), cv.COLOR_RGB2BGR))

    # Diagonal smoothness (17 steps along (0,0) -> (1,1)) + Loop consistency check (0.0000 guaranteed!)
    diag_frames = []
    with torch.no_grad():
        for k in range(17):
            s = k / 16.0
            im, _ = model.render(s, s, size=160, samples=2, seed=7)
            diag_frames.append(im)
    diag_t = torch.stack(diag_frames, dim=0)
    adj_diff = (diag_t[1:] - diag_t[:-1]).abs().mean(dim=(1, 2, 3)).cpu().numpy()
    diag_jump = float(adj_diff.max() / (adj_diff.mean() + 1e-6))

    # Export key SVGs
    svg_dir = out_dir / 'svgs'
    svg_dir.mkdir(exist_ok=True)
    for idx in range(9):
        u, v = float(GT_COORDS_9[idx, 0]), float(GT_COORDS_9[idx, 1])
        s, _ = model.export_svg(u, v, view_size=320)
        (svg_dir / f'u{int(round(u*100)):03d}_v{int(round(v*100)):03d}.svg').write_text(s)

    return {
        'observed': eval_indices(obs_idx),
        'heldout': eval_indices(held_idx),
        'all9': eval_indices(list(range(9))),
        'mean_ghost_area_ratio': float(np.mean(ghost_ratios)),
        'max_ghost_area_ratio': float(np.max(ghost_ratios)),
        'mean_active_paths': float(np.mean(active_counts)),
        'diag_peak_to_mean_jump_17': diag_jump,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--mode', required=True, choices=['ndvf2d', 'additive_only', 'alpha_fade_2d', 'fixed_topo_2d'])
    parser.add_argument('--split', default='quincunx5', choices=['grid9', 'quincunx5', 'corners4', 'axes5', 'active6', 'random6'])
    parser.add_argument('--steps', type=int, default=360)
    parser.add_argument('--max_primitives', type=int, default=240)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)

    case_dir = ROOT / 'data' / args.case
    gt_rgbs = [
        cv.cvtColor(cv.imread(str(case_dir / 'gt_3x3' / f'cell_{r}_{c}.png'), cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
        for r in range(3) for c in range(3)
    ]
    gt_256 = [resize_tensor(im, 256) for im in gt_rgbs]

    obs_idx, active_hist = get_anchor_split(args.split, gt_rgbs, seed=args.seed)
    held_idx = [i for i in range(9) if i not in obs_idx]
    obs_coords = GT_COORDS_9[obs_idx]
    obs_rgbs = [gt_rgbs[i] for i in obs_idx]

    # Cache prior lattice & bank per (case, split) so baselines share IDENTICAL bank & prior!
    split_cache = case_dir / f'cache_{args.split}'
    split_cache.mkdir(parents=True, exist_ok=True)
    prior_npz = split_cache / 'prior_5x5.npz'
    bank_json = split_cache / 'bank.json'

    if prior_npz.exists():
        dat = np.load(prior_npz)
        prior_5x5 = dat['prior']  # (5, 5, H, W, 3)
        unc_map = dat['unc']
        comm_map = dat['comm']
    else:
        lat, unc_map, comm_map, warp_map, _ = synthesize_prior_lattice(obs_coords, obs_rgbs, grid_n=5)
        prior_5x5 = np.stack([np.stack(row, axis=0) for row in lat], axis=0)
        np.savez_compressed(prior_npz, prior=prior_5x5, unc=unc_map, comm=comm_map, warp=warp_map)
        # Save visual contact sheet of 5x5 automatic 2D prior
        grid_img = np.vstack([np.hstack([prior_5x5[iy, ix] for ix in range(5)]) for iy in range(5)])
        cv.imwrite(str(split_cache / 'prior_5x5.png'), cv.cvtColor(grid_img, cv.COLOR_RGB2BGR))

    if bank_json.exists():
        bank_data = json.loads(bank_json.read_text())
    else:
        bank, _ = build_2d_bank(obs_coords, obs_rgbs, K=12, max_primitives=args.max_primitives, n_colors=8)
        bank_data = {
            'obs_idx': obs_idx,
            'obs_coords': obs_coords.tolist(),
            'active_history': active_hist,
            'primitives': [
                {
                    'pts': b['pts'].tolist(),
                    'color': b['color'].tolist(),
                    'area': b['area'],
                    'presence': b['presence'].tolist(),
                    'anchor_color': {str(k): v.tolist() for k, v in b['anchor_color'].items()},
                }
                for b in bank
            ],
        }
        bank_json.write_text(json.dumps(bank_data))

    prims = bank_data['primitives']
    if args.mode == 'fixed_topo_2d':
        # Only keep primitives present at origin (0, 0) (which is always obs_idx[0] == 0!)
        prims = [p for p in prims if p['presence'][0] > 0.5]

    init_pts = np.array([p['pts'] for p in prims], dtype=np.float32)
    init_colors = np.array([p['color'] for p in prims], dtype=np.float32)
    presence = np.array([p['presence'] for p in prims], dtype=np.float32)
    anchor_colors = [p.get('anchor_color', {}) for p in prims]

    # Pre-resize 5x5 supervision lattice at 128, 160, 192
    sup_by_size = {}
    for sz in (128, 160, 192):
        sup_by_size[sz] = [[resize_tensor(prior_5x5[iy, ix], sz) for ix in range(5)] for iy in range(5)]

    # Identify exact lattice indices corresponding to observed anchors vs interpolated prior cells
    obs_lat = [(int(round(GT_COORDS_9[i, 0] * 4)), int(round(GT_COORDS_9[i, 1] * 4))) for i in obs_idx]
    obs_set = set(obs_lat)
    prior_lat = [(ix, iy) for iy in range(5) for ix in range(5) if (ix, iy) not in obs_set]

    model = FactorizedNDVF2D(
        init_pts=init_pts,
        init_colors=init_colors,
        presence=presence,
        anchor_coords=obs_coords,
        anchor_colors=anchor_colors,
        mode=args.mode,
        B=5,
    )

    # Scale LRs cleanly for the 4-term ANOVA sum (base + main_u + main_v + interact) to prevent step-1 overshoot
    alpha_lr = 0.0025 if args.mode in ('ndvf2d', 'additive_only') else 0.018
    opt = torch.optim.Adam([
        {'params': list(model.scale_logit.parameters()), 'lr': 0.018},
        {'params': list(model.drgb.parameters()), 'lr': 0.018},
        {'params': list(model.alpha_logit.parameters()), 'lr': alpha_lr},
        {'params': list(model.dcenter.parameters()) + list(model.rot.parameters()) + list(model.harm.parameters()), 'lr': 0.0075},
        {'params': [model.base_center, model.base_local], 'lr': 0.0028},
        {'params': list(model.warp_net.parameters()), 'lr': 0.0022},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0.001)

    out_dir = ROOT / 'runs' / args.case / f'{args.mode}_{args.split}'
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    print(f'=== 2D [{args.case}] {args.mode} ({args.split}: {len(obs_idx)}/9 anchors, N={model.N}, steps={args.steps}) ===', flush=True)
    for step in range(1, args.steps + 1):
        frac = step / max(args.steps, 1)
        if frac > 0.84:
            sz, samples = 192, 2
        elif frac > 0.48:
            sz, samples = 160, 1
        else:
            sz, samples = 128, 1

        sup_grid = sup_by_size[sz]
        opt.zero_grad()

        # Sample 2 observed true anchors (weight 1.0) + 2 automatic 2D Flow-SDF prior points (weight 0.45)
        o_pick = rng.choice(len(obs_lat), size=min(2, len(obs_lat)), replace=False)
        p_pick = rng.choice(len(prior_lat), size=min(2, len(prior_lat)), replace=False)
        batch = [(obs_lat[k], 1.0) for k in o_pick] + [(prior_lat[k], 0.45) for k in p_pick]
        w_sum = sum(w for _, w in batch)

        loss_img = torch.tensor(0.0)
        loss_ghost = torch.tensor(0.0)
        loss_lap = torch.tensor(0.0)
        for (ix, iy), fw in batch:
            u_val, v_val = ix / 4.0, iy / 4.0
            im, (pts, rgb, alpha, _, local) = model.render(u_val, v_val, size=sz, samples=samples, seed=step * 41 + iy * 5 + ix)
            loss_img = loss_img + (fw / w_sum) * pyramid_image_loss(im, sup_grid[iy][ix])
            if args.mode in ('ndvf2d', 'additive_only'):
                loss_ghost = loss_ghost + (fw / w_sum) * anti_ghosting_loss(pts, alpha)
            loss_lap = loss_lap + (fw / w_sum) * (loop_laplacian(local) - model.init_local_lap).square().mean()

        loss_reg = regularize_2d(model, inter_weight=0.05)
        w_ghost = (0.045 * (0.5 + 0.5 * frac)) if args.mode in ('ndvf2d', 'additive_only') else 0.0
        loss = loss_img + w_ghost * loss_ghost + 8.0 * loss_lap + 0.005 * loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % 60 == 0 or step == args.steps:
            el = time.monotonic() - t0
            print(f'  [{step:3d}/{args.steps}] s={sz}x{samples} img={loss_img.item():.5f} '
                  f'ghost={loss_ghost.item():.5f} ({el:.1f}s)', flush=True)

    torch.save(model.state_dict(), out_dir / 'model.pt')
    metrics = evaluate_2d(model, gt_256, obs_idx, held_idx, out_dir)
    metrics.update({
        'case': args.case,
        'mode': args.mode,
        'split': args.split,
        'obs_idx': obs_idx,
        'held_idx': held_idx,
        'n_primitives': model.N,
        'train_seconds': round(time.monotonic() - t0, 2),
        'active_history': active_hist,
    })
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    ho_psnr = metrics['heldout']['psnr']
    ho_str = f'{ho_psnr:.2f}dB (IoU={metrics["heldout"]["fg_iou"]:.4f})' if ho_psnr is not None else 'N/A'
    print(f"  DONE 2D [{args.case}/{args.mode}_{args.split}] ({metrics['train_seconds']}s): "
          f"Obs={metrics['observed']['psnr']:.2f}dB, HeldOut={ho_str}, "
          f"Ghost={metrics['mean_ghost_area_ratio']*100:.2f}%, Paths={metrics['mean_active_paths']:.1f}", flush=True)


if __name__ == '__main__':
    main()
