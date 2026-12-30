"""Train and evaluate Neural Dynamic Vector Field (NDVF) and baselines on the tree case."""
import argparse
import json
import math
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ndvf_model import NeuralDynamicVectorField, polygon_signed_area, loop_laplacian


def load_ref_frames(ref_dir: Path, size: int):
    imgs = []
    for i in range(21):
        bgr = cv.imread(str(ref_dir / f'frame_{i:02d}.png'), cv.IMREAD_COLOR)
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        if rgb.shape[0] != size:
            rgb = cv.resize(rgb, (size, size), interpolation=cv.INTER_AREA)
        imgs.append(torch.from_numpy(rgb.astype(np.float32) / 255.0))
    return torch.stack(imgs, dim=0)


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
    return 0.35 * l1 + 1.0 * l2 + 0.45 * l2_2x + 0.25 * l2_4x + 0.12 * l2_8x + 0.08 * edge_l1


def differential_contour_loss(local: torch.Tensor, init_local_lap: torch.Tensor) -> torch.Tensor:
    """Differential-coordinate (Laplacian deformation) energy: zero shrinkage, prevents kinks."""
    lap = loop_laplacian(local)
    return (lap - init_local_lap).square().mean()


def anti_ghosting_loss(pts: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Area-weighted penalty on mid-range opacity alpha*(1-alpha)."""
    area = polygon_signed_area(pts).abs().clamp(max=0.25)
    return (alpha * (1.0 - alpha) * torch.sqrt(area + 1e-6)).mean()


def knot_smoothness_loss(model: NeuralDynamicVectorField) -> torch.Tensor:
    """Second-difference smoothness directly on temporal B-spline knots (fast, exact, global!)."""
    def d2(x):
        return (x[:, :-2] + x[:, 2:] - 2.0 * x[:, 1:-1]).square().mean()
    def d1(x):
        return (x[:, 1:] - x[:, :-1]).square().mean()
    return (
        2.0 * d2(model.knot_dcenter)
        + 0.25 * d1(model.knot_dcenter)
        + 0.04 * d2(model.knot_scale_logit)
        + 0.10 * d2(model.knot_rot)
        + 0.40 * d2(model.knot_harm)
        + 0.03 * d2(model.knot_rgb_logit)
        + 0.02 * d2(model.knot_alpha_logit)
    )


def compute_metrics(model: NeuralDynamicVectorField, ref_imgs_256: torch.Tensor, train_idx, test_idx, out_dir: Path):
    model.eval()
    eval_size = ref_imgs_256.shape[1]
    preds = []
    ghost_ratios = []
    active_counts = []

    with torch.no_grad():
        for i in range(21):
            t = i / 20.0
            im, (pts, rgb, alpha, scale, _) = model.render(t, size=eval_size, samples=2, seed=7)
            preds.append(im)
            area = polygon_signed_area(pts).abs()
            vis = (area > 2e-5) & (alpha > 0.03)
            active_counts.append(int(vis.sum().item()))
            mid_alpha = (alpha > 0.15) & (alpha < 0.85)
            tot_a = (area * (alpha > 0.03).float()).sum().item() + 1e-6
            ghost_a = (area * mid_alpha.float()).sum().item()
            ghost_ratios.append(ghost_a / tot_a)

    preds_t = torch.stack(preds, dim=0)

    def eval_subset(indices):
        psnrs, maes, ious = [], [], []
        for idx in indices:
            p = preds_t[idx]
            g = ref_imgs_256[idx]
            mse = float((p - g).square().mean().item())
            psnr = -10.0 * math.log10(max(mse, 1e-8))
            mae = float((p - g).abs().mean().item())
            fg_p = (1.0 - p).norm(dim=-1) > 0.08
            fg_g = (1.0 - g).norm(dim=-1) > 0.08
            inter = float((fg_p & fg_g).sum().item())
            union = float((fg_p | fg_g).sum().item()) + 1e-6
            psnrs.append(psnr)
            maes.append(mae)
            ious.append(inter / union)
        return {
            'psnr': float(np.mean(psnrs)),
            'mae': float(np.mean(maes)),
            'fg_iou': float(np.mean(ious)),
            'per_frame_psnr': {int(k): round(v, 3) for k, v in zip(indices, psnrs)},
        }

    # Dense 41-step smoothness + GIF export
    dense_frames = []
    gif_frames = []
    with torch.no_grad():
        for k in range(41):
            t = k / 40.0
            im, _ = model.render(t, size=256, samples=2, seed=7)
            dense_frames.append(im)
            arr = (im.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            gif_frames.append(Image.fromarray(arr))
    dense_t = torch.stack(dense_frames, dim=0)
    adj_diff = (dense_t[1:] - dense_t[:-1]).abs().mean(dim=(1, 2, 3)).cpu().numpy()
    peak_to_mean = float(adj_diff.max() / (adj_diff.mean() + 1e-6))

    metrics = {
        'train': eval_subset(train_idx),
        'heldout': eval_subset(test_idx),
        'all21': eval_subset(list(range(21))),
        'mean_ghost_area_ratio': float(np.mean(ghost_ratios)),
        'max_ghost_area_ratio': float(np.max(ghost_ratios)),
        'mean_active_paths': float(np.mean(active_counts)),
        'peak_to_mean_jump_41': peak_to_mean,
        'mean_adj_diff_41': float(adj_diff.mean()),
    }

    # Save 3x7 contact sheet
    imgs_u8 = [(preds_t[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(21)]
    rows = [np.hstack(imgs_u8[r * 7:(r + 1) * 7]) for r in range(3)]
    cv.imwrite(str(out_dir / 'pred_contact_21.png'), cv.cvtColor(np.vstack(rows), cv.COLOR_RGB2BGR))

    # Save continuous ping-pong GIF
    pingpong = gif_frames + gif_frames[-2:0:-1]
    pingpong[0].save(
        out_dir / 'continuous.gif',
        save_all=True,
        append_images=pingpong[1:],
        duration=55,
        loop=0,
        optimize=False,
    )

    # Export native editable SVG files
    svg_dir = out_dir / 'svgs'
    svg_dir.mkdir(exist_ok=True)
    svg_stats = {}
    for t in [0.0, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 1.0]:
        svg_str, n_act = model.export_svg(t, view_size=320)
        fname = f'tree_t{int(round(t * 100)):03d}.svg'
        (svg_dir / fname).write_text(svg_str)
        svg_stats[fname] = {'active_paths': n_act, 'bytes': len(svg_str.encode('utf-8'))}
    metrics['exported_svgs'] = svg_stats

    return metrics, preds_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['ndvf', 'alpha_fade', 'fixed_topo'], default='ndvf')
    parser.add_argument('--split', choices=['even11', 'sparse5'], default='even11')
    parser.add_argument('--stage1_steps', type=int, default=110)
    parser.add_argument('--stage2_steps', type=int, default=320)
    parser.add_argument('--batch_frames', type=int, default=4)
    parser.add_argument('--no_depth_learn', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tag', type=str, default='')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)

    root = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/tree_continuous_svg_exp')
    bank = json.loads((root / 'init_bank.json').read_text())

    if args.mode == 'fixed_topo':
        prims = [p for p in bank['primitives'] if p['presence'][0] > 0.5]
        print(f'[fixed_topo] using {len(prims)} source-only primitives from t=0')
    else:
        prims = bank['primitives']
        print(f'[{args.mode}] using {len(prims)} unified bank primitives')

    init_pts = np.array([p['pts'] for p in prims], dtype=np.float32)
    init_colors = np.array([p['color'] for p in prims], dtype=np.float32)
    presence = np.array([p['presence'] for p in prims], dtype=np.float32)
    kf_colors = [p.get('kf_color', {}) for p in prims]
    key_ts = np.array(bank['key_ts'], dtype=np.float32)

    if args.split == 'even11':
        train_idx = list(range(0, 21, 2))
        test_idx = list(range(1, 21, 2))
    else:
        train_idx = [0, 5, 10, 15, 20]
        test_idx = [i for i in range(21) if i not in train_idx]

    run_name = args.tag if args.tag else f'{args.mode}_{args.split}'
    out_dir = root / 'runs' / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_128 = load_ref_frames(root / 'ref_frames', 128)
    ref_160 = load_ref_frames(root / 'ref_frames', 160)
    ref_192 = load_ref_frames(root / 'ref_frames', 192)
    ref_256 = load_ref_frames(root / 'ref_frames', 256)

    model = NeuralDynamicVectorField(
        init_pts=init_pts,
        init_colors=init_colors,
        presence=presence,
        key_ts=key_ts,
        kf_colors=kf_colors,
        mode=args.mode,
        n_layers=4,
        n_knots=9,
    )

    t_start = time.monotonic()
    log = []

    # ---------------- STAGE 1: Differentiable Multi-Layer Depth Discovery ----------------
    if args.mode == 'ndvf' and (not args.no_depth_learn) and args.stage1_steps > 0:
        opt1 = torch.optim.Adam([
            {'params': [model.depth_logits], 'lr': 0.14},
            {'params': [model.knot_scale_logit, model.knot_rgb_logit], 'lr': 0.05},
            {'params': [model.knot_alpha_logit], 'lr': 0.01},
            {'params': [model.knot_dcenter, model.knot_rot, model.knot_harm], 'lr': 0.012},
            {'params': [model.base_center, model.base_local], 'lr': 0.0025},
            {'params': list(model.warp_net.parameters()), 'lr': 0.003},
        ])
        print(f'=== Stage 1: Differentiable Depth Discovery ({args.stage1_steps} steps) ===')
        for step in range(1, args.stage1_steps + 1):
            frac = step / max(args.stage1_steps, 1)
            tau = 0.85 * (0.10 ** frac)
            opt1.zero_grad()

            chosen = rng.choice(train_idx, size=min(args.batch_frames, len(train_idx)), replace=False)
            loss_img = torch.tensor(0.0)
            loss_ghost = torch.tensor(0.0)
            loss_lap = torch.tensor(0.0)
            for idx in chosen:
                t_val = idx / 20.0
                im, (pts, rgb, alpha, scale, local) = model.render(t_val, size=128, samples=1, seed=step * 31 + int(idx), tau=tau)
                loss_img = loss_img + pyramid_image_loss(im, ref_128[idx]) / len(chosen)
                loss_ghost = loss_ghost + anti_ghosting_loss(pts, alpha) / len(chosen)
                loss_lap = loss_lap + differential_contour_loss(local, model.init_local_lap) / len(chosen)

            pi = F.softmax(model.depth_logits / tau, dim=-1)
            loss_ent = -(pi * torch.log(pi.clamp(min=1e-6))).sum(dim=-1).mean()
            loss_temp = knot_smoothness_loss(model)

            loss = loss_img + 0.025 * loss_ghost + 8.0 * loss_lap + 0.005 * loss_temp + (0.004 * frac) * loss_ent
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt1.step()

            if step == 1 or step % 20 == 0 or step == args.stage1_steps:
                el = time.monotonic() - t_start
                print(f'[S1 {step:3d}/{args.stage1_steps}] img={loss_img.item():.5f} ghost={loss_ghost.item():.5f} '
                      f'ent={loss_ent.item():.3f} tau={tau:.2f} ({el:.1f}s)', flush=True)
                log.append({'stage': 1, 'step': step, 'img': float(loss_img.item()), 'ghost': float(loss_ghost.item()), 'elapsed': el})

        learned_layers = model.harden_depth_order()
        counts = [int((learned_layers == l).sum()) for l in range(model.L)]
        print(f'Hardened learned depth strata counts (back->front): {counts}', flush=True)
    else:
        model.use_hard_order = True

    # ---------------- STAGE 2: Exact Single-Pass SVG Refinement ----------------
    alpha_lr = 0.008 if args.mode == 'ndvf' else 0.045
    opt2 = torch.optim.Adam([
        {'params': [model.knot_scale_logit, model.knot_rgb_logit], 'lr': 0.055},
        {'params': [model.knot_alpha_logit], 'lr': alpha_lr},
        {'params': [model.knot_dcenter, model.knot_rot, model.knot_harm], 'lr': 0.018},
        {'params': [model.base_center, model.base_local], 'lr': 0.0035},
        {'params': list(model.warp_net.parameters()), 'lr': 0.003},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_steps, eta_min=0.002)

    print(f'=== Stage 2: Exact Single-Pass DiffVG Optimization ({args.stage2_steps} steps) ===')
    for step in range(1, args.stage2_steps + 1):
        frac = step / max(args.stage2_steps, 1)
        if frac > 0.78:
            size, ref_cur, samples = 192, ref_192, 2
        elif frac > 0.45:
            size, ref_cur, samples = 160, ref_160, 1
        else:
            size, ref_cur, samples = 128, ref_128, 1

        opt2.zero_grad()
        chosen = rng.choice(train_idx, size=min(args.batch_frames, len(train_idx)), replace=False)
        loss_img = torch.tensor(0.0)
        loss_ghost = torch.tensor(0.0)
        loss_lap = torch.tensor(0.0)
        for idx in chosen:
            t_val = idx / 20.0
            im, (pts, rgb, alpha, scale, local) = model.render(t_val, size=size, samples=samples, seed=1000 + step * 37 + int(idx))
            loss_img = loss_img + pyramid_image_loss(im, ref_cur[idx]) / len(chosen)
            if args.mode == 'ndvf':
                loss_ghost = loss_ghost + anti_ghosting_loss(pts, alpha) / len(chosen)
            loss_lap = loss_lap + differential_contour_loss(local, model.init_local_lap) / len(chosen)

        loss_temp = knot_smoothness_loss(model)
        w_ghost = (0.045 * (0.5 + 0.5 * frac)) if args.mode == 'ndvf' else 0.0
        loss = loss_img + w_ghost * loss_ghost + 8.0 * loss_lap + 0.005 * loss_temp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt2.step()
        sched.step()

        if step == 1 or step % 25 == 0 or step == args.stage2_steps:
            el = time.monotonic() - t_start
            print(f'[S2 {step:3d}/{args.stage2_steps}] size={size} s={samples} img={loss_img.item():.5f} '
                  f'ghost={loss_ghost.item():.5f} temp={loss_temp.item():.5f} ({el:.1f}s)', flush=True)
            log.append({'stage': 2, 'step': step, 'img': float(loss_img.item()), 'ghost': float(loss_ghost.item()), 'elapsed': el})

    torch.save(model.state_dict(), out_dir / 'model.pt')
    metrics, _ = compute_metrics(model, ref_256, train_idx, test_idx, out_dir)
    metrics['mode'] = args.mode
    metrics['split'] = args.split
    metrics['train_seconds'] = round(time.monotonic() - t_start, 2)
    metrics['n_primitives'] = model.N
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    (out_dir / 'train_log.json').write_text(json.dumps(log, indent=2))

    print('\n=== EVALUATION SUMMARY ===')
    print(f"Mode={args.mode} Split={args.split} Time={metrics['train_seconds']}s")
    print(f"  Train   : PSNR={metrics['train']['psnr']:.2f} dB, MAE={metrics['train']['mae']:.4f}, IoU={metrics['train']['fg_iou']:.4f}")
    print(f"  Held-out: PSNR={metrics['heldout']['psnr']:.2f} dB, MAE={metrics['heldout']['mae']:.4f}, IoU={metrics['heldout']['fg_iou']:.4f}")
    print(f"  Ghosting: mean={metrics['mean_ghost_area_ratio']:.4f}, max={metrics['max_ghost_area_ratio']:.4f}")
    print(f"  Smooth  : peak/mean jump={metrics['peak_to_mean_jump_41']:.2f}, active paths={metrics['mean_active_paths']:.1f}")


if __name__ == '__main__':
    main()
