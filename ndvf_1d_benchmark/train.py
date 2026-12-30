"""Unified training & evaluation script across all 1D benchmark cases (tree, orchid, balloon)."""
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

from model import NeuralDynamicVectorField, polygon_signed_area, loop_laplacian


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
    return 0.35 * l1 + 1.0 * l2 + 0.45 * l2_2x + 0.25 * l2_4x + 0.12 * l2_8x + 0.11 * edge_l1


def differential_contour_loss(local: torch.Tensor, init_local_lap: torch.Tensor) -> torch.Tensor:
    return (loop_laplacian(local) - init_local_lap).square().mean()


def anti_ghosting_loss(pts: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    area = polygon_signed_area(pts).abs().clamp(max=0.25)
    return (alpha * (1.0 - alpha) * torch.sqrt(area + 1e-6)).mean()


def knot_regularization(model: NeuralDynamicVectorField, sparse: bool) -> torch.Tensor:
    def d2(x):
        if x.shape[1] < 3:
            return torch.tensor(0.0, device=x.device)
        return (x[:, :-2] + x[:, 2:] - 2.0 * x[:, 1:-1]).square().mean()

    def d1(x):
        if x.shape[1] < 2:
            return torch.tensor(0.0, device=x.device)
        return (x[:, 1:] - x[:, :-1]).square().mean()

    reg = (
        2.5 * d2(model.knot_dcenter)
        + 0.35 * d1(model.knot_dcenter)
        + 0.06 * d2(model.knot_scale_logit)
        + 0.12 * d2(model.knot_rot)
        + 0.45 * d2(model.knot_harm)
        + 0.10 * d2(model.knot_drgb)
        + 0.02 * model.knot_drgb.square().mean()
    )
    if sparse:
        # Elastic rest-state anchor prevents unsupervised shapes from drifting off-manifold in sparse gaps
        reg = reg + 0.30 * model.knot_dcenter.square().mean() + 0.08 * model.knot_harm.square().mean()
        if hasattr(model, 'init_scale_logit'):
            reg = reg + 0.008 * (model.knot_scale_logit - model.init_scale_logit).square().mean()
    return reg


def evaluate_and_export(model: NeuralDynamicVectorField, ref_256: torch.Tensor, train_idx, test_idx, out_dir: Path):
    model.eval()
    eval_size = ref_256.shape[1]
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
            g = ref_256[idx]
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

    dense_frames = []
    with torch.no_grad():
        for k in range(41):
            im, _ = model.render(k / 40.0, size=192, samples=2, seed=7)
            dense_frames.append(im)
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
    }

    imgs_u8 = [(preds_t[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(21)]
    rows = [np.hstack(imgs_u8[r * 7:(r + 1) * 7]) for r in range(3)]
    cv.imwrite(str(out_dir / 'pred_contact_21.png'), cv.cvtColor(np.vstack(rows), cv.COLOR_RGB2BGR))

    svg_dir = out_dir / 'svgs'
    svg_dir.mkdir(exist_ok=True)
    for t in [0.0, 0.25, 0.45, 0.75, 1.0]:
        s, _ = model.export_svg(t, view_size=320)
        (svg_dir / f't{int(round(t * 100)):03d}.svg').write_text(s)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    parser.add_argument('--mode', required=True, choices=['ndvf', 'alpha_fade', 'fixed_topo'])
    parser.add_argument('--split', default='even11', choices=['even11', 'sparse5', 'sparse5_prior'])
    parser.add_argument('--steps', type=int, default=320)
    parser.add_argument('--batch_frames', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)

    root = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark')
    case_dir = root / 'data' / args.case
    bank = json.loads((case_dir / 'init_bank.json').read_text())

    if args.mode == 'fixed_topo':
        prims = [p for p in bank['primitives'] if p['presence'][0] > 0.5]
    else:
        prims = bank['primitives']

    init_pts = np.array([p['pts'] for p in prims], dtype=np.float32)
    init_colors = np.array([p['color'] for p in prims], dtype=np.float32)
    presence = np.array([p['presence'] for p in prims], dtype=np.float32)
    kf_colors = [p.get('kf_color', {}) for p in prims]
    key_ts = np.array(bank['key_ts'], dtype=np.float32)

    sparse = (args.split == 'sparse5')
    use_prior = (args.split == 'sparse5_prior')
    if sparse:
        train_idx = [0, 5, 10, 15, 20]
        test_idx = [i for i in range(21) if i not in train_idx]
        n_knots = 5
    elif use_prior:
        train_idx = [0, 5, 10, 15, 20]
        test_idx = [i for i in range(21) if i not in train_idx]
        n_knots = 9
    else:
        train_idx = list(range(0, 21, 2))
        test_idx = list(range(1, 21, 2))
        n_knots = 9

    out_dir = root / 'runs' / args.case / f'{args.mode}_{args.split}'
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_128 = load_ref_frames(case_dir / 'ref_frames', 128)
    ref_160 = load_ref_frames(case_dir / 'ref_frames', 160)
    ref_192 = load_ref_frames(case_dir / 'ref_frames', 192)
    ref_256 = load_ref_frames(case_dir / 'ref_frames', 256)

    if use_prior:
        # Automatic intermediate prior computed ONLY from the 5 keyframes (never peeks at held-out GT!)
        sup_128 = load_ref_frames(case_dir / 'prior_frames_5kf', 128)
        sup_160 = load_ref_frames(case_dir / 'prior_frames_5kf', 160)
        sup_192 = load_ref_frames(case_dir / 'prior_frames_5kf', 192)
    else:
        sup_128, sup_160, sup_192 = ref_128, ref_160, ref_192

    model = NeuralDynamicVectorField(
        init_pts=init_pts,
        init_colors=init_colors,
        presence=presence,
        key_ts=key_ts,
        kf_colors=kf_colors,
        mode=args.mode,
        n_knots=n_knots,
    )

    alpha_lr = 0.006 if args.mode == 'ndvf' else 0.045
    opt = torch.optim.Adam([
        {'params': [model.knot_scale_logit], 'lr': 0.055},
        {'params': [model.knot_drgb], 'lr': 0.045},
        {'params': [model.knot_alpha_logit], 'lr': alpha_lr},
        {'params': [model.knot_dcenter, model.knot_rot, model.knot_harm], 'lr': 0.016},
        {'params': [model.base_center, model.base_local], 'lr': 0.0032},
        {'params': list(model.warp_net.parameters()), 'lr': 0.003},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=0.002)

    t0 = time.monotonic()
    print(f'=== [{args.case}] {args.mode} ({args.split}, N={model.N}, B={n_knots}, steps={args.steps}) ===', flush=True)
    for step in range(1, args.steps + 1):
        frac = step / max(args.steps, 1)
        if frac > 0.78:
            size, sup_cur, samples = 192, sup_192, 2
        elif frac > 0.45:
            size, sup_cur, samples = 160, sup_160, 1
        else:
            size, sup_cur, samples = 128, sup_128, 1

        opt.zero_grad()
        if use_prior:
            # Always sample 2 true observed keyframes (weight 1.0) + 2 auto Flow+SDF prior frames (weight 0.55)
            kf_pick = rng.choice(train_idx, size=2, replace=False)
            pr_pick = rng.choice(test_idx, size=2, replace=False)
            chosen_pairs = [(int(i), 1.0) for i in kf_pick] + [(int(i), 0.55) for i in pr_pick]
        else:
            chosen = rng.choice(train_idx, size=min(args.batch_frames, len(train_idx)), replace=False)
            chosen_pairs = [(int(i), 1.0) for i in chosen]

        w_sum = sum(w for _, w in chosen_pairs)
        loss_img = torch.tensor(0.0)
        loss_ghost = torch.tensor(0.0)
        loss_lap = torch.tensor(0.0)
        for idx, fw in chosen_pairs:
            t_val = idx / 20.0
            im, (pts, rgb, alpha, scale, local) = model.render(t_val, size=size, samples=samples, seed=step * 37 + idx)
            loss_img = loss_img + (fw / w_sum) * pyramid_image_loss(im, sup_cur[idx])
            if args.mode == 'ndvf':
                loss_ghost = loss_ghost + (fw / w_sum) * anti_ghosting_loss(pts, alpha)
            loss_lap = loss_lap + (fw / w_sum) * differential_contour_loss(local, model.init_local_lap)

        loss_reg = knot_regularization(model, sparse=sparse)
        w_ghost = (0.045 * (0.5 + 0.5 * frac)) if args.mode == 'ndvf' else 0.0
        loss = loss_img + w_ghost * loss_ghost + 8.0 * loss_lap + 0.005 * loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % 40 == 0 or step == args.steps:
            el = time.monotonic() - t0
            print(f'  [{step:3d}/{args.steps}] s={size}x{samples} img={loss_img.item():.5f} '
                  f'ghost={loss_ghost.item():.5f} ({el:.1f}s)', flush=True)

    torch.save(model.state_dict(), out_dir / 'model.pt')
    metrics = evaluate_and_export(model, ref_256, train_idx, test_idx, out_dir)
    metrics.update({
        'case': args.case,
        'mode': args.mode,
        'split': args.split,
        'n_primitives': model.N,
        'n_knots': n_knots,
        'train_seconds': round(time.monotonic() - t0, 2),
    })
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(f"  DONE [{args.case}/{args.mode}_{args.split}] ({metrics['train_seconds']}s): "
          f"Train={metrics['train']['psnr']:.2f}dB, HeldOut={metrics['heldout']['psnr']:.2f}dB "
          f"(IoU={metrics['heldout']['fg_iou']:.4f}), Ghost={metrics['mean_ghost_area_ratio']*100:.2f}%, "
          f"Paths={metrics['mean_active_paths']:.1f}", flush=True)


if __name__ == '__main__':
    main()
