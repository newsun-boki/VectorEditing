"""Steps 3 & 4 of Closed-Loop Agentic Active Diffusion Refinement:
  1. Slice & geometrically align the 8 neighbor-conditioned diffusion anchors per case
     (lower-bulb width+baseline lock for potion; exact circular medallion lock for cottage).
  2. Run the Automated Identity & Monotonicity Verification Gate (logs exact PASS/REJECT scores).
  3. Insert PASS anchors into the scattered Delaunay set (9 -> 17 anchors on the 5x5 lattice),
     re-synthesize the remaining 8 low-uncertainty cells via local Delaunay Flow-SDF, and measure
     the exact Before vs After Uncertainty Drop.
  4. Train our flagship O(D*B) Linear-Factorized NDVF on the Agent-Refined 17-anchor set
     and compare head-to-head against the Coarse 9-Anchor model!
"""
import argparse
import json
import math
import time
from pathlib import Path
import cv2 as cv
import numpy as np
import torch

from prior_2d import synthesize_prior_lattice, fg_mask
from bank_2d import build_2d_bank
from model_2d import FactorizedNDVF2D, polygon_signed_area, loop_laplacian
from train_2d import pyramid_image_loss, anti_ghosting_loss, regularize_2d, resize_tensor

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
COORDS_5x5 = np.array([[c * 0.25, r * 0.25] for r in range(5) for c in range(5)], dtype=np.float32)


def find_2_spans(proj: np.ndarray, total_len: int):
    active = proj > 6
    spans = []
    in_seg = False
    start = 0
    for i in range(total_len):
        if active[i] and not in_seg:
            start = i; in_seg = True
        elif not active[i] and in_seg:
            if i - start > total_len * 0.06:
                spans.append((start, i))
            in_seg = False
    if in_seg and total_len - start > total_len * 0.06:
        spans.append((start, total_len))
    while len(spans) > 2:
        gaps = [spans[k + 1][0] - spans[k][1] for k in range(len(spans) - 1)]
        m = int(np.argmin(gaps))
        spans[m] = (spans[m][0], spans[m + 1][1])
        spans.pop(m + 1)
    assert len(spans) == 2, f'Expected 2 spans, got {len(spans)}: {spans}'
    return spans


def measure_potion_bulb(rgb: np.ndarray, bg_thresh: float = 12.0):
    """Measure the exact lower glass bulb horizontal span & bottom baseline (invariant to cork/plume!)."""
    fg = fg_mask(rgb, thresh=bg_thresh)
    ys, xs = np.where(fg > 0)
    y_bot = int(ys.max()) + 1
    # Scan the widest horizontal row in the bottom 120px (strictly inside the spherical bulb!)
    y_top_scan = max(int(ys.min()), y_bot - 150)
    best_w, best_cx = 0.0, float(xs.mean())
    for y in range(y_top_scan, y_bot):
        row_xs = np.where(fg[y] > 0)[0]
        if len(row_xs) > 10:
            w = float(row_xs.max() - row_xs.min() + 1)
            if w > best_w:
                best_w = w
                best_cx = 0.5 * float(row_xs.min() + row_xs.max())
    return best_w, best_cx, float(y_bot)


def align_2x2_sheet(sheet_path: Path, case: str, ref_anchor0: np.ndarray, bg_thresh: float = 12.0, size: int = 320, pad: int = 18):
    bgr = cv.imread(str(sheet_path), cv.IMREAD_COLOR)
    assert bgr is not None, f'Cannot read {sheet_path}'
    H, W = bgr.shape[:2]
    dist = np.linalg.norm(255.0 - bgr.astype(np.float32), axis=2)
    fg = (dist > bg_thresh).astype(np.uint8)
    fg = cv.morphologyEx(fg, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))

    r_spans = find_2_spans(fg.sum(axis=1), H)
    c_spans = find_2_spans(fg.sum(axis=0), W)

    # Reference bulb measurements for potion (exact pixel lock!)
    if case == 'potion':
        ref_bulb_w, ref_cx, ref_ybot = measure_potion_bulb(ref_anchor0, bg_thresh=10.0)
    else:
        ref_bulb_w, ref_cx, ref_ybot = 0.0, size * 0.5, size - pad

    aligned = []
    for r, (ry0, ry1) in enumerate(r_spans):
        for c, (cx0, cx1) in enumerate(c_spans):
            sub_fg = fg[ry0:ry1, cx0:cx1]
            ys, xs = np.where(sub_fg > 0)
            y0, y1 = ry0 + int(ys.min()), ry0 + int(ys.max()) + 1
            x0, x1 = cx0 + int(xs.min()), cx0 + int(xs.max()) + 1
            crop_bgr = bgr[y0:y1, x0:x1].copy()
            cdist = np.linalg.norm(255.0 - crop_bgr.astype(np.float32), axis=2)
            crop_bgr[cdist < bg_thresh] = 255

            if case == 'cottage':
                diam = int(round(size - 2 * pad))
                resized = cv.resize(crop_bgr, (diam, diam), interpolation=cv.INTER_AREA)
                yy, xx = np.ogrid[:diam, :diam]
                rad = diam * 0.5
                outside = (xx - rad + 0.5) ** 2 + (yy - rad + 0.5) ** 2 > (rad + 0.5) ** 2
                resized[outside] = 255
                canvas = np.full((size, size, 3), 255, dtype=np.uint8)
                off = (size - diam) // 2
                canvas[off:off + diam, off:off + diam] = resized
            else:
                # Lock lower round glass bulb width & bottom baseline directly to ref_anchor0!
                crop_rgb = cv.cvtColor(crop_bgr, cv.COLOR_BGR2RGB)
                bw, bcx, bybot = measure_potion_bulb(crop_rgb, bg_thresh=bg_thresh)
                scale = ref_bulb_w / max(bw, 1.0)
                nw = max(1, int(round(crop_bgr.shape[1] * scale)))
                nh = max(1, int(round(crop_bgr.shape[0] * scale)))
                resized = cv.resize(crop_bgr, (nw, nh), interpolation=cv.INTER_AREA)
                canvas = np.full((size, size, 3), 255, dtype=np.uint8)
                dx = int(round(ref_cx - bcx * scale))
                dy = int(round(ref_ybot - bybot * scale))
                sx0 = max(0, -dx); sy0 = max(0, -dy)
                tx0 = max(0, dx);  ty0 = max(0, dy)
                cw = min(nw - sx0, size - tx0)
                ch = min(nh - sy0, size - ty0)
                canvas[ty0:ty0 + ch, tx0:tx0 + cw] = resized[sy0:sy0 + ch, sx0:sx0 + cw]

            aligned.append(cv.cvtColor(canvas, cv.COLOR_BGR2RGB))
    return aligned  # [TL, TR, BL, BR]


def verify_identity_gate(case: str, cand: np.ndarray, neighbor_rgbs: list, flow_draft: np.ndarray):
    """Automated Identity & Intermediate Coherence Verification Gate."""
    if case == 'potion':
        # Check stationary lower-bulb glass silhouette IoU (y >= 145) against neighbors
        c_m = fg_mask(cand, thresh=10.0)[145:, :] > 0
        ious = []
        for nb in neighbor_rgbs:
            n_m = fg_mask(nb, thresh=10.0)[145:, :] > 0
            ious.append(float((c_m & n_m).sum()) / float((c_m | n_m).sum() + 1e-6))
        id_score = float(np.mean(ious))
        id_metric_name = 'lower_bulb_iou'
        id_pass = (id_score >= 0.85)
    else:
        # Check structural Sobel edge NCC inside the cottage/hill core region [90:260, 70:250]
        def edge_vec(im):
            g = cv.cvtColor(im[90:260, 70:250], cv.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv.Sobel(g, cv.CV_32F, 1, 0, ksize=3)
            gy = cv.Sobel(g, cv.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx * gx + gy * gy + 1e-6).reshape(-1)
            mag = mag - mag.mean()
            return mag / (np.linalg.norm(mag) + 1e-6)
        cv_e = edge_vec(cand)
        nccs = [float(np.dot(cv_e, edge_vec(nb))) for nb in neighbor_rgbs]
        id_score = float(np.mean(nccs))
        id_metric_name = 'cottage_edge_ncc'
        id_pass = (id_score >= 0.42)

    nb_l1s = [float(np.abs(cand.astype(np.float32) - nb.astype(np.float32)).mean() / 255.0) for nb in neighbor_rgbs]
    min_nb = float(np.min(nb_l1s))
    max_nb = float(np.max(nb_l1s))
    delta_flow = float(np.abs(cand.astype(np.float32) - flow_draft.astype(np.float32)).mean() / 255.0)
    coherence_pass = (0.012 < min_nb < 0.36)
    passed = bool(id_pass and coherence_pass)
    return {
        'passed': passed,
        'id_metric': id_metric_name,
        'id_score': round(id_score, 4),
        'min_nb_l1': round(min_nb, 4),
        'max_nb_l1': round(max_nb, 4),
        'delta_from_flow_sdf': round(delta_flow, 4),
    }


def run_case(case: str, batch1_path: Path, batch2_path: Path, steps: int = 300):
    agent_dir = ROOT / 'agentic' / case
    plan = json.loads((agent_dir / 'diagnosis_plan.json').read_text())

    # Load 9 coarse anchors
    gt_dir = ROOT / 'data' / case / 'gt_3x3'
    anchors = {}
    for r3 in range(3):
        for c3 in range(3):
            idx25 = (r3 * 2) * 5 + (c3 * 2)
            anchors[idx25] = cv.cvtColor(cv.imread(str(gt_dir / f'cell_{r3}_{c3}.png')), cv.COLOR_BGR2RGB)

    # Initial 9-anchor 5x5 Flow-SDF prior for comparison & draft checking
    coarse_idx = sorted(anchors.keys())
    lat_before, unc_before, _, _, _ = synthesize_prior_lattice(
        COORDS_5x5[coarse_idx], [anchors[i] for i in coarse_idx], grid_n=5
    )

    # Align both 2x2 generated sheets
    b1_imgs = align_2x2_sheet(batch1_path, case, anchors[0], bg_thresh=11.0)
    b2_imgs = align_2x2_sheet(batch2_path, case, anchors[0], bg_thresh=11.0)

    # Exact slot mapping matching our prompt layout!
    if case == 'potion':
        # batch1: [TL=(0.25,0.75)->16, TR=(0.50,0.75)->17, BL=(0.75,0.75)->18, BR=(1.00,0.75)->19]
        # batch2: [TL=(0.75,0.25)->8,  TR=(1.00,0.25)->9,  BL=(0.75,0.50)->13, BR=(0.75,1.00)->23]
        cand_map = [
            (16, b1_imgs[0]), (17, b1_imgs[1]), (18, b1_imgs[2]), (19, b1_imgs[3]),
            (8,  b2_imgs[0]), (9,  b2_imgs[1]), (13, b2_imgs[2]), (23, b2_imgs[3]),
        ]
    else:
        # cottage batch1 (u=0.75 Twilight): [TL=(0.75,0.00)->3, TR=(0.75,0.50)->13, BL=(0.75,0.75)->18, BR=(0.75,1.00)->23]
        # cottage batch2 (u=0.25 Golden):   [TL=(0.25,0.00)->1, TR=(0.25,0.25)->6,  BL=(0.25,0.75)->16, BR=(0.25,1.00)->21]
        cand_map = [
            (3, b1_imgs[0]), (13, b1_imgs[1]), (18, b1_imgs[2]), (23, b1_imgs[3]),
            (1, b2_imgs[0]), (6,  b2_imgs[1]), (16, b2_imgs[2]), (21, b2_imgs[3]),
        ]

    # Run Automated Identity Verification Gate on every single synthesized anchor!
    cand_dir = agent_dir / 'verified_anchors'
    cand_dir.mkdir(exist_ok=True)
    ver_log = []
    accepted = []
    print(f'\n=== [{case.upper()}] AUTOMATED IDENTITY VERIFICATION GATE ===')
    for idx25, img in cand_map:
        r, c = idx25 // 5, idx25 % 5
        nb_r = [r] if r in (0, 2, 4) else [r - 1, r + 1]
        nb_c = [c] if c in (0, 2, 4) else [c - 1, c + 1]
        nb_imgs = [anchors[rr * 5 + cc] for rr in nb_r for cc in nb_c]
        res = verify_identity_gate(case, img, nb_imgs, lat_before[r][c])
        res.update({'idx25': int(idx25), 'r': int(r), 'c': int(c), 'u': round(c * 0.25, 2), 'v': round(r * 0.25, 2)})
        ver_log.append(res)
        status = 'PASS' if res['passed'] else 'REJECT'
        print(f"  [{status:6s}] cell({r},{c}) ({c*0.25:.2f},{r*0.25:.2f}): "
              f"{res['id_metric']}={res['id_score']:.4f}, min_nb={res['min_nb_l1']:.4f}, delta_flow={res['delta_from_flow_sdf']:.4f}")
        cv.imwrite(str(cand_dir / f'cand_{r}_{c}_{status}.png'), cv.cvtColor(img, cv.COLOR_RGB2BGR))
        if res['passed']:
            anchors[idx25] = img
            accepted.append(idx25)

    # Save visual audit strip of the 8 aligned diffusion candidates vs old Flow-SDF drafts
    draft_row = np.hstack([lat_before[idx // 5][idx % 5] for idx, _ in cand_map])
    diff_row = np.hstack([im for _, im in cand_map])
    cv.imwrite(str(agent_dir / 'flow_draft_vs_diffusion_8.png'), cv.cvtColor(np.vstack([draft_row, diff_row]), cv.COLOR_RGB2BGR))

    # Re-run Local Delaunay Flow-SDF Prior over the upgraded anchor set!
    obs_idx = sorted(anchors.keys())
    obs_coords = COORDS_5x5[obs_idx]
    obs_rgbs = [anchors[i] for i in obs_idx]
    lat_after, unc_after, comm_after, warp_after, _ = synthesize_prior_lattice(obs_coords, obs_rgbs, grid_n=5)

    # Measure Uncertainty Drop across the full 5x5 lattice!
    mean_u_before = float(unc_before.mean())
    max_u_before = float(unc_before.max())
    mean_u_after = float(unc_after.mean())
    max_u_after = float(unc_after.max())
    drop_mean_pct = 100.0 * (mean_u_before - mean_u_after) / max(mean_u_before, 1e-8)
    drop_max_pct = 100.0 * (max_u_before - max_u_after) / max(max_u_before, 1e-8)
    print(f'  >>> LOCAL DELAUNAY REFINEMENT ({len(coarse_idx)} -> {len(obs_idx)} anchors):')
    print(f'      Mean 5x5 Uncertainty U: {mean_u_before:.5f} -> {mean_u_after:.5f} (-{drop_mean_pct:.1f}%)')
    print(f'      Max  5x5 Uncertainty U: {max_u_before:.5f} -> {max_u_after:.5f} (-{drop_max_pct:.1f}%)')

    prior_5x5_after = np.stack([np.stack(row, axis=0) for row in lat_after], axis=0)
    grid_before_img = np.vstack([np.hstack([lat_before[iy][ix] for ix in range(5)]) for iy in range(5)])
    grid_after_img = np.vstack([np.hstack([lat_after[iy][ix] for ix in range(5)]) for iy in range(5)])
    cv.imwrite(str(agent_dir / 'prior_before_9.png'), cv.cvtColor(grid_before_img, cv.COLOR_RGB2BGR))
    cv.imwrite(str(agent_dir / 'prior_after_refined.png'), cv.cvtColor(grid_after_img, cv.COLOR_RGB2BGR))
    np.savez_compressed(agent_dir / 'refined_prior_5x5.npz', prior=prior_5x5_after, unc_before=unc_before, unc_after=unc_after)

    # Save complete agentic audit log
    audit = {
        'case': case,
        'n_initial_anchors': len(coarse_idx),
        'n_queried': len(cand_map),
        'n_passed_gate': len(accepted),
        'n_final_anchors': len(obs_idx),
        'accepted_idx25': accepted,
        'obs_idx25': obs_idx,
        'mean_u_before': round(mean_u_before, 5),
        'mean_u_after': round(mean_u_after, 5),
        'drop_mean_pct': round(drop_mean_pct, 2),
        'max_u_before': round(max_u_before, 5),
        'max_u_after': round(max_u_after, 5),
        'drop_max_pct': round(drop_max_pct, 2),
        'unc_before_5x5': np.round(unc_before, 5).tolist(),
        'unc_after_5x5': np.round(unc_after, 5).tolist(),
        'verification_log': ver_log,
    }
    (agent_dir / 'verification_log.json').write_text(json.dumps(audit, indent=2))

    # Step 4: Train our flagship O(D*B) Linear-Factorized NDVF on the Agent-Refined anchor set!
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    rng = np.random.default_rng(42)

    bank, _ = build_2d_bank(obs_coords, obs_rgbs, K=12, max_primitives=240, n_colors=8)
    init_pts = np.array([b['pts'] for b in bank], dtype=np.float32)
    init_colors = np.array([b['color'] for b in bank], dtype=np.float32)
    presence = np.array([b['presence'] for b in bank], dtype=np.float32)
    anchor_colors = [{str(k): v.tolist() for k, v in b['anchor_color'].items()} for b in bank]

    sup_by_size = {}
    for sz in (128, 160, 192):
        sup_by_size[sz] = [[resize_tensor(prior_5x5_after[iy, ix], sz) for ix in range(5)] for iy in range(5)]

    obs_lat = [(i % 5, i // 5) for i in obs_idx]
    obs_set = set(obs_lat)
    prior_lat = [(ix, iy) for iy in range(5) for ix in range(5) if (ix, iy) not in obs_set]

    model = FactorizedNDVF2D(
        init_pts=init_pts,
        init_colors=init_colors,
        presence=presence,
        anchor_coords=obs_coords,
        anchor_colors=anchor_colors,
        mode='additive_only',  # Flagship O(D*B) Linear-Factorized NDVF!
        B=5,
    )

    opt = torch.optim.Adam([
        {'params': list(model.scale_logit.parameters()), 'lr': 0.018},
        {'params': list(model.drgb.parameters()), 'lr': 0.018},
        {'params': list(model.alpha_logit.parameters()), 'lr': 0.0025},
        {'params': list(model.dcenter.parameters()) + list(model.rot.parameters()) + list(model.harm.parameters()), 'lr': 0.0075},
        {'params': [model.base_center, model.base_local], 'lr': 0.0028},
        {'params': list(model.warp_net.parameters()), 'lr': 0.0022},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.001)

    out_dir = ROOT / 'runs' / case / 'agent_refined_17'
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f'=== TRAINING AGENT-REFINED O(D*B) NDVF [{case}] ({len(obs_idx)}/25 anchors, N={model.N}, steps={steps}) ===', flush=True)
    for step in range(1, steps + 1):
        frac = step / max(steps, 1)
        if frac > 0.84:
            sz, samples = 192, 2
        elif frac > 0.48:
            sz, samples = 160, 1
        else:
            sz, samples = 128, 1

        sup_grid = sup_by_size[sz]
        opt.zero_grad()
        # Sample 3 verified diffusion anchors (w=1.0) + 1 local Delaunay prior cell (w=0.45)
        o_pick = rng.choice(len(obs_lat), size=3, replace=False)
        p_pick = rng.choice(len(prior_lat), size=1, replace=False) if len(prior_lat) > 0 else []
        batch = [(obs_lat[k], 1.0) for k in o_pick] + [(prior_lat[k], 0.45) for k in p_pick]
        w_sum = sum(w for _, w in batch)

        loss_img = torch.tensor(0.0)
        loss_ghost = torch.tensor(0.0)
        loss_lap = torch.tensor(0.0)
        for (ix, iy), fw in batch:
            u_val, v_val = ix / 4.0, iy / 4.0
            im, (pts, rgb, alpha, _, local) = model.render(u_val, v_val, size=sz, samples=samples, seed=step * 43 + iy * 5 + ix)
            loss_img = loss_img + (fw / w_sum) * pyramid_image_loss(im, sup_grid[iy][ix])
            loss_ghost = loss_ghost + (fw / w_sum) * anti_ghosting_loss(pts, alpha)
            loss_lap = loss_lap + (fw / w_sum) * (loop_laplacian(local) - model.init_local_lap).square().mean()

        loss_reg = regularize_2d(model, inter_weight=0.05)
        w_ghost = 0.045 * (0.5 + 0.5 * frac)
        loss = loss_img + w_ghost * loss_ghost + 8.0 * loss_lap + 0.005 * loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % 60 == 0 or step == steps:
            print(f'  [{step:3d}/{steps}] s={sz}x{samples} img={loss_img.item():.5f} ghost={loss_ghost.item():.5f} ({time.monotonic()-t0:.1f}s)', flush=True)

    torch.save(model.state_dict(), out_dir / 'model.pt')

    # Evaluate on BOTH original 9 coarse anchors AND the 8 newly synthesized diffusion anchors (strict BEFORE vs AFTER!)
    model.eval()
    coarse_model = FactorizedNDVF2D(
        init_pts=np.zeros((240, 12, 2), dtype=np.float32),
        init_colors=np.full((240, 3), 0.5, dtype=np.float32),
        presence=np.ones((240, 4), dtype=np.float32),
        anchor_coords=np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
        mode='additive_only',
        B=5,
    )
    sd_c = torch.load(ROOT / 'runs' / case / 'additive_only_grid9' / 'model.pt', map_location='cpu')
    coarse_model.load_state_dict(sd_c)
    coarse_model.eval()

    def eval_on_set(mdl, idxs):
        psnrs, ious = [], []
        with torch.no_grad():
            for idx25 in idxs:
                u, v = float(COORDS_5x5[idx25, 0]), float(COORDS_5x5[idx25, 1])
                p, _ = mdl.render(u, v, size=256, samples=2, seed=7)
                g = resize_tensor(anchors[idx25], 256)
                mse = float((p - g).square().mean().item())
                psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
                fp = (1.0 - p).norm(dim=-1) > 0.08
                fg = (1.0 - g).norm(dim=-1) > 0.08
                ious.append(float((fp & fg).sum().item()) / float((fp | fg).sum().item() + 1e-6))
        return round(float(np.mean(psnrs)), 3), round(float(np.mean(ious)), 4)

    # Render 5x5 contact sheet + compute ghosting & active paths
    ghost_ratios, active_counts = [], []
    grid_rows = []
    with torch.no_grad():
        for iy in range(5):
            row = []
            for ix in range(5):
                im, (pts, _, alpha, _, _) = model.render(ix / 4.0, iy / 4.0, size=192, samples=2, seed=7)
                row.append((im.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
                area = polygon_signed_area(pts).abs()
                active_counts.append(int(((area > 2e-5) & (alpha > 0.03)).sum().item()))
                mid_a = (alpha > 0.15) & (alpha < 0.85)
                ghost_ratios.append(float((area * mid_a.float()).sum().item()) / float((area * (alpha > 0.03).float()).sum().item() + 1e-6))
            grid_rows.append(np.hstack(row))
    cv.imwrite(str(out_dir / 'pred_grid_5x5.png'), cv.cvtColor(np.vstack(grid_rows), cv.COLOR_RGB2BGR))

    c9_before_psnr, c9_before_iou = eval_on_set(coarse_model, coarse_idx)
    c9_after_psnr, c9_after_iou = eval_on_set(model, coarse_idx)
    new_before_psnr, new_before_iou = eval_on_set(coarse_model, accepted)
    new_after_psnr, new_after_iou = eval_on_set(model, accepted)

    metrics = {
        'case': case,
        'n_anchors_before': len(coarse_idx),
        'n_anchors_after': len(obs_idx),
        'coarse9_psnr_before': c9_before_psnr,
        'coarse9_psnr_after': c9_after_psnr,
        'refined_gaps_psnr_before': new_before_psnr,
        'refined_gaps_psnr_after': new_after_psnr,
        'refined_gaps_gain_db': round(new_after_psnr - new_before_psnr, 2),
        'refined_gaps_iou_before': new_before_iou,
        'refined_gaps_iou_after': new_after_iou,
        'mean_ghost_area_ratio': round(float(np.mean(ghost_ratios)), 5),
        'mean_active_paths': round(float(np.mean(active_counts)), 1),
        'train_seconds': round(time.monotonic() - t0, 2),
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(f"  DONE AGENT-REFINED [{case}]: Coarse9={c9_before_psnr:.2f}->{c9_after_psnr:.2f}dB | "
          f"8 Diffusion Gaps={new_before_psnr:.2f} -> {new_after_psnr:.2f}dB (+{metrics['refined_gaps_gain_db']:.2f}dB!) | "
          f"Ghost={metrics['mean_ghost_area_ratio']*100:.2f}%, Paths={metrics['mean_active_paths']:.1f}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True, choices=['potion', 'cottage'])
    parser.add_argument('--batch1', required=True)
    parser.add_argument('--batch2', required=True)
    parser.add_argument('--steps', type=int, default=300)
    args = parser.parse_args()
    run_case(args.case, Path(args.batch1), Path(args.batch2), steps=args.steps)
