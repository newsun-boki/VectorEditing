"""Step 1 of Closed-Loop Agentic Active Refinement:
Given the 9 coarse 3x3 anchors on a dense 5x5 attribute lattice (u, v in {0, 0.25, 0.5, 0.75, 1.0}),
compute unsupervised Path-Commutativity + Flow-Warp Uncertainty U(u, v) AND Vector-Field Local Stress,
and sequentially pick the Top-K highest-uncertainty unobserved 5x5 targets for diffusion refinement!

Also prepares visual neighbor-reference sheets in the artifact directory so the image generator
can condition directly on the exact surrounding anchors for tight identity consistency.
"""
import json
import shutil
from pathlib import Path
import cv2 as cv
import numpy as np

from prior_2d import ScatteredPrior2D, synthesize_prior_lattice

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
ART = Path('/Users/wuzhu/.gemini/antigravity/brain/9f6f71c5-607e-45d2-9d00-c6a65af040aa')

# Dense 5x5 lattice coordinates: idx = r*5 + c, u = c*0.25, v = r*0.25
COORDS_5x5 = np.array([[c * 0.25, r * 0.25] for r in range(5) for c in range(5)], dtype=np.float32)
COARSE_9_IN_25 = [r * 5 + c for r in (0, 2, 4) for c in (0, 2, 4)]  # 0,2,4, 10,12,14, 20,22,24


def load_coarse_9(case: str):
    gt_dir = ROOT / 'data' / case / 'gt_3x3'
    rgbs = {}
    for r3 in range(3):
        for c3 in range(3):
            idx25 = (r3 * 2) * 5 + (c3 * 2)
            bgr = cv.imread(str(gt_dir / f'cell_{r3}_{c3}.png'), cv.IMREAD_COLOR)
            rgbs[idx25] = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    return rgbs


def diagnose_and_select_targets(case: str, n_select: int = 6):
    anchor_rgbs = load_coarse_9(case)
    obs = sorted(anchor_rgbs.keys())

    # Initial 5x5 uncertainty map from the 9 coarse anchors
    lat0, unc0, comm0, warp0, eng0 = synthesize_prior_lattice(
        COORDS_5x5[obs], [anchor_rgbs[i] for i in obs], grid_n=5
    )

    print(f'\n================ [{case.upper()}] 5x5 UNCERTAINTY FROM 9 COARSE ANCHORS ================')
    cands = [i for i in range(25) if i not in obs]
    ranked0 = sorted(cands, key=lambda i: float(unc0[i // 5, i % 5]), reverse=True)
    for rank, idx in enumerate(ranked0, 1):
        r, c = idx // 5, idx % 5
        print(f'  #{rank:2d} cell({r},{c}) (u={c*0.25:.2f}, v={r*0.25:.2f}): '
              f'U={unc0[r,c]:.5f} (comm={comm0[r,c]:.5f}, warp={warp0[r,c]:.5f})')

    # Sequential greedy selection with spatial-coverage awareness (exact Delaunay re-meshing simulation:
    # once a cell is scheduled for diffusion query, we insert its current prior image temporarily into the
    # triangulation strictly to mark that location as covered so subsequent picks spread cleanly across
    # distinct high-uncertainty regions rather than duplicating adjacent points!).
    sim_obs = list(obs)
    sim_rgbs = [anchor_rgbs[i] for i in sim_obs]
    selected = []
    for step in range(n_select):
        eng = ScatteredPrior2D(COORDS_5x5[sim_obs], sim_rgbs)
        rem = [i for i in range(25) if i not in sim_obs]
        best_i, best_u, best_c, best_w = None, -1.0, 0.0, 0.0
        for idx in rem:
            u, v = float(COORDS_5x5[idx, 0]), float(COORDS_5x5[idx, 1])
            _, uu, cc, ww = eng.query(u, v)
            if uu > best_u:
                best_i, best_u, best_c, best_w = idx, uu, cc, ww
        r, c = best_i // 5, best_i % 5
        # Find exact coarse-9 surrounding neighbors for reference conditioning!
        nb_r = [r] if r in (0, 2, 4) else [r - 1, r + 1]
        nb_c = [c] if c in (0, 2, 4) else [c - 1, c + 1]
        neighbors = [(rr, cc, rr * 5 + cc) for rr in nb_r for cc in nb_c]
        selected.append({
            'step': step + 1,
            'idx25': int(best_i),
            'r': int(r),
            'c': int(c),
            'u': round(c * 0.25, 2),
            'v': round(r * 0.25, 2),
            'unc_before': round(float(best_u), 5),
            'comm_before': round(float(best_c), 5),
            'warp_before': round(float(best_w), 5),
            'neighbors': [{'r': nr, 'c': nc, 'u': nc * 0.25, 'v': nr * 0.25} for nr, nc, _ in neighbors],
        })
        # Insert provisional placeholder at best_i so Delaunay subdivides locally for next pick!
        sim_obs.append(best_i)
        sim_rgbs.append(lat0[r][c])

    print(f'\n  >>> AUTO-SELECTED TOP-{n_select} DIFFUSION TARGETS FOR [{case.upper()}]:')
    for s in selected:
        nbs = ', '.join(f"({n['u']:.2f},{n['v']:.2f})" for n in s['neighbors'])
        print(f"    Pick {s['step']}: cell({s['r']},{s['c']}) = (u={s['u']:.2f}, v={s['v']:.2f}) "
              f"[U={s['unc_before']:.4f}] | Neighbors: {nbs}")

    # Save diagnosis + copy reference 3x3 grid into artifact dir for image-generator conditioning
    out_dir = ROOT / 'agentic' / case
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_copy = ART / f'ref_{case}_3x3.png'
    shutil.copy2(ROOT / 'data' / case / 'aligned_3x3.png', ref_copy)

    # Also build a visual "Neighbor Context Card" for the 6 selected targets so image-generator sees exact flanking frames!
    card_rows = []
    for s in selected:
        r, c = s['r'], s['c']
        nb_imgs = [anchor_rgbs[n['r'] * 5 + n['c']] for n in s['neighbors']]
        if len(nb_imgs) == 2:
            left_im, right_im = nb_imgs[0], nb_imgs[1]
        else:
            # 4 surrounding corners -> make a crisp 2x2 mosaic on the left, Flow-SDF draft on the right
            top_m = np.hstack([cv.resize(nb_imgs[0], (160, 160)), cv.resize(nb_imgs[1], (160, 160))])
            bot_m = np.hstack([cv.resize(nb_imgs[2], (160, 160)), cv.resize(nb_imgs[3], (160, 160))])
            left_im = np.vstack([top_m, bot_m])
            right_im = lat0[r][c]
        card_rows.append(np.hstack([left_im, lat0[r][c], right_im]))
    cv.imwrite(str(out_dir / 'selected_targets_context.png'), cv.cvtColor(np.vstack(card_rows), cv.COLOR_RGB2BGR))

    plan = {
        'case': case,
        'initial_9_unc_mean_unseen16': round(float(np.mean([unc0[i // 5, i % 5] for i in cands])), 5),
        'initial_9_unc_max_unseen16': round(float(np.max([unc0[i // 5, i % 5] for i in cands])), 5),
        'initial_unc_5x5': np.round(unc0, 5).tolist(),
        'selected_targets': selected,
        'ref_3x3_artifact': str(ref_copy),
    }
    (out_dir / 'diagnosis_plan.json').write_text(json.dumps(plan, indent=2))
    return plan


def main():
    for case in ['potion', 'cottage']:
        diagnose_and_select_targets(case, n_select=8)


if __name__ == '__main__':
    main()
