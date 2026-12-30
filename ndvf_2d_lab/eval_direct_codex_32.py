"""Evaluate & render ALL 32 Direct Codex Parametric Animation baselines in real headless Chrome (Playwright).

Runs strictly inside the sandbox (`channel='chrome'`). Gives Direct Codex 100% browser-exact SVG 1.1 fidelity
(full support for gradients, clipPath, transforms, opacity, paths, primitives).

For each case, computes:
  - 9-anchor PSNR at 256x256 against `data/<cid>/gt_3x3/cell_r_c.png` (exact same metric as Hybrid/Bottom-Up)
  - 5x5 full-space contact sheet `pred_grid_5x5.png` (640x640)
  - 21-step u-sweep (at v=0.50 for jump metric, plus v=h_v for GIF) & v-sweep (at u=v_u for GIF)
  - Mean element count (SVG shape primitives excluding background rect)
  - 21-step horizontal peak-to-mean smoothness jump
  - Saves `renders/<cid>/metrics.json`, `pred_grid_5x5.png`, and `sweeps.npz`
"""
import argparse
import io
import json
import math
import re
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from build_10case_hybrid_gallery import CASE_SPECS as DIFFUSION_10
from codex_20_specs import CODEX_20_CASES
from orig2_specs import ORIG_2_CASES

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
DIR_JS = ROOT / 'codex_direct_32'
OUT_DIR = DIR_JS / 'renders'

ALL_32_META = [
    (item[0], item[6], item[7]) for item in DIFFUSION_10
] + [
    (s['id'], s['h_v'], s['v_u']) for s in CODEX_20_CASES
] + [
    (s['id'], s['h_v'], s['v_u']) for s in ORIG_2_CASES
]


def namespace_svg_ids(svg: str, prefix: str) -> str:
    """Prefix all SVG id='...' and url(#...) / href='#...' references so multiple SVGs never collide."""
    ids = set(re.findall(r'\bid\s*=\s*"([^"]+)"', svg))
    if not ids:
        return svg
    out = svg
    for old_id in sorted(ids, key=len, reverse=True):
        new_id = f'{prefix}{old_id}'
        out = out.replace(f'id="{old_id}"', f'id="{new_id}"')
        out = out.replace(f'url(#{old_id})', f'url(#{new_id})')
        out = out.replace(f'href="#{old_id}"', f'href="#{new_id}"')
    return out


def count_svg_shapes(svg: str) -> int:
    tags = re.findall(r'<\s*(path|circle|ellipse|rect|polygon|polyline|line)\b', svg, re.I)
    return max(0, len(tags) - 1)  # exclude background white <rect>


def calc_psnr_256(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    p = cv.resize(pred_rgb, (256, 256), interpolation=cv.INTER_AREA).astype(np.float32) / 255.0
    g = cv.resize(gt_rgb, (256, 256), interpolation=cv.INTER_AREA).astype(np.float32) / 255.0
    mse = float(np.mean((p - g) ** 2))
    return float(-10.0 * math.log10(max(mse, 1e-8)))


def screenshot_rgb(page) -> np.ndarray:
    buf = page.screenshot(type='png')
    return np.array(Image.open(io.BytesIO(buf)).convert('RGB'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', nargs='*', default=None)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = [m for m in ALL_32_META if (not args.cases or m[0] in args.cases) and (DIR_JS / f'{m[0]}.js').exists()]
    print(f'=== EVALUATING {len(targets)} DIRECT CODEX BASELINES IN HEADLESS CHROME ===', flush=True)
    t0 = time.monotonic()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chrome', headless=True)
        page256 = browser.new_page(viewport={'width': 256, 'height': 256}, device_scale_factor=1)
        page148 = browser.new_page(viewport={'width': 148, 'height': 148}, device_scale_factor=1)
        base_html = '<!doctype html><html><body style="margin:0;padding:0;background:#fff;overflow:hidden;"><div id="root" style="width:100vw;height:100vh;"></div></body></html>'
        page256.set_content(base_html)
        page148.set_content(base_html)

        all_metrics = []
        for idx, (cid, h_v, v_u) in enumerate(targets):
            t1 = time.monotonic()
            js_code = (DIR_JS / f'{cid}.js').read_text(encoding='utf-8')
            # Bind render function inside both pages safely
            wrapper = f"window.__curRender = (function(){{\n{js_code}\nreturn render;\n}})();"
            page256.evaluate(wrapper)
            page148.evaluate(wrapper)

            def eval_svg(pg, u_val, v_val):
                return pg.evaluate(
                    """([u, v]) => {
                        const s = window.__curRender(u, v);
                        const root = document.getElementById('root');
                        root.innerHTML = s;
                        const svg = root.querySelector('svg');
                        if (svg) { svg.setAttribute('width', '100%'); svg.setAttribute('height', '100%'); svg.style.display = 'block'; }
                        return s;
                    }""",
                    [float(u_val), float(v_val)],
                )

            c_out = OUT_DIR / cid
            c_out.mkdir(parents=True, exist_ok=True)

            # 1. 9-anchor PSNR at 256x256
            gt_dir = ROOT / 'data' / cid / 'gt_3x3'
            psnrs, elem_cnts = [], []
            for r in range(3):
                for c in range(3):
                    s_svg = eval_svg(page256, c * 0.5, r * 0.5)
                    pred = screenshot_rgb(page256)
                    gt = cv.cvtColor(cv.imread(str(gt_dir / f'cell_{r}_{c}.png')), cv.COLOR_BGR2RGB)
                    psnrs.append(calc_psnr_256(pred, gt))
                    elem_cnts.append(count_svg_shapes(s_svg))

            # 2. 5x5 full-space sheet at 148x148 -> resize to 128x128 tiles (640x640)
            grid_rows = []
            for r in range(5):
                row_imgs = []
                for c in range(5):
                    eval_svg(page148, c * 0.25, r * 0.25)
                    im = screenshot_rgb(page148)
                    row_imgs.append(cv.resize(im, (128, 128), interpolation=cv.INTER_AREA))
                grid_rows.append(np.hstack(row_imgs))
            g5 = np.vstack(grid_rows)
            cv.imwrite(str(c_out / 'pred_grid_5x5.png'), cv.cvtColor(g5, cv.COLOR_RGB2BGR))

            # 3. 21-step u-sweep (v=h_v) & v-sweep (u=v_u) + jump metric at v=0.50
            u_frames = []
            for k in range(21):
                eval_svg(page148, k / 20.0, h_v)
                u_frames.append(screenshot_rgb(page148))
            v_frames = []
            for k in range(21):
                eval_svg(page148, v_u, k / 20.0)
                v_frames.append(screenshot_rgb(page148))

            if abs(h_v - 0.50) < 1e-4:
                j_frames = u_frames
            else:
                j_frames = []
                for k in range(21):
                    eval_svg(page148, k / 20.0, 0.50)
                    j_frames.append(screenshot_rgb(page148))
            jf = np.stack(j_frames, axis=0).astype(np.float32) / 255.0
            diffs = np.mean(np.abs(jf[1:] - jf[:-1]), axis=(1, 2, 3))
            jump_21 = round(float(diffs.max() / (diffs.mean() + 1e-6)), 2)

            np.savez_compressed(
                c_out / 'sweeps.npz',
                u_frames=np.stack(u_frames, axis=0),
                v_frames=np.stack(v_frames, axis=0),
            )
            rec = {
                'id': cid,
                'anchor_psnr_9': round(float(np.mean(psnrs)), 3),
                'center_psnr': round(float(psnrs[4]), 3),
                'per_cell_psnr': [round(x, 2) for x in psnrs],
                'mean_shapes': round(float(np.mean(elem_cnts)), 1),
                'horiz_21_peak_to_mean_jump': jump_21,
            }
            (c_out / 'metrics.json').write_text(json.dumps(rec, indent=2))
            all_metrics.append(rec)
            print(f'  [{idx+1:2d}/{len(targets)} {cid:16s}] DirectCodex PSNR={rec["anchor_psnr_9"]:.2f}dB (center={rec["center_psnr"]:.2f}dB) | shapes={rec["mean_shapes"]:.1f} | jump21={jump_21:.2f} ({time.monotonic()-t1:.1f}s)', flush=True)

        browser.close()

    print(f'=== DONE {len(all_metrics)} CASES in {time.monotonic()-t0:.1f}s | Mean DirectCodex PSNR={np.mean([r["anchor_psnr_9"] for r in all_metrics]):.2f}dB, Shapes={np.mean([r["mean_shapes"] for r in all_metrics]):.1f} ===', flush=True)


if __name__ == '__main__':
    main()
