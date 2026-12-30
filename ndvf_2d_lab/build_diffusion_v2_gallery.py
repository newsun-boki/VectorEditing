"""Export a standalone viewer after training, without changing previous showcases.

    python build_diffusion_v2_gallery.py --cases balloon_deflate tree_wilt
    python build_diffusion_v2_gallery.py --batch 22
    python build_diffusion_v2_gallery.py --batch 32

The last mode keeps the original ten models as references, explicitly labeled
with the fitted version when no v2 checkpoint exists. New cases require v2.
The JSON beside the resulting HTML records the exact assets used in this export.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import cv2 as cv
import numpy as np
import torch

from build_2d_showcase import load_model_2d, export_compact_js_model
from build_10case_hybrid_gallery import CASE_SPECS, load_hybrid_model, export_hybrid_js
from build_hybrid_v2_showcase import load_hybrid_v2, export_hybrid_v2_js
from codex_20_specs import CODEX_20_CASES
from orig2_specs import ORIG_2_CASES


ROOT = Path(__file__).resolve().parent
RUNTIME = (ROOT / 'hybrid_v2_runtime.js').read_text()
NODE_PATH = Path('/Users/wuzhu/.local/state/fnm_multishells/48063_1798429651812/bin/node')
NEW = {item['id']: item for item in ORIG_2_CASES + CODEX_20_CASES}
ORIGINAL = {cid: dict(zh=zh, u_lbl=u, v_lbl=v, h_v=hv, v_u=vu)
            for cid, zh, _, u, v, _, hv, vu in CASE_SPECS}
META = {**NEW, **ORIGINAL}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png_uri(path):
    return 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def rgb(path):
    bgr = cv.imread(str(path), cv.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def read_anchors(cid):
    data = ROOT / 'data' / cid
    aligned = data / 'aligned_3x3.png'
    gt_files = [data / 'gt_3x3' / f'cell_{r}_{c}.png' for r in range(3) for c in range(3)]
    prior = data / 'cache_grid9' / 'prior_5x5.npz'
    inputs = [aligned, prior, *gt_files]
    if cid in NEW:
        source = ROOT / 'diffusion_grids_22' / f'{cid}_3x3.png'
        if not source.is_file() or rgb(source).shape != (1024, 1024, 3):
            raise ValueError(f'{cid} requires a 1024 × 1024 diffusion sheet at {source}')
        if source.stat().st_mtime_ns > min(p.stat().st_mtime_ns for p in inputs):
            # A normalized white export may postdate training. Re-run registration
            # in isolation and require exact pixel identity before accepting it.
            import tempfile
            from prepare_2d_cases import slice_3x3
            with tempfile.TemporaryDirectory() as tmp:
                mode = 'circle' if NEW[cid]['medallion'] else 'bottom_anchor'
                recut, _ = slice_3x3(cid, source, mode, output_root=tmp)
                if not np.array_equal(np.stack(recut), np.stack(list(map(rgb, gt_files)))):
                    raise ValueError(f'{cid} re-ingest the latest sheet before training')
    else:
        source = None

    cells = np.stack(list(map(rgb, gt_files))).reshape(3, 3, 320, 320, 3)
    sheet = cells.transpose(0, 2, 1, 3, 4).reshape(960, 960, 3)
    if not np.array_equal(sheet, rgb(aligned)):
        raise ValueError(f'{cid} aligned sheet and the nine cell files differ')
    with np.load(prior) as npz:
        if not np.array_equal(npz['prior'][::2, ::2], cells):
            raise ValueError(f'{cid} stale Flow-SDF cache')
    return aligned, source, cells, max(p.stat().st_mtime_ns for p in inputs)


def direct_reference(cid, ingested_at):
    # Earlier Direct programs were generated from different center images.
    # A timestamp alone cannot establish their provenance. Include a comparison
    # only if a run manifest binds this exact anchor to the evaluated program.
    folder = ROOT / 'codex_direct_32'
    script = folder / f'{cid}.js'
    ev = folder / 'renders' / cid
    score, sheet = ev / 'metrics.json', ev / 'pred_grid_5x5.png'
    if not all(f.is_file() for f in (script, score, sheet)):
        return None
    if min(score.stat().st_mtime_ns, sheet.stat().st_mtime_ns) < max(ingested_at, script.stat().st_mtime_ns):
        return None
    metrics = json.loads(score.read_text())
    center = ROOT / 'data' / cid / 'gt_3x3' / 'cell_1_1.png'
    if (metrics.get('id') != cid or metrics.get('center_sha256') != checksum(center)
            or metrics.get('script_sha256') != checksum(script)):
        return None
    return png_uri(sheet)


@torch.no_grad()
def verify_psnr(model, targets, expected, kind):
    # Reproduce the exact recorded 256² evaluation on CURRENT anchors. This
    # catches stale copied checkpoints and metrics even if mtimes were reset.
    values = []
    for r, c in np.ndindex(3, 3):
        pred = model.render(c / 2, r / 2, size=256, samples=2, seed=7)[0]
        target = cv.resize(targets[r, c], (256, 256), interpolation=cv.INTER_AREA)
        mse = (pred - torch.from_numpy(target.astype(np.float32) / 255)).square().mean().item()
        values.append(-10 * math.log10(max(mse, 1e-8)))
    measured = float(np.mean(values))
    if not math.isfinite(measured) or abs(measured - expected) > 0.05:
        raise ValueError(f'{kind} checkpoint disagrees with current anchors '
                         f'({measured:.3f} dB, stored {expected:.3f} dB)')
    return {'mean_db': round(measured, 3), 'per_cell_db': np.round(values, 3).tolist()}


def verify_runtime(node, payload, hybrid, bottom):
    # Reuse the model's own Python export as the independent reference for
    # active path counts at corner, interior and off-grid coordinates.
    coords = [(0, 0), (0.5, 0.5), (1, 1), (0.279, 0.613), (0.717, 0.23)]
    script = RUNTIME + """
const {data, coords} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const counts = coords.map(([u, v]) =>
  [evalHybridUnified('m', data.hybrid, u, v, true, data.v2),
   evalHybridUnified('bu', {res:data.bottom, layers:[]}, u, v)].map(result => {
    if (!result.paths || /NaN|Infinity|undefined/.test(result.svg)) throw Error('Invalid model output');
    return result.paths;
  }));
process.stdout.write(JSON.stringify(counts));
"""
    val = {key: payload[key] for key in ['v2', 'hybrid', 'bottom']}
    result = subprocess.run([node, '-e', script], check=True, text=True, capture_output=True,
                            input=json.dumps({'data': val, 'coords': coords}))
    counts = json.loads(result.stdout)
    for (u, v), actual in zip(coords, counts):
        ref = [model.export_svg(u, v)[1] for model in (hybrid, bottom)]
        # Int16 packing occasionally moves a subpixel path across the cutoff.
        if any(abs(a - b) > 2 for a, b in zip(actual, ref)):
            raise ValueError(f'Unexpected JS/Python path counts at {(u,v)}: {actual}, {ref}')


def pack_case(cid, node):
    meta = META[cid]
    aligned, source, cells, ingested_at = read_anchors(cid)
    runs = ROOT / 'runs' / cid
    v2 = (runs / 'hybrid_v2' / 'model.pt').is_file() or cid in NEW
    hdir = runs / ('hybrid_v2' if v2 else 'hybrid_kinematic_res')
    bdir = runs / 'additive_only_grid9'
    hashes = {}
    for folder in (hdir, bdir):
        checkpoint = folder / 'model.pt'
        metrics = folder / 'metrics.json'
        if cid in NEW and (checkpoint.stat().st_mtime_ns < ingested_at or
                           metrics.stat().st_mtime_ns < checkpoint.stat().st_mtime_ns):
            raise ValueError(f'{cid} stale or unfinished {folder.name} run')
        hashes[folder.name] = checksum(checkpoint)
    hm = json.loads((hdir / 'metrics.json').read_text())
    bm = json.loads((bdir / 'metrics.json').read_text())
    if hm['case'] != cid or bm['case'] != cid or bm['mode'] != 'additive_only' or bm['split'] != 'grid9':
        raise ValueError(f'{cid} experiment mismatch')
    if cid in NEW and (hm.get('version') != 'hybrid_v2' or hm['n_anchors'] != 9 or hm['sup_source'] != 'grid9'):
        raise ValueError(f'{cid} requires a new Hybrid v2 run with grid9 supervision')
    hybrid = load_hybrid_v2(cid) if v2 else load_hybrid_model(cid)
    bottom = load_model_2d(cid, 'additive_only', 'grid9')
    direct = direct_reference(cid, ingested_at)
    report = {
        'case': cid, 'name': meta['zh'], 'version': 'Hybrid v2' if v2 else 'Hybrid v1',
        'anchors': hm['n_anchors'], 'source_sha256': checksum(source) if source else None,
        'aligned_sha256': checksum(aligned), 'models_sha256': hashes,
        'hybrid': verify_psnr(hybrid, cells, hm['coarse9_psnr'], cid + ' Hybrid'),
        'bottom': verify_psnr(bottom, cells, bm['all9']['psnr'], cid + ' Bottom-Up'),
        'direct_verified': bool(direct),
    }
    payload = {
        'info': report, 'uLabel': meta['u_lbl'], 'vLabel': meta['v_lbl'],
        'hV': meta['h_v'], 'vU': meta['v_u'], 'v2': v2,
        'aligned': png_uri(aligned), 'raw': png_uri(source) if source else None,
        'hyGrid': png_uri(hdir / 'pred_grid_5x5.png'),
        'buGrid': png_uri(bdir / 'pred_grid_5x5.png'), 'directGrid': direct,
        'hybrid': export_hybrid_v2_js(hybrid) if v2 else export_hybrid_js(hybrid),
        'bottom': export_compact_js_model(bottom),
    }
    verify_runtime(node, payload, hybrid, bottom)
    print(f"{cid}  {report['version']} {report['hybrid']['mean_db']:.2f} dB  "
          f"Bottom-Up {report['bottom']['mean_db']:.2f} dB", flush=True)
    return payload


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    which = ap.add_mutually_exclusive_group()
    which.add_argument('--cases', nargs='+', choices=list(META))
    which.add_argument('--batch', type=int, choices=[2, 22, 32], default=2)
    ap.add_argument('--output', type=Path, default=ROOT / 'diffusion_v2_gallery.html')
    args = ap.parse_args()
    cases = args.cases or list(META)[:args.batch]
    if args.output.suffix != '.html':
        ap.error('Output must be .html')
    node = str(NODE_PATH) if NODE_PATH.is_file() else shutil.which('node')
    if not node:
        ap.error('Node is required to verify the offline renderer')
    torch.set_num_threads(2)
    data = {cid: pack_case(cid, node) for cid in dict.fromkeys(cases)}
    report = {k: v['info'] for k, v in data.items()}
    template = (ROOT / 'diffusion_v2_template.html').read_text()
    js = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    html = template.replace('/*MODEL_RUNTIME*/', RUNTIME).replace('/*MODEL_DATA*/', js.replace('<', r'\u003c'))
    subprocess.run([node, '--check'], input=html.split('<script>')[1].split('</script>')[0],
                   text=True, check=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for path, content in [(args.output, html),
                          (args.output.with_suffix('.json'), json.dumps(report, ensure_ascii=False, indent=2))]:
        staged = path.with_suffix(path.suffix + '.tmp')
        staged.write_text(content)
        staged.replace(path)
    print(args.output.resolve())


if __name__ == '__main__':
    main()
