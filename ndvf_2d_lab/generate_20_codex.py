"""Parallel Codex CLI generator for 20 diverse 2D multi-attribute SVG cases (180 independent SVGs total).

Protocol (100% faithful to our SIGGRAPH Method — zero templates, zero shared drawing scripts):
  Stage 1 (`--stage ref`) : Generate 20 center reference SVGs `cell_1_1.svg` (u=0.5, v=0.5).
  Stage 2 (`--stage grid`): Independently generate the remaining 8 `(r, c)` SVGs per case, each
                            conditioned ONLY on `-i cell_1_1.png` (rasterized in sandbox beforehand).

Run ONLY this script outside sandbox (`BypassSandbox: true`); all rasterization, prior caching,
and DiffVG optimization run strictly inside the sandbox (`prepare_20_codex.py`, `train_hybrid_2d.py`).
"""
import argparse
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree as ET

from codex_20_specs import CODEX_20_CASES

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/data')
CODEX_BIN = '/Users/wuzhu/.local/bin/codex'
MODEL = 'gpt-6-luna'


def validate_svg_xml(raw: str):
    doc = ET.fromstring(raw)
    if not doc.tag.endswith('svg'):
        raise ValueError('root is not <svg>')
    if re.search(r'(?i)<!doctype|<!entity|javascript:|url\s*\(|<text|<script|<image', raw):
        raise ValueError('disallowed SVG construct')
    n_draw = sum(1 for e in doc.iter() if e.tag.split('}')[-1] in ('path', 'circle', 'ellipse', 'rect', 'polygon', 'line'))
    if n_draw < 5:
        raise ValueError(f'too few shapes ({n_draw})')


def extract_svg(text: str) -> str:
    m = re.search(r'(<svg\b[\s\S]*?</svg>)', text, re.I)
    if not m:
        raise ValueError('no <svg>...</svg> block in reply')
    svg = m.group(1).strip()
    if 'xmlns=' not in svg[:180]:
        svg = svg.replace('<svg', '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    validate_svg_xml(svg)
    return svg


def build_ref_prompt(spec: dict) -> str:
    return (
        f"Draw a crisp, charming flat-vector editorial illustration SVG for '{spec['en']}' "
        f"at the CENTER attribute state (u=0.5, v=0.5).\n"
        f"Stationary framing & exact coordinates (MUST follow closely): {spec['stationary']}\n"
        f"Current u-axis state (u=0.5): {spec['u_states'][1]}\n"
        f"Current v-axis state (v=0.5): {spec['v_states'][1]}\n\n"
        "STRICT SVG REQUIREMENTS:\n"
        "- Output ONLY valid standalone SVG code starting with <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 320 320\" width=\"320\" height=\"320\"> and ending with </svg>.\n"
        "- First element: <rect width=\"320\" height=\"320\" fill=\"#ffffff\"/>.\n"
        "- Use ONLY solid-fill basic shapes (<path>, <circle>, <ellipse>, <rect>, <polygon>, <line>, <g>) with clean rich flat-vector colors, subtle shading layers, and crisp silhouette contrast (around 18-45 elements total).\n"
        "- NO <defs>, NO <linearGradient>/<radialGradient>, NO <clipPath>, NO <filter>, NO <text>, NO external URLs, NO scripts.\n"
        "- Do NOT draw borders/frames outside the requested scene. Reply with ONLY the raw SVG."
    )


def build_cell_prompt(spec: dict, r: int, c: int) -> str:
    u_val = c * 0.5
    v_val = r * 0.5
    return (
        f"You are given the reference image of '{spec['en']}' at center state (u=0.5, v=0.5).\n"
        f"Draw a NEW independent flat-vector SVG of this EXACT SAME object/scene at target state (u={u_val:.1f}, v={v_val:.1f}).\n"
        f"1. STRICT IDENTITY & ALIGNMENT: Keep the stationary frame/container/horizon/proportions and flat-vector illustration style IDENTICAL to the reference image ({spec['stationary']}).\n"
        f"2. TARGET u-AXIS STATE (u={u_val:.1f}): {spec['u_states'][c]}\n"
        f"3. TARGET v-AXIS STATE (v={v_val:.1f}): {spec['v_states'][r]}\n"
        "Make the difference along BOTH u and v visually unmistakable while preserving rock-solid alignment of stationary parts!\n\n"
        "STRICT SVG REQUIREMENTS:\n"
        "- Output ONLY raw standalone SVG: <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 320 320\" width=\"320\" height=\"320\">...</svg>.\n"
        "- First element: <rect width=\"320\" height=\"320\" fill=\"#ffffff\"/>.\n"
        "- Use ONLY solid-fill basic shapes (<path>, <circle>, <ellipse>, <rect>, <polygon>, <line>, <g>), around 18-48 shapes.\n"
        "- NO <defs>, NO gradients, NO <clipPath>, NO <filter>, NO <text>, NO scripts. Reply with ONLY the raw SVG."
    )


def call_codex_svg(prompt: str, ref_png: Path = None, retries: int = 2) -> str:
    last_err = None
    for attempt in range(retries + 1):
        with tempfile.TemporaryDirectory(prefix='cdx-svg-') as td:
            cmd = [
                CODEX_BIN, 'exec', '--ephemeral', '--ignore-user-config',
                '-m', MODEL, '--skip-git-repo-check', '-C', td,
                '--disable', 'shell_tool', '--disable', 'multi_agent',
                '-s', 'read-only', '-c', 'model_reasoning_effort="low"',
                '--json',
            ]
            if ref_png is not None:
                cmd += ['-i', str(ref_png)]
            cmd.append('-')
            try:
                p = subprocess.run(cmd, cwd=td, input=prompt.encode('utf-8'), capture_output=True, timeout=150)
                events = [json.loads(line) for line in p.stdout.splitlines() if line.startswith(b'{')]
                if p.returncode != 0:
                    errs = [e.get('message', '') for e in events if e.get('type') == 'error']
                    raise RuntimeError(errs[-1] if errs else p.stderr.decode('utf-8', 'ignore')[:160])
                msgs = [
                    e['item']['text'] for e in events
                    if e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'agent_message'
                ]
                if not msgs:
                    raise ValueError('no agent_message returned')
                return extract_svg(msgs[-1])
            except Exception as ex:
                last_err = ex
                time.sleep(1.5)
    raise RuntimeError(f'Codex failed after {retries+1} attempts: {last_err}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['ref', 'grid'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--cases', nargs='*', default=None)
    args = ap.parse_args()

    specs = [s for s in CODEX_20_CASES if not args.cases or s['id'] in args.cases]
    t0 = time.monotonic()

    if args.stage == 'ref':
        jobs = []
        for spec in specs:
            svg_dir = ROOT / spec['id'] / 'codex_svgs'
            svg_dir.mkdir(parents=True, exist_ok=True)
            dest = svg_dir / 'cell_1_1.svg'
            if not dest.exists():
                jobs.append((spec, dest))
        print(f'=== STAGE 1 (REF): {len(jobs)} center reference SVGs to generate (workers={args.workers}) ===', flush=True)

        def run_ref(item):
            spec, dest = item
            svg = call_codex_svg(build_ref_prompt(spec), ref_png=None)
            dest.write_text(svg, encoding='utf-8')
            return spec['id'], len(svg)

        ok = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_ref, j): j[0]['id'] for j in jobs}
            for f in as_completed(futs):
                cid = futs[f]
                try:
                    _, nbytes = f.result()
                    ok += 1
                    print(f'  [REF {ok:2d}/{len(jobs)}] {cid:16s} OK ({nbytes} bytes, {time.monotonic()-t0:.1f}s)', flush=True)
                except Exception as e:
                    print(f'  [REF FAIL] {cid:16s}: {e}', flush=True)
        print(f'STAGE 1 DONE: {ok}/{len(jobs)} refs generated in {time.monotonic()-t0:.1f}s', flush=True)

    else:
        jobs = []
        for spec in specs:
            cdir = ROOT / spec['id']
            ref_png = cdir / 'gt_3x3' / 'cell_1_1.png'
            assert ref_png.exists(), f'Missing rasterized ref {ref_png}; run prepare_20_codex.py --stage ref first!'
            svg_dir = cdir / 'codex_svgs'
            for r in range(3):
                for c in range(3):
                    if (r, c) == (1, 1):
                        continue
                    dest = svg_dir / f'cell_{r}_{c}.svg'
                    if not dest.exists():
                        jobs.append((spec, r, c, ref_png, dest))
        print(f'=== STAGE 2 (GRID): {len(jobs)} independent anchor SVGs to generate (workers={args.workers}) ===', flush=True)

        def run_cell(item):
            spec, r, c, ref_png, dest = item
            svg = call_codex_svg(build_cell_prompt(spec, r, c), ref_png=ref_png)
            dest.write_text(svg, encoding='utf-8')
            return f"{spec['id']}[{r},{c}]", len(svg)

        ok, fail = 0, 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_cell, j): f"{j[0]['id']}[{j[1]},{j[2]}]" for j in jobs}
            for f in as_completed(futs):
                tag = futs[f]
                try:
                    _, nbytes = f.result()
                    ok += 1
                    if ok % 10 == 0 or ok == len(jobs):
                        print(f'  [GRID {ok:3d}/{len(jobs)}] {tag:22s} OK ({nbytes}B, {time.monotonic()-t0:.1f}s)', flush=True)
                except Exception as e:
                    fail += 1
                    print(f'  [GRID FAIL] {tag:22s}: {e}', flush=True)
        print(f'STAGE 2 DONE: {ok} OK, {fail} failed out of {len(jobs)} in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
