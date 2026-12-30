"""Generate independent Codex SVG anchors for the 2 original expanded cases (balloon_deflate & tree_wilt).

Uses the user's exact original balloon / tree-wilt reference image as `-i` visual seed for cell_1_1.svg,
then generates the remaining 8 independent cells conditioned ONLY on rasterized cell_1_1.png.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from generate_20_codex import call_codex_svg, build_ref_prompt, build_cell_prompt, ROOT
from orig2_specs import ORIG_2_CASES


def build_seeded_ref_prompt(spec: dict) -> str:
    return (
        "The attached image shows the original reference artwork whose iconic silhouette, proportions, and flat-vector "
        "character you MUST faithfully preserve.\n\n"
        + build_ref_prompt(spec)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['ref', 'grid'])
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    t0 = time.monotonic()

    if args.stage == 'ref':
        jobs = []
        for spec in ORIG_2_CASES:
            svg_dir = ROOT / spec['id'] / 'codex_svgs'
            svg_dir.mkdir(parents=True, exist_ok=True)
            dest = svg_dir / 'cell_1_1.svg'
            if not dest.exists():
                jobs.append((spec, Path(spec['seed_ref_png']), dest))
        print(f'=== ORIG2 STAGE 1 (REF): {len(jobs)} seeded refs ===', flush=True)
        with ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(jobs)))) as ex:
            futs = {
                ex.submit(call_codex_svg, build_seeded_ref_prompt(s), ref_p): (s['id'], dest)
                for s, ref_p, dest in jobs
            }
            for f in as_completed(futs):
                cid, dest = futs[f]
                svg = f.result()
                dest.write_text(svg, encoding='utf-8')
                print(f'  [REF] {cid:16s} OK ({len(svg)}B, {time.monotonic()-t0:.1f}s)', flush=True)
    else:
        jobs = []
        for spec in ORIG_2_CASES:
            cdir = ROOT / spec['id']
            ref_png = cdir / 'gt_3x3' / 'cell_1_1.png'
            assert ref_png.exists(), f'Missing {ref_png}'
            for r in range(3):
                for c in range(3):
                    if (r, c) == (1, 1):
                        continue
                    dest = cdir / 'codex_svgs' / f'cell_{r}_{c}.svg'
                    if not dest.exists():
                        jobs.append((spec, r, c, ref_png, dest))
        print(f'=== ORIG2 STAGE 2 (GRID): {len(jobs)} independent cells ===', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(call_codex_svg, build_cell_prompt(s, r, c), ref_png): (s['id'], r, c, dest)
                for s, r, c, ref_png, dest in jobs
            }
            for f in as_completed(futs):
                cid, r, c, dest = futs[f]
                svg = f.result()
                dest.write_text(svg, encoding='utf-8')
                print(f'  [GRID] {cid}[{r},{c}] OK ({len(svg)}B, {time.monotonic()-t0:.1f}s)', flush=True)
        print(f'ORIG2 STAGE 2 DONE in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
