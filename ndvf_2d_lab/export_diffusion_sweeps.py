"""Render a strip of three attribute sweeps directly from a fitted DiffVG model.

No reference pixels or intermediate transport priors are used for the frames.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

from build_hybrid_v2_showcase import load_hybrid_v2

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def sweep(case, axis, n=60, size=288):
    dst = ROOT / "diffusion_grids_22" / "results"
    dst.mkdir(parents=True, exist_ok=True)
    m = load_hybrid_v2(case)
    out = dst / f"{case}_{axis}.gif"
    # Render every state once, then repeat the sequence in reverse for looping.
    frames = []
    for i in range(n + 1):
        t = (1 - math.cos(math.pi * i / n)) / 2
        row = []
        for level in (0.0, 0.5, 1.0):
            u, v = (t, level) if axis == 'u' else (level, t)
            pred, _, _ = m.render(u, v, size=size, samples=2, seed=7, include_residual=True)
            row.append((pred * 255).round().clamp(0, 255).byte().numpy())
        frames.append(np.ascontiguousarray(np.concatenate(row, axis=1)))
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
           '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{size*3}x{size}',
           '-framerate', '25', '-i', 'pipe:0', '-filter_complex',
           'split[a][b];[a]palettegen=reserve_transparent=0[p];[b][p]paletteuse=dither=bayer:bayer_scale=4',
           '-loop', '0', str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        with process.stdin:
            for frame in frames + frames[-2:0:-1]:
                process.stdin.write(frame)
        if process.wait():
            raise RuntimeError(f"GIF export failed for {case}")
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--axis", choices=['u','v','both'], default='both')
    args = parser.parse_args()
    torch.set_num_threads(4)
    for case in args.cases:
        root = ROOT / 'runs' / case / 'hybrid_v2'
        src = ROOT / 'data' / case / 'cache_grid9' / 'prior_5x5.npz'
        if any((root / f).stat().st_mtime_ns < src.stat().st_mtime_ns
               for f in ('model.pt', 'metrics.json', 'program.json', 'residual_bank.json')):
            raise RuntimeError(f'{case} needs to finish training first')
        meta = json.loads((root / 'metrics.json').read_text())
        if meta['case'] != case or meta['version'] != 'hybrid_v2':
            raise RuntimeError(f'Incorrect model metadata for {case}')
        for axis in ('uv' if args.axis == 'both' else args.axis):
            sweep(case, axis)
