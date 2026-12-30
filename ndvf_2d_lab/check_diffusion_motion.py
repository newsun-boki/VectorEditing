"""Check both models on identical, uniformly sampled axis sweeps.

The stored Jump21 in the v2 run is horizontal while the Bottom-Up log uses
the diagonal. Evaluate both here with the same renderer and sampling protocol.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build_2d_showcase import load_model_2d
from build_hybrid_v2_showcase import load_hybrid_v2

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate(model):
    measurements = {}
    for axis in ('u', 'v'):
        tracks = []
        for fixed in (0.0, 0.5, 1.0):
            prev, diffs = None, []
            for j in range(21):
                t = j / 20
                u, v = (t, fixed) if axis == 'u' else (fixed, t)
                frame = model.render(u, v, size=160, samples=2, seed=7)[0]
                if not torch.isfinite(frame).all():
                    raise ValueError(f'Nonfinite frame at {u}, {v}')
                if prev is not None:
                    diffs.append((frame - prev).abs().mean().item())
                prev = frame
            tracks.append(dict(fixed=fixed, mean_abs_delta=float(np.mean(diffs)),
                               max_abs_delta=max(diffs), peak_interval_start=int(np.argmax(diffs))/20,
                               peak_to_mean=max(diffs)/(np.mean(diffs)+1.e-6)))
        measurements[axis] = tracks
    return measurements


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='+')
    args = parser.parse_args()
    dest = ROOT / 'diffusion_grids_22' / 'results'
    dest.mkdir(exist_ok=True, parents=True)
    for cid in args.cases:
        stamp = (ROOT/'data'/cid/'cache_grid9'/'prior_5x5.npz').stat().st_mtime_ns
        for run in ('hybrid_v2', 'additive_only_grid9'):
            folder = ROOT/'runs'/cid/run
            if not stamp < (folder/'model.pt').stat().st_mtime_ns <= (folder/'metrics.json').stat().st_mtime_ns:
                raise RuntimeError(f'Training unfinished for {cid} / {run}')
        results = {'hybrid_v2': evaluate(load_hybrid_v2(cid)),
                   'bottom_up': evaluate(load_model_2d(cid, 'additive_only', 'grid9'))}
        recorded = json.loads((ROOT/'runs'/cid/'hybrid_v2'/'metrics.json').read_text())
        if abs(results['hybrid_v2']['u'][1]['peak_to_mean']-recorded['horiz_21_peak_to_mean_jump']) > 0.02:
            raise RuntimeError(f'Motion verification failed for {cid}')
        (dest/f'{cid}_motion.json').write_text(json.dumps(results, indent=2, allow_nan=False))
        for name, result in results.items():
            print(cid, name, 'peak / mean change over 21 samples per track',
                  {axis: [round(t['peak_to_mean'], 3) for t in tracks] for axis, tracks in result.items()},
                  flush=True)


if __name__ == '__main__':
    main()
