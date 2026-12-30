"""Refined Neural Dynamic Vector Field (NDVF v2) for class-agnostic 1D continuous SVG deformation.

Key refinements over prototype v1:
1. Adaptive temporal knot count matching supervision density (prevents under-constrained drift in sparse-5).
2. Palette-anchored bounded color residual (eliminates out-of-gamut color overshoot like stray purple specks).
3. Sharper collapse gate + crisp opaque bias in NDVF mode (near-zero semi-transparent ghosting).
4. Identical class-agnostic representation and hyperparameters across Tree, Orchid, and Balloon.
"""
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DIFFVG_DIR = ROOT / 'obamify_svg_lab' / 'research' / 'diffvg'
if str(DIFFVG_DIR) not in sys.path:
    sys.path.insert(0, str(DIFFVG_DIR))
import pydiffvg as vg

vg.set_use_gpu(False)


def _logit(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def polygon_signed_area(pts: torch.Tensor) -> torch.Tensor:
    x, y = pts[..., 0], pts[..., 1]
    return 0.5 * (x * torch.roll(y, -1, dims=-1) - torch.roll(x, -1, dims=-1) * y).sum(dim=-1)


def loop_laplacian(pts: torch.Tensor) -> torch.Tensor:
    return pts - 0.5 * (torch.roll(pts, -1, dims=-2) + torch.roll(pts, 1, dims=-2))


def build_circular_fourier_basis(K: int, M: int = 3) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi, K + 1)[:-1]
    cols = [torch.ones(K)]
    for m in range(1, M + 1):
        cols.append(torch.cos(m * angles))
        cols.append(torch.sin(m * angles))
    return torch.stack(cols, dim=-1)


def cubic_bspline_weights(t_val: float, B: int, device: torch.device) -> torch.Tensor:
    """Partition-of-unity C2-smooth cubic B-spline weights over B uniform knots in [0, 1]."""
    knots = torch.linspace(0.0, 1.0, B, device=device)
    spacing = 1.0 / max(B - 1, 1)
    u = ((float(t_val) - knots) / spacing).abs()
    w = torch.zeros_like(u)
    m1 = u < 1.0
    m2 = (u >= 1.0) & (u < 2.0)
    w[m1] = (2.0 / 3.0) - u[m1] ** 2 + 0.5 * (u[m1] ** 3)
    w[m2] = ((2.0 - u[m2]) ** 3) / 6.0
    return w / w.sum().clamp(min=1e-8)


class SpatialTemporalWarpNet(nn.Module):
    """Smooth coordinate MLP predicting elastic 2D displacement field Phi_theta(x, t)."""
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(11, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, xy: torch.Tensor, t_val: float) -> torch.Tensor:
        N = xy.shape[0]
        t = torch.full((N, 1), float(t_val), dtype=xy.dtype, device=xy.device)
        feats = torch.cat([
            xy,
            torch.sin(math.pi * xy),
            torch.cos(math.pi * xy),
            t,
            torch.sin(math.pi * t),
            torch.cos(math.pi * t),
            torch.sin(2.0 * math.pi * t),
            torch.cos(2.0 * math.pi * t),
        ], dim=-1)
        return 0.18 * float(t_val) * torch.tanh(self.net(feats))


class NeuralDynamicVectorField(nn.Module):
    def __init__(
        self,
        init_pts: np.ndarray,
        init_colors: np.ndarray,
        presence: np.ndarray,
        key_ts: np.ndarray,
        kf_colors: list = None,
        mode: str = 'ndvf',
        n_knots: int = 9,
        fourier_modes: int = 3,
        color_delta_bound: float = 0.24,
    ):
        super().__init__()
        self.N, self.K, _ = init_pts.shape
        self.mode = mode
        self.B = n_knots
        self.M_harm = fourier_modes
        self.n_basis = 2 * fourier_modes + 1
        self.color_delta_bound = float(color_delta_bound)

        pts_t = torch.tensor(init_pts, dtype=torch.float32)
        cols_t = torch.tensor(init_colors, dtype=torch.float32)
        pres_t = torch.tensor(presence, dtype=torch.float32)

        centers = pts_t.mean(dim=1)
        local = pts_t - centers[:, None, :]

        self.base_center = nn.Parameter(centers.clone())
        self.base_local = nn.Parameter(local.clone())
        self.register_buffer('init_local_lap', loop_laplacian(local))

        self.warp_net = SpatialTemporalWarpNet(hidden=64)

        knot_ts = torch.linspace(0.0, 1.0, self.B)
        init_pres_knots = torch.zeros(self.N, self.B)
        init_rgb_knots = cols_t[:, None, :].repeat(1, self.B, 1)

        if mode == 'fixed_topo':
            init_pres_knots.fill_(1.0)
        else:
            for i in range(self.N):
                p_obs = pres_t[i].numpy()
                init_pres_knots[i] = torch.from_numpy(
                    np.interp(knot_ts.numpy(), key_ts, p_obs).astype(np.float32)
                )
                if kf_colors is not None and len(kf_colors[i]) >= 2:
                    obs_k = sorted(int(k) for k in kf_colors[i].keys())
                    obs_t = np.array([key_ts[k] for k in obs_k], dtype=np.float32)
                    obs_c = np.array([kf_colors[i][str(k)] for k in obs_k], dtype=np.float32)
                    for ch in range(3):
                        init_rgb_knots[i, :, ch] = torch.from_numpy(
                            np.interp(knot_ts.numpy(), obs_t, obs_c[:, ch]).astype(np.float32)
                        )

        self.register_buffer('init_rgb_knots', init_rgb_knots.clamp(0.0, 1.0))

        # Per-primitive temporal B-spline knots
        self.knot_dcenter = nn.Parameter(torch.zeros(self.N, self.B, 2))
        self.knot_rot = nn.Parameter(torch.zeros(self.N, self.B))
        self.knot_harm = nn.Parameter(torch.zeros(self.N, self.B, self.n_basis, 2))
        # Bounded palette-anchored color residual (fixed_topo gets wider bound to attempt full color change)
        self.knot_drgb = nn.Parameter(torch.zeros(self.N, self.B, 3))

        if mode == 'alpha_fade':
            self.knot_scale_logit = nn.Parameter(torch.full((self.N, self.B, 2), _logit(torch.tensor(1.0 / 1.6)).item()))
            self.knot_alpha_logit = nn.Parameter(_logit(init_pres_knots.clamp(0.015, 0.985), 0.01))
        elif mode == 'fixed_topo':
            self.knot_scale_logit = nn.Parameter(torch.full((self.N, self.B, 2), _logit(torch.tensor(1.0 / 1.6)).item()))
            self.knot_alpha_logit = nn.Parameter(torch.full((self.N, self.B), 3.5))
            self.color_delta_bound = 0.85
        else:
            s_init = (0.04 + 0.96 * init_pres_knots) / 1.6
            self.knot_scale_logit = nn.Parameter(_logit(s_init[:, :, None].repeat(1, 1, 2), 0.01))
            self.register_buffer('init_scale_logit', self.knot_scale_logit.detach().clone())
            self.knot_alpha_logit = nn.Parameter(torch.full((self.N, self.B), 3.6))

        self.register_buffer('fourier_basis', build_circular_fourier_basis(self.K, fourier_modes))

    def forward(self, t_val: float):
        device = self.base_center.device
        w = cubic_bspline_weights(t_val, self.B, device)

        d_center = 0.35 * torch.tanh(torch.einsum('b,nbd->nd', w, self.knot_dcenter))
        scale_logit = torch.einsum('b,nbd->nd', w, self.knot_scale_logit)
        scale = 1.6 * torch.sigmoid(scale_logit)
        rot = 0.65 * math.pi * torch.tanh(torch.einsum('b,nb->n', w, self.knot_rot))
        harm = 0.07 * torch.tanh(torch.einsum('b,nbmd->nmd', w, self.knot_harm))

        # Palette-anchored smooth color trajectory (prevents out-of-gamut spikes)
        base_rgb = torch.einsum('b,nbc->nc', w, self.init_rgb_knots)
        d_rgb = self.color_delta_bound * torch.tanh(torch.einsum('b,nbc->nc', w, self.knot_drgb))
        rgb = (base_rgb + d_rgb).clamp(0.0, 1.0)

        alpha_raw = torch.sigmoid(torch.einsum('b,nb->n', w, self.knot_alpha_logit))
        if self.mode == 'ndvf':
            s_mean = scale.mean(dim=-1)
            collapse_gate = torch.sigmoid((s_mean - 0.11) * 55.0)
            alpha_crisp = torch.sigmoid(3.5 + 0.4 * torch.einsum('b,nb->n', w, self.knot_alpha_logit - 3.6))
            alpha = alpha_crisp * collapse_gate
        else:
            alpha = alpha_raw

        d_local = torch.einsum('km,nmd->nkd', self.fourier_basis, harm)
        local = self.base_local + d_local
        warp_dx = self.warp_net(self.base_center.detach(), t_val)

        cos_r, sin_r = torch.cos(rot), torch.sin(rot)
        scaled = local * scale[:, None, :]
        rx = scaled[..., 0] * cos_r[:, None] - scaled[..., 1] * sin_r[:, None]
        ry = scaled[..., 0] * sin_r[:, None] + scaled[..., 1] * cos_r[:, None]
        pts = torch.stack([rx, ry], dim=-1) + (self.base_center + warp_dx + d_center)[:, None, :]

        return pts, rgb, alpha, scale, local

    def render(self, t_val: float, size: int = 128, samples: int = 1, seed: int = 0):
        pts, rgb, alpha, scale, local = self.forward(t_val)
        pts_px = pts * float(size)

        with torch.no_grad():
            extent = (pts_px.amax(dim=1) - pts_px.amin(dim=1)).amax(dim=-1)
            vis = (extent > 0.25) & (alpha.detach() > 0.008)
            idx = vis.nonzero(as_tuple=False).flatten()

        white = torch.ones((size, size, 4), dtype=torch.float32)
        if len(idx) == 0:
            im = white[..., :3] + 0.0 * (pts_px.sum() + rgb.sum() + alpha.sum())
            return im, (pts, rgb, alpha, scale, local)

        pts_sub = pts_px[idx]
        rgba_sub = torch.cat([rgb[idx], alpha[idx, None]], dim=-1).contiguous()
        counts = torch.ones(self.K, dtype=torch.int32)
        mid = (pts_sub + pts_sub.roll(1, dims=1)) * 0.5
        packed = torch.stack((mid, pts_sub), dim=2).flatten(1, 2).contiguous()

        shapes, groups = [], []
        for i in range(len(idx)):
            shapes.append(vg.Path(counts, packed[i], is_closed=True, stroke_width=torch.tensor(0.0)))
            groups.append(vg.ShapeGroup(torch.tensor([i], dtype=torch.int32), fill_color=rgba_sub[i], use_even_odd_rule=False))

        scene = vg.RenderFunction.serialize_scene(size, size, shapes, groups)
        im = vg.RenderFunction.apply(size, size, samples, samples, int(seed), white, *scene)
        return im[..., :3].clamp(0.0, 1.0), (pts, rgb, alpha, scale, local)

    @torch.no_grad()
    def export_svg(self, t_val: float, view_size: int = 320, min_alpha: float = 0.03, min_extent: float = 0.8):
        pts, rgb, alpha, _, _ = self.forward(t_val)
        pts_px = (pts * view_size).cpu().numpy()
        rgb_np = rgb.cpu().numpy()
        alpha_np = alpha.cpu().numpy()

        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_size} {view_size}" width="{view_size}" height="{view_size}">',
            f'  <rect width="{view_size}" height="{view_size}" fill="#ffffff"/>',
        ]
        n_active = 0
        for i in range(self.N):
            a = float(alpha_np[i])
            if a < min_alpha:
                continue
            p = pts_px[i]
            ext = (p.max(axis=0) - p.min(axis=0)).max()
            if ext < min_extent:
                continue
            mid = 0.5 * (p + np.roll(p, 1, axis=0))
            parts = [f'M {mid[0,0]:.2f} {mid[0,1]:.2f}']
            for k in range(self.K):
                nxt = mid[(k + 1) % self.K]
                parts.append(f'Q {p[k,0]:.2f} {p[k,1]:.2f} {nxt[0]:.2f} {nxt[1]:.2f}')
            parts.append('Z')
            r, g, b = [int(np.clip(round(c * 255), 0, 255)) for c in rgb_np[i]]
            op_attr = '' if a > 0.98 else f' fill-opacity="{a:.3f}"'
            lines.append(f'  <path id="prim_{i:03d}" fill="#{r:02x}{g:02x}{b:02x}"{op_attr} d="{" ".join(parts)}"/>')
            n_active += 1
        lines.append('</svg>')
        return '\n'.join(lines), n_active
