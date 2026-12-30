"""Neural Dynamic Vector Field (NDVF) for Continuous Topology-Varying SVG Deformation.

Architecture (zero object-specific rules):
1. Unified Primitive Bank: N closed C1-smooth quadratic B-spline shapes (K control points each),
   initialized from a sparse set of independently vectorized keyframes.
2. Shared Spatial-Temporal Neural Warp Field Phi_theta(x, t): a smooth coordinate MLP providing
   spatially coherent elastic motion across the canvas (nearby structures deform together).
3. Per-Primitive Continuous Temporal B-Spline Basis (B=9 knots over t in [0, 1]): smooth C2 trajectories
   for residual translation, anisotropic geometric scale (enabling smooth geometric growth/shrinkage),
   rotation, low-frequency circular-harmonic contour deformation, RGB appearance, and opacity.
4. Differentiable Multi-Layer Depth Learning: Stage 1 learns soft layer assignments across L=4 depth
   strata via exact alpha-conserving compositing, then hardens into an exact SVG z-order for Stage 2.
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
    return torch.stack(cols, dim=-1)  # [K, 2*M+1]


def smooth_basis_weights(t_val: float, B: int, device: torch.device) -> torch.Tensor:
    """Partition-of-unity C2-smooth Gaussian/RBF-normalized temporal basis over B uniform knots in [0, 1]."""
    knots = torch.linspace(0.0, 1.0, B, device=device)
    spacing = 1.0 / max(B - 1, 1)
    # Cubic B-spline kernel (compact support +/- 2*spacing, exact C2 smoothness, exact endpoint interpolation!)
    u = ((float(t_val) - knots) / spacing).abs()
    w = torch.zeros_like(u)
    m1 = u < 1.0
    m2 = (u >= 1.0) & (u < 2.0)
    w[m1] = (2.0 / 3.0) - u[m1] ** 2 + 0.5 * (u[m1] ** 3)
    w[m2] = ((2.0 - u[m2]) ** 3) / 6.0
    return w / w.sum().clamp(min=1e-8)


class SpatialTemporalWarpNet(nn.Module):
    """Smooth shared neural displacement field Phi_theta(x, t) -> dx in R^2."""
    def __init__(self, hidden: int = 64):
        super().__init__()
        # Input: x(2), sin/cos(pi*x)(4), t(1), sin/cos(pi*t, 2*pi*t)(4) -> 11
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
        """xy: [N, 2] in [0, 1] -> dx: [N, 2]"""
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
        # Anchor at t=0 so source state has zero warp distortion unless needed
        gate = float(t_val)
        return 0.18 * gate * torch.tanh(self.net(feats))


class NeuralDynamicVectorField(nn.Module):
    def __init__(
        self,
        init_pts: np.ndarray,       # [N, K, 2] in [0, 1]
        init_colors: np.ndarray,    # [N, 3] in [0, 1]
        presence: np.ndarray,       # [N, M_kf] in {0, 1}
        key_ts: np.ndarray,         # [M_kf] in [0, 1]
        kf_colors: list = None,     # list of dict {str(k): [r,g,b]}
        mode: str = 'ndvf',         # 'ndvf' | 'alpha_fade' | 'fixed_topo'
        n_layers: int = 4,
        n_knots: int = 9,
        fourier_modes: int = 3,
    ):
        super().__init__()
        self.N, self.K, _ = init_pts.shape
        self.mode = mode
        self.L = n_layers
        self.B = n_knots
        self.M_harm = fourier_modes
        self.n_basis = 2 * fourier_modes + 1

        pts_t = torch.tensor(init_pts, dtype=torch.float32)
        cols_t = torch.tensor(init_colors, dtype=torch.float32)
        pres_t = torch.tensor(presence, dtype=torch.float32)
        kts_t = torch.tensor(key_ts, dtype=torch.float32)

        centers = pts_t.mean(dim=1)                  # [N, 2]
        local = pts_t - centers[:, None, :]          # [N, K, 2]

        # Canonical learnable shape + frozen reference Laplacian (prevents polygon shrinkage!)
        self.base_center = nn.Parameter(centers.clone())
        self.base_local = nn.Parameter(local.clone())
        self.register_buffer('init_local_lap', loop_laplacian(local))
        self.register_buffer('init_area', polygon_signed_area(local).abs().clamp(min=1e-6))

        # Shared spatial-temporal elastic warp field
        self.warp_net = SpatialTemporalWarpNet(hidden=64)

        # Learnable depth layer logits (uniform init -> zero hand-coded depth rules!)
        self.depth_logits = nn.Parameter(torch.zeros(self.N, self.L))

        # Build smooth initial temporal presence & color curves across the B knots
        knot_ts = torch.linspace(0.0, 1.0, self.B)
        init_pres_knots = torch.zeros(self.N, self.B)
        init_rgb_knots = cols_t[:, None, :].repeat(1, self.B, 1)

        if mode == 'fixed_topo':
            init_pres_knots.fill_(1.0)
        else:
            # Interpolate presence linearly across the observed keyframe timestamps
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

        # Per-primitive B-spline trajectory knots
        self.knot_dcenter = nn.Parameter(torch.zeros(self.N, self.B, 2))
        self.knot_rot = nn.Parameter(torch.zeros(self.N, self.B))
        self.knot_harm = nn.Parameter(torch.zeros(self.N, self.B, self.n_basis, 2))
        self.knot_rgb_logit = nn.Parameter(_logit(init_rgb_knots, 0.02))

        if mode == 'alpha_fade':
            # Baseline: scale stays ~1, opacity encodes lifecycle (cross-fade)
            self.knot_scale_logit = nn.Parameter(torch.full((self.N, self.B, 2), _logit(torch.tensor(1.0 / 1.6)).item()))
            self.knot_alpha_logit = nn.Parameter(_logit(init_pres_knots.clamp(0.015, 0.985), 0.01))
        elif mode == 'fixed_topo':
            # Fixed-topology baseline: always opaque, free deformation
            self.knot_scale_logit = nn.Parameter(torch.full((self.N, self.B, 2), _logit(torch.tensor(1.0 / 1.6)).item()))
            self.knot_alpha_logit = nn.Parameter(torch.full((self.N, self.B), 3.5))
        else:
            # Ours (NDVF): geometric scale drives continuous appearance/disappearance; shapes stay opaque!
            s_init = (0.04 + 0.96 * init_pres_knots) / 1.6
            self.knot_scale_logit = nn.Parameter(_logit(s_init[:, :, None].repeat(1, 1, 2), 0.01))
            # Start crisp & opaque (alpha ~ 0.96)
            self.knot_alpha_logit = nn.Parameter(torch.full((self.N, self.B), 3.2))

        self.register_buffer('fourier_basis', build_circular_fourier_basis(self.K, fourier_modes))
        self.register_buffer('hard_order', torch.arange(self.N, dtype=torch.long))
        self.use_hard_order = (mode != 'ndvf')

    def forward(self, t_val: float):
        device = self.base_center.device
        w = smooth_basis_weights(t_val, self.B, device)  # [B]

        # Interpolate smooth per-primitive spline parameters at continuous t_val
        d_center = torch.einsum('b,nbd->nd', w, self.knot_dcenter)
        d_center = 0.35 * torch.tanh(d_center)
        scale_logit = torch.einsum('b,nbd->nd', w, self.knot_scale_logit)
        scale = 1.6 * torch.sigmoid(scale_logit)  # [N, 2] in (0, 1.6)
        rot = 0.65 * math.pi * torch.tanh(torch.einsum('b,nb->n', w, self.knot_rot))
        harm = 0.07 * torch.tanh(torch.einsum('b,nbmd->nmd', w, self.knot_harm))
        rgb = torch.sigmoid(torch.einsum('b,nbc->nc', w, self.knot_rgb_logit))
        alpha_raw = torch.sigmoid(torch.einsum('b,nb->n', w, self.knot_alpha_logit))

        if self.mode == 'ndvf':
            # Keep visible primitives crisp & opaque; smooth fade ONLY once geometric scale collapses
            s_mean = scale.mean(dim=-1)
            collapse_gate = torch.sigmoid((s_mean - 0.14) * 40.0)
            # Restrict raw opacity to stay high unless strongly pushed by loss
            alpha_crisp = torch.sigmoid(3.2 + 0.6 * torch.einsum('b,nb->n', w, self.knot_alpha_logit - 3.2))
            alpha = alpha_crisp * collapse_gate
        else:
            alpha = alpha_raw

        # Smooth circular-harmonic local contour deformation
        d_local = torch.einsum('km,nmd->nkd', self.fourier_basis, harm)
        local = self.base_local + d_local

        # Shared spatial-temporal warp at each primitive center
        warp_dx = self.warp_net(self.base_center.detach(), t_val)

        # Apply scale + rotation + shared warp + local residual translation
        cos_r, sin_r = torch.cos(rot), torch.sin(rot)
        scaled = local * scale[:, None, :]
        rx = scaled[..., 0] * cos_r[:, None] - scaled[..., 1] * sin_r[:, None]
        ry = scaled[..., 0] * sin_r[:, None] + scaled[..., 1] * cos_r[:, None]
        pts = torch.stack([rx, ry], dim=-1) + (self.base_center + warp_dx + d_center)[:, None, :]

        return pts, rgb, alpha, scale, local

    def harden_depth_order(self):
        with torch.no_grad():
            layer_idx = self.depth_logits.argmax(dim=-1)
            base_area = polygon_signed_area(self.base_local).abs()
            sort_key = layer_idx.float() * 100.0 - base_area * 10.0
            self.hard_order = torch.argsort(sort_key)
            self.use_hard_order = True
        return layer_idx.cpu().numpy()

    def _diffvg_render_subset(self, pts_px, rgba, size, samples, seed, background):
        M = pts_px.shape[0]
        if M == 0:
            if background is None:
                return torch.zeros((size, size, 4), dtype=torch.float32) + 0.0 * (pts_px.sum() + rgba.sum())
            return background.clone() + 0.0 * (pts_px.sum() + rgba.sum())

        counts = torch.ones(self.K, dtype=torch.int32)
        mid = (pts_px + pts_px.roll(1, dims=1)) * 0.5
        packed = torch.stack((mid, pts_px), dim=2).flatten(1, 2).contiguous()

        shapes, groups = [], []
        for i in range(M):
            shapes.append(vg.Path(counts, packed[i], is_closed=True, stroke_width=torch.tensor(0.0)))
            groups.append(vg.ShapeGroup(torch.tensor([i], dtype=torch.int32), fill_color=rgba[i], use_even_odd_rule=False))

        scene = vg.RenderFunction.serialize_scene(size, size, shapes, groups)
        return vg.RenderFunction.apply(size, size, samples, samples, int(seed), background, *scene)

    def render(self, t_val: float, size: int = 128, samples: int = 1, seed: int = 0, tau: float = 0.5):
        pts, rgb, alpha, scale, local = self.forward(t_val)
        pts_px = pts * float(size)

        # Only skip truly sub-pixel or invisible shapes (keep generous threshold during training so gradients flow!)
        with torch.no_grad():
            extent = (pts_px.amax(dim=1) - pts_px.amin(dim=1)).amax(dim=-1)
            vis_geom = extent > 0.20

        if self.use_hard_order:
            order = self.hard_order
            pts_o = pts_px[order]
            rgb_o = rgb[order]
            alpha_o = alpha[order]
            vis_o = vis_geom[order] & (alpha_o.detach() > 0.008)
            idx = vis_o.nonzero(as_tuple=False).flatten()
            rgba_sub = torch.cat([rgb_o[idx], alpha_o[idx, None]], dim=-1).contiguous()
            white = torch.ones((size, size, 4), dtype=torch.float32)
            im = self._diffvg_render_subset(pts_o[idx], rgba_sub, size, samples, seed, white)
            return im[..., :3].clamp(0.0, 1.0), (pts, rgb, alpha, scale, local)
        else:
            pi = F.softmax(self.depth_logits / tau, dim=-1)  # [N, L]
            one_minus = (1.0 - 0.998 * alpha[:, None]).clamp(min=1e-4)
            a_eff = 1.0 - torch.pow(one_minus, pi)  # exact alpha conservation across layers

            canvas = torch.ones((size, size, 3), dtype=torch.float32)
            for l in range(self.L):
                al = a_eff[:, l]
                active = vis_geom & (al.detach() > 0.008)
                idx = active.nonzero(as_tuple=False).flatten()
                if len(idx) == 0:
                    continue
                rgba_l = torch.cat([rgb[idx], al[idx, None]], dim=-1).contiguous()
                layer_out = self._diffvg_render_subset(pts_px[idx], rgba_l, size, samples, seed + l * 17, None)
                c_l = layer_out[..., :3]
                a_l = layer_out[..., 3:4].clamp(0.0, 1.0)
                canvas = canvas * (1.0 - a_l) + c_l * a_l
            return canvas.clamp(0.0, 1.0), (pts, rgb, alpha, scale, local)

    @torch.no_grad()
    def export_svg(self, t_val: float, view_size: int = 320, min_alpha: float = 0.03, min_extent: float = 0.8):
        pts, rgb, alpha, _, _ = self.forward(t_val)
        order = self.hard_order if self.use_hard_order else torch.arange(self.N)
        pts_px = (pts[order] * view_size).cpu().numpy()
        rgb_np = rgb[order].cpu().numpy()
        alpha_np = alpha[order].cpu().numpy()

        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_size} {view_size}" width="{view_size}" height="{view_size}">',
            f'  <rect width="{view_size}" height="{view_size}" fill="#ffffff"/>',
        ]
        n_active = 0
        for i in range(len(order)):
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
            lines.append(f'  <path id="prim_{int(order[i]):03d}" fill="#{r:02x}{g:02x}{b:02x}"{op_attr} d="{" ".join(parts)}"/>')
            n_active += 1
        lines.append('</svg>')
        return '\n'.join(lines), n_active
