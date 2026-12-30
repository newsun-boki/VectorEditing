"""Factorized ANOVA Multi-Attribute Neural Dynamic Vector Field (FactorizedNDVF2D).

Parameterizes every vector primitive continuously over a 2D attribute plane (u, v) in [0, 1]^2 via:
  psi_i(u, v) = psi_i^(0) + psi_i^(u)(u) + psi_i^(v)(v) + psi_i^(uv)(u, v)
where:
  - psi_i^(u), psi_i^(v) are C2 cubic B-spline 1D main effects,
  - psi_i^(uv) is a regularized 2D tensor-product cubic B-spline interaction residual
    (zeroed in the `additive_only` ablation to quantify nonlinear coupling!),
  - Phi_theta(x, u, v) is a shared multi-attribute neural spatial warp network,
  - Opacity is scale-gated to keep all visible primitives opaque (zero cross-fade ghosting),
  - Scattered-anchor initialization solves closed-form 2D thin-plate smoothed B-spline fit
    over ANY subset of observed 2D anchors (4 corners, 5 quincunx, 6 active, 9 grid, etc.).
"""
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing')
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
    """Clamped interpolating-endpoint C2 cubic B-spline-like partition-of-unity basis (or tight local tent/smoothstep).

    Uses tight-support cubic Hermite / piecewise smoothstep partition of unity over B knots so
    knot k reaches exact weight 1.0 at t = k/(B-1) and 0.0 at all other knots -- completely
    eliminating cross-anchor presence leakage!
    """
    knots = torch.linspace(0.0, 1.0, B, device=device)
    spacing = 1.0 / max(B - 1, 1)
    u = ((float(t_val) - knots) / spacing).abs()
    # C1-smooth cubic Hermite hat: 1 - 3u^2 + 2u^3 for u < 1, 0 for u >= 1 (exact partition of unity & interpolating!)
    w = torch.where(u < 1.0, 1.0 - 3.0 * (u ** 2) + 2.0 * (u ** 3), torch.zeros_like(u))
    return w / w.sum().clamp(min=1e-8)


def fit_scattered_bspline_2d(anchor_coords: np.ndarray, values: np.ndarray, B: int = 5, reg_smooth: float = 0.08):
    """Closed-form 2D B-spline knot fit with 2D discrete-Laplacian thin-plate smoothing.

    Works for ANY scattered set of anchor_coords (M, 2) -> knots (B, B, D).
    """
    M = len(anchor_coords)
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    D = vals.shape[1]

    # Design matrix A: (M, B*B)
    A = np.zeros((M, B * B), dtype=np.float64)
    for m in range(M):
        wu = cubic_bspline_weights(float(anchor_coords[m, 0]), B, torch.device('cpu')).numpy()
        wv = cubic_bspline_weights(float(anchor_coords[m, 1]), B, torch.device('cpu')).numpy()
        A[m] = np.outer(wu, wv).reshape(-1)

    # First-order + second-order 2D smoothness penalty matrix R
    rows = []
    for iu in range(B):
        for iv in range(B):
            idx = iu * B + iv
            if iu + 1 < B:
                r = np.zeros(B * B); r[idx] = -1.0; r[(iu + 1) * B + iv] = 1.0
                rows.append(r * 0.45)
            if iv + 1 < B:
                r = np.zeros(B * B); r[idx] = -1.0; r[iu * B + (iv + 1)] = 1.0
                rows.append(r * 0.45)
            if 0 < iu < B - 1:
                r = np.zeros(B * B); r[(iu - 1) * B + iv] = 1.0; r[idx] = -2.0; r[(iu + 1) * B + iv] = 1.0
                rows.append(r * 1.0)
            if 0 < iv < B - 1:
                r = np.zeros(B * B); r[iu * B + (iv - 1)] = 1.0; r[idx] = -2.0; r[iu * B + (iv + 1)] = 1.0
                rows.append(r * 1.0)
            if iu + 1 < B and iv + 1 < B:
                # Cross-derivative twist penalty (encourages clean additive behavior in empty gaps!)
                r = np.zeros(B * B)
                r[idx] = 1.0
                r[(iu + 1) * B + iv] = -1.0
                r[iu * B + (iv + 1)] = -1.0
                r[(iu + 1) * B + (iv + 1)] = 1.0
                rows.append(r * 0.75)

    R = np.stack(rows, axis=0)
    H = A.T @ A + reg_smooth * (R.T @ R) + 1e-4 * np.eye(B * B)
    rhs = A.T @ vals
    sol = np.linalg.solve(H, rhs)  # (B*B, D)
    return sol.reshape(B, B, D).astype(np.float32)


class SpatialMultiAttrWarpNet(nn.Module):
    """Smooth coordinate MLP predicting coherent 2D spatial displacement Phi_theta(x, u, v)."""
    def __init__(self, hidden: int = 64, additive_only: bool = False):
        super().__init__()
        self.additive_only = additive_only
        if additive_only:
            self.net_u = self._make_branch(11, hidden)
            self.net_v = self._make_branch(11, hidden)
        else:
            self.net = self._make_branch(16, hidden)

    @staticmethod
    def _make_branch(in_dim: int, hidden: int):
        net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.normal_(net[-1].weight, std=1e-3)
        nn.init.zeros_(net[-1].bias)
        return net

    def forward(self, xy: torch.Tensor, u_val: float, v_val: float) -> torch.Tensor:
        N = xy.shape[0]
        u = torch.full((N, 1), float(u_val), dtype=xy.dtype, device=xy.device)
        v = torch.full((N, 1), float(v_val), dtype=xy.dtype, device=xy.device)
        xy_f = torch.cat([xy, torch.sin(math.pi * xy), torch.cos(math.pi * xy)], dim=-1)  # 6
        if self.additive_only:
            fu = torch.cat([xy_f, u, torch.sin(math.pi * u), torch.cos(math.pi * u),
                            torch.sin(2.0 * math.pi * u), torch.cos(2.0 * math.pi * u)], dim=-1)
            fv = torch.cat([xy_f, v, torch.sin(math.pi * v), torch.cos(math.pi * v),
                            torch.sin(2.0 * math.pi * v), torch.cos(2.0 * math.pi * v)], dim=-1)
            return 0.14 * float(u_val) * torch.tanh(self.net_u(fu)) + 0.14 * float(v_val) * torch.tanh(self.net_v(fv))
        feats = torch.cat([
            xy_f,
            u, torch.sin(math.pi * u), torch.cos(math.pi * u), torch.sin(2.0 * math.pi * u), torch.cos(2.0 * math.pi * u),
            v, torch.sin(math.pi * v), torch.cos(math.pi * v), torch.sin(2.0 * math.pi * v), torch.cos(2.0 * math.pi * v),
        ], dim=-1)  # 16
        amp = min(1.0, math.hypot(float(u_val), float(v_val)))
        return 0.18 * amp * torch.tanh(self.net(feats))


class FactorizedParam2D(nn.Module):
    """ANOVA-decomposed 2D cubic B-spline parameter field: base + main_u(u) + main_v(v) + interact_uv(u, v)."""
    def __init__(self, shape_prefix: tuple, B: int = 5, init_grid: torch.Tensor = None, additive_only: bool = False):
        super().__init__()
        self.B = B
        self.additive_only = additive_only
        # Decompose init_grid (N, B, B, ...) into mean + main_u + main_v + interaction residual!
        if init_grid is not None:
            base_init = init_grid.mean(dim=(1, 2))
            rem = init_grid - base_init[:, None, None]
            mu_init = rem.mean(dim=2)
            mv_init = rem.mean(dim=1)
            int_init = rem - mu_init[:, :, None] - mv_init[:, None, :]
        else:
            base_init = torch.zeros(shape_prefix)
            mu_init = torch.zeros((shape_prefix[0], B) + shape_prefix[1:])
            mv_init = torch.zeros((shape_prefix[0], B) + shape_prefix[1:])
            int_init = torch.zeros((shape_prefix[0], B, B) + shape_prefix[1:])

        self.base = nn.Parameter(base_init.clone())
        self.main_u = nn.Parameter(mu_init.clone())
        self.main_v = nn.Parameter(mv_init.clone())
        if additive_only:
            self.register_buffer('interact', torch.zeros_like(int_init))
        else:
            self.interact = nn.Parameter(int_init.clone())

    def forward(self, wu: torch.Tensor, wv: torch.Tensor) -> torch.Tensor:
        # wu, wv: (B,)
        # Handle arbitrary trailing dims beyond N
        nd = self.base.ndim
        if nd == 1:  # (N,)
            out = self.base + torch.einsum('b,nb->n', wu, self.main_u) + torch.einsum('b,nb->n', wv, self.main_v)
            if not self.additive_only:
                out = out + torch.einsum('a,b,nab->n', wu, wv, self.interact)
            return out
        elif nd == 2:  # (N, D)
            out = self.base + torch.einsum('b,nbd->nd', wu, self.main_u) + torch.einsum('b,nbd->nd', wv, self.main_v)
            if not self.additive_only:
                out = out + torch.einsum('a,b,nabd->nd', wu, wv, self.interact)
            return out
        elif nd == 3:  # (N, M, D)
            out = self.base + torch.einsum('b,nbmd->nmd', wu, self.main_u) + torch.einsum('b,nbmd->nmd', wv, self.main_v)
            if not self.additive_only:
                out = out + torch.einsum('a,b,nabmd->nmd', wu, wv, self.interact)
            return out
        raise ValueError(f'Unsupported ndim {nd}')

    def smoothness_and_interaction_reg(self):
        def d2(x, dim):
            if x.shape[dim] < 3:
                return torch.tensor(0.0, device=x.device)
            a = x.narrow(dim, 0, x.shape[dim] - 2)
            b = x.narrow(dim, 1, x.shape[dim] - 2)
            c = x.narrow(dim, 2, x.shape[dim] - 2)
            return (a + c - 2.0 * b).square().mean()

        def d1(x, dim):
            if x.shape[dim] < 2:
                return torch.tensor(0.0, device=x.device)
            return (x.narrow(dim, 1, x.shape[dim] - 1) - x.narrow(dim, 0, x.shape[dim] - 1)).square().mean()

        smooth = d2(self.main_u, 1) + d2(self.main_v, 1) + 0.15 * (d1(self.main_u, 1) + d1(self.main_v, 1))
        if not self.additive_only:
            smooth = smooth + d2(self.interact, 1) + d2(self.interact, 2)
            inter_l2 = self.interact.square().mean()
        else:
            inter_l2 = torch.tensor(0.0, device=self.base.device)
        return smooth, inter_l2


class FactorizedNDVF2D(nn.Module):
    def __init__(
        self,
        init_pts: np.ndarray,
        init_colors: np.ndarray,
        presence: np.ndarray,
        anchor_coords: np.ndarray,
        anchor_colors: list = None,
        mode: str = 'ndvf2d',
        B: int = 5,
        fourier_modes: int = 3,
        color_delta_bound: float = 0.55,
    ):
        super().__init__()
        self.N, self.K, _ = init_pts.shape
        self.mode = mode
        self.B = B
        self.M_harm = fourier_modes
        self.n_basis = 2 * fourier_modes + 1
        self.additive_only = (mode == 'additive_only')
        self.color_delta_bound = 0.85 if mode == 'fixed_topo_2d' else float(color_delta_bound)

        pts_t = torch.tensor(init_pts, dtype=torch.float32)
        centers = pts_t.mean(dim=1)
        local = pts_t - centers[:, None, :]

        self.base_center = nn.Parameter(centers.clone())
        self.base_local = nn.Parameter(local.clone())
        self.register_buffer('init_local_lap', loop_laplacian(local))
        self.warp_net = SpatialMultiAttrWarpNet(hidden=64, additive_only=self.additive_only)

        # Smooth 2D B-spline initialization from arbitrary scattered anchors!
        init_pres_grid = np.zeros((self.N, B, B), dtype=np.float32)
        init_rgb_grid = np.zeros((self.N, B, B, 3), dtype=np.float32)

        if mode == 'fixed_topo_2d':
            init_pres_grid.fill(1.0)
            init_rgb_grid[:] = init_colors[:, None, None, :]
        else:
            for i in range(self.N):
                # Tight interpolation (reg_smooth=0.008) prevents absent primitives from leaking into wrong states!
                p_fit = fit_scattered_bspline_2d(anchor_coords, presence[i], B=B, reg_smooth=0.008)[..., 0]
                p_fit = np.clip(p_fit, 0.0, 1.0)
                # Sharpen low-presence tails so absent anchor states stay cleanly below the 0.11 collapse gate!
                init_pres_grid[i] = np.where(p_fit < 0.22, p_fit * 0.15, p_fit ** 1.25)
                if anchor_colors is not None and len(anchor_colors[i]) >= 2:
                    obs_idx = sorted(int(k) for k in anchor_colors[i].keys())
                    obs_xy = anchor_coords[obs_idx]
                    obs_c = np.array([anchor_colors[i][str(k)] for k in obs_idx], dtype=np.float32)
                    c_fit = fit_scattered_bspline_2d(obs_xy, obs_c, B=B, reg_smooth=0.04)
                    init_rgb_grid[i] = np.clip(c_fit, 0.0, 1.0)
                else:
                    init_rgb_grid[i] = init_colors[i][None, None, :]

        init_rgb_t = torch.from_numpy(init_rgb_grid)
        if self.additive_only:
            # Project initial color field strictly onto ANOVA main effects (zero 2D interaction!)
            m0 = init_rgb_t.mean(dim=(1, 2), keepdim=True)
            rem = init_rgb_t - m0
            init_rgb_t = (m0 + rem.mean(dim=2, keepdim=True) + rem.mean(dim=1, keepdim=True)).clamp(0.0, 1.0)
        self.register_buffer('init_rgb_grid', init_rgb_t)
        pres_t = torch.from_numpy(init_pres_grid)

        self.dcenter = FactorizedParam2D((self.N, 2), B=B, additive_only=self.additive_only)
        self.rot = FactorizedParam2D((self.N,), B=B, additive_only=self.additive_only)
        self.harm = FactorizedParam2D((self.N, self.n_basis, 2), B=B, additive_only=self.additive_only)
        self.drgb = FactorizedParam2D((self.N, 3), B=B, additive_only=self.additive_only)

        if mode == 'alpha_fade_2d':
            s_grid = torch.full((self.N, B, B, 2), _logit(torch.tensor(1.0 / 1.6)).item())
            a_grid = _logit(pres_t.clamp(0.015, 0.985), 0.01)
        elif mode == 'fixed_topo_2d':
            s_grid = torch.full((self.N, B, B, 2), _logit(torch.tensor(1.0 / 1.6)).item())
            a_grid = torch.full((self.N, B, B), 3.5)
        else:
            s_init = (0.025 + 0.975 * pres_t) / 1.6
            s_grid = _logit(s_init[..., None].repeat(1, 1, 1, 2), 0.01)
            a_grid = torch.full((self.N, B, B), 3.6)

        self.scale_logit = FactorizedParam2D((self.N, 2), B=B, init_grid=s_grid, additive_only=self.additive_only)
        self.alpha_logit = FactorizedParam2D((self.N,), B=B, init_grid=a_grid, additive_only=self.additive_only)
        self.register_buffer('fourier_basis', build_circular_fourier_basis(self.K, fourier_modes))

    def forward(self, u_val: float, v_val: float):
        device = self.base_center.device
        wu = cubic_bspline_weights(u_val, self.B, device)
        wv = cubic_bspline_weights(v_val, self.B, device)

        d_center = 0.35 * torch.tanh(self.dcenter(wu, wv))
        scale = 1.6 * torch.sigmoid(self.scale_logit(wu, wv))
        rot = 0.65 * math.pi * torch.tanh(self.rot(wu, wv))
        harm = 0.075 * torch.tanh(self.harm(wu, wv))

        base_rgb = torch.einsum('a,b,nabc->nc', wu, wv, self.init_rgb_grid)
        d_rgb = self.color_delta_bound * torch.tanh(self.drgb(wu, wv))
        rgb = (base_rgb + d_rgb).clamp(0.0, 1.0)

        a_logit = self.alpha_logit(wu, wv)
        if self.mode in ('ndvf2d', 'additive_only'):
            s_mean = scale.mean(dim=-1)
            collapse_gate = torch.sigmoid((s_mean - 0.11) * 55.0)
            alpha_crisp = torch.sigmoid(3.5 + 0.4 * (a_logit - 3.6))
            alpha = alpha_crisp * collapse_gate
        else:
            alpha = torch.sigmoid(a_logit)

        d_local = torch.einsum('km,nmd->nkd', self.fourier_basis, harm)
        local = self.base_local + d_local
        warp_dx = self.warp_net(self.base_center.detach(), u_val, v_val)

        cos_r, sin_r = torch.cos(rot), torch.sin(rot)
        scaled = local * scale[:, None, :]
        rx = scaled[..., 0] * cos_r[:, None] - scaled[..., 1] * sin_r[:, None]
        ry = scaled[..., 0] * sin_r[:, None] + scaled[..., 1] * cos_r[:, None]
        pts = torch.stack([rx, ry], dim=-1) + (self.base_center + warp_dx + d_center)[:, None, :]
        return pts, rgb, alpha, scale, local

    def render(self, u_val: float, v_val: float, size: int = 128, samples: int = 1, seed: int = 0):
        pts, rgb, alpha, scale, local = self.forward(u_val, v_val)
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
    def export_svg(self, u_val: float, v_val: float, view_size: int = 320, min_alpha: float = 0.03, min_extent: float = 0.8):
        pts, rgb, alpha, _, _ = self.forward(u_val, v_val)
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
