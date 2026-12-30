"""Universal Hybrid Agent-Kinematic + DiffVG High-Frequency Residual Vector Engine (HybridKinematicNDVF).

Separates continuous multi-attribute vector editing cleanly into TWO coupled differentiable layers:
  1. Macro Motion & Semantic Continuity (Agent-Planned Kinematic Scaffold):
     Driven purely by a declarative scene program built from 5 domain-agnostic vector motion laws:
       - `static_poly`    : Stationary anchor/frame shape with learnable subtle contour & lighting tint
       - `clipped_fill`   : Differentiable monotonic level-set clipped inside any y-monotone container
                            cavity (xL(y), xR(y)) with curved elliptical meniscus & surface ripples
       - `rigid_track`    : Single persistent part with large-displacement C1 translation/rotation/scale
                            trajectory (eliminates IoU=0 pop-in/pop-out swaps on cork/sun/moon/rocket)
       - `chromatic_poly` : Persistent silhouette with C1 perceptual color spline across attributes
       - `emergent_detail`: Topology-varying details (bubbles clipped inside a `clipped_fill` liquid,
                            steam wisps, stars, arcane plume, chimney smoke, snowdrifts, light glow)
  2. High-Frequency Appearance & Detail Residual (Learned O(D*B) Neural Residual Bank):
     A compact bank of N_res free DiffVG primitives initialized directly from the Step-0 pixel residuals
     |I_diffusion - I_scaffold| across the active Diffusion anchors, jointly refined end-to-end with
     all macro spline parameters under pyramid image loss + anti-ghosting collapse gate!
"""
import json
import math
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
import torch.nn as nn

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing')
DIFFVG_DIR = ROOT / 'obamify_svg_lab' / 'research' / 'diffvg'
if str(DIFFVG_DIR) not in sys.path:
    sys.path.insert(0, str(DIFFVG_DIR))
import pydiffvg as vg

vg.set_use_gpu(False)

from model_2d import cubic_bspline_weights, FactorizedNDVF2D, polygon_signed_area, loop_laplacian


def hermite_eval_1d(knots_1d: torch.Tensor, t_val: float) -> torch.Tensor:
    """Evaluate a 1D C1 Hermite partition-of-unity spline at t_val in [0, 1]."""
    B = knots_1d.shape[0]
    w = cubic_bspline_weights(t_val, B, knots_1d.device)
    if knots_1d.ndim == 1:
        return (w * knots_1d).sum()
    return torch.einsum('b,b...->...', w, knots_1d)


def hermite_eval_2d(grid_2d: torch.Tensor, u_val: float, v_val: float) -> torch.Tensor:
    """Evaluate a 2D (Bu, Bv, ...) C1 Hermite spline at (u_val, v_val) in [0, 1]^2."""
    Bu, Bv = grid_2d.shape[0], grid_2d.shape[1]
    wu = cubic_bspline_weights(u_val, Bu, grid_2d.device)
    wv = cubic_bspline_weights(v_val, Bv, grid_2d.device)
    if grid_2d.ndim == 2:
        return torch.einsum('a,b,ab->', wu, wv, grid_2d)
    return torch.einsum('a,b,ab...->...', wu, wv, grid_2d)


def smoothstep_t(x: torch.Tensor, e0: float, e1: float) -> torch.Tensor:
    t = ((x - e0) / max(e1 - e0, 1e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def interp_cavity_1d(y_vals: torch.Tensor, y_grid: torch.Tensor, x_grid: torch.Tensor) -> torch.Tensor:
    """Differentiable piecewise-linear interpolation of container wall x(y) along y_grid (ascending)."""
    y_c = y_vals.clamp(y_grid[0], y_grid[-1])
    # Find upper segment index
    idx = torch.searchsorted(y_grid, y_c).clamp(1, len(y_grid) - 1)
    y0, y1 = y_grid[idx - 1], y_grid[idx]
    x0, x1 = x_grid[idx - 1], x_grid[idx]
    frac = (y_c - y0) / (y1 - y0).clamp(min=1e-6)
    return x0 + frac * (x1 - x0)


class ClippedFillLayer(nn.Module):
    """Differentiable monotonic container-clipped liquid/fill body + elliptical 3D meniscus + optional inner glow."""
    def __init__(self, spec: dict):
        super().__init__()
        self.name = spec['name']
        self.layer_id = spec['id']
        self.register_buffer('y_grid', torch.tensor(spec['cavity_y'], dtype=torch.float32))
        self.register_buffer('xL_grid', torch.tensor(spec['cavity_xL'], dtype=torch.float32))
        self.register_buffer('xR_grid', torch.tensor(spec['cavity_xR'], dtype=torch.float32))
        self.y_top = float(spec['cavity_y'][0])
        self.y_bot = float(spec['cavity_y'][-1])

        # Monotonic fill height curve h(u) or h(v) in [0, 1] (optionally draining via invert_fill=True!)
        self.fill_axis = spec.get('fill_axis', 'u')
        self.invert_fill = bool(spec.get('invert_fill', False))
        self.register_buffer('init_h_u', torch.tensor(spec['h_u'], dtype=torch.float32))
        self.dh_u = nn.Parameter(torch.zeros_like(self.init_h_u))

        # Body color (5x5 RGB), Meniscus top highlight color (5x5 RGB), optional Core glow color & gate
        self.register_buffer('init_body_rgb', torch.tensor(spec['body_rgb'], dtype=torch.float32))
        self.register_buffer('init_men_rgb', torch.tensor(spec['meniscus_rgb'], dtype=torch.float32))
        self.d_body_rgb = nn.Parameter(torch.zeros_like(self.init_body_rgb))
        self.d_men_rgb = nn.Parameter(torch.zeros_like(self.init_men_rgb))

        self.men_ry_scale = float(spec.get('meniscus_ry', 0.022))
        # Subtle learnable Fourier surface wave ripples (3 harmonics along meniscus)
        self.ripple = nn.Parameter(torch.zeros(5, 5, 3))

        self.has_core = bool(spec.get('has_core', False))
        if self.has_core:
            self.register_buffer('init_core_rgb', torch.tensor(spec['core_rgb'], dtype=torch.float32))
            self.register_buffer('init_core_vis', torch.tensor(spec['core_vis'], dtype=torch.float32))
            self.d_core_rgb = nn.Parameter(torch.zeros_like(self.init_core_rgb))
            self.core_scale = nn.Parameter(torch.tensor(float(spec.get('core_scale', 0.72))))

    def get_surface_y(self, u: float, v: float):
        axis_val = u if self.fill_axis == 'u' else v
        h_knots = (self.init_h_u + 0.08 * torch.tanh(self.dh_u)).clamp(0.01, 0.99)
        if self.invert_fill:
            # Enforce strict monotonic decreasing along axis (e.g. draining top bulb of hourglass!)
            h_rev, _ = torch.cummax(h_knots.flip(0), dim=0)
            h_mono = h_rev.flip(0)
        else:
            h_mono, _ = torch.cummax(h_knots, dim=0)
        h = hermite_eval_1d(h_mono, axis_val)
        y_surf = self.y_bot - h * (self.y_bot - self.y_top)
        return y_surf, h

    def build_primitives(self, u: float, v: float):
        dev = self.y_grid.device
        y_surf, h = self.get_surface_y(u, v)

        # Sample 9 levels from y_surf down to y_bot along left & right inner cavity walls
        t_wall = torch.linspace(0.0, 1.0, 9, device=dev)
        ys_wall = y_surf + t_wall * (self.y_bot - y_surf)
        xL_w = interp_cavity_1d(ys_wall, self.y_grid, self.xL_grid)
        xR_w = interp_cavity_1d(ys_wall, self.y_grid, self.xR_grid)

        # Curved meniscus along top (5 interior points from xR[0] -> xL[0])
        rip = 0.008 * torch.tanh(hermite_eval_2d(self.ripple, u, v))
        t_top = torch.linspace(0.15, 0.85, 5, device=dev)
        x_top = xR_w[0] + t_top * (xL_w[0] - xR_w[0])
        bow = self.men_ry_scale * 0.45 * torch.sin(math.pi * t_top)
        wave = rip[0] * torch.sin(math.pi * t_top) + rip[1] * torch.sin(2.0 * math.pi * t_top) + rip[2] * torch.sin(3.0 * math.pi * t_top)
        y_top_pts = y_surf + bow + wave

        # Assemble closed CCW polygon (23 pts): left wall down -> bottom -> right wall up -> top meniscus right-to-left
        pts_left = torch.stack([xL_w, ys_wall], dim=-1)                # 9
        pts_right = torch.stack([xR_w.flip(0), ys_wall.flip(0)], dim=-1)  # 9 (preserve flat bottom-right corner!)
        pts_top = torch.stack([x_top, y_top_pts], dim=-1)              # 5
        body_pts = torch.cat([pts_left, pts_right, pts_top], dim=0)    # 23

        body_rgb = (hermite_eval_2d(self.init_body_rgb, u, v) + 0.25 * torch.tanh(hermite_eval_2d(self.d_body_rgb, u, v))).clamp(0.0, 1.0)
        men_rgb = (hermite_eval_2d(self.init_men_rgb, u, v) + 0.25 * torch.tanh(hermite_eval_2d(self.d_men_rgb, u, v))).clamp(0.0, 1.0)
        # Cleanly vanish when chamber drains to near-empty (e.g., hourglass top chamber at u=1.0!)
        fill_alpha = torch.sigmoid((h - 0.035) * 65.0)
        if float(fill_alpha.detach().item()) < 0.02:
            return [], y_surf

        out = [(body_pts, body_rgb, fill_alpha, True)]

        # Optional glowing inner core clipped strictly below y_surf!
        if self.has_core:
            c_vis = hermite_eval_2d(self.init_core_vis, u, v).clamp(0.0, 1.0)
            if float(c_vis.detach().item()) > 0.04:
                core_rgb = (hermite_eval_2d(self.init_core_rgb, u, v) + 0.25 * torch.tanh(hermite_eval_2d(self.d_core_rgb, u, v))).clamp(0.0, 1.0)
                ang = torch.linspace(0.0, 2.0 * math.pi, 17, device=dev)[:-1]
                depth = (self.y_bot - y_surf).clamp(min=0.02)
                cy_c = y_surf + 0.56 * depth
                ry_c = (0.38 * depth * c_vis).clamp(max=0.14)
                xL_m = interp_cavity_1d(cy_c.unsqueeze(0), self.y_grid, self.xL_grid)[0]
                xR_m = interp_cavity_1d(cy_c.unsqueeze(0), self.y_grid, self.xR_grid)[0]
                cx_c = 0.5 * (xL_m + xR_m)
                rx_c = 0.44 * (xR_m - xL_m) * self.core_scale.clamp(0.35, 0.92) * c_vis
                c_pts = torch.stack([cx_c + rx_c * torch.cos(ang), cy_c + ry_c * torch.sin(ang)], dim=-1)
                # Gate core opacity cleanly so it emerges via growth (0 ghosting!)
                c_alpha = torch.sigmoid((c_vis - 0.10) * 55.0)
                out.append((c_pts, core_rgb, c_alpha, True))

        # Crisp 3D top meniscus ellipse hugging [xL_w[0], xR_w[0]] at y_surf!
        ang16 = torch.linspace(0.0, 2.0 * math.pi, 17, device=dev)[:-1]
        cx_m = 0.5 * (xL_w[0] + xR_w[0])
        rx_m = (0.5 * (xR_w[0] - xL_w[0])).clamp(min=0.01)
        ry_m = (self.men_ry_scale * (0.45 + 0.55 * (rx_m / 0.20).clamp(0.2, 1.0)))
        men_pts = torch.stack([cx_m + rx_m * torch.cos(ang16), y_surf + ry_m * torch.sin(ang16)], dim=-1)
        out.append((men_pts, men_rgb, fill_alpha, True))

        return out, y_surf


class KinematicPartLayer(nn.Module):
    """Universal differentiable vector part covering static_poly, rigid_track, chromatic_poly, and emergent_detail."""
    def __init__(self, spec: dict):
        super().__init__()
        self.name = spec['name']
        self.kind = spec['kind']  # static_poly | rigid_track | chromatic_poly | emergent_detail
        self.liquid_ref = spec.get('liquid_ref', None)
        self.liquid_rel_f = float(spec.get('liquid_rel_f', 0.5))
        self.liquid_rel_x = float(spec.get('liquid_rel_x', 0.0))  # [-0.7, 0.7] fraction of half-width
        self.use_bspline = bool(spec.get('smooth', True))

        pts = np.asarray(spec['pts'], dtype=np.float32)  # (K, 2)
        # Optional explicit pivot (e.g. pot soil base for bonsai, lantern room for beam, firepit base for flames!)
        center = np.asarray(spec['pivot'], dtype=np.float32) if 'pivot' in spec else pts.mean(axis=0)
        local = pts - center[None, :]
        self.register_buffer('init_center', torch.tensor(center, dtype=torch.float32))
        self.register_buffer('init_local', torch.tensor(local, dtype=torch.float32))
        self.d_local = nn.Parameter(torch.zeros_like(self.init_local))

        # 5x5 splines for tx, ty, rot, sx, sy, rgb, vis
        def reg_grid(key, default_val):
            if key in spec:
                t = torch.tensor(spec[key], dtype=torch.float32)
            else:
                t = torch.full((5, 5), float(default_val), dtype=torch.float32)
            self.register_buffer('init_' + key, t)

        reg_grid('tx', 0.0)
        reg_grid('ty', 0.0)
        reg_grid('rot', 0.0)
        reg_grid('sx', 1.0)
        reg_grid('sy', 1.0)
        reg_grid('vis', 1.0)
        self.register_buffer('init_rgb', torch.tensor(spec['rgb'], dtype=torch.float32))  # (5, 5, 3)

        # Compact learnable O(D*B) DiffVG residuals (5 + 5 knots, linear in dimension!)
        self.d_tx_u = nn.Parameter(torch.zeros(5))
        self.d_tx_v = nn.Parameter(torch.zeros(5))
        self.d_ty_u = nn.Parameter(torch.zeros(5))
        self.d_ty_v = nn.Parameter(torch.zeros(5))
        self.d_rot_u = nn.Parameter(torch.zeros(5))
        self.d_rot_v = nn.Parameter(torch.zeros(5))
        self.d_sc_u = nn.Parameter(torch.zeros(5, 2))
        self.d_sc_v = nn.Parameter(torch.zeros(5, 2))
        self.d_rgb_u = nn.Parameter(torch.zeros(5, 3))
        self.d_rgb_v = nn.Parameter(torch.zeros(5, 3))
        self.max_alpha = float(spec.get('max_alpha', 1.0))

    def build_primitive(self, u: float, v: float, liquid_states: dict):
        vis = hermite_eval_2d(self.init_vis, u, v).clamp(0.0, 1.0)
        if float(vis.detach().item()) < 0.03:
            return None

        tx = hermite_eval_2d(self.init_tx, u, v) + 0.035 * torch.tanh(hermite_eval_1d(self.d_tx_u, u) + hermite_eval_1d(self.d_tx_v, v))
        ty = hermite_eval_2d(self.init_ty, u, v) + 0.035 * torch.tanh(hermite_eval_1d(self.d_ty_u, u) + hermite_eval_1d(self.d_ty_v, v))
        rot = hermite_eval_2d(self.init_rot, u, v) + 0.25 * torch.tanh(hermite_eval_1d(self.d_rot_u, u) + hermite_eval_1d(self.d_rot_v, v))
        dsc = 0.22 * torch.tanh(hermite_eval_1d(self.d_sc_u, u) + hermite_eval_1d(self.d_sc_v, v))

        # Scale-gated crisp emergence (zero semi-transparent ghosting for solid emergent shapes!)
        if self.max_alpha >= 0.95:
            scale_gate = vis
            sx = (hermite_eval_2d(self.init_sx, u, v) * (1.0 + dsc[0]) * scale_gate).clamp(min=0.005)
            sy = (hermite_eval_2d(self.init_sy, u, v) * (1.0 + dsc[1]) * scale_gate).clamp(min=0.005)
            alpha = torch.sigmoid((vis - 0.10) * 55.0)
        else:
            # Explicit translucent physical overlay (e.g., glass reflection or soft window light spill!)
            sx = (hermite_eval_2d(self.init_sx, u, v) * (1.0 + dsc[0])).clamp(min=0.01)
            sy = (hermite_eval_2d(self.init_sy, u, v) * (1.0 + dsc[1])).clamp(min=0.01)
            alpha = vis * self.max_alpha

        local = self.init_local + 0.015 * torch.tanh(self.d_local)
        cos_r, sin_r = torch.cos(rot), torch.sin(rot)
        lx = local[:, 0] * sx
        ly = local[:, 1] * sy
        rx = lx * cos_r - ly * sin_r
        ry = lx * sin_r + ly * cos_r

        if self.liquid_ref is not None and self.liquid_ref in liquid_states:
            # Constrain bubble strictly inside the current rising liquid level [y_surf, y_bot]!
            fl = liquid_states[self.liquid_ref]
            y_surf, y_bot = fl['y_surf'], fl['y_bot']
            depth = (y_bot - y_surf).clamp(min=0.025)
            cy = y_bot - self.liquid_rel_f * depth + 0.015 * ty
            xL = interp_cavity_1d(cy.unsqueeze(0), fl['y_grid'], fl['xL_grid'])[0]
            xR = interp_cavity_1d(cy.unsqueeze(0), fl['y_grid'], fl['xR_grid'])[0]
            cx = 0.5 * (xL + xR) + self.liquid_rel_x * 0.42 * (xR - xL) + 0.015 * tx
        else:
            cx = self.init_center[0] + tx
            cy = self.init_center[1] + ty

        pts = torch.stack([rx + cx, ry + cy], dim=-1)
        rgb = (hermite_eval_2d(self.init_rgb, u, v) + 0.22 * torch.tanh(hermite_eval_1d(self.d_rgb_u, u) + hermite_eval_1d(self.d_rgb_v, v))).clamp(0.0, 1.0)
        return (pts, rgb, alpha, self.use_bspline)


class HybridKinematicNDVF(nn.Module):
    """Unified Hybrid Agent-Kinematic Scaffold + Learned O(D*B) Neural High-Frequency Residual Field."""
    def __init__(self, scene_program: dict, residual_bank: dict = None):
        super().__init__()
        self.case = scene_program['case']
        self.clip_circle = scene_program.get('clip_circle', None)  # Optional [cx, cy, r]
        self.layer_order = []
        self.fills = nn.ModuleDict()
        self.parts = nn.ModuleDict()

        for item in scene_program['layers']:
            lid = item['id']
            if item['kind'] == 'clipped_fill':
                self.fills[lid] = ClippedFillLayer(item)
                self.layer_order.append(('fill', lid))
            else:
                self.parts[lid] = KinematicPartLayer(item)
                self.layer_order.append(('part', lid))

        # Optional Learned High-Frequency Neural Residual Bank (O(D*B) additive_only NDVF!)
        self.has_residual = residual_bank is not None and len(residual_bank['primitives']) > 0
        if self.has_residual:
            prims = residual_bank['primitives']
            self.residual_ndvf = FactorizedNDVF2D(
                init_pts=np.array([p['pts'] for p in prims], dtype=np.float32),
                init_colors=np.array([p['color'] for p in prims], dtype=np.float32),
                presence=np.array([p['presence'] for p in prims], dtype=np.float32),
                anchor_coords=np.array(residual_bank['anchor_coords'], dtype=np.float32),
                anchor_colors=[p.get('anchor_color', {}) for p in prims],
                mode='additive_only',
                B=5,
                color_delta_bound=0.45,
            )
        else:
            self.residual_ndvf = None

    def collect_primitives(self, u: float, v: float, include_residual: bool = True):
        prim_list = []  # list of (pts (K,2), rgb (3,), alpha (), smooth_bool, is_res_bool)
        liquid_states = {}

        for ltype, lid in self.layer_order:
            if ltype == 'fill':
                fl = self.fills[lid]
                items, y_surf = fl.build_primitives(u, v)
                liquid_states[lid] = {'y_surf': y_surf, 'y_bot': fl.y_bot, 'y_grid': fl.y_grid, 'xL_grid': fl.xL_grid, 'xR_grid': fl.xR_grid}
                for pts, rgb, alpha, sm in items:
                    prim_list.append((pts, rgb, alpha, sm, False))
            else:
                res = self.parts[lid].build_primitive(u, v, liquid_states)
                if res is not None:
                    pts, rgb, alpha, sm = res
                    prim_list.append((pts, rgb, alpha, sm, False))

        # Append learned high-frequency neural residual primitives!
        res_aux = None
        if include_residual and self.has_residual:
            r_pts, r_rgb, r_alpha, r_scale, r_local = self.residual_ndvf.forward(u, v)
            res_aux = (r_pts, r_rgb, r_alpha, r_scale, r_local)
            for i in range(self.residual_ndvf.N):
                if float(r_alpha[i].detach().item()) > 0.015:
                    prim_list.append((r_pts[i], r_rgb[i], r_alpha[i], True, True))

        return prim_list, res_aux

    def render(self, u: float, v: float, size: int = 160, samples: int = 1, seed: int = 0, include_residual: bool = True):
        prim_list, res_aux = self.collect_primitives(u, v, include_residual=include_residual)
        white = torch.ones((size, size, 4), dtype=torch.float32)

        shapes, groups = [], []
        idx_out = 0
        for pts, rgb, alpha, smooth, _ in prim_list:
            pts_px = pts * float(size)
            with torch.no_grad():
                ext = (pts_px.amax(dim=0) - pts_px.amin(dim=0)).amax().item()
                a_v = float(alpha.detach().item())
            if ext < 0.35 or a_v < 0.01:
                continue
            K = pts_px.shape[0]
            if smooth:
                counts = torch.ones(K, dtype=torch.int32)
                mid = (pts_px + pts_px.roll(1, dims=0)) * 0.5
                packed = torch.stack((mid, pts_px), dim=1).reshape(-1, 2).contiguous()
            else:
                counts = torch.zeros(K, dtype=torch.int32)
                packed = pts_px.contiguous()
            rgba = torch.cat([rgb, alpha.unsqueeze(0)], dim=0).contiguous()
            shapes.append(vg.Path(counts, packed, is_closed=True, stroke_width=torch.tensor(0.0)))
            groups.append(vg.ShapeGroup(torch.tensor([idx_out], dtype=torch.int32), fill_color=rgba, use_even_odd_rule=False))
            idx_out += 1

        if idx_out == 0:
            im = white[..., :3]
        else:
            scene = vg.RenderFunction.serialize_scene(size, size, shapes, groups)
            im = vg.RenderFunction.apply(size, size, samples, samples, int(seed), white, *scene)[..., :3].clamp(0.0, 1.0)

        # Clean analytic circular clip mask for medallion scenes (e.g. cottage!)
        if self.clip_circle is not None:
            cx, cy, rad = self.clip_circle
            yy, xx = torch.meshgrid(
                torch.linspace(0.0, 1.0, size, device=im.device),
                torch.linspace(0.0, 1.0, size, device=im.device),
                indexing='ij',
            )
            dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2 + 1e-8)
            mask = ((rad - dist) * (size * 0.8)).clamp(0.0, 1.0)[..., None]
            im = mask * im + (1.0 - mask) * 1.0

        return im, prim_list, res_aux

    @torch.no_grad()
    def export_svg(self, u: float, v: float, view_size: int = 320, include_residual: bool = True):
        prim_list, _ = self.collect_primitives(u, v, include_residual=include_residual)
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_size} {view_size}" width="{view_size}" height="{view_size}">',
            f'  <rect width="{view_size}" height="{view_size}" fill="#ffffff"/>',
        ]
        if self.clip_circle is not None:
            cx, cy, r = [x * view_size for x in self.clip_circle]
            lines.append(f'  <defs><clipPath id="medClip"><circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}"/></clipPath></defs>')
            lines.append('  <g clip-path="url(#medClip)">')

        n_act = 0
        for pts, rgb, alpha, smooth, _ in prim_list:
            a = float(alpha.item())
            if a < 0.03:
                continue
            p = (pts * view_size).cpu().numpy()
            if (p.max(axis=0) - p.min(axis=0)).max() < 0.8:
                continue
            K = len(p)
            if smooth:
                mid = 0.5 * (p + np.roll(p, 1, axis=0))
                parts = [f'M {mid[0,0]:.2f} {mid[0,1]:.2f}']
                for k in range(K):
                    nxt = mid[(k + 1) % K]
                    parts.append(f'Q {p[k,0]:.2f} {p[k,1]:.2f} {nxt[0]:.2f} {nxt[1]:.2f}')
                parts.append('Z')
            else:
                parts = [f'M {p[0,0]:.2f} {p[0,1]:.2f}'] + [f'L {p[k,0]:.2f} {p[k,1]:.2f}' for k in range(1, K)] + ['Z']
            r, g, b = [int(np.clip(round(c * 255), 0, 255)) for c in rgb.cpu().numpy()]
            op = '' if a > 0.98 else f' fill-opacity="{a:.3f}"'
            lines.append(f'  <path fill="#{r:02x}{g:02x}{b:02x}"{op} d="{" ".join(parts)}"/>')
            n_act += 1

        if self.clip_circle is not None:
            lines.append('  </g>')
        lines.append('</svg>')
        return '\n'.join(lines), n_act
