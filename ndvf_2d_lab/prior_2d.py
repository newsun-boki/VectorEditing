"""2D Multi-Attribute Flow-SDF Prior & Unsupervised Path-Commutativity Uncertainty Engine.

Supports arbitrary scattered 2D anchor sets (4 corners, 5 quincunx, 5 axes-only, 6 active, 9 grid3x3)
using Delaunay Barycentric Flow-SDF Morphing and Symmetric Bilinear (u->v vs v->u) Commutative Fusion.
Computes an unsupervised 2D Uncertainty Map U(u, v) combining:
  1. Path-Commutativity Discrepancy ||I_{u->v} - I_{v->u}||_1 (or cyclic barycentric discrepancy), and
  2. Pairwise Bidirectional Flow-Warp Residual (detects abrupt topological/photometric transitions on edges).
"""
import cv2 as cv
import numpy as np
from scipy.spatial import Delaunay


def fg_mask(rgb: np.ndarray, thresh: float = 12.0) -> np.ndarray:
    dist = np.linalg.norm(255.0 - rgb.astype(np.float32), axis=2)
    m = (dist > thresh).astype(np.uint8)
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return m


def signed_distance(mask: np.ndarray) -> np.ndarray:
    dist_out = cv.distanceTransform(1 - mask, cv.DIST_L2, 5)
    dist_in = cv.distanceTransform(mask, cv.DIST_L2, 5)
    return dist_out - dist_in


def warp_img(img: np.ndarray, flow: np.ndarray, scale: float, border_val) -> np.ndarray:
    H, W = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv.remap(
        img,
        gx + flow[..., 0] * scale,
        gy + flow[..., 1] * scale,
        interpolation=cv.INTER_LINEAR,
        borderMode=cv.BORDER_CONSTANT,
        borderValue=border_val,
    )


def compute_bidirectional_flow(rgb_a: np.ndarray, rgb_b: np.ndarray):
    """Compute bidirectional DIS flow guided by luminance + foreground SDF, plus warp residual."""
    gray_a = cv.cvtColor(rgb_a, cv.COLOR_RGB2GRAY)
    gray_b = cv.cvtColor(rgb_b, cv.COLOR_RGB2GRAY)
    ma = fg_mask(rgb_a)
    mb = fg_mask(rgb_b)
    sdf_a = signed_distance(ma)
    sdf_b = signed_distance(mb)

    def sdf_u8(s):
        return np.clip(128.0 + s * 2.5, 0, 255).astype(np.uint8)

    cue_a = cv.addWeighted(gray_a, 0.55, sdf_u8(sdf_a), 0.45, 0.0)
    cue_b = cv.addWeighted(gray_b, 0.55, sdf_u8(sdf_b), 0.45, 0.0)

    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    flow_ab = cv.GaussianBlur(dis.calc(cue_a, cue_b, None), (7, 7), 1.5)
    flow_ba = cv.GaussianBlur(dis.calc(cue_b, cue_a, None), (7, 7), 1.5)

    # Photometric + silhouette warp residual (measures how hard/non-diffeomorphic a -> b is)
    ra = rgb_a.astype(np.float32) / 255.0
    rb = rgb_b.astype(np.float32) / 255.0
    wa_to_b = warp_img(ra, flow_ba, 1.0, (1.0, 1.0, 1.0))
    wb_to_a = warp_img(rb, flow_ab, 1.0, (1.0, 1.0, 1.0))
    warp_err = 0.5 * (float(np.abs(wa_to_b - rb).mean()) + float(np.abs(wb_to_a - ra).mean()))
    return flow_ab, flow_ba, sdf_a, sdf_b, warp_err


def flow_sdf_morph(rgb_a: np.ndarray, rgb_b: np.ndarray, s: float, flow_cache=None) -> np.ndarray:
    """Crisp non-ghosting Flow-SDF morph between rgb_a (s=0) and rgb_b (s=1)."""
    s = float(np.clip(s, 0.0, 1.0))
    if s <= 1e-4:
        return rgb_a.copy()
    if s >= 1.0 - 1e-4:
        return rgb_b.copy()

    if flow_cache is not None:
        flow_ab, flow_ba, sdf_a, sdf_b, _ = flow_cache
    else:
        flow_ab, flow_ba, sdf_a, sdf_b, _ = compute_bidirectional_flow(rgb_a, rgb_b)

    wa = warp_img(rgb_a.astype(np.float32), flow_ba, s, (255.0, 255.0, 255.0))
    wb = warp_img(rgb_b.astype(np.float32), flow_ab, 1.0 - s, (255.0, 255.0, 255.0))

    sa = warp_img(sdf_a, flow_ba, s, 40.0)
    sb = warp_img(sdf_b, flow_ab, 1.0 - s, 40.0)

    sdf_s = (1.0 - s) * sa + s * sb
    cov_s = np.clip(0.5 - sdf_s * 0.65, 0.0, 1.0)[..., None]

    va = np.clip(0.5 - sa * 0.5, 0.0, 1.0)[..., None]
    vb = np.clip(0.5 - sb * 0.5, 0.0, 1.0)[..., None]

    w_a = (1.0 - s) * (va + 0.05)
    w_b = s * (vb + 0.05)
    fg_rgb = (w_a * wa + w_b * wb) / (w_a + w_b + 1e-6)
    comp = cov_s * fg_rgb + (1.0 - cov_s) * 255.0
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def bilinear_commutative_2d(i00, i10, i01, i11, u: float, v: float, edge_caches=None):
    """Symmetric order-invariant 2D Flow-SDF morph on a unit cell + Path-Commutativity Discrepancy.

    Path A (u-then-v): morph horizontal edges at u, then morph vertically at v.
    Path B (v-then-u): morph vertical edges at v, then morph horizontally at u.
    Fused output: Flow-SDF midpoint between Path A and Path B (order-invariant, zero double-vision).
    Returns: (fused_rgb, comm_discrepancy_l1, img_uv, img_vu)
    """
    u = float(np.clip(u, 0.0, 1.0))
    v = float(np.clip(v, 0.0, 1.0))
    ec = edge_caches or {}

    if v <= 1e-4:
        im = flow_sdf_morph(i00, i10, u, ec.get('top'))
        return im, 0.0, im, im
    if v >= 1.0 - 1e-4:
        im = flow_sdf_morph(i01, i11, u, ec.get('bot'))
        return im, 0.0, im, im
    if u <= 1e-4:
        im = flow_sdf_morph(i00, i01, v, ec.get('left'))
        return im, 0.0, im, im
    if u >= 1.0 - 1e-4:
        im = flow_sdf_morph(i10, i11, v, ec.get('right'))
        return im, 0.0, im, im

    # Path A: u-then-v
    top_u = flow_sdf_morph(i00, i10, u, ec.get('top'))
    bot_u = flow_sdf_morph(i01, i11, u, ec.get('bot'))
    img_uv = flow_sdf_morph(top_u, bot_u, v)

    # Path B: v-then-u
    left_v = flow_sdf_morph(i00, i01, v, ec.get('left'))
    right_v = flow_sdf_morph(i10, i11, v, ec.get('right'))
    img_vu = flow_sdf_morph(left_v, right_v, u)

    comm_err = float(np.abs(img_uv.astype(np.float32) - img_vu.astype(np.float32)).mean() / 255.0)
    fused = flow_sdf_morph(img_uv, img_vu, 0.5)
    return fused, comm_err, img_uv, img_vu


class ScatteredPrior2D:
    """Synthesizes crisp 2D intermediate priors and unsupervised uncertainty over arbitrary 2D anchors.

    Automatically detects:
      - Regular 2x2 (corners4) or 3x3 (grid9) rectangular grids -> exact Symmetric Bilinear Flow-SDF
      - Axes-only (e.g. L-shape without (1,1)) -> outer-product additive extrapolation via nearest edge
      - Arbitrary scattered sets (quincunx5, active6, random6, ...) -> Delaunay Barycentric Flow-SDF
    """
    def __init__(self, anchor_coords: np.ndarray, anchor_rgbs: list):
        self.coords = np.asarray(anchor_coords, dtype=np.float64)  # (M, 2) in [0, 1]^2
        self.rgbs = [im.copy() for im in anchor_rgbs]
        self.M = len(self.rgbs)
        self._pair_cache = {}
        self._build_structure()

    def _get_pair(self, i: int, j: int):
        if i == j:
            return None
        key = (min(i, j), max(i, j))
        if key not in self._pair_cache:
            fab, fba, sa, sb, werr = compute_bidirectional_flow(self.rgbs[key[0]], self.rgbs[key[1]])
            self._pair_cache[key] = (fab, fba, sa, sb, werr)
        fab, fba, sa, sb, werr = self._pair_cache[key]
        if i < j:
            return (fab, fba, sa, sb, werr)
        return (fba, fab, sb, sa, werr)

    def _build_structure(self):
        # Check if coords form a clean tensor grid (2x2 or 3x3)
        us = np.unique(np.round(self.coords[:, 0], 4))
        vs = np.unique(np.round(self.coords[:, 1], 4))
        self.grid_map = {(round(float(c[0]), 4), round(float(c[1]), 4)): idx for idx, c in enumerate(self.coords)}
        self.is_rect_grid = (len(us) * len(vs) == self.M) and (len(us) >= 2) and (len(vs) >= 2)
        self.us, self.vs = us, vs
        # Always also build Delaunay triangulation when convex hull has area (for scattered / active sampling)
        self.tri = Delaunay(self.coords) if self.M >= 3 else None

    def query(self, u: float, v: float):
        """Return (prior_rgb, uncertainty_total, comm_err, warp_err) at (u, v) in [0, 1]^2."""
        u = float(np.clip(u, 0.0, 1.0))
        v = float(np.clip(v, 0.0, 1.0))

        # Exact hit on an observed anchor -> zero uncertainty
        dists = np.linalg.norm(self.coords - np.array([u, v]), axis=1)
        nearest = int(np.argmin(dists))
        if dists[nearest] < 1e-3:
            return self.rgbs[nearest].copy(), 0.0, 0.0, 0.0

        # Case 1: Clean rectangular grid (corners4 or grid9) -> exact Symmetric Bilinear Flow-SDF
        if self.is_rect_grid:
            iu = int(np.clip(np.searchsorted(self.us, u, side='right') - 1, 0, len(self.us) - 2))
            iv = int(np.clip(np.searchsorted(self.vs, v, side='right') - 1, 0, len(self.vs) - 2))
            u0, u1 = self.us[iu], self.us[iu + 1]
            v0, v1 = self.vs[iv], self.vs[iv + 1]
            tu = (u - u0) / max(u1 - u0, 1e-6)
            tv = (v - v0) / max(v1 - v0, 1e-6)

            idx00 = self.grid_map[(round(float(u0), 4), round(float(v0), 4))]
            idx10 = self.grid_map[(round(float(u1), 4), round(float(v0), 4))]
            idx01 = self.grid_map[(round(float(u0), 4), round(float(v1), 4))]
            idx11 = self.grid_map[(round(float(u1), 4), round(float(v1), 4))]

            ec = {
                'top': self._get_pair(idx00, idx10),
                'bot': self._get_pair(idx01, idx11),
                'left': self._get_pair(idx00, idx01),
                'right': self._get_pair(idx10, idx11),
            }
            fused, comm_err, _, _ = bilinear_commutative_2d(
                self.rgbs[idx00], self.rgbs[idx10], self.rgbs[idx01], self.rgbs[idx11], tu, tv, ec
            )
            # Weighted pairwise warp residual (fires strongly on difficult unobserved edges AND interior!)
            w00, w10 = (1.0 - tu) * (1.0 - tv), tu * (1.0 - tv)
            w01, w11 = (1.0 - tu) * tv, tu * tv
            warp_err = (
                (w00 * w10) * ec['top'][4]
                + (w01 * w11) * ec['bot'][4]
                + (w00 * w01) * ec['left'][4]
                + (w10 * w11) * ec['right'][4]
            ) * 4.0  # normalized so edge midpoint weight = 1.0
            unc = comm_err + 0.65 * warp_err
            return fused, float(unc), float(comm_err), float(warp_err)

        # Case 2: Scattered / Delaunay triangulation (quincunx5, active6, random6, axes5)
        simplex = int(self.tri.find_simplex(np.array([u, v])))
        if simplex >= 0:
            verts = self.tri.simplices[simplex]
            T = self.tri.transform[simplex, :2]
            r = self.tri.transform[simplex, 2]
            b = T.dot(np.array([u, v]) - r)
            bary = np.array([b[0], b[1], 1.0 - b[0] - b[1]], dtype=np.float64)
            bary = np.clip(bary, 0.0, 1.0)
            bary /= bary.sum()

            # Sort vertices by weight descending so degenerate edges are clean
            order = np.argsort(-bary)
            v0, v1, v2 = int(verts[order[0]]), int(verts[order[1]]), int(verts[order[2]])
            l0, l1, l2 = float(bary[order[0]]), float(bary[order[1]]), float(bary[order[2]])

            if l1 < 1e-3:
                return self.rgbs[v0].copy(), 0.0, 0.0, 0.0
            if l2 < 1e-3:
                p01 = self._get_pair(v0, v1)
                im = flow_sdf_morph(self.rgbs[v0], self.rgbs[v1], l1 / (l0 + l1), p01)
                werr = 4.0 * l0 * l1 * p01[4]
                return im, float(0.65 * werr), 0.0, float(werr)

            # Symmetric 2-ordering barycentric cascade inside triangle (v0, v1, v2)
            p01 = self._get_pair(v0, v1)
            p02 = self._get_pair(v0, v2)
            p12 = self._get_pair(v1, v2)

            m01 = flow_sdf_morph(self.rgbs[v0], self.rgbs[v1], l1 / (l0 + l1), p01)
            cand_a = flow_sdf_morph(m01, self.rgbs[v2], l2)

            m02 = flow_sdf_morph(self.rgbs[v0], self.rgbs[v2], l2 / (l0 + l2), p02)
            cand_b = flow_sdf_morph(m02, self.rgbs[v1], l1)

            comm_err = float(np.abs(cand_a.astype(np.float32) - cand_b.astype(np.float32)).mean() / 255.0)
            fused = flow_sdf_morph(cand_a, cand_b, 0.5)
            werr = 4.0 * (l0 * l1 * p01[4] + l0 * l2 * p02[4] + l1 * l2 * p12[4])
            unc = comm_err + 0.65 * werr
            return fused, float(unc), float(comm_err), float(werr)

        # Case 3: Query lies outside convex hull of observed anchors (e.g., axes5 querying (1,1)!)
        # Synthesize zero-shot compositional prior via inverse-distance flow-morph from the two axis projections
        u_proj_idx = [i for i in range(self.M) if abs(self.coords[i, 1]) < 1e-3]
        v_proj_idx = [i for i in range(self.M) if abs(self.coords[i, 0]) < 1e-3]
        if u_proj_idx and v_proj_idx:
            # Interpolate along u-axis at (u, 0) and along v-axis at (0, v), then fuse via midpoint
            def interp_1d(idxs, axis_dim, val):
                pts = sorted([(self.coords[i, axis_dim], i) for i in idxs])
                if val <= pts[0][0]:
                    return self.rgbs[pts[0][1]]
                if val >= pts[-1][0]:
                    return self.rgbs[pts[-1][1]]
                for k in range(len(pts) - 1):
                    t0, i0 = pts[k]
                    t1, i1 = pts[k + 1]
                    if t0 <= val <= t1:
                        s = (val - t0) / max(t1 - t0, 1e-6)
                        return flow_sdf_morph(self.rgbs[i0], self.rgbs[i1], s, self._get_pair(i0, i1))
                return self.rgbs[pts[-1][1]]

            im_u = interp_1d(u_proj_idx, 0, u)
            im_v = interp_1d(v_proj_idx, 1, v)
            w = v / max(u + v, 1e-6)
            fused = flow_sdf_morph(im_u, im_v, w)
            err = float(np.abs(im_u.astype(np.float32) - im_v.astype(np.float32)).mean() / 255.0)
            return fused, float(err + 0.15), float(err), 0.15

        return self.rgbs[nearest].copy(), 0.25, 0.0, 0.25


def synthesize_prior_lattice(anchor_coords: np.ndarray, anchor_rgbs: list, grid_n: int = 5):
    """Synthesize a grid_n x grid_n dense prior lattice + uncertainty maps from observed anchors ONLY."""
    engine = ScatteredPrior2D(anchor_coords, anchor_rgbs)
    vals = np.linspace(0.0, 1.0, grid_n)
    lattice = [[None for _ in range(grid_n)] for _ in range(grid_n)]
    unc_map = np.zeros((grid_n, grid_n), dtype=np.float32)
    comm_map = np.zeros((grid_n, grid_n), dtype=np.float32)
    warp_map = np.zeros((grid_n, grid_n), dtype=np.float32)

    for iy, v in enumerate(vals):
        for ix, u in enumerate(vals):
            im, unc, cerr, werr = engine.query(u, v)
            lattice[iy][ix] = im
            unc_map[iy, ix] = unc
            comm_map[iy, ix] = cerr
            warp_map[iy, ix] = werr
    return lattice, unc_map, comm_map, warp_map, engine
