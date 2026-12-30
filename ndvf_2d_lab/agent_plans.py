"""Declarative Agent-Planned Semantic-Kinematic Scene Programs for `potion` and `cottage`.

Rather than hardcoding object logic inside the renderer, the Agent emits a compact declarative
JSON program built exclusively from our 5 universal differentiable motion laws:
  - static_poly, clipped_fill, rigid_track, chromatic_poly, emergent_detail
Measurements (container cavity walls, perceptual color stops, landmark positions) are grounded
directly in our aligned verified Diffusion anchors.
"""
import math
import numpy as np
import cv2 as cv
from pathlib import Path

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')


def ellipse_pts(cx, cy, rx, ry, K=16):
    ang = np.linspace(0.0, 2.0 * math.pi, K, endpoint=False)
    return np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], axis=-1).astype(np.float32).tolist()


def rect_pts(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def star4_pts(cx, cy, r_out, r_in):
    pts = []
    for k in range(8):
        a = k * math.pi / 4.0
        r = r_out if k % 2 == 0 else r_in
        pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return pts


def cloud_blob_pts(cx, cy, rx, ry, lobes=5, amp=0.18, K=20):
    ang = np.linspace(0.0, 2.0 * math.pi, K, endpoint=False)
    rad = 1.0 + amp * np.sin(lobes * ang + 0.5)
    return np.stack([cx + rx * rad * np.cos(ang), cy + ry * rad * np.sin(ang)], axis=-1).astype(np.float32).tolist()


def rgb_from_255(r, g, b):
    return [r / 255.0, g / 255.0, b / 255.0]


def make_const_rgb(col):
    return [[col for _ in range(5)] for _ in range(5)]


def make_v_rgb(cols5):
    """cols5: list of 5 RGB triples for v = 0, 0.25, 0.5, 0.75, 1.0 -> (5, 5, 3) indexed [iu][iv]."""
    return [[cols5[iv] for iv in range(5)] for _ in range(5)]


def make_u_rgb(cols5):
    """cols5: list of 5 RGB triples for u = 0, 0.25, 0.5, 0.75, 1.0 -> (5, 5, 3) indexed [iu][iv]."""
    return [[cols5[iu] for _ in range(5)] for iu in range(5)]


def build_potion_program() -> dict:
    """Agent Kinematic Plan for `potion` (u: Fill Level 15%->90%, v: Magic Calm->Brewing->Arcane)."""
    # Normalize pixel coordinates by 320.0
    S = 320.0
    cx = 160.0 / S

    # Extract exact outer & inner flask cavity profiles from real geometry (bulb center 160, 227, R_out=73, R_in=65)
    ys_cav = np.linspace(124.0, 293.0, 28)
    xL_in, xR_in = [], []
    for y in ys_cav:
        if y < 164.0:
            hw = 19.0
        else:
            dy = y - 227.0
            hw_bulb = math.sqrt(max(65.0 ** 2 - dy * dy, 1.0))
            if y < 176.0:
                t = (y - 164.0) / 12.0
                hw = 19.0 + (hw_bulb - 19.0) * (t * t * (3.0 - 2.0 * t))
            else:
                hw = hw_bulb
        xL_in.append((160.0 - hw) / S)
        xR_in.append((160.0 + hw) / S)

    # Outer flask polygon (bulb + neck, closed contour)
    ys_out = np.linspace(112.0, 300.0, 24)
    oL, oR = [], []
    for y in ys_out:
        if y < 156.0:
            hw = 26.5
        else:
            dy = y - 227.0
            hw_b = math.sqrt(max(73.5 ** 2 - dy * dy, 1.0))
            if y < 172.0:
                t = (y - 156.0) / 16.0
                hw = 26.5 + (hw_b - 26.5) * (t * t * (3.0 - 2.0 * t))
            else:
                hw = hw_b
        oL.append([(160.0 - hw) / S, y / S])
        oR.append([(160.0 + hw) / S, y / S])
    outer_glass_pts = oL + oR[::-1]

    # Inner glass fill (slightly inset from outer rim to create crisp glass border!)
    iL, iR = [[xL_in[k], ys_cav[k] / S] for k in range(len(ys_cav))], [[xR_in[k], ys_cav[k] / S] for k in range(len(ys_cav))]
    inner_glass_pts = [[141 / S, 114 / S]] + iL + iR[::-1] + [[179 / S, 114 / S]]

    # 5-stop perceptual liquid body palette along v (Calm Cyan -> Aqua -> Emerald -> Swirling Violet -> Magenta-Purple)
    body_cols_v = [
        rgb_from_255(78, 184, 226),   # v=0.00 Calm sky-cyan
        rgb_from_255(68, 206, 204),   # v=0.25 Early turquoise
        rgb_from_255(44, 191, 148),   # v=0.50 Brewing emerald
        rgb_from_255(120, 96, 198),   # v=0.75 Pre-arcane indigo-violet
        rgb_from_255(188, 72, 196),   # v=1.00 Supercharged magenta-violet
    ]
    men_cols_v = [
        rgb_from_255(132, 214, 245),
        rgb_from_255(126, 232, 224),
        rgb_from_255(104, 225, 186),
        rgb_from_255(172, 128, 232),
        rgb_from_255(225, 118, 232),
    ]
    core_cols_v = [
        rgb_from_255(78, 184, 226),
        rgb_from_255(90, 225, 215),
        rgb_from_255(86, 220, 175),
        rgb_from_255(235, 165, 95),
        rgb_from_255(250, 204, 72),   # Vivid golden arcane core!
    ]
    # Core glow grows monotonically with v > 0.55 AND scales up with fill u!
    core_vis = [
        [0.0, 0.0, 0.0, 0.45 + 0.12 * iu, 0.72 + 0.07 * iu]
        for iu in range(5)
    ]

    layers = [
        # 1. Outer slate-blue glass border (static anchor!)
        {
            'id': 'flask_outline', 'name': 'Flask Outer Glass Rim', 'kind': 'static_poly', 'smooth': True,
            'pts': outer_glass_pts, 'rgb': make_const_rgb(rgb_from_255(142, 168, 190)),
        },
        # 2. Inner pale ice-blue glass cavity backdrop
        {
            'id': 'flask_cavity', 'name': 'Flask Inner Glass', 'kind': 'static_poly', 'smooth': True,
            'pts': inner_glass_pts, 'rgb': make_const_rgb(rgb_from_255(214, 232, 243)),
        },
        # 3. HERO LAW: Monotonic Clipped Liquid Fill (15% -> 33% -> 52% -> 72% -> 92%!)
        {
            'id': 'potion_liquid', 'name': 'Rising Clipped Liquid + Meniscus', 'kind': 'clipped_fill',
            'cavity_y': (ys_cav / S).tolist(),
            'cavity_xL': xL_in,
            'cavity_xR': xR_in,
            'h_u': [0.24, 0.40, 0.54, 0.71, 0.90],
            'body_rgb': make_v_rgb(body_cols_v),
            'meniscus_rgb': make_v_rgb(men_cols_v),
            'meniscus_ry': 0.024,
            'has_core': True,
            'core_rgb': make_v_rgb(core_cols_v),
            'core_vis': core_vis,
            'core_scale': 0.76,
        },
    ]

    # 4. Emergent Rising Bubbles strictly constrained INSIDE the rising liquid cavity (`liquid_ref='potion_liquid'`)!
    bubble_specs = [
        ('bub_1', 0.28, -0.35, 0.015, 0.25),
        ('bub_2', 0.52,  0.25, 0.018, 0.30),
        ('bub_3', 0.72, -0.15, 0.021, 0.35),
        ('bub_4', 0.42,  0.48, 0.013, 0.40),
        ('bub_5', 0.84,  0.18, 0.019, 0.45),
        ('bub_6', 0.62, -0.52, 0.014, 0.55),
        ('bub_7', 0.90, -0.28, 0.022, 0.70),
        ('bub_8', 0.92,  0.34, 0.020, 0.75),
    ]
    bub_cols_v = [
        rgb_from_255(165, 230, 250),
        rgb_from_255(152, 240, 232),
        rgb_from_255(145, 240, 208),
        rgb_from_255(212, 165, 245),
        rgb_from_255(238, 145, 245),
    ]
    for bid, rel_f, rel_x, rad, v_on in bubble_specs:
        vis_grid = [
            [max(0.0, min(1.0, (iv * 0.25 - (v_on - 0.15)) / 0.25)) * (0.45 + 0.55 * (iu / 4.0)) for iv in range(5)]
            for iu in range(5)
        ]
        layers.append({
            'id': bid, 'name': bid, 'kind': 'emergent_detail', 'smooth': True,
            'liquid_ref': 'potion_liquid', 'liquid_rel_f': rel_f, 'liquid_rel_x': rel_x,
            'pts': ellipse_pts(0.5, 0.7, rad, rad, K=12),
            'rgb': make_v_rgb(bub_cols_v),
            'vis': vis_grid,
        })

    # 5. Glass neck lip + translucent curved specular highlight (stays on top of liquid for 3D glass realism!)
    layers.append({
        'id': 'flask_lip_outer', 'name': 'Neck Lip Border', 'kind': 'static_poly', 'smooth': True,
        'pts': ellipse_pts(160 / S, 108 / S, 34 / S, 9.5 / S, K=16),
        'rgb': make_const_rgb(rgb_from_255(142, 168, 190)),
    })
    layers.append({
        'id': 'flask_lip_inner', 'name': 'Neck Lip Highlight', 'kind': 'static_poly', 'smooth': True,
        'pts': ellipse_pts(160 / S, 107 / S, 28 / S, 6.5 / S, K=16),
        'rgb': make_const_rgb(rgb_from_255(214, 232, 243)),
    })
    # Subtle glossy glass crescent reflection on left shoulder
    layers.append({
        'id': 'glass_specular', 'name': 'Glass Specular Glint', 'kind': 'static_poly', 'smooth': True,
        'pts': [[105/S, 210/S], [112/S, 195/S], [116/S, 200/S], [111/S, 224/S], [118/S, 250/S], [111/S, 254/S], [103/S, 232/S]],
        'rgb': make_const_rgb([1.0, 1.0, 1.0]),
        'max_alpha': 0.58,
    })

    # 6. HERO LAW: Persistent Rigid-Track Cork (unplugs smoothly upward + tilts clockwise as v: 0 -> 0.55, then clears!)
    cork_tx = [[0.0, 0.055, 0.095, 0.13, 0.15] for _ in range(5)]
    cork_ty = [[0.0, -0.095, -0.165, -0.22, -0.26] for _ in range(5)]
    cork_rot = [[0.0, 0.28, 0.48, 0.62, 0.72] for _ in range(5)]
    # Cork cleanly stays solid up to v=0.50 (unless full brimming where steam pushes it away sooner) and clears by v=0.75
    cork_vis = [
        [1.0, 1.0, 1.0 if iu < 3 else 0.0, 0.0, 0.0]
        for iu in range(5)
    ]
    cork_body_pts = [[141/S, 80/S], [179/S, 80/S], [174/S, 114/S], [146/S, 114/S]]
    layers.append({
        'id': 'cork_body', 'name': 'Persistent Cork Body', 'kind': 'rigid_track', 'smooth': False,
        'pts': cork_body_pts, 'rgb': make_const_rgb(rgb_from_255(184, 120, 74)),
        'tx': cork_tx, 'ty': cork_ty, 'rot': cork_rot, 'vis': cork_vis,
    })
    layers.append({
        'id': 'cork_top', 'name': 'Persistent Cork Top', 'kind': 'rigid_track', 'smooth': True,
        'pts': ellipse_pts(160 / S, 80 / S, 19 / S, 5 / S, K=12),
        'rgb': make_const_rgb(rgb_from_255(212, 152, 102)),
        'tx': cork_tx, 'ty': cork_ty, 'rot': cork_rot, 'vis': cork_vis,
    })

    # 7. Emergent Vapor / Arcane Plume & Golden 4-Point Stars (multiplicatively coupled to Fill u x Magic v!)
    plume_cols_v = [
        rgb_from_255(210, 238, 235),
        rgb_from_255(204, 236, 224),
        rgb_from_255(196, 235, 222),
        rgb_from_255(192, 118, 218),
        rgb_from_255(196, 108, 224),
    ]
    plume_vis = [
        [0.0, 0.15 + 0.15 * iu, 0.25 + 0.18 * iu, 0.25 + 0.20 * iu, 0.0 if iu == 0 else (0.45 + 0.16 * iu)]
        for iu in range(5)
    ]
    plume_ty = [[0.04, 0.02, 0.0, -0.02, -0.04] for _ in range(5)]
    layers.append({
        'id': 'vapor_plume', 'name': 'Vapor & Arcane Plume', 'kind': 'emergent_detail', 'smooth': True,
        'pts': cloud_blob_pts(160 / S, 64 / S, 36 / S, 28 / S, lobes=5, amp=0.22, K=20),
        'rgb': make_v_rgb(plume_cols_v),
        'vis': plume_vis, 'ty': plume_ty,
    })
    # Inner golden flame/wisp inside arcane plume (only at high fill & high magic!)
    layers.append({
        'id': 'vapor_gold_core', 'name': 'Arcane Plume Gold Core', 'kind': 'emergent_detail', 'smooth': True,
        'pts': [[155/S, 106/S], [165/S, 106/S], [170/S, 68/S], [160/S, 50/S], [150/S, 68/S]],
        'rgb': make_const_rgb(rgb_from_255(248, 202, 82)),
        'vis': [[0.0, 0.0, 0.0, 0.15 * iu, 0.25 * iu] for iu in range(5)],
    })
    # 4 Golden 4-Point Sparkle Stars (appear cleanly at high magic v >= 0.75 & fill u >= 0.5)
    for idx_s, (sx, sy, sr, u_min) in enumerate([
        (118/S, 58/S, 11/S, 0.5),
        (202/S, 56/S, 11/S, 0.5),
        (114/S, 92/S, 9/S, 0.75),
        (206/S, 90/S, 9/S, 0.75),
    ]):
        svis = [
            [0.0 if (iv < 3 or iu * 0.25 < u_min) else (0.65 if iv == 3 else 1.0) for iv in range(5)]
            for iu in range(5)
        ]
        layers.append({
            'id': f'star_{idx_s}', 'name': f'Arcane Star {idx_s}', 'kind': 'emergent_detail', 'smooth': False,
            'pts': star4_pts(sx, sy, sr, sr * 0.28),
            'rgb': make_const_rgb(rgb_from_255(250, 206, 78)),
            'vis': svis,
        })

    return {'case': 'potion', 'clip_circle': None, 'layers': layers}


def build_cottage_program() -> dict:
    """Agent Kinematic Plan for `cottage` (u: Time Day->Golden->Sunset->Twilight->Night, v: Season Summer->Winter)."""
    S = 320.0
    # 5 perceptual sky band color stops along u (verified directly from Diffusion anchors!)
    sky_top_u = [
        rgb_from_255(96, 189, 231),   # u=0.00 Sunny Day
        rgb_from_255(168, 208, 229),  # u=0.25 Golden Hour
        rgb_from_255(238, 116, 98),   # u=0.50 Coral Sunset
        rgb_from_255(76, 67, 109),    # u=0.75 Plum Twilight
        rgb_from_255(20, 44, 76),     # u=1.00 Midnight Navy
    ]
    sky_mid_u = [
        rgb_from_255(114, 198, 234),
        rgb_from_255(212, 223, 218),
        rgb_from_255(244, 138, 96),
        rgb_from_255(114, 82, 119),
        rgb_from_255(24, 52, 86),
    ]
    sky_low_u = [
        rgb_from_255(132, 206, 236),
        rgb_from_255(240, 228, 196),
        rgb_from_255(249, 166, 102),
        rgb_from_255(156, 102, 126),
        rgb_from_255(28, 62, 100),
    ]

    # Hillside color varies over BOTH time u (lighting tint) AND season v (Summer green -> Autumn ochre -> Winter snow!)
    base_season_hill = [
        np.array([138, 188, 86]),   # v=0.00 Summer lush green
        np.array([172, 178, 78]),   # v=0.25 Early autumn
        np.array([218, 164, 78]),   # v=0.50 Golden autumn
        np.array([216, 195, 162]),  # v=0.75 First frost/snow
        np.array([232, 240, 248]),  # v=1.00 Snowy winter
    ]
    time_tint = [
        np.array([1.00, 1.00, 1.00]),  # Day
        np.array([1.04, 0.98, 0.90]),  # Golden afternoon
        np.array([0.96, 0.80, 0.72]),  # Sunset
        np.array([0.66, 0.66, 0.78]),  # Twilight
        np.array([0.52, 0.60, 0.74]),  # Night (snow stays bright pale cool blue!)
    ]
    hill_rgb = []
    for iu in range(5):
        row = []
        for iv in range(5):
            # Snow stays brighter at night than dark grass!
            tt = time_tint[iu] if iv < 4 else (0.55 + 0.45 * time_tint[iu])
            c = np.clip((base_season_hill[iv] * tt) / 255.0, 0.0, 1.0).tolist()
            row.append(c)
        hill_rgb.append(row)

    # Tree colors across season v x time u
    base_tree = [
        np.array([104, 168, 74]),   # Summer green
        np.array([178, 152, 54]),   # Early autumn gold
        np.array([214, 104, 46]),   # Autumn orange-crimson
        np.array([76, 118, 108]),   # Frosty evergreen
        np.array([58, 108, 104]),   # Winter pine
    ]
    tree_rgb = [[np.clip((base_tree[iv] * time_tint[iu]) / 255.0, 0.0, 1.0).tolist() for iv in range(5)] for iu in range(5)]

    wall_u = [
        rgb_from_255(224, 200, 166),
        rgb_from_255(234, 192, 146),
        rgb_from_255(204, 118, 86),
        rgb_from_255(104, 116, 140),
        rgb_from_255(84, 106, 134),
    ]
    roof_u = [
        rgb_from_255(226, 74, 68),
        rgb_from_255(235, 86, 72),
        rgb_from_255(198, 82, 54),
        rgb_from_255(118, 52, 74),
        rgb_from_255(62, 86, 114),
    ]
    win_u = [
        rgb_from_255(78, 102, 124),   # Daytime cool glass
        rgb_from_255(132, 124, 110),  # Golden hour
        rgb_from_255(242, 188, 96),   # Sunset amber glow
        rgb_from_255(250, 210, 106),  # Twilight bright gold
        rgb_from_255(254, 224, 120),  # Night radiant gold!
    ]

    layers = [
        # 1. Three smooth chromatic flat sky bands (clipped to medallion circle!)
        {'id': 'sky_top', 'name': 'Sky Upper Band', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.34), 'rgb': make_u_rgb(sky_top_u)},
        {'id': 'sky_mid', 'name': 'Sky Middle Band', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.32, 1.0, 0.56), 'rgb': make_u_rgb(sky_mid_u)},
        {'id': 'sky_low', 'name': 'Sky Horizon Band', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.54, 1.0, 0.78), 'rgb': make_u_rgb(sky_low_u)},

        # 2. HERO LAW: Persistent Descending Golden Sun (arcs smoothly down behind hillside as u: 0 -> 0.55!)
        {
            'id': 'sun_body', 'name': 'Arcing Sun', 'kind': 'rigid_track', 'smooth': True,
            'pts': ellipse_pts(216 / S, 84 / S, 22 / S, 22 / S, K=16),
            'rgb': make_u_rgb([rgb_from_255(248, 206, 82), rgb_from_255(250, 190, 82), rgb_from_255(252, 174, 86), rgb_from_255(246, 150, 90), rgb_from_255(246, 150, 90)]),
            'tx': [[v_x for _ in range(5)] for v_x in [0.0, 0.015, 0.025, 0.03, 0.03]],
            'ty': [[v_y for _ in range(5)] for v_y in [0.0, 0.075, 0.185, 0.30, 0.36]],
            'vis': [[1.0 if iu <= 2 else 0.0 for _ in range(5)] for iu in range(5)],
        },
        # 3. HERO LAW: Persistent Rising Crescent Moon (glides smoothly into twilight/night sky as u: 0.65 -> 1.0!)
        {
            'id': 'moon_crescent', 'name': 'Rising Crescent Moon', 'kind': 'rigid_track', 'smooth': True,
            'pts': [
                [238/S, 62/S], [248/S, 74/S], [249/S, 92/S], [238/S, 108/S],
                [218/S, 112/S], [202/S, 102/S], [216/S, 100/S], [230/S, 90/S], [234/S, 76/S],
            ],
            'rgb': make_const_rgb(rgb_from_255(250, 232, 146)),
            'ty': [[v_y for _ in range(5)] for v_y in [0.08, 0.06, 0.04, 0.01, 0.0]],
            'vis': [[0.0 if iu < 3 else (0.85 if iu == 3 else 1.0) for _ in range(5)] for iu in range(5)],
        },
        # 4. Daytime fluffy cloud (fades smoothly by twilight)
        {
            'id': 'day_cloud', 'name': 'Day Cloud', 'kind': 'emergent_detail', 'smooth': True,
            'pts': cloud_blob_pts(98 / S, 96 / S, 26 / S, 11 / S, lobes=4, amp=0.18, K=16),
            'rgb': make_u_rgb([rgb_from_255(250, 252, 255), rgb_from_255(252, 242, 224), rgb_from_255(250, 188, 142), rgb_from_255(150, 110, 140), rgb_from_255(40, 70, 105)]),
            'vis': [[1.0 if iu < 2 else (0.75 if iu == 2 else 0.0) for _ in range(5)] for iu in range(5)],
        },
    ]

    # 5. Twinkling Twilight/Night Stars
    for idx_st, (sx, sy, sr) in enumerate([(82/S, 68/S, 6.5/S), (126/S, 50/S, 5/S), (174/S, 60/S, 6/S), (266/S, 98/S, 5.5/S)]):
        layers.append({
            'id': f'night_star_{idx_st}', 'name': f'Star {idx_st}', 'kind': 'emergent_detail', 'smooth': False,
            'pts': star4_pts(sx, sy, sr, sr * 0.28),
            'rgb': make_const_rgb(rgb_from_255(252, 236, 154)),
            'vis': [[0.0 if iu < 3 else (0.70 if iu == 3 else 1.0) for _ in range(5)] for iu in range(5)],
        })

    # 6. Curved Rolling Hillside (occludes the descending sun cleanly!)
    hill_pts = [[0.0, 0.72], [0.22, 0.66], [0.50, 0.69], [0.78, 0.67], [1.0, 0.73], [1.0, 1.02], [0.0, 1.02]]
    layers.append({'id': 'hillside', 'name': 'Rolling Hillside', 'kind': 'chromatic_poly', 'smooth': True, 'pts': hill_pts, 'rgb': hill_rgb})

    # Path leading from cottage door
    path_rgb = [[np.clip((np.array([218, 200, 148]) if iv < 4 else np.array([215, 226, 238])) * time_tint[iu] / 255.0, 0, 1).tolist() for iv in range(5)] for iu in range(5)]
    layers.append({
        'id': 'garden_path', 'name': 'Garden Path', 'kind': 'chromatic_poly', 'smooth': True,
        'pts': [[176/S, 224/S], [202/S, 224/S], [260/S, 286/S], [218/S, 294/S]],
        'rgb': path_rgb,
    })

    # 7. Flanking Trees (left & right, changing season smoothly!)
    layers.append({'id': 'tree_left', 'name': 'Left Tree', 'kind': 'chromatic_poly', 'smooth': True, 'pts': cloud_blob_pts(64/S, 174/S, 28/S, 38/S, lobes=5, amp=0.14, K=18), 'rgb': tree_rgb})
    layers.append({'id': 'tree_right', 'name': 'Right Tree', 'kind': 'chromatic_poly', 'smooth': True, 'pts': cloud_blob_pts(264/S, 184/S, 22/S, 30/S, lobes=5, amp=0.14, K=16), 'rgb': tree_rgb})

    # 8. Emergent Chimney Smoke (rises smoothly from Autumn -> Winter!)
    smoke_vis = [[0.0, 0.25, 0.55, 0.85, 1.0][iv] for iv in range(5)]
    layers.append({
        'id': 'chimney_smoke', 'name': 'Chimney Smoke', 'kind': 'emergent_detail', 'smooth': True,
        'pts': cloud_blob_pts(156/S, 92/S, 14/S, 24/S, lobes=4, amp=0.18, K=16),
        'rgb': make_u_rgb([rgb_from_255(245, 248, 252), rgb_from_255(250, 244, 232), rgb_from_255(245, 218, 198), rgb_from_255(198, 200, 218), rgb_from_255(178, 192, 214)]),
        'vis': [smoke_vis for _ in range(5)],
    })

    # 9. Stationary Cottage Architecture (chimney, front gable wall, side wall, roof, door, windows!)
    layers.append({'id': 'chimney', 'name': 'Chimney', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(144/S, 118/S, 158/S, 144/S), 'rgb': make_u_rgb(wall_u)})
    layers.append({
        'id': 'cottage_wall', 'name': 'Cottage Walls', 'kind': 'chromatic_poly', 'smooth': False,
        'pts': [[96/S, 170/S], [134/S, 134/S], [170/S, 170/S], [226/S, 170/S], [226/S, 226/S], [96/S, 226/S]],
        'rgb': make_u_rgb(wall_u),
    })
    layers.append({
        'id': 'cottage_roof', 'name': 'Cottage Roof', 'kind': 'chromatic_poly', 'smooth': False,
        'pts': [[88/S, 174/S], [134/S, 126/S], [202/S, 126/S], [234/S, 174/S], [166/S, 174/S], [134/S, 140/S], [100/S, 174/S]],
        'rgb': make_u_rgb(roof_u),
    })
    # Emergent Thick White Roof Snow Blanket (grows smoothly over roof from v=0.60 -> 1.0!)
    snow_roof_rgb = make_u_rgb([rgb_from_255(246, 250, 255), rgb_from_255(252, 244, 236), rgb_from_255(248, 230, 224), rgb_from_255(212, 224, 242), rgb_from_255(198, 216, 238)])
    layers.append({
        'id': 'roof_snow', 'name': 'Roof Snow Blanket', 'kind': 'emergent_detail', 'smooth': True,
        'pts': [[132/S, 124/S], [204/S, 124/S], [236/S, 172/S], [170/S, 172/S], [140/S, 140/S]],
        'rgb': snow_roof_rgb,
        'vis': [[0.0, 0.0, 0.0, 0.62, 1.0] for _ in range(5)],
    })
    layers.append({'id': 'cottage_door', 'name': 'Cottage Door', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(178/S, 192/S, 196/S, 226/S), 'rgb': make_u_rgb([rgb_from_255(132, 86, 62), rgb_from_255(138, 86, 60), rgb_from_255(132, 72, 52), rgb_from_255(94, 72, 68), rgb_from_255(78, 86, 108)])})

    # 4 Crisp Cottage Windows (transition smoothly from cool blue glass -> bright glowing warm gold!)
    for wid, box in [
        ('win_gable', (126/S, 156/S, 140/S, 172/S)),
        ('win_l1', (104/S, 188/S, 122/S, 210/S)),
        ('win_l2', (134/S, 188/S, 152/S, 210/S)),
        ('win_r1', (204/S, 188/S, 220/S, 210/S)),
    ]:
        layers.append({'id': wid, 'name': wid, 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(*box), 'rgb': make_u_rgb(win_u)})

    # Warm Golden Window Light Spill onto Grass / Autumn Path / Winter Snow (emerges smoothly at Dusk & Night!)
    layers.append({
        'id': 'window_light_spill', 'name': 'Warm Window Light Spill', 'kind': 'emergent_detail', 'smooth': True,
        'pts': [[176/S, 225/S], [220/S, 225/S], [254/S, 266/S], [188/S, 266/S]],
        'rgb': make_const_rgb(rgb_from_255(255, 226, 130)),
        'vis': [[0.0, 0.0, 0.25, 0.72, 1.0][iu] for _ in range(5)] if False else [[0.0 if iu < 2 else (0.30 if iu == 2 else (0.72 if iu == 3 else 1.0)) for _ in range(5)] for iu in range(5)],
        'max_alpha': 0.55,
    })

    return {'case': 'cottage', 'clip_circle': [0.5, 0.5, 142.0 / S], 'layers': layers}


def interp5_rgb(c0, c1, c2):
    """Build 5 smooth RGB stops for axis values [0, 0.25, 0.5, 0.75, 1.0] from 3 anchor RGBs."""
    a, b, c = np.array(c0, dtype=float), np.array(c1, dtype=float), np.array(c2, dtype=float)
    return [a.tolist(), (0.5 * (a + b)).tolist(), b.tolist(), (0.5 * (b + c)).tolist(), c.tolist()]


def make_u_grid(vals5):
    return [[float(vals5[iu]) for _ in range(5)] for iu in range(5)]


def make_v_grid(vals5):
    return [[float(vals5[iv]) for iv in range(5)] for _ in range(5)]


def build_bonsai_program() -> dict:
    """Agent Kinematic Plan for `bonsai` (u: Tree Growth Sapling->Grand, v: Season Cherry Blossom->Summer->Winter)."""
    S = 320.0
    piv = [160.0 / S, 218.0 / S]
    sx_u = [0.54, 0.70, 0.84, 0.96, 1.08]
    sy_u = [0.56, 0.70, 0.84, 0.96, 1.06]

    # Canopy colors across v (Pink cherry -> Summer green -> Pale winter ice-blue)
    canopy_main_v = interp5_rgb(rgb_from_255(242, 134, 162), rgb_from_255(78, 174, 78), rgb_from_255(212, 232, 248))
    canopy_hi_v = interp5_rgb(rgb_from_255(250, 172, 192), rgb_from_255(126, 206, 98), rgb_from_255(234, 245, 255))
    canopy_vis_v = [1.0, 1.0, 1.0, 0.60, 0.0]  # Solid lush foliage in spring/summer, replaced by bare branches + snow caps in winter!
    snow_vis_v = [0.0, 0.0, 0.0, 0.55, 1.0]

    layers = [
        # 1. Stationary Ceramic Bonsai Pot (rim, body, feet, soil)
        {'id': 'pot_feet_l', 'name': 'Pot Foot L', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(88/S, 286/S, 118/S, 297/S), 'rgb': make_const_rgb(rgb_from_255(146, 68, 42))},
        {'id': 'pot_feet_r', 'name': 'Pot Foot R', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(202/S, 286/S, 232/S, 297/S), 'rgb': make_const_rgb(rgb_from_255(146, 68, 42))},
        {'id': 'pot_body', 'name': 'Pot Body', 'kind': 'static_poly', 'smooth': False, 'pts': [[74/S, 234/S], [246/S, 234/S], [234/S, 288/S], [86/S, 288/S]], 'rgb': make_const_rgb(rgb_from_255(188, 94, 56))},
        {'id': 'pot_rim', 'name': 'Pot Rim', 'kind': 'static_poly', 'smooth': True, 'pts': [[68/S, 214/S], [252/S, 214/S], [250/S, 236/S], [70/S, 236/S]], 'rgb': make_const_rgb(rgb_from_255(204, 108, 66))},
        {'id': 'pot_soil', 'name': 'Pot Soil', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[84/S, 214/S], [236/S, 214/S], [244/S, 224/S], [76/S, 224/S]], 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(122, 82, 54), rgb_from_255(116, 78, 52), rgb_from_255(222, 236, 248)))},

        # 2. HERO PIVOT-ANCHORED GROWING TRUNK & BRANCHES (scales smoothly from soil base pivot!)
        {
            'id': 'trunk_main', 'name': 'Growing Bonsai Trunk', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv,
            'pts': [[142/S, 220/S], [156/S, 192/S], [148/S, 152/S], [168/S, 118/S], [156/S, 92/S], [170/S, 90/S], [182/S, 120/S], [166/S, 156/S], [176/S, 196/S], [188/S, 220/S]],
            'rgb': make_const_rgb(rgb_from_255(118, 80, 52)),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
        },
        {
            'id': 'branch_left', 'name': 'Left Growing Branch', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv,
            'pts': [[154/S, 162/S], [110/S, 152/S], [82/S, 134/S], [88/S, 126/S], [118/S, 142/S], [158/S, 148/S]],
            'rgb': make_const_rgb(rgb_from_255(118, 80, 52)),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
        },
        {
            'id': 'branch_right', 'name': 'Right Growing Branch', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv,
            'pts': [[168/S, 148/S], [214/S, 142/S], [244/S, 124/S], [248/S, 132/S], [218/S, 152/S], [168/S, 160/S]],
            'rgb': make_const_rgb(rgb_from_255(118, 80, 52)),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
        },
        {
            'id': 'branch_top_l', 'name': 'Upper Left Branch', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv,
            'pts': [[158/S, 118/S], [122/S, 96/S], [116/S, 86/S], [128/S, 86/S], [164/S, 108/S]],
            'rgb': make_const_rgb(rgb_from_255(118, 80, 52)),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
        },
        {
            'id': 'branch_top_r', 'name': 'Upper Right Branch', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv,
            'pts': [[168/S, 114/S], [206/S, 94/S], [214/S, 84/S], [202/S, 84/S], [164/S, 104/S]],
            'rgb': make_const_rgb(rgb_from_255(118, 80, 52)),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
        },
    ]

    # 3. Three-tier Growing Foliage Clouds (Spring Blossom -> Summer Green -> vanish in Winter!)
    for cid, cx, cy, rx, ry in [
        ('canopy_left',   84/S, 126/S, 44/S, 24/S),
        ('canopy_right', 240/S, 130/S, 42/S, 23/S),
        ('canopy_mid_l', 112/S,  86/S, 46/S, 24/S),
        ('canopy_mid_r', 210/S,  86/S, 44/S, 24/S),
        ('canopy_crown', 162/S,  62/S, 54/S, 28/S),
    ]:
        layers.append({
            'id': cid, 'name': cid, 'kind': 'emergent_detail', 'smooth': True, 'pivot': piv,
            'pts': cloud_blob_pts(cx, cy, rx, ry, lobes=6, amp=0.14, K=18),
            'rgb': make_v_rgb(canopy_main_v),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
            'vis': make_v_grid(canopy_vis_v),
        })
        layers.append({
            'id': cid + '_hi', 'name': cid + '_hi', 'kind': 'emergent_detail', 'smooth': True, 'pivot': piv,
            'pts': cloud_blob_pts(cx, cy - 0.015, rx * 0.72, ry * 0.56, lobes=5, amp=0.12, K=14),
            'rgb': make_v_rgb(canopy_hi_v),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
            'vis': make_v_grid(canopy_vis_v),
        })

    # 4. Winter Snow Caps resting on branches (emerge smoothly at v=0.75..1.0 and scale with u!)
    for sid, cx, cy, rx, ry in [
        ('snow_crown', 162/S,  68/S, 42/S, 15/S),
        ('snow_left',   92/S, 128/S, 34/S, 12/S),
        ('snow_right', 234/S, 130/S, 34/S, 12/S),
        ('snow_ul',    120/S,  92/S, 30/S, 11/S),
        ('snow_ur',    206/S,  92/S, 30/S, 11/S),
    ]:
        # Tiny sapling in winter (u=0, v=1) is mostly bare twigs -> smaller snow cap at iu=0
        svis = [[(0.0 if iv < 3 else (0.45 if iv == 3 else (0.20 if iu == 0 else 1.0))) for iv in range(5)] for iu in range(5)]
        layers.append({
            'id': sid, 'name': sid, 'kind': 'emergent_detail', 'smooth': True, 'pivot': piv,
            'pts': cloud_blob_pts(cx, cy, rx, ry, lobes=4, amp=0.14, K=14),
            'rgb': make_const_rgb(rgb_from_255(214, 234, 248)),
            'sx': make_u_grid(sx_u), 'sy': make_u_grid(sy_u),
            'vis': svis,
        })

    # 5. Spring floating petals (v=0) and Winter snowflakes (v=1)
    for k, (px, py) in enumerate([(82/S, 174/S), (238/S, 168/S), (112/S, 188/S), (212/S, 186/S)]):
        layers.append({
            'id': f'petal_{k}', 'name': f'Petal {k}', 'kind': 'emergent_detail', 'smooth': True,
            'pts': ellipse_pts(px, py, 5/S, 3/S, K=8),
            'rgb': make_const_rgb(rgb_from_255(246, 150, 176)),
            'vis': make_v_grid([1.0, 0.35, 0.0, 0.0, 0.0]),
        })
        layers.append({
            'id': f'flake_{k}', 'name': f'Snowflake {k}', 'kind': 'emergent_detail', 'smooth': False,
            'pts': star4_pts(px, py - 0.14, 7/S, 2.2/S),
            'rgb': make_const_rgb(rgb_from_255(184, 212, 232)),
            'vis': make_v_grid([0.0, 0.0, 0.0, 0.45, 1.0]),
        })

    return {'case': 'bonsai', 'clip_circle': None, 'layers': layers}


def build_lighthouse_program() -> dict:
    """Agent Kinematic Plan for `lighthouse` (u: Time Day->Sunset->Night, v: Sea Storm Calm->Choppy->Storm)."""
    S = 320.0
    # Sky varies across BOTH u (Day -> Sunset -> Night) AND v (Clear -> Overcast -> Dark Storm)!
    sky_top_base = [
        [rgb_from_255(90, 180, 227),  rgb_from_255(98, 184, 229),  rgb_from_255(42, 59, 76)],    # u=0 Day
        [rgb_from_255(246, 128, 96),  rgb_from_255(164, 131, 157), rgb_from_255(56, 53, 82)],    # u=0.5 Sunset
        [rgb_from_255(19, 27, 45),    rgb_from_255(19, 28, 47),    rgb_from_255(26, 43, 60)],    # u=1 Night
    ]
    sky_low_base = [
        [rgb_from_255(126, 198, 232), rgb_from_255(136, 202, 234), rgb_from_255(78, 108, 130)],
        [rgb_from_255(250, 174, 110), rgb_from_255(234, 168, 126), rgb_from_255(152, 112, 104)],
        [rgb_from_255(26, 44, 72),    rgb_from_255(30, 52, 82),    rgb_from_255(38, 66, 94)],
    ]
    sea_base = [
        [rgb_from_255(72, 169, 206),  rgb_from_255(56, 140, 176),  rgb_from_255(58, 126, 158)],
        [rgb_from_255(132, 108, 144), rgb_from_255(84, 86, 140),   rgb_from_255(94, 96, 150)],
        [rgb_from_255(24, 56, 86),    rgb_from_255(26, 54, 84),    rgb_from_255(32, 66, 96)],
    ]

    def expand_3x3_rgb(m3):
        out = [[[0, 0, 0] for _ in range(5)] for _ in range(5)]
        for iu in range(5):
            fu = iu * 0.5
            u0 = min(int(fu), 1); du = fu - u0
            for iv in range(5):
                fv = iv * 0.5
                v0 = min(int(fv), 1); dv = fv - v0
                c = (1-du)*(1-dv)*np.array(m3[u0][v0]) + du*(1-dv)*np.array(m3[u0+1][v0]) + (1-du)*dv*np.array(m3[u0][v0+1]) + du*dv*np.array(m3[u0+1][v0+1])
                out[iu][iv] = c.tolist()
        return out

    sky_top_rgb = expand_3x3_rgb(sky_top_base)
    sky_low_rgb = expand_3x3_rgb(sky_low_base)
    sea_rgb = expand_3x3_rgb(sea_base)
    sky_mid_rgb = [[(0.5*(np.array(sky_top_rgb[iu][iv]) + np.array(sky_low_rgb[iu][iv]))).tolist() for iv in range(5)] for iu in range(5)]

    tower_wht_u = interp5_rgb(rgb_from_255(242, 240, 236), rgb_from_255(232, 202, 184), rgb_from_255(126, 138, 158))
    tower_red_u = interp5_rgb(rgb_from_255(212, 62, 54), rgb_from_255(198, 66, 56), rgb_from_255(126, 48, 56))
    cliff_u = interp5_rgb(rgb_from_255(128, 114, 102), rgb_from_255(108, 78, 82), rgb_from_255(44, 54, 72))

    layers = [
        # 1. Sky bands
        {'id': 'sky_top', 'name': 'Sky Top', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.36), 'rgb': sky_top_rgb},
        {'id': 'sky_mid', 'name': 'Sky Mid', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.34, 1.0, 0.56), 'rgb': sky_mid_rgb},
        {'id': 'sky_low', 'name': 'Sky Horizon', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.54, 1.0, 0.72), 'rgb': sky_low_rgb},

        # 2. Sun (visible Day & Sunset in calm/choppy weather; covered by storm clouds at v=1.0!)
        {
            'id': 'sun_disk', 'name': 'Sun Disk', 'kind': 'rigid_track', 'smooth': True,
            'pts': ellipse_pts(216/S, 92/S, 24/S, 24/S, K=16),
            'rgb': make_u_rgb(interp5_rgb(rgb_from_255(250, 204, 78), rgb_from_255(252, 206, 98), rgb_from_255(252, 206, 98))),
            'vis': [[(1.0 if (iu <= 2 and iv <= 2) else 0.0) for iv in range(5)] for iu in range(5)],
        },
        # 3. Crescent Moon (Night u >= 0.75, clear/choppy v <= 0.5)
        {
            'id': 'moon_crescent', 'name': 'Crescent Moon', 'kind': 'rigid_track', 'smooth': True,
            'pts': [[224/S, 68/S], [238/S, 80/S], [238/S, 102/S], [224/S, 114/S], [204/S, 112/S], [218/S, 102/S], [224/S, 90/S], [218/S, 76/S]],
            'rgb': make_const_rgb(rgb_from_255(246, 232, 162)),
            'vis': [[(1.0 if (iu >= 3 and iv <= 2) else 0.0) for iv in range(5)] for iu in range(5)],
        },
        # 4. Storm Cloud Canopy (emerges cleanly across top as v: 0.5 -> 1.0!)
        {
            'id': 'storm_clouds', 'name': 'Storm Clouds', 'kind': 'emergent_detail', 'smooth': True,
            'pts': cloud_blob_pts(160/S, 56/S, 138/S, 44/S, lobes=7, amp=0.16, K=22),
            'rgb': make_u_rgb(interp5_rgb(rgb_from_255(52, 72, 90), rgb_from_255(68, 60, 88), rgb_from_255(30, 48, 68))),
            'vis': make_v_grid([0.0, 0.0, 0.35, 0.85, 1.0]),
        },
        # 5. Volumetric Lighthouse Light Beam (emerges cleanly from lantern room as u: 0.25 -> 1.0!)
        {
            'id': 'light_beam', 'name': 'Lighthouse Beam', 'kind': 'emergent_detail', 'smooth': False,
            'pts': [[112/S, 94/S], [296/S, 54/S], [298/S, 152/S], [112/S, 108/S]],
            'rgb': make_const_rgb(rgb_from_255(250, 224, 132)),
            'vis': make_u_grid([0.0, 0.25, 0.65, 0.90, 1.0]),
            'max_alpha': 0.52,
        },
        # 6. Lightning Bolt (strikes during storm v >= 0.75!)
        {
            'id': 'lightning', 'name': 'Storm Lightning', 'kind': 'emergent_detail', 'smooth': False,
            'pts': [[224/S, 102/S], [238/S, 102/S], [224/S, 132/S], [242/S, 132/S], [212/S, 174/S], [222/S, 140/S], [208/S, 140/S]],
            'rgb': make_const_rgb(rgb_from_255(252, 222, 104)),
            'vis': make_v_grid([0.0, 0.0, 0.0, 0.35, 1.0]),
        },
        # 7. Ocean body + Curling Storm Wave
        {'id': 'ocean_body', 'name': 'Ocean Sea', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.66, 1.0, 1.0), 'rgb': sea_rgb},
        {
            'id': 'giant_wave', 'name': 'Curling Storm Wave', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[136/S, 246/S], [166/S, 194/S], [198/S, 176/S], [226/S, 188/S], [208/S, 206/S], [234/S, 224/S], [268/S, 250/S], [138/S, 260/S]],
            'rgb': expand_3x3_rgb([[rgb_from_255(84,174,206), rgb_from_255(72,152,188), rgb_from_255(68,142,174)],
                                   [rgb_from_255(118,108,148), rgb_from_255(92,98,154), rgb_from_255(98,104,160)],
                                   [rgb_from_255(36,76,112), rgb_from_255(42,84,118), rgb_from_255(44,88,122)]]),
            'vis': make_v_grid([0.0, 0.20, 0.55, 0.85, 1.0]),
        },
        {
            'id': 'wave_foam', 'name': 'Wave Foam Crest', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[154/S, 204/S], [182/S, 174/S], [218/S, 174/S], [234/S, 192/S], [214/S, 196/S], [192/S, 190/S], [170/S, 212/S]],
            'rgb': make_u_rgb(interp5_rgb(rgb_from_255(234, 246, 252), rgb_from_255(228, 224, 236), rgb_from_255(184, 208, 224))),
            'vis': make_v_grid([0.0, 0.25, 0.65, 0.90, 1.0]),
        },
        # 8. Stationary Lighthouse Tower + Striped Bands + Lantern + Cliff
        {'id': 'lh_body', 'name': 'Lighthouse Body', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[96/S, 112/S], [118/S, 112/S], [126/S, 202/S], [88/S, 202/S]], 'rgb': make_u_rgb(tower_wht_u)},
        {'id': 'lh_stripe1', 'name': 'Red Stripe 1', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[94/S, 128/S], [120/S, 128/S], [122/S, 146/S], [92/S, 146/S]], 'rgb': make_u_rgb(tower_red_u)},
        {'id': 'lh_stripe2', 'name': 'Red Stripe 2', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[91/S, 162/S], [123/S, 162/S], [125/S, 180/S], [89/S, 180/S]], 'rgb': make_u_rgb(tower_red_u)},
        {'id': 'lh_lantern', 'name': 'Lantern Room', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(98/S, 94/S, 116/S, 112/S), 'rgb': make_u_rgb(interp5_rgb(rgb_from_255(186, 222, 238), rgb_from_255(254, 232, 138), rgb_from_255(255, 240, 152)))},
        {'id': 'lh_dome', 'name': 'Lantern Dome', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[96/S, 94/S], [107/S, 76/S], [118/S, 94/S]], 'rgb': make_u_rgb(tower_red_u)},
        {'id': 'rock_cliff', 'name': 'Rocky Cliff', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[12/S, 186/S], [66/S, 192/S], [136/S, 202/S], [164/S, 238/S], [178/S, 250/S], [120/S, 266/S], [12/S, 262/S]], 'rgb': make_u_rgb(cliff_u)},
    ]

    return {'case': 'lighthouse', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_hourglass_program() -> dict:
    """Agent Kinematic Plan for `hourglass` (u: Dual Sand Drain+Fill, v: Gold->Emerald->Cosmic Purple)."""
    S = 320.0
    # Measure exact hourglass waist-pinched cavity profile!
    # Top bulb y in [56..158], pinch at y=160 (hw=8), bottom bulb y in [162..267]
    ys_top = np.linspace(56.0, 158.0, 18)
    xL_top, xR_top = [], []
    for y in ys_top:
        # Smoothly narrows from hw=62 at y=68 down to hw=7 at y=158
        t = max(0.0, (y - 68.0) / 90.0)
        hw = 62.0 * (1.0 - 0.89 * (t ** 1.45)) if y >= 68.0 else 62.0 - 0.25 * (68.0 - y)
        xL_top.append((160.0 - hw) / S)
        xR_top.append((160.0 + hw) / S)

    ys_bot = np.linspace(163.0, 267.0, 18)
    xL_bot, xR_bot = [], []
    for y in ys_bot:
        t = max(0.0, (256.0 - y) / 93.0)
        hw = 62.0 * (1.0 - 0.89 * (t ** 1.45)) if y <= 256.0 else 62.0 - 0.25 * (y - 256.0)
        xL_bot.append((160.0 - hw) / S)
        xR_bot.append((160.0 + hw) / S)

    # Full glass outline (closed contour along left wall top->bot then right wall bot->top)
    ys_all = np.concatenate([ys_top, ys_bot])
    gL = [[xL_top[k] - 4/S, ys_top[k]/S] for k in range(len(ys_top))] + [[xL_bot[k] - 4/S, ys_bot[k]/S] for k in range(len(ys_bot))]
    gR = [[xR_top[k] + 4/S, ys_top[k]/S] for k in range(len(ys_top))] + [[xR_bot[k] + 4/S, ys_bot[k]/S] for k in range(len(ys_bot))]
    glass_outer_pts = gL + gR[::-1]
    iL = [[xL_top[k], ys_top[k]/S] for k in range(len(ys_top))] + [[xL_bot[k], ys_bot[k]/S] for k in range(len(ys_bot))]
    iR = [[xR_top[k], ys_top[k]/S] for k in range(len(ys_top))] + [[xR_bot[k], ys_bot[k]/S] for k in range(len(ys_bot))]
    glass_inner_pts = iL + iR[::-1]

    sand_body_v = interp5_rgb(rgb_from_255(228, 170, 62), rgb_from_255(32, 192, 130), rgb_from_255(136, 44, 174))
    sand_hi_v = interp5_rgb(rgb_from_255(244, 202, 98), rgb_from_255(94, 224, 172), rgb_from_255(184, 78, 222))

    layers = [
        # 1. Twin Brass Pillars + Glass Outer & Inner Cavity
        {'id': 'pillar_l', 'name': 'Left Pillar', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(71/S, 46/S, 82/S, 274/S), 'rgb': make_const_rgb(rgb_from_255(198, 152, 68))},
        {'id': 'pillar_r', 'name': 'Right Pillar', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(238/S, 46/S, 249/S, 274/S), 'rgb': make_const_rgb(rgb_from_255(198, 152, 68))},
        {'id': 'glass_outer', 'name': 'Glass Rim', 'kind': 'static_poly', 'smooth': True, 'pts': glass_outer_pts, 'rgb': make_const_rgb(rgb_from_255(146, 184, 204))},
        {'id': 'glass_inner', 'name': 'Glass Interior', 'kind': 'static_poly', 'smooth': True, 'pts': glass_inner_pts, 'rgb': make_const_rgb(rgb_from_255(220, 240, 246))},

        # 2. HERO DUAL CONSERVED `clipped_fill` #1: DRAINING TOP BULB (`invert_fill=True`!)
        {
            'id': 'top_sand', 'name': 'Draining Top Sand', 'kind': 'clipped_fill',
            'cavity_y': (ys_top / S).tolist(), 'cavity_xL': xL_top, 'cavity_xR': xR_top,
            'invert_fill': True, 'h_u': [0.74, 0.62, 0.48, 0.24, 0.01],
            'body_rgb': make_v_rgb(sand_body_v), 'meniscus_rgb': make_v_rgb(sand_hi_v), 'meniscus_ry': 0.022,
        },
        # 3. HERO DUAL CONSERVED `clipped_fill` #2: FILLING BOTTOM BULB (`invert_fill=False`!)
        {
            'id': 'bot_sand', 'name': 'Filling Bottom Sand', 'kind': 'clipped_fill',
            'cavity_y': (ys_bot / S).tolist(), 'cavity_xL': xL_bot, 'cavity_xR': xR_bot,
            'invert_fill': False, 'h_u': [0.16, 0.34, 0.52, 0.72, 0.90],
            'body_rgb': make_v_rgb(sand_body_v), 'meniscus_rgb': make_v_rgb(sand_hi_v), 'meniscus_ry': 0.028,
        },
        # 4. Falling Central Sand Stream (active while top bulb drains, vanishes cleanly at u=1.0!)
        {
            'id': 'sand_stream', 'name': 'Falling Sand Stream', 'kind': 'emergent_detail', 'smooth': False,
            'pts': rect_pts(157.5/S, 155/S, 162.5/S, 248/S),
            'rgb': make_v_rgb(sand_body_v),
            'vis': make_u_grid([1.0, 1.0, 1.0, 0.55, 0.0]),
        },
        # 5. Stationary Wooden Top & Bottom Frame Caps (on top of glass ends)
        {'id': 'cap_top_inner', 'name': 'Top Cap Inner', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(66/S, 36/S, 254/S, 50/S), 'rgb': make_const_rgb(rgb_from_255(168, 114, 62))},
        {'id': 'cap_top_outer', 'name': 'Top Cap Outer', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(58/S, 18/S, 262/S, 38/S), 'rgb': make_const_rgb(rgb_from_255(142, 92, 50))},
        {'id': 'cap_bot_inner', 'name': 'Bot Cap Inner', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(66/S, 270/S, 254/S, 284/S), 'rgb': make_const_rgb(rgb_from_255(168, 114, 62))},
        {'id': 'cap_bot_outer', 'name': 'Bot Cap Outer', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(58/S, 282/S, 262/S, 302/S), 'rgb': make_const_rgb(rgb_from_255(142, 92, 50))},
        # 6. Glossy glass specular streak on left bulb shoulder
        {'id': 'glass_glint', 'name': 'Glass Glint', 'kind': 'static_poly', 'smooth': True, 'pts': [[102/S, 68/S], [112/S, 68/S], [116/S, 108/S], [106/S, 108/S]], 'rgb': make_const_rgb([1.0, 1.0, 1.0]), 'max_alpha': 0.55},
    ]

    # 7. Cosmic Floating Golden Stars (emerge cleanly at v >= 0.75!)
    for idx_s, (sx, sy, sr) in enumerate([(106/S, 178/S, 8/S), (214/S, 178/S, 8/S), (96/S, 206/S, 6/S), (224/S, 206/S, 6/S)]):
        layers.append({
            'id': f'cosmic_star_{idx_s}', 'name': f'Cosmic Star {idx_s}', 'kind': 'emergent_detail', 'smooth': False,
            'pts': star4_pts(sx, sy, sr, sr * 0.28),
            'rgb': make_const_rgb(rgb_from_255(228, 192, 96)),
            'vis': make_v_grid([0.0, 0.0, 0.0, 0.50, 1.0]),
        })

    return {'case': 'hourglass', 'clip_circle': None, 'layers': layers}


def build_coffee_mug_program() -> dict:
    """Agent Kinematic Plan for `coffee_mug` (u: Coffee Fill 25%->85%, v: Iced->Latte Foam->Hot Espresso)."""
    S = 320.0
    # Mug inner glass cavity (verified on glass-aligned cells: xL~78..83, xR~206..201, y~122..276)
    ys_mug = np.linspace(124.0, 276.0, 16)
    xL_mug = [(78.0 + 5.0 * (y - 124.0) / 152.0) / S for y in ys_mug]
    xR_mug = [(206.0 - 5.0 * (y - 124.0) / 152.0) / S for y in ys_mug]

    body_v = interp5_rgb(rgb_from_255(198, 130, 62), rgb_from_255(162, 98, 52), rgb_from_255(82, 42, 22))
    men_v = interp5_rgb(rgb_from_255(224, 172, 108), rgb_from_255(246, 238, 224), rgb_from_255(204, 144, 82))

    # Outer mug silhouette + handle loop (extra corner vertices keep cylindrical glass walls straight under smooth B-spline!)
    mug_outer_pts = [[72/S, 114/S], [212/S, 114/S], [213/S, 128/S], [208/S, 274/S], [202/S, 288/S], [174/S, 296/S], [110/S, 296/S], [82/S, 288/S], [76/S, 274/S], [71/S, 128/S]]
    mug_inner_pts = [[77/S, 120/S], [207/S, 120/S], [207/S, 134/S], [202/S, 268/S], [196/S, 280/S], [88/S, 280/S], [82/S, 268/S], [77/S, 134/S]]
    handle_outer = [[208/S, 144/S], [248/S, 144/S], [268/S, 174/S], [266/S, 218/S], [244/S, 250/S], [206/S, 254/S], [206/S, 236/S], [234/S, 234/S], [248/S, 208/S], [248/S, 178/S], [234/S, 160/S], [208/S, 160/S]]

    layers = [
        # 1. Stationary Glass Handle & Mug Body
        {'id': 'mug_handle', 'name': 'Glass Handle', 'kind': 'static_poly', 'smooth': True, 'pts': handle_outer, 'rgb': make_const_rgb(rgb_from_255(186, 208, 224))},
        {'id': 'mug_outer', 'name': 'Mug Outer Glass', 'kind': 'static_poly', 'smooth': True, 'pts': mug_outer_pts, 'rgb': make_const_rgb(rgb_from_255(186, 208, 224))},
        {'id': 'mug_inner', 'name': 'Mug Inner Glass', 'kind': 'static_poly', 'smooth': True, 'pts': mug_inner_pts, 'rgb': make_const_rgb(rgb_from_255(224, 236, 244))},

        # 2. HERO `clipped_fill`: Smoothly Rising Coffee Liquid!
        {
            'id': 'coffee_liquid', 'name': 'Rising Coffee Liquid', 'kind': 'clipped_fill',
            'cavity_y': (ys_mug / S).tolist(), 'cavity_xL': xL_mug, 'cavity_xR': xR_mug,
            'h_u': [0.32, 0.46, 0.60, 0.74, 0.87],
            'body_rgb': make_v_rgb(body_v), 'meniscus_rgb': make_v_rgb(men_v), 'meniscus_ry': 0.032,
        },
        # 3. Liquid-bound Creamy Latte Foam Band (rides directly on top of coffee surface at v~0.5!)
        {
            'id': 'latte_foam', 'name': 'Creamy Latte Foam', 'kind': 'emergent_detail', 'smooth': True,
            'liquid_ref': 'coffee_liquid', 'liquid_rel_f': 0.94, 'liquid_rel_x': 0.0,
            'pts': rect_pts(80/S, 180/S, 202/S, 204/S),
            'rgb': make_const_rgb(rgb_from_255(242, 232, 214)),
            'vis': make_v_grid([0.0, 0.45, 1.0, 0.40, 0.0]),
        },
        # 4. Liquid-bound Floating Ice Cubes (ride smoothly UP with rising iced coffee at v <= 0.25!)
        {
            'id': 'ice_cube_1', 'name': 'Floating Ice Cube 1', 'kind': 'emergent_detail', 'smooth': False,
            'liquid_ref': 'coffee_liquid', 'liquid_rel_f': 0.96, 'liquid_rel_x': -0.28,
            'pts': rect_pts(100/S, 180/S, 134/S, 206/S),
            'rgb': make_const_rgb(rgb_from_255(184, 224, 246)),
            'vis': make_v_grid([1.0, 0.35, 0.0, 0.0, 0.0]),
        },
        {
            'id': 'ice_cube_2', 'name': 'Floating Ice Cube 2', 'kind': 'emergent_detail', 'smooth': False,
            'liquid_ref': 'coffee_liquid', 'liquid_rel_f': 0.96, 'liquid_rel_x': 0.30,
            'pts': rect_pts(144/S, 180/S, 178/S, 206/S),
            'rgb': make_const_rgb(rgb_from_255(198, 232, 248)),
            'vis': [[(0.0 if (iv > 1 or iu == 0) else (1.0 if iv == 0 else 0.35)) for iv in range(5)] for iu in range(5)],
        },
        # 5. Glass Top Rim & Specular Highlight Strip (overlays liquid for clear glass realism!)
        {'id': 'mug_rim_outer', 'name': 'Mug Top Rim', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(142/S, 114/S, 69/S, 12/S, K=18), 'rgb': make_const_rgb(rgb_from_255(196, 216, 230)), 'max_alpha': 0.62},
        {'id': 'mug_specular', 'name': 'Mug Vertical Highlight', 'kind': 'static_poly', 'smooth': True, 'pts': rect_pts(88/S, 134/S, 102/S, 272/S), 'rgb': make_const_rgb([1.0, 1.0, 1.0]), 'max_alpha': 0.32},
        # 6. Rising Hot Steam Curls (above rim; grow with temperature v >= 0.4 AND fill u!)
        {
            'id': 'steam_1', 'name': 'Steam Curl 1', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[136/S, 108/S], [148/S, 84/S], [134/S, 62/S], [146/S, 40/S], [156/S, 54/S], [146/S, 78/S], [156/S, 104/S]],
            'rgb': make_const_rgb(rgb_from_255(222, 212, 200)),
            'vis': [[(0.0 if iv < 2 else (0.55 + 0.11 * iu) * (0.75 if iv == 2 else 1.0)) for iv in range(5)] for iu in range(5)],
            'max_alpha': 0.78,
        },
        {
            'id': 'steam_2', 'name': 'Steam Curl 2', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[154/S, 106/S], [168/S, 80/S], [154/S, 54/S], [170/S, 28/S], [182/S, 46/S], [168/S, 74/S], [174/S, 102/S]],
            'rgb': make_const_rgb(rgb_from_255(222, 212, 200)),
            'vis': [[(0.0 if (iv < 2 or iu < 2) else (0.5 + 0.25 * (iu - 2)) * (0.7 if iv == 2 else 1.0)) for iv in range(5)] for iu in range(5)],
            'max_alpha': 0.72,
        },
    ]

    return {'case': 'coffee_mug', 'clip_circle': None, 'layers': layers}


def build_campfire_program() -> dict:
    """Agent Kinematic Plan for `campfire` (u: Fire Intensity Dormant->Cozy->Roaring, v: Day->Sunset->Night)."""
    S = 320.0
    piv_fire = [160.0 / S, 224.0 / S]
    sky_top_v = [rgb_from_255(111, 197, 236), rgb_from_255(172, 206, 228), rgb_from_255(241, 122, 98), rgb_from_255(82, 66, 112), rgb_from_255(20, 41, 72)]
    sky_mid_v = [rgb_from_255(136, 209, 239), rgb_from_255(214, 218, 208), rgb_from_255(246, 151, 100), rgb_from_255(112, 80, 118), rgb_from_255(20, 54, 89)]
    sky_low_v = [rgb_from_255(156, 218, 242), rgb_from_255(242, 224, 186), rgb_from_255(248, 186, 110), rgb_from_255(146, 98, 124), rgb_from_255(26, 66, 104)]
    ground_v = interp5_rgb(rgb_from_255(134, 181, 83), rgb_from_255(142, 133, 60), rgb_from_255(39, 78, 85))
    tree_v = interp5_rgb(rgb_from_255(74, 142, 78), rgb_from_255(76, 98, 56), rgb_from_255(22, 56, 72))

    # Flame grows smoothly from 0 (u=0) -> 0.62 (u=0.5) -> 1.06 (u=1.0)
    fl_sc_u = [0.02, 0.34, 0.64, 0.86, 1.06]
    fl_vis_u = [0.0, 0.55, 0.85, 0.96, 1.0]

    layers = [
        # 1. Sky Bands (vary along v: Day -> Sunset -> Night!)
        {'id': 'sky_top', 'name': 'Sky Top', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.34), 'rgb': make_v_rgb(sky_top_v)},
        {'id': 'sky_mid', 'name': 'Sky Mid', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.32, 1.0, 0.50), 'rgb': make_v_rgb(sky_mid_v)},
        {'id': 'sky_low', 'name': 'Sky Low', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.48, 1.0, 0.68), 'rgb': make_v_rgb(sky_low_v)},
        # 2. Night Crescent Moon & Stars (v >= 0.75)
        {
            'id': 'night_moon', 'name': 'Crescent Moon', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[214/S, 54/S], [228/S, 64/S], [228/S, 84/S], [212/S, 94/S], [196/S, 90/S], [208/S, 82/S], [214/S, 72/S], [208/S, 60/S]],
            'rgb': make_const_rgb(rgb_from_255(246, 232, 152)),
            'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0]),
        },
        {'id': 'star_l', 'name': 'Star L', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(104/S, 58/S, 6.5/S, 2/S), 'rgb': make_const_rgb(rgb_from_255(250, 238, 162)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.50, 1.0])},
        {'id': 'star_m', 'name': 'Star M', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(160/S, 42/S, 5.5/S, 1.8/S), 'rgb': make_const_rgb(rgb_from_255(250, 238, 162)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.50, 1.0])},
        # 3. Clearing Meadow Ground + Flanking Pine Trees
        {'id': 'meadow', 'name': 'Meadow Ground', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[0.0, 0.60], [0.5, 0.58], [1.0, 0.60], [1.0, 1.02], [0.0, 1.02]], 'rgb': make_v_rgb(ground_v)},
        {'id': 'pine_l1', 'name': 'Pine Left 1', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[12/S, 204/S], [48/S, 78/S], [82/S, 204/S]], 'rgb': make_v_rgb(tree_v)},
        {'id': 'pine_l2', 'name': 'Pine Left 2', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[58/S, 202/S], [84/S, 108/S], [108/S, 202/S]], 'rgb': make_v_rgb(tree_v)},
        {'id': 'pine_r1', 'name': 'Pine Right 1', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[238/S, 204/S], [272/S, 78/S], [308/S, 204/S]], 'rgb': make_v_rgb(tree_v)},
        {'id': 'pine_r2', 'name': 'Pine Right 2', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[212/S, 202/S], [236/S, 108/S], [262/S, 202/S]], 'rgb': make_v_rgb(tree_v)},
        # 4. Warm Radial Firelight Glow on Clearing & Sky (scales smoothly with Fire Intensity u!)
        {
            'id': 'fire_ground_glow', 'name': 'Firelight Ground Glow', 'kind': 'emergent_detail', 'smooth': True,
            'pts': ellipse_pts(160/S, 228/S, 96/S, 42/S, K=18),
            'rgb': make_const_rgb(rgb_from_255(248, 174, 76)),
            'vis': make_u_grid([0.0, 0.30, 0.65, 0.88, 1.0]),
            'max_alpha': 0.50,
        },
        # 5. Stationary Stone Firepit Ring + Crossed Wooden Logs
        {'id': 'stone_ring', 'name': 'Stone Firepit Ring', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 232/S, 68/S, 27/S, K=18), 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(142, 146, 152), rgb_from_255(132, 128, 126), rgb_from_255(94, 106, 120)))},
        {'id': 'pit_ash', 'name': 'Firepit Center', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 231/S, 50/S, 18/S, K=16), 'rgb': make_u_rgb(interp5_rgb(rgb_from_255(86, 84, 82), rgb_from_255(168, 96, 48), rgb_from_255(228, 124, 52)))},
        {'id': 'log_1', 'name': 'Crossed Log 1', 'kind': 'static_poly', 'smooth': False, 'pts': [[122/S, 214/S], [198/S, 234/S], [192/S, 246/S], [116/S, 226/S]], 'rgb': make_const_rgb(rgb_from_255(136, 76, 46))},
        {'id': 'log_2', 'name': 'Crossed Log 2', 'kind': 'static_poly', 'smooth': False, 'pts': [[122/S, 236/S], [196/S, 214/S], [202/S, 226/S], [128/S, 246/S]], 'rgb': make_const_rgb(rgb_from_255(118, 64, 38))},
        # 6. Dormant Smoke Wisp (ONLY at u <= 0.25)
        {
            'id': 'dormant_smoke', 'name': 'Dormant Smoke Wisp', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[158/S, 198/S], [166/S, 178/S], [154/S, 156/S], [162/S, 140/S], [168/S, 158/S], [162/S, 180/S]],
            'rgb': make_const_rgb(rgb_from_255(214, 224, 234)),
            'vis': make_u_grid([1.0, 0.30, 0.0, 0.0, 0.0]),
            'max_alpha': 0.72,
        },
        # 7. HERO PIVOT-ANCHORED MULTI-LAYERED ROARING FLAMES (scale cleanly from firepit center as u: 0 -> 1!)
        {
            'id': 'flame_outer', 'name': 'Outer Red-Orange Blaze', 'kind': 'emergent_detail', 'smooth': True, 'pivot': piv_fire,
            'pts': [[120/S, 224/S], [112/S, 178/S], [126/S, 150/S], [136/S, 168/S], [156/S, 102/S], [176/S, 150/S], [194/S, 130/S], [206/S, 180/S], [198/S, 224/S], [160/S, 236/S]],
            'rgb': make_const_rgb(rgb_from_255(234, 78, 48)),
            'sx': make_u_grid(fl_sc_u), 'sy': make_u_grid(fl_sc_u), 'vis': make_u_grid(fl_vis_u),
        },
        {
            'id': 'flame_mid', 'name': 'Mid Orange Flame', 'kind': 'emergent_detail', 'smooth': True, 'pivot': piv_fire,
            'pts': [[130/S, 224/S], [126/S, 182/S], [142/S, 156/S], [160/S, 128/S], [178/S, 160/S], [192/S, 184/S], [186/S, 224/S], [160/S, 232/S]],
            'rgb': make_const_rgb(rgb_from_255(250, 148, 46)),
            'sx': make_u_grid(fl_sc_u), 'sy': make_u_grid(fl_sc_u), 'vis': make_u_grid(fl_vis_u),
        },
        {
            'id': 'flame_core', 'name': 'Inner Yellow Core', 'kind': 'emergent_detail', 'smooth': True, 'pivot': piv_fire,
            'pts': [[142/S, 224/S], [142/S, 194/S], [160/S, 164/S], [178/S, 194/S], [176/S, 224/S], [160/S, 230/S]],
            'rgb': make_const_rgb(rgb_from_255(254, 224, 96)),
            'sx': make_u_grid(fl_sc_u), 'sy': make_u_grid(fl_sc_u), 'vis': make_u_grid(fl_vis_u),
        },
    ]

    return {'case': 'campfire', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_volcano_time_program() -> dict:
    """Agent Kinematic Plan for `volcano_time` (u: Eruption Dormant->Smoking->Erupting, v: Day->Sunset->Night)."""
    S = 320.0
    sky_top_v = [rgb_from_255(116, 195, 233), rgb_from_255(174, 206, 226), rgb_from_255(234, 121, 107), rgb_from_255(82, 68, 112), rgb_from_255(20, 43, 76)]
    sky_mid_v = [rgb_from_255(138, 206, 235), rgb_from_255(214, 218, 206), rgb_from_255(243, 148, 104), rgb_from_255(112, 82, 118), rgb_from_255(22, 57, 92)]
    sky_low_v = [rgb_from_255(158, 218, 240), rgb_from_255(242, 224, 188), rgb_from_255(248, 176, 112), rgb_from_255(146, 98, 122), rgb_from_255(28, 68, 106)]
    sea_v = interp5_rgb(rgb_from_255(62, 175, 197), rgb_from_255(116, 96, 130), rgb_from_255(21, 53, 88))

    # Cone transitions from lush green (u=0) -> dark basalt charcoal (u=0.5..1.0), tinted by time v!
    cone_3x3 = [
        [rgb_from_255(76, 142, 92),  rgb_from_255(118, 122, 66), rgb_from_255(34, 94, 86)],  # u=0 dormant green
        [rgb_from_255(98, 76, 70),   rgb_from_255(94, 68, 66),   rgb_from_255(64, 62, 74)],  # u=0.5 smoking basalt
        [rgb_from_255(84, 68, 66),   rgb_from_255(84, 62, 64),   rgb_from_255(54, 54, 68)],  # u=1.0 erupting dark rock
    ]
    cone_rgb = [[[0, 0, 0] for _ in range(5)] for _ in range(5)]
    for iu in range(5):
        fu = iu * 0.5; u0 = min(int(fu), 1); du = fu - u0
        for iv in range(5):
            fv = iv * 0.5; v0 = min(int(fv), 1); dv = fv - v0
            c = (1-du)*(1-dv)*np.array(cone_3x3[u0][v0]) + du*(1-dv)*np.array(cone_3x3[u0+1][v0]) + (1-du)*dv*np.array(cone_3x3[u0][v0+1]) + du*dv*np.array(cone_3x3[u0+1][v0+1])
            cone_rgb[iu][iv] = c.tolist()

    layers = [
        # 1. Sky Bands (vary along v: Day -> Sunset -> Night!)
        {'id': 'sky_top', 'name': 'Sky Top', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.34), 'rgb': make_v_rgb(sky_top_v)},
        {'id': 'sky_mid', 'name': 'Sky Mid', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.32, 1.0, 0.50), 'rgb': make_v_rgb(sky_mid_v)},
        {'id': 'sky_low', 'name': 'Sky Low', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.48, 1.0, 0.66), 'rgb': make_v_rgb(sky_low_v)},
        # 2. HERO `rigid_track`: Descending Sun along v (high at Day v=0 -> horizon at Sunset v=0.5 -> gone at Night v=1.0!)
        {
            'id': 'sun_body', 'name': 'Descending Sun', 'kind': 'rigid_track', 'smooth': True,
            'pts': ellipse_pts(92/S, 80/S, 21/S, 21/S, K=16),
            'rgb': make_v_rgb(interp5_rgb(rgb_from_255(250, 206, 78), rgb_from_255(252, 198, 92), rgb_from_255(252, 198, 92))),
            'ty': make_v_grid([0.0, 0.16, 0.31, 0.42, 0.45]),
            'vis': make_v_grid([1.0, 1.0, 1.0, 0.0, 0.0]),
        },
        # 3. Night Crescent Moon & Stars (v >= 0.75)
        {
            'id': 'night_moon', 'name': 'Crescent Moon', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[96/S, 60/S], [84/S, 70/S], [84/S, 88/S], [98/S, 98/S], [112/S, 92/S], [100/S, 86/S], [96/S, 76/S], [102/S, 66/S]],
            'rgb': make_const_rgb(rgb_from_255(248, 232, 148)),
            'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0]),
        },
        # 4. Mid-Eruption Smoke Plume (peaks at u=0.5) & Full Eruption Mushroom Ash Cloud (peaks at u=1.0)
        {
            'id': 'smoke_plume', 'name': 'Smoking Plume', 'kind': 'emergent_detail', 'smooth': True,
            'pts': cloud_blob_pts(198/S, 94/S, 42/S, 32/S, lobes=6, amp=0.18, K=18),
            'rgb': make_v_rgb(interp5_rgb(rgb_from_255(152, 162, 170), rgb_from_255(158, 144, 142), rgb_from_255(112, 126, 140))),
            'vis': make_u_grid([0.0, 0.55, 1.0, 0.0, 0.0]),
        },
        {
            'id': 'ash_cloud', 'name': 'Eruption Ash Mushroom Cloud', 'kind': 'emergent_detail', 'smooth': True,
            'pts': cloud_blob_pts(160/S, 54/S, 108/S, 44/S, lobes=8, amp=0.16, K=24),
            'rgb': make_const_rgb(rgb_from_255(94, 94, 106)),
            'vis': make_u_grid([0.0, 0.0, 0.0, 0.72, 1.0]),
        },
        # 5. Ocean Sea Horizon
        {'id': 'ocean_sea', 'name': 'Island Ocean', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.61, 1.0, 1.0), 'rgb': make_v_rgb(sea_v)},
        # 6. Lava Fountain Jet behind/out of Crater (u >= 0.75)
        {
            'id': 'lava_fountain', 'name': 'Lava Fountain', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [160/S, 140/S],
            'pts': [[136/S, 142/S], [122/S, 96/S], [148/S, 114/S], [160/S, 76/S], [174/S, 112/S], [198/S, 96/S], [184/S, 142/S]],
            'rgb': make_const_rgb(rgb_from_255(254, 152, 52)),
            'vis': make_u_grid([0.0, 0.0, 0.0, 0.58, 1.0]),
        },
        # 7. Stationary Volcano Island Cone (Green -> Dark Basalt)
        {'id': 'volcano_cone', 'name': 'Volcano Cone', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[58/S, 232/S], [108/S, 184/S], [134/S, 134/S], [186/S, 134/S], [214/S, 184/S], [264/S, 232/S], [160/S, 242/S]], 'rgb': cone_rgb},
        # 8. Glowing Crater Rim & Flowing Branched Lava Rivers (emerge cleanly as u: 0.4 -> 1.0!)
        {
            'id': 'crater_glow', 'name': 'Glowing Crater', 'kind': 'emergent_detail', 'smooth': True,
            'pts': ellipse_pts(160/S, 138/S, 24/S, 8/S, K=12),
            'rgb': make_const_rgb(rgb_from_255(254, 206, 76)),
            'vis': make_u_grid([0.0, 0.35, 0.75, 0.95, 1.0]),
        },
        {
            'id': 'lava_river_l', 'name': 'Left Lava River', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[144/S, 140/S], [152/S, 140/S], [126/S, 198/S], [106/S, 238/S], [94/S, 238/S], [116/S, 194/S]],
            'rgb': make_const_rgb(rgb_from_255(254, 156, 48)),
            'vis': make_u_grid([0.0, 0.0, 0.45, 0.85, 1.0]),
        },
        {
            'id': 'lava_river_r', 'name': 'Right Lava River', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[168/S, 140/S], [176/S, 140/S], [202/S, 196/S], [224/S, 238/S], [212/S, 238/S], [190/S, 194/S]],
            'rgb': make_const_rgb(rgb_from_255(254, 156, 48)),
            'vis': make_u_grid([0.0, 0.0, 0.45, 0.85, 1.0]),
        },
        {
            'id': 'lava_water_glow', 'name': 'Lava Water Reflections', 'kind': 'emergent_detail', 'smooth': True,
            'pts': ellipse_pts(160/S, 256/S, 84/S, 16/S, K=16),
            'rgb': make_const_rgb(rgb_from_255(246, 126, 56)),
            'vis': [[(0.0 if iu < 3 else (0.45 if iu == 3 else 1.0) * (0.45 + 0.55 * (iv / 4.0))) for iv in range(5)] for iu in range(5)],
            'max_alpha': 0.72,
        },
    ]

    return {'case': 'volcano_time', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_rocket_sky_program() -> dict:
    """Agent Kinematic Plan for `rocket_sky` (u: Launch Altitude Pad->High Ascent, v: Day->Sunset->Space)."""
    S = 320.0
    sky_top_v = [rgb_from_255(91, 189, 234), rgb_from_255(168, 204, 228), rgb_from_255(243, 116, 97), rgb_from_255(94, 68, 122), rgb_from_255(40, 41, 97)]
    sky_mid_v = [rgb_from_255(96, 194, 236), rgb_from_255(212, 218, 204), rgb_from_255(248, 156, 96), rgb_from_255(122, 84, 128), rgb_from_255(42, 43, 102)]
    sky_low_v = [rgb_from_255(102, 198, 238), rgb_from_255(242, 224, 184), rgb_from_255(252, 196, 98), rgb_from_255(154, 102, 132), rgb_from_255(44, 45, 106)]

    # HERO LARGE-DISPLACEMENT RIGID TRAJECTORY: entire rocket assembly translates upward smoothly along u!
    # Measured from anchors: c=0 nose=94, fin=259 (center~176); c=1 nose=73, fin=203 (center~138, scale~0.82); c=2 nose=41, fin=171 (center~106, scale~0.82)
    piv_r = [160.0 / S, 176.0 / S]
    rkt_ty = make_u_grid([0.0, -0.062, -0.120, -0.172, -0.220])
    rkt_sc = make_u_grid([1.00, 0.90, 0.82, 0.81, 0.80])

    layers = [
        # 1. Sky Bands (vary along v!)
        {'id': 'sky_top', 'name': 'Sky Top', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.36), 'rgb': make_v_rgb(sky_top_v)},
        {'id': 'sky_mid', 'name': 'Sky Mid', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.34, 1.0, 0.62), 'rgb': make_v_rgb(sky_mid_v)},
        {'id': 'sky_low', 'name': 'Sky Low', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.60, 1.0, 0.86), 'rgb': make_v_rgb(sky_low_v)},
        # 2. Sun (Day v=0), Clouds (Day & Sunset v <= 0.5), Crescent Moon & Stars (Space v >= 0.75)
        {'id': 'day_sun', 'name': 'Day Sun', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(226/S, 88/S, 20/S, 20/S, K=16), 'rgb': make_const_rgb(rgb_from_255(250, 202, 74)), 'vis': make_v_grid([1.0, 0.35, 0.0, 0.0, 0.0])},
        {'id': 'cloud_l', 'name': 'Left Cloud', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(72/S, 118/S, 32/S, 11/S, lobes=4, amp=0.18, K=14), 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(250, 252, 255), rgb_from_255(250, 188, 152), rgb_from_255(60, 62, 118))), 'vis': make_v_grid([1.0, 1.0, 0.85, 0.0, 0.0])},
        {'id': 'cloud_r', 'name': 'Right Cloud', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(254/S, 152/S, 28/S, 10/S, lobes=4, amp=0.18, K=14), 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(250, 252, 255), rgb_from_255(250, 188, 152), rgb_from_255(60, 62, 118))), 'vis': make_v_grid([1.0, 1.0, 0.85, 0.0, 0.0])},
        {
            'id': 'space_moon', 'name': 'Space Moon', 'kind': 'emergent_detail', 'smooth': True,
            'pts': [[224/S, 62/S], [238/S, 74/S], [238/S, 94/S], [222/S, 106/S], [206/S, 102/S], [218/S, 94/S], [224/S, 82/S], [218/S, 70/S]],
            'rgb': make_const_rgb(rgb_from_255(250, 232, 146)),
            'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0]),
        },
        {'id': 'star_1', 'name': 'Star 1', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(66/S, 104/S, 6.5/S, 2/S), 'rgb': make_const_rgb(rgb_from_255(252, 236, 154)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.50, 1.0])},
        {'id': 'star_2', 'name': 'Star 2', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(264/S, 134/S, 6.5/S, 2/S), 'rgb': make_const_rgb(rgb_from_255(252, 236, 154)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.50, 1.0])},
        # 3. Stationary Launchpad Deck
        {'id': 'launchpad', 'name': 'Launchpad Deck', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(0.0, 262/S, 1.0, 1.0), 'rgb': make_const_rgb(rgb_from_255(94, 102, 114))},
        # 4. Growing Exhaust Jet Plume & Billowing Launchpad Smoke Clouds (coupled cleanly to Altitude u!)
        {
            'id': 'exhaust_jet', 'name': 'Exhaust Jet Flame', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [160/S, 260/S],
            'pts': [[146/S, 166/S], [174/S, 166/S], [182/S, 262/S], [138/S, 262/S]],
            'rgb': make_const_rgb(rgb_from_255(252, 198, 76)),
            'sy': make_u_grid([0.02, 0.35, 0.62, 0.85, 1.05]),
            'vis': make_u_grid([0.0, 0.55, 0.90, 0.98, 1.0]),
        },
        {
            'id': 'exhaust_inner', 'name': 'Exhaust Core Flame', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [160/S, 260/S],
            'pts': [[152/S, 174/S], [168/S, 174/S], [174/S, 262/S], [146/S, 262/S]],
            'rgb': make_const_rgb(rgb_from_255(254, 240, 178)),
            'sy': make_u_grid([0.02, 0.32, 0.58, 0.82, 1.02]),
            'vis': make_u_grid([0.0, 0.55, 0.90, 0.98, 1.0]),
        },
        {
            'id': 'smoke_left', 'name': 'Launch Smoke Left', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [92/S, 262/S],
            'pts': cloud_blob_pts(86/S, 234/S, 68/S, 32/S, lobes=5, amp=0.18, K=18),
            'rgb': make_const_rgb(rgb_from_255(242, 238, 222)),
            'sx': make_u_grid([0.05, 0.45, 0.68, 0.88, 1.06]), 'sy': make_u_grid([0.05, 0.40, 0.62, 0.84, 1.06]),
            'vis': make_u_grid([0.0, 0.50, 0.85, 0.96, 1.0]),
        },
        {
            'id': 'smoke_right', 'name': 'Launch Smoke Right', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [228/S, 262/S],
            'pts': cloud_blob_pts(234/S, 234/S, 68/S, 32/S, lobes=5, amp=0.18, K=18),
            'rgb': make_const_rgb(rgb_from_255(242, 238, 222)),
            'sx': make_u_grid([0.05, 0.45, 0.68, 0.88, 1.06]), 'sy': make_u_grid([0.05, 0.40, 0.62, 0.84, 1.06]),
            'vis': make_u_grid([0.0, 0.50, 0.85, 0.96, 1.0]),
        },
        # 5. HERO PERSISTENT RIGID-TRACK ROCKET ASSEMBLY (shared exact pivot, ty, sx, sy -> 100% rigid ascent!)
        {
            'id': 'rkt_fin_l', 'name': 'Rocket Fin Left', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_r,
            'pts': [[128/S, 206/S], [110/S, 232/S], [112/S, 258/S], [134/S, 240/S]],
            'rgb': make_const_rgb(rgb_from_255(234, 78, 78)),
            'ty': rkt_ty, 'sx': rkt_sc, 'sy': rkt_sc,
        },
        {
            'id': 'rkt_fin_r', 'name': 'Rocket Fin Right', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_r,
            'pts': [[192/S, 206/S], [210/S, 232/S], [208/S, 258/S], [186/S, 240/S]],
            'rgb': make_const_rgb(rgb_from_255(234, 78, 78)),
            'ty': rkt_ty, 'sx': rkt_sc, 'sy': rkt_sc,
        },
        {
            'id': 'rkt_nozzle', 'name': 'Rocket Nozzle', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv_r,
            'pts': [[142/S, 242/S], [178/S, 242/S], [182/S, 254/S], [138/S, 254/S]],
            'rgb': make_const_rgb(rgb_from_255(112, 122, 134)),
            'ty': rkt_ty, 'sx': rkt_sc, 'sy': rkt_sc,
        },
        {
            'id': 'rkt_body', 'name': 'Rocket White Body', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_r,
            'pts': [[160/S, 94/S], [184/S, 128/S], [194/S, 182/S], [184/S, 244/S], [136/S, 244/S], [126/S, 182/S], [136/S, 128/S]],
            'rgb': make_const_rgb(rgb_from_255(248, 250, 252)),
            'ty': rkt_ty, 'sx': rkt_sc, 'sy': rkt_sc,
        },
        {
            'id': 'rkt_nose', 'name': 'Rocket Red Nosecone', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_r,
            'pts': [[160/S, 94/S], [184/S, 128/S], [136/S, 128/S]],
            'rgb': make_const_rgb(rgb_from_255(234, 78, 78)),
            'ty': rkt_ty, 'sx': rkt_sc, 'sy': rkt_sc,
        },
        {
            'id': 'rkt_win_ring', 'name': 'Porthole Ring', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_r,
            'pts': ellipse_pts(160/S, 164/S, 19/S, 19/S, K=16),
            'rgb': make_const_rgb(rgb_from_255(114, 124, 138)),
            'ty': rkt_ty, 'sx': rkt_sc, 'sy': rkt_sc,
        },
        {
            'id': 'rkt_win_glass', 'name': 'Porthole Glass', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_r,
            'pts': ellipse_pts(160/S, 164/S, 13.5/S, 13.5/S, K=16),
            'rgb': make_const_rgb(rgb_from_255(138, 206, 238)),
            'ty': rkt_ty, 'sx': rkt_sc, 'sy': rkt_sc,
        },
    ]

    return {'case': 'rocket_sky', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_aquarium_program() -> dict:
    """Agent Kinematic Plan for `aquarium` (u: Water Level & Swimming Clownfish, v: Daylight->Coral->Biolum Night)."""
    S = 320.0
    # Measured circular glass fishbowl inner cavity wall for y in [74..284] (center 160, 170, rx_in=128, ry_in=116)
    ys_bowl = np.linspace(74.0, 282.0, 22)
    xL_bowl, xR_bowl = [], []
    for y in ys_bowl:
        dy = (y - 170.0) / 118.0
        hw = 128.0 * math.sqrt(max(1.0 - dy * dy, 0.04))
        xL_bowl.append((160.0 - hw) / S)
        xR_bowl.append((160.0 + hw) / S)

    # Outer & inner glass contour
    oL = [[max(18/S, xL_bowl[k] - 11/S), ys_bowl[k]/S] for k in range(len(ys_bowl))]
    oR = [[min(302/S, xR_bowl[k] + 11/S), ys_bowl[k]/S] for k in range(len(ys_bowl))]
    bowl_outer = [[62/S, 44/S]] + oL + oR[::-1] + [[258/S, 44/S]]
    iL = [[xL_bowl[k], ys_bowl[k]/S] for k in range(len(ys_bowl))]
    iR = [[xR_bowl[k], ys_bowl[k]/S] for k in range(len(ys_bowl))]
    bowl_inner = [[70/S, 50/S]] + iL + iR[::-1] + [[250/S, 50/S]]

    water_body_v = interp5_rgb(rgb_from_255(126, 204, 232), rgb_from_255(52, 182, 192), rgb_from_255(36, 72, 134))
    water_men_v = interp5_rgb(rgb_from_255(174, 226, 244), rgb_from_255(114, 212, 218), rgb_from_255(68, 114, 176))
    sand_v = interp5_rgb(rgb_from_255(234, 206, 152), rgb_from_255(228, 198, 146), rgb_from_255(198, 168, 126))
    kelp_v = interp5_rgb(rgb_from_255(94, 168, 92), rgb_from_255(86, 174, 112), rgb_from_255(64, 216, 198))

    # Measured exact swimming clownfish trajectory across u: (162, 240) -> (192, 192) -> (193, 161)!
    piv_fish = [162.0 / S, 240.0 / S]
    fish_tx = make_u_grid([0.0, 0.048, 0.094, 0.096, 0.098])
    fish_ty = make_u_grid([0.0, -0.078, -0.150, -0.200, -0.246])

    layers = [
        # 1. Stationary Glass Bowl Outline & Backdrop
        {'id': 'bowl_outer', 'name': 'Bowl Outer Glass', 'kind': 'static_poly', 'smooth': True, 'pts': bowl_outer, 'rgb': make_const_rgb(rgb_from_255(168, 194, 214))},
        {'id': 'bowl_inner', 'name': 'Bowl Inner Glass', 'kind': 'static_poly', 'smooth': True, 'pts': bowl_inner, 'rgb': make_const_rgb(rgb_from_255(226, 238, 246))},
        # 2. HERO `clipped_fill`: Smoothly Rising Aquarium Water!
        {
            'id': 'bowl_water', 'name': 'Rising Aquarium Water', 'kind': 'clipped_fill',
            'cavity_y': (ys_bowl / S).tolist(), 'cavity_xL': xL_bowl, 'cavity_xR': xR_bowl,
            'h_u': [0.51, 0.64, 0.78, 0.87, 0.94],
            'body_rgb': make_v_rgb(water_body_v), 'meniscus_rgb': make_v_rgb(water_men_v), 'meniscus_ry': 0.036,
        },
        # 3. Curved Sandy Aquarium Floor
        {
            'id': 'sand_floor', 'name': 'Sandy Floor', 'kind': 'chromatic_poly', 'smooth': True,
            'pts': [[72/S, 256/S], [118/S, 250/S], [164/S, 256/S], [212/S, 250/S], [248/S, 258/S], [224/S, 282/S], [160/S, 288/S], [96/S, 282/S]],
            'rgb': make_v_rgb(sand_v),
        },
        # 4. Growing Kelp Fronds (rooted in sand, scale smoothly upward as water level u rises!)
        {
            'id': 'kelp_left', 'name': 'Left Kelp', 'kind': 'rigid_track', 'smooth': True, 'pivot': [102/S, 258/S],
            'pts': [[96/S, 258/S], [82/S, 202/S], [96/S, 152/S], [110/S, 202/S], [108/S, 258/S]],
            'rgb': make_v_rgb(kelp_v),
            'sy': make_u_grid([0.46, 0.65, 0.84, 0.96, 1.08]), 'sx': make_u_grid([0.75, 0.85, 0.95, 1.0, 1.05]),
        },
        {
            'id': 'kelp_right', 'name': 'Right Kelp', 'kind': 'rigid_track', 'smooth': True, 'pivot': [224/S, 258/S],
            'pts': [[218/S, 258/S], [214/S, 206/S], [232/S, 160/S], [238/S, 208/S], [230/S, 258/S]],
            'rgb': make_v_rgb(kelp_v),
            'sy': make_u_grid([0.44, 0.64, 0.82, 0.96, 1.08]), 'sx': make_u_grid([0.75, 0.85, 0.95, 1.0, 1.05]),
        },
        # 5. Emergent Coral Reefs (grow cleanly from Tropical v=0.5 -> Bioluminescent Neon Night v=1.0!)
        {
            'id': 'coral_pink_l', 'name': 'Left Coral Reef', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [82/S, 254/S],
            'pts': [[76/S, 254/S], [60/S, 214/S], [74/S, 206/S], [84/S, 224/S], [92/S, 198/S], [102/S, 212/S], [90/S, 254/S]],
            'rgb': make_v_rgb(interp5_rgb(rgb_from_255(234, 108, 126), rgb_from_255(236, 102, 128), rgb_from_255(214, 102, 242))),
            'vis': [[(0.0 if (iv < 2 or iu == 0) else (0.75 if iv == 2 else 1.0)) for iv in range(5)] for iu in range(5)],
        },
        {
            'id': 'coral_gold_r', 'name': 'Right Coral Reef', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [208/S, 254/S],
            'pts': [[198/S, 254/S], [190/S, 218/S], [204/S, 212/S], [212/S, 228/S], [222/S, 204/S], [232/S, 218/S], [216/S, 254/S]],
            'rgb': make_v_rgb(interp5_rgb(rgb_from_255(246, 196, 82), rgb_from_255(246, 196, 82), rgb_from_255(248, 214, 112))),
            'vis': [[(0.0 if (iv < 2 or iu == 0) else (0.75 if iv == 2 else 1.0)) for iv in range(5)] for iu in range(5)],
        },
        # 6. HERO PERSISTENT `rigid_track` SWIMMING CLOWNFISH (body + tail + 2 crisp white stripes!)
        {
            'id': 'fish_tail', 'name': 'Clownfish Tail', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_fish,
            'pts': [[182/S, 240/S], [198/S, 228/S], [198/S, 252/S]],
            'rgb': make_const_rgb(rgb_from_255(244, 122, 42)),
            'tx': fish_tx, 'ty': fish_ty,
        },
        {
            'id': 'fish_body', 'name': 'Clownfish Body', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_fish,
            'pts': ellipse_pts(162/S, 240/S, 24/S, 14/S, K=16),
            'rgb': make_const_rgb(rgb_from_255(246, 126, 42)),
            'tx': fish_tx, 'ty': fish_ty,
        },
        {
            'id': 'fish_stripe1', 'name': 'Clownfish Stripe 1', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_fish,
            'pts': rect_pts(150/S, 228/S, 158/S, 252/S),
            'rgb': make_const_rgb(rgb_from_255(250, 250, 252)),
            'tx': fish_tx, 'ty': fish_ty,
        },
        {
            'id': 'fish_stripe2', 'name': 'Clownfish Stripe 2', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_fish,
            'pts': rect_pts(168/S, 229/S, 175/S, 251/S),
            'rgb': make_const_rgb(rgb_from_255(250, 250, 252)),
            'tx': fish_tx, 'ty': fish_ty,
        },
        # 7. Rising Water Bubbles strictly inside water (`liquid_ref='bowl_water'`)
        {
            'id': 'aq_bub1', 'name': 'Air Bubble 1', 'kind': 'emergent_detail', 'smooth': True,
            'liquid_ref': 'bowl_water', 'liquid_rel_f': 0.72, 'liquid_rel_x': -0.18,
            'pts': ellipse_pts(0.5, 0.5, 6/S, 6/S, K=10),
            'rgb': make_const_rgb(rgb_from_255(204, 242, 252)),
            'vis': make_u_grid([0.35, 0.70, 0.90, 1.0, 1.0]),
        },
        {
            'id': 'aq_bub2', 'name': 'Air Bubble 2', 'kind': 'emergent_detail', 'smooth': True,
            'liquid_ref': 'bowl_water', 'liquid_rel_f': 0.85, 'liquid_rel_x': -0.10,
            'pts': ellipse_pts(0.5, 0.5, 4.5/S, 4.5/S, K=10),
            'rgb': make_const_rgb(rgb_from_255(204, 242, 252)),
            'vis': make_u_grid([0.0, 0.45, 0.85, 1.0, 1.0]),
        },
        # 8. Glass Top Rim & Left Curved Specular Reflection (on top of water!)
        {'id': 'bowl_rim_out', 'name': 'Bowl Rim Outer', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 44/S, 98/S, 19/S, K=20), 'rgb': make_const_rgb(rgb_from_255(178, 202, 220))},
        {'id': 'bowl_rim_in', 'name': 'Bowl Rim Inner', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 44/S, 86/S, 13/S, K=20), 'rgb': make_const_rgb(rgb_from_255(228, 240, 248))},
        {'id': 'bowl_specular', 'name': 'Bowl Specular Glint', 'kind': 'static_poly', 'smooth': True, 'pts': [[36/S, 162/S], [48/S, 120/S], [60/S, 126/S], [48/S, 166/S]], 'rgb': make_const_rgb([1.0, 1.0, 1.0]), 'max_alpha': 0.55},
    ]

    return {'case': 'aquarium', 'clip_circle': None, 'layers': layers}


ALL_HYBRID_CASES = [
    'potion', 'cottage', 'bonsai', 'lighthouse',
    'hourglass', 'coffee_mug', 'campfire', 'volcano_time', 'rocket_sky', 'aquarium',
    'thermometer', 'battery_charge', 'wine_glass', 'fish_tank_rect', 'hot_air_balloon',
    'sailboat_sea', 'submarine_dive', 'ferris_wheel', 'windmill_hill', 'clock_tower',
    'sunflower_grow', 'cactus_bloom', 'ice_cream_melt', 'candle_wax', 'teapot_pour',
    'traffic_light', 'snow_globe', 'magic_book', 'desk_lamp', 'ufo_abduction',
    'balloon_deflate', 'tree_wilt',
]


def build_scene_program(case: str) -> dict:
    from agent_plans_20 import CODEX_20_BUILDERS
    builders = {
        'potion': build_potion_program,
        'cottage': build_cottage_program,
        'bonsai': build_bonsai_program,
        'lighthouse': build_lighthouse_program,
        'hourglass': build_hourglass_program,
        'coffee_mug': build_coffee_mug_program,
        'campfire': build_campfire_program,
        'volcano_time': build_volcano_time_program,
        'rocket_sky': build_rocket_sky_program,
        'aquarium': build_aquarium_program,
        **CODEX_20_BUILDERS,
    }
    if case not in builders:
        raise ValueError(f'Unknown hybrid case: {case}')
    return builders[case]()

