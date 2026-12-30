"""Declarative Agent-Planned Semantic-Kinematic Scene Programs for the 20 new Codex-generated 2D cases.

Every single program uses exclusively our 5 universal differentiable vector motion laws:
  - static_poly, clipped_fill (single / draining / fill_axis), rigid_track (translation / rotation / pivot scale),
    chromatic_poly, emergent_detail (including liquid_ref surface riders!)
Strict axis convention: axis 0 = u (horizontal col 0..4), axis 1 = v (vertical row 0..4).
"""
import math
import numpy as np
from agent_plans import (
    ellipse_pts, rect_pts, star4_pts, cloud_blob_pts,
    rgb_from_255, make_const_rgb, make_u_rgb, make_v_rgb,
    interp5_rgb, make_u_grid, make_v_grid,
)

S = 320.0


def sky_day_sunset_night(day_rgb, sun_rgb, night_rgb, gh_rgb=None, tw_rgb=None):
    """5 smooth perceptual sky stops along v/u avoiding muddy gray midpoints."""
    gh = gh_rgb if gh_rgb else [0.55 * day_rgb[k] + 0.45 * sun_rgb[k] for k in range(3)]
    tw = tw_rgb if tw_rgb else [0.42 * sun_rgb[k] + 0.58 * night_rgb[k] for k in range(3)]
    return [day_rgb, gh, sun_rgb, tw, night_rgb]


def build_thermometer_program() -> dict:
    # Vertical mercury column cavity x=150..170, y=54..232
    ys = np.linspace(54.0, 232.0, 14)
    xL = [150.0 / S] * len(ys)
    xR = [170.0 / S] * len(ys)
    merc_u = interp5_rgb(rgb_from_255(56, 189, 248), rgb_from_255(245, 158, 11), rgb_from_255(239, 68, 68))
    merc_hi_u = interp5_rgb(rgb_from_255(125, 211, 252), rgb_from_255(251, 191, 36), rgb_from_255(248, 113, 113))
    layers = [
        {'id': 'tube_outer', 'name': 'Glass Tube Outer', 'kind': 'static_poly', 'smooth': True, 'pts': rect_pts(140/S, 38/S, 180/S, 238/S), 'rgb': make_const_rgb(rgb_from_255(203, 213, 225))},
        {'id': 'bulb_outer', 'name': 'Glass Bulb Outer', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 250/S, 36/S, 36/S, K=18), 'rgb': make_const_rgb(rgb_from_255(203, 213, 225))},
        {'id': 'tube_inner', 'name': 'Glass Tube Inner', 'kind': 'static_poly', 'smooth': True, 'pts': rect_pts(147/S, 44/S, 173/S, 238/S), 'rgb': make_const_rgb(rgb_from_255(244, 248, 252))},
        {'id': 'bulb_inner', 'name': 'Glass Bulb Inner', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 250/S, 29/S, 29/S, K=18), 'rgb': make_const_rgb(rgb_from_255(244, 248, 252))},
        # HERO clipped_fill rising mercury!
        {
            'id': 'mercury_col', 'name': 'Mercury Column', 'kind': 'clipped_fill',
            'cavity_y': (ys / S).tolist(), 'cavity_xL': xL, 'cavity_xR': xR,
            'h_u': [0.16, 0.35, 0.56, 0.75, 0.94],
            'body_rgb': make_u_rgb(merc_u), 'meniscus_rgb': make_u_rgb(merc_hi_u), 'meniscus_ry': 0.016,
        },
        {'id': 'mercury_bulb', 'name': 'Mercury Bulb', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 250/S, 24/S, 24/S, K=16), 'rgb': make_u_rgb(merc_u)},
        {'id': 'bulb_glint', 'name': 'Bulb Highlight', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(151/S, 242/S, 7/S, 7/S, K=10), 'rgb': make_const_rgb([1.0, 1.0, 1.0]), 'max_alpha': 0.55},
        # Weather badges along v at top-left (76, 86)
        {'id': 'badge_snow', 'name': 'Snowflake', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(76/S, 86/S, 24/S, 7/S), 'rgb': make_const_rgb(rgb_from_255(96, 184, 240)), 'vis': make_v_grid([1.0, 0.3, 0.0, 0.0, 0.0])},
        {'id': 'badge_cloud', 'name': 'Cloud', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(76/S, 86/S, 30/S, 16/S, lobes=5, amp=0.16, K=16), 'rgb': make_const_rgb(rgb_from_255(214, 228, 240)), 'vis': make_v_grid([0.0, 0.55, 1.0, 0.45, 0.0])},
        {'id': 'badge_sun', 'name': 'Blazing Sun', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(76/S, 86/S, 22/S, 22/S, K=16), 'rgb': make_const_rgb(rgb_from_255(250, 188, 36)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
    ]
    return {'case': 'thermometer', 'clip_circle': None, 'layers': layers}


def build_battery_charge_program() -> dict:
    ys = np.linspace(80.0, 272.0, 14)
    xL = [108.0 / S] * len(ys)
    xR = [212.0 / S] * len(ys)
    col_v = interp5_rgb(rgb_from_255(34, 197, 94), rgb_from_255(14, 165, 233), rgb_from_255(245, 158, 11))
    hi_v = interp5_rgb(rgb_from_255(110, 231, 154), rgb_from_255(96, 206, 250), rgb_from_255(253, 212, 76))
    layers = [
        {'id': 'cap', 'name': 'Terminal Cap', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(132/S, 42/S, 188/S, 66/S), 'rgb': make_const_rgb(rgb_from_255(100, 116, 139))},
        {'id': 'frame', 'name': 'Battery Frame', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(92/S, 64/S, 228/S, 288/S), 'rgb': make_const_rgb(rgb_from_255(71, 85, 105))},
        {'id': 'cavity', 'name': 'Battery Inner Cavity', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(104/S, 76/S, 216/S, 276/S), 'rgb': make_const_rgb(rgb_from_255(24, 34, 52))},
        # HERO clipped_fill charge bar!
        {
            'id': 'charge_fill', 'name': 'Battery Charge Fill', 'kind': 'clipped_fill',
            'cavity_y': (ys / S).tolist(), 'cavity_xL': xL, 'cavity_xR': xR,
            'h_u': [0.16, 0.36, 0.56, 0.76, 0.94],
            'body_rgb': make_v_rgb(col_v), 'meniscus_rgb': make_v_rgb(hi_v), 'meniscus_ry': 0.012,
        },
        {'id': 'eco_leaf', 'name': 'Eco Leaf', 'kind': 'emergent_detail', 'smooth': True, 'pts': [[160/S, 156/S], [180/S, 174/S], [160/S, 204/S], [140/S, 174/S]], 'rgb': make_const_rgb(rgb_from_255(236, 253, 245)), 'vis': make_v_grid([1.0, 0.35, 0.0, 0.0, 0.0])},
        {'id': 'bolt', 'name': 'Lightning Bolt', 'kind': 'emergent_detail', 'smooth': False, 'pts': [[164/S, 140/S], [144/S, 180/S], [160/S, 180/S], [154/S, 218/S], [178/S, 172/S], [162/S, 172/S]], 'rgb': make_const_rgb(rgb_from_255(254, 249, 195)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
    ]
    return {'case': 'battery_charge', 'clip_circle': None, 'layers': layers}


def build_wine_glass_program() -> dict:
    # Curved tulip goblet inner cavity y=72..194
    ys = np.linspace(72.0, 194.0, 18)
    xL, xR = [], []
    for y in ys:
        t = (y - 72.0) / 122.0
        # Widest near y=112 (hw=60), tapering smoothly down to hw=10 at y=194
        hw = 60.0 * math.sin(max(0.15, (1.0 - t) * 0.78 + 0.22) * math.pi * 0.5)
        if y < 102.0:
            hw = 54.0 + 6.0 * (y - 72.0) / 30.0
        xL.append((160.0 - hw) / S)
        xR.append((160.0 + hw) / S)
    oL = [[xL[k] - 5/S, ys[k]/S] for k in range(len(ys))]
    oR = [[xR[k] + 5/S, ys[k]/S] for k in range(len(ys))]
    bowl_out = [[102/S, 46/S]] + oL + oR[::-1] + [[218/S, 46/S]]
    bowl_in = [[107/S, 50/S]] + [[xL[k], ys[k]/S] for k in range(len(ys))] + [[xR[k], ys[k]/S] for k in range(len(ys))][::-1] + [[213/S, 50/S]]

    body_v = interp5_rgb(rgb_from_255(242, 218, 128), rgb_from_255(244, 128, 168), rgb_from_255(146, 22, 62))
    men_v = interp5_rgb(rgb_from_255(252, 238, 178), rgb_from_255(250, 174, 200), rgb_from_255(190, 48, 92))
    layers = [
        {'id': 'stem', 'name': 'Glass Stem', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(154/S, 194/S, 166/S, 282/S), 'rgb': make_const_rgb(rgb_from_255(204, 222, 235))},
        {'id': 'foot', 'name': 'Glass Base', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 284/S, 46/S, 10/S, K=16), 'rgb': make_const_rgb(rgb_from_255(204, 222, 235))},
        {'id': 'bowl_out', 'name': 'Goblet Rim', 'kind': 'static_poly', 'smooth': True, 'pts': bowl_out, 'rgb': make_const_rgb(rgb_from_255(204, 222, 235))},
        {'id': 'bowl_in', 'name': 'Goblet Glass', 'kind': 'static_poly', 'smooth': True, 'pts': bowl_in, 'rgb': make_const_rgb(rgb_from_255(242, 248, 252))},
        {
            'id': 'wine_liquid', 'name': 'Rising Wine', 'kind': 'clipped_fill',
            'cavity_y': (ys / S).tolist(), 'cavity_xL': xL, 'cavity_xR': xR,
            'h_u': [0.24, 0.42, 0.58, 0.74, 0.88],
            'body_rgb': make_v_rgb(body_v), 'meniscus_rgb': make_v_rgb(men_v), 'meniscus_ry': 0.026,
        },
        {'id': 'champ_bub1', 'name': 'Bubble 1', 'kind': 'emergent_detail', 'smooth': True, 'liquid_ref': 'wine_liquid', 'liquid_rel_f': 0.55, 'liquid_rel_x': -0.25, 'pts': ellipse_pts(0.5, 0.5, 4/S, 4/S, K=8), 'rgb': make_const_rgb([1.0, 0.99, 0.92]), 'vis': make_v_grid([1.0, 0.35, 0.0, 0.0, 0.0])},
        {'id': 'champ_bub2', 'name': 'Bubble 2', 'kind': 'emergent_detail', 'smooth': True, 'liquid_ref': 'wine_liquid', 'liquid_rel_f': 0.78, 'liquid_rel_x': 0.22, 'pts': ellipse_pts(0.5, 0.5, 3.5/S, 3.5/S, K=8), 'rgb': make_const_rgb([1.0, 0.99, 0.92]), 'vis': make_v_grid([1.0, 0.35, 0.0, 0.0, 0.0])},
        {'id': 'glint', 'name': 'Glass Glint', 'kind': 'static_poly', 'smooth': True, 'pts': [[112/S, 86/S], [120/S, 86/S], [124/S, 146/S], [116/S, 146/S]], 'rgb': make_const_rgb([1.0, 1.0, 1.0]), 'max_alpha': 0.50},
    ]
    return {'case': 'wine_glass', 'clip_circle': None, 'layers': layers}


def build_fish_tank_rect_program() -> dict:
    ys = np.linspace(78.0, 264.0, 14)
    xL, xR = [47.0 / S] * len(ys), [273.0 / S] * len(ys)
    wat_v = interp5_rgb(rgb_from_255(112, 204, 246), rgb_from_255(45, 206, 190), rgb_from_255(30, 58, 138))
    men_v = interp5_rgb(rgb_from_255(174, 232, 254), rgb_from_255(116, 232, 220), rgb_from_255(64, 96, 178))
    kelp_v = interp5_rgb(rgb_from_255(34, 184, 92), rgb_from_255(32, 168, 108), rgb_from_255(34, 211, 238))
    piv_f = [166.0 / S, 184.0 / S]
    layers = [
        {'id': 'tank_frame', 'name': 'Tank Frame', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(38/S, 68/S, 282/S, 276/S), 'rgb': make_const_rgb(rgb_from_255(51, 65, 85))},
        {'id': 'tank_back', 'name': 'Tank Glass', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(46/S, 76/S, 274/S, 266/S), 'rgb': make_const_rgb(rgb_from_255(234, 246, 252))},
        {
            'id': 'tank_water', 'name': 'Rising Water', 'kind': 'clipped_fill',
            'cavity_y': (ys / S).tolist(), 'cavity_xL': xL, 'cavity_xR': xR,
            'h_u': [0.35, 0.50, 0.64, 0.77, 0.90],
            'body_rgb': make_v_rgb(wat_v), 'meniscus_rgb': make_v_rgb(men_v), 'meniscus_ry': 0.016,
        },
        {'id': 'sand', 'name': 'Sand Floor', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(46/S, 244/S, 274/S, 266/S), 'rgb': make_const_rgb(rgb_from_255(242, 202, 106))},
        {'id': 'plant_l', 'name': 'Left Kelp', 'kind': 'rigid_track', 'smooth': True, 'pivot': [86/S, 248/S], 'pts': [[78/S, 248/S], [70/S, 192/S], [86/S, 148/S], [100/S, 196/S], [94/S, 248/S]], 'rgb': make_v_rgb(kelp_v), 'sy': make_u_grid([0.45, 0.65, 0.85, 0.96, 1.08])},
        {'id': 'plant_r', 'name': 'Right Kelp', 'kind': 'rigid_track', 'smooth': True, 'pivot': [232/S, 248/S], 'pts': [[224/S, 248/S], [220/S, 196/S], [234/S, 152/S], [248/S, 198/S], [240/S, 248/S]], 'rgb': make_v_rgb(kelp_v), 'sy': make_u_grid([0.45, 0.65, 0.85, 0.96, 1.08])},
        # HERO swimming yellow angelfish!
        {'id': 'fish_tail', 'name': 'Fish Tail', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_f, 'pts': [[142/S, 184/S], [124/S, 170/S], [124/S, 198/S]], 'rgb': make_const_rgb(rgb_from_255(245, 158, 11)), 'tx': make_u_grid([-0.16, -0.08, 0.0, 0.08, 0.15]), 'ty': make_u_grid([0.12, 0.06, 0.0, -0.07, -0.14])},
        {'id': 'fish_body', 'name': 'Fish Body', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_f, 'pts': ellipse_pts(166/S, 184/S, 24/S, 16/S, K=14), 'rgb': make_const_rgb(rgb_from_255(251, 182, 24)), 'tx': make_u_grid([-0.16, -0.08, 0.0, 0.08, 0.15]), 'ty': make_u_grid([0.12, 0.06, 0.0, -0.07, -0.14])},
        {'id': 'bub', 'name': 'Bubble', 'kind': 'emergent_detail', 'smooth': True, 'liquid_ref': 'tank_water', 'liquid_rel_f': 0.82, 'liquid_rel_x': 0.32, 'pts': ellipse_pts(0.5, 0.5, 5/S, 5/S, K=8), 'rgb': make_const_rgb(rgb_from_255(224, 246, 255)), 'vis': make_u_grid([0.2, 0.6, 0.9, 1.0, 1.0])},
    ]
    return {'case': 'fish_tank_rect', 'clip_circle': None, 'layers': layers}


def build_hot_air_balloon_program() -> dict:
    sky_t = sky_day_sunset_night(rgb_from_255(96, 184, 240), rgb_from_255(242, 116, 98), rgb_from_255(22, 42, 78))
    sky_b = sky_day_sunset_night(rgb_from_255(142, 208, 246), rgb_from_255(250, 184, 114), rgb_from_255(30, 58, 102))
    meadow_v = interp5_rgb(rgb_from_255(116, 184, 86), rgb_from_255(116, 140, 74), rgb_from_255(44, 72, 74))
    piv = [160.0 / S, 152.0 / S]
    ty_u = make_u_grid([0.15, 0.075, 0.0, -0.075, -0.145])
    layers = [
        {'id': 'sky_top', 'name': 'Sky Top', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.48), 'rgb': make_v_rgb(sky_t)},
        {'id': 'sky_bot', 'name': 'Sky Horizon', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.46, 1.0, 0.82), 'rgb': make_v_rgb(sky_b)},
        {'id': 'sun', 'name': 'Sun', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(232/S, 78/S, 19/S, 19/S, K=14), 'rgb': make_const_rgb(rgb_from_255(252, 212, 82)), 'vis': make_v_grid([1.0, 0.35, 0.0, 0.0, 0.0])},
        {'id': 'moon', 'name': 'Moon', 'kind': 'emergent_detail', 'smooth': True, 'pts': [[228/S, 58/S], [242/S, 68/S], [242/S, 86/S], [226/S, 94/S], [214/S, 88/S], [226/S, 80/S], [228/S, 68/S]], 'rgb': make_const_rgb(rgb_from_255(248, 236, 158)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
        {'id': 'cloud_l', 'name': 'Cloud L', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(78/S, 142/S, 32/S, 12/S, lobes=4, amp=0.18, K=14), 'rgb': make_v_rgb(interp5_rgb([1.0, 1.0, 1.0], rgb_from_255(252, 218, 186), rgb_from_255(54, 76, 114))), 'vis': make_v_grid([1.0, 1.0, 0.9, 0.3, 0.0])},
        {'id': 'meadow', 'name': 'Meadow', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[0.0, 0.77], [0.5, 0.74], [1.0, 0.77], [1.0, 1.02], [0.0, 1.02]], 'rgb': make_v_rgb(meadow_v)},
        # HERO ascending rigid_track hot air balloon!
        {'id': 'bal_basket', 'name': 'Wicker Basket', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': rect_pts(144/S, 182/S, 176/S, 206/S), 'rgb': make_const_rgb(rgb_from_255(168, 118, 72)), 'ty': ty_u},
        {'id': 'bal_flame', 'name': 'Burner Flame', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[154/S, 182/S], [160/S, 166/S], [166/S, 182/S]], 'rgb': make_const_rgb(rgb_from_255(252, 174, 48)), 'ty': ty_u},
        {'id': 'bal_dome', 'name': 'Balloon Dome', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[160/S, 80/S], [200/S, 100/S], [206/S, 136/S], [182/S, 172/S], [138/S, 172/S], [114/S, 136/S], [120/S, 100/S]], 'rgb': make_const_rgb(rgb_from_255(224, 72, 66)), 'ty': ty_u},
        {'id': 'bal_stripe', 'name': 'Balloon Cream Stripe', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[160/S, 82/S], [178/S, 108/S], [174/S, 172/S], [146/S, 172/S], [142/S, 108/S]], 'rgb': make_const_rgb(rgb_from_255(250, 240, 224)), 'ty': ty_u},
    ]
    return {'case': 'hot_air_balloon', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_sailboat_sea_program() -> dict:
    sky_v = interp5_rgb(rgb_from_255(116, 194, 238), rgb_from_255(212, 236, 244), rgb_from_255(46, 60, 80))
    sea_v = interp5_rgb(rgb_from_255(56, 163, 199), rgb_from_255(37, 124, 168), rgb_from_255(28, 56, 92))
    piv = [160.0 / S, 174.0 / S]
    tx_u = make_u_grid([-0.19, -0.095, 0.0, 0.095, 0.19])
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.62), 'rgb': make_v_rgb(sky_v)},
        {'id': 'sun', 'name': 'Sun', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(228/S, 76/S, 19/S, 19/S, K=14), 'rgb': make_const_rgb(rgb_from_255(250, 204, 72)), 'vis': make_v_grid([1.0, 0.3, 0.0, 0.0, 0.0])},
        {'id': 'lightning', 'name': 'Storm Lightning', 'kind': 'emergent_detail', 'smooth': False, 'pts': [[96/S, 76/S], [108/S, 76/S], [96/S, 106/S], [110/S, 106/S], [88/S, 142/S], [96/S, 114/S], [86/S, 114/S]], 'rgb': make_const_rgb(rgb_from_255(252, 224, 96)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.4, 1.0])},
        {'id': 'sea', 'name': 'Ocean Sea', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.60, 1.0, 1.0), 'rgb': make_v_rgb(sea_v)},
        # HERO horizontal sailing rigid_track sailboat!
        {'id': 'sail_main', 'name': 'Main Sail', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': [[162/S, 84/S], [202/S, 184/S], [162/S, 184/S]], 'rgb': make_const_rgb(rgb_from_255(248, 250, 252)), 'tx': tx_u},
        {'id': 'sail_jib', 'name': 'Front Sail', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': [[156/S, 98/S], [156/S, 184/S], [122/S, 184/S]], 'rgb': make_const_rgb(rgb_from_255(234, 240, 246)), 'tx': tx_u},
        {'id': 'mast', 'name': 'Mast', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': rect_pts(157/S, 82/S, 162/S, 192/S), 'rgb': make_const_rgb(rgb_from_255(94, 108, 124)), 'tx': tx_u},
        {'id': 'hull', 'name': 'Red Hull', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[108/S, 188/S], [212/S, 188/S], [198/S, 210/S], [122/S, 210/S]], 'rgb': make_const_rgb(rgb_from_255(214, 64, 58)), 'tx': tx_u},
        {'id': 'waves', 'name': 'Storm Waves', 'kind': 'emergent_detail', 'smooth': True, 'pts': [[32/S, 224/S], [88/S, 206/S], [148/S, 224/S], [214/S, 204/S], [286/S, 224/S], [286/S, 236/S], [32/S, 236/S]], 'rgb': make_const_rgb(rgb_from_255(224, 242, 252)), 'vis': make_v_grid([0.0, 0.25, 0.55, 0.85, 1.0])},
    ]
    return {'case': 'sailboat_sea', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_submarine_dive_program() -> dict:
    sea_t = interp5_rgb(rgb_from_255(56, 189, 248), rgb_from_255(14, 165, 233), rgb_from_255(15, 26, 52))
    sea_b = interp5_rgb(rgb_from_255(14, 116, 174), rgb_from_255(12, 74, 110), rgb_from_255(12, 20, 40))
    piv = [150.0 / S, 164.0 / S]
    ty_u = make_u_grid([-0.19, -0.095, 0.0, 0.095, 0.185])
    layers = [
        {'id': 'sky', 'name': 'Surface Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.24), 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(166, 226, 252), rgb_from_255(120, 212, 244), rgb_from_255(24, 42, 74)))},
        {'id': 'sea_top', 'name': 'Upper Ocean', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.22, 1.0, 0.58), 'rgb': make_v_rgb(sea_t)},
        {'id': 'sea_bot', 'name': 'Deep Ocean', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.56, 1.0, 1.0), 'rgb': make_v_rgb(sea_b)},
        {'id': 'seabed', 'name': 'Seabed', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[0.0, 0.86], [0.5, 0.84], [1.0, 0.86], [1.0, 1.02], [0.0, 1.02]], 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(228, 198, 138), rgb_from_255(198, 168, 112), rgb_from_255(44, 52, 72)))},
        # HERO descending rigid_track submarine + headlight beam!
        {'id': 'beam', 'name': 'Headlight Beam', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': [[194/S, 158/S], [298/S, 122/S], [298/S, 208/S], [194/S, 174/S]], 'rgb': make_const_rgb(rgb_from_255(254, 240, 138)), 'ty': ty_u, 'vis': make_v_grid([0.0, 0.45, 0.85, 0.95, 1.0]), 'max_alpha': 0.48},
        {'id': 'sub_tower', 'name': 'Conning Tower', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': rect_pts(132/S, 128/S, 162/S, 148/S), 'rgb': make_const_rgb(rgb_from_255(245, 180, 24)), 'ty': ty_u},
        {'id': 'sub_hull', 'name': 'Submarine Hull', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': ellipse_pts(150/S, 164/S, 54/S, 24/S, K=18), 'rgb': make_const_rgb(rgb_from_255(250, 196, 32)), 'ty': ty_u},
        {'id': 'sub_win1', 'name': 'Porthole 1', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': ellipse_pts(136/S, 164/S, 9/S, 9/S, K=10), 'rgb': make_const_rgb(rgb_from_255(126, 212, 248)), 'ty': ty_u},
        {'id': 'sub_win2', 'name': 'Porthole 2', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': ellipse_pts(164/S, 164/S, 9/S, 9/S, K=10), 'rgb': make_const_rgb(rgb_from_255(126, 212, 248)), 'ty': ty_u},
    ]
    return {'case': 'submarine_dive', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_ferris_wheel_program() -> dict:
    sky_v = sky_day_sunset_night(rgb_from_255(116, 196, 240), rgb_from_255(239, 118, 98), rgb_from_255(20, 34, 68))
    gnd_v = interp5_rgb(rgb_from_255(78, 184, 102), rgb_from_255(201, 138, 70), rgb_from_255(36, 48, 86))
    hub = [160.0 / S, 152.0 / S]
    rot_u = make_u_grid([0.0, 0.262, 0.524, 0.785, 1.047])  # 0 -> 60 deg!
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.82), 'rgb': make_v_rgb(sky_v)},
        {'id': 'ground', 'name': 'Park Ground', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.79, 1.0, 1.0), 'rgb': make_v_rgb(gnd_v)},
        {'id': 'wheel_rim', 'name': 'Outer Rim', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 152/S, 82/S, 82/S, K=24), 'rgb': make_const_rgb(rgb_from_255(178, 96, 72))},
        {'id': 'wheel_disk', 'name': 'Inner Rim', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 152/S, 74/S, 74/S, K=24), 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(244, 206, 106), rgb_from_255(246, 178, 108), rgb_from_255(244, 196, 102)))},
        # HERO rotating spoke cross (3 diameters rotating smoothly 0 -> 60 deg!)
        {'id': 'spoke_1', 'name': 'Spoke 1', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub, 'pts': rect_pts(158/S, 72/S, 162/S, 232/S), 'rgb': make_const_rgb(rgb_from_255(114, 72, 62)), 'rot': rot_u},
        {'id': 'spoke_2', 'name': 'Spoke 2', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub, 'pts': [[90/S, 114/S], [94/S, 110/S], [230/S, 190/S], [226/S, 194/S]], 'rgb': make_const_rgb(rgb_from_255(114, 72, 62)), 'rot': rot_u},
        {'id': 'spoke_3', 'name': 'Spoke 3', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub, 'pts': [[226/S, 110/S], [230/S, 114/S], [94/S, 194/S], [90/S, 190/S]], 'rgb': make_const_rgb(rgb_from_255(114, 72, 62)), 'rot': rot_u},
        # Stationary A-frame legs + central hub
        {'id': 'leg_l', 'name': 'Left A-Frame', 'kind': 'static_poly', 'smooth': False, 'pts': [[154/S, 152/S], [164/S, 152/S], [126/S, 256/S], [112/S, 256/S]], 'rgb': make_const_rgb(rgb_from_255(126, 62, 54))},
        {'id': 'leg_r', 'name': 'Right A-Frame', 'kind': 'static_poly', 'smooth': False, 'pts': [[156/S, 152/S], [166/S, 152/S], [208/S, 256/S], [194/S, 256/S]], 'rgb': make_const_rgb(rgb_from_255(126, 62, 54))},
        {'id': 'hub_cap', 'name': 'Center Hub', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 152/S, 14/S, 14/S, K=12), 'rgb': make_const_rgb(rgb_from_255(250, 224, 152))},
    ]
    # 6 rotating cabins around rim!
    cab_cols = [rgb_from_255(232, 78, 68), rgb_from_255(46, 178, 168), rgb_from_255(246, 196, 68)]
    for k in range(6):
        ang = k * math.pi / 3.0
        cx, cy = 160.0 + 78.0 * math.cos(ang), 152.0 + 78.0 * math.sin(ang)
        layers.append({
            'id': f'cabin_{k}', 'name': f'Cabin {k}', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub,
            'pts': rect_pts((cx - 8)/S, (cy - 7)/S, (cx + 8)/S, (cy + 7)/S),
            'rgb': make_const_rgb(cab_cols[k % 3]), 'rot': rot_u,
        })
    return {'case': 'ferris_wheel', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_windmill_hill_program() -> dict:
    sky_v = interp5_rgb(rgb_from_255(126, 200, 242), rgb_from_255(246, 182, 122), rgb_from_255(174, 202, 228))
    hill_v = interp5_rgb(rgb_from_255(126, 192, 84), rgb_from_255(208, 146, 58), rgb_from_255(228, 240, 250))
    hub = [160.0 / S, 134.0 / S]
    rot_u = make_u_grid([0.0, 0.393, 0.785, 1.178, 1.50])  # 0 -> 86 deg!
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.72), 'rgb': make_v_rgb(sky_v)},
        {'id': 'hill', 'name': 'Rolling Hill', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[0.0, 0.68], [0.5, 0.64], [1.0, 0.68], [1.0, 1.02], [0.0, 1.02]], 'rgb': make_v_rgb(hill_v)},
        {'id': 'tower', 'name': 'Windmill Tower', 'kind': 'static_poly', 'smooth': False, 'pts': [[142/S, 132/S], [178/S, 132/S], [188/S, 236/S], [132/S, 236/S]], 'rgb': make_const_rgb(rgb_from_255(246, 242, 236))},
        {'id': 'cap', 'name': 'Windmill Cap', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[138/S, 134/S], [160/S, 104/S], [182/S, 134/S]], 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(198, 84, 62), rgb_from_255(184, 78, 54), rgb_from_255(228, 240, 250)))},
        # HERO rotating 4 windmill blades!
        {'id': 'blade_v', 'name': 'Blades Vertical', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub, 'pts': rect_pts(154/S, 54/S, 166/S, 214/S), 'rgb': make_const_rgb(rgb_from_255(156, 86, 52)), 'rot': rot_u},
        {'id': 'blade_h', 'name': 'Blades Horizontal', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub, 'pts': rect_pts(80/S, 128/S, 240/S, 140/S), 'rgb': make_const_rgb(rgb_from_255(156, 86, 52)), 'rot': rot_u},
        {'id': 'hub', 'name': 'Rotor Hub', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 134/S, 9/S, 9/S, K=10), 'rgb': make_const_rgb(rgb_from_255(94, 52, 36))},
    ]
    return {'case': 'windmill_hill', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_clock_tower_program() -> dict:
    sky_v = sky_day_sunset_night(rgb_from_255(114, 196, 240), rgb_from_255(237, 114, 92), rgb_from_255(23, 39, 77))
    twr_v = interp5_rgb(rgb_from_255(210, 158, 114), rgb_from_255(178, 98, 78), rgb_from_255(68, 82, 116))
    dial_v = interp5_rgb(rgb_from_255(252, 246, 224), rgb_from_255(252, 232, 148), rgb_from_255(254, 242, 142))
    hub = [160.0 / S, 152.0 / S]
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 1.0), 'rgb': make_v_rgb(sky_v)},
        {'id': 'tower_body', 'name': 'Tower Body', 'kind': 'chromatic_poly', 'smooth': False, 'pts': [[74/S, 118/S], [160/S, 56/S], [246/S, 118/S], [246/S, 304/S], [74/S, 304/S]], 'rgb': make_v_rgb(twr_v)},
        {'id': 'dial_rim', 'name': 'Clock Rim', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 152/S, 36/S, 36/S, K=18), 'rgb': make_const_rgb(rgb_from_255(104, 72, 58))},
        {'id': 'dial_face', 'name': 'Clock Face', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 152/S, 31/S, 31/S, K=18), 'rgb': make_v_rgb(dial_v)},
        # HERO dual rotating hands sweeping smoothly clockwise along u!
        {'id': 'hand_hour', 'name': 'Hour Hand', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub, 'pts': rect_pts(157/S, 132/S, 163/S, 154/S), 'rgb': make_const_rgb(rgb_from_255(44, 52, 68)), 'rot': make_u_grid([-1.57, -0.785, 0.0, 0.785, 1.57])},
        {'id': 'hand_min', 'name': 'Minute Hand', 'kind': 'rigid_track', 'smooth': False, 'pivot': hub, 'pts': rect_pts(158/S, 124/S, 162/S, 154/S), 'rgb': make_const_rgb(rgb_from_255(44, 52, 68)), 'rot': make_u_grid([0.0, 0.52, 1.05, 1.83, 2.62])},
        {'id': 'pin', 'name': 'Center Pin', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 152/S, 4/S, 4/S, K=8), 'rgb': make_const_rgb(rgb_from_255(44, 52, 68))},
    ]
    return {'case': 'clock_tower', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_sunflower_grow_program() -> dict:
    sky_v = interp5_rgb(rgb_from_255(132, 208, 245), rgb_from_255(94, 184, 238), rgb_from_255(243, 136, 100))
    piv = [160.0 / S, 242.0 / S]
    sc_u = make_u_grid([0.42, 0.58, 0.75, 0.92, 1.08])
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.78), 'rgb': make_v_rgb(sky_v)},
        # HERO arcing sun sweeping Left -> Noon Top -> Evening Right along v!
        {'id': 'sun', 'name': 'Arcing Sun', 'kind': 'rigid_track', 'smooth': True, 'pts': ellipse_pts(160/S, 56/S, 21/S, 21/S, K=14), 'rgb': make_v_rgb(interp5_rgb(rgb_from_255(254, 214, 82), rgb_from_255(254, 224, 96), rgb_from_255(252, 174, 72))), 'tx': make_v_grid([-0.24, -0.12, 0.0, 0.12, 0.24]), 'ty': make_v_grid([0.08, 0.02, 0.0, 0.03, 0.11])},
        {'id': 'grass', 'name': 'Garden Meadow', 'kind': 'static_poly', 'smooth': True, 'pts': [[0.0, 0.74], [0.5, 0.72], [1.0, 0.74], [1.0, 1.02], [0.0, 1.02]], 'rgb': make_const_rgb(rgb_from_255(84, 174, 82))},
        # HERO root-pivot growing sunflower!
        {'id': 'stem', 'name': 'Growing Stem', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': rect_pts(156/S, 118/S, 164/S, 244/S), 'rgb': make_const_rgb(rgb_from_255(58, 146, 72)), 'sy': sc_u},
        {'id': 'leaf_l', 'name': 'Left Leaf', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[158/S, 192/S], [116/S, 176/S], [128/S, 204/S], [158/S, 206/S]], 'rgb': make_const_rgb(rgb_from_255(78, 168, 82)), 'sx': sc_u, 'sy': sc_u},
        {'id': 'leaf_r', 'name': 'Right Leaf', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[162/S, 176/S], [204/S, 160/S], [192/S, 188/S], [162/S, 190/S]], 'rgb': make_const_rgb(rgb_from_255(78, 168, 82)), 'sx': sc_u, 'sy': sc_u},
        {'id': 'petals', 'name': 'Sunflower Petals', 'kind': 'emergent_detail', 'smooth': True, 'pivot': piv, 'pts': cloud_blob_pts(160/S, 118/S, 32/S, 32/S, lobes=10, amp=0.18, K=20), 'rgb': make_const_rgb(rgb_from_255(250, 198, 42)), 'sx': sc_u, 'sy': sc_u, 'vis': make_u_grid([0.0, 0.45, 0.85, 0.96, 1.0])},
        {'id': 'seed_disk', 'name': 'Seed Disk', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': ellipse_pts(160/S, 118/S, 16/S, 16/S, K=12), 'rgb': make_const_rgb(rgb_from_255(112, 64, 38)), 'sx': sc_u, 'sy': sc_u},
        {'id': 'pot', 'name': 'Terracotta Pot', 'kind': 'static_poly', 'smooth': False, 'pts': [[124/S, 240/S], [196/S, 240/S], [188/S, 282/S], [132/S, 282/S]], 'rgb': make_const_rgb(rgb_from_255(178, 86, 56))},
    ]
    return {'case': 'sunflower_grow', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_cactus_bloom_program() -> dict:
    sky_v = sky_day_sunset_night(rgb_from_255(234, 182, 118), rgb_from_255(232, 100, 88), rgb_from_255(24, 35, 72))
    dune_v = interp5_rgb(rgb_from_255(226, 168, 108), rgb_from_255(204, 116, 82), rgb_from_255(44, 54, 90))
    cac_v = interp5_rgb(rgb_from_255(86, 164, 88), rgb_from_255(78, 134, 76), rgb_from_255(42, 92, 86))
    fl_vis = make_u_grid([0.0, 0.42, 0.72, 0.90, 1.0])
    fl_sc = make_u_grid([0.05, 0.45, 0.68, 0.88, 1.08])
    layers = [
        {'id': 'sky', 'name': 'Desert Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.76), 'rgb': make_v_rgb(sky_v)},
        {'id': 'moon', 'name': 'Desert Moon', 'kind': 'emergent_detail', 'smooth': True, 'pts': [[228/S, 58/S], [242/S, 68/S], [242/S, 86/S], [226/S, 94/S], [216/S, 88/S], [228/S, 78/S]], 'rgb': make_const_rgb(rgb_from_255(250, 236, 158)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
        {'id': 'dunes', 'name': 'Sand Dunes', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[0.0, 0.72], [0.35, 0.68], [0.72, 0.73], [1.0, 0.70], [1.0, 1.02], [0.0, 1.02]], 'rgb': make_v_rgb(dune_v)},
        {'id': 'cac_main', 'name': 'Cactus Trunk', 'kind': 'chromatic_poly', 'smooth': True, 'pts': rect_pts(138/S, 102/S, 182/S, 248/S), 'rgb': make_v_rgb(cac_v)},
        {'id': 'cac_arm_l', 'name': 'Left Arm', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[102/S, 134/S], [122/S, 134/S], [122/S, 174/S], [140/S, 174/S], [140/S, 194/S], [102/S, 194/S]], 'rgb': make_v_rgb(cac_v)},
        {'id': 'cac_arm_r', 'name': 'Right Arm', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[198/S, 144/S], [218/S, 144/S], [218/S, 200/S], [180/S, 200/S], [180/S, 180/S], [198/S, 180/S]], 'rgb': make_v_rgb(cac_v)},
        # Emergent blossoms on trunk & arms!
        {'id': 'bloom_top', 'name': 'Top Blossom', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(160/S, 96/S, 18/S, 13/S, lobes=5, amp=0.20, K=14), 'rgb': make_const_rgb(rgb_from_255(236, 72, 153)), 'sx': fl_sc, 'sy': fl_sc, 'vis': fl_vis},
        {'id': 'bloom_l', 'name': 'Left Blossom', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(112/S, 128/S, 14/S, 10/S, lobes=5, amp=0.20, K=12), 'rgb': make_const_rgb(rgb_from_255(244, 114, 182)), 'sx': fl_sc, 'sy': fl_sc, 'vis': fl_vis},
        {'id': 'bloom_r', 'name': 'Right Blossom', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(208/S, 138/S, 14/S, 10/S, lobes=5, amp=0.20, K=12), 'rgb': make_const_rgb(rgb_from_255(244, 114, 182)), 'sx': fl_sc, 'sy': fl_sc, 'vis': fl_vis},
    ]
    return {'case': 'cactus_bloom', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_ice_cream_melt_program() -> dict:
    flav_v = interp5_rgb(rgb_from_255(254, 240, 178), rgb_from_255(249, 158, 206), rgb_from_255(104, 228, 178))
    shad_v = interp5_rgb(rgb_from_255(248, 224, 132), rgb_from_255(236, 98, 162), rgb_from_255(52, 206, 148))
    piv = [160.0 / S, 162.0 / S]
    layers = [
        # Melted ground puddle emerging at cone tip along u!
        {'id': 'puddle', 'name': 'Melted Puddle', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(160/S, 286/S, 62/S, 13/S, K=16), 'rgb': make_v_rgb(flav_v), 'sx': make_u_grid([0.05, 0.15, 0.35, 0.72, 1.05]), 'vis': make_u_grid([0.0, 0.0, 0.25, 0.75, 1.0])},
        {'id': 'cone', 'name': 'Waffle Cone', 'kind': 'static_poly', 'smooth': False, 'pts': [[114/S, 162/S], [206/S, 162/S], [160/S, 286/S]], 'rgb': make_const_rgb(rgb_from_255(234, 176, 86))},
        # Melting shrinking ice cream scoop anchored on cone rim!
        {'id': 'scoop', 'name': 'Ice Cream Scoop', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': cloud_blob_pts(160/S, 122/S, 44/S, 44/S, lobes=5, amp=0.08, K=18), 'rgb': make_v_rgb(flav_v), 'sy': make_u_grid([1.06, 0.94, 0.82, 0.68, 0.56]), 'sx': make_u_grid([1.02, 1.00, 0.98, 0.96, 0.94])},
        {'id': 'drip_l', 'name': 'Melt Drip L', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [136/S, 160/S], 'pts': [[130/S, 158/S], [142/S, 158/S], [140/S, 214/S], [132/S, 214/S]], 'rgb': make_v_rgb(shad_v), 'sy': make_u_grid([0.05, 0.45, 0.75, 0.95, 1.10]), 'vis': make_u_grid([0.0, 0.40, 0.85, 0.98, 1.0])},
        {'id': 'drip_r', 'name': 'Melt Drip R', 'kind': 'emergent_detail', 'smooth': True, 'pivot': [184/S, 160/S], 'pts': [[178/S, 158/S], [190/S, 158/S], [188/S, 206/S], [180/S, 206/S]], 'rgb': make_v_rgb(shad_v), 'sy': make_u_grid([0.05, 0.40, 0.70, 0.92, 1.08]), 'vis': make_u_grid([0.0, 0.35, 0.80, 0.96, 1.0])},
    ]
    return {'case': 'ice_cream_melt', 'clip_circle': None, 'layers': layers}


def build_candle_wax_program() -> dict:
    # HERO DRAINING `clipped_fill` (`invert_fill=True`!) for burning wax pillar + flame RIDING top surface!
    ys = np.linspace(96.0, 258.0, 14)
    xL, xR = [128.0 / S] * len(ys), [192.0 / S] * len(ys)
    layers = [
        {'id': 'holder', 'name': 'Brass Holder', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 266/S, 68/S, 18/S, K=18), 'rgb': make_const_rgb(rgb_from_255(198, 148, 76))},
        {'id': 'wax_pool', 'name': 'Wax Pool', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(160/S, 258/S, 54/S, 12/S, K=16), 'rgb': make_const_rgb(rgb_from_255(248, 236, 198)), 'vis': make_u_grid([0.0, 0.25, 0.55, 0.85, 1.0])},
        {
            'id': 'candle_body', 'name': 'Burning Wax Pillar', 'kind': 'clipped_fill',
            'cavity_y': (ys / S).tolist(), 'cavity_xL': xL, 'cavity_xR': xR,
            'invert_fill': True, 'h_u': [0.96, 0.76, 0.56, 0.38, 0.24],
            'body_rgb': make_const_rgb(rgb_from_255(244, 228, 182)),
            'meniscus_rgb': make_const_rgb(rgb_from_255(252, 244, 216)), 'meniscus_ry': 0.018,
        },
        # Glow halo, smoke wisp, outer & inner flame ALL bound via `liquid_ref='candle_body'` so they ride DOWN as candle melts!
        {'id': 'halo', 'name': 'Flame Glow Halo', 'kind': 'emergent_detail', 'smooth': True, 'liquid_ref': 'candle_body', 'liquid_rel_f': 1.18, 'liquid_rel_x': 0.0, 'pts': ellipse_pts(0.5, 0.5, 44/S, 44/S, K=16), 'rgb': make_const_rgb(rgb_from_255(254, 224, 126)), 'vis': make_v_grid([0.0, 0.30, 0.65, 0.90, 1.0]), 'max_alpha': 0.42},
        {'id': 'smoke', 'name': 'Unlit Smoke', 'kind': 'emergent_detail', 'smooth': True, 'liquid_ref': 'candle_body', 'liquid_rel_f': 1.24, 'liquid_rel_x': 0.0, 'pts': [[157/S, 150/S], [165/S, 132/S], [155/S, 114/S], [164/S, 102/S], [168/S, 118/S], [161/S, 138/S]], 'rgb': make_const_rgb(rgb_from_255(186, 198, 210)), 'vis': make_v_grid([1.0, 0.30, 0.0, 0.0, 0.0]), 'max_alpha': 0.72},
        {'id': 'flame_out', 'name': 'Candle Flame', 'kind': 'emergent_detail', 'smooth': True, 'liquid_ref': 'candle_body', 'liquid_rel_f': 1.18, 'liquid_rel_x': 0.0, 'pts': [[160/S, 104/S], [174/S, 134/S], [160/S, 148/S], [146/S, 134/S]], 'rgb': make_const_rgb(rgb_from_255(248, 146, 36)), 'sy': make_v_grid([0.05, 0.50, 0.80, 1.00, 1.18]), 'vis': make_v_grid([0.0, 0.50, 0.88, 0.98, 1.0])},
        {'id': 'flame_in', 'name': 'Flame Core', 'kind': 'emergent_detail', 'smooth': True, 'liquid_ref': 'candle_body', 'liquid_rel_f': 1.14, 'liquid_rel_x': 0.0, 'pts': [[160/S, 118/S], [168/S, 136/S], [160/S, 144/S], [152/S, 136/S]], 'rgb': make_const_rgb(rgb_from_255(254, 240, 142)), 'vis': make_v_grid([0.0, 0.45, 0.85, 0.98, 1.0])},
    ]
    return {'case': 'candle_wax', 'clip_circle': None, 'layers': layers}


def build_teapot_pour_program() -> dict:
    pot_v = interp5_rgb(rgb_from_255(52, 206, 152), rgb_from_255(242, 162, 32), rgb_from_255(214, 34, 78))
    hi_v = interp5_rgb(rgb_from_255(116, 236, 192), rgb_from_255(252, 198, 78), rgb_from_255(244, 86, 122))
    layers = [
        {'id': 'coaster', 'name': 'Wood Coaster', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(96/S, 268/S, 224/S, 282/S), 'rgb': make_const_rgb(rgb_from_255(154, 96, 56))},
        {'id': 'spout', 'name': 'Teapot Spout', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[96/S, 184/S], [54/S, 154/S], [66/S, 174/S], [88/S, 224/S], [108/S, 220/S]], 'rgb': make_v_rgb(pot_v)},
        {'id': 'handle', 'name': 'Teapot Handle', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[220/S, 176/S], [262/S, 178/S], [264/S, 224/S], [220/S, 236/S], [220/S, 220/S], [248/S, 212/S], [246/S, 192/S], [220/S, 192/S]], 'rgb': make_v_rgb(pot_v)},
        {'id': 'belly', 'name': 'Teapot Belly', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 206/S, 72/S, 58/S, K=20), 'rgb': make_v_rgb(pot_v)},
        {'id': 'belly_hi', 'name': 'Belly Highlight', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(150/S, 196/S, 44/S, 32/S, K=16), 'rgb': make_v_rgb(hi_v)},
        # HERO rattling/lifting teapot lid!
        {'id': 'lid', 'name': 'Teapot Lid', 'kind': 'rigid_track', 'smooth': True, 'pts': ellipse_pts(160/S, 148/S, 40/S, 12/S, K=14), 'rgb': make_v_rgb(hi_v), 'ty': make_u_grid([0.0, 0.0, -0.008, -0.025, -0.045]), 'rot': make_u_grid([0.0, 0.0, 0.04, 0.10, 0.16])},
        {'id': 'knob', 'name': 'Lid Knob', 'kind': 'rigid_track', 'smooth': True, 'pts': ellipse_pts(160/S, 134/S, 10/S, 8/S, K=10), 'rgb': make_v_rgb(pot_v), 'ty': make_u_grid([0.0, 0.0, -0.008, -0.025, -0.045]), 'rot': make_u_grid([0.0, 0.0, 0.04, 0.10, 0.16])},
        {'id': 'steam_l', 'name': 'Spout Steam', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(64/S, 114/S, 18/S, 32/S, lobes=5, amp=0.18, K=14), 'rgb': make_const_rgb(rgb_from_255(224, 232, 236)), 'vis': make_u_grid([0.0, 0.35, 0.72, 0.92, 1.0]), 'max_alpha': 0.72},
        {'id': 'steam_t', 'name': 'Lid Steam', 'kind': 'emergent_detail', 'smooth': True, 'pts': cloud_blob_pts(166/S, 96/S, 28/S, 28/S, lobes=5, amp=0.18, K=16), 'rgb': make_const_rgb(rgb_from_255(224, 232, 236)), 'vis': make_u_grid([0.0, 0.25, 0.65, 0.90, 1.0]), 'max_alpha': 0.72},
    ]
    return {'case': 'teapot_pour', 'clip_circle': None, 'layers': layers}


def build_traffic_light_program() -> dict:
    sky_v = interp5_rgb(rgb_from_255(123, 200, 242), rgb_from_255(150, 170, 188), rgb_from_255(20, 30, 56))
    red_u = interp5_rgb(rgb_from_255(239, 68, 68), rgb_from_255(51, 65, 85), rgb_from_255(51, 65, 85))
    amb_u = interp5_rgb(rgb_from_255(51, 65, 85), rgb_from_255(250, 204, 21), rgb_from_255(51, 65, 85))
    grn_u = interp5_rgb(rgb_from_255(51, 65, 85), rgb_from_255(51, 65, 85), rgb_from_255(34, 197, 94))
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 1.0), 'rgb': make_v_rgb(sky_v)},
        # Radiant colored night halo shifting vertically with active signal!
        {'id': 'halo_r', 'name': 'Red Halo', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(160/S, 96/S, 56/S, 56/S, K=16), 'rgb': make_const_rgb(rgb_from_255(239, 68, 68)), 'vis': [[(1.0 if iu == 0 else 0.0) * (0.0 if iv < 2 else (0.45 if iv == 2 else 1.0)) for iv in range(5)] for iu in range(5)], 'max_alpha': 0.45},
        {'id': 'halo_a', 'name': 'Amber Halo', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(160/S, 150/S, 56/S, 56/S, K=16), 'rgb': make_const_rgb(rgb_from_255(250, 204, 21)), 'vis': [[(1.0 if iu == 2 else 0.0) * (0.0 if iv < 2 else (0.45 if iv == 2 else 1.0)) for iv in range(5)] for iu in range(5)], 'max_alpha': 0.45},
        {'id': 'halo_g', 'name': 'Green Halo', 'kind': 'emergent_detail', 'smooth': True, 'pts': ellipse_pts(160/S, 204/S, 56/S, 56/S, K=16), 'rgb': make_const_rgb(rgb_from_255(34, 197, 94)), 'vis': [[(1.0 if iu == 4 else 0.0) * (0.0 if iv < 2 else (0.45 if iv == 2 else 1.0)) for iv in range(5)] for iu in range(5)], 'max_alpha': 0.45},
        {'id': 'pole', 'name': 'Signal Pole', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(152/S, 240/S, 168/S, 304/S), 'rgb': make_const_rgb(rgb_from_255(71, 85, 105))},
        {'id': 'box', 'name': 'Signal Box', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(122/S, 56/S, 198/S, 244/S), 'rgb': make_const_rgb(rgb_from_255(36, 46, 62))},
        {'id': 'lamp_r', 'name': 'Red Lens', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 96/S, 20/S, 20/S, K=14), 'rgb': make_u_rgb(red_u)},
        {'id': 'lamp_a', 'name': 'Amber Lens', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 150/S, 20/S, 20/S, K=14), 'rgb': make_u_rgb(amb_u)},
        {'id': 'lamp_g', 'name': 'Green Lens', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 204/S, 20/S, 20/S, K=14), 'rgb': make_u_rgb(grn_u)},
    ]
    return {'case': 'traffic_light', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_snow_globe_program() -> dict:
    sky_v = interp5_rgb(rgb_from_255(186, 230, 252), rgb_from_255(214, 154, 170), rgb_from_255(23, 37, 84))
    win_v = interp5_rgb(rgb_from_255(126, 184, 218), rgb_from_255(252, 211, 77), rgb_from_255(254, 240, 138))
    layers = [
        {'id': 'rim', 'name': 'Glass Rim', 'kind': 'static_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 148/S, 108/S, 108/S, K=24), 'rgb': make_const_rgb(rgb_from_255(178, 212, 230))},
        {'id': 'globe_sky', 'name': 'Interior Sky', 'kind': 'chromatic_poly', 'smooth': True, 'pts': ellipse_pts(160/S, 148/S, 102/S, 102/S, K=24), 'rgb': make_v_rgb(sky_v)},
        {'id': 'snow_hill', 'name': 'Snow Hill', 'kind': 'static_poly', 'smooth': True, 'pts': [[66/S, 196/S], [160/S, 184/S], [254/S, 196/S], [234/S, 234/S], [160/S, 248/S], [86/S, 234/S]], 'rgb': make_const_rgb(rgb_from_255(244, 248, 254))},
        {'id': 'pine_l', 'name': 'Pine L', 'kind': 'static_poly', 'smooth': False, 'pts': [[90/S, 206/S], [104/S, 166/S], [118/S, 206/S]], 'rgb': make_const_rgb(rgb_from_255(42, 114, 86))},
        {'id': 'pine_r', 'name': 'Pine R', 'kind': 'static_poly', 'smooth': False, 'pts': [[202/S, 206/S], [216/S, 166/S], [230/S, 206/S]], 'rgb': make_const_rgb(rgb_from_255(42, 114, 86))},
        {'id': 'cabin', 'name': 'Cabin Wall', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(134/S, 178/S, 186/S, 208/S), 'rgb': make_const_rgb(rgb_from_255(168, 72, 58))},
        {'id': 'roof', 'name': 'Cabin Roof', 'kind': 'static_poly', 'smooth': False, 'pts': [[126/S, 180/S], [160/S, 152/S], [194/S, 180/S]], 'rgb': make_const_rgb(rgb_from_255(132, 46, 42))},
        {'id': 'win', 'name': 'Cabin Window', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(150/S, 186/S, 170/S, 200/S), 'rgb': make_v_rgb(win_v)},
        {'id': 'base', 'name': 'Wood Base', 'kind': 'static_poly', 'smooth': False, 'pts': [[96/S, 236/S], [224/S, 236/S], [232/S, 290/S], [88/S, 290/S]], 'rgb': make_const_rgb(rgb_from_255(108, 62, 54))},
    ]
    # 10 emergent snowflakes inside sphere growing with snowfall intensity u!
    flakes = [(110,96,4.5,0.25),(152,82,5.0,0.25),(202,94,4.5,0.25),(92,134,4.0,0.40),(182,118,5.0,0.40),
              (224,132,4.5,0.55),(132,126,4.0,0.55),(164,104,5.5,0.70),(116,154,4.5,0.70),(208,158,4.0,0.75)]
    for k, (fx, fy, fr, u_on) in enumerate(flakes):
        layers.append({
            'id': f'flk_{k}', 'name': f'Snowflake {k}', 'kind': 'emergent_detail', 'smooth': True,
            'pts': ellipse_pts(fx/S, fy/S, fr/S, fr/S, K=8), 'rgb': make_const_rgb([1.0, 1.0, 1.0]),
            'vis': make_u_grid([0.0 if iu * 0.25 < u_on else min(1.0, (iu * 0.25 - u_on) / 0.25 + 0.55) for iu in range(5)]),
        })
    return {'case': 'snow_globe', 'clip_circle': None, 'layers': layers}


def build_magic_book_program() -> dict:
    aura_v = interp5_rgb(rgb_from_255(234, 224, 198), rgb_from_255(52, 211, 153), rgb_from_255(192, 38, 211))
    core_v = interp5_rgb(rgb_from_255(246, 240, 222), rgb_from_255(167, 243, 208), rgb_from_255(250, 204, 21))
    piv = [160.0 / S, 236.0 / S]
    layers = [
        # Magic energy plume rising above open book along v >= 0.5!
        {'id': 'aura_out', 'name': 'Magic Aura', 'kind': 'emergent_detail', 'smooth': True, 'pts': [[160/S, 54/S], [192/S, 128/S], [160/S, 204/S], [128/S, 128/S]], 'rgb': make_v_rgb(aura_v), 'vis': make_v_grid([0.0, 0.45, 0.85, 0.96, 1.0]), 'max_alpha': 0.72},
        {'id': 'aura_core', 'name': 'Magic Core', 'kind': 'emergent_detail', 'smooth': True, 'pts': [[160/S, 76/S], [178/S, 134/S], [160/S, 190/S], [142/S, 134/S]], 'rgb': make_v_rgb(core_v), 'vis': make_v_grid([0.0, 0.40, 0.80, 0.95, 1.0])},
        # Articulated book covers & fanning pages widening cleanly along u!
        {'id': 'cover_l', 'name': 'Left Cover', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': [[74/S, 196/S], [160/S, 234/S], [160/S, 250/S], [70/S, 212/S]], 'rgb': make_const_rgb(rgb_from_255(126, 66, 36)), 'sx': make_u_grid([0.52, 0.75, 0.96, 1.12, 1.24])},
        {'id': 'cover_r', 'name': 'Right Cover', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv, 'pts': [[160/S, 234/S], [246/S, 196/S], [250/S, 212/S], [160/S, 250/S]], 'rgb': make_const_rgb(rgb_from_255(126, 66, 36)), 'sx': make_u_grid([0.52, 0.75, 0.96, 1.12, 1.24])},
        {'id': 'pages_l', 'name': 'Left Pages', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[84/S, 186/S], [128/S, 194/S], [160/S, 232/S], [82/S, 202/S]], 'rgb': make_const_rgb(rgb_from_255(250, 242, 218)), 'sx': make_u_grid([0.45, 0.72, 0.96, 1.12, 1.24])},
        {'id': 'pages_r', 'name': 'Right Pages', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv, 'pts': [[160/S, 232/S], [192/S, 194/S], [236/S, 186/S], [238/S, 202/S]], 'rgb': make_const_rgb(rgb_from_255(250, 242, 218)), 'sx': make_u_grid([0.45, 0.72, 0.96, 1.12, 1.24])},
        {'id': 'star_l', 'name': 'Sparkle L', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(118/S, 108/S, 10/S, 3/S), 'rgb': make_const_rgb(rgb_from_255(250, 204, 21)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
        {'id': 'star_r', 'name': 'Sparkle R', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(202/S, 108/S, 10/S, 3/S), 'rgb': make_const_rgb(rgb_from_255(250, 204, 21)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
    ]
    return {'case': 'magic_book', 'clip_circle': None, 'layers': layers}


def build_desk_lamp_program() -> dict:
    wall_v = interp5_rgb(rgb_from_255(219, 234, 254), rgb_from_255(184, 152, 176), rgb_from_255(23, 37, 74))
    desk_v = interp5_rgb(rgb_from_255(212, 163, 115), rgb_from_255(166, 118, 82), rgb_from_255(74, 58, 58))
    piv_base = [116.0 / S, 224.0 / S]
    layers = [
        {'id': 'wall', 'name': 'Room Wall', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.76), 'rgb': make_v_rgb(wall_v)},
        {'id': 'desk', 'name': 'Wooden Desk', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.74, 1.0, 1.0), 'rgb': make_v_rgb(desk_v)},
        # Volumetric warm light cone expanding smoothly with u!
        {'id': 'light_cone', 'name': 'Lamp Light Cone', 'kind': 'emergent_detail', 'smooth': False, 'pts': [[174/S, 118/S], [190/S, 118/S], [256/S, 238/S], [134/S, 238/S]], 'rgb': make_const_rgb(rgb_from_255(254, 232, 134)), 'vis': make_u_grid([0.0, 0.35, 0.72, 0.90, 1.0]), 'max_alpha': 0.56},
        {'id': 'notebook', 'name': 'Notebook', 'kind': 'static_poly', 'smooth': False, 'pts': rect_pts(188/S, 228/S, 246/S, 238/S), 'rgb': make_const_rgb(rgb_from_255(238, 228, 206))},
        {'id': 'lamp_base', 'name': 'Lamp Base', 'kind': 'static_poly', 'smooth': True, 'pts': [[84/S, 238/S], [96/S, 222/S], [136/S, 222/S], [148/S, 238/S]], 'rgb': make_const_rgb(rgb_from_255(36, 108, 108))},
        # HERO pivoting rising lamp arm & head!
        {'id': 'lamp_arm', 'name': 'Lamp Arm', 'kind': 'rigid_track', 'smooth': False, 'pivot': piv_base, 'pts': [[112/S, 224/S], [166/S, 122/S], [176/S, 128/S], [122/S, 228/S]], 'rgb': make_const_rgb(rgb_from_255(46, 124, 122)), 'rot': make_u_grid([0.38, 0.19, 0.0, -0.14, -0.26])},
        {'id': 'lamp_head', 'name': 'Lamp Shade', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_base, 'pts': [[156/S, 118/S], [186/S, 104/S], [202/S, 128/S], [168/S, 136/S]], 'rgb': make_const_rgb(rgb_from_255(24, 88, 92)), 'rot': make_u_grid([0.38, 0.19, 0.0, -0.14, -0.26])},
    ]
    return {'case': 'desk_lamp', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_ufo_abduction_program() -> dict:
    sky_v = interp5_rgb(rgb_from_255(232, 120, 104), rgb_from_255(88, 68, 124), rgb_from_255(15, 27, 56))
    hill_v = interp5_rgb(rgb_from_255(98, 134, 84), rgb_from_255(50, 84, 88), rgb_from_255(26, 48, 60))
    piv_ufo = [160.0 / S, 114.0 / S]
    ty_ufo = make_u_grid([-0.125, -0.06, 0.0, 0.055, 0.105])
    sc_ufo = make_u_grid([0.82, 0.91, 1.00, 1.08, 1.15])
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False, 'pts': rect_pts(0.0, 0.0, 1.0, 0.78), 'rgb': make_v_rgb(sky_v)},
        {'id': 'moon', 'name': 'Moon', 'kind': 'emergent_detail', 'smooth': True, 'pts': [[228/S, 58/S], [242/S, 68/S], [242/S, 86/S], [226/S, 94/S], [216/S, 88/S], [228/S, 78/S]], 'rgb': make_const_rgb(rgb_from_255(250, 236, 158)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
        {'id': 'hills', 'name': 'Hills', 'kind': 'chromatic_poly', 'smooth': True, 'pts': [[0.0, 0.76], [0.28, 0.70], [0.52, 0.76], [0.78, 0.71], [1.0, 0.77], [1.0, 1.02], [0.0, 1.02]], 'rgb': make_v_rgb(hill_v)},
        # Expanding glowing green tractor beam along u!
        {'id': 'tractor_beam', 'name': 'Tractor Beam', 'kind': 'emergent_detail', 'smooth': False, 'pts': [[142/S, 126/S], [178/S, 126/S], [214/S, 260/S], [106/S, 260/S]], 'rgb': make_const_rgb(rgb_from_255(110, 242, 152)), 'vis': make_u_grid([0.0, 0.35, 0.75, 0.92, 1.0]), 'max_alpha': 0.45},
        # Rising levitating orb lifted inside beam along u!
        {'id': 'orb', 'name': 'Levitating Orb', 'kind': 'rigid_track', 'smooth': True, 'pts': ellipse_pts(160/S, 212/S, 9/S, 9/S, K=10), 'rgb': make_const_rgb(rgb_from_255(246, 254, 240)), 'ty': make_u_grid([0.10, 0.05, 0.0, -0.04, -0.08])},
        # HERO descending UFO saucer!
        {'id': 'ufo_dome', 'name': 'UFO Glass Dome', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_ufo, 'pts': ellipse_pts(160/S, 102/S, 24/S, 15/S, K=14), 'rgb': make_const_rgb(rgb_from_255(142, 232, 248)), 'ty': ty_ufo, 'sx': sc_ufo, 'sy': sc_ufo},
        {'id': 'ufo_disc', 'name': 'UFO Saucer Disc', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_ufo, 'pts': ellipse_pts(160/S, 114/S, 46/S, 14/S, K=16), 'rgb': make_const_rgb(rgb_from_255(204, 214, 226)), 'ty': ty_ufo, 'sx': sc_ufo, 'sy': sc_ufo},
    ]
    return {'case': 'ufo_abduction', 'clip_circle': [0.5, 0.5, 141.5 / S], 'layers': layers}


def build_balloon_deflate_program() -> dict:
    """Original red balloon wrinkling/deflating expanded to 2D (u: Deflation 0->1, v: Blue/Crimson/StarryViolet)."""
    # Aligned diffusion grid: fixed tie at (160,204), tail ends at (217,302).
    piv_knot = [160.0 / S, 204.0 / S]
    def px(points):
        return (np.asarray(points, dtype=float) / S).tolist()
    balloon_pts = px([(160,19),(193,22),(224,45),(241,79),(241,112),
                      (231,143),(204,178),(174,201),(160,208),(146,201),
                      (116,178),(89,143),(79,112),(79,79),(96,45),(127,22)])

    # Highlight lobe inside upper-left of balloon
    hi_pts = px([(94,110),(92,82),(110,50),(137,32),(166,33),
                 (140,49),(119,75),(109,111)])
    # Central crease shadow emerging during deflation
    crease_pts = px([(120,62),(133,109),(160,193),(125,126)])
    str_pts = px([(154,223),(166,223),(169,241),(180,256),(201,262),
                  (216,275),(226,300),(213,304),(207,285),(194,273),
                  (171,265),(157,246)])

    dark_v = interp5_rgb(rgb_from_255(22, 92, 173), rgb_from_255(127, 14, 34), rgb_from_255(67, 21, 142))
    hi_v = interp5_rgb(rgb_from_255(143, 211, 255), rgb_from_255(232, 74, 99), rgb_from_255(196, 181, 253))
    str_v = interp5_rgb(rgb_from_255(125, 211, 252), rgb_from_255(252, 171, 64), rgb_from_255(245, 158, 11))

    sx_u = make_u_grid([1.0, 0.94, 0.83, 0.63, 0.39])
    sy_u = make_u_grid([1.0, 0.96, 0.87, 0.72, 0.58])
    body_v = interp5_rgb(rgb_from_255(27,149,231),rgb_from_255(200,26,56),rgb_from_255(113,43,199))
    collar_v = interp5_rgb(rgb_from_255(217,229,245),rgb_from_255(255,207,99),rgb_from_255(255,210,90))

    layers = [
        {'id': 'string', 'name': 'Curled String', 'kind': 'chromatic_poly', 'smooth': True, 'pts': str_pts, 'rgb': make_v_rgb(str_v)},
        {'id': 'knot', 'name': 'Balloon Knot', 'kind': 'chromatic_poly', 'smooth': True, 'pts': px([(149,206),(171,206),(182,227),(170,232),(150,232),(138,227)]), 'rgb': make_v_rgb(dark_v)},
        # HERO deflating balloon anchored at knot pivot!
        {'id': 'balloon_body', 'name': 'Balloon Body', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_knot, 'pts': balloon_pts, 'rgb': make_v_rgb(body_v), 'sx': sx_u, 'sy': sy_u, 'tx':make_u_grid([0,0,0,4/S,10/S])},
        {'id':'slack','name':'Slack latex','kind':'emergent_detail','smooth':True,'pts':px([(173,104),(193,137),(229,185),(215,221),(192,218),(161,188)]),'rgb':make_v_rgb(body_v),'vis':make_u_grid([0,0,0,0.55,1])},
        {'id': 'balloon_crease', 'name': 'Deflation Crease', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_knot, 'pts': crease_pts, 'rgb': make_v_rgb(dark_v), 'sx': sx_u, 'sy': sy_u, 'vis': make_u_grid([0.0, 0.45, 0.85, 0.95, 1.0]), 'max_alpha': 0.55},
        {'id': 'balloon_hi', 'name': 'Glossy Highlight', 'kind': 'rigid_track', 'smooth': True, 'pivot': piv_knot, 'pts': hi_pts, 'rgb': make_v_rgb(hi_v), 'sx': sx_u, 'sy': sy_u, 'max_alpha': 0.45},
        {'id': 'collar', 'name': 'Knot Collar', 'kind': 'chromatic_poly', 'smooth': True, 'pts': px([(145,196),(175,196),(179,204),(175,212),(145,212),(141,204)]), 'rgb': make_v_rgb(collar_v)},
        # Festive golden stars emerging at v=1.0
        {'id': 'star_l', 'name': 'Festive Star L', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(86/S, 134/S, 10/S, 3.5/S), 'rgb': make_const_rgb(rgb_from_255(250, 204, 21)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
        {'id': 'star_r', 'name': 'Festive Star R', 'kind': 'emergent_detail', 'smooth': False, 'pts': star4_pts(234/S, 126/S, 10/S, 3.5/S), 'rgb': make_const_rgb(rgb_from_255(250, 204, 21)), 'vis': make_v_grid([0.0, 0.0, 0.0, 0.55, 1.0])},
    ]
    return {'case': 'balloon_deflate', 'clip_circle': None, 'layers': layers}


def build_tree_wilt_program() -> dict:
    """Registered 320 px medallions. u controls leaf loss, v controls lighting."""
    def palette(day, sunset, night, gh=None, tw=None):
        stops = interp5_rgb(*(rgb_from_255(*c) for c in (day, sunset, night)))
        if gh is not None:
            stops[1] = rgb_from_255(*gh)
        if tw is not None:
            stops[3] = rgb_from_255(*tw)
        return make_v_rgb(stops)

    def path(points):
        return [[x / S, y / S] for x, y in points]

    def axis(offsets):
        return [d / S for d in offsets]

    # The aligned medallions share a 284 px diameter. The snowbank is only
    # exposed above the ground at night, so the lower sky extends underneath.
    layers = [
        {'id': 'sky', 'name': 'Sky', 'kind': 'chromatic_poly', 'smooth': False,
         'pts': rect_pts(-0.05, -0.05, 1.05, 1.05),
         'rgb': palette((189, 231, 253), (254, 214, 165), (27, 57, 98),
                        gh=(226, 221, 214), tw=(109, 107, 154))},
        {'id': 'horizon', 'name': 'Lower Sky', 'kind': 'chromatic_poly', 'smooth': False,
         'pts': rect_pts(-0.05, 158/S, 1.05, 1.05),
         'rgb': palette((202, 236, 253), (254, 192, 128), (31, 64, 107),
                        gh=(242, 223, 190), tw=(152, 121, 159))},
        {'id': 'sun', 'name': 'Sunset Disc', 'kind': 'emergent_detail', 'smooth': True,
         'pts': ellipse_pts(266/S, 192/S, 17/S, 17/S),
         'rgb': make_const_rgb(rgb_from_255(255, 244, 175)), 'vis': make_v_grid([0, 0.6, 1, 0, 0])},
        {'id': 'moon', 'name': 'Night Moon', 'kind': 'emergent_detail', 'smooth': True,
         'pts': path([(238, 58), (250, 61), (256, 73), (251, 86), (239, 93),
                      (225, 85), (237, 85), (245, 75), (244, 65)]),
         'rgb': make_const_rgb(rgb_from_255(255, 238, 177)), 'vis': make_v_grid([0, 0, 0, 0.6, 1])},
        {'id': 'hill', 'name': 'Midground Hill', 'kind': 'chromatic_poly', 'smooth': True,
         'pts': path([(-25, 256), (70, 222), (145, 243), (199, 249),
                      (251, 221), (345, 250), (345, 357), (-25, 357)]),
         'ty': make_v_grid(axis([32, 30, 28, 15, 0])),
         'rgb': palette((193, 213, 107), (216, 165, 56), (185, 215, 241))},
        {'id': 'ground', 'name': 'Tree Ground', 'kind': 'chromatic_poly', 'smooth': True,
         'pts': path([(-25, 288), (64, 259), (160, 246), (256, 259), (345, 288),
                      (345, 347), (-25, 347)]),
         'ty': make_v_grid(axis([0, -2, -5, -7, -9])),
         'rgb': palette((175, 202, 99), (204, 153, 50), (225, 236, 247))},
    ]

    # A common branch structure persists under every canopy. The measured
    # trunk base is x=163 in summer and x=160 in the other two columns.
    wood_shift = make_u_grid(axis([3, 1.5, 0, 0, 0]))
    wood_height = make_v_grid(axis([0, -0.7, -1.5, -1.8, -2]))
    wood = {
        'trunk': [(145, 198), (174, 195), (174, 225), (178, 264),
                  (175, 266), (143, 266), (142, 264), (146, 224)],
        'leader': [(151, 201), (159, 152), (164, 124), (164, 92), (155, 64),
                   (161, 65), (169, 92), (187, 73), (192, 74), (171, 99),
                   (170, 133), (173, 164), (176, 188), (172, 201)],
        'br_left': [(144, 207), (115, 171), (99, 155), (66, 152), (67, 148),
                    (92, 149), (68, 122), (72, 121), (96, 142), (99, 119),
                    (103, 119), (100, 146), (116, 154), (159, 194), (158, 212)],
        'br_midl': [(158, 158), (137, 140), (114, 127), (116, 123), (136, 134),
                    (133, 115), (118, 94), (123, 93), (139, 115), (140, 135),
                    (165, 145)],
        'br_midr': [(165, 126), (181, 112), (193, 90), (197, 90),
                    (188, 109), (207, 97), (209, 101), (186, 116), (168, 138)],
        'br_right': [(166, 169), (202, 148), (198, 128), (202, 127),
                     (206, 145), (219, 130), (214, 109), (219, 108),
                     (222, 125), (236, 109), (239, 112), (210, 151),
                     (228, 147), (251, 134), (254, 137), (233, 151), (211, 156),
                     (186, 169), (173, 191)],
        'br_low': [(169, 211), (196, 182), (203, 190), (174, 227)],
    }
    for lid, points in wood.items():
        color = (126, 73, 60) if lid == 'trunk' else (117, 66, 53)
        layers.append({'id': lid, 'name': lid.replace('_', ' ').title(), 'kind': 'static_poly',
                       'pts': path(points), 'smooth': True, 'rgb': make_const_rgb(rgb_from_255(*color)),
                       'tx': wood_shift, 'ty': wood_height})

    # Separate crown masses shrink towards their respective twig tips.
    # Dimensions and offsets refer to the aligned summer and autumn columns.
    clusters = [
        ('can_left', 121, 144, 54, 53, 91, 143, 34, 29, (95, 151, 31), (244, 164, 10)),
        ('can_right', 205, 146, 56, 52, 224, 158, 31, 32, (95, 151, 31), (230, 145, 8)),
        ('can_base', 126, 166, 46, 37, 101, 176, 21, 15, (95, 151, 31), (218, 137, 5)),
        ('can_glint_l', 116, 135, 35, 31, 111, 114, 24, 19, (153, 195, 45), (253, 184, 23)),
        ('can_glint_r', 215, 128, 36, 31, 215, 116, 24, 16, (153, 195, 45), (251, 180, 18)),
        ('can_top', 166, 102, 58, 48, 166, 82, 49, 28, (154, 196, 46), (246, 171, 16)),
    ]
    for lid, x, y, rx, ry, ax, ay, arx, ary, green, gold in clusters:
        layers.append({
            'id': lid, 'name': lid.replace('_', ' ').title(), 'kind': 'emergent_detail', 'smooth': True,
            'pts': cloud_blob_pts(x/S, y/S, rx/S, ry/S, lobes=5, amp=0.035, K=18),
            'rgb': make_u_rgb([rgb_from_255(*green), rgb_from_255(201, green[1] + 10, 35),
                               rgb_from_255(*gold), rgb_from_255(213, 120, 20), rgb_from_255(176, 92, 29)]),
            'tx': make_u_grid(axis([0, (ax-x)*0.5, ax-x, ax-x, ax-x])),
            'ty': make_u_grid(axis([0, (ay-y)*0.5, ay-y, ay-y, ay-y])),
            'sx': make_u_grid([1, (1+arx/rx)*0.5, arx/rx, arx/rx, arx/rx]),
            'sy': make_u_grid([1, (1+ary/ry)*0.5, ary/ry, ary/ry, ary/ry]),
            'vis': make_u_grid([1, 1, 1, 0.52, 0]),
        })

    leaf_col = make_u_rgb(interp5_rgb(rgb_from_255(200, 164, 32), rgb_from_255(246, 178, 23), rgb_from_255(166, 75, 33)))
    for lid, x, y in [('leaves_l', 119, 262), ('leaves_r', 196, 262)]:
        layers.append({'id': lid, 'name': 'Fallen Leaves', 'kind': 'emergent_detail', 'smooth': True,
                       'pts': ellipse_pts(x/S, y/S, 12/S, 5/S, K=10), 'rgb': leaf_col,
                       'vis': make_u_grid([0, 0.4, 1, 1, 1])})
    return {'case': 'tree_wilt', 'clip_circle': [0.5, 0.5, 142.0 / S], 'layers': layers}


CODEX_20_BUILDERS = {
    'thermometer': build_thermometer_program,
    'battery_charge': build_battery_charge_program,
    'wine_glass': build_wine_glass_program,
    'fish_tank_rect': build_fish_tank_rect_program,
    'hot_air_balloon': build_hot_air_balloon_program,
    'sailboat_sea': build_sailboat_sea_program,
    'submarine_dive': build_submarine_dive_program,
    'ferris_wheel': build_ferris_wheel_program,
    'windmill_hill': build_windmill_hill_program,
    'clock_tower': build_clock_tower_program,
    'sunflower_grow': build_sunflower_grow_program,
    'cactus_bloom': build_cactus_bloom_program,
    'ice_cream_melt': build_ice_cream_melt_program,
    'candle_wax': build_candle_wax_program,
    'teapot_pour': build_teapot_pour_program,
    'traffic_light': build_traffic_light_program,
    'snow_globe': build_snow_globe_program,
    'magic_book': build_magic_book_program,
    'desk_lamp': build_desk_lamp_program,
    'ufo_abduction': build_ufo_abduction_program,
    'balloon_deflate': build_balloon_deflate_program,
    'tree_wilt': build_tree_wilt_program,
}
