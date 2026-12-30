"""Specifications for the 2 original signature cases expanded into 2D multi-attribute spaces:
  31. balloon_deflate : Original red balloon wrinkling/deflating x material/festive theme
  32. tree_wilt       : Original summer-to-winter tree wilting/leaf-shedding x daylight/sunset/snowy-night
"""
from pathlib import Path

ORIG_BALLOON_REF = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark/data/balloon/ref_frames/frame_10.png')
ORIG_TREE_REF = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/tree_continuous_svg_exp/ref_frames/frame_10.png')

ORIG_2_CASES = [
    {
        'id': 'balloon_deflate',
        'zh': '气球漏气皱缩',
        'en': 'Deflating Balloon',
        'u_lbl': '放气 u (饱满鼓胀→半瘪起皱→彻底干瘪褶皱)',
        'v_lbl': '款式 v (晴蓝派对→经典红气球→紫金星空)',
        'law_tag': '气球充放气形变 + 褶皱高光高频残差',
        'medallion': False,
        'h_v': 0.50,
        'v_u': 0.00,
        'seed_ref_png': str(ORIG_BALLOON_REF),
        'stationary': (
            'White square canvas (#ffffff). A single party balloon centered horizontally at x=160. '
            'The tied balloon knot/neck is FIXED at (160, 212) with a small collar band at y=206..216, '
            'and a graceful golden S-curved string (#FCAB40, stroke-width 7) hangs FIXED from (160, 216) down to (194, 294). '
            'The balloon body rises ABOVE the fixed knot (160, 212) and deflates/wrinkles downward toward the knot.'
        ),
        'u_states': [
            'u=0.0 FULLY INFLATED: large plump taut teardrop/oval balloon (x=88..232, y=38..208) with smooth rounded silhouette and crisp curved glossy highlight',
            'u=0.5 HALF DEFLATED: noticeably smaller softened pear-like balloon (x=108..212, y=72..208) with inward dimples, 3-4 soft longitudinal folds/creases radiating up from the knot, and uneven sagged upper contour',
            'u=1.0 FULLY DEFLATED: collapsed narrow crumpled latex pouch (x=134..186, y=126..208) sagging over the knot with deep dark vertical wrinkle folds and shriveled slack skin',
        ],
        'v_states': [
            'v=0.0 SKY BLUE GLOSSY: vibrant sky-blue latex (#2589E8, darker shadow folds #165CAD, soft highlight #8FD3FF) with pale silver-blue string (#7DD3FC) and 3 tiny soft pastel sparkles around it',
            'v=0.5 CLASSIC CRIMSON (EXACT ORIGINAL STYLE): rich crimson-red latex (#BB1A34, deep shadow creases #7F0E22, highlight #E84A63) with warm golden collar & S-curved string (#FCAB40) on pure clean white background',
            'v=1.0 STARRY VIOLET FESTIVE: royal purple-violet latex (#6D28D9, deep folds #43158E, lavender highlight #C4B5FD) decorated with tiny golden stars on the latex + warm gold string (#F59E0B) and small festive golden confetti/sparkles floating beside it',
        ],
    },
    {
        'id': 'tree_wilt',
        'zh': '树木四季枯萎',
        'en': 'Wilting Tree',
        'u_lbl': '枯荣 u (盛夏浓绿→金秋落叶→寒冬枯枝)',
        'v_lbl': '天色 v (晴朗白昼→暖橘黄昏→寒夜微雪)',
        'law_tag': '枝干骨架显现 + 落叶与昼夜雪景涌现',
        'medallion': True,
        'h_v': 0.00,
        'v_u': 0.50,
        'seed_ref_png': str(ORIG_TREE_REF),
        'stationary': (
            'Circular medallion badge (center 160,160 radius 148) clipped cleanly inside white margins. '
            'Gentle grassy/earth ground arc below y=246. A single symmetrical stylized tree stands FIXED at x=160 '
            'with a sturdy warm-brown trunk (#6E473B, base x=145..175 at y=250) branching symmetrically upward into '
            '4-6 forked brown branches spanning x=84..236, y=82..196 (matching the exact classic tree proportions in the reference).'
        ),
        'u_states': [
            'u=0.0 LUSH SUMMER CANOPY: full voluminous rounded leafy canopy (x=66..254, y=54..198) in vibrant layered greens (#78B729 / #5A9620 / #9AD13E) completely hiding the upper branches; clean ground beneath with zero fallen leaves',
            'u=0.5 AUTUMN SHEDDING: canopy thinned and receding to golden-yellow and warm amber leaf clusters (#F2C94C, #E5A024, #D97706) around the outer twigs, clearly exposing the forked brown inner branches; 10-12 fallen yellow-orange leaves scattered on the ground around y=246..268 and 2-3 leaves falling mid-air',
            'u=1.0 BARE WINTER TREE: foliage completely gone except 1-2 tiny clinging dry brown leaves; full intricate bare brown trunk and multi-forked twigs cleanly exposed against the sky; 12-14 dry reddish-brown fallen leaves piled along the ground at y=246..268',
        ],
        'v_states': [
            'v=0.0 CRISP DAYLIGHT: clean pale sky-blue background (#EAF6FF) with soft white cloud band and crisp bright daylight colors on trunk, canopy, and subtle light-green/beige ground',
            'v=0.5 GOLDEN SUNSET: warm peach-amber sunset sky (#FDE6C4 upper, #F9A86A horizon), a soft glowing setting sun disc on the right (#FFF1B5 at x=236, y=126), warm golden-ochre tinted foliage/trunk and warm russet ground',
            'v=1.0 SNOWY WINTER NIGHT: deep indigo starry night sky (#1B2A4A) with pale crescent moon at (232, 82) and tiny cream stars, gentle falling white snowflakes, light snow caps resting on top of branches/canopy, and soft snow-covered ground (#E2EDF8)',
        ],
    },
]
