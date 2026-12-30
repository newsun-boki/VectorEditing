"""Specifications for 20 brand-new diverse 2D multi-attribute SVG cases generated independently via Codex CLI,
expanding our Hybrid Agent-Kinematic + DiffVG High-Frequency Residual benchmark from 10 to 30 total 2D cases!

Every case is designed to test distinct physical, geometric, mechanical, botanical, culinary, or environmental
motion laws across a 3x3 attribute space (u horizontal in {0, 0.5, 1}, v vertical in {0, 0.5, 1}).
"""
import math
import re
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET
import cv2 as cv
import numpy as np

CODEX_20_CASES = [
    {
        'id': 'thermometer', 'zh': '气象温度计', 'en': 'Thermometer',
        'u_lbl': '温度 u (冰寒 15%→温和 55%→酷热 92%)', 'v_lbl': '天气 v (雪花→微云→烈日)',
        'law_tag': 'clipped_fill 水银柱 + 热力变色', 'medallion': False, 'h_v': 0.50, 'v_u': 0.50,
        'stationary': 'Centered upright rounded glass thermometer (tube x=142..178, y=38..228, round glass bulb centered at (160, 250) radius 36, crisp tick marks on right side x=182..196, pure white #ffffff background).',
        'u_states': [
            'freezing cold (u=0.0): very low mercury level at y=206 inside tube (only ~15% height), icy blue mercury color #38bdf8, subtle frost glints on bulb',
            'mild warm (u=0.5): medium mercury level at y=132 inside tube (~55% height), warm amber-orange mercury color #f59e0b',
            'blazing hot (u=1.0): very high mercury level at y=58 near top of tube (~92% height), vivid crimson-red mercury color #ef4444 with subtle heat shimmer waves near top',
        ],
        'v_states': [
            'winter snow badge (v=0.0): crisp light-blue geometric snowflake emblem floating top-left around (76, 86) and small ice crystals near (244, 120)',
            'mild partly-cloudy badge (v=0.5): soft fluffy pale-blue-white cloud emblem floating top-left around (76, 86) with small gentle breeze lines near (244, 120)',
            'blazing sun badge (v=1.0): bright golden sun with triangular rays floating top-left around (76, 86) and warm orange heat sparks near (244, 120)',
        ],
    },
    {
        'id': 'battery_charge', 'zh': '能量电池', 'en': 'Battery Charge',
        'u_lbl': '电量 u (低电 15%→半电 55%→满电 92%)', 'v_lbl': '模式 v (节能绿→标准蓝→超频金雷)',
        'law_tag': 'clipped_fill 电量槽 + 闪电涌现', 'medallion': False, 'h_v': 0.50, 'v_u': 0.75,
        'stationary': 'Centered upright modern vector battery (outer rounded slate frame x=92..228, y=64..286, inner cavity x=104..216, y=76..274, top metallic terminal cap x=132..188, y=42..64, pure white #ffffff background).',
        'u_states': [
            'low battery (u=0.0): very low charge fill at bottom y=244..272 (~15% full), small warning glow dot',
            'half battery (u=0.5): half charge fill y=166..272 (~55% full), crisp glossy highlight stripe along left inner wall',
            'full battery (u=1.0): almost completely full charge y=84..272 (~92% full), energetic bright aura sparkles around the top terminal',
        ],
        'v_states': [
            'eco green mode (v=0.0): vivid emerald-green energy fill #22c55e with a crisp small green leaf emblem centered on the battery front',
            'standard cyan-blue mode (v=0.5): vibrant electric sky-blue energy fill #0ea5e9 with clean segmented horizontal charge shine bars',
            'turbo overcharge gold mode (v=1.0): radiant golden-amber energy fill #f59e0b with a bold bright yellow lightning bolt centered on the battery and small electric sparks outside left/right',
        ],
    },
    {
        'id': 'wine_glass', 'zh': '水晶酒杯', 'en': 'Wine Glass',
        'u_lbl': '液位 u (浅酌 20%→半杯 55%→满杯 85%)', 'v_lbl': '酒种 v (白葡→桃红→陈酿红葡)',
        'law_tag': 'curved goblet clipped_fill + 气泡高光', 'medallion': False, 'h_v': 1.00, 'v_u': 0.75,
        'stationary': 'Centered elegant flat-vector wine goblet (tulip bowl x=94..226, y=46..196 tapering smoothly to stem at (160, 196), slender vertical glass stem x=154..166, y=196..278, elliptical flat base cx=160, cy=282, rx=46, ry=10, pale icy-blue glass rim #b8d4e6, pure white #ffffff background).',
        'u_states': [
            'small pour (u=0.0): shallow wine puddle resting at bottom of bowl y=166..194 (~20% full) with small curved elliptical top meniscus',
            'half pour (u=0.5): medium wine level at y=126..194 (~55% full) hugging the wide tulip bowl walls with crisp curved elliptical top surface',
            'generous full pour (u=1.0): high wine level at y=86..194 (~85% full) near upper bowl with wide crisp elliptical top surface and left curved glass specular glint',
        ],
        'v_states': [
            'crisp white wine / champagne (v=0.0): luminous pale champagne-gold liquid #f3dc8a with delicate rising champagne bubbles inside the wine',
            'rosé wine (v=0.5): bright coral-pink rosé liquid #f48fb1 with soft pink-white meniscus highlight and subtle petal sparkle near rim',
            'deep red vintage wine (v=1.0): rich burgundy-crimson liquid #881337 with ruby highlight crescent and subtle aromatic red swirl wisps above the rim',
        ],
    },
    {
        'id': 'fish_tank_rect', 'zh': '热带水草缸', 'en': 'Reef Tank',
        'u_lbl': '水位 u (低水→中水→满水 + 热带鱼升游)', 'v_lbl': '灯光 v (晨光→暖夕→夜光霓虹)',
        'law_tag': 'clipped_fill 矩形水体 + 游鱼轨迹', 'medallion': False, 'h_v': 0.50, 'v_u': 0.75,
        'stationary': 'Centered rectangular glass aquarium tank (dark slate top rim & bottom base x=38..282, y=68..276, clear glass interior cavity x=46..274, y=76..266, golden sand substrate y=242..266 with two grey pebbles, pure white #ffffff background).',
        'u_states': [
            'low water (u=0.0): low water surface at y=200 (~35% depth), small yellow angelfish swimming low-left around (112, 224), short green aquatic grass tufts',
            'mid water (u=0.5): medium water surface at y=148 (~62% depth), yellow angelfish swimming mid-center around (166, 184), taller wavy green water plants and rising bubbles',
            'high water (u=1.0): high water surface at y=98 (~88% depth), yellow angelfish swimming high-right around (216, 138), tall lush water plants reaching upward and lively bubble stream',
        ],
        'v_states': [
            'morning daylight (v=0.0): clear bright sky-blue water #7dd3fc, vibrant green plants #22c55e, warm golden sand',
            'golden sunset tank (v=0.5): warm turquoise-amber illuminated water #2dd4bf with warm coral accents #fb7185 and golden light rays from top',
            'bioluminescent UV night (v=1.0): deep midnight indigo water #1e3a8a with glowing neon cyan plants #22d3ee, bright magenta coral #e879f9, and glowing specks',
        ],
    },
    {
        'id': 'hot_air_balloon', 'zh': '高空热气球', 'en': 'Hot Air Balloon',
        'u_lbl': '高度 u (贴地起飞→低空→高空云霄)', 'v_lbl': '天色 v (晴昼→落日→星夜灯火)',
        'law_tag': '大位移 rigid_track 气球升空', 'medallion': True, 'h_v': 0.50, 'v_u': 0.50,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle is pure white #ffffff). Rolling green/shaded ground meadow spans bottom of medallion y=244..301, small fluffy clouds left/right.',
        'u_states': [
            'grounded launch (u=0.0): striped red-and-cream hot air balloon resting low right above the meadow (balloon dome top y=132, wicker basket resting near y=242), small gentle burner glow',
            'mid altitude ascent (u=0.5): same striped red-and-cream balloon lifted smoothly to mid-sky (dome top y=82, basket at y=188), bright warm orange burner flame visible above basket',
            'high sky ascent (u=1.0): same striped red-and-cream balloon soaring high near top of medallion (dome top y=34, basket at y=138), glowing burner flame and drifting clouds below basket',
        ],
        'v_states': [
            'sunny morning (v=0.0): bright clear sky blue #60b8f0, warm yellow sun at (232, 78), bright green meadow #74b856',
            'coral sunset (v=0.5): layered coral-orange-peach sunset sky (#f27462 / #f8a264 / #fcd382), low warm sun near horizon, olive-warm meadow',
            'starry night (v=1.0): deep midnight navy sky (#14284b / #1d3c6a), pale crescent moon at (232, 74) with golden stars, illuminated glowing balloon envelope from warm burner light, dark blue-green meadow',
        ],
    },
    {
        'id': 'sailboat_sea', 'zh': '远航帆船', 'en': 'Sailboat Sea',
        'u_lbl': '航程 u (左港起航→海中航行→右岸远航)', 'v_lbl': '海况 v (风平浪静→微风涟漪→狂风巨浪)',
        'law_tag': '水平大位移 rigid_track 帆船航行', 'medallion': True, 'h_v': 0.50, 'v_u': 0.50,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Ocean horizon line strictly fixed at y=194 across all cells.',
        'u_states': [
            'left start (u=0.0): crisp red-hulled white-sailed wooden sailboat positioned on the left sea around cx=96, waterline y=198',
            'mid crossing (u=0.5): same red-hulled white-sailed sailboat sailing across center around cx=160, waterline y=198 with small white wake trail',
            'right horizon (u=1.0): same red-hulled white-sailed sailboat advancing to the right around cx=224, waterline y=198 with longer white foam wake behind',
        ],
        'v_states': [
            'calm sunny sea (v=0.0): bright sunny sky #74c2ee with golden sun at (228, 76), calm turquoise sea #38a3c7 with gentle flat horizontal shimmer lines',
            'breezy choppy sea (v=0.5): breezy sky with soft white clouds, richer ocean blue #257ca8 with rolling medium white-capped waves',
            'dramatic storm sea (v=1.0): dark stormy slate sky #334155 with dark brooding clouds and a crisp golden lightning bolt at top-left, deep navy churning sea #1e3a5f with dramatic curling white-crested waves',
        ],
    },
    {
        'id': 'submarine_dive', 'zh': '潜艇深潜', 'en': 'Submarine Dive',
        'u_lbl': '潜深 u (海面浮航→中层下潜→深海潜行)', 'v_lbl': '探照灯 v (关闭→暖黄光束→深海荧光生物)',
        'law_tag': '垂直下潜 rigid_track + 探照光锥', 'medallion': True, 'h_v': 0.50, 'v_u': 0.75,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Bright surface sky strip at very top y=18..72, layered underwater ocean gradient filling y=72..301, sandy seabed silhouettes along very bottom y=274..301.',
        'u_states': [
            'surface cruising (u=0.0): cute yellow vector submarine with periscope and 3 blue portholes floating high right below the water surface around cy=96, cx=150',
            'mid-depth dive (u=0.5): same yellow submarine diving cleanly to mid-ocean around cy=164, cx=150 with trailing propeller bubbles to the left',
            'deep abyss dive (u=1.0): same yellow submarine cruising deep near the seabed around cy=228, cx=150 with rising stream of air bubbles',
        ],
        'v_states': [
            'headlight off (v=0.0): clear bright daylight ocean blue (#38bdf8 → #0284c7), no headlight beam',
            'warm spotlight on (v=0.5): deeper teal-blue underwater (#0ea5e9 → #0c4a6e), wide translucent warm yellow headlight cone projecting forward-right from the submarine nose',
            'bioluminescent abyss (v=1.0): deep dark midnight ocean (#0f172a → #1e293b), bright golden headlight cone illuminating glowing neon-cyan jellyfish and glowing fish silhouettes ahead of the submarine',
        ],
    },
    {
        'id': 'ferris_wheel', 'zh': '游乐摩天轮', 'en': 'Ferris Wheel',
        'u_lbl': '旋转 u (0°→30°→60° 轮盘连续转动)', 'v_lbl': '昼夜 v (晴空→暖昏→霓虹星夜)',
        'law_tag': '旋转刚体 rigid_track 摩天轮', 'medallion': True, 'h_v': 0.50, 'v_u': 0.50,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Stationary A-frame steel support legs anchored at ground y=254 up to fixed central wheel hub at (160, 152), wheel outer rim radius 82 centered strictly at (160, 152), flat ground strip y=254..301.',
        'u_states': [
            'rotation 0 deg (u=0.0): 6 radial spokes & 6 colorful passenger cabins around hub (160, 152) positioned at angles 0°, 60°, 120°, 180°, 240°, 300° (top-most cabin red at 270° / top, or exact 0° phase)',
            'rotation 30 deg (u=0.5): exact same 6 spokes & 6 cabins rotated smoothly clockwise by +30° around hub (160, 152) while cabins hang upright vertically',
            'rotation 60 deg (u=1.0): exact same 6 spokes & 6 cabins rotated smoothly clockwise by +60° around hub (160, 152) while cabins hang upright vertically',
        ],
        'v_states': [
            'sunny daytime (v=0.0): bright blue sky #74c4f0, fluffy white clouds, vivid daytime red/yellow/teal cabins, bright green park ground',
            'golden dusk (v=0.5): warm coral-peach sunset sky (#ef7662 / #f8ad6a), soft warm glowing bulbs beginning to light along the wheel rim, warm ochre ground',
            'neon night (v=1.0): deep starry midnight sky #142244 with crescent moon & stars, bright glowing neon-gold rim lights and warm lit glowing cabin windows, dark indigo ground',
        ],
    },
    {
        'id': 'windmill_hill', 'zh': '山丘风车', 'en': 'Windmill Hill',
        'u_lbl': '叶片旋转 u (0°→45°→90° 连续转动)', 'v_lbl': '季节 v (春绿→金秋→冬雪)',
        'law_tag': '枢轴旋转 rigid_track 叶片 + 四季', 'medallion': True, 'h_v': 0.50, 'v_u': 0.50,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Stationary tapered white-and-terracotta Dutch windmill tower centered at x=160, base y=236, roof dome y=104..136, fixed rotor hub pin strictly at (160, 134), rolling hillside horizon y=214..301.',
        'u_states': [
            'blades at 0 deg / + orientation (u=0.0): 4 wooden lattice windmill sails radiating from hub (160, 134) at angles 0°, 90°, 180°, 270° (vertical & horizontal cross)',
            'blades at 45 deg / X orientation (u=0.5): exact same 4 windmill sails rotated smoothly clockwise by 45° around hub (160, 134) into an X orientation',
            'blades at 90 deg (u=1.0): exact same 4 windmill sails rotated smoothly clockwise by 85° (nearly 90°) around hub (160, 134) with subtle breeze motion lines',
        ],
        'v_states': [
            'lush spring (v=0.0): bright sky blue #7ec8f2, vibrant green hillside #82c458 dotted with small red/yellow tulips, red-terracotta windmill cap',
            'golden harvest autumn (v=0.5): warm golden-apricot sky #f6b67a, rich amber-ochre wheat hillside #d99b42 with scattered orange autumn leaves',
            'snowy winter (v=1.0): crisp cool winter sky #a8c6e0 with falling white snowflakes, snow-blanketed pale blue-white hillside #e2eef8 and white snow cap on the windmill roof',
        ],
    },
    {
        'id': 'clock_tower', 'zh': '钟楼时光', 'en': 'Clock Tower',
        'u_lbl': '指针时间 u (9:00→12:00→3:00 顺时针转动)', 'v_lbl': '天色 v (晨光→晚霞→星夜亮灯)',
        'law_tag': '双枢轴旋转 rigid_track 指针 + 昼夜', 'medallion': True, 'h_v': 0.50, 'v_u': 0.50,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Stationary brick clock tower rising from bottom y=301 up to pointed roof spire y=52, centered at x=160, circular cream clock dial strictly centered at (160, 152) with radius 34 and 12 crisp hour tick marks.',
        'u_states': [
            '9:00 position (u=0.0): dark hour hand pointing LEFT (9 o clock, 180°) and longer minute hand pointing UP (12 o clock, 270°) from center (160, 152)',
            '12:00 position (u=0.5): dark hour hand rotated smoothly clockwise to UP (12 o clock) and minute hand rotated clockwise to ~2 o clock from center (160, 152)',
            '3:00 position (u=1.0): dark hour hand rotated smoothly clockwise to RIGHT (3 o clock, 0°) and minute hand pointing ~5 o clock from center (160, 152)',
        ],
        'v_states': [
            'bright morning (v=0.0): crisp azure sky #72c4f0, bright golden sun at left (78, 86), warm sandstone brick tower #d8a678, cream dial #fef9e7',
            'warm sunset (v=0.5): layered coral-orange sunset sky (#ed725c / #f7a668), deep warm sienna tower #b86852, softly glowing warm gold clock dial #fde68a',
            'starry midnight (v=1.0): deep navy night sky #17274d with crescent moon at right (242, 80) and golden stars, cool indigo-shaded tower #475878, brightly illuminated radiant golden clock dial #fef08a with warm glow halo',
        ],
    },
    {
        'id': 'sunflower_grow', 'zh': '向日葵向阳', 'en': 'Sunflower',
        'u_lbl': '生长 u (嫩芽→花苞→高大盛放)', 'v_lbl': '太阳轨迹 v (晨左→正午→夕右)',
        'law_tag': '根部 pivot 生长 + 太阳弧线追踪', 'medallion': True, 'h_v': 0.50, 'v_u': 0.75,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Rolling green garden soil/meadow across bottom y=236..301, terracotta garden pot or soil mound anchored strictly at center base (160, 242).',
        'u_states': [
            'young sprout (u=0.0): short green stem anchored at (160, 242) reaching only y=188 with two small baby leaves and tiny closed green bud',
            'medium budding sunflower (u=0.5): taller sturdy green stem reaching y=144 with four broad leaves and a medium opening golden-yellow sunflower head',
            'tall grand full bloom (u=1.0): tall lush green stem reaching y=104 with large broad heart-shaped leaves and a big radiant multi-petal golden sunflower with dark brown seed disk',
        ],
        'v_states': [
            'morning sun left (v=0.0): fresh light-blue morning sky #84d0f5, bright yellow sun at upper-left (82, 82), flower head tilted slightly toward upper-left',
            'bright noon top (v=0.5): vivid clear noon blue sky #5eb8ee, radiant golden sun high near top-center (160, 56), flower head facing straight upright',
            'warm evening right (v=1.0): warm coral-gold late afternoon sky (#f38864 / #f8c078), warm orange setting sun at upper-right (240, 94), flower head tilted slightly toward upper-right',
        ],
    },
    {
        'id': 'cactus_bloom', 'zh': '沙漠仙人掌', 'en': 'Desert Cactus',
        'u_lbl': '开花 u (无花→花苞→绚烂花冠)', 'v_lbl': '沙漠昼夜 v (烈日→红霞→星空夜)',
        'law_tag': '沙漠天色色域 + 花冠涌现细节', 'medallion': True, 'h_v': 0.50, 'v_u': 0.75,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Stationary desert sand dunes across bottom y=222..301 and stationary three-arm green saguaro cactus centered at x=160, base y=248, central trunk top y=104, left arm tip (108, 134), right arm tip (212, 144).',
        'u_states': [
            'bare cactus (u=0.0): clean ribbed green saguaro cactus with subtle spine dots, zero flowers',
            'budding cactus (u=0.5): small bright magenta-pink closed flower buds emerging neatly on top of the main trunk (160, 98) and both arm tips',
            'full vivid crown bloom (u=1.0): lush multi-petaled vibrant magenta, coral, and golden-center desert blossoms crowning the trunk top and both arm tips with small floating pollen sparkles',
        ],
        'v_states': [
            'sunny desert noon (v=0.0): clear azure sky #74c6f0, bright sun at (232, 74), warm golden sand dunes #eab676, fresh green cactus #4da656',
            'red sunset dunes (v=0.5): fiery coral-red-orange sunset sky (#e86458 / #f49c62), low sun near dune horizon, terracotta dunes #cc7452, deep warm olive cactus',
            'starry desert night (v=1.0): deep starry indigo night sky #182348 with crescent moon at (232, 74) and bright stars, cool blue-purple moonlit dunes #3b446e, dark teal-green cactus with luminous bright flowers',
        ],
    },
    {
        'id': 'ice_cream_melt', 'zh': '甜筒融化', 'en': 'Ice Cream Melt',
        'u_lbl': '融化 u (完整冰球→滴落软化→融化成滩)', 'v_lbl': '口味 v (香草奶白→草莓粉→薄荷巧)',
        'law_tag': '形变收缩 + 融化水洼涌现', 'medallion': False, 'h_v': 0.50, 'v_u': 0.50,
        'stationary': 'Centered flat-vector waffle cone anchored at exact same coordinates across all 9 cells: crisp golden-tan triangular cone body top rim x=114..206 at y=162, tip at (160, 286), subtle diagonal waffle lines, pure white #ffffff background.',
        'u_states': [
            'fresh frozen scoop (u=0.0): tall plump round double-scoop ice cream sitting crisply atop the cone y=64..166 with clean scalloped bottom skirt, zero drips, zero puddle',
            'soft dripping melt (u=0.5): slightly slumped lower ice cream scoop y=84..166 with 3 thick glossy melted drips running down the cone sides and 2 falling droplets',
            'heavily melted puddle (u=1.0): small slumped scoop remnant y=118..166 with thick melting curtains down the cone and a wide glossy melted ice cream puddle pooling on the ground around cone tip y=272..298, x=96..224',
        ],
        'v_states': [
            'vanilla cream (v=0.0): creamy ivory-vanilla ice cream #fef3c7 with light warm shading #fde68a and a tiny red cherry/vanilla specks on top',
            'strawberry pink (v=0.5): vibrant pastel strawberry-pink ice cream #f9a8d4 with deeper berry-pink shading #ec4899 and small red berry bits',
            'mint chocolate chip (v=1.0): refreshing pastel mint-green ice cream #6ee7b7 with teal shading #34d399 and crisp dark-brown chocolate chips scattered on the scoop',
        ],
    },
    {
        'id': 'candle_wax', 'zh': '烛火燃尽', 'en': 'Candle Burn',
        'u_lbl': '燃烧高度 u (崭新长烛→半截滴蜡→短烛蜡池)', 'v_lbl': '火势 v (熄灭余烟→柔和微光→璀璨光晕)',
        'law_tag': '反向排空 clipped_fill 蜡柱 + 跟随烛火', 'medallion': False, 'h_v': 1.00, 'v_u': 0.50,
        'stationary': 'Centered brass/ceramic candle holder dish anchored strictly at bottom y=252..288, x=92..228, candle wax body fixed horizontally at x=126..194 resting on holder at y=256, pure white #ffffff background.',
        'u_states': [
            'tall new candle (u=0.0): tall fresh cream-ivory pillar candle y=96..256 (wick at y=84..96), completely smooth straight top rim',
            'half-burned candle (u=0.5): medium burned-down pillar candle y=162..256 (wick at y=150..162) with glossy melted wax teardrops dripping down the wax sides',
            'short burned stub (u=1.0): short melted wax stub y=214..256 (wick at y=202..214) surrounded by melted cream wax pooled cleanly inside the brass dish',
        ],
        'v_states': [
            'unlit with smoke wisp (v=0.0): extinguished dark wick with a delicate curling light-gray smoke ribbon rising cleanly from the wick tip',
            'gentle warm flame (v=0.5): neat small teardrop orange-and-yellow candle flame seated directly on the wick tip with a subtle pale warm circular glow',
            'radiant blazing flame (v=1.0): tall lively bright orange-yellow-white candle flame seated on the wick tip surrounded by two concentric soft warm golden light halos and tiny glowing sparks',
        ],
    },
    {
        'id': 'teapot_pour', 'zh': '功夫茶壶', 'en': 'Teapot Steep',
        'u_lbl': '沸腾 u (静置→微汽→翻腾蒸汽顶盖)', 'v_lbl': '茶汤色 v (翠绿龙井→金黄乌龙→绛红洛神)',
        'law_tag': 'rigid_track 壶盖微抬 + 蒸汽涌现', 'medallion': False, 'h_v': 0.50, 'v_u': 0.75,
        'stationary': 'Centered flat-vector ceramic teapot resting on a thin wooden coaster at y=268..282: round teapot belly cx=160, cy=206, rx=72, ry=58, curved pouring spout on left x=54..96, curved D-handle on right x=224..266, pure white #ffffff background.',
        'u_states': [
            'cool calm (u=0.0): lid seated tightly flush at y=144, zero steam wisps, completely still teapot',
            'steeping warm (u=0.5): lid seated neatly at y=142, two soft delicate curling pale steam wisps rising from the left spout tip (58, 146) and lid top',
            'rolling boil (u=1.0): lid slightly lifted and tilted upward by ~14 px at y=126 releasing lively swirling steam clouds from both the spout and under the rattling lid',
        ],
        'v_states': [
            'green tea jade ceramic (v=0.0): serene celadon-jade teapot #6ee7b7 / #10b981 with a tiny crisp green tea leaf motif painted on the belly',
            'golden oolong amber ceramic (v=0.5): warm honey-amber terracotta teapot #f59e0b / #d97706 with a subtle warm golden medallion stripe',
            'crimson hibiscus ruby ceramic (v=1.0): rich deep crimson-ruby ceramic teapot #e11d48 / #9f1239 with a subtle pink-gold floral blossom motif on the belly',
        ],
    },
    {
        'id': 'traffic_light', 'zh': '路口信号灯', 'en': 'Traffic Light',
        'u_lbl': '灯色 u (红灯停→黄灯警→绿灯行)', 'v_lbl': '环境光 v (晴天→阴雨→星夜光晕)',
        'law_tag': '三灯状态切换 + 夜间体积光晕', 'medallion': True, 'h_v': 1.00, 'v_u': 0.50,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Stationary upright dark charcoal traffic signal housing centered at x=122..198, y=56..244 mounted on vertical pole x=152..168, y=244..301, containing 3 fixed circular lamp lenses centered at (160, 96), (160, 150), and (160, 204) each radius 20.',
        'u_states': [
            'red stop signal (u=0.0): TOP lens (160, 96) brightly lit vivid red #ef4444; middle & bottom lenses dark unlit slate #334155',
            'amber caution signal (u=0.5): MIDDLE lens (160, 150) brightly lit vivid amber-yellow #facc15; top & bottom lenses dark unlit slate #334155',
            'green go signal (u=1.0): BOTTOM lens (160, 204) brightly lit vivid emerald green #22c55e; top & middle lenses dark unlit slate #334155',
        ],
        'v_states': [
            'sunny daytime (v=0.0): bright clear blue sky #7bc8f2 with small white clouds, crisp bright street light housing, no outer light halo',
            'overcast rainy day (v=0.5): muted cool blue-gray sky #8fa6ba with darker cloud tops and crisp diagonal light rain streaks, soft medium glow around active lens',
            'glowing night (v=1.0): deep dark midnight sky #141e38 with tiny stars, large radiant translucent colored light halo blooming around whichever lens is currently active',
        ],
    },
    {
        'id': 'snow_globe', 'zh': '水晶雪球', 'en': 'Snow Globe',
        'u_lbl': '雪势 u (静谧晴朗→轻雪飘落→漫天暴雪)', 'v_lbl': '灯景 v (白昼→暖昏小屋→星夜亮窗)',
        'law_tag': '玻璃球内粒子涌现 + 昼夜亮窗', 'medallion': False, 'h_v': 0.50, 'v_u': 0.75,
        'stationary': 'Centered flat-vector crystal snow globe: large glass sphere centered at (160, 148) radius 106 with crisp pale ice-blue glass rim and left curved specular glint, anchored on a rich dark mahogany wooden trapezoid base y=236..292, x=88..232; inside the globe sits a snowy hill y=194..248 with a tiny cozy red-roofed cabin centered at (160, 190) and two miniature pine trees flanking left & right, pure white #ffffff background.',
        'u_states': [
            'still clear globe (u=0.0): crystal clear air inside the glass sphere with zero falling snowflakes, crisp calm miniature scene',
            'gentle snow flurries (u=0.5): ~12 neat white circular snowflakes & tiny star flakes drifting gently inside the upper glass sphere',
            'swirling blizzard (u=1.0): dense lively flurry of ~28 white snowflakes of varied sizes and subtle frosty swirl arcs filling the glass sphere',
        ],
        'v_states': [
            'bright winter daylight (v=0.0): pale frosty sky-blue interior #bae6fd, crisp white snow hill, cool blue cabin windows',
            'warm dusk glow (v=0.5): warm twilight lavender-peach interior #d896a8 / #f5b895, cabin windows glowing warm amber #fcd34d',
            'midnight magic glow (v=1.0): deep starry midnight navy interior #172554 with tiny golden stars & crescent moon inside the globe, cabin windows glowing bright radiant gold #fef08a casting a warm yellow light patch onto the snow',
        ],
    },
    {
        'id': 'magic_book', 'zh': '魔法古籍', 'en': 'Magic Grimoire',
        'u_lbl': '翻开 u (合拢封面→半开书页→大开悬浮书页)', 'v_lbl': '法术 v (素纸休眠→翡翠符文→奥术金紫爆发)',
        'law_tag': '书页张合形变 + 符文粒子涌现', 'medallion': False, 'h_v': 1.00, 'v_u': 0.75,
        'stationary': 'Centered leather-bound spellbook resting at bottom-center spine anchor (160, 236), pure white #ffffff background.',
        'u_states': [
            'closed grimoire (u=0.0): thick upright/angled closed brown leather book centered around x=116..204, y=150..256 with golden corner clasps and cream page edge visible on right',
            'half-open book (u=0.5): leather covers opened into a gentle V-shape x=74..246, y=174..254 with fanning cream arched pages rising slightly from spine (160, 236)',
            'wide-open levitating pages (u=1.0): wide flat-spread open book x=44..276, y=184..256 with crisp curved fanned pages and 2 loose glowing parchment pages lifting upward at y=132..172',
        ],
        'v_states': [
            'dormant paper (v=0.0): classic warm brown leather and ivory cream parchment pages, zero magic glow or sparkles',
            'emerald rune spell (v=0.5): soft emerald-green magical aura #34d399 rising above the book with glowing green geometric diamond runes floating at y=74..152',
            'arcane gold-violet burst (v=1.0): vivid radiant magenta-violet and golden energy plume (#c026d3 / #facc15) erupting upward from the book center y=36..170 surrounded by crisp golden 4-point sparkle stars',
        ],
    },
    {
        'id': 'desk_lamp', 'zh': '台灯光影', 'en': 'Desk Lamp',
        'u_lbl': '灯臂与开关 u (折叠熄灭→半抬暖光→高立强光)', 'v_lbl': '房间时段 v (明亮白昼→暖黄傍晚→深蓝深夜)',
        'law_tag': '枢轴旋转灯头 + 体积光锥', 'medallion': True, 'h_v': 1.00, 'v_u': 0.75,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Flat wooden desk tabletop across bottom y=236..301, stationary dark-teal lamp base anchored on desk at left-center x=84..148, y=224..238, small closed notebook resting on right side of desk at x=188..244, y=228..238.',
        'u_states': [
            'folded off (u=0.0): articulated metal lamp arm folded low toward the desk (lamp shade tilted low near (146, 174)), bulb completely off, no light cone',
            'mid-height soft light (u=0.5): lamp arm raised to medium height (lamp shade pivoted neatly at (172, 128) angled down-right), warm glowing bulb emitting a soft translucent yellow light cone onto the notebook',
            'tall bright beam (u=1.0): lamp arm extended tall and upright (lamp shade high at (182, 92) angled down-right), bright golden bulb casting a wide vivid translucent golden light cone illuminating the entire right desktop & notebook',
        ],
        'v_states': [
            'bright daytime study (v=0.0): bright pale cream-blue sunlit room wall #dbeafe, warm light wood desk #d4a373',
            'warm dusk study (v=0.5): cozy muted lavender-peach dusk room wall #b898b0, deeper warm wood desk #a67652',
            'midnight study (v=1.0): deep midnight navy room wall #17254a with high contrast against the glowing golden lamp cone and illuminated desk spot, dark walnut desk #4a3a3a',
        ],
    },
    {
        'id': 'ufo_abduction', 'zh': '飞碟夜空', 'en': 'UFO Beam',
        'u_lbl': '降临与光束 u (高空悬停→中空降落→近地牵引光束)', 'v_lbl': '天穹时段 v (黄昏→紫暮→深邃星夜)',
        'law_tag': '大位移 rigid_track 飞碟 + 牵引光锥', 'medallion': True, 'h_v': 1.00, 'v_u': 0.75,
        'stationary': 'Circular medallion badge centered at (160, 160) with radius 141 (outside circle pure white #ffffff). Rolling dark-silhouette pastoral hillside across bottom y=234..301 with tiny pine trees on far left/right edges.',
        'u_states': [
            'high hover (u=0.0): classic sleek silver-and-cyan domed UFO flying saucer hovering high near top of medallion at cy=74, cx=160 (smaller scale), no tractor beam, tiny white sheep/orb resting peacefully on the hill at (160, 244)',
            'mid descent with beam (u=0.5): same sleek silver UFO descended smoothly to cy=114, cx=160, emitting a crisp translucent neon-green triangular tractor beam down to the hill, tiny white orb lifting gently to y=212 inside the beam',
            'close hover strong beam (u=1.0): same sleek silver UFO descended close to cy=146, cx=160 (slightly larger), glowing bright neon-cyan-green tractor beam with concentric energy rings lifting the tiny white orb high to y=188',
        ],
        'v_states': [
            'sunset dusk (v=0.0): coral-amber dusk sky (#e87868 / #f6ad72), olive-green hillside #688856, warm sunlit saucer rim',
            'purple twilight (v=0.5): rich plum-indigo twilight sky (#58447c / #8e6496) with emerging tiny stars, dark teal hillside #36585c, bright glowing saucer lights',
            'deep midnight space (v=1.0): deep midnight navy sky #0f1b38 filled with crisp golden stars & crescent moon at (234, 72), dark silhouette hillside #182c38, intense luminous neon-green beam contrast',
        ],
    },
]

assert len(CODEX_20_CASES) == 20


def _ellipse_to_path_d(cx, cy, rx, ry):
    # Exact 4-cubic-arc approximation of an ellipse (k = 0.55228475)
    k = 0.5522847498
    kx, ky = rx * k, ry * k
    return (
        f'M {cx - rx:.3f} {cy:.3f} '
        f'C {cx - rx:.3f} {cy - ky:.3f} {cx - kx:.3f} {cy - ry:.3f} {cx:.3f} {cy - ry:.3f} '
        f'C {cx + kx:.3f} {cy - ry:.3f} {cx + rx:.3f} {cy - ky:.3f} {cx + rx:.3f} {cy:.3f} '
        f'C {cx + rx:.3f} {cy + ky:.3f} {cx + kx:.3f} {cy + ry:.3f} {cx:.3f} {cy + ry:.3f} '
        f'C {cx - kx:.3f} {cy + ry:.3f} {cx - rx:.3f} {cy + ky:.3f} {cx - rx:.3f} {cy:.3f} Z'
    )


def _rect_to_path_d(x, y, w, h, rx=0.0, ry=0.0):
    rx = min(max(rx, 0.0), w * 0.5)
    ry = min(max(ry, 0.0), h * 0.5)
    if rx < 1e-3 and ry < 1e-3:
        return f'M {x:.3f} {y:.3f} L {x+w:.3f} {y:.3f} L {x+w:.3f} {y+h:.3f} L {x:.3f} {y+h:.3f} Z'
    k = 0.5522847498
    kx, ky = rx * k, ry * k
    return (
        f'M {x+rx:.3f} {y:.3f} '
        f'L {x+w-rx:.3f} {y:.3f} '
        f'C {x+w-rx+kx:.3f} {y:.3f} {x+w:.3f} {y+ry-ky:.3f} {x+w:.3f} {y+ry:.3f} '
        f'L {x+w:.3f} {y+h-ry:.3f} '
        f'C {x+w:.3f} {y+h-ry+ky:.3f} {x+w-rx+kx:.3f} {y+h:.3f} {x+w-rx:.3f} {y+h:.3f} '
        f'L {x+rx:.3f} {y+h:.3f} '
        f'C {x+rx-kx:.3f} {y+h:.3f} {x:.3f} {y+h-ry+ky:.3f} {x:.3f} {y+h-ry:.3f} '
        f'L {x:.3f} {y+ry:.3f} '
        f'C {x:.3f} {y+ry-ky:.3f} {x+rx-kx:.3f} {y:.3f} {x+rx:.3f} {y:.3f} Z'
    )


def _line_to_rect_path_d(x1, y1, x2, y2, sw):
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    if L < 1e-4:
        return ''
    hw = max(sw * 0.5, 0.75)
    nx, ny = -dy / L * hw, dx / L * hw
    return (
        f'M {x1+nx:.3f} {y1+ny:.3f} L {x2+nx:.3f} {y2+ny:.3f} '
        f'L {x2-nx:.3f} {y2-ny:.3f} L {x1-nx:.3f} {y1-ny:.3f} Z'
    )


def normalize_svg_for_diffvg(svg_text: str) -> str:
    """Convert <ellipse>, <rect>, <line>, and stroked-only <circle> cleanly so pydiffvg renders 100% artifact-free!"""
    NS = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', NS)
    root = ET.fromstring(svg_text)
    if 'width' not in root.attrib:
        root.set('width', '320')
    if 'height' not in root.attrib:
        root.set('height', '320')

    def walk(parent):
        for idx, child in enumerate(list(parent)):
            tag = child.tag.split('}')[-1]
            if tag == 'ellipse':
                cx = float(child.attrib.get('cx', '0'))
                cy = float(child.attrib.get('cy', '0'))
                rx = float(child.attrib.get('rx', '0'))
                ry = float(child.attrib.get('ry', '0'))
                new_el = ET.Element(f'{{{NS}}}path')
                for k, v in child.attrib.items():
                    if k not in ('cx', 'cy', 'rx', 'ry'):
                        new_el.set(k, v)
                new_el.set('d', _ellipse_to_path_d(cx, cy, rx, ry))
                parent.remove(child)
                parent.insert(idx, new_el)
            elif tag == 'rect':
                x = float(child.attrib.get('x', '0'))
                y = float(child.attrib.get('y', '0'))
                w = float(child.attrib.get('width', '0'))
                h = float(child.attrib.get('height', '0'))
                rx_s = child.attrib.get('rx', child.attrib.get('ry', '0'))
                ry_s = child.attrib.get('ry', child.attrib.get('rx', '0'))
                rx, ry = float(rx_s), float(ry_s)
                new_el = ET.Element(f'{{{NS}}}path')
                for k, v in child.attrib.items():
                    if k not in ('x', 'y', 'width', 'height', 'rx', 'ry'):
                        new_el.set(k, v)
                new_el.set('d', _rect_to_path_d(x, y, w, h, rx, ry))
                parent.remove(child)
                parent.insert(idx, new_el)
            elif tag == 'line':
                x1 = float(child.attrib.get('x1', '0'))
                y1 = float(child.attrib.get('y1', '0'))
                x2 = float(child.attrib.get('x2', '0'))
                y2 = float(child.attrib.get('y2', '0'))
                sw = float(re.sub(r'[^0-9.]', '', child.attrib.get('stroke-width', '2')) or '2')
                col = child.attrib.get('stroke', '#333333')
                d_str = _line_to_rect_path_d(x1, y1, x2, y2, sw)
                if d_str and col.lower() != 'none':
                    new_el = ET.Element(f'{{{NS}}}path')
                    new_el.set('d', d_str)
                    new_el.set('fill', col)
                    for k in ('opacity', 'stroke-opacity', 'transform'):
                        if k in child.attrib:
                            new_el.set('opacity' if k == 'stroke-opacity' else k, child.attrib[k])
                    parent.remove(child)
                    parent.insert(idx, new_el)
                else:
                    parent.remove(child)
            elif tag == 'circle' and child.attrib.get('fill', '').lower() == 'none':
                # pydiffvg fills stroke-only circles black unless rendered cleanly as explicit closed stroked path!
                cx = float(child.attrib.get('cx', '0'))
                cy = float(child.attrib.get('cy', '0'))
                r = float(child.attrib.get('r', '0'))
                new_el = ET.Element(f'{{{NS}}}path')
                for k, v in child.attrib.items():
                    if k not in ('cx', 'cy', 'r'):
                        new_el.set(k, v)
                new_el.set('d', _ellipse_to_path_d(cx, cy, r, r))
                new_el.set('fill', 'none')
                parent.remove(child)
                parent.insert(idx, new_el)
            elif tag in ('defs', 'title', 'desc', 'text', 'style', 'filter'):
                parent.remove(child)
            else:
                if 'clip-path' in child.attrib:
                    del child.attrib['clip-path']
                # Ensure stroke-only paths without explicit fill don't default to solid black fill!
                if tag in ('path', 'polyline') and 'stroke' in child.attrib and 'fill' not in child.attrib:
                    child.set('fill', 'none')
                walk(child)

    walk(root)
    return ET.tostring(root, encoding='unicode')


def rasterize_svg_to_rgb(svg_path: Path, size: int = 320, medallion: bool = False) -> np.ndarray:
    """Rasterize any normalized Codex SVG cleanly to uint8 (size, size, 3) RGB using pydiffvg inside sandbox."""
    import torch
    diffvg_dir = '/Users/wuzhu/Documents/ChatGPT/Vector_Editing/obamify_svg_lab/research/diffvg'
    if diffvg_dir not in sys.path:
        sys.path.insert(0, diffvg_dir)
    import pydiffvg as vg
    vg.set_use_gpu(False)

    norm_xml = normalize_svg_for_diffvg(svg_path.read_text())
    with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=True) as tf:
        tf.write(norm_xml)
        tf.flush()
        _, _, shapes, groups = vg.svg_to_scene(tf.name)
    if len(shapes) == 0:
        im = np.full((size, size, 3), 255, dtype=np.uint8)
    else:
        scene = vg.RenderFunction.serialize_scene(size, size, shapes, groups)
        white = torch.ones((size, size, 4), dtype=torch.float32)
        with torch.no_grad():
            t = vg.RenderFunction.apply(size, size, 2, 2, 7, white, *scene)[..., :3].clamp(0.0, 1.0)
        im = (t.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

    if medallion:
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        cx = cy = (size - 1) * 0.5
        rad = 141.5 * (size / 320.0)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = np.clip((rad - dist) * 1.2 + 0.5, 0.0, 1.0)[..., None]
        im = (mask * im.astype(np.float32) + (1.0 - mask) * 255.0).round().clip(0, 255).astype(np.uint8)
    return im
