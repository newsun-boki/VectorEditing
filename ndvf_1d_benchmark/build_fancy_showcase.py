"""Build a self-contained 8-case Fancy SIGGRAPH Showcase HTML page.

Includes:
  - 6 brand-new 5-keyframe flat-vector showcase cases (fair 4-way comparison on sparse5_prior):
      volcano, rocket, popsicle, lotus, candle, storm_cloud
  - 2 workspace 21-frame ground-truth gems (full 5-way comparison with genuine held-out evaluation):
      castle_night (svg_076_expert), bookshelf (svg_064_expert)

Features an 8-card animated Teaser Wall at the top + full interactive native SVG slider,
synchronized multi-way GIFs, 5-timestep static strips, and two separate honest metric tables.
All images, GIFs, and live SVGs are base64/JSON inlined into a single offline HTML file.
"""
import base64
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
import torch

from model import NeuralDynamicVectorField


def load_model(root: Path, case: str, mode: str, split: str):
    p = root / 'runs' / case / f'{mode}_{split}' / 'model.pt'
    if not p.exists():
        return None
    sd = torch.load(p, map_location='cpu')
    N, K, _ = sd['base_local'].shape
    B = sd['knot_dcenter'].shape[1]
    init_pts = np.zeros((N, K, 2), dtype=np.float32)
    init_colors = np.full((N, 3), 0.5, dtype=np.float32)
    presence = np.ones((N, 5), dtype=np.float32)
    key_ts = np.linspace(0.0, 1.0, 5, dtype=np.float32)

    m = NeuralDynamicVectorField(
        init_pts=init_pts,
        init_colors=init_colors,
        presence=presence,
        key_ts=key_ts,
        kf_colors=None,
        mode=mode,
        n_knots=B,
    )
    m.load_state_dict(sd)
    m.eval()
    return m


def add_header(img_rgb: np.ndarray, title: str, header_h: int = 22) -> np.ndarray:
    H, W = img_rgb.shape[:2]
    out = np.full((H + header_h, W, 3), 248, dtype=np.uint8)
    out[header_h:] = img_rgb
    out[header_h - 1] = 222
    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    draw.text((6, 5), title, fill=(35, 35, 35))
    return np.array(pil)


def file_to_data_uri(path: Path, mime: str) -> str:
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def build_case_assets(root: Path, case: str, is_gt21: bool):
    gif_size = 160
    teaser_size = 180
    strip_size = 176
    case_dir = root / 'data' / case
    out_dir = root / 'assets_fancy' / case
    out_dir.mkdir(parents=True, exist_ok=True)

    refs_gif, refs_strip, ref_uris = [], [], []
    for i in range(21):
        bgr = cv.imread(str(case_dir / 'ref_frames' / f'frame_{i:02d}.png'))
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        sg = cv.resize(rgb, (gif_size, gif_size), interpolation=cv.INTER_AREA)
        ss = cv.resize(rgb, (strip_size, strip_size), interpolation=cv.INTER_AREA)
        refs_gif.append(sg)
        refs_strip.append(ss)
        ok, enc = cv.imencode('.png', cv.cvtColor(ss, cv.COLOR_RGB2BGR))
        assert ok
        ref_uris.append('data:image/png;base64,' + base64.b64encode(enc.tobytes()).decode('ascii'))

    if is_gt21:
        m_fixed = load_model(root, case, 'fixed_topo', 'even11')
        m_alpha = load_model(root, case, 'alpha_fade', 'even11')
        m_prior = load_model(root, case, 'ndvf', 'sparse5_prior')
        m_ours = load_model(root, case, 'ndvf', 'even11')
        teaser_model = m_ours
        panel_specs = [
            ('fixed', 'Fixed-Topo', m_fixed, 'fixed_topo_even11'),
            ('alpha', 'Alpha-Fade', m_alpha, 'alpha_fade_even11'),
            ('prior', 'Ours (5-KF+P)', m_prior, 'ndvf_sparse5_prior'),
            ('ours', 'Ours (even11)', m_ours, 'ndvf_even11'),
        ]
    else:
        m_fixed = load_model(root, case, 'fixed_topo', 'sparse5_prior')
        m_alpha = load_model(root, case, 'alpha_fade', 'sparse5_prior')
        m_prior = load_model(root, case, 'ndvf', 'sparse5_prior')
        teaser_model = m_prior
        panel_specs = [
            ('fixed', 'Fixed-Topo', m_fixed, 'fixed_topo_sparse5_prior'),
            ('alpha', 'Alpha-Fade', m_alpha, 'alpha_fade_sparse5_prior'),
            ('prior', 'Ours (5-KF+P)', m_prior, 'ndvf_sparse5_prior'),
        ]

    # 1. Solo Teaser GIF (Ours NDVF) for the 4x2 Overview Wall
    teaser_frames = []
    with torch.no_grad():
        for k in range(21):
            t = k / 20.0
            im = (teaser_model.render(t, size=teaser_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            teaser_frames.append(Image.fromarray(im).convert('P', palette=Image.ADAPTIVE, colors=96))
    t_pingpong = teaser_frames + teaser_frames[-2:0:-1]
    teaser_gif = out_dir / 'teaser_ours.gif'
    t_pingpong[0].save(teaser_gif, save_all=True, append_images=t_pingpong[1:], duration=80, loop=0, optimize=True)

    # 2. Synchronized multi-way animated GIF
    gif_frames = []
    with torch.no_grad():
        for k in range(21):
            t = k / 20.0
            ref_lbl = f'GT Ref (t={t:.2f})' if is_gt21 else (f'Input KF (t={t:.2f})' if k % 5 == 0 else f'Flow-SDF (t={t:.2f})')
            panels = [add_header(refs_gif[k], ref_lbl)]
            for _, label, mdl, _ in panel_specs:
                im = (mdl.render(t, size=gif_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
                panels.append(add_header(im, label))
            sep = np.full((panels[0].shape[0], 2, 3), 225, dtype=np.uint8)
            row_parts = []
            for pi, p in enumerate(panels):
                if pi > 0:
                    row_parts.append(sep)
                row_parts.append(p)
            gif_frames.append(Image.fromarray(np.hstack(row_parts)).convert('P', palette=Image.ADAPTIVE, colors=96))
    pingpong = gif_frames + gif_frames[-2:0:-1]
    comp_gif = out_dir / 'comparison.gif'
    pingpong[0].save(comp_gif, save_all=True, append_images=pingpong[1:], duration=85, loop=0, optimize=True)

    # 3. 5-timestep static strip (mix of input keyframes and unseen midpoints!)
    ts_show = [0.0, 0.25, 0.45, 0.75, 1.0] if is_gt21 else [0.0, 0.25, 0.50, 0.75, 1.0]
    # Also build a 6-step strip showing 3 midpoints for 5-KF cases!
    if not is_gt21:
        ts_show = [0.0, 0.15, 0.40, 0.65, 0.85, 1.0]
    rows_strip = []
    with torch.no_grad():
        strip_models = [('GT Ref' if is_gt21 else 'KF / Prior', None)] + [(lbl, mdl) for _, lbl, mdl, _ in panel_specs]
        for label, mdl in strip_models:
            row_imgs = []
            for t in ts_show:
                idx = int(round(t * 20))
                im = refs_strip[idx] if mdl is None else (mdl.render(t, size=strip_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
                is_mid = (idx % 2 == 1) if is_gt21 else (idx % 5 != 0)
                tag = f'{label} · t={t:.2f}' + ('*' if is_mid else '')
                row_imgs.append(add_header(im, tag))
            rows_strip.append(np.hstack(row_imgs))
    strip_path = out_dir / 'comparison_strip.png'
    cv.imwrite(str(strip_path), cv.cvtColor(np.vstack(rows_strip), cv.COLOR_RGB2BGR))

    # 4. Export 21 live native SVG frames
    live = {'t': [], 'ref': []}
    for key, _, _, _ in panel_specs:
        live[key] = []
    for k in range(21):
        t = k / 20.0
        live['t'].append(round(t, 4))
        live['ref'].append(ref_uris[k])
        for key, _, mdl, _ in panel_specs:
            s, n_act = mdl.export_svg(t, view_size=320)
            live[key].append({'svg': s, 'paths': n_act})

    # 5. Load metrics
    metrics = {}
    for key, _, _, rname in panel_specs:
        metrics[key] = json.loads((root / 'runs' / case / rname / 'metrics.json').read_text())

    print(f'[{case:12s}] teaser={teaser_gif.stat().st_size/1024:4.0f}KB, comp={comp_gif.stat().st_size/1024:5.0f}KB, strip={strip_path.stat().st_size/1024:4.0f}KB')
    return {
        'is_gt21': is_gt21,
        'live': live,
        'teaser_uri': file_to_data_uri(teaser_gif, 'image/gif'),
        'gif_uri': file_to_data_uri(comp_gif, 'image/gif'),
        'strip_uri': file_to_data_uri(strip_path, 'image/png'),
        'metrics': metrics,
    }


def main():
    root = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark')

    cases_5kf = [
        ('volcano', '火山喷发 · 熔岩裂隙与烟羽生成', '地貌变色 + 熔岩分支 + 烟尘火花'),
        ('rocket', '火箭升空 · 刚体起飞与尾焰云团', '大位移升空 + 火焰与尾气云生成'),
        ('popsicle', '草莓冰棍 · 融化显露木棍与滴落', '相变融化 + 遮挡显露 + 液滴汇流'),
        ('lotus', '荷花绽放 · 多层花瓣与花蕊显露', '径向多层展开 + 金色花蕊显露'),
        ('candle', '蜡烛燃尽 · 烛身消融与有机滴蜡', '实体消融 + 滴蜡流淌 + 烛焰随动'),
        ('storm_cloud', '晴转雷暴 · 日隐云暗与闪电雨滴', '太阳隐没 + 乌云变色 + 闪电雨滴'),
    ]
    cases_gt21 = [
        ('castle_night', '城堡昼夜 · 晴空晚霞到星夜亮灯 (svg_076)', '21帧真值：光照过渡 + 亮灯 + 新月'),
        ('bookshelf', '书架凌乱 · 多书本倾倒与堆叠 (svg_064)', '21帧真值：多物体刚体倾倒 + 堆叠'),
    ]

    all_cases = {}
    for cid, title, tag in cases_5kf:
        d = build_case_assets(root, cid, is_gt21=False)
        d['title'] = title
        d['tag'] = tag
        all_cases[cid] = d

    for cid, title, tag in cases_gt21:
        d = build_case_assets(root, cid, is_gt21=True)
        d['title'] = title
        d['tag'] = tag
        all_cases[cid] = d

    # Table 1: 6 New 5-KF-Only Flat-Vector Showcase Cases (strictly honest: 5-KF fidelity + ghosting + smoothness)
    rows_5kf = []
    agg5 = {k: {'tr': [], 'iou': [], 'gh': [], 'jmp': [], 'pth': []} for k in ['fixed', 'alpha', 'prior']}
    for cid, title, tag in cases_5kf:
        ms = all_cases[cid]['metrics']
        for mkey, mlabel in [
            ('fixed', 'Fixed-Topo (5-KF + Prior)'),
            ('alpha', 'Alpha Cross-Fade (5-KF + Prior)'),
            ('prior', 'Ours NDVF (5-KF + Prior)'),
        ]:
            m = ms[mkey]
            agg5[mkey]['tr'].append(m['train']['psnr'])
            agg5[mkey]['iou'].append(m['train']['fg_iou'])
            agg5[mkey]['gh'].append(m['mean_ghost_area_ratio'] * 100.0)
            agg5[mkey]['jmp'].append(m['peak_to_mean_jump_41'])
            agg5[mkey]['pth'].append(m['mean_active_paths'])
            hl = ' class="hl"' if mkey == 'prior' else ''
            rows_5kf.append(
                f"<tr{hl}><td>{cid.upper()}</td><td>{mlabel}</td>"
                f"<td>{m['train']['psnr']:.2f} dB</td>"
                f"<td>{m['train']['fg_iou']:.4f}</td>"
                f"<td>{m['mean_ghost_area_ratio']*100:.2f}% (max {m['max_ghost_area_ratio']*100:.1f}%)</td>"
                f"<td>{m['peak_to_mean_jump_41']:.2f}</td>"
                f"<td>{m['mean_active_paths']:.1f}</td></tr>"
            )
    for mkey, mlabel in [
        ('fixed', 'Fixed-Topo (5-KF + Prior)'),
        ('alpha', 'Alpha Cross-Fade (5-KF + Prior)'),
        ('prior', 'Ours NDVF (5-KF + Prior)'),
    ]:
        a = agg5[mkey]
        hl = ' class="avg-hl"' if mkey == 'prior' else ' class="avg"'
        rows_5kf.append(
            f"<tr{hl}><td><b>6-CASE AVG</b></td><td><b>{mlabel}</b></td>"
            f"<td><b>{np.mean(a['tr']):.2f} dB</b></td>"
            f"<td><b>{np.mean(a['iou']):.4f}</b></td>"
            f"<td><b>{np.mean(a['gh']):.2f}%</b></td>"
            f"<td><b>{np.mean(a['jmp']):.2f}</b></td>"
            f"<td><b>{np.mean(a['pth']):.1f}</b></td></tr>"
        )

    # Table 2: 2 Workspace 21-Frame GT Cases (genuine held-out metrics!)
    rows_gt21 = []
    for cid, title, tag in cases_gt21:
        ms = all_cases[cid]['metrics']
        for mkey, mlabel in [
            ('fixed', 'Fixed-Topo (even11)'),
            ('alpha', 'Alpha Cross-Fade (even11)'),
            ('prior', 'Ours NDVF (5-KF + Prior)'),
            ('ours', 'Ours NDVF (even11)'),
        ]:
            m = ms[mkey]
            hl = ' class="hl"' if mkey == 'prior' else (' class="hl2"' if mkey == 'ours' else '')
            rows_gt21.append(
                f"<tr{hl}><td>{cid.upper()}</td><td>{mlabel}</td>"
                f"<td>{m['train']['psnr']:.2f} dB</td>"
                f"<td>{m['heldout']['psnr']:.2f} dB</td>"
                f"<td>{m['heldout']['fg_iou']:.4f}</td>"
                f"<td>{m['mean_ghost_area_ratio']*100:.2f}% (max {m['max_ghost_area_ratio']*100:.1f}%)</td>"
                f"<td>{m['peak_to_mean_jump_41']:.2f}</td>"
                f"<td>{m['mean_active_paths']:.1f}</td></tr>"
            )

    all_meta = cases_5kf + cases_gt21
    wall_cards = []
    for i, (cid, title, tag) in enumerate(all_meta):
        c = all_cases[cid]
        m_ours = c['metrics']['ours'] if c['is_gt21'] else c['metrics']['prior']
        m_alpha = c['metrics']['alpha']
        badge = '21帧真值' if c['is_gt21'] else '仅5关键帧输入'
        wall_cards.append(
            f'<div class="wcard{" active" if i == 0 else ""}" data-case="{cid}">'
            f'<div class="wimg"><img src="{c["teaser_uri"]}" alt="{cid}"/></div>'
            f'<div class="wmeta">'
            f'<div class="wtitle">{title.split(" · ")[0]} <span class="wbadge">{badge}</span></div>'
            f'<div class="wtag">{tag}</div>'
            f'<div class="wstat">鬼影 {m_ours["mean_ghost_area_ratio"]*100:.2f}% <span class="muted">(vs Alpha {m_alpha["mean_ghost_area_ratio"]*100:.1f}%)</span> · {m_ours["mean_active_paths"]:.0f} paths</div>'
            f'</div></div>'
        )

    tab_buttons = "\n  ".join(
        f'<button class="tab{" active" if i==0 else ""}" data-case="{cid}">{title.split(" · ")[0]} <span class="subtag">{tag}</span></button>'
        for i, (cid, title, tag) in enumerate(all_meta)
    )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Fancy 强拓扑连续矢量形变展示画廊（8 新案例 · 全自动零类别规则）</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1320px; margin: 20px auto; padding: 0 20px 40px; color: #1f2328; background: #f8fafc; }}
  h1 {{ font-size: 22px; margin-bottom: 5px; letter-spacing: -0.2px; }}
  .sub {{ color: #475569; font-size: 13.5px; margin-bottom: 16px; line-height: 1.5; }}
  .wall {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 18px; }}
  @media (max-width: 980px) {{ .wall {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .wcard {{ background: #fff; border: 2px solid #e2e8f0; border-radius: 12px; overflow: hidden; cursor: pointer; transition: all 0.15s ease; }}
  .wcard:hover {{ border-color: #94a3b8; transform: translateY(-2px); box-shadow: 0 6px 16px rgba(15,23,42,0.06); }}
  .wcard.active {{ border-color: #0f172a; box-shadow: 0 6px 20px rgba(15,23,42,0.12); }}
  .wimg {{ aspect-ratio: 1 / 1; background: #fff; display: flex; align-items: center; justify-content: center; border-bottom: 1px solid #f1f5f9; padding: 6px; }}
  .wimg img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .wmeta {{ padding: 9px 11px; }}
  .wtitle {{ font-size: 13.5px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; gap: 4px; }}
  .wbadge {{ font-size: 10.5px; font-weight: 600; padding: 2px 6px; border-radius: 999px; background: #eff6ff; color: #1d4ed8; }}
  .wtag {{ font-size: 11.5px; color: #64748b; margin-top: 2px; }}
  .wstat {{ font-size: 11px; color: #059669; font-weight: 600; margin-top: 5px; }}
  .wstat .muted {{ color: #64748b; font-weight: 400; }}
  .tabs {{ display: flex; gap: 7px; margin-bottom: 14px; flex-wrap: wrap; }}
  .tab {{ padding: 7px 12px; border: 1px solid #cbd5e1; border-radius: 8px; background: #fff; cursor: pointer; font-size: 13px; font-weight: 600; display: flex; flex-direction: column; align-items: flex-start; gap: 2px; }}
  .tab .subtag {{ font-size: 11px; font-weight: 400; color: #64748b; }}
  .tab.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .tab.active .subtag {{ color: #cbd5e1; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }}
  .grid5 {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; }}
  @media (max-width: 960px) {{ .grid4, .grid5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .panel {{ border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; background: #fff; }}
  .panel.ours {{ border-color: #10b981; box-shadow: 0 0 0 1px #10b98133; }}
  .panel-hdr {{ background: #f8fafc; border-bottom: 1px solid #e2e8f0; padding: 6px 9px; font-size: 12px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
  .panel.ours .panel-hdr {{ background: #ecfdf5; color: #065f46; }}
  .panel-hdr span.badge {{ font-weight: 400; color: #64748b; font-size: 11px; }}
  .stage {{ aspect-ratio: 1 / 1; width: 100%; display: flex; align-items: center; justify-content: center; background: #fff; }}
  .stage svg, .stage img {{ width: 100%; height: 100%; display: block; object-fit: contain; }}
  .bar {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 12px; }}
  input[type=range] {{ flex: 1; min-width: 220px; }}
  button {{ padding: 6px 13px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #f1f5f9; }}
  button.primary {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th, td {{ padding: 6px 9px; border-bottom: 1px solid #eaecef; text-align: right; }}
  th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  tr.hl {{ background: #f0fdf4; }}
  tr.hl2 {{ background: #f8fafc; }}
  tr.avg {{ background: #f8fafc; border-top: 2px solid #cbd5e1; }}
  tr.avg-hl {{ background: #dcfce7; }}
  .img-full {{ width: 100%; border-radius: 6px; border: 1px solid #e2e8f0; display: block; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; background: #eef2ff; color: #3730a3; margin-left: 6px; }}
  .pill.mid {{ background: #fff7ed; color: #9a3412; }}
  .note {{ font-size: 12px; color: #64748b; margin-top: 6px; }}
</style>
</head>
<body>
<h1>强拓扑连续矢量形变展示画廊（8 组新案例 · 全自动零类别规则）</h1>
<div class="sub">
  前 6 组为全新设计的强拓扑扁平矢量序列（仅输入 5 个独立关键帧，自动生成 Flow-SDF 中间态先验并由统一神经动态矢量场联合优化，无任何类别专属规则）；后 2 组为工作区中含完整 21 帧真值的复杂场景（含严格留出帧泛化评测）。点击上方任意动画卡片即可进入下方逐帧交互原生 SVG 对照。
</div>

<div class="wall">
  {"".join(wall_cards)}
</div>

<div class="tabs">
  {tab_buttons}
</div>

<div class="card" id="inspectorCard">
  <div style="font-weight:600;margin-bottom:10px;">
    <span id="caseTitle">-</span> · 进度 t = <span id="tVal">0.00</span>
    <span id="splitTag" class="pill">输入关键帧</span>
  </div>
  <div id="liveGrid" class="grid4">
    <div class="panel"><div class="panel-hdr"><span id="refHdr">Input KF / Prior</span><span class="badge">参考状态</span></div><div class="stage"><img id="stRef" alt="ref"/></div></div>
    <div class="panel"><div class="panel-hdr"><span>Fixed-Topo</span><span class="badge" id="cntFixed">-</span></div><div class="stage" id="stFixed"></div></div>
    <div class="panel"><div class="panel-hdr"><span>Alpha Cross-Fade</span><span class="badge" id="cntAlpha">-</span></div><div class="stage" id="stAlpha"></div></div>
    <div class="panel ours"><div class="panel-hdr"><span>Ours NDVF (5-KF+Prior)</span><span class="badge" id="cntPrior">-</span></div><div class="stage" id="stPrior"></div></div>
    <div class="panel ours" id="panelOurs"><div class="panel-hdr"><span>Ours NDVF (even11)</span><span class="badge" id="cntOurs">-</span></div><div class="stage" id="stOurs"></div></div>
  </div>
  <div class="bar">
    <button id="playBtn" class="primary">播放 / 暂停</button>
    <input type="range" id="slider" min="0" max="20" value="0"/>
    <button id="dlPriorBtn">导出当前帧 Ours (5-KF+Prior) SVG</button>
    <button id="dlOursBtn" style="display:none;">导出当前帧 Ours (even11) SVG</button>
  </div>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">多路同步连续动图对照</div>
  <img id="gifImg" class="img-full" alt="animated comparison"/>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">关键时刻与中间插值态静态对比（带 * 为非输入关键帧的插值/留出中间态）</div>
  <img id="stripImg" class="img-full" alt="comparison strip"/>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:4px;">表 1：6 组全新 5 关键帧扁平矢量案例定量对比（全部使用相同的 5-KF + Flow-SDF Prior 监督）</div>
  <div class="note">注：这 6 组案例原始输入仅有 5 个关键帧，没有独立的 16 帧真实中间态，因此本表仅严格汇报 5 关键帧重建保真度、全轨迹半透明鬼影面积占比、41 步时序跳变峰均比与平均活跃路径数。</div>
  <table>
    <thead>
      <tr>
        <th>案例</th><th>方法</th><th>5 关键帧 PSNR ↑</th><th>5 关键帧前景 IoU ↑</th><th>半透明鬼影占比 ↓</th><th>41 步跳变峰均比 ↓</th><th>平均活跃路径</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_5kf)}
    </tbody>
  </table>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:4px;">表 2：2 组完整 21 帧真值案例定量对比（含独立 16 帧 / 10 帧留出泛化评测）</div>
  <table>
    <thead>
      <tr>
        <th>案例</th><th>方法</th><th>训练帧 PSNR ↑</th><th>未见帧 PSNR ↑</th><th>未见帧前景 IoU ↑</th><th>半透明鬼影占比 ↓</th><th>41 步跳变峰均比 ↓</th><th>平均活跃路径</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_gt21)}
    </tbody>
  </table>
</div>

<script>
const DATA = {json.dumps(all_cases)};
let curCase = 'volcano';
let timer = null, dir = 1;
const slider = document.getElementById('slider');
const tVal = document.getElementById('tVal');
const splitTag = document.getElementById('splitTag');
const caseTitle = document.getElementById('caseTitle');
const gifImg = document.getElementById('gifImg');
const stripImg = document.getElementById('stripImg');
const liveGrid = document.getElementById('liveGrid');
const panelOurs = document.getElementById('panelOurs');
const dlOursBtn = document.getElementById('dlOursBtn');
const refHdr = document.getElementById('refHdr');

function renderFrame(idx) {{
  const C = DATA[curCase];
  const L = C.live;
  const t = L.t[idx];
  tVal.textContent = t.toFixed(2);
  if (C.is_gt21) {{
    const unseen = (idx % 2 === 1);
    splitTag.textContent = unseen ? '未见留出真值帧' : 'even11 训练帧';
    splitTag.className = unseen ? 'pill mid' : 'pill';
    refHdr.textContent = '21帧真实参考';
  }} else {{
    const isKf = (idx % 5 === 0);
    splitTag.textContent = isKf ? '输入关键帧 (5-KF)' : '自动插值中间态';
    splitTag.className = isKf ? 'pill' : 'pill mid';
    refHdr.textContent = isKf ? '输入关键帧' : 'Flow-SDF 先验';
  }}
  document.getElementById('stRef').src = L.ref[idx];
  document.getElementById('stFixed').innerHTML = L.fixed[idx].svg;
  document.getElementById('stAlpha').innerHTML = L.alpha[idx].svg;
  document.getElementById('stPrior').innerHTML = L.prior[idx].svg;
  document.getElementById('cntFixed').textContent = L.fixed[idx].paths + ' paths';
  document.getElementById('cntAlpha').textContent = L.alpha[idx].paths + ' paths';
  document.getElementById('cntPrior').textContent = L.prior[idx].paths + ' paths';
  if (C.is_gt21) {{
    document.getElementById('stOurs').innerHTML = L.ours[idx].svg;
    document.getElementById('cntOurs').textContent = L.ours[idx].paths + ' paths';
  }}
}}

function switchCase(cid, scrollToInspector=false) {{
  curCase = cid;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.case === cid));
  document.querySelectorAll('.wcard').forEach(b => b.classList.toggle('active', b.dataset.case === cid));
  const C = DATA[curCase];
  caseTitle.textContent = C.title;
  gifImg.src = C.gif_uri;
  stripImg.src = C.strip_uri;
  liveGrid.className = C.is_gt21 ? 'grid5' : 'grid4';
  panelOurs.style.display = C.is_gt21 ? '' : 'none';
  dlOursBtn.style.display = C.is_gt21 ? '' : 'none';
  renderFrame(parseInt(slider.value, 10));
  if (scrollToInspector) {{
    document.getElementById('inspectorCard').scrollIntoView({{behavior: 'smooth', block: 'start'}});
  }}
}}

document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case, false)));
document.querySelectorAll('.wcard').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case, true)));
slider.addEventListener('input', () => renderFrame(parseInt(slider.value, 10)));
document.getElementById('playBtn').addEventListener('click', () => {{
  if (timer) {{ clearInterval(timer); timer = null; return; }}
  timer = setInterval(() => {{
    let v = parseInt(slider.value, 10) + dir;
    if (v >= 20) {{ v = 20; dir = -1; }}
    if (v <= 0) {{ v = 0; dir = 1; }}
    slider.value = v;
    renderFrame(v);
  }}, 130);
}});

function downloadSvg(which) {{
  const idx = parseInt(slider.value, 10);
  const L = DATA[curCase].live;
  const blob = new Blob([L[which][idx].svg], {{type: 'image/svg+xml'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${{curCase}}_${{which}}_t${{Math.round(L.t[idx]*100).toString().padStart(3,'0')}}.svg`;
  a.click();
}}
document.getElementById('dlPriorBtn').addEventListener('click', () => downloadSvg('prior'));
document.getElementById('dlOursBtn').addEventListener('click', () => downloadSvg('ours'));

switchCase('volcano', false);
</script>
</body>
</html>
"""
    out_html = root / 'fancy_showcase.html'
    out_html.write_text(html)
    print(f'Saved 8-case fancy showcase {out_html} ({out_html.stat().st_size / (1024*1024):.2f} MB)')
    print('\n=== 6 NEW 5-KF FANCY CASES AVG ===')
    for mkey, mlabel in [('fixed', 'Fixed-Topo'), ('alpha', 'Alpha-Fade'), ('prior', 'Ours NDVF')]:
        a = agg5[mkey]
        print(f"  {mlabel:14s}: 5-KF PSNR={np.mean(a['tr']):5.2f}dB, IoU={np.mean(a['iou']):.4f}, "
              f"Ghost={np.mean(a['gh']):5.2f}%, Jump={np.mean(a['jmp']):.2f}, Paths={np.mean(a['pth']):.1f}")


if __name__ == '__main__':
    main()
