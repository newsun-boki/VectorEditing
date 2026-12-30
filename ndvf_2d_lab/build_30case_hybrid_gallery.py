"""Build the self-contained 30-Case 60 FPS Interactive 2D Hybrid Gallery (`hybrid_30case_gallery.html`).

Unifies ALL 30 2D multi-attribute cases:
  - 10 Diffusion-Generated Raster Anchor Cases (potion, cottage, hourglass, coffee_mug, aquarium,
    rocket_sky, bonsai, lighthouse, campfire, volcano_time)
  - 20 Independent Codex-Generated Native SVG Anchor Cases (thermometer, battery_charge, wine_glass,
    fish_tank_rect, hot_air_balloon, sailboat_sea, submarine_dive, ferris_wheel, windmill_hill,
    clock_tower, sunflower_grow, cactus_bloom, ice_cream_melt, candle_wax, teapot_pour,
    traffic_light, snow_globe, magic_book, desk_lamp, ufo_abduction)

Compares Pure Bottom-Up O(D*B) NDVF vs Agent Macro-Only vs Ours Full Hybrid across all 30 cases
with live 60 FPS pure-JS native SVG evaluation, synchronized comparison GIFs, and aggregate tables.
"""
import base64
import json
import math
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
import torch

from build_2d_showcase import load_model_2d, export_compact_js_model, file_to_data_uri, img_to_uri
from build_agentic_showcase import add_hdr
from build_10case_hybrid_gallery import CASE_SPECS as DIFFUSION_10, load_hybrid_model, export_hybrid_js, compute_horiz_jump
from codex_20_specs import CODEX_20_CASES

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')

ALL_30_SPECS = [
    (*item, 'diffusion') for item in DIFFUSION_10
] + [
    (s['id'], s['zh'], s['en'], s['u_lbl'], s['v_lbl'], s['law_tag'], s['h_v'], s['v_u'], 'codex_svg')
    for s in CODEX_20_CASES
]


def render_pair_gif_compact(m_bu, m_hyb, out_path: Path, traj_fn, size: int = 148, n_steps: int = 21):
    frames = []
    with torch.no_grad():
        for k in range(n_steps):
            s = k / max(n_steps - 1, 1)
            u, v = traj_fn(s)
            i1 = (m_bu.render(u, v, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            i2 = (m_hyb.render(u, v, size=size, samples=2, seed=7, include_residual=True)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            p1 = add_hdr(i1, f'Bottom-Up ({u:.2f},{v:.2f})')
            p2 = add_hdr(i2, f'Ours Hybrid ({u:.2f},{v:.2f})')
            sep = np.full((p1.shape[0], 3, 3), 220, dtype=np.uint8)
            frames.append(Image.fromarray(np.hstack([p1, sep, p2])).convert('P', palette=Image.ADAPTIVE, colors=68))
    pp = frames + frames[-2:0:-1]
    pp[0].save(out_path, save_all=True, append_images=pp[1:], duration=72, loop=0, optimize=True)


def render_teaser_gif_compact(m_hyb, out_path: Path, size: int = 120, n_steps: int = 20):
    frames = []
    with torch.no_grad():
        for k in range(n_steps):
            ang = 2.0 * math.pi * k / n_steps
            u = 0.50 + 0.48 * math.sin(ang)
            v = 0.50 - 0.48 * math.cos(ang)
            im = (m_hyb.render(u, v, size=size, samples=2, seed=7, include_residual=True)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            frames.append(Image.fromarray(im).convert('P', palette=Image.ADAPTIVE, colors=60))
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=85, loop=0, optimize=True)


def load_jpg_uri(path: Path, max_w: int = 440, quality: int = 86) -> str:
    bgr = cv.imread(str(path))
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv.resize(bgr, (max_w, int(round(h * max_w / w))), interpolation=cv.INTER_AREA)
    ok, enc = cv.imencode('.jpg', bgr, [int(cv.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return 'data:image/jpeg;base64,' + base64.b64encode(enc.tobytes()).decode('ascii')


def main():
    torch.set_num_threads(4)
    cases_data = {}
    teaser_cards = []
    table_rows = []
    summary_records = []

    keys = ['bu_psnr', 'bu_ghost', 'bu_paths', 'bu_jump', 'hy_macro', 'hy_psnr', 'hy_gain', 'hy_ghost', 'hy_paths', 'hy_jump']
    agg_all = {k: [] for k in keys}
    agg_dif = {k: [] for k in keys}
    agg_cdx = {k: [] for k in keys}

    for idx, (cid, zh, en, u_lbl, v_lbl, law_tag, h_v, v_u, src_kind) in enumerate(ALL_30_SPECS):
        odir = ROOT / 'assets_30case' / cid
        odir.mkdir(parents=True, exist_ok=True)

        m_bu = load_model_2d(cid, 'additive_only', 'grid9')
        m_hyb = load_hybrid_model(cid)

        t_gif = odir / 'teaser_orbit.gif'
        h_gif = odir / 'horiz_pair.gif'
        v_gif = odir / 'vert_pair.gif'
        render_teaser_gif_compact(m_hyb, t_gif, size=120, n_steps=20)
        render_pair_gif_compact(m_bu, m_hyb, h_gif, lambda s, vv=h_v: (s, vv), size=148, n_steps=21)
        render_pair_gif_compact(m_bu, m_hyb, v_gif, lambda s, uu=v_u: (uu, s), size=148, n_steps=21)

        met_bu = json.loads((ROOT / 'runs' / cid / 'additive_only_grid9' / 'metrics.json').read_text())
        met_hy = json.loads((ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'metrics.json').read_text())
        bu_jump = compute_horiz_jump(m_bu, is_hybrid=False)
        hy_jump = float(met_hy['horiz_21_peak_to_mean_jump'])

        gt_dir = ROOT / 'data' / cid / 'gt_3x3'
        corners = [
            img_to_uri(cv.cvtColor(cv.imread(str(gt_dir / f'cell_{r}_{c}.png')), cv.COLOR_BGR2RGB), size=84)
            for r, c in [(0, 0), (0, 2), (2, 0), (2, 2)]
        ]

        t_uri = file_to_data_uri(t_gif, 'image/gif')
        cases_data[cid] = {
            'zh': zh, 'en': en, 'title': f'{zh} ({en})', 'law_tag': law_tag, 'src': src_kind,
            'u_lbl': u_lbl, 'v_lbl': v_lbl, 'h_v': h_v, 'v_u': v_u,
            'n_anchors': met_hy['n_anchors'],
            'corners': corners,
            'h_gif': file_to_data_uri(h_gif, 'image/gif'),
            'v_gif': file_to_data_uri(v_gif, 'image/gif'),
            'g5_bu': load_jpg_uri(ROOT / 'runs' / cid / 'additive_only_grid9' / 'pred_grid_5x5.png'),
            'g5_macro': load_jpg_uri(ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'macro_only_5x5.png'),
            'g5_hybrid': load_jpg_uri(ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'pred_grid_5x5.png'),
            'm_bu': export_compact_js_model(m_bu),
            'm_hy': export_hybrid_js(m_hyb),
        }

        vals = {
            'bu_psnr': float(met_bu['observed']['psnr']),
            'bu_ghost': float(met_bu['mean_ghost_area_ratio']) * 100.0,
            'bu_paths': float(met_bu['mean_active_paths']),
            'bu_jump': bu_jump,
            'hy_macro': float(met_hy['macro_only_all_obs_psnr']),
            'hy_psnr': float(met_hy['hybrid_all_obs_psnr']),
            'hy_gain': float(met_hy['residual_gain_db']),
            'hy_ghost': float(met_hy['mean_ghost_area_ratio']) * 100.0,
            'hy_paths': float(met_hy['mean_active_paths']),
            'hy_jump': hy_jump,
        }
        summary_records.append({'idx': idx + 1, 'id': cid, 'zh': zh, 'en': en, 'src': src_kind, 'law': law_tag, **vals})
        for k, v in vals.items():
            agg_all[k].append(v)
            (agg_dif if src_kind == 'diffusion' else agg_cdx)[k].append(v)

        src_badge = '<span class="sbadge dif">Diffusion</span>' if src_kind == 'diffusion' else '<span class="sbadge cdx">Codex SVG</span>'
        active_cls = ' active' if idx == 0 else ''
        teaser_cards.append(
            f'<div class="tcard{active_cls}" data-case="{cid}" data-src="{src_kind}">'
            f'<img src="{t_uri}" alt="{zh}"/>'
            f'<div class="tmeta"><div class="ttitle">{idx+1}. {zh} {src_badge}</div>'
            f'<div class="tlaw">{law_tag}</div>'
            f'<div class="tstat"><b>{vals["hy_psnr"]:.1f} dB</b> (+{vals["hy_gain"]:.1f}) · {vals["hy_paths"]:.0f}p · G={vals["hy_ghost"]:.2f}%</div></div>'
            f'</div>'
        )
        table_rows.append(
            f'<tr class="row-case" data-case="{cid}" data-src="{src_kind}">'
            f'<td><b>{idx+1}. {zh}</b> {src_badge}</td>'
            f'<td><span class="tag">{law_tag}</span></td>'
            f'<td>{vals["bu_psnr"]:.2f} dB</td>'
            f'<td>{vals["hy_macro"]:.2f} dB</td>'
            f'<td class="win"><b>{vals["hy_psnr"]:.2f} dB</b> <span class="gain">(+{vals["hy_gain"]:.2f})</span></td>'
            f'<td>{vals["bu_ghost"]:.2f}% → <b>{vals["hy_ghost"]:.2f}%</b></td>'
            f'<td>{vals["bu_paths"]:.0f} → <b>{vals["hy_paths"]:.0f}</b></td>'
            f'<td>{vals["bu_jump"]:.2f} → <b>{vals["hy_jump"]:.2f}</b></td>'
            f'</tr>'
        )
        print(f'[{idx+1:2d}/30 {cid:16s} {src_kind:9s}] BU={vals["bu_psnr"]:.2f}dB ({vals["bu_paths"]:.0f}p, G={vals["bu_ghost"]:.2f}%) | '
              f'Macro={vals["hy_macro"]:.2f} -> Hyb={vals["hy_psnr"]:.2f}dB (+{vals["hy_gain"]:.2f}, {vals["hy_paths"]:.0f}p, G={vals["hy_ghost"]:.2f}%)', flush=True)

    def fmt_agg_row(title, ag, cls='sub-row'):
        return (
            f'<tr class="{cls}"><td colspan="2"><b>{title}</b></td>'
            f'<td><b>{np.mean(ag["bu_psnr"]):.2f} dB</b></td>'
            f'<td><b>{np.mean(ag["hy_macro"]):.2f} dB</b></td>'
            f'<td class="win"><b>{np.mean(ag["hy_psnr"]):.2f} dB (+{np.mean(ag["hy_gain"]):.2f} dB)</b></td>'
            f'<td>{np.mean(ag["bu_ghost"]):.2f}% → <b>{np.mean(ag["hy_ghost"]):.2f}%</b> ({np.mean(ag["bu_ghost"])/max(np.mean(ag["hy_ghost"]),1e-4):.2f}×↓)</td>'
            f'<td>{np.mean(ag["bu_paths"]):.1f} → <b>{np.mean(ag["hy_paths"]):.1f}</b> ({np.mean(ag["bu_paths"])/max(np.mean(ag["hy_paths"]),1):.2f}×↓)</td>'
            f'<td>{np.mean(ag["bu_jump"]):.2f} → <b>{np.mean(ag["hy_jump"]):.2f}</b></td></tr>'
        )

    agg_rows_html = (
        fmt_agg_row('Diffusion 10 案例均值', agg_dif, 'sub-row') +
        fmt_agg_row('Codex 独立 SVG 20 案例均值', agg_cdx, 'sub-row') +
        fmt_agg_row('全部 30 案例全局平均 (30-Case Global Mean)', agg_all, 'mean-row')
    )

    # Save exact JSON summary for Experiment Report & paper tables!
    (ROOT / 'benchmark_30case_summary.json').write_text(json.dumps({
        'n_total': 30, 'n_diffusion': 10, 'n_codex_svg': 20,
        'mean_all': {k: round(float(np.mean(v)), 3) for k, v in agg_all.items()},
        'mean_diffusion10': {k: round(float(np.mean(v)), 3) for k, v in agg_dif.items()},
        'mean_codex20': {k: round(float(np.mean(v)), 3) for k, v in agg_cdx.items()},
        'cases': summary_records,
    }, ensure_ascii=False, indent=2))

    # Reuse exact verified JS evaluator from build_10case_hybrid_gallery.py!
    ref_js = (ROOT / 'build_10case_hybrid_gallery.py').read_text()
    js_core = ref_js.split('<script>\nconst DATA = {json.dumps(cases_data)};\n')[1].split('let curCase =')[0]
    js_core = js_core.replace('{{', '{').replace('}}', '}')

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>30 案例全景展厅（10 扩散 + 20 Codex 独立 SVG）· 60 FPS Hybrid 交互工作台</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1460px; margin: 16px auto; padding: 0 18px 48px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 13px; margin-bottom: 14px; line-height: 1.55; }}
  .kpi-bar {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }}
  @media (max-width: 820px) {{ .kpi-bar {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 14px; }}
  .kpi .kv {{ font-size: 20px; font-weight: 800; color: #065f46; }}
  .kpi .kl {{ font-size: 11.5px; color: #64748b; margin-top: 2px; }}
  .filters {{ display: flex; gap: 8px; margin-bottom: 12px; align-items: center; flex-wrap: wrap; }}
  .fbtn {{ padding: 6px 12px; border: 1.5px solid #cbd5e1; border-radius: 999px; background: #fff; cursor: pointer; font-size: 12px; font-weight: 700; }}
  .fbtn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .teaser-grid {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 9px; margin-bottom: 16px; }}
  @media (max-width: 1120px) {{ .teaser-grid {{ grid-template-columns: repeat(3, 1fr); }} }}
  .tcard {{ background: #fff; border: 2px solid #e2e8f0; border-radius: 10px; overflow: hidden; cursor: pointer; transition: transform .12s, border-color .12s; }}
  .tcard:hover {{ transform: translateY(-2px); border-color: #94a3b8; }}
  .tcard.active {{ border-color: #059669; box-shadow: 0 4px 16px rgba(5,150,105,0.2); }}
  .tcard.hidden {{ display: none; }}
  .tcard img {{ width: 100%; aspect-ratio: 1/1; display: block; background: #fff; }}
  .tmeta {{ padding: 6px 8px; border-top: 1px solid #f1f5f9; }}
  .ttitle {{ font-size: 12px; font-weight: 700; color: #0f172a; display: flex; justify-content: space-between; align-items: center; gap: 4px; }}
  .tlaw {{ font-size: 10px; color: #0369a1; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .tstat {{ font-size: 10.5px; color: #475569; margin-top: 2px; }}
  .sbadge {{ font-size: 9.5px; padding: 1px 5px; border-radius: 4px; font-weight: 600; }}
  .sbadge.dif {{ background: #fef3c7; color: #92400e; }}
  .sbadge.cdx {{ background: #e0e7ff; color: #3730a3; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }}
  .wb {{ display: grid; grid-template-columns: 296px 1fr 1fr; gap: 16px; align-items: start; }}
  @media (max-width: 960px) {{ .wb {{ grid-template-columns: 1fr; }} }}
  .pad-box {{ width: 280px; height: 280px; border: 2px solid #0f172a; border-radius: 10px; cursor: crosshair; user-select: none; touch-action: none; overflow: hidden; }}
  #padCanvas {{ width: 100%; height: 100%; display: block; }}
  .btn-row {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }}
  button {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; font-size: 12px; font-weight: 600; }}
  button:hover {{ background: #f1f5f9; }}
  button.primary {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  button.on {{ background: #059669; color: #fff; border-color: #059669; }}
  .panel {{ border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; background: #fff; }}
  .panel.ours {{ border: 2px solid #10b981; box-shadow: 0 4px 18px rgba(16,185,129,0.12); }}
  .phdr {{ background: #f8fafc; border-bottom: 1px solid #e2e8f0; padding: 8px 12px; font-size: 12.5px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; }}
  .panel.ours .phdr {{ background: #ecfdf5; color: #065f46; }}
  .badge {{ font-weight: 500; color: #64748b; font-size: 11.5px; }}
  .stage {{ aspect-ratio: 1 / 1; width: 100%; background: #fff; display: flex; align-items: center; justify-content: center; }}
  .stage svg {{ width: 100%; height: 100%; display: block; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .three-col {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; }}
  @media (max-width: 900px) {{ .two-col, .three-col {{ grid-template-columns: 1fr; }} }}
  .img-full {{ width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.8px; margin-top: 8px; }}
  th, td {{ padding: 6px 8px; border-bottom: 1px solid #eaecef; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  tr.row-case {{ cursor: pointer; }}
  tr.row-case:hover {{ background: #f1f5f9; }}
  tr.sub-row {{ background: #f0f9ff; }}
  tr.mean-row {{ background: #dcfce7; font-size: 12.2px; }}
  td.win {{ color: #065f46; }}
  .gain {{ color: #059669; font-size: 11px; }}
  .tag {{ display: inline-block; padding: 2px 6px; border-radius: 5px; background: #f0f9ff; color: #0369a1; font-size: 10.5px; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #eff6ff; color: #1d4ed8; margin-left: 6px; }}
  .note {{ font-size: 12px; color: #64748b; margin-top: 6px; line-height: 1.5; }}
</style>
</head>
<body>
<h1>30 案例全景展厅：10 扩散先验 + 20 Codex 独立 SVG（Hybrid 60 FPS 实时交互）</h1>
<div class="sub">
  同一套 <b>5 类通用可微矢量运动律 + 64 图元 O(D·B) DiffVG 高频残差网络</b> 横跨 <b>30 个 2D 双属性案例</b>（10 个扩散模型光栅锚点案例 + 20 个由本机 Codex CLI 基于中心参考图独立生成的原生 SVG 锚点案例，共计 180 份独立 Codex SVG）。点击下方任意卡片即可在 60 FPS 原生 SVG 交互工作台实时对比。
</div>

<div class="kpi-bar">
  <div class="kpi"><div class="kv">{np.mean(agg_all['hy_psnr']):.2f} dB</div><div class="kl">30 案例 Hybrid 平均 PSNR（纯宏观 {np.mean(agg_all['hy_macro']):.2f} → 高频残差 +{np.mean(agg_all['hy_gain']):.2f} dB）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg_all['hy_ghost']):.2f}%</div><div class="kl">30 案例平均半透明鬼影（较纯底向上 {np.mean(agg_all['bu_ghost']):.2f}% 降低 {np.mean(agg_all['bu_ghost'])/max(np.mean(agg_all['hy_ghost']),1e-4):.2f}×）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg_all['hy_paths']):.1f} paths</div><div class="kl">平均活跃矢量路径（较纯底向上 {np.mean(agg_all['bu_paths']):.1f} 精简 {np.mean(agg_all['bu_paths'])/max(np.mean(agg_all['hy_paths']),1):.2f}×）</div></div>
  <div class="kpi"><div class="kv">30 Cases</div><div class="kl">10 扩散案例 + 20 Codex 独立 SVG 案例（含旋转/排空/大位移/生长）</div></div>
</div>

<div class="filters">
  <button class="fbtn active" data-filter="all">全部 30 案例</button>
  <button class="fbtn" data-filter="codex_svg">仅看新增 20 Codex SVG 案例</button>
  <button class="fbtn" data-filter="diffusion">仅看首批 10 Diffusion 案例</button>
</div>

<div class="teaser-grid">{"".join(teaser_cards)}</div>

<div class="card" id="workbench">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
    <div style="font-weight:700;font-size:16px;">
      <span id="caseTitle">-</span>
      <span class="tag" id="lawTag" style="margin-left:8px;">-</span>
      <span class="pill" id="coordPill">u = 0.50, v = 0.50</span>
    </div>
    <div class="btn-row" style="margin:0;">
      <button id="toggleResBtn" class="on">Hybrid 显示：宏观骨架 + DiffVG 高频残差（点击切换仅看骨架）</button>
      <button id="dlHybridBtn" class="primary">导出当前 (u,v) SVG</button>
    </div>
  </div>
  <div class="wb">
    <div>
      <div class="note" style="margin:0 0 4px;font-weight:600;color:#334155;" id="uLbl">-</div>
      <div class="pad-box"><canvas id="padCanvas" width="280" height="280"></canvas></div>
      <div class="note" style="margin:4px 0 0;font-weight:600;color:#334155;" id="vLbl">-</div>
      <div class="btn-row">
        <button id="btnHoriz" class="primary">连续扫 u</button>
        <button id="btnVert">连续扫 v</button>
        <button id="btnDiag">对角联变</button>
        <button id="btnOrbit">环形漫游</button>
        <button id="btnStop">停止</button>
      </div>
    </div>
    <div class="panel"><div class="phdr"><span>Pure Bottom-Up O(D·B) NDVF</span><span class="badge" id="cntBu">-</span></div><div class="stage" id="stBu"></div></div>
    <div class="panel ours"><div class="phdr"><span id="hdrHy">Ours Hybrid (Agent 宏观骨架 + DiffVG 高频残差)</span><span class="badge" id="cntHy">-</span></div><div class="stage" id="stHy"></div></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">21 帧同步连续动画对照（左：横向主轴 u · 右：纵向主轴 v）</div>
  <div class="two-col">
    <div><div class="note" style="margin-bottom:5px;" id="hGifTitle">-</div><img id="hGif" class="img-full" alt="h"/></div>
    <div><div class="note" style="margin-bottom:5px;" id="vGifTitle">-</div><img id="vGif" class="img-full" alt="v"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">5×5 全空间分解对比：纯底向上 vs 仅 Agent 宏观骨架 vs 完整 Hybrid</div>
  <div class="three-col">
    <div><div class="note" style="margin-bottom:5px;"><b>Pure Bottom-Up O(D·B) NDVF</b></div><img id="g5Bu" class="img-full" alt="bu"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>仅 Agent 宏观运动骨架</b></div><img id="g5Macro" class="img-full" alt="mac"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>Ours 完整 Hybrid</b></div><img id="g5Hybrid" class="img-full" alt="hyb"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:6px;">30 案例完整定量评测表（点击任意行切换上方交互案例）</div>
  <table>
    <thead>
      <tr>
        <th>案例（锚点来源）</th><th>核心宏观运动律</th><th>Bottom-Up PSNR</th><th>仅宏观 PSNR</th>
        <th>Ours Hybrid PSNR (+高频)</th><th>鬼影面积比 ↓</th><th>活跃路径数 ↓</th><th>21步跳变 ↓</th>
      </tr>
    </thead>
    <tbody>{"".join(table_rows)}{agg_rows_html}</tbody>
  </table>
</div>

<script>
const DATA = {json.dumps(cases_data)};
{js_core}
let curCase = 'thermometer', curU = 0.5, curV = 0.5, showRes = true, animId = null, animT = 0, lastHybridSvg = '';
const padCanvas = document.getElementById('padCanvas'), ctx = padCanvas.getContext('2d'), cImgs = {{}};
function loadCorners(cid, cb) {{
  if (cImgs[cid]) {{ cb(); return; }}
  let left = 4; const arr = [];
  DATA[cid].corners.forEach((src, i) => {{ const im = new Image(); im.onload = () => {{ if (--left===0) cb(); }}; im.src = src; arr[i] = im; }});
  cImgs[cid] = arr;
}}
function drawPad() {{
  const W = 280, pad = 22, inner = W - 2*pad;
  ctx.clearRect(0,0,W,W); ctx.fillStyle='#f8fafc'; ctx.fillRect(0,0,W,W);
  ctx.strokeStyle='#cbd5e1'; ctx.lineWidth=1;
  for (let i=0;i<=4;i++) {{ const p=pad+inner*i/4; ctx.beginPath(); ctx.moveTo(p,pad); ctx.lineTo(p,pad+inner); ctx.stroke(); ctx.beginPath(); ctx.moveTo(pad,p); ctx.lineTo(pad+inner,p); ctx.stroke(); }}
  const ims = cImgs[curCase];
  if (ims) {{
    const th=36, pos=[[2,2],[W-th-2,2],[2,W-th-2],[W-th-2,W-th-2]];
    for (let i=0;i<4;i++) {{ ctx.fillStyle='#fff'; ctx.fillRect(pos[i][0],pos[i][1],th,th); ctx.drawImage(ims[i],pos[i][0],pos[i][1],th,th); ctx.strokeStyle='#94a3b8'; ctx.strokeRect(pos[i][0],pos[i][1],th,th); }}
  }}
  const cx=pad+curU*inner, cy=pad+curV*inner;
  ctx.beginPath(); ctx.arc(cx,cy,8,0,Math.PI*2); ctx.fillStyle='#10b981'; ctx.fill(); ctx.strokeStyle='#0f172a'; ctx.lineWidth=2.5; ctx.stroke();
}}
function wrapNdvf(key, raw, u, v, S=320) {{
  const ps = ndvfPaths(decNdvf(key, raw), u, v, S);
  return {{ svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{S}} ${{S}}" width="${{S}}" height="${{S}}"><rect width="${{S}}" height="${{S}}" fill="#ffffff"/>${{ps.join('')}}</svg>`, paths: ps.length }};
}}
function renderAt(u, v) {{
  curU = Math.max(0, Math.min(1, u)); curV = Math.max(0, Math.min(1, v));
  document.getElementById('coordPill').textContent = `u = ${{curU.toFixed(2)}}, v = ${{curV.toFixed(2)}}`;
  const C = DATA[curCase];
  const rBu = wrapNdvf(curCase+':bu', C.m_bu, curU, curV);
  const rHy = evalHybridSvg(curCase, C.m_hy, curU, curV, showRes);
  document.getElementById('stBu').innerHTML = rBu.svg; document.getElementById('cntBu').textContent = rBu.paths + ' paths';
  document.getElementById('stHy').innerHTML = rHy.svg; document.getElementById('cntHy').textContent = rHy.paths + ' paths';
  lastHybridSvg = rHy.svg;
  drawPad();
}}
function switchCase(cid, scrollToWb=false) {{
  curCase = cid;
  document.querySelectorAll('.tcard').forEach(b => b.classList.toggle('active', b.dataset.case === cid));
  const C = DATA[cid];
  document.getElementById('caseTitle').textContent = C.title;
  document.getElementById('lawTag').textContent = C.law_tag;
  document.getElementById('uLbl').textContent = '→ ' + C.u_lbl;
  document.getElementById('vLbl').textContent = '↓ ' + C.v_lbl;
  document.getElementById('hGifTitle').innerHTML = `<b>横向 u 扫过（${{C.u_lbl}}，固定 v=${{C.h_v.toFixed(2)}}）</b>`;
  document.getElementById('vGifTitle').innerHTML = `<b>纵向 v 扫过（${{C.v_lbl}}，固定 u=${{C.v_u.toFixed(2)}}）</b>`;
  document.getElementById('hGif').src = C.h_gif;
  document.getElementById('vGif').src = C.v_gif;
  document.getElementById('g5Bu').src = C.g5_bu;
  document.getElementById('g5Macro').src = C.g5_macro;
  document.getElementById('g5Hybrid').src = C.g5_hybrid;
  loadCorners(cid, () => renderAt(curU, curV));
  renderAt(0.5, C.h_v);
  if (scrollToWb) document.getElementById('workbench').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
}}
let dragging = false;
function handlePtr(ev) {{ const r=padCanvas.getBoundingClientRect(), pad=22, inner=280-2*pad; renderAt(((ev.clientX-r.left)*(280/r.width)-pad)/inner, ((ev.clientY-r.top)*(280/r.height)-pad)/inner); }}
padCanvas.addEventListener('pointerdown', ev => {{ stopAnim(); dragging=true; padCanvas.setPointerCapture(ev.pointerId); handlePtr(ev); }});
padCanvas.addEventListener('pointermove', ev => {{ if (dragging) handlePtr(ev); }});
padCanvas.addEventListener('pointerup', () => {{ dragging=false; }});
function stopAnim() {{ if (animId) {{ cancelAnimationFrame(animId); animId=null; }} }}
function startAnim(mode) {{
  stopAnim(); let last = 0;
  function tick(ts) {{
    if (!last) last=ts; animT = (animT + (ts-last)/1000 * 0.24) % 1.0; last=ts;
    const s = 0.5 - 0.5*Math.cos(animT*Math.PI*2);
    if (mode==='h') renderAt(s, curV);
    else if (mode==='v') renderAt(curU, s);
    else if (mode==='d') renderAt(s, s);
    else renderAt(0.5 + 0.48*Math.sin(animT*Math.PI*2), 0.5 - 0.48*Math.cos(animT*Math.PI*2));
    animId = requestAnimationFrame(tick);
  }}
  animId = requestAnimationFrame(tick);
}}
document.getElementById('btnHoriz').addEventListener('click', () => startAnim('h'));
document.getElementById('btnVert').addEventListener('click', () => startAnim('v'));
document.getElementById('btnDiag').addEventListener('click', () => startAnim('d'));
document.getElementById('btnOrbit').addEventListener('click', () => startAnim('o'));
document.getElementById('btnStop').addEventListener('click', stopAnim);
document.getElementById('toggleResBtn').addEventListener('click', ev => {{
  showRes = !showRes;
  ev.target.classList.toggle('on', showRes);
  ev.target.textContent = showRes ? 'Hybrid 显示：宏观骨架 + DiffVG 高频残差（点击切换仅看骨架）' : 'Hybrid 显示：仅 Agent 宏观运动骨架（点击开启 DiffVG 高频残差）';
  document.getElementById('hdrHy').textContent = showRes ? 'Ours Hybrid (Agent 宏观骨架 + DiffVG 高频残差)' : 'Stage 3a: 仅 Agent 宏观运动骨架';
  renderAt(curU, curV);
}});
document.querySelectorAll('.fbtn').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.fbtn').forEach(x => x.classList.toggle('active', x === b));
  const f = b.dataset.filter;
  document.querySelectorAll('.tcard').forEach(c => c.classList.toggle('hidden', f !== 'all' && c.dataset.src !== f));
}}));
document.querySelectorAll('.tcard').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case, false)));
document.querySelectorAll('.row-case').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case, true)));
document.getElementById('dlHybridBtn').addEventListener('click', () => {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lastHybridSvg], {{type: 'image/svg+xml'}}));
  a.download = `${{curCase}}_hybrid_u${{Math.round(curU*100)}}_v${{Math.round(curV*100)}}.svg`;
  a.click();
}});
switchCase('thermometer', false);
</script>
</body>
</html>
"""
    out = ROOT / 'hybrid_30case_gallery.html'
    out.write_text(html)
    print(f'\nSaved 30-Case Interactive Hybrid Gallery: {out} ({out.stat().st_size / (1024*1024):.2f} MB)')


if __name__ == '__main__':
    main()
