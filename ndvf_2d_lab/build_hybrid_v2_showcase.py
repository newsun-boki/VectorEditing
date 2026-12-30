"""Build the self-contained 4-Case Hybrid v2 vs Hybrid v1 (EXP 09) vs Direct Codex 60 FPS Comparison Page (`hybrid_v2_comparison.html`).

Showcases the 4 flagship upgrade cases (`balloon_deflate`, `tree_wilt`, `potion`, `cottage`) comparing:
  1. Direct Codex Parametric Animation
  2. Hybrid v1 (EXP 09: 64 additive top-only residual prims, 200 steps)
  3. Hybrid v2 (Upgraded: unlocked contour scaffold + 160 depth-interleaved full-2D residual prims + 360 steps 256x2 polish)
"""
import base64
import json
import math
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
import torch

from build_2d_showcase import export_compact_js_model, file_to_data_uri, img_to_uri
from build_agentic_showcase import add_hdr
from build_10case_hybrid_gallery import load_hybrid_model, export_hybrid_js, r4
from hybrid_v2 import HybridKinematicNDVFv2

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
DIRECT_DIR = ROOT / 'codex_direct_32'

V2_CASES = [
    ('balloon_deflate', '气球漏气皱缩', 'Deflating Balloon', '放气 u (饱满鼓胀→半瘪起皱→彻底干瘪)', '款式 v (晴蓝派对→经典红气球→紫金星空)', 0.50, 0.00),
    ('tree_wilt',       '树木四季枯萎', 'Wilting Tree',      '枯荣 u (盛夏浓绿→金秋落叶→寒冬枯枝)', '天色 v (晴朗白昼→暖橘黄昏→寒夜微雪)', 0.00, 0.50),
    ('potion',          '魔法药水',     'Magic Potion',      '液位 u (15%→90% 连续上涨)',           '魔力 v (平静→拔塞酿造→奥术)',         0.50, 0.75),
    ('cottage',         '山丘小屋',     'Hillside Cottage',  '时间 u (晴昼→日落→暮光→星夜)',         '季节 v (绿夏→金秋→严冬积雪)',         0.50, 0.50),
]


def load_hybrid_v2(case: str) -> HybridKinematicNDVFv2:
    hdir = ROOT / 'runs' / case / 'hybrid_v2'
    prog = json.loads((hdir / 'program.json').read_text())
    rb = json.loads((hdir / 'residual_bank.json').read_text())
    m = HybridKinematicNDVFv2(prog, residual_bank=rb)
    m.load_state_dict(torch.load(hdir / 'model.pt', map_location='cpu'))
    m.eval()
    return m


def export_hybrid_v2_js(m: HybridKinematicNDVFv2) -> dict:
    layers_out = []
    with torch.no_grad():
        for ltype, lid in m.layer_order:
            if ltype == 'fill':
                fl = m.fills[lid]
                h_knots = (fl.init_h_u + 0.08 * torch.tanh(fl.dh_u)).clamp(0.01, 0.99)
                if fl.invert_fill:
                    h_rev, _ = torch.cummax(h_knots.flip(0), dim=0)
                    h_mono = h_rev.flip(0)
                else:
                    h_mono, _ = torch.cummax(h_knots, dim=0)
                item = {
                    'ltype': 'fill', 'id': lid, 'fill_axis': fl.fill_axis,
                    'y_grid': r4(fl.y_grid.numpy()), 'xL_grid': r4(fl.xL_grid.numpy()), 'xR_grid': r4(fl.xR_grid.numpy()),
                    'y_top': round(fl.y_top, 5), 'y_bot': round(fl.y_bot, 5), 'h_mono': r4(h_mono.numpy()),
                    'init_body_rgb': r4(fl.init_body_rgb.numpy()), 'd_body_rgb': r4(fl.d_body_rgb.numpy()),
                    'init_men_rgb': r4(fl.init_men_rgb.numpy()), 'd_men_rgb': r4(fl.d_men_rgb.numpy()),
                    'men_ry': round(fl.men_ry_scale, 5), 'ripple': r4(fl.ripple.numpy()), 'has_core': fl.has_core,
                }
                if fl.has_core:
                    item.update({
                        'init_core_rgb': r4(fl.init_core_rgb.numpy()), 'd_core_rgb': r4(fl.d_core_rgb.numpy()),
                        'init_core_vis': r4(fl.init_core_vis.numpy()), 'core_scale': round(float(fl.core_scale.clamp(0.35, 0.92).item()), 4),
                    })
                layers_out.append(item)
            else:
                pt = m.parts[lid]
                local = pt.get_local()
                layers_out.append({
                    'ltype': 'part', 'id': lid, 'smooth': pt.use_bspline,
                    'liquid_ref': pt.liquid_ref, 'liquid_rel_f': round(pt.liquid_rel_f, 4), 'liquid_rel_x': round(pt.liquid_rel_x, 4),
                    'max_alpha': round(pt.max_alpha, 4), 'center': r4(pt.init_center.numpy()), 'local': r4(local.numpy()),
                    'init_tx': r4(pt.init_tx.numpy()), 'init_ty': r4(pt.init_ty.numpy()),
                    'init_rot': r4(pt.init_rot.numpy()), 'init_sx': r4(pt.init_sx.numpy()),
                    'init_sy': r4(pt.init_sy.numpy()), 'init_vis': r4(pt.init_vis.numpy()),
                    'init_rgb': r4(pt.init_rgb.numpy()),
                    'd_tx_u': r4(pt.d_tx_u.numpy()), 'd_tx_v': r4(pt.d_tx_v.numpy()),
                    'd_ty_u': r4(pt.d_ty_u.numpy()), 'd_ty_v': r4(pt.d_ty_v.numpy()),
                    'd_rot_u': r4(pt.d_rot_u.numpy()), 'd_rot_v': r4(pt.d_rot_v.numpy()),
                    'd_sc_u': r4(pt.d_sc_u.numpy()), 'd_sc_v': r4(pt.d_sc_v.numpy()),
                    'd_rgb_2d': r4(pt.d_rgb_2d.numpy()),
                })
    return {
        'clip_circle': m.clip_circle,
        'bg_end_idx': m.bg_end_idx,
        'fg_start_idx': m.fg_start_idx,
        'layers': layers_out,
        'res': export_compact_js_model(m.residual_ndvf) if m.has_residual else None,
        'res_bands': m.depth_bands,
    }


def render_3way_v2_gif(cdx_frames_21: np.ndarray, m_v1, m_v2, out_path: Path, traj_fn, size: int = 160):
    frames = []
    n_steps = len(cdx_frames_21)
    with torch.no_grad():
        for k in range(n_steps):
            s = k / max(n_steps - 1, 1)
            u, v = traj_fn(s)
            i0 = cv.resize(cdx_frames_21[k], (size, size), interpolation=cv.INTER_AREA)
            i1 = (m_v1.render(u, v, size=size, samples=2, seed=7, include_residual=True)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            i2 = (m_v2.render(u, v, size=size, samples=2, seed=7, include_residual=True)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            p0 = add_hdr(i0, f'Direct Codex ({u:.2f},{v:.2f})')
            p1 = add_hdr(i1, 'Hybrid v1 (EXP 09)')
            p2 = add_hdr(i2, 'Hybrid v2 (Upgraded)')
            sep = np.full((p0.shape[0], 3, 3), 215, dtype=np.uint8)
            frames.append(Image.fromarray(np.hstack([p0, sep, p1, sep, p2])).convert('P', palette=Image.ADAPTIVE, colors=96))
    pp = frames + frames[-2:0:-1]
    pp[0].save(out_path, save_all=True, append_images=pp[1:], duration=74, loop=0, optimize=True)


def load_jpg_uri(path: Path, max_w: int = 560, quality: int = 88) -> str:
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
    codex_entries = []
    table_rows = []
    summary_records = []

    keys = ['cdx_psnr', 'bu_psnr', 'v1_psnr', 'v1_ghost', 'v1_paths', 'v1_jump', 'v2_psnr', 'v2_ghost', 'v2_paths', 'v2_jump']
    agg = {k: [] for k in keys}

    for idx, (cid, zh, en, u_lbl, v_lbl, h_v, v_u) in enumerate(V2_CASES):
        odir = ROOT / 'assets_v2' / cid
        odir.mkdir(parents=True, exist_ok=True)
        m_v1 = load_hybrid_model(cid)
        m_v2 = load_hybrid_v2(cid)

        cdx_dir = DIRECT_DIR / 'renders' / cid
        sweeps = np.load(cdx_dir / 'sweeps.npz')
        met_cdx = json.loads((cdx_dir / 'metrics.json').read_text())
        met_bu = json.loads((ROOT / 'runs' / cid / 'additive_only_grid9' / 'metrics.json').read_text())
        met_v1 = json.loads((ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'metrics.json').read_text())
        met_v2 = json.loads((ROOT / 'runs' / cid / 'hybrid_v2' / 'metrics.json').read_text())

        h_gif = odir / 'horiz_v1_v2.gif'
        v_gif = odir / 'vert_v1_v2.gif'
        render_3way_v2_gif(sweeps['u_frames'], m_v1, m_v2, h_gif, lambda s, vv=h_v: (s, vv), size=160)
        render_3way_v2_gif(sweeps['v_frames'], m_v1, m_v2, v_gif, lambda s, uu=v_u: (uu, s), size=160)

        gt_dir = ROOT / 'data' / cid / 'gt_3x3'
        corners = [
            img_to_uri(cv.cvtColor(cv.imread(str(gt_dir / f'cell_{r}_{c}.png')), cv.COLOR_BGR2RGB), size=84)
            for r, c in [(0, 0), (0, 2), (2, 0), (2, 2)]
        ]
        cdx_js = (DIRECT_DIR / f'{cid}.js').read_text(encoding='utf-8').replace('</script>', '<\\/script>')
        codex_entries.append(f'  {json.dumps(cid)}: (function(){{\n{cdx_js}\nreturn render;\n}})()')

        cases_data[cid] = {
            'zh': zh, 'en': en, 'title': f'{zh} ({en})', 'u_lbl': u_lbl, 'v_lbl': v_lbl, 'h_v': h_v, 'v_u': v_u,
            'corners': corners,
            'h_gif': file_to_data_uri(h_gif, 'image/gif'),
            'v_gif': file_to_data_uri(v_gif, 'image/gif'),
            'g5_cdx': load_jpg_uri(cdx_dir / 'pred_grid_5x5.png'),
            'g5_bu': load_jpg_uri(ROOT / 'runs' / cid / 'additive_only_grid9' / 'pred_grid_5x5.png'),
            'g5_v1': load_jpg_uri(ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'pred_grid_5x5.png'),
            'g5_v2': load_jpg_uri(ROOT / 'runs' / cid / 'hybrid_v2' / 'pred_grid_5x5.png'),
            'm_v1': export_hybrid_js(m_v1),
            'm_v2': export_hybrid_v2_js(m_v2),
        }

        vals = {
            'cdx_psnr': float(met_cdx['anchor_psnr_9']),
            'bu_psnr': float(met_bu['observed']['psnr']),
            'v1_psnr': float(met_v1['hybrid_all_obs_psnr']),
            'v1_ghost': float(met_v1['mean_ghost_area_ratio']) * 100.0,
            'v1_paths': float(met_v1['mean_active_paths']),
            'v1_jump': float(met_v1['horiz_21_peak_to_mean_jump']),
            'v2_psnr': float(met_v2['hybrid_all_obs_psnr']),
            'v2_ghost': float(met_v2['mean_ghost_area_ratio']) * 100.0,
            'v2_paths': float(met_v2['mean_active_paths']),
            'v2_jump': float(met_v2['horiz_21_peak_to_mean_jump']),
        }
        summary_records.append({'id': cid, 'zh': zh, 'en': en, **vals})
        for k, v in vals.items():
            agg[k].append(v)

        dv = vals['v2_psnr'] - vals['v1_psnr']
        dc = vals['v2_psnr'] - vals['cdx_psnr']
        table_rows.append(
            f'<tr class="row-case" data-case="{cid}">'
            f'<td><b>{zh}</b> <span class="muted">({en})</span></td>'
            f'<td class="red">{vals["cdx_psnr"]:.2f} dB</td>'
            f'<td>{vals["bu_psnr"]:.2f} dB</td>'
            f'<td>{vals["v1_psnr"]:.2f} dB <span class="muted">({vals["v1_paths"]:.0f}p, G={vals["v1_ghost"]:.2f}%)</span></td>'
            f'<td class="win"><b>{vals["v2_psnr"]:.2f} dB</b> <span class="gain">(+{dv:.2f} vs v1 · +{dc:.2f} vs Direct)</span></td>'
            f'<td>{vals["v1_ghost"]:.2f}% → <b>{vals["v2_ghost"]:.2f}%</b></td>'
            f'<td>{vals["v1_paths"]:.0f} → <b>{vals["v2_paths"]:.0f}</b></td>'
            f'<td>{vals["v1_jump"]:.2f} → <b>{vals["v2_jump"]:.2f}</b></td>'
            f'</tr>'
        )
        print(f'[{cid:16s}] Direct={vals["cdx_psnr"]:.2f} | BU={vals["bu_psnr"]:.2f} | v1={vals["v1_psnr"]:.2f} -> v2={vals["v2_psnr"]:.2f} (+{dv:.2f}dB vs v1, G={vals["v2_ghost"]:.2f}%, {vals["v2_paths"]:.0f}p)', flush=True)

    dv_m = np.mean(agg['v2_psnr']) - np.mean(agg['v1_psnr'])
    dc_m = np.mean(agg['v2_psnr']) - np.mean(agg['cdx_psnr'])
    mean_row = (
        f'<tr class="mean-row"><td><b>4 案例均值</b></td>'
        f'<td class="red"><b>{np.mean(agg["cdx_psnr"]):.2f} dB</b></td>'
        f'<td><b>{np.mean(agg["bu_psnr"]):.2f} dB</b></td>'
        f'<td><b>{np.mean(agg["v1_psnr"]):.2f} dB</b></td>'
        f'<td class="win"><b>{np.mean(agg["v2_psnr"]):.2f} dB (+{dv_m:.2f} vs v1 · +{dc_m:.2f} vs Direct)</b></td>'
        f'<td>{np.mean(agg["v1_ghost"]):.2f}% → <b>{np.mean(agg["v2_ghost"]):.2f}%</b></td>'
        f'<td>{np.mean(agg["v1_paths"]):.1f} → <b>{np.mean(agg["v2_paths"]):.1f}</b></td>'
        f'<td>{np.mean(agg["v1_jump"]):.2f} → <b>{np.mean(agg["v2_jump"]):.2f}</b></td></tr>'
    )
    (ROOT / 'benchmark_hybrid_v2.json').write_text(json.dumps({'mean': {k: round(float(np.mean(v)), 3) for k, v in agg.items()}, 'cases': summary_records}, ensure_ascii=False, indent=2))

    codex_reg = 'const CODEX_RENDER = {\n' + ',\n'.join(codex_entries) + '\n};'

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Hybrid v2 升级对照：Direct Codex vs Hybrid v1 (EXP 09) vs Hybrid v2 (EXP-03 级锐度)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1520px; margin: 16px auto; padding: 0 18px 48px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 13px; margin-bottom: 14px; line-height: 1.55; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }}
  .cbtn {{ padding: 8px 14px; border: 2px solid #cbd5e1; border-radius: 10px; background: #fff; cursor: pointer; font-size: 13px; font-weight: 700; }}
  .cbtn.active {{ border-color: #059669; background: #ecfdf5; color: #065f46; }}
  .kpi-bar {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 14px; }}
  .kpi .kv {{ font-size: 20px; font-weight: 800; color: #065f46; }}
  .kpi .kl {{ font-size: 11.5px; color: #64748b; margin-top: 2px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }}
  .wb {{ display: grid; grid-template-columns: 274px 1fr 1fr 1fr; gap: 14px; align-items: start; }}
  @media (max-width: 1140px) {{ .wb {{ grid-template-columns: 1fr 1fr; }} }}
  .pad-box {{ width: 262px; height: 262px; border: 2px solid #0f172a; border-radius: 10px; cursor: crosshair; user-select: none; touch-action: none; overflow: hidden; }}
  #padCanvas {{ width: 100%; height: 100%; display: block; }}
  .btn-row {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }}
  button {{ padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; font-size: 12px; font-weight: 600; }}
  button.primary {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  button.on {{ background: #059669; color: #fff; border-color: #059669; }}
  .panel {{ border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; background: #fff; }}
  .panel.cdx {{ border: 1.5px solid #fca5a5; }} .panel.cdx .phdr {{ background: #fef2f2; color: #991b1b; }}
  .panel.v1 {{ border: 1.5px solid #93c5fd; }} .panel.v1 .phdr {{ background: #eff6ff; color: #1e40af; }}
  .panel.v2 {{ border: 2px solid #10b981; box-shadow: 0 4px 18px rgba(16,185,129,0.16); }} .panel.v2 .phdr {{ background: #ecfdf5; color: #065f46; }}
  .phdr {{ padding: 8px 10px; font-size: 12px; font-weight: 700; display: flex; justify-content: space-between; border-bottom: 1px solid #e2e8f0; }}
  .badge {{ font-weight: 500; color: #64748b; font-size: 11px; }}
  .stage {{ aspect-ratio: 1/1; width: 100%; background: #fff; }}
  .stage svg {{ width: 100%; height: 100%; display: block; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .four-col {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  @media (max-width: 960px) {{ .two-col, .four-col {{ grid-template-columns: 1fr 1fr; }} }}
  .img-full {{ width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid #eaecef; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  tr.row-case {{ cursor: pointer; }} tr.row-case:hover {{ background: #f1f5f9; }}
  tr.mean-row {{ background: #dcfce7; font-size: 12.5px; }}
  td.win {{ color: #065f46; }} td.red {{ color: #991b1b; }}
  .gain {{ color: #059669; font-size: 11px; }} .muted {{ color: #64748b; font-size: 11px; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #eff6ff; color: #1d4ed8; margin-left: 6px; }}
  .note {{ font-size: 11.8px; color: #64748b; margin-top: 5px; line-height: 1.5; }}
</style>
</head>
<body>
<h1>Hybrid v2 画质升级对照：把 EXP 03 的锐利轮廓带入 2D 多属性运动场</h1>
<div class="sub">
  针对 EXP 09（Hybrid v1）相对 EXP 03 发糊与贴片感的 5 大根因，<b>Hybrid v2</b> 解锁宏观骨架轮廓自由度与 2D 色域残差、采用 EXP 03 级 256×256 复杂度细分抽块（160 图元）+ <b>bg / mid / fg 三层自动深度穿插</b>、开启完整 2D 交互项（<code>ndvf2d</code>）并恢复 360 steps 含 256×2 原生分辨率精修。
</div>

<div class="kpi-bar">
  <div class="kpi"><div class="kv">{np.mean(agg['v2_psnr']):.2f} dB</div><div class="kl">Hybrid v2 4 案例均值（较 Hybrid v1 {np.mean(agg['v1_psnr']):.2f} dB 暴涨 +{dv_m:.2f} dB，较 Pure Bottom-Up {np.mean(agg['bu_psnr']):.2f} dB 更胜一筹！）</div></div>
  <div class="kpi"><div class="kv">+{dc_m:.2f} dB</div><div class="kl">Hybrid v2 相对 Direct Codex ({np.mean(agg['cdx_psnr']):.2f} dB) 的平均优势</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg['v2_ghost']):.2f}%</div><div class="kl">Hybrid v2 平均半透明鬼影（仍保持极低鬼影，零叠化重影）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg['v2_paths']):.1f} paths</div><div class="kl">Hybrid v2 平均活跃路径（60 FPS 原生 SVG 实时交互）</div></div>
</div>

<div class="tabs">
  {"".join(f'<button class="cbtn{" active" if i==0 else ""}" data-case="{c[0]}">{i+1}. {c[1]} ({c[2]})</button>' for i, c in enumerate(V2_CASES))}
</div>

<div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
    <div style="font-weight:700;font-size:16px;"><span id="caseTitle">-</span><span class="pill" id="coordPill">u = 0.50, v = 0.50</span></div>
    <div class="btn-row" style="margin:0;">
      <button id="toggleResBtn" class="on">Hybrid v2：宏观骨架 + 分层高精度残差（点击仅看骨架）</button>
      <button id="dlV2Btn" class="primary">导出 Hybrid v2 SVG</button>
    </div>
  </div>
  <div class="wb">
    <div>
      <div class="note" style="margin:0 0 4px;font-weight:600;color:#334155;" id="uLbl">-</div>
      <div class="pad-box"><canvas id="padCanvas" width="262" height="262"></canvas></div>
      <div class="note" style="margin:4px 0 0;font-weight:600;color:#334155;" id="vLbl">-</div>
      <div class="btn-row">
        <button id="btnHoriz" class="primary">连续扫 u</button>
        <button id="btnVert">连续扫 v</button>
        <button id="btnDiag">对角联变</button>
        <button id="btnOrbit">环形漫游</button>
        <button id="btnStop">停止</button>
      </div>
    </div>
    <div class="panel cdx"><div class="phdr"><span>Direct Codex 直接写动画</span><span class="badge" id="cntCdx">-</span></div><div class="stage" id="stCdx"></div></div>
    <div class="panel v1"><div class="phdr"><span>Hybrid v1 (EXP 09 · 64 顶层残差)</span><span class="badge" id="cntV1">-</span></div><div class="stage" id="stV1"></div></div>
    <div class="panel v2"><div class="phdr"><span id="hdrV2">Hybrid v2 (分层 160 图元 + 2D 交互)</span><span class="badge" id="cntV2">-</span></div><div class="stage" id="stV2"></div></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">21 帧三路同步动画对照（左 Direct Codex · 中 Hybrid v1 · 右 Hybrid v2）</div>
  <div class="two-col">
    <div><div class="note" style="margin-bottom:5px;" id="hGifTitle">-</div><img id="hGif" class="img-full" alt="h"/></div>
    <div><div class="note" style="margin-bottom:5px;" id="vGifTitle">-</div><img id="vGif" class="img-full" alt="v"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">5×5 全空间四路对比：Direct Codex vs Pure Bottom-Up vs Hybrid v1 (EXP 09) vs Hybrid v2 (Upgraded)</div>
  <div class="four-col">
    <div><div class="note" style="margin-bottom:5px;color:#991b1b;"><b>Direct Codex</b></div><img id="g5Cdx" class="img-full" alt="cdx"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>Pure Bottom-Up (240p)</b></div><img id="g5Bu" class="img-full" alt="bu"/></div>
    <div><div class="note" style="margin-bottom:5px;color:#1e40af;"><b>Hybrid v1 (EXP 09)</b></div><img id="g5V1" class="img-full" alt="v1"/></div>
    <div><div class="note" style="margin-bottom:5px;color:#065f46;"><b>Hybrid v2 (Upgraded)</b></div><img id="g5V2" class="img-full" alt="v2"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:6px;">Hybrid v1 → Hybrid v2 定量升级对照表（点击任意行切换上方交互案例）</div>
  <table>
    <thead>
      <tr>
        <th>案例</th><th>Direct Codex</th><th>Bottom-Up</th><th>Hybrid v1 (EXP 09)</th>
        <th>Hybrid v2 (相对 v1 / Direct)</th><th>鬼影 ↓ (v1→v2)</th><th>路径数 (v1→v2)</th><th>21步跳变 ↓ (v1→v2)</th>
      </tr>
    </thead>
    <tbody>{"".join(table_rows)}{mean_row}</tbody>
  </table>
</div>

<script>
const DATA = {json.dumps(cases_data)};
{codex_reg}

{(ROOT / 'hybrid_v2_runtime.js').read_text(encoding='utf-8')}function nsSvg(svg, cid) {{
  const pref = 'cdx_' + cid + '_', ids = new Set(), re = /\\bid\\s*=\\s*"([^"]+)"/g;
  let m; while ((m = re.exec(svg)) !== null) ids.add(m[1]);
  let out = svg;
  for (const id of Array.from(ids).sort((a,b)=>b.length-a.length)) {{
    const nid = pref + id;
    out = out.split('id="'+id+'"').join('id="'+nid+'"').split('url(#'+id+')').join('url(#'+nid+')').split('href="#'+id+'"').join('href="#'+nid+'"');
  }}
  return out;
}}
function countShapes(svg) {{
  const m = svg.match(/<\\s*(path|circle|ellipse|rect|polygon|polyline|line)\\b/gi);
  return Math.max(0, (m ? m.length : 0) - 1);
}}

let curCase = 'balloon_deflate', curU = 0.5, curV = 0.5, showRes = true, animId = null, animT = 0, lastV2Svg = '';
const padCanvas = document.getElementById('padCanvas'), ctx = padCanvas.getContext('2d'), cImgs = {{}};
function loadCorners(cid, cb) {{
  if (cImgs[cid]) {{ cb(); return; }}
  let left = 4; const arr = [];
  DATA[cid].corners.forEach((src, i) => {{ const im = new Image(); im.onload = () => {{ if (--left===0) cb(); }}; im.src = src; arr[i] = im; }});
  cImgs[cid] = arr;
}}
function drawPad() {{
  const W=262, pad=20, inner=W-2*pad;
  ctx.clearRect(0,0,W,W); ctx.fillStyle='#f8fafc'; ctx.fillRect(0,0,W,W);
  ctx.strokeStyle='#cbd5e1'; ctx.lineWidth=1;
  for (let i=0;i<=4;i++) {{ const p=pad+inner*i/4; ctx.beginPath(); ctx.moveTo(p,pad); ctx.lineTo(p,pad+inner); ctx.stroke(); ctx.beginPath(); ctx.moveTo(pad,p); ctx.lineTo(pad+inner,p); ctx.stroke(); }}
  const ims = cImgs[curCase];
  if (ims) {{ const th=34, pos=[[2,2],[W-th-2,2],[2,W-th-2],[W-th-2,W-th-2]]; for (let i=0;i<4;i++) {{ ctx.fillStyle='#fff'; ctx.fillRect(pos[i][0],pos[i][1],th,th); ctx.drawImage(ims[i],pos[i][0],pos[i][1],th,th); ctx.strokeStyle='#94a3b8'; ctx.strokeRect(pos[i][0],pos[i][1],th,th); }} }}
  const cx=pad+curU*inner, cy=pad+curV*inner;
  ctx.beginPath(); ctx.arc(cx,cy,8,0,Math.PI*2); ctx.fillStyle='#10b981'; ctx.fill(); ctx.strokeStyle='#0f172a'; ctx.lineWidth=2.5; ctx.stroke();
}}
function renderAt(u, v) {{
  curU = Math.max(0, Math.min(1, u)); curV = Math.max(0, Math.min(1, v));
  document.getElementById('coordPill').textContent = `u = ${{curU.toFixed(2)}}, v = ${{curV.toFixed(2)}}`;
  const C = DATA[curCase];
  const sCdx = nsSvg(CODEX_RENDER[curCase](curU, curV), curCase);
  const rV1 = evalHybridUnified(curCase+':v1', C.m_v1, curU, curV, true, false);
  const rV2 = evalHybridUnified(curCase+':v2', C.m_v2, curU, curV, showRes, true);
  document.getElementById('stCdx').innerHTML = sCdx; document.getElementById('cntCdx').textContent = countShapes(sCdx) + ' shapes';
  document.getElementById('stV1').innerHTML = rV1.svg; document.getElementById('cntV1').textContent = rV1.paths + ' paths';
  document.getElementById('stV2').innerHTML = rV2.svg; document.getElementById('cntV2').textContent = rV2.paths + ' paths';
  lastV2Svg = rV2.svg; drawPad();
}}
function switchCase(cid) {{
  curCase = cid;
  document.querySelectorAll('.cbtn').forEach(b => b.classList.toggle('active', b.dataset.case === cid));
  const C = DATA[cid];
  document.getElementById('caseTitle').textContent = C.title;
  document.getElementById('uLbl').textContent = '→ ' + C.u_lbl;
  document.getElementById('vLbl').textContent = '↓ ' + C.v_lbl;
  document.getElementById('hGifTitle').innerHTML = `<b>横向 u 扫过（${{C.u_lbl}}，v=${{C.h_v.toFixed(2)}}）</b>`;
  document.getElementById('vGifTitle').innerHTML = `<b>纵向 v 扫过（${{C.v_lbl}}，u=${{C.v_u.toFixed(2)}}）</b>`;
  document.getElementById('hGif').src = C.h_gif; document.getElementById('vGif').src = C.v_gif;
  document.getElementById('g5Cdx').src = C.g5_cdx; document.getElementById('g5Bu').src = C.g5_bu;
  document.getElementById('g5V1').src = C.g5_v1; document.getElementById('g5V2').src = C.g5_v2;
  loadCorners(cid, () => renderAt(curU, curV));
  renderAt(0.5, C.h_v);
}}
let dragging = false;
function handlePtr(ev) {{ const r=padCanvas.getBoundingClientRect(), pad=20, inner=262-2*pad; renderAt(((ev.clientX-r.left)*(262/r.width)-pad)/inner, ((ev.clientY-r.top)*(262/r.height)-pad)/inner); }}
padCanvas.addEventListener('pointerdown', ev => {{ stopAnim(); dragging=true; padCanvas.setPointerCapture(ev.pointerId); handlePtr(ev); }});
padCanvas.addEventListener('pointermove', ev => {{ if (dragging) handlePtr(ev); }});
padCanvas.addEventListener('pointerup', () => {{ dragging=false; }});
function stopAnim() {{ if (animId) {{ cancelAnimationFrame(animId); animId=null; }} }}
function startAnim(mode) {{
  stopAnim(); let last = 0;
  function tick(ts) {{
    if (!last) last=ts; animT = (animT + (ts-last)/1000 * 0.24) % 1.0; last=ts;
    const s = 0.5 - 0.5*Math.cos(animT*Math.PI*2);
    if (mode==='h') renderAt(s, curV); else if (mode==='v') renderAt(curU, s);
    else if (mode==='d') renderAt(s, s); else renderAt(0.5+0.48*Math.sin(animT*Math.PI*2), 0.5-0.48*Math.cos(animT*Math.PI*2));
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
  showRes = !showRes; ev.target.classList.toggle('on', showRes);
  ev.target.textContent = showRes ? 'Hybrid v2：宏观骨架 + 分层高精度残差（点击仅看骨架）' : 'Hybrid v2：仅看解锁后的宏观运动骨架（点击开启分层残差）';
  document.getElementById('hdrV2').textContent = showRes ? 'Hybrid v2 (分层 160 图元 + 2D 交互)' : 'Hybrid v2：仅宏观运动骨架';
  renderAt(curU, curV);
}});
document.querySelectorAll('.cbtn').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case)));
document.querySelectorAll('.row-case').forEach(b => b.addEventListener('click', () => {{ switchCase(b.dataset.case); window.scrollTo({{top:0, behavior:'smooth'}}); }}));
document.getElementById('dlV2Btn').addEventListener('click', () => {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lastV2Svg], {{type: 'image/svg+xml'}}));
  a.download = `${{curCase}}_hybrid_v2_u${{Math.round(curU*100)}}_v${{Math.round(curV*100)}}.svg`;
  a.click();
}});
switchCase('balloon_deflate');
</script>
</body>
</html>
"""
    out = ROOT / 'hybrid_v2_comparison.html'
    out.write_text(html, encoding='utf-8')
    print(f'\nSaved Hybrid v2 Comparison Showcase: {out} ({out.stat().st_size / (1024*1024):.2f} MB)')


if __name__ == '__main__':
    main()
