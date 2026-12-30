"""Build the self-contained 32-Case 3-Way 60 FPS Interactive Comparison Gallery (`hybrid_32case_vs_codex_gallery.html`).

Unifies ALL 32 2D multi-attribute cases:
  - 2 Original Signature Cases Expanded to 2D (`balloon_deflate`, `tree_wilt`)
  - 10 Diffusion-Generated Raster Anchor Cases
  - 20 Independent Codex-Generated Native SVG Anchor Cases

Compares THREE methods live at 60 FPS + 21-frame synchronized 3-way GIFs + 5x5 full-space grids + quantitative table:
  1. Direct Codex Parametric Animation (directly prompting Codex to write a parametric SVG animation function)
  2. Pure Bottom-Up O(D*B) NDVF (`additive_only`, grid9)
  3. Ours Hybrid (Agent 5-Law Macro Kinematic Scaffold + DiffVG High-Frequency Neural Residual)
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
from orig2_specs import ORIG_2_CASES

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
DIRECT_DIR = ROOT / 'codex_direct_32'

ALL_32_SPECS = [
    (s['id'], s['zh'], s['en'], s['u_lbl'], s['v_lbl'], s['law_tag'], s['h_v'], s['v_u'], 'orig2')
    for s in ORIG_2_CASES
] + [
    (*item, 'diffusion') for item in DIFFUSION_10
] + [
    (s['id'], s['zh'], s['en'], s['u_lbl'], s['v_lbl'], s['law_tag'], s['h_v'], s['v_u'], 'codex_svg')
    for s in CODEX_20_CASES
]


def render_3way_gif(cdx_frames_21: np.ndarray, m_bu, m_hyb, out_path: Path, traj_fn, size: int = 120):
    frames = []
    n_steps = len(cdx_frames_21)
    with torch.no_grad():
        for k in range(n_steps):
            s = k / max(n_steps - 1, 1)
            u, v = traj_fn(s)
            i0 = cv.resize(cdx_frames_21[k], (size, size), interpolation=cv.INTER_AREA)
            i1 = (m_bu.render(u, v, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            i2 = (m_hyb.render(u, v, size=size, samples=2, seed=7, include_residual=True)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            p0 = add_hdr(i0, f'Direct Codex ({u:.2f},{v:.2f})')
            p1 = add_hdr(i1, 'Bottom-Up NDVF')
            p2 = add_hdr(i2, 'Ours Hybrid')
            sep = np.full((p0.shape[0], 2, 3), 218, dtype=np.uint8)
            frames.append(Image.fromarray(np.hstack([p0, sep, p1, sep, p2])).convert('P', palette=Image.ADAPTIVE, colors=72))
    pp = frames + frames[-2:0:-1]
    pp[0].save(out_path, save_all=True, append_images=pp[1:], duration=74, loop=0, optimize=True)


def render_teaser_gif(m_hyb, out_path: Path, size: int = 108, n_steps: int = 18):
    frames = []
    with torch.no_grad():
        for k in range(n_steps):
            ang = 2.0 * math.pi * k / n_steps
            u = 0.50 + 0.48 * math.sin(ang)
            v = 0.50 - 0.48 * math.cos(ang)
            im = (m_hyb.render(u, v, size=size, samples=2, seed=7, include_residual=True)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            frames.append(Image.fromarray(im).convert('P', palette=Image.ADAPTIVE, colors=56))
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=85, loop=0, optimize=True)


def load_jpg_uri(path: Path, max_w: int = 400, quality: int = 84) -> str:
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
    codex_fn_entries = []
    teaser_cards = []
    table_rows = []
    summary_records = []

    keys = [
        'cdx_psnr', 'cdx_shapes', 'cdx_jump',
        'bu_psnr', 'bu_ghost', 'bu_paths', 'bu_jump',
        'hy_macro', 'hy_psnr', 'hy_gain', 'hy_ghost', 'hy_paths', 'hy_jump',
    ]
    agg_all = {k: [] for k in keys}
    agg_by = {s: {k: [] for k in keys} for s in ('orig2', 'diffusion', 'codex_svg')}

    for idx, (cid, zh, en, u_lbl, v_lbl, law_tag, h_v, v_u, src_kind) in enumerate(ALL_32_SPECS):
        odir = ROOT / 'assets_32case' / cid
        odir.mkdir(parents=True, exist_ok=True)

        m_bu = load_model_2d(cid, 'additive_only', 'grid9')
        m_hyb = load_hybrid_model(cid)

        cdx_dir = DIRECT_DIR / 'renders' / cid
        sweeps = np.load(cdx_dir / 'sweeps.npz')
        met_cdx = json.loads((cdx_dir / 'metrics.json').read_text())
        met_bu = json.loads((ROOT / 'runs' / cid / 'additive_only_grid9' / 'metrics.json').read_text())
        met_hy = json.loads((ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'metrics.json').read_text())

        t_gif = odir / 'teaser_orbit.gif'
        h_gif = odir / 'horiz_3way.gif'
        v_gif = odir / 'vert_3way.gif'
        render_teaser_gif(m_hyb, t_gif, size=108, n_steps=18)
        render_3way_gif(sweeps['u_frames'], m_bu, m_hyb, h_gif, lambda s, vv=h_v: (s, vv), size=120)
        render_3way_gif(sweeps['v_frames'], m_bu, m_hyb, v_gif, lambda s, uu=v_u: (uu, s), size=120)

        bu_jump = compute_horiz_jump(m_bu, is_hybrid=False)
        hy_jump = float(met_hy['horiz_21_peak_to_mean_jump'])

        gt_dir = ROOT / 'data' / cid / 'gt_3x3'
        corners = [
            img_to_uri(cv.cvtColor(cv.imread(str(gt_dir / f'cell_{r}_{c}.png')), cv.COLOR_BGR2RGB), size=80)
            for r, c in [(0, 0), (0, 2), (2, 0), (2, 2)]
        ]

        # Embed Direct Codex function safely wrapped in IIFE
        cdx_js = (DIRECT_DIR / f'{cid}.js').read_text(encoding='utf-8').replace('</script>', '<\\/script>')
        codex_fn_entries.append(f'  {json.dumps(cid)}: (function(){{\n{cdx_js}\nreturn render;\n}})()')

        t_uri = file_to_data_uri(t_gif, 'image/gif')
        cases_data[cid] = {
            'zh': zh, 'en': en, 'title': f'{zh} ({en})', 'law_tag': law_tag, 'src': src_kind,
            'u_lbl': u_lbl, 'v_lbl': v_lbl, 'h_v': h_v, 'v_u': v_u,
            'corners': corners,
            'h_gif': file_to_data_uri(h_gif, 'image/gif'),
            'v_gif': file_to_data_uri(v_gif, 'image/gif'),
            'g5_cdx': load_jpg_uri(cdx_dir / 'pred_grid_5x5.png'),
            'g5_bu': load_jpg_uri(ROOT / 'runs' / cid / 'additive_only_grid9' / 'pred_grid_5x5.png'),
            'g5_macro': load_jpg_uri(ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'macro_only_5x5.png'),
            'g5_hybrid': load_jpg_uri(ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'pred_grid_5x5.png'),
            'm_bu': export_compact_js_model(m_bu),
            'm_hy': export_hybrid_js(m_hyb),
        }

        vals = {
            'cdx_psnr': float(met_cdx['anchor_psnr_9']),
            'cdx_shapes': float(met_cdx['mean_shapes']),
            'cdx_jump': float(met_cdx['horiz_21_peak_to_mean_jump']),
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
            agg_by[src_kind][k].append(v)

        if src_kind == 'orig2':
            src_badge = '<span class="sbadge orig">原案扩展</span>'
        elif src_kind == 'diffusion':
            src_badge = '<span class="sbadge dif">Diffusion</span>'
        else:
            src_badge = '<span class="sbadge cdx">Codex 锚点</span>'

        active_cls = ' active' if idx == 0 else ''
        delta_vs_cdx = vals['hy_psnr'] - vals['cdx_psnr']
        teaser_cards.append(
            f'<div class="tcard{active_cls}" data-case="{cid}" data-src="{src_kind}">'
            f'<img src="{t_uri}" alt="{zh}"/>'
            f'<div class="tmeta"><div class="ttitle">{idx+1}. {zh} {src_badge}</div>'
            f'<div class="tlaw">{law_tag}</div>'
            f'<div class="tstat"><b>{vals["hy_psnr"]:.1f} dB</b> vs Direct {vals["cdx_psnr"]:.1f} (<span class="dpos">+{delta_vs_cdx:.1f}</span>)</div></div>'
            f'</div>'
        )
        table_rows.append(
            f'<tr class="row-case" data-case="{cid}" data-src="{src_kind}">'
            f'<td><b>{idx+1}. {zh}</b> {src_badge}</td>'
            f'<td><span class="tag">{law_tag}</span></td>'
            f'<td class="cdxcol">{vals["cdx_psnr"]:.2f} dB <span class="muted">({vals["cdx_shapes"]:.0f}s)</span></td>'
            f'<td>{vals["bu_psnr"]:.2f} dB</td>'
            f'<td>{vals["hy_macro"]:.2f} dB</td>'
            f'<td class="win"><b>{vals["hy_psnr"]:.2f} dB</b> <span class="gain">(+{delta_vs_cdx:.2f} vs Direct)</span></td>'
            f'<td>{vals["bu_ghost"]:.2f}% → <b>{vals["hy_ghost"]:.2f}%</b></td>'
            f'<td>{vals["bu_paths"]:.0f} → <b>{vals["hy_paths"]:.0f}</b></td>'
            f'<td>{vals["cdx_jump"]:.2f} / {vals["bu_jump"]:.2f} / <b>{vals["hy_jump"]:.2f}</b></td>'
            f'</tr>'
        )
        print(f'[{idx+1:2d}/32 {cid:16s} {src_kind:9s}] Direct={vals["cdx_psnr"]:.2f}dB ({vals["cdx_shapes"]:.0f}s) | '
              f'BU={vals["bu_psnr"]:.2f}dB ({vals["bu_paths"]:.0f}p) | '
              f'Ours={vals["hy_psnr"]:.2f}dB (+{delta_vs_cdx:.2f} vs Direct, {vals["hy_paths"]:.0f}p, G={vals["hy_ghost"]:.2f}%)', flush=True)

    def fmt_agg_row(title, ag, cls='sub-row'):
        d_cdx = np.mean(ag['hy_psnr']) - np.mean(ag['cdx_psnr'])
        return (
            f'<tr class="{cls}"><td colspan="2"><b>{title}</b></td>'
            f'<td class="cdxcol"><b>{np.mean(ag["cdx_psnr"]):.2f} dB</b> <span class="muted">({np.mean(ag["cdx_shapes"]):.1f}s)</span></td>'
            f'<td><b>{np.mean(ag["bu_psnr"]):.2f} dB</b></td>'
            f'<td><b>{np.mean(ag["hy_macro"]):.2f} dB</b></td>'
            f'<td class="win"><b>{np.mean(ag["hy_psnr"]):.2f} dB (+{d_cdx:.2f} vs Direct)</b></td>'
            f'<td>{np.mean(ag["bu_ghost"]):.2f}% → <b>{np.mean(ag["hy_ghost"]):.2f}%</b> ({np.mean(ag["bu_ghost"])/max(np.mean(ag["hy_ghost"]),1e-4):.2f}×↓)</td>'
            f'<td>{np.mean(ag["bu_paths"]):.1f} → <b>{np.mean(ag["hy_paths"]):.1f}</b> ({np.mean(ag["bu_paths"])/max(np.mean(ag["hy_paths"]),1):.2f}×↓)</td>'
            f'<td>{np.mean(ag["cdx_jump"]):.2f} / {np.mean(ag["bu_jump"]):.2f} / <b>{np.mean(ag["hy_jump"]):.2f}</b></td></tr>'
        )

    agg_rows_html = (
        fmt_agg_row('原案扩展 2 案例均值（气球漏气 & 树木枯萎）', agg_by['orig2'], 'sub-row') +
        fmt_agg_row('Diffusion 10 案例均值', agg_by['diffusion'], 'sub-row') +
        fmt_agg_row('Codex 独立 SVG 锚点 20 案例均值', agg_by['codex_svg'], 'sub-row') +
        fmt_agg_row('全部 32 案例全局平均 (32-Case Global Mean)', agg_all, 'mean-row')
    )

    summary_json = {
        'n_total': 32, 'n_orig2': 2, 'n_diffusion': 10, 'n_codex_svg': 20,
        'mean_all': {k: round(float(np.mean(v)), 3) for k, v in agg_all.items()},
        'mean_orig2': {k: round(float(np.mean(v)), 3) for k, v in agg_by['orig2'].items()},
        'mean_diffusion10': {k: round(float(np.mean(v)), 3) for k, v in agg_by['diffusion'].items()},
        'mean_codex20': {k: round(float(np.mean(v)), 3) for k, v in agg_by['codex_svg'].items()},
        'cases': summary_records,
    }
    (ROOT / 'benchmark_32case_vs_codex.json').write_text(json.dumps(summary_json, ensure_ascii=False, indent=2))

    # Reuse verified JS evaluator core from build_10case_hybrid_gallery.py
    ref_js = (ROOT / 'build_10case_hybrid_gallery.py').read_text()
    js_core = ref_js.split('<script>\nconst DATA = {json.dumps(cases_data)};\n')[1].split('let curCase =')[0]
    js_core = js_core.replace('{{', '{').replace('}}', '}')
    codex_registry_js = 'const CODEX_RENDER = {\n' + ',\n'.join(codex_fn_entries) + '\n};'

    mean_gain_direct = np.mean(agg_all['hy_psnr']) - np.mean(agg_all['cdx_psnr'])

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>32 案例全景三路对照：Direct Codex 动画 vs Bottom-Up vs Ours Hybrid (60 FPS)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1540px; margin: 16px auto; padding: 0 18px 48px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 13px; margin-bottom: 14px; line-height: 1.55; }}
  .kpi-bar {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }}
  @media (max-width: 820px) {{ .kpi-bar {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 14px; }}
  .kpi .kv {{ font-size: 20px; font-weight: 800; color: #065f46; }}
  .kpi .kv.red {{ color: #b91c1c; }}
  .kpi .kl {{ font-size: 11.5px; color: #64748b; margin-top: 2px; }}
  .filters {{ display: flex; gap: 8px; margin-bottom: 12px; align-items: center; flex-wrap: wrap; }}
  .fbtn {{ padding: 6px 12px; border: 1.5px solid #cbd5e1; border-radius: 999px; background: #fff; cursor: pointer; font-size: 12px; font-weight: 700; }}
  .fbtn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .teaser-grid {{ display: grid; grid-template-columns: repeat(8, 1fr); gap: 8px; margin-bottom: 16px; }}
  @media (max-width: 1280px) {{ .teaser-grid {{ grid-template-columns: repeat(4, 1fr); }} }}
  @media (max-width: 720px) {{ .teaser-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .tcard {{ background: #fff; border: 2px solid #e2e8f0; border-radius: 10px; overflow: hidden; cursor: pointer; transition: transform .12s, border-color .12s; }}
  .tcard:hover {{ transform: translateY(-2px); border-color: #94a3b8; }}
  .tcard.active {{ border-color: #059669; box-shadow: 0 4px 16px rgba(5,150,105,0.22); }}
  .tcard.hidden {{ display: none; }}
  .tcard img {{ width: 100%; aspect-ratio: 1/1; display: block; background: #fff; }}
  .tmeta {{ padding: 5px 7px; border-top: 1px solid #f1f5f9; }}
  .ttitle {{ font-size: 11.5px; font-weight: 700; color: #0f172a; display: flex; justify-content: space-between; align-items: center; gap: 3px; }}
  .tlaw {{ font-size: 9.8px; color: #0369a1; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .tstat {{ font-size: 10px; color: #475569; margin-top: 2px; }}
  .dpos {{ color: #059669; font-weight: 700; }}
  .sbadge {{ font-size: 9px; padding: 1px 4px; border-radius: 4px; font-weight: 600; white-space: nowrap; }}
  .sbadge.orig {{ background: #fee2e2; color: #991b1b; }}
  .sbadge.dif {{ background: #fef3c7; color: #92400e; }}
  .sbadge.cdx {{ background: #e0e7ff; color: #3730a3; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }}
  .wb {{ display: grid; grid-template-columns: 274px 1fr 1fr 1fr; gap: 14px; align-items: start; }}
  @media (max-width: 1180px) {{ .wb {{ grid-template-columns: 1fr 1fr; }} }}
  @media (max-width: 720px) {{ .wb {{ grid-template-columns: 1fr; }} }}
  .pad-box {{ width: 262px; height: 262px; border: 2px solid #0f172a; border-radius: 10px; cursor: crosshair; user-select: none; touch-action: none; overflow: hidden; }}
  #padCanvas {{ width: 100%; height: 100%; display: block; }}
  .btn-row {{ display: flex; gap: 5px; flex-wrap: wrap; margin-top: 8px; }}
  button {{ padding: 6px 9px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; font-size: 11.8px; font-weight: 600; }}
  button:hover {{ background: #f1f5f9; }}
  button.primary {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  button.on {{ background: #059669; color: #fff; border-color: #059669; }}
  .panel {{ border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; background: #fff; }}
  .panel.cdx {{ border: 1.5px solid #fca5a5; }}
  .panel.cdx .phdr {{ background: #fef2f2; color: #991b1b; }}
  .panel.ours {{ border: 2px solid #10b981; box-shadow: 0 4px 18px rgba(16,185,129,0.14); }}
  .phdr {{ background: #f8fafc; border-bottom: 1px solid #e2e8f0; padding: 7px 10px; font-size: 12px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .panel.ours .phdr {{ background: #ecfdf5; color: #065f46; }}
  .badge {{ font-weight: 500; color: #64748b; font-size: 11px; white-space: nowrap; }}
  .stage {{ aspect-ratio: 1 / 1; width: 100%; background: #fff; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
  .stage svg {{ width: 100%; height: 100%; display: block; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .four-col {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  @media (max-width: 1080px) {{ .two-col, .four-col {{ grid-template-columns: 1fr 1fr; }} }}
  @media (max-width: 680px) {{ .two-col, .four-col {{ grid-template-columns: 1fr; }} }}
  .img-full {{ width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; margin-top: 8px; }}
  th, td {{ padding: 6px 7px; border-bottom: 1px solid #eaecef; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  tr.row-case {{ cursor: pointer; }}
  tr.row-case:hover {{ background: #f1f5f9; }}
  tr.sub-row {{ background: #f0f9ff; }}
  tr.mean-row {{ background: #dcfce7; font-size: 12px; }}
  td.win {{ color: #065f46; }}
  td.cdxcol {{ color: #991b1b; }}
  .gain {{ color: #059669; font-size: 10.5px; }}
  .muted {{ color: #64748b; font-size: 10.5px; font-weight: 400; }}
  .tag {{ display: inline-block; padding: 2px 6px; border-radius: 5px; background: #f0f9ff; color: #0369a1; font-size: 10.2px; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #eff6ff; color: #1d4ed8; margin-left: 6px; }}
  .note {{ font-size: 11.8px; color: #64748b; margin-top: 5px; line-height: 1.5; }}
</style>
</head>
<body>
<h1>32 案例全景三路对照：Direct Codex 直接生成动画 vs Pure Bottom-Up vs Ours Hybrid (60 FPS)</h1>
<div class="sub">
  包含你最早的<b>气球漏气皱缩</b>与<b>树木四季枯萎</b> 2D 多维扩展（#1–#2）、首批 10 个扩散锚点案例（#3–#12）与 20 个 Codex 独立锚点案例（#13–#32）。
  每个案例均与<b>直接调用 Codex（给相同中心参考图 + 双属性描述，一步写 JS/SVG 参数化动画）</b>进行 60 FPS 原生 SVG 实时同屏对照、21 帧三路 GIF 同步动画与全量 256×256 定量评测。
</div>

<div class="kpi-bar">
  <div class="kpi"><div class="kv red">{np.mean(agg_all['cdx_psnr']):.2f} dB</div><div class="kl">Direct Codex 直接生成动画 32 案例均值（平均 {np.mean(agg_all['cdx_shapes']):.1f} 图元，易简化失真）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg_all['hy_psnr']):.2f} dB <span style="font-size:14px;">(+{mean_gain_direct:.2f})</span></div><div class="kl">Ours Hybrid 32 案例均值（较 Direct Codex 高 +{mean_gain_direct:.2f} dB，高频残差 +{np.mean(agg_all['hy_gain']):.2f} dB）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg_all['hy_ghost']):.2f}%</div><div class="kl">Ours Hybrid 平均半透明鬼影（较纯底向上 {np.mean(agg_all['bu_ghost']):.2f}% 降低 {np.mean(agg_all['bu_ghost'])/max(np.mean(agg_all['hy_ghost']),1e-4):.2f}×）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg_all['hy_paths']):.1f} paths</div><div class="kl">Ours Hybrid 平均活跃路径（较纯底向上 {np.mean(agg_all['bu_paths']):.1f} 精简 {np.mean(agg_all['bu_paths'])/max(np.mean(agg_all['hy_paths']),1):.2f}×）</div></div>
</div>

<div class="filters">
  <button class="fbtn active" data-filter="all">全部 32 案例</button>
  <button class="fbtn" data-filter="orig2">原案扩展 2 案例（气球 &amp; 枯树）</button>
  <button class="fbtn" data-filter="diffusion">Diffusion 10 案例</button>
  <button class="fbtn" data-filter="codex_svg">Codex 独立 SVG 锚点 20 案例</button>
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
      <button id="toggleResBtn" class="on">Ours 显示：宏观骨架 + DiffVG 高频残差（点击切换仅看骨架）</button>
      <button id="dlHybridBtn" class="primary">导出 Ours 当前 SVG</button>
      <button id="dlDirectBtn">导出 Direct Codex SVG</button>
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
    <div class="panel cdx"><div class="phdr"><span>Direct Codex 直接生成动画</span><span class="badge" id="cntCdx">-</span></div><div class="stage" id="stCdx"></div></div>
    <div class="panel"><div class="phdr"><span>Pure Bottom-Up O(D·B) NDVF</span><span class="badge" id="cntBu">-</span></div><div class="stage" id="stBu"></div></div>
    <div class="panel ours"><div class="phdr"><span id="hdrHy">Ours Hybrid (宏观骨架 + 高频残差)</span><span class="badge" id="cntHy">-</span></div><div class="stage" id="stHy"></div></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">21 帧三路同步连续动画对照（Direct Codex · Pure Bottom-Up · Ours Hybrid）</div>
  <div class="two-col">
    <div><div class="note" style="margin-bottom:5px;" id="hGifTitle">-</div><img id="hGif" class="img-full" alt="h"/></div>
    <div><div class="note" style="margin-bottom:5px;" id="vGifTitle">-</div><img id="vGif" class="img-full" alt="v"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">5×5 全空间四路分解对照：Direct Codex vs Pure Bottom-Up vs 仅宏观骨架 vs Ours Hybrid</div>
  <div class="four-col">
    <div><div class="note" style="margin-bottom:5px;color:#991b1b;"><b>Direct Codex 直接写动画</b></div><img id="g5Cdx" class="img-full" alt="cdx"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>Pure Bottom-Up O(D·B)</b></div><img id="g5Bu" class="img-full" alt="bu"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>仅 Agent 宏观运动骨架</b></div><img id="g5Macro" class="img-full" alt="mac"/></div>
    <div><div class="note" style="margin-bottom:5px;color:#065f46;"><b>Ours 完整 Hybrid</b></div><img id="g5Hybrid" class="img-full" alt="hyb"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:6px;">32 案例完整定量评测表（点击任意行切换上方实时三路工作台）</div>
  <table>
    <thead>
      <tr>
        <th>案例（锚点来源）</th><th>核心宏观运动律</th><th>Direct Codex PSNR (图元)</th><th>Bottom-Up PSNR</th><th>仅宏观 PSNR</th>
        <th>Ours Hybrid PSNR (相对 Direct)</th><th>鬼影 ↓ (BU→Ours)</th><th>路径数 ↓ (BU→Ours)</th><th>21步跳变 (CDX/BU/Ours)</th>
      </tr>
    </thead>
    <tbody>{"".join(table_rows)}{agg_rows_html}</tbody>
  </table>
</div>

<script>
const DATA = {json.dumps(cases_data)};
{codex_registry_js}
{js_core}
function nsSvg(svg, cid) {{
  const pref = 'cdx_' + cid + '_';
  const ids = new Set();
  const re = /\bid\s*=\s*"([^"]+)"/g;
  let m; while ((m = re.exec(svg)) !== null) ids.add(m[1]);
  let out = svg;
  const arr = Array.from(ids).sort((a, b) => b.length - a.length);
  for (const id of arr) {{
    const nid = pref + id;
    out = out.split('id="' + id + '"').join('id="' + nid + '"')
             .split('url(#' + id + ')').join('url(#' + nid + ')')
             .split('href="#' + id + '"').join('href="#' + nid + '"');
  }}
  return out;
}}
function countShapes(svg) {{
  const m = svg.match(/<\s*(path|circle|ellipse|rect|polygon|polyline|line)\b/gi);
  return Math.max(0, (m ? m.length : 0) - 1);
}}
let curCase = 'balloon_deflate', curU = 0.5, curV = 0.5, showRes = true, animId = null, animT = 0, lastHybridSvg = '', lastDirectSvg = '';
const padCanvas = document.getElementById('padCanvas'), ctx = padCanvas.getContext('2d'), cImgs = {{}};
function loadCorners(cid, cb) {{
  if (cImgs[cid]) {{ cb(); return; }}
  let left = 4; const arr = [];
  DATA[cid].corners.forEach((src, i) => {{ const im = new Image(); im.onload = () => {{ if (--left===0) cb(); }}; im.src = src; arr[i] = im; }});
  cImgs[cid] = arr;
}}
function drawPad() {{
  const W = 262, pad = 20, inner = W - 2*pad;
  ctx.clearRect(0,0,W,W); ctx.fillStyle='#f8fafc'; ctx.fillRect(0,0,W,W);
  ctx.strokeStyle='#cbd5e1'; ctx.lineWidth=1;
  for (let i=0;i<=4;i++) {{ const p=pad+inner*i/4; ctx.beginPath(); ctx.moveTo(p,pad); ctx.lineTo(p,pad+inner); ctx.stroke(); ctx.beginPath(); ctx.moveTo(pad,p); ctx.lineTo(pad+inner,p); ctx.stroke(); }}
  const ims = cImgs[curCase];
  if (ims) {{
    const th=34, pos=[[2,2],[W-th-2,2],[2,W-th-2],[W-th-2,W-th-2]];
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
  const rawCdx = nsSvg(CODEX_RENDER[curCase](curU, curV), curCase);
  const rBu = wrapNdvf(curCase+':bu', C.m_bu, curU, curV);
  const rHy = evalHybridSvg(curCase, C.m_hy, curU, curV, showRes);
  document.getElementById('stCdx').innerHTML = rawCdx; document.getElementById('cntCdx').textContent = countShapes(rawCdx) + ' shapes';
  document.getElementById('stBu').innerHTML = rBu.svg; document.getElementById('cntBu').textContent = rBu.paths + ' paths';
  document.getElementById('stHy').innerHTML = rHy.svg; document.getElementById('cntHy').textContent = rHy.paths + ' paths';
  lastHybridSvg = rHy.svg; lastDirectSvg = rawCdx;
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
  document.getElementById('g5Cdx').src = C.g5_cdx;
  document.getElementById('g5Bu').src = C.g5_bu;
  document.getElementById('g5Macro').src = C.g5_macro;
  document.getElementById('g5Hybrid').src = C.g5_hybrid;
  loadCorners(cid, () => renderAt(curU, curV));
  renderAt(0.5, C.h_v);
  if (scrollToWb) document.getElementById('workbench').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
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
  ev.target.textContent = showRes ? 'Ours 显示：宏观骨架 + DiffVG 高频残差（点击切换仅看骨架）' : 'Ours 显示：仅 Agent 宏观运动骨架（点击开启高频残差）';
  document.getElementById('hdrHy').textContent = showRes ? 'Ours Hybrid (宏观骨架 + 高频残差)' : 'Stage 3a: 仅 Agent 宏观运动骨架';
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
document.getElementById('dlDirectBtn').addEventListener('click', () => {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lastDirectSvg], {{type: 'image/svg+xml'}}));
  a.download = `${{curCase}}_direct_codex_u${{Math.round(curU*100)}}_v${{Math.round(curV*100)}}.svg`;
  a.click();
}});
switchCase('balloon_deflate', false);
</script>
</body>
</html>
"""
    out = ROOT / 'hybrid_32case_vs_codex_gallery.html'
    out.write_text(html)
    print(f'\nSaved 32-Case 3-Way Interactive Comparison Gallery: {out} ({out.stat().st_size / (1024*1024):.2f} MB)')


if __name__ == '__main__':
    main()
