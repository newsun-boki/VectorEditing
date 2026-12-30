"""Build the self-contained 10-Case 60 FPS Interactive 2D Hybrid Gallery HTML (`hybrid_10case_gallery.html`).

Showcases all 10 diverse 2D multi-attribute vector editing cases comparing:
  - Pure Bottom-Up O(D*B) NDVF (`additive_only`, grid9)
  - Stage 3a: Agent Macro Kinematic Scaffold only (zero high-frequency residual)
  - Stage 3b: Ours Full Hybrid (Agent Macro Kinematic Scaffold + DiffVG High-Frequency Neural Residual)

Features:
  - Top 5x2 Live Animated Teaser Wall (click any card to jump into the 60 FPS interactive workbench)
  - Real-Time 60 FPS pure-JavaScript SVG 2D drag pad with live [Macro-Only / Full Hybrid] toggle,
    u/v/diagonal/circular-orbit playback, and 1-click native .svg export
  - Synchronized 31-frame ultra-smooth comparison GIFs (u-sweep & v-sweep: Bottom-Up vs Ours Hybrid)
  - 5x5 Breakdown Comparison (Pure Bottom-Up vs Macro-Only vs Full Hybrid)
  - Full 10-Case Quantitative Benchmark Table with aggregate averages
"""
import base64
import json
import math
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
import torch

from build_2d_showcase import load_model_2d, export_compact_js_model, file_to_data_uri, img_to_uri
from build_agentic_showcase import add_hdr
from hybrid_kinematic import HybridKinematicNDVF

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')

CASE_SPECS = [
    ('potion',       '魔法药水',   'Potion',       '液位 u (15%→90% 连续上涨)',       '魔力 v (平静→拔塞酿造→奥术)',     'clipped_fill + rigid_track 拔塞',     0.50, 0.75),
    ('cottage',      '山丘小屋',   'Cottage',      '时间 u (晴昼→日落→暮光→星夜)',     '季节 v (绿夏→金秋→严冬积雪)',     'rigid_track 日落月升 + 四季涌现',     0.50, 0.50),
    ('hourglass',    '元素沙漏',   'Hourglass',    '沙流 u (上腔排空 × 下腔蓄满)',     '主题 v (金沙→翡翠晶→宇宙星紫)',   '双腔守恒 clipped_fill (排空+蓄满)',   0.50, 0.50),
    ('coffee_mug',   '玻璃咖啡杯', 'Coffee Mug',   '液位 u (25%→85% 连续注入)',       '风味 v (冰块冷萃→拿铁奶泡→热浓缩)', 'clipped_fill + 液面浮冰/奶泡绑定',   0.00, 0.75),
    ('aquarium',     '生态鱼缸',   'Aquarium',     '水位 u (水位上涨 + 小丑鱼游升)',   '光影 v (日光→热带珊瑚→夜光荧光)', 'clipped_fill + 鱼体连续游动轨迹',     0.50, 0.75),
    ('rocket_sky',   '火箭升空',   'Rocket',       '高度 u (发射台→起飞→高空爬升)',   '天穹 v (晴昼→日落→深空星月)',     '大位移 rigid_track 刚体垂直升空',     0.50, 0.75),
    ('bonsai',       '盆景古树',   'Bonsai',       '生长 u (幼苗→成树→古木华盖)',     '季节 v (樱粉→夏绿→冬枝覆雪)',     '树根锚点 pivot 连续生长缩放',         0.00, 0.75),
    ('lighthouse',   '海崖灯塔',   'Lighthouse',   '时间 u (晴昼→日落→星夜光束)',     '海况 v (平静→涌浪→狂风巨浪闪电)', '体积光束 + 巨浪闪电双轴耦合',         0.50, 0.75),
    ('campfire',     '林间篝火',   'Campfire',     '火势 u (余烟→暖火→熊熊烈焰)',     '时间 v (晴昼→日落→星夜火光)',     '火坑锚点多焰层缩放 + 地面暖光晕',     1.00, 0.75),
    ('volcano_time', '海岛火山',   'Volcano',      '喷发 u (绿山休眠→冒烟→熔岩爆发)', '时间 v (高日→海平落日→星夜映火)', '纵向落日 + 火山熔岩河与蘑菇灰云',     0.50, 1.00),
]


def load_hybrid_model(case: str) -> HybridKinematicNDVF:
    hdir = ROOT / 'runs' / case / 'hybrid_kinematic_res'
    prog = json.loads((hdir / 'program.json').read_text())
    rb = json.loads((hdir / 'residual_bank.json').read_text())
    m = HybridKinematicNDVF(prog, residual_bank=rb)
    m.load_state_dict(torch.load(hdir / 'model.pt', map_location='cpu'))
    m.eval()
    return m


def r4(arr):
    return np.round(np.asarray(arr, dtype=np.float64), 4).tolist()


def export_hybrid_js(m: HybridKinematicNDVF) -> dict:
    """Export trained HybridKinematicNDVF with exact PyTorch parity (including fill_axis & invert_fill!)."""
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
                    'ltype': 'fill', 'id': lid,
                    'fill_axis': fl.fill_axis,
                    'y_grid': r4(fl.y_grid.numpy()),
                    'xL_grid': r4(fl.xL_grid.numpy()),
                    'xR_grid': r4(fl.xR_grid.numpy()),
                    'y_top': round(fl.y_top, 5), 'y_bot': round(fl.y_bot, 5),
                    'h_mono': r4(h_mono.numpy()),
                    'init_body_rgb': r4(fl.init_body_rgb.numpy()),
                    'd_body_rgb': r4(fl.d_body_rgb.numpy()),
                    'init_men_rgb': r4(fl.init_men_rgb.numpy()),
                    'd_men_rgb': r4(fl.d_men_rgb.numpy()),
                    'men_ry': round(fl.men_ry_scale, 5),
                    'ripple': r4(fl.ripple.numpy()),
                    'has_core': fl.has_core,
                }
                if fl.has_core:
                    item.update({
                        'init_core_rgb': r4(fl.init_core_rgb.numpy()),
                        'd_core_rgb': r4(fl.d_core_rgb.numpy()),
                        'init_core_vis': r4(fl.init_core_vis.numpy()),
                        'core_scale': round(float(fl.core_scale.clamp(0.35, 0.92).item()), 4),
                    })
                layers_out.append(item)
            else:
                pt = m.parts[lid]
                local = pt.init_local + 0.015 * torch.tanh(pt.d_local)
                layers_out.append({
                    'ltype': 'part', 'id': lid, 'smooth': pt.use_bspline,
                    'liquid_ref': pt.liquid_ref,
                    'liquid_rel_f': round(pt.liquid_rel_f, 4),
                    'liquid_rel_x': round(pt.liquid_rel_x, 4),
                    'max_alpha': round(pt.max_alpha, 4),
                    'center': r4(pt.init_center.numpy()),
                    'local': r4(local.numpy()),
                    'init_tx': r4(pt.init_tx.numpy()), 'init_ty': r4(pt.init_ty.numpy()),
                    'init_rot': r4(pt.init_rot.numpy()), 'init_sx': r4(pt.init_sx.numpy()),
                    'init_sy': r4(pt.init_sy.numpy()), 'init_vis': r4(pt.init_vis.numpy()),
                    'init_rgb': r4(pt.init_rgb.numpy()),
                    'd_tx_u': r4(pt.d_tx_u.numpy()), 'd_tx_v': r4(pt.d_tx_v.numpy()),
                    'd_ty_u': r4(pt.d_ty_u.numpy()), 'd_ty_v': r4(pt.d_ty_v.numpy()),
                    'd_rot_u': r4(pt.d_rot_u.numpy()), 'd_rot_v': r4(pt.d_rot_v.numpy()),
                    'd_sc_u': r4(pt.d_sc_u.numpy()), 'd_sc_v': r4(pt.d_sc_v.numpy()),
                    'd_rgb_u': r4(pt.d_rgb_u.numpy()), 'd_rgb_v': r4(pt.d_rgb_v.numpy()),
                })
    return {
        'clip_circle': m.clip_circle,
        'layers': layers_out,
        'res': export_compact_js_model(m.residual_ndvf) if m.has_residual else None,
    }


def render_pair_gif(m_bu, m_hyb, out_path: Path, traj_fn, size: int = 176, n_steps: int = 25):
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
            frames.append(Image.fromarray(np.hstack([p1, sep, p2])).convert('P', palette=Image.ADAPTIVE, colors=88))
    pp = frames + frames[-2:0:-1]
    pp[0].save(out_path, save_all=True, append_images=pp[1:], duration=68, loop=0, optimize=True)


def render_teaser_gif(m_hyb, out_path: Path, size: int = 140, n_steps: int = 28):
    """Smooth closed Lissajous loop in (u, v) space so the 5x2 teaser wall shows continuous 2D variation!"""
    frames = []
    with torch.no_grad():
        for k in range(n_steps):
            ang = 2.0 * math.pi * k / n_steps
            u = 0.50 + 0.48 * math.sin(ang)
            v = 0.50 - 0.48 * math.cos(ang)
            im = (m_hyb.render(u, v, size=size, samples=2, seed=7, include_residual=True)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            frames.append(Image.fromarray(im).convert('P', palette=Image.ADAPTIVE, colors=76))
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)


def load_png_uri(path: Path, max_w: int = 440) -> str:
    bgr = cv.imread(str(path))
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv.resize(bgr, (max_w, int(round(h * max_w / w))), interpolation=cv.INTER_AREA)
    ok, enc = cv.imencode('.png', bgr)
    assert ok
    return 'data:image/png;base64,' + base64.b64encode(enc.tobytes()).decode('ascii')


def compute_horiz_jump(model, is_hybrid: bool) -> float:
    frames = []
    with torch.no_grad():
        for k in range(21):
            im = model.render(k / 20.0, 0.50, size=144, samples=2, seed=7, include_residual=True)[0] if is_hybrid else model.render(k / 20.0, 0.50, size=144, samples=2, seed=7)[0]
            frames.append(im)
    ht = torch.stack(frames, dim=0)
    d = (ht[1:] - ht[:-1]).abs().mean(dim=(1, 2, 3)).numpy()
    return round(float(d.max() / (d.mean() + 1e-6)), 2)


def main():
    torch.set_num_threads(4)
    cases_data = {}
    teaser_cards = []
    table_rows = []

    agg = {k: [] for k in ['bu_psnr', 'bu_ghost', 'bu_paths', 'bu_jump', 'hy_macro', 'hy_psnr', 'hy_gain', 'hy_ghost', 'hy_paths', 'hy_jump']}

    for idx, (cid, zh, en, u_lbl, v_lbl, law_tag, h_v, v_u) in enumerate(CASE_SPECS):
        odir = ROOT / 'assets_10case' / cid
        odir.mkdir(parents=True, exist_ok=True)

        m_bu = load_model_2d(cid, 'additive_only', 'grid9')
        m_hyb = load_hybrid_model(cid)

        t_gif = odir / 'teaser_orbit.gif'
        h_gif = odir / 'horiz_pair.gif'
        v_gif = odir / 'vert_pair.gif'
        render_teaser_gif(m_hyb, t_gif, size=140, n_steps=28)
        render_pair_gif(m_bu, m_hyb, h_gif, lambda s, vv=h_v: (s, vv), size=176, n_steps=25)
        render_pair_gif(m_bu, m_hyb, v_gif, lambda s, uu=v_u: (uu, s), size=176, n_steps=25)

        met_bu = json.loads((ROOT / 'runs' / cid / 'additive_only_grid9' / 'metrics.json').read_text())
        met_hy = json.loads((ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'metrics.json').read_text())
        bu_jump = compute_horiz_jump(m_bu, is_hybrid=False)
        hy_jump = float(met_hy['horiz_21_peak_to_mean_jump'])

        gt_dir = ROOT / 'data' / cid / 'gt_3x3'
        corners = [
            img_to_uri(cv.cvtColor(cv.imread(str(gt_dir / f'cell_{r}_{c}.png')), cv.COLOR_BGR2RGB), size=96)
            for r, c in [(0, 0), (0, 2), (2, 0), (2, 2)]
        ]

        t_uri = file_to_data_uri(t_gif, 'image/gif')
        cases_data[cid] = {
            'zh': zh, 'en': en, 'title': f'{zh} ({en})', 'law_tag': law_tag,
            'u_lbl': u_lbl, 'v_lbl': v_lbl, 'h_v': h_v, 'v_u': v_u,
            'n_anchors': met_hy['n_anchors'],
            'corners': corners,
            'h_gif': file_to_data_uri(h_gif, 'image/gif'),
            'v_gif': file_to_data_uri(v_gif, 'image/gif'),
            'g5_bu': load_png_uri(ROOT / 'runs' / cid / 'additive_only_grid9' / 'pred_grid_5x5.png'),
            'g5_macro': load_png_uri(ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'macro_only_5x5.png'),
            'g5_hybrid': load_png_uri(ROOT / 'runs' / cid / 'hybrid_kinematic_res' / 'pred_grid_5x5.png'),
            'm_bu': export_compact_js_model(m_bu),
            'm_hy': export_hybrid_js(m_hyb),
        }

        bu_psnr = float(met_bu['observed']['psnr'])
        bu_ghost = float(met_bu['mean_ghost_area_ratio']) * 100.0
        bu_paths = float(met_bu['mean_active_paths'])
        hy_macro = float(met_hy['macro_only_all_obs_psnr'])
        hy_psnr = float(met_hy['hybrid_all_obs_psnr'])
        hy_gain = float(met_hy['residual_gain_db'])
        hy_ghost = float(met_hy['mean_ghost_area_ratio']) * 100.0
        hy_paths = float(met_hy['mean_active_paths'])

        for k, val in [('bu_psnr', bu_psnr), ('bu_ghost', bu_ghost), ('bu_paths', bu_paths), ('bu_jump', bu_jump),
                       ('hy_macro', hy_macro), ('hy_psnr', hy_psnr), ('hy_gain', hy_gain), ('hy_ghost', hy_ghost),
                       ('hy_paths', hy_paths), ('hy_jump', hy_jump)]:
            agg[k].append(val)

        active_cls = ' active' if idx == 0 else ''
        teaser_cards.append(
            f'<div class="tcard{active_cls}" data-case="{cid}">'
            f'<img src="{t_uri}" alt="{zh}"/>'
            f'<div class="tmeta"><div class="ttitle">{idx+1}. {zh} <span class="ten">{en}</span></div>'
            f'<div class="tlaw">{law_tag}</div>'
            f'<div class="tstat">Hybrid <b>{hy_psnr:.1f} dB</b> (+{hy_gain:.1f}) · {hy_paths:.0f} paths</div></div>'
            f'</div>'
        )
        anc_note = f"{met_hy['n_anchors']}锚点" if met_hy['n_anchors'] > 9 else "9锚点"
        table_rows.append(
            f'<tr class="row-case" data-case="{cid}">'
            f'<td><b>{idx+1}. {zh}</b> <span class="muted">({anc_note})</span></td>'
            f'<td><span class="tag">{law_tag}</span></td>'
            f'<td>{bu_psnr:.2f} dB</td>'
            f'<td>{hy_macro:.2f} dB</td>'
            f'<td class="win"><b>{hy_psnr:.2f} dB</b> <span class="gain">(+{hy_gain:.2f})</span></td>'
            f'<td>{bu_ghost:.2f}% → <b>{hy_ghost:.2f}%</b></td>'
            f'<td>{bu_paths:.0f} → <b>{hy_paths:.0f}</b></td>'
            f'<td>{bu_jump:.2f} → <b>{hy_jump:.2f}</b></td>'
            f'</tr>'
        )
        print(f'[{idx+1:2d}/10 {cid:12s}] BU={bu_psnr:.2f}dB ({bu_paths:.0f}p, J={bu_jump:.2f}) | '
              f'Macro={hy_macro:.2f} -> Hybrid={hy_psnr:.2f}dB (+{hy_gain:.2f}dB, {hy_paths:.0f}p, G={hy_ghost:.2f}%, J={hy_jump:.2f})', flush=True)

    # Aggregate 10-case mean row
    mean_row = (
        f'<tr class="mean-row">'
        f'<td colspan="2"><b>10 案例全局平均 (10-Case Mean)</b></td>'
        f'<td><b>{np.mean(agg["bu_psnr"]):.2f} dB</b></td>'
        f'<td><b>{np.mean(agg["hy_macro"]):.2f} dB</b></td>'
        f'<td class="win"><b>{np.mean(agg["hy_psnr"]):.2f} dB (+{np.mean(agg["hy_gain"]):.2f} dB)</b></td>'
        f'<td>{np.mean(agg["bu_ghost"]):.2f}% → <b>{np.mean(agg["hy_ghost"]):.2f}%</b></td>'
        f'<td>{np.mean(agg["bu_paths"]):.1f} → <b>{np.mean(agg["hy_paths"]):.1f}</b> ({np.mean(agg["bu_paths"])/max(np.mean(agg["hy_paths"]),1):.2f}× 精简)</td>'
        f'<td>{np.mean(agg["bu_jump"]):.2f} → <b>{np.mean(agg["hy_jump"]):.2f}</b></td>'
        f'</tr>'
    )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Hybrid 10 案例全景展厅：Agent 宏观运动先验 + DiffVG 高频残差网络（60 FPS 交互）</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1420px; margin: 16px auto; padding: 0 18px 48px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 23px; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 13.5px; margin-bottom: 14px; line-height: 1.58; }}
  .kpi-bar {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }}
  @media (max-width: 820px) {{ .kpi-bar {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 14px; }}
  .kpi .kv {{ font-size: 20px; font-weight: 800; color: #065f46; }}
  .kpi .kl {{ font-size: 11.5px; color: #64748b; margin-top: 2px; }}
  .teaser-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 16px; }}
  @media (max-width: 1080px) {{ .teaser-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .tcard {{ background: #fff; border: 2px solid #e2e8f0; border-radius: 10px; overflow: hidden; cursor: pointer; transition: transform .12s, border-color .12s, box-shadow .12s; }}
  .tcard:hover {{ transform: translateY(-2px); border-color: #94a3b8; }}
  .tcard.active {{ border-color: #059669; box-shadow: 0 4px 16px rgba(5,150,105,0.18); }}
  .tcard img {{ width: 100%; aspect-ratio: 1/1; display: block; background: #fff; }}
  .tmeta {{ padding: 7px 9px; border-top: 1px solid #f1f5f9; }}
  .ttitle {{ font-size: 13px; font-weight: 700; color: #0f172a; }}
  .ten {{ font-weight: 500; color: #64748b; font-size: 11px; }}
  .tlaw {{ font-size: 10.5px; color: #0369a1; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .tstat {{ font-size: 11px; color: #475569; margin-top: 2px; }}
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
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid #eaecef; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  tr.row-case {{ cursor: pointer; }}
  tr.row-case:hover {{ background: #f1f5f9; }}
  tr.mean-row {{ background: #dcfce7; font-size: 12.5px; }}
  td.win {{ color: #065f46; }}
  .gain {{ color: #059669; font-size: 11px; }}
  .muted {{ color: #64748b; font-weight: 400; font-size: 11px; }}
  .tag {{ display: inline-block; padding: 2px 7px; border-radius: 6px; background: #f0f9ff; color: #0369a1; font-size: 11px; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #eff6ff; color: #1d4ed8; margin-left: 6px; }}
  .note {{ font-size: 12px; color: #64748b; margin-top: 6px; line-height: 1.5; }}
</style>
</head>
<body>
<h1>10 案例全景展厅：Agent 宏观运动先验 + DiffVG 高频残差网络（Hybrid 2D SVG 编辑）</h1>
<div class="sub">
  一套统一的 5 类可微矢量运动律（<code>static_poly</code> 静态锚框、<code>clipped_fill</code> 容器裁剪液位/沙位、<code>rigid_track</code> 刚体大位移/锚点缩放、<code>chromatic_poly</code> 连续色域层、<code>emergent_detail</code> 涌现细节）驱动 10 个跨领域 2D 双属性案例，并与 64 图元 $O(D\cdot B)$ DiffVG 高频残差场联合优化。点击下方任意卡片即可在 <b>60 FPS 实时原生 SVG 交互工作台</b> 中拖动任意 $(u, v)$、一键对比纯底向上 NDVF 与仅看宏观骨架。
</div>

<div class="kpi-bar">
  <div class="kpi"><div class="kv">{np.mean(agg['hy_psnr']):.2f} dB</div><div class="kl">10 案例 Hybrid 平均 PSNR（纯宏观 {np.mean(agg['hy_macro']):.2f} → 高频残差 +{np.mean(agg['hy_gain']):.2f} dB）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg['hy_ghost']):.2f}%</div><div class="kl">10 案例平均半透明鬼影面积比（纯底向上 {np.mean(agg['bu_ghost']):.2f}%）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg['hy_paths']):.1f} paths</div><div class="kl">平均活跃矢量路径（较纯底向上 {np.mean(agg['bu_paths']):.1f} 精简 {np.mean(agg['bu_paths'])/max(np.mean(agg['hy_paths']),1):.2f}×）</div></div>
  <div class="kpi"><div class="kv">{np.mean(agg['hy_jump']):.2f}</div><div class="kl">21 步连续横扫峰值跳变比（越接近 1 越匀速平滑，纯底向上 {np.mean(agg['bu_jump']):.2f}）</div></div>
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
      <div class="note">拖动绿点实时 60 FPS 求解原生 SVG 路径。右侧绿色框为我们的 Hybrid 架构，可点击右上角绿色按钮实时开关 DiffVG 高频残差层。</div>
    </div>

    <div class="panel"><div class="phdr"><span>Pure Bottom-Up O(D·B) NDVF (无宏观先验)</span><span class="badge" id="cntBu">-</span></div><div class="stage" id="stBu"></div></div>
    <div class="panel ours"><div class="phdr"><span id="hdrHy">Ours Hybrid (Agent 宏观骨架 + DiffVG 高频残差)</span><span class="badge" id="cntHy">-</span></div><div class="stage" id="stHy"></div></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">25 帧同步连续动画对照（左：横向主轴 u · 右：纵向主轴 v）</div>
  <div class="two-col">
    <div><div class="note" style="margin-bottom:5px;" id="hGifTitle"><b>横向 u 连续扫过（左 Bottom-Up · 右 Ours Hybrid）</b></div><img id="hGif" class="img-full" alt="horizontal sweep"/></div>
    <div><div class="note" style="margin-bottom:5px;" id="vGifTitle"><b>纵向 v 连续扫过（左 Bottom-Up · 右 Ours Hybrid）</b></div><img id="vGif" class="img-full" alt="vertical sweep"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">5×5 全空间分解对比：纯底向上 vs 仅 Agent 宏观骨架 vs 完整 Hybrid</div>
  <div class="three-col">
    <div><div class="note" style="margin-bottom:5px;"><b>Pure Bottom-Up O(D·B) NDVF</b></div><img id="g5Bu" class="img-full" alt="bottom-up"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>仅 Agent 宏观运动骨架 (关闭高频残差)</b></div><img id="g5Macro" class="img-full" alt="macro-only"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>Ours 完整 Hybrid (宏观先验 + DiffVG 高频残差)</b></div><img id="g5Hybrid" class="img-full" alt="full-hybrid"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:6px;">10 案例完整定量对比表（点击任意行即可切换上方交互案例）</div>
  <table>
    <thead>
      <tr>
        <th>案例（监督锚点数）</th><th>核心宏观运动律</th><th>Pure Bottom-Up PSNR ↑</th><th>仅宏观骨架 PSNR</th>
        <th>Ours Hybrid PSNR ↑ (+高频增益)</th><th>鬼影面积比 ↓</th><th>活跃路径数 ↓</th><th>21步横扫跳变比 ↓</th>
      </tr>
    </thead>
    <tbody>{"".join(table_rows)}{mean_row}</tbody>
  </table>
  <div class="note">注：<code>potion</code> 与 <code>cottage</code> 使用闭环 Agent 主动补采样后的 16/17 锚点，其余 8 个扩展案例均仅使用标准 3×3（9 锚点）+ 自动 5×5 Flow-SDF 先验；所有方法均在 256×256 渲染下评测。</div>
</div>

<script>
const DATA = {json.dumps(cases_data)};

function decI16(b64, scale) {{
  const bin = atob(b64), n = bin.length >> 1, buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(buf), out = new Float32Array(n), inv = 1.0 / scale;
  for (let i = 0; i < n; i++) out[i] = i16[i] * inv;
  return out;
}}
const FOURIER = (() => {{
  const K = 12, M = 3, cols = 7, f = new Float32Array(K * cols);
  for (let k = 0; k < K; k++) {{
    const ang = (2 * Math.PI * k) / K; f[k * cols] = 1.0;
    for (let m = 1; m <= M; m++) {{ f[k*cols+(2*m-1)] = Math.cos(m*ang); f[k*cols+(2*m)] = Math.sin(m*ang); }}
  }}
  return f;
}})();
function hermiteW(t, B) {{
  const w = new Float32Array(B), sp = 1.0/(B-1); let s = 0;
  for (let k = 0; k < B; k++) {{ const d = Math.abs(t - k*sp)/sp; if (d < 1) {{ const v = 1 - 3*d*d + 2*d*d*d; w[k]=v; s+=v; }} }}
  if (s > 1e-8) for (let k = 0; k < B; k++) w[k] /= s;
  return w;
}}
function eval1d(arr, w) {{
  if (typeof arr[0] === 'number') {{ let s = 0; for (let i=0;i<w.length;i++) s += w[i]*arr[i]; return s; }}
  const D = arr[0].length, out = new Array(D).fill(0);
  for (let i=0;i<w.length;i++) if (w[i]>1e-7) for (let d=0;d<D;d++) out[d] += w[i]*arr[i][d];
  return out;
}}
function eval2d(grid, wu, wv) {{
  if (typeof grid[0][0] === 'number') {{
    let s = 0;
    for (let a=0;a<wu.length;a++) if (wu[a]>1e-7) for (let b=0;b<wv.length;b++) if (wv[b]>1e-7) s += wu[a]*wv[b]*grid[a][b];
    return s;
  }}
  const D = grid[0][0].length, out = new Array(D).fill(0);
  for (let a=0;a<wu.length;a++) if (wu[a]>1e-7) for (let b=0;b<wv.length;b++) if (wv[b]>1e-7) {{
    const ww = wu[a]*wv[b]; for (let d=0;d<D;d++) out[d] += ww*grid[a][b][d];
  }}
  return out;
}}
function interpCav(y, yg, xg) {{
  const yc = Math.max(yg[0], Math.min(yg[yg.length-1], y));
  let idx = 1;
  while (idx < yg.length - 1 && yg[idx] < yc) idx++;
  const frac = (yc - yg[idx-1]) / Math.max(1e-6, yg[idx] - yg[idx-1]);
  return xg[idx-1] + frac * (xg[idx] - xg[idx-1]);
}}

const DEC = {{}};
function decNdvf(key, raw) {{
  if (DEC[key]) return DEC[key];
  const decMlp = ls => ls.map(L => ({{ in: L.in, out: L.out, w: decI16(L.w, 2000), b: decI16(L.b, 2000) }}));
  const bc = decI16(raw.bc, 4000), xyf = new Float32Array(raw.N * 6);
  for (let i = 0; i < raw.N; i++) {{
    const x = bc[i*2], y = bc[i*2+1];
    xyf[i*6]=x; xyf[i*6+1]=y; xyf[i*6+2]=Math.sin(Math.PI*x); xyf[i*6+3]=Math.sin(Math.PI*y);
    xyf[i*6+4]=Math.cos(Math.PI*x); xyf[i*6+5]=Math.cos(Math.PI*y);
  }}
  const dm = {{
    N: raw.N, K: raw.K, B: raw.B, mode: raw.mode, cdb: raw.cdb, bc, xyf,
    bl: decI16(raw.bl, 4000), dc: decI16(raw.dc, 2000), sc: decI16(raw.sc, 1500),
    ro: decI16(raw.ro, 2000), ha: decI16(raw.ha, 2000), dr: decI16(raw.dr, 2000),
    al: decI16(raw.al, 1500), rgb0: decI16(raw.rgb0, 4000),
    warpU: decMlp(raw.warp.u), warpV: decMlp(raw.warp.v),
  }};
  DEC[key] = dm; return dm;
}}
function runMlp(layers, inp) {{
  let cur = inp;
  for (let li = 0; li < layers.length; li++) {{
    const L = layers[li], nxt = new Float32Array(L.out), last = (li === layers.length - 1);
    for (let o = 0; o < L.out; o++) {{
      let s = L.b[o], off = o * L.in;
      for (let j = 0; j < L.in; j++) s += L.w[off + j] * cur[j];
      nxt[o] = last ? s : (s / (1 + Math.exp(-s)));
    }}
    cur = nxt;
  }}
  return cur;
}}
function ndvfPaths(dm, u, v, viewSize) {{
  const wu = hermiteW(u, dm.B), wv = hermiteW(v, dm.B), actIdx = [], actW = [];
  for (let a = 0; a < dm.B; a++) if (wu[a] > 1e-7) for (let b = 0; b < dm.B; b++) {{
    const ww = wu[a]*wv[b]; if (ww > 1e-7) {{ actIdx.push(a*dm.B+b); actW.push(ww); }}
  }}
  const nActK = actIdx.length, PI = Math.PI;
  const uf = [u, Math.sin(PI*u), Math.cos(PI*u), Math.sin(2*PI*u), Math.cos(2*PI*u)];
  const vf = [v, Math.sin(PI*v), Math.cos(PI*v), Math.sin(2*PI*v), Math.cos(2*PI*v)];
  const K = dm.K, px = new Float32Array(K), py = new Float32Array(K), out = [];
  for (let i = 0; i < dm.N; i++) {{
    let sxL=0, syL=0, aL=0; const base25 = i*25;
    for (let q=0;q<nActK;q++) {{ const kk=base25+actIdx[q], ww=actW[q]; sxL+=ww*dm.sc[kk*2]; syL+=ww*dm.sc[kk*2+1]; aL+=ww*dm.al[kk]; }}
    const sx = 1.6/(1+Math.exp(-sxL)), sy = 1.6/(1+Math.exp(-syL));
    const sm = 0.5*(sx+sy), alpha = (1/(1+Math.exp(-(3.5+0.4*(aL-3.6))))) * (1/(1+Math.exp(-(sm-0.11)*55)));
    if (alpha < 0.03) continue;
    let dcx=0, dcy=0, rotL=0, r0=0, g0=0, b0=0, dr=0, dg=0, db=0;
    for (let q=0;q<nActK;q++) {{
      const kk=base25+actIdx[q], ww=actW[q];
      dcx+=ww*dm.dc[kk*2]; dcy+=ww*dm.dc[kk*2+1]; rotL+=ww*dm.ro[kk];
      r0+=ww*dm.rgb0[kk*3]; g0+=ww*dm.rgb0[kk*3+1]; b0+=ww*dm.rgb0[kk*3+2];
      dr+=ww*dm.dr[kk*3]; dg+=ww*dm.dr[kk*3+1]; db+=ww*dm.dr[kk*3+2];
    }}
    const dx=0.35*Math.tanh(dcx), dy=0.35*Math.tanh(dcy), rot=0.65*PI*Math.tanh(rotL), cosR=Math.cos(rot), sinR=Math.sin(rot);
    const xf=dm.xyf, xOff=i*6;
    const oU = runMlp(dm.warpU, new Float32Array([xf[xOff],xf[xOff+1],xf[xOff+2],xf[xOff+3],xf[xOff+4],xf[xOff+5],uf[0],uf[1],uf[2],uf[3],uf[4]]));
    const oV = runMlp(dm.warpV, new Float32Array([xf[xOff],xf[xOff+1],xf[xOff+2],xf[xOff+3],xf[xOff+4],xf[xOff+5],vf[0],vf[1],vf[2],vf[3],vf[4]]));
    const wx = 0.14*u*Math.tanh(oU[0]) + 0.14*v*Math.tanh(oV[0]);
    const wy = 0.14*u*Math.tanh(oU[1]) + 0.14*v*Math.tanh(oV[1]);
    const hx = new Float32Array(7), hy = new Float32Array(7);
    for (let m=0;m<7;m++) {{
      let ax=0, ay=0;
      for (let q=0;q<nActK;q++) {{ const off=(base25+actIdx[q])*14+m*2; ax+=actW[q]*dm.ha[off]; ay+=actW[q]*dm.ha[off+1]; }}
      hx[m]=0.075*Math.tanh(ax); hy[m]=0.075*Math.tanh(ay);
    }}
    const cx=dm.bc[i*2]+wx+dx, cy=dm.bc[i*2+1]+wy+dy;
    let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9; const blOff=i*K*2;
    for (let k=0;k<K;k++) {{
      let dlx=0, dly=0; const fOff=k*7;
      for (let m=0;m<7;m++) {{ const fb=FOURIER[fOff+m]; dlx+=fb*hx[m]; dly+=fb*hy[m]; }}
      const lx=(dm.bl[blOff+k*2]+dlx)*sx, ly=(dm.bl[blOff+k*2+1]+dly)*sy;
      const gx=(lx*cosR-ly*sinR+cx)*viewSize, gy=(lx*sinR+ly*cosR+cy)*viewSize;
      px[k]=gx; py[k]=gy;
      if (gx<minX) minX=gx; if (gx>maxX) maxX=gx; if (gy<minY) minY=gy; if (gy>maxY) maxY=gy;
    }}
    if (Math.max(maxX-minX, maxY-minY) < 0.8) continue;
    let dStr = `M ${{((px[0]+px[K-1])*0.5).toFixed(1)}} ${{((py[0]+py[K-1])*0.5).toFixed(1)}}`;
    for (let k=0;k<K;k++) {{ const kn=(k+1)%K; dStr += ` Q ${{px[k].toFixed(1)}} ${{py[k].toFixed(1)}} ${{((px[k]+px[kn])*0.5).toFixed(1)}} ${{((py[k]+py[kn])*0.5).toFixed(1)}}`; }}
    dStr += ' Z';
    const r=Math.max(0,Math.min(255,Math.round((r0+dm.cdb*Math.tanh(dr))*255)));
    const g=Math.max(0,Math.min(255,Math.round((g0+dm.cdb*Math.tanh(dg))*255)));
    const b=Math.max(0,Math.min(255,Math.round((b0+dm.cdb*Math.tanh(db))*255)));
    const hex = '#' + ((1<<24)+(r<<16)+(g<<8)+b).toString(16).slice(1);
    const op = alpha > 0.98 ? '' : ` fill-opacity="${{alpha.toFixed(3)}}"`;
    out.push(`<path fill="${{hex}}"${{op}} d="${{dStr}}"/>`);
  }}
  return out;
}}

function ptsToPath(pts, rgb, alpha, smooth, S) {{
  const K = pts.length;
  let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9;
  const px = new Float32Array(K), py = new Float32Array(K);
  for (let k=0;k<K;k++) {{
    const gx = pts[k][0]*S, gy = pts[k][1]*S; px[k]=gx; py[k]=gy;
    if (gx<minX) minX=gx; if (gx>maxX) maxX=gx; if (gy<minY) minY=gy; if (gy>maxY) maxY=gy;
  }}
  if (Math.max(maxX-minX, maxY-minY) < 0.8) return null;
  let dStr;
  if (smooth) {{
    dStr = `M ${{((px[0]+px[K-1])*0.5).toFixed(1)}} ${{((py[0]+py[K-1])*0.5).toFixed(1)}}`;
    for (let k=0;k<K;k++) {{ const kn=(k+1)%K; dStr += ` Q ${{px[k].toFixed(1)}} ${{py[k].toFixed(1)}} ${{((px[k]+px[kn])*0.5).toFixed(1)}} ${{((py[k]+py[kn])*0.5).toFixed(1)}}`; }}
    dStr += ' Z';
  }} else {{
    dStr = `M ${{px[0].toFixed(1)}} ${{py[0].toFixed(1)}}`;
    for (let k=1;k<K;k++) dStr += ` L ${{px[k].toFixed(1)}} ${{py[k].toFixed(1)}}`;
    dStr += ' Z';
  }}
  const r=Math.max(0,Math.min(255,Math.round(rgb[0]*255)));
  const g=Math.max(0,Math.min(255,Math.round(rgb[1]*255)));
  const b=Math.max(0,Math.min(255,Math.round(rgb[2]*255)));
  const hex = '#' + ((1<<24)+(r<<16)+(g<<8)+b).toString(16).slice(1);
  const op = alpha > 0.98 ? '' : ` fill-opacity="${{alpha.toFixed(3)}}"`;
  return `<path fill="${{hex}}"${{op}} d="${{dStr}}"/>`;
}}

function evalHybridSvg(cid, H, u, v, incRes=true, S=320) {{
  const wu = hermiteW(u, 5), wv = hermiteW(v, 5);
  const paths = [], liqStates = {{}};
  for (const L of H.layers) {{
    if (L.ltype === 'fill') {{
      const h = eval1d(L.h_mono, L.fill_axis === 'v' ? wv : wu);
      const ySurf = L.y_bot - h * (L.y_bot - L.y_top);
      liqStates[L.id] = {{ y_surf: ySurf, y_bot: L.y_bot, y_grid: L.y_grid, xL_grid: L.xL_grid, xR_grid: L.xR_grid }};
      const fillAlpha = 1 / (1 + Math.exp(-(h - 0.035) * 65));
      if (fillAlpha < 0.02) continue;

      const ys = [], xLs = [], xRs = [];
      for (let k=0;k<9;k++) {{ const yy = ySurf + (k/8)*(L.y_bot - ySurf); ys.push(yy); xLs.push(interpCav(yy, L.y_grid, L.xL_grid)); xRs.push(interpCav(yy, L.y_grid, L.xR_grid)); }}
      const rip = eval2d(L.ripple, wu, wv).map(x => 0.008 * Math.tanh(x));
      const pts = [];
      for (let k=0;k<9;k++) pts.push([xLs[k], ys[k]]);
      for (let k=8;k>=0;k--) pts.push([xRs[k], ys[k]]);
      for (let k=0;k<5;k++) {{
        const tt = 0.15 + 0.70*(k/4);
        const xt = xRs[0] + tt*(xLs[0] - xRs[0]);
        const bow = L.men_ry*0.45*Math.sin(Math.PI*tt);
        const wv_y = rip[0]*Math.sin(Math.PI*tt) + rip[1]*Math.sin(2*Math.PI*tt) + rip[2]*Math.sin(3*Math.PI*tt);
        pts.push([xt, ySurf + bow + wv_y]);
      }}
      const ib = eval2d(L.init_body_rgb, wu, wv), db = eval2d(L.d_body_rgb, wu, wv);
      const bRgb = [0,1,2].map(c => Math.max(0, Math.min(1, ib[c] + 0.25*Math.tanh(db[c]))));
      const pb = ptsToPath(pts, bRgb, fillAlpha, true, S); if (pb) paths.push(pb);

      if (L.has_core) {{
        const cv = Math.max(0, Math.min(1, eval2d(L.init_core_vis, wu, wv)));
        if (cv > 0.04) {{
          const ic = eval2d(L.init_core_rgb, wu, wv), dc = eval2d(L.d_core_rgb, wu, wv);
          const cRgb = [0,1,2].map(c => Math.max(0, Math.min(1, ic[c] + 0.25*Math.tanh(dc[c]))));
          const depth = Math.max(0.02, L.y_bot - ySurf), cyc = ySurf + 0.56*depth, ryc = Math.min(0.14, 0.38*depth*cv);
          const xlm = interpCav(cyc, L.y_grid, L.xL_grid), xrm = interpCav(cyc, L.y_grid, L.xR_grid);
          const cxc = 0.5*(xlm+xrm), rxc = 0.44*(xrm-xlm)*L.core_scale*cv;
          const cPts = [];
          for (let k=0;k<16;k++) {{ const a = 2*Math.PI*k/16; cPts.push([cxc+rxc*Math.cos(a), cyc+ryc*Math.sin(a)]); }}
          const ca = 1/(1+Math.exp(-(cv-0.10)*55));
          const pc = ptsToPath(cPts, cRgb, ca, true, S); if (pc) paths.push(pc);
        }}
      }}
      const im = eval2d(L.init_men_rgb, wu, wv), dm = eval2d(L.d_men_rgb, wu, wv);
      const mRgb = [0,1,2].map(c => Math.max(0, Math.min(1, im[c] + 0.25*Math.tanh(dm[c]))));
      const cxm = 0.5*(xLs[0]+xRs[0]), rxm = Math.max(0.01, 0.5*(xRs[0]-xLs[0]));
      const rym = L.men_ry * (0.45 + 0.55 * Math.max(0.2, Math.min(1.0, rxm/0.20)));
      const mPts = [];
      for (let k=0;k<16;k++) {{ const a = 2*Math.PI*k/16; mPts.push([cxm+rxm*Math.cos(a), ySurf+rym*Math.sin(a)]); }}
      const pm = ptsToPath(mPts, mRgb, fillAlpha, true, S); if (pm) paths.push(pm);
    }} else {{
      const vis = Math.max(0, Math.min(1, eval2d(L.init_vis, wu, wv)));
      if (vis < 0.03) continue;
      const tx = eval2d(L.init_tx, wu, wv) + 0.035*Math.tanh(eval1d(L.d_tx_u, wu) + eval1d(L.d_tx_v, wv));
      const ty = eval2d(L.init_ty, wu, wv) + 0.035*Math.tanh(eval1d(L.d_ty_u, wu) + eval1d(L.d_ty_v, wv));
      const rot = eval2d(L.init_rot, wu, wv) + 0.25*Math.tanh(eval1d(L.d_rot_u, wu) + eval1d(L.d_rot_v, wv));
      const dsu = eval1d(L.d_sc_u, wu), dsv = eval1d(L.d_sc_v, wv);
      const dsc0 = 0.22*Math.tanh(dsu[0]+dsv[0]), dsc1 = 0.22*Math.tanh(dsu[1]+dsv[1]);
      let sx, sy, alpha;
      if (L.max_alpha >= 0.95) {{
        sx = Math.max(0.005, eval2d(L.init_sx, wu, wv)*(1+dsc0)*vis);
        sy = Math.max(0.005, eval2d(L.init_sy, wu, wv)*(1+dsc1)*vis);
        alpha = 1/(1+Math.exp(-(vis-0.10)*55));
      }} else {{
        sx = Math.max(0.01, eval2d(L.init_sx, wu, wv)*(1+dsc0));
        sy = Math.max(0.01, eval2d(L.init_sy, wu, wv)*(1+dsc1));
        alpha = vis * L.max_alpha;
      }}
      if (alpha < 0.03) continue;
      let cx, cy;
      if (L.liquid_ref && liqStates[L.liquid_ref]) {{
        const fl = liqStates[L.liquid_ref], depth = Math.max(0.025, fl.y_bot - fl.y_surf);
        cy = fl.y_bot - L.liquid_rel_f*depth + 0.015*ty;
        const xl = interpCav(cy, fl.y_grid, fl.xL_grid), xr = interpCav(cy, fl.y_grid, fl.xR_grid);
        cx = 0.5*(xl+xr) + L.liquid_rel_x*0.42*(xr-xl) + 0.015*tx;
      }} else {{ cx = L.center[0] + tx; cy = L.center[1] + ty; }}
      const cosR = Math.cos(rot), sinR = Math.sin(rot);
      const pts = L.local.map(p => {{ const lx=p[0]*sx, ly=p[1]*sy; return [lx*cosR-ly*sinR+cx, lx*sinR+ly*cosR+cy]; }});
      const ir = eval2d(L.init_rgb, wu, wv), dru = eval1d(L.d_rgb_u, wu), drv = eval1d(L.d_rgb_v, wv);
      const rgb = [0,1,2].map(c => Math.max(0, Math.min(1, ir[c] + 0.22*Math.tanh(dru[c]+drv[c]))));
      const pp = ptsToPath(pts, rgb, alpha, L.smooth, S); if (pp) paths.push(pp);
    }}
  }}
  if (incRes && H.res) {{
    const rPaths = ndvfPaths(decNdvf(cid+':res', H.res), u, v, S);
    for (const rp of rPaths) paths.push(rp);
  }}
  let inner = paths.join('');
  let defs = '';
  if (H.clip_circle) {{
    const [ccx, ccy, ccr] = H.clip_circle.map(x => x * S);
    defs = `<defs><clipPath id="mc_${{cid}}"><circle cx="${{ccx.toFixed(1)}}" cy="${{ccy.toFixed(1)}}" r="${{ccr.toFixed(1)}}"/></clipPath></defs>`;
    inner = `<g clip-path="url(#mc_${{cid}})">${{inner}}</g>`;
  }}
  return {{ svg: `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{S}} ${{S}}" width="${{S}}" height="${{S}}">${{defs}}<rect width="${{S}}" height="${{S}}" fill="#ffffff"/>${{inner}}</svg>`, paths: paths.length }};
}}

let curCase = 'potion', curU = 0.5, curV = 0.5, showRes = true, animId = null, animT = 0, lastHybridSvg = '';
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
document.querySelectorAll('.tcard').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case, false)));
document.querySelectorAll('.row-case').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case, true)));
document.getElementById('dlHybridBtn').addEventListener('click', () => {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lastHybridSvg], {{type: 'image/svg+xml'}}));
  a.download = `${{curCase}}_hybrid_u${{Math.round(curU*100)}}_v${{Math.round(curV*100)}}.svg`;
  a.click();
}});
switchCase('potion', false);
</script>
</body>
</html>
"""
    out = ROOT / 'hybrid_10case_gallery.html'
    out.write_text(html)
    print(f'\nSaved 10-Case Interactive Hybrid Gallery: {out} ({out.stat().st_size / (1024*1024):.2f} MB)')


if __name__ == '__main__':
    main()
