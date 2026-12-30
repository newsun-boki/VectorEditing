"""Build the self-contained 60 FPS Interactive Agentic Active Refinement Showcase HTML.

Compares BEFORE (Coarse 9-Anchor 3x3 O(D*B) NDVF) vs AFTER (Closed-Loop Agent-Refined 17-Anchor O(D*B) NDVF)
on `potion` (Fill x Magic) and `cottage` (Time x Season), including:
  - Live 60 FPS pure-JS side-by-side native SVG dragging on (u, v) in [0, 1]^2
  - Toggleable BEFORE vs AFTER Unsupervised Uncertainty Heatmap U(u, v) on the 2D pad
  - Synchronized BEFORE vs AFTER animated GIFs (Horizontal Sweep u:0->1 + Diagonal Sweep)
  - Visual Audit Strip: Old Flow-SDF Drafts vs Newly Synthesized Diffusion Anchors
  - Automated Identity Verification Gate log table + Quantitative Uncertainty Drop & PSNR Gain table.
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
from model_2d import FactorizedNDVF2D

ROOT = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab')
COORDS_5x5 = np.array([[c * 0.25, r * 0.25] for r in range(5) for c in range(5)], dtype=np.float32)


def load_agent_model(case: str):
    p = ROOT / 'runs' / case / 'agent_refined_17' / 'model.pt'
    sd = torch.load(p, map_location='cpu')
    N, K, _ = sd['base_local'].shape
    B = sd['dcenter.main_u'].shape[1]
    m = FactorizedNDVF2D(
        init_pts=np.zeros((N, K, 2), dtype=np.float32),
        init_colors=np.full((N, 3), 0.5, dtype=np.float32),
        presence=np.ones((N, 4), dtype=np.float32),
        anchor_coords=np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32),
        mode='additive_only',
        B=B,
    )
    m.load_state_dict(sd)
    m.eval()
    return m


def add_hdr(rgb: np.ndarray, title: str, h: int = 22) -> np.ndarray:
    H, W = rgb.shape[:2]
    out = np.full((H + h, W, 3), 248, dtype=np.uint8)
    out[h:] = rgb
    out[h - 1] = 222
    pil = Image.fromarray(out)
    ImageDraw.Draw(pil).text((6, 5), title, fill=(30, 41, 59))
    return np.array(pil)


def render_before_after_gif(m_before, m_after, out_path: Path, traj_fn, lbl_left: str, lbl_right: str, size: int = 200, n_steps: int = 25):
    frames = []
    with torch.no_grad():
        for k in range(n_steps):
            s = k / max(n_steps - 1, 1)
            u, v = traj_fn(s)
            im_b = (m_before.render(u, v, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            im_a = (m_after.render(u, v, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            p1 = add_hdr(im_b, f'{lbl_left} ({u:.2f},{v:.2f})')
            p2 = add_hdr(im_a, f'{lbl_right} ({u:.2f},{v:.2f})')
            sep = np.full((p1.shape[0], 3, 3), 220, dtype=np.uint8)
            frames.append(Image.fromarray(np.hstack([p1, sep, p2])).convert('P', palette=Image.ADAPTIVE, colors=96))
    pp = frames + frames[-2:0:-1]
    pp[0].save(out_path, save_all=True, append_images=pp[1:], duration=80, loop=0, optimize=True)


def main():
    specs = [
        ('potion', '魔法药水 · 闭环主动补图前后对比（液位 × 魔力）', '液位 u (15% → 90%)', '魔力 v (平静 → 酿造 → 沸腾)', 0.75),
        ('cottage', '山丘小屋 · 闭环主动补图前后对比（时间 × 季节）', '时间 u (晴昼 → 午后 → 日落 → 暮光 → 星夜)', '季节 v (夏 → 秋 → 初雪 → 严冬)', 0.50),
    ]

    cases_data = {}
    summary_rows = []
    for cid, title, u_lbl, v_lbl, sweep_v in specs:
        adir = ROOT / 'agentic' / cid
        odir = ROOT / 'assets_agentic' / cid
        odir.mkdir(parents=True, exist_ok=True)

        audit = json.loads((adir / 'verification_log.json').read_text())
        metrics = json.loads((ROOT / 'runs' / cid / 'agent_refined_17' / 'metrics.json').read_text())
        m_before = load_model_2d(cid, 'additive_only', 'grid9')
        m_after = load_agent_model(cid)

        # Horizontal sweep GIF at key v (shows liquid rise on potion & Day->Golden->Sunset->Twilight->Night on cottage!)
        h_gif = odir / 'horiz_before_after.gif'
        render_before_after_gif(
            m_before, m_after, h_gif,
            lambda s, vv=sweep_v: (s, vv),
            'BEFORE (9-Anchor)', 'AFTER (Agent 17)', size=208, n_steps=25
        )
        # Diagonal sweep GIF
        d_gif = odir / 'diag_before_after.gif'
        render_before_after_gif(
            m_before, m_after, d_gif,
            lambda s: (s, s),
            'BEFORE (9-Anchor)', 'AFTER (Agent 17)', size=208, n_steps=25
        )

        # Compact PNGs
        def load_png_uri(path: Path, max_w: int = 860):
            bgr = cv.imread(str(path))
            h, w = bgr.shape[:2]
            if w > max_w:
                nh = int(round(h * max_w / w))
                bgr = cv.resize(bgr, (max_w, nh), interpolation=cv.INTER_AREA)
            ok, enc = cv.imencode('.png', bgr)
            assert ok
            return 'data:image/png;base64,' + base64.b64encode(enc.tobytes()).decode('ascii')

        gt_dir = ROOT / 'data' / cid / 'gt_3x3'
        corners = [
            img_to_uri(cv.cvtColor(cv.imread(str(gt_dir / f'cell_{r}_{c}.png')), cv.COLOR_BGR2RGB), size=112)
            for r, c in [(0, 0), (0, 2), (2, 0), (2, 2)]
        ]

        cases_data[cid] = {
            'title': title,
            'u_lbl': u_lbl,
            'v_lbl': v_lbl,
            'sweep_v': sweep_v,
            'corners': corners,
            'audit': audit,
            'metrics': metrics,
            'h_gif': file_to_data_uri(h_gif, 'image/gif'),
            'd_gif': file_to_data_uri(d_gif, 'image/gif'),
            'draft_vs_diff': load_png_uri(adir / 'flow_draft_vs_diffusion_8.png', max_w=1080),
            'grid5_before': load_png_uri(ROOT / 'runs' / cid / 'additive_only_grid9' / 'pred_grid_5x5.png', max_w=560),
            'grid5_after': load_png_uri(ROOT / 'runs' / cid / 'agent_refined_17' / 'pred_grid_5x5.png', max_w=560),
            'models': {
                'before': export_compact_js_model(m_before),
                'after': export_compact_js_model(m_after),
            },
        }

        summary_rows.append(
            f"<tr><td><b>{cid.upper()}</b></td>"
            f"<td>{audit['n_initial_anchors']} → <b>{audit['n_final_anchors']}</b> / 25 ({audit['n_passed_gate']}/{audit['n_queried']} 通过质检)</td>"
            f"<td>{audit['mean_u_before']:.4f} → <b>{audit['mean_u_after']:.4f} ({-audit['drop_mean_pct']:+.1f}%)</b></td>"
            f"<td>{audit['max_u_before']:.4f} → <b>{audit['max_u_after']:.4f} ({-audit['drop_max_pct']:+.1f}%)</b></td>"
            f"<td>{metrics['refined_gaps_psnr_before']:.2f} → <b>{metrics['refined_gaps_psnr_after']:.2f} dB (+{metrics['refined_gaps_gain_db']:.2f} dB)</b></td>"
            f"<td>{metrics['coarse9_psnr_before']:.2f} → {metrics['coarse9_psnr_after']:.2f} dB</td>"
            f"<td><b>{metrics['mean_ghost_area_ratio']*100:.2f}%</b></td></tr>"
        )
        print(f"[{cid:8s}] h_gif={h_gif.stat().st_size/1024:.0f}KB, d_gif={d_gif.stat().st_size/1024:.0f}KB | "
              f"Unc drop: -{audit['drop_mean_pct']:.1f}% mean / -{audit['drop_max_pct']:.1f}% max | "
              f"8 Gaps PSNR: {metrics['refined_gaps_psnr_before']:.2f} -> {metrics['refined_gaps_psnr_after']:.2f} dB (+{metrics['refined_gaps_gain_db']:.2f} dB)")

    # Reuse our verified JS evaluator directly from build_2d_showcase.py template
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>闭环 Agent 主动补图 + Diffusion 引导 2D 连续矢量精修（BEFORE vs AFTER · 实时 60 FPS）</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1340px; margin: 18px auto; padding: 0 20px 44px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 13.5px; margin-bottom: 14px; line-height: 1.55; }}
  .tabs {{ display: flex; gap: 10px; margin-bottom: 14px; }}
  .tab {{ padding: 9px 16px; border: 2px solid #cbd5e1; border-radius: 10px; background: #fff; cursor: pointer; font-size: 14px; font-weight: 700; }}
  .tab.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; margin-bottom: 16px; }}
  .wb {{ display: grid; grid-template-columns: 310px 1fr 1fr; gap: 16px; align-items: start; }}
  @media (max-width: 980px) {{ .wb {{ grid-template-columns: 1fr; }} }}
  .pad-box {{ width: 290px; height: 290px; border: 2px solid #0f172a; border-radius: 10px; cursor: crosshair; user-select: none; touch-action: none; overflow: hidden; }}
  #padCanvas {{ width: 100%; height: 100%; display: block; }}
  .btn-row {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }}
  button {{ padding: 6px 11px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; cursor: pointer; font-size: 12px; font-weight: 600; }}
  button:hover {{ background: #f1f5f9; }}
  button.primary {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  button.on {{ background: #059669; color: #fff; border-color: #059669; }}
  .panel {{ border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; background: #fff; }}
  .panel.after {{ border: 2px solid #10b981; box-shadow: 0 4px 16px rgba(16,185,129,0.10); }}
  .phdr {{ background: #f8fafc; border-bottom: 1px solid #e2e8f0; padding: 8px 11px; font-size: 13px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; }}
  .panel.after .phdr {{ background: #ecfdf5; color: #065f46; }}
  .badge {{ font-weight: 500; color: #64748b; font-size: 11.5px; }}
  .stage {{ aspect-ratio: 1 / 1; width: 100%; background: #fff; display: flex; align-items: center; justify-content: center; }}
  .stage svg {{ width: 100%; height: 100%; display: block; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 860px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .img-full {{ width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th, td {{ padding: 6px 9px; border-bottom: 1px solid #eaecef; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #eff6ff; color: #1d4ed8; margin-left: 6px; }}
  .pill.pass {{ background: #dcfce7; color: #166534; }}
  .pill.rej {{ background: #fee2e2; color: #991b1b; }}
  .note {{ font-size: 12px; color: #64748b; margin-top: 6px; line-height: 1.5; }}
</style>
</head>
<body>
<h1>闭环 Agent 主动补图 + Diffusion 引导 2D 连续矢量精修（BEFORE vs AFTER · 实时 60 FPS）</h1>
<div class="sub">
  演示完整闭环工作流：<b>① 在 5×5 连续属性空间上计算无监督不确定度 U(u,v) → ② 自动锁定最高不确定度 Top-8 空洞 → ③ 邻居条件化调用 Diffusion 生成缺失物理/光照状态 → ④ 自动身份对齐质检门（PASS/REJECT） → ⑤ Delaunay 局部加密重训 O(D·B) 神经矢量场</b>。仅用 17/25 锚点（省掉 32% 生成预算）显著修复纯光流插值缺失的液位物理上涨与黄昏/午后天色。
</div>

<div class="tabs">
  <button class="tab active" data-case="potion">魔法药水（液位 × 魔力）</button>
  <button class="tab" data-case="cottage">山丘小屋（时间 × 季节）</button>
</div>

<div class="card">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
    <div style="font-weight:700;font-size:15px;">
      <span id="caseTitle">-</span>
      <span class="pill" id="coordPill">u = 0.75, v = 0.75</span>
    </div>
    <div class="btn-row" style="margin:0;">
      <button id="dlAfterBtn" class="primary">导出当前 (u,v) Agent 精修 SVG</button>
    </div>
  </div>

  <div class="wb">
    <div>
      <div class="note" style="margin:0 0 4px;font-weight:600;color:#334155;" id="uLbl">-</div>
      <div class="pad-box"><canvas id="padCanvas" width="290" height="290"></canvas></div>
      <div class="note" style="margin:4px 0 0;font-weight:600;color:#334155;" id="vLbl">-</div>
      <div class="btn-row">
        <button id="btnHoriz" class="primary">横向扫描 u</button>
        <button id="btnVert">纵向扫描 v</button>
        <button id="btnDiag">对角联变</button>
        <button id="btnStop">停止</button>
      </div>
      <div class="btn-row">
        <button id="btnUncMode" class="on">热图：补图前 U(u,v)</button>
      </div>
      <div class="note">蓝点 = 初始 9 锚点；金色菱形 = Agent 依据 U(u,v) 自动选出并通过身份质检的 8 个 Diffusion 补点。点击上方按钮切换查看补图前/后不确定度坍缩。</div>
    </div>

    <div class="panel">
      <div class="phdr"><span>BEFORE · 粗网格 9 锚点 (纯 Flow-SDF)</span><span class="badge" id="cntBefore">-</span></div>
      <div class="stage" id="stBefore"></div>
    </div>

    <div class="panel after">
      <div class="phdr"><span>AFTER · Agent 闭环精修 17 锚点 (Diffusion 引导)</span><span class="badge" id="cntAfter">-</span></div>
      <div class="stage" id="stAfter"></div>
    </div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">BEFORE vs AFTER 同步连续动图对照（左：横向主轴扫描 · 右：对角双属性联变）</div>
  <div class="two-col">
    <div><div class="note" style="margin-bottom:5px;"><b>横向连续扫描（观察液位上涨 / 午后→日落→暮光→星夜天色）</b></div><img id="hGif" class="img-full" alt="horizontal sweep"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>对角线双属性同步演变 (0, 0) ↔ (1, 1)</b></div><img id="dGif" class="img-full" alt="diagonal sweep"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:6px;">Agent 补图前后对比：上排 = 原 9 锚点 Flow-SDF 猜想草图 · 下排 = 邻居条件化 Diffusion 补画并过质检的新锚点</div>
  <img id="draftVsDiff" class="img-full" alt="draft vs diffusion"/>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:10px;">全平面 5×5 连续矢量切片对比（左：BEFORE 9 锚点 · 右：AFTER Agent 17 锚点）</div>
  <div class="two-col">
    <div><div class="note" style="margin-bottom:5px;"><b>BEFORE · 9 锚点 O(D·B) NDVF</b></div><img id="g5Before" class="img-full" alt="5x5 before"/></div>
    <div><div class="note" style="margin-bottom:5px;"><b>AFTER · Agent 闭环精修 17 锚点 O(D·B) NDVF</b></div><img id="g5After" class="img-full" alt="5x5 after"/></div>
  </div>
</div>

<div class="card">
  <div style="font-weight:700;margin-bottom:6px;">定量总表：闭环 Agent 主动精修带来的不确定度下降与关键空洞保真度跃升</div>
  <table>
    <thead>
      <tr><th>案例</th><th>锚点数 &amp; 质检通过</th><th>5×5 均值不确定度 U ↓</th><th>5×5 峰值不确定度 U ↓</th><th>8 个高不确定度空洞 PSNR ↑</th><th>原 9 锚点保持度</th><th>全平面鬼影 ↓</th></tr>
    </thead>
    <tbody>{"".join(summary_rows)}</tbody>
  </table>
  <div style="font-weight:700;margin:14px 0 4px;">当前案例：8 个自动补点的身份对齐质检门逐项日志（Verification Gate Audit）</div>
  <table>
    <thead><tr><th>坐标 (u, v)</th><th>结构身份指标</th><th>身份得分</th><th>最近邻居 L1</th><th>相对原 Flow-SDF 修正幅度</th><th>质检结果</th></tr></thead>
    <tbody id="auditBody"></tbody>
  </table>
</div>

<script>
const DATA = {json.dumps(cases_data)};
const COORDS25 = [];
for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) COORDS25.push([c*0.25, r*0.25]);
const COARSE9 = [0,2,4,10,12,14,20,22,24];

function decI16(b64, scale) {{
  const bin = atob(b64);
  const n = bin.length >> 1;
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const i16 = new Int16Array(buf);
  const out = new Float32Array(n);
  const inv = 1.0 / scale;
  for (let i = 0; i < n; i++) out[i] = i16[i] * inv;
  return out;
}}
const FOURIER = (() => {{
  const K = 12, M = 3, cols = 7, f = new Float32Array(K * cols);
  for (let k = 0; k < K; k++) {{
    const ang = (2 * Math.PI * k) / K;
    f[k * cols] = 1.0;
    for (let m = 1; m <= M; m++) {{ f[k*cols+(2*m-1)] = Math.cos(m*ang); f[k*cols+(2*m)] = Math.sin(m*ang); }}
  }}
  return f;
}})();
const DECODED = {{}};
function decodeModel(cid, mkey) {{
  const ck = cid + ':' + mkey;
  if (DECODED[ck]) return DECODED[ck];
  const raw = DATA[cid].models[mkey];
  const decMlp = ls => ls.map(L => ({{ in: L.in, out: L.out, w: decI16(L.w, 2000), b: decI16(L.b, 2000) }}));
  const bc = decI16(raw.bc, 4000);
  const xyf = new Float32Array(raw.N * 6);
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
    warpAdd: raw.warp.add,
    warpNet: raw.warp.add ? null : decMlp(raw.warp.net),
    warpU: raw.warp.add ? decMlp(raw.warp.u) : null,
    warpV: raw.warp.add ? decMlp(raw.warp.v) : null,
  }};
  DECODED[ck] = dm; return dm;
}}
function hermiteWeights(t, B) {{
  const w = new Float32Array(B), sp = 1.0/(B-1); let sum = 0;
  for (let k = 0; k < B; k++) {{ const d = Math.abs(t - k*sp)/sp; if (d < 1) {{ const v = 1 - 3*d*d + 2*d*d*d; w[k]=v; sum+=v; }} }}
  if (sum > 1e-8) for (let k = 0; k < B; k++) w[k] /= sum;
  return w;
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
function evalSvg2D(dm, u, v, viewSize=320) {{
  const wu = hermiteWeights(u, dm.B), wv = hermiteWeights(v, dm.B);
  const actIdx = [], actW = [];
  for (let a = 0; a < dm.B; a++) {{
    if (wu[a] < 1e-7) continue;
    for (let b = 0; b < dm.B; b++) {{ const ww = wu[a]*wv[b]; if (ww > 1e-7) {{ actIdx.push(a*dm.B+b); actW.push(ww); }} }}
  }}
  const nActK = actIdx.length, PI = Math.PI;
  const uf = [u, Math.sin(PI*u), Math.cos(PI*u), Math.sin(2*PI*u), Math.cos(2*PI*u)];
  const vf = [v, Math.sin(PI*v), Math.cos(PI*v), Math.sin(2*PI*v), Math.cos(2*PI*v)];
  const lines = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${{viewSize}} ${{viewSize}}" width="${{viewSize}}" height="${{viewSize}}">`, `<rect width="${{viewSize}}" height="${{viewSize}}" fill="#ffffff"/>`];
  const K = dm.K, px = new Float32Array(K), py = new Float32Array(K);
  let nPaths = 0;
  for (let i = 0; i < dm.N; i++) {{
    let sxL = 0, syL = 0, aL = 0; const base25 = i * 25;
    for (let q = 0; q < nActK; q++) {{ const kk = base25+actIdx[q], ww = actW[q]; sxL+=ww*dm.sc[kk*2]; syL+=ww*dm.sc[kk*2+1]; aL+=ww*dm.al[kk]; }}
    const sx = 1.6/(1+Math.exp(-sxL)), sy = 1.6/(1+Math.exp(-syL));
    const sm = 0.5*(sx+sy), gate = 1/(1+Math.exp(-(sm-0.11)*55)), ac = 1/(1+Math.exp(-(3.5+0.4*(aL-3.6))));
    const alpha = ac * gate;
    if (alpha < 0.03) continue;
    let dcx=0, dcy=0, rotL=0, r0=0, g0=0, b0=0, dr=0, dg=0, db=0;
    for (let q = 0; q < nActK; q++) {{
      const kk = base25+actIdx[q], ww = actW[q];
      dcx+=ww*dm.dc[kk*2]; dcy+=ww*dm.dc[kk*2+1]; rotL+=ww*dm.ro[kk];
      r0+=ww*dm.rgb0[kk*3]; g0+=ww*dm.rgb0[kk*3+1]; b0+=ww*dm.rgb0[kk*3+2];
      dr+=ww*dm.dr[kk*3]; dg+=ww*dm.dr[kk*3+1]; db+=ww*dm.dr[kk*3+2];
    }}
    const dx = 0.35*Math.tanh(dcx), dy = 0.35*Math.tanh(dcy), rot = 0.65*PI*Math.tanh(rotL);
    const cosR = Math.cos(rot), sinR = Math.sin(rot);
    const xf = dm.xyf, xOff = i * 6;
    const oU = runMlp(dm.warpU, new Float32Array([xf[xOff],xf[xOff+1],xf[xOff+2],xf[xOff+3],xf[xOff+4],xf[xOff+5],uf[0],uf[1],uf[2],uf[3],uf[4]]));
    const oV = runMlp(dm.warpV, new Float32Array([xf[xOff],xf[xOff+1],xf[xOff+2],xf[xOff+3],xf[xOff+4],xf[xOff+5],vf[0],vf[1],vf[2],vf[3],vf[4]]));
    const wx = 0.14*u*Math.tanh(oU[0]) + 0.14*v*Math.tanh(oV[0]);
    const wy = 0.14*u*Math.tanh(oU[1]) + 0.14*v*Math.tanh(oV[1]);
    const hx = new Float32Array(7), hy = new Float32Array(7);
    for (let m = 0; m < 7; m++) {{
      let ax=0, ay=0;
      for (let q = 0; q < nActK; q++) {{ const off=(base25+actIdx[q])*14+m*2; ax+=actW[q]*dm.ha[off]; ay+=actW[q]*dm.ha[off+1]; }}
      hx[m]=0.075*Math.tanh(ax); hy[m]=0.075*Math.tanh(ay);
    }}
    const cx = dm.bc[i*2]+wx+dx, cy = dm.bc[i*2+1]+wy+dy;
    let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9; const blOff = i*K*2;
    for (let k = 0; k < K; k++) {{
      let dlx=0, dly=0; const fOff = k*7;
      for (let m = 0; m < 7; m++) {{ const fb=FOURIER[fOff+m]; dlx+=fb*hx[m]; dly+=fb*hy[m]; }}
      const lx = (dm.bl[blOff+k*2]+dlx)*sx, ly = (dm.bl[blOff+k*2+1]+dly)*sy;
      const gx = (lx*cosR-ly*sinR+cx)*viewSize, gy = (lx*sinR+ly*cosR+cy)*viewSize;
      px[k]=gx; py[k]=gy;
      if (gx<minX) minX=gx; if (gx>maxX) maxX=gx; if (gy<minY) minY=gy; if (gy>maxY) maxY=gy;
    }}
    if (Math.max(maxX-minX, maxY-minY) < 0.8) continue;
    let dStr = `M ${{((px[0]+px[K-1])*0.5).toFixed(1)}} ${{((py[0]+py[K-1])*0.5).toFixed(1)}}`;
    for (let k = 0; k < K; k++) {{ const kn=(k+1)%K; dStr += ` Q ${{px[k].toFixed(1)}} ${{py[k].toFixed(1)}} ${{((px[k]+px[kn])*0.5).toFixed(1)}} ${{((py[k]+py[kn])*0.5).toFixed(1)}}`; }}
    dStr += ' Z';
    const r = Math.max(0, Math.min(255, Math.round((r0 + dm.cdb*Math.tanh(dr))*255)));
    const g = Math.max(0, Math.min(255, Math.round((g0 + dm.cdb*Math.tanh(dg))*255)));
    const b = Math.max(0, Math.min(255, Math.round((b0 + dm.cdb*Math.tanh(db))*255)));
    const hex = '#' + ((1<<24)+(r<<16)+(g<<8)+b).toString(16).slice(1);
    const op = alpha > 0.98 ? '' : ` fill-opacity="${{alpha.toFixed(3)}}"`;
    lines.push(`<path fill="${{hex}}"${{op}} d="${{dStr}}"/>`); nPaths++;
  }}
  lines.push('</svg>');
  return {{ svg: lines.join(''), paths: nPaths }};
}}

let curCase = 'potion', curU = 0.75, curV = 0.75, uncMode = 'before';
let animId = null, animT = 0, lastAfterSvg = '';
const padCanvas = document.getElementById('padCanvas'), ctx = padCanvas.getContext('2d');
const cImgs = {{}};
function loadCorners(cid, cb) {{
  if (cImgs[cid]) {{ cb(); return; }}
  let left = 4; const arr = [];
  DATA[cid].corners.forEach((src, i) => {{ const im = new Image(); im.onload = () => {{ if (--left===0) cb(); }}; im.src = src; arr[i] = im; }});
  cImgs[cid] = arr;
}}

function drawPad() {{
  const W = 290, pad = 24, inner = W - 2*pad;
  ctx.clearRect(0, 0, W, W); ctx.fillStyle = '#f8fafc'; ctx.fillRect(0, 0, W, W);
  const A = DATA[curCase].audit;
  const U = (uncMode === 'before') ? A.unc_before_5x5 : A.unc_after_5x5;
  // Normalize BOTH before & after by the SAME before-max so the visual drop is 100% honest!
  const mx = Math.max(1e-6, A.max_u_before);
  const step = inner / 4;
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {{
    const avg = 0.25*(U[r][c]+U[r][c+1]+U[r+1][c]+U[r+1][c+1]) / mx;
    ctx.fillStyle = (uncMode === 'before') ? `rgba(239,68,68,${{(avg*0.48).toFixed(3)}})` : `rgba(16,185,129,${{(avg*0.48).toFixed(3)}})`;
    ctx.fillRect(pad+c*step, pad+r*step, step, step);
  }}
  ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {{
    const p = pad + inner*i/4;
    ctx.beginPath(); ctx.moveTo(p, pad); ctx.lineTo(p, pad+inner); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, p); ctx.lineTo(pad+inner, p); ctx.stroke();
  }}
  const ims = cImgs[curCase];
  if (ims) {{
    const th = 38, pos = [[2,2],[W-th-2,2],[2,W-th-2],[W-th-2,W-th-2]];
    for (let i = 0; i < 4; i++) {{ ctx.fillStyle='#fff'; ctx.fillRect(pos[i][0],pos[i][1],th,th); ctx.drawImage(ims[i],pos[i][0],pos[i][1],th,th); ctx.strokeStyle='#94a3b8'; ctx.strokeRect(pos[i][0],pos[i][1],th,th); }}
  }}
  COARSE9.forEach(idx => {{
    const x = pad + COORDS25[idx][0]*inner, y = pad + COORDS25[idx][1]*inner;
    ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI*2); ctx.fillStyle='#2563eb'; ctx.fill(); ctx.strokeStyle='#fff'; ctx.lineWidth=1.5; ctx.stroke();
  }});
  A.accepted_idx25.forEach(idx => {{
    const x = pad + COORDS25[idx][0]*inner, y = pad + COORDS25[idx][1]*inner;
    ctx.beginPath(); ctx.moveTo(x,y-6.5); ctx.lineTo(x+6.5,y); ctx.lineTo(x,y+6.5); ctx.lineTo(x-6.5,y); ctx.closePath();
    ctx.fillStyle='#f59e0b'; ctx.fill(); ctx.strokeStyle='#0f172a'; ctx.lineWidth=1.5; ctx.stroke();
  }});
  const cx = pad + curU*inner, cy = pad + curV*inner;
  ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI*2); ctx.fillStyle='#10b981'; ctx.fill(); ctx.strokeStyle='#0f172a'; ctx.lineWidth=2.5; ctx.stroke();
}}

function renderAt(u, v) {{
  curU = Math.max(0, Math.min(1, u)); curV = Math.max(0, Math.min(1, v));
  document.getElementById('coordPill').textContent = `u = ${{curU.toFixed(2)}}, v = ${{curV.toFixed(2)}}`;
  const rb = evalSvg2D(decodeModel(curCase, 'before'), curU, curV, 320);
  const ra = evalSvg2D(decodeModel(curCase, 'after'), curU, curV, 320);
  document.getElementById('stBefore').innerHTML = rb.svg; document.getElementById('cntBefore').textContent = rb.paths + ' paths';
  document.getElementById('stAfter').innerHTML = ra.svg;  document.getElementById('cntAfter').textContent = ra.paths + ' paths';
  lastAfterSvg = ra.svg;
  drawPad();
}}

function switchCase(cid) {{
  curCase = cid;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.case === cid));
  const C = DATA[cid];
  document.getElementById('caseTitle').textContent = C.title;
  document.getElementById('uLbl').textContent = '→ ' + C.u_lbl;
  document.getElementById('vLbl').textContent = '↓ ' + C.v_lbl;
  document.getElementById('hGif').src = C.h_gif;
  document.getElementById('dGif').src = C.d_gif;
  document.getElementById('draftVsDiff').src = C.draft_vs_diff;
  document.getElementById('g5Before').src = C.grid5_before;
  document.getElementById('g5After').src = C.grid5_after;
  document.getElementById('auditBody').innerHTML = C.audit.verification_log.map(r =>
    `<tr><td><b>(${{r.u.toFixed(2)}}, ${{r.v.toFixed(2)}})</b></td><td>${{r.id_metric}}</td><td>${{r.id_score.toFixed(4)}}</td>` +
    `<td>${{r.min_nb_l1.toFixed(4)}}</td><td>${{r.delta_from_flow_sdf.toFixed(4)}}</td>` +
    `<td><span class="pill ${{r.passed ? 'pass' : 'rej'}}">${{r.passed ? 'PASS' : 'REJECT'}}</span></td></tr>`
  ).join('');
  loadCorners(cid, () => renderAt(curU, curV));
  renderAt(0.75, C.sweep_v);
}}

let dragging = false;
function handlePtr(ev) {{
  const rect = padCanvas.getBoundingClientRect(), pad = 24, inner = 290 - 2*pad;
  renderAt(((ev.clientX-rect.left)*(290/rect.width)-pad)/inner, ((ev.clientY-rect.top)*(290/rect.height)-pad)/inner);
}}
padCanvas.addEventListener('pointerdown', ev => {{ stopAnim(); dragging = true; padCanvas.setPointerCapture(ev.pointerId); handlePtr(ev); }});
padCanvas.addEventListener('pointermove', ev => {{ if (dragging) handlePtr(ev); }});
padCanvas.addEventListener('pointerup', () => {{ dragging = false; }});

function stopAnim() {{ if (animId) {{ cancelAnimationFrame(animId); animId = null; }} }}
function startAnim(mode) {{
  stopAnim(); let last = 0;
  function tick(ts) {{
    if (!last) last = ts; animT = (animT + (ts - last)/1000 * 0.25) % 1.0; last = ts;
    const s = 0.5 - 0.5*Math.cos(animT*Math.PI*2);
    if (mode === 'h') renderAt(s, curV);
    else if (mode === 'v') renderAt(curU, s);
    else renderAt(s, s);
    animId = requestAnimationFrame(tick);
  }}
  animId = requestAnimationFrame(tick);
}}
document.getElementById('btnHoriz').addEventListener('click', () => startAnim('h'));
document.getElementById('btnVert').addEventListener('click', () => startAnim('v'));
document.getElementById('btnDiag').addEventListener('click', () => startAnim('d'));
document.getElementById('btnStop').addEventListener('click', stopAnim);
document.getElementById('btnUncMode').addEventListener('click', ev => {{
  uncMode = (uncMode === 'before') ? 'after' : 'before';
  ev.target.textContent = (uncMode === 'before') ? '热图：补图前 U(u,v)' : '热图：补图后 U(u,v) (坍缩)';
  drawPad();
}});
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case)));
document.getElementById('dlAfterBtn').addEventListener('click', () => {{
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lastAfterSvg], {{type: 'image/svg+xml'}}));
  a.download = `${{curCase}}_agent17_u${{Math.round(curU*100)}}_v${{Math.round(curV*100)}}.svg`;
  a.click();
}});
switchCase('potion');
</script>
</body>
</html>
"""
    out = ROOT / 'agentic_refinement_showcase.html'
    out.write_text(html)
    print(f'\nSaved Agentic Refinement Showcase: {out} ({out.stat().st_size / (1024*1024):.2f} MB)')


if __name__ == '__main__':
    main()
