"""Generate self-contained interactive HTML viewer (all images & SVGs inlined as data URIs)."""
import base64
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
import torch

from ndvf_model import NeuralDynamicVectorField


def load_model(root: Path, run_name: str, mode: str):
    bank = json.loads((root / 'init_bank.json').read_text())
    if mode == 'fixed_topo':
        prims = [p for p in bank['primitives'] if p['presence'][0] > 0.5]
    else:
        prims = bank['primitives']
    init_pts = np.array([p['pts'] for p in prims], dtype=np.float32)
    init_colors = np.array([p['color'] for p in prims], dtype=np.float32)
    presence = np.array([p['presence'] for p in prims], dtype=np.float32)
    kf_colors = [p.get('kf_color', {}) for p in prims]
    key_ts = np.array(bank['key_ts'], dtype=np.float32)

    m = NeuralDynamicVectorField(
        init_pts=init_pts,
        init_colors=init_colors,
        presence=presence,
        key_ts=key_ts,
        kf_colors=kf_colors,
        mode=mode,
        n_layers=4,
        n_knots=9,
    )
    m.load_state_dict(torch.load(root / 'runs' / run_name / 'model.pt', map_location='cpu'))
    m.use_hard_order = True
    m.eval()
    return m


def add_header(img_rgb: np.ndarray, title: str, header_h: int = 28) -> np.ndarray:
    H, W = img_rgb.shape[:2]
    out = np.full((H + header_h, W, 3), 248, dtype=np.uint8)
    out[header_h:] = img_rgb
    out[header_h - 1] = 220
    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    draw.text((10, 7), title, fill=(35, 35, 35))
    return np.array(pil)


def file_to_data_uri(path: Path, mime: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime};base64,{b64}'


def main():
    root = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/tree_continuous_svg_exp')
    size = 224

    # Load 21 reference frames (plus base64 PNG URIs for the live 4-way stage)
    refs = []
    ref_uris = []
    for i in range(21):
        p = root / 'ref_frames' / f'frame_{i:02d}.png'
        bgr = cv.imread(str(p))
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        small = cv.resize(rgb, (size, size), interpolation=cv.INTER_AREA)
        refs.append(small)
        ok, enc = cv.imencode('.png', cv.cvtColor(small, cv.COLOR_RGB2BGR))
        assert ok
        ref_uris.append('data:image/png;base64,' + base64.b64encode(enc.tobytes()).decode('ascii'))

    m_ours = load_model(root, 'ndvf_nodepth_even11', 'ndvf')
    m_alpha = load_model(root, 'alpha_fade_even11', 'alpha_fade')
    m_fixed = load_model(root, 'fixed_topo_even11', 'fixed_topo')
    m_sparse = load_model(root, 'ndvf_sparse5', 'ndvf')

    # 1. Build 4-way synchronized comparison GIF (41 frames ping-pong, palette-optimized for fast loading)
    gif_frames = []
    with torch.no_grad():
        for k in range(41):
            t = k / 40.0
            ref_idx = min(20, int(round(t * 20)))
            im_ref = refs[ref_idx]
            im_fixed = (m_fixed.render(t, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            im_alpha = (m_alpha.render(t, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            im_ours = (m_ours.render(t, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)

            panels = [
                add_header(im_ref, f'Generated Ref (t={t:.2f})'),
                add_header(im_fixed, 'Fixed-Topo DiffVG'),
                add_header(im_alpha, 'Alpha Cross-Fade'),
                add_header(im_ours, 'Ours (NDVF)'),
            ]
            sep = np.full((panels[0].shape[0], 2, 3), 225, dtype=np.uint8)
            row = np.hstack([panels[0], sep, panels[1], sep, panels[2], sep, panels[3]])
            gif_frames.append(Image.fromarray(row).convert('P', palette=Image.ADAPTIVE, colors=128))

    pingpong = gif_frames + gif_frames[-2:0:-1]
    gif_path = root / 'comparison_4way.gif'
    pingpong[0].save(
        gif_path,
        save_all=True,
        append_images=pingpong[1:],
        duration=55,
        loop=0,
        optimize=True,
    )
    print(f'Saved {gif_path.name} ({gif_path.stat().st_size / 1024:.1f} KB)')

    # 2. Build 5-timestep strip comparing all methods
    ts_show = [0.0, 0.25, 0.45, 0.75, 1.0]
    models_list = [
        ('Reference', None),
        ('Fixed-Topo', m_fixed),
        ('Alpha-Fade', m_alpha),
        ('Ours (5-KF)', m_sparse),
        ('Ours (NDVF)', m_ours),
    ]
    rows_strip = []
    with torch.no_grad():
        for label, mdl in models_list:
            row_imgs = []
            for t in ts_show:
                idx = int(round(t * 20))
                if mdl is None:
                    im = refs[idx]
                else:
                    im = (mdl.render(t, size=size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
                tag = f'{label} · t={t:.2f}' + ('*' if idx % 2 == 1 else '')
                row_imgs.append(add_header(im, tag))
            rows_strip.append(np.hstack(row_imgs))
    strip = np.vstack(rows_strip)
    strip_path = root / 'comparison_strip_5t.png'
    cv.imwrite(str(strip_path), cv.cvtColor(strip, cv.COLOR_RGB2BGR))
    print(f'Saved {strip_path.name} ({strip_path.stat().st_size / 1024:.1f} KB)')

    # 3. Export 21 synchronized live native SVG frames for ALL 4 models
    live_data = {'t': [], 'ref': [], 'fixed': [], 'alpha': [], 'sparse5': [], 'ours': []}
    for k in range(21):
        t = k / 20.0
        live_data['t'].append(round(t, 4))
        live_data['ref'].append(ref_uris[k])
        for key, mdl in [('fixed', m_fixed), ('alpha', m_alpha), ('sparse5', m_sparse), ('ours', m_ours)]:
            s, n_act = mdl.export_svg(t, view_size=320)
            live_data[key].append({'svg': s, 'paths': n_act})

    # Load all metrics
    run_names = ['fixed_topo_even11', 'alpha_fade_even11', 'ndvf_sparse5', 'ndvf_even11_v3', 'ndvf_nodepth_even11']
    summary = {rn: json.loads((root / 'runs' / rn / 'metrics.json').read_text()) for rn in run_names}

    # Inline ALL images as base64 data URIs so HTML works everywhere with zero broken links!
    gif_uri = file_to_data_uri(gif_path, 'image/gif')
    strip_uri = file_to_data_uri(strip_path, 'image/png')

    table_rows = "".join(
        f"<tr><td>{name}</td>"
        f"<td>{m['train']['psnr']:.2f} dB</td>"
        f"<td>{m['heldout']['psnr']:.2f} dB</td>"
        f"<td>{m['heldout']['fg_iou']:.4f}</td>"
        f"<td>{m['mean_ghost_area_ratio']*100:.2f}% (max {m['max_ghost_area_ratio']*100:.1f}%)</td>"
        f"<td>{m['peak_to_mean_jump_41']:.2f}</td>"
        f"<td>{m['mean_active_paths']:.1f}</td></tr>"
        for name, m in [
            ('Fixed-Topo DiffVG (even11)', summary['fixed_topo_even11']),
            ('Alpha Cross-Fade (even11)', summary['alpha_fade_even11']),
            ('Ours NDVF (仅 5 关键帧)', summary['ndvf_sparse5']),
            ('Ours NDVF + 均匀深度层学习 (even11)', summary['ndvf_even11_v3']),
            ('Ours NDVF (面积序 + 几何尺度, even11)', summary['ndvf_nodepth_even11']),
        ]
    )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>落叶树连续 SVG 形变实验（NDVF + DiffVG）</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1180px; margin: 24px auto; padding: 0 20px; color: #1f2328; background: #fafafa; }}
  h1 {{ font-size: 22px; margin-bottom: 6px; }}
  .sub {{ color: #57606a; font-size: 14px; margin-bottom: 18px; }}
  .card {{ background: #fff; border: 1px solid #e1e4e8; border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 820px) {{ .grid4 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .panel {{ border: 1px solid #e1e4e8; border-radius: 8px; overflow: hidden; background: #fff; }}
  .panel-hdr {{ background: #f6f8fa; border-bottom: 1px solid #eaecef; padding: 7px 10px; font-size: 12.5px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
  .panel-hdr span.badge {{ font-weight: 400; color: #57606a; font-size: 11.5px; }}
  .stage {{ aspect-ratio: 1 / 1; width: 100%; display: flex; align-items: center; justify-content: center; background: #fff; }}
  .stage svg, .stage img {{ width: 100%; height: 100%; display: block; object-fit: contain; }}
  .bar {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 14px; }}
  input[type=range] {{ flex: 1; min-width: 220px; }}
  button {{ padding: 6px 13px; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #f3f4f6; }}
  button.primary {{ background: #1f2328; color: #fff; border-color: #1f2328; }}
  button.primary:hover {{ background: #32383f; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #eaecef; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f6f8fa; font-weight: 600; }}
  .img-full {{ width: 100%; border-radius: 6px; border: 1px solid #e1e4e8; display: block; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11.5px; background: #eef2ff; color: #3730a3; margin-left: 6px; }}
  .pill.unseen {{ background: #fff7ed; color: #9a3412; }}
</style>
</head>
<body>
<h1>落叶树连续 SVG 形变实验（NDVF + DiffVG）</h1>
<div class="sub">单文件离线页面（所有图片和原生 SVG 已内嵌，不依赖外部路径）。拖动下方滑块可四路同步对比实时渲染的原生 SVG DOM。</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">
    四路实时交互对比 · 进度 t = <span id="tVal">0.00</span>
    <span id="splitTag" class="pill">训练帧</span>
  </div>
  <div class="grid4">
    <div class="panel">
      <div class="panel-hdr"><span>Generated Ref</span><span class="badge">目标光栅参考</span></div>
      <div class="stage"><img id="stRef" alt="reference"/></div>
    </div>
    <div class="panel">
      <div class="panel-hdr"><span>Fixed-Topo DiffVG</span><span class="badge" id="cntFixed">-</span></div>
      <div class="stage" id="stFixed"></div>
    </div>
    <div class="panel">
      <div class="panel-hdr"><span>Alpha Cross-Fade</span><span class="badge" id="cntAlpha">-</span></div>
      <div class="stage" id="stAlpha"></div>
    </div>
    <div class="panel">
      <div class="panel-hdr"><span>Ours (NDVF · 原生 SVG)</span><span class="badge" id="cntOurs">-</span></div>
      <div class="stage" id="stOurs"></div>
    </div>
  </div>
  <div class="bar">
    <button id="playBtn" class="primary">播放 / 暂停</button>
    <input type="range" id="slider" min="0" max="20" value="0"/>
    <button id="dlBtn">导出当前帧 Ours SVG</button>
  </div>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">四路同步动画对照（Generated Ref · Fixed-Topo DiffVG · Alpha Cross-Fade · Ours NDVF）</div>
  <img class="img-full" src="{gif_uri}" alt="Four-way comparison GIF"/>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">关键时刻与未见中间态对比（带 * 为训练中未见的留出帧）</div>
  <img class="img-full" src="{strip_uri}" alt="5-timestep comparison strip"/>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:8px;">定量指标汇总（256×256 渲染评测）</div>
  <table>
    <thead>
      <tr>
        <th>方法</th><th>训练帧 PSNR ↑</th><th>未见帧 PSNR ↑</th><th>未见帧前景 IoU ↑</th><th>半透明鬼影占比 ↓</th><th>41 步跳变峰均比 ↓</th><th>平均活跃路径</th>
      </tr>
    </thead>
    <tbody>
      {table_rows}
    </tbody>
  </table>
</div>

<script>
const LIVE = {json.dumps(live_data)};
const slider = document.getElementById('slider');
const tVal = document.getElementById('tVal');
const splitTag = document.getElementById('splitTag');
const stRef = document.getElementById('stRef');
const stFixed = document.getElementById('stFixed');
const stAlpha = document.getElementById('stAlpha');
const stOurs = document.getElementById('stOurs');
const cntFixed = document.getElementById('cntFixed');
const cntAlpha = document.getElementById('cntAlpha');
const cntOurs = document.getElementById('cntOurs');
let timer = null, dir = 1;

function show(idx) {{
  const t = LIVE.t[idx];
  tVal.textContent = t.toFixed(2);
  const unseen = (idx % 2 === 1);
  splitTag.textContent = unseen ? '未见留出帧' : '训练帧';
  splitTag.className = unseen ? 'pill unseen' : 'pill';
  stRef.src = LIVE.ref[idx];
  stFixed.innerHTML = LIVE.fixed[idx].svg;
  stAlpha.innerHTML = LIVE.alpha[idx].svg;
  stOurs.innerHTML = LIVE.ours[idx].svg;
  cntFixed.textContent = LIVE.fixed[idx].paths + ' paths';
  cntAlpha.textContent = LIVE.alpha[idx].paths + ' paths';
  cntOurs.textContent = LIVE.ours[idx].paths + ' paths';
}}
slider.addEventListener('input', () => show(parseInt(slider.value, 10)));
document.getElementById('playBtn').addEventListener('click', () => {{
  if (timer) {{ clearInterval(timer); timer = null; return; }}
  timer = setInterval(() => {{
    let v = parseInt(slider.value, 10) + dir;
    if (v >= 20) {{ v = 20; dir = -1; }}
    if (v <= 0) {{ v = 0; dir = 1; }}
    slider.value = v;
    show(v);
  }}, 140);
}});
document.getElementById('dlBtn').addEventListener('click', () => {{
  const idx = parseInt(slider.value, 10);
  const blob = new Blob([LIVE.ours[idx].svg], {{type: 'image/svg+xml'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `tree_ndvf_t${{Math.round(LIVE.t[idx]*100).toString().padStart(3,'0')}}.svg`;
  a.click();
}});
show(0);
</script>
</body>
</html>
"""
    out_html = root / 'index.html'
    out_html.write_text(html)
    print(f'Saved self-contained {out_html.name} ({out_html.stat().st_size / (1024*1024):.2f} MB)')


if __name__ == '__main__':
    main()
