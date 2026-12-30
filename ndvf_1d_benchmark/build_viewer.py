"""Build a self-contained 8-case interactive HTML benchmark viewer.

Cases: Tree, Snow, Cabinet, Balloon, Orchid, Turbine, Butterfly, Tiger.
All GIFs, 5-timestep comparison strips, reference frames, and live native SVGs are inlined
directly as data URIs/JSON so the single HTML file works offline anywhere with zero broken links.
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


def build_case_assets(root: Path, case: str):
    gif_size = 152
    strip_size = 176
    case_dir = root / 'data' / case
    out_dir = root / 'assets' / case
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

    m_fixed = load_model(root, case, 'fixed_topo', 'even11')
    m_alpha = load_model(root, case, 'alpha_fade', 'even11')
    m_prior = load_model(root, case, 'ndvf', 'sparse5_prior')
    m_ours = load_model(root, case, 'ndvf', 'even11')

    # 1. Synchronized 5-panel animated GIF (21-step pingpong, palette optimized)
    gif_frames = []
    with torch.no_grad():
        for k in range(21):
            t = k / 20.0
            im_ref = refs_gif[k]
            im_fixed = (m_fixed.render(t, size=gif_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            im_alpha = (m_alpha.render(t, size=gif_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            im_prior = (m_prior.render(t, size=gif_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
            im_ours = (m_ours.render(t, size=gif_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)

            panels = [
                add_header(im_ref, f'Ref (t={t:.2f})'),
                add_header(im_fixed, 'Fixed-Topo'),
                add_header(im_alpha, 'Alpha-Fade'),
                add_header(im_prior, 'Ours (5-KF+P)'),
                add_header(im_ours, 'Ours (even11)'),
            ]
            sep = np.full((panels[0].shape[0], 2, 3), 225, dtype=np.uint8)
            row = np.hstack([panels[0], sep, panels[1], sep, panels[2], sep, panels[3], sep, panels[4]])
            gif_frames.append(Image.fromarray(row).convert('P', palette=Image.ADAPTIVE, colors=96))

    pingpong = gif_frames + gif_frames[-2:0:-1]
    gif_path = out_dir / 'comparison_5way.gif'
    pingpong[0].save(gif_path, save_all=True, append_images=pingpong[1:], duration=85, loop=0, optimize=True)

    # 2. 5-timestep static strip
    ts_show = [0.0, 0.25, 0.45, 0.75, 1.0]
    rows_strip = []
    with torch.no_grad():
        for label, mdl in [
            ('Reference', None),
            ('Fixed-Topo', m_fixed),
            ('Alpha-Fade', m_alpha),
            ('Ours (5-KF+P)', m_prior),
            ('Ours (even11)', m_ours),
        ]:
            row_imgs = []
            for t in ts_show:
                idx = int(round(t * 20))
                im = refs_strip[idx] if mdl is None else (mdl.render(t, size=strip_size, samples=2, seed=7)[0].numpy() * 255).clip(0, 255).astype(np.uint8)
                tag = f'{label} · t={t:.2f}' + ('*' if idx % 2 == 1 else '')
                row_imgs.append(add_header(im, tag))
            rows_strip.append(np.hstack(row_imgs))
    strip_path = out_dir / 'comparison_strip_5t.png'
    cv.imwrite(str(strip_path), cv.cvtColor(np.vstack(rows_strip), cv.COLOR_RGB2BGR))

    # 3. Export 21 live native SVG frames for interactive slider
    live = {'t': [], 'ref': [], 'fixed': [], 'alpha': [], 'prior': [], 'ours': []}
    for k in range(21):
        t = k / 20.0
        live['t'].append(round(t, 4))
        live['ref'].append(ref_uris[k])
        for key, mdl in [('fixed', m_fixed), ('alpha', m_alpha), ('prior', m_prior), ('ours', m_ours)]:
            s, n_act = mdl.export_svg(t, view_size=320)
            live[key].append({'svg': s, 'paths': n_act})

    # 4. Load metrics
    metrics = {}
    for key, rname in [
        ('fixed', 'fixed_topo_even11'),
        ('alpha', 'alpha_fade_even11'),
        ('prior', 'ndvf_sparse5_prior'),
        ('ours', 'ndvf_even11'),
    ]:
        metrics[key] = json.loads((root / 'runs' / case / rname / 'metrics.json').read_text())

    print(f'[{case:9s}] gif={gif_path.stat().st_size/1024:5.0f}KB, strip={strip_path.stat().st_size/1024:4.0f}KB')
    return {
        'live': live,
        'gif_uri': file_to_data_uri(gif_path, 'image/gif'),
        'strip_uri': file_to_data_uri(strip_path, 'image/png'),
        'metrics': metrics,
    }


def main():
    root = Path('/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark')
    case_meta = [
        ('tree', '落叶树 · 落叶与枯枝显露 (svg_027)', '拓扑分裂 + 遮挡显露'),
        ('snow', '云雨 · 雨滴结晶变雪花 (svg_032)', '几何相变'),
        ('cabinet', '三门柜 · 开门与层板显露 (svg_053)', '铰链运动 + 内部遮挡'),
        ('balloon', '气球 · 放气褶皱与塌缩 (svg_035)', '大弹性形变'),
        ('orchid', '兰花 · 花瓣枯萎与凋落 (svg_074)', '外观老化 + 掉瓣'),
        ('turbine', '风车 · 表面结冰与覆盖 (svg_067)', '机械结构 + 表面积霜'),
        ('butterfly', '蝴蝶 · 3D 翅膀合拢 (svg_079)', '压力测试：粗描边 + 3D 透视'),
        ('tiger', '老虎 · 肖像变老与毛色泛灰 (svg_080)', '压力测试：高频细毛 + 335 图元'),
    ]

    all_cases = {}
    for cid, title, tag in case_meta:
        d = build_case_assets(root, cid)
        d['title'] = title
        d['tag'] = tag
        all_cases[cid] = d

    # Build unified 8-case summary table rows + aggregate averages
    table_rows = []
    agg = {k: {'tr': [], 'ho': [], 'iou': [], 'gh': [], 'jmp': [], 'pth': []} for k in ['fixed', 'alpha', 'prior', 'ours']}
    for cid, title, tag in case_meta:
        ms = all_cases[cid]['metrics']
        for mkey, mlabel in [
            ('fixed', 'Fixed-Topo (even11)'),
            ('alpha', 'Alpha Cross-Fade (even11)'),
            ('prior', 'Ours (5-KF + Flow-SDF Prior)'),
            ('ours', 'Ours (even11)'),
        ]:
            m = ms[mkey]
            agg[mkey]['tr'].append(m['train']['psnr'])
            agg[mkey]['ho'].append(m['heldout']['psnr'])
            agg[mkey]['iou'].append(m['heldout']['fg_iou'])
            agg[mkey]['gh'].append(m['mean_ghost_area_ratio'] * 100.0)
            agg[mkey]['jmp'].append(m['peak_to_mean_jump_41'])
            agg[mkey]['pth'].append(m['mean_active_paths'])
            hl = ' class="hl"' if mkey == 'prior' else (' class="hl2"' if mkey == 'ours' else '')
            table_rows.append(
                f"<tr{hl}><td>{cid.upper()}</td><td>{mlabel}</td>"
                f"<td>{m['train']['psnr']:.2f} dB</td>"
                f"<td>{m['heldout']['psnr']:.2f} dB</td>"
                f"<td>{m['heldout']['fg_iou']:.4f}</td>"
                f"<td>{m['mean_ghost_area_ratio']*100:.2f}% (max {m['max_ghost_area_ratio']*100:.1f}%)</td>"
                f"<td>{m['peak_to_mean_jump_41']:.2f}</td>"
                f"<td>{m['mean_active_paths']:.1f}</td></tr>"
            )

    # Append 8-case average summary rows
    for mkey, mlabel in [
        ('fixed', 'Fixed-Topo (even11)'),
        ('alpha', 'Alpha Cross-Fade (even11)'),
        ('prior', 'Ours (5-KF + Flow-SDF Prior)'),
        ('ours', 'Ours (even11)'),
    ]:
        a = agg[mkey]
        hl = ' class="avg-hl"' if mkey in ('prior', 'ours') else ' class="avg"'
        table_rows.append(
            f"<tr{hl}><td><b>8-CASE AVG</b></td><td><b>{mlabel}</b></td>"
            f"<td><b>{np.mean(a['tr']):.2f} dB</b></td>"
            f"<td><b>{np.mean(a['ho']):.2f} dB</b></td>"
            f"<td><b>{np.mean(a['iou']):.4f}</b></td>"
            f"<td><b>{np.mean(a['gh']):.2f}%</b></td>"
            f"<td><b>{np.mean(a['jmp']):.2f}</b></td>"
            f"<td><b>{np.mean(a['pth']):.1f}</b></td></tr>"
        )

    tab_buttons = "\n  ".join(
        f'<button class="tab{" active" if i==0 else ""}" data-case="{cid}">{title.split(" · ")[0]} <span class="subtag">{tag}</span></button>'
        for i, (cid, title, tag) in enumerate(case_meta)
    )

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>8 案例连续矢量形变统一基准对照（Tree · Snow · Cabinet · Balloon · Orchid · Turbine · Butterfly · Tiger）</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 1280px; margin: 20px auto; padding: 0 20px; color: #1f2328; background: #fafafa; }}
  h1 {{ font-size: 21px; margin-bottom: 5px; }}
  .sub {{ color: #57606a; font-size: 13.5px; margin-bottom: 14px; }}
  .tabs {{ display: flex; gap: 7px; margin-bottom: 14px; flex-wrap: wrap; }}
  .tab {{ padding: 7px 12px; border: 1px solid #d0d7de; border-radius: 8px; background: #fff; cursor: pointer; font-size: 13px; font-weight: 600; display: flex; flex-direction: column; align-items: flex-start; gap: 2px; }}
  .tab .subtag {{ font-size: 11px; font-weight: 400; color: #57606a; }}
  .tab.active {{ background: #1f2328; color: #fff; border-color: #1f2328; }}
  .tab.active .subtag {{ color: #cbd5e1; }}
  .card {{ background: #fff; border: 1px solid #e1e4e8; border-radius: 10px; padding: 15px 18px; margin-bottom: 16px; }}
  .grid5 {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; }}
  @media (max-width: 960px) {{ .grid5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .panel {{ border: 1px solid #e1e4e8; border-radius: 8px; overflow: hidden; background: #fff; }}
  .panel-hdr {{ background: #f6f8fa; border-bottom: 1px solid #eaecef; padding: 6px 9px; font-size: 12px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
  .panel-hdr span.badge {{ font-weight: 400; color: #57606a; font-size: 11px; }}
  .stage {{ aspect-ratio: 1 / 1; width: 100%; display: flex; align-items: center; justify-content: center; background: #fff; }}
  .stage svg, .stage img {{ width: 100%; height: 100%; display: block; object-fit: contain; }}
  .bar {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-top: 12px; }}
  input[type=range] {{ flex: 1; min-width: 220px; }}
  button {{ padding: 6px 13px; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #f3f4f6; }}
  button.primary {{ background: #1f2328; color: #fff; border-color: #1f2328; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th, td {{ padding: 6px 9px; border-bottom: 1px solid #eaecef; text-align: right; }}
  th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f6f8fa; font-weight: 600; }}
  tr.hl {{ background: #f0fdf4; }}
  tr.hl2 {{ background: #f8fafc; }}
  tr.avg {{ background: #f6f8fa; border-top: 2px solid #cbd5e1; }}
  tr.avg-hl {{ background: #dcfce7; }}
  .img-full {{ width: 100%; border-radius: 6px; border: 1px solid #e1e4e8; display: block; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11.5px; background: #eef2ff; color: #3730a3; margin-left: 6px; }}
  .pill.unseen {{ background: #fff7ed; color: #9a3412; }}
</style>
</head>
<body>
<h1>8 案例连续矢量形变统一基准（零类别规则 · 统一超参）</h1>
<div class="sub">涵盖 8 种不同图形演变类型（6 类常规状态变化 + 2 类细描边/高频压力测试）。单文件自包含 HTML，全部动图、对比图与实时原生 SVG 均已内嵌。</div>

<div class="tabs">
  {tab_buttons}
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">
    <span id="caseTitle">-</span> · 进度 t = <span id="tVal">0.00</span>
    <span id="splitTag" class="pill">训练帧</span>
  </div>
  <div class="grid5">
    <div class="panel"><div class="panel-hdr"><span>Generated Ref</span><span class="badge">目标参考</span></div><div class="stage"><img id="stRef" alt="ref"/></div></div>
    <div class="panel"><div class="panel-hdr"><span>Fixed-Topo</span><span class="badge" id="cntFixed">-</span></div><div class="stage" id="stFixed"></div></div>
    <div class="panel"><div class="panel-hdr"><span>Alpha-Fade</span><span class="badge" id="cntAlpha">-</span></div><div class="stage" id="stAlpha"></div></div>
    <div class="panel"><div class="panel-hdr"><span>Ours (5-KF+Prior)</span><span class="badge" id="cntPrior">-</span></div><div class="stage" id="stPrior"></div></div>
    <div class="panel"><div class="panel-hdr"><span>Ours (even11)</span><span class="badge" id="cntOurs">-</span></div><div class="stage" id="stOurs"></div></div>
  </div>
  <div class="bar">
    <button id="playBtn" class="primary">播放 / 暂停</button>
    <input type="range" id="slider" min="0" max="20" value="0"/>
    <button id="dlPriorBtn">导出当前帧 5-KF+Prior SVG</button>
    <button id="dlBtn">导出当前帧 even11 SVG</button>
  </div>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">五路同步连续动图对照（Ref · Fixed-Topo · Alpha-Fade · Ours 5-KF+Prior · Ours even11）</div>
  <img id="gifImg" class="img-full" alt="5-way animated comparison"/>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:10px;">关键时刻与未见中间态静态对比（带 * 为 even11 训练中未见的留出帧）</div>
  <img id="stripImg" class="img-full" alt="5-timestep comparison strip"/>
</div>

<div class="card">
  <div style="font-weight:600;margin-bottom:8px;">8 案例统一评测汇总（256×256 渲染评测，相同代码与超参数）</div>
  <table>
    <thead>
      <tr>
        <th>案例</th><th>方法</th><th>训练帧 PSNR ↑</th><th>未见帧 PSNR ↑</th><th>未见帧前景 IoU ↑</th><th>半透明鬼影占比 ↓</th><th>41 步跳变峰均比 ↓</th><th>平均活跃路径</th>
      </tr>
    </thead>
    <tbody>
      {"".join(table_rows)}
    </tbody>
  </table>
</div>

<script>
const DATA = {json.dumps(all_cases)};
let curCase = 'tree';
let timer = null, dir = 1;
const slider = document.getElementById('slider');
const tVal = document.getElementById('tVal');
const splitTag = document.getElementById('splitTag');
const caseTitle = document.getElementById('caseTitle');
const gifImg = document.getElementById('gifImg');
const stripImg = document.getElementById('stripImg');

function renderFrame(idx) {{
  const C = DATA[curCase];
  const L = C.live;
  const t = L.t[idx];
  tVal.textContent = t.toFixed(2);
  const unseen = (idx % 2 === 1);
  splitTag.textContent = unseen ? '未见留出帧' : '训练帧';
  splitTag.className = unseen ? 'pill unseen' : 'pill';
  document.getElementById('stRef').src = L.ref[idx];
  document.getElementById('stFixed').innerHTML = L.fixed[idx].svg;
  document.getElementById('stAlpha').innerHTML = L.alpha[idx].svg;
  document.getElementById('stPrior').innerHTML = L.prior[idx].svg;
  document.getElementById('stOurs').innerHTML = L.ours[idx].svg;
  document.getElementById('cntFixed').textContent = L.fixed[idx].paths + ' paths';
  document.getElementById('cntAlpha').textContent = L.alpha[idx].paths + ' paths';
  document.getElementById('cntPrior').textContent = L.prior[idx].paths + ' paths';
  document.getElementById('cntOurs').textContent = L.ours[idx].paths + ' paths';
}}

function switchCase(cid) {{
  curCase = cid;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.case === cid));
  const C = DATA[curCase];
  caseTitle.textContent = C.title;
  gifImg.src = C.gif_uri;
  stripImg.src = C.strip_uri;
  renderFrame(parseInt(slider.value, 10));
}}

document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => switchCase(b.dataset.case)));
slider.addEventListener('input', () => renderFrame(parseInt(slider.value, 10)));
document.getElementById('playBtn').addEventListener('click', () => {{
  if (timer) {{ clearInterval(timer); timer = null; return; }}
  timer = setInterval(() => {{
    let v = parseInt(slider.value, 10) + dir;
    if (v >= 20) {{ v = 20; dir = -1; }}
    if (v <= 0) {{ v = 0; dir = 1; }}
    slider.value = v;
    renderFrame(v);
  }}, 140);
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
document.getElementById('dlBtn').addEventListener('click', () => downloadSvg('ours'));
document.getElementById('dlPriorBtn').addEventListener('click', () => downloadSvg('prior'));

switchCase('tree');
</script>
</body>
</html>
"""
    out_html = root / 'index.html'
    out_html.write_text(html)
    print(f'Saved 8-case viewer {out_html} ({out_html.stat().st_size / (1024*1024):.2f} MB)')
    print('\n=== 8-CASE AVERAGES ===')
    for mkey, mlabel in [
        ('fixed', 'Fixed-Topo (even11)'),
        ('alpha', 'Alpha Cross-Fade (even11)'),
        ('prior', 'Ours (5-KF + Prior)'),
        ('ours', 'Ours (even11)'),
    ]:
        a = agg[mkey]
        print(f"  {mlabel:28s}: Train={np.mean(a['tr']):5.2f}dB, HeldOut={np.mean(a['ho']):5.2f}dB, "
              f"IoU={np.mean(a['iou']):.4f}, Ghost={np.mean(a['gh']):5.2f}%, Jump={np.mean(a['jmp']):.2f}, Paths={np.mean(a['pth']):5.1f}")


if __name__ == '__main__':
    main()
