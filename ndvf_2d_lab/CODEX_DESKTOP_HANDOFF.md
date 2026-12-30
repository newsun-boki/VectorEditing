# Codex 桌面端接力运行手册：用扩散模型重跑 22 个 2D 案例全流程（Pipeline & 规范）

本文档用于让 **Codex 桌面端** 直接接管并重跑此前由 Codex 盲写 `<svg>` 锚点生成的 **22 个 2D 双属性案例**（`balloon_deflate`、`tree_wilt` + 20 个扩展案例），将其上游锚点全部升级为**单图联生 3×3 扩散模型视觉先验（与 EXP 03 / EXP 07 同级画质）**，然后无缝跑通 **Hybrid v2 + Pure Bottom-Up + Direct Codex 对照 + 60 FPS 展厅打包**。

---

## 一、核心方法与整体 Pipeline（4 阶段）

```
[Stage 1] 扩散模型单图联生 3×3 稀疏视觉锚点 (1024×1024 PNG/JPG)
    ↓  (严格禁止用代码/SVG/PIL画图充数！必须由真实图像扩散模型在单张图内联生 3×3 网格)
[Stage 2] 自动切图对齐 + 5×5 Flow-SDF 稠密中间态先验缓存 (`ingest_diffusion_grid.py`)
    ↓  (输出 data/<case>/gt_3x3/cell_r_c.png, aligned_3x3.png, cache_grid9/prior_5x5.npz)
[Stage 3] Agent 5 类可微宏观运动律骨架对齐 (`agent_plans_20.py` + Step-0 校验)
    ↓  (按新扩散图的真实像素轮廓微调容器壁/锚点坐标，保证宏观轨迹严丝合缝)
[Stage 4] Hybrid v2 端到端 DiffVG 联合优化 (`train_hybrid_v2.py`) + 基线对照 + 60 FPS 展厅打包
```

### 核心算法组成（为什么这套架构有效）
1. **稀疏视觉锚点（Diffusion 3×3 整网联生）**：利用图像扩散模型的自注意力机制在单张图中同步生成 9 个 $(u, v) \in \{0, 0.5, 1\}^2$ 状态，天然锁死跨状态画风、透视、线条粗细与高频物理细节（冰块折光、乳胶褶皱、烟雾雪景）。
2. **自动中间态先验 + 路径交换不确定度**：`prior_2d.py` 通过双向光流（Farnebäck）+ 形状 SDF 融合从 9 锚点合成 5×5 中间先验，并可通过正交路径差值检测高不确定区域。
3. **Agent 5 类可微宏观运动律骨架（`hybrid_v2.py`）**：仅用 5 种通用声明式运动律（`static_poly` 静态锚框、`clipped_fill` 容器液位/排空裁剪、`rigid_track` 刚体平动/旋转/枢轴缩放、`chromatic_poly` 连续色域、`emergent_detail` 涌现细节）保证大位移与液位变化 100% 单调连续、无跨格跳变。
4. **Hybrid v2 高精度分层残差场（`hybrid_v2.py` + `train_hybrid_v2.py`）**：
   - 在 `256×256` 分辨率对 Step-0 误差做复杂度细分抽块（`complexity > 2.35` 自动切分复杂枝干/褶皱，上限 `max_res=160`）；
   - 自动按背景/主体/前景分配 **`bg / mid / fg` 三层深度穿插**（彻底消除残差糊在前景顶层的贴片感）；
   - 残差场启用完整 2D ANOVA 交互项（`mode='ndvf2d'`，`base + main_u + main_v + interact`）与**尺度驱动显隐门控**（半透明鬼影 < 0.3%）；
   - 使用校准后的 4 项 ANOVA 学习率（`scale_logit=0.018`, `drgb=0.018`, `dcenter/rot/harm=0.0085`）与 4 阶段渐进分辨率 `128×1 → 160×1 → 192×2 → 256×2` 共 `360 steps` 端到端联合优化。

---

## 二、固定环境路径

- **项目目录**：`/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab`
- **Python 虚拟环境（内置 PyTorch 2.11 + pydiffvg + OpenCV + Playwright）**：
  `/Users/wuzhu/Documents/ChatGPT/Vector_Editing/obamify_svg_lab/.venv/bin/python`
- **Matplotlib 缓存变量（每次运行必须带上）**：
  `MPLCONFIGDIR=/Users/wuzhu/Documents/ChatGPT/Vector_Editing/obamify_svg_lab/.cache/matplotlib`
- **Node.js（用于 60 FPS 展厅语法与精度校验）**：
  `/Users/wuzhu/.local/state/fnm_multishells/48063_1798429651812/bin/node`
- **训练并发建议**：本机为 CPU 版 PyTorch，每个进程 `torch.set_num_threads(4)`，**同时最多并行 2 个训练进程**。

---

## 三、Stage 1：用扩散模型生成 22 张 3×3 网格图（最关键！）

### 画风与排版铁律（保证与 EXP 07 `potion / cottage / coffee_mug` 一致）
每张图用桌面端原生图像生成工具生成 **1 张 `1024×1024`（1:1 正方形）PNG/JPG**，保存到 `ndvf_2d_lab/diffusion_grids_22/<case_id>_3x3.png`：
- **纯白底（`#ffffff`），严禁画任何分割线、边框、编号或文字标签**；
- 3 行 × 3 列均匀排布，四周与格子之间留干净白边；
- **画风模板**：*"Clean modern flat-vector editorial illustration style (like Dribbble / Kurzgesagt / Apple Weather icons), crisp silhouettes, subtle layered shading, smooth highlights, vibrant cohesive palette, zero outlines or clean subtle vector edges."*
- **构图锁定**：
  - 独立主体/容器类（`align=bottom_anchor`）：主体水平居中、底部锚点位置在 9 格中严格一致；
  - 场景/天色类（`align=circle`）：每个格子都是**完全相同直径的正圆徽章（circular medallion badge）**，地平线/建筑/树干在 9 格中像素级锁定；
- **原案 2 个招牌案例必须附带原始参考图作为视觉条件**：
  - `balloon_deflate` 视觉种子：`/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark/data/balloon/ref_frames/frame_00.png`（及 `frame_10.png`、`frame_20.png`）
  - `tree_wilt` 视觉种子：`/Users/wuzhu/Documents/ChatGPT/Vector_Editing/tree_continuous_svg_exp/ref_frames/frame_00.png`（及 `frame_10.png`、`frame_20.png`）

### 通用 3×3 扩散生图 Prompt 模板（22 个案例的具体状态描述见 `orig2_specs.py` 与 `codex_20_specs.py`）
```text
Create a single 1024x1024 square image showing a clean, evenly-spaced 3x3 grid (3 rows by 3 columns) of a flat-vector editorial illustration of [SCENE NAME] on a pure solid white background (#ffffff).
STRICT LAYOUT RULES:
- NO grid lines, NO borders, NO frames, NO text, NO numbers, NO labels anywhere.
- Exact same visual style, scale, camera angle, and stationary framing in all 9 cells: [STATIONARY SPEC].
- [If medallion=True: Each of the 9 cells is a crisp, identical-size circular medallion badge evenly arranged in a 3x3 grid with generous white margin between circles.]
- Columns change LEFT -> CENTER -> RIGHT along [U_AXIS]:
  * Left column (u=0.0): [u_states[0]]
  * Middle column (u=0.5): [u_states[1]]
  * Right column (u=1.0): [u_states[2]]
- Rows change TOP -> MIDDLE -> BOTTOM along [V_AXIS]:
  * Top row (v=0.0): [v_states[0]]
  * Middle row (v=0.5): [v_states[1]]
  * Bottom row (v=1.0): [v_states[2]]
Make both horizontal and vertical attribute changes unmistakable, physically realistic, and richly detailed (crisp highlights, soft layered shading, authentic folds/leaves/water/glow).
```

### 22 个待重跑案例清单与切图对齐模式

| # | Case ID | 中文名 | 对齐模式 `--align` | 轴向定义（`orig2_specs.py` / `codex_20_specs.py`） |
| :-: | :--- | :--- | :---: | :--- |
| 1 | `balloon_deflate` | **气球漏气皱缩（原案 #1）** | `bottom_anchor` | u: 饱满→半瘪褶皱→干瘪皱缩 × v: 晴蓝→经典红(原案)→紫金星空 |
| 2 | `tree_wilt` | **树木四季枯萎（原案 #2）** | `circle` | u: 盛夏浓绿→金秋落叶→寒冬枯枝 × v: 晴昼(原案)→暖橘黄昏→寒夜微雪 |
| 3 | `thermometer` | 气象温度计 | `bottom_anchor` | u: 水银柱低→中→高 × v: 雪花→多云→烈日 |
| 4 | `battery_charge` | 能量电池 | `bottom_anchor` | u: 电量 15%→55%→95% × v: 节能绿→标准蓝→快充金闪电 |
| 5 | `wine_glass` | 水晶酒杯 | `bottom_anchor` | u: 酒液 20%→55%→85% × v: 白葡→桃红→深红酒 |
| 6 | `fish_tank_rect` | 热带水草缸 | `bottom_anchor` | u: 水位与游鱼上升 × v: 日光→珊瑚→夜光 |
| 7 | `hot_air_balloon` | 高空热气球 | `circle` | u: 气球升空高度 × v: 晴昼→日落→星夜 |
| 8 | `sailboat_sea` | 远航帆船 | `circle` | u: 帆船左→中→右航行 × v: 平静→微风→风暴 |
| 9 | `submarine_dive` | 潜艇深潜 | `circle` | u: 浅海→中层→深渊下潜 × v: 阳光海面→蓝海→深渊探照灯 |
| 10 | `ferris_wheel` | 游乐摩天轮 | `circle` | u: 轮盘 0°→30°→60° 旋转 × v: 晴昼→黄昏→霓虹夜 |
| 11 | `windmill_hill` | 山丘风车 | `circle` | u: 叶片 0°→43°→86° 旋转 × v: 春绿→秋金→冬雪 |
| 12 | `clock_tower` | 钟楼时光 | `circle` | u: 指针 9:00→12:00→3:00 × v: 晨光→夕阳→午夜亮盘 |
| 13 | `sunflower_grow` | 向日葵向阳 | `circle` | u: 幼苗→抽茎→盛放 × v: 晨日→正午→傍晚弧线日 |
| 14 | `cactus_bloom` | 沙漠仙人掌 | `circle` | u: 无花→花苞→盛开冠花 × v: 烈日→落日→沙漠星夜 |
| 15 | `ice_cream_melt` | 甜筒融化 | `bottom_anchor` | u: 完整冰球→融化滴落→大滩融浆 × v: 香草→草莓→薄荷 |
| 16 | `candle_wax` | 烛火燃尽 | `bottom_anchor` | u: 高蜡柱→半燃→短蜡头（反向排空） × v: 未点燃→微焰→炽烈金光 |
| 17 | `teapot_pour` | 功夫茶壶 | `bottom_anchor` | u: 盖闭→微抬轻烟→沸腾蒸汽 × v: 碧螺绿→金乌龙→洛神红 |
| 18 | `traffic_light` | 路口信号灯 | `circle` | u: 红灯→黄灯→绿灯 × v: 白昼→雨暮→深夜光晕 |
| 19 | `snow_globe` | 水晶雪球 | `bottom_anchor` | u: 无雪→微雪→漫天飞雪 × v: 白昼→玫瑰暮→午夜亮窗 |
| 20 | `magic_book` | 魔法古籍 | `bottom_anchor` | u: 合闭→半开→全展 × v: 沉睡→翡翠符文→奥术烈焰 |
| 21 | `desk_lamp` | 台灯光影 | `circle` | u: 灯头偏转与光锥展开 × v: 日间→黄昏→午夜暖光 |
| 22 | `ufo_abduction` | 飞碟夜空 | `circle` | u: 飞碟下降 + 牵引光束升球 × v: 晚霞→暮紫→星夜 |

> 注：已有 10 个高质量扩散案例（`potion, cottage, hourglass, coffee_mug, aquarium, rocket_sky, bonsai, lighthouse, campfire, volcano_time`）的 `data/<case>/` 保持不动，直接复用！

---

## 四、Stage 2–4 一键执行命令

每生成好一批扩散 3×3 网格图（如先测试 `balloon_deflate` 和 `tree_wilt`），按以下顺序运行：

### 1. 切图对齐 + 重建 5×5 Flow-SDF 先验（自动清除旧 Codex 缓存）
```bash
PY=/Users/wuzhu/Documents/ChatGPT/Vector_Editing/obamify_svg_lab/.venv/bin/python
export MPLCONFIGDIR=/Users/wuzhu/Documents/ChatGPT/Vector_Editing/obamify_svg_lab/.cache/matplotlib

$PY /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/ingest_diffusion_grid.py \
    --case balloon_deflate \
    --image /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/diffusion_grids_22/balloon_deflate_3x3.png \
    --align bottom_anchor

$PY /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/ingest_diffusion_grid.py \
    --case tree_wilt \
    --image /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/diffusion_grids_22/tree_wilt_3x3.png \
    --align circle
```
**务必人工或视觉检查 `data/<case>/aligned_3x3.png`！** 确认 9 格无切偏、无多余文字/边框、主体位置跨格锁死。

### 2. 校验并微调 Agent 宏观骨架坐标（Step-0 预览）
由于新扩散图里主体/容器的像素位置可能与旧 Codex 图略有差异，先跑 1 秒 Step-0 预览检查对齐：
```bash
$PY /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/train_hybrid_2d.py \
    --cases balloon_deflate tree_wilt --preview_only
```
查看 `runs/<case>/hybrid_kinematic_res/step0_macro_preview.png` 与 `data/<case>/aligned_3x3.png`：如果 `clipped_fill` 容器壁或 `rigid_track` 锚点有 >10px 偏移，先在 `agent_plans_20.py` 里把对应像素坐标对齐到新扩散图（理想 Step-0 PSNR 在 `17–24 dB`），再开训。

### 3. 训练 Hybrid v2（推荐主方法）+ Pure Bottom-Up 基线
```bash
# Hybrid v2（360 steps, 160 图元三层深度穿插, 完整 2D 交互, 256x2 精修，单案约 5-6 分钟）
$PY /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/train_hybrid_v2.py \
    --cases balloon_deflate tree_wilt --steps 360 --max_res 160

# Pure Bottom-Up 240 图元对照基线（单案约 1.5 分钟）
$PY /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/train_2d.py \
    --case balloon_deflate --mode additive_only --split grid9 --steps 220
$PY /Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_2d_lab/train_2d.py \
    --case tree_wilt --mode additive_only --split grid9 --steps 220
```
*(若要同步更新 `Direct Codex` 对比基线，因为新的 `data/<case>/gt_3x3/cell_1_1.png` 变了，删掉对应 `codex_direct_32/<case>.js` 后重跑 `generate_direct_codex_32.py --cases ...` 与 `eval_direct_codex_32.py --cases ...` 即可。)*

### 4. 重新打包交互展厅并更新汇总页
- 4 案 v2 对照页：`build_hybrid_v2_showcase.py` → `ndvf_2d_lab/hybrid_v2_comparison.html`
- 全量 32 案三路对照页（如需全部升级为 Hybrid v2 展示，把 `build_32case_vs_codex_gallery.py` 改为调用 `load_hybrid_v2` / `export_hybrid_v2_js` 与 `evalHybridUnified` 即可）
- 研究总汇总页：`$PY /Users/wuzhu/Documents/ChatGPT/Vector_Editing/build_research_hub.py` → `ndvf_research_hub.html`

---

## 五、实操避坑备忘（务必遵守）
1. **切图对齐优先级最高**：像 `coffee_mug` / `teapot_pour` / `candle_wax` 这类上方会出现蒸汽/火焰的容器，若 `bottom_anchor` 因顶部蒸汽高度变化导致容器上下缩放跳动，请用固定容器颜色掩码单独算 bbox 对齐（参考 `prepare_2d_cases.py` 里的处理）。
2. **禁止在未清缓存时直接复训**：替换 `gt_3x3/` 后必须走 `ingest_diffusion_grid.py`，确保旧的 `cache_grid9/bank.json` 和 `prior_5x5.npz` 被删掉重建。
3. **保留已校准的 4 项 ANOVA 学习率**：`train_hybrid_v2.py` 里 `scale_logit=0.018`、`drgb=0.018`、`dcenter/rot/harm=0.0085` 已针对 `base + main_u + main_v + interact` 四项求和校准，不要调回 1D 的 `0.04–0.05`（会引起前期 180 步振荡）。
4. **批量推进全部 22 个案例（原案 2 个 + 扩展 20 个）**：建议先从 `balloon_deflate` 和 `tree_wilt` 起步并持续推进至其余 20 个案例全部完成（每生成好一批就顺手跑 `ingest_diffusion_grid.py` → 核对 `aligned_3x3.png` → 微调 `agent_plans_20.py` → 并行 2 路 `train_hybrid_v2.py`），无需中途停顿等待确认。
