"""Generate clean Google Docs batch JSON for the bilingual SIGGRAPH Method subsection."""
import json
from pathlib import Path

FONT_BODY = "Georgia"
FONT_HEAD = "Arial"
FONT_EQ = "Cambria Math"
COLOR_TEXT = "#1f2328"
COLOR_MUTED = "#57606a"
COLOR_ACCENT = "#1d7a6c"
EQ_BG = "#f6f8fa"


def para(runs, space_above=0, space_below=8, alignment="JUSTIFIED", bg=None, indent=0):
    clean_runs = []
    for r in runs:
        item = {
            "text": r["text"],
            "bold": r.get("bold", False),
            "italic": r.get("italic", False),
            "font_family": r.get("font_family", FONT_BODY),
            "font_size": r.get("font_size", 10.5),
            "text_color": r.get("text_color", COLOR_TEXT),
        }
        clean_runs.append(item)
    op = {
        "op": "rich-text",
        "runs": clean_runs,
        "alignment": alignment,
        "line_spacing": 122,
        "space_above": space_above,
        "space_below": space_below,
    }
    if bg:
        op["paragraph_bg_color"] = bg
    if indent:
        op["indent_start"] = indent
        op["indent_end"] = indent
    return op


def eq_block(formula: str, num: str):
    return para(
        [
            {"text": formula + "        ", "italic": False, "font_family": FONT_BODY, "font_size": 10.5, "text_color": COLOR_TEXT},
            {"text": f"({num})", "bold": False, "italic": False, "font_family": FONT_HEAD, "font_size": 9.5, "text_color": COLOR_MUTED},
        ],
        space_above=4,
        space_below=8,
        alignment="CENTER",
        bg=EQ_BG,
        indent=18,
    )


def build_ops():
    ops = [
        {
            "op": "set-default-style",
            "font_family": FONT_BODY,
            "font_size": 10.5,
            "text_color": COLOR_TEXT,
            "line_spacing": 122,
        },
        {
            "op": "heading",
            "level": "1",
            "text": "3.2 Continuous Vector Consolidation for Single-Attribute Transitions",
            "font_family": FONT_HEAD,
            "font_size": 16,
            "bold": True,
            "text_color": COLOR_TEXT,
            "space_above": 4,
            "space_below": 4,
        },
        para(
            [{"text": "单属性变化的连续矢量整合 · ACM SIGGRAPH Method Subsection (English & Chinese)", "font_family": FONT_HEAD, "font_size": 9.5, "text_color": COLOR_MUTED}],
            space_above=0,
            space_below=10,
            alignment="START",
        ),
        # Image will be inserted directly after the subtitle above, right above this caption!
        para(
            [
                {"text": "Fig. 1. Single-attribute continuous vector consolidation. ", "bold": True, "font_family": FONT_HEAD, "font_size": 9.0, "text_color": COLOR_TEXT},
                {
                    "text": "Given only M = 5 sparse states with incompatible topologies (a), we construct a class-agnostic shared bank of closed quadratic B-spline primitives (b) and parameterize their continuous trajectories via a shared displacement field and per-primitive cubic B-splines whose visibility is driven by geometric scale rather than opacity blending (c). Joint differentiable rasterization supervised by the observed states and an automatic Flow–SDF intermediate prior reduces semi-transparent ghosting from 28.5% to 0.49% (d), yielding compact, continuously editable native SVG outputs across all t ∈ [0, 1] (e).",
                    "font_family": FONT_HEAD,
                    "font_size": 9.0,
                    "text_color": COLOR_MUTED,
                },
            ],
            space_above=4,
            space_below=12,
            alignment="JUSTIFIED",
        ),
        # ---------------- ENGLISH SECTION ----------------
        para([
            {
                "text": "Given a source vector graphic and a sparse set of M independently generated states {I₁, …, Iₘ} sampled along a normalized attribute coordinate t ∈ [0, 1] (with t₁ = 0 and tₘ = 1), our goal is to recover a single continuous, editable vector representation V(t) that reproduces the observed states and synthesizes plausible, crisp transitions at any unobserved t ∈ [0, 1]. Directly deforming the source SVG's fixed path set cannot introduce newly emerging structures such as exposed branches or detached leaves, whereas linearly interpolating unmatched paths across independent states degrades into semi-transparent cross-fading. To resolve both limitations without category-specific rules, we consolidate the sparse states into a unified bank of smooth vector primitives and optimize their continuous motion, geometric scale, and appearance jointly via differentiable vector rasterization (Fig. 1)."
            }
        ]),
        para([
            {"text": "Shared Primitive Initialization. ", "bold": True},
            {
                "text": "Rather than enforcing one-to-one path correspondence across states with incompatible topologies, we construct a shared bank of N closed C¹-smooth quadratic B-spline primitives (each parameterized by K = 12 control points, where consecutive control-point midpoints serve as on-curve endpoints). For each observed state Iₘ, we separate foreground regions from the background, cluster foreground pixels in CIELAB color space, and extract connected color components. To keep each primitive geometrically simple while avoiding artificial seams on compact shapes, we evaluate each component's isoperimetric complexity γ = P² / (4πA) (perimeter P, area A): compact single-body shapes (γ ≤ 2.35) are kept intact as a single contour, whereas branching or multi-lobed regions (γ > 2.35) are subdivided via spatial k-means with slight boundary overlap. Contours are resampled uniformly by arc length and consolidated across the M states by merging pairs with high spatial overlap and compatible color, recording each primitive's presence mask and keyframe colors. Primitives are ordered back-to-front by area as a generic painter's initialization."
            },
        ]),
        para([
            {"text": "Continuous Deformation and Scale-Driven Visibility. ", "bold": True},
            {
                "text": "Each primitive i ∈ {1, …, N} is defined by a canonical center cᵢ ∈ [0, 1]² and a centered control polygon bᵢ ∈ ℝ^(K×2). To capture both coherent global motion and independent local articulation (e.g., leaves detaching from a canopy), we evaluate its control points at any continuous t ∈ [0, 1] as"
            },
        ], space_below=4),
        eq_block("Pᵢ(t) = cᵢ + Φ_θ(cᵢ, t) + δcᵢ(t) + R(φᵢ(t)) · Sᵢ(t) · (bᵢ + Δbᵢ(t))", "1"),
        para([
            {
                "text": "where Φ_θ : [0, 1]² × [0, 1] → ℝ² is a shared coordinate MLP providing a smooth spatio-temporal displacement field, and the per-primitive trajectories are parameterized by C²-continuous cubic B-splines over B uniform temporal knots. Specifically, δcᵢ(t) ∈ ℝ² models local residual translation, R(φᵢ(t)) is a 2D rotation, and Sᵢ(t) = diag(sₓ,ᵢ(t), sᵧ,ᵢ(t)) applies anisotropic scaling with sₓ,ᵢ, sᵧ,ᵢ ∈ (0, 1.6). To support smooth non-rigid bending without jagged vertices or self-intersections, the local contour offset Δbᵢ(t) is projected onto a low-frequency circular Fourier basis of order 3 (7 harmonics along the closed loop). Each primitive's RGB color rᵢ(t) is represented as a bounded residual around the linear interpolation of its observed keyframe colors, preventing out-of-gamut spikes in unobserved intervals."
            }
        ]),
        para([
            {
                "text": "Crucially, topological appearance and disappearance are driven by geometric scale rather than opacity blending. We initialize each primitive's scale knots from its cross-keyframe presence mask (collapsing smoothly toward a small seed where absent) while biasing its raw opacity α̂ᵢ(t) near 1. The rendered opacity is smoothly gated by the mean scale s̄ᵢ(t) = ½ (sₓ,ᵢ(t) + sᵧ,ᵢ(t)):"
            }
        ], space_below=4),
        eq_block("αᵢ(t) = α̂ᵢ(t) · σ(κ (s̄ᵢ(t) − s₀))", "2"),
        para([
            {
                "text": "with threshold s₀ = 0.11 and sharpness κ = 55. Active primitives thus remain crisp and opaque as they grow, shrink, or move behind occluders, fading out only after collapsing to sub-pixel extent."
            }
        ]),
        para([
            {"text": "Differentiable Optimization with Automatic Intermediate Priors. ", "bold": True},
            {
                "text": "When only M sparse states are observed (e.g., M = 5), supervising solely on {Iₘ} leaves inter-keyframe intervals under-constrained. Without generating additional SVGs, we synthesize an automatic intermediate visual prior strictly from adjacent observed keyframes (Iₘ, Iₘ₊₁): we compute dense bidirectional optical flow guided jointly by luminance and foreground signed distance fields (SDFs), warp both endpoints' SDFs along the flow, and interpolate φ̂ₛ = (1 − s) φ̃ₘ + s φ̃ₘ₊₁ for s ∈ (0, 1) to obtain a sharp evolving foreground mask inside which flow-warped colors are blended weighted by foreground validity."
            },
        ]),
        para([
            {
                "text": "We jointly optimize all canonical parameters, temporal B-spline knots, and Φ_θ via differentiable vector rasterization [Li et al. 2020] in a coarse-to-fine schedule (128² → 160² → 192²). Each step samples observed keyframes (weight 1.0) and intermediate prior frames (weight wₚ = 0.55) to minimize"
            }
        ], space_below=4),
        eq_block("ℒ = ℒ_img + λ_op ℒ_op + λ_lap ℒ_lap + λ_reg ℒ_reg", "3"),
        para([
            {
                "text": "Here, ℒ_img combines full-resolution ℓ₁/ℓ₂ errors, downsampled ℓ₂ pyramid losses (2×, 4×, 8×) for broad spatial gradients, and a Sobel edge loss for thin structures; ℒ_op = (1/N) Σᵢ αᵢ(t)(1 − αᵢ(t)) √Aᵢ(t) is an area-weighted opacity penalty discouraging large semi-transparent overlays; ℒ_lap penalizes deviations of each deformed contour's discrete Laplacian coordinates from its initial canonical Laplacian, maintaining curve smoothness without shrinking small shapes; and ℒ_reg enforces second-order temporal smoothness on the B-spline knots while regularizing color residuals. At inference time, querying any t ∈ [0, 1] requires only a single lightweight forward pass and directly exports a compact native SVG of closed quadratic Bézier paths."
            }
        ], space_below=12),
        {"op": "horizontal-rule"},
        # ---------------- CHINESE SECTION ----------------
        {
            "op": "heading",
            "level": "2",
            "text": "3.2 单属性变化的连续矢量整合（中文对照版）",
            "font_family": FONT_HEAD,
            "font_size": 14,
            "bold": True,
            "text_color": COLOR_TEXT,
            "space_above": 12,
            "space_below": 6,
        },
        para([
            {"text": "图 1. 单属性连续矢量形变整合流程。 ", "bold": True, "font_family": FONT_HEAD, "font_size": 9.0, "text_color": COLOR_TEXT},
            {
                "text": "给定仅 M = 5 个拓扑不一致的稀疏观测状态 (a)，我们先构建类别无关的闭合二次 B 样条共享图元集合 (b)，再通过共享时空变形场与逐图元三次 B 样条参数化其连续轨迹，并以几何尺度而非透明度渐变控制图元显隐 (c)。结合观测关键帧与自动光流–SDF 中间态先验进行可微光栅化联合优化，可将半透明重影面积占比从 28.5% 降至 0.49% (d)，在任意 t ∈ [0, 1] 处直接导出紧凑、可编辑的原生 SVG (e)。",
                "font_family": FONT_HEAD,
                "font_size": 9.0,
                "text_color": COLOR_MUTED,
            },
        ], space_below=10),
        para([
            {
                "text": "给定一张源矢量图形以及沿归一化属性坐标 t ∈ [0, 1] 稀疏采样的 M 个独立生成状态 {I₁, …, Iₘ}（其中 t₁ = 0，tₘ = 1），我们的目标是恢复一个统一的连续可编辑矢量表示 V(t)，使其既准确还原观测状态，也能在任意未观测进度 t ∈ [0, 1] 下生成清晰、合理的过渡形态。直接在源 SVG 的固定路径集合上做形变，无法长出原本不存在的新结构（如裸露细枝或脱离树冠的落叶）；而在拓扑不一致的独立状态之间直接插值，又不得不把未匹配路径交由不透明度渐变，导致中间态出现半透明重影。为此，我们在不引入类别特化规则的前提下，将稀疏状态整合为一个共享的光滑矢量图元集合，并通过可微矢量光栅化联合优化其连续运动、几何尺度与外观（见图 1）。"
            }
        ]),
        para([
            {"text": "共享图元初始化。 ", "bold": True},
            {
                "text": "我们不在拓扑不一致的状态间强求一对一路径对应，而是构建包含 N 个闭合 C¹ 光滑二次 B 样条图元的共享集合（每条曲线由 K = 12 个控制点表示，以相邻控制点中点作为二次贝塞尔端点）。对每个观测状态 Iₘ，先分离前景并在 CIELAB 颜色空间聚类提取连通色块；为兼顾局部几何简洁性与紧凑区域无接缝，我们计算各连通区域的等周复杂度 γ = P² / (4πA)（P 为周长，A 为面积）：紧凑的单主体区域（γ ≤ 2.35）保留完整轮廓，复杂分支或多叶区域（γ > 2.35）用带轻微重叠的空间 k-means 拆分为简单子块。随后按弧长均匀重采样轮廓，并依据空间重叠度与颜色相似度跨 M 个状态去重合并，记录各图元的存在掩码与关键帧颜色，按面积从大到小初始化通用绘制顺序。"
            },
        ]),
        para([
            {"text": "连续形变与基于尺度的显隐参数化。 ", "bold": True},
            {
                "text": "每个图元 i ∈ {1, …, N} 由规范中心 cᵢ ∈ [0, 1]² 与中心化局部控制多边形 bᵢ ∈ ℝ^(K×2) 定义。为同时表达整体协同运动与局部独立形变（如叶片脱离树冠飘落），任意连续进度 t ∈ [0, 1] 下的控制点定义为："
            },
        ], space_below=4),
        eq_block("Pᵢ(t) = cᵢ + Φ_θ(cᵢ, t) + δcᵢ(t) + R(φᵢ(t)) · Sᵢ(t) · (bᵢ + Δbᵢ(t))", "1"),
        para([
            {
                "text": "其中 Φ_θ : [0, 1]² × [0, 1] → ℝ² 为共享坐标多层感知机（MLP），提供画布上平滑的时空位移场；其余逐图元轨迹由定义在 B 个均匀时间节点上的 C² 连续三次 B 样条表示，包括局部残差平移 δcᵢ(t)、二维旋转 R(φᵢ(t)) 与各向异性缩放 Sᵢ(t) = diag(sₓ,ᵢ(t), sᵧ,ᵢ(t))（sₓ,ᵢ, sᵧ,ᵢ ∈ (0, 1.6)）。局部轮廓偏移 Δbᵢ(t) 投影到 3 阶低频圆傅里叶基底（7 个光滑谐波模态），在支持自然弯曲的同时避免锯齿与自交；RGB 颜色 rᵢ(t) 参数化为围绕观测关键帧线性插值颜色的有界残差，防止未观测区间出现异常色斑。"
            }
        ]),
        para([
            {
                "text": "该方法的核心在于用几何尺度而非不透明度渐变驱动拓扑的出现与消失。我们依据跨关键帧存在掩码初始化图元的尺度节点（在未出现区间平滑缩至极小尺寸），同时将原始不透明度 α̂ᵢ(t) 偏置在接近 1 的高位，并按平均尺度 s̄ᵢ(t) = ½ (sₓ,ᵢ(t) + sᵧ,ᵢ(t)) 施加平滑门控："
            }
        ], space_below=4),
        eq_block("αᵢ(t) = α̂ᵢ(t) · σ(κ (s̄ᵢ(t) − s₀))", "2"),
        para([
            {
                "text": "其中 s₀ = 0.11、κ = 55。因此，可见图元在生长、收缩或移入遮挡层期间保持清晰不透明，仅在缩至亚像素尺度后才平滑淡出。"
            }
        ]),
        para([
            {"text": "结合自动中间态先验的可微优化。 ", "bold": True},
            {
                "text": "仅观测 M 个稀疏状态（如 M = 5）时，只监督 {Iₘ} 会使关键帧间长空档欠定。我们仅依据相邻观测关键帧 (Iₘ, Iₘ₊₁) 自动合成中间态视觉先验：结合亮度与前景有向距离场（SDF）计算双向稠密光流，将两端 SDF 沿光流变形后插值 φ̂ₛ = (1 − s) φ̃ₘ + s φ̃ₘ₊₁（s ∈ (0, 1)），得到边界清晰的前景轮廓掩码，再在掩码内按前景有效度加权融合变形后的外观，避免背景色渗入。"
            },
        ]),
        para([
            {
                "text": "随后借助可微矢量光栅化 [Li et al. 2020]，按从粗到细的分辨率策略（128² → 160² → 192²）联合优化全部规范参数、时间 B 样条节点与 Φ_θ。每步同时采样观测关键帧（权重 1.0）与先验中间帧（权重 wₚ = 0.55），最小化："
            }
        ], space_below=4),
        eq_block("ℒ = ℒ_img + λ_op ℒ_op + λ_lap ℒ_lap + λ_reg ℒ_reg", "3"),
        para([
            {
                "text": "其中 ℒ_img 综合原分辨率 ℓ₁/ℓ₂ 误差、多尺度下采样（2×, 4×, 8×）ℓ₂ 金字塔损失及 Sobel 边缘损失；ℒ_op = (1/N) Σᵢ αᵢ(t)(1 − αᵢ(t)) √Aᵢ(t) 为面积加权的不透明度惩罚项（Aᵢ(t) 为图元面积），抑制大面积半透明叠加；ℒ_lap 惩罚形变后离散拉普拉斯微分坐标相对初始轮廓的偏移，保证曲线光滑且不收缩小图形；ℒ_reg 施加时间节点二阶差分平滑及颜色残差正则。优化完成后，推理阶段查询任意 t ∈ [0, 1] 仅需一次轻量前向计算，即可直接导出纯闭合二次贝塞尔路径构成的紧凑原生 SVG。"
            }
        ], space_below=12),
        {"op": "horizontal-rule"},
        {
            "op": "heading",
            "level": "3",
            "text": "Reference",
            "font_family": FONT_HEAD,
            "font_size": 11,
            "bold": True,
            "text_color": COLOR_TEXT,
            "space_above": 8,
            "space_below": 4,
        },
        para([
            {
                "text": "Tzu-Mao Li, Michal Lukáč, Michaël Gharbi, and Jonathan Ragan-Kelley. 2020. Differentiable Vector Graphics Rasterization for Editing and Learning. ACM Transactions on Graphics (SIGGRAPH Asia) 39, 6 (2020), 193:1–193:15.",
                "font_family": FONT_BODY,
                "font_size": 9.5,
                "text_color": COLOR_MUTED,
            }
        ], space_below=6),
    ]
    return ops


if __name__ == "__main__":
    out = Path("/Users/wuzhu/Documents/ChatGPT/Vector_Editing/ndvf_1d_benchmark/gdocs_batch.json")
    out.write_text(json.dumps(build_ops(), ensure_ascii=False, indent=2))
    print(f"Wrote {out} ({len(build_ops())} batch ops)")
