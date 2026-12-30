# Method Subsection Draft (Bilingual · ACM SIGGRAPH / TOG Style)

> **Position in Paper:** This is a single Method subsection (e.g., **Section 3.2**) focusing on **single-attribute continuous vector consolidation**—turning a sparse set of independently generated states with differing topologies into one continuous, editable SVG deformation field without semi-transparent cross-fading. Multi-attribute space expansion and sampling sit in the following subsection.

---

## English Version (SIGGRAPH / ACM TOG Style)

### 3.2 Continuous Vector Consolidation for Single-Attribute Transitions

Given a source vector graphic and a sparse set of $M$ independently generated states $\{I_m\}_{m=1}^M$ sampled along a normalized attribute coordinate $t \in [0, 1]$ (with $t_1 = 0$ and $t_M = 1$), our goal is to recover a single continuous, editable vector representation $\mathcal{V}(t)$ that reproduces the observed states and synthesizes plausible, crisp transitions at any unobserved $t \in [0, 1]$. Directly deforming the source SVG's fixed path set cannot introduce newly emerging structures such as exposed branches or detached leaves, whereas linearly interpolating unmatched paths across independent states degrades into semi-transparent cross-fading. To resolve both limitations without category-specific rules, we consolidate the sparse states into a unified bank of smooth vector primitives and optimize their continuous motion, geometric scale, and appearance jointly via differentiable vector rasterization (Figure X).

#### Shared Primitive Initialization

Rather than enforcing one-to-one path correspondence across states with incompatible topologies, we construct a shared bank of $N$ closed $C^1$-smooth quadratic B-spline primitives (each parameterized by $K = 12$ control points, where consecutive control-point midpoints serve as on-curve endpoints). For each observed state $I_m$, we separate foreground regions from the background, cluster foreground pixels in CIELAB color space, and extract connected color components. To ensure that each primitive remains geometrically simple while avoiding artificial seams on compact regions, we measure each component's isoperimetric complexity $\gamma = P^2 / (4\pi A)$ (perimeter $P$, area $A$): compact single-body shapes ($\gamma \le 2.35$) are kept intact as a single contour, whereas complex branching or multi-lobed regions ($\gamma > 2.35$) are subdivided via spatial $k$-means with slight boundary overlap. Finally, contours are resampled uniformly by arc length and consolidated across the $M$ states by merging pairs with high spatial overlap and compatible color, recording each primitive's observed presence mask and keyframe colors. Primitives are ordered back-to-front by area as a generic painter's initialization.

#### Continuous Deformation and Scale-Driven Visibility

Each primitive $i \in \{1, \dots, N\}$ is defined by a canonical center $\mathbf{c}_i \in [0, 1]^2$ and a centered control polygon $\mathbf{b}_i \in \mathbb{R}^{K \times 2}$. To capture both coherent global motion and independent local articulation (e.g., leaves detaching from a canopy), we evaluate its control points at any continuous $t \in [0, 1]$ as:

$$\mathbf{P}_i(t) = \mathbf{c}_i + \Phi_\theta(\mathbf{c}_i, t) + \delta\mathbf{c}_i(t) + \mathbf{R}(\phi_i(t))\,\mathbf{S}_i(t)\big(\mathbf{b}_i + \Delta\mathbf{b}_i(t)\big),$$

where $\Phi_\theta : [0, 1]^2 \times [0, 1] \to \mathbb{R}^2$ is a shared coordinate MLP providing a smooth spatio-temporal displacement field, and the remaining per-primitive quantities are parameterized by $C^2$-continuous cubic B-splines over $B$ uniform temporal knots. Specifically, $\delta\mathbf{c}_i(t) \in \mathbb{R}^2$ models local residual translation, $\mathbf{R}(\phi_i(t))$ is a 2D rotation, and $\mathbf{S}_i(t) = \operatorname{diag}(s_{x,i}(t), s_{y,i}(t))$ applies anisotropic scaling with $s_{x,i}, s_{y,i} \in (0, 1.6)$. To allow organic non-rigid bending without jagged vertices or self-intersections, the local contour offset $\Delta\mathbf{b}_i(t)$ is restricted to a low-frequency circular Fourier basis of order $3$ ($7$ smooth harmonics along the closed loop). Each primitive's RGB color $\mathbf{r}_i(t)$ is parameterized as a bounded residual around the linear interpolation of its observed keyframe colors, preventing out-of-gamut color spikes in unobserved intervals.

Crucially, topological appearance and disappearance are driven by **geometric scale** rather than opacity blending. We initialize each primitive's scale knots from its cross-keyframe presence mask (collapsing smoothly toward a small seed where absent) while biasing its raw opacity $\hat{\alpha}_i(t)$ near $1$. The rendered opacity is gated smoothly as a function of the mean scale $\bar{s}_i(t) = \frac{1}{2}(s_{x,i}(t) + s_{y,i}(t))$:

$$\alpha_i(t) = \hat{\alpha}_i(t)\,\sigma\big(\kappa\,(\bar{s}_i(t) - s_0)\big),$$

with threshold $s_0 = 0.11$ and sharpness $\kappa = 55$. Thus, visible primitives remain crisp and opaque as they grow, shrink, or move behind occluders, and fade out only after collapsing to sub-pixel extent.

#### Differentiable Optimization with Automatic Intermediate Priors

When only $M$ sparse states are observed (e.g., $M = 5$), optimizing solely on $\{I_m\}$ leaves wide inter-keyframe intervals under-constrained. To regularize unobserved states without generating additional expensive SVGs, we synthesize an automatic intermediate visual prior strictly from adjacent observed keyframes $(I_m, I_{m+1})$. Specifically, we compute dense bidirectional optical flow guided jointly by luminance and foreground signed distance fields (SDFs). For any intermediate offset $s \in (0, 1)$, we warp both endpoints' SDFs along the bidirectional flow and interpolate $\hat{\phi}_s = (1 - s)\,\tilde{\phi}_m + s\,\tilde{\phi}_{m+1}$ to obtain a sharp evolving foreground mask, inside which flow-warped colors are blended weighted by foreground validity to prevent background bleeding.

We jointly optimize all canonical parameters, temporal B-spline knots, and $\Phi_\theta$ via differentiable vector rasterization [Li et al. 2020] in a coarse-to-fine schedule ($128^2 \to 160^2 \to 192^2$). At each iteration, we sample both observed keyframes (weight $1.0$) and intermediate prior frames (weight $w_p = 0.55$) and minimize:

$$\mathcal{L} = \mathcal{L}_{\text{img}} + \lambda_{\text{op}}\,\mathcal{L}_{\text{op}} + \lambda_{\text{lap}}\,\mathcal{L}_{\text{lap}} + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}}.$$

Here, $\mathcal{L}_{\text{img}}$ combines full-resolution $\ell_1/\ell_2$ errors, multi-scale downsampled $\ell_2$ pyramid losses ($2\times, 4\times, 8\times$) for broad spatial gradients, and a Sobel edge loss for thin structures. $\mathcal{L}_{\text{op}} = \frac{1}{N}\sum_{i=1}^N \alpha_i(t)(1 - \alpha_i(t))\sqrt{A_i(t)}$ is an area-weighted opacity penalty (with primitive area $A_i(t)$) that directly discourages large semi-transparent ghost overlays. $\mathcal{L}_{\text{lap}}$ penalizes deviations of each deformed contour's discrete Laplacian coordinates from its initial canonical Laplacian, preserving local curve smoothness without shrinking small shapes. Finally, $\mathcal{L}_{\text{reg}}$ enforces second-order temporal smoothness across the B-spline knots and penalizes large color residuals.

Once optimized, querying any $t \in [0, 1]$ requires only a single lightweight forward evaluation with no test-time rasterization, exporting a compact native SVG composed exclusively of closed quadratic Bézier paths.

---

## 中文版本（SIGGRAPH 学术风格 · 与英文版严格对应）

### 3.2 单属性变化的连续矢量整合

给定一张源矢量图形以及沿归一化属性坐标 $t \in [0, 1]$ 稀疏采样的 $M$ 个独立生成状态 $\{I_m\}_{m=1}^M$（其中 $t_1 = 0$，$t_M = 1$），我们的目标是恢复一个统一的连续可编辑矢量表示 $\mathcal{V}(t)$，使其既能准确还原观测状态，也能在任意未观测的中间进度 $t \in [0, 1]$ 下生成清晰、合理的矢量形态。直接在源 SVG 的固定路径集合上做形变，无法产生原本不存在的新结构（如裸露的细枝或脱离树冠的落叶）；而对不同拓扑的独立状态强行做路径插值，则只能将未匹配图形交由不透明度线性渐变，导致中间态出现明显的半透明重影。为此，我们在不引入任何类别先验规则的前提下，将稀疏状态整合为一个共享的光滑矢量图元集合，并通过可微矢量光栅化联合优化其连续运动、几何尺度与外观（见图 X）。

#### 共享图元初始化

我们不在拓扑不一致的状态之间强求一对一路径对应，而是构建一个包含 $N$ 个闭合 $C^1$ 光滑二次 B 样条图元的共享集合（每个图元由 $K = 12$ 个控制点表示，以相邻控制点中点作为二次贝塞尔曲线端点）。对每个观测状态 $I_m$，我们先分离前景区域，在 CIELAB 颜色空间中对前景像素聚类并提取连通色块。为了在保持单个图元几何简洁的同时，避免把紧凑的单一主体硬切出人为接缝，我们计算每个连通区域的等周复杂度 $\gamma = P^2 / (4\pi A)$（$P$ 为周长，$A$ 为面积）：对紧凑的单主体区域（$\gamma \le 2.35$）保留完整轮廓；对几何复杂的分支或多叶区域（$\gamma > 2.35$），利用空间 $k$-means 将其拆分为带轻微重叠的子区域。随后将各轮廓按弧长均匀重采样，按空间重叠度与颜色相似度跨 $M$ 个状态去重合并，记录每个图元在各关键帧中的出现掩码与观测颜色，并按面积从大到小初始化通用的绘制顺序。

#### 连续形变与基于尺度的显隐参数化

每个图元 $i \in \{1, \dots, N\}$ 由规范中心 $\mathbf{c}_i \in [0, 1]^2$ 和中心化局部控制多边形 $\mathbf{b}_i \in \mathbb{R}^{K \times 2}$ 定义。为了同时表达整体协调运动与局部独立形变（例如叶片脱离树冠飘落），我们在任意连续进度 $t \in [0, 1]$ 下将其控制点定义为：

$$\mathbf{P}_i(t) = \mathbf{c}_i + \Phi_\theta(\mathbf{c}_i, t) + \delta\mathbf{c}_i(t) + \mathbf{R}(\phi_i(t))\,\mathbf{S}_i(t)\big(\mathbf{b}_i + \Delta\mathbf{b}_i(t)\big),$$

其中 $\Phi_\theta : [0, 1]^2 \times [0, 1] \to \mathbb{R}^2$ 为共享的坐标多层感知机（MLP），用于提供画布上平滑的时空位移场；其余逐图元参数均由定义在 $B$ 个均匀时间节点上的 $C^2$ 连续三次 B 样条表示。具体而言，$\delta\mathbf{c}_i(t) \in \mathbb{R}^2$ 表示局部残差平移，$\mathbf{R}(\phi_i(t))$ 为二维旋转矩阵，$\mathbf{S}_i(t) = \operatorname{diag}(s_{x,i}(t), s_{y,i}(t))$ 为各向异性缩放矩阵（$s_{x,i}, s_{y,i} \in (0, 1.6)$）。为了支持自然的非刚性弯曲并避免控制点锯齿或自交，局部轮廓偏移 $\Delta\mathbf{b}_i(t)$ 被投影到 3 阶低频圆傅里叶基底上（沿闭合轮廓仅保留 7 个光滑谐波模态）。每个图元的 RGB 颜色 $\mathbf{r}_i(t)$ 参数化为围绕其观测关键帧线性插值颜色的有界残差，从而避免未观测区间内出现越界色斑。

该方法的核心在于**用几何尺度而非不透明度渐变来驱动拓扑的出现与消失**。我们根据图元跨关键帧的出现掩码初始化其尺度控制节点（在未出现的状态平滑收缩至极小尺寸），同时将其原始不透明度 $\hat{\alpha}_i(t)$ 偏置在接近 $1$ 的高位，并按平均尺度 $\bar{s}_i(t) = \frac{1}{2}(s_{x,i}(t) + s_{y,i}(t))$ 施加平滑关断门控：

$$\alpha_i(t) = \hat{\alpha}_i(t)\,\sigma\big(\kappa\,(\bar{s}_i(t) - s_0)\big),$$

其中阈值 $s_0 = 0.11$，陡度 $\kappa = 55$。在这一参数化下，可见图元在生长、收缩或移入遮挡层的过程中始终保持清晰不透明，仅当几何尺度缩至亚像素级后才平滑淡出，从而避免大面积半透明叠加伪影。

#### 结合自动中间态先验的可微优化

当仅观测到 $M$ 个稀疏状态（如 $M = 5$）时，仅在 $\{I_m\}$ 上监督会使关键帧之间的较长区间欠定。为了在不额外生成昂贵 SVG 的前提下约束中间态，我们仅利用相邻观测关键帧 $(I_m, I_{m+1})$ 自动构造中间态视觉先验：先结合亮度与前景有向距离场（SDF）计算相邻帧间的双向稠密光流；对任意中间比例 $s \in (0, 1)$，将两端 SDF 沿双向光流变形并插值 $\hat{\phi}_s = (1 - s)\,\tilde{\phi}_m + s\,\tilde{\phi}_{m+1}$，得到边界清晰的前景轮廓掩码，再在掩码内部按前景有效度加权融合光流变形后的外观，避免白色背景混入前景造成褪色重影。

随后，我们通过可微矢量光栅化 [Li et al. 2020] 按从粗到细的分辨率策略（$128^2 \to 160^2 \to 192^2$）联合优化所有规范几何参数、时间 B 样条节点与变形场 $\Phi_\theta$。每步迭代同时采样真实观测关键帧（权重 $1.0$）与自动先验中间帧（权重 $w_p = 0.55$），最小化如下联合目标函数：

$$\mathcal{L} = \mathcal{L}_{\text{img}} + \lambda_{\text{op}}\,\mathcal{L}_{\text{op}} + \lambda_{\text{lap}}\,\mathcal{L}_{\text{lap}} + \lambda_{\text{reg}}\,\mathcal{L}_{\text{reg}}.$$

其中：$\mathcal{L}_{\text{img}}$ 结合原分辨率 $\ell_1/\ell_2$ 误差、多尺度下采样（$2\times, 4\times, 8\times$）$\ell_2$ 损失（提供大范围空间梯度）以及 Sobel 边缘损失（保持细枝与尖端轮廓清晰）；$\mathcal{L}_{\text{op}} = \frac{1}{N}\sum_{i=1}^N \alpha_i(t)(1 - \alpha_i(t))\sqrt{A_i(t)}$ 为面积加权的不透明度惩罚项（$A_i(t)$ 为图元面积），专门抑制大面积半透明过渡；$\mathcal{L}_{\text{lap}}$ 惩罚形变后轮廓的离散拉普拉斯微分坐标相对初始轮廓的偏移，在保持曲线光滑的同时不会导致小图元萎缩；$\mathcal{L}_{\text{reg}}$ 对 B 样条节点施加时间二阶差分平滑正则，并约束颜色残差幅度。

优化完成后，查询任意 $t \in [0, 1]$ 只需一次轻量前向计算，推理阶段无需调用光栅化器或迭代优化，即可直接导出仅由闭合二次贝塞尔路径构成的紧凑原生 SVG 文档。

---

### Figure Caption (Bilingual)

- **EN:** **Fig. X. Single-attribute continuous vector consolidation.** Given only $M = 5$ sparse states with incompatible topologies *(a)*, we construct a class-agnostic shared bank of closed quadratic B-spline primitives *(b)* and parameterize their continuous trajectories via a shared displacement field and per-primitive cubic B-splines whose visibility is driven by geometric scale rather than opacity blending *(c)*. Joint differentiable rasterization supervised by the observed states and an automatic Flow-SDF intermediate prior reduces semi-transparent ghosting from $28.5\%$ to $0.49\%$ *(d)*, yielding compact, continuously editable native SVG outputs across all $t \in [0, 1]$ *(e)*.
- **ZH:** **图 X. 单属性连续矢量形变整合流程。** 给定仅 5 个拓扑不一致的稀疏观测状态 *(a)*，我们先构建类别无关的闭合二次 B 样条共享图元集合 *(b)*，再通过共享时空变形场与逐图元三次 B 样条参数化其连续轨迹，并以几何尺度而非透明度渐变控制图元显隐 *(c)*。结合观测关键帧与自动光流–SDF 中间态先验进行可微光栅化联合优化，可将半透明重影面积占比从 28.5% 降至 0.49% *(d)*，在任意 $t \in [0, 1]$ 处直接导出紧凑、可编辑的原生 SVG *(e)*。
