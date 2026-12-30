# VectorEditing

**Continuous Multi-Attribute Topology-Varying Vector Editing via Hybrid Kinematic Scaffolds & Neural Residual Fields**

This repository contains the complete experimental codebase, declarative Agent kinematic plans, DiffVG optimization engines, Direct-Codex comparison baselines, benchmark summaries, and visual plates across **48 cases** (16 1D single-attribute cases + 32 2D multi-attribute cases).

## Architecture Overview

![Method Pipeline](ndvf_2d_lab/paper_figures/fig_method_pipeline_v2.png)

1. **Independent Visual Anchors**: Generate sparse multi-attribute keyframe anchors (3×3 grids via diffusion models or reference-conditioned SVGs) to preserve object identity and rich high-frequency realism rather than writing brittle hand-coded deformation scripts.
2. **Unsupervised Path-Commutativity Active Sampling (`ndvf_2d_lab/prior_2d.py`, `agentic_diagnose.py`)**: Detects high-uncertainty transition regions by comparing orthogonal interpolation paths ($r = +0.901$ correlation with held-out error; `+2.47 dB` over random sampling) and triggers closed-loop anchor insertion.
3. **5-Law Agent Macro Kinematic Scaffold (`ndvf_2d_lab/agent_plans.py`, `agent_plans_20.py`)**: Declarative scene programs built exclusively from 5 domain-agnostic differentiable vector motion laws (`static_poly`, `clipped_fill`, `rigid_track`, `chromatic_poly`, `emergent_detail`) guaranteeing monotonic liquid fills and smooth large-displacement rigid motion.
4. **Hybrid v2 Depth-Interleaved DiffVG Neural Residual (`ndvf_2d_lab/hybrid_v2.py`, `train_hybrid_v2.py`)**: Complexity-subdivided `256×256` residual primitives (`max_res=160`) automatically interleaved across `bg / mid / fg` depth bands, parameterized with full 2D ANOVA splines (`mode='ndvf2d'`) and scale-driven visibility gating (eliminating semi-transparent cross-fade ghosting), running live at **60 FPS** (`~3.1–3.8 ms/frame`) in pure browser JavaScript.

## Repository Layout

- `tree_continuous_svg_exp/` — Stage 1: Initial 1D tree-wilting proof-of-concept (Scale-Driven Visibility vs Alpha Cross-Fade & Fixed-Topo).
- `ndvf_1d_benchmark/` — Stage 2: 16-case 1D benchmark (8 core cases + 8 fancy topology/VFX cases) with 5-keyframe automatic Flow-SDF prior.
- `ndvf_2d_lab/` — Stages 3–9:
  - `model_2d.py`, `prior_2d.py`, `bank_2d.py`, `train_2d.py` — 2D ANOVA NDVF & active sampling.
  - `agentic_diagnose.py`, `agentic_refine_and_train.py` — Closed-loop uncertainty diagnosis & refinement.
  - `hybrid_kinematic.py`, `train_hybrid_2d.py` — Hybrid v1 engine (32-case benchmark).
  - `hybrid_v2.py`, `train_hybrid_v2.py` — Hybrid v2 upgraded engine (unlocked scaffold contours, 3-band depth interleaving, full 2D interaction, calibrated ANOVA LR).
  - `agent_plans.py`, `agent_plans_20.py`, `codex_20_specs.py`, `orig2_specs.py` — Declarative kinematic plans & 2D case specs.
  - `codex_direct_32/` — Fair 32-case Direct Codex parametric SVG animation baselines + headless Chrome evaluation (`eval_direct_codex_32.py`).
  - `ingest_diffusion_grid.py`, `CODEX_DESKTOP_HANDOFF.md` — Drop-in diffusion 3×3 grid ingestion pipeline & handoff guide.
  - `benchmark_30case_summary.json`, `benchmark_32case_vs_codex.json`, `benchmark_hybrid_v2.json` — Verified quantitative results.
- `build_research_hub.py` — Generates the unified local offline research hub (`ndvf_research_hub.html`) indexing all 10 interactive showcases.

## Key Quantitative Results (256×256 Evaluation)

| Benchmark | Method | Anchor PSNR ↑ | Ghosting Ratio ↓ | Active Paths ↓ | 21-Step Jump ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1D Fancy (6×5-KF)** | Alpha Cross-Fade | 32.83 dB | 35.89% | 113.3 | — |
| | **Ours NDVF (5-KF + Prior)** | **31.99 dB** | **0.26%** (`138×↓`) | **85.8** | — |
| **2D 32-Case Full Suite** | Direct Codex Animation | 18.23 dB | — | 36.1 shapes | 2.22 |
| | Pure Bottom-Up $O(D\cdot B)$ | 26.44 dB | 0.95% | 131.9 | 1.90 |
| | **Ours Hybrid v1 (32/32 win vs Direct)** | **25.11 dB** (`+6.88 dB`) | **0.29%** (`3.26×↓`) | **48.6** (`2.72×↓`) | **1.83** |
| **2D 4-Case Hybrid v2 Upgrade** | Direct Codex Animation | 17.81 dB | — | — | 2.62 |
| (`balloon`, `tree_wilt`, `potion`, `cottage`) | Hybrid v1 | 24.69 dB | 0.50% | 54.4 | 1.93 |
| | **Ours Hybrid v2 (Depth-Interleaved)** | **26.34 dB** (`+1.65` / `+8.53 dB`) | **0.28%** (`4.6×↓` vs BU) | **100.8** | **1.80** |

## Quickstart (Ingest New 3×3 Diffusion Grid & Train Hybrid v2)

```bash
PY=/path/to/venv/bin/python
$PY ndvf_2d_lab/ingest_diffusion_grid.py --case balloon_deflate --image path/to/balloon_3x3.png --align bottom_anchor
$PY ndvf_2d_lab/train_hybrid_v2.py --cases balloon_deflate --steps 360 --max_res 160
$PY ndvf_2d_lab/build_hybrid_v2_showcase.py
```

See [ndvf_2d_lab/CODEX_DESKTOP_HANDOFF.md](ndvf_2d_lab/CODEX_DESKTOP_HANDOFF.md) for the complete 22-case diffusion re-generation & training workflow.
