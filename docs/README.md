# ZipInfer Documentation Index

> **GitHub Pages Documentation Website**: **[https://koi2000.github.io/ZipInfer/](https://koi2000.github.io/ZipInfer/)** (English &amp; [简体中文](zh/index.md))

| Document | Summary |
| :--- | :--- |
| [`index.md`](index.md) · [`zh/index.md`](zh/index.md) | Documentation site homepages (English &amp; Simplified Chinese) with core KPIs, pillars, and quick launch tabs. |
| [`install.md`](install.md) · [`quickstart.md`](quickstart.md) | CUDA 12.4/13.2 installation, zero-config `ZIPINFER_MODE=auto` serving, OpenAI/Anthropic requests, and CLI launch. |
| [`hardware_compatibility.md`](hardware_compatibility.md) | Hardware-aware compatibility for 12/16/24 GiB VRAM, 32–64 GiB Host RAM, `UnifiedVMMPool`, `SolvePlanner`, and `zipinfer_launch.py`. |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Complete 9-pillar system design covering `OS-ZipFloat`, `ZipScale-FP16/FP8`, `ZipMP-4Pipe`, `UnifiedVMMPool`, Layer-First + `HybridRadixCache`, 3-Way sparse prefill, Verify CUDA Graphs, `ElasticZipPD`, ViT acceleration, and `MiniMax-H3`. |
| [`SPECULATIVE_DECODING.md`](SPECULATIVE_DECODING.md) | Full-chain `MTP` &amp; `DFlash2` (`is_causal`) Verify CUDA Graph guide (`0` graph skips, up to `109.9 tok/s` B=1 / `238.3 agg tok/s` B=4). |
| [`AGENT_INTEGRATION.md`](AGENT_INTEGRATION.md) | Production Agent &amp; Multimodal guide (100% live Claude Code `2.1.197` &amp; Codex CLI `0.171.0` pass, OpenCode, Cline, Cursor, Aider). |
| [`DIFFUSION_H3.md`](DIFFUSION_H3.md) | `MiniMax-H3` (37.8B FL2VA Audio-Video DiT) multi-precision acceleration guide (`scripts/zipinfer_h3.py`, 1-GPU &amp; 2-GPU `ZipPipe-SHM`). |
| [`PROFILING_AND_HOTRELOAD.md`](PROFILING_AND_HOTRELOAD.md) | Unified 6-scene closed bottleneck profiler (`scripts/profile_bottlenecks.py`) and opt-in zero-restart hot-reload (`ZIPINFER_DEV_HOTRELOAD=1`). |
| [`MODEL_CONVERSION.md`](MODEL_CONVERSION.md) | `OS-ZipFloat` byte specification and GPU/CPU offline lossless conversion &amp; 0-bit verification guide. |
| [`BENCHMARKS.md`](BENCHMARKS.md) | Consolidated benchmark, 6-scene bottleneck-shifting Re-Profile, speculative matrix, SOTA comparison, and 248K-vocab $D_{\text{KL}}$ accuracy hub. |
| [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) | Verified Phase E1–E4 Low-VRAM (`12/16/24 GiB`) &amp; Constrained Host-RAM (`VmHWM`) report. |
| [`ENV_REFERENCE.md`](ENV_REFERENCE.md) | Unified `ZIPINFER_MODE` reference, advanced per-kernel overrides, and Python API index. |
| [`cli.md`](cli.md) · [`models.md`](models.md) | Full `ft`/`zipinfer` CLI flags, supported model architectures, and GGUF/GGML guides ([`ggml-kernels.md`](ggml-kernels.md)). |
| [`changelog.md`](changelog.md) | Release history and verified milestones (`v0.1.0 → v0.2.2`). |
| [`benchmarks/zipinfer/README.md`](https://github.com/koi2000/ZipInfer/blob/main/benchmarks/zipinfer/README.md) | Parameterized reproduction commands for all benchmark and accuracy suites. |
