# ZipInfer Documentation Index

| Document | Summary |
| :--- | :--- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | System design of **ZipInfer**: `OS-ZipFloat` & zero-buffer AVX2 MoE, AD102 Idle-Silicon Co-Execution Law (`ZipScale-FP16` + `ZipMP-4Pipe`), 4K–1M `ZipKV`/`PageMax`/Layer-First stack, Low-VRAM/RAM `SolvePlanner` & `zipinfer_profile`, and `ElasticZipPD`. |
| [`MODEL_CONVERSION.md`](MODEL_CONVERSION.md) | `OS-ZipFloat` byte specification and offline GPU/CPU conversion, decompression, and 0-bit verification guide for [`scripts/convert_to_zipfloat.py`](../scripts/convert_to_zipfloat.py). |
| [`ENV_REFERENCE.md`](ENV_REFERENCE.md) | Complete reference for all `ZipInfer` runtime toggles (`FREETOKEN_ZIPMP*`, `FREETOKEN_Q38_ZIP_*`, `FREETOKEN_Q36_ZIP_*`) and Python APIs. |
| [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) | GPU experiment plan covering Low-VRAM (12/16 GiB), Constrained-RAM (32/64 GiB), unified full-stack 4K–1M synergy, and GPU conversion parity. |
| [`../benchmarks/zipinfer/README.md`](../benchmarks/zipinfer/README.md) | Parameterized reproduction commands for all benchmark tables and dataset accuracy suites. |
| [`install.md`](install.md) | NVIDIA CUDA installation and native C++/CUDA extension build guide. |
| [`quickstart.md`](quickstart.md) | Quickstart serving guide. |
| [`cli.md`](cli.md) | `ft` CLI subcommands (`serve`, `run`, `bench`) and flags. |
| [`models.md`](models.md) | Supported model architectures and checkpoint formats. |
