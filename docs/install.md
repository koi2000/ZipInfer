# Installation

AMD ROCm users: see the [AMD ROCm installation guide (WIP)](install_amd.md).

## Requirements

- **OS**: Linux x86_64
- **GPU**: NVIDIA GPU (Flagship: RTX 4090 SM89 24 GiB; compatible down to 12–16 GiB consumer GPUs and SM80/SM90 datacenter GPUs)
- **Driver &amp; CUDA**: NVIDIA driver r580+ with CUDA 12.4 / 13.0–13.2 toolkit (`nvcc` on `PATH` for JIT CUDA kernel compilation)
- **Python**: `>= 3.10` ([uv](https://docs.astral.sh/uv/) recommended; plain `pip` + `venv` works too)

---

## Method 1: Install ZipInfer from Source (Recommended)

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
uv venv && source .venv/bin/activate
uv pip install -e ".[accel,dev]"
```

With plain `pip`:

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" --no-build-isolation
```

Or run directly from a source checkout without installing:

```bash
export PYTHONPATH="$(pwd)/python:${PYTHONPATH:-}"
```

!!! tip "CUDA Toolkit Selection"
    Custom SM89 CUDA/PTX extensions (`OS-ZipFloat`, `ZipScale-FP16/FP8`, `ZipMP-4Pipe`, `ZipKV`, `CertLOD`, `ZipDet`) JIT-compile on first launch and cache automatically under `~/.cache/freetoken/`. Ensure `CUDA_HOME` / `nvcc` matches your PyTorch CUDA major version (e.g., `CUDA_HOME=/usr/local/cuda-13.2` for PyTorch `cu130`).

---

## Optional Extras

| Extra | Command | Purpose |
| :--- | :--- | :--- |
| **`accel`** | `uv pip install -e ".[accel]"` | Native FlashInfer (`fi`) + `sglang-kernel` (`sgl`) fast paths |
| **`dev`** | `uv pip install -e ".[dev]"` | `pytest` test suite |
| **`docs`** | `uv pip install -e ".[docs]"` | Build/preview this MkDocs Material site locally (`mkdocs serve`) |

---

## Verify Installation

```bash
# 1. Pure-CPU codec & hardware-planner smoke tests (0 GPU required)
CUDA_VISIBLE_DEVICES="" pytest tests/test_convert_zipfloat_cpu.py tests/test_zipinfer_profile_cpu.py

# 2. Check CLI & launch a server
zipinfer --version
python scripts/zipinfer_launch.py --model /path/to/Qwen4-35B-A3B --ctx 131072 --concurrency 4 --dry-run
```

Next step: head to the [Quickstart](quickstart.md) guide.
