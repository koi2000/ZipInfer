# Contributing to ZipInfer

Thanks for helping improve **ZipInfer**! Built on top of the open-source [FreeToken](https://github.com/FlashML-org/FreeToken) runtime, ZipInfer focuses on squeezing maximum lossless-weight throughput, context capacity, and tail-latency isolation out of consumer and single-GPU setups.

---

## Reporting Issues

Before opening a new issue, search [existing issues](https://github.com/koi2000/ZipInfer/issues) and check the [Documentation](https://koi2000.github.io/ZipInfer/).

Please include reproducible details:
1. Hardware: GPU & VRAM, CPU & system RAM, OS, NVIDIA driver, and CUDA toolkit (`nvcc --version`).
2. Software: `git rev-parse --short HEAD`, PyTorch/Triton versions, and exact launch command (`ZIPINFER_MODE=auto|deterministic|off`).
3. Checkpoint: Hugging Face or ModelScope repository ID (e.g., `Qwen/Qwen4-35B-A3B`).
4. Full server log and failing request payload.

---

## Pull Request Standards

1. **Zero-Config Default Discipline**: Production optimizations belong under the unified `ZIPINFER_MODE=auto | deterministic | off` knob rather than adding fragmented environment variables.
2. **Profile Before Optimizing ("No Profile, No Code")**: Performance PRs must include before/after hardware measurements (e.g., via `scripts/profile_bottlenecks.py` or `benchmarks/zipinfer/`) on real model shapes with zero regressions across protected workloads.
3. **Kernel Quality Gates**:
   - CUDA/PTX kernels: verify `cuobjdump --dump-resource-usage` (`STACK:0, LOCAL:0` wherever feasible) and `compute-sanitizer --tool memcheck` (`0 errors`).
   - Compression codecs: strict **0-bit lossless** round-trip verification (`tests/test_convert_zipfloat_cpu.py`).
   - Compute kernels: report `cos_sim`, `rel_L2`, and end-to-end greedy/accuracy checks.
4. **Repository Hygiene**: Never commit compiled `.so`/`.o` binaries, local absolute paths, temporary `.nsys-rep`/`.sqlite` profiles, or scratch `rsi_ledger.jsonl` logs.

---

## Development Setup

```bash
git clone https://github.com/koi2000/ZipInfer.git
cd ZipInfer
uv venv && source .venv/bin/activate
uv pip install -e ".[accel,dev]"
```

### Fast Kernel Iteration (Zero-Restart Hot-Reload)

To iterate on CUDA/Triton/Python kernels in ~1 second without reloading 100+ GiB model weights, see the [Profiling & Hot-Reload Developer Guide](docs/PROFILING_AND_HOTRELOAD.md).

### Running Tests

```bash
# Pure CPU unit tests (0 GPU required)
CUDA_VISIBLE_DEVICES="" pytest tests/test_convert_zipfloat_cpu.py tests/test_zipinfer_profile_cpu.py tests/test_agent_protocol_and_mm_cpu.py tests/test_unified_vmm_policy_cpu.py

# GPU kernel & engine verification
CUDA_VISIBLE_DEVICES=0 pytest tests/test_zip_kernels_gpu.py tests/test_unified_vmm_pool_gpu.py -m "not slow"
```

### Previewing the Documentation Site Locally

```bash
pip install -e ".[docs]"
mkdocs serve
```

---

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<scope>): <subject>
```

Examples: `feat(vmm): add transient VRAM borrow for layer-first prefill`, `perf(moe): enable 3-way sparse prefill on fp8_block`, `docs(site): add MkDocs Material GitHub Pages workflow`.

## License

By contributing to ZipInfer, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
