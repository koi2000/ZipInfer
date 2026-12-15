"""Compatibility shim: the Triton kernels live in the engine package now."""

try:
    from freetoken.moe.zipfloat.zf_kernel import *  # noqa: F401,F403
    from freetoken.moe.zipfloat.zf_kernel import (  # noqa: F401
        ZFBundle,
        bundle_from_host,
        zf_decode,
        zf_decode_gemv,
    )
except ImportError as exc:  # pragma: no cover - benchmark ergonomics only
    raise ImportError(
        "run with PYTHONPATH=python (the benchmark's documented command) so the "
        "freetoken package is importable"
    ) from exc
