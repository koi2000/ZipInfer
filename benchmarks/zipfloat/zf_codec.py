"""Compatibility shim: the codec lives in the engine package now.

Kept so ``benchmarks/zipfloat/bench_zipfloat.py`` (and its ``--json-out`` runs) keep
working unchanged; the format definition is single-sourced in
``freetoken.moe.zipfloat.zf_codec``.
"""

try:
    from freetoken.moe.zipfloat.zf_codec import *  # noqa: F401,F403
    from freetoken.moe.zipfloat.zf_codec import _MODE_IDS, _MODE_NAMES, _SECTIONS, _SECTION_ALIGN  # noqa: F401
except ImportError as exc:  # pragma: no cover - benchmark ergonomics only
    raise ImportError(
        "run with PYTHONPATH=python (the benchmark's documented command) so the "
        "freetoken package is importable"
    ) from exc
