"""ZipFloat-style lossless BF16 expert-row codec and its offload H2D integration.

* :mod:`zf_codec` - format, numpy reference encoder/decoder, fixed-stride row blobs;
* :mod:`zf_kernel` - Triton decoders (standalone bundle and the offload plan kernel);
* :mod:`bank_cache` - host-side compressed expert banks + the cache-side plumbing.

Off by default: ``FREETOKEN_ZIPFLOAT_H2D=1`` makes decode misses cross PCIe as
compressed row blobs and decodes them into the slot cache on a side stream. See
``docs/research-zipfloat-h2d.md``.
"""

from . import zf_codec, zf_kernel
from .bank_cache import ZFHostBanks, zipfloat_enabled

__all__ = ["zf_codec", "zf_kernel", "ZFHostBanks", "zipfloat_enabled"]
