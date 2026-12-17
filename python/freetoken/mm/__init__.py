"""Multimodal input handling: pad-id scheme, per-family processors, media fetch, embedding cache."""

from __future__ import annotations

import torch

# image spans become content pseudo ids above every real token id: the radix cache keys them by content and the model finds image rows by id >= MM_PAD_SHIFT_VALUE
# they are clamped back into the vocab before the embedding lookup; those rows are overwritten anyway
MM_PAD_SHIFT_VALUE = 1_000_000


def restore_placeholder(input_ids: torch.Tensor, token_id: int) -> torch.Tensor:
    """input_ids with every content pad id put back to the family's placeholder token."""
    return input_ids.masked_fill(input_ids >= MM_PAD_SHIFT_VALUE, token_id)


def mm_pad_value(item_hash: int) -> int:
    return MM_PAD_SHIFT_VALUE + item_hash % (1 << 30)


def mm_pad_span(item_hash: int, length: int) -> list[int]:
    """Encode up to 62 bits of ``item_hash`` across an image's pseudo-ID span while keeping
    every ID strictly inside ``[MM_PAD_SHIFT_VALUE, MM_PAD_SHIFT_VALUE + 2^30 - 1]`` (< 2^31).

    - Spans of length >= 3 encode all 62 bits across a 3-slot cycle (length 1 covers 30 bits,
      length 2 covers 60 bits).
    - When ``item_hash < 2^30`` (upper bits zero, e.g. synthetic small hashes in unit tests),
      every slot equals ``mm_pad_value(item_hash)`` for backward compatibility.
    """
    if length <= 0:
        return []
    p0 = MM_PAD_SHIFT_VALUE + (item_hash & ((1 << 30) - 1))
    if length == 1 or (item_hash >> 30) == 0:
        return [p0] * length
    p1 = MM_PAD_SHIFT_VALUE + ((item_hash >> 30) & ((1 << 30) - 1))
    if length == 2:
        return [p0, p1]
    p2 = MM_PAD_SHIFT_VALUE + (((item_hash >> 60) & 0x3) | ((item_hash & ((1 << 28) - 1)) << 2))
    pattern = (p0, p1, p2)
    return [pattern[i % 3] for i in range(length)]


def check_mm_pad_shift(vocab_size: int) -> None:
    if vocab_size > MM_PAD_SHIFT_VALUE:
        raise ValueError(
            f"vocab_size ({vocab_size}) exceeds MM_PAD_SHIFT_VALUE ({MM_PAD_SHIFT_VALUE}); "
            "image pseudo-ids would alias real token ids"
        )


__all__ = [
    "MM_PAD_SHIFT_VALUE",
    "check_mm_pad_shift",
    "mm_pad_span",
    "mm_pad_value",
]
