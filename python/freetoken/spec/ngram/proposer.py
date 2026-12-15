"""Model-free prompt-lookup proposer.

No draft model and no training: each step looks up the longest suffix of the request's
committed token history that occurred earlier in that same history, and copies the
tokens that followed the earlier occurrence. The target verifies every draft, so
outputs stay exact. All state is host-side; the device never syncs for a proposal.

This is deliberately a small baseline, not the final policy: one contiguous copy, own
history only, fixed k drafts. It is meant to be A/B'd on copy-heavy (code/agent) and
dense/fused targets; on offload MoE reasoning it can lose because every step still pays
a k+1-row verify forward.
"""

from __future__ import annotations

from typing import ClassVar

import torch

from freetoken.spec.proposer import Proposer, SpecProposal

_MIN_N = 1
_MAX_N = 4
_DEFAULT_K = 4
_MAX_K = 8


class _Hist:
    """Incremental n-gram index over one request's host token history."""

    __slots__ = ("tokens", "indexed", "last")

    def __init__(self) -> None:
        self.tokens: list[int] = []
        # last[n] maps the n-token suffix -> positions (end index, inclusive)
        self.last: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(_MAX_N + 1)]
        self.indexed = 0

    def sync(self, tokens: list[int]) -> None:
        # History only grows. Rebuild if a caller ever hands a shorter list.
        if len(tokens) < len(self.tokens):
            self.tokens = []
            self.last = [{} for _ in range(_MAX_N + 1)]
            self.indexed = 0
        if len(tokens) > len(self.tokens):
            self.tokens.extend(tokens[len(self.tokens):])
        while self.indexed < len(self.tokens):
            i = self.indexed
            for n in range(_MIN_N, min(_MAX_N, i + 1) + 1):
                key = tuple(self.tokens[i - n + 1:i + 1])
                self.last[n].setdefault(key, []).append(i)
            self.indexed += 1

    def lookup(self, k: int, fallback: int) -> list[int]:
        end = len(self.tokens)
        for n in range(min(_MAX_N, end - 1), _MIN_N - 1, -1):
            key = tuple(self.tokens[end - n:end])
            positions = self.last[n].get(key)
            if not positions:
                continue
            # Need a previous occurrence whose continuation starts in this history.
            for pos in reversed(positions):
                start = pos + 1
                if pos >= end - n:
                    continue
                out = self.tokens[start:start + k]
                if out:
                    return out + [fallback] * (k - len(out))
        return [fallback] * k


class NGramProposer(Proposer):
    """Prompt-lookup drafts over the request's own committed host history."""

    radix_lookahead: ClassVar[bool] = False

    @classmethod
    def adjust_config(cls, config, override) -> None:
        super().adjust_config(config, override)
        if getattr(config, "speculative_draft_model_path", None):
            raise ValueError("ngram proposer takes no --speculative-draft-model-path")
        if getattr(config, "speculative_token_map", None):
            raise ValueError("ngram proposer takes no --speculative-token-map")

    @classmethod
    def num_steps(cls, config) -> tuple[int, int]:
        return _DEFAULT_K, _MAX_K

    def __init__(self, config, target_model) -> None:
        super().__init__(config, target_model)
        self.vocab_size = int(config.model_config.vocab_size)
        self._states: dict[tuple[int, int], _Hist] = {}
        self._host: torch.Tensor | None = None
        self._dev: torch.Tensor | None = None
        self._rows = 0

    def attach(self, ctx) -> None:
        self.ctx = ctx
        cap = self.config.max_running_req + 1
        self._rows = cap
        self._host = torch.zeros((cap, self.k), dtype=torch.int64, pin_memory=True)
        self._dev = torch.zeros((cap, self.k), dtype=torch.int64, device=ctx.device)

    def detach(self, *, keep_kv: bool) -> None:
        self._states.clear()
        self._host = None
        self._dev = None
        self.ctx = None

    def _history(self, req) -> list[int]:
        # input_ids[cached_len] is the pending token; the committed context ends there.
        return req.input_ids[: req.cached_len + 1].tolist()

    def on_prefill(self, batch, next_tokens_gpu) -> None:
        # Build the index while the prefill forward is still in flight.
        for req in batch.reqs:
            key = (req.table_idx, req.uid)
            state = self._states.setdefault(key, _Hist())
            state.sync(self._history(req))

    def propose(self, reqs, rows, pending) -> SpecProposal:
        assert self._host is not None and self._dev is not None
        host = self._host
        for i, req in enumerate(reqs):
            key = (req.table_idx, req.uid)
            state = self._states.get(key)
            if state is None:
                state = self._states[key] = _Hist()
            hist = self._history(req)
            state.sync(hist)
            fallback = hist[-1] if hist else 0
            if not (0 <= fallback < self.vocab_size):
                fallback = 0
            drafts = state.lookup(self.k, fallback)
            drafts = [d if 0 <= d < self.vocab_size else fallback for d in drafts]
            host[i].copy_(torch.tensor(drafts, dtype=torch.int64))
        self._dev[: len(reqs)].copy_(host[: len(reqs)], non_blocking=True)
        return SpecProposal(draft_token_ids=self._dev[: len(reqs)])

    def release(self, req) -> None:
        self._states.pop((req.table_idx, req.uid), None)
