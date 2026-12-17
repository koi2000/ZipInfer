"""Qwen VL vision tower: full-attention ViT blocks and a 2x2 patch merger; DeepStack taps ride along as extra output columns."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, List

import torch
import torch.nn.functional as F
from freetoken.distributed import get_tp_info
from freetoken.layers import (
    BaseOP,
    LinearColParallelMerged,
    LinearOProj,
    LinearQKVMerged,
    LinearRowParallel,
    OPList,
)
from freetoken.layers.quantization import without_online
from freetoken.utils import div_even, init_logger

from freetoken.models.weight_stream import BlockWeightStreamer

if TYPE_CHECKING:
    from freetoken.layers.quantization import QuantConfig
    from freetoken.message import MMItem
    from .config import VisionConfig

logger = init_logger(__name__)


class VisionLayerNorm(BaseOP):
    def __init__(self, size: int, eps: float = 1e-6):
        self.weight = torch.empty(size)
        self.bias = torch.empty(size)
        self._size = size
        self._eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self._size,), self.weight, self.bias, self._eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor, head_dim: int
) -> None:
    """In-place 2D rope through the NeoX text kernel: the [c,c]/[s,s] layout is the half-rotation layout and positions index per-token cache rows."""
    S = q.shape[0]
    try:
        from freetoken.kernel.triton.rope import apply_rope_with_cos_sin_cache_inplace

        apply_rope_with_cos_sin_cache_inplace(
            positions, q.view(S, -1), k.view(S, -1), head_dim, cache, is_neox=True
        )
        return
    except ImportError:
        # only a missing triton falls back; a CUDA error must not re-run eager on a half-rotated q/k
        logger.warning_once("vision rope triton kernel unavailable; using eager")
    half = cache.shape[1] // 2
    cos = torch.cat((cache[:, :half], cache[:, :half]), dim=-1).unsqueeze(-2)
    sin = torch.cat((cache[:, half:], cache[:, half:]), dim=-1).unsqueeze(-2)
    q.copy_((q.float() * cos + _rotate_half(q.float()) * sin).to(q.dtype))
    k.copy_((k.float() * cos + _rotate_half(k.float()) * sin).to(k.dtype))


_VARLEN_FA_FN = None
_VIT_VARLEN_FA_MIN_S_SINGLE = 1024
_VIT_VARLEN_FA_MIN_S_MULTI = 256
_VIT_ZIPSCALE_MIN_M_GPU = 512
_VIT_ZIPSCALE_MIN_M_HOST = 2560
_VIT_QKV_CHUNK_ROWS = 4096
_VIT_PROJ_CHUNK_ROWS = 8192


def _get_varlen_fa():
    global _VARLEN_FA_FN
    if _VARLEN_FA_FN is None:
        try:
            from sgl_kernel.flash_attn import flash_attn_varlen_func

            _VARLEN_FA_FN = flash_attn_varlen_func
        except Exception:
            _VARLEN_FA_FN = False
    return _VARLEN_FA_FN if _VARLEN_FA_FN is not False else None


def _vit_auto_accel_enabled() -> bool:
    try:
        from freetoken.zip_config import zipinfer_mode

        return zipinfer_mode() == "auto"
    except Exception:
        return False


class VisionAttention(BaseOP):
    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = ""):
        self.num_heads = div_even(vc.num_heads, get_tp_info().size)
        self.head_dim = vc.hidden_size // vc.num_heads
        self.qkv = LinearQKVMerged(
            vc.hidden_size, self.head_dim, vc.num_heads, vc.num_heads, has_bias=True,
            quant_config=quant_config, prefix=f"{prefix}.qkv",
        )
        self.proj = LinearOProj(
            vc.hidden_size, vc.hidden_size, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.proj"
        )

    def attend(
        self,
        qkv: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        lengths: List[int],
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
    ) -> torch.Tensor:
        """Rope + bidirectional attention within each image on the fused qkv projection; returns [S, heads * head_dim]."""
        S = qkv.shape[0]
        # q/k/v stay views into the fused projection: the rope kernel takes strides, FA/SDPA need head_dim contiguous
        q, k, v = qkv.view(S, 3, self.num_heads, self.head_dim).unbind(1)
        _apply_vision_rope(q, k, cache, positions, self.head_dim)
        min_s = _VIT_VARLEN_FA_MIN_S_MULTI if len(lengths) > 1 else _VIT_VARLEN_FA_MIN_S_SINGLE
        if (
            cu_seqlens is not None
            and max_seqlen > 0
            and S >= min_s
            and qkv.is_cuda
            and qkv.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim <= 256
            and _vit_auto_accel_enabled()
        ):
            fa_fn = _get_varlen_fa()
            if fa_fn is not None:
                o = fa_fn(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=False)
                return o.reshape(S, -1)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        # bidirectional attention within each image; images never attend across
        outs = [
            F.scaled_dot_product_attention(qs, ks, vs)
            for qs, ks, vs in zip(
                torch.split(q, lengths, dim=2),
                torch.split(k, lengths, dim=2),
                torch.split(v, lengths, dim=2),
            )
        ]
        o = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
        return o[0].transpose(0, 1).reshape(S, -1)


class VisionMLP(BaseOP):
    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = ""):
        self.linear_fc1 = LinearColParallelMerged(
            vc.hidden_size, [vc.intermediate_size], has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc1"
        )
        self.linear_fc2 = LinearRowParallel(
            vc.intermediate_size, vc.hidden_size, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc2"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= _MLP_ROWS:
            return self.linear_fc2.forward(F.gelu(self.linear_fc1.forward(x), approximate="tanh"))
        # per-token op: row chunks bound the two [rows, intermediate] temporaries while the GEMMs stay large
        out = torch.empty_like(x)
        for lo in range(0, x.shape[0], _MLP_ROWS):
            rows = x[lo : lo + _MLP_ROWS]
            out[lo : lo + _MLP_ROWS] = self.linear_fc2.forward(F.gelu(self.linear_fc1.forward(rows), approximate="tanh"))
        return out


# 4096 rows x 4304 x bf16 = 34 MiB per temporary while the GEMM still fills the GPU
# FREETOKEN_VIT_MLP_ROWS=0 disables the chunking; cuBLAS may round a row chunk one bf16 ulp differently from the whole image
_MLP_ROWS = int(os.environ.get("FREETOKEN_VIT_MLP_ROWS", 4096)) or 1 << 62
# 16384 rows x 1152 x fp32 = 72 MiB per interpolation temporary
_POS_ROWS = 16384


def _resolve_zs_weight(
    linear: BaseOP, ext, *, scratch_offset: int = 0, ew_offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (W_f16, e_W), preferring streamer pre-packed buffers and falling back to non-aliasing shared scratch."""
    w_f16 = getattr(linear, "_zs_w_f16", None)
    e_w = getattr(linear, "_zs_ew", None)
    if w_f16 is not None and e_w is not None:
        return w_f16, e_w
    from freetoken.kernel.zipscale import _get_shared_bf16_scratch, _SHARED_EW_SCRATCH

    w = linear.weight
    n_out, k_in = int(w.shape[0]), int(w.shape[1])
    numel = n_out * k_in
    buf = _get_shared_bf16_scratch(w.device, scratch_offset + numel)
    w_f16 = buf[scratch_offset : scratch_offset + numel].view(torch.float16).view(n_out, k_in)
    dev_idx = w.device.index if w.device.index is not None else 0
    ew_buf = _SHARED_EW_SCRATCH.get(dev_idx)
    need_ew = ew_offset + n_out
    if ew_buf is None or ew_buf.numel() < need_ew:
        ew_buf = torch.empty(max(need_ew, 32768), dtype=torch.int8, device=w.device)
        _SHARED_EW_SCRATCH[dev_idx] = ew_buf
    e_w = ew_buf[ew_offset : ew_offset + n_out]
    ext.pack_bf16_w_into(w.contiguous(), w_f16, e_w)
    return w_f16, e_w


class VisionBlock(BaseOP):
    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = ""):
        self.norm1 = VisionLayerNorm(vc.hidden_size)
        self.norm2 = VisionLayerNorm(vc.hidden_size)
        self.attn = VisionAttention(vc, quant_config=quant_config, prefix=f"{prefix}.attn")
        self.mlp = VisionMLP(vc, quant_config=quant_config, prefix=f"{prefix}.mlp")

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        lengths: List[int],
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
    ) -> torch.Tensor:
        x = x + self._attention(x, cache, positions, lengths, cu_seqlens, max_seqlen)
        return x + self.mlp.forward(self.norm2.forward(x))

    def _attention(
        self,
        x: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        lengths: List[int],
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
    ) -> torch.Tensor:
        # each temporary dies inside the next call: norm out in the qkv GEMM, qkv in attention, its output in proj
        o = self.attn.attend(
            self.attn.qkv.forward(self.norm1.forward(x)), cache, positions, lengths, cu_seqlens, max_seqlen
        )
        return self.attn.proj.forward(o)

    def forward_zipscale(
        self,
        x: torch.Tensor,
        cache: torch.Tensor,
        positions: torch.Tensor,
        lengths: List[int],
        cu_seqlens: torch.Tensor | None,
        max_seqlen: int,
        ext,
        ws: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """L2-tiled fused ZipScale-FP16 (330T CUBLAS_COMPUTE_16F) ViT block:
          - 4096-row L2-hot norm1 -> QKV GEMM -> in-place BF16 rescale+bias -> Varlen FA
          - 8192-row L2-hot quantize(o) -> proj GEMM -> residual-fused x += proj_out
          - 4096-row L2-hot norm2 -> fc1 -> fused rescale+bias+GELU_tanh+quant -> fc2 -> x += mlp_out
        """
        M = int(x.shape[0])
        h_f16 = ws["h_f16"]
        e_x = ws["e_x"]

        # 1. L2-hot chunked norm1 -> ZipScale-FP16 -> QKV GEMM -> in-place BF16 rescale+bias -> Varlen FA
        w_qkv, ew_qkv = _resolve_zs_weight(self.attn.qkv, ext, scratch_offset=0, ew_offset=0)
        qkv_out = torch.empty((M, int(w_qkv.shape[0])), dtype=torch.bfloat16, device=x.device)
        b_qkv = self.attn.qkv.bias
        for lo in range(0, M, _VIT_QKV_CHUNK_ROWS):
            hi = min(lo + _VIT_QKV_CHUNK_ROWS, M)
            rows = hi - lo
            h_c = h_f16[:rows]
            ex_c = e_x[:rows]
            qkv_c_f16 = qkv_out[lo:hi].view(torch.float16)
            ext.fused_layernorm_quant_fp16(x[lo:hi], self.norm1.weight, self.norm1.bias, self.norm1._eps, h_c, ex_c)
            ext.cublas16f_gemm_raw(h_c, w_qkv, qkv_c_f16)
            ext.rescale_bias_bf16(qkv_c_f16, ex_c, ew_qkv, b_qkv, None)
        o = self.attn.attend(qkv_out, cache, positions, lengths, cu_seqlens, max_seqlen)
        del qkv_out

        # 2. L2-hot chunked in-place quantize(o) -> proj GEMM -> residual-fused x += proj_out
        o = o.contiguous()
        w_proj, ew_proj = _resolve_zs_weight(self.attn.proj, ext, scratch_offset=0, ew_offset=0)
        b_proj = self.attn.proj.bias
        for lo in range(0, M, _VIT_PROJ_CHUNK_ROWS):
            hi = min(lo + _VIT_PROJ_CHUNK_ROWS, M)
            rows = hi - lo
            o_c = o[lo:hi]
            h_c = h_f16[:rows]
            ex_c = e_x[:rows]
            ext.quantize_x_into(o_c, o_c.view(torch.float16), ex_c)
            ext.cublas16f_gemm_raw(o_c.view(torch.float16), w_proj, h_c)
            ext.rescale_bias_bf16(h_c, ex_c, ew_proj, b_proj, x[lo:hi])
        del o

        # 3. Row-chunked fused norm2 -> fc1 -> fused rescale+bias+GELU_tanh+quant -> fc2 -> x += mlp_out
        # Use two disjoint scratch slices so fc1 and fc2 never alias under GPU-resident placement.
        w_fc1, ew_fc1 = _resolve_zs_weight(self.mlp.linear_fc1, ext, scratch_offset=0, ew_offset=0)
        w_fc2, ew_fc2 = _resolve_zs_weight(
            self.mlp.linear_fc2, ext, scratch_offset=w_fc1.numel(), ew_offset=int(w_fc1.shape[0])
        )
        fc1_buf = ws["fc1_f16"]
        mid_buf = ws["mid_f16"]
        e_mid = ws["e_mid"]
        b_fc1 = self.mlp.linear_fc1.bias
        b_fc2 = self.mlp.linear_fc2.bias
        for lo in range(0, M, _MLP_ROWS):
            hi = min(lo + _MLP_ROWS, M)
            rows = hi - lo
            x_c = x[lo:hi]
            h_c = h_f16[:rows]
            ex_c = e_x[:rows]
            fc1_c = fc1_buf[:rows]
            mid_c = mid_buf[:rows]
            em_c = e_mid[:rows]
            ext.fused_layernorm_quant_fp16(x_c, self.norm2.weight, self.norm2.bias, self.norm2._eps, h_c, ex_c)
            ext.cublas16f_gemm_raw(h_c, w_fc1, fc1_c)
            ext.fused_rescale_bias_gelu_quant_fp16(fc1_c, ex_c, ew_fc1, b_fc1, mid_c, em_c)
            ext.cublas16f_gemm_raw(mid_c, w_fc2, h_c)
            ext.rescale_bias_bf16(h_c, em_c, ew_fc2, b_fc2, x_c)
        return x


class _Conv3dParams(BaseOP):
    def __init__(self, out_ch: int, shape: tuple):
        self.weight = torch.empty(out_ch, *shape)
        self.bias = torch.empty(out_ch)

    forward = None


class _EmbeddingParams(BaseOP):
    def __init__(self, rows: int, dim: int):
        self.weight = torch.empty(rows, dim)

    forward = None


class VisionConv3dPatchEmbed(BaseOP):
    """Kept as a real Conv3d (kernel == stride): an equivalent unfolded matmul rounds differently."""

    def __init__(self, vc: VisionConfig):
        self._shape = (vc.in_channels, vc.temporal_patch_size, vc.patch_size, vc.patch_size)
        self.proj = _Conv3dParams(vc.hidden_size, self._shape)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = pixel_values.view(-1, *self._shape).to(self.proj.weight.dtype)
        out = F.conv3d(x, self.proj.weight, self.proj.bias, stride=self._shape[1:])
        return out.view(x.shape[0], -1)


class VisionPatchMerger(BaseOP):
    def __init__(
        self,
        vc: VisionConfig,
        use_postshuffle_norm: bool = False,
        *,
        quant_config: QuantConfig | None = None,
        prefix: str = "",
    ):
        merged = vc.hidden_size * vc.spatial_merge_size**2
        # the DeepStack mergers normalize the 2x2-merged vector, the final merger each patch
        self.norm = VisionLayerNorm(merged if use_postshuffle_norm else vc.hidden_size)
        self.linear_fc1 = LinearColParallelMerged(
            merged, [merged], has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc1"
        )
        self.linear_fc2 = LinearRowParallel(
            merged, vc.out_hidden_size, has_bias=True, quant_config=quant_config, prefix=f"{prefix}.linear_fc2"
        )
        self._merged = merged
        self._postshuffle_norm = use_postshuffle_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._postshuffle_norm:
            x = self.norm.forward(x.view(-1, self._merged))
        else:
            x = self.norm.forward(x).view(-1, self._merged)
        return self.linear_fc2.forward(F.gelu(self.linear_fc1.forward(x)))


class Qwen3VLVisionModel(BaseOP):
    """Pixels -> per-image soft tokens [sum(h*w)/merge^2, out_hidden x (1 + DeepStack levels)].

    Columns past out_hidden are the DeepStack side features in deepstack_visual_indexes order.
    """

    def __init__(self, vc: VisionConfig, *, quant_config: QuantConfig | None = None, prefix: str = "visual"):
        # Strip lossy online quant (e.g. FP8/MXFP4) that breaks fixed block tensor layouts;
        # lossless OS-ZipFloat host streaming & ZipScale-FP16 TC acceleration run natively in BlockWeightStreamer/VisionBlock.
        quant_config = without_online(quant_config)
        self.patch_embed = VisionConv3dPatchEmbed(vc)
        self.pos_embed = _EmbeddingParams(vc.num_position_embeddings, vc.hidden_size)
        self.blocks = OPList(
            [VisionBlock(vc, quant_config=quant_config, prefix=f"{prefix}.blocks.{i}") for i in range(vc.depth)]
        )
        self.merger = VisionPatchMerger(vc, quant_config=quant_config, prefix=f"{prefix}.merger")
        self.deepstack_merger_list = OPList(
            [
                VisionPatchMerger(
                    vc, use_postshuffle_norm=True, quant_config=quant_config, prefix=f"{prefix}.deepstack_merger_list.{k}"
                )
                for k in range(len(vc.deepstack_visual_indexes))
            ]
        )
        self._vc = vc
        self._num_grid_per_side = int(vc.num_position_embeddings**0.5)
        self._inv_dim = (vc.hidden_size // vc.num_heads) // 2
        self._inv_freq: torch.Tensor | None = None
        self._streamer: BlockWeightStreamer | None = None

    def place_weights(self, mode: str) -> None:
        """gpu: every tensor resident; host: block tensors in pinned banks streamed two blocks at a time (mergers and embeddings stay resident)."""
        if mode == "host" and self._streamer is None:
            self._streamer = BlockWeightStreamer(self.blocks.op_list, self.pos_embed.weight.device)
        elif mode == "gpu" and self._streamer is not None:
            self._streamer.unstream()
            self._streamer = None
        elif mode not in ("gpu", "host"):
            raise ValueError(f"unknown vision weight placement {mode!r}")

    def _blocks(self, *, zipscale_fp16: bool = False, already_begun: bool = False):
        if self._streamer is None:
            return enumerate(self.blocks.op_list)
        return self._streamer.blocks(self.blocks.op_list, zipscale_fp16=zipscale_fp16, already_begun=already_begun)

    def _can_use_zipscale(self, num_patches: int, device: torch.device) -> bool:
        """Gate ZipScale-FP16 ViT fast path strictly to empirically net-positive regimes in ZIPINFER_MODE=auto.
        Under host-streamed weights, images with M < 2560 are strictly PCIe-bound so BF16 stays 0-bit exact & faster."""
        min_m = _VIT_ZIPSCALE_MIN_M_HOST if self._streamer is not None else _VIT_ZIPSCALE_MIN_M_GPU
        if num_patches < min_m or device.type != "cuda":
            return False
        if get_tp_info().size != 1:
            return False
        vc = self._vc
        if (
            (vc.hidden_size % 8) != 0
            or vc.hidden_size > 6144
            or (vc.intermediate_size % 8) != 0
            or vc.intermediate_size > 8192
        ):
            return False
        if self.pos_embed.weight.dtype != torch.bfloat16:
            return False
        try:
            from freetoken.zip_config import gpu_has_2x_fp16_tc, zipinfer_mode

            if zipinfer_mode() != "auto" or not gpu_has_2x_fp16_tc(device.index):
                return False
        except Exception:
            return False
        if not self.blocks.op_list:
            return False
        blk0 = self.blocks.op_list[0]
        for lin in (blk0.attn.qkv, blk0.attn.proj, blk0.mlp.linear_fc1, blk0.mlp.linear_fc2):
            w = getattr(lin, "weight", None)
            if w is None or not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.ndim != 2:
                return False
        return True

    def _add_pos_embed(self, x: torch.Tensor, grid: torch.Tensor) -> None:
        """x += bilinear resample of the position table, in row chunks so the fp32 temporaries stay small."""
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights

        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid,
            num_grid_per_side=self._num_grid_per_side,
            mode="bilinear",
            align_corners=True,
            spatial_merge_size=self._vc.spatial_merge_size,
        )
        table = self.pos_embed.weight
        for lo in range(0, x.shape[0], _POS_ROWS):
            idx, w = interp_idx[lo : lo + _POS_ROWS], interp_w[lo : lo + _POS_ROWS]
            # one corner at a time, multiply then add: the same per-element arithmetic as the fused [S, 4, hidden] .sum(1)
            acc = F.embedding(idx[:, 0], table).float() * w[:, 0, None]
            for k in range(1, idx.shape[1]):
                acc += F.embedding(idx[:, k], table).float() * w[:, k, None]
            x[lo : lo + _POS_ROWS].add_(acc.to(x.dtype))

    def _rope_table(self, grid: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        from transformers.vision_utils import get_vision_position_ids

        if self._inv_freq is None or self._inv_freq.device != device:
            # built lazily: the model itself is constructed on the meta device
            # kept in the model dtype (bf16) on purpose; fp32 here would change the rope numerics
            inv_dim = self._inv_dim
            self._inv_freq = (
                1.0 / (10000.0 ** (torch.arange(0, inv_dim, 2, dtype=torch.float32, device=device) / inv_dim))
            ).to(self.pos_embed.weight.dtype)
        pos_ids = get_vision_position_ids(grid, self._vc.spatial_merge_size)
        # long * bf16 -> bf16 freqs on purpose; fp32 freqs would round differently
        freqs = (pos_ids.unsqueeze(-1) * self._inv_freq).flatten(1)  # [S, head_dim/2]
        # per-token rope rows [cos | sin] consumed by the NeoX kernel via positions=arange
        cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.float32).contiguous()
        positions = torch.arange(pos_ids.shape[0], dtype=torch.int32, device=device)
        return cache, positions

    def _embed(
        self,
        pixel_values: torch.Tensor,
        grid_thw: List[List[int]],
        *,
        prefetch_streamer: bool = False,
        prefetch_zipscale: bool = False,
        include_cu_seqlens: bool = True,
    ) -> tuple[torch.Tensor, tuple]:
        """Patch embeddings with the position table added, and the attention inputs every block takes."""
        from transformers.vision_utils import get_vision_cu_seqlens

        device = self.pos_embed.weight.device
        grid = torch.tensor(grid_thw, dtype=torch.long, device=device)
        pixels_dev = pixel_values.to(device)
        if prefetch_streamer and self._streamer is not None:
            # Overlap block 0 & 1 PCIe H2D + OS-ZipFloat decode with patch_embed/pos_embed/rope compute!
            self._streamer.begin_forward(zipscale_fp16=prefetch_zipscale)
        x = self.patch_embed.forward(pixels_dev)
        self._add_pos_embed(x, grid)
        cache, positions = self._rope_table(grid, device)
        cu_seqlens_raw = get_vision_cu_seqlens(grid)
        lengths = torch.diff(cu_seqlens_raw).tolist()
        if include_cu_seqlens:
            cu_seqlens = cu_seqlens_raw.to(dtype=torch.int32, device=device).contiguous()
            max_seqlen = max(lengths) if lengths else 0
            return x, (cache, positions, lengths, cu_seqlens, max_seqlen)
        return x, (cache, positions, lengths)

    def _encode(
        self, pixel_values: torch.Tensor, grid_thw: List[List[int]], groups: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Pixels through the patch embedding and the block stack; with ``groups`` each DeepStack tap's merged feature is copied into groups[1 + k]."""
        taps = self._vc.deepstack_visual_indexes
        device = self.pos_embed.weight.device
        num_patches = int(pixel_values.shape[0])
        use_zs = self._can_use_zipscale(num_patches, device)
        zs_ext = None
        if use_zs:
            try:
                from freetoken.kernel.zipscale import load_zipscale_ext

                zs_ext = load_zipscale_ext()
            except Exception:
                use_zs = False

        prefetched = self._streamer is not None
        x, attn = self._embed(
            pixel_values,
            grid_thw,
            prefetch_streamer=prefetched,
            prefetch_zipscale=use_zs,
            include_cu_seqlens=True,
        )
        if use_zs and zs_ext is not None:
            M, H = int(x.shape[0]), int(x.shape[1])
            I = self._vc.intermediate_size
            mlp_rows = min(M, _MLP_ROWS)
            h_rows = min(M, max(_VIT_QKV_CHUNK_ROWS, _VIT_PROJ_CHUNK_ROWS, mlp_rows))
            ws = {
                "h_f16": torch.empty((h_rows, H), dtype=torch.float16, device=device),
                "e_x": torch.empty((h_rows,), dtype=torch.int8, device=device),
                "fc1_f16": torch.empty((mlp_rows, I), dtype=torch.float16, device=device),
                "mid_f16": torch.empty((mlp_rows, I), dtype=torch.float16, device=device),
                "e_mid": torch.empty((mlp_rows,), dtype=torch.int8, device=device),
            }
            cache, positions, lengths, cu_seqlens, max_seqlen = attn
            for i, blk in self._blocks(zipscale_fp16=True, already_begun=prefetched):
                x = blk.forward_zipscale(x, cache, positions, lengths, cu_seqlens, max_seqlen, zs_ext, ws)
                if groups is not None and i in taps:
                    k = taps.index(i)
                    groups[1 + k].copy_(self.deepstack_merger_list.op_list[k].forward(x), non_blocking=True)
            return x

        for i, blk in self._blocks(zipscale_fp16=False, already_begun=prefetched):
            x = blk.forward(x, *attn)
            if groups is not None and i in taps:
                k = taps.index(i)
                groups[1 + k].copy_(self.deepstack_merger_list.op_list[k].forward(x), non_blocking=True)
        return x

    @staticmethod
    def _unpark(groups: torch.Tensor, device: torch.device) -> torch.Tensor:
        """[rows, n * width] on the device from host slabs [n, rows, width]; group k fills columns k*width:(k+1)*width."""
        n, rows, width = groups.shape
        out = torch.empty(rows, n * width, dtype=groups.dtype, device=device)
        for k in range(n):
            out[:, k * width : (k + 1) * width].copy_(groups[k], non_blocking=True)
        return out

    @torch.inference_mode()
    def forward(self, pixel_values: torch.Tensor, grid_thw: List[List[int]]) -> torch.Tensor:
        """Soft tokens [rows, width x (1 + taps)], rows = sum(h*w) / merge^2: the merger's columns first, then one DeepStack tap per range.

        Same numbers as ``forward_naive``.
        """
        vc = self._vc
        taps = vc.deepstack_visual_indexes
        if not taps:
            return self.merger.forward(self._encode(pixel_values, grid_thw))
        # the merger outputs leave the GPU as they are produced and come back after the last block, so only the block working set is resident while the blocks run
        rows = pixel_values.shape[0] // vc.spatial_merge_size**2
        groups = torch.empty(
            (1 + len(taps), rows, vc.out_hidden_size), dtype=self.pos_embed.weight.dtype, device="cpu",
            pin_memory=torch.cuda.is_available(),
        )
        x = self._encode(pixel_values, grid_thw, groups)
        groups[0].copy_(self.merger.forward(x), non_blocking=True)
        del x
        return self._unpark(groups, self.pos_embed.weight.device)

    @torch.inference_mode()
    def forward_naive(self, pixel_values: torch.Tensor, grid_thw: List[List[int]]) -> torch.Tensor:
        """Reference forward, written the plain way: the block stack, then the merger outputs side by side."""
        taps = self._vc.deepstack_visual_indexes
        x, attn = self._embed(pixel_values, grid_thw, prefetch_streamer=False, include_cu_seqlens=False)
        features = []
        for i, blk in self._blocks(zipscale_fp16=False, already_begun=False):
            x = blk.forward(x, *attn)
            if i in taps:
                features.append(self.deepstack_merger_list.op_list[taps.index(i)].forward(x))
        return torch.cat([self.merger.forward(x)] + features, dim=1)


class QwenVLVisionMixin:
    """The engine hooks of a wrapper that owns a Qwen VL tower as ``self.visual``."""

    visual: Qwen3VLVisionModel

    def place_encoder_weights(self, mode: str) -> None:
        self.visual.place_weights(mode)

    def encode(self, item: MMItem) -> torch.Tensor:
        return self.visual.forward(item.feature, [item.grid_thw])

    def encode_batch(self, items: list[MMItem], max_batch_patches: int = 32768) -> list[torch.Tensor]:
        """Batch multiple Qwen-VL image items into a single ViT tower pass (up to ``max_batch_patches``
        patches per pass) so host-streamed ViT blocks (~823 MB on Qwen4/Flash-Next) cross PCIe ONCE
        per multi-image batch instead of once per image. Varlen cu_seqlens keeps per-image attention
        strictly isolated; note that cuBLAS GEMM tiling and ``_MLP_ROWS`` chunk boundaries can differ
        by <=1 BF16 ULP vs individual encodes, so ``ZIPINFER_MODE=deterministic`` encodes per-image."""
        if len(items) <= 1:
            return [self.encode(it) for it in items]
        merge_sq = self.visual._vc.spatial_merge_size ** 2
        results: list[torch.Tensor] = []
        group: list[MMItem] = []
        group_patches = 0

        def _flush(grp: list[MMItem]) -> None:
            if len(grp) == 1:
                results.append(self.visual.forward(grp[0].feature, [grp[0].grid_thw]))
                return
            pixels = torch.cat([it.feature for it in grp], dim=0)
            grids = [it.grid_thw for it in grp]
            cat_out = self.visual.forward(pixels, grids)
            row_counts = [int(it.feature.shape[0]) // merge_sq for it in grp]
            results.extend(torch.split(cat_out, row_counts, dim=0))

        for it in items:
            n_patches = int(it.feature.shape[0])
            if group and group_patches + n_patches > max_batch_patches:
                _flush(group)
                group = []
                group_patches = 0
            group.append(it)
            group_patches += n_patches
        if group:
            _flush(group)
        return results


__all__ = ["Qwen3VLVisionModel", "QwenVLVisionMixin"]
