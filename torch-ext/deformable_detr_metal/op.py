from functools import lru_cache
from pathlib import Path
from typing import List

import torch

from ._ops import add_op_namespace_prefix, ops

_SOURCE = (Path(__file__).parent / "msda.metal").read_text()


@lru_cache(maxsize=None)
def _library(head_dim: int):
    return torch.mps.compile_shader(f"#define HEAD_DIM4 {head_dim // 4}u\n{_SOURCE}")


# `spatial_shapes` is flattened to (h0, w0, h1, w1, ...), since op schemas have no nested lists.
@torch.library.custom_op(
    add_op_namespace_prefix("ms_deform_attn_forward"), mutates_args=(), device_types="mps"
)
def _ms_deform_attn_forward(
    value: torch.Tensor,
    spatial_shapes: List[int],
    sampling_loc: torch.Tensor,
    attn_weight: torch.Tensor,
) -> torch.Tensor:
    batch, tokens, heads, head_dim = value.shape
    _, queries, _, levels, points, _ = sampling_loc.shape
    if head_dim == 0 or head_dim % 4:
        raise ValueError(f"head dimension must be a multiple of 4, got {head_dim}")

    heights, widths = spatial_shapes[::2], spatial_shapes[1::2]
    # The shader indexes raw buffers, so mismatched shapes would read out of bounds.
    if (
        sampling_loc.shape != (batch, queries, heads, levels, points, 2)
        or attn_weight.shape != (batch, queries, heads, levels, points)
        or len(heights) != levels
        or len(widths) != levels
        or min(spatial_shapes, default=0) < 0
        or sum(h * w for h, w in zip(heights, widths)) != tokens
    ):
        raise ValueError(
            f"inconsistent shapes: value {tuple(value.shape)}, spatial_shapes {spatial_shapes}, "
            f"sampling_loc {tuple(sampling_loc.shape)}, attn_weight {tuple(attn_weight.shape)}"
        )

    level_info, start = [], 0
    for h, w in zip(heights, widths):
        level_info += [h, w, start]
        start += h * w

    # Half precision cannot place sampling points accurately, so compute in float32.
    # The shader ignores strides, hence contiguous().
    v, loc, weight = (t.float().contiguous() for t in (value, sampling_loc, attn_weight))
    out = torch.empty(batch, queries, heads * head_dim, dtype=torch.float32, device=value.device)
    if out.numel():
        _library(head_dim).msda_forward(
            out,
            v,
            loc,
            weight,
            level_info,
            [tokens, queries, heads, levels, points],
            threads=(heads, queries, batch),
        )
    return out.to(value.dtype)


# Lets `torch.compile` trace the op.
@_ms_deform_attn_forward.register_fake
def _ms_deform_attn_forward_fake(value, spatial_shapes, sampling_loc, attn_weight):
    batch, _, heads, head_dim = value.shape
    return value.new_empty(batch, sampling_loc.shape[1], heads * head_dim)


def deform_attn(value, spatial_shapes, sampling_loc, attn_weight):
    # Autocast runs `grid_sample`, and so the original layer, in float32.
    if torch.is_autocast_enabled("mps"):
        value, sampling_loc, attn_weight = value.float(), sampling_loc.float(), attn_weight.float()
    return ops.ms_deform_attn_forward(value, spatial_shapes, sampling_loc, attn_weight)
