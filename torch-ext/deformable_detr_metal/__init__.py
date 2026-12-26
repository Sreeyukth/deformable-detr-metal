from typing import List, Optional, Tuple, Union

import torch

from . import layers
from .op import deform_attn


def ms_deform_attn_forward(
    value: torch.Tensor,
    spatial_shapes: Union[torch.Tensor, List[Tuple[int, int]]],
    level_start_index: Optional[torch.Tensor],
    sampling_loc: torch.Tensor,
    attn_weight: torch.Tensor,
    im2col_step: int = 64,
) -> torch.Tensor:
    """Multi-scale deformable attention on Apple GPUs. Inference only.

    Takes the same arguments as `kernels-community/deformable-detr`:

    - value: `[batch, tokens, heads, head_dim]`, `head_dim` a multiple of 4
    - spatial_shapes: (height, width) of each level. A list avoids a GPU sync that a tensor needs.
    - sampling_loc: `[batch, queries, heads, levels, points, 2]`, (x, y) in 0..1
    - attn_weight: `[batch, queries, heads, levels, points]`

    `level_start_index` and `im2col_step` are accepted for compatibility and not used.
    Returns `[batch, queries, heads * head_dim]` in the dtype of `value`, or float32 under autocast.
    """
    if isinstance(spatial_shapes, torch.Tensor):
        spatial_shapes = spatial_shapes.tolist()
    flat = [int(size) for shape in spatial_shapes for size in shape]
    return deform_attn(value, flat, sampling_loc, attn_weight)


__all__ = ["layers", "ms_deform_attn_forward"]
