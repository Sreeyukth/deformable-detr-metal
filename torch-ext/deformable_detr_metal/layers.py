from typing import List, Tuple

import torch
from torch import nn

from .op import deform_attn


class MultiScaleDeformableAttention(nn.Module):
    has_backward: bool = False
    can_torch_compile: bool = True

    def forward(
        self,
        value: torch.Tensor,
        value_spatial_shapes: torch.Tensor,
        value_spatial_shapes_list: List[Tuple],
        level_start_index: torch.Tensor,
        sampling_locations: torch.Tensor,
        attention_weights: torch.Tensor,
        im2col_step: int,
    ):
        return deform_attn(
            value,
            [size for shape in value_spatial_shapes_list for size in shape],
            sampling_locations,
            attention_weights,
        )


__all__ = ["MultiScaleDeformableAttention"]
