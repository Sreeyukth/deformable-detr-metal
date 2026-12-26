import torch
import torch.nn.functional as F

from kernels.benchmark import Benchmark

# Feature map sizes of Grounding DINO for an 800x1066 image.
LEVELS = [(100, 134), (50, 67), (25, 34), (13, 17)]
HEADS, HEAD_DIM, POINTS = 8, 32, 4


class DeformableAttentionBenchmark(Benchmark):
    seed = 42

    def _setup(self, queries):
        tokens = sum(h * w for h, w in LEVELS)
        shape = (1, queries, HEADS, len(LEVELS), POINTS)
        self.value = torch.randn(1, tokens, HEADS, HEAD_DIM, device=self.device)
        self.loc = torch.rand(*shape, 2, device=self.device)
        self.weight = torch.rand(*shape, device=self.device) / (len(LEVELS) * POINTS)

    def _run(self):
        self.out = self.kernel.ms_deform_attn_forward(self.value, LEVELS, None, self.loc, self.weight)

    def _reference(self):
        """The `grid_sample` formulation that the kernel replaces."""
        maps = self.value.split([h * w for h, w in LEVELS], dim=1)
        sampled = []
        for level, (h, w) in enumerate(LEVELS):
            fmap = maps[level].flatten(2).transpose(1, 2).reshape(HEADS, HEAD_DIM, h, w)
            grid = (2 * self.loc[:, :, :, level] - 1).transpose(1, 2).flatten(0, 1)
            sampled.append(
                F.grid_sample(fmap, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            )
        weight = self.weight.transpose(1, 2).reshape(HEADS, 1, -1, len(LEVELS) * POINTS)
        out = (torch.stack(sampled, dim=-2).flatten(-2) * weight).sum(-1)
        return out.view(1, HEADS * HEAD_DIM, -1).transpose(1, 2).contiguous()

    def setup_encoder(self):
        self._setup(sum(h * w for h, w in LEVELS))

    def benchmark_encoder(self):
        self._run()

    def verify_encoder(self) -> torch.Tensor:
        return self._reference()

    def setup_decoder(self):
        self._setup(900)

    def benchmark_decoder(self):
        self._run()

    def verify_decoder(self) -> torch.Tensor:
        return self._reference()
