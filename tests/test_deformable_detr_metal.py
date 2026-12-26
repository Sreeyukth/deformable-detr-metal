import kernels
import pytest
import torch
import torch.nn.functional as F

REPO = "Sreeyukth/deformable-detr-metal"
kernel = kernels.get_kernel(REPO, version=1, trust_remote_code=[REPO])

LEVELS = [(25, 34), (13, 17), (7, 9), (4, 5)]


def make(batch=1, queries=50, heads=8, dim=32, points=4, levels=LEVELS, lo=0.0, hi=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = sum(h * w for h, w in levels)
    value = torch.randn(batch, tokens, heads, dim, generator=g)
    loc = torch.rand(batch, queries, heads, len(levels), points, 2, generator=g) * (hi - lo) + lo
    weight = torch.randn(batch, queries, heads, len(levels) * points, generator=g).softmax(-1)
    return value, loc, weight.view(batch, queries, heads, len(levels), points)


def reference(value, loc, weight, levels=LEVELS):
    """The usual `grid_sample` formulation, in float64 on the CPU."""
    value, loc, weight = value.double(), loc.double(), weight.double()
    batch, _, heads, dim = value.shape
    queries = loc.shape[1]
    out = torch.zeros(batch * heads, dim, queries, dtype=torch.float64)
    start = 0
    for level, (h, w) in enumerate(levels):
        fmap = value[:, start : start + h * w].permute(0, 2, 3, 1).reshape(batch * heads, dim, h, w)
        grid = (2 * loc[:, :, :, level] - 1).transpose(1, 2).flatten(0, 1)
        sampled = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        out += (sampled * weight[:, :, :, level].transpose(1, 2).flatten(0, 1)[:, None]).sum(-1)
        start += h * w
    return out.view(batch, heads * dim, queries).transpose(1, 2).float()


def run(value, loc, weight, levels=LEVELS):
    return kernel.ms_deform_attn_forward(value.to("mps"), levels, None, loc.to("mps"), weight.to("mps"))


def check(value, loc, weight, levels=LEVELS):
    got = run(value, loc, weight, levels).cpu()
    torch.testing.assert_close(got, reference(value, loc, weight, levels), atol=1e-4, rtol=0)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("seed", range(5))
def test_random_inside(seed):
    check(*make(seed=seed))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("lo,hi", [(-0.1, 1.1), (-3.0, 4.0), (1.5, 2.0), (-1e6, 1e6)])
def test_points_outside_image(lo, hi):
    check(*make(lo=lo, hi=hi))


@pytest.mark.kernels_ci
def test_exact_edges_and_pixel_centres():
    value, loc, weight = make(queries=60)
    choices = torch.tensor([0.0, 1.0, 0.5, 0.5 / 34, 0.5 / 25, 1 - 0.5 / 34, 1 / 34])
    loc = choices[torch.randint(len(choices), loc.shape, generator=torch.Generator().manual_seed(1))]
    check(value, loc, weight)


@pytest.mark.kernels_ci
@pytest.mark.parametrize(
    "kw",
    [
        dict(batch=3),
        dict(heads=1),
        dict(heads=4, dim=64),
        dict(dim=4),
        dict(points=1),
        dict(points=8),
        dict(queries=1),
        dict(levels=[(1, 1)]),
        dict(levels=[(1, 40), (30, 1)]),
    ],
)
def test_shapes(kw):
    check(*make(**kw), levels=kw.get("levels", LEVELS))


@pytest.mark.kernels_ci
def test_grounding_dino_size():
    levels = [(100, 134), (50, 67), (25, 34), (13, 17)]
    check(*make(queries=2000, levels=levels, lo=-0.05, hi=1.05), levels=levels)


@pytest.mark.kernels_ci
def test_strided_and_offset_inputs():
    value, loc, weight = make(batch=2)
    v = value.to("mps").transpose(1, 2).contiguous().transpose(1, 2)[1:]
    assert not v.is_contiguous()
    got = kernel.ms_deform_attn_forward(v, LEVELS, None, loc.to("mps")[1:], weight.to("mps")[1:])
    torch.testing.assert_close(got.cpu(), reference(value, loc, weight)[1:], atol=1e-4, rtol=0)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype,atol", [(torch.float16, 2e-3), (torch.bfloat16, 1e-2)])
def test_half_precision_keeps_dtype(dtype, atol):
    value, loc, weight = (t.to(dtype) for t in make())
    got = run(value, loc, weight)
    assert got.dtype == dtype
    torch.testing.assert_close(got.float().cpu(), reference(value, loc, weight), atol=atol, rtol=0)


@pytest.mark.kernels_ci
def test_tensor_spatial_shapes():
    value, loc, weight = make()
    got = kernel.ms_deform_attn_forward(
        value.to("mps"), torch.tensor(LEVELS, device="mps"), None, loc.to("mps"), weight.to("mps"), 64
    )
    assert torch.equal(got, run(value, loc, weight))


@pytest.mark.kernels_ci
def test_layer_and_torch_compile():
    value, loc, weight = (t.to("mps") for t in make())
    layer = kernel.layers.MultiScaleDeformableAttention()
    want = run(value, loc, weight)
    args = (value, None, LEVELS, None, loc, weight, 64)
    assert torch.equal(layer(*args), want)
    compiled = torch.compile(lambda *a: layer(*a) * 2.0, fullgraph=True)
    torch.testing.assert_close(compiled(*args), want * 2.0)


@pytest.mark.kernels_ci
def test_backward_fails_loudly():
    value, loc, weight = (t.to("mps") for t in make())
    out = kernel.ms_deform_attn_forward(value.requires_grad_(), LEVELS, None, loc, weight)
    with pytest.raises(RuntimeError):
        out.sum().backward()


@pytest.mark.kernels_ci
def test_bad_shapes_are_rejected():
    value, loc, weight = make()
    with pytest.raises(ValueError):
        run(value, loc, weight, LEVELS[:-1] + [(9, 9)])
    with pytest.raises(ValueError):
        run(value, loc, weight[:, :-1])
    with pytest.raises(ValueError):
        run(*make(dim=6))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
def test_autocast_returns_float32(dtype, compiled):
    # Under autocast, transformers passes a half precision value with float32 locations and weights.
    value, loc, weight = make()
    value = value.to(dtype)
    layer = kernel.layers.MultiScaleDeformableAttention()
    fn = torch.compile(layer, fullgraph=True) if compiled else layer
    with torch.autocast("mps", dtype=dtype):
        got = fn(value.to("mps"), None, LEVELS, None, loc.to("mps"), weight.to("mps"), 64)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.cpu(), reference(value, loc, weight), atol=1e-4, rtol=0)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("batch,queries", [(0, 10), (2, 0)])
def test_empty_inputs(batch, queries):
    assert run(*make(batch=batch, queries=queries)).shape == (batch, queries, 256)


@pytest.mark.kernels_ci
def test_compile_dynamic_shapes():
    layer = kernel.layers.MultiScaleDeformableAttention()
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)
    for batch, queries in [(6, 11), (7, 13), (9, 17)]:
        value, loc, weight = (t.to("mps") for t in make(batch=batch, queries=queries))
        args = (value, None, LEVELS, None, loc, weight, 64)
        torch.testing.assert_close(compiled(*args), layer(*args))


@pytest.mark.kernels_ci
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 1e30])
def test_invalid_points_only_affect_their_query(bad):
    value, loc, weight = make()
    clean = run(value, loc, weight)
    loc[0, 0] = bad
    assert torch.equal(run(value, loc, weight)[:, 1:], clean[:, 1:])


@pytest.mark.kernels_ci
def test_cpu_inputs_are_rejected():
    value, loc, weight = make()
    with pytest.raises(RuntimeError):
        kernel.ms_deform_attn_forward(value, LEVELS, None, loc, weight)
