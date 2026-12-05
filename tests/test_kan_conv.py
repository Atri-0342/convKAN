import torch
import torch.nn as nn
from kan_conv import KANConv2d, kan_conv2d_naive
from kan_layer import KANLinear, count_params

SETTINGS = [dict(kernel_size=3), dict(kernel_size=3, stride=2, padding=1), dict(kernel_size=5, padding=2)]


def make(cin, cout, **kw):
    torch.manual_seed(0)
    return KANConv2d(cin, cout, grid_range=(-3.0, 3.0), **kw)


def test_output_shape_matches_ordinary_conv():
    x = torch.randn(2, 3, 12, 12)
    for kw in SETTINGS:
        assert make(3, 4, **kw)(x).shape == nn.Conv2d(3, 4, **kw)(x).shape, kw


def test_fast_equals_naive_and_unfold():
    x = torch.randn(2, 3, 9, 9)
    for kw in SETTINGS:
        layer = make(3, 4, **kw)
        ref = kan_conv2d_naive(layer, x)
        assert torch.allclose(layer(x), ref, rtol=1e-4, atol=1e-4), ("fast vs naive", kw)
        assert torch.allclose(layer.forward_unfold(x), ref, rtol=1e-4, atol=1e-4), ("unfold vs naive", kw)


def test_fast_equals_naive_with_inputs_outside_grid():
    x = torch.randn(2, 2, 7, 7) * 6                    # many values beyond the (-3, 3) grid
    layer = make(2, 3, kernel_size=3, padding=1)
    assert torch.allclose(layer(x), kan_conv2d_naive(layer, x), rtol=1e-4, atol=1e-4)


def test_kernel_size_1_is_kanlinear_per_pixel():
    x = torch.randn(2, 3, 5, 5)
    layer = make(3, 4, kernel_size=1)
    per_pixel = layer.kan(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    assert torch.allclose(layer(x), per_pixel, rtol=1e-4, atol=1e-4)


def test_param_count_formula():
    # KANLinear(9, 8): base 8*9 + spline 8*9*(5+3) = 72 + 576
    assert count_params(make(1, 8, kernel_size=3)) == 72 + 576
    # KANLinear(72, 16): 16*72 + 16*72*8
    assert count_params(make(8, 16, kernel_size=3)) == 1152 + 9216


def test_gradients_reach_spline_weights():
    layer = make(2, 3, kernel_size=3)
    layer(torch.randn(2, 2, 8, 8)).sum().backward()
    assert layer.kan.spline_weight.grad is not None and layer.kan.spline_weight.grad.abs().sum() > 0


def test_fast_path_gradients_match_unfold_path():
    torch.manual_seed(1)
    x = torch.randn(2, 2, 8, 8)
    a, b = make(2, 3, kernel_size=3), make(2, 3, kernel_size=3)
    b.load_state_dict(a.state_dict())
    a(x).pow(2).sum().backward(); b.forward_unfold(x).pow(2).sum().backward()
    assert torch.allclose(a.kan.spline_weight.grad, b.kan.spline_weight.grad, rtol=1e-3, atol=1e-3)
