import numpy as np
import torch
from scipy.interpolate import BSpline
from kan_layer import KANLinear, KAN


def make(in_f=3, out_f=2, **kw):
    torch.manual_seed(0)
    return KANLinear(in_f, out_f, grid_range=(-3.0, 3.0), **kw)


def test_output_shape():
    assert make()(torch.randn(7, 3)).shape == (7, 2)
    assert make()(torch.randn(4, 5, 3)).shape == (4, 5, 2)      # extra leading dims


def test_basis_shape():
    layer = make(grid_size=5, spline_order=3)
    assert layer.bases(torch.randn(6, 3)).shape == (6, 3, 8)    # G + k


def test_partition_of_unity_inside_range():
    layer = make()
    x = torch.rand(1000, 3) * 6 - 3
    x[0], x[1] = -3.0, 3.0                                      # both edges
    s = layer.bases(x).sum(-1)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5)


def test_matches_scipy_bspline():
    layer = make(in_f=1, out_f=1)
    coef = torch.randn(layer.grid_size + layer.spline_order)
    x = torch.rand(500, 1) * 6 - 3
    mine = (layer.bases(x)[:, 0, :] @ coef).numpy()
    ref = BSpline(layer.grid[0].numpy().astype(np.float64), coef.numpy().astype(np.float64),
                  layer.spline_order, extrapolate=False)(x[:, 0].numpy().astype(np.float64))
    assert np.allclose(mine, ref, atol=1e-5)


def test_gradcheck_float64():
    layer = make(in_f=2, out_f=2).double()
    x = (torch.rand(4, 2, dtype=torch.float64) * 5 - 2.5).requires_grad_(True)
    assert torch.autograd.gradcheck(layer, (x,), eps=1e-6, atol=1e-4)


def test_batch_of_one():
    assert torch.isfinite(make()(torch.randn(1, 3))).all()


def test_inputs_outside_grid_do_not_crash():
    out = make()(torch.tensor([[10.0, -10.0, 100.0]]))
    assert torch.isfinite(out).all()


def test_grid_is_buffer_not_parameter():
    layer = make()
    assert "grid" in layer.state_dict()
    assert "grid" not in dict(layer.named_parameters())


def test_stacked_kan_trains():
    torch.manual_seed(0)
    model = KAN([4, 8, 3], grid_range=(-3.0, 3.0))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    x, y = torch.randn(32, 4), torch.randint(0, 3, (32,))
    loss0 = torch.nn.functional.cross_entropy(model(x), y)
    for _ in range(50):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < loss0.item()
