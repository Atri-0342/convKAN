"""KANLinear: a vectorised Kolmogorov-Arnold layer.

Every input->output edge has its OWN learnable function:
    phi(x) = w_base * silu(x) + sum_j c_j * B_j(x)
with B_j the cubic (by default) B-spline basis on a uniform, extended grid.

Shapes (G = grid_size, k = spline_order):
    x            [B, in]
    grid         [in, G + 2k + 1]     (buffer)
    bases(x)     [B, in, G + k]
    spline_weight[out, in, G + k]
    base_weight  [out, in]
    output       [B, out]
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def bspline_bases(x, g, order):
    """Cox-de Boor recursion on a (uniform, extended) grid.
    x: [..., 1]   g: [..., G + 2k + 1] (broadcastable against x)   ->   [..., G + k]
    Only the loop over the spline order is a Python loop."""
    b = ((x >= g[..., :-1]) & (x < g[..., 1:])).to(x.dtype)
    for p in range(1, order + 1):
        left = (x - g[..., : -(p + 1)]) / (g[..., p:-1] - g[..., : -(p + 1)]) * b[..., :-1]
        right = (g[..., p + 1:] - x) / (g[..., p + 1:] - g[..., 1:-p]) * b[..., 1:]
        b = left + right
    return b


class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5, spline_order=3,
                 grid_range=(-1.0, 1.0), init_scale=0.1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = tuple(grid_range)

        lo, hi = self.grid_range
        h = (hi - lo) / grid_size
        # G+1 points inside [lo, hi], extended by k points on each side
        pts = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h + lo
        self.register_buffer("grid", pts.expand(in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, 0.0, init_scale / math.sqrt(in_features))

    def bases(self, x):
        """x: [B, in] -> [B, in, G + k]."""
        return bspline_bases(x.unsqueeze(-1), self.grid, self.spline_order)

    def forward(self, x):
        lead = x.shape[:-1]
        x = x.reshape(-1, self.in_features)
        base = F.linear(F.silu(x), self.base_weight)
        spline = F.linear(self.bases(x).reshape(x.shape[0], -1),
                          self.spline_weight.reshape(self.out_features, -1))
        return (base + spline).reshape(*lead, self.out_features)

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, G={self.grid_size}, "
                f"k={self.spline_order}, range={self.grid_range}")


class KAN(nn.Module):
    """Stack of KANLinear layers, e.g. KAN([4, 8, 3])."""
    def __init__(self, layers, **kw):
        super().__init__()
        self.layers = nn.ModuleList(KANLinear(a, b, **kw) for a, b in zip(layers[:-1], layers[1:]))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def count_params(model):
    return sum(p.numel() for p in model.parameters())
