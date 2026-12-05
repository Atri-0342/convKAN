"""KANConv2d: a convolution where every kernel element is a learnable B-spline curve.

Idea:  a standard conv computes   sum( weight * pixel )   over each C_in*k*k patch (then ReLU).
       a KAN conv computes        sum( phi(pixel) )        over the same patch,
       where each phi is its own learnable curve (spline + SiLU base). No ReLU needed.
=> a KAN convolution is a KANLinear applied to every patch.

Three implementations that must agree (tests check this):
  forward         FAST. phi depends only on ONE pixel's value, so the curve values (SiLU + the G+k
                  spline bases) are computed once per pixel, stacked as channels, and one ordinary
                  conv2d with the learned weights finishes the job. No overlapping patch copies.
  forward_unfold  F.unfold -> KANLinear on every patch. Simple but does the spline maths k*k times
                  per pixel, so it is slow.
  kan_conv2d_naive  explicit loops over output positions. Slowest; reference for tests.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from kan_layer import KANLinear, bspline_bases


class KANConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 grid_size=5, spline_order=3, grid_range=(-1.0, 1.0)):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self.kan = KANLinear(in_channels * kernel_size * kernel_size, out_channels,
                             grid_size=grid_size, spline_order=spline_order, grid_range=grid_range)

    @property
    def grid_range(self):
        return self.kan.grid_range

    def out_size(self, n):
        return (n + 2 * self.padding - self.kernel_size) // self.stride + 1

    def forward(self, x):
        k, p = self.kernel_size, self.padding
        if p:
            x = F.pad(x, (p, p, p, p))                 # zero padding; phi(0) is applied to padded zeros
        B, C, H, W = x.shape
        lin = self.kan
        b = bspline_bases(x.unsqueeze(-1), lin.grid[0], lin.spline_order)       # [B, C, H, W, nb]
        nb = b.shape[-1]
        b = b.permute(0, 1, 4, 2, 3).reshape(B, C * nb, H, W)                    # channel = c*nb + j
        xe = torch.cat([F.silu(x), b], dim=1)                                    # [B, C*(1+nb), H, W]
        bw = lin.base_weight.reshape(self.out_channels, C, k, k)
        sw = (lin.spline_weight.reshape(self.out_channels, C, k, k, nb)
              .permute(0, 1, 4, 2, 3).reshape(self.out_channels, C * nb, k, k))
        return F.conv2d(xe, torch.cat([bw, sw], dim=1), stride=self.stride)

    def forward_unfold(self, x):
        B, _, H, W = x.shape
        patches = F.unfold(x, self.kernel_size, padding=self.padding, stride=self.stride)  # [B, C*k*k, L]
        out = self.kan(patches.transpose(1, 2))                                           # [B, L, out]
        return out.transpose(1, 2).reshape(B, self.out_channels, self.out_size(H), self.out_size(W))

    def extra_repr(self):
        return (f"{self.in_channels}->{self.out_channels}, k={self.kernel_size}, "
                f"stride={self.stride}, padding={self.padding}")


def kan_conv2d_naive(layer, x):
    """Slow reference: loop over every output position, apply the SAME KANLinear to each patch."""
    k, s, p = layer.kernel_size, layer.stride, layer.padding
    B, C, H, W = x.shape
    x = F.pad(x, (p, p, p, p))
    Ho, Wo = layer.out_size(H), layer.out_size(W)
    out = x.new_zeros(B, layer.out_channels, Ho, Wo)
    for i in range(Ho):
        for j in range(Wo):
            patch = x[:, :, i * s:i * s + k, j * s:j * s + k].reshape(B, -1)   # [B, C*k*k]
            out[:, :, i, j] = layer.kan(patch)
    return out
