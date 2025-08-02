import torch
import torch.nn as nn


def ternary_quant(x: torch.Tensor):
    alpha = x.abs().mean()
    x_quant = torch.clamp((x / alpha).round(), min=-1, max=1)
    return x_quant * alpha


def quant(x: torch.Tensor, bits: int = 8):
    alpha = x.abs().max()
    x_quant = torch.clamp(
        (x / alpha * 2 ** (bits - 1)).round(),
        min=-(2 ** (bits - 1)),
        max=2 ** (bits - 1) - 1,
    )
    return x_quant * (alpha / (2 ** (bits - 1)))


class BitLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False):
        super(BitLinear, self).__init__(in_features, out_features, bias)
        # self.norm = RMSNorm(in_features)

    def forward(self, input):
        w_quant = ternary_quant(self.weight)
        # x_norm = self.norm(input)
        x_norm = input
        x_quant = quant(x_norm, bits=8)
        w = self.weight + (w_quant - self.weight).detach()
        x = x_norm + (x_quant - x_norm).detach()
        return nn.functional.linear(x, w, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super(RMSNorm, self).__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm
