import torch
import torch.nn as nn
import torch.autograd.function as Function
import bit_linear_forward, bit_linear_backward


@torch.no_grad
def quant(x: torch.Tensor, bits: int = 8):
    alpha = x.abs().max()
    x_quant = torch.clamp(
        (x / alpha * 2 ** (bits - 1)).round(),
        min=-(2 ** (bits - 1)),
        max=2 ** (bits - 1) - 1,
    )
    return x_quant, alpha / (2 ** (bits - 1))


class BitLinearFunc(Function):
    @staticmethod
    def forward(ctx, input, weight):
        input_q, input_alpha = quant(input)
        weight_q, weight_alpha = t_quant(weight)
        ctx.save_tensors(weight_q, weight_alpha, input)
        return bit_linear_forward(input_q, weight_q, input_alpha, weight_alpha)

    @staticmethod
    def backward(ctx, grad_output):
        weight_q, weight_alpha, input = ctx.saved_tensors()
        grad_input, grad_weight = bit_linear_backward(
            grad_output, input, weight_q, weight_alpha
        )
        return grad_input, grad_weight


class BitLinearCuda(nn.Linear):
    def __init__(self, in_features, out_features, bias=False):
        super(BitLinearCuda, self).__init__(in_features, out_features, bias)

    def forward(self, input):
        if self.bias is not None:
            return BitLinearFunc.apply(input, self.weight) + self.bias
        else:
            return BitLinearFunc(input, self.weight)
