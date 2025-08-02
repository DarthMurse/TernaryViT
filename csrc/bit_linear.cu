#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <vector>

// Currently only support BFloat16
std::vector<torch::Tensor> ternary_quant(const torch::Tensor& x) {
    auto alpha = x.abs().mean();
    
}

