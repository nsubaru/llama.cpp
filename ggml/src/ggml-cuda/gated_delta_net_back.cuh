#pragma once

#include "common.cuh"

bool ggml_cuda_gated_delta_net_back_supported(const ggml_tensor * dst);
void ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
