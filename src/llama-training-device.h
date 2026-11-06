#pragma once

#include "llama-training.h"
#include "ggml-cpu.h"

#include <memory>
#include <string>
#include <vector>

struct llama_training_device_operation;

// Isolated activation-only offload. CPU tensors, base mappings and optimizer
// ownership remain unchanged; unsupported operations retain their CPU implementation.
class llama_training_device {
public:
    llama_training_device();
    ~llama_training_device();

    llama_adapter_training_failure prepare(ggml_context * ctx, ggml_cgraph * graph,
            ggml_backend_t backend, size_t budget, std::string & error);
    bool allocate();
    size_t workspace_size() const;
    size_t allocated_size() const;
    size_t metadata_size() const;
    size_t operation_count() const;
    ggml_status compute(ggml_cgraph * graph, ggml_cplan & plan, ggml_abort_callback abort_callback, void * abort_data);

private:
    std::vector<std::unique_ptr<llama_training_device_operation>> operations;
    size_t workspace = 0;
    size_t metadata = 0;
    ggml_abort_callback caller_abort = nullptr;
    void * caller_abort_data = nullptr;

    static bool should_abort(void * user_data);
};
