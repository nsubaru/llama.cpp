#include "llama-training-device.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <cstring>
#include <limits>
#include <new>

struct llama_training_device_operation {
    ggml_backend_t backend;
    std::vector<uint8_t> metadata;
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * inputs[7] = {};
    ggml_tensor * output = nullptr;
    ggml_status status = GGML_STATUS_SUCCESS;

    static void execute(ggml_tensor * dst, int ith, int nth, void * user_data) {
        if (ith != 0) return;
        auto & operation = *static_cast<llama_training_device_operation *>(user_data);
        try {
            // Only recurrent activations and upstream derivatives cross the device boundary.
            // Strides (and their bounded holes) match the original CPU tensors exactly.
            for (int input = 0; input < 7; ++input) {
                ggml_backend_tensor_set(operation.inputs[input], dst->src[input]->data, 0, ggml_nbytes(dst->src[input]));
            }
            operation.status = ggml_backend_graph_compute(operation.backend, operation.graph);
            if (operation.status == GGML_STATUS_SUCCESS) {
                ggml_backend_tensor_get(operation.output, dst->data, 0, ggml_nbytes(dst));
            }
        } catch (const std::bad_alloc &) {
            operation.status = GGML_STATUS_ALLOC_FAILED;
        } catch (...) {
            // Do not unwind through a numerical worker. The next CPU node observes
            // should_abort, and compute reports this failure instead of cancellation.
            operation.status = GGML_STATUS_FAILED;
        }
        GGML_UNUSED(nth);
    }
};

llama_training_device::llama_training_device() = default;
llama_training_device::~llama_training_device() = default;

llama_adapter_training_failure llama_training_device::prepare(ggml_context * ctx, ggml_cgraph * graph,
        ggml_backend_t backend, size_t budget, std::string & error) {
    if (!backend) return LLAMA_ADAPTER_TRAINING_FAILURE_NONE;
    if (!budget) {
        error = "activation device offload requires a positive device workspace budget";
        return LLAMA_ADAPTER_TRAINING_FAILURE_INVALID;
    }
    for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
        ggml_tensor * original = ggml_graph_node(graph, index);
        if (original->op != GGML_OP_GATED_DELTA_NET_BACK || !ggml_backend_supports_op(backend, original)) continue;
        auto operation = std::make_unique<llama_training_device_operation>();
        operation->backend = backend;
        const size_t context_size = 32*ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false);
        operation->metadata.resize(context_size);
        operation->context.reset(ggml_init({context_size, operation->metadata.data(), true}));
        if (!operation->context) {
            error = "cannot allocate activation device graph metadata";
            return LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED;
        }
        auto * device_ctx = operation->context.get();
        for (int input = 0; input < 7; ++input) {
            const ggml_tensor * source = original->src[input];
            operation->inputs[input] = ggml_new_tensor(device_ctx, source->type, 4, source->ne);
            std::memcpy(operation->inputs[input]->nb, source->nb, sizeof(source->nb));
            ggml_set_name(operation->inputs[input], source->name);
        }
        auto ** inputs = operation->inputs;
        operation->output = ggml_gated_delta_net_back(device_ctx, inputs[0], inputs[1], inputs[2], inputs[3],
                inputs[4], inputs[5], inputs[6], original->op_params[0], original->op_params[1]);
        operation->graph = ggml_new_graph_custom(device_ctx, 32, false);
        ggml_build_forward_expand(operation->graph, operation->output);
        bool supported = true;
        for (int node = 0; node < ggml_graph_n_nodes(operation->graph); ++node) {
            supported &= ggml_backend_supports_op(backend, ggml_graph_node(operation->graph, node));
        }
        if (!supported) continue;
        const size_t bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(device_ctx, ggml_backend_get_default_buffer_type(backend));
        if (!bytes || bytes > budget - workspace) {
            error = "recurrent activation device workspace exceeds its budget";
            return LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED;
        }
        if (context_size > std::numeric_limits<size_t>::max() - metadata) {
            error = "activation device metadata size overflow";
            return LLAMA_ADAPTER_TRAINING_FAILURE_INVALID;
        }
        // Preserve the tensor object used by all existing derivative views. Only
        // its implementation changes; its sources, shape and CPU allocation remain.
        ggml_tensor * wrapper = ggml_custom_inplace(ctx, original, nullptr, 0,
                llama_training_device_operation::execute, 1, operation.get());
        original->op = wrapper->op;
        std::memcpy(original->op_params, wrapper->op_params, sizeof(original->op_params));
        workspace += bytes;
        metadata += context_size;
        operations.push_back(std::move(operation));
    }
    return LLAMA_ADAPTER_TRAINING_FAILURE_NONE;
}

bool llama_training_device::allocate() {
    for (auto & operation : operations) {
        operation->buffer.reset(ggml_backend_alloc_ctx_tensors(operation->context.get(), operation->backend));
        if (!operation->buffer) return false;
    }
    return true;
}

size_t llama_training_device::workspace_size() const { return workspace; }
size_t llama_training_device::metadata_size() const { return metadata; }
size_t llama_training_device::operation_count() const { return operations.size(); }

bool llama_training_device::should_abort(void * user_data) {
    auto & device = *static_cast<llama_training_device *>(user_data);
    for (const auto & operation : device.operations) {
        if (operation->status != GGML_STATUS_SUCCESS) return true;
    }
    return device.caller_abort && device.caller_abort(device.caller_abort_data);
}

ggml_status llama_training_device::compute(ggml_cgraph * graph, ggml_cplan & plan,
        ggml_abort_callback abort_callback, void * abort_data) {
    for (auto & operation : operations) operation->status = GGML_STATUS_SUCCESS;
    caller_abort = abort_callback;
    caller_abort_data = abort_data;
    plan.abort_callback = should_abort;
    plan.abort_callback_data = this;
    const ggml_status result = ggml_graph_compute(graph, &plan);
    plan.abort_callback = nullptr;
    plan.abort_callback_data = nullptr;
    caller_abort = nullptr;
    caller_abort_data = nullptr;
    for (const auto & operation : operations) {
        if (operation->status != GGML_STATUS_SUCCESS) return operation->status;
    }
    return result;
}
