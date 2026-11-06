#include "llama-training-device.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

struct llama_training_device_operation {
    ggml_backend_t backend;
    ggml_tensor * original = nullptr;
    int snapshots = 0;
    bool backward = false;
    int input_count = 0;
    int workers = 0;
    size_t reserved_bytes = 0;
    std::vector<uint8_t> metadata;
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * inputs[7] = {};
    ggml_tensor * output = nullptr;
    ggml_status status = GGML_STATUS_SUCCESS;

    bool build(int worker_limit) {
        // All inputs, sequence positions and output derivatives retain their full
        // shapes. Only the number of independent recurrent scratch planes changes.
        // Release storage before resetting metadata containing its tensor bindings.
        buffer.reset();
        context.reset();
        const size_t context_size = 32*ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false);
        metadata.resize(context_size);
        context.reset(ggml_init({context_size, metadata.data(), true}));
        if (!context) return false;
        auto * ctx = context.get();
        for (int input = 0; input < input_count; ++input) {
            const auto * source = original->src[input];
            inputs[input] = ggml_new_tensor(ctx, source->type, 4, source->ne);
            std::memcpy(inputs[input]->nb, source->nb, sizeof(source->nb));
            ggml_set_name(inputs[input], source->name);
        }
        if (backward) {
            output = ggml_gated_delta_net_back(ctx, inputs[0], inputs[1], inputs[2], inputs[3],
                    inputs[4], inputs[5], inputs[6], snapshots, worker_limit);
            workers = output->op_params[1];
        } else {
            output = ggml_gated_delta_net(ctx, inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], snapshots);
            workers = 1;
        }
        graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, output);
        return true;
    }

    size_t required_bytes() const {
        return ggml_backend_alloc_ctx_tensors_from_buft_size(context.get(), ggml_backend_get_default_buffer_type(backend));
    }

    static void execute(ggml_tensor * dst, int ith, int nth, void * user_data) {
        if (ith != 0) return;
        auto & operation = *static_cast<llama_training_device_operation *>(user_data);
        try {
            // Only recurrent activations and upstream derivatives cross the device boundary.
            // Strides (and their bounded holes) match the original CPU tensors exactly.
            for (int input = 0; input < operation.input_count; ++input) {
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
        const bool backward = original->op == GGML_OP_GATED_DELTA_NET_BACK;
        // Training forward execution retains only the final state. Other snapshot layouts stay on CPU.
        const bool forward = original->op == GGML_OP_GATED_DELTA_NET && original->op_params[0] == 1;
        if ((!backward && !forward) || !ggml_backend_supports_op(backend, original)) continue;
        auto operation = std::make_unique<llama_training_device_operation>();
        operation->backend = backend;
        operation->original = original;
        operation->snapshots = original->op_params[0];
        operation->backward = backward;
        operation->input_count = backward ? 7 : 6;
        if (!operation->build(original->op_params[1])) {
            error = "cannot allocate activation device graph metadata";
            return LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED;
        }
        bool supported = true;
        for (int node = 0; node < ggml_graph_n_nodes(operation->graph); ++node) {
            supported &= ggml_backend_supports_op(backend, ggml_graph_node(operation->graph, node));
        }
        if (!supported) continue;
        if (operation->metadata.size() > std::numeric_limits<size_t>::max() - metadata) {
            error = "activation device metadata size overflow";
            return LLAMA_ADAPTER_TRAINING_FAILURE_INVALID;
        }
        metadata += operation->metadata.size();
        operations.push_back(std::move(operation));
    }
    // Plan the complete graph before replacing CPU nodes. A tight total budget
    // can require reducing concurrency in earlier as well as later operations.
    for (;;) {
        workspace = 0;
        for (auto & operation : operations) {
            const size_t bytes = operation->required_bytes();
            if (!bytes || bytes > std::numeric_limits<size_t>::max() - workspace) {
                error = "invalid recurrent activation device reservation";
                return LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED;
            }
            operation->reserved_bytes = bytes;
            workspace += bytes;
        }
        if (workspace <= budget) break;
        bool reduced = false;
        for (auto & operation : operations) {
            if (operation->workers <= 1) continue;
            const int previous = operation->workers;
            if (!operation->build((previous + 1)/2)) {
                error = "cannot rebuild activation device graph metadata";
                return LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED;
            }
            fprintf(stderr, "adapter training: recurrent device preflight retry, %d -> %d concurrent groups, complete sequence retained\n",
                    previous, operation->workers);
            reduced = true;
        }
        if (!reduced) {
            error = "recurrent activation device workspace exceeds its budget at minimum concurrency";
            return LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED;
        }
    }
    for (auto & operation : operations) {
        // Preserve all derivative views and the original source pointers. The
        // operation owns snapshot/concurrency settings independently of op_params,
        // which this wrapper replaces before a possible allocation retry.
        auto * original = operation->original;
        ggml_tensor * wrapper = ggml_custom_inplace(ctx, original, nullptr, 0,
                llama_training_device_operation::execute, 1, operation.get());
        original->op = wrapper->op;
        std::memcpy(original->op_params, wrapper->op_params, sizeof(original->op_params));
    }
    return LLAMA_ADAPTER_TRAINING_FAILURE_NONE;
}

bool llama_training_device::allocate() {
    for (auto & operation : operations) {
        for (;;) {
            operation->buffer.reset(ggml_backend_alloc_ctx_tensors(operation->context.get(), operation->backend));
            if (operation->buffer && ggml_backend_buffer_get_size(operation->buffer.get()) <= operation->reserved_bytes) break;
            operation->buffer.reset();
            if (operation->workers <= 1) return false;
            const int previous = operation->workers;
            if (!operation->build((previous + 1)/2) || operation->required_bytes() > operation->reserved_bytes) return false;
            fprintf(stderr, "adapter training: recurrent device allocation retry, %d -> %d concurrent groups, complete sequence retained\n",
                    previous, operation->workers);
        }
    }
    return true;
}

size_t llama_training_device::allocated_size() const {
    size_t bytes = 0;
    for (const auto & operation : operations) {
        // Accepted buffers fit disjoint reservations whose sum was checked in prepare.
        if (operation->buffer) bytes += ggml_backend_buffer_get_size(operation->buffer.get());
    }
    return bytes;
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
