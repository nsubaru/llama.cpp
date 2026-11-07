#include "llama-training.h"
#include "llama-training-device.h"
#include "llama-adapter.h"
#include "llama-graph.h"
#include "llama-model.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <set>
#include <stdexcept>

struct llama_adapter_training {
    llama_model * model;
    llama_adapter_lora * adapter;
    llama_adapter_training_params config;
    ggml_backend_ptr cpu;
    llama_adapter_cvec cvec;
    llama_adapter_loras loras;
    std::unique_ptr<llm_graph_result> result;
    ggml_backend_buffer_ptr buffer;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator{nullptr, ggml_gallocr_free};
    ggml_tensor * labels = nullptr;
    ggml_tensor * loss = nullptr;
    ggml_tensor * upstream_tensor = nullptr;
    ggml_tensor * input_gradient = nullptr;
    ggml_cgraph * forward = nullptr;
    std::vector<uint8_t> forward_metadata;
    ggml_context_ptr forward_context;
    ggml_cplan plan = {};
    std::vector<uint8_t> scratch;
    std::vector<llama_token> tokens;
    std::vector<llama_pos> positions;
    llm_graph_params graph_params = {};
    std::map<std::string, ggml_tensor *> gradients;
    size_t workspace = 0;
    llama_training_device activation_device;
    size_t activation_workspace = 0;
    size_t activation_buffer_peak = 0;
    size_t activation_operations = 0;
    bool valid = false;
    bool consumed = false;
    uint64_t supervised = 0;
    uint64_t revision = 0;
    std::string error;
    llama_adapter_training_failure failure = LLAMA_ADAPTER_TRAINING_FAILURE_NONE;
    bool checkpointed = false;
    llama_adapter_checkpoint_store store = {};
    std::vector<uint8_t> gradient_metadata;
    ggml_context_ptr gradient_context;
    std::map<std::string, std::vector<float>> gradient_values;
    std::vector<float> boundary, upstream;
    std::vector<std::vector<float>> boundaries;
    size_t retained_workspace = 0;
    uint32_t output_tile_tokens = 0;
    uint32_t ffn_tile_tokens = 0;
    std::vector<float> midpoint, ffn_upstream;
    std::vector<std::vector<std::string>> ffn_gradients;
};

static float compute_checkpointed(llama_adapter_training * t, const llama_token * tokens, const llama_token * labels,
        ggml_abort_callback abort_callback, void * abort_data, bool gradients);

class training_failure : public std::runtime_error {
public:
    llama_adapter_training_failure code;
    training_failure(llama_adapter_training_failure code, const std::string & message) : std::runtime_error(message), code(code) {}
};

static void initialization_failure(llama_adapter_training_failure * result, llama_adapter_training_failure code,
        char * error, size_t capacity, const char * message) {
    if (result) *result = code;
    if (error && capacity) snprintf(error, capacity, "%s", message);
}

static size_t checked_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) throw std::runtime_error("training workspace size overflow");
    return a + b;
}

static void validate_training_model(llama_model * model, llama_adapter_lora * adapter, llama_adapter_training_params params) {
    if (!model || !adapter || adapter->model != model || adapter->ab_map.empty() || !adapter->alora_invocation_tokens.empty() ||
            !std::isfinite(adapter->alpha) || adapter->alpha <= 0) {
        throw std::runtime_error("training requires a matching initialized LoRA adapter");
    }
    if (params.activation_backend && !params.activation_workspace_budget_bytes) {
        throw std::runtime_error("activation device offload requires a positive workspace budget");
    }
    const auto & h = model->hparams;
    if (model->arch != LLM_ARCH_QWEN3NEXT || h.n_layer() == 0 || h.n_layer() > 128 || h.n_expert_groups > 1) {
        throw std::runtime_error("CPU adapter training supports Qwen3Next trunk layers without expert groups");
    }
    if (params.n_tokens == 0 || params.n_tokens > h.n_ctx_train || params.n_tokens > 16384 || params.n_threads <= 0 || params.n_threads > 1024 ||
            params.output_tile_tokens > params.n_tokens || params.ffn_tile_tokens > params.n_tokens) {
        throw std::runtime_error("invalid complete sequence length, output tile or CPU thread count");
    }
    if ((h.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_NONE && h.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_LINEAR) ||
            h.yarn_ext_factor > 0 || h.yarn_attn_factor != 1.0f || h.rope_attn_factor != 1.0f || h.rope_type != LLAMA_ROPE_TYPE_NEOX) {
        throw std::runtime_error("training reference supports unscaled or linearly scaled NeoX RoPE only");
    }
    if (h.ssm_d_conv < 2 || h.ssm_d_conv > 64 || h.ssm_d_state == 0 || h.ssm_d_state > 512 || h.ssm_dt_rank == 0 || h.ssm_dt_rank > 256 ||
            h.ssm_d_inner != h.ssm_d_state*h.ssm_dt_rank || h.ssm_n_group == 0 || h.ssm_dt_rank % h.ssm_n_group != 0) {
        throw std::runtime_error("unsupported gated DeltaNet dimensions");
    }
    for (const auto & entry : model->tensors_by_name) {
        const auto * tensor = entry.second;
        if (!tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer)) || (tensor->flags & GGML_TENSOR_FLAG_PARAM)) {
            throw std::runtime_error("base weights must be frozen and directly CPU-accessible");
        }
        switch (tensor->type) {
            case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_0:
                break;
            default: throw std::runtime_error("unsupported base weight format in CPU training reference");
        }
    }
    for (const auto & entry : adapter->ab_map) {
        const auto * weight = model->get_tensor(entry.first.c_str());
        bool supported = false;
        for (uint32_t il = 0; il < h.n_layer(); ++il) {
            const auto & layer = model->layers[il];
            supported |= weight == layer.wo || weight == layer.ssm_out || weight == layer.ffn_gate_shexp ||
                weight == layer.ffn_up_shexp || weight == layer.ffn_down_shexp;
        }
        if (!weight || !supported) throw std::runtime_error("training target must be a trunk attention output or shared-expert projection");
        for (auto * parameter : {entry.second.a, entry.second.b}) {
            if (parameter->type != GGML_TYPE_F32 || !ggml_is_contiguous(parameter) || !parameter->data ||
                    !(parameter->flags & GGML_TENSOR_FLAG_PARAM) || (parameter->buffer && !ggml_backend_buffer_is_host(parameter->buffer))) {
                throw std::runtime_error("adapter training requires initialized CPU F32 parameters");
            }
        }
    }
}

static llama_adapter_training * training_init_graph_once(llama_model * model, llama_adapter_lora * adapter,
        llama_adapter_training_params params, int layer, char * error, size_t error_capacity, bool allocate,
        llama_adapter_training_failure * failure, uint32_t output_tokens, int layer_part,
        int recurrent_limit, int & recurrent_workers) {
    recurrent_workers = 0;
    if (failure) *failure = LLAMA_ADAPTER_TRAINING_FAILURE_NONE;
    if (error && error_capacity) error[0] = '\0';
    try {
        validate_training_model(model, adapter, params);
        if (output_tokens > params.n_tokens || (output_tokens && layer != (int) model->hparams.n_layer()))
            throw std::runtime_error("compacted outputs require an isolated training head");
        if (layer_part < 0 || layer_part > 2 || (layer_part && (layer < 0 || layer >= (int) model->hparams.n_layer())))
            throw std::runtime_error("partial training stages require a decoder layer");
        const size_t max_nodes = 2048 + 4096*(layer < 0 ? model->hparams.n_layer() : 1) + 8*adapter->ab_map.size();
        const size_t metadata = max_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, true) +
            ggml_graph_overhead_custom(max_nodes, false);
        if (metadata > params.workspace_budget_bytes) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "training graph metadata exceeds workspace budget");
        std::unique_ptr<llama_adapter_training> t(new llama_adapter_training());
        t->error.reserve(512);
        t->model = model;
        t->adapter = adapter;
        t->config = params;
        t->cpu.reset(ggml_backend_cpu_init());
        if (!t->cpu) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "cannot initialize CPU training backend");
        t->loras.emplace(adapter, 1.0f);
        t->tokens.resize(params.n_tokens);
        t->positions.resize(params.n_tokens);
        for (uint32_t i = 0; i < params.n_tokens; ++i) t->positions[i] = i;
        t->result.reset(new llm_graph_result(max_nodes, true));
        auto & p = t->graph_params;
        p.arch = model->arch;
        p.hparams = model->hparams;
        p.gtype = LLM_GRAPH_TYPE_ADAPTER_TRAINING;
        p.training_layer = layer;
        p.training_layer_part = layer_part;
        p.backend_cpu = t->cpu.get();
        p.cvec = &t->cvec;
        p.loras = &t->loras;
        p.res = t->result.get();
        p.n_outputs = output_tokens ? output_tokens : params.n_tokens;
        p.ubatch.b_equal_seqs = true;
        p.ubatch.n_tokens = p.ubatch.n_seq_tokens = params.n_tokens;
        p.ubatch.n_seqs = p.ubatch.n_seqs_unq = p.ubatch.n_pos = 1;
        p.ubatch.token = t->tokens.data();
        p.ubatch.pos = t->positions.data();
        auto & c = p.cparams;
        c.n_ctx = c.n_ctx_seq = c.n_batch = c.n_ubatch = params.n_tokens;
        c.n_seq_max = 1;
        c.causal_attn = true;
        c.pooling_type = LLAMA_POOLING_TYPE_NONE;
        c.rope_freq_base = p.hparams.rope_freq_base_train;
        c.rope_freq_scale = p.hparams.rope_scaling_type_train == LLAMA_ROPE_SCALING_TYPE_NONE ? 1.0f : p.hparams.rope_freq_scale_train;
        c.n_ctx_orig_yarn = p.hparams.n_ctx_orig_yarn ? p.hparams.n_ctx_orig_yarn : p.hparams.n_ctx_train;
        c.yarn_attn_factor = 1.0f;
        c.yarn_beta_fast = p.hparams.yarn_beta_fast;
        c.yarn_beta_slow = p.hparams.yarn_beta_slow;
        auto * graph = model->build_graph(p);
        auto * ctx = t->result->get_ctx();
        // Frozen packed weights are decoded one row at a time. Quantizing activations
        // would introduce discontinuous round-to-integer decisions whose derivative
        // does not match the frozen-weight backward graph, and amplifies small device
        // rounding differences across recurrent/MoE layers.
        for (auto * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                GGML_ASSERT(ggml_prec_set_src(tensor, GGML_PREC_F32, 1));
            }
        }
        ggml_tensor * forward_output;
        if (layer >= 0 && layer < (int) model->hparams.n_layer()) {
            auto * output = t->result->t_training_output;
            t->upstream_tensor = ggml_dup_tensor(ctx, output);
            t->loss = ggml_sum(ctx, ggml_mul(ctx, output, t->upstream_tensor));
            forward_output = output;
        } else {
            t->labels = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, p.n_outputs);
            t->loss = ggml_cross_entropy_loss_sparse(ctx, t->result->get_logits(), t->labels);
            forward_output = t->loss;
        }
        t->forward_metadata.resize(ggml_graph_overhead_custom(max_nodes, false));
        t->forward_context.reset(ggml_init({t->forward_metadata.size(), t->forward_metadata.data(), true}));
        if (!t->forward_context) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "cannot allocate forward graph metadata");
        t->forward = ggml_new_graph_custom(t->forward_context.get(), max_nodes, false);
        ggml_build_forward_expand(t->forward, forward_output);
        if (params.reuse_graph_buffers) {
            // Buffer liveness is planned for this exact node order. Forward-only
            // evaluation must execute its prefix, not a different topological sort.
            ggml_graph_clear(graph);
            ggml_graph_cpy(t->forward, graph);
        }
        ggml_set_loss(t->loss);
        ggml_build_forward_expand(graph, t->loss);
        bool has_parameters = false;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            has_parameters |= (node->flags & GGML_TENSOR_FLAG_PARAM) != 0;
            if (node->op == GGML_OP_GATED_DELTA_NET) ggml_gated_delta_net_set_backward_threads(node, recurrent_limit);
        }
        // The first layer can be entirely frozen. No derivative before its embedding lookup is required.
        if (has_parameters) ggml_build_backward_expand(ctx, graph, nullptr);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const auto * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GATED_DELTA_NET_BACK) {
                recurrent_workers = std::max(recurrent_workers, node->op_params[1]);
            }
        }
        for (const auto & entry : adapter->ab_map) for (auto * parameter : {entry.second.a, entry.second.b}) {
            auto * gradient = ggml_graph_get_grad(graph, parameter);
            if (!gradient && layer >= 0) continue;
            if (!gradient || gradient->type != GGML_TYPE_F32 || !ggml_is_contiguous(gradient)) throw std::runtime_error("adapter target requires a connected contiguous F32 gradient");
            t->gradients.emplace(parameter->name, gradient);
        }
        if (t->result->t_training_input) {
            t->input_gradient = ggml_graph_get_grad(graph, t->result->t_training_input);
            if (!t->input_gradient || !ggml_is_contiguous(t->input_gradient)) throw std::runtime_error("missing contiguous layer input derivative");
        }
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            if (!ggml_backend_supports_op(t->cpu.get(), ggml_graph_node(graph, i))) {
                throw std::runtime_error(std::string("CPU training operation unsupported: ") + ggml_op_name(ggml_graph_node(graph, i)->op));
            }
        }
        std::string device_error;
        const auto device_failure = t->activation_device.prepare(ctx, graph, params.activation_backend,
                params.activation_workspace_budget_bytes, device_error);
        if (device_failure != LLAMA_ADAPTER_TRAINING_FAILURE_NONE) throw training_failure(device_failure, device_error);
        t->activation_workspace = t->activation_device.workspace_size();
        t->activation_operations = t->activation_device.operation_count();
        size_t tensor_bytes;
        size_t allocator_metadata = 0;
        if (params.reuse_graph_buffers) {
            // Model input setters also visit unused inputs (for example positions
            // in the isolated head). Allocate every owned leaf before execution.
            // Loss seeds and zero-state constants must not alias earlier work.
            for (auto * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
                if (tensor->op == GGML_OP_NONE) {
                    ggml_set_input(tensor);
                    ggml_set_output(tensor);
                    ggml_build_forward_expand(graph, tensor);
                }
            }
            ggml_set_output(t->loss);
            ggml_set_output(forward_output);
            if (t->input_gradient) ggml_set_output(t->input_gradient);
            for (const auto & entry : t->gradients) ggml_set_output(entry.second);
            t->allocator.reset(ggml_gallocr_new(ggml_backend_cpu_buffer_type()));
            if (!t->allocator) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "cannot allocate training graph planner");
            ggml_gallocr_reserve_n_size(t->allocator.get(), graph, nullptr, nullptr, &tensor_bytes);
            allocator_metadata = ggml_gallocr_get_metadata_size(t->allocator.get());
        } else {
            tensor_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, ggml_backend_cpu_buffer_type());
        }
        t->plan = ggml_graph_plan(graph, params.n_threads, params.threadpool);
        t->workspace = checked_add(checked_add(metadata, allocator_metadata), tensor_bytes);
        t->workspace = checked_add(t->workspace, t->plan.work_size);
        t->workspace = checked_add(t->workspace, t->activation_device.metadata_size());
        t->workspace = checked_add(t->workspace, params.n_tokens*(sizeof(llama_token) + sizeof(llama_pos)));
        if (t->workspace > params.workspace_budget_bytes) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED,
            "training graph workspace exceeds budget: requires " + std::to_string(t->workspace) +
            " bytes, available " + std::to_string(params.workspace_budget_bytes));
        if (!allocate) return t.release();
        if (t->allocator) {
            if (!ggml_gallocr_reserve(t->allocator.get(), graph) || !ggml_gallocr_alloc_graph(t->allocator.get(), graph))
                throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "cannot allocate reusable CPU training workspace");
            if (ggml_gallocr_get_buffer_size(t->allocator.get(), 0) > tensor_bytes ||
                    ggml_gallocr_get_metadata_size(t->allocator.get()) > allocator_metadata)
                throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "training allocation exceeds its measured reservation");
            // Initialize only leaves. Clearing every tensor would overwrite live
            // inputs through storage deliberately reused by intermediate nodes.
            for (auto * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
                if (tensor->op == GGML_OP_NONE) ggml_set_zero(tensor);
            }
        } else {
            t->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type()));
            if (!t->buffer) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "cannot allocate CPU training workspace");
            ggml_backend_buffer_clear(t->buffer.get(), 0);
        }
        if (!t->activation_device.allocate()) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED,
            "cannot allocate recurrent activation device workspace");
        t->activation_buffer_peak = t->activation_device.allocated_size();
        t->scratch.resize(t->plan.work_size);
        t->plan.work_data = t->scratch.data();
        return t.release();
    } catch (const training_failure & e) {
        initialization_failure(failure, e.code, error, error_capacity, e.what());
    } catch (const std::bad_alloc &) {
        initialization_failure(failure, LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, error, error_capacity, "out of memory");
    } catch (const std::exception & e) {
        initialization_failure(failure, LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, error, error_capacity, e.what());
    }
    return nullptr;
}

// Retry only graph construction/allocation, before input execution or optimizer work.
// The graph is discarded completely on failure; every token and loss label is retained.
static llama_adapter_training * training_init_graph(llama_model * model, llama_adapter_lora * adapter,
        llama_adapter_training_params params, int layer, char * error, size_t error_capacity, bool allocate = true,
        llama_adapter_training_failure * failure = nullptr, uint32_t output_tokens = 0, int layer_part = 0) {
    int recurrent_limit = params.n_threads;
    for (;;) {
        int recurrent_workers = 0;
        llama_adapter_training_failure code;
        auto * result = training_init_graph_once(model, adapter, params, layer, error, error_capacity, allocate,
                &code, output_tokens, layer_part, recurrent_limit, recurrent_workers);
        if (failure) *failure = code;
        if (result || code != LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED || recurrent_workers <= 1) return result;
        recurrent_limit = (recurrent_workers + 1)/2;
        fprintf(stderr, "adapter training: recurrent CPU %s retry, %d -> %d concurrent groups, %u complete tokens\n",
                allocate ? "allocation" : "preflight", recurrent_workers, recurrent_limit, params.n_tokens);
    }
}

llama_adapter_training * llama_adapter_training_init(llama_model * model, llama_adapter_lora * adapter,
        llama_adapter_training_params params, char * error, size_t error_capacity) {
    return training_init_graph(model, adapter, params, -1, error, error_capacity);
}

llama_adapter_training * llama_adapter_training_init_checkpointed(llama_model * model, llama_adapter_lora * adapter,
        llama_adapter_training_params params, const llama_adapter_checkpoint_store * store, char * error, size_t error_capacity) {
    return llama_adapter_training_init_checkpointed_ex(model, adapter, params, store, nullptr, error, error_capacity);
}

llama_adapter_training * llama_adapter_training_init_checkpointed_ex(llama_model * model, llama_adapter_lora * adapter,
        llama_adapter_training_params params, const llama_adapter_checkpoint_store * store, llama_adapter_training_failure * failure,
        char * error, size_t error_capacity) {
    if (failure) *failure = LLAMA_ADAPTER_TRAINING_FAILURE_NONE;
    if (error && error_capacity) error[0] = '\0';
    try {
        validate_training_model(model, adapter, params);
        if (store && (!store->write || !store->read || !store->clear)) throw std::runtime_error("checkpoint store requires write, read and clear callbacks");
        const size_t elements = (size_t) model->tok_embd->ne[0]*params.n_tokens;
        if (elements > SIZE_MAX/sizeof(float)/(model->hparams.n_layer()+2)) throw std::runtime_error("layer boundary size overflow");
        const size_t boundary_bytes = elements*sizeof(float);
        const size_t gradient_metadata = 2*adapter->ab_map.size()*ggml_tensor_overhead();
        size_t retained = checked_add(gradient_metadata, boundary_bytes*2);
        if (params.ffn_tile_tokens) retained = checked_add(retained, boundary_bytes*2);
        // Labels and ordered output indices remain bounded by the original sequence.
        retained = checked_add(retained, (size_t) params.n_tokens*(sizeof(llama_token) + sizeof(int32_t)));
        if (!store) retained = checked_add(retained, boundary_bytes*(model->hparams.n_layer()-1));
        for (const auto & entry : adapter->ab_map) for (auto * p : {entry.second.a, entry.second.b}) retained = checked_add(retained, ggml_nbytes(p));
        if (retained >= params.workspace_budget_bytes) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "layer boundaries and adapter gradients exceed workspace budget");
        auto stage_params = params;
        stage_params.workspace_budget_bytes -= retained;
        size_t peak = 0, activation_peak = 0, activation_operations = 0;
        uint32_t output_tile_tokens = params.output_tile_tokens ? params.output_tile_tokens : params.n_tokens;
        uint32_t ffn_tile_tokens = params.ffn_tile_tokens;
        std::vector<std::vector<std::string>> ffn_gradients(model->hparams.n_layer());
        std::set<std::string> connected;
        for (uint32_t layer = 0; layer <= model->hparams.n_layer(); ++layer) {
            const bool head = layer == model->hparams.n_layer();
            const bool split = ffn_tile_tokens && !head;
            for (int part = split ? 1 : 0; part <= (split ? 2 : 0); ++part) {
                char reason[256];
                llama_adapter_training_failure stage_failure;
                std::unique_ptr<llama_adapter_training> stage;
                for (;;) {
                    auto part_params = stage_params;
                    part_params.ffn_tile_tokens = 0;
                    if (part == 2) {
                        part_params.n_tokens = ffn_tile_tokens;
                        part_params.output_tile_tokens = 0;
                    }
                    stage.reset(training_init_graph(model, adapter, part_params, layer, reason, sizeof(reason), false,
                        &stage_failure, head ? output_tile_tokens : 0, part));
                    if (stage || stage_failure != LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED) break;
                    auto & tile = head ? output_tile_tokens : ffn_tile_tokens;
                    if ((!head && part != 2) || tile <= 1) break;
                    fprintf(stderr, "adapter training: %s preflight retry, %u -> %u positions, %u complete tokens\n",
                        head ? "output-head" : "token-local FFN", tile, (tile + 1)/2, params.n_tokens);
                    tile = (tile + 1)/2;
                }
                if (!stage) throw training_failure(stage_failure,
                    (head ? std::string("output-head preflight: ") : "layer " + std::to_string(layer) + " preflight: ") + reason);
                if (head && !stage->gradients.empty()) throw std::runtime_error("tiled training requires a frozen output head");
                peak = std::max(peak, stage->workspace);
                activation_peak = std::max(activation_peak, stage->activation_workspace);
                activation_operations = checked_add(activation_operations, stage->activation_operations);
                for (const auto & entry : stage->gradients) {
                    if (!connected.insert(entry.first).second) throw std::runtime_error("adapter parameter is shared across training stages");
                    if (part == 2) ffn_gradients[layer].push_back(entry.first);
                }
            }
        }
        if (connected.size() != adapter->ab_map.size()*2) throw std::runtime_error("adapter target is not connected to checkpointed training loss");
        std::unique_ptr<llama_adapter_training> t(new llama_adapter_training());
        t->error.reserve(512);
        t->model = model; t->adapter = adapter; t->config = params; t->checkpointed = true;
        t->retained_workspace = retained; t->workspace = checked_add(retained, peak);
        t->activation_workspace = activation_peak;
        t->activation_operations = activation_operations;
        t->output_tile_tokens = output_tile_tokens;
        t->ffn_tile_tokens = ffn_tile_tokens;
        t->ffn_gradients = std::move(ffn_gradients);
        if (ffn_tile_tokens) { t->midpoint.resize(elements); t->ffn_upstream.resize(elements); }
        if (store) t->store = *store;
        t->boundary.resize(elements); t->upstream.resize(elements);
        if (!store) {
            t->boundaries.resize(model->hparams.n_layer()-1);
            for (auto & boundary : t->boundaries) boundary.resize(elements);
        }
        t->gradient_metadata.resize(gradient_metadata);
        t->gradient_context.reset(ggml_init({t->gradient_metadata.size(), t->gradient_metadata.data(), true}));
        if (!t->gradient_context) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "cannot allocate adapter gradient metadata");
        for (const auto & entry : adapter->ab_map) for (auto * p : {entry.second.a, entry.second.b}) {
            auto & values = t->gradient_values[p->name];
            values.resize(ggml_nelements(p));
            auto * gradient = ggml_dup_tensor(t->gradient_context.get(), p);
            gradient->data = values.data();
            t->gradients.emplace(p->name, gradient);
        }
        return t.release();
    } catch (const training_failure & e) {
        initialization_failure(failure, e.code, error, error_capacity, e.what());
    } catch (const std::bad_alloc &) {
        initialization_failure(failure, LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, error, error_capacity, "out of memory");
    } catch (const std::exception & e) {
        initialization_failure(failure, LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, error, error_capacity, e.what());
    }
    return nullptr;
}

static float compute_checkpointed(llama_adapter_training * t, const llama_token * tokens, const llama_token * labels,
        ggml_abort_callback abort_callback, void * abort_data, bool gradients) {
    const size_t bytes = t->boundary.size()*sizeof(float);
    const uint32_t layers = t->model->hparams.n_layer();
    std::vector<int32_t> output_ids(t->config.n_tokens);
    std::vector<llama_token> output_labels(t->config.n_tokens);
    uint32_t output_tokens = 0;
    for (uint32_t i = 0; i < t->config.n_tokens; ++i) {
        if (labels[i] != -1) {
            output_ids[output_tokens] = i;
            output_labels[output_tokens++] = labels[i];
        }
    }
    auto stage_params = t->config;
    stage_params.workspace_budget_bytes -= t->retained_workspace;
    auto cancelled = [&]() { if (abort_callback && abort_callback(abort_data)) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED, "training compute cancelled"); };
    auto read = [&](uint32_t boundary) {
        if (t->store.read) {
            if (!t->store.read(t->store.user_data, boundary, t->boundary.data(), bytes)) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE, "activation checkpoint read failed");
        } else {
            memcpy(t->boundary.data(), t->boundaries.at(boundary-1).data(), bytes);
        }
        for (float value : t->boundary) if (!std::isfinite(value)) throw std::runtime_error("nonfinite activation checkpoint");
    };
    auto build = [&](uint32_t layer, uint32_t head_tokens = 0, int part = 0, uint32_t offset = 0, uint32_t count = 0) {
        cancelled();
        char reason[256];
        llama_adapter_training_failure stage_failure;
        auto part_params = stage_params;
        part_params.ffn_tile_tokens = 0;
        if (part == 2) { part_params.n_tokens = count; part_params.output_tile_tokens = 0; }
        std::unique_ptr<llama_adapter_training> stage(training_init_graph(t->model, t->adapter, part_params, layer, reason, sizeof(reason),
            true, &stage_failure, head_tokens, part));
        if (!stage) throw training_failure(stage_failure, std::string("layer execution: ")+reason);
        t->activation_buffer_peak = std::max(t->activation_buffer_peak, stage->activation_buffer_peak);
        std::copy(tokens+offset, tokens+offset+part_params.n_tokens, stage->tokens.begin());
        stage->result->set_inputs(&stage->graph_params.ubatch);
        if (part == 2) {
            const size_t width = t->model->tok_embd->ne[0];
            ggml_backend_tensor_set(stage->result->t_training_input, t->midpoint.data()+offset*width, 0, count*width*sizeof(float));
        } else if (layer > 0) ggml_backend_tensor_set(stage->result->t_training_input, t->boundary.data(), 0, bytes);
        stage->plan.abort_callback = abort_callback;
        stage->plan.abort_callback_data = abort_data;
        return stage;
    };
    auto execute = [&](llama_adapter_training * stage, bool backward) {
        cancelled();
        ggml_graph_reset(stage->result->get_gf());
        const auto status = stage->activation_device.compute(backward ? stage->result->get_gf() : stage->forward,
                stage->plan, abort_callback, abort_data);
        if (status != GGML_STATUS_SUCCESS) throw training_failure(status == GGML_STATUS_ABORTED ? LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED :
            status == GGML_STATUS_ALLOC_FAILED ? LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED : LLAMA_ADAPTER_TRAINING_FAILURE_INVALID,
            status == GGML_STATUS_ABORTED ? "training compute cancelled" : "training layer compute failed");
    };
    auto copy_gradients = [&](llama_adapter_training * stage) {
        if (stage->input_gradient) ggml_backend_tensor_get(stage->input_gradient, t->upstream.data(), 0, bytes);
        for (const auto & entry : stage->gradients) {
            auto * destination = t->gradients.at(entry.first);
            ggml_backend_tensor_get(entry.second, destination->data, 0, ggml_nbytes(destination));
        }
    };
    auto ffn = [&](uint32_t layer, bool backward) {
        const size_t width = t->model->tok_embd->ne[0];
        for (;;) {
            // Only this layer's FFN gradients can be partial. Original attention
            // outputs and upstream derivatives stay immutable until every tile succeeds.
            if (backward) for (const auto & name : t->ffn_gradients[layer]) {
                auto & values = t->gradient_values.at(name);
                std::fill(values.begin(), values.end(), 0.0f);
            }
            try {
                for (uint32_t offset = 0; offset < t->config.n_tokens;) {
                    const uint32_t count = std::min(t->ffn_tile_tokens, t->config.n_tokens-offset);
                    const size_t tile_bytes = count*width*sizeof(float);
                    auto stage = build(layer, 0, 2, offset, count);
                    if (backward) ggml_backend_tensor_set(stage->upstream_tensor, t->upstream.data()+offset*width, 0, tile_bytes);
                    execute(stage.get(), backward);
                    if (backward) {
                        ggml_backend_tensor_get(stage->input_gradient, t->ffn_upstream.data()+offset*width, 0, tile_bytes);
                        for (const auto & entry : stage->gradients) {
                            auto & destination = t->gradient_values.at(entry.first);
                            const auto * source = (const float *) entry.second->data;
                            // The incoming derivative already includes complete-loss
                            // normalization. Token-local parameter contributions are summed.
                            for (size_t i = 0; i < destination.size(); ++i) destination[i] += source[i];
                        }
                    } else ggml_backend_tensor_get(stage->result->t_training_output, t->boundary.data()+offset*width, 0, tile_bytes);
                    offset += count;
                }
                if (backward) t->upstream.swap(t->ffn_upstream);
                return;
            } catch (const training_failure & e) {
                if (e.code != LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED || t->ffn_tile_tokens <= 1) throw;
                fprintf(stderr, "adapter training: token-local FFN allocation retry, %u -> %u positions, %u complete tokens\n",
                    t->ffn_tile_tokens, (t->ffn_tile_tokens + 1)/2, t->config.n_tokens);
                t->ffn_tile_tokens = (t->ffn_tile_tokens + 1)/2;
            }
        }
    };
    auto attention_forward = [&](uint32_t layer) {
        auto stage = build(layer, 0, 1);
        execute(stage.get(), false);
        ggml_backend_tensor_get(stage->result->t_training_output, t->midpoint.data(), 0, bytes);
        for (float value : t->midpoint) if (!std::isfinite(value)) throw std::runtime_error("nonfinite attention boundary");
    };
    for (uint32_t layer = 0; layer < layers; ++layer) {
        if (t->ffn_tile_tokens) {
            attention_forward(layer);
            ffn(layer, false);
        } else {
            auto stage = build(layer);
            execute(stage.get(), false);
            ggml_backend_tensor_get(stage->result->t_training_output, t->boundary.data(), 0, bytes);
        }
        for (float value : t->boundary) if (!std::isfinite(value)) throw std::runtime_error("nonfinite layer boundary");
        if (gradients && layer+1 < layers) {
            if (t->store.write) {
                if (!t->store.write(t->store.user_data, layer+1, t->boundary.data(), bytes)) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE, "activation checkpoint write failed");
            } else {
                memcpy(t->boundaries[layer].data(), t->boundary.data(), bytes);
            }
        }
    }
    float loss = NAN;
    for (;;) {
        // A failed tile has not reached the optimizer. Rebuild the complete head
        // objective with a smaller tile, resetting every partial head derivative.
        std::fill(t->upstream.begin(), t->upstream.end(), 0.0f);
        double weighted_loss = 0;
        try {
            for (uint32_t offset = 0; offset < output_tokens;) {
                const uint32_t count = std::min(t->output_tile_tokens, output_tokens - offset);
                auto head = build(layers, count);
                ggml_backend_tensor_set(head->result->t_training_output_ids, output_ids.data()+offset, 0, count*sizeof(int32_t));
                ggml_backend_tensor_set(head->labels, output_labels.data()+offset, 0, count*sizeof(llama_token));
                execute(head.get(), gradients);
                const float tile_loss = *(float *) head->loss->data;
                if (!std::isfinite(tile_loss)) throw std::runtime_error("nonfinite output tile loss");
                weighted_loss += (double) tile_loss*count;
                if (gradients) {
                    // The frozen head scatters into the complete boundary. Weight its
                    // per-tile mean by label count before propagating through layers.
                    const auto * input = (const float *) head->input_gradient->data;
                    const float scale = (float) count/output_tokens;
                    for (size_t i = 0; i < t->upstream.size(); ++i) t->upstream[i] += input[i]*scale;
                }
                offset += count;
            }
            loss = (float) (weighted_loss/output_tokens);
            break;
        } catch (const training_failure & e) {
            const uint32_t failed_tile_tokens = std::min(t->output_tile_tokens, output_tokens);
            if (e.code != LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED || failed_tile_tokens == 1) throw;
            fprintf(stderr, "adapter training: output-head allocation retry, %u -> %u supervised positions, %u complete tokens\n",
                failed_tile_tokens, (failed_tile_tokens + 1)/2, t->config.n_tokens);
            t->output_tile_tokens = (failed_tile_tokens + 1)/2;
        }
    }
    if (!gradients) return loss;
    for (int layer = (int) layers-1; layer >= 0; --layer) {
        cancelled();
        if (layer > 0) read(layer);
        if (t->ffn_tile_tokens) {
            attention_forward(layer);
            ffn(layer, true);
        }
        auto stage = build(layer, 0, t->ffn_tile_tokens ? 1 : 0);
        ggml_backend_tensor_set(stage->upstream_tensor, t->upstream.data(), 0, bytes);
        execute(stage.get(), true);
        copy_gradients(stage.get());
    }
    return loss;
}

void llama_adapter_training_free(llama_adapter_training * training) { delete training; }

size_t llama_adapter_training_activation_workspace_size(const llama_adapter_training * t) {
    return t ? t->activation_workspace : 0;
}

size_t llama_adapter_training_activation_buffer_peak_size(const llama_adapter_training * t) {
    return t ? t->activation_buffer_peak : 0;
}

size_t llama_adapter_training_activation_operation_count(const llama_adapter_training * t) {
    return t ? t->activation_operations : 0;
}

size_t llama_adapter_training_workspace_size(const llama_adapter_training * training) { return training ? training->workspace : 0; }

uint32_t llama_adapter_training_output_tile_tokens(const llama_adapter_training * training) {
    return training && training->checkpointed ? training->output_tile_tokens : 0;
}

uint32_t llama_adapter_training_ffn_tile_tokens(const llama_adapter_training * training) {
    return training && training->checkpointed ? training->ffn_tile_tokens : 0;
}

size_t llama_adapter_training_checkpoint_size(const llama_adapter_training * training) {
    return training && training->checkpointed ? training->boundary.size()*sizeof(float)*(training->model->hparams.n_layer()-1) : 0;
}

static bool compute_loss(llama_adapter_training * t, const llama_token * tokens, const llama_token * labels,
        float * loss, ggml_abort_callback abort_callback, void * abort_data, bool gradients) {
    if (!t) return false;
    t->valid = false;
    t->consumed = false;
    t->error.clear();
    t->failure = LLAMA_ADAPTER_TRAINING_FAILURE_NONE;
    auto failed = [&](llama_adapter_training_failure code, const char * message) {
        t->failure = code;
        t->error.assign(message, std::min(strlen(message), size_t(384)));
        if (t->store.clear && !t->store.clear(t->store.user_data)) {
            t->failure = LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE;
            t->error += "; activation checkpoint cleanup failed";
        }
        return false;
    };
    try {
        if (t->store.clear && !t->store.clear(t->store.user_data)) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE, "activation checkpoint cleanup failed");
        if (!tokens || !labels || !loss) throw std::runtime_error("missing training input or loss destination");
        const int64_t vocab = t->model->tok_embd->ne[1];
        size_t supervised = 0;
        for (uint32_t i = 0; i < t->config.n_tokens; ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab || labels[i] < -1 || labels[i] >= vocab) throw std::runtime_error("invalid training token or label");
            supervised += labels[i] != -1;
        }
        if (!supervised) throw std::runtime_error("training sequence has no supervised tokens");
        if (abort_callback && abort_callback(abort_data)) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED, "training compute cancelled");
        float value;
        if (t->checkpointed) {
            value = compute_checkpointed(t, tokens, labels, abort_callback, abort_data, gradients);
        } else {
            std::copy(tokens, tokens + t->config.n_tokens, t->tokens.begin());
            t->result->set_inputs(&t->graph_params.ubatch);
            ggml_backend_tensor_set(t->labels, labels, 0, t->config.n_tokens*sizeof(llama_token));
            ggml_graph_reset(t->result->get_gf());
            t->plan.abort_callback = abort_callback;
            t->plan.abort_callback_data = abort_data;
            const auto status = t->activation_device.compute(gradients ? t->result->get_gf() : t->forward,
                    t->plan, abort_callback, abort_data);
            if (status != GGML_STATUS_SUCCESS) throw training_failure(status == GGML_STATUS_ABORTED ? LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED :
            status == GGML_STATUS_ALLOC_FAILED ? LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED : LLAMA_ADAPTER_TRAINING_FAILURE_INVALID,
            status == GGML_STATUS_ABORTED ? "training compute cancelled" : "training graph compute failed");
            value = *(const float *) t->loss->data;
        }
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite training loss");
        if (gradients) for (const auto & entry : t->gradients) {
            const float * values = (const float *) entry.second->data;
            for (int64_t i = 0; i < ggml_nelements(entry.second); ++i) if (!std::isfinite(values[i])) throw std::runtime_error("nonfinite adapter gradient");
        }
        if (t->store.clear && !t->store.clear(t->store.user_data)) throw training_failure(LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE, "activation checkpoint cleanup failed");
        *loss = value;
        t->supervised = supervised;
        t->revision = t->adapter->training_revision;
        t->valid = gradients;
        return true;
    } catch (const training_failure & e) {
        return failed(e.code, e.what());
    } catch (const std::bad_alloc &) {
        return failed(LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED, "out of memory");
    } catch (const std::exception & e) {
        return failed(LLAMA_ADAPTER_TRAINING_FAILURE_INVALID, e.what());
    }
}

bool llama_adapter_training_compute(llama_adapter_training * t, const llama_token * tokens, const llama_token * labels,
        float * loss, ggml_abort_callback abort_callback, void * abort_data) {
    return compute_loss(t, tokens, labels, loss, abort_callback, abort_data, true);
}

bool llama_adapter_training_evaluate(llama_adapter_training * t, const llama_token * tokens, const llama_token * labels,
        float * loss, ggml_abort_callback abort_callback, void * abort_data) {
    return compute_loss(t, tokens, labels, loss, abort_callback, abort_data, false);
}

size_t llama_adapter_training_gradient(const llama_adapter_training * t, const char * name, float * data, size_t capacity) {
    if (!t || !t->valid || t->revision != t->adapter->training_revision || !name) return 0;
    const auto found = t->gradients.find(name);
    if (found == t->gradients.end()) return 0;
    const size_t count = ggml_nelements(found->second);
    if (data && capacity >= count) memcpy(data, found->second->data, count*sizeof(float));
    return count;
}

const char * llama_adapter_training_error(const llama_adapter_training * training) { return training ? training->error.c_str() : "null training context"; }

llama_adapter_training_failure llama_adapter_training_failure_code(const llama_adapter_training * training) {
    return training ? training->failure : LLAMA_ADAPTER_TRAINING_FAILURE_INVALID;
}

struct llama_adapter_optimizer {
    struct parameter {
        ggml_tensor * weight;
        std::vector<float> m, v, sum;
    };
    llama_adapter_lora * adapter;
    llama_adapter_optimizer_params config;
    std::map<std::string, parameter> parameters;
    std::string binding, error;
    uint64_t steps = 0, tokens = 0;
    uint64_t revision = 0;
};

llama_adapter_optimizer_params llama_adapter_optimizer_default_params() {
    return {0.9f, 0.999f, 1e-8f, 0.01f, 1.0f, 256*1024*1024};
}

llama_adapter_optimizer * llama_adapter_optimizer_init(llama_adapter_lora * adapter, llama_adapter_optimizer_params params,
        const char * binding, char * error, size_t error_capacity) {
    if (error && error_capacity) error[0] = '\0';
    try {
        if (!adapter || adapter->ab_map.empty() || !std::isfinite(adapter->alpha) || adapter->alpha <= 0 ||
                !binding || strlen(binding) != 64 || strspn(binding, "0123456789abcdef") != 64) {
            throw std::runtime_error("optimizer requires an initialized adapter and lowercase SHA-256 manifest binding");
        }
        if (!std::isfinite(params.beta1) || params.beta1 < 0 || params.beta1 >= 1 ||
                !std::isfinite(params.beta2) || params.beta2 < 0 || params.beta2 >= 1 ||
                !std::isfinite(params.epsilon) || params.epsilon <= 0 ||
                !std::isfinite(params.weight_decay) || params.weight_decay < 0 ||
                !std::isfinite(params.gradient_clip) || params.gradient_clip <= 0) throw std::runtime_error("invalid AdamW configuration");
        size_t required = 0;
        for (const auto & entry : adapter->ab_map) for (auto * tensor : {entry.second.a, entry.second.b}) {
            if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) || !tensor->data ||
                    !(tensor->flags & GGML_TENSOR_FLAG_PARAM) || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
                throw std::runtime_error("optimizer requires contiguous trainable CPU F32 parameters");
            }
            required = checked_add(required, checked_add(ggml_nbytes(tensor), checked_add(ggml_nbytes(tensor), ggml_nbytes(tensor))));
        }
        if (required > params.state_budget_bytes) throw std::runtime_error("adapter optimizer state exceeds budget");
        std::unique_ptr<llama_adapter_optimizer> result(new llama_adapter_optimizer());
        result->adapter = adapter; result->config = params; result->binding = binding;
        result->revision = adapter->training_revision;
        for (const auto & entry : adapter->ab_map) for (auto * tensor : {entry.second.a, entry.second.b}) {
            const size_t count = ggml_nelements(tensor);
            result->parameters.emplace(tensor->name, llama_adapter_optimizer::parameter{tensor,
                std::vector<float>(count), std::vector<float>(count), std::vector<float>(count)});
        }
        return result.release();
    } catch (const std::exception & e) {
        if (error && error_capacity) snprintf(error, error_capacity, "%s", e.what());
        return nullptr;
    }
}

void llama_adapter_optimizer_free(llama_adapter_optimizer * optimizer) { delete optimizer; }
uint64_t llama_adapter_optimizer_step_count(const llama_adapter_optimizer * optimizer) { return optimizer ? optimizer->steps : 0; }
uint64_t llama_adapter_optimizer_pending_tokens(const llama_adapter_optimizer * optimizer) { return optimizer ? optimizer->tokens : 0; }
const char * llama_adapter_optimizer_error(const llama_adapter_optimizer * optimizer) { return optimizer ? optimizer->error.c_str() : "null optimizer"; }

bool llama_adapter_optimizer_accumulate(llama_adapter_optimizer * optimizer, llama_adapter_training * training) {
    if (!optimizer) return false;
    optimizer->error.clear();
    try {
        if (!training || training->adapter != optimizer->adapter || !training->valid || training->consumed ||
                optimizer->revision != optimizer->adapter->training_revision || training->revision != optimizer->revision ||
                !training->supervised || training->supervised > UINT64_MAX - optimizer->tokens) {
            throw std::runtime_error("optimizer requires fresh unconsumed gradients for its adapter");
        }
        for (const auto & entry : optimizer->parameters) {
            const auto * grad = training->gradients.at(entry.first);
            if (!ggml_is_contiguous(grad) || ggml_nelements(grad) != (int64_t) entry.second.sum.size()) throw std::runtime_error("incompatible gradient layout");
            const float * values = (const float *) grad->data;
            for (size_t i = 0; i < entry.second.sum.size(); ++i) {
                const float candidate = (float) (entry.second.sum[i] + (double) values[i]*training->supervised);
                if (!std::isfinite(candidate)) throw std::runtime_error("nonfinite accumulated gradient");
            }
        }
        for (auto & entry : optimizer->parameters) {
            const float * values = (const float *) training->gradients.at(entry.first)->data;
            for (size_t i = 0; i < entry.second.sum.size(); ++i) entry.second.sum[i] = (float) (entry.second.sum[i] + (double) values[i]*training->supervised);
        }
        optimizer->tokens += training->supervised;
        training->consumed = true;
        return true;
    } catch (const std::exception & e) { optimizer->error = e.what(); return false; }
}

bool llama_adapter_optimizer_step(llama_adapter_optimizer * optimizer, float learning_rate) {
    if (!optimizer) return false;
    optimizer->error.clear();
    try {
        if (!optimizer->tokens || optimizer->steps == UINT64_MAX || optimizer->adapter->training_revision == UINT64_MAX ||
                optimizer->revision != optimizer->adapter->training_revision || !std::isfinite(learning_rate) || learning_rate <= 0) {
            throw std::runtime_error("AdamW step requires accumulated tokens and a positive finite learning rate");
        }
        const auto & c = optimizer->config;
        double squared_norm = 0;
        for (const auto & entry : optimizer->parameters) for (float sum : entry.second.sum) {
            const double g = sum/(double) optimizer->tokens;
            squared_norm += g*g;
        }
        const double norm = sqrt(squared_norm);
        if (!std::isfinite(norm)) throw std::runtime_error("nonfinite global gradient norm");
        const double scale = (norm > c.gradient_clip ? c.gradient_clip/norm : 1.0)/(double) optimizer->tokens;
        const double bias1 = 1.0 - pow((double) c.beta1, (double) (optimizer->steps+1));
        const double bias2 = 1.0 - pow((double) c.beta2, (double) (optimizer->steps+1));
        // The first pass validates every candidate. The second is a non-cancellable commit.
        for (int commit = 0; commit < 2; ++commit) for (auto & entry : optimizer->parameters) {
            auto & p = entry.second;
            auto * values = (float *) p.weight->data;
            for (size_t i = 0; i < p.sum.size(); ++i) {
                const double g = p.sum[i]*scale;
                const float m = (float) (c.beta1*p.m[i] + (1.0-c.beta1)*g);
                const float v = (float) (c.beta2*p.v[i] + (1.0-c.beta2)*g*g);
                const float value = (float) (values[i]*(1.0-learning_rate*c.weight_decay) - learning_rate*(m/bias1)/(sqrt(v/bias2)+c.epsilon));
                if (!commit && (!std::isfinite(m) || !std::isfinite(v) || !std::isfinite(value))) throw std::runtime_error("nonfinite AdamW candidate; step not committed");
                if (commit) { values[i] = value; p.m[i] = m; p.v[i] = v; p.sum[i] = 0; }
            }
        }
        optimizer->tokens = 0;
        ++optimizer->steps;
        optimizer->revision = ++optimizer->adapter->training_revision;
        return true;
    } catch (const std::exception & e) { optimizer->error = e.what(); return false; }
}

size_t llama_adapter_optimizer_save(llama_adapter_optimizer * optimizer, void * data, size_t capacity) {
    if (!optimizer) return 0;
    optimizer->error.clear();
    try {
        if (optimizer->revision != optimizer->adapter->training_revision) throw std::runtime_error("optimizer state is stale after another parameter commit");
        gguf_context_ptr meta(gguf_init_empty());
        ggml_context_ptr ctx(ggml_init({4*optimizer->parameters.size()*ggml_tensor_overhead(), nullptr, true}));
        if (!meta || !ctx) throw std::runtime_error("cannot allocate optimizer checkpoint metadata");
        gguf_set_val_str(meta.get(), "general.type", "adapter_optimizer");
        gguf_set_val_u32(meta.get(), "optimizer.version", 2);
        gguf_set_val_str(meta.get(), "general.architecture", llm_arch_name(optimizer->adapter->model->arch));
        gguf_set_val_str(meta.get(), "optimizer.binding.sha256", optimizer->binding.c_str());
        gguf_set_val_f32(meta.get(), "adapter.lora.alpha", optimizer->adapter->alpha);
        gguf_set_val_f32(meta.get(), "optimizer.beta1", optimizer->config.beta1);
        gguf_set_val_f32(meta.get(), "optimizer.beta2", optimizer->config.beta2);
        gguf_set_val_f32(meta.get(), "optimizer.epsilon", optimizer->config.epsilon);
        gguf_set_val_f32(meta.get(), "optimizer.weight_decay", optimizer->config.weight_decay);
        gguf_set_val_f32(meta.get(), "optimizer.gradient_clip", optimizer->config.gradient_clip);
        gguf_set_val_u64(meta.get(), "optimizer.steps", optimizer->steps);
        gguf_set_val_u64(meta.get(), "optimizer.pending_tokens", optimizer->tokens);
        size_t index = 0;
        for (const auto & entry : optimizer->parameters) {
            const auto & p = entry.second;
            const std::string prefix = "parameter." + std::to_string(index++);
            gguf_set_val_str(meta.get(), (prefix+".name").c_str(), entry.first.c_str());
            const void * sources[] = {p.weight->data, p.m.data(), p.v.data(), p.sum.data()};
            int source = 0;
            for (const char * suffix : {"value", "m", "v", "sum"}) {
                auto * tensor = ggml_dup_tensor(ctx.get(), p.weight);
                ggml_set_name(tensor, (prefix+"."+suffix).c_str());
                tensor->data = const_cast<void *>(sources[source++]);
                for (size_t i = 0; i < p.sum.size(); ++i) if (!std::isfinite(((const float *) tensor->data)[i])) throw std::runtime_error("nonfinite checkpoint payload");
                gguf_add_tensor(meta.get(), tensor);
            }
        }
        const size_t header = gguf_get_meta_size(meta.get());
        size_t size = header;
        for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) size = std::max(size, checked_add(header, checked_add(gguf_get_tensor_offset(meta.get(), i), gguf_get_tensor_size(meta.get(), i))));
        if (!data || capacity < size) return size;
        memset(data, 0, size);
        gguf_get_meta_data(meta.get(), data);
        for (auto * tensor = ggml_get_first_tensor(ctx.get()); tensor; tensor = ggml_get_next_tensor(ctx.get(), tensor)) {
            const size_t offset = header + gguf_get_tensor_offset(meta.get(), gguf_find_tensor(meta.get(), tensor->name));
            memcpy((char *) data + offset, tensor->data, ggml_nbytes(tensor));
        }
        return size;
    } catch (const std::exception & e) { optimizer->error = e.what(); return 0; }
}

bool llama_adapter_optimizer_load(llama_adapter_optimizer * optimizer, const void * data, size_t size) {
    if (!optimizer) return false;
    optimizer->error.clear();
    try {
        if (!data || !size || optimizer->adapter->training_revision == UINT64_MAX) throw std::runtime_error("empty optimizer checkpoint or exhausted parameter revision");
        ggml_context * raw = nullptr;
        gguf_context_ptr meta(gguf_init_from_buffer(data, size, {true, &raw}));
        ggml_context_ptr ctx(raw);
        if (!meta || !ctx) throw std::runtime_error("invalid optimizer checkpoint GGUF");
        auto key = [&](const char * name, gguf_type type) {
            const int64_t id = gguf_find_key(meta.get(), name);
            if (id < 0 || gguf_get_kv_type(meta.get(), id) != type) throw std::runtime_error(std::string("invalid checkpoint metadata: ")+name);
            return id;
        };
        auto string_equal = [&](const char * name, const char * expected) { return strcmp(gguf_get_val_str(meta.get(), key(name, GGUF_TYPE_STRING)), expected) == 0; };
        auto float_equal = [&](const char * name, float expected) { return gguf_get_val_f32(meta.get(), key(name, GGUF_TYPE_FLOAT32)) == expected; };
        if (!string_equal("general.type", "adapter_optimizer") || gguf_get_val_u32(meta.get(), key("optimizer.version", GGUF_TYPE_UINT32)) != 2 ||
                !string_equal("general.architecture", llm_arch_name(optimizer->adapter->model->arch)) ||
                !string_equal("optimizer.binding.sha256", optimizer->binding.c_str()) || !float_equal("adapter.lora.alpha", optimizer->adapter->alpha) ||
                !float_equal("optimizer.beta1", optimizer->config.beta1) || !float_equal("optimizer.beta2", optimizer->config.beta2) ||
                !float_equal("optimizer.epsilon", optimizer->config.epsilon) || !float_equal("optimizer.weight_decay", optimizer->config.weight_decay) ||
                !float_equal("optimizer.gradient_clip", optimizer->config.gradient_clip) || gguf_get_n_tensors(meta.get()) != (int64_t) optimizer->parameters.size()*4) {
            throw std::runtime_error("checkpoint binding, configuration or parameter count mismatch");
        }
        const uint64_t steps = gguf_get_val_u64(meta.get(), key("optimizer.steps", GGUF_TYPE_UINT64));
        const uint64_t tokens = gguf_get_val_u64(meta.get(), key("optimizer.pending_tokens", GGUF_TYPE_UINT64));
        struct copy { void * target; const char * source; size_t bytes; };
        std::vector<copy> copies;
        size_t index = 0;
        for (auto & entry : optimizer->parameters) {
            auto & p = entry.second;
            const std::string prefix = "parameter." + std::to_string(index++);
            if (!string_equal((prefix+".name").c_str(), entry.first.c_str())) throw std::runtime_error("checkpoint target names differ");
            void * destinations[] = {p.weight->data, p.m.data(), p.v.data(), p.sum.data()};
            int destination = 0;
            for (const char * suffix : {"value", "m", "v", "sum"}) {
                const std::string name = prefix+"."+suffix;
                auto * tensor = ggml_get_tensor(ctx.get(), name.c_str());
                const int64_t id = gguf_find_tensor(meta.get(), name.c_str());
                if (!tensor || id < 0 || tensor->type != GGML_TYPE_F32 || !ggml_are_same_shape(tensor, p.weight)) throw std::runtime_error("checkpoint parameter shape/type mismatch");
                const size_t offset = checked_add(gguf_get_data_offset(meta.get()), gguf_get_tensor_offset(meta.get(), id));
                if (offset > size || ggml_nbytes(tensor) > size-offset) throw std::runtime_error("truncated checkpoint tensor");
                const char * source = (const char *) data+offset;
                for (size_t i = 0; i < p.sum.size(); ++i) {
                    float value;
                    memcpy(&value, source+i*sizeof(float), sizeof(float));
                    if (!std::isfinite(value) || (destination == 2 && value < 0) || (destination == 3 && tokens == 0 && value != 0)) throw std::runtime_error("invalid checkpoint optimizer payload");
                }
                copies.push_back({destinations[destination++], source, ggml_nbytes(tensor)});
            }
        }
        for (const auto & copy : copies) memcpy(copy.target, copy.source, copy.bytes);
        optimizer->steps = steps; optimizer->tokens = tokens;
        optimizer->revision = ++optimizer->adapter->training_revision;
        return true;
    } catch (const std::exception & e) { optimizer->error = e.what(); return false; }
}
