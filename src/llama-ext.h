#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Sizes of the F16 projection buffers and temporary host workspace needed to merge one inference adapter.
LLAMA_API bool llama_adapter_lora_plan_merge(
        const llama_adapter_lora * adapter,
        float scale,
        std::map<struct ggml_backend_buffer_type *, size_t> & bytes,
        size_t & host_scratch);

// Returns an independently owned variant with its scale baked in. Free with llama_adapter_lora_free.
LLAMA_API llama_adapter_lora * llama_adapter_lora_init_merged(const llama_adapter_lora * adapter, float scale);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers
    size_t output  = 0; // output subset of context bytes
    size_t scratch = 0; // CPU scratch subset of compute bytes

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

struct llama_moe_cache_stats {
    uint32_t slots;
    uint64_t hits;
    uint64_t misses;
    uint64_t cpu_misses;
    uint64_t uploaded_bytes;
};

// Buffer bytes include slot maps on the host and expert banks on each device.
LLAMA_API llama_memory_breakdown llama_get_moe_cache_memory(const struct llama_context * ctx);
LLAMA_API llama_moe_cache_stats llama_get_moe_cache_stats(const struct llama_context * ctx);

// Requests a live admission policy change. Contexts observe it before their next graph.
LLAMA_API void llama_set_moe_cache_adaptive_admission(bool enabled);
// Overrides adaptive admission for graphs built on this thread. Use -1 to follow the process setting.
LLAMA_API int llama_exchange_moe_cache_adaptive_admission_override(int enabled);
// Overrides the CPU miss share on the next graph when the context reserved CPU routing.
// Pass -1 to restore each context's configured share, or an integer from 0 to 100.
LLAMA_API bool llama_set_moe_cache_cpu_share_override(int percent);
// Sets the largest microbatch eligible for the expert cache in newly created caches. Default: 32.
LLAMA_API bool llama_set_moe_cache_max_batch(uint32_t tokens);
// Calling-thread transfer policy: 0 serial, 1 batched, 2 batched with decode cache preservation.
LLAMA_API void llama_set_moe_cache_bulk_prefill_mode(int mode);
// Allows GPU cache misses to be computed from borrowed experts during large prefill in newly created caches.
LLAMA_API void llama_set_moe_cache_hybrid_prefill(bool enabled);
// Called on the coordinating thread around route readback, cache planning and expert uploads for large microbatches.
typedef void (*llama_moe_cache_transfer_callback)(void * user_data, bool entering);
LLAMA_API void llama_set_moe_cache_transfer_callback(llama_moe_cache_transfer_callback callback, void * user_data);
// CPU-served misses above the fixed CPU budget, counted since the current cache was created.
LLAMA_API uint64_t llama_get_moe_cache_adaptive_bypasses(const struct llama_context * ctx);
// Number of device route masks used by the context to plan streamed expert copies.
LLAMA_API uint64_t llama_get_moe_device_route_masks(const struct llama_context * ctx);

// Call between decodes. Keeps the sequence memory and last logits. A failure invalidates the context.
LLAMA_API bool llama_drop_moe_cache(struct llama_context * ctx);
// Metadata-only projection, including page padding and growth-dependent compute backing.
LLAMA_API llama_memory_breakdown llama_plan_context_capacity(struct llama_context * ctx, uint32_t capacity);
// Plans and applies retained QSA GPU KV residency; the caller must admit the plan before applying it.
LLAMA_API llama_memory_breakdown llama_plan_qsa_cache(struct llama_context * ctx, uint32_t budget_mib);
LLAMA_API bool llama_set_qsa_cache(struct llama_context * ctx, uint32_t budget_mib);
// Physical QSA allocations by owner. Pinned bytes are also host-private bytes in Rem's ledger.
LLAMA_API llama_memory_breakdown llama_get_qsa_prefill_workspace_memory(const struct llama_context * ctx);
LLAMA_API llama_memory_breakdown llama_plan_qsa_prefill_workspace(struct llama_context * ctx, uint32_t capacity);
LLAMA_API bool llama_set_qsa_prefill_workspace(struct llama_context * ctx, uint32_t capacity);
// Dense stream workspace is independent of the scheduler's graph buffers. Admit the plan before enabling it.
LLAMA_API llama_memory_breakdown llama_get_dense_stream_workspace_memory(const struct llama_context * ctx);
LLAMA_API llama_memory_breakdown llama_plan_dense_stream_workspace(struct llama_context * ctx, bool pinned);
LLAMA_API bool llama_set_dense_stream_workspace(struct llama_context * ctx, bool enabled, bool pinned);

// Immutable replicas of the first N grouped, mapped layers. Charge one plan per
// shared handle. The existing stream stages, if present, are borrowed during upload.
struct llama_dense_bank;
using llama_dense_bank_ptr = std::shared_ptr<const llama_dense_bank>;
struct llama_dense_bank_plan {
    ggml_backend_dev_t device = nullptr;
    size_t gpu_bytes = 0;
    size_t host_bytes = 0;
    size_t source_bytes = 0;
    uint32_t layers = 0;
};
// Between calls to decode, with exclusive access to ctx. Creation requires the
// admitted plan and publishes only after all copies have completed.
LLAMA_API llama_dense_bank_plan llama_plan_dense_bank(llama_context * ctx, uint32_t layers);
LLAMA_API llama_dense_bank_ptr llama_create_dense_bank(llama_context * ctx, const llama_dense_bank_plan & admitted,
        ggml_abort_callback cancelled = nullptr, void * user_data = nullptr);
// A null handle drops this context's reference after draining all consumers.
LLAMA_API bool llama_bind_dense_bank(llama_context * ctx, const llama_dense_bank_ptr & bank);
LLAMA_API size_t llama_dense_bank_resident_bytes(const llama_dense_bank_ptr & bank);
LLAMA_API llama_memory_breakdown llama_get_qsa_tail_memory(const struct llama_context * ctx);
LLAMA_API llama_memory_breakdown llama_plan_qsa_tail(struct llama_context * ctx, uint32_t capacity);
LLAMA_API bool llama_set_qsa_tail(struct llama_context * ctx, uint32_t capacity);
LLAMA_API bool llama_qsa_tail_commit(struct llama_context * ctx, llama_seq_id seq_id, llama_pos keep);
LLAMA_API llama_memory_breakdown llama_get_qsa_cache_memory(const struct llama_context * ctx);
LLAMA_API llama_memory_breakdown llama_plan_qsa_cache_memory(struct llama_context * ctx, uint32_t budget_mib);

struct llama_qsa_cache_stats {
    uint64_t calls = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t uploaded_bytes = 0;
    uint64_t transfer_calls = 0;
    uint64_t callback_us = 0;
    uint64_t transfer_us = 0;
    uint64_t transfer_wait_us = 0;
    uint64_t full_layer_calls = 0;
    uint64_t selected_union_calls = 0;
    uint64_t selection_us = 0;
    uint64_t directory_us = 0;
    uint64_t validation_us = 0;
    uint64_t packing_us = 0;
    uint64_t staging_us = 0;
    uint64_t remapping_us = 0;
    uint64_t resident_bytes = 0;
    uint64_t pinned_bytes = 0;
    uint64_t shadow_bytes = 0;
    uint32_t capacity_blocks = 0;
};

LLAMA_API llama_qsa_cache_stats llama_get_qsa_cache_stats(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
