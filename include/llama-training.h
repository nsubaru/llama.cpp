#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

    struct llama_adapter_training;
    struct llama_adapter_optimizer;

    // Classifies a failed graph initialization or compute without parsing diagnostic text.
    // Initialization first reduces recurrent scratch concurrency on resource exhaustion.
    // RESOURCE_EXHAUSTED means that retry could not fit; callers may release other resources.
    // A retry must keep the complete sequence, adapter, objective and uncommitted optimizer state.
    enum llama_adapter_training_failure {
        LLAMA_ADAPTER_TRAINING_FAILURE_NONE = 0,
        LLAMA_ADAPTER_TRAINING_FAILURE_INVALID,
        LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED,
        LLAMA_ADAPTER_TRAINING_FAILURE_CANCELLED,
        LLAMA_ADAPTER_TRAINING_FAILURE_STORAGE,
    };

    // Experimental CPU training for one complete causal Qwen3Next sequence.
    // Use the checkpointed initializer for layer recomputation and optional external activation storage.
    struct llama_adapter_training_params {
        uint32_t n_tokens;             // Fixed sequence length; no truncation or padding is performed.
        int32_t n_threads;             // Positive CPU worker count.
        size_t workspace_budget_bytes; // Graph metadata, tensor buffers and compute scratch; excludes borrowed model/adapter and C++ container overhead.
        struct ggml_threadpool * threadpool; // Optional borrowed pool, including for checkpointed stages; must outlive training.
        uint32_t output_tile_tokens;   // Checkpointed head: maximum supervised positions per tile; zero starts with the complete sequence.
        bool reuse_graph_buffers;      // Reuse dead graph temporaries; false retains the independently allocated reference layout.
        uint32_t ffn_tile_tokens;      // Checkpointed decoder: split attention from token-local FFN work; zero retains complete-layer stages.
        ggml_backend_t activation_backend; // Optional borrowed backend, kept alive through training; supported recurrent forward/backward operations, with base and optimizer on CPU.
        size_t activation_workspace_budget_bytes; // Separate device allocation ceiling; recurrent scratch concurrency shrinks on budget/allocation failure, retaining complete sequences.
    };

    // Create a full reference forward/backward graph, retaining all intermediate activations.
    // Packed frozen weights use bounded row decoding with F32 activations (no activation requantization).
    // Uses zero initial recurrent state and no inference caches.
    // Budget/allocation retries reduce independent recurrent scratch groups, never sequence content.
    // CPU dispatch count is unchanged for other operations; no optimizer work occurs during initialization.
    // Supports CPU-accessible frozen weights and an F32 adapter from llama_adapter_lora_init_training.
    // The model and adapter must outlive the returned context. No other context may use or modify the adapter concurrently.
    // Returns NULL on unsupported configuration or insufficient workspace; error is optional and always terminated when capacity > 0.
    LLAMA_API struct llama_adapter_training * llama_adapter_training_init(
            struct llama_model * model,
            struct llama_adapter_lora * adapter,
            struct llama_adapter_training_params params,
            char * error, size_t error_capacity);

    // Caller-owned temporary storage for F32 layer boundaries, numbered 1..n_layer-1.
    // Callbacks run synchronously, must preserve exact bytes, and return false on failure without throwing.
    // clear removes only this context's temporary artifacts; it runs before and after each compute, including failures.
    // Storage capacity, integrity checks, staging memory and I/O cancellation are the caller's responsibility.
    struct llama_adapter_checkpoint_store {
        void * user_data;
        bool (*write)(void * user_data, uint32_t boundary, const void * data, size_t size);
        bool (*read)(void * user_data, uint32_t boundary, void * data, size_t size);
        bool (*clear)(void * user_data);
    };

    // Recompute one complete layer at a time during backward; no sequence or attention context is shortened.
    // A null store retains only layer boundaries in RAM and charges them to the workspace budget.
    // An external store permits disk-backed boundaries; its memory and disk budgets are outside this API's workspace count.
    // Preflight checks every layer/head workspace. Head tiles shrink on resource exhaustion, down to one supervised position.
    // All labels contribute to the same mean loss; attention and recurrent layers retain the complete sequence.
    // A nonzero ffn_tile_tokens bounds token-local FFN work, with complete-sequence attention recomputation.
    // FFN tiles shrink on resource exhaustion without changing upstream derivatives or optimizer accumulation.
    // Model/adapter/callback lifetimes and exclusive access remain caller-owned.
    LLAMA_API struct llama_adapter_training * llama_adapter_training_init_checkpointed(
            struct llama_model * model, struct llama_adapter_lora * adapter,
            struct llama_adapter_training_params params, const struct llama_adapter_checkpoint_store * store,
            char * error, size_t error_capacity);

    // Same checkpointed initializer, with an optional typed failure output. Success writes NONE.
    // No weights or optimizer accumulation are changed when initialization fails.
    LLAMA_API struct llama_adapter_training * llama_adapter_training_init_checkpointed_ex(
            struct llama_model * model, struct llama_adapter_lora * adapter,
            struct llama_adapter_training_params params, const struct llama_adapter_checkpoint_store * store,
            enum llama_adapter_training_failure * failure, char * error, size_t error_capacity);

    LLAMA_API void llama_adapter_training_free(struct llama_adapter_training * training);

    // Charged workspace bytes. This is not resident memory or process commit; mapped base pages are excluded.
    LLAMA_API size_t llama_adapter_training_workspace_size(const struct llama_adapter_training * training);

    // Peak reserved activation-device bytes, separate from CPU workspace; zero when offload is disabled/unsupported.
    // Checkpointed contexts report the largest stage reservation, not the sum across layers.
    LLAMA_API size_t llama_adapter_training_activation_workspace_size(const struct llama_adapter_training * training);

    // Largest sum of owned activation buffer sizes in a successfully initialized stage, measured after allocation/retry.
    // Checkpointed contexts retain the maximum across stages/calls; preflight alone allocates none and reports zero.
    // Excludes failed stage initialization, backend pools, driver/context overhead and allocations owned by other contexts.
    // Not total device/process allocation or the planned workspace. Zero for NULL or no allocated activation buffers.
    LLAMA_API size_t llama_adapter_training_activation_buffer_peak_size(const struct llama_adapter_training * training);

    // Number of supported recurrent forward/backward operations selected for offload across the complete training graph.
    // Unsupported operations continue on CPU. This is a preflight selection count, not executed GPU work.
    LLAMA_API size_t llama_adapter_training_activation_operation_count(const struct llama_adapter_training * training);

    // Effective maximum supervised positions per checkpointed output-head tile; zero for the full reference or NULL.
    // May decrease after a recoverable head allocation failure; no tokens or labels are omitted.
    LLAMA_API uint32_t llama_adapter_training_output_tile_tokens(const struct llama_adapter_training * training);

    // Effective token-local FFN tile bound, possibly reduced after resource exhaustion; zero for unsplit stages or NULL.
    LLAMA_API uint32_t llama_adapter_training_ffn_tile_tokens(const struct llama_adapter_training * training);

    // Maximum layer-boundary payload bytes, in RAM or the external store; zero for the full reference.
    // External store metadata, alignment and atomic-write space must be reserved separately by the caller.
    LLAMA_API size_t llama_adapter_training_checkpoint_size(const struct llama_adapter_training * training);

    // Compute mean assistant-token loss and fresh adapter gradients without changing any weights.
    // Both arrays have n_tokens elements. labels[i] is the target predicted after tokens[i]; -1 masks that position.
    // Rejects invalid tokens, labels or an entirely masked sequence. Abort/failure invalidates all previous gradients.
    // Repeated calls start from zero recurrent state. Cancellation is observed between GGML nodes.
    LLAMA_API bool llama_adapter_training_compute(
            struct llama_adapter_training * training,
            const llama_token * tokens, const llama_token * labels, float * loss,
            ggml_abort_callback abort_callback, void * abort_data);

    // Compute the same masked loss with forward nodes only; no adapter or optimizer state changes.
    // Invalidates earlier gradients even on success. Evaluation cannot be accumulated by the optimizer.
    // Checkpointed evaluation forwards one layer boundary at a time without store reads or writes; clear still runs.
    // Uses the same conservative preflight and workspace allocation as training. Token validation and cancellation are unchanged.
    LLAMA_API bool llama_adapter_training_evaluate(
            struct llama_adapter_training * training,
            const llama_token * tokens, const llama_token * labels, float * loss,
            ggml_abort_callback abort_callback, void * abort_data);

    // Read the last successful gradient using the full adapter tensor name, including .lora_a or .lora_b.
    // Returns its element count, or zero if no matching tensor or current successful compute exists.
    // An optimizer step or checkpoint restore invalidates gradients computed against older parameter values.
    // A null or undersized destination is not written; it can be used to query the required element count.
    LLAMA_API size_t llama_adapter_training_gradient(
            const struct llama_adapter_training * training,
            const char * tensor_name, float * data, size_t capacity);

    // Error from the most recent compute call, or an empty string. The pointer lives until the next call or destruction.
    LLAMA_API const char * llama_adapter_training_error(const struct llama_adapter_training * training);

    // Failure from the most recent compute, NONE after success, or INVALID for a null context.
    // Storage cleanup failure overrides an otherwise retryable allocation failure.
    LLAMA_API enum llama_adapter_training_failure llama_adapter_training_failure_code(const struct llama_adapter_training * training);


    struct llama_adapter_optimizer_params {
        float beta1;
        float beta2;
        float epsilon;
        float weight_decay;
        float gradient_clip;       // Positive global L2 norm bound, applied after token-weighted accumulation.
        size_t state_budget_bytes; // Three F32 arrays per adapter tensor: first/second moments and gradient sum; excludes container overhead.
    };

    LLAMA_API struct llama_adapter_optimizer_params llama_adapter_optimizer_default_params(void);

    // The caller supplies a SHA-256 binding to its immutable model, tokenizer, dataset and training configuration manifest.
    // Optimizer checkpoint restore requires the same binding, tensor identities, alpha and numerical settings.
    // Owns adapter-only state. The adapter/model are borrowed and require exclusive caller-managed access.
    LLAMA_API struct llama_adapter_optimizer * llama_adapter_optimizer_init(
            struct llama_adapter_lora * adapter, struct llama_adapter_optimizer_params params,
            const char * binding_sha256, char * error, size_t error_capacity);

    LLAMA_API void llama_adapter_optimizer_free(struct llama_adapter_optimizer * optimizer);

    // Consume the last successful gradient once, weighted by its supervised-token count.
    // Different sequence lengths may use different training contexts for the same adapter.
    LLAMA_API bool llama_adapter_optimizer_accumulate(struct llama_adapter_optimizer * optimizer, struct llama_adapter_training * training);

    // Commit one AdamW step and clear the accumulated gradient. Learning-rate scheduling is caller-owned.
    // Validates all candidate values before changing any parameter/state. Failure preserves the uncommitted accumulation.
    LLAMA_API bool llama_adapter_optimizer_step(struct llama_adapter_optimizer * optimizer, float learning_rate);

    LLAMA_API uint64_t llama_adapter_optimizer_step_count(const struct llama_adapter_optimizer * optimizer);
    LLAMA_API uint64_t llama_adapter_optimizer_pending_tokens(const struct llama_adapter_optimizer * optimizer);
    LLAMA_API const char * llama_adapter_optimizer_error(const struct llama_adapter_optimizer * optimizer);

    // Version-two GGUF checkpoint includes exact F32 adapter values, AdamW moments, pending gradient sums and step/token counters.
    // Earlier quantized-activation objective checkpoints are rejected before changing any state.
    // Caller owns atomic publication, artifact hashing, dataset position and RNG state in the bound job record.
    // Checkpoint buffers must not alias the adapter or optimizer state. Metadata and output storage are outside the state budget.
    // A null or undersized destination is not written. Returns required bytes, or zero on error.
    LLAMA_API size_t llama_adapter_optimizer_save(struct llama_adapter_optimizer * optimizer, void * data, size_t capacity);

    // Validate the entire checkpoint before committing any state. Rejects mismatched bindings/settings and nonfinite payloads.
    LLAMA_API bool llama_adapter_optimizer_load(struct llama_adapter_optimizer * optimizer, const void * data, size_t size);

#ifdef __cplusplus
}
#endif
