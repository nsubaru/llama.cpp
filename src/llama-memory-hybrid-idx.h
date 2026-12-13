#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <vector>

struct llama_qsa_cache_stats;

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    struct qsa_cache_view {
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        ggml_tensor * rows = nullptr;
        ggml_tensor * dependency = nullptr;
    };

    struct qsa_tail_maps {
        ggml_tensor * rows = nullptr;
        ggml_tensor * slots = nullptr;
    };

    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx, const llama_memory_params & allocation = {},
    std::optional<bool> offload_attn = std::nullopt,
    std::optional<bool> offload_recr = std::nullopt,
    std::optional<bool> offload_idx = std::nullopt);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    std::map<ggml_backend_buffer_type_t, size_t> qsa_cache_plan(uint32_t budget_mib) const;
    std::map<ggml_backend_buffer_type_t, size_t> qsa_cache_current() const;
    llama_qsa_cache_stats qsa_cache_stats() const;
    bool qsa_cache_resize(uint32_t budget_mib);
    std::map<ggml_backend_buffer_type_t, size_t> qsa_prefill_workspace_current() const;
    std::map<ggml_backend_buffer_type_t, size_t> qsa_prefill_workspace_plan(uint32_t capacity) const;
    bool qsa_prefill_workspace_resize(uint32_t capacity);
    std::map<ggml_backend_buffer_type_t, size_t> qsa_tail_current() const;
    std::map<ggml_backend_buffer_type_t, size_t> qsa_tail_plan(uint32_t capacity) const;
    bool qsa_tail_resize(uint32_t capacity);
    bool has_qsa_tail(int32_t il) const;
    void qsa_tail_prepare(const ggml_tensor * idxs, const llama_ubatch * ubatch);
    bool qsa_tail_has_pending() const;
    void qsa_tail_abort_pending();
    void qsa_tail_capture();
    ggml_tensor * build_qsa_tail_capture(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            int32_t il, ggml_tensor * current_k, ggml_tensor * current_v, ggml_tensor * dependency);
    qsa_tail_maps build_qsa_tail_maps(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            int32_t il, ggml_tensor * selected, ggml_tensor * written);
    ggml_tensor * get_qsa_tail_k(int32_t il) const;
    ggml_tensor * get_qsa_tail_v(int32_t il) const;
    void qsa_tail_commit(llama_seq_id seq_id, llama_pos keep);
    void qsa_tail_publish_all();
    void qsa_tail_invalidate();
    void qsa_cache_mark_writes(const ggml_tensor * k_idxs, const ggml_tensor * v_idxs);
    void qsa_cache_invalidate();

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    qsa_cache_view build_qsa_cache(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            int32_t il, ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows,
            ggml_tensor * write_k, ggml_tensor * write_v, ggml_tensor * predecessor = nullptr);
    bool has_qsa_prefill_workspace() const;
    qsa_cache_view build_qsa_prefill_workspace(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows, ggml_tensor * write_k, ggml_tensor * write_v);
    qsa_cache_view build_qsa_full_layer_upload(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            ggml_tensor * k, ggml_tensor * v, ggml_tensor * write_k, ggml_tensor * write_v);

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    struct qsa_cache_layer;
    struct qsa_tail_layer;
    std::vector<std::unique_ptr<qsa_cache_layer>> qsa_cache_layers;
    std::vector<std::unique_ptr<qsa_tail_layer>> qsa_tail_layers;
    std::unique_ptr<qsa_cache_layer> qsa_prefill_workspace;
    uint32_t qsa_prefill_workspace_sequences = 0;
    uint32_t qsa_cache_budget_layers = 0;

    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, ggml_backend_sched_t sched, ggml_backend_t backend_cpu);
        ggml_tensor * gather(ggml_tensor * rows, ggml_tensor * idxs) const;

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
        ggml_backend_sched_t sched;
        ggml_backend_t host_backend;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer
    const llama_kv_cache_context * get_idx() const;

    llama_memory_hybrid_idx::qsa_cache_view build_qsa_cache(ggml_context * ctx, ggml_backend_sched_t sched,
            ggml_backend_t backend_cpu, int32_t il, ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows,
            ggml_tensor * write_k, ggml_tensor * write_v, ggml_tensor * predecessor = nullptr) const;
    bool has_qsa_prefill_workspace() const;
    bool has_qsa_tail(int32_t il) const;
    ggml_tensor * build_qsa_tail_capture(ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            int32_t il, ggml_tensor * current_k, ggml_tensor * current_v, ggml_tensor * dependency) const;
    llama_memory_hybrid_idx::qsa_tail_maps build_qsa_tail_maps(ggml_context * ctx, ggml_backend_sched_t sched,
            ggml_backend_t backend_cpu, int32_t il, ggml_tensor * selected, ggml_tensor * written) const;
    ggml_tensor * get_qsa_tail_k(int32_t il) const;
    ggml_tensor * get_qsa_tail_v(int32_t il) const;
    llama_memory_hybrid_idx::qsa_cache_view build_qsa_prefill_workspace(ggml_context * ctx, ggml_backend_sched_t sched,
            ggml_backend_t backend_cpu, ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows,
            ggml_tensor * write_k, ggml_tensor * write_v) const;
    llama_memory_hybrid_idx::qsa_cache_view build_qsa_full_layer_upload(ggml_context * ctx, ggml_backend_sched_t sched,
            ggml_backend_t backend_cpu,
            ggml_tensor * k, ggml_tensor * v, ggml_tensor * write_k, ggml_tensor * write_v) const;

    void qsa_cache_mark_writes(const ggml_tensor * k_idxs, const ggml_tensor * v_idxs) const;
    void qsa_tail_prepare(const ggml_tensor * idxs, const llama_ubatch * ubatch) const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd, ggml_backend_sched_t sched, ggml_backend_t backend_cpu) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};
