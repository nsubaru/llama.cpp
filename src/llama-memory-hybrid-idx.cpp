#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-ext.h"
#include "llama-model.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>

struct llama_memory_hybrid_idx::qsa_cache_layer {
    static constexpr int64_t block_rows = 4;
    struct entry {
        uint32_t slot = UINT32_MAX;
        int32_t prev = -1;
        int32_t next = -1;
        uint64_t written = 0;
        uint64_t cached = 0;
    };

    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_backend_buffer_ptr staging;
    ggml_backend_buffer_ptr staging_next;
    ggml_backend_dev_t dev;
    ggml_backend_buffer_type_t buft;
    ggml_backend_buffer_type_t host_buft;
    ggml_tensor * k;
    ggml_tensor * v;
    size_t k_page_bytes;
    size_t v_page_bytes;
    size_t k_alloc_extra = 0;
    size_t v_alloc_extra = 0;
    size_t page_bytes;
    size_t capacity;
    size_t max_capacity;
    size_t max_host_blocks;
    size_t granularity;
    size_t v_offset;
    size_t stage_request;
    bool no_alloc;
    bool allow_full_union;
    bool stream_full_layer;
    bool adaptive_full_layer;
    bool async_full_layer;
    ggml_backend_t transfer_backend = nullptr;
    ggml_backend_event_t transfer_events[2] = { nullptr, nullptr };
    bool transfer_pending[2] = { false, false };
    uint64_t transfer_wait_us = 0;
    const void * source_k = nullptr;
    const void * source_v = nullptr;
    uint32_t next_slot = 0;
    std::vector<uint8_t> shadow;
    std::vector<uint8_t> initialized;
    std::vector<entry> entries;
    std::vector<uint32_t> selection_epochs;
    uint32_t selection_epoch = 0;
    int32_t lru_head = -1;
    int32_t lru_tail = -1;
    uint64_t calls = 0;
    uint64_t full_layer_calls = 0;
    uint64_t selected_union_calls = 0;
    double full_ns_per_byte = 0.0;
    double selected_ns_per_byte = 0.0;
    uint32_t full_cost_samples = 0;
    uint32_t selected_cost_samples = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t uploaded = 0;
    uint64_t transfer_calls = 0;
    uint64_t total_us = 0;
    uint64_t transfer_us = 0;
    uint64_t selection_ns = 0;
    uint64_t directory_ns = 0;
    uint64_t validation_ns = 0;
    uint64_t packing_ns = 0;
    uint64_t staging_ns = 0;
    uint64_t remapping_ns = 0;
    bool profile = getenv("LLAMA_QSA_CACHE_PROFILE") != nullptr;
    bool byte_validate = getenv("LLAMA_QSA_KV_CACHE_BYTE_VALIDATE") != nullptr;

    qsa_cache_layer(ggml_backend_dev_t dev, bool no_alloc, int64_t k_dim, int64_t v_dim,
            int64_t n_head, size_t budget, size_t max_budget, size_t host_rows,
            size_t stage_request = 1024*1024, bool allow_full_union = false, bool stream_full_layer = false,
            bool adaptive_full_layer = false) :
        dev(dev),
        buft(ggml_backend_dev_buffer_type(dev)),
        host_buft(ggml_backend_dev_host_buffer_type(dev)),
        k_page_bytes(ggml_row_size(GGML_TYPE_Q4_0, k_dim)*n_head*block_rows),
        v_page_bytes(ggml_row_size(GGML_TYPE_Q4_0, v_dim)*n_head*block_rows),
        page_bytes(k_page_bytes + v_page_bytes),
        capacity(budget/page_bytes),
        max_capacity(max_budget/page_bytes),
        max_host_blocks((host_rows + block_rows - 1)/block_rows),
        granularity(ggml_backend_buft_get_residency_granularity(buft)),
        v_offset(0),
        stage_request(stage_request),
        no_alloc(no_alloc),
        allow_full_union(allow_full_union),
        stream_full_layer(stream_full_layer),
        adaptive_full_layer(adaptive_full_layer),
        async_full_layer(allow_full_union && getenv("LLAMA_QSA_PREFILL_ASYNC") != nullptr) {
        if (!granularity || max_capacity == 0 || max_capacity < capacity || max_capacity > INT32_MAX/block_rows) {
            throw std::runtime_error("invalid QSA GPU KV cache capacity");
        }
        ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
        ctx.reset(ggml_init(params));
        if (!ctx) {
            throw std::runtime_error("failed to initialize QSA GPU KV cache metadata");
        }
        k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q4_0, k_dim, n_head, max_capacity*block_rows, 1);
        v = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q4_0, v_dim, n_head, max_capacity*block_rows, 1);
        k_alloc_extra = ggml_backend_buft_get_alloc_size(buft, k) - ggml_nbytes(k);
        v_alloc_extra = ggml_backend_buft_get_alloc_size(buft, v) - ggml_nbytes(v);
        v_offset = GGML_PAD(max_capacity*k_page_bytes + k_alloc_extra, granularity);
        ggml_set_name(k, "qsa_resident_k");
        ggml_set_name(v, "qsa_resident_v");
        if (no_alloc) {
            buffer.reset(ggml_backend_buft_alloc_buffer(buft, 0));
            k->buffer = buffer.get();
            v->buffer = buffer.get();
        } else {
            const size_t reserved = v_offset + GGML_PAD(max_capacity*v_page_bytes + v_alloc_extra, granularity);
            buffer.reset(ggml_backend_buft_reserve_buffer(buft, reserved));
            if (!buffer || !commit_residency(capacity) ||
                    ggml_backend_tensor_alloc(buffer.get(), k, ggml_backend_buffer_get_base(buffer.get())) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(buffer.get(), v, (char *) ggml_backend_buffer_get_base(buffer.get()) + v_offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("failed to commit QSA GPU KV cache backing");
            }
            if (byte_validate) shadow.resize(capacity*page_bytes);
            entries.resize(max_host_blocks);
            selection_epochs.resize(max_host_blocks);
            initialized.resize(capacity);
            if (capacity != 0 && !allocate_transfer_buffers()) {
                throw std::runtime_error("QSA GPU KV cache needs owned pinned transfer buffers and events");
            }
        }
        if (!buffer) {
            throw std::runtime_error("failed to allocate QSA GPU KV cache");
        }
    }

    void release_transfer_buffers() {
        for (int slot = 0; slot < 2; ++slot) {
            if (transfer_pending[slot]) ggml_backend_event_synchronize(transfer_events[slot]);
            transfer_pending[slot] = false;
            if (transfer_events[slot]) ggml_backend_event_free(transfer_events[slot]);
            transfer_events[slot] = nullptr;
        }
        staging_next.reset();
        staging.reset();
        transfer_backend = nullptr;
    }

    bool allocate_transfer_buffers() {
        if (no_alloc || staging) return true;
        staging.reset(host_buft ? ggml_backend_buft_alloc_buffer(host_buft, std::max(page_bytes, stage_request)) : nullptr);
        if (!staging || !ggml_backend_buffer_is_host(staging.get())) {
            release_transfer_buffers();
            return false;
        }
        if (async_full_layer) {
            staging_next.reset(ggml_backend_buft_alloc_buffer(host_buft, std::max(page_bytes, stage_request)));
            if (!staging_next || !ggml_backend_buffer_is_host(staging_next.get())) {
                release_transfer_buffers();
                return false;
            }
            transfer_events[0] = ggml_backend_event_new(dev);
            transfer_events[1] = ggml_backend_event_new(dev);
            if (!transfer_events[0] || !transfer_events[1]) {
                release_transfer_buffers();
                return false;
            }
        }
        return true;
    }

    void mark_written(const ggml_tensor * idxs) {
        if (no_alloc || byte_validate || !idxs || !idxs->data) return;
        GGML_ASSERT(idxs->type == GGML_TYPE_I64);
        const auto * rows = static_cast<const int64_t *>(idxs->data);
        for (int64_t i = 0; i < ggml_nelements(idxs); ++i) {
            GGML_ASSERT(rows[i] >= 0 && rows[i] <= INT32_MAX*block_rows);
            const size_t block = rows[i]/block_rows;
            GGML_ASSERT(block < entries.size());
            ++entries[block].written;
        }
    }

    void remove(int32_t block) {
        auto & item = entries[block];
        if (item.prev >= 0) entries[item.prev].next = item.next;
        else lru_head = item.next;
        if (item.next >= 0) entries[item.next].prev = item.prev;
        else lru_tail = item.prev;
        item.slot = UINT32_MAX;
        item.prev = -1;
        item.next = -1;
    }

    void append(int32_t block, uint32_t slot) {
        auto & item = entries[block];
        item.slot = slot;
        item.prev = lru_tail;
        item.next = -1;
        if (lru_tail >= 0) entries[lru_tail].next = block;
        else lru_head = block;
        lru_tail = block;
    }

    void touch(int32_t block) {
        if (lru_tail == block) return;
        const uint32_t slot = entries[block].slot;
        remove(block);
        append(block, slot);
    }

    void invalidate(bool force = false) {
        if (byte_validate && !force) return;
        while (lru_head >= 0) remove(lru_head);
        next_slot = 0;
        std::fill(initialized.begin(), initialized.end(), 0);
    }

    std::vector<ggml_backend_buffer_range> resident_ranges(size_t blocks) const {
        std::vector<ggml_backend_buffer_range> ranges;
        if (blocks) {
            const size_t k_bytes = GGML_PAD(blocks*k_page_bytes + k_alloc_extra, granularity);
            const size_t v_bytes = GGML_PAD(blocks*v_page_bytes + v_alloc_extra, granularity);
            ranges.reserve((k_bytes + v_bytes)/granularity);
            for (size_t offset = 0; offset < k_bytes; offset += granularity) {
                ranges.push_back({ offset, granularity });
            }
            for (size_t offset = 0; offset < v_bytes; offset += granularity) {
                ranges.push_back({ v_offset + offset, granularity });
            }
        }
        return ranges;
    }

    size_t planned_bytes(size_t blocks) const {
        size_t bytes = 0;
        for (const auto & range : resident_ranges(blocks)) {
            bytes += range.size;
        }
        return bytes;
    }

    bool commit_residency(size_t blocks) {
        const auto ranges = resident_ranges(blocks);
        return ggml_backend_buffer_set_resident_ranges(buffer.get(), ranges.data(), ranges.size());
    }

    bool resize(size_t blocks) {
        if (blocks > max_capacity) {
            return false;
        }
        if (blocks == capacity) {
            return true;
        }
        full_cost_samples = selected_cost_samples = 0;
        full_ns_per_byte = selected_ns_per_byte = 0.0;
        if (no_alloc) {
            capacity = blocks;
            return true;
        }
        const bool reactivating = capacity == 0 && blocks != 0;
        if (blocks > capacity) {
            if (byte_validate) shadow.resize(blocks*page_bytes);
            initialized.resize(blocks);
        }
        if (reactivating && !allocate_transfer_buffers()) {
            if (byte_validate) shadow.resize(capacity*page_bytes);
            initialized.resize(capacity);
            return false;
        }
        if (blocks == 0) release_transfer_buffers();
        if (!commit_residency(blocks)) {
            if (byte_validate) shadow.resize(capacity*page_bytes);
            initialized.resize(capacity);
            if (reactivating) release_transfer_buffers();
            if (blocks == 0 && !allocate_transfer_buffers()) {
                throw std::runtime_error("failed to restore QSA pinned staging after residency rollback");
            }
            return false;
        }
        if (blocks < capacity) {
            for (int32_t block = lru_head; block >= 0;) {
                const int32_t next = entries[block].next;
                if (entries[block].slot >= blocks) {
                    remove(block);
                    ++evictions;
                }
                block = next;
            }
            if (byte_validate) shadow.resize(blocks*page_bytes);
            initialized.resize(blocks);
            next_slot = std::min(next_slot, (uint32_t) blocks);
        }
        capacity = blocks;
        return true;
    }

    ~qsa_cache_layer() {
        release_transfer_buffers();
        if (calls != 0) {
            LLAMA_LOG_INFO("QSA KV cache: calls=%" PRIu64 " hits=%" PRIu64 " misses=%" PRIu64
                    " evictions=%" PRIu64 " uploaded=%" PRIu64 " transfers=%" PRIu64
                    " total_us=%" PRIu64 " transfer_us=%" PRIu64 " full=%" PRIu64
                    " selected=%" PRIu64 " wait_us=%" PRIu64 " capacity=%zu blocks\r\n",
                    calls, hits, misses, evictions, uploaded, transfer_calls, total_us, transfer_us,
                    full_layer_calls, selected_union_calls, transfer_wait_us, capacity);
            if (adaptive_full_layer) {
                LLAMA_LOG_INFO("QSA delivery model: full_samples=%u selected_samples=%u full_ns_per_byte=%.4f"
                        " selected_ns_per_byte=%.4f async=%d\n", full_cost_samples, selected_cost_samples,
                        full_ns_per_byte, selected_ns_per_byte, async_full_layer);
            }
        }
    }

    void set_transfer_backend(ggml_backend_sched_t sched) {
        if (!async_full_layer) return;
        transfer_backend = nullptr;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t candidate = ggml_backend_sched_get_backend(sched, i);
            if (ggml_backend_get_device(candidate) == dev) {
                transfer_backend = candidate;
                break;
            }
        }
        GGML_ASSERT(transfer_backend != nullptr);
    }

    void upload_full(const ggml_tensor * host_k, const ggml_tensor * host_v) {
        GGML_ASSERT(host_k->ne[2] <= k->ne[2] && host_v->ne[2] <= v->ne[2]);
        GGML_ASSERT(ggml_is_contiguous(host_k) && ggml_is_contiguous(host_v));
        using clock = std::chrono::steady_clock;
        const auto started = clock::now();
        const size_t stage_capacity = ggml_backend_buffer_get_size(staging.get());
        size_t chunk = 0;
        for (const auto & side : { std::pair{host_k, k}, std::pair{host_v, v} }) {
            const size_t bytes = ggml_nbytes(side.first);
            const auto * source = static_cast<const uint8_t *>(side.first->data);
            for (size_t offset = 0; offset < bytes; offset += stage_capacity) {
                const size_t size = std::min(stage_capacity, bytes - offset);
                const int slot = async_full_layer ? int(chunk++ % 2) : 0;
                if (transfer_pending[slot]) {
                    const auto wait_started = clock::now();
                    ggml_backend_event_synchronize(transfer_events[slot]);
                    transfer_wait_us += std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - wait_started).count();
                    transfer_pending[slot] = false;
                }
                auto * stage = static_cast<uint8_t *>(ggml_backend_buffer_get_base(slot ? staging_next.get() : staging.get()));
                const auto packing_started = profile ? clock::now() : clock::time_point{};
                std::memcpy(stage, source + offset, size);
                if (profile) packing_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - packing_started).count();
                const auto transfer_started = clock::now();
                if (async_full_layer) {
                    ggml_backend_tensor_set_async(transfer_backend, side.second, stage, offset, size);
                    ggml_backend_event_record(transfer_events[slot], transfer_backend);
                    transfer_pending[slot] = true;
                } else {
                    ggml_backend_tensor_set(side.second, stage, offset, size);
                }
                transfer_us += std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - transfer_started).count();
                ++transfer_calls;
                uploaded += size;
            }
        }
        ++calls;
        ++full_layer_calls;
        const auto elapsed = clock::now() - started;
        total_us += std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
        if (adaptive_full_layer && !async_full_layer) {
            const double sample = double(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count())/
                    double(ggml_nbytes(host_k) + ggml_nbytes(host_v));
            full_ns_per_byte = full_cost_samples ? 0.75*full_ns_per_byte + 0.25*sample : sample;
            ++full_cost_samples;
        }
    }

    static void upload_full_node(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) return;
        auto & cache = *static_cast<qsa_cache_layer *>(userdata);
        cache.upload_full(dst->src[0], dst->src[1]);
        *static_cast<float *>(dst->data) = 0.0f;
    }

    static void remap(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) {
            return;
        }
        auto & cache = *static_cast<qsa_cache_layer *>(userdata);
        const auto started = std::chrono::steady_clock::now();
        using clock = std::chrono::steady_clock;
        auto elapsed_ns = [](clock::time_point start) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - start).count();
        };
        const ggml_tensor * rows = dst->src[0];
        const ggml_tensor * host_k = dst->src[1];
        const ggml_tensor * host_v = dst->src[2];
        if (host_k->data != cache.source_k || host_v->data != cache.source_v) {
            cache.invalidate(true);
            cache.source_k = host_k->data;
            cache.source_v = host_v->data;
        }
        GGML_ASSERT(rows->type == GGML_TYPE_I32 && host_k->type == GGML_TYPE_Q4_0 && host_v->type == GGML_TYPE_Q4_0);
        GGML_ASSERT(host_k->ne[3] == 1 && host_v->ne[3] == 1 && host_k->ne[2] == host_v->ne[2]);
        GGML_ASSERT(host_k->ne[0] == cache.k->ne[0] && host_k->ne[1] == cache.k->ne[1]);
        GGML_ASSERT(host_v->ne[0] == cache.v->ne[0] && host_v->ne[1] == cache.v->ne[1]);
        const size_t count = ggml_nelements(rows);
        const auto * src_rows = static_cast<const int32_t *>(rows->data);
        auto * dst_rows = static_cast<int32_t *>(dst->data);
        if (cache.stream_full_layer) {
            const auto remapping_started = cache.profile ? clock::now() : clock::time_point{};
            std::memcpy(dst_rows, src_rows, count*sizeof(int32_t));
            if (cache.profile) cache.remapping_ns += elapsed_ns(remapping_started);
            cache.upload_full(host_k, host_v);
            return;
        }
        std::vector<int32_t> selected;
        selected.reserve(count);
        if (++cache.selection_epoch == 0) {
            std::fill(cache.selection_epochs.begin(), cache.selection_epochs.end(), 0);
            cache.selection_epoch = 1;
        }
        const auto selection_started = cache.profile ? clock::now() : clock::time_point{};
        for (size_t i = 0; i < count; ++i) {
            GGML_ASSERT(src_rows[i] >= 0 && src_rows[i] < host_k->ne[2]);
            const int32_t block = src_rows[i]/block_rows;
            GGML_ASSERT(size_t(block) < cache.selection_epochs.size());
            if (cache.selection_epochs[block] != cache.selection_epoch) {
                cache.selection_epochs[block] = cache.selection_epoch;
                selected.push_back(block);
            }
        }
        if (cache.profile) cache.selection_ns += elapsed_ns(selection_started);
        const size_t full_bytes = ggml_nbytes(host_k) + ggml_nbytes(host_v);
        const size_t selected_bytes = selected.size()*cache.page_bytes;
        const auto delivery_started = clock::now();
        // Explore both blocking paths, then use their observed callback costs. Async delivery keeps the calibrated fallback.
        const bool measured_choice = !cache.async_full_layer && cache.full_cost_samples >= 2 && cache.selected_cost_samples >= 2;
        const bool explore_selected = !cache.async_full_layer && cache.full_cost_samples >= 2 && cache.selected_cost_samples < 2;
        const bool prefer_full = measured_choice ? double(full_bytes)*cache.full_ns_per_byte <=
                double(selected_bytes)*cache.selected_ns_per_byte : !explore_selected && full_bytes <= 7*selected_bytes;
        if (cache.adaptive_full_layer && prefer_full) {
            cache.invalidate(true);
            const auto remapping_started = cache.profile ? clock::now() : clock::time_point{};
            std::memcpy(dst_rows, src_rows, count*sizeof(int32_t));
            if (cache.profile) cache.remapping_ns += elapsed_ns(remapping_started);
            cache.upload_full(host_k, host_v);
            return;
        }
        GGML_ASSERT(selected.size() <= cache.capacity);

        std::vector<ggml_tensor *> targets;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        size_t staged = 0;
        auto * stage = static_cast<uint8_t *>(ggml_backend_buffer_get_base(cache.staging.get()));
        const size_t stage_capacity = ggml_backend_buffer_get_size(cache.staging.get());
        auto flush = [&] {
            if (!targets.empty()) {
                const auto transfer_started = std::chrono::steady_clock::now();
                ggml_backend_tensor_set_n(targets.data(), stage, offsets.data(), sizes.data(), data_offsets.data(), targets.size());
                cache.transfer_us += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - transfer_started).count();
                ++cache.transfer_calls;
                targets.clear();
                offsets.clear();
                sizes.clear();
                data_offsets.clear();
                staged = 0;
            }
        };
        for (int32_t block : selected) {
            const auto lookup_started = cache.profile ? clock::now() : clock::time_point{};
            GGML_ASSERT(size_t(block) < cache.entries.size());
            auto & item = cache.entries[block];
            if (cache.profile) cache.directory_ns += elapsed_ns(lookup_started);
            const bool contiguous = host_k->nb[2] == cache.k_page_bytes/block_rows &&
                    host_v->nb[2] == cache.v_page_bytes/block_rows;
            const bool complete = int64_t(block)*block_rows + block_rows <= host_k->ne[2];
            const auto * source_k = static_cast<const uint8_t *>(host_k->data) + size_t(block)*block_rows*host_k->nb[2];
            const auto * source_v = static_cast<const uint8_t *>(host_v->data) + size_t(block)*block_rows*host_v->nb[2];
            if (item.slot != UINT32_MAX && cache.initialized[item.slot] &&
                    (!cache.byte_validate || (contiguous && complete))) {
                const auto validation_started = cache.profile ? clock::now() : clock::time_point{};
                bool valid = item.cached == item.written;
                if (cache.byte_validate) {
                    const auto * old = cache.shadow.data() + item.slot*cache.page_bytes;
                    valid = std::memcmp(source_k, old, cache.k_page_bytes) == 0 &&
                            std::memcmp(source_v, old + cache.k_page_bytes, cache.v_page_bytes) == 0;
                }
                if (cache.profile) cache.validation_ns += elapsed_ns(validation_started);
                if (valid) {
                    const auto maintenance_started = cache.profile ? clock::now() : clock::time_point{};
                    cache.touch(block);
                    if (cache.profile) cache.directory_ns += elapsed_ns(maintenance_started);
                    ++cache.hits;
                    continue;
                }
            }
            if (staged + cache.page_bytes > stage_capacity) {
                flush();
            }
            const auto packing_started = cache.profile ? clock::now() : clock::time_point{};
            GGML_ASSERT(cache.page_bytes <= stage_capacity);
            uint8_t * page = stage + staged;
            std::memset(page, 0, cache.page_bytes);
            if (contiguous && complete) {
                std::memcpy(page, source_k, cache.k_page_bytes);
                std::memcpy(page + cache.k_page_bytes, source_v, cache.v_page_bytes);
            } else {
                for (int64_t row = 0; row < block_rows && block*block_rows + row < host_k->ne[2]; ++row) {
                    const int64_t source_row = block*block_rows + row;
                    std::memcpy(page + row*cache.k_page_bytes/block_rows,
                            static_cast<const uint8_t *>(host_k->data) + source_row*host_k->nb[2], cache.k_page_bytes/block_rows);
                    std::memcpy(page + cache.k_page_bytes + row*cache.v_page_bytes/block_rows,
                            static_cast<const uint8_t *>(host_v->data) + source_row*host_v->nb[2], cache.v_page_bytes/block_rows);
                }
            }
            if (cache.profile) cache.packing_ns += elapsed_ns(packing_started);
            const auto maintenance_started = cache.profile ? clock::now() : clock::time_point{};
            if (item.slot == UINT32_MAX) {
                uint32_t slot;
                if (cache.next_slot < cache.capacity) {
                    slot = cache.next_slot++;
                } else {
                    int32_t victim = cache.lru_head;
                    while (victim >= 0 && cache.selection_epochs[victim] == cache.selection_epoch) {
                        victim = cache.entries[victim].next;
                    }
                    GGML_ASSERT(victim >= 0);
                    slot = cache.entries[victim].slot;
                    cache.remove(victim);
                    ++cache.evictions;
                }
                cache.append(block, slot);
                cache.initialized[slot] = 0;
            } else {
                cache.touch(block);
            }
            if (cache.profile) cache.directory_ns += elapsed_ns(maintenance_started);
            const size_t slot = item.slot;
            item.cached = item.written;
            ++cache.misses;
            const auto staging_started = cache.profile ? clock::now() : clock::time_point{};
            if (cache.byte_validate) std::memcpy(cache.shadow.data() + slot*cache.page_bytes, page, cache.page_bytes);
            cache.initialized[slot] = 1;
            targets.push_back(cache.k);
            offsets.push_back(slot*cache.k_page_bytes);
            sizes.push_back(cache.k_page_bytes);
            data_offsets.push_back(staged);
            targets.push_back(cache.v);
            offsets.push_back(slot*cache.v_page_bytes);
            sizes.push_back(cache.v_page_bytes);
            data_offsets.push_back(staged + cache.k_page_bytes);
            staged += cache.page_bytes;
            cache.uploaded += cache.page_bytes;
            if (cache.profile) cache.staging_ns += elapsed_ns(staging_started);
        }
        flush();
        const auto remapping_started = cache.profile ? clock::now() : clock::time_point{};
        for (size_t i = 0; i < count; ++i) {
            const auto & item = cache.entries[src_rows[i]/block_rows];
            GGML_ASSERT(item.slot != UINT32_MAX);
            dst_rows[i] = item.slot*block_rows + src_rows[i]%block_rows;
        }
        if (cache.profile) cache.remapping_ns += elapsed_ns(remapping_started);
        ++cache.calls;
        ++cache.selected_union_calls;
        if (cache.adaptive_full_layer && !cache.async_full_layer && selected_bytes > 0) {
            const double sample = double(std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - delivery_started).count())/
                    double(selected_bytes);
            cache.selected_ns_per_byte = cache.selected_cost_samples ? 0.75*cache.selected_ns_per_byte + 0.25*sample : sample;
            ++cache.selected_cost_samples;
        }
        cache.total_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - started).count();
    }

    qsa_cache_view build(ggml_context * graph, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            ggml_tensor * host_k, ggml_tensor * host_v, ggml_tensor * rows,
            ggml_tensor * write_k, ggml_tensor * write_v, ggml_tensor * predecessor) {
        if ((!allow_full_union && rows->ne[0]*rows->ne[1] > int64_t(capacity*block_rows)) ||
                host_k->ne[3] != 1 || host_v->ne[3] != 1) {
            return {};
        }
        set_transfer_backend(sched);
        ggml_tensor * args[] = { rows, host_k, host_v, write_k, write_v, predecessor };
        ggml_tensor * mapped = ggml_custom_4d(graph, GGML_TYPE_I32, rows->ne[0], rows->ne[1], 1, 1,
                args, predecessor ? 6 : 5, remap, 1, this);
        ggml_backend_sched_set_tensor_backend(sched, mapped, backend_cpu);
        return { k, v, mapped };
    }

    ggml_tensor * build_full_node(ggml_context * graph, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
            ggml_tensor * host_k, ggml_tensor * host_v, ggml_tensor * write_k, ggml_tensor * write_v) {
        set_transfer_backend(sched);
        ggml_tensor * args[] = { host_k, host_v, write_k, write_v };
        ggml_tensor * node = ggml_custom_4d(graph, GGML_TYPE_F32, 1, 1, 1, 1, args, 4, upload_full_node, 1, this);
        ggml_backend_sched_set_tensor_backend(sched, node, backend_cpu);
        return node;
    }

    size_t gpu_bytes() const {
        return no_alloc ? planned_bytes(capacity) : ggml_backend_buffer_get_resident_size(buffer.get());
    }

    size_t shadow_bytes() const {
        return byte_validate ? (no_alloc ? capacity*page_bytes : shadow.size()) : 0;
    }

    size_t directory_bytes() const {
        return no_alloc ? max_host_blocks*(sizeof(entry) + sizeof(uint32_t)) :
                entries.size()*sizeof(entry) + selection_epochs.size()*sizeof(uint32_t);
    }

    size_t staging_bytes() const {
        if (no_alloc) return planned_staging_bytes(capacity);
        if (!staging) return 0;
        return ggml_backend_buffer_get_size(staging.get()) +
                (staging_next ? ggml_backend_buffer_get_size(staging_next.get()) : 0);
    }

    size_t planned_staging_bytes(size_t blocks) const {
        return blocks ? std::max(page_bytes, stage_request)*(async_full_layer ? 2 : 1) : 0;
    }
};

// A writable row is keyed by its physical attention cell. The sparse directory is deliberately
// proportional to the admitted tail, not to the maximum context length.
struct llama_memory_hybrid_idx::qsa_tail_layer {
    enum class row_state : uint8_t { empty, reserved, speculative, committed };

    struct row {
        int64_t cell = -1;
        llama_pos pos = -1;
        uint64_t generation = 0;
        std::bitset<LLAMA_MAX_SEQ> sequences;
        row_state state = row_state::empty;
    };

    ggml_context_ptr ctx;
    ggml_context_ptr view_ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_backend_buffer_ptr staging;
    ggml_backend_dev_t dev;
    ggml_backend_buffer_type_t buft;
    ggml_backend_buffer_type_t host_buft;
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_tensor * host_k = nullptr;
    ggml_tensor * host_v = nullptr;
    ggml_tensor * current_k = nullptr;
    ggml_tensor * current_v = nullptr;
    ggml_backend_t backend = nullptr;
    size_t k_row_bytes;
    size_t v_row_bytes;
    size_t k_alloc_extra;
    size_t v_alloc_extra;
    size_t granularity;
    size_t v_offset;
    size_t capacity = 0;
    size_t max_capacity;
    bool no_alloc;
    uint64_t next_generation = 1;
    std::unique_ptr<row[]> slots;
    std::unique_ptr<std::pair<int64_t, uint32_t>[]> directory;
    size_t directory_count = 0;
    std::vector<uint32_t> pending_slots;
    std::vector<std::bitset<LLAMA_MAX_SEQ>> query_sequences;

    qsa_tail_layer(ggml_backend_dev_t dev, bool no_alloc, int64_t k_dim, int64_t v_dim,
            int64_t n_head, uint32_t max_tokens) :
        dev(dev),
        buft(ggml_backend_dev_buffer_type(dev)),
        host_buft(ggml_backend_dev_host_buffer_type(dev)),
        k_row_bytes(ggml_row_size(GGML_TYPE_Q4_0, k_dim)*n_head),
        v_row_bytes(ggml_row_size(GGML_TYPE_Q4_0, v_dim)*n_head),
        k_alloc_extra(0),
        v_alloc_extra(0),
        granularity(ggml_backend_buft_get_residency_granularity(buft)),
        v_offset(0),
        max_capacity(max_tokens),
        no_alloc(no_alloc) {
        if (!granularity || !max_capacity || max_capacity > INT32_MAX) {
            throw std::runtime_error("invalid QSA GPU writable-tail capacity");
        }
        ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
        ctx.reset(ggml_init(params));
        if (!ctx) {
            throw std::runtime_error("failed to initialize QSA GPU writable-tail metadata");
        }
        k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q4_0, k_dim, n_head, max_capacity, 1);
        v = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q4_0, v_dim, n_head, max_capacity, 1);
        k_alloc_extra = ggml_backend_buft_get_alloc_size(buft, k) - ggml_nbytes(k);
        v_alloc_extra = ggml_backend_buft_get_alloc_size(buft, v) - ggml_nbytes(v);
        v_offset = GGML_PAD(max_capacity*k_row_bytes + k_alloc_extra, granularity);
        ggml_set_name(k, "qsa_writable_tail_k");
        ggml_set_name(v, "qsa_writable_tail_v");
        if (no_alloc) {
            buffer.reset(ggml_backend_buft_alloc_buffer(buft, 0));
            k->buffer = buffer.get();
            v->buffer = buffer.get();
        } else {
            const size_t reserved = v_offset + GGML_PAD(max_capacity*v_row_bytes + v_alloc_extra, granularity);
            buffer.reset(ggml_backend_buft_reserve_buffer(buft, reserved));
        }
        if (!buffer || (!no_alloc && (
                ggml_backend_tensor_alloc(buffer.get(), k, ggml_backend_buffer_get_base(buffer.get())) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(buffer.get(), v, (char *) ggml_backend_buffer_get_base(buffer.get()) + v_offset) != GGML_STATUS_SUCCESS))) {
            throw std::runtime_error("failed to reserve QSA GPU writable-tail backing");
        }
    }

    std::vector<ggml_backend_buffer_range> resident_ranges(size_t tokens) const {
        std::vector<ggml_backend_buffer_range> ranges;
        if (tokens) {
            const size_t k_bytes = GGML_PAD(tokens*k_row_bytes + k_alloc_extra, granularity);
            const size_t v_bytes = GGML_PAD(tokens*v_row_bytes + v_alloc_extra, granularity);
            ranges.reserve((k_bytes + v_bytes)/granularity);
            for (size_t offset = 0; offset < k_bytes; offset += granularity) {
                ranges.push_back({ offset, granularity });
            }
            for (size_t offset = 0; offset < v_bytes; offset += granularity) {
                ranges.push_back({ v_offset + offset, granularity });
            }
        }
        return ranges;
    }

    size_t planned_gpu_bytes(size_t tokens) const {
        const auto ranges = resident_ranges(tokens);
        return ranges.size()*granularity;
    }

    size_t planned_pinned_bytes(size_t tokens) const {
        return tokens ? std::max<size_t>(64*1024, 256*(k_row_bytes + v_row_bytes)) : 0;
    }

    size_t gpu_bytes() const {
        return no_alloc ? planned_gpu_bytes(capacity) : ggml_backend_buffer_get_resident_size(buffer.get());
    }

    size_t pinned_bytes() const {
        return no_alloc ? planned_pinned_bytes(capacity) : staging ? ggml_backend_buffer_get_size(staging.get()) : 0;
    }

    size_t metadata_bytes() const {
        return planned_metadata_bytes(capacity);
    }

    size_t planned_metadata_bytes(size_t tokens) const {
        return tokens ? tokens*(sizeof(row) + sizeof(std::pair<int64_t, uint32_t>)) +
                64*ggml_tensor_overhead() + 8*(sizeof(uint32_t) + sizeof(std::bitset<LLAMA_MAX_SEQ>)) : 0;
    }

    int32_t find(int64_t cell) const {
        if (!directory_count) return -1;
        const auto * first = directory.get();
        const auto * last = first + directory_count;
        const auto * item = std::lower_bound(first, last, cell, [](const auto & entry, int64_t key) {
            return entry.first < key;
        });
        return item != last && item->first == cell ? int32_t(item->second) : -1;
    }

    void erase(uint32_t slot) {
        const int64_t cell = slots[slot].cell;
        for (size_t i = 0; i < directory_count; ++i) {
            if (directory[i].first == cell) {
                std::move(directory.get() + i + 1, directory.get() + directory_count, directory.get() + i);
                --directory_count;
                break;
            }
        }
        slots[slot] = row{};
    }

    void publish(uint32_t slot) {
        const auto & entry = slots[slot];
        if (entry.state != row_state::committed) {
            throw std::runtime_error("cannot publish an uncommitted QSA writable-tail row");
        }
        GGML_ASSERT(staging && host_k && host_v && host_k->data && host_v->data);
        GGML_ASSERT(host_k->type == GGML_TYPE_Q4_0 && host_v->type == GGML_TYPE_Q4_0);
        const uint64_t cell = uint64_t(entry.cell);
        GGML_ASSERT(cell < uint64_t(ggml_nrows(host_k)) && cell < uint64_t(ggml_nrows(host_v)));
        GGML_ASSERT(k_row_bytes == ggml_row_size(host_k->type, host_k->ne[0]));
        GGML_ASSERT(v_row_bytes == ggml_row_size(host_v->type, host_v->ne[0]));
        auto * bytes = static_cast<uint8_t *>(ggml_backend_buffer_get_base(staging.get()));
        ggml_backend_tensor_get(k, bytes, slot*k_row_bytes, k_row_bytes);
        ggml_backend_tensor_get(v, bytes + k_row_bytes, slot*v_row_bytes, v_row_bytes);
        const auto row_offset = [cell](const ggml_tensor * tensor) {
            const uint64_t i1 = cell % tensor->ne[1];
            const uint64_t i2 = cell / tensor->ne[1] % tensor->ne[2];
            const uint64_t i3 = cell / (tensor->ne[1]*tensor->ne[2]);
            return i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
        };
        auto * dst_k = static_cast<uint8_t *>(host_k->data) + row_offset(host_k);
        auto * dst_v = static_cast<uint8_t *>(host_v->data) + row_offset(host_v);
        std::memcpy(dst_k, bytes, k_row_bytes);
        std::memcpy(dst_v, bytes + k_row_bytes, v_row_bytes);
    }

    void prepare(const ggml_tensor * idxs, const llama_ubatch * ubatch) {
        if (!capacity) return;
        query_sequences.resize(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            query_sequences[i].reset();
            for (int32_t owner = 0; owner < ubatch->n_seq_id[i]; ++owner) {
                GGML_ASSERT(ubatch->seq_id[i][owner] >= 0 && ubatch->seq_id[i][owner] < LLAMA_MAX_SEQ);
                query_sequences[i].set(ubatch->seq_id[i][owner]);
            }
        }
        for (uint32_t slot : pending_slots) {
            if (slots[slot].state == row_state::reserved) erase(slot);
        }
        pending_slots.clear();
        GGML_ASSERT(idxs && idxs->type == GGML_TYPE_I64 && idxs->data);
        GGML_ASSERT(ggml_nelements(idxs) == ubatch->n_tokens && ubatch->n_tokens <= 8);
        const auto * cells = static_cast<const int64_t *>(idxs->data);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const int32_t old = find(cells[i]);
            if (old >= 0) erase(uint32_t(old));
            size_t slot = 0;
            while (slot < capacity && slots[slot].state != row_state::empty) ++slot;
            if (slot == capacity) {
                uint64_t oldest = UINT64_MAX;
                for (size_t candidate = 0; candidate < capacity; ++candidate) {
                    if (slots[candidate].state == row_state::committed && slots[candidate].generation < oldest) {
                        oldest = slots[candidate].generation;
                        slot = candidate;
                    }
                }
                if (slot == capacity) throw std::runtime_error("QSA writable tail has no evictable committed row");
                publish(uint32_t(slot));
                erase(uint32_t(slot));
            }
            row next;
            next.cell = cells[i];
            next.pos = ubatch->pos[i];
            next.generation = next_generation++;
            next.state = row_state::reserved;
            next.sequences = query_sequences[i];
            slots[slot] = next;
            size_t at = 0;
            while (at < directory_count && directory[at].first < cells[i]) ++at;
            std::move_backward(directory.get() + at, directory.get() + directory_count, directory.get() + directory_count + 1);
            directory[at] = { cells[i], uint32_t(slot) };
            ++directory_count;
            pending_slots.push_back(uint32_t(slot));
        }
    }

    void capture() {
        if (!capacity || pending_slots.empty()) return;
        GGML_ASSERT(current_k && current_v && current_k->buffer && current_v->buffer);
        GGML_ASSERT(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(current_k->buffer)) == dev);
        GGML_ASSERT(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(current_v->buffer)) == dev);
        GGML_ASSERT(backend && current_k->type == GGML_TYPE_Q4_0 && current_v->type == GGML_TYPE_Q4_0);
        GGML_ASSERT(current_k->ne[2] == int64_t(pending_slots.size()) && current_v->ne[2] == current_k->ne[2]);
        ggml_reset(view_ctx.get());
        std::vector<const ggml_tensor *> sources;
        std::vector<ggml_tensor *> destinations;
        sources.reserve(2*pending_slots.size());
        destinations.reserve(2*pending_slots.size());
        for (size_t i = 0; i < pending_slots.size(); ++i) {
            auto * src_k = ggml_view_1d(view_ctx.get(), const_cast<ggml_tensor *>(current_k), current_k->ne[0]*current_k->ne[1], i*current_k->nb[2]);
            auto * dst_k = ggml_view_1d(view_ctx.get(), k, k->ne[0]*k->ne[1], pending_slots[i]*k->nb[2]);
            auto * src_v = ggml_view_1d(view_ctx.get(), const_cast<ggml_tensor *>(current_v), current_v->ne[0]*current_v->ne[1], i*current_v->nb[2]);
            auto * dst_v = ggml_view_1d(view_ctx.get(), v, v->ne[0]*v->ne[1], pending_slots[i]*v->nb[2]);
            ggml_backend_view_init(src_k);
            ggml_backend_view_init(dst_k);
            ggml_backend_view_init(src_v);
            ggml_backend_view_init(dst_v);
            sources.push_back(src_k);
            destinations.push_back(dst_k);
            sources.push_back(src_v);
            destinations.push_back(dst_v);
        }
        ggml_backend_tensor_copy_n(sources.data(), destinations.data(), sources.size());
        ggml_backend_synchronize(backend);
        for (uint32_t slot : pending_slots) slots[slot].state = row_state::speculative;
        pending_slots.clear();
    }

    void abort_pending() {
        for (uint32_t slot : pending_slots) {
            if (slots[slot].state == row_state::reserved) erase(slot);
        }
        pending_slots.clear();
    }

    void commit(llama_seq_id seq_id, llama_pos keep) {
        for (size_t slot = 0; slot < capacity; ++slot) {
            auto & entry = slots[slot];
            if (entry.state != row_state::speculative || (seq_id >= 0 && !entry.sequences.test(seq_id))) continue;
            if (keep >= 0 && entry.pos >= keep) {
                erase(uint32_t(slot));
            } else {
                entry.state = row_state::committed;
                publish(uint32_t(slot));
            }
        }
    }

    void publish_all() {
        for (size_t slot = 0; slot < capacity; ++slot) {
            if (slots[slot].state == row_state::speculative || slots[slot].state == row_state::reserved) {
                throw std::runtime_error("QSA writable tail has uncommitted rows at snapshot boundary");
            }
            if (slots[slot].state == row_state::committed) publish(uint32_t(slot));
        }
    }

    void invalidate() {
        for (size_t slot = 0; slot < capacity; ++slot) slots[slot] = row{};
        directory_count = 0;
        pending_slots.clear();
    }

    void remove_sequence(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        for (size_t slot = 0; slot < capacity; ++slot) {
            auto & entry = slots[slot];
            if (entry.state == row_state::empty || entry.state == row_state::reserved) continue;
            if (seq_id >= 0 && !entry.sequences.test(seq_id)) continue;
            if (p0 >= 0 && entry.pos < p0) continue;
            if (p1 >= 0 && entry.pos >= p1) continue;
            if (seq_id < 0) entry.sequences.reset();
            else entry.sequences.reset(seq_id);
            if (entry.sequences.none()) erase(uint32_t(slot));
        }
    }

    static void map_node(ggml_tensor * dst, int ith, int nth, void * userdata) {
        GGML_UNUSED(nth);
        if (ith != 0) return;
        auto & tail = *static_cast<qsa_tail_layer *>(userdata);
        const auto * selected = dst->src[0];
        const auto * written = dst->src[1];
        GGML_ASSERT(selected->type == GGML_TYPE_I32 && written->type == GGML_TYPE_I64);
        GGML_ASSERT(selected->ne[1] == int64_t(tail.query_sequences.size()));
        const auto * source = static_cast<const int32_t *>(selected->data);
        const auto * current = static_cast<const int64_t *>(written->data);
        auto * mapped = static_cast<int32_t *>(dst->data);
        const int64_t count = ggml_nelements(selected);
        auto * slots = mapped + count;
        for (int64_t i = 0; i < count; ++i) {
            const size_t query = i/selected->ne[0];
            mapped[i] = int32_t(i);
            const int32_t slot = tail.find(source[i]);
            const bool hit = slot >= 0 && tail.slots[slot].state == row_state::committed &&
                    (tail.slots[slot].sequences & tail.query_sequences[query]).any();
            slots[i] = hit ? slot : 0;
            if (hit) mapped[i] = int32_t(count + i);
            for (int64_t j = 0; j < ggml_nelements(written); ++j) {
                if (source[i] == current[j] && (tail.query_sequences[query] & tail.query_sequences[j]).any()) {
                    mapped[i] = int32_t(2*count + j);
                    break;
                }
            }
        }
    }

    bool resize(size_t tokens) {
        if (tokens > max_capacity) return false;
        if (tokens == capacity) return true;
        for (size_t slot = tokens; slot < capacity; ++slot) {
            if (slots[slot].state == row_state::speculative || slots[slot].state == row_state::reserved) return false;
        }
        for (size_t slot = tokens; slot < capacity; ++slot) {
            if (slots[slot].state == row_state::committed) {
                publish(uint32_t(slot));
                erase(uint32_t(slot));
            }
        }
        std::unique_ptr<row[]> next_slots(tokens ? new row[tokens] : nullptr);
        std::unique_ptr<std::pair<int64_t, uint32_t>[]> next_directory(
                tokens ? new std::pair<int64_t, uint32_t>[tokens] : nullptr);
        ggml_context_ptr next_view_ctx;
        std::vector<uint32_t> next_pending;
        std::vector<std::bitset<LLAMA_MAX_SEQ>> next_queries;
        if (tokens && !view_ctx) {
            ggml_init_params view_params = { 64*ggml_tensor_overhead(), nullptr, true };
            next_view_ctx.reset(ggml_init(view_params));
            if (!next_view_ctx) return false;
            next_pending.reserve(8);
            next_queries.reserve(8);
        }
        for (size_t slot = 0; slot < std::min(tokens, capacity); ++slot) next_slots[slot] = slots[slot];
        size_t next_count = 0;
        for (size_t i = 0; i < directory_count; ++i) {
            if (directory[i].second < tokens) next_directory[next_count++] = directory[i];
        }
        ggml_backend_buffer_ptr next_staging;
        if (tokens && !staging && !no_alloc) {
            next_staging.reset(host_buft ? ggml_backend_buft_alloc_buffer(host_buft, planned_pinned_bytes(tokens)) : nullptr);
            if (!next_staging || !ggml_backend_buffer_is_host(next_staging.get())) return false;
        }
        const auto ranges = resident_ranges(tokens);
        if (!no_alloc && !ggml_backend_buffer_set_resident_ranges(buffer.get(), ranges.data(), ranges.size())) return false;
        if (next_staging) staging = std::move(next_staging);
        if (next_view_ctx) {
            view_ctx = std::move(next_view_ctx);
            pending_slots.swap(next_pending);
            query_sequences.swap(next_queries);
        }
        if (!tokens) {
            staging.reset();
            view_ctx.reset();
            std::vector<uint32_t>().swap(pending_slots);
            std::vector<std::bitset<LLAMA_MAX_SEQ>>().swap(query_sequences);
        }
        slots = std::move(next_slots);
        directory = std::move(next_directory);
        directory_count = next_count;
        capacity = tokens;
        return true;
    }
};

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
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
    const layer_filter_cb & filter_idx, const llama_memory_params & allocation,
    std::optional<bool> offload_attn, std::optional<bool> offload_recr, std::optional<bool> offload_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, allocation, offload_attn, offload_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\r\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload_idx.value_or(offload), unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", allocation);
    }()) {
    const char * budget_text = getenv("LLAMA_QSA_KV_CACHE_MIB");
    const long budget_mib = allocation.qsa_kv_cache_max_mib ? 0 : budget_text ? strtol(budget_text, nullptr, 10) : 0;
    const char * max_text = getenv("LLAMA_QSA_KV_CACHE_MAX_MIB");
    const long max_mib = allocation.qsa_kv_cache_max_mib ? allocation.qsa_kv_cache_max_mib :
            max_text ? strtol(max_text, nullptr, 10) : budget_mib;
    const char * shared_prefill_text = getenv("LLAMA_QSA_PREFILL_SHARED");
    const bool shared_prefill = allocation.qsa_prefill_shared || (shared_prefill_text && atoi(shared_prefill_text) != 0);
    const uint32_t tail_max_tokens = allocation.qsa_tail_max_tokens;
    if (model.arch != LLM_ARCH_QWEN4EXP || offload_attn.value_or(offload) ||
            (max_mib <= 0 && !shared_prefill && !tail_max_tokens)) {
        return;
    }
    if (type_k != GGML_TYPE_Q4_0 || type_v != GGML_TYPE_Q4_0 || budget_mib > 4096 || max_mib > 4096 ||
            (budget_mib > 0 && (max_mib < budget_mib || max_mib > 4096)) || tail_max_tokens > 4096) {
        throw std::runtime_error("QSA GPU KV cache requires Q4_0 K/V and valid initial/maximum budgets");
    }

    uint32_t n_attn = 0;
    ggml_backend_dev_t shared_device = nullptr;
    int32_t first_attn = -1;
    bool common_device = true;
    for (int32_t il = 0; il < hparams_idx.n_layer_all; ++il) {
        if (filter_attn ? filter_attn(il) : !hparams_idx.is_recr(il)) {
            ++n_attn;
            if (first_attn < 0) {
                first_attn = il;
                shared_device = model.dev_layer(il);
            } else if (model.dev_layer(il) != shared_device ||
                    model.hparams.n_embd_head_k(il) != model.hparams.n_embd_head_k(first_attn) ||
                    model.hparams.n_embd_head_v(il) != model.hparams.n_embd_head_v(first_attn) ||
                    model.hparams.n_head_kv(il) != model.hparams.n_head_kv(first_attn)) {
                common_device = false;
            }
        }
    }
    GGML_ASSERT(n_attn > 0);
    if (max_mib > 0) {
        qsa_cache_budget_layers = n_attn;
        qsa_cache_layers.resize(hparams_idx.n_layer_all);
        const size_t layer_budget = size_t(budget_mib)*1024*1024/n_attn;
        const size_t layer_max_budget = size_t(max_mib)*1024*1024/n_attn;
        for (int32_t il = 0; il < hparams_idx.n_layer_all; ++il) {
            if ((filter_attn ? filter_attn(il) : !hparams_idx.is_recr(il)) &&
                    ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                qsa_cache_layers[il] = std::make_unique<qsa_cache_layer>(model.dev_layer(il), no_alloc,
                        model.hparams.n_embd_head_k(il), model.hparams.n_embd_head_v(il), model.hparams.n_head_kv(il),
                        layer_budget, layer_max_budget, size_t(kv_size)*n_seq_max);
            }
        }
    }
    if (tail_max_tokens) {
        qsa_tail_layers.resize(hparams_idx.n_layer_all);
        for (int32_t il = 0; il < hparams_idx.n_layer_all; ++il) {
            if ((filter_attn ? filter_attn(il) : !hparams_idx.is_recr(il)) &&
                    ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                qsa_tail_layers[il] = std::make_unique<qsa_tail_layer>(model.dev_layer(il), no_alloc,
                        model.hparams.n_embd_head_k(il), model.hparams.n_embd_head_v(il),
                        model.hparams.n_head_kv(il), tail_max_tokens);
                qsa_tail_layers[il]->host_k = get_mem_attn()->get_k_storage(il);
                qsa_tail_layers[il]->host_v = get_mem_attn()->get_v_storage(il);
            }
        }
    }
    if (shared_prefill && common_device && shared_device &&
            ggml_backend_dev_type(shared_device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        const size_t host_rows = size_t(kv_size)*n_seq_max;
        const size_t blocks = (host_rows + qsa_cache_layer::block_rows - 1)/qsa_cache_layer::block_rows;
        const size_t page_bytes = qsa_cache_layer::block_rows*model.hparams.n_head_kv(first_attn)*
                (ggml_row_size(GGML_TYPE_Q4_0, model.hparams.n_embd_head_k(first_attn)) +
                 ggml_row_size(GGML_TYPE_Q4_0, model.hparams.n_embd_head_v(first_attn)));
        const char * delivery_text = getenv("LLAMA_QSA_PREFILL_DELIVERY");
        const bool full_layer = !allocation.qsa_prefill_adaptive && delivery_text && strcmp(delivery_text, "full") == 0;
        const bool adaptive_layer = allocation.qsa_prefill_adaptive || (delivery_text && strcmp(delivery_text, "adaptive") == 0);
        const size_t initial_rows = size_t(allocation.n_ctx_initial ? allocation.n_ctx_initial : kv_size)*n_seq_max;
        const size_t initial_blocks = allocation.qsa_prefill_deferred ? 0 :
                (initial_rows + qsa_cache_layer::block_rows - 1)/qsa_cache_layer::block_rows;
        qsa_prefill_workspace_sequences = n_seq_max;
        qsa_prefill_workspace = std::make_unique<qsa_cache_layer>(shared_device, no_alloc,
                model.hparams.n_embd_head_k(first_attn), model.hparams.n_embd_head_v(first_attn),
                model.hparams.n_head_kv(first_attn), initial_blocks*page_bytes, blocks*page_bytes,
                host_rows, 16*1024*1024, true, full_layer, adaptive_layer);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::qsa_cache_plan(uint32_t budget_mib) const {
    std::map<ggml_backend_buffer_type_t, size_t> result;
    if (qsa_cache_budget_layers == 0) {
        return result;
    }
    const size_t per_layer = size_t(budget_mib)*1024*1024/qsa_cache_budget_layers;
    for (const auto & layer : qsa_cache_layers) {
        if (layer) {
            const size_t blocks = per_layer/layer->page_bytes;
            if (blocks > layer->max_capacity) {
                throw std::runtime_error("QSA GPU KV cache plan exceeds virtual capacity");
            }
            result[layer->buft] += layer->planned_bytes(blocks);
            result[layer->host_buft] += layer->planned_staging_bytes(blocks);
            if (layer->byte_validate) result[ggml_backend_cpu_buffer_type()] += blocks*layer->page_bytes;
            result[ggml_backend_cpu_buffer_type()] += layer->directory_bytes();
        }
    }
    return result;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::qsa_cache_current() const {
    std::map<ggml_backend_buffer_type_t, size_t> result;
    for (const auto & layer : qsa_cache_layers) {
        if (layer) {
            result[layer->buft] += layer->gpu_bytes();
            result[layer->host_buft] += layer->staging_bytes();
            result[ggml_backend_cpu_buffer_type()] += layer->shadow_bytes();
            result[ggml_backend_cpu_buffer_type()] += layer->directory_bytes();
        }
    }
    return result;
}

llama_qsa_cache_stats llama_memory_hybrid_idx::qsa_cache_stats() const {
    llama_qsa_cache_stats stats;
    auto add = [&](const qsa_cache_layer * layer) {
        if (!layer) {
            return;
        }
        stats.calls += layer->calls;
        stats.hits += layer->hits;
        stats.misses += layer->misses;
        stats.evictions += layer->evictions;
        stats.uploaded_bytes += layer->uploaded;
        stats.transfer_calls += layer->transfer_calls;
        stats.callback_us += layer->total_us;
        stats.transfer_us += layer->transfer_us;
        stats.transfer_wait_us += layer->transfer_wait_us;
        stats.full_layer_calls += layer->full_layer_calls;
        stats.selected_union_calls += layer->selected_union_calls;
        stats.selection_us += layer->selection_ns/1000;
        stats.directory_us += layer->directory_ns/1000;
        stats.validation_us += layer->validation_ns/1000;
        stats.packing_us += layer->packing_ns/1000;
        stats.staging_us += layer->staging_ns/1000;
        stats.remapping_us += layer->remapping_ns/1000;
        stats.resident_bytes += layer->gpu_bytes();
        stats.pinned_bytes += layer->staging_bytes();
        stats.shadow_bytes += layer->shadow_bytes();
        stats.capacity_blocks += layer->capacity;
    };
    for (const auto & layer : qsa_cache_layers) {
        add(layer.get());
    }
    add(qsa_prefill_workspace.get());
    return stats;
}

bool llama_memory_hybrid_idx::qsa_cache_resize(uint32_t budget_mib) {
    if (qsa_cache_budget_layers == 0) {
        return budget_mib == 0;
    }
    const size_t per_layer = size_t(budget_mib)*1024*1024/qsa_cache_budget_layers;
    for (const auto & layer : qsa_cache_layers) {
        if (layer && per_layer/layer->page_bytes > layer->max_capacity) {
            return false;
        }
    }
    std::vector<std::pair<qsa_cache_layer *, size_t>> done;
    for (const auto & layer : qsa_cache_layers) {
        if (!layer) {
            continue;
        }
        const size_t blocks = per_layer/layer->page_bytes;
        done.push_back({ layer.get(), layer->capacity });
        if (!layer->resize(blocks)) {
            for (auto it = done.rbegin(); it != done.rend(); ++it) {
                if (!it->first->resize(it->second)) {
                    throw std::runtime_error("failed to restore previous QSA cache backing");
                }
            }
            return false;
        }
    }
    return true;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::qsa_tail_plan(uint32_t capacity) const {
    std::map<ggml_backend_buffer_type_t, size_t> result;
    if (qsa_tail_layers.empty()) {
        if (capacity) throw std::runtime_error("context has no QSA GPU writable tail");
        return result;
    }
    for (const auto & layer : qsa_tail_layers) {
        if (!layer) continue;
        if (capacity > layer->max_capacity) throw std::runtime_error("QSA GPU writable-tail plan exceeds virtual capacity");
        result[layer->buft] += layer->planned_gpu_bytes(capacity);
        result[layer->host_buft] += layer->planned_pinned_bytes(capacity);
        result[ggml_backend_cpu_buffer_type()] += layer->planned_metadata_bytes(capacity);
    }
    return result;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::qsa_tail_current() const {
    std::map<ggml_backend_buffer_type_t, size_t> result;
    for (const auto & layer : qsa_tail_layers) {
        if (!layer) continue;
        result[layer->buft] += layer->gpu_bytes();
        result[layer->host_buft] += layer->pinned_bytes();
        result[ggml_backend_cpu_buffer_type()] += layer->metadata_bytes();
    }
    return result;
}

bool llama_memory_hybrid_idx::qsa_tail_resize(uint32_t capacity) {
    for (const auto & layer : qsa_tail_layers) {
        if (layer && capacity > layer->max_capacity) return false;
    }
    if (qsa_tail_layers.empty()) return capacity == 0;
    std::vector<std::pair<qsa_tail_layer *, size_t>> done;
    for (const auto & layer : qsa_tail_layers) {
        if (!layer) continue;
        done.push_back({ layer.get(), layer->capacity });
        if (!layer->resize(capacity)) {
            for (auto it = done.rbegin(); it != done.rend(); ++it) {
                if (!it->first->resize(it->second)) {
                    throw std::runtime_error("failed to restore previous QSA writable-tail backing");
                }
            }
            return false;
        }
    }
    return true;
}

bool llama_memory_hybrid_idx::has_qsa_tail(int32_t il) const {
    return il >= 0 && size_t(il) < qsa_tail_layers.size() && qsa_tail_layers[il] && qsa_tail_layers[il]->capacity != 0;
}

void llama_memory_hybrid_idx::qsa_tail_prepare(const ggml_tensor * idxs, const llama_ubatch * ubatch) {
    if (ubatch->n_tokens > 8) {
        for (const auto & layer : qsa_tail_layers) {
            if (!layer) continue;
            for (uint32_t slot : layer->pending_slots) {
                if (layer->slots[slot].state == qsa_tail_layer::row_state::reserved) layer->erase(slot);
            }
            layer->pending_slots.clear();
            const auto * cells = static_cast<const int64_t *>(idxs->data);
            for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
                const int32_t slot = layer->find(cells[i]);
                if (slot >= 0) layer->erase(uint32_t(slot));
            }
        }
        return;
    }
    for (const auto & layer : qsa_tail_layers) {
        if (layer) layer->prepare(idxs, ubatch);
    }
}

void llama_memory_hybrid_idx::qsa_tail_capture() {
    for (const auto & layer : qsa_tail_layers) {
        if (layer) layer->capture();
    }
}

bool llama_memory_hybrid_idx::qsa_tail_has_pending() const {
    for (const auto & layer : qsa_tail_layers) {
        if (layer && !layer->pending_slots.empty()) return true;
    }
    return false;
}

void llama_memory_hybrid_idx::qsa_tail_abort_pending() {
    for (const auto & layer : qsa_tail_layers) {
        if (layer) layer->abort_pending();
    }
}

ggml_tensor * llama_memory_hybrid_idx::build_qsa_tail_capture(ggml_context * graph, ggml_backend_sched_t sched,
        ggml_backend_t backend_cpu, int32_t il, ggml_tensor * current_k, ggml_tensor * current_v, ggml_tensor * dependency) {
    GGML_UNUSED(graph);
    GGML_UNUSED(backend_cpu);
    if (!has_qsa_tail(il)) return nullptr;
    auto & layer = *qsa_tail_layers[il];
    // The graph allocator may reuse these intermediates after attention. Capture runs after the graph,
    // so their exact quantized GPU bytes must remain live until then.
    ggml_set_output(current_k);
    ggml_set_output(current_v);
    layer.current_k = current_k;
    layer.current_v = current_v;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t candidate = ggml_backend_sched_get_backend(sched, i);
        if (ggml_backend_get_device(candidate) == layer.dev) {
            layer.backend = candidate;
            break;
        }
    }
    GGML_ASSERT(layer.backend != nullptr);
    return dependency;
}

llama_memory_hybrid_idx::qsa_tail_maps llama_memory_hybrid_idx::build_qsa_tail_maps(ggml_context * graph,
        ggml_backend_sched_t sched, ggml_backend_t backend_cpu, int32_t il, ggml_tensor * selected, ggml_tensor * written) {
    if (!has_qsa_tail(il)) return {};
    GGML_ASSERT(selected->type == GGML_TYPE_I32 && written->type == GGML_TYPE_I64);
    auto & layer = *qsa_tail_layers[il];
    ggml_tensor * args[] = { selected, written };
    ggml_tensor * combined = ggml_custom_4d(graph, GGML_TYPE_I32, selected->ne[0], selected->ne[1], 2, 1,
            args, 2, qsa_tail_layer::map_node, 1, &layer);
    ggml_backend_sched_set_tensor_backend(sched, combined, backend_cpu);
    ggml_tensor * mapped = ggml_view_2d(graph, combined, selected->ne[0], selected->ne[1], combined->nb[1], 0);
    ggml_tensor * slots = ggml_view_2d(graph, combined, selected->ne[0], selected->ne[1], combined->nb[1], combined->nb[2]);
    return { mapped, slots };
}

ggml_tensor * llama_memory_hybrid_idx::get_qsa_tail_k(int32_t il) const {
    return has_qsa_tail(il) ? qsa_tail_layers[il]->k : nullptr;
}

ggml_tensor * llama_memory_hybrid_idx::get_qsa_tail_v(int32_t il) const {
    return has_qsa_tail(il) ? qsa_tail_layers[il]->v : nullptr;
}

void llama_memory_hybrid_idx::qsa_tail_commit(llama_seq_id seq_id, llama_pos keep) {
    for (const auto & layer : qsa_tail_layers) {
        if (layer) layer->commit(seq_id, keep);
    }
}

void llama_memory_hybrid_idx::qsa_tail_publish_all() {
    for (const auto & layer : qsa_tail_layers) {
        if (layer) layer->publish_all();
    }
}

void llama_memory_hybrid_idx::qsa_tail_invalidate() {
    for (const auto & layer : qsa_tail_layers) {
        if (layer) layer->invalidate();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::qsa_prefill_workspace_current() const {
    if (!qsa_prefill_workspace) return {};
    return {{qsa_prefill_workspace->buft, qsa_prefill_workspace->gpu_bytes()},
            {qsa_prefill_workspace->host_buft, qsa_prefill_workspace->staging_bytes()},
            {ggml_backend_cpu_buffer_type(), qsa_prefill_workspace->shadow_bytes() + qsa_prefill_workspace->directory_bytes()}};
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::qsa_prefill_workspace_plan(uint32_t capacity) const {
    if (!qsa_prefill_workspace) return {};
    const size_t rows = size_t(capacity)*qsa_prefill_workspace_sequences;
    const size_t blocks = (rows + qsa_cache_layer::block_rows - 1)/qsa_cache_layer::block_rows;
    if (blocks > qsa_prefill_workspace->max_capacity) {
        throw std::runtime_error("QSA prefill workspace plan exceeds virtual capacity");
    }
    return {{qsa_prefill_workspace->buft, qsa_prefill_workspace->planned_bytes(blocks)},
            {qsa_prefill_workspace->host_buft, qsa_prefill_workspace->planned_staging_bytes(blocks)},
            {ggml_backend_cpu_buffer_type(), (qsa_prefill_workspace->byte_validate ? blocks*qsa_prefill_workspace->page_bytes : 0) +
                    qsa_prefill_workspace->directory_bytes()}};
}

bool llama_memory_hybrid_idx::qsa_prefill_workspace_resize(uint32_t capacity) {
    if (!qsa_prefill_workspace) return true;
    const size_t rows = size_t(capacity)*qsa_prefill_workspace_sequences;
    const size_t blocks = (rows + qsa_cache_layer::block_rows - 1)/qsa_cache_layer::block_rows;
    return qsa_prefill_workspace->resize(blocks);
}

void llama_memory_hybrid_idx::qsa_cache_mark_writes(const ggml_tensor * k_idxs, const ggml_tensor * v_idxs) {
    for (const auto & layer : qsa_cache_layers) {
        if (layer) {
            layer->mark_written(k_idxs);
            if (v_idxs != k_idxs && v_idxs->buffer) layer->mark_written(v_idxs);
        }
    }
    if (qsa_prefill_workspace) {
        qsa_prefill_workspace->mark_written(k_idxs);
        if (v_idxs != k_idxs && v_idxs->buffer) qsa_prefill_workspace->mark_written(v_idxs);
    }
}

void llama_memory_hybrid_idx::qsa_cache_invalidate() {
    for (const auto & layer : qsa_cache_layers) {
        if (layer) layer->invalidate();
    }
    if (qsa_prefill_workspace) qsa_prefill_workspace->invalidate();
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\r\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\r\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    qsa_tail_publish_all();
    qsa_tail_invalidate();
    auto result = std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
    if (result->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) qsa_cache_invalidate();
    return result;
}

void llama_memory_hybrid_idx::clear(bool data) {
    qsa_cache_invalidate();
    qsa_tail_invalidate();
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    qsa_cache_invalidate();
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    const bool removed = get_mem_attn()->seq_rm(seq_id, p0, p1);
    if (removed) {
        for (const auto & layer : qsa_tail_layers) {
            if (layer) layer->remove_sequence(seq_id, p0, p1);
        }
    }
    return removed;
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    qsa_cache_invalidate();
    qsa_tail_publish_all();
    qsa_tail_invalidate();
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    qsa_cache_invalidate();
    qsa_tail_publish_all();
    qsa_tail_invalidate();
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    qsa_cache_invalidate();
    qsa_tail_publish_all();
    qsa_tail_invalidate();
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    qsa_cache_invalidate();
    qsa_tail_publish_all();
    qsa_tail_invalidate();
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    for (const auto & layer : qsa_cache_layers) {
        if (layer) {
            mb[layer->buft] += layer->gpu_bytes();
            mb[layer->host_buft] += layer->staging_bytes();
            mb[ggml_backend_cpu_buffer_type()] += layer->shadow_bytes();
            mb[ggml_backend_cpu_buffer_type()] += layer->directory_bytes();
        }
    }
    if (qsa_prefill_workspace) {
        mb[qsa_prefill_workspace->buft] += qsa_prefill_workspace->gpu_bytes();
        mb[qsa_prefill_workspace->host_buft] += qsa_prefill_workspace->staging_bytes();
        mb[ggml_backend_cpu_buffer_type()] += qsa_prefill_workspace->shadow_bytes();
        mb[ggml_backend_cpu_buffer_type()] += qsa_prefill_workspace->directory_bytes();
    }
    for (const auto & layer : qsa_tail_layers) {
        if (layer) {
            mb[layer->buft] += layer->gpu_bytes();
            mb[layer->host_buft] += layer->pinned_bytes();
            mb[ggml_backend_cpu_buffer_type()] += layer->metadata_bytes();
        }
    }

    return mb;
}

bool llama_memory_hybrid_idx::has_qsa_prefill_workspace() const {
    return qsa_prefill_workspace && qsa_prefill_workspace->capacity != 0;
}

llama_memory_hybrid_idx::qsa_cache_view llama_memory_hybrid_idx::build_qsa_prefill_workspace(
        ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
        ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows, ggml_tensor * write_k, ggml_tensor * write_v) {
    return qsa_prefill_workspace ? qsa_prefill_workspace->build(ctx, sched, backend_cpu, k, v, rows, write_k, write_v, nullptr) : qsa_cache_view{};
}

llama_memory_hybrid_idx::qsa_cache_view llama_memory_hybrid_idx::build_qsa_full_layer_upload(
        ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
        ggml_tensor * k, ggml_tensor * v, ggml_tensor * write_k, ggml_tensor * write_v) {
    if (!qsa_prefill_workspace) return {};
    ggml_tensor * resident_k = ggml_view_4d(ctx, qsa_prefill_workspace->k, k->ne[0], k->ne[1], k->ne[2], 1,
            qsa_prefill_workspace->k->nb[1], qsa_prefill_workspace->k->nb[2], qsa_prefill_workspace->k->nb[3], 0);
    ggml_tensor * resident_v = ggml_view_4d(ctx, qsa_prefill_workspace->v, v->ne[0], v->ne[1], v->ne[2], 1,
            qsa_prefill_workspace->v->nb[1], qsa_prefill_workspace->v->nb[2], qsa_prefill_workspace->v->nb[3], 0);
    return {resident_k, resident_v, nullptr,
            qsa_prefill_workspace->build_full_node(ctx, sched, backend_cpu, k, v, write_k, write_v)};
}

llama_memory_hybrid_idx::qsa_cache_view llama_memory_hybrid_idx::build_qsa_cache(
        ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu, int32_t il,
        ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows, ggml_tensor * write_k, ggml_tensor * write_v,
        ggml_tensor * predecessor) {
    if (il < 0 || size_t(il) >= qsa_cache_layers.size() || !qsa_cache_layers[il]) {
        return {};
    }
    return qsa_cache_layers[il]->build(ctx, sched, backend_cpu, k, v, rows, write_k, write_v, predecessor);
}

llama_memory_hybrid_idx::qsa_cache_view llama_memory_hybrid_idx_context::build_qsa_cache(
        ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu, int32_t il,
        ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows, ggml_tensor * write_k, ggml_tensor * write_v,
        ggml_tensor * predecessor) const {
    return mem ? mem->build_qsa_cache(ctx, sched, backend_cpu, il, k, v, rows, write_k, write_v, predecessor) :
            llama_memory_hybrid_idx::qsa_cache_view{};
}

bool llama_memory_hybrid_idx_context::has_qsa_prefill_workspace() const {
    return mem && mem->has_qsa_prefill_workspace();
}

bool llama_memory_hybrid_idx_context::has_qsa_tail(int32_t il) const {
    return mem && mem->has_qsa_tail(il);
}

ggml_tensor * llama_memory_hybrid_idx_context::build_qsa_tail_capture(ggml_context * ctx, ggml_backend_sched_t sched,
        ggml_backend_t backend_cpu, int32_t il, ggml_tensor * current_k, ggml_tensor * current_v,
        ggml_tensor * dependency) const {
    return mem ? mem->build_qsa_tail_capture(ctx, sched, backend_cpu, il, current_k, current_v, dependency) : nullptr;
}

llama_memory_hybrid_idx::qsa_tail_maps llama_memory_hybrid_idx_context::build_qsa_tail_maps(ggml_context * ctx,
        ggml_backend_sched_t sched, ggml_backend_t backend_cpu, int32_t il, ggml_tensor * selected, ggml_tensor * written) const {
    return mem ? mem->build_qsa_tail_maps(ctx, sched, backend_cpu, il, selected, written) : llama_memory_hybrid_idx::qsa_tail_maps{};
}

ggml_tensor * llama_memory_hybrid_idx_context::get_qsa_tail_k(int32_t il) const {
    return mem ? mem->get_qsa_tail_k(il) : nullptr;
}

ggml_tensor * llama_memory_hybrid_idx_context::get_qsa_tail_v(int32_t il) const {
    return mem ? mem->get_qsa_tail_v(il) : nullptr;
}

llama_memory_hybrid_idx::qsa_cache_view llama_memory_hybrid_idx_context::build_qsa_prefill_workspace(
        ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
        ggml_tensor * k, ggml_tensor * v, ggml_tensor * rows, ggml_tensor * write_k, ggml_tensor * write_v) const {
    return mem ? mem->build_qsa_prefill_workspace(ctx, sched, backend_cpu, k, v, rows, write_k, write_v) :
            llama_memory_hybrid_idx::qsa_cache_view{};
}

llama_memory_hybrid_idx::qsa_cache_view llama_memory_hybrid_idx_context::build_qsa_full_layer_upload(
        ggml_context * ctx, ggml_backend_sched_t sched, ggml_backend_t backend_cpu,
        ggml_tensor * k, ggml_tensor * v, ggml_tensor * write_k, ggml_tensor * write_v) const {
    return mem ? mem->build_qsa_full_layer_upload(ctx, sched, backend_cpu, k, v, write_k, write_v) :
            llama_memory_hybrid_idx::qsa_cache_view{};
}

void llama_memory_hybrid_idx_context::qsa_cache_mark_writes(const ggml_tensor * k_idxs, const ggml_tensor * v_idxs) const {
    if (mem) mem->qsa_cache_mark_writes(k_idxs, v_idxs);
}

void llama_memory_hybrid_idx_context::qsa_tail_prepare(const ggml_tensor * idxs, const llama_ubatch * ubatch) const {
    if (mem) mem->qsa_tail_prepare(idxs, ubatch);
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const_cast<llama_memory_hybrid_idx *>(this)->qsa_tail_publish_all();
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    qsa_cache_invalidate();
    qsa_tail_invalidate();
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(
        ggml_context * ctx, ggml_tensor * k, int64_t n_embd, ggml_backend_sched_t sched, ggml_backend_t backend_cpu)
    : ctx(ctx), sched(sched), host_backend(k->buffer && ggml_backend_buffer_is_host(k->buffer) ? backend_cpu : nullptr) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather(ggml_tensor * rows, ggml_tensor * idxs) const {
    ggml_tensor * result = ggml_get_rows(ctx, rows, idxs);
    if (host_backend) {
        // A reserved cache can have uncommitted rows between streams. Gather the selected rows on the cache's
        // backend so the scheduler can move the compact result instead of copying the entire storage view.
        ggml_backend_sched_set_tensor_backend(sched, result, host_backend);
    }
    return result;
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return gather(key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return gather(pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd, ggml_backend_sched_t sched, ggml_backend_t backend_cpu) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd, sched, backend_cpu);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
