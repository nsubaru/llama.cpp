#include "ggml-cpp.h"

#include <array>
#include <cstdio>
#include <vector>

int main() {
    ggml_backend_load_all();
    const auto reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        std::fprintf(stderr, "CUDA device unavailable\n");
        return 77;
    }

    const ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    const ggml_context_ptr ctx(ggml_init({4*ggml_tensor_overhead(), nullptr, true}));
    GGML_ASSERT(backend && ctx);

    using set_policy_fn = bool (*)(int);
    using read_mask_fn = bool (*)(ggml_backend_t, const ggml_tensor *, size_t, uint32_t *);
    const auto set_policy = (set_policy_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_moe_route_mask_policy");
    const auto read_mask = (read_mask_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_read_route_mask");
    GGML_ASSERT(set_policy && read_mask);

    constexpr size_t rows = 67, used = 8, stride = 10, experts = 257, words = (experts + 31)/32;
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, stride, rows);
    auto * ids = ggml_view_2d(ctx.get(), storage, used, rows, stride*sizeof(int32_t), 0);
    const ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buffer);

    std::vector<int32_t> routes(stride*rows, -1);
    std::array<uint32_t, words + 1> expected{};
    for (size_t token = 0; token < rows; ++token) {
        for (size_t route = 0; route < used; ++route) {
            const uint32_t expert = (token*19 + (route/2)*23) % experts;
            routes[token*stride + route] = expert;
            expected[expert/32] |= 1u << (expert % 32);
        }
    }
    ggml_backend_tensor_set(storage, routes.data(), 0, routes.size()*sizeof(int32_t));

    std::array<uint32_t, words + 1> observed{};
    GGML_ASSERT(set_policy(0) && !read_mask(backend.get(), ids, experts, observed.data()));
    GGML_ASSERT(!set_policy(3));
    for (const int policy : {1, 2}) {
        GGML_ASSERT(set_policy(policy));
        GGML_ASSERT(read_mask(backend.get(), ids, experts, observed.data()));
        GGML_ASSERT(observed == expected);
    }

    for (const int bad_id : {-1, int(experts)}) {
        routes[0] = bad_id;
        ggml_backend_tensor_set(storage, routes.data(), 0, sizeof(int32_t));
        for (const int policy : {1, 2}) {
            GGML_ASSERT(set_policy(policy));
            GGML_ASSERT(!read_mask(backend.get(), ids, experts, observed.data()));
        }
    }

    return 0;
}
