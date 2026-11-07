#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Compare packed immutable weights against decoded double arithmetic, not another
// quantized-input kernel. Narrow perturbations must retain their real derivative.
struct fixture {
    ggml_context_ptr context;
    ggml_tensor * weights;
    ggml_tensor * input;
    ggml_tensor * ids = nullptr;
    ggml_tensor * output;
    ggml_tensor * weight_owner;
    ggml_tensor * input_owner;
    ggml_cgraph * graph;
    std::vector<uint8_t> weight_bytes;
    std::vector<uint8_t> input_bytes;
    std::vector<float> decoded;
    bool routed;

    fixture(ggml_type type, bool routed, bool strided, int tokens) : routed(routed) {
        context.reset(ggml_init({8*1024*1024, nullptr, false}));
        GGML_ASSERT(context);
        auto * ctx = context.get();
        const int k = 256, rows = 9, experts = routed ? 5 : 2;
        weight_owner = ggml_new_tensor_4d(ctx, type, k, rows + (strided ? 1 : 0), experts, routed ? 1 : 2);
        std::vector<float> values(ggml_nelements(weight_owner));
        for (size_t i = 0; i < values.size(); ++i) values[i] = 0.2f*std::sin(float(i % 7919)*0.37f);
        GGML_ASSERT(ggml_quantize_chunk(type, values.data(), weight_owner->data, 0, values.size()/k, k, nullptr) == ggml_nbytes(weight_owner));
        weights = ggml_view_4d(ctx, weight_owner, k, rows, experts, weight_owner->ne[3],
            weight_owner->nb[1], weight_owner->nb[2], weight_owner->nb[3], 0);
        const int columns = routed ? 2 : tokens;
        input_owner = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, columns + (strided ? 1 : 0), routed ? tokens : 4, routed ? 1 : 4);
        for (int64_t i = 0; i < ggml_nelements(input_owner); ++i) ((float *) input_owner->data)[i] = 0.3f*std::cos(float(i % 7883)*0.19f);
        input = ggml_view_4d(ctx, input_owner, k, columns, input_owner->ne[2], input_owner->ne[3],
            input_owner->nb[1], input_owner->nb[2], input_owner->nb[3], 0);
        if (routed) {
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, tokens);
            for (int t = 0; t < tokens; ++t) for (int selected = 0; selected < 4; ++selected) {
                // Repeated selections and a dropped (-1) expert; expert 4 is never read.
                ((int32_t *) ids->data)[4*t + selected] = selected == 3 ? -1 : (selected + t)%4;
            }
            output = ggml_mul_mat_id(ctx, weights, input, ids);
        } else {
            output = ggml_mul_mat(ctx, weights, input);
        }
        GGML_ASSERT(ggml_prec_set_src(output, GGML_PREC_F32, 1));
        graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, output);
        weight_bytes.assign((uint8_t *) weight_owner->data, (uint8_t *) weight_owner->data + ggml_nbytes(weight_owner));
        input_bytes.assign((uint8_t *) input_owner->data, (uint8_t *) input_owner->data + ggml_nbytes(input_owner));
        decoded.resize(ggml_nelements(weight_owner));
        if (type == GGML_TYPE_F32) std::memcpy(decoded.data(), weight_owner->data, ggml_nbytes(weight_owner));
        else ggml_get_type_traits(type)->to_float(weight_owner->data, decoded.data(), decoded.size());
    }

    bool compute(int threads) {
        auto plan = ggml_graph_plan(graph, threads, nullptr);
        // Tiny row scratch, even for a packed tensor with several broadcast planes.
        if (plan.work_size > 2*1024*1024) return false;
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data = scratch.data();
        return ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS &&
            std::memcmp(weight_owner->data, weight_bytes.data(), weight_bytes.size()) == 0;
    }

    float weight(int row, int col, int plane, int batch) const {
        return decoded[((batch*weight_owner->ne[2] + plane)*weight_owner->ne[1] + row)*weight_owner->ne[0] + col];
    }

    bool agrees() const {
        for (int64_t i3 = 0; i3 < output->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < output->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < output->ne[1]; ++i1) {
                    const int expert = routed ? ((int32_t *) ids->data)[i2*ids->ne[0] + i1] : i2/(input->ne[2]/weights->ne[2]);
                    const int batch = routed ? 0 : i3/(input->ne[3]/weights->ne[3]);
                    const float * value = (float *) ((char *) input->data +
                        (routed ? i1%input->ne[1] : i1)*input->nb[1] + i2*input->nb[2] + i3*input->nb[3]);
                    const float * actual = (float *) ((char *) output->data + i1*output->nb[1] + i2*output->nb[2] + i3*output->nb[3]);
                    for (int row = 0; row < output->ne[0]; ++row) {
                        double expected = 0, magnitude = 0;
                        if (expert >= 0) for (int k = 0; k < input->ne[0]; ++k) {
                            const double product = double(weight(row, k, expert, batch))*value[k];
                            expected += product;
                            magnitude += std::fabs(product);
                        }
                        if (!std::isfinite(actual[row]) || std::fabs(actual[row] - expected) > 2e-6*magnitude + 1e-7) return false;
                    }
                }
            }
        }
        return std::memcmp(input_owner->data, input_bytes.data(), input_bytes.size()) == 0;
    }

    bool derivative() {
        // Avoid cancellation by choosing the first row's largest decoded weight.
        int index = 0;
        for (int k = 1; k < input->ne[0]; ++k) if (std::fabs(weight(0, k, 0, 0)) > std::fabs(weight(0, index, 0, 0))) index = k;
        auto * value = (float *) input->data + index;
        const float original = *value;
        constexpr float epsilon = 0.002f;
        *value = original + epsilon;
        if (!compute(1)) return false;
        const float plus = *(float *) output->data;
        *value = original - epsilon;
        if (!compute(1)) return false;
        const float minus = *(float *) output->data;
        *value = original;
        return std::fabs((plus - minus)/(2*epsilon) - weight(0, index, 0, 0)) < 0.0002f;
    }
};

int main() {
    int passed = 0, total = 0;
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        for (bool routed : {false, true}) for (bool strided : {false, true}) for (int tokens : {1, 3, 17}) {
            fixture test(type, routed, strided, tokens);
            std::vector<uint8_t> reference;
            for (int threads : {1, 4, 20}) {
                bool ok = test.compute(threads) && test.agrees();
                if (threads == 1) reference.assign((uint8_t *) test.output->data, (uint8_t *) test.output->data + ggml_nbytes(test.output));
                else ok &= std::memcmp(reference.data(), test.output->data, reference.size()) == 0;
                ++total; passed += ok;
                printf("F32 activation %s routed=%d strided=%d tokens=%d threads=%d: %s\n",
                    ggml_type_name(type), routed, strided, tokens, threads, ok ? "OK" : "FAIL");
            }
            const bool ok = test.derivative();
            ++total; passed += ok;
            printf("F32 activation derivative %s routed=%d strided=%d tokens=%d: %s\n",
                ggml_type_name(type), routed, strided, tokens, ok ? "OK" : "FAIL");
        }
    }
    fprintf(stderr, "F32 activation checks: %d/%d passed\n", passed, total);
    return passed == total ? 0 : 1;
}
