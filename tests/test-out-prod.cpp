#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Exercise frozen-weight input gradients without a second copy of the CPU kernel as the oracle.
struct out_prod_fixture {
    ggml_context_ptr context;
    ggml_tensor * weights;
    ggml_tensor * values;
    ggml_tensor * output;
    ggml_cgraph * graph;
    std::vector<uint8_t> immutable_weights;
    std::vector<uint8_t> immutable_values;

    out_prod_fixture(ggml_type type, int64_t m, int64_t n, int64_t k, int batches, bool strided) {
        const size_t capacity = (size_t) (m*(k + 1)*batches + (n + 1)*k*batches + m*n*batches)*sizeof(float) + 1024*1024;
        context.reset(ggml_init({capacity, nullptr, false}));
        GGML_ASSERT(context);
        auto * ctx = context.get();
        // Nontrivial strides and two batch dimensions catch tiles crossing a plane or a thread boundary.
        auto * owner = ggml_new_tensor_4d(ctx, type, m, k + (strided ? 1 : 0), batches == 1 ? 1 : 2, batches == 1 ? 1 : 3);
        std::vector<float> source(ggml_nelements(owner));
        for (size_t i = 0; i < source.size(); ++i) source[i] = 0.1f*sinf((float) (i % 7919)*0.37f);
        GGML_ASSERT(ggml_quantize_chunk(type, source.data(), owner->data, 0, source.size()/m, m, nullptr) == ggml_nbytes(owner));
        weights = ggml_view_4d(ctx, owner, m, k, owner->ne[2], owner->ne[3], owner->nb[1], owner->nb[2], owner->nb[3], 0);
        immutable_weights.assign((uint8_t *) owner->data, (uint8_t *) owner->data + ggml_nbytes(owner));
        auto * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, strided ? k : n, strided ? n : k, owner->ne[2], owner->ne[3]);
        for (int64_t i = 0; i < ggml_nelements(input); ++i) ((float *) input->data)[i] = 0.1f*cosf((float) (i % 7883)*0.19f);
        values = strided ? ggml_transpose(ctx, input) : input;
        immutable_values.assign((uint8_t *) input->data, (uint8_t *) input->data + ggml_nbytes(input));
        output = ggml_out_prod(ctx, weights, values);
        graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, output);
    }

    bool compute(int threads, double * median_us = nullptr, size_t * workspace = nullptr) {
        auto settings = ggml_threadpool_params_default(threads);
        auto * pool = ggml_threadpool_new(&settings);
        GGML_ASSERT(pool);
        auto plan = ggml_graph_plan(graph, threads, pool);
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data = scratch.data();
        bool ok = true;
        std::vector<double> timings;
        for (int run = 0; run < (median_us ? 6 : 1); ++run) {
            const int64_t start = ggml_time_us();
            ok &= ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS;
            const int64_t end = ggml_time_us();
            if (run) timings.push_back((double) (end - start));
        }
        ggml_threadpool_free(pool);
        if (median_us) {
            std::sort(timings.begin(), timings.end());
            *median_us = timings[timings.size()/2];
        }
        if (workspace) *workspace = plan.work_size;
        return ok && memcmp(weights->data, immutable_weights.data(), immutable_weights.size()) == 0 &&
            memcmp(values->data, immutable_values.data(), immutable_values.size()) == 0;
    }

    bool agrees_with_double_reference() const {
        const auto m = weights->ne[0], k = weights->ne[1], n = values->ne[0];
        std::vector<float> decoded(m*k);
        for (int64_t i3 = 0; i3 < weights->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < weights->ne[2]; ++i2) {
                for (int64_t row = 0; row < k; ++row) {
                    const auto * source = (char *) weights->data + row*weights->nb[1] + i2*weights->nb[2] + i3*weights->nb[3];
                    if (weights->type == GGML_TYPE_F32) memcpy(decoded.data() + row*m, source, m*sizeof(float));
                    else ggml_get_type_traits(weights->type)->to_float(source, decoded.data() + row*m, m);
                }
                for (int64_t token = 0; token < n; ++token) {
                    for (int64_t col = 0; col < m; ++col) {
                        double expected = 0, magnitude = 0;
                        for (int64_t row = 0; row < k; ++row) {
                            const float value = *(float *) ((char *) values->data + token*values->nb[0] + row*values->nb[1] + i2*values->nb[2] + i3*values->nb[3]);
                            const double product = (double) decoded[row*m + col]*value;
                            expected += product;
                            magnitude += std::fabs(product);
                        }
                        const float actual = ((float *) output->data)[((i3*output->ne[2] + i2)*n + token)*m + col];
                        if (!std::isfinite(actual) || std::fabs(actual - expected) > 2e-6*magnitude + 1e-7) return false;
                    }
                }
            }
        }
        return true;
    }

    // Diagnostic fingerprint for comparing identical inputs across separately built CPU runtimes.
    uint64_t fingerprint() const {
        uint64_t hash = 14695981039346656037ULL;
        for (size_t i = 0; i < ggml_nbytes(output); ++i) {
            hash = (hash ^ ((const uint8_t *) output->data)[i])*1099511628211ULL;
        }
        return hash;
    }

    bool dump(FILE * file) const {
        return !file || fwrite(output->data, 1, ggml_nbytes(output), file) == ggml_nbytes(output);
    }
};

int main(int argc, char ** argv) {
    const bool perf = argc >= 2 && strcmp(argv[1], "perf") == 0;
    if (argc > 3 || (argc > 1 && !perf && strcmp(argv[1], "test") != 0)) {
        fprintf(stderr, "Usage: test-out-prod [test|perf] [output-file]\n");
        return 2;
    }
    FILE * output = argc == 3 ? fopen(argv[2], "wb") : nullptr;
    if (argc == 3 && !output) {
        fprintf(stderr, "Cannot open output dump.\n");
        return 2;
    }
    int passed = 0, total = 0;
    if (perf) {
        puts("type,m,n,k,threads,median_us,workspace_bytes,output_fingerprint,result");
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
            for (const auto shape : {std::array<int64_t, 3>{2048, 1, 512}, {2048, 128, 512}, {512, 1773, 2048}}) {
                out_prod_fixture fixture(type, shape[0], shape[1], shape[2], 1, true);
                for (int threads : {1, 16}) {
                    double us = 0;
                    size_t workspace = 0;
                    const bool ok = fixture.compute(threads, &us, &workspace) && fixture.dump(output);
                    ++total; passed += ok;
                    printf("%s,%lld,%lld,%lld,%d,%.0f,%zu,%016llx,%s\n", ggml_type_name(type),
                        (long long) shape[0], (long long) shape[1], (long long) shape[2], threads, us, workspace,
                        (unsigned long long) fixture.fingerprint(), ok ? "OK" : "FAIL");
                    fflush(stdout);
                }
            }
        }
    } else {
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
                GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_1}) {
            for (int tokens : {1, 3, 17, 35}) for (int batches : {1, 6}) for (bool strided : {false, true}) {
                out_prod_fixture fixture(type, 256, tokens, 17, batches, strided);
                std::vector<uint8_t> single_thread;
                for (int threads : {1, 2, 5, 16}) {
                    bool ok = fixture.compute(threads) && fixture.agrees_with_double_reference();
                    if (threads == 1) single_thread.assign((uint8_t *) fixture.output->data,
                        (uint8_t *) fixture.output->data + ggml_nbytes(fixture.output));
                    else ok &= memcmp(single_thread.data(), fixture.output->data, single_thread.size()) == 0;
                    ok &= fixture.dump(output);
                    ++total; passed += ok;
                    printf("out_prod %s tokens=%d batches=%d strided=%d threads=%d fingerprint=%016llx: %s\n",
                        ggml_type_name(type), tokens, batches, strided, threads,
                        (unsigned long long) fixture.fingerprint(), ok ? "OK" : "FAIL");
                }
            }
        }
    }
    if (output && fclose(output) != 0) return 2;
    fprintf(stderr, "out_prod checks: %d/%d passed\n", passed, total);
    return passed == total ? 0 : 1;
}
