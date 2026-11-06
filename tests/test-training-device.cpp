#include "../src/llama-training-device.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// The override is installed only around synchronous allocation in this process.
struct allocation_refusal {
    using allocator = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t);
    static inline allocation_refusal * active = nullptr;
    ggml_backend_buffer_type_t type;
    allocator original;
    bool permanent;
    size_t fail_at;
    size_t accepted_bytes = 0;
    std::vector<size_t> requests;

    allocation_refusal(ggml_backend_t backend, bool permanent, size_t fail_at = 1) :
            type(ggml_backend_get_default_buffer_type(backend)), original(type->iface.alloc_buffer), permanent(permanent), fail_at(fail_at) {
        GGML_ASSERT(!active);
        active = this;
        type->iface.alloc_buffer = allocate;
    }
    ~allocation_refusal() {
        type->iface.alloc_buffer = original;
        active = nullptr;
    }
    static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size) {
        auto & fault = *active;
        fault.requests.push_back(size);
        if (fault.fail_at && (fault.permanent ? fault.requests.size() >= fault.fail_at : fault.requests.size() == fault.fail_at)) return nullptr;
        auto * buffer = fault.original(type, size);
        if (buffer) fault.accepted_bytes += ggml_backend_buffer_get_size(buffer);
        return buffer;
    }
};

struct fixture {
    ggml_context_ptr context{ggml_init({8*1024*1024, nullptr, false})};
    ggml_cgraph * graph;
    std::vector<ggml_tensor *> outputs;
    std::vector<ggml_tensor *> owners;
    std::vector<float> immutable_inputs;
    std::vector<float> reference;

    fixture(bool vector_gate, bool strided, int snapshots, int operations) {
        GGML_ASSERT(context);
        auto * ctx = context.get();
        graph = ggml_new_graph_custom(ctx, 128, false);
        for (int op = 0; op < operations; ++op) {
            constexpr int width = 8, heads = 16, tokens = 37, seqs = 2;
            ggml_tensor * inputs[7];
            for (int input = 0; input < 7; ++input) {
                ggml_tensor * owner;
                if (input < 2) {
                    const int count = input == 0 ? 4 : 8;
                    const int batches = input == 0 ? 1 : seqs;
                    owner = strided ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, tokens, count, batches) :
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, count, tokens, batches);
                    inputs[input] = strided ? ggml_permute(ctx, owner, 0, 2, 1, 3) : owner;
                } else if (input < 5) {
                    const int elements = input == 2 || (input == 3 && vector_gate) ? width : 1;
                    owner = inputs[input] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, elements, heads, tokens, seqs);
                } else if (input == 5) {
                    owner = inputs[input] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, width, heads, seqs);
                } else {
                    owner = inputs[input] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,
                            width*heads*tokens*seqs + snapshots*width*width*heads*seqs);
                }
                auto * values = static_cast<float *>(owner->data);
                for (int64_t i = 0; i < ggml_nelements(owner); ++i) {
                    const float value = (float) std::sin(i*0.17 + input*0.31 + op*0.63);
                    values[i] = input == 3 ? -0.03f - std::fabs(value)*0.01f :
                        input == 4 ? 0.2f + std::fabs(value)*0.02f : value*0.1f;
                }
                owners.push_back(owner);
            }
            auto * output = ggml_gated_delta_net_back(ctx, inputs[0], inputs[1], inputs[2], inputs[3],
                    inputs[4], inputs[5], inputs[6], snapshots, 4);
            outputs.push_back(output);
            ggml_build_forward_expand(graph, output);
        }
        immutable_inputs = input_values();
        auto plan = ggml_graph_plan(graph, 4, nullptr);
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data = scratch.data();
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
        reference = output_values();
    }

    std::vector<float> input_values() const {
        std::vector<float> values;
        for (auto * tensor : owners) {
            const auto * data = static_cast<const float *>(tensor->data);
            values.insert(values.end(), data, data + ggml_nelements(tensor));
        }
        return values;
    }
    std::vector<float> output_values() const {
        std::vector<float> values;
        for (auto * tensor : outputs) {
            const auto * data = static_cast<const float *>(tensor->data);
            values.insert(values.end(), data, data + ggml_nelements(tensor));
        }
        return values;
    }
    std::vector<float> compute(llama_training_device & device) {
        for (auto * tensor : outputs) {
            std::fill_n(static_cast<float *>(tensor->data), ggml_nelements(tensor), std::numeric_limits<float>::quiet_NaN());
        }
        auto plan = ggml_graph_plan(graph, 4, nullptr);
        std::vector<uint8_t> scratch(plan.work_size);
        plan.work_data = scratch.data();
        if (device.compute(graph, plan, nullptr, nullptr) != GGML_STATUS_SUCCESS) return {};
        return output_values();
    }
};

static bool agrees(const std::vector<float> & reference, const std::vector<float> & actual) {
    if (reference.size() != actual.size() || actual.empty()) return false;
    double energy = 0, difference = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) return false;
        const double delta = (double) actual[i] - reference[i];
        energy += (double) reference[i]*reference[i];
        difference += delta*delta;
    }
    return std::sqrt(difference) <= 5e-5*std::sqrt(energy) + 1e-10;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name(argc > 1 ? argv[1] : "CPU", nullptr));
    if (!backend) {
        fprintf(stderr, "Requested training device is unavailable.\n");
        return 2;
    }
    int passed = 0, total = 0;
    auto check = [&] (bool value, const char * label) {
        ++total;
        passed += value;
        fprintf(stdout, "Recurrent device retry %s: %s\n", label, value ? "OK" : "FAIL");
        return value;
    };
    for (bool vector_gate : {false, true}) for (bool strided : {false, true}) for (int snapshots : {1, 4}) {
        for (int count : {1, 2}) {
            fixture full(vector_gate, strided, snapshots, count);
            llama_training_device device;
            std::string error;
            auto code = device.prepare(full.context.get(), full.graph, backend.get(), 128*1024*1024, error);
            check(code == LLAMA_ADAPTER_TRAINING_FAILURE_NONE && device.operation_count() == (size_t) count,
                    "select every complete recurrent operation");
            if (code != LLAMA_ADAPTER_TRAINING_FAILURE_NONE || device.operation_count() != (size_t) count) continue;
            const size_t initial = device.workspace_size();
            check(device.allocated_size() == 0, "preflight reserves without reporting allocations");

            {
                allocation_refusal observed(backend.get(), false, 0);
                if (!check(initial > 0 && device.allocate(), "allocate the full-concurrency reference")) continue;
                check(device.allocated_size() == observed.accepted_bytes && device.allocated_size() > 0 &&
                    device.allocated_size() <= initial, "measure the sum of actual backend buffers including alignment");
            }
            const auto expected = full.compute(device);
            check(agrees(full.reference, expected) && full.input_values() == full.immutable_inputs,
                    "all derivatives agree with CPU and input tensors remain unchanged");

            size_t limit = initial;
            size_t minimum = initial;
            int fitted = 0;
            for (int retry = 0; retry < 3; ++retry) {
                fixture tight(vector_gate, strided, snapshots, count);
                llama_training_device bounded;
                code = bounded.prepare(tight.context.get(), tight.graph, backend.get(), limit - 1, error);
                if (code == LLAMA_ADAPTER_TRAINING_FAILURE_RESOURCE_EXHAUSTED) {
                    check(retry == 2 && fitted == 2, "refuse the strict minimum without executing partial work");
                    break;
                }
                bool ok = code == LLAMA_ADAPTER_TRAINING_FAILURE_NONE && bounded.workspace_size() < limit &&
                    bounded.operation_count() == (size_t) count;
                check(ok, "reduce the total graph reservation under its strict budget");
                if (!ok) break;
                minimum = limit = bounded.workspace_size();
                ++fitted;
                if (!check(bounded.allocate(), "allocate the reduced-concurrency layout")) break;
                check(tight.compute(bounded) == expected && tight.input_values() == tight.immutable_inputs,
                        "budget retry preserves bit-exact device derivatives and every input position");
            }
            check(fitted == 2 && minimum < initial, "exercise both four-to-two and two-to-one group reductions");

            fixture retried(vector_gate, strided, snapshots, count);
            llama_training_device dynamic;
            code = dynamic.prepare(retried.context.get(), retried.graph, backend.get(), 128*1024*1024, error);
            if (!check(code == LLAMA_ADAPTER_TRAINING_FAILURE_NONE, "prepare allocation-failure recovery")) continue;
            bool allocated;
            {
                allocation_refusal fault(backend.get(), false);
                allocated = dynamic.allocate();
                check(allocated && fault.requests.size() == (size_t) count + 1 &&
                    fault.requests[1] < fault.requests[0], "retry a refused allocation with a smaller scratch reservation");
                check(dynamic.allocated_size() == fault.accepted_bytes && dynamic.allocated_size() > 0 &&
                    dynamic.allocated_size() < dynamic.workspace_size(), "allocation retry reports actual reduced bytes instead of reservation");
            }
            if (!allocated) continue;
            check(retried.compute(dynamic) == expected && retried.input_values() == retried.immutable_inputs,
                    "allocation retry preserves all device derivatives without modifying base inputs");

            fixture exhausted(vector_gate, strided, snapshots, count);
            llama_training_device refused;
            code = refused.prepare(exhausted.context.get(), exhausted.graph, backend.get(), 128*1024*1024, error);
            if (!check(code == LLAMA_ADAPTER_TRAINING_FAILURE_NONE, "prepare persistent allocation failure")) continue;
            {
                allocation_refusal fault(backend.get(), true);
                check(!refused.allocate() && fault.requests.size() == 3 && fault.requests[0] > fault.requests[1] &&
                    fault.requests[1] > fault.requests[2], "stop persistent allocation failure at one complete group");
                check(refused.allocated_size() == 0, "failed allocations are not counted as owned buffers");
            }
            check(exhausted.input_values() == exhausted.immutable_inputs, "refused work never alters inputs");

            if (count == 2) {
                fixture partial(vector_gate, strided, snapshots, count);
                llama_training_device partially_allocated;
                code = partially_allocated.prepare(partial.context.get(), partial.graph, backend.get(), 128*1024*1024, error);
                if (!check(code == LLAMA_ADAPTER_TRAINING_FAILURE_NONE, "prepare partial-allocation failure")) continue;

                allocation_refusal fault(backend.get(), true, 2);
                check(!partially_allocated.allocate() && fault.requests.size() == 4 &&
                    partially_allocated.allocated_size() == fault.accepted_bytes && fault.accepted_bytes > 0,
                    "account for retained first-operation buffers when the second operation cannot allocate");
            }
        }
    }
    fprintf(stdout, "Recurrent device retry: %d/%d checks passed on %s\n", passed, total, ggml_backend_name(backend.get()));
    return passed == total ? 0 : 1;
}
