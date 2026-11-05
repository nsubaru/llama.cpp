#include "gated_delta_net_back.cuh"

struct gdn_back_input {
    const float * data;
    int64_t ne[4];
    int64_t nb[4]; // float elements, including non-contiguous Q/K/V strides
};

struct gdn_back_params {
    gdn_back_input inputs[6];
    float * derivatives[6];
    const float * grad;
    float * scratch;
    int64_t width, heads, tokens, seqs, snapshots;
    int64_t groups, workers, per_worker, block, blocks;
};

static __device__ float gdn_back_value(const gdn_back_input & t, int64_t x, int64_t y, int64_t z, int64_t w) {
    return t.data[x*t.nb[0] + y*t.nb[1] + z*t.nb[2] + w*t.nb[3]];
}

static __device__ int64_t gdn_back_index(const gdn_back_input & t, int64_t x, int64_t y, int64_t z, int64_t w) {
    return x + t.ne[0]*(y + t.ne[1]*(z + t.ne[2]*w));
}

// One thread owns a complete recurrent-state row. Rows are independent until
// Q/K/gate reductions; their intermediate state never leaves graph-owned scratch.
static __device__ void gdn_back_recompute_row(
        const gdn_back_params & p, float * state, int64_t head, int64_t seq, int64_t token, int64_t row) {
    const gdn_back_input & k = p.inputs[1];
    const gdn_back_input & g = p.inputs[3];
    const int64_t kh = head % k.ne[1], ks = seq / (p.seqs / k.ne[3]);
    const float beta = gdn_back_value(p.inputs[4], 0, head, token, seq);
    const float scalar_decay = g.ne[0] == 1 ? expf(gdn_back_value(g, 0, head, token, seq)) : 0.0f;
    float prediction = 0.0f;
    for (int64_t i = 0; i < p.width; ++i) {
        const float decay = g.ne[0] == 1 ? scalar_decay : expf(gdn_back_value(g, i, head, token, seq));
        state[row*p.width+i] *= decay;
        prediction += state[row*p.width+i] * gdn_back_value(k, i, kh, token, ks);
    }
    const float delta = beta * (gdn_back_value(p.inputs[2], row, head, token, seq) - prediction);
    for (int64_t i = 0; i < p.width; ++i) {
        state[row*p.width+i] += delta * gdn_back_value(k, i, kh, token, ks);
    }
}

static __global__ void gated_delta_net_back_f32(gdn_back_params p) {
    ggml_cuda_pdl_sync();
    const int64_t row = threadIdx.x;
    const int64_t state_size = p.width*p.width;
    float * boundaries = p.scratch + blockIdx.x*p.per_worker;
    float * window = boundaries + (p.blocks + 1)*state_size;
    float * ds = window + (p.block + 1)*state_size;
    float * partial_q = ds + state_size;
    float * partial_k = partial_q + state_size;
    float * partial_g = partial_k + state_size;
    extern __shared__ float partial_beta[];
    float * partial_scalar_g = partial_beta + p.width;
    const float scale = 1.0f / sqrtf((float) p.width);
    const int64_t attention_size = p.width*p.heads*p.tokens*p.seqs;

    for (int64_t group = blockIdx.x; group < p.groups; group += p.workers) {
        // A block owns all value heads which can share either Q or K. No atomics
        // or cross-block accumulation buffers are needed, including broadcast sequences.
        for (int input = 0; input < 6; ++input) {
            const gdn_back_input & source = p.inputs[input];
            const int head_axis = input == 5 ? 2 : 1;
            const int64_t elements = source.ne[0] * (input == 5 ? source.ne[1] : 1);
            const int64_t count = source.ne[head_axis];
            const int64_t batches = input == 5 ? source.ne[3] : source.ne[2]*source.ne[3];
            for (int64_t batch = 0; batch < batches; ++batch) {
                for (int64_t head = group; head < count; head += p.groups) {
                    for (int64_t i = row; i < elements; i += p.width) {
                        p.derivatives[input][(batch*count + head)*elements + i] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();
        for (int64_t seq = 0; seq < p.seqs; ++seq) {
            for (int64_t head = group; head < p.heads; head += p.groups) {
                const int64_t qh = head % p.inputs[0].ne[1], kh = head % p.inputs[1].ne[1];
                const int64_t qs = seq / (p.seqs / p.inputs[0].ne[3]);
                const int64_t ks = seq / (p.seqs / p.inputs[1].ne[3]);
                for (int64_t i = 0; i < p.width; ++i) {
                    boundaries[row*p.width+i] = gdn_back_value(p.inputs[5], i, row, head, seq);
                    ds[row*p.width+i] = 0.0f;
                }
                for (int64_t chunk = 0; chunk < p.blocks; ++chunk) {
                    float * next = boundaries + (chunk + 1)*state_size;
                    for (int64_t i = 0; i < p.width; ++i) {
                        next[row*p.width+i] = boundaries[chunk*state_size + row*p.width+i];
                    }
                    const int64_t end = min(p.tokens, (chunk + 1)*p.block);
                    for (int64_t t = chunk*p.block; t < end; ++t) {
                        gdn_back_recompute_row(p, next, head, seq, t, row);
                    }
                }
                for (int64_t chunk = p.blocks; chunk-- > 0;) {
                    const int64_t length = min(p.block, p.tokens - chunk*p.block);
                    for (int64_t i = 0; i < p.width; ++i) {
                        window[row*p.width+i] = boundaries[chunk*state_size + row*p.width+i];
                    }
                    for (int64_t local = 0; local < length; ++local) {
                        float * next = window + (local + 1)*state_size;
                        for (int64_t i = 0; i < p.width; ++i) {
                            next[row*p.width+i] = window[local*state_size + row*p.width+i];
                        }
                        gdn_back_recompute_row(p, next, head, seq, chunk*p.block + local, row);
                    }
                    for (int64_t local = length; local-- > 0;) {
                        const int64_t t = chunk*p.block + local;
                        const float * previous = window + local*state_size;
                        const float * current = previous + state_size;
                        const float beta = gdn_back_value(p.inputs[4], 0, head, t, seq);
                        const bool scalar_gate = p.inputs[3].ne[0] == 1;
                        const float scalar_decay = scalar_gate ? expf(gdn_back_value(p.inputs[3], 0, head, t, seq)) : 0.0f;
                        const int64_t slot = p.tokens - 1 - t;
                        const float * state_grad = slot < p.snapshots ?
                            p.grad + attention_size + (slot*p.seqs*p.heads + seq*p.heads + head)*state_size : nullptr;
                        const float dy = p.grad[gdn_back_index(p.inputs[2], row, head, t, seq)] * scale;
                        float prediction = 0.0f, ddelta = 0.0f;
                        for (int64_t i = 0; i < p.width; ++i) {
                            const int64_t s = row*p.width+i;
                            const float ki = gdn_back_value(p.inputs[1], i, kh, t, ks);
                            const float qi = gdn_back_value(p.inputs[0], i, qh, t, qs);
                            const float decay = scalar_gate ? scalar_decay : expf(gdn_back_value(p.inputs[3], i, head, t, seq));
                            prediction += previous[s]*decay*ki;
                            ds[s] += dy*qi + (state_grad ? state_grad[s] : 0.0f);
                            ddelta += ds[s]*ki;
                            partial_q[i*p.width+row] = dy*current[s];
                        }
                        const float error = gdn_back_value(p.inputs[2], row, head, t, seq) - prediction;
                        const float delta = beta*error;
                        p.derivatives[2][gdn_back_index(p.inputs[2], row, head, t, seq)] += ddelta*beta;
                        partial_beta[row] = ddelta*error;
                        float scalar_g = 0.0f;
                        for (int64_t i = 0; i < p.width; ++i) {
                            const int64_t s = row*p.width+i;
                            const float ki = gdn_back_value(p.inputs[1], i, kh, t, ks);
                            const float decay = scalar_gate ? scalar_decay : expf(gdn_back_value(p.inputs[3], i, head, t, seq));
                            const float decayed = previous[s]*decay;
                            const float dm = ds[s] - ddelta*beta*ki;
                            partial_k[i*p.width+row] = ds[s]*delta - ddelta*beta*decayed;
                            partial_g[i*p.width+row] = dm*decayed;
                            scalar_g += dm*decayed;
                            ds[s] = dm*decay;
                        }
                        partial_scalar_g[row] = scalar_g;
                        __syncthreads();
                        float dq = 0.0f, dk = 0.0f, dg = 0.0f;
                        for (int64_t j = 0; j < p.width; ++j) {
                            dq += partial_q[row*p.width+j];
                            dk += partial_k[row*p.width+j];
                            dg += partial_g[row*p.width+j];
                        }
                        p.derivatives[0][gdn_back_index(p.inputs[0], row, qh, t, qs)] += dq;
                        p.derivatives[1][gdn_back_index(p.inputs[1], row, kh, t, ks)] += dk;
                        if (!scalar_gate) {
                            p.derivatives[3][gdn_back_index(p.inputs[3], row, head, t, seq)] += dg;
                        }
                        if (row == 0) {
                            float dbeta = 0.0f, dg_scalar = 0.0f;
                            for (int64_t j = 0; j < p.width; ++j) {
                                dbeta += partial_beta[j];
                                dg_scalar += partial_scalar_g[j];
                            }
                            p.derivatives[4][gdn_back_index(p.inputs[4], 0, head, t, seq)] += dbeta;
                            if (scalar_gate) {
                                p.derivatives[3][gdn_back_index(p.inputs[3], 0, head, t, seq)] += dg_scalar;
                            }
                        }
                        __syncthreads();
                    }
                }
                for (int64_t i = 0; i < p.width; ++i) {
                    p.derivatives[5][gdn_back_index(p.inputs[5], i, row, head, seq)] += ds[row*p.width+i];
                }
                __syncthreads();
            }
        }
    }
    ggml_cuda_pdl_lc();
}

bool ggml_cuda_gated_delta_net_back_supported(const ggml_tensor * dst) {
    if (dst->op != GGML_OP_GATED_DELTA_NET_BACK || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    for (int input = 0; input < 8; ++input) {
        if (!dst->src[input] || dst->src[input]->type != GGML_TYPE_F32) return false;
        for (int dim = 0; dim < 4; ++dim) {
            if (dst->src[input]->nb[dim] % sizeof(float) != 0) return false;
        }
    }
    return dst->src[2]->ne[0] >= 1 && dst->src[2]->ne[0] <= 512 &&
        ggml_is_contiguous(dst->src[6]) && ggml_is_contiguous(dst->src[7]);
}

void ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_gated_delta_net_back_supported(dst));
    gdn_back_params p = {};
    int64_t offset = 0;
    for (int input = 0; input < 6; ++input) {
        p.inputs[input].data = (const float *) dst->src[input]->data;
        for (int dim = 0; dim < 4; ++dim) {
            p.inputs[input].ne[dim] = dst->src[input]->ne[dim];
            p.inputs[input].nb[dim] = dst->src[input]->nb[dim] / sizeof(float);
        }
        p.derivatives[input] = (float *) dst->data + offset;
        offset += ggml_nelements(dst->src[input]);
    }
    p.width = dst->src[2]->ne[0];
    p.heads = dst->src[2]->ne[1];
    p.tokens = dst->src[2]->ne[2];
    p.seqs = dst->src[2]->ne[3];
    p.snapshots = ggml_get_op_params_i32(dst, 0);
    p.workers = ggml_get_op_params_i32(dst, 1);
    p.groups = ggml_get_op_params_i32(dst, 2);
    p.block = (int64_t) ceil(sqrt((double) p.tokens));
    p.blocks = (p.tokens + p.block - 1) / p.block;
    p.grad = (const float *) dst->src[6]->data;
    p.scratch = (float *) dst->src[7]->data;
    p.per_worker = ggml_nelements(dst->src[7]) / p.workers;
    GGML_ASSERT(p.per_worker >= (p.blocks + p.block + 6)*p.width*p.width);
    const ggml_cuda_kernel_launch_params launch_params(dim3((unsigned) p.workers), dim3((unsigned) p.width),
            2*p.width*sizeof(float), ctx.stream());
    ggml_cuda_kernel_launch(gated_delta_net_back_f32, launch_params, p);
}
