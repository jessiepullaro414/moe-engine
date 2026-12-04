// The depth mix and loop controller graphs of test-backend-ops (test_depth_mix, test_loop_ctrl), run on the GPU backend with
// fixed inputs; prints a hash of the output bytes per case, so two builds of the fused kernels can be compared bit for bit
// on more shapes than the model uses (partial chunks, T > 1, more rows and queries).
//   op-hash [reps]     a case is run reps times (default 3) and must give the same bytes each time
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

static uint64_t fnv1a(const void * data, size_t n) {
    const unsigned char * p = (const unsigned char *) data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// a fixed sequence in [lo, hi), the same for every build
static void fill(ggml_tensor * t, float lo, float hi, uint64_t & state) {
    std::vector<float> v(ggml_nelements(t));
    for (auto & x : v) {
        state = state*6364136223846793005ULL + 1442695040888963407ULL;
        x = lo + (hi - lo)*(float) ((state >> 40) & 0xffffff)/16777216.0f;
    }
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
}

struct graph_case {
    std::string name;
    std::function<std::vector<ggml_tensor *>(ggml_context *, std::vector<ggml_tensor *> &, std::vector<std::pair<float, float>> &)> build;
};

static graph_case depth_mix_case(int64_t n, int64_t B, int64_t Q, int64_t T, bool shared_norm) {
    char name[128];
    snprintf(name, sizeof(name), "DEPTH_MIX(n=%lld,B=%lld,Q=%lld,T=%lld,shared_norm=%d)", (long long) n, (long long) B, (long long) Q, (long long) T, shared_norm);
    return { name, [=](ggml_context * ctx, std::vector<ggml_tensor *> & inputs, std::vector<std::pair<float, float>> & ranges) {
        ggml_tensor * stack = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, B, T);
        ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, Q);
        ggml_tensor * shape = T == 1 ? nullptr : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, Q, T);
        inputs = { stack, cur, query };
        ranges = { { -3.0f, 3.0f }, { -3.0f, 3.0f }, { -3.0f, 3.0f } };
        if (shape) {
            inputs.push_back(shape);
            ranges.push_back({ 0.0f, 1.0f });
        }

        ggml_tensor * norm = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, cur, n, 1, T), 1e-6f);
        ggml_tensor * other = shared_norm ? ggml_scale(ctx, norm, 2.0f) : nullptr;
        ggml_tensor * states  = ggml_concat(ctx, stack, norm, 1);
        ggml_tensor * queries = T == 1 ? query : ggml_repeat(ctx, query, shape);
        ggml_tensor * scores  = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, states, queries), nullptr, 1.0f/sqrtf((float) n), 0.0f);
        ggml_tensor * out     = ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states)));
        // the other use of the norm goes into the graph before the mix, as in test_depth_mix
        if (other) {
            return std::vector<ggml_tensor *>{ other, out };
        }
        return std::vector<ggml_tensor *>{ out };
    } };
}

static graph_case loop_ctrl_case(int64_t n, int64_t r, int64_t T) {
    char name[128];
    snprintf(name, sizeof(name), "LOOP_CTRL(n=%lld,r=%lld,T=%lld)", (long long) n, (long long) r, (long long) T);
    return { name, [=](ggml_context * ctx, std::vector<ggml_tensor *> & inputs, std::vector<std::pair<float, float>> & ranges) {
        ggml_tensor * cur0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * msg0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
        ggml_tensor * wd   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*n, r);
        ggml_tensor * wg   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        ggml_tensor * wf   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
        inputs = { cur0, msg0, wd, wg, wf };
        ranges = { { -0.5f, 0.5f }, { -0.5f, 0.5f }, { -0.5f, 0.5f }, { -0.5f, 0.5f }, { -0.5f, 0.5f } };

        ggml_tensor * cur = ggml_scale(ctx, cur0, 1.0f);
        ggml_tensor * msg = ggml_scale(ctx, msg0, 1.0f);
        ggml_tensor * gate = ggml_concat(ctx, ggml_reshape_3d(ctx, cur, n, 1, T), ggml_reshape_3d(ctx, msg, n, 1, T), 1);
        gate = ggml_reshape_2d(ctx, ggml_rms_norm(ctx, gate, 1e-6f), 2*n, T);
        gate = ggml_mul_mat(ctx, wd, gate);
        ggml_tensor * gain   = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, gate));
        ggml_tensor * forget = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, gate));
        return std::vector<ggml_tensor *>{ ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, forget, cur)), ggml_mul(ctx, gain, msg)) };
    } };
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 3;
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!backend) {
        fprintf(stderr, "no GPU backend\n");
        return 1;
    }

    std::vector<graph_case> cases;
    // the shapes of test-backend-ops
    for (int64_t T : { 1, 3 }) {
        for (int64_t Q : { 1, 3, 4 }) {
            for (int64_t B : { 1, 3, 12 }) {
                cases.push_back(depth_mix_case(2304, B, Q, T, false));
            }
        }
        cases.push_back(depth_mix_case(2304, 5, 3, T, true));
        cases.push_back(depth_mix_case(100, 2, 2, T, false));
    }
    // the model's shapes (B from 1 to 9 at T = 1, Q 1, 3, 4), the largest stack, a long prompt batch and sizes off the chunk
    for (int64_t B = 1; B <= 9; ++B) {
        for (int64_t Q : { 1, 3, 4 }) {
            cases.push_back(depth_mix_case(2304, B, Q, 1, false));
        }
    }
    cases.push_back(depth_mix_case(2304, 16, 4, 1, false));
    cases.push_back(depth_mix_case(2304, 8, 3, 512, false));
    cases.push_back(depth_mix_case(2300, 4, 1, 2, false));
    cases.push_back(depth_mix_case(4100, 7, 3, 1, false));
    cases.push_back(depth_mix_case(256, 3, 1, 1, false));
    for (int64_t T : { 1, 2, 3, 4, 5, 6, 7, 8 }) {
        cases.push_back(loop_ctrl_case(2304, 64, T));
    }
    cases.push_back(loop_ctrl_case(256, 40, 3));
    cases.push_back(loop_ctrl_case(100, 64, 1));
    cases.push_back(loop_ctrl_case(4100, 64, 2));

    int bad = 0;
    for (const auto & c : cases) {
        ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        std::vector<ggml_tensor *> inputs;
        std::vector<std::pair<float, float>> ranges;
        const std::vector<ggml_tensor *> outs = c.build(ctx, inputs, ranges);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        size_t n_bytes = 0;
        for (ggml_tensor * o : outs) {
            ggml_set_output(o);
            ggml_build_forward_expand(gf, o);
            n_bytes += ggml_nbytes(o);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        uint64_t state = 42;
        for (size_t i = 0; i < inputs.size(); ++i) {
            fill(inputs[i], ranges[i].first, ranges[i].second, state);
        }

        std::vector<uint8_t> bytes(n_bytes);
        uint64_t first = 0;
        bool same = true;
        for (int r = 0; r < reps; ++r) {
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "%s: compute failed\n", c.name.c_str());
                return 1;
            }
            size_t off = 0;
            for (ggml_tensor * o : outs) {
                ggml_backend_tensor_get(o, bytes.data() + off, 0, ggml_nbytes(o));
                off += ggml_nbytes(o);
            }
            const uint64_t h = fnv1a(bytes.data(), bytes.size());
            if (r == 0) {
                first = h;
            } else if (h != first) {
                same = false;
            }
        }
        bad += !same;
        printf("%-50s %016llx%s\n", c.name.c_str(), (unsigned long long) first, same ? "" : "  NOT REPEATABLE");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    return bad ? 1 : 0;
}
