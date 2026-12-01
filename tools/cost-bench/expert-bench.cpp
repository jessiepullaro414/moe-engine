// expert-bench: time to run k of 32 gpt-oss-20b experts (gate, up, down: MXFP4
// [2880 x 2880] each) for one token, on the CPU and on the GPU, with llama.cpp's
// own ggml kernels. Expert ids rotate through all 32 so the CPU can't serve a
// repeated expert from its cache. Weights are random bytes: timing only.
//   expert-bench [reps] [cpu threads...]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const int D = 2880, F = 2880, E = 32;

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// buft: where the weights live. For the CPU, llama.cpp puts expert weights in the
// CPU "extra" buffer type (CPU_REPACK), which repacks MXFP4 for faster kernels.
static void run(ggml_backend_t be, ggml_backend_buffer_type_t buft, const char * label, int reps) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * gate = ggml_new_tensor_3d(wctx, GGML_TYPE_MXFP4, D, F, E);
    ggml_tensor * up   = ggml_new_tensor_3d(wctx, GGML_TYPE_MXFP4, D, F, E);
    ggml_tensor * down = ggml_new_tensor_3d(wctx, GGML_TYPE_MXFP4, F, D, E);
    ggml_backend_buffer_t wbuf = buft ? ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft)
                                      : ggml_backend_alloc_ctx_tensors(wctx, be);
    std::mt19937 rng(1);
    for (ggml_tensor * t : { gate, up, down }) {
        std::vector<uint8_t> b(ggml_nbytes(t));
        for (auto & x : b) x = (uint8_t) (rng() & 0x77); // small scales, no NaN/inf
        ggml_backend_tensor_set(t, b.data(), 0, b.size());
    }

    printf("%s\n", label);
    for (int k = 1; k <= 4; k++) {
        ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * x   = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, D, 1, 1);
        ggml_tensor * ids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k, 1);
        ggml_set_input(x); ggml_set_input(ids);
        ggml_tensor * g = ggml_mul_mat_id(gctx, gate, x, ids);          // [F, k, 1]
        ggml_tensor * u = ggml_mul_mat_id(gctx, up,   x, ids);
        ggml_tensor * h = ggml_mul(gctx, ggml_silu(gctx, g), u);
        ggml_tensor * o = ggml_mul_mat_id(gctx, down, h, ids);          // [D, k, 1]
        ggml_set_output(o);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, o);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(ga, gf);

        std::vector<float> xv(D, 0.01f);
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        std::vector<double> ms;
        std::vector<int32_t> iv(k);
        int next = 0;
        for (int r = 0; r < reps + 5; r++) {
            for (int j = 0; j < k; j++) iv[j] = (next++) % E;
            ggml_backend_tensor_set(ids, iv.data(), 0, k * 4);
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gf);
            ggml_backend_synchronize(be);
            if (r >= 5) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        printf("  k=%d experts: median %.3f ms (%.3f ms per expert)\n", k, median(ms), median(ms) / k);
        ggml_gallocr_free(ga);
        ggml_free(gctx);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 200;
    ggml_backend_load_all();
    std::vector<int> threads;
    for (int i = 2; i < argc; i++) threads.push_back(atoi(argv[i]));
    if (threads.empty()) threads = { 4, 8 };

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(cpu);
    ggml_backend_buffer_type_t repack = nullptr;
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(cpu_dev), "ggml_backend_dev_get_extra_bufts");
    if (get_extra) {
        for (auto * b = get_extra(cpu_dev); b && *b; b++) {
            printf("CPU extra buffer type: %s\n", ggml_backend_buft_name(*b));
            if (!repack) repack = *b;
        }
    }
    for (int t : threads) {
        ggml_backend_cpu_set_n_threads(cpu, t);
        char label[96];
        snprintf(label, sizeof label, "CPU, %d threads, plain buffer", t);
        run(cpu, nullptr, label, reps);
        if (repack) {
            snprintf(label, sizeof label, "CPU, %d threads, %s (as llama.cpp)", t, ggml_backend_buft_name(repack));
            run(cpu, repack, label, reps);
        }
    }
    ggml_backend_free(cpu);

    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (gpu) { run(gpu, nullptr, ggml_backend_name(gpu), reps); ggml_backend_free(gpu); }
    return 0;
}
