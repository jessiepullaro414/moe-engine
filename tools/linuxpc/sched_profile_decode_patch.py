"""Adds generation (decode) timing to a tree already patched by sched_profile_patch.py.

python3 sched_profile_decode_patch.py ggml/src/ggml-backend.cpp

With GGML_SCHED_PROFILE set, graphs that copied no host weights (generation steps, and prompt
batches below the op-offload threshold) are added up and printed every 32 graphs: wall time per
graph, compute per backend, input copies, splits. The waits after each split remove overlap, so
the wall time is an upper bound.
"""
import sys

p = sys.argv[1]
s = open(p).read()
old = """    if (prof && p_wn > 0) {"""
assert s.count(old) == 1, "apply sched_profile_patch.py first"
new = """    if (prof && p_wn == 0) {
        static int d_n = 0;
        static int64_t d_wall = 0, d_in = 0, d_comp[GGML_SCHED_MAX_BACKENDS] = {0};
        static int64_t d_splits = 0;
        d_n++;
        d_wall += ggml_time_us() - p_t0;
        d_in += p_in;
        d_splits += sched->n_splits;
        for (int b = 0; b < sched->n_backends; b++) {
            d_comp[b] += p_comp[b];
        }
        if (d_n == 32) {
            GGML_LOG_INFO("decode profile (32 graphs): %.2f ms per graph, %.0f splits, inputs %.2f ms",
                d_wall / 32000.0, d_splits / 32.0, d_in / 32000.0);
            for (int b = 0; b < sched->n_backends; b++) {
                GGML_LOG_INFO(", %s %.2f ms", ggml_backend_name(sched->backends[b]), d_comp[b] / 32000.0);
                d_comp[b] = 0;
            }
            GGML_LOG_INFO("\\n");
            d_n = 0; d_wall = 0; d_in = 0; d_splits = 0;
        }
    }

    if (prof && p_wn > 0) {"""
s = s.replace(old, new)
open(p, "w").write(s)
print("decode profiling added")
