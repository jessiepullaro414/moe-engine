"""Adds GGML_SCHED_PROFILE timing to ggml_backend_sched_compute_splits (a measuring build only).

python3 sched_profile_patch.py ggml/src/ggml-backend.cpp

With GGML_SCHED_PROFILE set, the scheduler waits for each split's backend after its input copies,
its host-weight copies and its compute, and adds up the times; graphs that copied host weights
(prompt batches with op offload) print one line: splits, weight copies (count, bytes, ms, GB/s),
other input copies, compute per backend. The waits remove copy/compute overlap, so the total is
an upper bound of the unprofiled time.
"""
import sys

p = sys.argv[1]
s = open(p).read()

def rep(old, new):
    global s
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new)

rep("""    struct ggml_backend_sched_split * splits = sched->splits;

    int prev_backend_id = -1;
""", """    struct ggml_backend_sched_split * splits = sched->splits;

    int prev_backend_id = -1;

    static const bool prof = getenv("GGML_SCHED_PROFILE") != NULL;
    int64_t p_in = 0, p_w = 0, p_comp[GGML_SCHED_MAX_BACKENDS] = {0};
    size_t p_wbytes = 0;
    int p_wn = 0;
    const int64_t p_t0 = prof ? ggml_time_us() : 0;
    int64_t p_t = 0;
""")

rep("""        bool host_read_pending = false;
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {""",
"""        bool host_read_pending = false;
        if (prof) {
            ggml_backend_synchronize(split_backend);
            p_t = ggml_time_us();
        }
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {""")

rep("""        ggml_backend_sched_prefetch_inputs(sched, split_id);
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id];
            if (ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                ggml_backend_sched_copy_input(sched, split, input_id);
            }
        }
""", """        ggml_backend_sched_prefetch_inputs(sched, split_id);
        if (prof) {
            ggml_backend_synchronize(split_backend);
            const int64_t t = ggml_time_us();
            p_in += t - p_t;
            p_t = t;
        }
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id];
            if (ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                ggml_backend_sched_copy_input(sched, split, input_id);
                if (prof) {
                    p_wbytes += ggml_nbytes(input);
                    p_wn++;
                }
            }
        }
        if (prof) {
            ggml_backend_synchronize(split_backend);
            const int64_t t = ggml_time_us();
            p_w += t - p_t;
            p_t = t;
        }
""")

rep("""        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {""",
"""        if (prof) {
            ggml_backend_synchronize(split_backend);
            p_comp[split_backend_id] += ggml_time_us() - p_t;
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {""")

rep("""        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
}
""", """        prev_backend_id = split_backend_id;
    }

    if (prof && p_wn > 0) {
        GGML_LOG_INFO("sched profile: %d splits, %.0f ms: weight copies %d (%.2f GB) %.0f ms = %.2f GB/s, other inputs %.0f ms",
            sched->n_splits, (ggml_time_us() - p_t0) / 1000.0, p_wn, p_wbytes / 1e9, p_w / 1000.0,
            p_wbytes / 1e3 / (p_w > 0 ? p_w : 1), p_in / 1000.0);
        for (int b = 0; b < sched->n_backends; b++) {
            GGML_LOG_INFO(", %s %.0f ms", ggml_backend_name(sched->backends[b]), p_comp[b] / 1000.0);
        }
        GGML_LOG_INFO("\\n");
    }

    return GGML_STATUS_SUCCESS;
}
""")

open(p, "w").write(s)
print("profiling patch applied")
