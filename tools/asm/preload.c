// Swaps our kernels into an unmodified llama.cpp: its function table points at the exported names
// ggml_vec_dot_*, so a library loaded first wins.
//   LD_PRELOAD=build/libasmkernels.so llama-server ...
//   ASM_KERNELS=iq3_xxs:vbmi,iq3_s:vbmi     which to swap (default: the variant "vbmi" of every type)
//   ASM_KERNELS=none                        loaded, but the engine's own kernels run (the control arm)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "harness.h"

static vec_dot_t active[NTYPES];

static void resolve(int t) {
    const char * want = getenv("ASM_KERNELS");
    vec_dot_t fn = NULL;
    if (cpu_ok()) {
        for (int k = 0; k < NKERNELS && !fn; k++) {
            char pair[64];
            if (strcmp(KERNELS[k].type, TYPES[t].name)) continue;
            snprintf(pair, sizeof pair, "%s:%s", KERNELS[k].type, KERNELS[k].variant);
            if (want ? strstr(want, pair) != NULL : !strcmp(KERNELS[k].variant, "vbmi")) {
                fn = KERNELS[k].fn;
                fprintf(stderr, "asm kernels: %s\n", pair);
            }
        }
    }
    if (!fn) {
        fn = (vec_dot_t) dlsym(RTLD_NEXT, TYPES[t].symbol);
        if (!fn) { fprintf(stderr, "asm kernels: %s not found\n", TYPES[t].symbol); abort(); }
        fprintf(stderr, "asm kernels: %s: the engine's own\n", TYPES[t].name);
    }
    __atomic_store_n(&active[t], fn, __ATOMIC_RELEASE);
}

#define WRAP(i, sym) \
    __attribute__((visibility("default"))) \
    void sym(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc) { \
        if (__builtin_expect(!active[i], 0)) resolve(i); \
        active[i](n, s, bs, x, bx, y, by, nrc); \
    }
WRAP(0, ggml_vec_dot_iq3_xxs_q8_K)
WRAP(1, ggml_vec_dot_iq3_s_q8_K)
WRAP(2, ggml_vec_dot_iq4_xs_q8_K)
