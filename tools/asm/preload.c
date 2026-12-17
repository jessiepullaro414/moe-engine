// Swaps our kernels into an unmodified llama.cpp: its function table points at the exported names
// ggml_vec_dot_*, so a library loaded first wins.
//   LD_PRELOAD=build/libasmkernels.so llama-server ...
//   ASM_KERNELS=iq3_xxs:vbmi,iq3_s:vbmi     which to swap (default: the variant "vbmi" of every type)
//   ASM_KERNELS=none                        loaded, but the engine's own kernels run (the control arm)
// A llama.cpp with our patch expert-tiles also hands over tiles of 16 rows and several tokens, for the kernels that
// take 2 to 8 tokens at once. Without the patch nothing calls ggml_vec_dot_tile and all else works as before.
// With our patch tile-unpack, llama.cpp's own 16 x 16 tiles (8 or more tokens) get their weights from our decoders.
//   ASM_UNPACK=0                            refuse that (the control arm)
//   ASM_MULTI=0                             refuse the tiles (the control arm)
//   ASM_HIST=1                              count how many tokens share an expert; printed at exit
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdbool.h>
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

// n weights a row, nx rows of x that lie bx bytes apart, ny tokens; dst[j][i] = x row i . y[j]. False: not done, do it yourself.
static atomic_int tiles;            // 0 not decided, 1 on, 2 off
static atomic_long hist[33];
static void print_hist(void) {
    double all = 0; for (int i = 1; i < 33; i++) all += i * (double) hist[i];
    fprintf(stderr, "asm kernels: products by tokens that share the expert\n");
    for (int i = 1; i < 33; i++) if (hist[i]) fprintf(stderr, "  %2d%s %5.1f%%\n", i, i == 32 ? "+" : " ", 100 * i * hist[i] / all);
}
__attribute__((visibility("default")))
bool ggml_vec_dot_tile(int type, int n, const void * x, size_t bx, int nx, const void * const * y, int ny, float * const * dst) {
    int on = atomic_load_explicit(&tiles, memory_order_relaxed);
    if (__builtin_expect(!on, 0)) {
        const char * multi = getenv("ASM_MULTI"), * want = getenv("ASM_KERNELS");
        on = cpu_ok() && !(multi && !atoi(multi)) && !want ? 1 : 2;
        int none = 0;
        if (atomic_compare_exchange_strong(&tiles, &none, on)) {
            fprintf(stderr, "asm kernels: several tokens at once: %s\n", on == 1 ? "on" : "off");
            if (getenv("ASM_HIST")) { hist[0] = 1; atexit(print_hist); }
        }
    }
    if (atomic_load_explicit(&hist[0], memory_order_relaxed)) atomic_fetch_add(&hist[ny < 32 ? ny : 32], nx);
    if (on != 1 || ny < 2 || n % QK) return false;
    int t = 0; while (t < NTYPES && TYPES[t].ggml_type != type) t++;
    if (t == NTYPES) return false;
    for (int j = 0; j < ny; ) {
        int c = ny - j;                                             // 9 is 5 + 4 and not 8 + 1: one alone costs the most
        if (c > MULTI_MAX) c = c < 2 * MULTI_MAX ? (c + 1) / 2 : MULTI_MAX;
        for (int i = 0; i < nx; i++) {
            float out[MULTI_MAX];
            MULTIS[t][c](n / QK, (const char *) x + i * bx, (const q8k * const *) y + j, out);
            for (int k = 0; k < c; k++) dst[j + k][i] = out[k];
        }
        j += c;
    }
    return true;
}

// One tile's weights for ggml-cpu/tiled. False: not done, do it yourself.
__attribute__((visibility("default")))
bool ggml_tile_unpack(int type, const void * x, size_t bx, int n_rows, int num_k, uint8_t * q, int32_t * scales, float * d) {
    static atomic_int state;        // 0 not decided, 1 on, 2 off
    int on = atomic_load_explicit(&state, memory_order_relaxed);
    if (__builtin_expect(!on, 0)) {
        const char * unpack = getenv("ASM_UNPACK");
        on = cpu_ok() && !(unpack && !atoi(unpack)) && !getenv("ASM_KERNELS") ? 1 : 2;
        int none = 0;
        if (atomic_compare_exchange_strong(&state, &none, on)) fprintf(stderr, "asm kernels: unpacking for the tiles: %s\n", on == 1 ? "on" : "off");
    }
    if (on != 1) return false;
    int t = 0; while (t < NTYPES && TYPES[t].ggml_type != type) t++;
    if (t == NTYPES) return false;
    unpack_tile(t, x, bx, n_rows, num_k, q, scales, d);
    return true;
}
