#pragma once
#include <stddef.h>
#include <stdint.h>
#define QK 256
typedef void (*vec_dot_t)(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc);
typedef struct { float d; int8_t qs[QK]; int16_t bsums[QK / 16]; } q8k;   // ggml's block_q8_K

typedef struct { const char * name; int ggml_type; int block; const char * symbol; } type_info;
static const type_info TYPES[] = {
    { "iq3_xxs", 18,  98, "ggml_vec_dot_iq3_xxs_q8_K" },
    { "iq3_s",   21, 110, "ggml_vec_dot_iq3_s_q8_K"   },
    { "iq4_xs",  23, 136, "ggml_vec_dot_iq4_xs_q8_K"  },
};
enum { NTYPES = sizeof(TYPES) / sizeof(TYPES[0]) };

typedef struct { const char * type, * variant; vec_dot_t fn; } kernel;
#define KERNEL(t, v) void vd_##t##__##v(int, float *, size_t, const void *, size_t, const void *, size_t, int);
#include "registry.inc"
#undef KERNEL
#define KERNEL(t, v) { #t, #v, vd_##t##__##v },
static const kernel KERNELS[] = {
#include "registry.inc"
};
#undef KERNEL
enum { NKERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]) };

// one row against 2 to 8 tokens (kernels/multi.inc): the out[i] are the bits the one-token kernels give
typedef void (*multi_t)(int blocks, const void * x, const q8k * const * y, float * out);
enum { MULTI_MAX = 8 };
#define M1(t, n) void vm_##t##__##n(int, const void *, const q8k * const *, float *);
#define MULTI(t) M1(t, 2) M1(t, 3) M1(t, 4) M1(t, 5) M1(t, 6) M1(t, 7) M1(t, 8)
MULTI(iq3_xxs) MULTI(iq3_s) MULTI(iq4_xs)
#undef MULTI
#define MULTI(t) { NULL, NULL, vm_##t##__2, vm_##t##__3, vm_##t##__4, vm_##t##__5, vm_##t##__6, vm_##t##__7, vm_##t##__8 }
static const multi_t MULTIS[NTYPES][MULTI_MAX + 1] = { MULTI(iq3_xxs), MULTI(iq3_s), MULTI(iq4_xs) };   // as TYPES
#undef MULTI
#undef M1

// one block of each of n rows, for llama.cpp's tiles (kernels/unpack.inc): 256 bytes of weight + 128, 8 scales, 1 float
typedef struct { const void * x; size_t bx; uint8_t * q; size_t sq; int32_t * scales; size_t ss; float * d; } unpack_args;
void vu_iq3_xxs(int, const unpack_args *); void vu_iq3_s(int, const unpack_args *); void vu_iq4_xs(int, const unpack_args *);
static void (* const UNPACKS[NTYPES])(int, const unpack_args *) = { vu_iq3_xxs, vu_iq3_s, vu_iq4_xs };                    // as TYPES
// num_k blocks of each of n_rows rows, in the layout of llama.cpp's struct tiled_tile_src0
static inline void unpack_tile(int t, const void * x, size_t bx, int n_rows, int num_k, uint8_t * q, int32_t * scales, float * d) {
    for (int s = 0; s < num_k && n_rows > 0; s++) {
        const unpack_args a = { (const char *) x + s * TYPES[t].block, bx, q + s * QK, (size_t) num_k * QK,
                                scales + s * 8, (size_t) num_k * 32, d + s * 16 };
        UNPACKS[t](n_rows, &a);
    }
}

static inline int cpu_ok(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("gfni") && __builtin_cpu_supports("avx512dq");
}
