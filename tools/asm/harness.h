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

static inline int cpu_ok(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("gfni") && __builtin_cpu_supports("avx512dq");
}
