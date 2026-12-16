// Writes the lookup tables the assembly kernels use, from llama.cpp's own (ggml-common.h), as GAS .byte lines.
//   cc -I$LLAMA/ggml/src -I$LLAMA/ggml/include gen_tables.c -o gen && ./gen > tables.inc
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

static void emit(const char * name, const uint8_t * b, int n) {
    printf("    .p2align 6\n%s:\n", name);
    for (int i = 0; i < n; i++) printf("%s%d%s", i % 16 ? "," : "    .byte ", b[i], i % 16 == 15 || i == n - 1 ? "\n" : "");
}

// IQ3_XXS weights are 8c+4 for c = 0..7, except that the last is 62 and not 60. A nibble holds c and a flag for
// that exception, so the weight is an affine function of the nibble's bits and one vgf2p8affineqb decodes it.
static int xxs_nibble(int v) {
    if (v == 62) return 7 | 8;
    if (v < 4 || v > 52 || (v - 4) % 8) { fprintf(stderr, "iq3_xxs: unexpected weight %d\n", v); exit(1); }
    return (v - 4) / 8;
}
static int s_nibble(int v) {
    if (v < 0 || v > 15) { fprintf(stderr, "iq3_s: unexpected weight %d\n", v); exit(1); }
    return v;
}

int main(void) {
    uint8_t a[512], b[512];
    for (int i = 0; i < 256; i++) {            // a: weights 0 and 1 of a group of four, b: weights 2 and 3
        const uint8_t * g = (const uint8_t *) &iq3xxs_grid[i];
        a[i] = xxs_nibble(g[0]) | xxs_nibble(g[1]) << 4;
        b[i] = xxs_nibble(g[2]) | xxs_nibble(g[3]) << 4;
    }
    emit("iq3xxs_a", a, 256); emit("iq3xxs_b", b, 256);
    for (int i = 0; i < 512; i++) {
        const uint8_t * g = (const uint8_t *) &iq3s_grid[i];
        a[i] = s_nibble(g[0]) | s_nibble(g[1]) << 4;
        b[i] = s_nibble(g[2]) | s_nibble(g[3]) << 4;
    }
    emit("iq3s_a", a, 512); emit("iq3s_b", b, 512);
    for (int i = 0; i < 128; i++) a[i] = i | (__builtin_popcount(i) & 1) << 7;   // 7 sign bits, the 8th makes the count even
    emit("even_signs", a, 128);
    emit("iq3xxs_grid32", (const uint8_t *) iq3xxs_grid, 1024);                  // the plain grid, for the gather variant
    return 0;
}
