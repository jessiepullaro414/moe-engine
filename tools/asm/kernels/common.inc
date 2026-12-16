// Shared by every kernel. Intel syntax, System V ABI, ggml's vec_dot signature:
//   void f(int n, float *s, size_t bs, const void *x, size_t bx, const void *y, size_t by, int nrc)
//          edi    rsi       rdx        rcx            r8         r9            stack      stack
// bs, bx, by and nrc are not used (nrc is always 1 for these types). Leaf functions: scratch is in the red zone.
//
// KERNEL type, variant   defines vd_<type>__<variant>. The Makefile finds these lines and registers them.
    .intel_syntax noprefix

.macro KERNEL type, variant
    .text
    .p2align 6
    .globl vd_\type\()__\variant
    .type vd_\type\()__\variant, @function
vd_\type\()__\variant:
    endbr64
.endm

// block_q8_K: float d; int8 qs[256]; int16 bsums[16]
    .equ Y_D, 0
    .equ Y_QS, 4
    .equ Y_SIZE, 292

// The end of a 256-weight block. zmm15 = 16 int32 sums, acc = ymm14, x block at rcx, y block at r9.
// Folding the two halves gives the same eight lanes as ggml's AVX2 code, so the floats round the same way.
.macro BLOCK_TO_FLOAT
    vextracti64x4 ymm13, zmm15, 1
    vpaddd  ymm15, ymm15, ymm13
    vcvtdq2ps ymm15, ymm15
    movzx   eax, word ptr [rcx]
    vmovd   xmm13, eax
    vcvtph2ps xmm13, xmm13
    vmulss  xmm13, xmm13, dword ptr [r9 + Y_D]
    vbroadcastss ymm13, xmm13
    vfmadd231ps ymm14, ymm13, ymm15
.endm

// *s = sum of ymm14, in ggml's order
.macro HSUM_TO_XMM0
    vextractf128 xmm0, ymm14, 1
    vaddps  xmm0, xmm0, xmm14
    vmovhlps xmm1, xmm0, xmm0
    vaddps  xmm0, xmm0, xmm1
    vmovshdup xmm1, xmm0
    vaddss  xmm0, xmm0, xmm1
.endm
