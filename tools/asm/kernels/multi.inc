// One row of weights against 2 to 8 tokens' activations: a block is decoded once, then multiplied with each token.
//   void vm_<type>__<N>(int blocks, const void *x, const block_q8_K *const *y, float *out)
//                       edi         rsi            rdx                         rcx
// Same integers, same float lanes, same order of additions as the one-token kernels, so the same bits.
//
// After a decode: zmm4-7 = 256 weights without sign, k2-k5 = where they are negative, zmm10 = the block's scale d.
// The running sums are zmm13, zmm14, zmm15 and zmm30, two tokens in each (the first in the lower half).
// zmm26 = 0, k7 = 0xff00. rax = offset of the current block in every y.

.macro MULTI_PROLOGUE n
    endbr64
    .if \n > 4
    push r12
    push r13
    push r14
    push r15
    .endif
    mov r8, [rdx]
    mov r9, [rdx + 8]
    .if \n > 2
    mov r10, [rdx + 16]
    .endif
    .if \n > 3
    mov r11, [rdx + 24]
    .endif
    .if \n > 4
    mov r12, [rdx + 32]
    .endif
    .if \n > 5
    mov r13, [rdx + 40]
    .endif
    .if \n > 6
    mov r14, [rdx + 48]
    .endif
    .if \n > 7
    mov r15, [rdx + 56]
    .endif
    mov     eax, 0xff00
    kmovd   k7, eax
    xor     eax, eax
    vpxord  zmm26, zmm26, zmm26
    vxorps  xmm13, xmm13, xmm13
    vxorps  xmm14, xmm14, xmm14
    vxorps  xmm15, xmm15, xmm15
    vpxord  zmm30, zmm30, zmm30
.endm

// two tokens' 16 int32 sums in zmm3 and zmm8 -> floats, added to acc
.macro PAIR_TO_FLOAT acc, ya, yb
    vshufi64x2 zmm0, zmm3, zmm8, 0x44
    vshufi64x2 zmm1, zmm3, zmm8, 0xee
    vpaddd  zmm0, zmm0, zmm1
    vcvtdq2ps zmm0, zmm0
    vbroadcastss zmm1, dword ptr [\ya + rax + Y_D]
    vbroadcastss zmm1 {k7}, dword ptr [\yb + rax + Y_D]
    vmulps  zmm1, zmm1, zmm10
    vfmadd231ps \acc, zmm1, zmm0
.endm
.macro LAST_TO_FLOAT acc, y
    vextracti64x4 ymm1, zmm3, 1
    vpaddd  ymm0, ymm3, ymm1
    vcvtdq2ps ymm0, ymm0
    vmulps  ymm1, ymm10, dword ptr [\y + rax + Y_D] {1to8}
    vfmadd231ps \acc, zmm1, zmm0             // the upper half adds 0 * 0
.endm

// DOTS is the type's macro for one token: DOTS out, y
.macro ALL_TOKENS n, DOTS
    \DOTS zmm3, r8
    \DOTS zmm8, r9
    PAIR_TO_FLOAT zmm13, r8, r9
    .if \n > 3
    \DOTS zmm3, r10
    \DOTS zmm8, r11
    PAIR_TO_FLOAT zmm14, r10, r11
    .elseif \n == 3
    \DOTS zmm3, r10
    LAST_TO_FLOAT zmm14, r10
    .endif
    .if \n > 5
    \DOTS zmm3, r12
    \DOTS zmm8, r13
    PAIR_TO_FLOAT zmm15, r12, r13
    .elseif \n == 5
    \DOTS zmm3, r12
    LAST_TO_FLOAT zmm15, r12
    .endif
    .if \n > 7
    \DOTS zmm3, r14
    \DOTS zmm8, r15
    PAIR_TO_FLOAT zmm30, r14, r15
    .elseif \n == 7
    \DOTS zmm3, r14
    LAST_TO_FLOAT zmm30, r14
    .endif
.endm

// out[i], out[i+1] = the two halves of acc, each summed in ggml's order (times FACTOR if the type has one)
.macro STORE_HALF i, FACTOR:vararg
    vextractf128 xmm2, ymm1, 1
    vaddps  xmm1, xmm2, xmm1
    vmovhlps xmm2, xmm1, xmm1
    vaddps  xmm1, xmm1, xmm2
    vmovshdup xmm2, xmm1
    vaddss  xmm1, xmm1, xmm2
    .ifnb \FACTOR
    vmulss  xmm1, xmm1, dword ptr [rip + \FACTOR]
    .endif
    vmovss  [rcx + 4*\i], xmm1
.endm
.macro STORE_PAIR acc, i, n, FACTOR:vararg
    .if \n > \i
    vextractf64x4 ymm1, \acc, 0
    STORE_HALF \i, \FACTOR
    .endif
    .if \n > \i + 1
    vextractf64x4 ymm1, \acc, 1
    STORE_HALF (\i + 1), \FACTOR
    .endif
.endm
.macro MULTI_EPILOGUE n, FACTOR:vararg
    STORE_PAIR zmm13, 0, \n, \FACTOR
    STORE_PAIR zmm14, 2, \n, \FACTOR
    STORE_PAIR zmm15, 4, \n, \FACTOR
    STORE_PAIR zmm30, 6, \n, \FACTOR
    .if \n > 4
    pop r15
    pop r14
    pop r13
    pop r12
    .endif
    vzeroupper
    ret
.endm

.macro MULTI_BEGIN type, n
    .text
    .p2align 6
    .globl vm_\type\()__\n
    .type vm_\type\()__\n, @function
vm_\type\()__\n:
.endm
