// IQ4_XS . Q8_K, AVX-512 VBMI + VNNI.
// Block (136 bytes): fp16 d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128] (per 32 weights: 16 low nibbles,
// then 16 high ones). A nibble picks one of 16 signed weights; nibbles 0-7 are the negative ones.
#include "common.inc"
#include "multi.inc"
#include "unpack.inc"

    .section .rodata
    .p2align 6
abs_weight:  .rept 4
             .byte 127,104,83,65,49,35,22,10,1,13,25,38,53,69,89,113
             .endr
plus_128:    .rept 4                         // the signed weights + 128
             .byte 1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241
             .endr
nib_shift64: .quad 0,0,4,4,0,0,4,4
lo_shift:    .long 0,4,8,12,16,20,24,28
hi_shift:    .long 12,14,16,18,20,22,24,26  // scales_h is the upper half of the block's first dword
scale_q0:    .rept 16
             .short 0
             .endr
             .rept 16
             .short 2
             .endr
scale_q1:    .rept 16
             .short 4
             .endr
             .rept 16
             .short 6
             .endr
scale_q2:    .rept 16
             .short 8
             .endr
             .rept 16
             .short 10
             .endr
scale_q3:    .rept 16
             .short 12
             .endr
             .rept 16
             .short 14
             .endr
fifteen:     .long 15
x30:         .long 0x30
thirty_two:  .long 32
eight:       .byte 8
    .p2align 5
dup_word:    .rept 2
             .byte 0,1,0,1,4,5,4,5,8,9,8,9,12,13,12,13
             .endr

.macro XS64 q
    vbroadcasti32x4 zmm0, [rcx + 8 + 32*\q]
    vbroadcasti64x2 zmm0 {k6}, [rcx + 24 + 32*\q]   // nibble sources 0 0 1 1
    vpsrlvq zmm0, zmm0, zmm17
    vptestnmb k1, zmm0, zmm18               // nibble < 8: a negative weight
    vpermb  zmm1, zmm0, zmm16               // |weight|; the table repeats, so the index's upper bits don't matter
    vmovdqu8 zmm2, [r9 + Y_QS + 64*\q]
    vpsubb  zmm2 {k1}, zmm26, zmm2
    vpmaddubsw zmm1, zmm1, zmm2
    vpbroadcastd zmm3, dword ptr [rsp - 96 + 8*\q]
    vpbroadcastd zmm3 {k7}, dword ptr [rsp - 92 + 8*\q]
    vpdpwssd zmm15, zmm1, zmm3
.endm

KERNEL iq4_xs, vbmi
    vpxord  zmm26, zmm26, zmm26
    vmovdqa64 zmm16, [rip + abs_weight]
    vmovdqa64 zmm17, [rip + nib_shift64]
    mov     eax, 8
    vpbroadcastb zmm18, eax
    vmovdqa64 ymm19, [rip + lo_shift]
    vmovdqa64 ymm20, [rip + hi_shift]
    mov     eax, 15
    vpbroadcastd ymm21, eax
    mov     eax, 0x30
    vpbroadcastd ymm22, eax
    mov     eax, 32
    vpbroadcastd ymm23, eax
    vmovdqa64 ymm24, [rip + dup_word]
    mov     eax, 0xff00
    kmovd   k7, eax                         // upper eight dwords
    mov     eax, 0xf0
    kmovd   k6, eax                         // upper four qwords
    vxorps  xmm14, xmm14, xmm14
    shr     edi, 8
    jz      2f
    .p2align 5
1:
    vpbroadcastd ymm0, dword ptr [rcx + 4]
    vpbroadcastd ymm1, dword ptr [rcx]
    vpsrlvd ymm0, ymm0, ymm19
    vpsrlvd ymm1, ymm1, ymm20
    vpandd  ymm0, ymm0, ymm21
    vpandd  ymm1, ymm1, ymm22
    vpord   ymm0, ymm0, ymm1
    vpsubd  ymm0, ymm0, ymm23               // six-bit scale - 32
    vpshufb ymm0, ymm0, ymm24               // in both int16 halves
    vmovdqu [rsp - 96], ymm0
    vpxord  zmm15, zmm15, zmm15
    XS64    0
    XS64    1
    XS64    2
    XS64    3
    BLOCK_TO_FLOAT
    add     rcx, 136
    add     r9, Y_SIZE
    dec     edi
    jnz     1b
2:
    HSUM_TO_XMM0
    vmovss  [rsi], xmm0
    vzeroupper
    ret

// ---- several tokens ----
// Weights up to 127 leave no room for the packing of the 3-bit kernels: 8 uops on port 0 a token and block.
.macro XS_WEIGHTS q, w, k
    vbroadcasti32x4 zmm0, [rsi + 8 + 32*\q]
    vbroadcasti64x2 zmm0 {k6}, [rsi + 24 + 32*\q]
    vpsrlvq zmm0, zmm0, zmm17
    vptestnmb \k, zmm0, zmm18
    vpermb  \w, zmm0, zmm16
.endm
.macro DOT4 out, y, q, w, k, s
    vmovdqu8 zmm0, [\y + rax + Y_QS + 64*\q]
    vpsubb  zmm0 {\k}, zmm26, zmm0
    vpmaddubsw zmm0, \w, zmm0
    vpdpwssd \out, zmm0, \s
.endm
.macro DOTS4 out, y
    vpxord  \out, \out, \out
    DOT4    \out, \y, 0, zmm4, k2, zmm27
    DOT4    \out, \y, 1, zmm5, k3, zmm28
    DOT4    \out, \y, 2, zmm6, k4, zmm29
    DOT4    \out, \y, 3, zmm7, k5, zmm31
.endm
.macro XS_SCALE_CONSTANTS
    vmovdqa64 ymm19, [rip + lo_shift]
    vmovdqa64 ymm20, [rip + hi_shift]
    vpbroadcastd ymm21, dword ptr [rip + fifteen]
    vpbroadcastd ymm22, dword ptr [rip + x30]
    vpbroadcastd ymm23, dword ptr [rip + thirty_two]
.endm
.macro XS_SCALES
    vpbroadcastd ymm0, dword ptr [rsi + 4]
    vpbroadcastd ymm1, dword ptr [rsi]
    vpsrlvd ymm0, ymm0, ymm19
    vpsrlvd ymm1, ymm1, ymm20
    vpandd  ymm0, ymm0, ymm21
    vpandd  ymm1, ymm1, ymm22
    vpord   ymm0, ymm0, ymm1
    vpsubd  ymm0, ymm0, ymm23               // six-bit scale - 32, int32
.endm
.macro MULTI_XS n
MULTI_BEGIN iq4_xs, \n
    MULTI_PROLOGUE \n
    vmovdqa64 zmm16, [rip + abs_weight]
    vmovdqa64 zmm17, [rip + nib_shift64]
    vpbroadcastb zmm18, byte ptr [rip + eight]
    XS_SCALE_CONSTANTS
    vmovdqa64 zmm24, [rip + scale_q0]
    vmovdqa64 zmm11, [rip + scale_q1]
    vmovdqa64 zmm12, [rip + scale_q2]
    vmovdqa64 zmm9, [rip + scale_q3]
    mov     edx, 0xf0                       // the pointers are loaded, rdx is free
    kmovd   k6, edx
    test    edi, edi
    jz      2f
    .p2align 5
1:
    XS_WEIGHTS 0, zmm4, k2
    XS_WEIGHTS 1, zmm5, k3
    XS_WEIGHTS 2, zmm6, k4
    XS_WEIGHTS 3, zmm7, k5
    XS_SCALES
    vpermw  zmm27, zmm24, zmm0              // both int16 halves: scale 2q in the lower eight lanes, 2q + 1 above
    vpermw  zmm28, zmm11, zmm0
    vpermw  zmm29, zmm12, zmm0
    vpermw  zmm31, zmm9, zmm0
    vpbroadcastw ymm10, word ptr [rsi]
    vcvtph2ps zmm10, ymm10
    ALL_TOKENS \n, DOTS4
    add     rsi, 136
    add     rax, Y_SIZE
    dec     edi
    jnz     1b
2:
    MULTI_EPILOGUE \n
.endm
    .irp n, 2, 3, 4, 5, 6, 7, 8
    MULTI_XS \n
    .endr

// ---- rows for the tiles ----
.macro XS_UNPACK64 q
    vbroadcasti32x4 zmm0, [rsi + 8 + 32*\q]
    vbroadcasti64x2 zmm0 {k6}, [rsi + 24 + 32*\q]
    vpsrlvq zmm0, zmm0, zmm17
    vpermb  zmm0, zmm0, zmm16
    vmovdqu64 [rcx + 64*\q], zmm0
.endm
UNPACK_BEGIN iq4_xs
    vmovdqa64 zmm16, [rip + plus_128]
    vmovdqa64 zmm17, [rip + nib_shift64]
    XS_SCALE_CONSTANTS
    mov     eax, 0xf0
    kmovd   k6, eax
    .p2align 5
1:
    XS_UNPACK64 0
    XS_UNPACK64 1
    XS_UNPACK64 2
    XS_UNPACK64 3
    XS_SCALES
    vmovdqu [r9], ymm0
    UNPACK_NEXT
    UNPACK_END

    .section .note.GNU-stack,"",@progbits
