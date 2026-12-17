// IQ3_S . Q8_K, AVX-512 VBMI + VNNI + GFNI.
// Block (110 bytes): fp16 d; uint8 idx[64]; uint8 idx_bit8[8]; uint8 signs[32]; uint8 scales[4] (two nibbles each).
// As IQ3_XXS, with nine-bit indexes (a 512-entry table), plain sign bits, and weights 1..15 that are the nibbles.
#include "common.inc"
#include "iq3.inc"
#include "multi.inc"
#include "unpack.inc"

    .section .rodata
#include "tables.inc"
    .p2align 6
idx_order:   .long 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15
nib_shift:   .long 0,4,8,12,16,20,24,28
dec_lo:      .byte 0,0,0,0,0x08,0x04,0x02,0x01
dec_hi:      .byte 0,0,0,0,0x80,0x40,0x20,0x10
one:         .long 1
fifteen:     .long 15
PAIR_TABLES

// out = 512-byte table lookup: t0..t3 hold the even 64-byte pieces, the odd ones come from memory
.macro LUT512 out, tab, t0, t1, t2, t3
    vmovdqa64 \out, zmm0
    vmovdqa64 zmm3, zmm0
    vmovdqa64 zmm4, zmm0
    vmovdqa64 zmm5, zmm0
    vpermi2b \out, \t0, [rip + \tab + 64]
    vpermi2b zmm3, \t1, [rip + \tab + 192]
    vpermi2b zmm4, \t2, [rip + \tab + 320]
    vpermi2b zmm5, \t3, [rip + \tab + 448]
    vmovdqu8 \out {k1}, zmm3
    vmovdqu8 zmm4 {k1}, zmm5
    vmovdqu8 \out {k6}, zmm4
.endm

KERNEL iq3_s, vbmi
    vpxord  zmm26, zmm26, zmm26
    vmovdqa64 zmm16, [rip + iq3s_a]
    vmovdqa64 zmm17, [rip + iq3s_a + 128]
    vmovdqa64 zmm18, [rip + iq3s_a + 256]
    vmovdqa64 zmm19, [rip + iq3s_a + 384]
    vmovdqa64 zmm20, [rip + iq3s_b]
    vmovdqa64 zmm21, [rip + iq3s_b + 128]
    vmovdqa64 zmm22, [rip + iq3s_b + 256]
    vmovdqa64 zmm23, [rip + iq3s_b + 384]
    vpbroadcastq zmm24, [rip + dec_lo]
    vpbroadcastq zmm25, [rip + dec_hi]
    vmovdqa64 ymm27, [rip + nib_shift]
    mov     eax, 15
    vpbroadcastd ymm28, eax
    mov     eax, 1
    vpbroadcastd ymm30, eax
    vmovdqa64 zmm31, [rip + idx_order]
    mov     eax, 0xff00
    kmovd   k7, eax
    vxorps  xmm14, xmm14, xmm14
    shr     edi, 8
    jz      2f
    .p2align 5
1:
    vmovdqu8 zmm0, [rcx + 2]
    kmovq   k6, [rcx + 66]                  // bit 8 of the 64 indexes
    vpmovb2m k1, zmm0                       // bit 7
    LUT512  zmm1, iq3s_a, zmm16, zmm17, zmm18, zmm19
    LUT512  zmm2, iq3s_b, zmm20, zmm21, zmm22, zmm23
    vpermd  zmm1, zmm31, zmm1
    vpermd  zmm2, zmm31, zmm2
    UNPACK_WEIGHTS 0
    vpbroadcastd ymm0, dword ptr [rcx + 106]
    vpsrlvd ymm0, ymm0, ymm27
    vpandd  ymm0, ymm0, ymm28
    vpaddd  ymm0, ymm0, ymm0
    vpord   ymm0, ymm0, ymm30               // 2*scale + 1
    vmovdqu [rsp - 96], ymm0
    kmovq   k2, [rcx + 74]
    kmovq   k3, [rcx + 82]
    kmovq   k4, [rcx + 90]
    kmovq   k5, [rcx + 98]
    vpxord  zmm15, zmm15, zmm15
    DOT64   zmm4, k2, 0
    DOT64   zmm5, k3, 1
    DOT64   zmm6, k4, 2
    DOT64   zmm7, k5, 3
    BLOCK_TO_FLOAT
    add     rcx, 110
    add     r9, Y_SIZE
    dec     edi
    jnz     1b
2:
    HSUM_TO_XMM0
    vmovss  [rsi], xmm0
    vzeroupper
    ret

// ---- several tokens, and rows for the tiles ----
.macro S_TABLES
    vmovdqa64 zmm16, [rip + iq3s_a]
    vmovdqa64 zmm17, [rip + iq3s_a + 128]
    vmovdqa64 zmm18, [rip + iq3s_a + 256]
    vmovdqa64 zmm19, [rip + iq3s_a + 384]
    vmovdqa64 zmm20, [rip + iq3s_b]
    vmovdqa64 zmm21, [rip + iq3s_b + 128]
    vmovdqa64 zmm22, [rip + iq3s_b + 256]
    vmovdqa64 zmm23, [rip + iq3s_b + 384]
    vpbroadcastq zmm24, [rip + dec_lo]
    vpbroadcastq zmm25, [rip + dec_hi]
    vmovdqa64 ymm27, [rip + nib_shift]
    vmovdqa64 zmm31, [rip + idx_order]
.endm
// block at rsi -> zmm4-7 = weights without sign, k2-k5 = signs, ymm0 = the eight scales, int32. Uses k1 and k6.
.macro S_DECODE
    vmovdqu8 zmm0, [rsi + 2]
    kmovq   k6, [rsi + 66]
    vpmovb2m k1, zmm0
    LUT512  zmm1, iq3s_a, zmm16, zmm17, zmm18, zmm19
    LUT512  zmm2, iq3s_b, zmm20, zmm21, zmm22, zmm23
    vpermd  zmm1, zmm31, zmm1
    vpermd  zmm2, zmm31, zmm2
    UNPACK_WEIGHTS 0
    vpbroadcastd ymm0, dword ptr [rsi + 106]
    vpsrlvd ymm0, ymm0, ymm27
    vpandd  ymm0, ymm0, dword ptr [rip + fifteen] {1to8}
    vpaddd  ymm0, ymm0, ymm0
    vpord   ymm0, ymm0, dword ptr [rip + one] {1to8}
    kmovq   k2, [rsi + 74]
    kmovq   k3, [rsi + 82]
    kmovq   k4, [rsi + 90]
    kmovq   k5, [rsi + 98]
.endm
.macro MULTI_S n
MULTI_BEGIN iq3_s, \n
    MULTI_PROLOGUE \n
    S_TABLES
    test    edi, edi
    jz      2f
    .p2align 5
1:
    S_DECODE
    kmovq   k6, [rip + high_words]
    PAIR_SCALES
    BLOCK_SCALE
    ALL_TOKENS \n, DOTS3
    add     rsi, 110
    add     rax, Y_SIZE
    dec     edi
    jnz     1b
2:
    MULTI_EPILOGUE \n
.endm
    .irp n, 2, 3, 4, 5, 6, 7, 8
    MULTI_S \n
    .endr

UNPACK_BEGIN iq3_s
    S_TABLES
    .p2align 5
1:
    S_DECODE
    vmovdqu [r9], ymm0
    STORE_SIGNED
    UNPACK_NEXT
    UNPACK_END

    .section .note.GNU-stack,"",@progbits
