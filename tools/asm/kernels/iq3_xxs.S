// IQ3_XXS . Q8_K, AVX-512 VBMI + VNNI + GFNI.
// Block (98 bytes): fp16 d; uint8 idx[64]; uint32 ss[8] (four 7-bit sign indexes and a 4-bit scale each).
// Each idx picks four weights from a 256-entry table. ggml loads them one by one from memory; here all 64 of a
// block are looked up at once in registers (the table is 2 x 256 bytes once each weight is packed in a nibble).
#include "common.inc"
#include "iq3.inc"
#include "multi.inc"
#include "unpack.inc"

    .section .rodata
#include "tables.inc"
    .p2align 6
idx_order:   .long 0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15
sign_fields: .rept 4
             .byte 0,7,14,21,32,39,46,53
             .endr
// weight = c2<<5 | c1<<4 | c0<<3 | 1<<2 | e<<1 for a nibble e:c2:c1:c0; the 1<<2 is the affine constant
// byte i of a matrix (from the top) is the mask of input bits whose parity is output bit i
dec_lo:      .byte 0,0,0x04,0x02,0x01,0,0x08,0
dec_hi:      .byte 0,0,0x40,0x20,0x10,0,0x80,0
quarter:     .float 0.25
one:         .long 1
PAIR_TABLES

.macro XXS_SIGNS_AND_SCALES
    vmovdqu ymm0, [rcx + 66]
    vpmultishiftqb ymm1, ymm27, ymm0        // 32 seven-bit indexes
    vpermi2b zmm1, zmm28, zmm29             // -> 32 bytes of signs (bit 7 of the index is ignored)
    vpsrld  ymm0, ymm0, 28
    vpaddd  ymm0, ymm0, ymm0
    vpord   ymm0, ymm0, ymm30               // 2*scale + 1
    vmovdqu [rsp - 64], ymm1
    vmovdqu [rsp - 96], ymm0
    kmovq   k2, [rsp - 64]
    kmovq   k3, [rsp - 56]
    kmovq   k4, [rsp - 48]
    kmovq   k5, [rsp - 40]
.endm

.macro XXS_CONSTANTS
    vpxord  zmm26, zmm26, zmm26
    vmovdqa64 ymm27, [rip + sign_fields]
    vmovdqa64 zmm28, [rip + even_signs]
    vmovdqa64 zmm29, [rip + even_signs + 64]
    mov     eax, 1
    vpbroadcastd ymm30, eax
    mov     eax, 0xff00
    kmovd   k7, eax
    vxorps  xmm14, xmm14, xmm14
.endm

.macro XXS_DOTS
    vpxord  zmm15, zmm15, zmm15
    DOT64   zmm4, k2, 0
    DOT64   zmm5, k3, 1
    DOT64   zmm6, k4, 2
    DOT64   zmm7, k5, 3
    BLOCK_TO_FLOAT
.endm

KERNEL iq3_xxs, vbmi
    XXS_CONSTANTS
    vmovdqa64 zmm16, [rip + iq3xxs_a]
    vmovdqa64 zmm17, [rip + iq3xxs_a + 64]
    vmovdqa64 zmm18, [rip + iq3xxs_a + 128]
    vmovdqa64 zmm19, [rip + iq3xxs_a + 192]
    vmovdqa64 zmm20, [rip + iq3xxs_b]
    vmovdqa64 zmm21, [rip + iq3xxs_b + 64]
    vmovdqa64 zmm22, [rip + iq3xxs_b + 128]
    vmovdqa64 zmm23, [rip + iq3xxs_b + 192]
    vpbroadcastq zmm24, [rip + dec_lo]
    vpbroadcastq zmm25, [rip + dec_hi]
    vmovdqa64 zmm31, [rip + idx_order]
    shr     edi, 8
    jz      2f
    .p2align 5
1:
    vpermd  zmm0, zmm31, [rcx + 2]
    vpmovb2m k1, zmm0
    vmovdqa64 zmm1, zmm0
    vmovdqa64 zmm2, zmm0
    vmovdqa64 zmm3, zmm0
    vpermi2b zmm1, zmm16, zmm17
    vpermi2b zmm3, zmm18, zmm19
    vpermi2b zmm2, zmm20, zmm21
    vpermi2b zmm0, zmm22, zmm23
    vmovdqu8 zmm1 {k1}, zmm3
    vmovdqu8 zmm2 {k1}, zmm0
    UNPACK_WEIGHTS 4
    XXS_SIGNS_AND_SCALES
    XXS_DOTS
    add     rcx, 98
    add     r9, Y_SIZE
    dec     edi
    jnz     1b
2:
    HSUM_TO_XMM0
    vmulss  xmm0, xmm0, dword ptr [rip + quarter]
    vmovss  [rsi], xmm0
    vzeroupper
    ret

.macro GATHER64 out, q
    vpmovzxbd zmm0, xmmword ptr [rcx + 2 + 16*\q]
    kxnorw  k1, k1, k1
    vpxord  \out, \out, \out
    vpgatherdd \out {k1}, [rdx + zmm0*4]
.endm

// The obvious AVX-512 version, for comparison: the same arithmetic, the weights fetched with gathers.
KERNEL iq3_xxs, gather
    XXS_CONSTANTS
    lea     rdx, [rip + iq3xxs_grid32]
    shr     edi, 8
    jz      2f
    .p2align 5
1:
    GATHER64 zmm4, 0
    GATHER64 zmm5, 1
    GATHER64 zmm6, 2
    GATHER64 zmm7, 3
    XXS_SIGNS_AND_SCALES
    XXS_DOTS
    add     rcx, 98
    add     r9, Y_SIZE
    dec     edi
    jnz     1b
2:
    HSUM_TO_XMM0
    vmulss  xmm0, xmm0, dword ptr [rip + quarter]
    vmovss  [rsi], xmm0
    vzeroupper
    ret

// ---- several tokens, and rows for the tiles ----
.macro XXS_TABLES
    vmovdqa64 zmm16, [rip + iq3xxs_a]
    vmovdqa64 zmm17, [rip + iq3xxs_a + 64]
    vmovdqa64 zmm18, [rip + iq3xxs_a + 128]
    vmovdqa64 zmm19, [rip + iq3xxs_a + 192]
    vmovdqa64 zmm20, [rip + iq3xxs_b]
    vmovdqa64 zmm21, [rip + iq3xxs_b + 64]
    vmovdqa64 zmm22, [rip + iq3xxs_b + 128]
    vmovdqa64 zmm23, [rip + iq3xxs_b + 192]
    vpbroadcastq zmm24, [rip + dec_lo]
    vpbroadcastq zmm25, [rip + dec_hi]
    vmovdqa64 ymm27, [rip + sign_fields]
    vmovdqa64 zmm28, [rip + even_signs]
    vmovdqa64 zmm29, [rip + even_signs + 64]
    vmovdqa64 zmm31, [rip + idx_order]
.endm
// block at rsi -> zmm4-7 = weights without sign, k2-k5 = signs, ymm0 = the eight scales, int32
.macro XXS_DECODE
    vpermd  zmm0, zmm31, [rsi + 2]
    vpmovb2m k1, zmm0
    vmovdqa64 zmm1, zmm0
    vmovdqa64 zmm2, zmm0
    vmovdqa64 zmm3, zmm0
    vpermi2b zmm1, zmm16, zmm17
    vpermi2b zmm3, zmm18, zmm19
    vpermi2b zmm2, zmm20, zmm21
    vpermi2b zmm0, zmm22, zmm23
    vmovdqu8 zmm1 {k1}, zmm3
    vmovdqu8 zmm2 {k1}, zmm0
    UNPACK_WEIGHTS 4
    vmovdqu ymm0, [rsi + 66]
    vpmultishiftqb ymm1, ymm27, ymm0
    vpermi2b zmm1, zmm28, zmm29             // 32 bytes of signs
    vpsrld  ymm0, ymm0, 28
    vpaddd  ymm0, ymm0, ymm0
    vpord   ymm0, ymm0, dword ptr [rip + one] {1to8}
    vmovdqu [rsp - 64], ymm1
    kmovq   k2, [rsp - 64]
    kmovq   k3, [rsp - 56]
    kmovq   k4, [rsp - 48]
    kmovq   k5, [rsp - 40]
.endm
.macro MULTI_XXS n
MULTI_BEGIN iq3_xxs, \n
    MULTI_PROLOGUE \n
    XXS_TABLES
    kmovq   k6, [rip + high_words]
    test    edi, edi
    jz      2f
    .p2align 5
1:
    XXS_DECODE
    PAIR_SCALES
    BLOCK_SCALE
    ALL_TOKENS \n, DOTS3
    add     rsi, 98
    add     rax, Y_SIZE
    dec     edi
    jnz     1b
2:
    MULTI_EPILOGUE \n, quarter
.endm
    .irp n, 2, 3, 4, 5, 6, 7, 8
    MULTI_XXS \n
    .endr

UNPACK_BEGIN iq3_xxs
    XXS_TABLES
    .p2align 5
1:
    XXS_DECODE
    vmovdqu [r9], ymm0
    STORE_SIGNED
    UNPACK_NEXT quarter
    UNPACK_END

    .section .note.GNU-stack,"",@progbits
