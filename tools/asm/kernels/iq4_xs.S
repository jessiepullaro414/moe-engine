// IQ4_XS . Q8_K, AVX-512 VBMI + VNNI.
// Block (136 bytes): fp16 d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128] (per 32 weights: 16 low nibbles,
// then 16 high ones). A nibble picks one of 16 signed weights; nibbles 0-7 are the negative ones.
#include "common.inc"

    .section .rodata
    .p2align 6
abs_weight:  .rept 4
             .byte 127,104,83,65,49,35,22,10,1,13,25,38,53,69,89,113
             .endr
nib_shift64: .quad 0,0,4,4,0,0,4,4
lo_shift:    .long 0,4,8,12,16,20,24,28
hi_shift:    .long 12,14,16,18,20,22,24,26  // scales_h is the upper half of the block's first dword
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
    .section .note.GNU-stack,"",@progbits
