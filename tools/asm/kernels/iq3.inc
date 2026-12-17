// Shared by the two 3-bit kernels: from decoded table bytes to a block's sum.

// zmm1 = A bytes, zmm2 = B bytes, one of each per group of four weights, with the groups already in the order
// 0-3 16-19 32-35 48-51 | 4-7 ... so that the in-lane unpacks below put all 256 weights in order.
// zmm24/zmm25 = affine matrices that decode the low and the high nibble. Out: zmm4..zmm7 = 256 unsigned weights.
.macro UNPACK_WEIGHTS bias
    vpunpcklbw zmm3, zmm1, zmm2
    vpunpckhbw zmm8, zmm1, zmm2
    vgf2p8affineqb zmm9,  zmm3, zmm24, \bias
    vgf2p8affineqb zmm10, zmm3, zmm25, \bias
    vgf2p8affineqb zmm11, zmm8, zmm24, \bias
    vgf2p8affineqb zmm12, zmm8, zmm25, \bias
    vpunpcklbw zmm4, zmm9, zmm10
    vpunpckhbw zmm5, zmm9, zmm10
    vpunpcklbw zmm6, zmm11, zmm12
    vpunpckhbw zmm7, zmm11, zmm12
.endm

// 64 weights: w = weights, k = sign mask (1 = minus), q = 0..3. Scales: 8 int32 at [rsp-96], one per 32 weights.
// The four-way sums are at most 62*127*4 = 31496, so they fit the low int16 of each lane and vpdpwssd can scale
// and accumulate them in one go (the scale's upper int16 is 0).
.macro DOT64 w, k, q
    vmovdqu8 zmm0, [r9 + Y_QS + 64*\q]
    vpsubb  zmm0 {\k}, zmm26, zmm0
    vmovdqa64 zmm3, zmm26
    vpdpbusd zmm3, \w, zmm0
    vpbroadcastd zmm8, dword ptr [rsp - 96 + 8*\q]
    vpbroadcastd zmm8 {k7}, dword ptr [rsp - 92 + 8*\q]
    vpdpwssd zmm15, zmm3, zmm8
.endm

// ---- several tokens (multi.inc) ----
// One token: zmm4-7 = weights, k2-k5 = signs. The four-way sums fit an int16 (above), so those of two quarters go in
// the two halves of each int32 and one vpdpwssd scales and adds both: 6 uops on port 0 a token and block, not 8.
// zmm11, zmm12 = scales of quarters 0|1 and 2|3 in the same layout, k6 = the upper int16s, zmm9 = moves lower to upper.
.macro DOTS3 out, y
    vmovdqu8 zmm0, [\y + rax + Y_QS]
    vpsubb  zmm0 {k2}, zmm26, zmm0
    vpxord  zmm1, zmm1, zmm1
    vpdpbusd zmm1, zmm4, zmm0
    vmovdqu8 zmm0, [\y + rax + Y_QS + 64]
    vpsubb  zmm0 {k3}, zmm26, zmm0
    vpxord  zmm2, zmm2, zmm2
    vpdpbusd zmm2, zmm5, zmm0
    vpshufb zmm1 {k6}, zmm2, zmm9
    vpxord  \out, \out, \out
    vpdpwssd \out, zmm1, zmm11
    vmovdqu8 zmm0, [\y + rax + Y_QS + 128]
    vpsubb  zmm0 {k4}, zmm26, zmm0
    vpxord  zmm1, zmm1, zmm1
    vpdpbusd zmm1, zmm6, zmm0
    vmovdqu8 zmm0, [\y + rax + Y_QS + 192]
    vpsubb  zmm0 {k5}, zmm26, zmm0
    vpxord  zmm2, zmm2, zmm2
    vpdpbusd zmm2, zmm7, zmm0
    vpshufb zmm1 {k6}, zmm2, zmm9
    vpdpwssd \out, zmm1, zmm12
.endm
// ymm0 = the eight scales (int32, one per 32 weights) -> zmm11, zmm12
.macro PAIR_SCALES
    vmovdqa64 zmm11, [rip + scales01]
    vmovdqa64 zmm12, [rip + scales23]
    vmovdqa64 zmm9, [rip + low_to_high]
    vpermw  zmm11, zmm11, zmm0
    vpermw  zmm12, zmm12, zmm0
.endm
.macro BLOCK_SCALE
    vpbroadcastw ymm10, word ptr [rsi]
    vcvtph2ps zmm10, ymm10
.endm
.macro PAIR_TABLES
    .p2align 6
scales01:    .rept 8
             .short 0, 4
             .endr
             .rept 8
             .short 2, 6
             .endr
scales23:    .rept 8
             .short 8, 12
             .endr
             .rept 8
             .short 10, 14
             .endr
low_to_high: .rept 4
             .byte 0,0,0,1, 0,0,4,5, 0,0,8,9, 0,0,12,13
             .endr
high_words:  .quad 0xcccccccccccccccc
.endm
