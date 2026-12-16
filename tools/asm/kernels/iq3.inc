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
