// Rows of weights unpacked for llama.cpp's 16 x 16 tiles (ggml-cpu/tiled), which take over when 8 or more tokens share
// an expert: one block of each of n rows becomes 256 bytes, its eight scales int32 and its block scale a float.
//   void vu_<type>(int n, const unpack_args *a)
//                  edi    rsi
// The bytes are the weights + 128, as tiled_unpack_src0 stores them.
//
// In the loop rsi = block, rdx = distance to the next row's, rcx = bytes out, r8 = distance, r9 = scales out,
// r10 = distance, r11 = block scale out. zmm15 = 128 in every byte.

.macro UNPACK_BEGIN type
    .text
    .p2align 6
    .globl vu_\type
    .type vu_\type, @function
vu_\type:
    endbr64
    mov     rdx, [rsi + 8]
    mov     rcx, [rsi + 16]
    mov     r8,  [rsi + 24]
    mov     r9,  [rsi + 32]
    mov     r10, [rsi + 40]
    mov     r11, [rsi + 48]
    mov     rsi, [rsi]
    mov     eax, 128
    vpbroadcastb zmm15, eax
.endm

// 64 weights w without sign, k = where they are negative
.macro STORE_SIGNED64 q, w, k
    vpaddb  zmm1, \w, zmm15
    vpsubb  zmm1 {\k}, zmm15, \w
    vmovdqu64 [rcx + 64*\q], zmm1
.endm
.macro STORE_SIGNED
    STORE_SIGNED64 0, zmm4, k2
    STORE_SIGNED64 1, zmm5, k3
    STORE_SIGNED64 2, zmm6, k4
    STORE_SIGNED64 3, zmm7, k5
.endm

// the block scale (times FACTOR if the type has one), and on to the next row
.macro UNPACK_NEXT FACTOR:vararg
    movzx   eax, word ptr [rsi]
    vmovd   xmm1, eax
    vcvtph2ps xmm1, xmm1
    .ifnb \FACTOR
    vmulss  xmm1, xmm1, dword ptr [rip + \FACTOR]
    .endif
    vmovss  [r11], xmm1
    add     rsi, rdx
    add     rcx, r8
    add     r9, r10
    add     r11, 4
    dec     edi
    jnz     1b
.endm
.macro UNPACK_END
    vzeroupper
    ret
.endm
