// llama.cpp's own tile unpacking (ggml-cpu/tiled), compiled from the tree as it is and made callable, so that the
// harness can compare with it byte for byte and time it. Built with the flags of llama.cpp's release build.
#include "tiled/tiled-kernel.cpp"
#undef MIN
#include "tiled/tiled.cpp"

#define REF extern "C" __attribute__((visibility("default")))
REF void ref_layout(size_t out[6]) {
    out[0] = sizeof(tiled_tile_src0); out[1] = offsetof(tiled_tile_src0, q); out[2] = offsetof(tiled_tile_src0, scales);
    out[3] = offsetof(tiled_tile_src0, d); out[4] = TILED_TILE_ROWS; out[5] = TILED_MMID_GROUP;
}
REF void ref_unpack(int type, const void * x, size_t bx, int n_rows, int num_k, void * tile) {
    tiled_tile_src0 * t = (tiled_tile_src0 *) tile;
    switch (type) {
        case GGML_TYPE_IQ3_XXS: tiled_unpack_src0((const block_iq3_xxs *) x, bx / sizeof(block_iq3_xxs), n_rows, t, num_k); break;
        case GGML_TYPE_IQ3_S:   tiled_unpack_src0((const block_iq3_s   *) x, bx / sizeof(block_iq3_s),   n_rows, t, num_k); break;
        case GGML_TYPE_IQ4_XS:  tiled_unpack_src0((const block_iq4_xs  *) x, bx / sizeof(block_iq4_xs),  n_rows, t, num_k); break;
    }
}
// the correction that follows the unpacking of the 3-bit types, for the AVX2 multiply
REF void ref_correction(int n_rows, int num_k, void * tile) { tiled_repack_src0<32>((tiled_tile_src0 *) tile, n_rows, num_k, 128, true); }
