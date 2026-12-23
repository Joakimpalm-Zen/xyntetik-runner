#ifndef RUNNER_KERNELS_IQ4_TABLE_CUH
#define RUNNER_KERNELS_IQ4_TABLE_CUH
// Shared by kernels.cu (compute_75) and kernels_sm80.cu (compute_80), moved
// out of kernels.cu verbatim. Includers define uchar, ushort16, uint and
// ulong64 and include cuda_fp16.h first.

// IQ4: the nibble indexes a fixed 16-entry codebook
static __device__ const signed char kv_iq4[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// Four IQ4 nibbles packed in bytes [0..3] of v (each in 0..15) decoded to four
// signed kv_iq4 bytes in registers via __byte_perm (zero memory loads).
static __device__ __forceinline__ uint iq4_lut4(uint v) {
    uint m = v & 0x07070707u;
    uint s4 = __byte_perm(m | (m >> 4), 0u, 0x4420u);
    uint lo4 = __byte_perm(0xbfad9881u, 0xf6eaddcfu, s4);
    uint hi4 = __byte_perm(0x26190d01u, 0x71594535u, s4);
    uint hmask = ((v & 0x08080808u) >> 3) * 0xFFu;
    return (lo4 & ~hmask) | (hi4 & hmask);
}
#endif // RUNNER_KERNELS_IQ4_TABLE_CUH
