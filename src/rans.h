// Lossless 12-bit static-table chunked rANS codec for 4 KiB-aligned expert capsules:
//   - Plane Mode 1 (T_MXFP4): 2-plane split into UE8M0 block exponents and E2M1
//     nibble blocks, with optional -0.0 -> +0.0 nibble canonicalization (0-ULP
//     value-identical in IEEE-754 dot products).
//   - Plane Mode 0 (generic): 1-plane byte stream for Q3_K, IQ3_XXS, Q4_K, Q6_K, Q8_0, BF16.
//   - Mode 0xFF ("XNR0"): raw uncompressed passthrough whenever entropy coding
//     does not shrink the 4096-byte page count, bounding worst-case size.
#ifndef RUNNER_RANS_H
#define RUNNER_RANS_H

#include "tpool.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define RANS_MAGIC_COMP   0x31524E58u // "XNR1"
#define RANS_MAGIC_RAW    0x30524E58u // "XNR0"
#define RANS_PROB_BITS    12u
#define RANS_PROB_SCALE   (1u << RANS_PROB_BITS)  // 4096
#define RANS_CHUNK_SHIFT  12u
#define RANS_CHUNK_SYMS   (1u << RANS_CHUNK_SHIFT) // 4096 bytes/chunk
#define RANS_BYTE_L       (1u << 23)

typedef struct {
    uint32_t magic;       // RANS_MAGIC_COMP or RANS_MAGIC_RAW
    uint8_t  plane_mode;  // 0 = 1-plane raw bytes, 1 = 2-plane MXFP4 (e + qs), 0xFF = raw passthrough
    uint8_t  n_planes;    // 1 or 2 (0 for raw passthrough)
    uint16_t chunk_shift; // RANS_CHUNK_SHIFT (12)
    uint32_t raw_bytes;   // exact uncompressed payload byte count
    uint32_t comp_bytes;  // exact packet byte count (<= 4096-aligned capsule stride)
    uint32_t plane0_len;  // uncompressed bytes in plane 0
    uint32_t plane1_len;  // uncompressed bytes in plane 1
    uint32_t plane0_off;  // byte offset of plane 0 sub-stream inside packet
    uint32_t plane1_off;  // byte offset of plane 1 sub-stream inside packet
} rans_capsule_hdr;

_Static_assert(sizeof(rans_capsule_hdr) == 32, "rans_capsule_hdr must be 32 bytes");

// Build normalized 12-bit positive symbol frequencies summing to 4096.
void rans_build_freqs(const uint8_t *src, size_t len, uint16_t freq[256]);

// Encode/decode a single byte plane (scatter_mode: 0 = contiguous, 1 = MXFP4 e, 2 = MXFP4 qs).
size_t rans_encode_plane(const uint8_t *src, size_t len, uint8_t *dst, size_t dst_cap);
bool   rans_decode_plane_cpu(const uint8_t *pbuf, size_t pavail, uint32_t expect_raw_len,
                             int scatter_mode, uint8_t *dst, tpool *tp);

// Upper bound on 4096-aligned max_stride needed by rans_encode_capsule for raw_bytes.
static inline size_t rans_capsule_bound(size_t raw_bytes) {
    return (32u + raw_bytes + 4095u) & ~(size_t)4095u;
}

// Encode raw_src[0..raw_bytes) into 4096-aligned dst[0..max_stride).
// When qtype == T_MXFP4 (39) and raw_bytes % 17 == 0, uses 2-plane (e, qs) coding;
// if canon_mxfp4_zero is true, canonicalizes E2M1 -0.0 (0x8) nibbles to +0.0 (0x0).
// Returns 4096-aligned capsule length (>= 4096, <= max_stride), or 0 on error.
size_t rans_encode_capsule(const uint8_t *raw_src, size_t raw_bytes, int qtype,
                           bool canon_mxfp4_zero, uint8_t *dst, size_t max_stride);

// Decode a capsule packet back into dst_raw[0..expect_raw_bytes).
bool rans_decode_capsule_cpu(const uint8_t *pkt, size_t pkt_cap,
                             size_t expect_raw_bytes, uint8_t *dst_raw, tpool *tp);

#endif // RUNNER_RANS_H
