// Direct Linux io_uring + O_DIRECT 4 KB-aligned asynchronous expert streamer
// for ARCH_KIMI ("kimi") 3-tier VRAM + DDR5 + NVMe execution, including
// RAID-free multi-path / multi-NVMe striping (mirror & dense .kmstripe lanes).
// Zero external liburing dependency: uses <linux/io_uring.h> + raw syscalls,
// with a clean POSIX pread / Windows _read fallback off-Linux.
#ifndef RUNNER_KIMI_URING_H
#define RUNNER_KIMI_URING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define KIMI_URING_MAX_LANES  8
#define KIMI_STRIPE_MAGIC     0x54534D4Bu // "KMST"
#define KIMI_STRIPE_DATA_OFF  4096ULL     // 4096-aligned payload start for O_DIRECT

typedef struct kimi_uring kimi_uring;

// 40-byte header at offset 0 of a <shard>.kmstripe dense sub-extent file
// (zero-padded to KIMI_STRIPE_DATA_OFF = 4096 so every O_DIRECT LBA stays 4K-aligned).
typedef struct {
    uint32_t magic;           // KIMI_STRIPE_MAGIC ("KMST")
    uint32_t version;         // 2
    uint32_t stripe_idx;      // 1 .. n_stripes - 1
    uint32_t n_stripes;       // 2 .. KIMI_URING_MAX_LANES
    uint64_t unit_bytes;      // 4096-multiple stripe unit (e.g. cold_bundle_stride)
    uint64_t logical_size;    // exact byte size of primary shard file
    uint64_t src_fingerprint; // 64-bit FNV-1a identity digest over primary shard header/body/tail
} kimi_stripe_hdr;

_Static_assert(sizeof(kimi_stripe_hdr) == 40, "kimi_stripe_hdr must be 40 bytes");

typedef struct {
    uint64_t offset;       // 4096-aligned logical file byte offset
    void    *dst;          // 4096-aligned destination buffer
    uint32_t len;          // 4096-multiple byte length
    uint32_t user_tag;     // caller tag returned on completion
} kimi_io_req;

typedef struct {
    uint32_t user_tag;
    int32_t  res;          // bytes read, or negative -errno
} kimi_io_cqe;

// Open backing file (`O_RDONLY | O_DIRECT` when direct_io=true) and any
// matching mirror or `.kmstripe` dense sub-extent companions discovered in
// `stripe_dirs` (colon/semicolon-separated; falls back to RUNNER_KIMI_STRIPE_DIRS
// when stripe_dirs == NULL), initializing an independent io_uring queue per lane.
kimi_uring *kimi_uring_open_striped(const char *path, const char *stripe_dirs,
                                    uint32_t queue_depth, bool direct_io, bool force_pread);
kimi_uring *kimi_uring_open(const char *path, uint32_t queue_depth, bool direct_io, bool force_pread);
void        kimi_uring_close(kimi_uring *u);
const char *kimi_uring_backend(const kimi_uring *u);
int         kimi_uring_fd(const kimi_uring *u);
bool        kimi_uring_is_direct(const kimi_uring *u);
int         kimi_uring_lanes(const kimi_uring *u);

// Create a 4096-aligned `.kmstripe` dense sub-extent companion for `src_path` at `dst_path`,
// packing every extent `k` with `(k % n_stripes) == stripe_idx` of size `unit_bytes`.
bool kimi_uring_write_substripe(const char *src_path, const char *dst_path,
                                uint32_t stripe_idx, uint32_t n_stripes, uint64_t unit_bytes);

// Submit a contiguous prefix (up to n_reqs) of read requests across active stripe lanes.
// Returns number of requests accepted/submitted, or -1 on fatal error.
int kimi_uring_submit_reads(kimi_uring *u, const kimi_io_req *reqs, int n_reqs);

// Wait until at least `min_complete` completions arrive (up to `max_out`), writing them to `out`.
// When `min_complete == 0`, performs a non-blocking poll of ready CQEs across all lanes.
// Returns number of CQEs harvested, or -1 on error.
int kimi_uring_harvest(kimi_uring *u, kimi_io_cqe *out, int max_out, int min_complete);

// Total number of currently in-flight submitted requests across all lanes.
int kimi_uring_inflight(const kimi_uring *u);

// Total number of adjacent logical capsule reads merged into scatter-gather READV extents.
uint64_t kimi_uring_coalesced_reads(const kimi_uring *u);
void     kimi_uring_reset_stats(kimi_uring *u);

// Fault-injection hook for test-kimi (< 0 = disabled; >= 0 on Linux submits at most N
// SQEs across km_sys_io_uring_enter submit calls before failing with -EIO).
void     kimi_uring_test_set_enter_limit(int ok_sqes_then_eio);

// Allocate / free 4096-byte-aligned buffers suitable for O_DIRECT DMA and cuMemHostRegister.
void *kimi_alloc_aligned4k(size_t bytes);
void  kimi_free_aligned4k(void *p);

// Test hook overriding the full-file byte-hash threshold (0 restores default 64 MiB).
void  kimi_uring_set_full_hash_limit_for_test(uint64_t max_bytes);

#endif // RUNNER_KIMI_URING_H
