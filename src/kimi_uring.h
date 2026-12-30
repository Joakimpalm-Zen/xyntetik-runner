// Direct Linux io_uring + O_DIRECT 4 KB-aligned asynchronous expert streamer
// for ARCH_KIMI ("kimi") 3-tier VRAM + DDR5 + NVMe execution.
// Zero external liburing dependency: uses <linux/io_uring.h> + raw syscalls,
// with a clean POSIX pread fallback when io_uring is disabled or off-Linux.
#ifndef RUNNER_KIMI_URING_H
#define RUNNER_KIMI_URING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct kimi_uring kimi_uring;

typedef struct {
    uint64_t offset;       // 4096-aligned file byte offset
    void    *dst;          // 4096-aligned destination buffer
    uint32_t len;          // 4096-multiple byte length
    uint32_t user_tag;     // caller tag returned on completion
} kimi_io_req;

typedef struct {
    uint32_t user_tag;
    int32_t  res;          // bytes read, or negative -errno
} kimi_io_cqe;

// Open backing file (`O_RDONLY | O_DIRECT` when direct_io=true) and initialize
// an io_uring queue of `queue_depth` entries (power of 2, up to 512).
// If `force_pread` is true (or io_uring syscall is blocked by seccomp),
// transparently falls back to synchronous pread while recording backend="pread".
kimi_uring *kimi_uring_open(const char *path, uint32_t queue_depth, bool direct_io, bool force_pread);
void        kimi_uring_close(kimi_uring *u);
const char *kimi_uring_backend(const kimi_uring *u);
int         kimi_uring_fd(const kimi_uring *u);
bool        kimi_uring_is_direct(const kimi_uring *u);

// Submit up to n_reqs read requests in one io_uring_enter syscall.
// Returns number of requests accepted/submitted, or -1 on fatal error.
int kimi_uring_submit_reads(kimi_uring *u, const kimi_io_req *reqs, int n_reqs);

// Wait until at least `min_complete` completions arrive (up to `max_out`), writing them to `out`.
// When `min_complete == 0`, performs a non-blocking poll of ready CQEs (for async deadline mode).
// Returns number of CQEs harvested, or -1 on error.
int kimi_uring_harvest(kimi_uring *u, kimi_io_cqe *out, int max_out, int min_complete);

// Number of currently in-flight submitted requests not yet harvested.
int kimi_uring_inflight(const kimi_uring *u);

// Allocate / free 4096-byte-aligned buffers suitable for O_DIRECT DMA and cuMemHostRegister.
void *kimi_alloc_aligned4k(size_t bytes);
void  kimi_free_aligned4k(void *p);

#endif // RUNNER_KIMI_URING_H
