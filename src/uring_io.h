// Zero-dependency 4 KiB-aligned asynchronous cold-expert streamer:
//   - Linux: direct <linux/io_uring.h> syscalls + O_DIRECT (falls back cleanly
//     when O_DIRECT is unsupported on tmpfs or io_uring is blocked by seccomp).
//   - macOS / POSIX: stateless pread() fallback.
//   - Windows: stateless ReadFile() with OVERLAPPED offset + _aligned_malloc.
#ifndef RUNNER_URING_IO_H
#define RUNNER_URING_IO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct uring_io uring_io;

typedef struct {
    uint64_t offset;       // 4096-aligned byte offset (arbitrary under pread fallback)
    void    *dst;          // 4096-aligned destination buffer
    uint32_t len;          // byte length (4096-multiple under O_DIRECT)
    uint32_t user_tag;     // caller tag echoed in uring_io_cqe
} uring_io_req;

typedef struct {
    uint32_t user_tag;
    int32_t  res;          // bytes read (>= 0), or negative -errno on failure
} uring_io_cqe;

uring_io   *uring_io_open(const char *path, uint32_t queue_depth, bool direct_io, bool force_pread);
void        uring_io_close(uring_io *u);
const char *uring_io_backend(const uring_io *u);
bool        uring_io_is_direct(const uring_io *u);
int         uring_io_inflight(const uring_io *u);

// Queue and submit up to n_reqs read operations. Returns count submitted (>= 0), or -1 on fatal error.
int uring_io_submit_reads(uring_io *u, const uring_io_req *reqs, int n_reqs);

// Harvest up to max_out completions, blocking until at least min_complete arrive
// (min_complete == 0 polls without blocking). Returns count harvested (>= 0), or -1 on error.
int uring_io_harvest(uring_io *u, uring_io_cqe *out, int max_out, int min_complete);

// 4096-byte-aligned allocation suitable for O_DIRECT DMA and cuMemHostRegister.
void *uring_alloc_aligned4k(size_t bytes);
void  uring_free_aligned4k(void *p);

// Test-only seam: override io_uring_enter submission step to exercise short
// or failing enter calls without kernel fault injection (NULL restores native).
typedef int (*uring_io_enter_fn)(int ring_fd, unsigned to_submit,
                                 unsigned min_complete, unsigned flags, void *ud);
void uring_io_test_set_enter_fn(uring_io *u, uring_io_enter_fn fn, void *ud);

#endif // RUNNER_URING_IO_H
