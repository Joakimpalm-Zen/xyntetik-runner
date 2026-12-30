// Clean-room Linux io_uring + O_DIRECT 4 KB-aligned asynchronous expert streamer
// for ARCH_KIMI ("kimi") cold NVMe routed-expert streaming.
// Uses <linux/io_uring.h> + raw syscalls directly (zero liburing dependency),
// with a clean POSIX pread / Windows ReadFile fallback off-Linux.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "kimi_uring.h"
#include "compat.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <io.h>
#include <malloc.h>
#else
#include <stdatomic.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

#define KIMI_URING_MAX_CAP 512

struct kimi_uring {
    int       fd;
    bool      direct_io;
    bool      use_uring;
    int       inflight;

#if defined(__linux__)
    int       ring_fd;
    void     *sq_ring_ptr;
    size_t    sq_ring_sz;
    void     *cq_ring_ptr;
    size_t    cq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t    sqes_sz;

    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_ring_mask;
    uint32_t *sq_array;
    uint32_t  sq_entries;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_ring_mask;
    struct io_uring_cqe *cqes;
    uint32_t  cq_entries;
#endif

    kimi_io_cqe pread_cq[KIMI_URING_MAX_CAP];
    int         pread_cq_head;
    int         pread_cq_tail;
};

#if defined(__linux__)
static int km_sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int km_sys_io_uring_enter(int ring_fd, unsigned to_submit,
                                 unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, ring_fd, to_submit,
                        min_complete, flags, NULL, 0UL);
}
#endif

kimi_uring *kimi_uring_open(const char *path, uint32_t queue_depth, bool direct_io, bool force_pread) {
    if (!path) return NULL;
    if (queue_depth < 4u) queue_depth = 4u;
    if (queue_depth > (uint32_t)KIMI_URING_MAX_CAP) queue_depth = (uint32_t)KIMI_URING_MAX_CAP;

    kimi_uring *u = (kimi_uring *)calloc(1, sizeof(*u));
    if (!u) return NULL;
    u->fd = -1;
#if defined(__linux__)
    u->ring_fd = -1;
#endif

#if defined(_WIN32)
    (void)direct_io;
    (void)force_pread;
    int fd = plat_open(path, _O_RDONLY | _O_BINARY, 0);
    if (fd < 0) {
        free(u);
        return NULL;
    }
    u->fd = fd;
    u->direct_io = false;
#else
    int flags = O_RDONLY;
#if defined(O_DIRECT)
    if (direct_io) flags |= O_DIRECT;
#else
    direct_io = false;
#endif
    int fd = plat_open(path, flags, 0);
#if defined(O_DIRECT)
    if (fd < 0 && direct_io && (errno == EINVAL || errno == EOPNOTSUPP)) {
        fd = plat_open(path, O_RDONLY, 0);
        direct_io = false;
    }
#endif
    if (fd < 0) {
        free(u);
        return NULL;
    }
    u->fd = fd;
    u->direct_io = direct_io;

#if defined(__linux__)
    if (!force_pread) {
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        int rfd = km_sys_io_uring_setup(queue_depth, &p);
        if (rfd >= 0) {
            u->ring_fd = rfd;
            size_t sq_sz = p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
            size_t cq_sz = p.cq_off.cqes  + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
            bool single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
            if (single_mmap && cq_sz > sq_sz) sq_sz = cq_sz;

            void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
            if (sq_ptr != MAP_FAILED) {
                u->sq_ring_ptr = sq_ptr;
                u->sq_ring_sz  = sq_sz;
                void *cq_ptr = single_mmap
                    ? sq_ptr
                    : mmap(NULL, cq_sz, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
                if (cq_ptr != MAP_FAILED) {
                    if (!single_mmap) {
                        u->cq_ring_ptr = cq_ptr;
                        u->cq_ring_sz  = cq_sz;
                    }
                    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
                    void *sqes_ptr = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE,
                                          MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
                    if (sqes_ptr != MAP_FAILED) {
                        u->sqes         = (struct io_uring_sqe *)sqes_ptr;
                        u->sqes_sz      = sqes_sz;
                        u->sq_head      = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.head);
                        u->sq_tail      = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.tail);
                        u->sq_ring_mask = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.ring_mask);
                        u->sq_array     = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.array);
                        u->sq_entries   = p.sq_entries;

                        u->cq_head      = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.head);
                        u->cq_tail      = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.tail);
                        u->cq_ring_mask = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.ring_mask);
                        u->cqes         = (struct io_uring_cqe *)((uint8_t *)cq_ptr + p.cq_off.cqes);
                        u->cq_entries   = p.cq_entries;
                        u->use_uring    = true;
                    }
                }
            }
            if (!u->use_uring) {
                if (u->sqes) munmap(u->sqes, u->sqes_sz);
                if (u->cq_ring_ptr) munmap(u->cq_ring_ptr, u->cq_ring_sz);
                if (u->sq_ring_ptr) munmap(u->sq_ring_ptr, u->sq_ring_sz);
                close(u->ring_fd);
                u->ring_fd = -1;
                u->sqes = NULL;
                u->cq_ring_ptr = NULL;
                u->sq_ring_ptr = NULL;
            }
        }
    }
#else
    (void)force_pread;
#endif
#endif

    return u;
}

void kimi_uring_close(kimi_uring *u) {
    if (!u) return;
#if defined(__linux__)
    if (u->sqes)        munmap(u->sqes, u->sqes_sz);
    if (u->cq_ring_ptr) munmap(u->cq_ring_ptr, u->cq_ring_sz);
    if (u->sq_ring_ptr) munmap(u->sq_ring_ptr, u->sq_ring_sz);
    if (u->ring_fd >= 0) close(u->ring_fd);
#endif
#if defined(_WIN32)
    if (u->fd >= 0) _close(u->fd);
#else
    if (u->fd >= 0) close(u->fd);
#endif
    free(u);
}

const char *kimi_uring_backend(const kimi_uring *u) {
    if (!u) return "none";
    return u->use_uring ? "io_uring" : "pread";
}

int kimi_uring_fd(const kimi_uring *u) {
    return u ? u->fd : -1;
}

bool kimi_uring_is_direct(const kimi_uring *u) {
    return u ? u->direct_io : false;
}

int kimi_uring_inflight(const kimi_uring *u) {
    return u ? u->inflight : 0;
}

int kimi_uring_submit_reads(kimi_uring *u, const kimi_io_req *reqs, int n_reqs) {
    if (!u || !reqs || n_reqs <= 0) return 0;

#if defined(__linux__)
    if (u->use_uring) {
        uint32_t base_tail = *u->sq_tail;
        uint32_t tail = base_tail;
        uint32_t head = atomic_load_explicit((_Atomic uint32_t *)u->sq_head, memory_order_acquire);
        uint32_t mask = *u->sq_ring_mask;
        int queued = 0;

        for (int i = 0; i < n_reqs; i++) {
            if ((tail - head) >= u->sq_entries) break;
            uint32_t idx = tail & mask;
            struct io_uring_sqe *sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode    = IORING_OP_READ;
            sqe->fd        = u->fd;
            sqe->off       = reqs[i].offset;
            sqe->addr      = (uint64_t)(uintptr_t)reqs[i].dst;
            sqe->len       = reqs[i].len;
            sqe->user_data = (uint64_t)reqs[i].user_tag;
            u->sq_array[idx] = idx;
            tail++;
            queued++;
        }
        if (queued == 0) return 0;
        atomic_store_explicit((_Atomic uint32_t *)u->sq_tail, tail, memory_order_release);
        int submitted = 0;
        while (submitted < queued) {
            int ret;
            do {
                ret = km_sys_io_uring_enter(u->ring_fd, (unsigned)(queued - submitted), 0u, 0u);
            } while (ret < 0 && errno == EINTR);
            if (ret <= 0) {
                atomic_store_explicit((_Atomic uint32_t *)u->sq_tail,
                                      base_tail + (uint32_t)submitted, memory_order_release);
                u->inflight += submitted;
                return (submitted > 0) ? submitted : -1;
            }
            submitted += ret;
        }
        u->inflight += submitted;
        return submitted;
    }
#endif

    int done = 0;
    for (int i = 0; i < n_reqs; i++) {
        int next_tail = (u->pread_cq_tail + 1) % KIMI_URING_MAX_CAP;
        if (next_tail == u->pread_cq_head) break;
#if defined(_WIN32)
        int32_t got = -1;
        if (_lseeki64(u->fd, (__int64)reqs[i].offset, SEEK_SET) >= 0) {
            int r = _read(u->fd, reqs[i].dst, reqs[i].len);
            got = (r >= 0) ? (int32_t)r : (int32_t)(-errno);
        }
        u->pread_cq[u->pread_cq_tail].user_tag = reqs[i].user_tag;
        u->pread_cq[u->pread_cq_tail].res      = got;
#else
        ssize_t r;
        do {
            r = pread(u->fd, reqs[i].dst, reqs[i].len, (off_t)reqs[i].offset);
        } while (r < 0 && errno == EINTR);
        u->pread_cq[u->pread_cq_tail].user_tag = reqs[i].user_tag;
        u->pread_cq[u->pread_cq_tail].res      = (r >= 0) ? (int32_t)r : (int32_t)(-errno);
#endif
        u->pread_cq_tail = next_tail;
        u->inflight++;
        done++;
    }
    return done;
}

int kimi_uring_harvest(kimi_uring *u, kimi_io_cqe *out, int max_out, int min_complete) {
    if (!u || !out || max_out <= 0) return 0;
    if (min_complete > u->inflight) min_complete = u->inflight;
    if (min_complete > max_out) min_complete = max_out;

#if defined(__linux__)
    if (u->use_uring) {
        int total = 0;
        while (total < max_out) {
            uint32_t head = *u->cq_head;
            uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)u->cq_tail, memory_order_acquire);
            uint32_t mask = *u->cq_ring_mask;
            while (head != tail && total < max_out) {
                struct io_uring_cqe *cqe = &u->cqes[head & mask];
                out[total].user_tag = (uint32_t)cqe->user_data;
                out[total].res      = cqe->res;
                head++;
                total++;
                u->inflight--;
            }
            atomic_store_explicit((_Atomic uint32_t *)u->cq_head, head, memory_order_release);
            if (total >= min_complete) break;

            unsigned wait_n = (unsigned)(min_complete - total);
            int ret;
            do {
                ret = km_sys_io_uring_enter(u->ring_fd, 0u, wait_n, IORING_ENTER_GETEVENTS);
            } while (ret < 0 && errno == EINTR);
            if (ret < 0) return (total > 0) ? total : -1;
        }
        return total;
    }
#endif

    int total = 0;
    while (u->pread_cq_head != u->pread_cq_tail && total < max_out) {
        out[total++] = u->pread_cq[u->pread_cq_head];
        u->pread_cq_head = (u->pread_cq_head + 1) % KIMI_URING_MAX_CAP;
        u->inflight--;
    }
    return total;
}

void *kimi_alloc_aligned4k(size_t bytes) {
    if (bytes == 0u) bytes = 4096u;
    size_t rounded = (bytes + (size_t)4095u) & ~(size_t)4095u;
#if defined(_WIN32)
    return _aligned_malloc(rounded, 4096u);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096u, rounded) != 0) return NULL;
    return ptr;
#endif
}

void kimi_free_aligned4k(void *p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}
