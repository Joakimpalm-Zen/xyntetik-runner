// Zero-dependency 4 KiB-aligned asynchronous cold-expert streamer.
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "uring_io.h"
#include "compat.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#define RUNNER_HAVE_LINUX_URING 1
#endif
#endif
#endif

enum { URING_IO_MAX_CAP = 512 };

struct uring_io {
#ifdef _WIN32
    HANDLE      hfile;
#else
    int         fd;
#endif
    bool        direct_io;
    bool        use_uring;
    int         inflight;

#ifdef RUNNER_HAVE_LINUX_URING
    int         ring_fd;
    void       *sq_ring_ptr;
    size_t      sq_ring_sz;
    void       *cq_ring_ptr;
    size_t      cq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t      sqes_sz;

    uint32_t   *sq_head;
    uint32_t   *sq_tail;
    uint32_t   *sq_ring_mask;
    uint32_t   *sq_array;
    uint32_t    sq_entries;

    uint32_t   *cq_head;
    uint32_t   *cq_tail;
    uint32_t   *cq_ring_mask;
    struct io_uring_cqe *cqes;
    uint32_t    cq_entries;
#endif

    uring_io_cqe pread_cq[URING_IO_MAX_CAP];
    int          pread_cq_head;
    int          pread_cq_tail;
    uring_io_enter_fn test_enter_fn;
    void             *test_enter_ud;
};

#ifdef RUNNER_HAVE_LINUX_URING
static int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int sys_io_uring_enter(int ring_fd, unsigned to_submit,
                              unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, ring_fd, to_submit,
                        min_complete, flags, NULL, 0UL);
}
#endif

uring_io *uring_io_open(const char *path, uint32_t queue_depth, bool direct_io, bool force_pread) {
    if (!path || !*path) return NULL;
    if (queue_depth < 4u) queue_depth = 4u;
    if (queue_depth >= (uint32_t)URING_IO_MAX_CAP) queue_depth = (uint32_t)(URING_IO_MAX_CAP - 1);

    uring_io *u = (uring_io *)calloc(1, sizeof(*u));
    if (!u) return NULL;

#ifdef _WIN32
    (void)direct_io;
    (void)force_pread;
    u->hfile = (HANDLE)plat_create_file(path, GENERIC_READ,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                                        NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    if (u->hfile == INVALID_HANDLE_VALUE) {
        free(u);
        return NULL;
    }
    u->direct_io = false;
    return u;
#else
    u->fd = -1;
#ifdef RUNNER_HAVE_LINUX_URING
    u->ring_fd = -1;
#endif

    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct_io) flags |= O_DIRECT;
#else
    direct_io = false;
#endif
    int fd = plat_open(path, flags, 0);
#ifdef O_DIRECT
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

#ifdef RUNNER_HAVE_LINUX_URING
    if (!force_pread) {
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        int rfd = sys_io_uring_setup(queue_depth, &p);
        if (rfd >= 0) {
            u->ring_fd = rfd;
            size_t sq_sz = p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
            size_t cq_sz = p.cq_off.cqes  + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
            bool single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
            if (single_mmap && cq_sz > sq_sz) sq_sz = cq_sz;

            int map_flags = MAP_SHARED;
#ifdef MAP_POPULATE
            map_flags |= MAP_POPULATE;
#endif
            void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE,
                                map_flags, rfd, IORING_OFF_SQ_RING);
            if (sq_ptr != MAP_FAILED) {
                u->sq_ring_ptr = sq_ptr;
                u->sq_ring_sz  = sq_sz;
                void *cq_ptr = single_mmap
                    ? sq_ptr
                    : mmap(NULL, cq_sz, PROT_READ | PROT_WRITE,
                           map_flags, rfd, IORING_OFF_CQ_RING);
                if (cq_ptr != MAP_FAILED) {
                    if (!single_mmap) {
                        u->cq_ring_ptr = cq_ptr;
                        u->cq_ring_sz  = cq_sz;
                    }
                    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
                    void *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE,
                                      map_flags, rfd, IORING_OFF_SQES);
                    if (sqes != MAP_FAILED) {
                        u->sqes         = (struct io_uring_sqe *)sqes;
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
                if (u->sqes) { munmap(u->sqes, u->sqes_sz); u->sqes = NULL; }
                if (u->cq_ring_ptr) { munmap(u->cq_ring_ptr, u->cq_ring_sz); u->cq_ring_ptr = NULL; }
                if (u->sq_ring_ptr) { munmap(u->sq_ring_ptr, u->sq_ring_sz); u->sq_ring_ptr = NULL; }
                close(u->ring_fd);
                u->ring_fd = -1;
            }
        }
    }
#else
    (void)force_pread;
#endif
    return u;
#endif
}

void uring_io_close(uring_io *u) {
    if (!u) return;
#ifdef _WIN32
    if (u->hfile != INVALID_HANDLE_VALUE) CloseHandle(u->hfile);
#else
#ifdef RUNNER_HAVE_LINUX_URING
    if (u->sqes)        munmap(u->sqes, u->sqes_sz);
    if (u->cq_ring_ptr) munmap(u->cq_ring_ptr, u->cq_ring_sz);
    if (u->sq_ring_ptr) munmap(u->sq_ring_ptr, u->sq_ring_sz);
    if (u->ring_fd >= 0) close(u->ring_fd);
#endif
    if (u->fd >= 0) close(u->fd);
#endif
    free(u);
}

const char *uring_io_backend(const uring_io *u) {
    if (!u) return "none";
#ifdef _WIN32
    return "win32_readfile";
#else
    return u->use_uring ? "io_uring" : "pread";
#endif
}

bool uring_io_is_direct(const uring_io *u) {
    return u ? u->direct_io : false;
}

int uring_io_inflight(const uring_io *u) {
    return u ? u->inflight : 0;
}

void uring_io_test_set_enter_fn(uring_io *u, uring_io_enter_fn fn, void *ud) {
    if (!u) return;
    u->test_enter_fn = fn;
    u->test_enter_ud = ud;
}

int uring_io_submit_reads(uring_io *u, const uring_io_req *reqs, int n_reqs) {
    if (!u || !reqs || n_reqs <= 0) return 0;

#ifdef RUNNER_HAVE_LINUX_URING
    if (u->use_uring) {
        uint32_t tail0 = *u->sq_tail;
        uint32_t tail  = tail0;
        uint32_t head  = atomic_load_explicit((_Atomic uint32_t *)u->sq_head, memory_order_acquire);
        uint32_t mask  = *u->sq_ring_mask;
        int queued = 0;

        for (int i = 0; i < n_reqs; i++) {
            if ((tail - head) >= u->sq_entries) break;
            if ((uint32_t)(u->inflight + queued) >= u->cq_entries) break;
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
            unsigned rem = (unsigned)(queued - submitted);
            int ret = u->test_enter_fn
                    ? u->test_enter_fn(u->ring_fd, rem, 0u, 0u, u->test_enter_ud)
                    : sys_io_uring_enter(u->ring_fd, rem, 0u, 0u);
            if (ret < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (ret == 0) break;
            submitted += ret;
        }
        if (submitted < queued) {
            // Reconcile SQ tail to the actual kernel-consumed prefix (no SQPOLL):
            // prevents unconsumed SQEs from executing on a later io_uring_enter
            // when the caller resubmits the remaining request suffix.
            uint32_t khead = atomic_load_explicit((_Atomic uint32_t *)u->sq_head, memory_order_acquire);
            uint32_t consumed_tail = tail0 + (uint32_t)submitted;
            if ((int32_t)(khead - consumed_tail) > 0) consumed_tail = khead;
            atomic_store_explicit((_Atomic uint32_t *)u->sq_tail, consumed_tail, memory_order_release);
            submitted = (int)(consumed_tail - tail0);
            if (submitted == 0) return -1;
        }
        u->inflight += submitted;
        return submitted;
    }
#endif

    int done = 0;
    for (int i = 0; i < n_reqs; i++) {
        int next_tail = (u->pread_cq_tail + 1) % URING_IO_MAX_CAP;
        if (next_tail == u->pread_cq_head) break;
#ifdef _WIN32
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.Offset     = (DWORD)(reqs[i].offset & 0xffffffffu);
        ov.OffsetHigh = (DWORD)(reqs[i].offset >> 32);
        DWORD got = 0;
        BOOL ok = ReadFile(u->hfile, reqs[i].dst, (DWORD)reqs[i].len, &got, &ov);
        int32_t res = 0;
        if (ok) {
            res = (int32_t)got;
        } else {
            DWORD werr = GetLastError();
            res = (werr == ERROR_HANDLE_EOF) ? 0 : -EIO;
        }
#else
        ssize_t r;
        do {
            r = pread(u->fd, reqs[i].dst, reqs[i].len, (off_t)reqs[i].offset);
        } while (r < 0 && errno == EINTR);
        int32_t res = (r >= 0) ? (int32_t)r : (int32_t)(-errno);
#endif
        u->pread_cq[u->pread_cq_tail].user_tag = reqs[i].user_tag;
        u->pread_cq[u->pread_cq_tail].res      = res;
        u->pread_cq_tail = next_tail;
        u->inflight++;
        done++;
    }
    return done;
}

int uring_io_harvest(uring_io *u, uring_io_cqe *out, int max_out, int min_complete) {
    if (!u || !out || max_out <= 0) return 0;
    if (min_complete < 0) min_complete = 0;
    if (min_complete > u->inflight) min_complete = u->inflight;
    if (min_complete > max_out) min_complete = max_out;

#ifdef RUNNER_HAVE_LINUX_URING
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
                ret = sys_io_uring_enter(u->ring_fd, 0u, wait_n, IORING_ENTER_GETEVENTS);
            } while (ret < 0 && errno == EINTR);
            if (ret < 0) return (total > 0) ? total : -1;
        }
        return total;
    }
#endif

    int total = 0;
    while (u->pread_cq_head != u->pread_cq_tail && total < max_out) {
        out[total++] = u->pread_cq[u->pread_cq_head];
        u->pread_cq_head = (u->pread_cq_head + 1) % URING_IO_MAX_CAP;
        u->inflight--;
    }
    return total;
}

void *uring_alloc_aligned4k(size_t bytes) {
    if (bytes == 0u) bytes = 4096u;
    if (bytes > SIZE_MAX - 4095u) return NULL;
    size_t rounded = (bytes + 4095u) & ~(size_t)4095u;
#ifdef _WIN32
    return _aligned_malloc(rounded, 4096u);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096u, rounded) != 0) return NULL;
    return ptr;
#endif
}

void uring_free_aligned4k(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}
