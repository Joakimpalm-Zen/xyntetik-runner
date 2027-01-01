// Clean-room Linux io_uring + O_DIRECT 4 KB-aligned asynchronous expert streamer
// for ARCH_KIMI ("kimi") cold NVMe routed-expert streaming, with RAID-free
// multi-directory mirror and dense `.kmstripe` multi-NVMe queue striping.
// Uses <linux/io_uring.h> + raw syscalls directly (zero liburing dependency),
// with a clean POSIX pread / Windows _read fallback off-Linux.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#include "kimi_uring.h"
#include "compat.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(_WIN32)
#include <io.h>
#include <malloc.h>
#else
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

#define KIMI_URING_MAX_CAP  512
#define KM_URING_MAX_MERGED 16
#define KM_URING_COAL_BIT   (1ULL << 62)

typedef struct {
    bool     active;
    int      n_sub;
    uint32_t sub_tags[KM_URING_MAX_MERGED];
    uint32_t sub_lens[KM_URING_MAX_MERGED];
#if !defined(_WIN32)
    struct iovec iovs[KM_URING_MAX_MERGED];
#endif
} km_uring_coal_slot;

typedef struct {
    int       fd;
    bool      direct_io;
    bool      use_uring;
    bool      is_substripe;
    uint32_t  stripe_idx;
    uint32_t  n_stripes;
    uint64_t  unit_bytes;
    uint64_t  logical_size;
    int       inflight;
    int       hw_inflight;
    uint32_t  coal_cursor;
    uint64_t  coalesced_reads;
    char      opened_path[4096];
    km_uring_coal_slot coal[KIMI_URING_MAX_CAP];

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
} kimi_uring_lane;

struct kimi_uring {
    kimi_uring_lane lanes[KIMI_URING_MAX_LANES];
    int             n_lanes;
    int             n_full_lanes;
    int             full_lane_ids[KIMI_URING_MAX_LANES];
    uint32_t        rr_cursor;
    uint32_t        harvest_cursor;
    int             total_inflight;
};

static int g_km_test_uring_enter_limit = -1;

void kimi_uring_test_set_enter_limit(int ok_sqes_then_eio) {
    g_km_test_uring_enter_limit = ok_sqes_then_eio;
}

#if defined(__linux__)
static int km_sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int km_sys_io_uring_enter(int ring_fd, unsigned to_submit,
                                 unsigned min_complete, unsigned flags) {
    if (to_submit > 0u && flags == 0u && g_km_test_uring_enter_limit >= 0) {
        if (g_km_test_uring_enter_limit == 0) {
            errno = EIO;
            return -1;
        }
        unsigned allow = (unsigned)g_km_test_uring_enter_limit < to_submit
                       ? (unsigned)g_km_test_uring_enter_limit : to_submit;
        int r = (int)syscall(__NR_io_uring_enter, ring_fd, allow,
                             min_complete, flags, NULL, 0UL);
        if (r > 0) {
            if (r >= g_km_test_uring_enter_limit) g_km_test_uring_enter_limit = 0;
            else g_km_test_uring_enter_limit -= r;
        }
        return r;
    }
    return (int)syscall(__NR_io_uring_enter, ring_fd, to_submit,
                        min_complete, flags, NULL, 0UL);
}
#endif

static void km_lane_close(kimi_uring_lane *ln) {
    if (!ln) return;
#if defined(__linux__)
    if (ln->sqes)        munmap(ln->sqes, ln->sqes_sz);
    if (ln->cq_ring_ptr) munmap(ln->cq_ring_ptr, ln->cq_ring_sz);
    if (ln->sq_ring_ptr) munmap(ln->sq_ring_ptr, ln->sq_ring_sz);
    if (ln->ring_fd >= 0) close(ln->ring_fd);
    ln->sqes = NULL;
    ln->cq_ring_ptr = NULL;
    ln->sq_ring_ptr = NULL;
    ln->ring_fd = -1;
#endif
#if defined(_WIN32)
    if (ln->fd >= 0) _close(ln->fd);
#else
    if (ln->fd >= 0) close(ln->fd);
#endif
    ln->fd = -1;
}

static bool km_lane_open(kimi_uring_lane *ln, const char *path,
                         uint32_t queue_depth, bool direct_io, bool force_pread) {
    memset(ln, 0, sizeof(*ln));
    ln->fd = -1;
#if defined(__linux__)
    ln->ring_fd = -1;
#endif
    size_t plen = path ? strlen(path) : 0u;
    if (plen == 0u || plen >= sizeof(ln->opened_path)) return false;
    memcpy(ln->opened_path, path, plen + 1u);

#if defined(_WIN32)
    (void)queue_depth;
    (void)direct_io;
    (void)force_pread;
    int fd = plat_open(path, _O_RDONLY | _O_BINARY, 0);
    if (fd < 0) return false;
    ln->fd = fd;
    ln->direct_io = false;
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
    if (fd < 0) return false;
    ln->fd = fd;
    ln->direct_io = direct_io;

#if defined(__linux__)
    if (!force_pread) {
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        int rfd = km_sys_io_uring_setup(queue_depth, &p);
        if (rfd >= 0) {
            ln->ring_fd = rfd;
            size_t sq_sz = p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
            size_t cq_sz = p.cq_off.cqes  + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
            bool single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
            if (single_mmap && cq_sz > sq_sz) sq_sz = cq_sz;

            void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE,
                                MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
            if (sq_ptr != MAP_FAILED) {
                ln->sq_ring_ptr = sq_ptr;
                ln->sq_ring_sz  = sq_sz;
                void *cq_ptr = single_mmap
                    ? sq_ptr
                    : mmap(NULL, cq_sz, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
                if (cq_ptr != MAP_FAILED) {
                    if (!single_mmap) {
                        ln->cq_ring_ptr = cq_ptr;
                        ln->cq_ring_sz  = cq_sz;
                    }
                    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
                    void *sqes_ptr = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE,
                                          MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
                    if (sqes_ptr != MAP_FAILED) {
                        ln->sqes         = (struct io_uring_sqe *)sqes_ptr;
                        ln->sqes_sz      = sqes_sz;
                        ln->sq_head      = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.head);
                        ln->sq_tail      = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.tail);
                        ln->sq_ring_mask = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.ring_mask);
                        ln->sq_array     = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.array);
                        ln->sq_entries   = p.sq_entries;

                        ln->cq_head      = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.head);
                        ln->cq_tail      = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.tail);
                        ln->cq_ring_mask = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.ring_mask);
                        ln->cqes         = (struct io_uring_cqe *)((uint8_t *)cq_ptr + p.cq_off.cqes);
                        ln->cq_entries   = p.cq_entries;
                        ln->use_uring    = true;
                    }
                }
            }
            if (!ln->use_uring) {
                if (ln->sqes) munmap(ln->sqes, ln->sqes_sz);
                if (ln->cq_ring_ptr) munmap(ln->cq_ring_ptr, ln->cq_ring_sz);
                if (ln->sq_ring_ptr) munmap(ln->sq_ring_ptr, ln->sq_ring_sz);
                close(ln->ring_fd);
                ln->ring_fd = -1;
                ln->sqes = NULL;
                ln->cq_ring_ptr = NULL;
                ln->sq_ring_ptr = NULL;
            }
        }
    }
#else
    (void)queue_depth;
    (void)force_pread;
#endif
#endif
    return true;
}

static bool km_already_opened(const kimi_uring *u, const char *cand) {
    for (int i = 0; i < u->n_lanes; i++) {
        if (strcmp(u->lanes[i].opened_path, cand) == 0) return true;
    }
    return false;
}

static uint64_t km_expected_substripe_bytes(uint64_t logical_size, uint64_t unit_bytes,
                                            uint32_t stripe_idx, uint32_t n_stripes) {
    if (unit_bytes == 0ULL || n_stripes < 2u || stripe_idx >= n_stripes) return 0ULL;
    uint64_t n_units = (logical_size + unit_bytes - 1ULL) / unit_bytes;
    uint64_t pay = 0ULL;
    for (uint64_t k = stripe_idx; k < n_units; k += (uint64_t)n_stripes) {
        uint64_t off = k * unit_bytes;
        uint64_t rem = logical_size - off;
        pay += (rem < unit_bytes) ? rem : unit_bytes;
    }
    return KIMI_STRIPE_DATA_OFF + pay;
}

static bool km_skip_gguf_val(const uint8_t *buf, size_t cap, size_t *pos, uint32_t vtype) {
    static const uint8_t esz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (vtype < 13u && esz[vtype] > 0u) {
        if (*pos + esz[vtype] > cap) return false;
        *pos += esz[vtype];
        return true;
    }
    if (vtype == 8u) {
        if (*pos + 8u > cap) return false;
        uint64_t slen = 0ULL;
        memcpy(&slen, buf + *pos, 8u);
        *pos += 8u;
        if (slen > cap - *pos) return false;
        *pos += (size_t)slen;
        return true;
    }
    if (vtype == 9u) {
        if (*pos + 12u > cap) return false;
        uint32_t atype = 0u;
        uint64_t alen  = 0ULL;
        memcpy(&atype, buf + *pos, 4u);
        memcpy(&alen,  buf + *pos + 4u, 8u);
        *pos += 12u;
        if (atype < 13u && esz[atype] > 0u) {
            if (alen > (cap - *pos) / esz[atype]) return false;
            *pos += (size_t)alen * esz[atype];
            return true;
        }
        for (uint64_t i = 0; i < alen; i++)
            if (!km_skip_gguf_val(buf, cap, pos, atype)) return false;
        return true;
    }
    return false;
}

static bool km_probe_gguf_shard_id(FILE *fp, uint64_t logical_size, uint64_t *sid_out, uint64_t *hdr_hash_out) {
    *sid_out = 0ULL;
    *hdr_hash_out = 0ULL;
    size_t rcap = logical_size < (16ULL << 20) ? (size_t)logical_size : (size_t)(16ULL << 20);
    if (rcap < 24u) return false;
    uint8_t *buf = (uint8_t *)malloc(rcap);
    if (!buf) return false;
#if defined(_WIN32)
    if (_fseeki64(fp, 0, SEEK_SET) != 0 || fread(buf, 1, rcap, fp) != rcap) { free(buf); return false; }
#else
    if (fseeko(fp, 0, SEEK_SET) != 0 || fread(buf, 1, rcap, fp) != rcap) { free(buf); return false; }
#endif
    uint32_t magic = 0u, ver = 0u;
    uint64_t n_kv = 0ULL;
    memcpy(&magic, buf, 4u);
    memcpy(&ver,   buf + 4u, 4u);
    memcpy(&n_kv,  buf + 16u, 8u);
    if (magic != 0x46554747u || ver != 3u) { free(buf); return false; }
    size_t pos = 24u;
    uint64_t sid = 0ULL;
    for (uint64_t k = 0; k < n_kv; k++) {
        if (pos + 8u > rcap) { free(buf); return false; }
        uint64_t klen = 0ULL;
        memcpy(&klen, buf + pos, 8u);
        pos += 8u;
        if (klen > rcap - pos || pos + (size_t)klen + 4u > rcap) { free(buf); return false; }
        const char *kptr = (const char *)(buf + pos);
        pos += (size_t)klen;
        uint32_t vt = 0u;
        memcpy(&vt, buf + pos, 4u);
        pos += 4u;
        if (klen == 14ULL && memcmp(kptr, "split.shard_id", 14u) == 0 && vt == 10u) {
            if (pos + 8u > rcap) { free(buf); return false; }
            memcpy(&sid, buf + pos, 8u);
            pos += 8u;
            continue;
        }
        if (!km_skip_gguf_val(buf, rcap, &pos, vt)) { free(buf); return false; }
    }
    uint64_t hh = 0xcbf29ce484222325ULL ^ logical_size;
    size_t hspan = pos < rcap ? pos : rcap;
    for (size_t i = 0; i < hspan; i++) {
        hh ^= (uint64_t)buf[i];
        hh *= 0x100000001b3ULL;
    }
    free(buf);
    *sid_out = sid;
    *hdr_hash_out = hh ? hh : 1ULL;
    return sid != 0ULL;
}

static uint64_t g_km_full_hash_limit = (64ULL << 20);

void kimi_uring_set_full_hash_limit_for_test(uint64_t max_bytes) {
    g_km_full_hash_limit = max_bytes > 0ULL ? max_bytes : (64ULL << 20);
}

static bool km_file_fingerprint64(const char *path, uint64_t logical_size, uint64_t *fp_out) {
    if (!path || logical_size == 0ULL || !fp_out) return false;
    FILE *fp = plat_fopen(path, "rb");
    if (!fp) return false;
    // Files <= full-hash limit (64 MiB default): hash 100% of every byte (catches any in-place interior weight edit without sampling blind spots).
    // Files > full-hash limit: require immutable full-payload `split.shard_id` embedded by runner derive; disable unbound lanes.
    if (logical_size > g_km_full_hash_limit) {
        uint64_t sid = 0ULL, hh = 0ULL;
        bool ok = km_probe_gguf_shard_id(fp, logical_size, &sid, &hh);
        fclose(fp);
        if (!ok || sid == 0ULL) return false;
        uint64_t mix = (hh ^ sid) * 0x100000001b3ULL;
        *fp_out = mix ? mix : 1ULL;
        return true;
    }
    uint64_t h = 0xcbf29ce484222325ULL ^ logical_size;
    uint8_t buf[65536];
    uint64_t rem = logical_size;
    bool ok = true;
    while (rem > 0ULL) {
        size_t step = (rem > (uint64_t)sizeof(buf)) ? sizeof(buf) : (size_t)rem;
        if (fread(buf, 1, step, fp) != step) { ok = false; break; }
        for (size_t i = 0; i < step; i++) {
            h ^= (uint64_t)buf[i];
            h *= 0x100000001b3ULL;
        }
        rem -= (uint64_t)step;
    }
    fclose(fp);
    if (!ok) return false;
    *fp_out = h ? h : 1ULL;
    return true;
}

static bool km_probe_substripe_hdr(const char *path, uint64_t expect_logical,
                                   uint64_t expect_fp, kimi_stripe_hdr *hdr_out) {
    plat_stat_t st;
    if (plat_stat(path, &st) != 0 || (uint64_t)st.st_size < KIMI_STRIPE_DATA_OFF)
        return false;
    FILE *fp = plat_fopen(path, "rb");
    if (!fp) return false;
    kimi_stripe_hdr h;
    bool ok = fread(&h, 1, sizeof(h), fp) == sizeof(h);
    fclose(fp);
    if (!ok) return false;
    if (h.magic != KIMI_STRIPE_MAGIC || h.version != 2u ||
        h.n_stripes < 2u || h.n_stripes > (uint32_t)KIMI_URING_MAX_LANES ||
        h.stripe_idx == 0u || h.stripe_idx >= h.n_stripes ||
        h.unit_bytes < 4096ULL || (h.unit_bytes % 4096ULL) != 0ULL ||
        h.logical_size != expect_logical ||
        expect_fp == 0ULL || h.src_fingerprint != expect_fp)
        return false;
    uint64_t want_sz = km_expected_substripe_bytes(h.logical_size, h.unit_bytes,
                                                   h.stripe_idx, h.n_stripes);
    if ((uint64_t)st.st_size < want_sz) return false;
    *hdr_out = h;
    return true;
}

kimi_uring *kimi_uring_open_striped(const char *path, const char *stripe_dirs,
                                    uint32_t queue_depth, bool direct_io, bool force_pread) {
    if (!path) return NULL;
    if (queue_depth < 4u) queue_depth = 4u;
    if (queue_depth > (uint32_t)KIMI_URING_MAX_CAP) queue_depth = (uint32_t)KIMI_URING_MAX_CAP;

    kimi_uring *u = (kimi_uring *)calloc(1, sizeof(*u));
    if (!u) return NULL;
    for (int i = 0; i < KIMI_URING_MAX_LANES; i++) {
        u->lanes[i].fd = -1;
#if defined(__linux__)
        u->lanes[i].ring_fd = -1;
#endif
    }

    if (!km_lane_open(&u->lanes[0], path, queue_depth, direct_io, force_pread)) {
        free(u);
        return NULL;
    }
    plat_stat_t st0;
    uint64_t base_size = (plat_stat(path, &st0) == 0 && st0.st_size > 0)
                       ? (uint64_t)st0.st_size : 0ULL;
    u->lanes[0].logical_size = base_size;
    u->n_lanes = 1;
    u->full_lane_ids[0] = 0;
    u->n_full_lanes = 1;

    if (!stripe_dirs) {
        // Multi-mount cold shard directory search list; removed once --stripe-dirs lands on CLI.
        stripe_dirs = getenv("RUNNER_KIMI_STRIPE_DIRS");
    }
    if (stripe_dirs && *stripe_dirs && base_size > 0ULL) {
        uint64_t base_fp = 0ULL;
        (void)km_file_fingerprint64(path, base_size, &base_fp);
        const char *base = path;
        for (const char *p = path; *p; p++) {
            if (*p == '/' || *p == '\\') base = p + 1;
        }
        const char *cur = stripe_dirs;
        while (*cur && u->n_lanes < KIMI_URING_MAX_LANES && base_fp != 0ULL) {
#if defined(_WIN32)
            while (*cur == ';') cur++;
            const char *end = cur;
            while (*end && *end != ';') end++;
#else
            while (*cur == ':' || *cur == ';') cur++;
            const char *end = cur;
            while (*end && *end != ':' && *end != ';') end++;
#endif
            size_t dlen = (size_t)(end - cur);
            while (dlen > 1u && (cur[dlen - 1u] == '/' || cur[dlen - 1u] == '\\'))
                dlen--;
            if (dlen > 0u && dlen < 3072u && *base) {
                const char *sep = (cur[dlen - 1u] == '/' || cur[dlen - 1u] == '\\') ? "" : "/";
                char sub_cand[4096], mir_cand[4096];
                int ws = snprintf(sub_cand, sizeof(sub_cand), "%.*s%s%s.kmstripe",
                                  (int)dlen, cur, sep, base);
                kimi_stripe_hdr shdr;
                if (ws > 0 && (size_t)ws < sizeof(sub_cand) &&
                    !km_already_opened(u, sub_cand) &&
                    km_probe_substripe_hdr(sub_cand, base_size, base_fp, &shdr)) {
                    kimi_uring_lane *ln = &u->lanes[u->n_lanes];
                    if (km_lane_open(ln, sub_cand, queue_depth, direct_io, force_pread)) {
                        ln->is_substripe = true;
                        ln->stripe_idx   = shdr.stripe_idx;
                        ln->n_stripes    = shdr.n_stripes;
                        ln->unit_bytes   = shdr.unit_bytes;
                        ln->logical_size = shdr.logical_size;
                        u->n_lanes++;
                    }
                } else {
                    int wm = snprintf(mir_cand, sizeof(mir_cand), "%.*s%s%s",
                                      (int)dlen, cur, sep, base);
                    plat_stat_t stm;
                    uint64_t mir_fp = 0ULL;
                    if (wm > 0 && (size_t)wm < sizeof(mir_cand) &&
                        !km_already_opened(u, mir_cand) &&
                        plat_stat(mir_cand, &stm) == 0 &&
                        (uint64_t)stm.st_size == base_size &&
                        km_file_fingerprint64(mir_cand, base_size, &mir_fp) &&
                        mir_fp == base_fp) {
                        kimi_uring_lane *ln = &u->lanes[u->n_lanes];
                        if (km_lane_open(ln, mir_cand, queue_depth, direct_io, force_pread)) {
                            ln->logical_size = base_size;
                            u->full_lane_ids[u->n_full_lanes++] = u->n_lanes;
                            u->n_lanes++;
                        }
                    }
                }
            }
            cur = end;
        }
    }
    return u;
}

kimi_uring *kimi_uring_open(const char *path, uint32_t queue_depth, bool direct_io, bool force_pread) {
    return kimi_uring_open_striped(path, NULL, queue_depth, direct_io, force_pread);
}

void kimi_uring_close(kimi_uring *u) {
    if (!u) return;
    for (int i = 0; i < u->n_lanes; i++)
        km_lane_close(&u->lanes[i]);
    free(u);
}

const char *kimi_uring_backend(const kimi_uring *u) {
    if (!u || u->n_lanes <= 0) return "none";
    return u->lanes[0].use_uring ? "io_uring" : "pread";
}

int kimi_uring_fd(const kimi_uring *u) {
    return (u && u->n_lanes > 0) ? u->lanes[0].fd : -1;
}

bool kimi_uring_is_direct(const kimi_uring *u) {
    return (u && u->n_lanes > 0) ? u->lanes[0].direct_io : false;
}

int kimi_uring_lanes(const kimi_uring *u) {
    return u ? u->n_lanes : 0;
}

int kimi_uring_inflight(const kimi_uring *u) {
    return u ? u->total_inflight : 0;
}

uint64_t kimi_uring_coalesced_reads(const kimi_uring *u) {
    if (!u) return 0ULL;
    uint64_t tot = 0ULL;
    for (int li = 0; li < u->n_lanes; li++)
        tot += u->lanes[li].coalesced_reads;
    return tot;
}

void kimi_uring_reset_stats(kimi_uring *u) {
    if (!u) return;
    for (int li = 0; li < u->n_lanes; li++)
        u->lanes[li].coalesced_reads = 0ULL;
}

static void km_lane_pread_one(kimi_uring_lane *ln, uint64_t phys_off,
                              void *dst, uint32_t len, uint32_t user_tag) {
    int next_tail = (ln->pread_cq_tail + 1) % KIMI_URING_MAX_CAP;
#if defined(_WIN32)
    int32_t got = -1;
    if (_lseeki64(ln->fd, (__int64)phys_off, SEEK_SET) >= 0) {
        int r = _read(ln->fd, dst, len);
        got = (r >= 0) ? (int32_t)r : (int32_t)(-errno);
    }
    ln->pread_cq[ln->pread_cq_tail].user_tag = user_tag;
    ln->pread_cq[ln->pread_cq_tail].res      = got;
#else
    ssize_t r;
    do {
        r = pread(ln->fd, dst, len, (off_t)phys_off);
    } while (r < 0 && errno == EINTR);
    ln->pread_cq[ln->pread_cq_tail].user_tag = user_tag;
    ln->pread_cq[ln->pread_cq_tail].res      = (r >= 0) ? (int32_t)r : (int32_t)(-errno);
#endif
    ln->pread_cq_tail = next_tail;
    ln->inflight++;
}

static int km_lane_pread_free_slots(const kimi_uring_lane *ln) {
    int used_cq = (ln->pread_cq_tail - ln->pread_cq_head + KIMI_URING_MAX_CAP) % KIMI_URING_MAX_CAP;
    int used_tot = (ln->inflight > used_cq) ? ln->inflight : used_cq;
    return (used_tot < (KIMI_URING_MAX_CAP - 1)) ? ((KIMI_URING_MAX_CAP - 1) - used_tot) : 0;
}

int kimi_uring_submit_reads(kimi_uring *u, const kimi_io_req *reqs, int n_reqs) {
    if (!u || u->n_lanes <= 0 || !reqs || n_reqs <= 0) return 0;
    if (n_reqs > KIMI_URING_MAX_CAP) n_reqs = KIMI_URING_MAX_CAP;

    int lane_q[KIMI_URING_MAX_LANES] = {0};
    int lane_pread_free[KIMI_URING_MAX_LANES];
#if defined(__linux__)
    uint32_t base_tail[KIMI_URING_MAX_LANES] = {0};
    uint32_t sq_free[KIMI_URING_MAX_LANES] = {0};
#endif
    for (int li = 0; li < u->n_lanes; li++) {
        kimi_uring_lane *ln = &u->lanes[li];
        lane_pread_free[li] = km_lane_pread_free_slots(ln);
#if defined(__linux__)
        if (ln->use_uring) {
            base_tail[li] = *ln->sq_tail;
            uint32_t head = atomic_load_explicit((_Atomic uint32_t *)ln->sq_head, memory_order_acquire);
            uint32_t used = base_tail[li] - head;
            sq_free[li] = (used < ln->sq_entries) ? (ln->sq_entries - used) : 0u;
        }
#endif
    }

    int      req_lane[KIMI_URING_MAX_CAP];
    uint64_t req_poff[KIMI_URING_MAX_CAP];
    uint32_t rr_tmp = u->rr_cursor;
    int      queued = 0;

    for (int i = 0; i < n_reqs; i++) {
        int chosen = -1;
        uint64_t phys_off = reqs[i].offset;

        for (int li = 1; li < u->n_lanes; li++) {
            const kimi_uring_lane *ln = &u->lanes[li];
            if (!ln->is_substripe || reqs[i].len == 0u) continue;
            if (reqs[i].offset + (uint64_t)reqs[i].len > ln->logical_size) continue;
            uint64_t u0 = reqs[i].offset / ln->unit_bytes;
            uint64_t u1 = (reqs[i].offset + (uint64_t)reqs[i].len - 1ULL) / ln->unit_bytes;
            if (u0 == u1 && (uint32_t)(u0 % (uint64_t)ln->n_stripes) == ln->stripe_idx) {
                chosen = li;
                phys_off = KIMI_STRIPE_DATA_OFF +
                           (u0 / (uint64_t)ln->n_stripes) * ln->unit_bytes +
                           (reqs[i].offset % ln->unit_bytes);
                break;
            }
        }
        bool used_rr = false;
        if (chosen < 0) {
            chosen = u->full_lane_ids[rr_tmp % (uint32_t)u->n_full_lanes];
            used_rr = true;
        }

        const kimi_uring_lane *cln = &u->lanes[chosen];
        if (lane_q[chosen] >= lane_pread_free[chosen]) break;
#if defined(__linux__)
        if (cln->use_uring && (uint32_t)lane_q[chosen] >= sq_free[chosen]) break;
#else
        (void)cln;
#endif
        if (used_rr) rr_tmp++;
        req_lane[queued] = chosen;
        req_poff[queued] = phys_off;
        lane_q[chosen]++;
        queued++;
    }

    if (queued == 0) return 0;
    u->rr_cursor = rr_tmp;

    for (int li = 0; li < u->n_lanes; li++) {
        if (lane_q[li] <= 0) continue;
        kimi_uring_lane *ln = &u->lanes[li];

        int lane_idx_list[KIMI_URING_MAX_CAP];
        int n_li = 0;
        for (int i = 0; i < queued; i++) {
            if (req_lane[i] == li) lane_idx_list[n_li++] = i;
        }

#if defined(__linux__)
        if (ln->use_uring) {
            uint32_t tail = base_tail[li];
            uint32_t mask = *ln->sq_ring_mask;
            int sqe_start_g[KIMI_URING_MAX_CAP];
            int sqe_sub_cnt[KIMI_URING_MAX_CAP];
            uint32_t sqe_slot_id[KIMI_URING_MAX_CAP];
            int k = 0;
            int g = 0;
            while (g < n_li) {
                int i0 = lane_idx_list[g];
                int n_sub = 1;
                uint64_t span_bytes = (uint64_t)reqs[i0].len;
                if (reqs[i0].len > 0u) {
                    while (g + n_sub < n_li && n_sub < KM_URING_MAX_MERGED) {
                        int iprev = lane_idx_list[g + n_sub - 1];
                        int inext = lane_idx_list[g + n_sub];
                        if (reqs[inext].len == 0u) break;
                        if (req_poff[iprev] + (uint64_t)reqs[iprev].len != req_poff[inext]) break;
                        if (span_bytes + (uint64_t)reqs[inext].len > (64ULL << 20)) break;
                        span_bytes += (uint64_t)reqs[inext].len;
                        n_sub++;
                    }
                }
                uint32_t idx = tail & mask;
                struct io_uring_sqe *sqe = &ln->sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                uint32_t slot_id = KIMI_URING_MAX_CAP;
                if (n_sub > 1) {
                    for (uint32_t probe = 0; probe < KIMI_URING_MAX_CAP; probe++) {
                        uint32_t cand = (ln->coal_cursor + probe) % KIMI_URING_MAX_CAP;
                        if (!ln->coal[cand].active) {
                            slot_id = cand;
                            ln->coal_cursor = (cand + 1u) % KIMI_URING_MAX_CAP;
                            break;
                        }
                    }
                }
                if (n_sub == 1 || slot_id >= KIMI_URING_MAX_CAP) {
                    n_sub = 1;
                    sqe->opcode    = IORING_OP_READ;
                    sqe->fd        = ln->fd;
                    sqe->off       = req_poff[i0];
                    sqe->addr      = (uint64_t)(uintptr_t)reqs[i0].dst;
                    sqe->len       = reqs[i0].len;
                    sqe->user_data = (uint64_t)reqs[i0].user_tag;
                } else {
                    km_uring_coal_slot *cs = &ln->coal[slot_id];
                    cs->active = true;
                    cs->n_sub  = n_sub;
                    for (int s_i = 0; s_i < n_sub; s_i++) {
                        int ri = lane_idx_list[g + s_i];
                        cs->sub_tags[s_i]      = reqs[ri].user_tag;
                        cs->sub_lens[s_i]      = reqs[ri].len;
                        cs->iovs[s_i].iov_base = reqs[ri].dst;
                        cs->iovs[s_i].iov_len  = reqs[ri].len;
                    }
                    sqe->opcode    = IORING_OP_READV;
                    sqe->fd        = ln->fd;
                    sqe->off       = req_poff[i0];
                    sqe->addr      = (uint64_t)(uintptr_t)cs->iovs;
                    sqe->len       = (uint32_t)n_sub;
                    sqe->user_data = KM_URING_COAL_BIT | (uint64_t)slot_id;
                }
                ln->sq_array[idx] = idx;
                sqe_start_g[k] = g;
                sqe_sub_cnt[k] = n_sub;
                sqe_slot_id[k] = slot_id;
                k++;
                tail++;
                g += n_sub;
            }
            atomic_store_explicit((_Atomic uint32_t *)ln->sq_tail, tail, memory_order_release);
            int submitted = 0;
            bool short_err = false;
            while (submitted < k) {
                int ret;
                do {
                    ret = km_sys_io_uring_enter(ln->ring_fd, (unsigned)(k - submitted), 0u, 0u);
                } while (ret < 0 && errno == EINTR);
                if (ret <= 0) {
                    atomic_store_explicit((_Atomic uint32_t *)ln->sq_tail,
                                          base_tail[li] + (uint32_t)submitted,
                                          memory_order_release);
                    int log_sub = 0;
                    for (int j = 0; j < submitted; j++) {
                        log_sub += sqe_sub_cnt[j];
                        if (sqe_sub_cnt[j] > 1)
                            ln->coalesced_reads += (uint64_t)(sqe_sub_cnt[j] - 1);
                    }
                    for (int j = submitted; j < k; j++) {
                        if (sqe_sub_cnt[j] > 1 && sqe_slot_id[j] < KIMI_URING_MAX_CAP)
                            ln->coal[sqe_slot_id[j]].active = false;
                    }
                    ln->hw_inflight += submitted;
                    ln->inflight    += log_sub;
                    u->total_inflight += log_sub;
                    if (u->n_lanes == 1) {
                        return (log_sub > 0) ? log_sub : -1;
                    }
                    // Multi-lane partial/short enter: complete remaining SQEs of this lane
                    // synchronously into pread_cq so the contiguous prefix [0..queued) stays intact.
                    for (int j = submitted; j < k; j++) {
                        for (int s_i = 0; s_i < sqe_sub_cnt[j]; s_i++) {
                            int ri = lane_idx_list[sqe_start_g[j] + s_i];
                            km_lane_pread_one(ln, req_poff[ri], reqs[ri].dst,
                                              reqs[ri].len, reqs[ri].user_tag);
                            u->total_inflight++;
                        }
                    }
                    short_err = true;
                    break;
                }
                submitted += ret;
            }
            if (!short_err) {
                int log_sub = 0;
                for (int j = 0; j < submitted; j++) {
                    log_sub += sqe_sub_cnt[j];
                    if (sqe_sub_cnt[j] > 1)
                        ln->coalesced_reads += (uint64_t)(sqe_sub_cnt[j] - 1);
                }
                ln->hw_inflight   += submitted;
                ln->inflight      += log_sub;
                u->total_inflight += log_sub;
            }
            continue;
        }
#endif

#if !defined(_WIN32)
        {
            int g = 0;
            while (g < n_li) {
                int i0 = lane_idx_list[g];
                int n_sub = 1;
                uint64_t span_bytes = (uint64_t)reqs[i0].len;
                if (reqs[i0].len > 0u) {
                    while (g + n_sub < n_li && n_sub < KM_URING_MAX_MERGED) {
                        int iprev = lane_idx_list[g + n_sub - 1];
                        int inext = lane_idx_list[g + n_sub];
                        if (reqs[inext].len == 0u) break;
                        if (req_poff[iprev] + (uint64_t)reqs[iprev].len != req_poff[inext]) break;
                        if (span_bytes + (uint64_t)reqs[inext].len > (64ULL << 20)) break;
                        span_bytes += (uint64_t)reqs[inext].len;
                        n_sub++;
                    }
                }
                if (n_sub == 1) {
                    km_lane_pread_one(ln, req_poff[i0], reqs[i0].dst, reqs[i0].len, reqs[i0].user_tag);
                    u->total_inflight++;
                } else {
                    struct iovec iovs[KM_URING_MAX_MERGED];
                    for (int s_i = 0; s_i < n_sub; s_i++) {
                        int ri = lane_idx_list[g + s_i];
                        iovs[s_i].iov_base = reqs[ri].dst;
                        iovs[s_i].iov_len  = reqs[ri].len;
                    }
                    ssize_t r;
                    do {
                        r = preadv(ln->fd, iovs, n_sub, (off_t)req_poff[i0]);
                    } while (r < 0 && errno == EINTR);
                    int err_neg = (r < 0) ? -errno : 0;
                    ssize_t rem = (r > 0) ? r : 0;
                    ln->coalesced_reads += (uint64_t)(n_sub - 1);
                    for (int s_i = 0; s_i < n_sub; s_i++) {
                        int ri = lane_idx_list[g + s_i];
                        int32_t sub_res;
                        if (r < 0) {
                            sub_res = (int32_t)err_neg;
                        } else if ((uint64_t)rem >= (uint64_t)reqs[ri].len) {
                            sub_res = (int32_t)reqs[ri].len;
                            rem -= (ssize_t)reqs[ri].len;
                        } else {
                            sub_res = (int32_t)rem;
                            rem = 0;
                        }
                        ln->pread_cq[ln->pread_cq_tail].user_tag = reqs[ri].user_tag;
                        ln->pread_cq[ln->pread_cq_tail].res      = sub_res;
                        ln->pread_cq_tail = (ln->pread_cq_tail + 1) % KIMI_URING_MAX_CAP;
                        ln->inflight++;
                        u->total_inflight++;
                    }
                }
                g += n_sub;
            }
            continue;
        }
#else
        for (int g = 0; g < n_li; g++) {
            int i = lane_idx_list[g];
            km_lane_pread_one(ln, req_poff[i], reqs[i].dst, reqs[i].len, reqs[i].user_tag);
            u->total_inflight++;
        }
#endif
    }
    return queued;
}

int kimi_uring_harvest(kimi_uring *u, kimi_io_cqe *out, int max_out, int min_complete) {
    if (!u || u->n_lanes <= 0 || !out || max_out <= 0) return 0;
    if (min_complete > u->total_inflight) min_complete = u->total_inflight;
    if (min_complete > max_out) min_complete = max_out;

    int total = 0;
    while (total < max_out) {
        for (int step = 0; step < u->n_lanes && total < max_out; step++) {
            int li = (int)((u->harvest_cursor + (uint32_t)step) % (uint32_t)u->n_lanes);
            kimi_uring_lane *ln = &u->lanes[li];

            while (ln->pread_cq_head != ln->pread_cq_tail && total < max_out) {
                out[total++] = ln->pread_cq[ln->pread_cq_head];
                ln->pread_cq_head = (ln->pread_cq_head + 1) % KIMI_URING_MAX_CAP;
                ln->inflight--;
                u->total_inflight--;
            }

#if defined(__linux__)
            if (ln->use_uring && total < max_out) {
                uint32_t head = *ln->cq_head;
                uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)ln->cq_tail,
                                                     memory_order_acquire);
                uint32_t mask = *ln->cq_ring_mask;
                int got = 0;
                while (head != tail && total < max_out) {
                    struct io_uring_cqe *cqe = &ln->cqes[head & mask];
                    uint64_t ud = cqe->user_data;
                    int32_t  cr = cqe->res;
                    head++;
                    got++;
                    ln->hw_inflight--;
                    if ((ud & KM_URING_COAL_BIT) != 0ULL) {
                        uint32_t slot_id = (uint32_t)(ud & (KM_URING_COAL_BIT - 1ULL));
                        if (slot_id < KIMI_URING_MAX_CAP && ln->coal[slot_id].active) {
                            km_uring_coal_slot *cs = &ln->coal[slot_id];
                            int32_t rem = (cr > 0) ? cr : 0;
                            for (int s_i = 0; s_i < cs->n_sub; s_i++) {
                                int32_t sub_res;
                                if (cr < 0) {
                                    sub_res = cr;
                                } else if ((uint32_t)rem >= cs->sub_lens[s_i]) {
                                    sub_res = (int32_t)cs->sub_lens[s_i];
                                    rem -= sub_res;
                                } else {
                                    sub_res = rem;
                                    rem = 0;
                                }
                                if (total < max_out) {
                                    out[total].user_tag = cs->sub_tags[s_i];
                                    out[total].res      = sub_res;
                                    total++;
                                    ln->inflight--;
                                    u->total_inflight--;
                                } else {
                                    ln->pread_cq[ln->pread_cq_tail].user_tag = cs->sub_tags[s_i];
                                    ln->pread_cq[ln->pread_cq_tail].res      = sub_res;
                                    ln->pread_cq_tail = (ln->pread_cq_tail + 1) % KIMI_URING_MAX_CAP;
                                }
                            }
                            cs->active = false;
                        }
                    } else {
                        out[total].user_tag = (uint32_t)ud;
                        out[total].res      = cr;
                        total++;
                        ln->inflight--;
                        u->total_inflight--;
                    }
                }
                if (got > 0) {
                    atomic_store_explicit((_Atomic uint32_t *)ln->cq_head, head,
                                          memory_order_release);
                }
            }
#endif
        }

        if (total >= min_complete || u->total_inflight <= 0) break;

#if defined(__linux__)
        int active_uring_lanes = 0;
        int wait_li = -1;
        for (int step = 0; step < u->n_lanes; step++) {
            int li = (int)((u->harvest_cursor + (uint32_t)step) % (uint32_t)u->n_lanes);
            if (u->lanes[li].use_uring && u->lanes[li].hw_inflight > 0) {
                active_uring_lanes++;
                if (wait_li < 0) wait_li = li;
            }
        }
        if (wait_li < 0) {
            bool has_spill = false;
            for (int li = 0; li < u->n_lanes; li++) {
                if (u->lanes[li].pread_cq_head != u->lanes[li].pread_cq_tail) {
                    has_spill = true;
                    break;
                }
            }
            if (has_spill) continue;
            break;
        }
        u->harvest_cursor = (uint32_t)(wait_li + 1);
        kimi_uring_lane *wln = &u->lanes[wait_li];
        unsigned wait_n = (active_uring_lanes == 1 && wln->hw_inflight == wln->inflight)
                        ? (unsigned)(min_complete - total)
                        : 1u;
        if (wait_n > (unsigned)wln->hw_inflight)
            wait_n = (unsigned)wln->hw_inflight;
        int ret;
        do {
            ret = km_sys_io_uring_enter(wln->ring_fd, 0u,
                                        wait_n, IORING_ENTER_GETEVENTS);
        } while (ret < 0 && errno == EINTR);
        if (ret < 0) return (total > 0) ? total : -1;
#else
        break;
#endif
    }
    return total;
}

bool kimi_uring_write_substripe(const char *src_path, const char *dst_path,
                                uint32_t stripe_idx, uint32_t n_stripes, uint64_t unit_bytes) {
    if (!src_path || !dst_path || n_stripes < 2u || n_stripes > (uint32_t)KIMI_URING_MAX_LANES ||
        stripe_idx == 0u || stripe_idx >= n_stripes ||
        unit_bytes < 4096ULL || (unit_bytes % 4096ULL) != 0ULL)
        return false;

    plat_stat_t st;
    if (plat_stat(src_path, &st) != 0 || st.st_size <= 0) return false;
    uint64_t logical_size = (uint64_t)st.st_size;
    uint64_t src_fp = 0ULL;
    if (!km_file_fingerprint64(src_path, logical_size, &src_fp)) return false;

    FILE *sfp = plat_fopen(src_path, "rb");
    if (!sfp) return false;

    char tmp_p[4096];
    bool made = false;
    FILE *dfp = plat_fopen_partial(dst_path, "tmp", tmp_p, sizeof(tmp_p), &made);
    if (!dfp) {
        fclose(sfp);
        return false;
    }

    uint8_t hdr_page[4096];
    memset(hdr_page, 0, sizeof(hdr_page));
    kimi_stripe_hdr hdr = {
        .magic           = KIMI_STRIPE_MAGIC,
        .version         = 2u,
        .stripe_idx      = stripe_idx,
        .n_stripes       = n_stripes,
        .unit_bytes      = unit_bytes,
        .logical_size    = logical_size,
        .src_fingerprint = src_fp
    };
    memcpy(hdr_page, &hdr, sizeof(hdr));
    bool ok = fwrite(hdr_page, 1, sizeof(hdr_page), dfp) == sizeof(hdr_page);

    size_t chunk_cap = (unit_bytes < (4ULL << 20)) ? (size_t)unit_bytes : (size_t)(4ULL << 20);
    uint8_t *buf = (uint8_t *)malloc(chunk_cap);
    if (!buf) ok = false;

    uint64_t n_units = (logical_size + unit_bytes - 1ULL) / unit_bytes;
    for (uint64_t k = stripe_idx; ok && k < n_units; k += (uint64_t)n_stripes) {
        uint64_t off = k * unit_bytes;
        uint64_t rem = logical_size - off;
        if (rem > unit_bytes) rem = unit_bytes;
#if defined(_WIN32)
        if (_fseeki64(sfp, (__int64)off, SEEK_SET) != 0) { ok = false; break; }
#else
        if (fseeko(sfp, (off_t)off, SEEK_SET) != 0) { ok = false; break; }
#endif
        while (rem > 0ULL) {
            size_t step = (rem > (uint64_t)chunk_cap) ? chunk_cap : (size_t)rem;
            if (fread(buf, 1, step, sfp) != step ||
                fwrite(buf, 1, step, dfp) != step) {
                ok = false;
                break;
            }
            rem -= (uint64_t)step;
        }
    }

    free(buf);
    if (ok) ok = (fflush(dfp) == 0 && !ferror(dfp));
    if (fclose(dfp) != 0) ok = false;
    fclose(sfp);

    if (!ok || !plat_replace_file(tmp_p, dst_path)) {
        if (made) (void)plat_remove(tmp_p);
        return false;
    }
    return true;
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
