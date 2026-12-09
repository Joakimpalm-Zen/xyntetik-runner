// Platform abstraction: memory-mapped files, CPU count, paths, clocks.
// POSIX (Linux/macOS/BSD) and Windows (MinGW-w64 / MSYS2).
#ifndef RUNNER_COMPAT_H
#define RUNNER_COMPAT_H

#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>
#include <stdio.h>     // FILE: plat_env_file

// printf-style argument checking against the runtime that formats. MinGW's
// GCC reads format(printf) as Microsoft's rules, which have no %z, so every
// %zu in a helper that forwards to vsnprintf warned and misaligned the rest
// of its arguments; UCRT's vsnprintf prints %zu correctly. The MinGW headers
// name the archetype of the runtime they selected in __MINGW_PRINTF_FORMAT
// (gnu_printf for UCRT), which is what the libc printf itself is checked by.
#ifdef __MINGW32__
#include <stdio.h>
#endif
#if defined(__MINGW32__) && defined(__MINGW_PRINTF_FORMAT)
#define RUNNER_PRINTF(fmt, args) __attribute__((format(__MINGW_PRINTF_FORMAT, fmt, args)))
#else
#define RUNNER_PRINTF(fmt, args) __attribute__((format(printf, fmt, args)))
#endif

static inline bool checked_u64_add(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool checked_u64_mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

// map a regular file read-only; returns NULL on failure (missing, empty,
// directory, ...). The mapping outlives any internal handles.
void  *plat_mmap_ro(const char *path, size_t *size);
// Ask the OS to fault a whole range in as one unit. Advisory: it can never
// change what a later read returns, only how many faults that read costs.
void   plat_willneed(const void *addr, size_t len);
#ifdef __linux__
// The span one WILLNEED call is given on Linux: the smallest readahead window
// (max of read_ahead_kb and max_sectors_kb) over the devices of the files
// mapped so far, 128 KB before any (R3.41). Exposed for tests/test_willneed.c.
size_t plat_willneed_window(void);
#endif
// Whether plat_willneed actually does anything on this build+OS. POSIX always
// has madvise; Windows needs PrefetchVirtualMemory, which is resolved at
// runtime and absent before Windows 8. Callers use this so nothing announces
// a prefetch that silently is not happening — an A/B run against a banner
// that lies is worse than no A/B, which this project has paid for once
// already (the Metal shader library that failed to compile while --caps still
// advertised the backend).
bool   plat_willneed_available(void);
// Prefault a range of a READ-ONLY file mapping into process page tables on
// Linux so the kernel's LRU tracks the folios as mapped (referenced_ptes >= 1)
// rather than reclaiming them on the first inactive_file pass (R18.13).
// - plat_populate_cached_ro: default mode (C), mincore first and populate only
//   runs already resident in the page cache (zero new disk I/O, no
//   MADV_SEQUENTIAL toggle). Never falls back to full.
// - plat_populate_ro: opt-in full mode (A), MADV_SEQUENTIAL +
//   MADV_POPULATE_READ (with EINVAL touch-loop fallback) + MADV_NORMAL.
// Advisory and best-effort: never modifies bytes, no-op off Linux.
bool   plat_populate_available(void);
bool   plat_populate_ro(const void *addr, size_t len);
bool   plat_populate_cached_ro(const void *addr, size_t len,
                               uint64_t *mapped_bytes, uint64_t *lazy_bytes);
// Linux kernel 134fca9063ad (can_do_mincore): mincore only reports true
// page-cache residency when the caller owns the file or can write to it.
// Outside that condition, mincore cannot be trusted to gate cached-only
// populate (a root-owned read-only file would turn cached into a silent full
// read). Pure helper exposed for unit testing.
bool   plat_mincore_trustworthy_ids(uint32_t file_uid, uint32_t euid,
                                    bool writable);
bool   plat_file_mincore_safe(const char *path);
// Linux kernel LRU mode parsed from /sys/kernel/mm/lru_gen/enabled ("mglru"
// when non-zero, "classic" when 0 or absent). Returns NULL off Linux.
// Zero heap allocations. Pure parser exposed for unit testing.
const char *plat_linux_lru_mode_parse(const char *text);
const char *plat_linux_lru_mode(void);
// Hand the pages of a range of a READ-ONLY file mapping back to the OS: they
// leave this process's resident set, and a later read faults them back in
// from the file (normally the page cache) with the same bytes. Only whole
// pages inside the range go, so a neighbour sharing a boundary page keeps
// it. Advisory like plat_willneed: it changes residency, never a value.
// Never on a locked range (--mlock): Linux refuses it there, and the Windows
// call that trims the working set is the one that unlocks.
void   plat_release_pages(const void *addr, size_t len);
void   plat_munmap(void *p, size_t size);

// --- capacity: what this process may use ----------------------------------
//
// The host's numbers narrowed by the limits a container puts on this
// process. A cgroup's CPU quota (cpu.max) and memory limit (memory.max) are
// invisible to the affinity mask, the physical page count and
// /proc/meminfo: on the Linux CUDA lab box, a container held to 26 CPUs and
// 80 GiB on a 128-CPU, 268 GB host reported the host's numbers, and every
// default sized from them over-committed. plat_cpu_count, plat_ram_bytes and
// plat_ram_available_bytes return the effective fields below.
typedef struct {
    int         cpu_cores;            // min(host, ceil(quota / period))
    uint64_t    ram_bytes;            // min(host, the memory limit)
    uint64_t    ram_available_bytes;  // min(host, what the limit leaves)
    int         host_cpu_cores;       // the affinity mask, else the online count
    uint64_t    host_ram_bytes;       // physical memory
    uint64_t    host_ram_available_bytes;   // the OS's own available figure
    // "cgroup2" or "cgroup1" when a hierarchy was read (with or without a
    // limit in it), "none" when there is none (macOS, Windows)
    const char *limits_source;
    int         cpu_quota;            // tightest quota in CPUs, rounded up; 0 = none
    uint64_t    memory_max_bytes;     // tightest memory limit; 0 = none
} plat_capacity;

void        plat_capacity_get(plat_capacity *out);
// The reading behind plat_capacity_get from explicit sources, so a test can
// point it at a fixture tree. `cgroup_root` is the cgroup mount
// (/sys/fs/cgroup; NULL or absent: no hierarchy). `self_cgroup` is the
// process's membership file (/proc/self/cgroup); NULL, or no usable line in
// it, makes the mount root the process's cgroup. Each level from the
// process's cgroup up to the mount is read and the tightest limit wins, as
// the kernel enforces them. Available memory under a limit is the headroom
// (limit less usage) plus the cgroup's reclaimable file cache and slab, the
// same terms MemAvailable counts for the host.
void        plat_capacity_at(const char *cgroup_root, const char *self_cgroup,
                             int host_cpu_cores, uint64_t host_ram_bytes,
                             uint64_t host_ram_available_bytes, plat_capacity *out);
// A reading stood in for by a fixture (RUNNER_TEST_CGROUP_ROOT), lowered to
// the real one: every effective limit is the smaller of the two, and the host
// numbers are the real reading's, so a fixture can never raise a limit.
void        plat_capacity_lowered(const plat_capacity *real, const plat_capacity *fixture,
                                  plat_capacity *out);

int         plat_cpu_count(void);
// Ceiling on the DEFAULT thread count. Distinct from TP_MAX, which clamps an
// explicit -t: a caller who asks for 64 still gets 64.
//
// The halving rule below approximates physical cores on an SMT machine and is
// unmeasured; this ceiling is the measured part. Two independent sweeps found
// decode PEAKS at 32 threads and regresses above it - tpbench on a 64-core
// Zen 5 box (2026-08-13) and the 128-core Linux host sweep (2026-08-29), where
// both models peaked at t=32 and the previous default of 64 cost -41.0%
// decode and -55.3% prefill on the smaller one. The heuristic was not wrong,
// it lacked a ceiling.
#define PLAT_THREAD_DEFAULT_MAX 32
int         plat_default_thread_count(void);
// The policy as a pure function of the logical CPU count, so the many-core
// regime is testable on a machine that does not have many cores.
int         plat_thread_default_for(int logical_cpus);
uint64_t    plat_ram_bytes(void);

// --- weight residency -----------------------------------------------------
//
// runner mmaps its weights and the OS is free to evict them. On a machine
// under real memory pressure that turns every token into SSD paging, and it is
// invisible: tok/s, /health and --caps all stay green while a five-token reply
// takes a minute. Reported from a 16 GB M2 Pro driving an IDE, where a 1.2k
// prompt produced zero tokens in 300 s at 0% CPU. These four are what let
// runner say so.

// Wire the mapping into RAM. OPT-IN and expected to fail: locking 5 GB on a
// 16 GB machine can create the pressure it was meant to avoid, so a false
// return is a normal outcome to report, not an error to abort on.
bool        plat_mlock(void *p, size_t size);
void        plat_munlock(void *p, size_t size);
// The VM page size mlock and munlock round to (4 KB on x86, 16 KB on Apple
// Silicon); 0 when the platform will not say.
size_t      plat_page_size(void);

// Fraction of the mapping currently in physical memory, or -1.0 where the
// platform will not say. This is the direct answer to "is the model resident",
// which model *file size* cannot give: residency is a property of the moment.
double      plat_resident_fraction(const void *p, size_t size);
// Resident set of THIS process, in bytes, and the high-water mark; 0 when the
// platform will not say. Distinct from plat_resident_fraction, which asks how
// much of one MAPPING is in memory: a supervisor budgeting RAM across several
// runners needs the process total, including the KV cache, activations and
// allocator overhead that no mapping accounts for.
uint64_t    plat_proc_rss_bytes(void);
uint64_t    plat_proc_peak_rss_bytes(void);
bool        plat_proc_phys_footprint_bytes(uint64_t *out);   // macOS only; false elsewhere

// Major faults this process has taken — page-ins that went to disk. The delta
// across a request is the exact mechanism behind a paging stall, which beats
// inferring one from wall-clock: a slow request that took no major faults was
// slow for some other reason. 0 where unavailable.
uint64_t    plat_major_faults(void);

// The OS video-memory budget for THIS process on the adapter identified by
// an 8-byte LUID (IDXGIAdapter3::QueryVideoMemoryInfo, local segment):
// *budget is what the process may keep resident before the OS starts paging
// it, *usage what it holds now. True only where the OS publishes one
// (WDDM); false on every other platform and when the query is unavailable,
// which the caller treats as "budget unknown", never as zero. The driver's
// own free-memory count knows nothing of this: on a 12 GB card shared with
// the desktop it promised 11.7 GB, and WDDM then paged the process over PCIe
// (2026-09-14 Windows report).
bool        plat_gpu_os_budget(const unsigned char luid[8], uint64_t *budget,
                               uint64_t *usage);
// The same query read now, plus the non-local segment's current usage: the
// process's allocations WDDM keeps in system memory (Task Manager's "shared
// GPU memory"). A usage above the budget, or a large non-local figure, is
// video memory being paged over PCIe. False exactly where the above is.
bool        plat_gpu_os_vidmem(const unsigned char luid[8], uint64_t *budget,
                               uint64_t *usage, uint64_t *nonlocal);
// The page-fault counter plat_major_faults reads: "major" where the OS
// separates page-ins from disk (POSIX ru_majflt), "all" where it does not
// (Windows PageFaultCount counts soft faults too). Reported beside the
// number so a reader knows what it means on the machine it came from.
const char *plat_page_fault_counter(void);

// Physically available RAM: free plus what the OS would reclaim on demand. NOT
// total RAM, because "model fits in RAM" is the test that passes right before
// the machine starts thrashing. Inside a memory limit, what the limit leaves
// (plat_capacity). 0 where unavailable.
uint64_t    plat_ram_available_bytes(void);
bool        plat_file_readable(const char *path);
// A whole regular file as a malloc'd buffer with a NUL after the last byte
// (*n_out gets the byte count without it). NULL when the file cannot be
// opened or measured, is larger than max_bytes (0 = no cap), cannot be
// allocated, or does not read back in full: a short or failed read is an
// error, never a shorter file.
char       *plat_read_file(const char *path, size_t max_bytes, size_t *n_out);
bool        plat_file_size(FILE *f, uint64_t *out);   // 64-bit, position left at the start
// n bytes from the operating system's random generator; false when it has none.
bool        plat_random(uint8_t *out, size_t n);
// R17.9 and R3.60: whether the variable `name` (n bytes) is a switch that may
// change arithmetic: a RUNNER_ one a source reads (src/runner_switches.h,
// R6.162) outside the inert set, or XR_SSM_CHUNK / XR_SSM_SERIAL. One rule for
// a training record's environment and a row's route identity (compat.c).
bool        runner_switch_counts(const char *name, size_t n);
// R6.162: whether a RUNNER_ name is one Runner knows: read by a source, or in
// the inert set (names only the test harness or a CI runner sets). A name that
// is neither is named at startup and ignored. Any other name is not Runner's
// to judge and reads true.
bool        runner_switch_known(const char *name, size_t n);
// a new file for writing: created exclusively, never through a link; NULL if the
// name exists
FILE       *plat_fopen_new(const char *path);
// a new temporary file beside `path` ("%s.%s-%s", ext defaults to "partial")
// with an unpredictable 16-hex suffix (fixed only by RUNNER_TEST_PARTIAL_SUFFIX
// in tests), opened via plat_fopen_new(). *made_out (when non-NULL) is set
// true iff a FILE* is returned so callers unlink only what this call created.
FILE       *plat_fopen_partial(const char *path, const char *ext,
                               char *tmp_out, size_t tmp_cap, bool *made_out);
// The last path component: what follows the last '/' or '\\' (both count on
// every platform, so a path spelled the other platform's way still names
// its file), or the whole string when it has neither.
const char *plat_path_base(const char *path);
// mkdir that counts an existing directory as success (mode 0755 on POSIX)
bool        plat_mkdir_exist_ok(const char *path);
double      plat_now(void);        // monotonic seconds

// The ANSI code page of this process: the one Windows' narrow (-A) APIs and
// the C runtime read and write text in (GetACP(); 65001 is UTF-8). With the
// manifest runner.exe carries (src/runner.manifest) it is 65001 on Windows 10
// version 1903 and later; a lower number means that manifest was missing or
// not honoured, which --caps reports so the regression is visible. 0 on other
// platforms, where arguments, file names and the environment are bytes.
unsigned    plat_code_page(void);
// Whether this executable carries a manifest that asks for the UTF-8 code
// page, read back from its own resources; false on other platforms.
bool        plat_utf8_manifest(void);

// --- UTF-8 at the operating-system boundary --------------------------------
//
// Every string runner holds is UTF-8: prompts, file names, environment
// values. POSIX passes bytes through, so on Linux and macOS the calls below
// are the libc calls themselves. Windows' narrow C runtime and -A APIs read
// text in the process's ANSI code page instead. runner.exe's manifest makes
// that UTF-8 on Windows 10 1903 and later; on an older Windows, or with the
// manifest stripped, a cp1252 system read the two UTF-8 bytes of an accented
// letter as two cp1252 characters and an ideograph as "?". So every file
// name in src/ goes through these doors, which on Windows convert UTF-8 to
// UTF-16 and call the wide entry points: what a name means no longer
// depends on the code page. tests/test_utf8_io.py holds both builds to it,
// and holds src/ to these doors.

// First thing in main(). On Windows: argv becomes the command line as the
// OS holds it (UTF-16, split by the C runtime's own rules) in UTF-8, the C
// runtime's environment table is rewritten in UTF-8 where it was not
// already, and a console on stdout or stderr is switched to the UTF-8 output
// code page until exit (redirected output is bytes, and needs nothing).
// Nothing elsewhere.
void plat_utf8_startup(int *argc, char ***argv);

// The doors convert in buffers of their own and hand nothing back to free,
// apart from plat_executable_path and plat_console_read_line. That matters:
// the tests/test_*_oom.c gates compile model.c, instances.c and others with
// counting allocators, and read a free() there of memory compat.c allocated
// as a release with no allocation behind it. None of those modules calls the
// two that do hand memory back.
#ifdef _WIN32
// CreateFileW with a UTF-8 name: the arguments and the result are
// CreateFile's (a HANDLE, INVALID_HANDLE_VALUE on failure with GetLastError()
// as the call set it), spelled without <windows.h>.
void *plat_create_file(const char *path, unsigned long access, unsigned long share,
                       void *security, unsigned long disposition, unsigned long flags);

// 64-bit sizes and times: MinGW's stat() keeps st_size in 32 bits and fails
// with EOVERFLOW on every file over 2 GiB, which is every real model.
typedef struct _stat64 plat_stat_t;
FILE *plat_fopen(const char *path, const char *mode);
// reopen `stream` (stdout) on path, as freopen
FILE *plat_freopen(const char *path, const char *mode, FILE *stream);
int   plat_open(const char *path, int flags, int mode);
int   plat_remove(const char *path);
int   plat_rename(const char *from, const char *to);
int   plat_mkdir(const char *path, int mode);     // mode: POSIX only
int   plat_rmdir(const char *path);
// stat() as MinGW's POSIX one behaves: a trailing separator names the
// directory itself ("dir/" is "dir"), except at a root
int   plat_stat(const char *path, plat_stat_t *st);
int   plat_setenv(const char *name, const char *value);
// One line typed at the console that is stdin, without its line ending, as
// malloc'd UTF-8; NULL at the end of input (Ctrl+Z first on a line, as the C
// runtime reads a console, or a read that fails), with *oom set when memory
// ran out. Read in UTF-16 (ReadConsoleW): the narrow read gives the
// console's input code page, 437 or 850 out of the box, whatever the
// process's own code page is, so a typed "e acute" arrived as one cp850 byte.
// Only for a stdin that plat_is_terminal(0) calls a console.
char *plat_console_read_line(bool *oom);
#else
typedef struct stat plat_stat_t;
#define plat_fopen(path, mode)        fopen(path, mode)
#define plat_freopen(path, mode, f)   freopen(path, mode, f)
#define plat_open(path, flags, mode)  open(path, flags, mode)
#define plat_remove(path)             remove(path)
#define plat_rename(from, to)         rename(from, to)
#define plat_mkdir(path, mode)        mkdir(path, mode)
#define plat_rmdir(path)              rmdir(path)
#define plat_stat(path, st)           stat(path, st)
#define plat_setenv(name, value)      setenv(name, value, 1)
#endif

// The absolute form of `path` in `out`; false when it fails or does not fit.
// The platform's own rules, as before: POSIX realpath() resolves links and
// needs the file to exist, Windows _fullpath() only joins and normalises.
bool plat_realpath(const char *path, char *out, size_t cap);

// A directory's entry names, "." and ".." included, in UTF-8. A name is
// valid until the next plat_readdir on the same handle.
typedef struct plat_dir plat_dir;
// Metadata without following a symlink/reparse point. When *link is true,
// the caller must skip it; the remaining metadata is not usable on Windows.
int         plat_stat_nofollow(const char *path, plat_stat_t *st, bool *link);
plat_dir   *plat_opendir(const char *path);
const char *plat_readdir(plat_dir *d);
void        plat_closedir(plat_dir *d);

// Run argv[0], looked up on PATH, with argv (NULL-terminated), and wait: its
// exit code, or -1 when it could not be started. On Windows every argument
// is quoted by the C runtime's rules first, because the spawn functions join
// argv with spaces and quote nothing: "C:\Program Files\x" reached the
// child as two arguments.
int plat_spawn_wait(const char *const argv[]);
// The same, with `input` (at most PLAT_SPAWN_STDIN_MAX bytes) as the child's
// standard input: how a secret reaches a program without sitting in its
// arguments, which every user of the machine can read in the process list.
// A NULL input leaves the child the caller's own standard input.
#define PLAT_SPAWN_STDIN_MAX 4096
int plat_spawn_wait_stdin(const char *const argv[], const char *input, size_t n);

// Re-exec this image with one argument, no shell, no inherited
// descriptors, and no caller wait. False if launch could not be scheduled.
bool plat_spawn_self_detached(const char *arg);

// Close every open descriptor above the standard three by listing the open
// ones (Linux, from /proc): what the detached spawn falls back to where the
// kernel cannot close them in one call. False on a platform or in a sandbox
// with no listing, and then nothing is promised about what was closed.
bool plat_close_listed_descriptors(void);

// Install a completed same-filesystem temporary file at `path`, replacing an
// existing regular file. POSIX rename() has replacement semantics; Windows
// needs MoveFileEx(..., REPLACE_EXISTING) for the same operation.
bool        plat_replace_file(const char *tmp_path, const char *path);

// Cross-process publish lock using `<path>.publish.lock` (`flock` on POSIX,
// `CreateFileW` + `LockFileEx` on Windows). Works in unreadable (`0300`)
// directories, verifies live file identity on acquisition, retries only EINTR,
// and unlinks cleanly while holding the lock on unlock (an unlocked leftover
// after SIGKILL/power loss is harmless and reused on the next acquisition).
typedef enum {
    PLAT_LOCK_OK = 0,
    PLAT_LOCK_UNSUPPORTED,
    PLAT_LOCK_ERROR,
} plat_lock_status;

plat_lock_status plat_publish_lock(const char *path, void **lock_out);
void             plat_publish_unlock(void *lock);

typedef struct {
    int  (*install_out)(const char *tmp, const char *out);
    bool (*replace_sidecar)(const char *tmp, const char *out);
    int  (*remove_file)(const char *path);
    int  (*lock_pub)(const char *path, void **lock_out);
    void (*unlock_pub)(void *lock);
} plat_publish_ops;

// Publish `out_tmp -> out_path` and optional `sidecar_tmp -> sidecar_out` as a
// locked pair: snapshot any existing `sidecar_out` to a ready-to-rename backup
// file first, replace `sidecar_out` (Step A), then replace `out_path` (Step B).
// A failed Step B atomically rolls back `sidecar_out` via ONE replace of the
// pre-staged backup (no new write at failure time).
//
// Crash window: a hard kill between Step A and Step B leaves the NEW record
// beside the OLD output; `--lineage` and KV snapshot loading detect and refuse
// that mismatch rather than trusting it.
//
// When `kept_tmp_out != NULL`, `out_tmp` is preserved on backup/Step-A/Step-B
// install failure (`*kept_tmp_out = true`) and named on stderr; when NULL (or
// on pre-publish lock refusal / `no_overwrite`), `out_tmp` is removed.
// Returns 0 on success, -2 if `no_overwrite` saw an existing file, -1 on error.
int plat_publish_pair(const char *out_tmp, const char *out_path,
                      const char *sidecar_tmp, const char *sidecar_out,
                      bool no_overwrite, bool *kept_tmp_out,
                      const plat_publish_ops *ops);

// An openable path for the executable image of this process, independent of
// argv[0] and the current working directory. Caller frees; NULL on failure.
char       *plat_executable_path(void);
// The directory holding this executable's image, symlinks resolved, with its
// trailing separator: where files shipped beside the binary are. Caller frees.
char       *plat_executable_dir(void);

// exit(0) this process when pid dies — supervisors pass their own pid so a
// SIGKILLed xyntetik-thane cannot leave an orphaned runner. pid <= 0 = no-op.
void        plat_parent_watch(long pid);

void        plat_sleep_ms(int ms);
// R20: the running image's own identity where the platform gives one from
// memory (macOS: the main image's LC_UUID; Windows: the PE build id); false elsewhere
bool        plat_running_image_id(char *out, size_t cap);
long        plat_pid_self(void);

// Is file descriptor `fd` a terminal a person is at? On Windows a console,
// not merely a character device: _isatty() is also true for NUL, which is
// where services, process managers and subprocess.DEVNULL put stdin.
bool        plat_is_terminal(int fd);

// Is `pid` a process that still exists? Used to reap registry entries left by
// runners that died without deregistering (SIGKILL, crash, OOM killer).
bool        plat_pid_alive(long pid);

// Opaque process-creation stamp, false when the platform cannot report one.
// The unit is per-platform (Linux: seconds since boot; Windows/macOS: seconds
// since the epoch): values are only ever compared for equality against stamps
// recorded on the same machine, so files that store them must not outlive a
// boot. Pids are recycled, so an entry whose pid is alive but whose stamp has
// moved belongs to an unrelated process and is still dead for reaping purposes.
bool        plat_pid_start_time(long pid, uint64_t *out);

// Durable-but-transient scratch directory: $XDG_RUNTIME_DIR, else the platform
// temp directory, else /tmp. Never NULL.
const char *plat_runtime_dir(void);

// Read-modify-write `path` under an exclusive cross-process lock.
//
// The whole file is read, handed to `fn`, and whatever `fn` returns (a malloc'd
// NUL-terminated string, or NULL to leave the file untouched) is written back;
// the lock is held across all of it, so concurrent callers serialise. `in` is
// "" for a file that does not exist yet.
//
// Returns false when the file could not be opened/read or the complete update
// could not be written. When the platform has no working lock the
// read-modify-write still happens unlocked — an unlockable filesystem must not
// stop a runner from starting.
// This is transient process accounting, not crash-durable storage: complete
// writes precede truncation, but no forced durability flush is performed.
typedef char *(*plat_rmw_fn)(const char *in, size_t in_len, void *ud);
bool        plat_file_rmw(const char *path, plat_rmw_fn fn, void *ud);

// Strict numeric parsing shared by CLI flags and environment overrides.
// parse_* return false (leaving *out untouched) on empty/garbage/overflow/sign/
// non-finite input. env_* read getenv(name): absent keeps `cur`, invalid warns
// to stderr and keeps `cur` — never a silent zero.
bool      parse_i64(const char *s, long long lo, long long hi, long long *out);
bool      parse_u64(const char *s, uint64_t lo, uint64_t hi, uint64_t *out);
bool      parse_f64(const char *s, double lo, double hi, double *out);
long long env_i64(const char *name, long long lo, long long hi, long long cur);
uint64_t  env_u64(const char *name, uint64_t lo, uint64_t hi, uint64_t cur);
double    env_f64(const char *name, double lo, double hi, double cur);

// Process-wide state any thread may reach first. A plain static set on first
// use is a data race when two threads get there together (two slots, or an
// embedder's two engines, starting cold), so these two are the shared forms.
//
// plat_once: true for exactly one caller, the first; *flag starts false. For
// a notice said once per process.
bool plat_once(_Atomic bool *flag);
// plat_env_file: the file an environment variable names, opened for append
// by the first caller and kept; NULL when the variable is unset or the open
// failed (which is warned once). Zero-initialise the struct.
typedef struct { _Atomic int state; FILE *fp; } plat_env_file;
FILE *plat_env_file_get(plat_env_file *f, const char *env);

// --- a note for a wait that would otherwise be silent ---------------------
//
// R10.29: the first load of the GPU kernels on a new card or driver sits for
// about 33 s while the driver compiles them, and nothing said why. A note
// begun before such a call says `line` once on `out`, from a watcher thread,
// if the call is still running after `after_s` seconds; ended in time, it says
// nothing. End returns whether the line was said, and frees the note. Begin
// returns NULL when no watcher could start; end takes NULL and returns false.
// A file's size, stable index and modification and creation times, without
// reading it; false with errno in *err (R6.68.30, model_file_identity's
// platform half)
bool plat_file_identity(const char *path, uint64_t *size, uint64_t *ino,
                        int64_t *mtime, int64_t *ctime, int *err);

typedef struct plat_slow_note plat_slow_note;
plat_slow_note *plat_slow_note_begin(FILE *out, const char *line, double after_s);
bool            plat_slow_note_end(plat_slow_note *n);

#endif
