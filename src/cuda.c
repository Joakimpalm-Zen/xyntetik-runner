// CUDA backend: the forward pass on NVIDIA GPUs through the driver API, loaded
// at run time (no toolkit needed; no driver means the CPU). Kernels: kernels.cu,
// embedded as PTX. Weights are copied to VRAM once; the KV cache lives there with
// the host copy authoritative (host rows upload lazily, device rows copy back).
#include "runner.h"
#include "upload_report.h"
#include "kernel_args.h"   // shared with src/kernels.cu — see the header
#include "gpu_tables.h"    // the per-layer tables and mixer weights, one list (R6.68.29)
#include "compat.h"     // plat_ram_available_bytes for the unified-pool budget
#include <stdatomic.h>

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
// clock_gettime/CLOCK_MONOTONIC in prof_now: not transitively available on
// every libc, so include it directly rather than relying on another header
#include <time.h>
// stat() identifies the weight file for the shared-upload registry, and the
// registry itself is mutex-guarded: slots load in parallel with serving
#include <pthread.h>
#include <sys/stat.h>

#if defined(__SANITIZE_ADDRESS__)
#define RUNNER_CUDA_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RUNNER_CUDA_ASAN 1
#endif
#endif
#ifdef RUNNER_CUDA_ASAN
#include <sanitizer/asan_interface.h>
#endif

#ifdef _WIN32
#include <windows.h>
typedef HMODULE dl_t;
static dl_t dl_open(void) { return LoadLibraryA("nvcuda.dll"); }
static void *dl_sym(dl_t h, const char *s) { return (void *)GetProcAddress(h, s); }
#else
#include <dlfcn.h>
typedef void *dl_t;
static dl_t dl_open(void) {
    dl_t h = dlopen("libcuda.so.1", RTLD_NOW);
    return h ? h : dlopen("libcuda.so", RTLD_NOW);
}
static void *dl_sym(dl_t h, const char *s) { return dlsym(h, s); }
#endif

#include "kernels_ptx.h"
#include "kernels_ptx80.h"   // the compute_80 TC2 kernels (kernels_sm80.cu, E1)
#include "kernels_params.h"  // each kernel's parameter count: KPARAMS_CHECK on every launch below (R6.161.3)
#include "pm_order.h"   // PM_IN_ORDER: sums a portable build keeps in order (R6.86)
#include "qsa_score.h"

// ------------------------------------------------- driver API (what we use)

typedef int       CUresult;   // CUDA_SUCCESS == 0
typedef int       CUdevice;
typedef void     *CUcontext;
typedef void     *CUmodule;
typedef void     *CUfunction;
typedef uint64_t  CUdeviceptr;
typedef void     *CUstream;
typedef void     *CUgraph;
typedef void     *CUgraphExec;
// R4.48.47 stage A: cuMemcpy2D's descriptor (the driver's CUDA_MEMCPY2D, the _v2 ABI); the resident prompt packs its
// depth reads' states with it, device to device (memory type 2)
typedef struct {
    size_t srcXInBytes, srcY;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} cu_memcpy2d;

static struct {
    dl_t lib;
    CUresult (*Init)(unsigned);
    CUresult (*DeviceGetCount)(int *);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*DeviceGetName)(char *, int, CUdevice);
    // _v2 is the one that reports a MIG *instance* UUID; the v1 entry point
    // reports the parent card, which is identical for every slice on it.
    CUresult (*DeviceGetUuid_v2)(unsigned char *, CUdevice);
    CUresult (*DeviceGetUuid)(unsigned char *, CUdevice);
    CUresult (*DeviceGetPCIBusId)(char *, int, CUdevice);
    // Windows only (NULL elsewhere): the adapter LUID, which is how the OS
    // video-memory budget is looked up for the same device (compat.c)
    CUresult (*DeviceGetLuid)(char *, unsigned int *, CUdevice);
    CUresult (*PrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*PrimaryCtxRelease)(CUdevice);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*MemGetInfo)(size_t *, size_t *);
    CUresult (*DeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*MemAlloc)(CUdeviceptr *, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*MemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*MemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*MemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
    CUresult (*MemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    CUresult (*Memcpy2D)(const cu_memcpy2d *);   // optional: the resident prompt's read packs (R4.48.47)
    CUresult (*MemsetD8)(CUdeviceptr, unsigned char, size_t);
    CUresult (*MemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);  // optional
    CUresult (*ModuleLoadData)(CUmodule *, const void *);
    CUresult (*ModuleLoadDataEx)(CUmodule *, const void *, unsigned, int *, void **);
    CUresult (*ModuleUnload)(CUmodule);
    CUresult (*ModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                             unsigned, unsigned, unsigned,
                             unsigned, void *, void **, void **);
    CUresult (*CtxSynchronize)(void);
    CUresult (*GetErrorString)(CUresult, const char **);
    // optional: a kernel asking for more than 48 KB of dynamic shared
    // memory (TC2) opts in through it; absent, that kernel stays unused
    CUresult (*FuncSetAttribute)(CUfunction, int, int);
    CUresult (*FuncGetAttribute)(int *, int, CUfunction);   // optional (R8.24.1 B4)
    // optional: page-locked host staging (X3's KV gather); absent, pageable
    CUresult (*MemAllocHost)(void **, size_t);
    CUresult (*MemFreeHost)(void *);
    // optional (R8.24.1): --train-gpu's host buffers registered for the run;
    // absent, they stay pageable
    CUresult (*MemHostRegister)(void *, size_t, unsigned);
    CUresult (*MemHostUnregister)(void *);
    // optional (R6.161.1): the KV tap's mapped host buffer, a test seam
    CUresult (*MemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned);
    // optional: CUDA graphs for the single-token decode path (Experiment A).
    // Not required for the backend to function — see cu_graphs_ok().
    CUresult (*StreamCreate)(CUstream *, unsigned);
    CUresult (*StreamDestroy)(CUstream);
    CUresult (*StreamSynchronize)(CUstream);
    CUresult (*StreamBeginCapture)(CUstream, int);
    CUresult (*StreamEndCapture)(CUstream, CUgraph *);
    CUresult (*GraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (*GraphLaunch)(CUgraphExec, CUstream);
    CUresult (*GraphExecDestroy)(CUgraphExec);
    CUresult (*GraphDestroy)(CUgraph);
    // optional: CUDA events for RUNNER_CUDA_PROFILE phase timing
    CUresult (*EventCreate)(void **, unsigned);
    CUresult (*EventRecord)(void *, CUstream);
    CUresult (*EventSynchronize)(void *);
    CUresult (*EventElapsedTime)(float *, void *, void *);
    CUresult (*EventDestroy)(void *);
} cu;

// ---------------------------------------------------- RUNNER_CUDA_PROFILE
// A coarse phase breakdown, off by default: CUDA events between kernel groups
// on the plain (non-graph) path, summed in gpu_free(). `prof` is one
// unsynchronized global: a single-thread development instrument only.
typedef void *CUevent;
enum { PH_NORM = 0, PH_MATVEC, PH_ROPE, PH_ATTN, PH_ELEM, PH_LOGITS, PH_HOSTMOE, PH_N };
static const char *PH_NAME[PH_N] = {
    "norms(rms+qk)", "matvec", "rope", "attention", "elementwise", "logits-mv",
    "host-experts" };   // the stream's idle span around a host-resident expert layer
// two independent accumulator sets: mode 0 = prefill/batch tiles (tn>1, _b
// kernels), mode 1 = single-token decode (tn==1, k_mv_* kernels). Set per
// gpu_forward_batch call from n, so one run yields both clean breakdowns.
enum { M_BATCH = 0, M_SINGLE = 1, M_N = 2 };
static struct {
    int      on;            // RUNNER_CUDA_PROFILE set
    int      inited;        // events allocated
    int      capturing;     // inside graph capture: do not mark
    int      cur_mode;      // M_BATCH or M_SINGLE for the in-flight call
    CUevent  ev[4096];      // per-call event pool
    int      ph[4096];      // phase tag of the group ending at ev[k]
    int      nev;           // events used this call
    double   t_ph[M_N][PH_N];      // accumulated GPU ms per phase
    long long total_launches[M_N]; // exact kernel launches
    long long n_tiles[M_N], n_tokens[M_N];
    double   wall_ms[M_N];
    double   t_stage[M_N], t_copyback[M_N], t_logitscp[M_N], t_sync[M_N];
    double   qpc_hz;
} prof;

static double prof_now(void) {
#ifdef _WIN32
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / prof.qpc_hz;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

// newer drivers export the 64-bit entry points under _v2 names; the plain
// names are the legacy 32-bit-era ABI and must not be used
static void *sym2(const char *name) {
    char v2[64];
    snprintf(v2, sizeof(v2), "%s_v2", name);
    void *p = dl_sym(cu.lib, v2);
    return p ? p : dl_sym(cu.lib, name);
}

// Loaded once per process (cu_load). This body set cu.lib before filling the
// table cu.lib guards, so a second engine initialising at that moment saw
// "loaded" and could call a NULL cu.Init; and a later call answered true even
// when the first had found a required symbol missing.
static _Atomic unsigned long g_driver_loads;   // R4.48.70
unsigned long gpu_driver_load_attempts(void) { return g_driver_loads; }

static bool cu_load_now(void) {
    g_driver_loads++;   // the attempt counts, whether or not the library is there
    cu.lib = dl_open();
    if (!cu.lib) return false;
    cu.Init              = dl_sym(cu.lib, "cuInit");
    cu.DeviceGetCount    = dl_sym(cu.lib, "cuDeviceGetCount");
    cu.DeviceGet         = dl_sym(cu.lib, "cuDeviceGet");
    cu.DeviceGetName     = dl_sym(cu.lib, "cuDeviceGetName");
    // all three optional: without them gpu_device_id falls back a step at a
    // time, and an unidentifiable GPU still gets a (coarser) registry
    cu.DeviceGetUuid_v2  = dl_sym(cu.lib, "cuDeviceGetUuid_v2");
    cu.DeviceGetUuid     = dl_sym(cu.lib, "cuDeviceGetUuid");
    cu.DeviceGetPCIBusId = dl_sym(cu.lib, "cuDeviceGetPCIBusId");
    cu.DeviceGetLuid     = dl_sym(cu.lib, "cuDeviceGetLuid");   // optional
    cu.PrimaryCtxRetain  = dl_sym(cu.lib, "cuDevicePrimaryCtxRetain");
    cu.PrimaryCtxRelease = sym2("cuDevicePrimaryCtxRelease");
    cu.CtxSetCurrent     = dl_sym(cu.lib, "cuCtxSetCurrent");
    cu.MemGetInfo        = sym2("cuMemGetInfo");
    // optional: every driver since CUDA 2.0 has it, but treating it as
    // required would brick init over a probe whose absence just means
    // "assume discrete"
    cu.DeviceGetAttribute = dl_sym(cu.lib, "cuDeviceGetAttribute");
    cu.MemAlloc          = sym2("cuMemAlloc");
    cu.MemFree           = sym2("cuMemFree");
    cu.MemcpyHtoD        = sym2("cuMemcpyHtoD");
    cu.MemcpyDtoH        = sym2("cuMemcpyDtoH");
    cu.MemcpyDtoD        = sym2("cuMemcpyDtoD");
    cu.MemcpyHtoDAsync   = sym2("cuMemcpyHtoDAsync");
    cu.MemcpyDtoDAsync   = sym2("cuMemcpyDtoDAsync");
    cu.Memcpy2D          = sym2("cuMemcpy2D");
    cu.MemsetD8          = sym2("cuMemsetD8");
    cu.MemsetD8Async     = sym2("cuMemsetD8Async");
    cu.ModuleLoadData    = dl_sym(cu.lib, "cuModuleLoadData");
    cu.ModuleUnload      = dl_sym(cu.lib, "cuModuleUnload");
    // optional: only a failed load uses it, for the driver's JIT log (R6.90)
    cu.ModuleLoadDataEx  = dl_sym(cu.lib, "cuModuleLoadDataEx");
    cu.ModuleGetFunction = dl_sym(cu.lib, "cuModuleGetFunction");
    cu.LaunchKernel      = dl_sym(cu.lib, "cuLaunchKernel");
    cu.CtxSynchronize    = dl_sym(cu.lib, "cuCtxSynchronize");
    cu.GetErrorString    = dl_sym(cu.lib, "cuGetErrorString");
    cu.FuncSetAttribute  = dl_sym(cu.lib, "cuFuncSetAttribute");
    cu.FuncGetAttribute  = dl_sym(cu.lib, "cuFuncGetAttribute");
    cu.MemAllocHost      = sym2("cuMemAllocHost");
    cu.MemFreeHost       = dl_sym(cu.lib, "cuMemFreeHost");
    cu.MemHostRegister   = sym2("cuMemHostRegister");
    cu.MemHostUnregister = dl_sym(cu.lib, "cuMemHostUnregister");
    cu.MemHostGetDevicePointer = sym2("cuMemHostGetDevicePointer");
    // optional graph entry points — absence just disables the graph path
    cu.StreamCreate       = dl_sym(cu.lib, "cuStreamCreate");
    cu.StreamDestroy      = sym2("cuStreamDestroy");
    cu.StreamSynchronize  = dl_sym(cu.lib, "cuStreamSynchronize");
    cu.StreamBeginCapture = sym2("cuStreamBeginCapture");
    cu.StreamEndCapture   = sym2("cuStreamEndCapture");
    cu.GraphInstantiateWithFlags = dl_sym(cu.lib, "cuGraphInstantiateWithFlags");
    cu.GraphLaunch        = dl_sym(cu.lib, "cuGraphLaunch");
    cu.GraphExecDestroy   = dl_sym(cu.lib, "cuGraphExecDestroy");
    cu.GraphDestroy       = dl_sym(cu.lib, "cuGraphDestroy");
    cu.EventCreate        = dl_sym(cu.lib, "cuEventCreate");
    cu.EventRecord        = dl_sym(cu.lib, "cuEventRecord");
    cu.EventSynchronize   = dl_sym(cu.lib, "cuEventSynchronize");
    cu.EventElapsedTime   = dl_sym(cu.lib, "cuEventElapsedTime");
    cu.EventDestroy       = sym2("cuEventDestroy");
    return cu.Init && cu.DeviceGetCount && cu.DeviceGet && cu.DeviceGetName &&
           cu.PrimaryCtxRetain && cu.PrimaryCtxRelease && cu.CtxSetCurrent &&
           cu.MemGetInfo && cu.MemAlloc && cu.MemFree && cu.MemcpyHtoD &&
           cu.MemcpyDtoH && cu.MemcpyDtoD && cu.MemsetD8 && cu.ModuleLoadData && cu.ModuleUnload &&
           cu.ModuleGetFunction && cu.LaunchKernel && cu.CtxSynchronize;
}

// ----------------------------------------------------- capture exclusion
// Streams are blocking, so a synchronous call (copy, memset, alloc, free,
// module load, sync) waits on every engine's stream, and CUDA fails it and the
// capture while any stream is being captured. g_capture_mu keeps the two
// apart: held for a capture's window and by each such call (cu_guard_syncing's
// wrappers).
static pthread_mutex_t g_capture_mu = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local bool t_capturing;
static struct {
    CUresult (*MemAlloc)(CUdeviceptr *, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*MemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*MemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
    CUresult (*Memcpy2D)(const cu_memcpy2d *);
    CUresult (*MemsetD8)(CUdeviceptr, unsigned char, size_t);
    CUresult (*ModuleLoadData)(CUmodule *, const void *);
    CUresult (*ModuleLoadDataEx)(CUmodule *, const void *, unsigned, int *, void **);
    CUresult (*ModuleUnload)(CUmodule);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                             unsigned, unsigned, unsigned,
                             unsigned, void *, void **, void **);
    CUresult (*CtxSynchronize)(void);
} cu_raw;

// The first synchronous call this thread made while capturing. Such a call
// cannot be recorded: it fails the capture, or would run once and never on a
// replay. The guarded wrappers note it and a failed capture names it.
static _Thread_local const char *t_capture_sync;
#define CAPTURE_NOTE(name) do { if (t_capturing && !t_capture_sync) t_capture_sync = (name); } while (0)

#define SYNC_GUARDED(call) do {                                   \
        bool held_ = !t_capturing;                                \
        if (held_) pthread_mutex_lock(&g_capture_mu);             \
        r_ = (call);                                              \
        if (held_) pthread_mutex_unlock(&g_capture_mu);           \
    } while (0)

// every allocation the engine holds (gpu_live_buffers): the free path is a
// hand-kept list beside the allocation sites, and this count is what shows
// the two have drifted
static _Atomic long g_live_bufs;
static CUresult guarded_MemAlloc(CUdeviceptr *p, size_t n) {
    CAPTURE_NOTE("cuMemAlloc");
    CUresult r_; SYNC_GUARDED(cu_raw.MemAlloc(p, n));
    if (r_ == 0) g_live_bufs++;
    return r_;
}
static CUresult guarded_MemFree(CUdeviceptr p) {
    CAPTURE_NOTE("cuMemFree");
    CUresult r_; SYNC_GUARDED(cu_raw.MemFree(p));
    if (r_ == 0) g_live_bufs--;
    return r_;
}
static CUresult guarded_MemcpyHtoD(CUdeviceptr d, const void *h, size_t n) {
    CAPTURE_NOTE("cuMemcpyHtoD");
    CUresult r_; SYNC_GUARDED(cu_raw.MemcpyHtoD(d, h, n)); return r_;
}
static CUresult guarded_MemcpyDtoH(void *h, CUdeviceptr d, size_t n) {
    CAPTURE_NOTE("cuMemcpyDtoH");
    CUresult r_; SYNC_GUARDED(cu_raw.MemcpyDtoH(h, d, n)); return r_;
}
static CUresult guarded_MemcpyDtoD(CUdeviceptr a, CUdeviceptr b, size_t n) {
    CAPTURE_NOTE("cuMemcpyDtoD");
    CUresult r_; SYNC_GUARDED(cu_raw.MemcpyDtoD(a, b, n)); return r_;
}
static CUresult guarded_Memcpy2D(const cu_memcpy2d *c) {
    CAPTURE_NOTE("cuMemcpy2D");
    CUresult r_; SYNC_GUARDED(cu_raw.Memcpy2D(c)); return r_;
}
static CUresult guarded_MemsetD8(CUdeviceptr d, unsigned char v, size_t n) {
    CAPTURE_NOTE("cuMemsetD8");
    CUresult r_; SYNC_GUARDED(cu_raw.MemsetD8(d, v, n)); return r_;
}
static CUresult guarded_ModuleLoadData(CUmodule *mod, const void *img) {
    CAPTURE_NOTE("cuModuleLoadData");
    CUresult r_; SYNC_GUARDED(cu_raw.ModuleLoadData(mod, img)); return r_;
}
static CUresult guarded_ModuleLoadDataEx(CUmodule *mod, const void *img, unsigned n,
                                         int *opt, void **val) {
    CAPTURE_NOTE("cuModuleLoadDataEx");
    CUresult r_; SYNC_GUARDED(cu_raw.ModuleLoadDataEx(mod, img, n, opt, val)); return r_;
}
static CUresult guarded_ModuleUnload(CUmodule mod) {
    CAPTURE_NOTE("cuModuleUnload");
    CUresult r_; SYNC_GUARDED(cu_raw.ModuleUnload(mod)); return r_;
}
static CUresult guarded_CtxSynchronize(void) {
    CAPTURE_NOTE("cuCtxSynchronize");
    CUresult r_; SYNC_GUARDED(cu_raw.CtxSynchronize()); return r_;
}
// a launch on the engine's own stream is ordered by that stream alone; one
// on the legacy stream (NULL: the training matvec) synchronizes like a copy
static CUresult guarded_LaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                                     unsigned bx, unsigned by, unsigned bz,
                                     unsigned shmem, void *stream, void **params,
                                     void **extra) {
    if (stream) return cu_raw.LaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, stream, params, extra);
    CAPTURE_NOTE("cuLaunchKernel on the legacy stream");
    CUresult r_;
    SYNC_GUARDED(cu_raw.LaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, stream, params, extra));
    return r_;
}

// One driver entry of cu_guard_syncing: keep the raw pointer and route calls
// through the guarded wrapper of the same name. It pastes a symbol name and
// captures nothing of the function that uses it, so it is defined here, at
// file scope, not inside that function.
#define GUARD(fn) do { cu_raw.fn = cu.fn; if (cu.fn) cu.fn = guarded_##fn; } while (0)
static void cu_guard_syncing(void) {
    GUARD(MemAlloc); GUARD(MemFree); GUARD(MemcpyHtoD); GUARD(MemcpyDtoH);
    GUARD(MemcpyDtoD); GUARD(Memcpy2D); GUARD(MemsetD8); GUARD(ModuleLoadData); GUARD(ModuleLoadDataEx);
    GUARD(ModuleUnload);
    GUARD(LaunchKernel); GUARD(CtxSynchronize);
}
#undef GUARD

// A capture holds g_capture_mu from its first call to its last. capture_end
// is safe to call twice (the failure paths end a capture "to be sure").
static CUresult capture_begin(CUstream s) {
    pthread_mutex_lock(&g_capture_mu);
    t_capturing = true;
    t_capture_sync = NULL;
    CUresult r = cu.StreamBeginCapture(s, 1);   // THREAD_LOCAL; see above for why that is not enough
    if (r != 0) {
        t_capturing = false;
        pthread_mutex_unlock(&g_capture_mu);
    }
    return r;
}
static CUresult capture_end(CUstream s, CUgraph *graph) {
    CUresult r = cu.StreamEndCapture(s, graph);
    if (t_capturing) {
        t_capturing = false;
        pthread_mutex_unlock(&g_capture_mu);
    }
    return r;
}

static pthread_once_t cu_once = PTHREAD_ONCE_INIT;
static bool cu_ok;
static void cu_load_once(void) {
    cu_ok = cu_load_now();
    if (cu_ok) cu_guard_syncing();
}
static bool cu_load(void) {
    pthread_once(&cu_once, cu_load_once);   // orders the table before every reader
    return cu_ok;
}

static bool cu_graphs_ok(void) {
    return cu.StreamCreate && cu.StreamDestroy && cu.StreamSynchronize &&
           cu.StreamBeginCapture && cu.StreamEndCapture &&
           cu.GraphInstantiateWithFlags && cu.GraphLaunch &&
           cu.GraphExecDestroy && cu.GraphDestroy;
}

static const char *cu_err(CUresult r) {
    const char *s = NULL;
    if (cu.GetErrorString) cu.GetErrorString(r, &s);
    return s ? s : "unknown CUDA error";
}

// RUNNER_REQUIRE_GRAPH_CAPTURE=1 (the CUDA gates): a decode graph that fails
// to capture or launch ends the process with the reason, where the default is
// a fallback to plain launches. A decode that is eager by design says why and
// runs.
static bool graph_capture_required(void) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_REQUIRE_GRAPH_CAPTURE");
        on = e && *e && strcmp(e, "0") != 0;
    }
    return on == 1;
}
// what: "decode" or "batch"; stage: where it failed; r: the CUDA result there
static void graph_capture_failed(const char *what, const char *stage, CUresult r) {
    const char *op = t_capture_sync;
    fprintf(stderr, "gpu: %s graph capture failed at %s (%s%s%s) \u2014 plain launches\n",
            what, stage, cu_err(r), op ? "; a synchronous " : "", op ? op : "");
    if (graph_capture_required()) {
        fprintf(stderr, "error: RUNNER_REQUIRE_GRAPH_CAPTURE=1: a %s graph that does not "
                "capture is a failure here, not a fallback\n", what);
        exit(3);
    }
}
static void graph_launch_failed(const char *what) {
    fprintf(stderr, "gpu: %s graph launch failed \u2014 plain launches\n", what);
    if (graph_capture_required()) {
        fprintf(stderr, "error: RUNNER_REQUIRE_GRAPH_CAPTURE=1: a %s graph that does not "
                "launch is a failure here, not a fallback\n", what);
        exit(3);
    }
}
// Under the switch, a decode that is eager by design says so once.
static void graph_eager_note(const char *what, const char *why, bool *said) {
    if (!graph_capture_required() || *said || !why) return;
    *said = true;
    fprintf(stderr, "gpu: %s graph off by design: %s\n", what, why);
}

// ------------------------------------------------------------------ backend

// ---------------------------------------------------- shared model weights
// What a forward only reads, identical for two models loaded from one file
// with the same parameters: uploaded once and refcounted, not once per slot.
// Keyed on the file's identity, the geometry and the derived rope tables; a
// mismatch is a miss, and that instance gets its own upload.
// Microbatch width classes: the batched matvecs unroll their column loop, so a
// narrower batch runs the smallest class that covers it. BW_16 serves only a
// speculative verify round's 9 to 16 rows; decode stays within BW_8.
enum { BW_4 = 0, BW_8 = 1, BW_16 = 2, BW_N = 3 };
static inline int batch_width_class(int n) { return n <= 4 ? BW_4 : n <= 8 ? BW_8 : BW_16; }
enum { GPU_SMALL_BATCH = 8 };   // the widest f_gemvb class (BW_8): small-batch routing in enc_mv
enum { KVG_ROWS = 16 };         // rows a forward brings back through the KV gather (R3.4.1)
// The widest microbatch those kernels compute. A wider call does not fail: the
// columns past the class keep stale logits, and the f_mvb fallback indexes a
// fixed register array out of bounds. gpu_batch_decode enforces it and the
// assertion keeps model.c's ceiling from drifting past it.
#define BATCH_MAX_COLS 8
_Static_assert(MODEL_BATCH_MAX <= BATCH_MAX_COLS,
               "MODEL_BATCH_MAX exceeds the widest CUDA microbatch kernel: "
               "add wider f_gemvb width classes before raising it");

typedef struct {
    uint64_t    file_off;
    size_t      nbytes;
    CUdeviceptr device;
} gpu_weight_binding;

typedef struct gpu_weights {
    struct gpu_weights *next;
    int         refs;                   // live gpu_t values pointing here
    // --- identity ---
    char       *path;
    uint64_t    fsize, fino;
    int64_t     fmtime;
    uint32_t    n_maps;        // mapped parts (split GGUF, attached companions)
    uint64_t    mapped_size;   // every part's bytes: with part 1's identity, the key
    int         n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff, n_vocab;
    int         n_ctx, rope_dim, rope_dim_local, kv_q8, v_rmsnorm;
    float       rope_base, rope_mscale;
    float      *rope_inv_freq, *rope_inv_freq_local;  // owned copies, compared
    // phi3 LongRoPE past the original context (R4.40.2): the long set's
    // table, owned and compared like the two above; rope_inv_freq then holds
    // the short set. NULL for every other load.
    float      *rope_freq_long;
    // --- device state (immutable once built) ---
    CUcontext   ctx;
    CUdevice    dev;
    CUmodule    mod;
    bool        qwen4_twin_default;     // priced for this full split
    CUfunction  f_rmsnorm, f_qknorm, f_qknorm_full, f_rope, f_store, f_attn, f_silu, f_gelu,
                f_swiglu, f_xielu, f_add, f_scale;
    CUfunction  f_gelu_erf, f_head_gate;   // spark2_5: exact GELU, per-head gate
    CUfunction  f_mla_q, f_mla_kv, f_mla_pack_v;   // deepseek2's naive MLA layout
    CUfunction  f_mla_q_absorb, f_mla_kv_absorb, f_mla_v_absorb;   // and the absorbed form
    CUfunction  f_q35_split, f_q35_gate, f_q35_conv, f_q35_delta;
    CUfunction  f_mamba_conv, f_mamba_ssd, f_mamba_gate_norm, f_relu2;
    // whole-tile twins of the per-token recurrent kernels (C2.3, RUNNER_CUDA_RECUR_SEQ)
    CUfunction  f_q35_conv_seq, f_q35_delta_seq, f_mamba_conv_seq, f_mamba_ssd_seq;
    CUfunction  f_q35_delta1, f_q35_delta_norm;   // the column-split one-token step
    CUfunction  f_colabsmax;            // per-column |x| max for the scaled TC GEMMs
    CUfunction  f_attn_dec, f_attn_merge;   // flash-decoding attention (decode)
    CUfunction  f_attn_tile32, f_attn_tile16, f_attn_tile8; // tiled prefill attention (tile_attn)
    CUfunction  f_attn_dec_gqa, f_attn_merge32; // grouped decode attention (tile_attn)
    CUfunction  f_attn_tc;                  // tensor-core prefill attention (tile_attn)
    CUfunction  f_attn_tcw;                 // its wide-head twin, head_dim 256 to 512
    CUfunction  f_attn_tcw_mla;             // and the absorbed MLA row's (R3.32)
    CUfunction  f_qsa_score, f_qsa_select, f_qsa_kgroup, f_attn_qsa, f_attn_qsa_paged; // Qwen4 sparse attention (R22.13, R22.16)
    CUfunction  f_qsa_stage_scatter;
    CUfunction  f_kv_gather;                // one-copy decode KV write-back (X3)
    // Kernel tables indexed by ggml type id, sized past the highest type the
    // loader admits: a CPU-only type must land on a NULL slot and decline,
    // never index past the table.
    #define KT_N (T_Q2_0 + 1)   // ggml type ids are sparse; the highest decoded one bounds the tables
    CUfunction  f_mv[KT_N], f_mvb[KT_N];// indexed by ggml type; _b = tile twin (F32/F16/BF16)
    CUfunction  f_mvt[KT_N];            // transposed matvec (training backward)
    CUfunction  f_lora_a, f_lora_b;     // adapter at inference (D2 on CUDA)
    CUfunction  f_mvcanon[KT_N];        // canonical-order forward (R8.7.1)
    CUfunction  f_gemm_tc[KT_N];        // tensor-core prefill GEMM (opt-in, Q4_K)
    CUfunction  f_gemm2[KT_N];          // pipelined tensor-core GEMM (TC2), by type
    CUmodule    mod80;                  // the compute_80 module, on a CC >= 8.0 device
    CUfunction  f_gemm2_80[KT_N];       // its TC2 kernels (m16n8k16), by type
    // its int8 GEMMs (R3.14, RUNNER_CUDA_I8=1) and their activation quantizer
    CUfunction  f_gemm_i8[KT_N], f_quant_i8;
    CUfunction  f_gemm2_80w[KT_N];      // the same at a 128-column tile
    CUfunction  f_x_half;               // its scaled fp16 activations (k_x_half_scaled)
    CUfunction  f_gemv[KT_N];           // decode coalesced GEMV variants (Q8_0/Q4_K)
    // cross-sequence decode microbatch (Phase 6): per-column position and KV
    CUfunction  f_rope_seq, f_store_seq, f_attn_dec_seq;
    CUfunction  f_attn_dec_gqa_seq, f_attn_merge32_seq; // f_attn_dec_gqa's twins
    CUfunction  f_attn_dec_mla, f_attn_dec_mla_seq;     // the absorbed MLA decode (R3.31)
    // multi-column twins of f_gemv, per microbatch width (see BW_* below):
    // f_gemvb[w][type], w indexing the width class, not the width itself
    CUfunction  f_gemvb[BW_N][KT_N];
    CUfunction  f_moe_q4_0_mvb[BW_N];   // k_mv_q4_0's twins (the by-expert MoE prefill)
    // exact-width twins, [n] for n = 2..8 columns (the codebook i-quants);
    // enc_mv_batch prefers them over the width class
    CUfunction  f_gemvx[9][KT_N];
    // int8-activation codebook GEMVs, [n] for n = 1..8 columns, and the x
    // quantizer (RUNNER_CUDA_Q8X=1, experimental)
    CUfunction  f_q8x[9][KT_N], f_quant_q8x;
    // sparse-MoE device routing + indirect expert matvecs (fused-3D layout)
    CUfunction  f_moe_route, f_moe_actmul, f_moe_sum;
    CUfunction  f_moe_route_replay;     // RUNNER_MOE_REPLAY's router (R3.21.2)
    CUfunction  f_moe_sum_tile, f_moe_place;   // the by-expert prefill (moe_twin)
    CUfunction  f_moe_mv[KT_N];         // indexed by expert tensor type
    // moe-limb (R3.81): the limb quantizer and the Q4_0 decode (compute_75),
    // the Q4_0 prefill tile (compute_80; absent, the decode runs a column at
    // a time, the same bits)
    CUfunction  f_moe_limb_quant, f_moe_limb_q4_0, f_moe_limb_tile, f_moe_limb_tile2, f_moe_limb_fix;
    // expert-grouped prefill (P2): gather/scatter around the k_gemm family
    CUfunction  f_moe_gather, f_moe_scatter, f_moe_actmul_plain, f_moe_copy;
    CUdeviceptr weights;
    size_t      weights_len;
    size_t      img_off;                // file offset the contiguous image starts at
    bool        cpu_moe;                // sparse tensor-role placement mode
    int         cpu_moe_layers;         // requested host-expert count (share key)
    gpu_weight_binding *bindings;       // packed non-expert tensors in this mode
    int         n_bindings, cap_bindings;
    bool        bound;                  // weights uploaded per tensor (bindings), not as one file prefix
    upload_report rep;                  // progress of the weight upload (upload_report.h)
    size_t      bound_bytes;            // bytes the bindings hold (the banner's number when bound)
    int         gpu_layers;             // split decided by the first loader
    int         n_tab;                  // per-layer table length: n_layer, +1 with a bound MTP block
    int         win;                    // prompt window every instance is built for (model_gpu_window_for_shape)
    uint64_t    inst_raw;               // per-instance table bytes at `win` (R3.82.6 PR-B)
    uint64_t    inst_allow;             // per-instance driver overhead allowance at `win`
    uint64_t    batch_charge;           // gate-batch charge when instances > 1 (0 otherwise)
    bool        no_id;                  // identity unavailable: listed so the
                                        // split guard can see it, never matched
    CUdeviceptr inv_freq, inv_freq_local, out_norm, dummy;
    // the long set's tables beside them (R4.40.2), uploaded once like every
    // other weight and never written after: an instance picks a set
    // (gpu_t.rope_set), it does not copy one in. inv_freq_local_long only
    // where the sliding layers rope like the global ones (swa_rope_global).
    CUdeviceptr inv_freq_long, inv_freq_local_long;
    CUdeviceptr ones;                   // weightless V RMS norm (gemma4)
    CUdeviceptr *attn_norm, *ffn_norm;  // per layer
    CUdeviceptr *hc_an, *hc_fn;         // qwen4exp per-stream mixer gammas [hc*n_embd]
    CUdeviceptr hc_head_norm;           // qwen4exp head mixer gamma
    // NextN/MTP head on the device (hyper-connection families): the block's
    // own tables sit at index n_layer in the per-layer arrays above, these
    // are the head-only gammas. mtp is part of the share key.
    bool        mtp;
    int         qsa_paged_req;          // RUNNER_TEST_QSA_PAGED override (share key)
    qsa_kv_plan qsa_plan;               // unified QSA K/V placement (model_qsa_kv_plan)
    bool        qsa_all_attn;           // every offloaded attention layer is QSA (compacts g->att)
    CUdeviceptr mtp_enorm, mtp_hnorm, mtp_head_norm;
    CUfunction  f_rmsnorm_grouped, f_hc_gate_mean, f_hc_combine, f_silu_scale, f_mtp_cat;
    CUfunction  f_ple4_project, f_ple4_apply;
    CUdeviceptr ple4_weights;
    CUfunction  f_mv_bf16_splitk, f_splitk_reduce, f_mv_bf16_splitk_b, f_splitk_reduce_b, f_axpy_sigmoid;
    CUdeviceptr *pan, *pfn;             // gemma3 sandwich norms, may be 0
    CUdeviceptr *bq, *bk, *bv, *bo;     // per layer, may be 0
    CUdeviceptr *qn, *kn;               // qwen3 per-head q/k norms
    CUdeviceptr *idx_qn, *idx_kn;       // qwen4exp QSA index q/k norms (R22.13 PR 3d)
    CUdeviceptr *mla_kvn;               // deepseek2: the latent's RMS norm (kv_lora wide)
    CUdeviceptr *mla_kvb;               // and attn_kv_b dequantized (the absorbed form)
    // gemma-4 MoE dual-branch: dense-post/moe-pre/moe-post norms + the router
    // input scale (with 1/sqrt(n_embd) folded in), per MoE layer, may be 0
    CUdeviceptr *g_pn1, *g_prn2, *g_pn2, *g_gis;
    CUdeviceptr *ple_pn;                // gemma4 E-series per-layer post_norm
    // per-expert down-projection scale table per MoE layer (gemma-4), ones
    // when the GGUF has none; and a shared all-ones table for archs without
    // any such scale — k_moe_actmul multiplies unconditionally
    CUdeviceptr *g_dsc;
    CUdeviceptr moe_ones;
    // gpt-oss per layer, may be 0: attention-sink logits [n_head]; router
    // bias [n_expert]; per-expert gate/up ([n_expert][n_ff_exp]) and down
    // ([n_expert][n_embd]) bias tables
    CUdeviceptr *sinks;
    CUdeviceptr *gib, *geb, *ueb, *deb;
    // RUNNER_MOE_HOT (R3.30): per host layer, its hot experts' gate, up and
    // down slices in one allocation ([S] gate | [S] up | [S] down), 0 where
    // the layer has none
    CUdeviceptr *hot_bank;
    CUdeviceptr *ssm_dt, *ssm_a, *ssm_norm;
    // Mamba-2 (granitehybrid/nemotron_h): D skip, conv1d bias, gated RMS
    // norm weight (length ssm.inner, unlike qwen35's ssm_norm at ssm.state)
    CUdeviceptr *ssm_D, *ssm_conv_b, *ssm_gnorm;
} gpu_weights;

// ------------------------------------------------ per-sequence backend state
//
// One per model_t: the KV cache this stream is decoding into, its activation
// scratch, and its own stream/graph. Nothing here is shared, so one sequence
// failing, resetting, or being unloaded cannot touch another's.
enum { SPLITK_PARTIALS = 65536 };   // floats: n_out * splits of one split-K GEMV call

typedef struct {
    gpu_weights *sw;                    // shared weights, refcounted
    CUdeviceptr kc, vc;
    // R6.161.1 test seam: model_kv_tap's buffer, registered and mapped so the
    // store kernel writes the floats it quantises straight into it (0: off)
    CUdeviceptr tapdev;
    void       *tap_host;
    CUdeviceptr x, xb, xb2, q, kt, vt, hb, hb2, att, attn_part, logits;
    // a speculative verify round (model_forward_verify) runs its tile in the
    // one-token decode arithmetic per row (exact_rows); its decode attention
    // reads each row's position and cache from these, as the microbatch's
    // per-column arrays (MVB entries)
    bool        exact_rows;
    CUdeviceptr vcol_pos, vcol_kcp, vcol_vcp;
    CUdeviceptr q8x_q, q8x_d;   // RUNNER_CUDA_Q8X: int8 x [MVB][q8x_cap] and its per-32 scales
    int q8x_cap;
    CUdeviceptr x_hc, hc_xn, hc_lo, hc_gate, hc_inject;  // qwen4exp wide residual + mixer scratch
    CUdeviceptr hc_mix_inject;  // inject output of the current branch
    bool        hc_pair, hc_check, hc_checked;
    unsigned    hc_pair_count;     // test-only observation
    CUdeviceptr splitk;                                   // split-K partials, SPLITK_PARTIALS floats
    CUdeviceptr shexp_in, shexp_g, shexp_u, shexp_o, shexp_gate;  // shared expert on the device
    CUdeviceptr mla_buf;   // deepseek2: kv_a, the normed latent, kv_b's output, the packed V
    CUdeviceptr xsc;                    // [win] per-column |x| max for the scaled TC GEMMs
    CUdeviceptr xh;                     // TC2: [win][xh_cap] scaled fp16 activations
    int         xh_cap;                 // the widest GEMM input xh holds
    // What TC2 staged last into xsc / xh (address, shape, and the enc_mv that
    // did it). A call whose next GEMM reads the same unwritten columns sets
    // xh_reuse, and the GEMM skips restaging only if that staging came from the
    // enc_mv right before it. Any other writer of xsc clears xh_src.
    CUdeviceptr xh_src;
    int         xh_n, xh_xs, xh_batch;
    bool        xh_reuse;
    // the int8 route's activations (RUNNER_CUDA_I8): the window's columns as
    // int8 per 32-element block, the block scales and dx * sum(xq)
    CUdeviceptr i8_xq, i8_xd, i8_xs;
    int         i8_cap;
    unsigned long mv_seq, xh_seq;
    // sparse-MoE: router logits [MVB][n_expert], per-slot expert down-out
    // [rows][n_embd] (rows = max(used, MVB); the eager path uses column 0)
    CUdeviceptr moe_logits, moe_eout;
    // device routing results [MVB][used] and per-slot expert hidden scratch
    // [rows][gw] (gw = 2*n_ff_exp for gemma's fused gate_up, n_ff_exp else)
    CUdeviceptr moe_sel, moe_selw, moe_hb, moe_hb2;
    // RUNNER_MOE_HOT: the routing remapped to hot-bank slots [MVB][used], and
    // its host staging: the slots, the normed rows and the host experts' terms
    CUdeviceptr moe_hot_sel;
    int        *h_hot_sel;
    float      *h_hot_x, *h_hot_terms;
    int         hot_xdim;
    // gemma4 E-series: ple holds [token][layer][n_embd_ple] for the batch,
    // uploaded once per forward; ple_g is the per-layer gate scratch.
    CUdeviceptr ple, ple_g;
    // expert-grouped prefill: gathered inputs / down outputs [MVB][n_embd],
    // concatenated per-expert token lists + weights [MVB*used], and the host
    // staging the grouping is built from
    CUdeviceptr moe_gath, moe_dout, moe_gidx, moe_gw;
    // by-expert prefill bit-identical to the fused path (moe_twin): each
    // pair's (token, slot) row and expert, and the tile's slot outputs
    CUdeviceptr moe_gpos, moe_gsel, moe_slots;
    int        *h_moe_gpos, *h_moe_gsel;
    int        *h_moe_sel, *h_moe_gidx;
    float      *h_moe_selw, *h_moe_gw;
    bool        moe_q2_slots;           // host router, slot-parallel expert products
    bool        moe_fused_ok;           // every MoE layer runs the indirect path
    int         moe_renorm;             // k_moe_route's renorm: expert_weights_norm
    // RUNNER_MOE_REPLAY / RUNNER_MOE_TRACE on the device routers (R3.21.2):
    // the trace as [replay_npos][n_layer][used] ids, the three counters
    // model.c reports, whether each routing is written to the trace, and the
    // position of the current tile's first column (set_pos, set_rows)
    CUdeviceptr replay_tab, replay_cnt;
    int         replay_npos, replay_nlayer;
    bool        route_trace;
    int         route_pos;
    // RUNNER_MOE_TRACE: the MoE layer in flight's routings, held until its
    // path has the expert outputs whose norms the record carries (moe_trace_*)
    int         tr_n, tr_cap, tr_used, tr_layer;
    size_t      tr_cap_slots;
    int        *tr_pos, *tr_sel;
    float      *tr_w, *tr_norm;
    bool        moe_grouped_ok;         // expert types have width-classed kernels
    bool        moe_twin_ok;            // ... and the by-expert path can be fused-identical
    // moe-limb (R3.81): this instance's Q4_0 expert products take the limb
    // route (moe_limb_ok); the limb scratch for moe_lcols columns: limbs
    // (3 bytes an element), block scales, column flags, a zero expert table
    bool        moe_limb_ok, moe_limb_avail;
    int         moe_lcols, moe_lin;
    CUdeviceptr moe_lq, moe_lsc, moe_lflag, moe_lsel0;
    CUdeviceptr g_scr;                  // gemma-4-MoE dual-branch scratch: 5*n_embd
    // Qwen4 sparse attention (R22.13, R22.16): persistent raw-key ring and group
    // keys for the offloaded QSA layers, per-tile Q/K, sub-tile score/keep scratch,
    // and (when paged) shared 1-layer K/V staging + host mirrors.
    qsa_kv_plan qsa_plan;
    bool        qsa_paged;
    bool        qsa_all_attn;
    size_t     *dev_koff, *dev_voff;    // compact per-layer device KV offsets (when qsa_paged)
    size_t      dev_kv_bytes;           // actual device KV bytes allocated in g->kc + g->vc
    CUdeviceptr qsa_kraw, qsa_kgrp, qsa_q, qsa_k;
    CUdeviceptr qsa_sc, qsa_keep, qsa_cg, qsa_cut, qsa_gap, qsa_masked, qsa_fault;
    CUdeviceptr qsa_stage_k, qsa_stage_v;
    CUdeviceptr qsa_kv_new_k, qsa_kv_new_v;
    CUdeviceptr qsa_row_map, qsa_row_pos, qsa_row_len, qsa_pos0;
    size_t      qsa_stage_k_row, qsa_stage_v_row;
    uint8_t    *h_qsa_stage_k, *h_qsa_stage_v, *h_qsa_keep;
    int        *h_qsa_row_map, *h_qsa_row_pos, *h_qsa_row_len;
    int        *h_qsa_grp_slot, *h_qsa_touched;
    int         h_qsa_grp_cap;
    int         qsa_dev_slots;
    int         qsa_delta_quota;
    size_t      qsa_pack_dev_bytes;
    bool        qsa_pack_pending;
    uint64_t    qsa_decode_queries, qsa_decode_hits, qsa_decode_rows, qsa_decode_h2d;
    uint64_t    qsa_decode_index_bytes, qsa_decode_runs, qsa_decode_scatters;
    CUdeviceptr q35_mix, q35_cv, q35_z, q35_beta, q35_alpha, q35_gate;
    CUdeviceptr q35_hist, q35_state;    // persistent recurrent state per sequence
    CUdeviceptr q35_hist_prev, q35_state_prev; // pre-forward rollback snapshot
    bool        prev_rescued;   // R3.82: gpu_recurrent_rescue read the snapshot to the host
    // NextN/MTP head scratch (device): the queue of previous-position wide
    // residuals [n_batch][hcd], the pending row, the per-stream head input
    // [MVB*hc][2E], the chained hidden [hcd] and the normed embedding [MVB][E]
    CUdeviceptr mtp_h, mtp_pending, mtp_cat, mtp_hid, mtp_en, mtp_hn;
    CUdeviceptr mtp_rows;               // [n_batch][hcd]: every tile's final wide residual rows
    // per-row recurrent checkpoints of a verify tile (speculative decode):
    // after row r of the tile, every recurrent layer's fold and conv window
    // land in slot r, so a partially accepted round restores the fold after
    // the last accepted row instead of rolling back and re-folding it
    CUdeviceptr snap_state, snap_hist;
    int         snap_rows;              // slots (0: off)
    int         snap_on;                // the current forward files them (a keep-forward)
    int         snap_valid;             // rows filed by the last keep-forward
    // A Mamba-2 hybrid files rows 0 .. n-2 (its last row's state is the live
    // half) in slots allocated by its first verify round (mamba_snap_ready),
    // one per recurrent layer: snap_ord[l] is layer l's slot, -1 for the
    // others. snap_failed: that allocation failed, so its rounds re-fold.
    int        *snap_ord;
    int         snap_nrec;
    bool        snap_failed;
    unsigned long fwd_count;            // forwards run (recurrent rollback validity)
    unsigned long fwd_snap;             // fwd_count when the rollback point was taken
    // Mamba-2 recurrent buffers (granitehybrid/nemotron_h)
    CUdeviceptr mamba_proj, mamba_xBC, mamba_y;         // per-tile scratch
    CUdeviceptr mamba_conv, mamba_state;                // persistent conv ring + SSD state
    CUdeviceptr mamba_conv_prev;                        // pre-forward rollback snapshot (ring)
    // The SSD state is two halves of mamba_state: a forward reads the committed
    // half (rec_prev) and writes the other (rec_cur), so the pre-forward state a
    // rollback needs survives without a copy. rec_tile0: the forward's first
    // tile is running (later tiles update rec_cur in place).
    int         rec_cur, rec_prev;
    bool        rec_tile0;
    // The loaded adapter on the device: lora_a/lora_b are [n_layer * LW_SLOTS]
    // pointers (0 = no adapter there, or the host hook covers a CPU layer),
    // lora_t the [MVB][lora_r] scratch. Per sequence, not shared: two slots can
    // serve one file with different adapters.
    CUdeviceptr *lora_a, *lora_b;
    int          lora_n;                // table length (n_layer * LW_SLOTS)
    int         *lora_r_of;             // per-slot rank
    float       *lora_scale;            // per-slot (alpha/r) * user scale
    CUdeviceptr  lora_t;
    int          lora_r;                // widest rank bound, 0 = no adapter
    uint64_t     lora_generation;       // changes before adapter device buffers are released
    float       *h_x, *h_logits, *h_moe_logits; // host staging
    float       *h_ple, *h_ple_tmp;             // E-series pre-pass staging
    // The leading KV rows [0, kv_rows) the device holds as the host does. A
    // forward leaves [0, pos + n) so, a host write lowers it (gpu_kv_host_wrote),
    // and a forward uploads only [kv_rows, pos): a rewind uploads nothing.
    int          kv_rows;
    // S2 (R18.12.2): per-slot host-lag span [kv_dirty_lo, kv_dirty_hi) whose
    // live KV rows exist only on this slot's device buffers (empty when lo >= hi).
    int          kv_dirty_lo, kv_dirty_hi;
    // CUDA graphs for the single-token decode path (Experiment A); a
    // double-buffered recurrent state (mamba_db) needs one per buffer parity,
    // the captured scan kernels baking in which half they read and write
    CUstream     stream;
    model_ple4_cuda ple4;
    CUdeviceptr  ple4_work, ple4_hist;
    void        *ple4_frame;
    float       *ple4_ref, *ple4_actual;
    void        *ple4_copied;
    bool         ple4_pending, ple4_live, ple4_step;
    int          ple4_half;
    uint64_t     ple4_device_rows, ple4_host_rows, ple4_barriers, ple4_checked;
    CUgraph      graph[2];
    CUgraphExec  gexec[2];
    float        graph_temp[2];         // the attention temperature each graph holds
    // R4.40.2: the factor set this instance's rope reads (0: the short set or
    // the only one, 1: the long set; -1: its host table is none the device
    // holds, and its forwards refuse), and the set each graph was captured on
    int          rope_set;
    int          graph_set[2];
    // the window's first position, then one per later ATT_COLS-column
    // attention sub-tile (set_pos): k_attn finds its sub-tile's start
    // through the pointer it is handed
    CUdeviceptr  pos_dev;
    bool         graph_bad;
    const char  *graph_why;             // why graph_bad was set by design (none: a failure set it)
    bool         graph_why_said;
    int          win;                   // prompt window: columns of every activation buffer
    // X3 (RUNNER_CUDA_KV_GATHER): a decoded token's K and V rows of every
    // offloaded layer gathered on the device (kvg_dev) and brought back in
    // one copy (kvg_host, page-locked when the driver gives it), then
    // scattered into the host cache by the table's host copy
    CUdeviceptr  kvg_tab, kvg_dev, kvg_pos;   // kvg_pos: a forward's row positions (KVG_ROWS)
    void        *kvg_host;
    bool         kvg_pinned;
    size_t       kvg_bytes;
    void        *h_kvg_tab;
} gpu_t;

// Max tokens per matvec tile; must match MVB in kernels.cu (every activation
// buffer is this many columns wide). LORA_R_DEV_MAX is the adapter rank
// k_lora_b's shared vector can stage (LORA_R_MAX in model.c): the runtime
// check refuses a rank past it instead of reading past the array.
#define LORA_R_DEV_MAX 512
#define MVB 64   // activation buffer columns (keep in sync with kernels.cu)
_Static_assert(MVB == MODEL_GPU_MVB, "model.h's MODEL_GPU_MVB is the plan's copy of MVB");
#define MVT 16   // scalar-kernel fixed tile (keep in sync with MVT there)
// Prefill attention scores are staged per (token, head) over the whole
// context, so their scratch is sized by a fixed sub-tile of query columns,
// not by the prompt window: a window of W tokens runs k_attn W/ATT_COLS
// times over the same scratch. Its kernel and arithmetic are unchanged.
#define ATT_COLS 64
_Static_assert(ATT_COLS == 64 && KVG_ROWS == 16 && SPLITK_PARTIALS == 65536,
               "model_gpu_base_shape in model.c shares these constants");
// TC2 (kernels.cu G2_*): 128-row x 64-column blocks, 256 threads, K in
// stages of 64, two stages of padded fp16 tiles in dynamic shared memory
#define G2_BM 128
#define G2_BN 64
#define G2_BK 64
#define G2_SMEM ((2 * G2_BM * (G2_BK + 8) + 2 * G2_BN * (G2_BK + 8)) * 2)
#define G2_BN_W 128   // the compute_80 module's 128-column tile (kernels_tc2.cuh)
#define G2_SMEM_W ((2 * G2_BM * (G2_BK + 8) + 2 * G2_BN_W * (G2_BK + 8)) * 2)
// the int8 GEMM (kernels_i8.cuh I8_*, compute_80 module, R3.14): TC2's tile
// with int8 operands, plus the stage's weight scales and mins and the
// activation scales and sums
#define I8_BM 128
#define I8_BN 64
#define I8_BK 64
#define I8_SMEM (2 * I8_BM * (I8_BK + 16) + 2 * I8_BN * (I8_BK + 16) + \
                 (2 * I8_BM * 4 + 2 * I8_BM * 4 + 2 * I8_BN * 2 * 2 + I8_BM * 17) * 4)
// k_attn_tc (kernels.cu AQ_*): Q hi, Q lo and one K/V tile of 64 rows of
// 136 halves, plus 64 row scales, in dynamic shared memory
#define AQ_SMEM (3 * 64 * (128 + 8) * 2 + 64 * 4)
// k_attn_tcw (kernels.cu AW_*): Q hi and lo (16 rows) and a K/V tile (32
// rows) of hd + 8 halves, four 16 x 36 partial S tiles, 16 row scales
#define AW_SMEM(hd) ((2 * 16 + 32) * ((hd) + 8) * 2 + 4 * 16 * 36 * 4 + 16 * 4)
#define CU_FUNC_ATTR_MAX_DYN_SMEM 8   // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
// k_attn_dec_mla's geometry (kernels.cu's MD_*, R3.31) and the dynamic shared
// memory its attribute is set to at load: G <= 16 heads' Q beside one 32-row
// tile of rows up to 640 wide
enum { MD_THREADS = 512, MD_GMAX = 16, MD_NJ = 8, MD_TK = 32 };
#define MD_SMEM_MAX (4 * (MD_GMAX * (640 + 4) + MD_TK * 321 + MD_GMAX * MD_TK + MD_GMAX))
#define CU_DEV_ATTR_CC_MAJOR 75       // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
#define CU_DEV_ATTR_CC_MINOR 76       // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
#define CU_DEV_ATTR_SMEM_OPTIN 97     // CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
#define CU_FUNC_ATTR_STATIC_SMEM 1    // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
#define TC_N    64   // tensor-core GEMM token tile (keep in sync)

// flash-decoding KV split count — must match ATTN_SPLITS in kernels.cu; fixed
// (not context-dependent) so the decode CUDA graph stays valid across positions
#define ATTN_SPLITS 8

// output rows per batched-matvec block — must match GEMM_WARPS in kernels.cu
#define GEMM_WARPS 8
#define TC_ROWS    64  // tensor-core GEMM output rows per block (match kernels.cu)

// indirect expert matvec: weight base = w_off + sel[slot]*estride, slot = grid.y
// l_off is a BYTE offset: the cache is fp16, q8_0 or fp4 per cache kind,
// so element indexing is not enough (see the kv storage block in kernels.cu)

bool gpu_available(char *name, int cap) {
    if (!cu_load()) return false;
    if (cu.Init(0) != 0) return false;
    int n = 0;
    if (cu.DeviceGetCount(&n) != 0 || n < 1) return false;
    if (name) {
        CUdevice d;
        if (cu.DeviceGet(&d, 0) != 0 || cu.DeviceGetName(name, cap, d) != 0)
            snprintf(name, cap, "CUDA GPU");
    }
    return true;
}

// Stable identity for the VRAM registry. On this project's dev box the GPU is a
// 1g.24gb MIG slice: `nvidia-smi -L` shows one card UUID and a separate
// MIG-<uuid> for the slice, and only the latter distinguishes slices. So the
// _v2 UUID entry point comes first, the v1 one (parent card) second, the PCI
// bus id third, and a bare device index last.
bool gpu_device_id(char *id, int cap) {
    if (!id || cap <= 0) return false;
    if (!cu_load() || cu.Init(0) != 0) return false;
    int n = 0;
    if (cu.DeviceGetCount(&n) != 0 || n < 1) return false;
    CUdevice d;
    if (cu.DeviceGet(&d, 0) != 0) return false;

    unsigned char u[16];
    CUresult r = cu.DeviceGetUuid_v2 ? cu.DeviceGetUuid_v2(u, d)
               : cu.DeviceGetUuid    ? cu.DeviceGetUuid(u, d)
                                     : (CUresult)1;
    if (r == 0) {
        // the canonical 8-4-4-4-12 rendering, so the string matches what
        // nvidia-smi prints and a human can grep the registry filename for it
        snprintf(id, cap,
                 "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                 "%02x%02x%02x%02x%02x%02x",
                 u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
                 u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
        return true;
    }
    char bus[64];
    if (cu.DeviceGetPCIBusId && cu.DeviceGetPCIBusId(bus, sizeof(bus), d) == 0) {
        snprintf(id, cap, "%s", bus);
        return true;
    }
    snprintf(id, cap, "cuda:0");
    return true;
}

bool gpu_mem_info(size_t *free_bytes, size_t *total_bytes) {
    if (!cu_load() || cu.Init(0) != 0) return false;
    int n = 0;
    if (cu.DeviceGetCount(&n) != 0 || n < 1) return false;
    CUdevice dev;
    CUcontext ctx;
    if (cu.DeviceGet(&dev, 0) != 0) return false;
    if (cu.PrimaryCtxRetain(&ctx, dev) != 0) return false;
    size_t f = 0, t = 0;
    bool ok = cu.CtxSetCurrent(ctx) == 0 && cu.MemGetInfo(&f, &t) == 0;
    cu.PrimaryCtxRelease(dev);
    if (!ok) return false;
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return true;
}

static bool cu_dev_integrated(CUdevice dev);

static pthread_mutex_t g_os_budget_seam_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_os_budget_seam_last[128] = "";

// R6.141: one OS video-memory budget query for every CUDA placement/fit path.
// Reads WDDM QueryVideoMemoryInfo via plat_gpu_os_budget() when available, and
// applies the RUNNER_TEST_GPU_OS_BUDGET="<budget_bytes>[,<usage_bytes>]" test
// seam (which names itself once per value and only lowers a real OS limit).
static bool cu_os_budget(CUdevice dev, uint64_t *budget, uint64_t *usage) {
    uint64_t real_b = 0, real_u = 0;
    bool real_ok = false;
    if (cu.DeviceGetLuid) {
        char luid[8]; unsigned mask = 0;
        if (cu.DeviceGetLuid(luid, &mask, dev) == 0)
            real_ok = plat_gpu_os_budget((const unsigned char *)luid,
                                         &real_b, &real_u);
    }
    const char *v = getenv("RUNNER_TEST_GPU_OS_BUDGET");
    uint64_t sb = 0, su = 0;
    if (v && *v && model_parse_os_budget_seam(v, &sb, &su)) {
        uint64_t seam_avail = sb > su ? sb - su : 0;
        uint64_t real_avail = real_ok && real_b > real_u ? real_b - real_u : 0;
        bool kept_real = real_ok && real_avail < seam_avail;
        bool say = false;
        pthread_mutex_lock(&g_os_budget_seam_mu);
        if (strcmp(g_os_budget_seam_last, v) != 0) {
            snprintf(g_os_budget_seam_last, sizeof g_os_budget_seam_last, "%s", v);
            say = true;
        }
        pthread_mutex_unlock(&g_os_budget_seam_mu);
        if (say) {
            if (!real_ok)
                fprintf(stderr, "test seam: RUNNER_TEST_GPU_OS_BUDGET=%s stands in for "
                        "an OS video-memory budget (this host publishes none)\n", v);
            else if (kept_real)
                fprintf(stderr, "test seam: RUNNER_TEST_GPU_OS_BUDGET=%s is above the "
                        "measured OS video-memory budget (%llu bytes available), so the "
                        "measured value is kept: a seam only lowers a limit\n",
                        v, (unsigned long long)real_avail);
            else
                fprintf(stderr, "test seam: RUNNER_TEST_GPU_OS_BUDGET=%s in place of the "
                        "measured OS video-memory budget (%llu bytes available)\n",
                        v, (unsigned long long)real_avail);
        }
        if (kept_real) {
            if (budget) *budget = real_b;
            if (usage) *usage = real_u;
            return true;
        }
        if (budget) *budget = sb;
        if (usage) *usage = su;
        return true;
    }
    if (real_ok) {
        if (budget) *budget = real_b;
        if (usage) *usage = real_u;
    }
    return real_ok;
}

bool gpu_device_budget(int reserve_vram_pct, uint64_t already_held,
                       bool allow_integrated, model_gpu_budget_info *out) {
    if (!cu_load() || cu.Init(0) != 0) return false;
    int n = 0;
    if (cu.DeviceGetCount(&n) != 0 || n < 1) return false;
    CUdevice dev;
    CUcontext ctx;
    if (cu.DeviceGet(&dev, 0) != 0) return false;
    bool integrated = cu_dev_integrated(dev);
    if (integrated && !allow_integrated) return false;   // one pool: RAM is the answer
    if (cu.PrimaryCtxRetain(&ctx, dev) != 0) return false;
    size_t f = 0, t = 0;
    bool ok = cu.CtxSetCurrent(ctx) == 0 && cu.MemGetInfo(&f, &t) == 0;
    cu.PrimaryCtxRelease(dev);
    if (!ok) return false;
    uint64_t eff_free = (uint64_t)f;
    if (integrated)
        eff_free = gpu_plan_unified_cap(eff_free, plat_ram_available_bytes());
    // the same OS budget lookup and arithmetic as the loader (shared_build)
    uint64_t os_budget = 0, os_usage = 0;
    bool os_known = cu_os_budget(dev, &os_budget, &os_usage);
    model_gpu_budget_plan(eff_free, (uint64_t)t, os_known, os_budget, os_usage,
                          reserve_vram_pct, already_held, out);
    return true;
}

bool gpu_offload_budget(int reserve_vram_pct, uint64_t *budget,
                        uint64_t *headroom) {
    model_gpu_budget_info bi;
    if (!gpu_device_budget(reserve_vram_pct, 0, false, &bi)) return false;
    if (budget) *budget = bi.budget;
    if (headroom) *headroom = bi.headroom;
    return true;
}

// CU_DEVICE_ATTRIBUTE_INTEGRATED: a unified-memory device (DGX Spark) reports
// its one memory pool as VRAM, so VRAM and RAM are one budget there.
// The value is 18, not 17: 17 is KERNEL_EXEC_TIMEOUT, which reads 1 on any GPU
// driving a display and would mark every desktop card as unified.
#define CU_DEV_ATTR_INTEGRATED 18
static bool cu_dev_integrated(CUdevice dev) {
    int v = 0;
    if (!cu.DeviceGetAttribute ||
        cu.DeviceGetAttribute(&v, CU_DEV_ATTR_INTEGRATED, dev) != 0)
        return false;
    return v != 0;
}

bool gpu_unified_memory(void) {
    if (!cu_load() || cu.Init(0) != 0) return false;
    int n = 0;
    if (cu.DeviceGetCount(&n) != 0 || n < 1) return false;
    CUdevice dev;
    if (cu.DeviceGet(&dev, 0) != 0) return false;
    return cu_dev_integrated(dev);
}

bool gpu_os_vidmem(const model_t *m, uint64_t *budget, uint64_t *usage,
                   uint64_t *nonlocal) {
    const gpu_t *g = m ? m->gpu : NULL;
    if (!g || !g->sw || !cu.DeviceGetLuid) return false;
    char luid[8]; unsigned mask = 0;
    if (cu.DeviceGetLuid(luid, &mask, g->sw->dev) != 0) return false;
    return plat_gpu_os_vidmem((const unsigned char *)luid, budget, usage, nonlocal);
}

// The device's compute capability, "major.minor": which kernels a default
// run takes depends on it (TC2 runs its compute_80 kernels from 8.0), so
// --caps reports it beside the build's minimum
const char *gpu_compute_capability(void) {
    static char buf[16];
    if (!cu_load() || cu.Init(0) != 0 || !cu.DeviceGetAttribute) return NULL;
    int n = 0, maj = 0, min = 0;
    CUdevice dev;
    if (cu.DeviceGetCount(&n) != 0 || n < 1 || cu.DeviceGet(&dev, 0) != 0 ||
        cu.DeviceGetAttribute(&maj, CU_DEV_ATTR_CC_MAJOR, dev) != 0 ||
        cu.DeviceGetAttribute(&min, CU_DEV_ATTR_CC_MINOR, dev) != 0)
        return NULL;
    snprintf(buf, sizeof buf, "%d.%d", maj, min);
    return buf;
}

// The CUDA kernels ship as embedded PTX, not shader source; there is no
// equivalent string to hash here. Reporting nothing beats reporting a hash
// of something else.
const char *gpu_shader_source_sha(void) { return NULL; }

bool gpu_max_working_set(size_t *bytes) {
    // CUDA's fit ceiling is device memory, which vram_bytes already reports
    (void)bytes;
    return false;
}

static bool gpu_type_ok(int type) {
    switch (type) {
        case T_F32: case T_F16: case T_BF16: case T_Q8_0: case T_Q4_0:
        case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q2_K: case T_Q3_K:
        case T_Q4_K: case T_Q5_K:
        case T_Q6_K: case T_IQ4_NL: case T_IQ4_XS: case T_MXFP4:
        case T_NVFP4: case T_IQ1_S: case T_IQ1_M: case T_IQ2_XXS:
        case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S:
        case T_Q2_0:
            return true;
        default:
            return false;
    }
}

// Types whose EVERY device launch applies the per-tensor scale companion
// (mv_args.scale in the k_mv_* / k_mv_*_b / k_moe_mv_* tails). The coalesced
// GEMV, tiled GEMM and tensor-core kernels have their own tails without it,
// so a companion on a type that can reach them stays on the CPU.
static bool gpu_scale_companion_ok(int type) {
    return type == T_NVFP4;
}

// A tracer for the "no CUDA kernel for this type" diagnostic. Every loader
// format has a CUDA kernel now, so CPU-only CI reaches the message by naming a
// type: RUNNER_CUDA_INIT_INJECT_FAILURE=no-kernel:IQ2_XXS.
static bool inject_no_kernel(int type) {
    const char *inj = getenv("RUNNER_CUDA_INIT_INJECT_FAILURE");
    return inj && !strncmp(inj, "no-kernel:", 10) &&
           !strcmp(inj + 10, ggml_type_name(type));
}

static void tc_scalar_notice(const model_t *m);

// R22.11 PR 3a: the admission (cuda_admit and the type check it calls) speaks its refusal when gpu_init asks it,
// and is quiet when the load asks it ahead, through gpu_takes, to decide the route before the context is fixed:
// one function decides both, and a reason prints once
static _Thread_local bool admit_quiet;
#define ADMIT_SAY(...) do { if (!admit_quiet) fprintf(stderr, __VA_ARGS__); } while (0)

static bool gpu_tensor_type_ok(const gguf_tensor *t) {
    if (!t) return true;
    if (t->scale != 1.0f && !gpu_scale_companion_ok(t->type)) {
        // the per-tensor scale companion is applied on the host dot seam; a
        // device kernel that read the raw rows would reintroduce the unscaled
        // NVFP4 defect on one backend only
        ADMIT_SAY("gpu: tensor %s carries a per-tensor scale companion, "
                "which no CUDA kernel for %s applies — using CPU\n", t->name,
                ggml_type_name(t->type));
        return false;
    }
    if (gpu_type_ok(t->type) && !inject_no_kernel(t->type)) return true;
    ADMIT_SAY("gpu: tensor %s uses %s, which has no CUDA kernel — "
            "using CPU\n", t->name, ggml_type_name(t->type));
    return false;
}

// Incremented at the one place the TC GEMM is dispatched, so a gate can ask
// "did it run?" instead of inferring it from the output. Also per weight
// type, so the gate can ask it per format: one total cannot tell "the Q4_K
// tensors ran on the tensor cores" from "every TC-capable tensor did".
// Atomic: every slot dispatches, and a ++ two slots race on loses counts.
static _Atomic unsigned long g_tc_dispatches = 0;
static _Atomic unsigned long g_tc_dispatches_type[KT_N];
unsigned long gpu_tc_dispatches(void) { return g_tc_dispatches; }
unsigned long gpu_tc_dispatches_type(int type) {
    return type >= 0 && type < KT_N ? g_tc_dispatches_type[type] : 0;
}

// The tensor-core prefill GEMMs, by weight type. Read at module load to
// resolve the kernels and by the tolerance gate to learn which types it
// can require a dispatch for; one table so the two agree by construction.
static const struct { int type; const char *name; } TC_KERNELS[] = {
    { T_Q4_K, "k_gemm_q4_K_tc" },
    { T_Q6_K, "k_gemm_q6_K_tc" },
    { T_Q8_0, "k_gemm_q8_0_tc" },
    { T_Q4_0, "k_gemm_q4_0_tc" },
    // codebook i-quants: promoted 2026-09-14 on the same arch list
    // (tc_promoted); the forced-TC leg of tests/test_iquants.py is their gate
    { T_IQ3_S,   "k_gemm_iq3_s_tc" },
    { T_IQ3_XXS, "k_gemm_iq3_xxs_tc" },
    { T_IQ2_S,   "k_gemm_iq2_s_tc" },
    { T_IQ2_XS,  "k_gemm_iq2_xs_tc" },
    { T_IQ2_XXS, "k_gemm_iq2_xxs_tc" },
    { T_IQ1_S,   "k_gemm_iq1_s_tc" },
    { T_IQ1_M,   "k_gemm_iq1_m_tc" },
    { T_IQ4_XS,  "k_gemm_iq4_xs_tc" },
    { T_IQ4_NL,  "k_gemm_iq4_nl_tc" },
    // the K-quants and legacy quants that prefilled on the scalar kernels
    // until 2026-10-21 (kernels_kq_stage.cuh)
    { T_Q5_K, "k_gemm_q5_K_tc" },
    { T_Q3_K, "k_gemm_q3_K_tc" },
    { T_Q2_K, "k_gemm_q2_K_tc" },
    { T_Q4_1, "k_gemm_q4_1_tc" },
    { T_Q5_0, "k_gemm_q5_0_tc" },
    { T_Q5_1, "k_gemm_q5_1_tc" },
    { T_NVFP4, "k_gemm_nvfp4_tc" },   // R4.9.5
};
bool gpu_tc_type_has_kernel(int type) {
    for (size_t i = 0; i < sizeof TC_KERNELS / sizeof *TC_KERNELS; i++)
        if (TC_KERNELS[i].type == type) return true;
    return false;
}

// The --caps answer for this backend, sourced from the admission test above so
// the advertised list and the loader agree by construction.
bool gpu_quant_ok(int type) { return gpu_type_ok(type); }

// Expert tensor types the indirect MoE matvecs (k_moe_mv_*) cover; a type
// outside the set keeps the eager per-expert path.
// MOE_ROUTE_MAX: the experts per token k_moe_route holds; MOE_MAX_USED: the
// picks a device route selects. A model past either is refused a device bank
// (cuda_admit, moe_bank_device_ok): a clamped route would answer among a
// subset of the experts without a word.
enum { MOE_ROUTE_MAX = 512, MOE_MAX_USED = 256 };

static bool moe_indirect_type_ok(int type) {
    switch (type) {
        case T_F32: case T_F16: case T_Q8_0: case T_Q4_0:
        case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_MXFP4:
        case T_NVFP4: case T_IQ3_XXS: case T_IQ4_NL: case T_Q2_0:
        case T_IQ2_S: case T_IQ3_S: case T_IQ4_XS:
        // 2026-10-21: llama-quantize's Q4_K_M of gemma-4-26B-A4B keeps some
        // experts in Q5_0, which sent the whole model to the eager path
        case T_Q5_0: case T_Q4_1: case T_Q5_1:
            return true;
        // IQ2_XS/IQ2_XXS have indirect twins (k_moe_mv_iq2_xs/_xxs) but the
        // fused path measured 6.0 tok/s against 19.1 eager on the IQ2_XS
        // Qwen3.8-Flash-Next file (prefill 3.8 vs 33.9), same split, same
        // memory; until that is understood the eager path stays their default
        case T_IQ2_XS: case T_IQ2_XXS:
            return false;
        default:
            return false;
    }
}

// Expert tensor types with width-classed batched kernels (f_gemvb twins and a
// GEMM). Grouped prefill only pays when the expert matmul's work scales with
// its token count; the fixed-MVB kernels compute every column regardless
// (gemma-4 Q4_0 prefill: 19% slower grouped). Other types stay fused.
// defined with the arithmetic routes and the TC promotion below
static int route_pinned(int bit);
static bool moe_grouped_family(const model_t *m);

static bool moe_grouped_type_ok(int type) {
    switch (type) {
        // Q4_0 joined 2026-10-20: at the runtime prompt window an expert
        // averages ~32 columns, which the tensor-core GEMM covers for Q4_0
        // (excluded while tiles were 16 columns, ~1-2 an expert)
        case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_Q4_0:
            return true;
        default:
            return false;
    }
}

// Per-layer expert placement under tensor-role mode. Outside that mode every
// expert bank is device-resident, so the array is absent and the answer is no.
// test hook state (definition of the setter is beside gpu_tc_force below)
static _Atomic int g_moe_eager_force = -1;

static bool moe_on_host(const model_t *m, int l) {
    return m->cpu_moe && m->moe_host && m->moe_host[l];
}

// RUNNER_MOE_HOT (R3.30): a host layer whose hot experts the device holds
// and runs; the rest of its routed experts stay on the host
static bool moe_hot_on(const model_t *m, int l) {
    return m->moe_hot_n && l >= 0 && l < m->n_layer && m->moe_hot_n[l] > 0 &&
           m->layers[l].is_moe && moe_on_host(m, l);
}

// One hot expert's gate, up and down slices, the bank's slot stride.
static void moe_hot_strides(const layer_t *ly, int n_embd, int nff, uint64_t *gs,
                            uint64_t *us, uint64_t *ds) {
    *gs = (uint64_t)nff * ggml_row_size(ly->ffn_gate_exps->type, n_embd);
    *us = (uint64_t)nff * ggml_row_size(ly->ffn_up_exps->type, n_embd);
    *ds = (uint64_t)n_embd * ggml_row_size(ly->ffn_down_exps->type, nff);
}

// The bytes the hot banks claim on the device, routers included.
static uint64_t moe_hot_bytes(const model_t *m) {
    uint64_t total = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (!moe_hot_on(m, l)) continue;
        const layer_t *ly = &m->layers[l];
        uint64_t gs, us, ds;
        moe_hot_strides(ly, m->n_embd, m->n_ff_exp, &gs, &us, &ds);
        total += (uint64_t)m->moe_hot_n[l] * (gs + us + ds) + ly->ffn_gate_inp->nbytes;
    }
    return total;
}

static bool moe_any_on_host(const model_t *m) {
    if (!m->cpu_moe) return false;
    for (int l = 0; l < m->n_layer; l++)
        if (m->layers[l].is_moe && moe_on_host(m, l)) return true;
    return false;
}

// Any expert bank the device is expected to run — the trigger for uploading
// expert tensors, validating their types, and allocating MoE scratch.
static bool moe_any_on_device(const model_t *m) {
    if (m->n_expert <= 0) return false;
    for (int l = 0; l < m->n_layer; l++)
        if (m->layers[l].is_moe && (!moe_on_host(m, l) || moe_hot_on(m, l))) return true;
    return false;
}

// Whether the device can run layer l's expert bank. The routed kernels cover a
// SiLU shared expert with its scalar sigmoid gate or without one; a relu2 or
// gate-less one stays on the host, and Granite 4 hybrid keeps its banks there
// by name (its CUDA cells were measured so). Admission and the auto fit ask this.
static bool moe_bank_device_ok(const model_t *m, int l) {
    const layer_t *ly = &m->layers[l];
    // A bank on the device is routed by k_moe_route: softmax and top-k, with
    // no selection bias and no weight scale. A bank whose router needs more
    // (nemotron_h_moe and lfm2moe: a sigmoid with exp_probs_b) stays on the
    // host, where model_moe_ffn_cpu routes it with the CPU's moe_route
    // (R3.43a).
    if (ly->is_moe && (!model_moe_router_is_plain_any_norm(m) || ly->exp_probs_b))
        return false;
    // more experts or picks than a device route takes: it would route among
    // a clamped set (R6.68.67)
    if (ly->is_moe && (ly->n_expert > MOE_ROUTE_MAX || m->n_expert > MOE_ROUTE_MAX ||
                       m->n_expert_used > MOE_MAX_USED))
        return false;
    if (!ly->is_moe || m->n_ff_shexp <= 0) return true;
    if (m->ffn_relu2) return false;
    if (!ly->w_up_shexp) return true;
    if (!ly->w_gate_shexp) return false;
    return ly->ffn_gate_inp_shexp || !m->granite_hybrid;
}

// These indirect kernels reproduce the single-column eager reductions.
static bool qwen4_q2_slots(const layer_t *ly) {
    if (!ly->is_moe || ly->moe_split || ly->moe_gemma) return false;
    const gguf_tensor *w[] = {ly->ffn_gate_exps, ly->ffn_up_exps, ly->ffn_down_exps};
    for (int j = 0; j < 3; j++) {
        if (!w[j] || w[j]->scale != 1.0f || w[j]->has_scale_companion) return false;
        int t = w[j]->type;
        if (t != T_Q2_K && t != T_Q4_K && t != T_Q5_K && t != T_Q6_K && t != T_Q8_0)
            return false;
    }
    return true;
}

static bool qwen4_q2_slots_has_q2(const layer_t *ly) {
    return qwen4_q2_slots(ly) &&
           (ly->ffn_gate_exps->type == T_Q2_K ||
            ly->ffn_up_exps->type == T_Q2_K ||
            ly->ffn_down_exps->type == T_Q2_K);
}

static bool moe_q2_slots_eligible(const model_t *m) {
    if (!m || m->ad->id != ARCH_QWEN4EXP || m->n_expert <= 0 || m->n_expert > MOE_ROUTE_MAX)
        return false;
    bool any_q2 = false;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (!ly->is_moe || moe_on_host(m, l)) continue;
        if (!qwen4_q2_slots(ly)) return false;
        if (qwen4_q2_slots_has_q2(ly)) any_q2 = true;
    }
    return any_q2;
}

// The fused device-routing MoE path needs the fused-3D expert layout (a
// legacy split model has one arbitrarily-placed tensor per expert, which
// in-kernel base+e*stride addressing cannot express) and indirect kernels
// for every expert tensor type. All-or-nothing per model: one eager layer
// would force the graph off anyway.
static bool moe_fused_eligible(const model_t *m) {
    if (m->n_expert <= 0 || m->n_expert > MOE_ROUTE_MAX) return false;
    if (!moe_any_on_device(m)) return false;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (!ly->is_moe || (moe_on_host(m, l) && !moe_hot_on(m, l))) continue;
        if (ly->moe_split) return false;
        if (ly->moe_gemma) {
            if (!moe_indirect_type_ok(ly->ffn_gate_up_exps->type) ||
                !moe_indirect_type_ok(ly->ffn_down_exps->type)) return false;
        } else {
            if (!moe_indirect_type_ok(ly->ffn_gate_exps->type) ||
                !moe_indirect_type_ok(ly->ffn_up_exps->type) ||
                !moe_indirect_type_ok(ly->ffn_down_exps->type)) return false;
        }
    }
    return true;
}

// moe-limb (R3.81, the default since R3.83): gemma-4 with every routed
// expert product in Q4_0, the scope it was measured on. A route pin decides
// first (--gpu-route, --verify's record, RUNNER_CUDA_ROUTE: `reference` holds
// it off), then RUNNER_MOE_LIMB (0 or off: today's route; any other value:
// asked for), then the default: on. Its products are not today's, so the
// switch moves bytes whichever way it is set (not inert) and the route is
// recorded (GR_MOE_LIMB). -1 the default, 0 off, 1 asked for.
static int moe_limb_request(void) {
    int p = route_pinned(GR_MOE_LIMB);
    if (p >= 0) return p;
    const char *e = getenv("RUNNER_MOE_LIMB");
    if (!e || !*e) return -1;
    return strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
}

// Why m is outside the route's scope, or NULL: a gemma-4 MoE file whose
// routed expert products (the fused gate_up and down stacks) are all Q4_0.
static const char *moe_limb_scope_why(const model_t *m, char *buf, size_t n) {
    if (!m || !m->moe_gemma || m->n_expert <= 0) return "not a gemma-4 MoE file";
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->n_expert <= 0) continue;
        if (ly->moe_split) {
            snprintf(buf, n, "layer %d's experts are split into one tensor each", l);
            return buf;
        }
        const gguf_tensor *gu = ly->ffn_gate_up_exps, *dn = ly->ffn_down_exps;
        if (!gu || !dn) {
            snprintf(buf, n, "layer %d has no fused gate_up and down expert stacks", l);
            return buf;
        }
        const gguf_tensor *t = gu->type != T_Q4_0 ? gu : dn->type != T_Q4_0 ? dn : NULL;
        if (t) {
            snprintf(buf, n, "layer %d's routed %s experts are %s, and the route takes Q4_0 only",
                     l, t == gu ? "gate_up" : "down", ggml_type_name(t->type));
            return buf;
        }
    }
    return NULL;
}

// In scope and not held off: what the split plan charges the route's scratch
// for (cuda_instance_dims) and what a record states without an instance.
static bool moe_limb_wanted(const model_t *m) {
    char why[192];
    return moe_limb_request() != 0 && !moe_limb_scope_why(m, why, sizeof why);
}

// The default also needs every routed expert on the device, the
// configuration it was measured in: under a partial offload (MoE layers past
// the device's split, or expert banks on the host under --cpu-moe) today's
// route runs model-wide. An explicit request (RUNNER_MOE_LIMB=1, a pin) takes
// it on the device's layers, as the opt-in did before R3.83.
static const char *moe_limb_offload_why(const model_t *m, int gpu_layers, char *buf, size_t n) {
    for (int l = 0; l < m->n_layer; l++) {
        if (!m->layers[l].is_moe) continue;
        if (l >= gpu_layers) {
            snprintf(buf, n, "a partial offload: layer %d runs on the host (%d of %d layers on the "
                     "device); RUNNER_MOE_LIMB=1 takes it on the device's layers", l, gpu_layers,
                     m->n_layer);
            return buf;
        }
        if (moe_on_host(m, l)) {
            snprintf(buf, n, "a partial offload: layer %d's experts are on the host (--cpu-moe); "
                     "RUNNER_MOE_LIMB=1 takes it on the device's layers", l);
            return buf;
        }
    }
    return NULL;
}

// The split plan's question (shared_build, once the split is made): does the
// route run on this split, so its scratch takes window columns? Asked for, or
// in scope with every routed expert on the device by default.
static bool moe_limb_plan_takes(const model_t *m, int gpu_layers) {
    char why[192];
    int req = moe_limb_request();
    if (req == 0 || moe_limb_scope_why(m, why, sizeof why)) return false;
    return req == 1 || !moe_limb_offload_why(m, gpu_layers, why, sizeof why);
}

// Why this instance does not take the route, or NULL when it does; said once
// a process for a gemma-4 MoE file (moe_limb_say).
static const char *moe_limb_decline(const model_t *m, const gpu_t *g, char *buf, size_t n) {
    int req = moe_limb_request();
    if (req == 0)
        return route_pinned(GR_MOE_LIMB) == 0
                   ? "the route pin leaves it out (--gpu-route, a replayed record's route, or RUNNER_CUDA_ROUTE)"
                   : "RUNNER_MOE_LIMB=0";
    const char *why = moe_limb_scope_why(m, buf, n);
    if (why) return why;
    if (!g->moe_fused_ok) return "the fused device routing is off (RUNNER_MOE_EAGER)";
    if (!g->sw->f_moe_limb_quant || !g->sw->f_moe_limb_q4_0 || !g->sw->f_moe_limb_fix)
        return "its kernels did not load on this device";
    if (req < 0) return moe_limb_offload_why(m, m->gpu_layers, buf, n);
    return NULL;
}

static void moe_limb_say(const char *why) {
    static _Atomic int said;
    if (!said++) fprintf(stderr, "gpu: moe-limb not taken, the experts run today's route: %s\n", why);
}

static bool moe_grouped_eligible(const model_t *m) {
    // The moe-grouped route: grouping only pays with many tokens per expert, so
    // it is on by default at the runtime prompt window for the families measured
    // for it (moe_grouped_family). A route pin decides first, then
    // RUNNER_MOE_GROUPED (1 on any family, 0 on none).
    int p = route_pinned(GR_MOE_GROUPED);
    bool on, by_default = false;
    if (p >= 0) on = p;
    else {
        const char *e = getenv("RUNNER_MOE_GROUPED");
        if (e && *e) on = strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
        else on = by_default = moe_grouped_family(m);
    }
    if (!on) return false;
    if (!moe_fused_eligible(m)) return false;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (!ly->is_moe) continue;
        // per-expert biases (gpt-oss) are wired through the fused path's
        // actmul/sum only; the grouped scatter has no seat for them, so a
        // biased model keeps the fused prefill (refuse > silently wrong)
        if (ly->ffn_gate_exps_b || ly->ffn_up_exps_b || ly->ffn_down_exps_b)
            return false;
        if (ly->moe_gemma) {
            if (!moe_grouped_type_ok(ly->ffn_gate_up_exps->type) ||
                !moe_grouped_type_ok(ly->ffn_down_exps->type)) return false;
        } else {
            if (!moe_grouped_type_ok(ly->ffn_gate_exps->type) ||
                !moe_grouped_type_ok(ly->ffn_up_exps->type) ||
                !moe_grouped_type_ok(ly->ffn_down_exps->type)) return false;
            // the default covers the expert types its float32-reference row
            // measured (Qwen3-30B-A3B Q4_K_M: Q4_K and Q6_K experts); other
            // admitted types take it when asked for (route pin or env)
            if (by_default &&
                !((ly->ffn_gate_exps->type == T_Q4_K || ly->ffn_gate_exps->type == T_Q6_K) &&
                  (ly->ffn_up_exps->type == T_Q4_K || ly->ffn_up_exps->type == T_Q6_K) &&
                  (ly->ffn_down_exps->type == T_Q4_K || ly->ffn_down_exps->type == T_Q6_K)))
                return false;
        }
    }
    return true;
}

// The by-expert prefill (moe_twin) reproduces the fused path bit for bit: an
// expert's columns go through the width-classed GEMV twins, which carry the
// batch-1 kernel's bits, the one each k_moe_mv_* body copies. So a type needs
// both twins, its k_moe_mv kernel and that batch-1 kernel. Float types stay
// fused: BF16's batch-1 route can be split-K, which k_moe_mv_bf16 does not copy.
static bool moe_twin_type_ok(const gpu_weights *w, int type) {
    // Admitted only where the kernels a type runs have k_moe_mv_<type>'s
    // per-column arithmetic. Q8_0 and the K-quants: the coalesced GEMV, which
    // is also the dense dispatch. MXFP4: k_mv_mxfp4 and its twins. Q4_0:
    // k_moe_mv_q4_0 is k_mv_q4_0's body, not the coalesced k_gemv_q4_0 the dense
    // dispatch picks, so moe_twin_gemm runs k_mv_q4_0 and its own twins.
    switch (type) {
    case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S:
        if (!w->f_moe_mv[type] || !w->f_mv[type] ||
            !w->f_gemvb[BW_4][type] || !w->f_gemvb[BW_8][type]) return false;
        for (int cols = 2; cols <= 8; cols++)
            if (!w->f_gemvx[cols][type]) return false;
        return true;
    case T_Q2_K: case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_MXFP4:
        return w->f_gemvb[BW_4][type] && w->f_gemvb[BW_8][type] && w->f_moe_mv[type] &&
               (w->f_gemv[type] || w->f_mv[type]);
    case T_Q4_0:
        return w->f_moe_q4_0_mvb[BW_4] && w->f_moe_q4_0_mvb[BW_8] && w->f_mv[T_Q4_0] &&
               w->f_moe_mv[T_Q4_0];
    default:
        return false;
    }
}
// CPU binding test: only presence is examined. No driver handles are called.
bool gpu_test_moe_twin_iq_bindings(int type, int missing_tail) {
    static char bound;
    if (type != T_IQ2_S && type != T_IQ3_XXS && type != T_IQ3_S) return false;
    gpu_weights *w = calloc(1, sizeof(*w));
    if (!w) return false;
    w->f_mv[type] = w->f_moe_mv[type] = &bound;
    w->f_gemvb[BW_4][type] = w->f_gemvb[BW_8][type] = &bound;
    for (int cols = 2; cols <= 8; cols++)
        if (cols != missing_tail) w->f_gemvx[cols][type] = &bound;
    const bool ok = moe_twin_type_ok(w, type);
    free(w);
    return ok;
}

static bool moe_twin_eligible(const model_t *m, const gpu_weights *w) {
    if (!w || (!w->qwen4_twin_default && !model_moe_twin_eligible_plan(m, false))) return false;
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (!ly->is_moe || moe_on_host(m, l)) continue;
        if (ly->moe_split) return false;
        if (ly->moe_gemma) {   // the fused gate_up tensor and the down tensor
            if (!ly->ffn_gate_up_exps || !ly->ffn_down_exps ||
                !moe_twin_type_ok(w, ly->ffn_gate_up_exps->type) ||
                !moe_twin_type_ok(w, ly->ffn_down_exps->type))
                return false;
            continue;
        }
        if (!ly->ffn_gate_exps || !ly->ffn_up_exps || !ly->ffn_down_exps ||
            !moe_twin_type_ok(w, ly->ffn_gate_exps->type) ||
            !moe_twin_type_ok(w, ly->ffn_up_exps->type) ||
            !moe_twin_type_ok(w, ly->ffn_down_exps->type))
            return false;
    }
    return true;
}

static void gpu_ctx_free(model_t *m, gpu_t *g);
static void route_replay_flush(gpu_t *g);
static bool gpu_i8_on(void);
static bool gpu_q8x_on(void);
static bool gpu_kv_gather_on(void);

#define CK(call) do { CUresult _r = (call); if (_r != 0) { \
    fprintf(stderr, "gpu: %s failed: %s\n", #call, cu_err(_r)); goto fail; } } while (0)

static CUdeviceptr f32_dbuf(const float *src, size_t n, const char *what,
                           int layer) {
    if (!src) return 0;
    if (n > SIZE_MAX / sizeof(float)) {
        if (layer >= 0)
            fprintf(stderr, "gpu: CUDA upload size overflow for %s in blk.%d "
                    "— using CPU\n", what, layer);
        else
            fprintf(stderr, "gpu: CUDA upload size overflow for %s — using "
                    "CPU\n", what);
        return 0;
    }
    CUdeviceptr d = 0;
    CUresult rc = cu.MemAlloc(&d, n * sizeof(float));
    if (rc != 0) {
        if (layer >= 0)
            fprintf(stderr, "gpu: CUDA allocation for %s in blk.%d failed: %s "
                    "— using CPU\n", what, layer, cu_err(rc));
        else
            fprintf(stderr, "gpu: CUDA allocation for %s failed: %s — using "
                    "CPU\n", what, cu_err(rc));
        return 0;
    }
    rc = cu.MemcpyHtoD(d, src, n * sizeof(float));
    if (rc != 0) {
        if (layer >= 0)
            fprintf(stderr, "gpu: CUDA upload for %s in blk.%d failed: %s — "
                    "using CPU\n", what, layer, cu_err(rc));
        else
            fprintf(stderr, "gpu: CUDA upload for %s failed: %s — using CPU\n",
                    what, cu_err(rc));
        cu.MemFree(d);
        return 0;
    }
    return d;
}

// As f32_dbuf, but a NULL src uploads an all-ones buffer instead of returning 0.
// The CPU rmsnorm() runs weightless (multiply by 1) when its weight is NULL, so
// an optional gemma norm that a GGUF omits must become ones on the GPU — a null
// device pointer would instead fault k_rmsnorm (no NULL guard in the kernel).
static CUdeviceptr f32_dbuf_ones(const float *src, size_t n, const char *what,
                                int layer) {
    if (src) return f32_dbuf(src, n, what, layer);
    if (n > SIZE_MAX / sizeof(float)) {
        if (layer >= 0)
            fprintf(stderr, "gpu: CUDA host size overflow for %s in blk.%d — "
                    "using CPU\n", what, layer);
        else
            fprintf(stderr, "gpu: CUDA host size overflow for %s — using "
                    "CPU\n", what);
        return 0;
    }
    float *ones = malloc(n * sizeof(float));
    if (!ones) {
        if (layer >= 0)
            fprintf(stderr, "gpu: CUDA host staging allocation for %s in "
                    "blk.%d failed — using CPU\n", what, layer);
        else
            fprintf(stderr, "gpu: CUDA host staging allocation for %s failed "
                    "— using CPU\n", what);
        return 0;
    }
    for (size_t i = 0; i < n; i++) ones[i] = 1.0f;
    CUdeviceptr d = f32_dbuf(ones, n, what, layer);
    free(ones);
    return d;
}

// one integer naming the cache layout for the shared-weights identity: 0 f16,
// 1 q8_0, 2 fp4, 3 the k8v4 split (K q8_0, V fp4), 4 f32. Two instances with
// different layouts cannot share a device cache. Not the kernels' kind
// numbering (model_kv_kind_k), where 3 is f32.
static int kv_identity(const model_t *m) {
    return m->kv_f32 ? 4 : m->kv_split ? 3 : m->kv_fp4 ? 2 : (int)m->kv_q8;
}

// the units k_store_kv's threads store a row in, for cache kind `kind`
// (kernels.cu kv_units): an fp4 or q8_0 block, else one element (f16, f32)
static int kv_store_units(int kind, int kv_dim) {
    return kind == 3 ? kv_dim : kind == 2 ? kv_dim / 16 : kind ? kv_dim / 32 : kv_dim;
}

bool gpu_kv_q8_ok(void) {
    return true;    // k_store_kv / k_attn / k_attn_dec all read q8_0 blocks
}
bool gpu_kv_fp4_ok(void) {
    return true;    // k_store_kv / k_attn / k_attn_dec read fp4 blocks (kind 2)
}
bool gpu_kv_f32_ok(void) {
    return true;    // and f32 rows (kind 3, --kv f32, R6.33)
}

bool gpu_moe_ok(void) {
    return true;    // expert banks upload and route on the device
}

// A block whose attention or FFN was removed (--remove-sublayer) is walked
// without that branch: fwd_tile skips it per block, and the multi-sequence
// microbatch declines such a model (batch_eligible wants every layer's
// attention weights), so its sequences decode one at a time.
bool gpu_removed_sublayers_ok(void) { return true; }
// The rope tables are part of the shared weight set, one copy for every
// sequence on the device. For a phi3 LongRoPE load past the original context
// the weight set holds both factor sets' tables (R4.40.2), and each instance
// reads the one its sequence is on: a sequence changes its set by changing an
// index, never a table another sequence reads.
bool gpu_rope_sets_ok(void) { return true; }

// Which of the weight set's tables the instance's host table is, byte for
// byte: 0 the short set (or the only one), 1 the long set, -1 neither.
static int rope_set_of(const gpu_t *g, const model_t *m) {
    const gpu_weights *w = g->sw;
    size_t nb = sizeof(float) * (size_t)(m->rope_dim / 2);
    if (!memcmp(m->rope_inv_freq, w->rope_inv_freq, nb)) return 0;
    if (w->rope_freq_long && !memcmp(m->rope_inv_freq, w->rope_freq_long, nb)) return 1;
    return -1;
}

void gpu_rope_changed(model_t *m) {
    gpu_t *g = m->gpu;
    if (!g) return;
    g->rope_set = rope_set_of(g, m);
    if (g->rope_set < 0)
        fprintf(stderr, "gpu: the instance's rope table is neither factor set the device holds; "
                "its forwards run on the CPU\n");
}

// A factor set's table in the weight set: its global table, or its local one
// (the long set's where the sliding layers rope like the global ones, else
// the local table, which no set changes).
static CUdeviceptr rope_table_of(const gpu_weights *w, int set, bool local) {
    if (set == 1)
        return !local ? w->inv_freq_long : w->inv_freq_local_long ? w->inv_freq_local_long : w->inv_freq_local;
    return local ? w->inv_freq_local : w->inv_freq;
}
// The table an instance's rope reads: its own set's.
static CUdeviceptr rope_table(const gpu_t *g, bool local) {
    return rope_table_of(g->sw, g->rope_set, local);
}

// A device microbatch takes columns on both sets (R4.40.3): gpu_batch_decode
// orders them by set and enc_rope_batch rotates each set's columns with its
// own table, through the unchanged k_rope_seq.
bool gpu_batch_rope_sets_ok(void) { return true; }

bool gpu_rope_table_in_use(const model_t *m, float *out, int n) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || !out || n != m->rope_dim / 2 || g->rope_set < 0) return false;
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    return cu.MemcpyDtoH(out, rope_table(g, false), sizeof(float) * (size_t)n) == 0;
}

bool gpu_moe_route_caps(int *max_experts, int *max_used) {
    *max_experts = MOE_ROUTE_MAX;
    *max_used = MOE_MAX_USED;
    return true;
}

// the DeltaNet layers run on the device (gpu_q35_recurrent), adapters too
bool gpu_qwen35_ok(void) { return true; }
// R22.13 PR 3d: Qwen4 sparse attention (indexer + masked attention) runs on CUDA
bool gpu_qsa_ok(void) { return true; }

bool gpu_eseries_ok(void) {
    // stage_ple ships the per-layer-embedding pre-pass each forward and enc_ple
    // runs the gate/proj/norm branch per layer; gpu_init has no PLE refusal.
    return true;
}

// ------------------------------------------------- shared-weight registry
// Resident uploads, refcounted and keyed on model identity. The lock is held
// across the whole build, so two instances racing on one file cannot both
// pay for the upload.
static gpu_weights *g_shared;
static pthread_mutex_t g_shared_mu = PTHREAD_MUTEX_INITIALIZER;

// File identity beyond the path: a model rebuilt on disk between two loads
// must not be served out of the previous upload. model_file_identity is
// shared with the host-side registry in model.c so one place decides what a
// file IS, and one place reports being unable to tell -- losing it here also
// costs this instance the first one's CPU/GPU split, not just the upload.
static bool file_id(const char *path, uint64_t *size, uint64_t *ino,
                    int64_t *mtime) {
    return model_file_identity(path, "device weights", size, ino, mtime, NULL);
}

// A phi3 LongRoPE load past its original context (R4.40): two factor sets,
// the short one in rope_freq_short and the long one in rope_freq_long, and
// rope_inv_freq holding whichever the instance is on. The weight set keeps
// both; these name the short set's tables whichever that is.
static bool rope_two_sets(const model_t *m) {
    return m->rope_long_from > 0 && m->rope_freq_short && m->rope_freq_long;
}
static bool rope_local_follows(const model_t *m) {
    return m->swa_window > 0 && m->swa_rope_global && m->rope_inv_freq_local;
}
static const float *rope_short_table(const model_t *m) {
    return rope_two_sets(m) ? m->rope_freq_short : m->rope_inv_freq;
}
static const float *rope_short_local(const model_t *m) {
    return rope_two_sets(m) && rope_local_follows(m) ? m->rope_freq_short : m->rope_inv_freq_local;
}

// Everything the shared buffers derive from, compared, not assumed from the
// path. The rope tables are not a property of the file alone (YaRN and phi3's
// LongRoPE key off the requested context; --rope-base/--rope-scale override),
// so two loads of one file can want different tables. A miss is not an error.
static bool shared_config_matches(const gpu_weights *w, const model_t *m) {
    if (w->n_layer != m->n_layer || w->n_embd != m->n_embd ||
        w->n_head  != m->n_head  || w->n_head_kv != m->n_head_kv ||
        w->head_dim != m->head_dim || w->n_ff != m->n_ff ||
        w->n_vocab != m->n_vocab || w->n_ctx != m->n_ctx ||
        w->rope_dim != m->rope_dim || w->rope_dim_local != m->rope_dim_local ||
        w->kv_q8 != kv_identity(m) || w->v_rmsnorm != (int)m->v_rmsnorm ||
        w->rope_base != m->rope_base || w->rope_mscale != m->rope_mscale ||
        w->cpu_moe != m->cpu_moe ||
        w->cpu_moe_layers != m->cpu_moe_layers ||
        w->mtp != m->mtp_ready ||
        w->qsa_paged_req != model_qsa_paged_env())
        return false;
    if ((w->rope_inv_freq_local != NULL) != (m->rope_inv_freq_local != NULL))
        return false;
    // a two-set load is compared on both sets, whichever one its instance is
    // on now: the device holds both (R4.40.2)
    bool two = rope_two_sets(m);
    if ((w->rope_freq_long != NULL) != two) return false;
    if (memcmp(w->rope_inv_freq, rope_short_table(m),
               sizeof(float) * (size_t)(m->rope_dim / 2)) != 0)
        return false;
    if (two && memcmp(w->rope_freq_long, m->rope_freq_long,
                      sizeof(float) * (size_t)(m->rope_dim / 2)) != 0)
        return false;
    if (m->rope_inv_freq_local &&
        memcmp(w->rope_inv_freq_local, rope_short_local(m),
               sizeof(float) * (size_t)(m->rope_dim_local / 2)) != 0)
        return false;
    return true;
}

static bool shared_matches(const gpu_weights *w, const model_t *m,
                           uint64_t size, uint64_t ino, int64_t mtime) {
    // a no-identity entry is in the list only for the split guard below; its
    // zeroed identity fields would already refuse a real file, but be explicit
    if (w->no_id) return false;
    if (!w->path || !m->path || strcmp(w->path, m->path) != 0) return false;
    if (w->fsize != size || w->fino != ino || w->fmtime != mtime) return false;
    // a multi-part file (split GGUF, --mtp-file companion) is identified by
    // its first part plus the part count and the total mapped bytes
    if (w->n_maps != gguf_map_count(&m->gf) || w->mapped_size != gguf_mapped_size(&m->gf))
        return false;
    return shared_config_matches(w, m);
}

// An instance without a file identity builds privately and re-decides its
// split under the resident instance's VRAM pressure, so two slots of one
// server can answer with different logits. Detected (same path and
// configuration, different split) and said loudly: a refusal would diverge as
// silently on the CPU.
static void split_guard(const gpu_weights *w, const model_t *m) {
    for (const gpu_weights *o = g_shared; o; o = o->next) {
        if (o == w) continue;
        if (!o->path || !m->path || strcmp(o->path, m->path) != 0) continue;
        if (!(w->no_id || o->no_id)) continue;
        if (!shared_config_matches(o, m)) continue;
        if (o->gpu_layers == w->gpu_layers) continue;
        fprintf(stderr,
                "error: %s re-decided the CPU/GPU split without a file "
                "identity: this instance put %d/%d layers on the GPU but a "
                "resident instance of the same path uses %d/%d — two slots "
                "of one server will answer the same request differently\n",
                m->path, w->gpu_layers, w->n_layer,
                o->gpu_layers, o->n_layer);
    }
}

// Would gpu_init for this model reuse a resident upload? The VRAM claim made
// before gpu_init asks, so a second slot (or a draft of the same file) claims
// its own KV cache and scratch, not a second copy of the weights. The same
// match gpu_init makes, under the same lock; a miss is not an error.
bool gpu_shared_weights_resident(const model_t *m) {
    uint64_t size = 0, ino = 0;
    int64_t mtime = 0;
    if (!m || !m->path || !file_id(m->path, &size, &ino, &mtime)) return false;
    bool hit = false;
    pthread_mutex_lock(&g_shared_mu);
    for (const gpu_weights *w = g_shared; w && !hit; w = w->next)
        hit = shared_matches(w, m, size, ino, mtime);
    pthread_mutex_unlock(&g_shared_mu);
    return hit;
}

// A row of gpu_tables.h's table list and the gpu_weights pointer table it
// lives in. No default case: -Wswitch refuses a row without its line here.
static CUdeviceptr **cuda_table(gpu_weights *w, gpu_table t) {
    switch (t) {
    case GT_ATTN_NORM:       return &w->attn_norm;
    case GT_HC_ATTN_NORM:    return &w->hc_an;
    case GT_HC_FFN_NORM:     return &w->hc_fn;
    case GT_FFN_NORM:        return &w->ffn_norm;
    case GT_BQ:              return &w->bq;
    case GT_BK:              return &w->bk;
    case GT_BV:              return &w->bv;
    case GT_BO:              return &w->bo;
    case GT_QNORM:           return &w->qn;
    case GT_KNORM:           return &w->kn;
    case GT_IDX_QNORM:       return &w->idx_qn;
    case GT_IDX_KNORM:       return &w->idx_kn;
    case GT_MLA_KV_NORM:     return &w->mla_kvn;
    case GT_MLA_KVB:         return &w->mla_kvb;
    case GT_POST_ATTN_NORM:  return &w->pan;
    case GT_POST_FFN_NORM:   return &w->pfn;
    case GT_PLE_POST_NORM:   return &w->ple_pn;
    case GT_SINKS:           return &w->sinks;
    case GT_MOE_ROUTER_B:    return &w->gib;
    case GT_MOE_GATE_B:      return &w->geb;
    case GT_MOE_UP_B:        return &w->ueb;
    case GT_MOE_DOWN_B:      return &w->deb;
    case GT_SSM_DT:          return &w->ssm_dt;
    case GT_SSM_A:           return &w->ssm_a;
    case GT_SSM_NORM:        return &w->ssm_norm;
    case GT_SSM_GNORM:       return &w->ssm_gnorm;
    case GT_SSM_D:           return &w->ssm_D;
    case GT_SSM_CONV_B:      return &w->ssm_conv_b;
    case GT_G_POST_NORM1:    return &w->g_pn1;
    case GT_G_PRE_NORM2:     return &w->g_prn2;
    case GT_G_POST_NORM2:    return &w->g_pn2;
    case GT_G_ROUTER_SCALE:  return &w->g_gis;
    case GT_G_DOWN_SCALE:    return &w->g_dsc;
    case GT_HOT_BANK:        return &w->hot_bank;
    case GT_COUNT:           break;
    }
    return NULL;
}

// Whether layer l's table of row `d` must exist (the uploader's check): by the
// row's need, over the layer as the binders and the placement left it.
static bool cuda_table_needed(const gpu_table_desc *d, const model_t *m, const layer_t *ly,
                              bool moe_dev) {
    // read as bytes: the rows name host fields of their own pointer types, and
    // a load through a void * lvalue would access them through another type
    // (undefined under the aliasing rules this build optimizes under)
    const void *host = NULL;
    if (d->host != GT_NO_HOST) memcpy(&host, (const char *)ly + d->host, sizeof host);
    switch (d->need) {
    case GT_NEED_HOST:      return host != NULL;
    case GT_NEED_HC:        return m->hyper_conn;
    case GT_NEED_REC:       return ly->recurrent;
    case GT_NEED_REC_DN:    return ly->recurrent && m->qwen35;
    case GT_NEED_REC_M2:    return ly->recurrent && !m->qwen35;
    case GT_NEED_MOE_DEV:   return moe_dev && host != NULL;
    case GT_NEED_GEMMA_MOE: return ly->moe_gemma;
    case GT_NEED_NONE:      return false;
    }
    return false;
}

static void shared_destroy(gpu_weights *w) {
    if (!w) return;
    if (w->ctx) cu.CtxSetCurrent(w->ctx);
    // every table slot, the bound MTP block's (index n_layer) included, then
    // the pointer tables: gpu_tables.h's rows, so a table added there is freed
    for (int t = 0; t < GT_COUNT; t++) {
        CUdeviceptr *tab = *cuda_table(w, (gpu_table)t);
        for (int l = 0; tab && l < w->n_tab; l++)
            if (tab[l]) cu.MemFree(tab[l]);
        free(tab);
    }
    for (int i = 0; i < w->n_bindings; i++)
        if (w->bindings[i].device) cu.MemFree(w->bindings[i].device);
    free(w->bindings);
    // the hyper-connection head gamma and the MTP gammas were missing here
    // until 2026-10-20, like the per-layer tables above: each load of such a
    // file left them in the context every model on the device shares
    CUdeviceptr bufs[] = { w->weights, w->inv_freq, w->inv_freq_local,
                           w->inv_freq_long, w->inv_freq_local_long,
                           w->out_norm, w->dummy, w->ones, w->moe_ones,
                           w->hc_head_norm, w->mtp_enorm, w->mtp_hnorm,
                           w->mtp_head_norm, w->ple4_weights };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(*bufs); i++)
        if (bufs[i]) cu.MemFree(bufs[i]);
    if (w->mod80) cu.ModuleUnload(w->mod80);
    if (w->mod) cu.ModuleUnload(w->mod);
    if (w->ctx) cu.PrimaryCtxRelease(w->dev);
    free(w->rope_inv_freq); free(w->rope_inv_freq_local); free(w->rope_freq_long);
    free(w->path);
    free(w);
}

static void shared_release(gpu_weights *w) {
    if (!w) return;
    pthread_mutex_lock(&g_shared_mu);
    bool last = --w->refs <= 0;
    if (last)
        // unlink first so a concurrent acquire cannot find a dying entry; the
        // loop is a no-op for an entry that was never listed (no file identity)
        for (gpu_weights **pp = &g_shared; *pp; pp = &(*pp)->next)
            if (*pp == w) { *pp = w->next; break; }
    pthread_mutex_unlock(&g_shared_mu);
    if (last) shared_destroy(w);
}

// A holder of an upload that is not a model's backend: a decode microbatch
// (gpu_batch_create). Its graphs and buffers live in the upload's context, so
// it keeps the upload, and with it the context, until they are destroyed; a
// borrowed pointer let the members' last release free both under it (R3.82,
// PR 965's re-read). shared_release gives the reference back.
static void shared_retain(gpu_weights *w) {
    pthread_mutex_lock(&g_shared_mu);
    w->refs++;
    pthread_mutex_unlock(&g_shared_mu);
}

// Upload one model's immutable device data and decide the CPU/GPU layer split.
// act_bytes/max_hd describe the per-sequence scratch of one instance; they
// feed the fitting decision only.
// A layer's weight bytes cover attention plus the FFN, dense or sparse-MoE
// (router and every expert): the dense tensors are NULL on a MoE layer.
// plan_bytes: a tensor's device bytes in the plan (a per-tensor upload is
// rounded to the driver's allocation granularity).
static size_t plan_bytes(const gguf_tensor *t, bool bound) {
    if (!t) return 0;
    return (size_t)gpu_plan_binding_bytes(t->nbytes, bound);
}

// an expert bank as uploaded: its bytes plus, bound, the rounding of its
// (at most nine) tensors: router, routed gate/up/down or fused gate_up,
// shared gate/up/down and the shared-expert gate
static size_t expert_plan_bytes(const layer_t *ly, int n_expert, bool bound) {
    return model_layer_expert_bytes(ly, n_expert) + (bound ? 9 * GPU_PLAN_GRAN : 0);
}

// A layer's device tensors, listed once: the split plan's bytes, the image's
// stretch, the per-tensor bindings and admission's type check all walk these
// two lists, so none can drift from the others.
// tests/test_cuda_tensor_roles.py holds every tensor field of layer_t to one
// of the lists or a named host-side role.
enum { LAYER_MIXER_MAX = GT_N_MIXER };

// The mixer side, on the device whatever the FFN does: attention or the
// recurrent mixer, the hyper-connection stream mixers (four projections and
// two injects per layer: 1.27 GB on Qwen3.8-Flash-Next), the E-series
// per-layer embedding projections. Absent tensors are left out.
static int layer_mixer_tensors(const layer_t *ly, gguf_tensor **out) {
    // gpu_tables.h's mixer rows, in their order: the fit prices the same list
    const gpu_mixer_desc *rows = gpu_mixer_rows();
    int n = 0;
    for (int i = 0; i < LAYER_MIXER_MAX; i++) {
        gguf_tensor *t = *(gguf_tensor *const *)((const char *)ly + rows[i].field);
        if (t) out[n++] = t;
    }
    return n;
}

// The FFN side as the device holds it: the dense projections, or the
// expert bank (router, routed experts fused or one tensor per expert, the
// shared expert and its gate, Gemma's dense branch). fn sees each present
// tensor in turn; a false from it stops the walk and is returned.
static bool layer_ffn_tensors_each(const layer_t *ly, int n_expert,
                                   bool (*fn)(gguf_tensor *, void *), void *ctx) {
    gguf_tensor *dense[] = { ly->w_gate, ly->w_up, ly->w_down };
    if (!ly->is_moe) {
        for (int i = 0; i < 3; i++)
            if (dense[i] && !fn(dense[i], ctx)) return false;
        return true;
    }
    gguf_tensor *bank[] = { ly->ffn_gate_inp, ly->ffn_gate_up_exps,
                            ly->ffn_gate_exps, ly->ffn_up_exps,
                            ly->ffn_down_exps, ly->w_gate_shexp,
                            ly->w_up_shexp, ly->w_down_shexp,
                            ly->ffn_gate_inp_shexp };
    for (size_t i = 0; i < sizeof bank / sizeof *bank; i++)
        if (bank[i] && !fn(bank[i], ctx)) return false;
    if (ly->moe_split)
        for (int e = 0; e < n_expert; e++) {
            gguf_tensor *one[] = { ly->moe_g[e], ly->moe_u[e], ly->moe_d[e] };
            for (int i = 0; i < 3; i++)
                if (one[i] && !fn(one[i], ctx)) return false;
        }
    if (ly->moe_gemma)
        for (int i = 0; i < 3; i++)
            if (dense[i] && !fn(dense[i], ctx)) return false;
    return true;
}

static size_t layer_weight_bytes(model_t *m, int l, bool host_experts, bool bound) {
    const layer_t *ly = &m->layers[l];
    int n_expert = ly->n_expert;
    if (!bound && !host_experts)
        return (size_t)model_cuda_layer_charge(&m->gf, l, false).file;
    size_t wb = 0;
    gguf_tensor *mix[LAYER_MIXER_MAX];
    int nmix = layer_mixer_tensors(ly, mix);
    for (int i = 0; i < nmix; i++)
        wb += plan_bytes(mix[i], bound);
    if (ly->is_moe && host_experts) {
        // The complete expert FFN (router, routed tensors and a coupled
        // Gemma shared branch) executes on the host. Attention remains here.
    } else if (ly->is_moe) {
        wb += expert_plan_bytes(ly, n_expert, bound);
    } else {
        gguf_tensor *ffn[] = { ly->w_gate, ly->w_up, ly->w_down };
        for (int i = 0; i < 3; i++) wb += plan_bytes(ffn[i], bound);
    }
    return wb;
}

// RUNNER_DEBUG_VRAM=1: the driver's free figure at each init stage, so the
// placement plan can be checked against what the device actually spends
static bool vram_debug_on(void) {
    static _Atomic int on = -1;
    if (on < 0) { const char *e = getenv("RUNNER_DEBUG_VRAM"); on = e && *e && *e != '0'; }
    return on == 1;
}
static void vram_probe(const char *stage) {
    size_t f = 0, t = 0;
    if (vram_debug_on() && cu.MemGetInfo && cu.MemGetInfo(&f, &t) == 0)
        fprintf(stderr, "vram: %-28s free %.3f GB (%zu bytes)\n", stage, f / 1e9, f);
}

// RUNNER_DEBUG_VRAM: what the weight upload actually takes (under WDDM a
// device can lose more than the bytes uploaded). For the upload stage every
// cu.MemAlloc goes through va_alloc, which reads the driver's free figure
// around the call. Debug only: off, nothing is swapped or read.
static struct {
    bool on;
    CUresult (*real)(CUdeviceptr *, size_t);
    size_t free0;
    int n;
    uint64_t asked, taken, gap_max, gap_max_asked;
} g_va;

static CUresult va_alloc(CUdeviceptr *p, size_t n) {
    size_t f0 = 0, f1 = 0, t = 0;
    bool known = cu.MemGetInfo(&f0, &t) == 0;
    CUresult rc = g_va.real(p, n);
    if (rc == 0 && known && cu.MemGetInfo(&f1, &t) == 0) {
        uint64_t took = f0 > f1 ? (uint64_t)(f0 - f1) : 0;
        uint64_t gap = took > n ? took - n : 0;
        g_va.n++;
        g_va.asked += n;
        g_va.taken += took;
        if (gap > g_va.gap_max) { g_va.gap_max = gap; g_va.gap_max_asked = n; }
    }
    return rc;
}

static void upload_vram_begin(void) {
    size_t t = 0;
    memset(&g_va, 0, sizeof g_va);
    if (!vram_debug_on() || !cu.MemGetInfo || !cu.MemAlloc ||
        cu.MemGetInfo(&g_va.free0, &t) != 0)
        return;
    g_va.real = cu.MemAlloc;
    cu.MemAlloc = va_alloc;
    g_va.on = true;
}

static void upload_vram_end(void) {
    if (!g_va.on) return;
    cu.MemAlloc = g_va.real;
    g_va.on = false;
    size_t f1 = 0, t = 0;
    if (cu.MemGetInfo(&f1, &t) != 0) return;
    int64_t stage = (int64_t)g_va.free0 - (int64_t)f1;
    int64_t outside = stage - (int64_t)g_va.taken;
    fprintf(stderr, "vram: upload: %d allocations, %.3f GB asked, %.3f GB taken by "
                    "them; largest gap %.1f MB (on a %.1f MB allocation); the stage "
                    "took %.3f GB, %+.3f GB of it outside the allocations "
                    "(bytes: asked %llu, taken %llu, stage %lld)\n",
            g_va.n, g_va.asked / 1e9, g_va.taken / 1e9, g_va.gap_max / 1e6,
            g_va.gap_max_asked / 1e6, stage / 1e9, outside / 1e9,
            (unsigned long long)g_va.asked, (unsigned long long)g_va.taken,
            (long long)stage);
}


static uint64_t tensor_file_off(const model_t *m, const gguf_tensor *t) {
    return (uint64_t)((const uint8_t *)t->data - (const uint8_t *)m->gf.map);
}

// The NextN/MTP head's residual: one row of n_embd, or one per
// hyper-connection stream.
static int mtp_streams(const model_t *m) { return m->hyper_conn ? m->hc_count : 1; }


// Tensor-role placement cannot keep mmap offsets in one compact allocation
// (the skipped experts are holes): each retained tensor is a small binding,
// and matvecs resolve by GGUF file offset.
// Every copy of weight bytes from the file mapping goes through here in
// UPLOAD_CHUNK_BYTES pieces, so a slow source is reported while it runs, not
// taken for a hang (upload_report.h; tests/test_cuda_upload_report.py).
static CUresult htod_reported(gpu_weights *w, CUdeviceptr dst, const void *src, size_t len) {
    size_t done = 0;
    char line[192];
    while (done < len) {
        size_t n = upload_chunk(len, done);
        CUresult rc = cu.MemcpyHtoD(dst + done, (const uint8_t *)src + done, n);
        if (rc != 0) return rc;
        done += n;
        if (upload_report_step(&w->rep, n, plat_now(), line, sizeof line))
            fprintf(stderr, "gpu: %s\n", line);
    }
    return 0;
}

static bool binding_add(gpu_weights *w, const model_t *m, gguf_tensor *t) {
    if (!t) return true;
    uint64_t off = tensor_file_off(m, t);
    for (int i = 0; i < w->n_bindings; i++)
        if (w->bindings[i].file_off == off && w->bindings[i].nbytes >= t->nbytes)
            return true;
    if (w->n_bindings == w->cap_bindings) {
        int cap = w->cap_bindings ? w->cap_bindings * 2 : 64;
        gpu_weight_binding *nb = realloc(w->bindings, sizeof(*nb) * (size_t)cap);
        if (!nb) {
            fprintf(stderr, "gpu: CUDA binding-table growth failed while "
                    "adding tensor %s — using CPU\n", t->name);
            return false;
        }
        w->bindings = nb;
        w->cap_bindings = cap;
    }
    CUdeviceptr d = 0;
    CUresult rc = cu.MemAlloc(&d, t->nbytes);
    if (rc != 0) {
        fprintf(stderr, "gpu: CUDA allocation for tensor %s failed: %s — "
                "using CPU\n", t->name, cu_err(rc));
        return false;
    }
    rc = htod_reported(w, d, t->data, t->nbytes);
    if (rc != 0) {
        fprintf(stderr, "gpu: CUDA upload for tensor %s failed: %s — using "
                "CPU\n", t->name, cu_err(rc));
        cu.MemFree(d);
        return false;
    }
    w->bound_bytes += t->nbytes;
    if (getenv("RUNNER_DEBUG_VRAM") && atoi(getenv("RUNNER_DEBUG_VRAM")) >= 2)
        fprintf(stderr, "vram-bind %s %zu\n", t->name, (size_t)t->nbytes);
    w->bindings[w->n_bindings++] = (gpu_weight_binding){ off, t->nbytes, d };
    w->weights_len += t->nbytes;
    return true;
}

typedef struct { gpu_weights *w; const model_t *m; } binding_ctx;

// One binding over the file stretch [lo, hi) of the main mapping: every
// tensor inside it resolves to it (binding_find), one allocation for all.
static bool binding_add_range(uint64_t lo, uint64_t hi, void *ctx) {
    binding_ctx *c = ctx;
    gpu_weights *w = c->w;
    size_t len = (size_t)(hi - lo);
    if (w->n_bindings == w->cap_bindings) {
        int cap = w->cap_bindings ? w->cap_bindings * 2 : 64;
        gpu_weight_binding *nb = realloc(w->bindings, sizeof(*nb) * (size_t)cap);
        if (!nb) {
            fprintf(stderr, "gpu: CUDA binding-table growth failed — using CPU\n");
            return false;
        }
        w->bindings = nb;
        w->cap_bindings = cap;
    }
    CUdeviceptr d = 0;
    CUresult rc = cu.MemAlloc(&d, len);
    if (rc != 0) {
        fprintf(stderr, "gpu: CUDA allocation for a %.1f MB run of weights failed: %s — "
                "using CPU\n", len / 1e6, cu_err(rc));
        return false;
    }
    rc = htod_reported(c->w, d, (const uint8_t *)c->m->gf.map + lo, len);
    if (rc != 0) {
        fprintf(stderr, "gpu: CUDA upload of a weight run failed: %s — using CPU\n",
                cu_err(rc));
        cu.MemFree(d);
        return false;
    }
    w->bound_bytes += len;
    if (getenv("RUNNER_DEBUG_VRAM") && atoi(getenv("RUNNER_DEBUG_VRAM")) >= 2)
        fprintf(stderr, "vram-bind run at %llu %zu\n", (unsigned long long)lo, len);
    w->bindings[w->n_bindings++] = (gpu_weight_binding){ lo, len, d };
    w->weights_len += len;
    return true;
}


static bool binding_find(const gpu_weights *w, const model_t *m,
                         const gguf_tensor *t, CUdeviceptr *base,
                         uint64_t *relative_off) {
    uint64_t off = tensor_file_off(m, t);
    if (!w->bound) {
        // the image starts at img_off: the first device tensor (shared_plan_upload)
        if (off < w->img_off) return false;
        *base = w->weights;
        *relative_off = off - w->img_off;
        return *relative_off <= w->weights_len &&
               t->nbytes <= w->weights_len - (size_t)*relative_off;
    }
    for (int i = 0; i < w->n_bindings; i++) {
        const gpu_weight_binding *b = &w->bindings[i];
        if (off >= b->file_off && off - b->file_off <= b->nbytes &&
            t->nbytes <= b->nbytes - (size_t)(off - b->file_off)) {
            *base = b->device;
            *relative_off = off - b->file_off;
            return true;
        }
    }
    return false;
}


// shared_build()'s split plan, carried between its stages.
typedef struct {
    size_t vram_budget;   // what the upload may spend
    size_t fixed;         // what it spends whatever the split
    size_t headroom;      // the part of `fixed` that is headroom, once
    size_t instances;     // slots that will share it (m->gpu_instances)
    bool mtp_dev;         // a NextN/MTP block rides along
    int G;                // leading layers on the device
    bool full;            // every layer, the output projection too
    size_t used;          // what the split spends of vram_budget
    // R3.82.6 PR-B: route flags & table-derived instance shape (no apart-charge)
    bool tc2_on, i8_on, q8x_on, kvg_on, twin_on, shexp_on, replay_on, eager;
    uint64_t replay_cells;
    uint64_t inst_c0, batch_charge;
    uint64_t ple4_weights;
    model_gpu_inst_shape shape_min;   // chosen split's shape at GPU_WINDOW_MIN
    qsa_kv_plan qsa_plan;             // unified QSA K/V placement (model_qsa_kv_plan)
    bool qsa_all_attn;                // every attention layer, including a bound predictor, is QSA
} shared_plan;

// The file identity and the model facts a later match compares against,
// with the entry's own copies of the rope tables.
static bool shared_record_identity(gpu_weights *w, model_t *m, uint64_t fsize,
                                   uint64_t fino, int64_t fmtime) {
    if (m->path) {
        size_t n = strlen(m->path) + 1;
        w->path = malloc(n);
        if (!w->path) {
            fprintf(stderr, "gpu: CUDA shared-weight path allocation failed — "
                    "using CPU\n");
            return false;
        }
        memcpy(w->path, m->path, n);
    }
    w->fsize = fsize; w->fino = fino; w->fmtime = fmtime;
    w->n_maps = gguf_map_count(&m->gf); w->mapped_size = gguf_mapped_size(&m->gf);
    w->n_layer = m->n_layer; w->n_embd = m->n_embd; w->n_head = m->n_head;
    w->n_head_kv = m->n_head_kv; w->head_dim = m->head_dim; w->n_ff = m->n_ff;
    w->n_vocab = m->n_vocab; w->n_ctx = m->n_ctx;
    w->cpu_moe = m->cpu_moe;
    w->cpu_moe_layers = m->cpu_moe_layers;
    w->mtp = m->mtp_ready;
    w->qsa_paged_req = model_qsa_paged_env();
    w->rope_dim = m->rope_dim; w->rope_dim_local = m->rope_dim_local;
    w->kv_q8 = kv_identity(m); w->v_rmsnorm = (int)m->v_rmsnorm;
    w->rope_base = m->rope_base; w->rope_mscale = m->rope_mscale;
    {   // own copies of the rope tables so a later match can compare against
        // them without reaching into a model_t that may since have been freed
        size_t nb = sizeof(float) * (size_t)(m->rope_dim / 2);
        w->rope_inv_freq = malloc(nb);
        if (!w->rope_inv_freq) {
            fprintf(stderr, "gpu: CUDA shared rope-table allocation failed — "
                    "using CPU\n");
            return false;
        }
        memcpy(w->rope_inv_freq, rope_short_table(m), nb);
        if (rope_two_sets(m)) {
            w->rope_freq_long = malloc(nb);
            if (!w->rope_freq_long) {
                fprintf(stderr, "gpu: CUDA shared long-factor rope-table allocation failed; "
                        "using CPU\n");
                return false;
            }
            memcpy(w->rope_freq_long, m->rope_freq_long, nb);
        }
        if (m->rope_inv_freq_local) {
            size_t lb = sizeof(float) * (size_t)(m->rope_dim_local / 2);
            w->rope_inv_freq_local = malloc(lb);
            if (!w->rope_inv_freq_local) {
                fprintf(stderr, "gpu: CUDA shared local-rope-table allocation "
                        "failed — using CPU\n");
                return false;
            }
            memcpy(w->rope_inv_freq_local, rope_short_local(m), lb);
        }
    }
    return true;
}

static bool shared_open_context(gpu_weights *w) {
    CK(cu.DeviceGet(&w->dev, 0));
    CK(cu.PrimaryCtxRetain(&w->ctx, w->dev));
    CK(cu.CtxSetCurrent(w->ctx));
    return true;
fail:
    return false;
}

static bool sm80_module_wanted(const gpu_weights *w);
static bool tc2_forced(void);

// R3.82.6 PR-B: build the candidate instance shape for G leading device layers
// at window `win` from the one pure builder model_gpu_base_shape().
static void cuda_plan_shape_at(const model_t *m, const shared_plan *P, int G, int win,
                               bool limb, bool mtp, model_gpu_inst_shape *S) {
    int n_kv = G + (mtp ? 1 : 0);
    bool qsa_paged = P->qsa_plan.live && P->qsa_plan.mode == QSA_KV_PAGED;
    uint64_t k_bytes = 0, v_bytes = 0;
    if (qsa_paged) {
        for (int l = 0; l < n_kv; l++) {
            if (model_kv_owner(m, l) != l) continue;
            if (model_qsa_indexed_layer(m, l, mtp)) continue;
            size_t rows = (size_t)(model_kv_is_ring(m, l) ? m->kv_ring : m->n_ctx);
            k_bytes += (uint64_t)(rows * model_k_row_bytes(m, l));
            v_bytes += (uint64_t)(rows * model_v_row_bytes_own(m, l));
        }
    } else {
        k_bytes = model_k_boundary_bytes(m, n_kv);
        v_bytes = model_v_boundary_bytes(m, n_kv);
    }
    uint64_t kvg_row = 0;
    bool kvg = P->kvg_on && !qsa_paged && G >= 1;
    if (kvg) {
        for (int l = 0; l < G; l++)
            kvg_row += model_k_row_bytes(m, l) + model_v_row_bytes_own(m, l);
    }
    model_gpu_base_shape(m, (uint64_t)model_rec_count(m), (uint64_t)win,
                         (uint64_t)m->n_ctx, (uint64_t)m->n_batch,
                         mtp, mtp && m->qwen35 && cu.MemcpyDtoDAsync != NULL,
                         P->shexp_on, P->tc2_on, P->i8_on, P->q8x_on,
                         kvg, P->twin_on, limb, m->moe_hot_n != NULL,
                         P->replay_on, P->replay_cells,
                         k_bytes, v_bytes, (uint64_t)G, kvg_row,
                         P->qsa_plan.live ? &P->qsa_plan : NULL, S);
}

// The device budget this upload may spend, and what it spends whatever the
// split: headroom, layer tables, the gate batch (--parallel > 1), and each
// instance's non-KV buffers at GPU_WINDOW_MIN (from model_gpu_inst_rows + driver
// allowance). Per-layer KV, KV gather, limb and MTP are charged by the split
// being judged in shared_plan_split.
static bool shared_plan_budget(gpu_weights *w, model_t *m, shared_plan *P) {
    size_t vram_free = 0, vram_total = 0;
    CK(cu.MemGetInfo(&vram_free, &vram_total));
    vram_probe("plan (budget source)");
    size_t vram_budget = vram_free;
    if (cu_dev_integrated(w->dev)) {
        vram_budget = (size_t)gpu_plan_unified_cap(vram_budget,
                                                   plat_ram_available_bytes());
        fprintf(stderr, "gpu: unified memory — CPU and GPU share one "
                "pool; offload budget capped at available RAM "
                "(%.1f GiB)\n", (double)vram_budget / (1u << 30));
    }
    uint64_t os_budget = 0, os_usage = 0;
    bool os_known = cu_os_budget(w->dev, &os_budget, &os_usage);
    model_gpu_budget_info bi;
    vram_budget = (size_t)model_gpu_budget_plan(vram_budget, vram_total, os_known,
                                                os_budget, os_usage,
                                                m->reserve_vram_pct, 0, &bi);
    uint64_t headroom = bi.headroom;
    if (os_known)
        fprintf(stderr, "gpu: OS video memory budget %.2f GB for this "
                        "process, %.2f GB in use; offload budget %.2f GB, "
                        "headroom %.2f GB\n", os_budget / 1e9,
                os_usage / 1e9, vram_budget / 1e9, headroom / 1e9);
    else
        fprintf(stderr, "gpu: no OS video memory budget published for "
                        "this device; offload budget %.2f GB from the "
                        "driver's free view, headroom %.2f GB\n",
                vram_budget / 1e9, headroom / 1e9);
    P->instances = m->gpu_instances > 1 ? (size_t)m->gpu_instances : 1;
    P->tc2_on = tc2_forced() || sm80_module_wanted(w);
    P->i8_on  = gpu_i8_on();
    P->q8x_on = gpu_q8x_on();
    P->kvg_on = gpu_kv_gather_on();
    int eager_f = g_moe_eager_force;
    P->eager = eager_f >= 0 ? (eager_f != 0) : (getenv("RUNNER_MOE_EAGER") != NULL);
    P->twin_on = m->n_expert > 0 && !P->eager &&
                 (moe_fused_eligible(m) || moe_q2_slots_eligible(m)) &&
                 model_moe_twin_eligible_plan(m, false);
    P->shexp_on = m->n_ff_shexp > 0 &&
                  (moe_any_on_device(m) || (m->cpu_moe && m->cpu_moe_layers == CPU_MOE_AUTO));
    P->replay_on = false;
    P->replay_cells = 0;
    if (m->n_expert > 0 && model_moe_replay_on()) {
        int np = 0;
        int *tab = model_moe_replay_table(m->n_layer, m->n_expert_used, &np);
        if (tab) {
            P->replay_on = true;
            P->replay_cells = (uint64_t)np * (uint64_t)m->n_layer * (uint64_t)m->n_expert_used;
            free(tab);
        }
    }
    bool limb_partial = (moe_limb_request() == 1) && !P->eager && model_moe_limb_scope_ok(m);
    // R22.16 PR 4: unified QSA K/V placement (the same model_qsa_kv_plan that
    // --info fit calls). Decides resident vs paged once from the budget, then
    // feeds model_gpu_base_shape so g->att compaction and staging rows ride
    // directly through model_gpu_inst_rows.
    bool qsa_all_attn = false;
    qsa_kv_plan qp = {0};
    if (m->qsa && m->qsa_kraw) {
        uint64_t qsa_flat_one = 0, max_kr = 0, max_vr = 0, ns = 0;
        qsa_all_attn = true;
        for (int l = 0; l < m->n_layer + (m->mtp_ready ? 1 : 0); l++) {
            const layer_t *ly = &m->layers[l];
            size_t kr = model_k_row_bytes(m, l), vr = model_v_row_bytes_own(m, l);
            if (model_qsa_indexed_layer(m, l, m->mtp_ready)) {
                ns++;
                qsa_flat_one += (uint64_t)(kr + vr) * (uint64_t)m->n_ctx;
                if (kr > max_kr) max_kr = kr;
                if (vr > max_vr) max_vr = vr;
            } else if (!ly->recurrent && !ly->skip_mixer &&
                       !(m->l_no_attn && l < m->n_layer && m->l_no_attn[l]) && (kr > 0 || vr > 0)) {
                qsa_all_attn = false;
            }
        }
        qp = model_qsa_kv_plan(ns, (uint64_t)m->n_ctx,
                               (uint64_t)m->n_batch, (uint64_t)m->n_head,
                               (uint64_t)m->qsa_ratio, (uint64_t)m->qsa_budget,
                               (uint64_t)m->qwen4_index_heads, (uint64_t)m->qwen4_index_dim,
                               max_kr, max_vr, qsa_flat_one, (uint64_t)vram_budget,
                               (uint64_t)P->instances);
        qp.all_attn = qsa_all_attn;
    }
    P->qsa_plan = qp;
    P->qsa_all_attn = qsa_all_attn;
    w->qsa_plan = qp;
    w->qsa_all_attn = qsa_all_attn;
    model_gpu_inst_shape S0;
    cuda_plan_shape_at(m, P, 0, GPU_WINDOW_MIN, limb_partial, false, &S0);
    P->inst_c0 = model_gpu_inst_charge(&S0, NULL, NULL);
    P->batch_charge = P->instances > 1
                    ? model_gpu_batch_charge(MVB, (uint64_t)m->n_vocab, NULL, NULL) : 0;

    size_t fixed = (size_t)headroom;
    fixed += (size_t)P->inst_c0 * P->instances + (size_t)P->batch_charge;
    if (m->ad->id == ARCH_QWEN4EXP) fixed += (size_t)model_cuda_qwen4_head_tables(m);
    for (int l = 0; l < m->n_layer + (m->mtp_ready ? 1 : 0); l++) {
        bool host = moe_on_host(m, l) && m->cpu_moe_layers != CPU_MOE_AUTO;
        gpu_layer_charge c = model_cuda_layer_charge(&m->gf, l, host);
        if (c.tables > SIZE_MAX - fixed) { fprintf(stderr, "gpu: layer table charge overflow\n"); goto fail; }
        fixed += (size_t)c.tables;
    }
    if (moe_any_on_device(m)) fixed += sizeof(float) * (size_t)m->n_expert;
    fixed += moe_hot_bytes(m);
    P->vram_budget = vram_budget;
    P->fixed = fixed;
    P->headroom = (size_t)headroom;
    P->mtp_dev = m->mtp_ready;
    return true;
fail:
    return false;
}

static size_t plan_mtp_weights(model_t *m, const shared_plan *P) {
    if (!P->mtp_dev) return 0;
    if (m->ad->id == ARCH_QWEN4EXP)
        return (size_t)model_cuda_qwen4_mtp_bytes(m, moe_on_host(m, m->n_layer), m->cpu_moe);
    size_t mw = layer_weight_bytes(m, m->n_layer, moe_on_host(m, m->n_layer), m->cpu_moe);
    if (m->mtp_eh_proj) mw += m->mtp_eh_proj->nbytes;
    if (m->mtp_head && m->mtp_head != m->output) mw += m->mtp_head->nbytes;
    if (m->mtp_hc_head_down) mw += m->mtp_hc_head_down->nbytes;
    if (m->mtp_hc_head_up) mw += m->mtp_hc_head_up->nbytes;
    return mw;
}

static size_t plan_output_weights(const model_t *m) {
    return m->ad->id == ARCH_QWEN4EXP
         ? (size_t)model_cuda_qwen4_output_bytes(m, m->cpu_moe) : m->output->nbytes;
}

// What a full split adds to the plan beyond the partial prefix at G = n_layer:
// the output head, any bound MTP block's weights, and the instance delta for
// limb (when full offload takes it) + MTP buffers/KV rows.
static size_t plan_full_extra(model_t *m, const shared_plan *P, uint64_t c_nl_partial) {
    size_t extra = plan_output_weights(m) + plan_mtp_weights(m, P);
    bool limb_full = !P->eager && moe_limb_plan_takes(m, m->n_layer);
    model_gpu_inst_shape Sfull;
    cuda_plan_shape_at(m, P, m->n_layer, GPU_WINDOW_MIN, limb_full, P->mtp_dev, &Sfull);
    uint64_t c_full = model_gpu_inst_charge(&Sfull, NULL, NULL);
    if (c_full > c_nl_partial) extra += (size_t)((c_full - c_nl_partial) * P->instances);
    return extra;
}

static uint64_t plan_runs_bytes(model_t *m, int G, int *runs_out);
// How many leading layers go on the device, and which expert banks: the
// gpu_plan_* decisions on this device's measured costs.
static bool shared_plan_split(gpu_weights *w, model_t *m, shared_plan *P) {
    size_t vram_budget = P->vram_budget;
    size_t fixed = P->fixed;
    if (m->cpu_moe && m->cpu_moe_layers == CPU_MOE_AUTO) model_moe_place_host(m, -1);
    uint64_t *cost = calloc((size_t)m->n_layer, sizeof(uint64_t));
    uint64_t *bank = calloc((size_t)m->n_layer, sizeof(uint64_t));
    uint64_t *c_inst = calloc((size_t)(m->n_layer + 1), sizeof(uint64_t));
    bool *is_moe = calloc((size_t)m->n_layer, sizeof(bool));
    if (!cost || !bank || !c_inst || !is_moe) {
        free(cost); free(bank); free(c_inst); free(is_moe);
        fprintf(stderr, "gpu: CUDA split plan allocation failed — using CPU\n");
        return false;
    }
    bool limb_partial = (moe_limb_request() == 1) && !P->eager && model_moe_limb_scope_ok(m);
    c_inst[0] = P->inst_c0;
    for (int l = 0; l < m->n_layer; l++) {
        layer_t *ly = &m->layers[l];
        size_t wb = layer_weight_bytes(m, l, moe_on_host(m, l), m->cpu_moe);
        model_gpu_inst_shape Sl;
        cuda_plan_shape_at(m, P, l + 1, GPU_WINDOW_MIN, limb_partial, false, &Sl);
        c_inst[l + 1] = model_gpu_inst_charge(&Sl, NULL, NULL);
        uint64_t idelta = c_inst[l + 1] > c_inst[l] ? c_inst[l + 1] - c_inst[l] : 0;
        cost[l] = wb + idelta * P->instances;
        is_moe[l] = ly->is_moe && moe_bank_device_ok(m, l);
        bank[l] = ly->is_moe ? expert_plan_bytes(ly, ly->n_expert, true) : 0;
    }
    uint64_t used = fixed;
    int G = gpu_plan_prefix(cost, m->n_layer, 0, vram_budget, &used);
    if (m->cpu_moe && m->cpu_moe_layers == CPU_MOE_AUTO) {
        size_t owed = G == m->n_layer ? plan_full_extra(m, P, c_inst[m->n_layer]) : 0;
        int placed = gpu_plan_expert_banks(is_moe, bank, G, owed, vram_budget,
                                           &used, m->moe_host, m->moe_auto_trim,
                                           m->moe_auto_placed);
        if (m->moe_auto_trim == 0) {
            uint64_t kvsum = (c_inst[G] > c_inst[0] ? c_inst[G] - c_inst[0] : 0) * P->instances;
            uint64_t greedy_w = used > fixed + kvsum ? used - fixed - kvsum : 0;
            int runs = 0;
            uint64_t exact_w = plan_runs_bytes(m, G, &runs);
            if (exact_w && exact_w < greedy_w) {
                used = used - greedy_w + exact_w;
                for (int l = 0; l < G; l++) {
                    if (!is_moe[l] || !m->moe_host[l]) continue;
                    m->moe_host[l] = false;
                    int r2 = 0;
                    uint64_t w2 = plan_runs_bytes(m, G, &r2);
                    uint64_t u2 = used - exact_w + w2;
                    size_t owed2 = G == m->n_layer ? plan_full_extra(m, P, c_inst[m->n_layer]) : 0;
                    if (!w2 || u2 > vram_budget || owed2 > vram_budget - u2) {
                        m->moe_host[l] = true;
                        break;
                    }
                    used = u2; exact_w = w2; runs = r2; owed = owed2; placed++;
                }
            }
            if (vram_debug_on())
                fprintf(stderr, "vram-plan: headroom+instance %.3f GB, kv %.3f GB, weights %.3f GB "
                                "greedy, %.3f GB by %d runs, banks %d, head owed %.3f GB, used %.3f GB "
                                "(bytes: weights %llu by runs, head %llu)\n",
                        fixed / 1e9, kvsum / 1e9, greedy_w / 1e9, exact_w / 1e9, runs, placed,
                        owed / 1e9, used / 1e9, (unsigned long long)exact_w, (unsigned long long)owed);
            m->moe_auto_placed = placed;
        }
    }
    free(bank); free(is_moe);
    bool gave_back = false;
    size_t fextra = plan_full_extra(m, P, c_inst[m->n_layer]);
    bool full = gpu_plan_full_split(&G, m->n_layer, &used, cost, fextra,
                                    vram_budget, &gave_back);
    if (gave_back) {
        fprintf(stderr, "gpu: output weights do not fit alongside the "
                        "layer split — running the last layer on the CPU "
                        "so the boundary is consistent\n");
    }
    int natural_G = G;
    if (m->gpu_layers_override > 0) {
        G = m->gpu_layers_override;
        if (G > m->n_layer) G = m->n_layer;
        full = (G == m->n_layer);
        for (int l = natural_G; l < G; l++) used += cost[l];
        if (G > natural_G)
            fprintf(stderr, "gpu: --gpu-layers %d places %d layers past the %d the "
                            "offload budget holds (%.2f GB); the excess may fail to "
                            "allocate or be paged to system memory, which runs far "
                            "slower. Omit --gpu-layers to use the fitted split.\n",
                    m->gpu_layers_override, G - natural_G, natural_G,
                    (double)vram_budget / 1e9);
    }
    free(cost);
    if (m->cpu_moe && m->gpu_layers_override > 0 && G < natural_G)
        fprintf(stderr,
                "gpu: --gpu-layers %d caps the attention split below the "
                "%d layers that fit; under --cpu-moe that mostly moves "
                "attention to the CPU without freeing useful VRAM. Prefer "
                "--cpu-moe N (or auto) to spend the headroom on expert "
                "banks.\n", G, natural_G);
    if (m->cpu_moe && m->cpu_moe_layers == CPU_MOE_ALL) {
        size_t would_use = used;
        int would_place = 0, moe_layers = 0;
        for (int l = 0; l < G; l++) {
            if (!m->layers[l].is_moe) continue;
            moe_layers++;
            if (!moe_bank_device_ok(m, l)) continue;
            size_t eb = model_layer_expert_bytes(&m->layers[l], m->layers[l].n_expert);
            if (would_use + eb > vram_budget) continue;
            would_use += eb;
            would_place++;
        }
        if (would_place > 0)
            fprintf(stderr,
                    "gpu: %.2f GB of the budget is unused — `--cpu-moe "
                    "auto` would keep %d of %d expert layers on the GPU.\n",
                    (vram_budget - used) / 1e9, would_place, moe_layers);
    }
    if (G == 0) {
        free(c_inst);
        fprintf(stderr,
                "gpu: not even one layer fits %.1f GB %s VRAM — using CPU\n",
                vram_budget / 1e9, m->reserve_vram_pct > 0 ? "reserved" : "free");
        return false;
    }
    int moe_dev = 0, moe_tot = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (!m->layers[l].is_moe) continue;
        moe_tot++;
        if (!moe_on_host(m, l)) moe_dev++;
    }
    uint64_t final_used = used + (full ? fextra : 0);
    // Re-evaluate final route flags for the chosen split G (e.g. CPU_MOE_AUTO
    // may have placed or withheld banks, and limb depends on G).
    P->shexp_on = m->n_ff_shexp > 0 && moe_any_on_device(m);
    P->twin_on = m->n_expert > 0 && !P->eager &&
                 (moe_fused_eligible(m) || moe_q2_slots_eligible(m)) &&
                 model_moe_twin_eligible_plan(m, false);
    bool limb_chosen = !P->eager && moe_limb_plan_takes(m, full ? m->n_layer : G);
    cuda_plan_shape_at(m, P, full ? m->n_layer : G, GPU_WINDOW_MIN,
                       limb_chosen, full && P->mtp_dev, &P->shape_min);
    if (full && final_used < vram_budget)
        final_used += model_gpu_ple4_fit(m, &P->shape_min, P->instances,
                                         vram_budget - final_used, &P->ple4_weights);
    if (full && !P->eager && !P->shape_min.twin &&
        (moe_fused_eligible(m) || moe_q2_slots_eligible(m)) && final_used <= vram_budget) {
        final_used += model_gpu_qwen4_twin_fit(m, &P->shape_min, P->instances, vram_budget - final_used);
        w->qwen4_twin_default = P->shape_min.twin;
    }
    free(c_inst);
    fprintf(stderr, "gpu-split: budget=%.2fGB fixed=%.2fGB G=%d/%d full=%d used=%.2fGB\n",
            vram_budget/1e9, fixed/1e9, G, m->n_layer, (int)full, final_used/1e9);
    if (getenv("RUNNER_DEBUG_VRAM"))
        fprintf(stderr, "gpu-split: (bytes: fixed %zu, headroom %zu)\n", fixed, P->headroom);
    if (getenv("RUNNER_DEBUG_VRAM")) {
        size_t wsum = full ? plan_output_weights(m) + plan_mtp_weights(m, P) + P->ple4_weights : 0;
        for (int l = 0; l < G; l++)
            wsum += layer_weight_bytes(m, l, moe_on_host(m, l), m->cpu_moe);
        fprintf(stderr, "gpu-split: (bytes: used %llu, weights %zu, layers %d)\n",
                (unsigned long long)final_used, wsum, G);
        model_gpu_shape_print("gpu-split", &P->shape_min);
    }
    if (P->instances > 1)
        fprintf(stderr, "gpu-split: planned for %zu slots sharing the weights, "
                "each with its own KV cache and scratch (gate batch %.2f MB)\n",
                P->instances, P->batch_charge / 1e6);
    if (m->cpu_moe && moe_tot)
        fprintf(stderr, "gpu-split: experts %d/%d layers on GPU, %d on host%s\n",
                moe_dev, moe_tot, moe_tot - moe_dev,
                m->cpu_moe_layers == CPU_MOE_AUTO ? " (auto fit)" : "");
    w->gpu_layers = full ? m->n_layer : G;
    P->G = G;
    P->full = full;
    P->used = (size_t)final_used;
    return true;
}

// One contiguous prefix of the file, or one binding per tensor.
// Every tensor the device reads through its weights for a split of G leading
// layers (on a full split also the head, the hyper-connection head and the
// NextN/MTP block). Nothing else is read there: norms, biases, rope factors
// and scales are their own buffers, the token embedding is staged from the
// host, and the per-layer embedding table runs there.
static bool device_tensors_each(model_t *m, int G, bool full, bool mtp_dev,
                                bool (*fn)(gguf_tensor *, void *), void *ctx) {
    for (int l = 0; l < G; l++) {
        layer_t *ly = &m->layers[l];
        gguf_tensor *mix[LAYER_MIXER_MAX];
        int nmix = layer_mixer_tensors(ly, mix);
        for (int i = 0; i < nmix; i++)
            if (!fn(mix[i], ctx)) return false;
        // A dense FFN, and under a partial expert offload a device-
        // resident bank, upload as ordinary bindings, so the same
        // offset-resolved matvec path serves them; a host bank stays home.
        if (!(ly->is_moe && moe_on_host(m, l)) &&
            !layer_ffn_tensors_each(ly, ly->n_expert, fn, ctx))
            return false;
    }
    if (!full) return true;
    gguf_tensor *head[] = { m->output, m->hyper_conn ? m->hc_head_down : NULL,
                            m->hyper_conn ? m->hc_head_up : NULL };
    for (size_t i = 0; i < sizeof head / sizeof *head; i++)
        if (head[i] && !fn(head[i], ctx)) return false;
    if (!mtp_dev) return true;
    layer_t *ly = &m->layers[m->n_layer];
    gguf_tensor *mt[] = { ly->wq, ly->wk, ly->wv, ly->wo, ly->idx_wq, ly->idx_wk,
                          ly->hc_attn_down, ly->hc_attn_up,
                          ly->hc_attn_inject, ly->hc_ffn_down, ly->hc_ffn_up,
                          ly->hc_ffn_inject, m->mtp_eh_proj, m->mtp_hc_head_down,
                          m->mtp_hc_head_up, ly->wqkv, ly->wq_gate, m->mtp_head };
    for (size_t i = 0; i < sizeof mt / sizeof *mt; i++)
        if (mt[i] && !fn(mt[i], ctx)) return false;
    if (!ly->is_moe) {
        gguf_tensor *d[] = { ly->w_gate, ly->w_up, ly->w_down };
        for (int i = 0; i < 3; i++)
            if (d[i] && !fn(d[i], ctx)) return false;
    } else if (!moe_on_host(m, m->n_layer)) {
        gguf_tensor *e[] = { ly->ffn_gate_inp, ly->ffn_gate_exps, ly->ffn_up_exps,
                             ly->ffn_down_exps, ly->w_gate_shexp, ly->w_up_shexp,
                             ly->w_down_shexp, ly->ffn_gate_inp_shexp };
        for (size_t i = 0; i < sizeof e / sizeof *e; i++)
            if (e[i] && !fn(e[i], ctx)) return false;
    } else {
        if ((ly->ffn_gate_inp && !fn(ly->ffn_gate_inp, ctx)) ||
            (ly->ffn_gate_inp_shexp && !fn(ly->ffn_gate_inp_shexp, ctx)))
            return false;
    }
    return true;
}

// The device tensors, collected (device_tensors_each), and their runs in the
// main mapping: tensors that lie together in the file, gaps of up to
// GPU_PLAN_GRAN (the allocator's granularity, so a separate allocation would
// waste as much) riding along. A tensor in another mapping (a split GGUF's
// other part, an --mtp-file head) has no place in a run.
typedef struct {
    const model_t *m;
    gguf_tensor **t;
    int n, cap;
    bool oom;
} tensor_list;

static bool list_add(gguf_tensor *t, void *ctx) {
    tensor_list *L = ctx;
    if (L->n == L->cap) {
        int cap = L->cap ? 2 * L->cap : 256;
        gguf_tensor **nt = realloc(L->t, sizeof(*nt) * (size_t)cap);
        if (!nt) { L->oom = true; return false; }
        L->t = nt;
        L->cap = cap;
    }
    L->t[L->n++] = t;
    return true;
}

static bool in_main_map(const model_t *m, const gguf_tensor *t) {
    const uint8_t *b = (const uint8_t *)m->gf.map, *d = (const uint8_t *)t->data;
    return d >= b && d < b + m->gf.map_size;
}

static int cmp_tensor_data(const void *a, const void *b) {
    const uint8_t *x = (const uint8_t *)(*(gguf_tensor *const *)a)->data;
    const uint8_t *y = (const uint8_t *)(*(gguf_tensor *const *)b)->data;
    return x < y ? -1 : x > y;
}

// The main-mapping tensors of L sorted by file offset (the others moved to
// the end and counted in *n_out), then fn on each of their runs [lo, hi)
// (gpu_plan_runs). Returns the number of runs, or -1 when fn refused one or
// the scratch could not be had.
static int tensor_runs(const model_t *m, tensor_list *L, int *n_out,
                       bool (*fn)(uint64_t lo, uint64_t hi, void *), void *ctx) {
    int k = 0;
    for (int i = 0; i < L->n; i++)
        if (in_main_map(m, L->t[i])) { gguf_tensor *t = L->t[i]; L->t[i] = L->t[k]; L->t[k++] = t; }
    *n_out = L->n - k;
    qsort(L->t, (size_t)k, sizeof *L->t, cmp_tensor_data);
    uint64_t *buf = malloc(sizeof(uint64_t) * 4 * (size_t)(k ? k : 1));
    if (!buf) return -1;
    uint64_t *off = buf, *len = buf + k, *lo = buf + 2 * k, *hi = buf + 3 * k;
    for (int i = 0; i < k; i++) { off[i] = tensor_file_off(m, L->t[i]); len[i] = L->t[i]->nbytes; }
    int runs = gpu_plan_runs(off, len, k, GPU_PLAN_GRAN, lo, hi);
    for (int r = 0; r < runs; r++)
        if (fn && !fn(lo[r], hi[r], ctx)) { free(buf); return -1; }
    free(buf);
    return runs;
}

// The device bytes of the weights for the first G layers as the upload will
// allocate them (R4.26.18): their tensors' runs (tensor_runs), each one
// binding rounded up to the driver's granularity, and a tensor outside the
// main mapping a binding of its own. The head is not included: a full split
// owes it separately (plan_full_extra). 0 when the list cannot be built.
static bool runs_round_add(uint64_t lo, uint64_t hi, void *ctx) {
    *(uint64_t *)ctx += gpu_plan_binding_bytes(hi - lo, true);
    return true;
}
static uint64_t plan_runs_bytes(model_t *m, int G, int *runs_out) {
    tensor_list L = { m, NULL, 0, 0, false };
    device_tensors_each(m, G, false, false, list_add, &L);
    uint64_t total = 0;
    int outside = 0;
    int runs = L.oom ? -1 : tensor_runs(m, &L, &outside, runs_round_add, &total);
    if (runs >= 0)
        for (int i = L.n - outside; i < L.n; i++)
            total += gpu_plan_binding_bytes(L.t[i]->nbytes, true);
    free(L.t);
    if (runs_out) *runs_out = runs < 0 ? 0 : runs + outside;
    return runs < 0 ? 0 : total;
}
typedef struct { uint64_t lo, hi; } span_ctx;
static bool span_take(uint64_t lo, uint64_t hi, void *ctx) {
    span_ctx *c = ctx;
    c->lo = lo; c->hi = hi;
    return true;
}

static void shared_plan_upload(gpu_weights *w, model_t *m, const shared_plan *P) {
    int G = P->G;
    bool full = P->full;
    bool mtp_dev = P->mtp_dev;
    // The image: one contiguous stretch of the file, from the first tensor the
    // device reads to the end of the last (device_tensors_each), so offsets
    // inside it stay valid relative to img_off. Where the device tensors do not
    // lie together in the file they upload as runs (shared_upload_weights).
    tensor_list L = { m, NULL, 0, 0, false };
    device_tensors_each(m, G, full, mtp_dev, list_add, &L);
    int outside = 0;
    span_ctx sp = { 0, 0 };
    int runs = L.oom ? -1 : tensor_runs(m, &L, &outside, span_take, &sp);
    free(L.t);
    bool one = runs == 1 && outside == 0;
    if (!one && !m->cpu_moe && runs > 1)
        fprintf(stderr, "gpu: the device's tensors (%d layers%s) lie in %d stretches of "
                        "the file; uploading them as runs\n", G, full ? " and the head" : "", runs);
    w->bound = m->cpu_moe || !one;
    w->weights_len = w->bound ? 0 : (size_t)(sp.hi - sp.lo);
    w->img_off = w->bound ? 0 : (size_t)sp.lo;
}

// The embedded PTX module and every kernel the encoders launch.
static bool gpu_sm80_on(void);
static bool gpu_tc2_on(void);
static bool tc2_forced(void);
static bool tc2_can_run(const gpu_t *g);
// The compute_80 module loads on a compute capability 8.0+ device unless TC2
// is off or RUNNER_CUDA_SM80=0. The window's charge for TC2's activations
// (shared_build) asks the same question before the load.
static bool sm80_module_wanted(const gpu_weights *w) {
    int ccmaj = 0;
    return gpu_tc2_on() && gpu_sm80_on() && cu.DeviceGetAttribute &&
           cu.DeviceGetAttribute(&ccmaj, CU_DEV_ATTR_CC_MAJOR, w->dev) == 0 && ccmaj >= 8;
}
// R10.29 / R6.130: cuModuleLoadDataEx can block for seconds (a first PTX JIT compile on a new
// card or driver, or a slow cached load under heavy host contention), leaving the process silent.
// Because the driver exposes no progress callback while the call is in flight, a 2 s timer only
// measures elapsed wait time and must not claim a compile occurred: say only what is observed,
// once per process. A fast load ends before 2 s and says nothing. stdout and receipts are untouched.
static atomic_bool g_mod_slow_noted;
// R6.90: a device that is up and a kernel module that does not load. The
// driver's JIT rejects the embedded PTX whole when one kernel in it uses a
// feature above the header's pinned .version (scripts/embed-ptx.py; nvcc 13's
// `.pragma "used_bytes_mask"` needs ISA 8.3), and every caller falls back (to
// the CPU, or forced TC2 to its compute_75 kernels) saying only the CUDA
// error, or nothing (gpu_train_init). A gate that then found no engaged
// device skipped, so a module that never loaded read as "no device". The
// first failure is kept with the driver's log for gpu_module_failure (the
// gates FAIL on it: tests/gate_gpu.h) and each one is printed on stderr;
// under RUNNER_REQUIRE_GRAPH_CAPTURE=1, the CUDA gates' no-fallback switch,
// it ends the process. The log comes from the load itself (module_load_noted
// asks for it when the driver has cuModuleLoadDataEx): no second JIT.
// A device below an image's minimum compute capability is not this: it is no
// usable device, checked before the load (module_cc_ok), and records nothing.
static pthread_mutex_t g_mod_fail_mu = PTHREAD_MUTEX_INITIALIZER;
static char g_mod_fail[2048];
static void module_load_failed(const char *name, CUresult r, char *log) {
    for (size_t n = strlen(log); n && (log[n - 1] == '\n' || log[n - 1] == '\r'); n--)
        log[n - 1] = 0;
    char msg[sizeof(g_mod_fail)];
    snprintf(msg, sizeof msg, "the kernel module %s did not load (%s)%s%s", name, cu_err(r),
             *log ? "; the driver's JIT log:\n" : "; the driver gave no JIT log", log);
    pthread_mutex_lock(&g_mod_fail_mu);
    if (!g_mod_fail[0]) memcpy(g_mod_fail, msg, sizeof msg);
    pthread_mutex_unlock(&g_mod_fail_mu);
    fprintf(stderr, "gpu: %s\n", msg);
    if (graph_capture_required()) {
        fprintf(stderr, "error: RUNNER_REQUIRE_GRAPH_CAPTURE=1: a device that is up and a "
                "kernel module that does not load is a failure here, not a fallback\n");
        exit(3);
    }
}
const char *gpu_module_failure(void) {
    pthread_mutex_lock(&g_mod_fail_mu);
    const char *s = g_mod_fail[0] ? g_mod_fail : NULL;
    pthread_mutex_unlock(&g_mod_fail_mu);
    return s;
}
// R6.90 (review P2): whether dev can run an image built for compute
// need_major.need_minor. Below it the driver cannot JIT the image, so that is
// no usable device: one line on stderr (once a process), no module failure
// recorded, the caller falls back as for no device. A capability the driver
// does not report lets the load decide.
static bool module_cc_ok(CUdevice dev, int need_major, int need_minor, const char *name) {
    int maj = 0, min = 0;
    if (!cu.DeviceGetAttribute || cu.DeviceGetAttribute(&maj, CU_DEV_ATTR_CC_MAJOR, dev) != 0 ||
        cu.DeviceGetAttribute(&min, CU_DEV_ATTR_CC_MINOR, dev) != 0 ||
        gpu_cc_at_least(maj, min, need_major, need_minor))
        return true;
    static atomic_bool said;
    if (!atomic_exchange(&said, true))
        fprintf(stderr, "gpu: the device is compute capability %d.%d and %s needs %d.%d or "
                "later (this build's minimum is " RUNNER_CUDA_MIN_CC "): no usable GPU here\n",
                maj, min, name, need_major, need_minor);
    return false;
}
// name: the embedded string's name and its target, for the record (never the bare
// name in quotes: scripts/check-ptx-roster.py reads every "k_..." literal as a kernel)
static CUresult module_load_noted(CUmodule *mod, const void *img, const char *name) {
    plat_slow_note *n = atomic_load(&g_mod_slow_noted) ? NULL :
        plat_slow_note_begin(stderr,
                             "gpu: loading the GPU kernels is taking longer than 2 s; "
                             "still waiting on the CUDA driver", 2.0);
    // the driver's error log from this load, when the driver can give one
    char log[1536] = "";
    CUresult r;
    if (cu.ModuleLoadDataEx) {
        int opt[2] = { 5, 6 };   // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
        void *val[2] = { log, (void *)(uintptr_t)(sizeof(log) - 1) };
        r = cu.ModuleLoadDataEx(mod, img, 2, opt, val);
    } else {
        r = cu.ModuleLoadData(mod, img);
    }
    log[sizeof(log) - 1] = 0;
    if (plat_slow_note_end(n)) atomic_store(&g_mod_slow_noted, true);
    if (r != 0) module_load_failed(name, r, log);
    return r;
}
static bool shared_load_module(gpu_weights *w) {
    vram_probe("before module load");
    if (!module_cc_ok(w->dev, GPU_CUDA_MIN_CC_MAJOR, GPU_CUDA_MIN_CC_MINOR,
                      "k_ptx_src (compute_75)"))
        return false;
    CK(module_load_noted(&w->mod, k_ptx_src, "k_ptx_src (compute_75)"));
    vram_probe("after module load");
    struct { CUfunction *f; const char *name; } fns[] = {
        { &w->f_rmsnorm,    "k_rmsnorm" },   { &w->f_qknorm, "k_qknorm" },
        { &w->f_qknorm_full, "k_qknorm_full" },
        { &w->f_rmsnorm_grouped, "k_rmsnorm_grouped" }, { &w->f_mtp_cat, "k_mtp_cat" },
        { &w->f_hc_gate_mean, "k_hc_gate_mean" }, { &w->f_hc_combine, "k_hc_combine" },
        { &w->f_ple4_project, "k_ple4_project" }, { &w->f_ple4_apply, "k_ple4_apply" },
        { &w->f_silu_scale, "k_silu_scale" },
        { &w->f_mv_bf16_splitk, "k_mv_bf16_splitk" }, { &w->f_splitk_reduce, "k_splitk_reduce" },
        { &w->f_mv_bf16_splitk_b, "k_mv_bf16_splitk_b" }, { &w->f_splitk_reduce_b, "k_splitk_reduce_b" },
        { &w->f_axpy_sigmoid, "k_axpy_sigmoid" },
        { &w->f_rope,       "k_rope" },      { &w->f_store,  "k_store_kv" },
        { &w->f_mla_q,      "k_mla_q" },     { &w->f_mla_kv, "k_mla_kv" },
        { &w->f_mla_pack_v, "k_mla_pack_v" },
        { &w->f_mla_q_absorb, "k_mla_q_absorb" }, { &w->f_mla_kv_absorb, "k_mla_kv_absorb" },
        { &w->f_mla_v_absorb, "k_mla_v_absorb" },
        { &w->f_attn,       "k_attn" },      { &w->f_silu,   "k_silu_mul" },
        { &w->f_qsa_score,  "k_qsa_score" }, { &w->f_qsa_select, "k_qsa_select" },
        { &w->f_qsa_kgroup, "k_qsa_kgroup" }, { &w->f_attn_qsa,  "k_attn_qsa" },
        { &w->f_attn_qsa_paged, "k_attn_qsa_paged" },
        { &w->f_qsa_stage_scatter, "k_qsa_stage_scatter" },
        { &w->f_attn_dec,   "k_attn_dec" },  { &w->f_attn_merge, "k_attn_merge" },
        { &w->f_gelu,       "k_gelu_mul" },  { &w->f_add,    "k_add" },
        { &w->f_gelu_erf,   "k_gelu_erf_mul" },
        { &w->f_head_gate,  "k_head_attn_gate" },
        { &w->f_swiglu,     "k_swiglu_oai_mul" },
        { &w->f_xielu,      "k_xielu" },
        { &w->f_scale,      "k_scale" },
        { &w->f_q35_split,  "k_q35_split_q" },
        { &w->f_q35_gate,   "k_q35_attn_gate" },
        { &w->f_q35_conv,   "k_q35_conv" },
        { &w->f_q35_delta,  "k_q35_delta" },
        { &w->f_mamba_conv, "k_mamba2_conv" },
        { &w->f_mamba_ssd,  "k_mamba2_ssd" },
        { &w->f_mamba_gate_norm, "k_mamba2_gate_norm" },
        { &w->f_relu2,      "k_relu2" },
        { &w->f_colabsmax,  "k_colabsmax" },
        { &w->f_mv[T_F32],  "k_mv_f32" },    { &w->f_mv[T_F16],  "k_mv_f16" },
        { &w->f_mv[T_Q8_0], "k_mv_q8_0" },   { &w->f_mv[T_Q4_0], "k_mv_q4_0" },
        { &w->f_mv[T_Q2_0], "k_mv_q2_0" },
        { &w->f_mv[T_Q4_1], "k_mv_q4_1" },   { &w->f_mv[T_Q5_0], "k_mv_q5_0" },
        { &w->f_mv[T_Q5_1], "k_mv_q5_1" },   { &w->f_mv[T_Q4_K], "k_mv_q4_K" },
        { &w->f_mv[T_Q5_K], "k_mv_q5_K" },   { &w->f_mv[T_Q6_K], "k_mv_q6_K" },
        { &w->f_mv[T_Q3_K], "k_mv_q3_K" },
        { &w->f_lora_a,      "k_lora_a" },
        { &w->f_lora_b,      "k_lora_b" },
        { &w->f_mvcanon[T_F32],  "k_mvcanon_f32" },
        { &w->f_mvcanon[T_F16],  "k_mvcanon_f16" },
        { &w->f_mvcanon[T_Q8_0], "k_mvcanon_q8_0" },
        { &w->f_mvcanon[T_Q4_0], "k_mvcanon_q4_0" },
        { &w->f_mvcanon[T_Q4_K], "k_mvcanon_q4_K" },
        { &w->f_mvcanon[T_Q5_K], "k_mvcanon_q5_K" },
        { &w->f_mvcanon[T_Q6_K], "k_mvcanon_q6_K" },
        { &w->f_mvt[T_F32],  "k_mvt_f32" },
        { &w->f_mvt[T_F16],  "k_mvt_f16" },
        { &w->f_mvt[T_BF16], "k_mvt_bf16" },
        { &w->f_mvt[T_Q8_0], "k_mvt_q8_0" },
        { &w->f_mvt[T_Q4_K], "k_mvt_q4_K" },
        { &w->f_mvt[T_Q4_0], "k_mvt_q4_0" },
        { &w->f_mvt[T_Q6_K], "k_mvt_q6_K" },
        { &w->f_mv[T_Q2_K], "k_mv_q2_K" },
        { &w->f_mv[T_BF16], "k_mv_bf16" },
        { &w->f_mv[T_IQ4_NL], "k_mv_iq4_nl" }, { &w->f_mv[T_IQ4_XS], "k_mv_iq4_xs" },
        { &w->f_mv[T_MXFP4], "k_mv_mxfp4" },
        { &w->f_mv[T_NVFP4], "k_mv_nvfp4" },
        { &w->f_mv[T_IQ2_XXS], "k_mv_iq2_xxs" }, { &w->f_mv[T_IQ2_XS], "k_mv_iq2_xs" },
        { &w->f_mv[T_IQ2_S], "k_mv_iq2_s" },     { &w->f_mv[T_IQ3_XXS], "k_mv_iq3_xxs" },
        { &w->f_mv[T_IQ3_S], "k_mv_iq3_s" },     { &w->f_mv[T_IQ1_S], "k_mv_iq1_s" },
        { &w->f_mv[T_IQ1_M], "k_mv_iq1_m" },
        // the tile twins of the float batch-1 kernels (mvb_is_mv_twin); a
        // quantized type's prompt takes its batch-1 kernel's 16-wide twins or
        // the batch-1 kernel per column (R18.8.11 retired their tiles)
        { &w->f_mvb[T_F32],  "k_mv_f32_b" },  { &w->f_mvb[T_F16],  "k_mv_f16_b" },
        { &w->f_mvb[T_BF16], "k_mv_bf16_b" },
        // decode coalesced GEMV variants (batch==1 fast path for these formats)
        { &w->f_gemv[T_Q8_0], "k_gemv_q8_0" },
        { &w->f_gemv[T_Q4_0], "k_gemv_q4_0" },
        { &w->f_gemv[T_Q4_K], "k_gemv_q4_K" },
        { &w->f_gemv[T_Q5_K], "k_gemv_q5_K" },
        { &w->f_gemv[T_Q3_K], "k_gemv_q3_K" },
        { &w->f_gemv[T_IQ4_XS], "k_gemv_iq4_xs" },
        { &w->f_gemv[T_Q6_K], "k_gemv_q6_K" },
        // cross-sequence decode microbatch: per-column position and KV,
        // plus the multi-column twins of the decode GEMVs above
        { &w->f_rope_seq,      "k_rope_seq" },
        { &w->f_store_seq,     "k_store_kv_seq" },
        { &w->f_attn_dec_seq,  "k_attn_dec_seq" },
        // twins of f_gemv: same per-column arithmetic, x staged in smem,
        // one instantiation per microbatch width class
        { &w->f_gemvb[BW_4][T_BF16], "k_gemvb_bf16_x4" },
        { &w->f_gemvb[BW_8][T_BF16], "k_gemvb_bf16_x8" },
        { &w->f_gemvb[BW_4][T_Q8_0], "k_gemvb_q8_0_x4" },
        { &w->f_gemvb[BW_4][T_Q4_0], "k_gemvb_q4_0_x4" },
        { &w->f_gemvb[BW_4][T_Q4_K], "k_gemvb_q4_K_x4" },
        { &w->f_gemvb[BW_4][T_Q5_K], "k_gemvb_q5_K_x4" },
        { &w->f_gemvb[BW_4][T_Q6_K], "k_gemvb_q6_K_x4" },
        { &w->f_gemvb[BW_8][T_Q8_0], "k_gemvb_q8_0_x8" },
        { &w->f_gemvb[BW_8][T_Q4_0], "k_gemvb_q4_0_x8" },
        { &w->f_gemvb[BW_8][T_Q4_K], "k_gemvb_q4_K_x8" },
        { &w->f_gemvb[BW_8][T_Q5_K], "k_gemvb_q5_K_x8" },
        { &w->f_gemvb[BW_8][T_Q6_K], "k_gemvb_q6_K_x8" },
        { &w->f_gemvb[BW_4][T_Q2_K], "k_gemvb_q2_K_x4" },
        { &w->f_gemvb[BW_8][T_Q2_K], "k_gemvb_q2_K_x8" },
        { &w->f_gemvb[BW_4][T_Q3_K], "k_gemvb_q3_K_x4" },
        { &w->f_gemvb[BW_8][T_Q3_K], "k_gemvb_q3_K_x8" },
        { &w->f_gemvb[BW_4][T_MXFP4], "k_gemvb_mxfp4_x4" },
        { &w->f_gemvb[BW_8][T_MXFP4], "k_gemvb_mxfp4_x8" },
        { &w->f_gemvb[BW_16][T_BF16], "k_gemvb_bf16_x16" },
        { &w->f_gemvb[BW_16][T_Q8_0], "k_gemvb_q8_0_x16" },
        { &w->f_gemvb[BW_16][T_Q4_0], "k_gemvb_q4_0_x16" },
        { &w->f_gemvb[BW_16][T_Q4_K], "k_gemvb_q4_K_x16" },
        { &w->f_gemvb[BW_16][T_Q5_K], "k_gemvb_q5_K_x16" },
        { &w->f_gemvb[BW_16][T_Q6_K], "k_gemvb_q6_K_x16" },
        { &w->f_gemvb[BW_16][T_Q2_K], "k_gemvb_q2_K_x16" },
        { &w->f_gemvb[BW_16][T_Q3_K], "k_gemvb_q3_K_x16" },
        { &w->f_gemvb[BW_16][T_MXFP4], "k_gemvb_mxfp4_x16" },
        { &w->f_gemvb[BW_16][T_IQ2_XXS], "k_gemvb_iq2_xxs_x16" },
        { &w->f_gemvb[BW_16][T_IQ2_XS], "k_gemvb_iq2_xs_x16" },
        { &w->f_gemvb[BW_16][T_IQ2_S], "k_gemvb_iq2_s_x16" },
        { &w->f_gemvb[BW_16][T_IQ3_XXS], "k_gemvb_iq3_xxs_x16" },
        { &w->f_gemvb[BW_16][T_IQ3_S], "k_gemvb_iq3_s_x16" },
        { &w->f_gemvb[BW_16][T_IQ4_XS], "k_gemvb_iq4_xs_x16" },
        { &w->f_moe_q4_0_mvb[BW_4], "k_gemvb_q4_0_mv_x4" },
        { &w->f_moe_q4_0_mvb[BW_8], "k_gemvb_q4_0_mv_x8" },
        { &w->f_gemvb[BW_4][T_IQ2_XXS], "k_gemvb_iq2_xxs_x4" },
        { &w->f_gemvb[BW_8][T_IQ2_XXS], "k_gemvb_iq2_xxs_x8" },
        { &w->f_gemvb[BW_4][T_IQ2_XS], "k_gemvb_iq2_xs_x4" },
        { &w->f_gemvb[BW_8][T_IQ2_XS], "k_gemvb_iq2_xs_x8" },
        { &w->f_gemvb[BW_4][T_IQ2_S], "k_gemvb_iq2_s_x4" },
        { &w->f_gemvb[BW_8][T_IQ2_S], "k_gemvb_iq2_s_x8" },
        { &w->f_gemvb[BW_4][T_IQ3_XXS], "k_gemvb_iq3_xxs_x4" },
        { &w->f_gemvb[BW_8][T_IQ3_XXS], "k_gemvb_iq3_xxs_x8" },
        { &w->f_gemvb[BW_4][T_IQ3_S], "k_gemvb_iq3_s_x4" },
        { &w->f_gemvb[BW_8][T_IQ3_S], "k_gemvb_iq3_s_x8" },
        { &w->f_gemvb[BW_4][T_IQ4_XS], "k_gemvb_iq4_xs_x4" },
        { &w->f_gemvb[BW_8][T_IQ4_XS], "k_gemvb_iq4_xs_x8" },
        { &w->f_gemvx[5][T_Q4_K], "k_gemvx_q4_K_x5" },
        { &w->f_gemvx[6][T_Q4_K], "k_gemvx_q4_K_x6" },
        { &w->f_gemvx[7][T_Q4_K], "k_gemvx_q4_K_x7" },
        { &w->f_gemvx[5][T_Q5_K], "k_gemvx_q5_K_x5" },
        { &w->f_gemvx[6][T_Q5_K], "k_gemvx_q5_K_x6" },
        { &w->f_gemvx[7][T_Q5_K], "k_gemvx_q5_K_x7" },
        { &w->f_gemvx[5][T_Q6_K], "k_gemvx_q6_K_x5" },
        { &w->f_gemvx[6][T_Q6_K], "k_gemvx_q6_K_x6" },
        { &w->f_gemvx[7][T_Q6_K], "k_gemvx_q6_K_x7" },
        { &w->f_gemvx[2][T_IQ2_XXS], "k_gemvx_iq2_xxs_x2" },
        { &w->f_gemvx[3][T_IQ2_XXS], "k_gemvx_iq2_xxs_x3" },
        { &w->f_gemvx[4][T_IQ2_XXS], "k_gemvb_iq2_xxs_x4" },
        { &w->f_gemvx[5][T_IQ2_XXS], "k_gemvx_iq2_xxs_x5" },
        { &w->f_gemvx[6][T_IQ2_XXS], "k_gemvx_iq2_xxs_x6" },
        { &w->f_gemvx[7][T_IQ2_XXS], "k_gemvx_iq2_xxs_x7" },
        { &w->f_gemvx[8][T_IQ2_XXS], "k_gemvb_iq2_xxs_x8" },
        { &w->f_gemvx[2][T_IQ2_XS], "k_gemvx_iq2_xs_x2" },
        { &w->f_gemvx[3][T_IQ2_XS], "k_gemvx_iq2_xs_x3" },
        { &w->f_gemvx[4][T_IQ2_XS], "k_gemvb_iq2_xs_x4" },
        { &w->f_gemvx[5][T_IQ2_XS], "k_gemvx_iq2_xs_x5" },
        { &w->f_gemvx[6][T_IQ2_XS], "k_gemvx_iq2_xs_x6" },
        { &w->f_gemvx[7][T_IQ2_XS], "k_gemvx_iq2_xs_x7" },
        { &w->f_gemvx[8][T_IQ2_XS], "k_gemvb_iq2_xs_x8" },
        { &w->f_gemvx[2][T_IQ2_S], "k_gemvx_iq2_s_x2" },
        { &w->f_gemvx[3][T_IQ2_S], "k_gemvx_iq2_s_x3" },
        { &w->f_gemvx[4][T_IQ2_S], "k_gemvb_iq2_s_x4" },
        { &w->f_gemvx[5][T_IQ2_S], "k_gemvx_iq2_s_x5" },
        { &w->f_gemvx[6][T_IQ2_S], "k_gemvx_iq2_s_x6" },
        { &w->f_gemvx[7][T_IQ2_S], "k_gemvx_iq2_s_x7" },
        { &w->f_gemvx[8][T_IQ2_S], "k_gemvb_iq2_s_x8" },
        { &w->f_gemvx[2][T_IQ3_XXS], "k_gemvx_iq3_xxs_x2" },
        { &w->f_gemvx[3][T_IQ3_XXS], "k_gemvx_iq3_xxs_x3" },
        { &w->f_gemvx[4][T_IQ3_XXS], "k_gemvb_iq3_xxs_x4" },
        { &w->f_gemvx[5][T_IQ3_XXS], "k_gemvx_iq3_xxs_x5" },
        { &w->f_gemvx[6][T_IQ3_XXS], "k_gemvx_iq3_xxs_x6" },
        { &w->f_gemvx[7][T_IQ3_XXS], "k_gemvx_iq3_xxs_x7" },
        { &w->f_gemvx[8][T_IQ3_XXS], "k_gemvb_iq3_xxs_x8" },
        { &w->f_gemvx[2][T_IQ3_S], "k_gemvx_iq3_s_x2" },
        { &w->f_gemvx[3][T_IQ3_S], "k_gemvx_iq3_s_x3" },
        { &w->f_gemvx[4][T_IQ3_S], "k_gemvb_iq3_s_x4" },
        { &w->f_gemvx[5][T_IQ3_S], "k_gemvx_iq3_s_x5" },
        { &w->f_gemvx[6][T_IQ3_S], "k_gemvx_iq3_s_x6" },
        { &w->f_gemvx[7][T_IQ3_S], "k_gemvx_iq3_s_x7" },
        { &w->f_gemvx[8][T_IQ3_S], "k_gemvb_iq3_s_x8" },
        // sparse-MoE device routing + indirect expert matvecs
        { &w->f_moe_route,        "k_moe_route" },
        { &w->f_moe_route_replay, "k_moe_route_replay" },
        { &w->f_moe_actmul,       "k_moe_actmul" },
        { &w->f_moe_sum,          "k_moe_sum" },
        { &w->f_moe_sum_tile,     "k_moe_sum_tile" },
        { &w->f_moe_place,        "k_moe_place" },
        { &w->f_moe_mv[T_F32],    "k_moe_mv_f32" },
        { &w->f_moe_mv[T_F16],    "k_moe_mv_f16" },
        { &w->f_moe_mv[T_Q8_0],   "k_moe_mv_q8_0" },
        { &w->f_moe_mv[T_Q4_0],   "k_moe_mv_q4_0" },
        { &w->f_moe_mv[T_Q2_K],   "k_moe_mv_q2_K" },
        { &w->f_moe_mv[T_Q4_K],   "k_moe_mv_q4_K" },
        { &w->f_moe_mv[T_Q5_K],   "k_moe_mv_q5_K" },
        { &w->f_moe_mv[T_Q6_K],   "k_moe_mv_q6_K" },
        { &w->f_moe_mv[T_MXFP4],  "k_moe_mv_mxfp4" },
        { &w->f_moe_mv[T_NVFP4],  "k_moe_mv_nvfp4" },
        { &w->f_moe_mv[T_IQ3_XXS], "k_moe_mv_iq3_xxs" },
        { &w->f_moe_mv[T_IQ4_NL],  "k_moe_mv_iq4_nl" },
        { &w->f_moe_mv[T_Q2_0],    "k_moe_mv_q2_0" },
        { &w->f_moe_mv[T_Q5_0],    "k_moe_mv_q5_0" },
        { &w->f_moe_mv[T_Q4_1],    "k_moe_mv_q4_1" },
        { &w->f_moe_mv[T_Q5_1],    "k_moe_mv_q5_1" },
        { &w->f_moe_mv[T_IQ2_S],   "k_moe_mv_iq2_s" },
        { &w->f_moe_mv[T_IQ3_S],   "k_moe_mv_iq3_s" },
        { &w->f_moe_mv[T_IQ4_XS],  "k_moe_mv_iq4_xs" },
        { &w->f_moe_mv[T_IQ2_XS],  "k_moe_mv_iq2_xs" },
        { &w->f_moe_mv[T_IQ2_XXS], "k_moe_mv_iq2_xxs" },
        { &w->f_moe_limb_quant,    "k_moe_limb_quant" },
        { &w->f_moe_limb_q4_0,     "k_moe_limb_q4_0" },
        { &w->f_moe_limb_fix,      "k_moe_limb_fix_q4_0" },
        // expert-grouped prefill glue
        { &w->f_moe_gather,       "k_moe_gather" },
        { &w->f_moe_scatter,      "k_moe_scatter_add" },
        { &w->f_moe_actmul_plain, "k_moe_actmul_plain" },
        { &w->f_moe_copy,         "k_moe_copy_cols" },
        { &w->f_q8x[1][T_IQ3_S], "k_q8x_iq3_s_x1" },
        { &w->f_q8x[2][T_IQ3_S], "k_q8x_iq3_s_x2" },
        { &w->f_q8x[3][T_IQ3_S], "k_q8x_iq3_s_x3" },
        { &w->f_q8x[4][T_IQ3_S], "k_q8x_iq3_s_x4" },
        { &w->f_q8x[5][T_IQ3_S], "k_q8x_iq3_s_x5" },
        { &w->f_q8x[6][T_IQ3_S], "k_q8x_iq3_s_x6" },
        { &w->f_q8x[7][T_IQ3_S], "k_q8x_iq3_s_x7" },
        { &w->f_q8x[8][T_IQ3_S], "k_q8x_iq3_s_x8" },
        { &w->f_quant_q8x,        "k_quant_q8x" },
    };
    for (size_t i = 0; i < sizeof(fns) / sizeof(*fns); i++)
        CK(cu.ModuleGetFunction(fns[i].f, w->mod, fns[i].name));
    // Tensor-core kernels: resolved non-fatally, so an older embedded PTX
    // without them still loads with TC unavailable. This table is the one
    // gpu_tc_type_has_kernel() answers from, so the tolerance gate's idea of
    // "TC-capable" cannot drift from what is registered here.
    for (size_t i = 0; i < sizeof TC_KERNELS / sizeof *TC_KERNELS; i++)
        cu.ModuleGetFunction(&w->f_gemm_tc[TC_KERNELS[i].type], w->mod,
                             TC_KERNELS[i].name);
    // TC2: non-fatal too, and usable only once its dynamic shared memory
    // (G2_SMEM in kernels.cu) is granted
    {
        static const struct { int type; const char *name; } TC2_KERNELS[] = {
            { T_Q4_K, "k_gemm2_q4_K" }, { T_Q6_K, "k_gemm2_q6_K" },
            { T_Q8_0, "k_gemm2_q8_0" }, { T_Q4_0, "k_gemm2_q4_0" },
            { T_IQ3_S, "k_gemm2_iq3_s" }, { T_IQ3_XXS, "k_gemm2_iq3_xxs" },
            { T_IQ2_S, "k_gemm2_iq2_s" }, { T_IQ2_XS, "k_gemm2_iq2_xs" },
            { T_IQ2_XXS, "k_gemm2_iq2_xxs" }, { T_IQ1_S, "k_gemm2_iq1_s" },
            { T_IQ1_M, "k_gemm2_iq1_m" }, { T_IQ4_XS, "k_gemm2_iq4_xs" },
            { T_IQ4_NL, "k_gemm2_iq4_nl" },
            { T_Q5_K, "k_gemm2_q5_K" }, { T_Q3_K, "k_gemm2_q3_K" },
            { T_Q2_K, "k_gemm2_q2_K" }, { T_Q4_1, "k_gemm2_q4_1" },
            { T_Q5_0, "k_gemm2_q5_0" }, { T_Q5_1, "k_gemm2_q5_1" },
            { T_NVFP4, "k_gemm2_nvfp4" },
        };
        cu.ModuleGetFunction(&w->f_x_half, w->mod, "k_x_half_scaled");
        for (size_t i = 0; i < sizeof TC2_KERNELS / sizeof *TC2_KERNELS; i++) {
            CUfunction f = NULL;
            if (!w->f_x_half || !cu.FuncSetAttribute ||
                cu.ModuleGetFunction(&f, w->mod, TC2_KERNELS[i].name) != 0 ||
                cu.FuncSetAttribute(f, CU_FUNC_ATTR_MAX_DYN_SMEM, G2_SMEM) != 0)
                f = NULL;
            w->f_gemm2[TC2_KERNELS[i].type] = f;
        }
        // E1: on a compute capability 8.0+ device, the same GEMM built for
        // compute_80 (one m16n8k16 per 16-deep step), loaded unless TC2 is
        // off, on a device of compute capability 8.0 or later only
        // (sm80_module_wanted). A module that does not load leaves forced TC2
        // on the compute_75 kernels and auto TC2 off (tc2_fn); under
        // RUNNER_REQUIRE_GRAPH_CAPTURE=1 (the gates) it ends the process
        // instead, as any failed load does (module_load_failed, R6.90).
        if (sm80_module_wanted(w) && w->f_x_half && cu.FuncSetAttribute) {
            if (module_load_noted(&w->mod80, k_ptx80_src, "k_ptx80_src (compute_80)") != 0) {
                w->mod80 = NULL;
                fprintf(stderr, "gpu: the compute_80 kernels did not load; TC2 runs "
                        "only when forced, on its compute_75 kernels\n");
            } else {
                static const struct { int type; const char *name; } TC2_80[] = {
                    { T_Q4_K, "k_gemm2_80_q4_K" }, { T_Q6_K, "k_gemm2_80_q6_K" },
                    { T_Q8_0, "k_gemm2_80_q8_0" }, { T_Q4_0, "k_gemm2_80_q4_0" },
                    { T_IQ3_S, "k_gemm2_80_iq3_s" }, { T_IQ3_XXS, "k_gemm2_80_iq3_xxs" },
                    { T_IQ2_S, "k_gemm2_80_iq2_s" }, { T_IQ2_XS, "k_gemm2_80_iq2_xs" },
                    { T_IQ2_XXS, "k_gemm2_80_iq2_xxs" }, { T_IQ1_S, "k_gemm2_80_iq1_s" },
                    { T_IQ1_M, "k_gemm2_80_iq1_m" }, { T_IQ4_XS, "k_gemm2_80_iq4_xs" },
                    { T_IQ4_NL, "k_gemm2_80_iq4_nl" },
                    { T_Q5_K, "k_gemm2_80_q5_K" }, { T_Q3_K, "k_gemm2_80_q3_K" },
                    { T_Q2_K, "k_gemm2_80_q2_K" }, { T_Q4_1, "k_gemm2_80_q4_1" },
                    { T_Q5_0, "k_gemm2_80_q5_0" }, { T_Q5_1, "k_gemm2_80_q5_1" },
                    { T_NVFP4, "k_gemm2_80_nvfp4" },
                };
                for (size_t i = 0; i < sizeof TC2_80 / sizeof *TC2_80; i++) {
                    CUfunction f = NULL;
                    if (cu.ModuleGetFunction(&f, w->mod80, TC2_80[i].name) != 0 ||
                        cu.FuncSetAttribute(f, CU_FUNC_ATTR_MAX_DYN_SMEM, G2_SMEM) != 0)
                        f = NULL;
                    w->f_gemm2_80[TC2_80[i].type] = f;
                }
                // moe-limb's Q4_0 prefill tile (R3.81); absent, its prefill runs
                // the decode kernel a column at a time, the same bits
                if (cu.ModuleGetFunction(&w->f_moe_limb_tile, w->mod80, "k_moe_limb_tile_q4_0") != 0 ||
                    cu.ModuleGetFunction(&w->f_moe_limb_tile2, w->mod80, "k_moe_limb_tile2_q4_0") != 0)
                    w->f_moe_limb_tile = w->f_moe_limb_tile2 = NULL;
                // the 128-column twins, for GEMMs over more than 64 columns;
                // a device that refuses their shared memory keeps the above
                static const struct { int type; const char *name; } TC2_80W[] = {
                    { T_Q4_K, "k_gemm2_80w_q4_K" }, { T_Q6_K, "k_gemm2_80w_q6_K" },
                    { T_Q8_0, "k_gemm2_80w_q8_0" }, { T_Q4_0, "k_gemm2_80w_q4_0" },
                    { T_IQ3_S, "k_gemm2_80w_iq3_s" }, { T_IQ3_XXS, "k_gemm2_80w_iq3_xxs" },
                    { T_IQ2_S, "k_gemm2_80w_iq2_s" }, { T_IQ2_XS, "k_gemm2_80w_iq2_xs" },
                    { T_IQ2_XXS, "k_gemm2_80w_iq2_xxs" }, { T_IQ1_S, "k_gemm2_80w_iq1_s" },
                    { T_IQ1_M, "k_gemm2_80w_iq1_m" }, { T_IQ4_XS, "k_gemm2_80w_iq4_xs" },
                    { T_IQ4_NL, "k_gemm2_80w_iq4_nl" },
                    { T_Q5_K, "k_gemm2_80w_q5_K" }, { T_Q3_K, "k_gemm2_80w_q3_K" },
                    { T_Q2_K, "k_gemm2_80w_q2_K" }, { T_Q4_1, "k_gemm2_80w_q4_1" },
                    { T_Q5_0, "k_gemm2_80w_q5_0" }, { T_Q5_1, "k_gemm2_80w_q5_1" },
                    { T_NVFP4, "k_gemm2_80w_nvfp4" },
                };
                for (size_t i = 0; i < sizeof TC2_80W / sizeof *TC2_80W; i++) {
                    CUfunction f = NULL;
                    if (!w->f_gemm2_80[TC2_80W[i].type] ||
                        cu.ModuleGetFunction(&f, w->mod80, TC2_80W[i].name) != 0 ||
                        cu.FuncSetAttribute(f, CU_FUNC_ATTR_MAX_DYN_SMEM, G2_SMEM_W) != 0)
                        f = NULL;
                    w->f_gemm2_80w[TC2_80W[i].type] = f;
                }
                // the int8 GEMMs (R3.14): resolved like the TC2 kernels, so a
                // module without them leaves the route off
                static const struct { int type; const char *name; } I8K[] = {
                    { T_Q4_K, "k_gemm_i8_q4_K" }, { T_Q6_K, "k_gemm_i8_q6_K" },
                    { T_Q8_0, "k_gemm_i8_q8_0" },
                };
                if (cu.ModuleGetFunction(&w->f_quant_i8, w->mod80, "k_quant_i8") != 0)
                    w->f_quant_i8 = NULL;
                for (size_t i = 0; w->f_quant_i8 && i < sizeof I8K / sizeof *I8K; i++) {
                    CUfunction f = NULL;
                    if (cu.ModuleGetFunction(&f, w->mod80, I8K[i].name) != 0 ||
                        cu.FuncSetAttribute(f, CU_FUNC_ATTR_MAX_DYN_SMEM, I8_SMEM) != 0)
                        f = NULL;
                    w->f_gemm_i8[I8K[i].type] = f;
                }
            }
        }
    }
    // the tiled prefill attention: resolved non-fatally like the TC kernels,
    // so a PTX without it keeps k_attn
    cu.ModuleGetFunction(&w->f_attn_tile32, w->mod, "k_attn_tile32");
    cu.ModuleGetFunction(&w->f_attn_dec_gqa, w->mod, "k_attn_dec_gqa");
    // k_attn_tc stages Q in two halves beside the K/V tile: AQ_SMEM (kernels.cu)
    // of dynamic shared memory, past the 48 KB a launch gets without asking
    if (cu.ModuleGetFunction(&w->f_attn_tc, w->mod, "k_attn_tc") != 0 || !cu.FuncSetAttribute ||
        cu.FuncSetAttribute(w->f_attn_tc, CU_FUNC_ATTR_MAX_DYN_SMEM, AQ_SMEM) != 0)
        w->f_attn_tc = NULL;
    if (cu.ModuleGetFunction(&w->f_attn_tcw, w->mod, "k_attn_tcw") != 0 || !cu.FuncSetAttribute ||
        cu.FuncSetAttribute(w->f_attn_tcw, CU_FUNC_ATTR_MAX_DYN_SMEM, AW_SMEM(512)) != 0)
        w->f_attn_tcw = NULL;
    if (cu.ModuleGetFunction(&w->f_attn_tcw_mla, w->mod, "k_attn_tcw_mla") != 0 || !cu.FuncSetAttribute ||
        cu.FuncSetAttribute(w->f_attn_tcw_mla, CU_FUNC_ATTR_MAX_DYN_SMEM, AW_SMEM(576)) != 0)
        w->f_attn_tcw_mla = NULL;
    cu.ModuleGetFunction(&w->f_kv_gather, w->mod, "k_kv_gather");
    cu.ModuleGetFunction(&w->f_q35_conv_seq, w->mod, "k_q35_conv_seq");
    cu.ModuleGetFunction(&w->f_q35_delta_seq, w->mod, "k_q35_delta_seq");
    cu.ModuleGetFunction(&w->f_q35_delta1, w->mod, "k_q35_delta1");
    cu.ModuleGetFunction(&w->f_q35_delta_norm, w->mod, "k_q35_delta_norm");
    cu.ModuleGetFunction(&w->f_mamba_conv_seq, w->mod, "k_mamba2_conv_seq");
    cu.ModuleGetFunction(&w->f_mamba_ssd_seq, w->mod, "k_mamba2_ssd_seq");
    cu.ModuleGetFunction(&w->f_attn_merge32, w->mod, "k_attn_merge32");
    cu.ModuleGetFunction(&w->f_attn_dec_gqa_seq, w->mod, "k_attn_dec_gqa_seq");
    cu.ModuleGetFunction(&w->f_attn_merge32_seq, w->mod, "k_attn_merge32_seq");
    // the absorbed MLA decode stages G heads' Q beside one tile of 576-wide
    // rows: past the 48 KB a launch gets without asking (MD_SMEM_MAX)
    if (cu.ModuleGetFunction(&w->f_attn_dec_mla, w->mod, "k_attn_dec_mla") != 0 || !cu.FuncSetAttribute ||
        cu.FuncSetAttribute(w->f_attn_dec_mla, CU_FUNC_ATTR_MAX_DYN_SMEM, MD_SMEM_MAX) != 0)
        w->f_attn_dec_mla = NULL;
    if (cu.ModuleGetFunction(&w->f_attn_dec_mla_seq, w->mod, "k_attn_dec_mla_seq") != 0 || !cu.FuncSetAttribute ||
        cu.FuncSetAttribute(w->f_attn_dec_mla_seq, CU_FUNC_ATTR_MAX_DYN_SMEM, MD_SMEM_MAX) != 0)
        w->f_attn_dec_mla_seq = NULL;
    cu.ModuleGetFunction(&w->f_attn_tile16, w->mod, "k_attn_tile16");
    cu.ModuleGetFunction(&w->f_attn_tile8, w->mod, "k_attn_tile8");
    return true;
fail:
    return false;
}

static bool shared_upload_weights(gpu_weights *w, model_t *m, const shared_plan *P) {
    int G = P->G;
    bool full = P->full;
    bool mtp_dev = P->mtp_dev;
    // weights: the file bytes the offloaded layers reference (the whole file
    // image for a full split, the planned prefix otherwise), so byte offsets
    // stay valid: every instance sharing this upload indexes it by offsets
    // against its own mmap base. The per-tensor fallback adds up to about the
    // same.
    upload_report_begin(&w->rep, w->weights_len, plat_now());
    if (!w->bound) {
        // One contiguous prefix. When the allocation itself is refused,
        // retry the same split per tensor before giving the model to
        // the CPU: the bindings ask for exactly the planned bytes, and a
        // partial split that was planned to fit usually does.
        CUresult rc = cu.MemAlloc(&w->weights, w->weights_len);
        if (rc != 0) {
            fprintf(stderr, "gpu: cu.MemAlloc(&w->weights, w->weights_len) "
                            "failed: %s (%.2f GB as one prefix); retrying "
                            "the same %d-layer split per tensor\n",
                    cu_err(rc), w->weights_len / 1e9, G);
            w->weights = 0;
            w->bound = true;
            w->weights_len = 0;
            w->img_off = 0;
        } else {
            CK(htod_reported(w, w->weights, (const uint8_t *)m->gf.map + w->img_off,
                             w->weights_len));
        }
    }
    if (w->bound) {
        // Pack only tensors used by the CUDA half (device_tensors_each), in
        // runs: the tensors that lie together share one allocation (a
        // per-tensor allocation each cost the allocator's granularity: a
        // granite-4.2-8b full split held 0.48 GB less free that way), and a
        // tensor in another mapping is bound alone.
        binding_ctx bc = { w, m };
        tensor_list L = { m, NULL, 0, 0, false };
        device_tensors_each(m, G, full, mtp_dev, list_add, &L);
        int outside = 0;
        bool ok = !L.oom && tensor_runs(m, &L, &outside, binding_add_range, &bc) >= 0;
        for (int i = L.n - outside; ok && i < L.n; i++)
            ok = binding_add(w, m, L.t[i]);
        free(L.t);
        if (!ok) goto fail;
    }
    {
        char line[192];
        if (upload_report_end(&w->rep, plat_now(), line, sizeof line))
            fprintf(stderr, "gpu: %s\n", line);
    }
    return true;
fail:
    return false;
}

// The small model-wide constants: rope tables, output and head norms, the
// NextN/MTP norms, the weightless V norm.
static bool shared_upload_ple4(gpu_weights *w, const model_t *m) {
    model_ple4_cuda p = model_ple4_cuda_plan(m);
    if (!p.weights) return false;
    const layer_t *ly = &m->layers[1];
    const size_t hcb = sizeof(float) * 4 * (size_t)m->n_embd;
    const void *sources[] = {ly->ple4_key->data, ly->ple4_value->data, ly->ple4_norm_key,
                            ly->ple4_norm_query, ly->ple4_norm_conv, ly->ple4_conv_w};
    const size_t bytes[] = {ly->ple4_key->nbytes, ly->ple4_value->nbytes, hcb, hcb, hcb, 4 * hcb};
    CK(cu.MemAlloc(&w->ple4_weights, p.weights));
    size_t off = 0;
    for (size_t i = 0; i < sizeof(bytes) / sizeof(bytes[0]); i++) {
        CK(cu.MemcpyHtoD(w->ple4_weights + off, sources[i], bytes[i]));
        off += bytes[i];
    }
    return true;
fail:
    return false;
}

static bool shared_upload_constants(gpu_weights *w, model_t *m, int max_hd, bool device_ple4) {
    CK(cu.MemAlloc(&w->dummy, 4));
    if (device_ple4 && !shared_upload_ple4(w, m)) return false;

    w->inv_freq = f32_dbuf(rope_short_table(m), m->rope_dim / 2,
                           "global rope table", -1);
    w->inv_freq_local = f32_dbuf(m->rope_inv_freq_local ? rope_short_local(m) : NULL,
                                 m->rope_dim_local / 2,
                                 "local rope table", -1);
    if (rope_two_sets(m)) {     // R4.40.2: the long set beside the short one
        w->inv_freq_long = f32_dbuf(m->rope_freq_long, m->rope_dim / 2,
                                    "global rope table, long factors", -1);
        if (!w->inv_freq_long) goto fail;
        if (rope_local_follows(m)) {
            w->inv_freq_local_long = f32_dbuf(m->rope_freq_long, m->rope_dim_local / 2,
                                              "local rope table, long factors", -1);
            if (!w->inv_freq_local_long) goto fail;
        }
    }
    w->out_norm = f32_dbuf(m->out_norm_w, m->n_embd,
                           "output norm", -1);
    if (m->hyper_conn)
        w->hc_head_norm = f32_dbuf(m->hc_head_norm,
                                   (size_t)m->hc_count * m->n_embd,
                                   "hc head mixer norm", -1);
    if (m->mtp_ready) {
        size_t hcd = (size_t)mtp_streams(m) * m->n_embd;
        // one stream: the head norm is nextn.shared_head_norm, or the
        // backbone's output norm (model.c mtp_run)
        const float *hn = m->mtp_head_norm_w ? m->mtp_head_norm_w : m->hyper_conn ? NULL : m->out_norm_w;
        w->mtp_enorm     = f32_dbuf(m->mtp_enorm_w, m->n_embd, "MTP embedding norm", m->n_layer);
        w->mtp_hnorm     = f32_dbuf(m->mtp_hnorm_w, hcd, "MTP hidden norm", m->n_layer);
        w->mtp_head_norm = f32_dbuf(hn, hcd, "MTP head norm", m->n_layer);
        if (!w->mtp_enorm || !w->mtp_hnorm || !w->mtp_head_norm) goto fail;
    }
    if (!w->inv_freq || (m->hyper_conn ? !w->hc_head_norm : !w->out_norm) ||
        (m->rope_inv_freq_local && !w->inv_freq_local)) goto fail;
    if (m->v_rmsnorm) { // weightless per-head V norm: weight of ones
        float *ones = malloc(sizeof(float) * max_hd);
        if (!ones) {
            fprintf(stderr, "gpu: CUDA V-norm staging allocation failed — "
                    "using CPU\n");
            goto fail;
        }
        for (int i = 0; i < max_hd; i++) ones[i] = 1.0f;
        w->ones = f32_dbuf(ones, max_hd, "weightless V norm", -1);
        free(ones);
        if (!w->ones) goto fail;
    }
    return true;
fail:
    return false;
}

// The per-layer tables of norms, biases and recurrent and MoE constants.
// RUNNER_MOE_HOT: layer l's hot experts into one device allocation, slot by
// slot from the mapped file, and its router beside the other bound tensors.
static bool moe_hot_upload(gpu_weights *w, model_t *m, int l) {
    const layer_t *ly = &m->layers[l];
    int S = m->moe_hot_n[l];
    const int *slot = m->moe_hot_slot + (size_t)l * m->n_expert;
    uint64_t gs, us, ds;
    moe_hot_strides(ly, m->n_embd, m->n_ff_exp, &gs, &us, &ds);
    if (!binding_add(w, m, ly->ffn_gate_inp)) return false;
    size_t bytes = (size_t)S * (size_t)(gs + us + ds);
    CUdeviceptr d = 0;
    CUresult rc = cu.MemAlloc(&d, bytes);
    if (rc != 0) {
        fprintf(stderr, "gpu: CUDA allocation for blk.%d's hot bank (%d experts, "
                "%.2f GB) failed: %s — using CPU\n", l, S, bytes / 1e9, cu_err(rc));
        return false;
    }
    const uint8_t *g = ly->ffn_gate_exps->data, *u = ly->ffn_up_exps->data,
                  *dn = ly->ffn_down_exps->data;
    for (int e = 0; e < ly->n_expert; e++) {
        int k = slot[e];
        if (k < 0) continue;
        if (cu.MemcpyHtoD(d + (size_t)k * gs, g + (size_t)e * gs, gs) != 0 ||
            cu.MemcpyHtoD(d + (size_t)S * gs + (size_t)k * us, u + (size_t)e * us, us) != 0 ||
            cu.MemcpyHtoD(d + (size_t)S * (gs + us) + (size_t)k * ds, dn + (size_t)e * ds,
                          ds) != 0) {
            fprintf(stderr, "gpu: CUDA upload of blk.%d's hot bank failed — using CPU\n", l);
            cu.MemFree(d);
            return false;
        }
    }
    w->hot_bank[l] = d;
    w->bound_bytes += bytes;
    bool first = true;
    for (int k = 0; k < l; k++) if (moe_hot_on(m, k)) first = false;
    if (first) {
        int layers = 0;
        for (int k = 0; k < m->n_layer; k++) layers += moe_hot_on(m, k);
        fprintf(stderr, "gpu-split: RUNNER_MOE_HOT %d expert slots in %d host layers on "
                "the device (%.2f GB)\n", m->moe_hot_total, layers, moe_hot_bytes(m) / 1e9);
    }
    return true;
}

static bool shared_upload_layer_tables(gpu_weights *w, model_t *m) {
    // one slot past the backbone for the NextN/MTP block when it is bound
    const int n_tab = m->n_layer + (m->mtp_ready ? 1 : 0);
    w->n_tab = n_tab;
    // one pointer table per gpu_tables.h row, each n_tab slots
    const gpu_table_desc *rows = gpu_table_rows();
    for (int t = 0; t < GT_COUNT; t++)
        *cuda_table(w, (gpu_table)t) = calloc(n_tab, sizeof(CUdeviceptr));
    for (int t = 0; t < GT_COUNT; t++)
        if (!*cuda_table(w, (gpu_table)t)) {
            fprintf(stderr, "gpu: CUDA shared per-layer pointer-table "
                    "allocation failed (%s) — using CPU\n", rows[t].table_label);
            goto fail;
        }
    if (moe_any_on_device(m)) {
        // all-ones per-expert scale table for archs without a down-
        // projection scale — k_moe_actmul multiplies unconditionally
        w->moe_ones = f32_dbuf_ones(NULL, (size_t)m->n_expert,
                                    "MoE default expert scale", -1);
        if (!w->moe_ones) goto fail;
    }
    for (int l = 0; l < n_tab; l++) {
        layer_t *ly = &m->layers[l];
        w->attn_norm[l] = f32_dbuf(ly->attn_norm_w, m->n_embd,
                                   "attention norm", l);
        if (m->hyper_conn) {
            size_t hcd = (size_t)m->hc_count * m->n_embd;
            w->hc_an[l] = f32_dbuf(ly->hc_attn_norm, hcd, "hc attention mixer norm", l);
            w->hc_fn[l] = f32_dbuf(ly->hc_ffn_norm, hcd, "hc FFN mixer norm", l);
        }
        w->ffn_norm[l]  = f32_dbuf(ly->ffn_norm_w, m->n_embd,
                                   "FFN norm", l);
        w->bq[l] = f32_dbuf(ly->bq, model_q_dim(m, l), "Q bias", l);
        w->bk[l] = f32_dbuf(ly->bk, model_kv_dim(m, l), "K bias", l);
        w->bv[l] = f32_dbuf(ly->bv, model_kv_dim(m, l), "V bias", l);
        w->bo[l] = f32_dbuf(ly->bo, m->n_embd, "attention output bias", l);
        // olmo2's QK norms span the whole projections (qk_norm_full)
        w->qn[l] = f32_dbuf(ly->qnorm_w, m->qk_norm_full ? model_q_dim(m, l) : model_head_dim(m, l),
                            "Q norm", l);
        w->kn[l] = f32_dbuf(ly->knorm_w, m->qk_norm_full ? model_kv_dim(m, l) : model_head_dim(m, l),
                            "K norm", l);
        w->idx_qn[l] = f32_dbuf(ly->idx_qnorm, (size_t)m->qwen4_index_dim,
                                "QSA index Q norm", l);
        w->idx_kn[l] = f32_dbuf(ly->idx_knorm, (size_t)m->qwen4_index_dim,
                                "QSA index K norm", l);
        w->mla_kvn[l] = f32_dbuf(ly->kv_a_norm_w, (size_t)m->mla_kv_lora,
                                 "latent norm", l);
        // the absorbed form's kv_b, dequantized at load (NULL in the naive form)
        w->mla_kvb[l] = ly->mla_kvb && ly->wkv_b
                        ? f32_dbuf(ly->mla_kvb, (size_t)(ly->wkv_b->ne[0] * ly->wkv_b->ne[1]),
                                   "attn_kv_b f32", l)
                        : 0;
        w->pan[l] = f32_dbuf(ly->post_attn_norm_w, m->n_embd,
                             "post-attention norm", l);
        w->pfn[l] = f32_dbuf(ly->post_ffn_norm_w, m->n_embd,
                             "post-FFN norm", l);
        if (ly->ple_post_norm)
            w->ple_pn[l] = f32_dbuf(ly->ple_post_norm, m->n_embd,
                                    "per-layer embedding post-norm", l);
        if (ly->recurrent) {
            w->ssm_dt[l] = f32_dbuf(ly->ssm_dt, m->ssm.v_heads,
                                    "SSM dt", l);
            w->ssm_a[l] = f32_dbuf(ly->ssm_a, m->ssm.v_heads,
                                   "SSM A", l);
            if (m->qwen35) {
                w->ssm_norm[l] = f32_dbuf(ly->ssm_norm_w, m->ssm.state,
                                          "SSM norm", l);
            } else {   // Mamba-2 (granitehybrid/nemotron_h)
                int cd = m->ssm.inner + 2 * m->ssm.groups * m->ssm.state;
                w->ssm_D[l] = f32_dbuf(ly->ssm_d, m->ssm.v_heads,
                                       "Mamba D", l);
                w->ssm_conv_b[l] = f32_dbuf(ly->ssm_conv1d_b, cd,
                                            "Mamba conv bias", l);
                w->ssm_gnorm[l] = f32_dbuf(ly->ssm_norm_w, m->ssm.inner,
                                           "Mamba gated norm", l);
            }
        }
        // gpt-oss: per-head sink logits + router/per-expert bias tables
        w->sinks[l] = f32_dbuf(ly->attn_sinks, m->n_head,
                                "attention sinks", l);
        if (moe_hot_on(m, l) && !moe_hot_upload(w, m, l)) goto fail;
        if (ly->is_moe && !moe_on_host(m, l)) {
            w->gib[l] = f32_dbuf(ly->ffn_gate_inp_b, ly->n_expert,
                                 "MoE router bias", l);
            w->geb[l] = f32_dbuf(ly->ffn_gate_exps_b,
                                 (size_t)ly->n_expert * m->n_ff_exp,
                                 "MoE gate bias", l);
            w->ueb[l] = f32_dbuf(ly->ffn_up_exps_b,
                                 (size_t)ly->n_expert * m->n_ff_exp,
                                 "MoE up bias", l);
            w->deb[l] = f32_dbuf(ly->ffn_down_exps_b,
                                 (size_t)ly->n_expert * m->n_embd,
                                 "MoE down bias", l);
        }
        if (ly->moe_gemma) {
            // gemma-4 dual-branch norms + router scale. All are optional in
            // the GGUF; the CPU path treats an absent norm as weightless and
            // an absent gate_inp_scale as 1.0, so mirror that here (ones /
            // 1.0-fold) rather than leave a null device ptr — k_rmsnorm has
            // no NULL guard and would fault on device pointer 0.
            w->g_pn1[l]  = f32_dbuf_ones(ly->ffn_post_norm1_w, m->n_embd,
                                         "Gemma post-FFN norm 1", l);
            w->g_prn2[l] = f32_dbuf_ones(ly->ffn_pre_norm2_w, m->n_embd,
                                         "Gemma pre-FFN norm 2", l);
            w->g_pn2[l]  = f32_dbuf_ones(ly->ffn_post_norm2_w, m->n_embd,
                                         "Gemma post-FFN norm 2", l);
            // fold the router's 1/sqrt(n_embd) into the uploaded scale so a
            // plain weighted rmsnorm reproduces the CPU router input exactly
            float inv = 1.0f / sqrtf((float)m->n_embd);
            float *gs = malloc(sizeof(float) * m->n_embd);
            if (!gs) {
                fprintf(stderr, "gpu: CUDA Gemma router-scale staging "
                        "allocation failed in blk.%d — using CPU\n", l);
                goto fail;
            }
            for (int i = 0; i < m->n_embd; i++)
                gs[i] = (ly->gate_inp_scale ? ly->gate_inp_scale[i] : 1.0f) * inv;
            w->g_gis[l] = f32_dbuf(gs, m->n_embd,
                                   "Gemma router input scale", l);
            free(gs);
            // per-expert down scale for the indirect expert path (ones
            // when the GGUF has none — same 1.0 fold the CPU applies)
            w->g_dsc[l] = f32_dbuf_ones(ly->down_exps_scale, ly->n_expert,
                                        "Gemma expert down scale", l);
        }
        bool moe_dev = ly->is_moe && !moe_on_host(m, l);
        // ffn_norm is required only where the layer HAS an FFN: a
        // nemotron_h SSM or attention block carries none (skip_ffn), and
        // demanding its upload here silently pushed every nemotron_h
        // model to the CPU.
        for (int t = 0; t < GT_COUNT; t++)
            if (cuda_table_needed(&rows[t], m, ly, moe_dev) && !(*cuda_table(w, (gpu_table)t))[l]) {
                fprintf(stderr, "gpu: CUDA shared upload is missing %s in "
                        "blk.%d — using CPU\n", rows[t].upload_label, l);
                goto fail;
            }
    }
    return true;
fail:
    return false;
}

// The window asked for: model_params.gpu_window (--verify restoring a
// record), else RUNNER_CUDA_WINDOW (a diagnostic and A/B control). Either is
// a cap, a multiple of 64 and never wider than the plan allows; -b caps it
// the same way. --verify then checks the window it got (gpu_prompt_window).
static int cuda_window_force(const model_t *m) {
    if (m->gpu_window_req > 0) return m->gpu_window_req;
    const char *e = getenv("RUNNER_CUDA_WINDOW");
    return e && *e ? atoi(e) : 0;
}

// the window an instance was built for (transcripts record it)
int gpu_prompt_window(const model_t *m) {
    const gpu_t *g = m ? m->gpu : NULL;
    return g ? g->win : 0;
}

// R3.51: the OS video memory budget and usage on the weights' device right
// now; false where the OS publishes none (WDDM only), and then nothing that
// reads this changes behaviour.
static bool os_vidmem_now(const gpu_weights *w, uint64_t *budget, uint64_t *usage) {
    char luid[8]; unsigned mask = 0;
    return cu.DeviceGetLuid && cu.DeviceGetLuid(luid, &mask, w->dev) == 0 &&
           plat_gpu_os_budget((const unsigned char *)luid, budget, usage);
}

static gpu_weights *shared_build(model_t *m, int max_hd,
                                 uint64_t fsize, uint64_t fino, int64_t fmtime) {
    gpu_weights *w = calloc(1, sizeof(gpu_weights));
    if (!w) {
        fprintf(stderr, "gpu: CUDA shared-weight state allocation failed — "
                "using CPU\n");
        return NULL;
    }
    shared_plan P = {0};
    if (!shared_record_identity(w, m, fsize, fino, fmtime) ||
        !shared_open_context(w) ||
        !shared_plan_budget(w, m, &P) ||
        !shared_plan_split(w, m, &P))
        goto fail;
    // R3.82.6 PR-B: the prompt window spends only what the split left spare,
    // priced directly from the full instance table + driver allowance (no
    // separate per_col / tc2_per_col / limb_per_col apart-charge).
    uint64_t spare = P.vram_budget > P.used ? (uint64_t)(P.vram_budget - P.used) : 0;
    w->win = model_gpu_window_for_shape(&P.shape_min, spare, (int)P.instances,
                                        m->n_batch, cuda_window_force(m));
    model_gpu_inst_shape Sfinal = P.shape_min;
    Sfinal.win = (uint64_t)w->win;
    model_gpu_inst_charge(&Sfinal, &w->inst_raw, &w->inst_allow);
    w->batch_charge = P.batch_charge;
    model_gpu_inst_shape S128 = P.shape_min;
    S128.win = GPU_WINDOW_MIN * 2;
    uint64_t b64 = model_gpu_inst_bytes(&P.shape_min), b128 = model_gpu_inst_bytes(&S128);
    size_t col_bytes = b128 > b64 ? (size_t)((b128 - b64) / GPU_WINDOW_MIN) : 0;
    fprintf(stderr, "gpu-split: prompt window %d columns (batch %d, %.2f GB spare, "
            "%zu bytes a column%s; instance %.2f MB + %.2f MB driver allowance)\n",
            w->win, m->n_batch, spare / 1e9, col_bytes,
            P.tc2_on ? " with TC2's activations" : "",
            w->inst_raw / 1e6, w->inst_allow / 1e6);
    shared_plan_upload(w, m, &P);
    if (!shared_load_module(w)) goto fail;
    upload_vram_begin();   // RUNNER_DEBUG_VRAM only; a no-op otherwise
    bool uploaded = shared_upload_weights(w, m, &P);
    if (uploaded) {
        vram_probe("upload: after the weights");
        uploaded = shared_upload_constants(w, m, max_hd, P.ple4_weights != 0);
    }
    if (uploaded) {
        vram_probe("upload: after the constants");
        uploaded = shared_upload_layer_tables(w, m);
    }
    upload_vram_end();
    if (!uploaded) goto fail;
    w->refs = 1;
    vram_probe("after weights upload");
    // WDDM lowers this process's budget while its upload fills the card, so
    // the figure the plan used is not the one the load ends under: report the
    // budget as it stands now. Nothing is sized from it (a load 0.3 GB over
    // decoded at full speed; a layer handed back ran three times slower).
    {
        uint64_t ob = 0, ou = 0;
        if (os_vidmem_now(w, &ob, &ou))
            fprintf(stderr, "gpu: OS video memory budget after the weights %.2f GB, "
                            "%.2f GB in use\n", ob / 1e9, ou / 1e9);
    }
    if (getenv("RUNNER_DEBUG_VRAM")) {
        size_t bb = 0;
        for (int i = 0; i < w->n_bindings; i++) bb += w->bindings[i].nbytes;
        size_t br = 0;   // as the driver allocates them: each binding to its granularity
        for (int i = 0; i < w->n_bindings; i++) br += (size_t)gpu_plan_binding_bytes(w->bindings[i].nbytes, true);
        fprintf(stderr, "vram: %d bindings, %.3f GB requested; prefix upload %.3f GB "
                        "(bytes: requested %zu, rounded %zu)\n",
                w->n_bindings, bb / 1e9, w->weights_len / 1e9, bb, br);
    }
    return w;

fail:
    shared_destroy(w);
    return NULL;
}

static gpu_weights *shared_acquire(model_t *m, int max_hd) {
    uint64_t fsize = 0, fino = 0;
    int64_t  fmtime = 0;
    // Every file gets an identity: part 1's (size, inode, mtime) plus, in
    // shared_matches, the part count and total mapped bytes, so a split GGUF's
    // slots share one device copy (the hazard split_guard describes).
    bool have_id = file_id(m->path, &fsize, &fino, &fmtime);
    gpu_weights *w = NULL;
    pthread_mutex_lock(&g_shared_mu);
    if (have_id)
        for (w = g_shared; w; w = w->next)
            if (shared_matches(w, m, fsize, fino, fmtime)) break;
    if (w) {
        w->refs++;
        fprintf(stderr, "gpu: reusing resident weights (%.1f GB, now shared by "
                "%d instances)\n",
                (w->bound ? w->bound_bytes : w->weights_len) / 1e9, w->refs);
    } else {
        w = shared_build(m, max_hd, fsize, fino, fmtime);
        // an entry with no file identity stays private — shared_matches never
        // returns it — but it is listed anyway so the split guard can compare
        // splits across it; shared_release unlinks it normally at refs 0
        if (w) {
            w->no_id = !have_id;
            split_guard(w, m);
            w->next = g_shared;
            g_shared = w;
        }
    }
    pthread_mutex_unlock(&g_shared_mu);
    return w;
}

// One instance's per-layer maximum widths (for constants upload and staging).
typedef struct {
    int q_dim, kv_dim, max_hd, xdim;
    int q35_convdim, q35_mixdim;   // DeltaNet conv and mix widths
} cuda_dims;

// Every refusal that needs no driver: router shapes, per-layer expert counts,
// shared-expert and gate shapes, FFN widths, tensor types. Every weight matmul
// needs a kernel for its quant type (wv may be absent: gemma4's global layers
// reuse the raw K projection as V).
// Generalized MoE routing has no device kernel: k_moe_route is softmax and
// top-k with no bias input, so the backend is refused, not routed wrongly.
// Mamba-2 hybrids run the device SSD scan and conv1d (k_mamba2_*). Dense ones
// offload fully; MoE granitehybrid keeps every bank on the host (its ungated
// shared expert, moe_bank_device_ok).
// qwen35moe composes dense qwen35's trunk, the routed MoE kernels and
// tile_shexp, held by test-cuda-qwen35moe and the real-file cells.
static bool cuda_admit(model_t *m) {
    // TEST-ONLY RUNNER_TEST_GPU_DECLINE=1: the backend declines every model, as it does one it has no path for,
    // so a suite with no device can reach the route a declined model takes (gpu_takes asks this same function)
    {
        const char *dec = getenv("RUNNER_TEST_GPU_DECLINE");
        if (dec && strcmp(dec, "1") == 0) {
            ADMIT_SAY("gpu: declined by RUNNER_TEST_GPU_DECLINE — using CPU\n");
            return false;
        }
    }
    // deepseek2 runs here in both forms of the multi-head latent attention
    // (R4.4.5 c1 naive, c2 absorbed). The q-lora pair (attn_q_a -> norm ->
    // attn_q_b: DeepSeek-V2 and V3, not V2-Lite) has no device path yet
    if (m->deepseek2) {
        bool qlora = false;
        for (int l = 0; l < m->n_layer; l++) qlora = qlora || m->layers[l].wq_a;
        if (qlora) {
            ADMIT_SAY("gpu: deepseek2 with a q-lora (attn_q_a) is not on "
                    "the CUDA backend yet — using CPU\n");
            return false;
        }
    }
    // LatentMoE (Nemotron 3.5 Super and Bolt): the experts run at the latent
    // width between ffn_latent_down and ffn_latent_up, which no device path
    // or host bank here does. Refused by name, ahead of the router checks
    // that refuse these models today, so a router kernel added later cannot
    // admit them at the wrong width.
    if (m->moe_latent > 0) {
        ADMIT_SAY("gpu: LatentMoE (experts at width %d between "
                "ffn_latent_down and ffn_latent_up) has no device path, "
                "running on CPU\n", m->moe_latent);
        return false;
    }
    // An odd attention head width (R6.68.112, model_gpu_odd_head_why): the
    // loader asks it first under --gpu auto, and so does --info fit; a forced
    // --gpu reaches here without that check
    char head_why[200];
    if (model_gpu_odd_head_why(m, head_why, sizeof head_why)) {
        ADMIT_SAY("gpu: %s, running on CPU\n", head_why);
        return false;
    }
    // Per-layer expert widths (Nemotron 3.5 Bolt, which the rule above already
    // refuses): every device expert table and kernel here takes the model's
    // one width. Refused by name, so that no later path admits a narrower
    // layer's bank at the widest width.
    for (int l = 0; l < m->n_layer; l++)
        if (m->layers[l].is_moe && m->layers[l].n_ff_exp > 0 &&
            m->layers[l].n_ff_exp != m->n_ff_exp) {
            ADMIT_SAY("gpu: per-layer expert widths (blk.%d is %d wide, the "
                    "widest %d) have no device path, running on CPU\n", l,
                    m->layers[l].n_ff_exp, m->n_ff_exp);
            return false;
        }
    // The router and the selection bias matter only to a bank the device runs:
    // a host bank (--cpu-moe) is routed by model_moe_ffn_cpu while the device
    // runs the trunk. So these refuse only when a bank is on the device.
    // Every device route clamps at MOE_ROUTE_MAX experts and MOE_MAX_USED
    // picks, so a router past them would answer among a subset of its experts.
    char route_why[200];
    if (m->n_expert > 0 && moe_any_on_device(m) &&
        model_moe_route_why(m->n_expert, m->n_expert_used, MOE_ROUTE_MAX, MOE_MAX_USED,
                            route_why, sizeof route_why)) {
        ADMIT_SAY("gpu: %s, running on CPU (--cpu-moe keeps the experts and "
                "their routing on the host)\n", route_why);
        return false;
    }
    if (m->n_expert > 0 && moe_any_on_device(m) && !model_moe_router_is_plain_any_norm(m)) {
        ADMIT_SAY("gpu: this model's MoE router (gating=%d groups=%d "
                "norm_w=%d scale=%g) has no device kernel, running on CPU "
                "(--cpu-moe keeps the experts and their routing on the host)\n",
                m->expert_gating, m->n_expert_groups, (int)m->expert_norm_w,
                (double)m->expert_w_scale);
        return false;
    }
    for (int l = 0; l < m->n_layer && m->n_expert > 0; l++)
        if (m->layers[l].exp_probs_b && m->layers[l].is_moe &&
            (!moe_on_host(m, l) || moe_hot_on(m, l))) {
            ADMIT_SAY("gpu: MoE selection bias (exp_probs_b) has no "
                    "device kernel, running on CPU (--cpu-moe keeps the "
                    "experts and their routing on the host)\n");
            return false;
        }
    // A pruned model gives a layer fewer experts than the model declares
    // (model.c holds each count inside [n_expert_used, expert_count]); each
    // layer's tables take that layer's count, and scratch sized by the declared
    // count covers every layer.
    // The shared always-on expert runs as tile_shexp, gated by its scalar
    // sigmoid or not; a shape moe_bank_device_ok refuses sends the model to
    // the CPU unless --cpu-moe keeps those banks on the host.
    if (m->n_ff_shexp > 0 && moe_any_on_device(m)) {
        bool ok_shape = true;
        for (int l = 0; ok_shape && l < m->n_layer; l++)
            if (m->layers[l].is_moe && !moe_on_host(m, l) && !moe_bank_device_ok(m, l))
                ok_shape = false;
        if (!ok_shape) {
            ADMIT_SAY("gpu: this shared-expert shape has no device path — "
                    "running on CPU (--cpu-moe keeps it on the host)\n");
            return false;
        }
    }
    // The dense attention output gate (muse-glimmer) rides qwen35's machinery:
    // only the projection into q35_gate is arch-specific. The gate plus sparse
    // MoE (afmoe) stays on the host: it has never run against the identity gates.
    // spark2_5's per-head gate and exact GELU run on the device for the dense
    // FFN. The MoE kernels' ffn_act selector knows SiLU, tanh-GELU and
    // swiglu_oai only, so an expert FFN with the exact GELU stays on the host.
    if (m->ffn_act == ACT_GELU_ERF && m->n_expert > 0) {
        ADMIT_SAY("gpu: experts with the exact GELU are not on the CUDA "
                "backend yet — using CPU\n");
        return false;
    }
    if (m->attn_out_gate && m->n_expert > 0) {
        // afmoe: per-element attention output gate + sparse MoE has no
        // certified device path; running it would be unverified, so the
        // whole model stays on the host.
        ADMIT_SAY("gpu: gated attention with sparse MoE (afmoe) is not "
                "on the CUDA backend yet — using CPU\n");
        return false;
    }
    if (!gpu_tensor_type_ok(m->output)) return false;
    for (int l = 0; l < m->n_layer; l++) {
        layer_t *ly = &m->layers[l];
        // every tensor the device reads: the mixer side always, the dense
        // FFN unless a host bank replaces it (the expert banks are checked
        // below)
        gguf_tensor *mix[LAYER_MIXER_MAX];
        int nmix = layer_mixer_tensors(ly, mix);
        for (int i = 0; i < nmix; i++)
            if (!gpu_tensor_type_ok(mix[i])) return false;
        if (!(m->cpu_moe && ly->is_moe && moe_on_host(m, l)) &&
            (!gpu_tensor_type_ok(ly->w_gate) || !gpu_tensor_type_ok(ly->w_up) ||
             !gpu_tensor_type_ok(ly->w_down))) return false;
        // The architecture publishes this tiny depthwise kernel as F32 in its
        // GGUF contract. Keeping it F32 avoids a second quant decoder in the
        // stateful kernel; an unexpected export falls back safely.
        if (ly->ssm_conv && ly->ssm_conv->type != T_F32) {
            ADMIT_SAY("gpu: tensor %s uses %s; the CUDA recurrent "
                    "kernel requires F32 — using CPU\n", ly->ssm_conv->name,
                    ggml_type_name(ly->ssm_conv->type));
            return false;
        }
    }
    // MoE layers leave the dense gate/up/down NULL, so the loop above never
    // checks the router or the expert weights, yet enc_mv indexes the KT_N
    // kernel tables by their types. Validate them here: an unsupported type
    // would read past the table or launch a NULL function at decode.
    for (int l = 0; l < m->n_layer; l++) {
        layer_t *ly = &m->layers[l];
        // A host-resident bank never reaches a device kernel; an AUTO fit may
        // still promote this layer later, so only a pinned host layer skips.
        if (!ly->is_moe || (moe_on_host(m, l) && m->cpu_moe_layers != CPU_MOE_AUTO &&
                            !moe_hot_on(m, l)))
            continue;
        if (!gpu_tensor_type_ok(ly->ffn_gate_inp)) return false;
        if (ly->moe_split) {
            for (int e = 0; e < ly->n_expert; e++)
                if (!gpu_tensor_type_ok(ly->moe_g[e]) ||
                    !gpu_tensor_type_ok(ly->moe_u[e]) ||
                    !gpu_tensor_type_ok(ly->moe_d[e])) return false;
        } else {
            if (!gpu_tensor_type_ok(ly->ffn_gate_exps) ||
                !gpu_tensor_type_ok(ly->ffn_up_exps) ||
                !gpu_tensor_type_ok(ly->ffn_down_exps)) return false;
        }
    }
    return true;
}

// The driver library loaded and initialized, and a device present.
static bool cuda_open_driver(void) {
    // Deterministic admission-fallback tracer. This fires before driver
    // discovery so CPU-only CI can hold the diagnostic contract for a failure
    // that normally requires an actual CUDA device plus host allocation
    // pressure to reach.
    const char *init_inject = getenv("RUNNER_CUDA_INIT_INJECT_FAILURE");
    if (init_inject && !strcmp(init_inject, "shared-pointer-tables")) {
        fprintf(stderr, "gpu: CUDA shared per-layer pointer-table allocation "
                "failed (injected) — using CPU\n");
        return false;
    }

    if (!cu_load()) {
        fprintf(stderr, "gpu: CUDA driver library is unavailable or incomplete "
                "— using CPU\n");
        return false;
    }
    CUresult init_rc = cu.Init(0);
    if (init_rc != 0) {
        fprintf(stderr, "gpu: CUDA initialization failed: %s — using CPU\n",
                cu_err(init_rc));
        return false;
    }
    prof.on = getenv("RUNNER_CUDA_PROFILE") != NULL;
    int ndev = 0;
    CUresult count_rc = cu.DeviceGetCount(&ndev);
    if (count_rc != 0) {
        fprintf(stderr, "gpu: CUDA device enumeration failed: %s — using "
                "CPU\n", cu_err(count_rc));
        return false;
    }
    if (ndev < 1) {
        fprintf(stderr, "gpu: CUDA reports no devices — using CPU\n");
        return false;
    }
    return true;
}

static void cuda_instance_dims(const model_t *m, cuda_dims *D) {
    // heterogeneous archs (gemma4) vary q/kv widths per layer: size the
    // shared activation buffers to the maxima
    int q_dim = 0, kv_dim = 0, max_hd = 0;
    for (int l = 0; l < m->n_layer; l++) {
        if (model_q_dim(m, l)    > q_dim)  q_dim  = model_q_dim(m, l);
        if (model_kv_dim(m, l)   > kv_dim) kv_dim = model_kv_dim(m, l);
        if (model_head_dim(m, l) > max_hd) max_hd = model_head_dim(m, l);
    }
    int xdim = model_xdim(m, q_dim);
    int q35_convdim = m->qwen35
                    ? 2 * m->ssm.state * m->ssm.groups + m->ssm.inner : 0;
    int q35_mixdim = q35_convdim > 2 * q_dim ? q35_convdim : 2 * q_dim;
    D->q_dim = q_dim;
    D->kv_dim = kv_dim;
    D->max_hd = max_hd;
    D->xdim = xdim;
    D->q35_convdim = q35_convdim;
    D->q35_mixdim = q35_mixdim;
}

static inline bool dev_kv_paged(const gpu_t *g, const model_t *m, int l) {
    return g && g->qsa_paged &&
           model_qsa_indexed_layer(m, l, m->mtp_ready && m->gpu_layers == m->n_layer);
}
// Bulk staging and the per-layer decode tags reuse both host and device
// staging buffers. An untagged device row is never eligible for a hit.
static void qsa_delta_reset(gpu_t *g) {
    if (g->qsa_delta_quota)
        memset(g->h_qsa_touched, 0xFF, sizeof(int) * (size_t)g->qsa_delta_quota * g->qsa_dev_slots);
}

static void qsa_delta_rewind(gpu_t *g, const model_t *m, int pos) {
    if (!g->qsa_delta_quota) return;
    if (pos <= 0) qsa_delta_reset(g);
    else qsa_stage_invalidate(g->h_qsa_touched, g->qsa_delta_quota * g->qsa_dev_slots,
                              pos / m->qsa_ratio, g->h_qsa_grp_cap);
}

static void qsa_delta_invalidate_layer(gpu_t *g, const model_t *m, int layer, int pos, int n) {
    if (!g->qsa_delta_quota) return;
    int slot = m->qsa_slot[layer];
    if (slot < 0 || slot >= g->qsa_dev_slots) return;
    qsa_stage_invalidate(g->h_qsa_touched + (size_t)slot * g->qsa_delta_quota,
                         g->qsa_delta_quota, pos / m->qsa_ratio,
                         n > 0 && pos > 0 ? (pos + n - 1) / m->qsa_ratio + 1 : g->h_qsa_grp_cap);
}

static inline size_t dev_k_byte_off(const gpu_t *g, const model_t *m, int l) {
    if (g && g->dev_koff) return g->dev_koff[l];
    return model_k_byte_off(m, l);
}
static inline size_t dev_v_byte_off(const gpu_t *g, const model_t *m, int l) {
    if (g && g->dev_voff) return g->dev_voff[l];
    return model_v_byte_off(m, l);
}

// R3.82.6: where each row of model_gpu_inst_rows (model.c) lands in an
// instance. The allocation, a refusal's report and the release all read this
// one table, so a buffer cannot be allocated and left off the free list (the
// hyper-connection streams were, until 2026-10-20).
#define MGB_F(ID, FIELD) [ID] = offsetof(gpu_t, FIELD)
static const size_t MGB_OFF[MGB_BATCH_LOGITS] = {
    MGB_F(MGB_KC, kc), MGB_F(MGB_VC, vc), MGB_F(MGB_KVG_TAB, kvg_tab), MGB_F(MGB_KVG_DEV, kvg_dev),
    MGB_F(MGB_KVG_POS, kvg_pos), MGB_F(MGB_PLE, ple), MGB_F(MGB_PLE_G, ple_g), MGB_F(MGB_X, x),
    MGB_F(MGB_XB, xb), MGB_F(MGB_XB2, xb2), MGB_F(MGB_MTP_H, mtp_h), MGB_F(MGB_MTP_PENDING, mtp_pending),
    MGB_F(MGB_MTP_CAT, mtp_cat), MGB_F(MGB_MTP_HID, mtp_hid), MGB_F(MGB_MTP_EN, mtp_en),
    MGB_F(MGB_MTP_HN, mtp_hn), MGB_F(MGB_MTP_ROWS, mtp_rows), MGB_F(MGB_SNAP_STATE, snap_state),
    MGB_F(MGB_SNAP_HIST, snap_hist), MGB_F(MGB_X_HC, x_hc), MGB_F(MGB_HC_XN, hc_xn),
    MGB_F(MGB_HC_GATE, hc_gate), MGB_F(MGB_HC_LO, hc_lo), MGB_F(MGB_HC_INJECT, hc_inject),
    MGB_F(MGB_SPLITK, splitk), MGB_F(MGB_Q, q), MGB_F(MGB_KT, kt), MGB_F(MGB_VT, vt),
    MGB_F(MGB_MLA_BUF, mla_buf), MGB_F(MGB_HB, hb), MGB_F(MGB_HB2, hb2), MGB_F(MGB_Q8X_Q, q8x_q),
    MGB_F(MGB_Q8X_D, q8x_d), MGB_F(MGB_SHEXP_IN, shexp_in), MGB_F(MGB_SHEXP_G, shexp_g),
    MGB_F(MGB_SHEXP_U, shexp_u), MGB_F(MGB_SHEXP_O, shexp_o), MGB_F(MGB_SHEXP_GATE, shexp_gate),
    MGB_F(MGB_ATT, att), MGB_F(MGB_VCOL_POS, vcol_pos), MGB_F(MGB_VCOL_KCP, vcol_kcp),
    MGB_F(MGB_VCOL_VCP, vcol_vcp), MGB_F(MGB_ATTN_PART, attn_part), MGB_F(MGB_LOGITS, logits),
    MGB_F(MGB_XSC, xsc), MGB_F(MGB_XH, xh), MGB_F(MGB_I8_XQ, i8_xq), MGB_F(MGB_I8_XD, i8_xd),
    MGB_F(MGB_I8_XS, i8_xs), MGB_F(MGB_POS_DEV, pos_dev), MGB_F(MGB_Q35_MIX, q35_mix),
    MGB_F(MGB_Q35_CV, q35_cv), MGB_F(MGB_Q35_Z, q35_z), MGB_F(MGB_Q35_BETA, q35_beta),
    MGB_F(MGB_Q35_ALPHA, q35_alpha), MGB_F(MGB_Q35_GATE, q35_gate), MGB_F(MGB_Q35_HIST, q35_hist),
    MGB_F(MGB_Q35_STATE, q35_state), MGB_F(MGB_Q35_HIST_PREV, q35_hist_prev),
    MGB_F(MGB_Q35_STATE_PREV, q35_state_prev), MGB_F(MGB_MAMBA_PROJ, mamba_proj),
    MGB_F(MGB_MAMBA_XBC, mamba_xBC), MGB_F(MGB_MAMBA_Y, mamba_y), MGB_F(MGB_MAMBA_CONV, mamba_conv),
    MGB_F(MGB_MAMBA_STATE, mamba_state), MGB_F(MGB_MAMBA_CONV_PREV, mamba_conv_prev),
    MGB_F(MGB_MOE_LOGITS, moe_logits), MGB_F(MGB_MOE_EOUT, moe_eout), MGB_F(MGB_MOE_SEL, moe_sel),
    MGB_F(MGB_MOE_SELW, moe_selw), MGB_F(MGB_MOE_HB, moe_hb), MGB_F(MGB_MOE_HB2, moe_hb2),
    MGB_F(MGB_MOE_GATH, moe_gath), MGB_F(MGB_MOE_DOUT, moe_dout), MGB_F(MGB_MOE_GIDX, moe_gidx),
    MGB_F(MGB_MOE_GW, moe_gw), MGB_F(MGB_MOE_HOT_SEL, moe_hot_sel), MGB_F(MGB_REPLAY_TAB, replay_tab),
    MGB_F(MGB_REPLAY_CNT, replay_cnt), MGB_F(MGB_MOE_GPOS, moe_gpos), MGB_F(MGB_MOE_GSEL, moe_gsel),
    MGB_F(MGB_MOE_SLOTS, moe_slots), MGB_F(MGB_MOE_LQ, moe_lq), MGB_F(MGB_MOE_LSC, moe_lsc),
    MGB_F(MGB_MOE_LFLAG, moe_lflag), MGB_F(MGB_MOE_LSEL0, moe_lsel0), MGB_F(MGB_G_SCR, g_scr),
    MGB_F(MGB_QSA_KRAW, qsa_kraw), MGB_F(MGB_QSA_KGRP, qsa_kgrp), MGB_F(MGB_QSA_Q, qsa_q),
    MGB_F(MGB_QSA_K, qsa_k), MGB_F(MGB_QSA_SC, qsa_sc), MGB_F(MGB_QSA_KEEP, qsa_keep),
    MGB_F(MGB_QSA_CG, qsa_cg), MGB_F(MGB_QSA_CUT, qsa_cut), MGB_F(MGB_QSA_GAP, qsa_gap),
    MGB_F(MGB_QSA_MASKED, qsa_masked), MGB_F(MGB_QSA_FAULT, qsa_fault),
    MGB_F(MGB_QSA_STAGE_K, qsa_stage_k), MGB_F(MGB_QSA_STAGE_V, qsa_stage_v),
    MGB_F(MGB_QSA_KV_NEW_K, qsa_kv_new_k), MGB_F(MGB_QSA_KV_NEW_V, qsa_kv_new_v),
    MGB_F(MGB_QSA_ROW_MAP, qsa_row_map), MGB_F(MGB_QSA_ROW_POS, qsa_row_pos),
    MGB_F(MGB_QSA_ROW_LEN, qsa_row_len), MGB_F(MGB_QSA_POS0, qsa_pos0),
    MGB_F(MGB_PLE4_WORK, ple4_work), MGB_F(MGB_PLE4_HIST, ple4_hist),
};
#undef MGB_F
static inline CUdeviceptr *mgb_field(gpu_t *g, model_gpu_buf id) {
    return (CUdeviceptr *)((char *)g + MGB_OFF[id]);
}

// The KV gather's per-layer table (R3.4.1), host side: each device layer's
// K and V offsets and row bytes, and where its slice lands in a gathered row
// (*row_bytes, the whole row). NULL leaves the gather off, as it always did.
static kvg_entry *kv_gather_table(model_t *m, int n, size_t *row_bytes) {
    kvg_entry *t = calloc((size_t)n, sizeof(kvg_entry));
    if (!t) return NULL;
    size_t at = 0;
    for (int l = 0; l < n; l++) {
        t[l].koff = model_k_byte_off(m, l);
        t[l].voff = model_v_byte_off(m, l);
        t[l].krow = (unsigned)model_k_row_bytes(m, l);
        t[l].vrow = (unsigned)model_v_row_bytes_own(m, l);   // 0: V is K's table
        t[l].ring = model_kv_is_ring(m, l) ? m->kv_ring : 0;
        t[l].stage = (unsigned)at;
        at += t[l].krow + t[l].vrow;
    }
    *row_bytes = at;
    return t;
}

// R3.82.6: this instance's shape for model_gpu_inst_rows: its widths, its
// window and every decision a row depends on (the device, the switches, the
// routes it takes), made once, here, before anything is allocated. The host
// tables two rows are copied from (the KV gather's, the MoE replay's) are made
// here too; a replay table that cannot be made fails the instance, as before.
static bool cuda_instance_shape(model_t *m, gpu_t *g, const cuda_dims *D,
                                model_gpu_inst_shape *S, int **replay_tab) {
    (void)D;
    *replay_tab = NULL;
    const bool mtp_dev = m->mtp_ready && m->gpu_layers == m->n_layer;
    int n_dev = m->gpu_layers + (mtp_dev ? 1 : 0);
    uint64_t k_bytes = 0, v_bytes = 0;
    if (g->qsa_paged) {
        g->dev_koff = calloc((size_t)(m->n_layer + 1), sizeof(size_t));
        g->dev_voff = calloc((size_t)(m->n_layer + 1), sizeof(size_t));
        if (!g->dev_koff || !g->dev_voff) return false;
        for (int l = 0; l < n_dev; l++) {
            int own = model_kv_owner(m, l);
            if (own != l) {
                g->dev_koff[l] = g->dev_koff[own];
                g->dev_voff[l] = g->dev_voff[own];
                continue;
            }
            g->dev_koff[l] = (size_t)k_bytes;
            g->dev_voff[l] = (size_t)v_bytes;
            if (dev_kv_paged(g, m, l)) continue;
            size_t rows = (size_t)(model_kv_is_ring(m, l) ? m->kv_ring : m->n_ctx);
            k_bytes += (uint64_t)(rows * model_k_row_bytes(m, l));
            v_bytes += (uint64_t)(rows * model_v_row_bytes_own(m, l));
        }
    } else {
        k_bytes = model_k_boundary_bytes(m, n_dev);
        v_bytes = model_v_boundary_bytes(m, n_dev);
    }
    g->dev_kv_bytes = (size_t)(k_bytes + (model_kv_v_shared(m) ? 0 : v_bytes));
    bool kvg_on = false;
    uint64_t kvg_row = 0;
    if (gpu_kv_gather_on() && g->sw->f_kv_gather && m->gpu_layers >= 1 && !g->qsa_paged) {
        size_t at = 0;
        kvg_entry *t = kv_gather_table(m, m->gpu_layers, &at);
        if (t) {
            g->h_kvg_tab = t;
            g->kvg_bytes = at;
            kvg_on = true;
            kvg_row = at;
        }
    }
    bool q8x_on = gpu_q8x_on();
    if (q8x_on) {
        // R3.84: RUNNER_CUDA_Q8X is narrowed to IQ3_S only (+22% decode).
        // Print one notice when set on a model holding any retired Q8X type.
        bool has_q4k = false, has_q80 = false, has_iq3xxs = false, has_iq4xs = false;
        for (uint64_t ti = 0; ti < m->gf.n_tensors; ti++) {
            const gguf_tensor *t = &m->gf.tensors[ti];
            if (t->n_dims < 2) continue;
            if (t->type == T_Q4_K)    has_q4k = true;
            if (t->type == T_Q8_0)    has_q80 = true;
            if (t->type == T_IQ3_XXS) has_iq3xxs = true;
            if (t->type == T_IQ4_XS)  has_iq4xs = true;
        }
        if (has_q4k || has_q80 || has_iq3xxs || has_iq4xs) {
            char types[64] = "";
            size_t n = 0;
            const struct { bool has; const char *name; } rt[] = {
                { has_q4k, "Q4_K" }, { has_q80, "Q8_0" },
                { has_iq3xxs, "IQ3_XXS" }, { has_iq4xs, "IQ4_XS" },
            };
            for (size_t i = 0; i < sizeof(rt) / sizeof(*rt); i++)
                if (rt[i].has) {
                    int wr = snprintf(types + n, sizeof(types) - n, "%s%s",
                                      n ? ", " : "", rt[i].name);
                    if (wr > 0 && (size_t)wr < sizeof(types) - n) n += (size_t)wr;
                }
            fprintf(stderr, "notice: RUNNER_CUDA_Q8X: Q4_K, Q8_0, IQ3_XXS and IQ4_XS kernels were retired in R3.84; "
                    "RUNNER_CUDA_Q8X applies to IQ3_S only (this model has %s, which run the default route)\n",
                    types);
        }
    }
    bool shexp_on = m->n_ff_shexp > 0 && moe_any_on_device(m);
    bool tc2_on = g->sw->f_x_half && tc2_can_run(g);
    bool i8_on = tc2_on && gpu_i8_on();
    bool replay_on = false;
    uint64_t replay_cells = 0;
    bool twin_on = false, limb_on = false;
    if (m->n_expert > 0) {
        g->moe_renorm = m->expert_norm_w ? 1 : 0;
        if (model_moe_replay_on()) {
            int np = 0;
            int *tab = model_moe_replay_table(m->n_layer, m->n_expert_used, &np);
            if (!tab) return false;
            g->replay_npos = np;
            g->replay_nlayer = m->n_layer;
            *replay_tab = tab;
            replay_on = true;
            replay_cells = (uint64_t)np * (uint64_t)m->n_layer * (uint64_t)m->n_expert_used;
        }
        g->route_trace = model_moe_trace_on();
        g->moe_fused_ok = moe_fused_eligible(m);
        int eager = g_moe_eager_force;   // one read: a test may set it meanwhile
        if (eager >= 0) {
            if (eager) g->moe_fused_ok = false;
        } else if (getenv("RUNNER_MOE_EAGER")) {
            g->moe_fused_ok = false;
        }
        // Preserve the host softmax and expert order of Qwen4 Q2_K. Device
        // expf can flip later picks on this file. Keep the explicit eager
        // override as a control with the original per-expert launches.
        if (!g->moe_fused_ok && eager < 0 && !getenv("RUNNER_MOE_EAGER") &&
            m->ad->id == ARCH_QWEN4EXP) {
            for (int l = 0; l < m->n_layer; l++)
                if (qwen4_q2_slots_has_q2(&m->layers[l]) && !moe_on_host(m, l))
                    g->moe_q2_slots = true;
        }
        g->moe_grouped_ok = moe_grouped_eligible(m);
        g->moe_twin_ok = (g->moe_fused_ok || g->moe_q2_slots) && moe_twin_eligible(m, g->sw);
        twin_on = g->moe_twin_ok;
        char lwhy[192];
        const char *lno = moe_limb_decline(m, g, lwhy, sizeof lwhy);
        g->moe_limb_avail = !lno;
        if (lno && m->moe_gemma) moe_limb_say(lno);
        limb_on = g->moe_limb_avail;
        g->moe_limb_ok = g->moe_limb_avail;
    }
    model_gpu_base_shape(m, (uint64_t)model_rec_count(m), (uint64_t)g->win,
                         (uint64_t)m->n_ctx, (uint64_t)m->n_batch,
                         mtp_dev, mtp_dev && m->qwen35 && cu.MemcpyDtoDAsync != NULL,
                         shexp_on, tc2_on, i8_on, q8x_on,
                         kvg_on, twin_on, limb_on, m->moe_hot_n != NULL,
                         replay_on, replay_cells,
                         k_bytes, v_bytes, (uint64_t)m->gpu_layers, kvg_row,
                         g->qsa_plan.live ? &g->qsa_plan : NULL, S);
    if (g->sw->ple4_weights) {
        uint64_t shared;
        model_gpu_ple4_fit(m, S, 1, UINT64_MAX, &shared);
    }
    // Mirror shape widths back into gpu_t runtime fields.
    if (S->moe_hot) g->hot_xdim = (int)S->xdim;
    if (S->mtp_snap) g->snap_rows = (int)S->snap_rows;
    if (S->q8x) g->q8x_cap = (int)S->q8x_cap;
    if (S->tc2) g->xh_cap = (int)S->xh_cap;
    if (S->i8)  g->i8_cap = (int)S->xh_cap;
    g->qsa_dev_slots = (int)S->qsa_dev_slots;
    if (S->qsa_paged) {
        g->qsa_stage_k_row = (size_t)S->qsa_stage_k_row;
        g->qsa_stage_v_row = (size_t)S->qsa_stage_v_row;
    }
    if (S->limb) {
        g->moe_lin = (int)(S->n_embd > S->n_ff_exp ? S->n_embd : S->n_ff_exp);
        g->moe_lcols = (int)(S->win > S->moe_used ? S->win : S->moe_used);
    }
    if (getenv("RUNNER_DEBUG_VRAM")) model_gpu_shape_print("gpu-init", S);
    return true;
}

// R3.82.6: the last instance this process could not allocate, for the caller
// that has to say so (a server slot, gpu_instance_shortfall)
static struct {
    _Atomic bool set;
    uint64_t need, free_bytes, refused;
    model_gpu_buf what;
} g_shortfall;
static _Atomic int g_inst_seq;   // instances begun (RUNNER_TEST_GPU_INSTANCE_OOM counts them)

bool gpu_instance_shortfall(uint64_t *need, uint64_t *free_bytes,
                            const char **what, uint64_t *what_bytes) {
    if (!g_shortfall.set) return false;
    if (need) *need = g_shortfall.need;
    if (free_bytes) *free_bytes = g_shortfall.free_bytes;
    if (what) *what = model_gpu_buf_name(g_shortfall.what);
    if (what_bytes) *what_bytes = g_shortfall.refused;
    return true;
}

void gpu_cuda_plan_switches(bool *tc2_forced_out, bool *tc2_off_out,
                            bool *sm80_on_out, bool *i8_on_out,
                            bool *q8x_on_out, bool *kvg_on_out,
                            bool *eager_out, int *limb_req_out) {
    if (tc2_forced_out) *tc2_forced_out = tc2_forced();
    if (tc2_off_out)    *tc2_off_out = !gpu_tc2_on();
    if (sm80_on_out)    *sm80_on_out = gpu_sm80_on();
    if (i8_on_out)      *i8_on_out = gpu_i8_on();
    if (q8x_on_out)     *q8x_on_out = gpu_q8x_on();
    if (kvg_on_out)     *kvg_on_out = gpu_kv_gather_on();
    if (eager_out) {
        int ef = g_moe_eager_force;
        *eager_out = ef >= 0 ? (ef != 0) : (getenv("RUNNER_MOE_EAGER") != NULL);
    }
    if (limb_req_out)   *limb_req_out = moe_limb_request();
}

// Every row of the table, in its order. A refusal says what this instance
// needed in all and what was free when it began; its rows so far are freed
// with the instance (gpu_ctx_free reads the same table). The test seam
// RUNNER_TEST_GPU_INSTANCE_OOM=K refuses the K-th instance this process begins
// at its last row, as out of memory, without allocating it.
static bool cuda_alloc_instance(gpu_t *g, const model_gpu_inst_shape *S) {
    model_gpu_row r[MGB_COUNT];
    const int n = model_gpu_inst_rows(S, r);
    uint64_t need = 0;
    for (int i = 0; i < n; i++) need += r[i].bytes;
    size_t free0 = 0, total0 = 0;
    if (cu.MemGetInfo(&free0, &total0) != 0) free0 = 0;
    const int seq = ++g_inst_seq;
    const char *oom = getenv("RUNNER_TEST_GPU_INSTANCE_OOM");
    const int oom_at = oom && *oom ? atoi(oom) : 0;
    for (int i = 0; i < n; i++) {
        CUresult rc = oom_at == seq && i == n - 1
                    ? (CUresult)2   // CUDA_ERROR_OUT_OF_MEMORY
                    : cu.MemAlloc(mgb_field(g, r[i].id), (size_t)r[i].bytes);
        if (rc != 0) {
            g_shortfall.need = need;
            g_shortfall.free_bytes = free0;
            g_shortfall.refused = r[i].bytes;
            g_shortfall.what = r[i].id;
            g_shortfall.set = true;
            fprintf(stderr, "gpu: this instance's device buffers need %.1f MB and %.1f MB was free when it "
                            "began; %s (%.2f MB) was refused: %s\n", need / 1e6, free0 / 1e6,
                    model_gpu_buf_name(r[i].id), r[i].bytes / 1e6, cu_err(rc));
            return false;
        }
        if (S->qsa_paged && r[i].id == MGB_ATTN_PART)
            g->qsa_pack_dev_bytes = (size_t)r[i].bytes;
    }
    return true;
}

// What the rows need once they exist: the KV and recurrent zeros (a stateful
// split's stand-in KV is 0xFF, NaN in every format), the gather and replay
// tables, the host staging, and the V-is-K alias.
static bool cuda_fill_instance(model_t *m, gpu_t *g, const model_gpu_inst_shape *S,
                               int *replay_tab) {
    const size_t k_alloc = S->k_bytes ? S->k_bytes : 256, v_alloc = S->v_bytes ? S->v_bytes : 256;
    CK(cu.MemsetD8(g->kc, S->k_bytes ? 0 : 0xFF, k_alloc));
    if (S->v_shared) g->vc = g->kc;
    else CK(cu.MemsetD8(g->vc, S->v_bytes ? 0 : 0xFF, v_alloc));
    if (S->kvg) {
        // KVG_ROWS rows of staging: a forward of up to that many rows (a
        // verify round, a short prompt) gathers each row's slice into its own
        const size_t st = (size_t)(S->kvg_row * S->kvg_rows);
        CK(cu.MemcpyHtoD(g->kvg_tab, g->h_kvg_tab, sizeof(kvg_entry) * (size_t)S->kvg_layers));
        if (cu.MemAllocHost && cu.MemAllocHost(&g->kvg_host, st ? st : 1) == 0) g->kvg_pinned = true;
        else g->kvg_host = malloc(st ? st : 1);
        if (!g->kvg_host) goto fail;
    }
    if (S->mtp) CK(cu.MemsetD8(g->mtp_pending, 0, sizeof(float) * (size_t)S->mtp_hcd));
    if (S->qsa_dev_slots > 0) {
        const size_t kcap = (size_t)(S->qsa_kraw_cap ? S->qsa_kraw_cap : S->n_ctx);
        CK(cu.MemsetD8(g->qsa_kraw, 0, sizeof(float) * (size_t)S->qsa_dev_slots * kcap * (size_t)S->qsa_dim));
        CK(cu.MemsetD8(g->qsa_kgrp, 0, sizeof(float) * (size_t)(S->qsa_dev_slots * S->qsa_groups * S->qsa_dim)));
        if (S->qsa_paged) {
            const size_t sr = (size_t)S->qsa_stage_rows;
            const size_t st_kb = sr * (size_t)S->qsa_stage_k_row;
            const size_t st_vb = sr * (size_t)S->qsa_stage_v_row;
            const size_t ssub = (size_t)(S->qsa_score_sub ? S->qsa_score_sub : S->att_cols);
            const size_t max_att = (size_t)S->qsa_max_attend;
            const size_t Gq = (size_t)S->qsa_groups;
            CK(cu.MemsetD8(g->qsa_pos0, 0, sizeof(int) * 2));
            // Reuse the host stage as the pinned frame and the idle split
            // attention partials as its device destination. Both sizes come
            // from the existing allocation shape, so the cache quota stays put.
            const size_t stage_bytes = st_kb + st_vb;
            const size_t pack_bytes = max_att * (sizeof(uint32_t) +
                                                S->qsa_stage_k_row + S->qsa_stage_v_row);
            const char *delta = getenv("RUNNER_TEST_QSA_DELTA_CACHE");
            void *pinned = NULL;
            if (!(delta && !strcmp(delta, "0")) && pack_bytes <= stage_bytes &&
                pack_bytes <= g->qsa_pack_dev_bytes && cu.MemAllocHost && cu.MemFreeHost &&
                cu.MemcpyHtoDAsync && cu.StreamSynchronize) {
                int quota = qsa_stage_quota((int)sr, m->qsa_ratio, g->qsa_dev_slots,
                                             m->qsa_budget / m->qsa_ratio);
                if (quota && cu.MemAllocHost(&pinned, stage_bytes) == 0)
                    g->qsa_delta_quota = quota;
            }
            g->h_qsa_stage_k = g->qsa_delta_quota ? pinned : malloc(stage_bytes ? stage_bytes : 1);
            g->h_qsa_stage_v = g->h_qsa_stage_k ? g->h_qsa_stage_k + st_kb : NULL;
            g->h_qsa_keep    = malloc(ssub * Gq);
            g->h_qsa_row_map = malloc(sizeof(int) * ssub * max_att);
            g->h_qsa_row_pos = malloc(sizeof(int) * ssub * max_att);
            g->h_qsa_row_len = malloc(sizeof(int) * ssub);
            g->h_qsa_grp_cap = (int)Gq;
            g->h_qsa_grp_slot = malloc(sizeof(int) * (Gq ? Gq : 1));
            g->h_qsa_touched  = malloc(sizeof(int) * (sr ? sr : 1));
            if (!g->h_qsa_stage_k || !g->h_qsa_stage_v || !g->h_qsa_keep ||
                !g->h_qsa_row_map || !g->h_qsa_row_pos || !g->h_qsa_row_len ||
                !g->h_qsa_grp_slot || !g->h_qsa_touched) {
                fprintf(stderr, "gpu: CUDA QSA paged host staging allocation failed: using CPU\n");
                goto fail;
            }
            if (Gq) memset(g->h_qsa_grp_slot, 0xFF, sizeof(int) * Gq);
            qsa_delta_reset(g);
        }
    }
    if (S->qwen35) {
        const size_t hist = sizeof(float) * (size_t)(S->q35_hist ? S->q35_hist : 1);
        const size_t state = sizeof(float) * (size_t)S->q35_state;
        CK(cu.MemsetD8(g->q35_hist, 0, hist));
        CK(cu.MemsetD8(g->q35_state, 0, state));
        CK(cu.MemsetD8(g->q35_hist_prev, 0, hist));
        CK(cu.MemsetD8(g->q35_state_prev, 0, state));
    }
    if (S->mamba) {
        const size_t conv = sizeof(float) * (size_t)(S->mamba_conv ? S->mamba_conv : 1);
        CK(cu.MemsetD8(g->mamba_conv, 0, conv));
        CK(cu.MemsetD8(g->mamba_state, 0, 2 * sizeof(float) * (size_t)S->mamba_state));
        CK(cu.MemsetD8(g->mamba_conv_prev, 0, conv));
        g->rec_cur = g->rec_prev = 0;
    }
    if (S->n_expert > 0) {
        const size_t wu = (size_t)S->win * (size_t)S->moe_used;
        // expert-grouped prefill staging, host mirrors
        g->h_moe_sel  = malloc(sizeof(int)   * wu);
        g->h_moe_selw = malloc(sizeof(float) * wu);
        g->h_moe_gidx = malloc(sizeof(int)   * wu);
        g->h_moe_gw   = malloc(sizeof(float) * wu);
        if (!g->h_moe_sel || !g->h_moe_selw || !g->h_moe_gidx || !g->h_moe_gw) {
            fprintf(stderr, "gpu: CUDA MoE host staging allocation failed "
                    "— using CPU\n");
            goto fail;
        }
        if (S->moe_hot) {
            g->h_hot_sel   = malloc(sizeof(int)   * wu);
            g->h_hot_x     = malloc(sizeof(float) * (size_t)S->win * g->hot_xdim);
            g->h_hot_terms = malloc(sizeof(float) * wu * m->n_embd);
            if (!g->h_hot_sel || !g->h_hot_x || !g->h_hot_terms) {
                fprintf(stderr, "gpu: CUDA RUNNER_MOE_HOT host staging allocation "
                        "failed — using CPU\n");
                goto fail;
            }
        }
        if (S->replay) {
            const size_t cells = (size_t)S->replay_cells;
            if ((cells && cu.MemcpyHtoD(g->replay_tab, replay_tab, sizeof(int) * cells) != 0) ||
                cu.MemsetD8(g->replay_cnt, 0, sizeof(unsigned) * 3) != 0)
                goto fail;
        }
        if (S->twin) {
            g->h_moe_gpos = malloc(sizeof(int) * wu);
            g->h_moe_gsel = malloc(sizeof(int) * wu);
            if (!g->h_moe_gpos || !g->h_moe_gsel) g->moe_twin_ok = false;
        }
        if (S->limb) CK(cu.MemsetD8(g->moe_lsel0, 0, sizeof(int) * (size_t)g->moe_lcols));
    }
    return true;
fail:
    return false;
}

// Whether a qwen35 model's one-token decode may replay a captured graph
// (RUNNER_CUDA_GRAPH_RECUR=0 keeps it eager, an A/B control).
static bool cuda_graph_recur_on(void) {
    static _Atomic int on = -1;
    if (on < 0) { const char *e = getenv("RUNNER_CUDA_GRAPH_RECUR"); on = !(e && *e && strcmp(e, "0") == 0); }
    return on == 1;
}

// An attention layer with no V projection (gemma4's global layers) builds V
// as zero plus K. On the instance's stream the zeroing is a memset node a
// decode graph can capture, where the synchronous cuMemsetD8 forced an eager
// decode; same bytes either way. A driver without cuMemsetD8Async keeps the
// synchronous call. Other layers without wv keep their own rules.
static bool v_from_k_capturable(const model_t *m, int l) {
    const layer_t *ly = &m->layers[l];
    return cu.MemsetD8Async && !ly->wv && !ly->recurrent && !ly->skip_mixer &&
           !(m->l_no_attn && m->l_no_attn[l]);
}

// The stream graphs are captured on, and whether this model can be captured.
static void cuda_plan_graphs(model_t *m, gpu_t *g) {
    if ((cu_graphs_ok() || (g->ple4_work && cu.StreamCreate && cu.StreamDestroy && cu.StreamSynchronize)) &&
        cu.StreamCreate(&g->stream, 0) != 0)
        g->stream = NULL;
    if (m->hyper_conn) {
        g->hc_pair = !getenv("RUNNER_TEST_QWEN4_SPEED_SPLIT_HC");
        g->hc_check = getenv("RUNNER_TEST_QWEN4_SPEED_CHECK") != NULL;
    }
    // What keeps a decode graph off. gemma4's V copy without an async memset
    // is synchronous. MoE with device routing (moe_fused_ok) captures; the
    // eager fallback reads router logits back mid-forward and cannot.
    // Recurrent steps capture where they are launches on buffers fixed for the
    // instance, advanced in place, with the rollback copy taken before the
    // forward: qwen35 (with routed experts too: its banks hold no recurrent
    // state) and the dense Mamba-2 hybrids. qwen4exp (host steps between
    // layers) and the Mamba-2 hybrids with experts stay eager.
    // RUNNER_CUDA_GRAPH_RECUR=0 keeps every recurrent family eager.
    bool mamba_dense = (m->granite_hybrid || m->nemotron_h) && m->n_expert == 0;
    bool recur_graph = (m->qwen35 || mamba_dense) && !m->hyper_conn && cuda_graph_recur_on();
    // each rule names itself (graph_why), so a gate that requires the graph
    // (RUNNER_REQUIRE_GRAPH_CAPTURE) can tell eager by design from a failure
    // The three per-layer rules, the same union as before; which one names the
    // layer goes most specific first, so a recurrent layer (no V projection by
    // nature) is called recurrent and not V-less.
    const char *why = NULL;
    for (int l = 0; l < m->gpu_layers && !why; l++) {
        const layer_t *ly = &m->layers[l];
        bool vless = !ly->wv && !(ly->recurrent && recur_graph) &&
                     !(ly->skip_mixer && recur_graph) && !v_from_k_capturable(m, l);
        if (ly->recurrent && !recur_graph)
            why = "a recurrent layer of a family whose decode is not captured (or RUNNER_CUDA_GRAPH_RECUR=0)";
        else if (ly->is_moe && !g->moe_fused_ok)
            why = "MoE routing read back to the host mid-forward (the eager MoE path)";
        else if (vless && ly->skip_mixer)
            why = "an MLP-only block of a hybrid whose decode is not captured";
        else if (vless && m->l_no_attn && m->l_no_attn[l])
            why = "a block whose attention was removed (--remove-sublayer)";
        else if (vless)
            why = "a layer without a V projection that is not built on the stream (a synchronous memset)";
    }
    // RUNNER_DEBUG_MOE prints the first routings' choices, read back to the
    // host inside the fused decode forward: a capture cannot record that
    // (the R6.68.15 audit), so the debug run decodes eagerly
    if (!why && m->n_expert > 0 && moe_any_on_device(m) && getenv("RUNNER_DEBUG_MOE"))
        why = "RUNNER_DEBUG_MOE reads the routing back to the host";
    if (!why && m->qwen35 && !recur_graph)
        why = "a qwen35 file whose decode is not captured (hyper-connections, or RUNNER_CUDA_GRAPH_RECUR=0)";
    if (!why && moe_any_on_host(m)) why = "experts on the host";
    // RUNNER_MOE_REPLAY / RUNNER_MOE_TRACE: each routing takes its position
    // from the host, and a trace reads it back, so neither is captured
    if (!why && (g->replay_tab || g->route_trace)) why = "RUNNER_MOE_REPLAY or RUNNER_MOE_TRACE";
    if (!why && g->ple4_work) why = "Qwen4 PLE history advances outside graph capture";
    if (!why && m->qsa) why = "Qwen4 sparse attention (dynamic group boundary and keep-mask launches)";
    if (why) { g->graph_bad = true; g->graph_why = why; }
}

// Host staging for the per-layer embeddings, the residual and the logits.
static bool cuda_alloc_host_staging(model_t *m, gpu_t *g) {
    if (m->n_embd_ple > 0) {
        size_t per_tok = (size_t)m->n_layer * m->n_embd_ple;
        g->h_ple     = malloc(sizeof(float) * (size_t)g->win * per_tok);
        g->h_ple_tmp = malloc(sizeof(float) * per_tok);
        if (!g->h_ple || !g->h_ple_tmp) {
            fprintf(stderr, "gpu: CUDA per-layer embedding host staging "
                    "allocation failed — using CPU\n");
            goto fail;
        }
    }
    g->h_x      = malloc(sizeof(float) * (size_t)g->win * m->n_embd);
    g->h_logits = malloc(sizeof(float) * (size_t)(m->spec_batch > 0 ? m->spec_batch : 1) * m->n_vocab);
    if (m->n_expert > 0) {
        size_t r_rows = g->moe_q2_slots && g->win > GPU_SMALL_BATCH
                      ? (size_t)g->win
                      : (size_t)(GPU_SMALL_BATCH > 1 ? GPU_SMALL_BATCH : 1);
        g->h_moe_logits = malloc(sizeof(float) * (size_t)m->n_expert * r_rows);
    }
    if (!g->h_x || !g->h_logits ||
        (m->n_expert > 0 && !g->h_moe_logits)) {
        fprintf(stderr, "gpu: CUDA host activation staging allocation "
                "failed — using CPU\n");
        goto fail;
    }
    return true;
fail:
    return false;
}

static void cuda_report_init(model_t *m, gpu_t *g) {
    char name[128] = "CUDA GPU";
    cu.DeviceGetName(name, sizeof(name), g->sw->dev);
    if (m->cpu_moe) {
        int on_host = 0, moe_tot = 0;
        for (int l = 0; l < m->n_layer; l++) {
            if (!m->layers[l].is_moe) continue;
            moe_tot++;
            if (moe_on_host(m, l)) on_host++;
        }
        fprintf(stderr, "gpu: CUDA backend on %s (%d/%d attention layers, "
                "%.1f GB in VRAM; %d/%d expert layers on CPU)\n", name,
                m->gpu_layers, m->n_layer, g->sw->bound_bytes / 1e9,
                on_host, moe_tot);
    }
    else if (m->gpu_layers < m->n_layer)
        fprintf(stderr, "gpu: CUDA backend on %s (%d/%d layers, %.1f GB in "
                "VRAM; CPU runs the rest)\n", name, m->gpu_layers, m->n_layer,
                (g->sw->bound ? g->sw->bound_bytes : g->sw->weights_len) / 1e9);
    else
        fprintf(stderr, "gpu: CUDA backend on %s (%.1f GB weights in VRAM)\n",
                name, g->sw->weights_len / 1e9);
    // the number Phase 5 is judged on: with weights shared, a second slot
    // should cost only its KV cache and activation scratch
    tc_scalar_notice(m);
    size_t vfree = 0, vtotal = 0;
    if (cu.MemGetInfo(&vfree, &vtotal) == 0)
        fprintf(stderr, "gpu: VRAM %.2f GB free of %.2f GB after init "
                "(charge %.2f GB: %.2f GB table + %.2f MB driver allowance this instance)\n",
                vfree / 1e9, vtotal / 1e9,
                (double)(g->sw->inst_raw + g->sw->inst_allow) / 1e9,
                (double)g->sw->inst_raw / 1e9,
                (double)g->sw->inst_allow / 1e6);
    if (g->qsa_plan.live) {
        double idx_dev = (double)(g->qsa_plan.dev_qsa_fixed +
                                  (uint64_t)g->win * g->qsa_plan.dev_qsa_per_col) / 1048576.0;
        double idx_host = (double)g->qsa_plan.host_qsa_bytes / 1048576.0;
        double qbud = (double)g->qsa_plan.vram_budget / 1e9;
        if (g->qsa_paged)
            fprintf(stderr, "gpu: QSA K/V paged (stage %d rows, %.1f MiB VRAM; "
                    "index %.1f MiB VRAM + %.1f MiB host; budget %.2f GB; %s)\n",
                    g->qsa_plan.stage_rows, (double)g->qsa_plan.stage_kv_bytes / 1048576.0,
                    idx_dev, idx_host, qbud, g->qsa_plan.why ? g->qsa_plan.why : "auto");
        else
            fprintf(stderr, "gpu: QSA K/V resident (index %.1f MiB VRAM + %.1f MiB host; "
                    "budget %.2f GB; %s)\n",
                    idx_dev, idx_host, qbud, g->qsa_plan.why ? g->qsa_plan.why : "auto");
    }
}

// Release the host pages of what the device now holds. An upload copies its
// tensors out of the read-only file mapping and every page it touched stayed
// resident (about 5 GB of host RSS for a 4.7 GB fully offloaded file). Same
// walk as the bound upload, plus the token embedding (read a row per token).
// No value changes: the map is PROT_READ + MAP_PRIVATE, so a later CPU read
// faults the file's bytes back in. weights_locked is checked: --mlock wins.
static bool release_host_pages(gguf_tensor *t, void *ctx) {
    (void)ctx;
    if (t && t->data) plat_release_pages(t->data, t->nbytes);
    return true;
}

// RUNNER_MOE_HOT: the slices moe_hot_upload copied into layer l's bank. The
// host stays home for the other experts, so its tensors keep their pages and
// only a listed expert's go. Its slices are the bank's bytes and the host path
// never reads them (model_moe_hot_terms runs the misses), so nothing here
// changes a value either. Returns the experts released.
static int moe_hot_release_host(model_t *m, const layer_t *ly, int l) {
    const int *slot = m->moe_hot_slot + (size_t)l * m->n_expert;
    uint64_t gs, us, ds;
    moe_hot_strides(ly, m->n_embd, m->n_ff_exp, &gs, &us, &ds);
    const uint8_t *g = ly->ffn_gate_exps->data, *u = ly->ffn_up_exps->data,
                  *dn = ly->ffn_down_exps->data;
    int n = 0;
    for (int e = 0; e < ly->n_expert; e++) {
        if (slot[e] < 0) continue;
        plat_release_pages(g + (size_t)e * gs, gs);
        plat_release_pages(u + (size_t)e * us, us);
        plat_release_pages(dn + (size_t)e * ds, ds);
        n++;
    }
    return n;
}

static void cuda_release_host_weights(model_t *m) {
    if (m->weights_locked) return;
    int hot = 0;
    for (int l = 0; l < m->gpu_layers && l < m->n_layer; l++) {
        layer_t *ly = &m->layers[l];
        gguf_tensor *mix[LAYER_MIXER_MAX];
        int nmix = layer_mixer_tensors(ly, mix);
        for (int i = 0; i < nmix; i++) release_host_pages(mix[i], NULL);
        if (!(ly->is_moe && moe_on_host(m, l)))
            layer_ffn_tensors_each(ly, ly->n_expert, release_host_pages, NULL);
        else if (moe_hot_on(m, l))
            hot += moe_hot_release_host(m, ly, l);
    }
    if (m->gpu_layers >= m->n_layer) release_host_pages(m->output, NULL);
    release_host_pages(m->tok_embd, NULL);
    if (hot)
        fprintf(stderr, "gpu-split: RUNNER_MOE_HOT gave back the host copies of %d experts\n", hot);
}


// R22.11 PR 3a: the backend's answer to "would you take this model", from the admission gpu_init itself makes
// (cuda_admit, every refusal that needs no driver), loading no driver; quiet unless `say`
bool gpu_takes(const model_t *m, bool say) {
    admit_quiet = !say;
    bool ok = cuda_admit((model_t *)m);   // it only reads the model: it writes no field
    admit_quiet = false;
    return ok;
}

bool gpu_init(model_t *m) {
    if (!cuda_admit(m) || !cuda_open_driver()) return false;

    gpu_t *g = calloc(1, sizeof(gpu_t));
    if (!g) {
        fprintf(stderr, "gpu: CUDA backend state allocation failed — using "
                "CPU\n");
        return false;
    }

    cuda_dims D;
    cuda_instance_dims(m, &D);
    // the weights (and the CPU/GPU split they imply) come from the registry:
    // a second instance of the same file reuses the first one's upload
    g->sw = shared_acquire(m, D.max_hd);
    if (!g->sw) goto fail;
    g->rope_set = rope_set_of(g, m);    // a load starts on the short set (R4.40)
    if (g->rope_set < 0) goto fail;
    m->gpu_layers = g->sw->gpu_layers;
    g->win = g->sw->win;
    g->qsa_plan = g->sw->qsa_plan;
    g->qsa_paged = g->qsa_plan.live && g->qsa_plan.mode == QSA_KV_PAGED;
    g->qsa_all_attn = g->sw->qsa_all_attn;
    CK(cu.CtxSetCurrent(g->sw->ctx));
    {   // R3.82.6: the instance's buffers, from the one table (model_gpu_inst_rows)
        model_gpu_inst_shape S;
        int *replay_tab = NULL;
        bool ok = cuda_instance_shape(m, g, &D, &S, &replay_tab) &&
                  cuda_alloc_instance(g, &S) &&
                  cuda_fill_instance(m, g, &S, replay_tab);
        free(replay_tab);
        if (!ok) goto fail;
    }
    cuda_plan_graphs(m, g);
    if (g->ple4_work && g->sw->ple4_weights && g->stream && cu.MemcpyHtoDAsync &&
        cu.EventCreate && cu.EventRecord && cu.EventSynchronize && cu.EventDestroy &&
        cu.MemAllocHost && cu.MemFreeHost) {
        model_ple4_cuda p = model_ple4_cuda_plan(m);
        if (cu.EventCreate(&g->ple4_copied, 2) == 0 &&
            cu.MemAllocHost(&g->ple4_frame, p.frame) == 0) {
            g->ple4 = p;
            if (p.trace) {
                g->ple4_ref = malloc(p.trace);
                g->ple4_actual = malloc(p.history > p.trace ? p.history : p.trace);
                if (!g->ple4_ref || !g->ple4_actual) goto fail;
            }
        }
    }
    if (!cuda_alloc_host_staging(m, g)) goto fail;
    if (m->kv_tap && m->kv_tap->buf) {
        size_t tb = (size_t)m->n_layer * (size_t)m->kv_tap->n_pos * 2u * (size_t)m->kv_tap->stride * sizeof(float);
        enum { HOSTREGISTER_DEVICEMAP = 0x02 };
        if (!cu.MemHostRegister || !cu.MemHostGetDevicePointer ||
            cu.MemHostRegister(m->kv_tap->buf, tb, HOSTREGISTER_DEVICEMAP) != 0) {
            fprintf(stderr, "gpu: the KV tap buffer (a test seam) could not be mapped\n");
            goto fail;
        }
        g->tap_host = m->kv_tap->buf;
        if (cu.MemHostGetDevicePointer(&g->tapdev, m->kv_tap->buf, 0) != 0) {
            fprintf(stderr, "gpu: the KV tap buffer (a test seam) has no device address\n");
            goto fail;
        }
    }
    cuda_report_init(m, g);

    vram_probe("after instance buffers");
    {   // R3.51, RUNNER_DEBUG_VRAM only: usage against the OS budget once
        // everything is allocated. Over it, Windows may move part of the
        // process's video memory to system memory; whether that slows decode
        // was not shown (0.3 GB over ran at full speed on an RTX 5070), so it
        // is a debug fact, not a default warning.
        uint64_t ob = 0, ou = 0;
        if (vram_debug_on() && os_vidmem_now(g->sw, &ob, &ou))
            fprintf(stderr, "vram: after init, OS usage %.3f of %.3f GB budget (%+.3f)%s\n",
                    ou / 1e9, ob / 1e9, ((double)ou - (double)ob) / 1e9,
                    ou > ob ? "; over it, Windows may move part of this process's video "
                              "memory to system memory" : "");
    }
    m->gpu = g;
    // only now: a load that fails above runs on the CPU, from these pages
    cuda_release_host_weights(m);
    return true;

fail:
    gpu_ctx_free(m, g);
    return false;

}

// ----------------------------------------------------------------- launches

// One-shot diagnostic for the GPU giving up mid-forward. Every enc_* helper
// returns a bare false, which covers a launch error, a missing kernel and a
// weight never uploaded alike, so the first failure names itself. Once per
// process: a failing forward fails for every layer.
static void gpu_first_error(const char *fmt, ...) {
    static _Atomic bool reported;   // any slot may fail first (compat.h)
    if (!plat_once(&reported)) return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "gpu: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

static bool launch(gpu_t *g, CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, void **params) {
    if (prof.on) prof.total_launches[prof.cur_mode]++;
    if (!f) { gpu_first_error("no kernel bound for this operation"); return false; }
    CUresult r = cu.LaunchKernel(f, gx, gy, gz, bx, 1, 1, 0, g->stream, params, NULL);
    if (r != 0)
        gpu_first_error("cuLaunchKernel failed: %s (grid %ux%ux%u, block %u)",
                        cu_err(r), gx, gy, gz, bx);
    return r == 0;
}

// launch() with dynamic shared memory (bytes <= 48 KB: no opt-in attribute)
static bool launch_smem(gpu_t *g, CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned smem, void **params) {
    if (prof.on) prof.total_launches[prof.cur_mode]++;
    if (!f) { gpu_first_error("no kernel bound for this operation"); return false; }
    CUresult r = cu.LaunchKernel(f, gx, gy, gz, bx, 1, 1, smem, g->stream, params, NULL);
    if (r != 0)
        gpu_first_error("cuLaunchKernel failed: %s (grid %ux%ux%u, block %u, smem %u)",
                        cu_err(r), gx, gy, gz, bx, smem);
    return r == 0;
}

static void prof_report(void);

// lazily allocate the event pool the first time profiling runs
static void prof_init(void) {
    if (prof.inited || !prof.on) return;
    if (!cu.EventCreate || !cu.EventRecord || !cu.EventElapsedTime ||
        !cu.EventSynchronize) { prof.on = 0; return; }
#ifdef _WIN32
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); prof.qpc_hz = (double)f.QuadPart;
#else
    prof.qpc_hz = 1.0;
#endif
    for (int i = 0; i < 4096; i++)
        if (cu.EventCreate(&prof.ev[i], 0) != 0) {
            // free the events already created so a mid-loop failure doesn't
            // orphan them (prof_report won't run: inited stays 0)
            for (int j = 0; j < i; j++) {
                if (cu.EventDestroy) cu.EventDestroy(prof.ev[j]);
                prof.ev[j] = NULL;
            }
            prof.on = 0;
            return;
        }
    prof.inited = 1;
    atexit(prof_report);   // CLI mode returns without model_free/gpu_free
}

// record an event tagged with the phase of the kernel group just launched;
// no-op unless profiling is on and we are not mid graph-capture
static void prof_mark(gpu_t *g, int phase) {
    if (!prof.on || prof.capturing || !prof.inited) return;
    if (prof.nev >= 4096) return;
    prof.ph[prof.nev] = phase;
    cu.EventRecord(prof.ev[prof.nev], g->stream);
    prof.nev++;
}

// after the call's stream/ctx has been synchronized, fold the per-group
// GPU deltas into the phase accumulators and reset the pool
static void prof_flush(void) {
    if (!prof.on || !prof.inited) return;
    for (int k = 1; k < prof.nev; k++) {
        float ms = 0;
        if (cu.EventElapsedTime(&ms, prof.ev[k - 1], prof.ev[k]) == 0 &&
            prof.ph[k] >= 0 && prof.ph[k] < PH_N)
            prof.t_ph[prof.cur_mode][prof.ph[k]] += ms;
    }
    prof.nev = 0;
}

static bool enc_rmsnorm(gpu_t *g, CUdeviceptr x, CUdeviceptr y, CUdeviceptr w,
                        int n, float eps, int batch, int xs, int ys) {
    void *p[] = { &x, &y, &w, &n, &eps, &xs, &ys };
    KPARAMS_CHECK(k_rmsnorm, p);
    return launch(g, g->sw->f_rmsnorm, 1, batch, 1, 256, p);
}

// Tensor-core GEMM (RUNNER_CUDA_TC). Combos in tc_promoted() run TC by
// default, promoted per (type, arch) by the tolerance gate
// (tests/test_tc_tol.c); the rest stay scalar. =1 forces it on everywhere
// (how a candidate is measured), =0/off forces it off: the value is parsed.
enum { TC_ENV_UNSET = -2 };
static _Atomic int g_tc_state = TC_ENV_UNSET;   // -2 env unread, -1 per-combo, 0/1 forced

// Test hook (the TC tolerance gate compares scalar and TC in one process,
// so an env var read once at first launch cannot express "both"). Pass -1
// to return to the env/promotion default.
void gpu_tc_force(int on) {
    g_tc_state = on < 0 ? TC_ENV_UNSET : (on != 0);
}


// The fast decode matvec is a Metal lever: CUDA decode reaches its throughput
// through the batched/TC paths instead, and the CUDA matvec is not under the
// same byte-identity pin that forced Metal to grow a second kernel. Present so
// the mv gate links and can say "never dispatched here".
void gpu_mv_force(int on) { (void)on; }
unsigned long gpu_mv_dispatches(void) { return 0; }
unsigned long gpu_mv2_dispatches(void) { return 0; }

// Metal-only lever; present so the gate links and reports 'never here'.
void gpu_attn_coop_force(int on) { (void)on; }
unsigned long gpu_attn_coop_dispatches(void) { return 0; }
unsigned long gpu_attn_tile_dispatches(void) { return 0; }
static _Atomic unsigned long g_attn_tiled_dispatches;
unsigned long gpu_attn_tiled_dispatches(void) { return g_attn_tiled_dispatches; }
unsigned long gpu_attn_gqa_dispatches(void) { return 0; }
unsigned long gpu_kernel_dispatches(const char *kernel) { (void)kernel; return 0; }   // Metal's per-kernel count
int gpu_twin_refusals(void) { return 0; }   // Metal's load-time twin admission

static _Atomic unsigned long g_splitk_dispatches;
unsigned long gpu_splitk_dispatches(void) { return g_splitk_dispatches; }
static _Atomic unsigned long g_splitk_twin_dispatches;
unsigned long gpu_splitk_twin_dispatches(void) { return g_splitk_twin_dispatches; }
long gpu_live_buffers(void) { return cu_ok ? g_live_bufs : -1; }

// Same hook for the MoE routing path: the fused-vs-eager tolerance gate has to
// run both inside one process, which an env var read at first launch cannot
// express. -1 restores the env default (RUNNER_MOE_EAGER).
void gpu_moe_eager_force(int on) { g_moe_eager_force = on < 0 ? -1 : (on != 0); }

// Promoted (type, arch) combos: each has its own measured gate row on real
// weights; an unmeasured arch is absent, not implied. qwen3moe passed its
// gate but stays opt-in here (MoE routing amplifies fp16 noise) and runs as
// the moe-tc route below. Evidence: docs/tc-promotion-evidence.md.
// The codebook family (see tc_promoted below).
static bool tc_codebook(int type) {
    switch (type) {
        case T_IQ1_S: case T_IQ1_M: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S:
        case T_IQ3_XXS: case T_IQ3_S: case T_IQ4_XS: case T_IQ4_NL:
            return true;
        default:
            return false;
    }
}

// The six types whose tensor-core kernels arrived 2026-10-21
// (kernels_kq_stage.cuh): K-quants and legacy quants that prefilled on the
// scalar GEMM or a column tile at a time until then.
static bool tc_kq_type(int type) {
    return type == T_Q5_K || type == T_Q3_K || type == T_Q2_K ||
           type == T_Q4_1 || type == T_Q5_0 || type == T_Q5_1;
}

// The types the tensor-core GEMM is promoted for (the per-type rows in
// tc_promoted below).
static bool tc_type_promotable(int type) {
    return type == T_Q4_K || type == T_Q6_K || type == T_Q8_0 || type == T_Q4_0 ||
           tc_codebook(type) || tc_kq_type(type);
}

// MoE families whose tolerance route is their default: each measured against
// the publisher's float32 model over 2,000 positions (mean KL within 1.01x of
// the current route, and neither a paired Wilcoxon nor McNemar worse at
// p < 0.05). They are named routes: a record names them and --verify pins
// them. gemma4 missed the bound (1.034x) and stays opt-in. Rows:
// docs/tc-promotion-evidence.md.
static bool moe_tc_family(const model_t *m) {
    return m && (strcmp(m->arch, "qwen3moe") == 0 || strcmp(m->arch, "gpt-oss") == 0);
}
static bool moe_grouped_family(const model_t *m) {
    return m && strcmp(m->arch, "qwen3moe") == 0;
}

static int tc_nvfp4_env(void);
static bool tc_promoted(const model_t *m, int type) {
    // Each type below is promoted on tolerance rows from test_tc_tol on real
    // weights (64 teacher-forced positions and a free-running arm), never on an
    // exactness argument: a kernel once reported bit-identity while computing
    // 16 of its 64 columns. The rows, per type and arch, are in
    // docs/tc-promotion-evidence.md.
    // NVFP4: RUNNER_CUDA_TC_NVFP4=0 holds it off; =1 forces it on any
    // architecture, the trusted list below deciding otherwise.
    if (type == T_NVFP4) {
        if (tc_nvfp4_env() == 0)
            return false;
    } else if (!tc_type_promotable(type))
        return false;
    // The tc_kq_type six (float32-reference rows, docs/tc-promotion-evidence.md):
    // their stagers equal dequant_row bit for bit on the host (test-kq-stage)
    // and test-cuda-tc-kq holds each on the TC, TC2 and compute_80 kernels.
    // qwen4exp keeps them on the scalar GEMM: its admission covers what the TC
    // prefill touched on its release file, which these types did not.
    if (tc_kq_type(type) && strcmp(m->arch, "qwen4exp") == 0)
        return false;
    // The trusted architectures: each joined on its own test_tc_tol rows, which
    // gate the whole model (teacher-forced and free-running), so whatever subset
    // of its projections the TC prefill reaches is inside the measured envelope.
    // qwen3moe is absent: it fails the free-running arm (MoE amplification).
    // qwen4exp is covered for what the TC prefill touched on its release file
    // with the experts on the host; a device-expert row is still owed.
    // Rows: docs/tc-promotion-evidence.md.
    static const char *archs[] = { "llama", "phi3", "gemma4", "qwen3",
                                   "qwen35", "qwen4exp",
                                   "mistral3", "gemma3", "granite",
                                   "muse-glimmer", "qwen2",
                                   "apertus", "nemotron_h", "granitehybrid" };
    for (size_t i = 0; i < sizeof(archs) / sizeof(*archs); i++)
        if (strcmp(m->arch, archs[i]) == 0) return true;
    // Promoted for exactly the types its row's file exercised. Float32-reference
    // and speed rows: spark2_5 Q4_K/Q6_K, clef Q8_0/Q4_K. olmo2 Q8_0 joins on
    // test_tc_tol, float32-reference and measured speed rows (R4.50.9); Q4_K,
    // Q6_K and Q5_K join under R18.12.1 (R4.50.12.3 float32-reference and
    // prefill evidence on Q4_K/Q6_K; per-type test_tc_tol rows on sm_120; I8
    // stays opt-in).
    // Evidence: docs/tc-promotion-evidence.md. k2-horizon and stablelm run on the CPU
    // on a CUDA build (grouped RMSNorm, LayerNorm), so they have no route here.
    static const struct { const char *arch; int types[5]; } scoped[] = {
        { "spark2_5", { T_Q4_K, T_Q6_K, -1 } },
        { "clef",     { T_Q4_K, T_Q8_0, -1 } },
        { "olmo2",    { T_Q8_0, T_Q4_K, T_Q6_K, T_Q5_K, -1 } },
    };
    for (size_t i = 0; i < sizeof(scoped) / sizeof(*scoped); i++) {
        if (strcmp(m->arch, scoped[i].arch) != 0) continue;
        for (int k = 0; k < 5 && scoped[i].types[k] >= 0; k++)
            if (scoped[i].types[k] == type) return true;
    }
    return false;
}

// NVFP4's tensor-core route, promoted on the trusted architectures
// (tc_promoted). RUNNER_CUDA_TC_NVFP4 decides for NVFP4 tensors alone: 0 or
// off holds the route off, any other value forces it on, unset (-1) leaves
// it to tc_promoted. RUNNER_CUDA_TC, when set, decides for every type.
static int tc_nvfp4_env(void) {
    static _Atomic int on = -2;
    if (on == -2) {
        const char *e = getenv("RUNNER_CUDA_TC_NVFP4");
        on = !e || !*e ? -1 : strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
    }
    return on;
}

static bool tc_on(const model_t *m, int type) {
    int st = g_tc_state;   // one read; gpu_tc_force may set it from a test meanwhile
    if (st == TC_ENV_UNSET) {
        const char *e = getenv("RUNNER_CUDA_TC");
        int v = !e || !*e ? -1                             // per-combo default
              : strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
        // only from unread: a forced value set meanwhile stands
        st = atomic_compare_exchange_strong(&g_tc_state, &(int){ TC_ENV_UNSET }, v) ? v : g_tc_state;
    }
    if (type == T_NVFP4 && st < 0 && tc_nvfp4_env() == 1) return true;
    if (moe_tc_family(m)) {
        // a route pin decides, then RUNNER_CUDA_TC, then the default (on)
        int p = route_pinned(GR_MOE_TC);
        if (p >= 0) return p && tc_type_promotable(type);
        if (st >= 0) return st != 0;
        return tc_type_promotable(type);
    }
    if (st >= 0) return st != 0;
    return tc_promoted(m, type);
}

// Whether the default (RUNNER_CUDA_TC unset) takes the tensor cores for any
// weight matrix of this model: the route line's "tc=taken", else "tc=off". It
// read "tc=promoted" for every non-MoE architecture before, listed or not, so
// an unpromoted model's line and its records claimed a tensor-core prefill that
// never ran; --verify reads that older word as "not recorded" (main.c).
static bool tc_default_takes(const model_t *m) {
    for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
        const gguf_tensor *t = &m->gf.tensors[i];
        if (t->n_dims == 2 && tc_promoted(m, t->type)) return true;
    }
    return false;
}

// The route's tensor-core policy for one weight type, the overrides included:
// what a record's profile.route.tc_types lists (model_route_receipt_json).
bool gpu_tc_takes(const model_t *m, int type) { return m && tc_on(m, type); }

// Said once at load: a codebook i-quant on an architecture whose tensor-core
// prefill is not promoted has only the scalar batched kernel (2.6 tok/s
// against 85.3 with the tensor cores on one 30B IQ3_XXS file). The user is
// told what they are getting and what the alternatives are.
static void tc_scalar_notice(const model_t *m) {
    if (g_tc_state == TC_ENV_UNSET) (void)tc_on(m, T_Q4_K);   // read the env once
    int n = 0, type = -1;
    for (uint64_t i = 0; i < m->gf.n_tensors; i++) {
        const gguf_tensor *t = &m->gf.tensors[i];
        if (t->n_dims != 2 || !tc_codebook(t->type) || tc_on(m, t->type)) continue;
        if (!n) type = t->type;
        n++;
    }
    if (!n) return;
    fprintf(stderr, "gpu: %d weight matrices are codebook i-quants (%s, ...) and "
            "the tensor-core prefill is %s for '%s': prompts are prefilled by the "
            "scalar kernel, which can be slower than the CPU. %s\n", n,
            ggml_type_name(type),
            g_tc_state == 0 ? "turned off (RUNNER_CUDA_TC=0)" : "not promoted",
            m->arch,
            g_tc_state == 0 ? "Unset RUNNER_CUDA_TC to use the promoted kernels."
                            : "RUNNER_CUDA_TC=1 uses the tensor cores (not yet "
                              "gated for this architecture); --gpu off prefills "
                              "on the host.");
}

// A kernel with a fixed compile-time column tile cannot take the full prefill
// batch, so a wider batch runs as ceil(batch/tile) launches of the proven
// shape. The scalar Q8_0 prefill GEMM (retired in R18.8.11) did this for its
// 8-column tile; this
// generalises it so the buffer width and the tile width can move apart.
// `scale` is passed as a sixth kernel parameter only when `scaled` is set:
// the NVFP4 kernels take the per-tensor companion that way, every other
// kernel keeps its five-parameter signature and its committed PTX.
// The types whose batch-1 matvec gives each lane a whole quant block and
// stages the activations once per block of rows (X21, X21b): launched eight
// rows a block. The others keep four.
static bool lane_staged_type(int type) {
    switch (type) {
    case T_Q4_0: case T_MXFP4: case T_IQ4_NL: case T_NVFP4: case T_Q2_K:
    case T_IQ1_S: case T_IQ1_M: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q2_0:
        return true;
    default:
        return false;
    }
}

// ytile: the kernel takes its column tile from blockIdx.y (the _b tile
// matvecs, MV_HEAD_B), so a batch wider than one tile is one launch
static bool launch_tiled(gpu_t *g, CUfunction f, unsigned grid, unsigned block,
                         CUdeviceptr weights, CUdeviceptr x, CUdeviceptr y,
                         mv_args a, CUdeviceptr bias, int tile,
                         bool scaled, float scale, bool ytile) {
    if (a.batch <= tile || ytile) {
        void *p[] = { &weights, &x, &y, &a, &bias, &scale };
        // one grid row for a batch up to a tile, an empty one included (no
        // caller passes 0 columns; a 0-row grid would be a launch error where
        // the one-row launch is the no-op it was before ytile)
        unsigned rows = a.batch > tile ? (unsigned)((a.batch + tile - 1) / tile) : 1;
        return launch(g, f, grid, rows, 1, block, p);
    }
    for (int off = 0; off < a.batch; off += tile) {
        mv_args ai = a;
        ai.batch = (a.batch - off) < tile ? (a.batch - off) : tile;
        CUdeviceptr xi = x + (CUdeviceptr)((uint64_t)off * (uint64_t)a.xs * sizeof(float));
        CUdeviceptr yi = y + (CUdeviceptr)((uint64_t)off * (uint64_t)a.ys * sizeof(float));
        void *pi[] = { &weights, &xi, &yi, &ai, &bias, &scale };
        if (!launch(g, f, grid, 1, 1, block, pi)) return false;
    }
    (void)scaled;   // the extra entry is harmless for a five-parameter kernel
    return true;
}

// Every tensor-core GEMM stages each token column scaled by 2^14 / max|x|
// (see TC_GEMM_BLK_X in kernels.cu; the codebook family from the start,
// Q4_K/Q6_K/Q8_0/Q4_0 since the same day's follow-up), so every tile of
// TC_N columns is preceded by k_colabsmax into g->xsc, and the kernel takes
// that pointer as its trailing parameter.
static bool launch_tiled_xscaled(gpu_t *g, CUfunction f, unsigned grid,
                                 unsigned block, CUdeviceptr weights,
                                 CUdeviceptr x, CUdeviceptr y, mv_args a,
                                 CUdeviceptr bias) {
    for (int off = 0; off < a.batch; off += TC_N) {
        mv_args ai = a;
        ai.batch = (a.batch - off) < TC_N ? (a.batch - off) : TC_N;
        CUdeviceptr xi = x + (CUdeviceptr)((uint64_t)off * (uint64_t)a.xs * sizeof(float));
        CUdeviceptr yi = y + (CUdeviceptr)((uint64_t)off * (uint64_t)a.ys * sizeof(float));
        void *pm[] = { &xi, &g->xsc, &ai.n_in, &ai.xs, &ai.batch };
        KPARAMS_CHECK(k_colabsmax, pm);
        g->xh_src = 0;                   // xsc no longer holds TC2's staging
        if (!launch(g, g->sw->f_colabsmax, (unsigned)ai.batch, 1, 1, 256, pm))
            return false;
        void *pi[] = { &weights, &xi, &yi, &ai, &bias, &g->xsc };
        if (!launch(g, f, grid, 1, 1, block, pi)) return false;
    }
    return true;
}

static bool enc_mv_batch(gpu_t *g, model_t *m, gguf_tensor *w, CUdeviceptr x,
                         CUdeviceptr y, int n_in, int n_out, CUdeviceptr bias,
                         int batch, int xs, int ys);
// RUNNER_CUDA_Q8X=1: the IQ3_S int8-activation codebook GEMV (EXPERIMENTAL;
// not the float route's bits, tolerance-gated against the CPU; Q4_K, Q8_0,
// IQ3_XXS and IQ4_XS retired in R3.84)
static bool gpu_q8x_on(void) {
    static _Atomic int on = -1;
    if (on < 0) { const char *e = getenv("RUNNER_CUDA_Q8X"); on = e && *e && *e != '0'; }
    return on == 1;
}

// The arithmetic routes' pin (gpu.h GR_*): -1 leaves each route to its
// RUNNER_CUDA_* diagnostic and its default; a mask set by --gpu-route or by
// --verify from a record decides every one of them instead.
static _Atomic int g_route_pin = -1;
void gpu_route_pin(int mask) { g_route_pin = mask < 0 ? -1 : (mask & GR_ALL); }
// RUNNER_CUDA_ROUTE: the same set as an environment setting, under the
// command line's pin and over the per-route variables, so a harness that
// compares CPU and GPU bytes pins every arithmetic route with one variable
// (RUNNER_CUDA_ROUTE=reference beside RUNNER_CUDA_TC=0). An unknown value is
// said once and ignored.
static int route_env(void) {
    static _Atomic int env = -2;    // -2 unread, -1 unset or invalid
    if (env == -2) {
        const char *e = getenv("RUNNER_CUDA_ROUTE");
        int v = e && *e ? gpu_route_parse(e) : -1;
        if (e && *e && v < 0)
            fprintf(stderr, "gpu: RUNNER_CUDA_ROUTE=%s is not reference or a list of tc2, "
                    "sm80, attn-tile, attn-dec, attn-tc, moe-tc, moe-grouped, moe-limb; ignored\n", e);
        env = v;
    }
    return env;
}
static int route_pinned(int bit) {
    int p = g_route_pin;
    if (p < 0) p = route_env();
    return p < 0 ? -1 : (p & bit) != 0;
}

// The pipelined tensor-core GEMM (TC2, k_gemm2_*) wherever the TC route is
// on for the type. Three modes. Auto, the default: TC2 runs only through the
// compute_80 module's kernels (a compute capability 8.0+ device), whose fp32
// sums are the tensor-core GEMM's own, so its outputs are byte for byte the
// TC route's (chunked --score on sm_86 and sm_120); elsewhere the TC kernels
// run. Forced (RUNNER_CUDA_TC2=1, or tc2 in a route pin): the same where the
// compute_80 module loaded, and the compute_75 kernels where it did not
// (below 8.0, or RUNNER_CUDA_SM80=0), which round between the two halves of
// each 16-deep step and so differ from the TC route. Off (RUNNER_CUDA_TC2=0,
// or a pin without tc2).
enum { TC2_OFF = 0, TC2_FORCED = 1, TC2_AUTO = 2 };
static int tc2_mode(void) {
    if (route_pinned(GR_TC2) >= 0) return route_pinned(GR_TC2) ? TC2_FORCED : TC2_OFF;
    static _Atomic int mode = -1;
    if (mode < 0) {
        const char *e = getenv("RUNNER_CUDA_TC2");
        mode = !e || !*e ? TC2_AUTO : strcmp(e, "0") == 0 ? TC2_OFF : TC2_FORCED;
    }
    return mode;
}
// TC2 may run in this process (the module load and the window's charge ask)
static bool gpu_tc2_on(void) { return tc2_mode() != TC2_OFF; }
static bool tc2_forced(void) { return tc2_mode() == TC2_FORCED; }
static _Atomic unsigned long g_tc2_dispatches;
unsigned long gpu_tc2_dispatches(void) { return g_tc2_dispatches; }
static _Atomic unsigned long g_i8_dispatches;
unsigned long gpu_i8_dispatches(void) { return g_i8_dispatches; }
static _Atomic unsigned long g_tc2_reused;
unsigned long gpu_tc2_reused(void) { return g_tc2_reused; }
// RUNNER_CUDA_XH_REUSE=0: every TC2 GEMM stages its own columns (the A/B)
// RUNNER_CUDA_I8=1: the int8 tensor-core prefill (R3.14) for the types it
// has kernels for, on a compute capability 8.0+ device. A tolerance route
// (int8 activations per 32-element block), opt-in until a type passes its
// gates.
static bool gpu_i8_on(void) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_I8");
        on = e && *e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0;
    }
    return on > 0;
}

static bool xh_reuse_on(void) {
    static _Atomic int on = -1;
    if (on < 0) { const char *e = getenv("RUNNER_CUDA_XH_REUSE"); on = !(e && *e == '0'); }
    return on == 1;
}

// E1: RUNNER_CUDA_SM80=0 keeps TC2 on its compute_75 kernels on a device
// that could run the compute_80 ones (a diagnostic and A/B control)
static bool gpu_sm80_on(void) {
    if (route_pinned(GR_SM80) >= 0) return route_pinned(GR_SM80);
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_SM80");
        on = !(e && e[0] == '0' && e[1] == 0);
    }
    return on == 1;
}
static _Atomic unsigned long g_tc2_80_dispatches;
unsigned long gpu_tc2_80_dispatches(void) { return g_tc2_80_dispatches; }
// the compute_80 module's 128-column tile for a GEMM over more than 64
// columns: byte-identical to the 64-column kernels, so on wherever they run;
// RUNNER_CUDA_TC2_WIDE=0 keeps the 64-column tile (an A/B control),
// gpu_tc2_wide_force overrides for a test (-1 returns to the switch)
static _Atomic int g_tc2_wide_force = -1;
void gpu_tc2_wide_force(int on) { g_tc2_wide_force = on < 0 ? -1 : on != 0; }
static bool gpu_tc2_wide_on(void) {
    if (g_tc2_wide_force >= 0) return g_tc2_wide_force == 1;
    static _Atomic int on = -1;
    if (on < 0) { const char *e = getenv("RUNNER_CUDA_TC2_WIDE"); on = !(e && *e && strcmp(e, "0") == 0); }
    return on == 1;
}
static _Atomic unsigned long g_tc2_wide_dispatches;
unsigned long gpu_tc2_wide_dispatches(void) { return g_tc2_wide_dispatches; }

// The TC2 kernel for the type on this instance, or NULL for the TC route.
// With the compute_80 module loaded (CC >= 8.0, RUNNER_CUDA_SM80 not 0) only
// its kernels, forced or auto, so a run recorded as tc2,sm80 replays the same
// kernels whichever mode wrote it; without it the compute_75 ones, forced only.
static CUfunction tc2_fn(const gpu_t *g, int type) {
    int mode = tc2_mode();
    if (mode == TC2_OFF) return NULL;
    if (g->sw->mod80) return g->sw->f_gemm2_80[type];
    return mode == TC2_FORCED ? g->sw->f_gemm2[type] : NULL;
}
// whether any TC2 kernel can run on this instance (its activation buffer)
static bool tc2_can_run(const gpu_t *g) {
    int mode = tc2_mode();
    return mode == TC2_FORCED || (mode == TC2_AUTO && g->sw && g->sw->mod80);
}

// C2.3: a prompt tile's recurrent steps (Gated DeltaNet conv + delta,
// Mamba-2 conv + scan) as one launch per kernel over the whole tile
// (k_*_seq) instead of one launch per token. Byte-equal to the per-token
// kernels, so on by default; RUNNER_CUDA_RECUR_SEQ=0 keeps the per-token
// launches, gpu_recur_seq_force overrides for a test (-1 returns to the
// switch).
#define RS_MAX_HIST 7     // kernels.cu: conv history taps a thread keeps
#define RS_MAX_SD   128   // kernels.cu: state row a thread keeps
static _Atomic int g_recur_seq_force = -1;
void gpu_recur_seq_force(int on) { g_recur_seq_force = on < 0 ? -1 : on != 0; }
static bool recur_seq_on(void) {
    if (g_recur_seq_force >= 0) return g_recur_seq_force == 1;
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_RECUR_SEQ");
        on = !(e && *e && strcmp(e, "0") == 0);
    }
    return on == 1;
}
static _Atomic unsigned long g_recur_seq_dispatches;
unsigned long gpu_recur_seq_dispatches(void) { return g_recur_seq_dispatches; }
// whether a prompt tile of this model's recurrent layers takes the whole-tile
// kernels: both dispatch sites and the route detail ask it (a speculative
// keep forward still takes the per-token loop, which files the snapshots)
static bool recur_seq_admits(const gpu_t *g, const model_t *m) {
    if (!recur_seq_on() || m->ssm.conv_kernel - 1 > RS_MAX_HIST || m->ssm.state > RS_MAX_SD)
        return false;
    return m->qwen35 ? g->sw->f_q35_conv_seq && g->sw->f_q35_delta_seq
                     : m->ssm.v_heads > 0 && g->sw->f_mamba_conv_seq && g->sw->f_mamba_ssd_seq;
}


// The batch-1 routes with no width-classed twin: the int8-activation GEMV
// (RUNNER_CUDA_Q8X) and BF16's split-K for a few long rows. enc_mv takes
// them in this order; a row of an exact-rows tile (a speculative verify
// round) on such a tensor runs the batch-1 call itself.
static bool mv_route_q8x(const gpu_t *g, const gguf_tensor *w, int n_in, int batch) {
    return batch >= 1 && batch <= 8 && w->scale == 1.0f && g->q8x_q &&
           n_in <= g->q8x_cap && n_in % 256 == 0 && g->sw->f_q8x[batch][w->type];
}
// The split count of BF16's split-K for an n_in x n_out tensor: a power of two
// dividing n_in/32 with n_out*splits around 4,096 blocks, bounded by the
// partials buffer. The batch-1 call and its twin take the same count, so a
// column of the twin is that call's arithmetic.
static int splitk_splits(int n_in, int n_out) {
    int splits = 1;
    while (splits < 64 && n_out * splits * 2 <= 4096 &&
           (n_in % (splits * 2 * 32)) == 0 &&
           (size_t)n_out * splits * 2 <= SPLITK_PARTIALS) splits *= 2;
    return splits;
}
static bool mv_route_splitk(const gpu_t *g, const gguf_tensor *w, int n_in, int n_out) {
    return w->type == T_BF16 && w->scale == 1.0f && g->splitk &&
           n_out <= 1024 && n_in >= 2048 && g->sw->f_mv_bf16_splitk;
}
// The route the width-classed twins (f_gemvb, and the codebook i-quants'
// in-between f_gemvx widths) reproduce: the batch-1 kernel enc_mv picks for
// an unscaled tensor off the two routes above, f_gemv where a type has one and
// f_mv otherwise. A verify round's exact rows and the decode microbatch
// (batch_mv_twin_ok) both ask here.
static bool mv_twin_route(const gpu_t *g, const gguf_tensor *w, int n_in, int n_out) {
    return w->scale == 1.0f && !mv_route_q8x(g, w, n_in, 1) &&
           !mv_route_splitk(g, w, n_in, n_out);
}
static inline bool mvb_is_mv_twin(int type);
// R6.62: whether a matvec of w over more than one column may run the type's
// own tile (f_mvb) as its batch-1 kernel's twin. F32's, F16's and BF16's tiles
// are twins of their plain f_mv, so not where the batch-1 call is BF16's
// split-K (mv_route_splitk, qwen4exp): there the tile summed in another order
// than the decode, and so did the small-batch twins. The prefill routes and the
// route table (scalar_mv_route) all ask this one question.
static bool mv_tile_is_twin(const gpu_t *g, const gguf_tensor *w, int n_in, int n_out) {
    return mvb_is_mv_twin(w->type) && !mv_route_splitk(g, w, n_in, n_out);
}
// Whether a prompt's matvec (batch > GPU_SMALL_BATCH) of w on the scalar
// route runs the batch-1 GEMV's 16-wide twins (enc_mv; scalar_mv_route
// answers the same for test-prefill-bits' route table). Every type whose batch-1
// route has a loaded 16-wide twin takes it, by capability rather than by a
// list (R6.57; the list was R6.35 Q4_0, R6.41 Q4_K/Q5_K/Q6_K, R6.50 Q8_0,
// R6.54 Q3_K): the tile kernels of the others (k_gemm_*, and f_mvb's
// k_mv_*_b, which folded the block scale per term, retired in R18.8.11)
// summed in another order. Not F32, F16 or BF16, whose f_mvb already is
// their batch-1 kernel's twin.
static bool prefill_takes_twins(const gpu_t *g, const gguf_tensor *w, int n_in, int n_out) {
    return !mv_tile_is_twin(g, w, n_in, n_out) && mv_twin_route(g, w, n_in, n_out) &&
           g->sw->f_gemvb[BW_16][w->type];
}
// Whether a matvec of w over batch (> 1) columns on the scalar route runs the
// batch-1 kernel once per column (R6.58): every type with neither a 16-wide
// twin on its batch-1 route (prefill_takes_twins) nor a tile kernel that is
// the batch-1 kernel's twin (mvb_is_mv_twin). Their tiles (k_gemm_*, f_mvb's
// k_mv_*_b, retired in R18.8.11) summed in another order; the batch-1 call
// per column is its bits by
// construction, and prefilled 7 to 10x faster than the tile on Q5_0, Q5_1 and
// IQ4_NL files. Over 8 columns, and 2 to 8 of a scaled tensor (NVFP4's
// companion), which the small-batch branch does not take.
static bool prefill_per_column(const gpu_t *g, const gguf_tensor *w, int n_in, int n_out, int batch) {
    if (batch < 2 || mv_tile_is_twin(g, w, n_in, n_out)) return false;
    // 2 to 8 columns: the small-batch twins serve an unscaled tensor whose
    // batch-1 route they twin; BF16's split-K is not that route (R6.62)
    if (batch <= GPU_SMALL_BATCH) return w->scale != 1.0f || !mv_twin_route(g, w, n_in, n_out);
    return !prefill_takes_twins(g, w, n_in, n_out);
}
// Where a matvec of w over batch (> 1) columns goes on the scalar route, in
// enc_mv's order below its tensor-core branches: the small-batch branch, the
// 16-wide twins, the batch-1 kernel per column, the float tile twin f_mvb
// (gpu.h's GPU_PREFILL_* answers; test-prefill-bits' route table asks it).
// No route answers GPU_PREFILL_TILE since R18.8.11 retired the quantized
// tiles; the table still refuses it. The experimental int8-activation route
// (RUNNER_CUDA_Q8X) is not modelled.
static int scalar_mv_route(const gpu_t *g, const gguf_tensor *w, int n_in, int n_out, int batch) {
    const gpu_weights *sw = g->sw;
    if (batch < 2 || (!sw->f_mv[w->type] && !sw->f_gemv[w->type])) return GPU_PREFILL_NONE;
    // R6.62: BF16's split-K tensors take split-K's own twin, else the batch-1
    // call per column, the routes enc_mv takes for them
    if (w->scale == 1.0f && mv_route_splitk(g, w, n_in, n_out))
        return sw->f_mv_bf16_splitk_b && sw->f_splitk_reduce_b ? GPU_PREFILL_TWINS : GPU_PREFILL_PER_COLUMN;
    if (batch <= GPU_SMALL_BATCH && w->scale == 1.0f && mv_twin_route(g, w, n_in, n_out))
        return sw->f_gemvb[batch_width_class(batch)][w->type] ? GPU_PREFILL_TWINS
                                                              : GPU_PREFILL_PER_COLUMN;
    if (batch > GPU_SMALL_BATCH && prefill_takes_twins(g, w, n_in, n_out)) return GPU_PREFILL_TWINS;
    if (prefill_per_column(g, w, n_in, n_out, batch)) return GPU_PREFILL_PER_COLUMN;
    return mv_tile_is_twin(g, w, n_in, n_out) && sw->f_mvb[w->type] ? GPU_PREFILL_TILE_TWIN
                                                                    : GPU_PREFILL_NONE;
}
// gpu.h's questions for the route table, asked of a dense 4096 x 4096 tensor
// of the type: is the 16-wide twin of its batch-1 route loaded, and where does
// a matvec of it over batch columns go (scaled: with a per-tensor companion)
static bool prefill_probe(const model_t *m, int type, gguf_tensor *w) {
    const gpu_t *g = m->gpu;
    if (!g || !g->sw || type < 0 || type >= KT_N) return false;
    memset(w, 0, sizeof(*w));
    w->type = type;
    w->scale = 1.0f;
    return true;
}
bool gpu_prefill_twin16(const model_t *m, int type) {
    gguf_tensor w;
    if (!prefill_probe(m, type, &w)) return false;
    const gpu_t *g = m->gpu;
    return mv_twin_route(g, &w, 4096, 4096) && g->sw->f_gemvb[BW_16][type];
}
int gpu_prefill_route(const model_t *m, int type, int batch, bool scaled) {
    gguf_tensor w;
    if (!prefill_probe(m, type, &w)) return GPU_PREFILL_NONE;
    if (scaled) w.scale = 0.5f;
    const gpu_t *g = m->gpu;
    return scalar_mv_route(g, &w, 4096, 4096, batch);
}
int gpu_prefill_route_shape(const model_t *m, int type, int n_in, int n_out, int batch, bool scaled) {
    gguf_tensor w;
    if (!prefill_probe(m, type, &w) || n_in < 1 || n_out < 1) return GPU_PREFILL_NONE;
    if (scaled) w.scale = 0.5f;
    return scalar_mv_route(m->gpu, &w, n_in, n_out, batch);
}
static bool batch_mv_twin_ok(const gpu_t *g, const gguf_tensor *t);

static bool enc_scale(gpu_t *g, CUdeviceptr x, float s, int n, int batch, int xs);
static bool enc_mv(gpu_t *g, model_t *m, gguf_tensor *w, CUdeviceptr x,
                   CUdeviceptr y, int n_in, int n_out, CUdeviceptr bias,
                   int batch, int xs, int ys) {
    unsigned long seq = ++g->mv_seq;
    // Exact rows (a speculative verify round, model_forward_verify): every
    // column the batch-1 call's bits. Up to sixteen columns a pass through
    // the width-classed twins where the batch-1 route is the GEMV they twin
    // (the decode microbatch's contract; eight where a type has no 16-wide
    // twin), else the batch-1 call a column.
    if (batch > 1 && g->exact_rows) {
        bool twin = mv_twin_route(g, w, n_in, n_out);
        int step = g->sw->f_gemvb[BW_16][w->type] ? 16 : GPU_SMALL_BATCH;
        for (int c0 = 0; c0 < batch; c0 += step) {
            int cn = batch - c0 < step ? batch - c0 : step;
            CUdeviceptr xc = x + (size_t)c0 * xs * sizeof(float);
            CUdeviceptr yc = y + (size_t)c0 * ys * sizeof(float);
            if (cn > 1 && twin && g->sw->f_gemvb[batch_width_class(cn)][w->type]) {
                if (!enc_mv_batch(g, m, w, xc, yc, n_in, n_out, bias, cn, xs, ys))
                    return false;
                continue;
            }
            for (int c = 0; c < cn; c++)
                if (!enc_mv(g, m, w, xc + (size_t)c * xs * sizeof(float),
                            yc + (size_t)c * ys * sizeof(float), n_in, n_out, bias,
                            1, xs, ys))
                    return false;
        }
        return true;
    }
    CUdeviceptr weights = 0;
    uint64_t w_off = 0;
    if (!binding_find(g->sw, m, w, &weights, &w_off)) {
        gpu_first_error("tensor '%s' is not resident on the device "
                        "(no binding covers it)", w->name);
        return false;
    }
    mv_args a = { n_in, n_out, w_off, bias != 0, batch, xs, ys };
    CUdeviceptr b = bias ? bias : g->sw->dummy;
    void *p[] = { &weights, &x, &y, &a, &b };
    KPARAMS_CHECK(k_gemv_iq4_xs, p);
    KPARAMS_CHECK(k_gemv_q3_K, p);
    KPARAMS_CHECK(k_gemv_q4_0, p);
    KPARAMS_CHECK(k_gemv_q4_K, p);
    KPARAMS_CHECK(k_gemv_q5_K, p);
    KPARAMS_CHECK(k_gemv_q6_K, p);
    KPARAMS_CHECK(k_gemv_q8_0, p);
    // RUNNER_CUDA_Q8X: quantize x to int8 once (per 32), then the dp4a GEMV;
    // batch 1..8 of IQ3_S only (Q4_K / Q8_0 / IQ3_XXS / IQ4_XS retired in R3.84)
    if (mv_route_q8x(g, w, n_in, batch)) {
        int nbk = n_in / 32 * batch;
        void *pq[] = { &x, &g->q8x_q, &g->q8x_d, &n_in, &batch, &xs };
        KPARAMS_CHECK(k_quant_q8x, pq);
        if (!launch(g, g->sw->f_quant_q8x, (nbk + 3) / 4, 1, 1, 128, pq)) return false;
        void *pm[] = { &weights, &g->q8x_q, &g->q8x_d, &y, &a, &b };
        unsigned rpb = batch == 1 ? 8 : 4;
        return launch(g, g->sw->f_q8x[batch][w->type], (n_out + rpb - 1) / rpb, 1, 1, 128, pm);
    }
    // R6.62: a prompt's columns of a split-K tensor, SPLITK_TWIN_COLS (16) a
    // pass through split-K's twin (k_mv_bf16_splitk_b: each column the batch-1
    // call's arithmetic, the weights read once a pass), a lone last column the
    // batch-1 call itself. Without the twin loaded every column falls to the
    // batch-1 call (prefill_per_column), never to BF16's plain tile.
    if (batch > 1 && mv_route_splitk(g, w, n_in, n_out) && g->sw->f_mv_bf16_splitk_b &&
        g->sw->f_splitk_reduce_b) {
        int splits = splitk_splits(n_in, n_out);
        for (int c0 = 0; c0 < batch; c0 += 16) {
            int cn = batch - c0 < 16 ? batch - c0 : 16;
            CUdeviceptr xc = x + (size_t)c0 * xs * sizeof(float);
            CUdeviceptr yc = y + (size_t)c0 * ys * sizeof(float);
            if (cn == 1 || (size_t)n_out * splits * cn > SPLITK_PARTIALS) {
                for (int c = 0; c < cn; c++)
                    if (!enc_mv(g, m, w, xc + (size_t)c * xs * sizeof(float),
                                yc + (size_t)c * ys * sizeof(float), n_in, n_out, bias, 1, xs, ys))
                        return false;
                continue;
            }
            mv_args at = { n_in, n_out, w_off, bias != 0, cn, xs, ys };
            void *ps[] = { &weights, &xc, &g->splitk, &at, &splits };
            KPARAMS_CHECK(k_mv_bf16_splitk_b, ps);
            g_splitk_twin_dispatches++;
            if (!launch(g, g->sw->f_mv_bf16_splitk_b, n_out, splits, 1, 256, ps)) return false;
            int hb = bias != 0;
            void *pr[] = { &g->splitk, &yc, &b, &n_out, &splits, &hb, &ys };
            KPARAMS_CHECK(k_splitk_reduce_b, pr);
            if (!launch(g, g->sw->f_splitk_reduce_b, (n_out + 255) / 256, cn, 1, 256, pr)) return false;
        }
        return true;
    }
    // Small batch (1 < batch <= GPU_SMALL_BATCH): a speculative verify tile, a
    // short prompt, a few rows of one expert. The tile kernels are shaped for
    // 64-row tiles and barely get cheaper with fewer rows. The width-classed
    // twins stream each weight once and reproduce the batch-1 bits per column; a
    // type without a twin takes the batch-1 kernel once per column.
    if (batch > 1 && batch <= GPU_SMALL_BATCH && w->scale == 1.0f && mv_twin_route(g, w, n_in, n_out)) {
        if (g->sw->f_gemvb[batch_width_class(batch)][w->type])
            return enc_mv_batch(g, m, w, x, y, n_in, n_out, bias, batch, xs, ys);
        for (int c = 0; c < batch; c++)
            if (!enc_mv(g, m, w, x + (size_t)c * xs * sizeof(float),
                        y + (size_t)c * ys * sizeof(float), n_in, n_out, bias,
                        1, xs, ys))
                return false;
        return true;
    }
    // Prefill (batch>1) on the int8 route (RUNNER_CUDA_I8, R3.14), the
    // tensor-core route's int8 variant: where the TC route is on for the type
    // (tc_on, so a forced-off reference stays scalar), the window's columns
    // quantized to int8 per 32-element block once, then one launch of the
    // type's int8 GEMM over every column. Counted as a tensor-core dispatch.
    if (batch > 1 && w->scale == 1.0f && g->i8_xq && g->sw->f_quant_i8 && tc_on(m, w->type) &&
        g->sw->f_gemm_i8[w->type] && n_in % I8_BK == 0 && n_in <= g->i8_cap &&
        batch <= g->win) {
        int nbk = n_in / 32 * batch;
        void *pq[] = { &x, &g->i8_xq, &g->i8_xd, &g->i8_xs, &n_in, &batch, &xs };
        KPARAMS_CHECK(k_quant_i8, pq);
        if (!launch(g, g->sw->f_quant_i8, (unsigned)((nbk + 7) / 8), 1, 1, 256, pq))
            return false;
        void *pg[] = { &weights, &g->i8_xq, &g->i8_xd, &g->i8_xs, &y, &a, &b };
        g_i8_dispatches++;
        g_tc_dispatches++;
        g_tc_dispatches_type[w->type]++;
        return launch_smem(g, g->sw->f_gemm_i8[w->type], (unsigned)((n_out + I8_BM - 1) / I8_BM),
                           (unsigned)((batch + I8_BN - 1) / I8_BN), 1, 256, I8_SMEM, pg);
    }
    // Prefill (batch>1) on the tensor-core route, the pipelined TC2 GEMM where
    // it has a kernel for the type: the window's column maxima and its fp16
    // activations once, then one launch over every column (kernels.cu TC2).
    // NVFP4's two-level files carry a per-tensor scale (the X.scale companion):
    // the tensor-core GEMMs read the blocks alone, so their output takes the
    // scale after, where no bias has to be ordered against it (R4.9.5)
    bool tc_scale_ok = w->scale == 1.0f || (w->type == T_NVFP4 && !bias);
    CUfunction f2 = batch > 1 && tc_scale_ok && g->xh ? tc2_fn(g, w->type) : NULL;
    if (f2 && tc_on(m, w->type) && n_in % G2_BK == 0 &&
        n_in <= g->xh_cap && batch <= g->win) {
        if (g->xh_reuse && xh_reuse_on() && g->xh_seq == seq - 1 && g->xh_src == x &&
            g->xh_n == n_in && g->xh_xs == xs && g->xh_batch == batch) {
            g_tc2_reused++;
        } else {
            void *pm[] = { &x, &g->xsc, &n_in, &xs, &batch };
            KPARAMS_CHECK(k_colabsmax, pm);
            if (!launch(g, g->sw->f_colabsmax, (unsigned)batch, 1, 1, 256, pm)) return false;
            void *ph[] = { &x, &g->xsc, &g->xh, &n_in, &xs, &batch };
            KPARAMS_CHECK(k_x_half_scaled, ph);
            if (!launch(g, g->sw->f_x_half, (unsigned)((n_in + 255) / 256), (unsigned)batch,
                        1, 256, ph))
                return false;
            g->xh_src = x; g->xh_n = n_in; g->xh_xs = xs; g->xh_batch = batch;
        }
        g->xh_seq = seq;
        g_tc_dispatches++;
        g_tc_dispatches_type[w->type]++;
        g_tc2_dispatches++;
        int bn = G2_BN;
        unsigned smem = G2_SMEM;
        if (f2 == g->sw->f_gemm2_80[w->type]) {
            g_tc2_80_dispatches++;
            // the 128-column twin for a GEMM over 64 columns: same outputs
            if (batch > G2_BN && g->sw->f_gemm2_80w[w->type] && gpu_tc2_wide_on()) {
                f2 = g->sw->f_gemm2_80w[w->type];
                bn = G2_BN_W;
                smem = G2_SMEM_W;
                g_tc2_wide_dispatches++;
            }
        }
        void *pg[] = { &weights, &g->xh, &y, &a, &b, &g->xsc };
        if (!launch_smem(g, f2, (unsigned)((n_out + G2_BM - 1) / G2_BM),
                         (unsigned)((batch + bn - 1) / bn), 1, 256, smem, pg))
            return false;
        return w->scale == 1.0f || enc_scale(g, y, w->scale, n_out, batch, ys);
    }
    // Prefill (batch>1), tensor-core GEMM when promoted for this (type, arch)
    // or forced by RUNNER_CUDA_TC: the block dequantizes a 64-row fp16 weight
    // tile once and its four warps' MMAs share it (TC_ROWS/block, 128 threads).
    if (batch > 1 && tc_scale_ok && tc_on(m, w->type) && g->sw->f_gemm_tc[w->type]) {
        g_tc_dispatches++;
        g_tc_dispatches_type[w->type]++;
        if (!launch_tiled_xscaled(g, g->sw->f_gemm_tc[w->type],
                                  (n_out + TC_ROWS - 1) / TC_ROWS, 128,
                                  weights, x, y, a, b))
            return false;
        return w->scale == 1.0f || enc_scale(g, y, w->scale, n_out, batch, ys);
    }
    // Prefill (batch > GPU_SMALL_BATCH) on the scalar route of a tensor whose
    // batch-1 route has a loaded 16-wide twin (prefill_takes_twins), ahead of
    // the tiled GEMM. The tile kernels sum in another order than the batch-1
    // kernels, so a prompt's rows would not carry a lone decode's bits, and
    // under a q8_0 KV cache that difference crosses quantization steps. The
    // 16-wide twin runs 16 columns a pass, a lone last column the batch-1
    // kernel. test-prefill-bits holds the rows a prompt stores and the route
    // table.
    if (batch > GPU_SMALL_BATCH && prefill_takes_twins(g, w, n_in, n_out)) {
        for (int c0 = 0; c0 < batch; c0 += 16) {
            int cn = batch - c0 < 16 ? batch - c0 : 16;
            CUdeviceptr xc = x + (size_t)c0 * xs * sizeof(float);
            CUdeviceptr yc = y + (size_t)c0 * ys * sizeof(float);
            if (!(cn == 1 ? enc_mv(g, m, w, xc, yc, n_in, n_out, bias, 1, xs, ys)
                          : enc_mv_batch(g, m, w, xc, yc, n_in, n_out, bias, cn, xs, ys)))
                return false;
        }
        return true;
    }
    // Prefill on the scalar route of a type with no twin of its batch-1 kernel
    // (prefill_per_column), and a scaled tensor's 2 to 8 columns: the batch-1
    // kernel once per column, each column its bits. The tile kernels below sum
    // in another order and ran 7 to 10x slower.
    if (prefill_per_column(g, w, n_in, n_out, batch)) {
        for (int c = 0; c < batch; c++)
            if (!enc_mv(g, m, w, x + (size_t)c * xs * sizeof(float),
                        y + (size_t)c * ys * sizeof(float), n_in, n_out, bias, 1, xs, ys))
                return false;
        return true;
    }
    // Decode (batch==1), few long BF16 rows (n_out <= 1024, n_in >= 2048):
    // split-K, see k_mv_bf16_splitk. splits is a power of two dividing n_in/32
    // with n_out*splits around 4,096 blocks, bounded by the partials buffer.
    if (batch == 1 && mv_route_splitk(g, w, n_in, n_out)) {
        int splits = splitk_splits(n_in, n_out);
        void *ps[] = { &weights, &x, &g->splitk, &a, &splits };
        KPARAMS_CHECK(k_mv_bf16_splitk, ps);
        g_splitk_dispatches++;
        if (!launch(g, g->sw->f_mv_bf16_splitk, n_out, splits, 1, 256, ps)) return false;
        int hb = bias != 0;
        void *pr[] = { &g->splitk, &y, &b, &n_out, &splits, &hb };
        KPARAMS_CHECK(k_splitk_reduce, pr);
        return launch(g, g->sw->f_splitk_reduce, (n_out + 255) / 256, 1, 1, 256, pr);
    }
    // Decode (batch==1) uses the coalesced lane-per-element GEMV where available
    // (Q8_0/Q4_K); same 4-rows/block shape, so capture-compatible with no
    // host-side branching on per-token state.
    if (batch == 1 && w->scale == 1.0f && g->sw->f_gemv[w->type])
        return launch(g, g->sw->f_gemv[w->type], (n_out + 3) / 4, 1, 1, 128, p);
    // 128 threads = 4 warps = 4 rows per block; the tile variant applies each
    // decoded weight to all columns, the single variant is faster at batch 1.
    // Over one column only F32, F16 and BF16 reach here (their f_mvb is the
    // batch-1 kernel's twin): every other type took a branch above.
    CUfunction f = batch > 1 ? g->sw->f_mvb[w->type] : g->sw->f_mv[w->type];
    if (batch > 1 && !f) {
        gpu_first_error("tensor '%s' has no tile twin for %d columns; its prompt "
                        "should have taken the per-column route", w->name, batch);
        return false;
    }
    // the lane-level i-quant batch-1 kernels take IQ_ROWS (2) rows per warp
    unsigned rpb = 4, block = 128;
    if (batch == 1 && (w->type == T_IQ2_XXS || w->type == T_IQ2_XS || w->type == T_IQ2_S ||
                       w->type == T_IQ3_XXS || w->type == T_IQ3_S || w->type == T_IQ4_XS))
        rpb = 4 * 2;
    // the one-lane-per-block batch-1 kernels stage the column's activations
    // once per block of rows (kernels.cu, LANE_STAGE_XN), so eight rows a
    // block share each copy; every row is computed the same either way
    if (batch == 1 && lane_staged_type(w->type)) { rpb = 8; block = 256; }
    return launch_tiled(g, f, (n_out + rpb - 1) / rpb, block, weights, x, y, a, b,
                        batch > 1 ? MVT : MVB,
                        w->type == T_NVFP4, w->scale, batch > 1);
}

// ------------------------------------------- adapter at a projection site
// y += scale * B(Ax), the device twin of model.c's LORA_HOOK. The host hook
// runs beside the CPU projections; on a GPU-resident layer the activations
// never reach the host, so the same delta runs here from device-resident A
// and B. Returns true unchanged when this (layer, slot) carries no adapter,
// which is every site of an unadapted model and the whole cost of the check.
//
// Capture-safe: the only host-side branch is on the bound rank. Solo graphs
// are dropped on bind/unbind; a microbatch checks its binding generations
// before replay. In both cases the [win][max_rank] scratch is reused, with
// one independent row per token or sequence.
static bool enc_lora(gpu_t *g, int l, int slot, CUdeviceptr x, CUdeviceptr y,
                     int n_in, int n_out, int batch, int xs, int ys) {
    if (!g->lora_a) return true;
    size_t idx = (size_t)l * LW_SLOTS + (size_t)slot;
    CUdeviceptr A = g->lora_a[idx], B = g->lora_b[idx];
    if (!A || !B) return true;
    int r = g->lora_r_of[idx];
    float scale = g->lora_scale[idx];
    void *pa[] = { &A, &x, &g->lora_t, &n_in, &r, &xs };
    KPARAMS_CHECK(k_lora_a, pa);
    if (!launch(g, g->sw->f_lora_a, (unsigned)r, (unsigned)batch, 1, 128, pa))
        return false;
    void *pb[] = { &B, &g->lora_t, &y, &n_out, &r, &ys, &scale };
    KPARAMS_CHECK(k_lora_b, pb);
    return launch(g, g->sw->f_lora_b, (unsigned)((n_out + 127) / 128),
                  (unsigned)batch, 1, 128, pb);
}

static bool enc_qknorm(gpu_t *g, model_t *m, CUdeviceptr v, CUdeviceptr w,
                       int n_heads, int hd, int batch, int vs) {
    float eps = m->rms_eps;
    void *p[] = { &v, &w, &hd, &eps, &vs };
    KPARAMS_CHECK(k_qknorm, p);
    return launch(g, g->sw->f_qknorm, n_heads, batch, 1, 64, p);
}

// Exact staged form for full-width QK norms (OLMo 2/3, R18.12.8): stages x into
// shared memory across 512 threads, runs the same 64 FMA chains and tree as
// k_qknorm, and spreads write-back across 512 threads. Falls back to k_qknorm
// if width's shared memory (width*4 + red[64]) exceeds the 48 KB default limit.
static bool enc_qknorm_full(gpu_t *g, model_t *m, CUdeviceptr v, CUdeviceptr w,
                            int width, int batch, int vs) {
    size_t smem = (size_t)width * sizeof(float);
    if (width <= 0 || smem + 64 * sizeof(float) > 49152 || !g->sw->f_qknorm_full)
        return enc_qknorm(g, m, v, w, 1, width, batch, vs);
    float eps = m->rms_eps;
    void *p[] = { &v, &w, &width, &eps, &vs };
    KPARAMS_CHECK(k_qknorm_full, p);
    return launch_smem(g, g->sw->f_qknorm_full, 1, (unsigned)batch, 1, 512,
                       (unsigned)smem, p);
}

// A layer's Q or K norm: one per head of hd (qwen3), or, for olmo2/olmo3
// (qk_norm_full, R4.50.5 / R18.12.8), one over the whole projection, width wide
// (q_dim or kv_dim), via the bit-identical staged entry k_qknorm_full.
static bool enc_qk_norm(gpu_t *g, model_t *m, CUdeviceptr v, CUdeviceptr w, int n_heads,
                        int hd, int width, int batch, int vs) {
    return m->qk_norm_full ? enc_qknorm_full(g, m, v, w, width, batch, vs)
                           : enc_qknorm(g, m, v, w, n_heads, hd, batch, vs);
}

// A branch's input in xb: the residual x normed by the branch's pre-norm, or,
// where the block has none (olmo2's post-norm-only blocks, R4.50.5), the
// residual itself, copied column by column (x is n_embd-strided, xb xdim):
// the CPU's branch reads the residual unnormed (layer_mixer_input).
static bool enc_branch_in(gpu_t *g, model_t *m, CUdeviceptr norm, int n_embd, int batch,
                          int xdim) {
    if (norm) return enc_rmsnorm(g, g->x, g->xb, norm, n_embd, m->rms_eps, batch, n_embd, xdim);
    void *p[] = { &g->xb, &g->x, &n_embd, &xdim, &n_embd };
    KPARAMS_CHECK(k_moe_copy_cols, p);
    return launch(g, g->sw->f_moe_copy, (unsigned)(n_embd + 255) / 256, batch, 1, 256, p);
}

static bool enc_rope(gpu_t *g, model_t *m, CUdeviceptr v, int n_heads,
                     int batch, int vs, int l) {
    // sliding-window layers rope at their own base with no YaRN scale;
    // heterogeneous archs (gemma4) also rotate fewer dims on local layers
    bool local = model_is_swa(m, l);
    rope_args a = { model_head_dim(m, l), n_heads, model_rope_dim(m, l) / 2,
                    m->rope_neox, model_rope_mscale(m, l) };
    CUdeviceptr fr = rope_table(g, local);   // the instance's factor set (R4.40.2)
    void *p[] = { &v, &fr, &a, &g->pos_dev, &vs };
    KPARAMS_CHECK(k_rope, p);
    return launch(g, g->sw->f_rope, (a.half_dim + 31) / 32, n_heads, batch, 32, p);
}

static bool enc_scale(gpu_t *g, CUdeviceptr x, float s, int n, int batch, int xs) {
    void *p[] = { &x, &s, &n, &xs };
    KPARAMS_CHECK(k_scale, p);
    return launch(g, g->sw->f_scale, (n + 255) / 256, batch, 1, 256, p);
}

// Rope and the attention temperature, mirroring the CPU tail. llama 4's NoPE
// layer skips rope and instead scales Q by a per-token factor that grows with
// position; mistral3 scales every layer's Q by it after the rotation
// (model_temp_applies). The factor differs per token, so this is one
// enc_scale per column rather than one for the tile. Only reached by a model
// that declares the knob.
static bool enc_rope_or_temp(gpu_t *g, model_t *m, CUdeviceptr q, int n_heads,
                             int tn, int q_dim, int l, int pos,
                             bool (*rope)(gpu_t *, model_t *, CUdeviceptr, int, int, int, int)) {
    if (model_layer_ropes(m, l) && !rope(g, m, q, n_heads, tn, q_dim, l)) return false;
    if (!model_temp_applies(m, l)) return true;
    for (int b = 0; b < tn; b++) {
        float ts = model_attn_temp(m, pos + b);
        if (ts == 1.0f) continue;
        CUdeviceptr col = q + (CUdeviceptr)((size_t)b * q_dim * sizeof(float));
        if (!enc_scale(g, col, ts, q_dim, 1, q_dim)) return false;
    }
    return true;
}


static bool enc_add(gpu_t *g, CUdeviceptr x, CUdeviceptr d, int n,
                    int batch, int xs, int ds) {
    void *p[] = { &x, &d, &n, &xs, &ds };
    KPARAMS_CHECK(k_add, p);
    return launch(g, g->sw->f_add, (n + 255) / 256, batch, 1, 256, p);
}

// gemma4 E-series per-layer embedding branch, mirroring the CPU tail in
// model.c: gate the post-FFN residual into the PLE width, multiply it by this
// layer's slice of the per-token table, project back and RMS-norm, then add.
// Runs after the FFN residual and before the layer output scale.
//
// xb is free here (its FFN output already went into x) and doubles as the
// projection destination, matching what the CPU path reuses.
static bool enc_ple(gpu_t *g, model_t *m, const layer_t *ly, int l,
                    int tn, int xdim) {
    if (!ly->ple_gate) return true;
    int P = m->n_embd_ple, n_embd = m->n_embd;
    size_t per_tok = (size_t)m->n_layer * P;
    if (!enc_mv(g, m, ly->ple_gate, g->x, g->ple_g, n_embd, P, 0,
                tn, n_embd, P))
        return false;
    // k_gelu_mul is gelu(a)*b elementwise in place on a — the same tanh
    // approximation gated_act(ACT_GELU, ...) uses on the host. The slice
    // stride is per_tok, so each token reads its own layer-l window.
    for (int b = 0; b < tn; b++) {
        CUdeviceptr gate = g->ple_g + (CUdeviceptr)((size_t)b * P * sizeof(float));
        CUdeviceptr slice = g->ple +
            (CUdeviceptr)(((size_t)b * per_tok + (size_t)l * P) * sizeof(float));
        void *p[] = { &gate, &slice, &P };
        KPARAMS_CHECK(k_gelu_mul, p);
        if (!launch(g, g->sw->f_gelu, (P + 255) / 256, 1, 1, 256, p))
            return false;
    }
    if (!enc_mv(g, m, ly->ple_proj, g->ple_g, g->xb, P, n_embd, 0,
                tn, P, xdim))
        return false;
    if (!enc_rmsnorm(g, g->xb, g->xb, g->sw->ple_pn[l], n_embd, m->rms_eps,
                     tn, xdim, xdim))
        return false;
    return enc_add(g, g->x, g->xb, n_embd, tn, n_embd, xdim);
}

static bool enc_actmul(gpu_t *g, model_t *m, CUdeviceptr a, CUdeviceptr b, int n) {
    void *p[] = { &a, &b, &n };
    CUfunction f = m->ffn_act == ACT_SWIGLU_OAI ? g->sw->f_swiglu
                 : m->ffn_act == ACT_GELU       ? g->sw->f_gelu
                 : m->ffn_act == ACT_GELU_ERF   ? g->sw->f_gelu_erf
                                                : g->sw->f_silu;
    return launch(g, f, (n + 255) / 256, 1, 1, 256, p);
}

// Apertus's dense FFN is ungated: up -> xIELU -> down. The four effective
// parameters were transformed once at model load and are passed by value for
// the current layer, matching the CPU xielu() helper without device tables.
static bool enc_relu2(gpu_t *g, CUdeviceptr x, int n) {
    void *p[] = { &x, &n };
    KPARAMS_CHECK(k_relu2, p);
    return launch(g, g->sw->f_relu2, (n + 255) / 256, 1, 1, 256, p);
}

static bool enc_xielu(gpu_t *g, CUdeviceptr x, int n,
                      float an, float ap, float b, float eps) {
    void *p[] = { &x, &n, &an, &ap, &b, &eps };
    KPARAMS_CHECK(k_xielu, p);
    return launch(g, g->sw->f_xielu, (n + 255) / 256, 1, 1, 256, p);
}

// Per-sequence teardown. The shared weights are not touched here beyond
// dropping this instance's reference: another slot may still be decoding
// against them, and only the last release frees them.
// The adapter's device copy, released by BOTH the public unbind (an adapter
// dropped from a live model) and context teardown (the model going away, where
// m->gpu is already NULL and the public entry point cannot reach it).
static void lora_dev_release(gpu_t *g) {
    g->lora_generation++;
    for (int i = 0; i < g->lora_n; i++) {
        if (g->lora_a && g->lora_a[i]) cu.MemFree(g->lora_a[i]);
        if (g->lora_b && g->lora_b[i]) cu.MemFree(g->lora_b[i]);
    }
    if (g->lora_t) cu.MemFree(g->lora_t);
    free(g->lora_a);     g->lora_a = NULL;
    free(g->lora_b);     g->lora_b = NULL;
    free(g->lora_r_of);  g->lora_r_of = NULL;
    free(g->lora_scale); g->lora_scale = NULL;
    g->lora_t = 0;
    g->lora_r = 0;
    g->lora_n = 0;
}

static void gpu_ctx_free(model_t *m, gpu_t *g) {
    (void)m;
    if (!g) return;
    if (g->hc_check)
        fprintf(stderr, "gpu: Qwen4 speed test hc_pairs=%u hc_checked=%d splitk=%lu\n",
                g->hc_pair_count, g->hc_checked, gpu_splitk_dispatches());
    if (g->sw && g->sw->ctx) cu.CtxSetCurrent(g->sw->ctx);
    route_replay_flush(g);
    if (g->ple4_pending && g->stream) cu.StreamSynchronize(g->stream);
    if (g->ple4_frame) cu.MemFreeHost(g->ple4_frame);
    if (g->ple4_copied) cu.EventDestroy(g->ple4_copied);
    free(g->ple4_ref);
    free(g->ple4_actual);
    if ((g->ple4_host_rows || g->ple4_device_rows) && getenv("RUNNER_DEBUG_VRAM"))
        fprintf(stderr, "ple4: device_rows=%llu host_rows=%llu input_bytes=%llu middle_bytes=%llu barriers=%llu checked=%llu\n",
                (unsigned long long)g->ple4_device_rows, (unsigned long long)g->ple4_host_rows,
                (unsigned long long)(g->ple4_device_rows * g->ple4.frame),
                (unsigned long long)(g->ple4_host_rows * 8 * m->hc_count * m->n_embd),
                (unsigned long long)g->ple4_barriers,
                (unsigned long long)g->ple4_checked);
    if (g->qsa_decode_queries && getenv("RUNNER_DEBUG_VRAM"))
        fprintf(stderr, "qsa-decode-stage: queries=%llu hit_rows=%llu uploaded_rows=%llu h2d_bytes=%llu "
                        "index_bytes=%llu runs=%llu scatters=%llu quota_groups=%d\n",
                (unsigned long long)g->qsa_decode_queries, (unsigned long long)g->qsa_decode_hits,
                (unsigned long long)g->qsa_decode_rows, (unsigned long long)g->qsa_decode_h2d,
                (unsigned long long)g->qsa_decode_index_bytes, (unsigned long long)g->qsa_decode_runs,
                (unsigned long long)g->qsa_decode_scatters, g->qsa_delta_quota);
    lora_dev_release(g);
    for (int i = 0; i < 2; i++) {
        if (g->gexec[i] && cu.GraphExecDestroy) cu.GraphExecDestroy(g->gexec[i]);
        if (g->graph[i] && cu.GraphDestroy) cu.GraphDestroy(g->graph[i]);
    }
    if (g->qsa_pack_pending) cu.StreamSynchronize(g->stream);
    if (g->stream && cu.StreamDestroy) cu.StreamDestroy(g->stream);
    if (g->tap_host && cu.MemHostUnregister) cu.MemHostUnregister(g->tap_host);
    // every row of the instance table (MGB_OFF), so nothing allocated is left
    // off this list; a V that is K's rows is freed once. The hyper-connection
    // streams, the split-K partials and the shared expert were missing from the
    // hand-kept list until 2026-10-20 (tests/test_cuda_teardown.c).
    for (int id = 0; id < MGB_BATCH_LOGITS; id++) {
        const CUdeviceptr p = *mgb_field(g, (model_gpu_buf)id);
        if (p && !(id == MGB_VC && p == g->kc)) cu.MemFree(p);
    }
    free(g->dev_koff); free(g->dev_voff);
    if (g->qsa_delta_quota) cu.MemFreeHost(g->h_qsa_stage_k);
    else free(g->h_qsa_stage_k);
    free(g->h_qsa_keep);
    free(g->h_qsa_row_map); free(g->h_qsa_row_pos); free(g->h_qsa_row_len);
    free(g->h_qsa_grp_slot); free(g->h_qsa_touched);
    free(g->h_x); free(g->h_logits); free(g->h_moe_logits);
    free(g->h_ple); free(g->h_ple_tmp);
    free(g->h_moe_sel); free(g->h_moe_selw);
    free(g->h_hot_sel); free(g->h_hot_x); free(g->h_hot_terms);
    free(g->h_moe_gidx); free(g->h_moe_gw);
    free(g->tr_pos); free(g->tr_sel); free(g->tr_w); free(g->tr_norm);
    free(g->h_moe_gpos); free(g->h_moe_gsel);
    if (g->kvg_host) {
        if (g->kvg_pinned && cu.MemFreeHost) cu.MemFreeHost(g->kvg_host);
        else free(g->kvg_host);
    }
    free(g->h_kvg_tab);
    free(g->snap_ord);
    shared_release(g->sw);
    free(g);
}

static void prof_report_mode(int md, const char *label) {
    if (prof.n_tiles[md] == 0) return;
    double gpu_sum = 0;
    for (int i = 0; i < PH_N; i++) gpu_sum += prof.t_ph[md][i];
    double wall = prof.wall_ms[md];
    double nt = (double)prof.n_tiles[md], ntok = (double)prof.n_tokens[md];
    // On the plain path a synchronous cuMemcpyHtoD (inside stage_x) blocks on
    // g->stream, so the GPU-execution wait is charged to whichever host timer
    // issues the next blocking copy — it is NOT extra time. The GPU event sum
    // is the authoritative busy time; residual = wall - GPU-busy is the true
    // launch/host overhead (host copy timers overlap GPU and are shown raw).
    double residual = wall - gpu_sum;
    fprintf(stderr,
      "\n==== RUNNER_CUDA_PROFILE [%s] ====\n"
      "note: CUDA graphs are DISABLED while profiling — a replayed graph never\n"
      "      re-enters the instrumented launch path, so decode would report\n"
      "      0.0 ms for every phase. Decode wall time is therefore pessimistic\n"
      "      (it carries the launch overhead graphs remove); the phase SPLIT is\n"
      "      what these numbers are for.\n"
      "tiles=%lld tokens=%lld launches=%lld (%.1f/tile, %.1f/token)\n"
      "wall: %.1f ms | %.4f ms/tile | %.4f ms/token\n"
      "-- GPU phase (CUDA events, authoritative) --\n",
      label, prof.n_tiles[md], prof.n_tokens[md], prof.total_launches[md],
      prof.total_launches[md] / nt, prof.total_launches[md] / ntok,
      wall, wall / nt, wall / ntok);
    for (int i = 0; i < PH_N; i++)
        fprintf(stderr, "  %-14s %9.1f ms  %5.1f%%  %.4f ms/tile  %.4f ms/tok\n",
                PH_NAME[i], prof.t_ph[md][i],
                100.0 * prof.t_ph[md][i] / (gpu_sum ? gpu_sum : 1),
                prof.t_ph[md][i] / nt, prof.t_ph[md][i] / ntok);
    fprintf(stderr,
      "  %-14s %9.1f ms  (%.1f%% of wall)  %.4f ms/tile\n"
      "-- host-side raw QPC (overlaps GPU via sync memcpy) --\n"
      "  stage_x=%.1f  kv_copyback=%.1f  logitsDtoH=%.1f  sync-wait=%.1f ms\n"
      "  residual(wall-GPUbusy)=%.1f ms (%.1f%% of wall) = launch+host overhead\n",
      "GPU-TOTAL", gpu_sum, 100.0 * gpu_sum / (wall ? wall : 1), gpu_sum / nt,
      prof.t_stage[md], prof.t_copyback[md], prof.t_logitscp[md], prof.t_sync[md],
      residual, 100.0 * residual / (wall ? wall : 1));
}

static void prof_report(void) {
    if (!prof.on || !prof.inited) return;
    prof_report_mode(M_BATCH,  "PREFILL tile tn>1 (_b kernels)");
    prof_report_mode(M_SINGLE, "DECODE  tn==1 (k_mv_* kernels)");
    fprintf(stderr, "=============================\n");
    for (int i = 0; i < 4096; i++)
        if (prof.ev[i] && cu.EventDestroy) cu.EventDestroy(prof.ev[i]);
    prof.inited = 0;
}

// S2 (R18.12.2): in-process test seam to inject a failure inside gpu_kv_sync_host().
static _Atomic bool g_test_fail_kv_sync;

// In ASan builds, poison/unpoison host kcache/vcache rows [lo, hi) across all
// offloaded layers owned by themselves so any host reader touching an unsynced
// row trips ASan immediately.
static void kv_asan_mark(const model_t *m, int lo, int hi, bool poison) {
#ifdef RUNNER_CUDA_ASAN
    if (!m || !m->kcache || !m->vcache || lo >= hi) return;
    if (lo < 0) lo = 0;
    if (hi > m->n_ctx) hi = m->n_ctx;
    if (lo >= hi) return;
    for (int l = 0; l < m->gpu_layers && l < m->n_layer; l++) {
        if (model_kv_owner(m, l) != l || model_kv_is_ring(m, l) ||
            dev_kv_paged((const gpu_t *)m->gpu, m, l)) continue;
        size_t krow = model_k_row_bytes(m, l), vrow = model_v_row_bytes_own(m, l);
        if (krow >= 8 && (krow & 7) == 0) {
            uint8_t *kp = (uint8_t *)m->kcache + model_k_byte_off(m, l) + (size_t)lo * krow;
            size_t kb = (size_t)(hi - lo) * krow;
            if (poison) ASAN_POISON_MEMORY_REGION(kp, kb);
            else        ASAN_UNPOISON_MEMORY_REGION(kp, kb);
        }
        if (vrow >= 8 && (vrow & 7) == 0) {
            uint8_t *vp = (uint8_t *)m->vcache + model_v_byte_off(m, l) + (size_t)lo * vrow;
            size_t vb = (size_t)(hi - lo) * vrow;
            if (poison) ASAN_POISON_MEMORY_REGION(vp, vb);
            else        ASAN_UNPOISON_MEMORY_REGION(vp, vb);
        }
    }
#else
    (void)m; (void)lo; (void)hi; (void)poison;
#endif
}

// Maintain exact 1-to-1 correspondence between [g->kv_dirty_lo, g->kv_dirty_hi)
// and the ASan-poisoned host KV rows.
static void kv_dirty_set(gpu_t *g, const model_t *m, int nlo, int nhi) {
    if (!g) return;
    if (nlo >= nhi) { nlo = 0; nhi = 0; }
    int olo = g->kv_dirty_lo, ohi = g->kv_dirty_hi;
    if (olo >= ohi) {
        if (nlo < nhi) kv_asan_mark(m, nlo, nhi, true);
    } else if (nlo >= nhi) {
        kv_asan_mark(m, olo, ohi, false);
    } else if (ohi <= nlo || nhi <= olo) {
        kv_asan_mark(m, olo, ohi, false);
        kv_asan_mark(m, nlo, nhi, true);
    } else {
        if (olo < nlo) kv_asan_mark(m, olo, nlo, false);
        if (nhi < ohi) kv_asan_mark(m, nhi, ohi, false);
        if (nlo < olo) kv_asan_mark(m, nlo, olo, true);
        if (ohi < nhi) kv_asan_mark(m, ohi, nhi, true);
    }
    g->kv_dirty_lo = nlo;
    g->kv_dirty_hi = nhi;
}

static void kv_dirty_clamp_below(gpu_t *g, const model_t *m, int bound) {
    if (!g || g->kv_dirty_lo >= g->kv_dirty_hi) return;
    if (bound < 0) bound = 0;
    if (g->kv_dirty_hi > bound) {
        int nlo = g->kv_dirty_lo < bound ? g->kv_dirty_lo : 0;
        int nhi = g->kv_dirty_lo < bound ? bound : 0;
        kv_dirty_set(g, m, nlo, nhi);
    }
}

// S2 (R18.12.2) named scope guard: defer host KV copy-back only on prefill
// (n > 1) of f32/f16 K/V on a fully device-resident dense model. Quantized K/V,
// rings, recurrent state, MoE, partial splits sharing the cache,
// speculative verify/keep snapshots, and training all stay eager.
static bool kv_lazy_prefill_ok(const gpu_t *g, const model_t *m, int n, bool partial) {
    if (!g || !m || n <= 1) return false;
    if (partial || m->gpu_layers < m->n_layer) return false;       // partial split stays eager
    if (m->kv_q8 || m->kv_fp4 || m->kv_split) return false;        // quantized K/V stays eager
    if (model_kv_ring_active(m)) return false;                     // KV rings stay eager
    if (model_has_recurrent(m)) return false;                      // recurrent state stays eager
    if (m->n_expert > 0) return false;                             // dense models only
    if (model_has_training_state(m)) return false;                 // training stays eager
    if (m->want_hidden || m->spec_exact || m->spec_want_all > 0) return false;
    if (g->snap_on) return false;
    return true;
}

void gpu_free(model_t *m) {
    prof_report();
    gpu_t *g = m->gpu;
    if (g) kv_dirty_set(g, m, 0, 0);
    m->gpu = NULL;
    gpu_ctx_free(m, g);
}

// Move the device-resident recurrent layers' state between the device
// buffers and the host buffers (m->ssm_conv_state / m->ssm_state_mem), layer
// by layer at the same offsets, for the layers this context runs. `prev`
// selects the pre-forward rollback copy (the fallback path wants the state
// the failed forward started from); otherwise the live state. Per-layer sizes
// follow the allocation in gpu_init exactly: qwen35 keeps a [v_heads x state
// x state] DeltaNet matrix, Mamba-2 an [inner x state] one, and both keep the
// (conv_kernel - 1) x conv_dim ring. The host layout is the same (model.c
// recurrent_conv_bytes / recurrent_state_bytes).
// The base of half h of the double-buffered Mamba-2 SSD state.
static CUdeviceptr mamba_half(const gpu_t *g, const model_t *m, int h) {
    return g->mamba_state +
           (CUdeviceptr)h * sizeof(float) * model_rec_count(m) * m->ssm.inner * m->ssm.state;
}

static CUdeviceptr ple4_half(const gpu_t *g, int half) {
    return g->ple4_hist + (size_t)half * g->ple4.history;
}

static bool ple4_download(gpu_t *g, model_t *m) {
    return !g->ple4_live ||
           (cu.StreamSynchronize(g->stream) == 0 &&
            cu.MemcpyDtoH(m->ple4_conv_hist, ple4_half(g, g->ple4_half), g->ple4.history) == 0);
}

static bool recurrent_xfer(gpu_t *g, model_t *m, bool to_host, bool prev) {
    CUdeviceptr dconv, dstate;
    size_t conv_layer, state_layer;
    if (m->qwen35) {
        int convdim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
        conv_layer  = (size_t)(m->ssm.conv_kernel - 1) * convdim;
        state_layer = (size_t)m->ssm.v_heads * m->ssm.state * m->ssm.state;
        dconv  = prev ? g->q35_hist_prev  : g->q35_hist;
        dstate = prev ? g->q35_state_prev : g->q35_state;
    } else if ((m->granite_hybrid || m->nemotron_h) && g->mamba_state) {
        int cd = m->ssm.inner + 2 * m->ssm.groups * m->ssm.state;
        conv_layer  = (size_t)(m->ssm.conv_kernel - 1) * cd;
        state_layer = (size_t)m->ssm.inner * m->ssm.state;
        dconv  = prev ? g->mamba_conv_prev  : g->mamba_conv;
        dstate = mamba_half(g, m, prev ? g->rec_prev : g->rec_cur);
    } else {
        return true;   // no device-resident fold in this context
    }
    for (int l = 0; l < m->gpu_layers; l++) {
        if (!m->layers[l].recurrent) continue;
        float *hconv  = m->ssm_conv_state + model_rec_slot(m, l) * conv_layer;
        float *hstate = m->ssm_state_mem + model_rec_slot(m, l) * state_layer;
        CUdeviceptr dc = dconv + model_rec_slot(m, l) * conv_layer * sizeof(float);
        CUdeviceptr ds = dstate + model_rec_slot(m, l) * state_layer * sizeof(float);
        if (to_host) {
            if (conv_layer && cu.MemcpyDtoH(hconv, dc, conv_layer * sizeof(float)) != 0)
                return false;
            if (cu.MemcpyDtoH(hstate, ds, state_layer * sizeof(float)) != 0)
                return false;
        } else {
            if (conv_layer && cu.MemcpyHtoD(dc, hconv, conv_layer * sizeof(float)) != 0)
                return false;
            if (cu.MemcpyHtoD(ds, hstate, state_layer * sizeof(float)) != 0)
                return false;
        }
    }
    return true;
}

// Turn mark (model_recurrent_mark): the live fold, both directions. The host
// buffers are the seam the mark copies through, so a mark on an offloaded
// recurrent slot costs one fold-sized PCIe copy per request at the prompt
// boundary and one more on the resume, both far below re-folding the prompt.
bool gpu_recurrent_download(model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g) return true;
    if (!g->sw || !g->sw->ctx || cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    return recurrent_xfer(g, m, true, false) && ple4_download(g, m);
}

bool gpu_recurrent_upload(model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g) return true;
    g->ple4_live = false;
    qsa_delta_reset(g);
    if (!g->sw || !g->sw->ctx || cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    return recurrent_xfer(g, m, false, false);
}

// A runtime GPU failure on CUDA is fully recoverable on the host: the host KV
// cache is the authoritative copy and the device one is a mirror, so there is
// nothing to rescue before releasing. Freeing rather than orphaning matters
// now that weights are shared — an abandoned context would keep every other
// slot's copy of them alive too.
static bool fwd_tile(gpu_t *g, model_t *m, const int32_t *tokens, int tn,
                     int pos, bool want_logits, int l0, int l1);
static bool gpu_hc_mix(gpu_t *g, model_t *m, CUdeviceptr w_norm,
                       gguf_tensor *w_down, gguf_tensor *w_up, gguf_tensor *w_inject,
                       CUdeviceptr x_hc_rows, CUdeviceptr y, int ys, int tn);
// ---- NextN/MTP head on the device ----------------------------------------
// The CPU head's twin (model.c mtp_run): per queued pair (h, tok) the input
// per stream is [enorm(embed(tok)) ; hnorm_c(h_c)], projected by eh_proj into
// the block's wide residual, the block runs through fwd_tile at index
// n_layer (its own KV region, its experts where --cpu-moe left them), the
// next chained step reads the wide residual and the logits read it through
// the block's own stream mixer. Hidden rows never leave the device: the
// trunk's x_hc rows are copied into the queue (gpu_mtp_note_row) and the
// chained hidden stays in mtp_hid.
bool gpu_mtp_bound(const model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    return g && g->mtp_h && m->mtp_ready && m->gpu_layers >= m->n_layer;
}

bool gpu_mtp_note_row(model_t *m, int row) {
    gpu_t *g = m->gpu;
    if (!gpu_mtp_bound(m) || row < 0 || row >= m->n_batch) return false;
    size_t hcd = (size_t)mtp_streams(m) * m->n_embd * sizeof(float);
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    // mtp_rows holds every tile of the last forward (x_hc only the last tile)
    return cu.MemcpyDtoD(g->mtp_pending, g->mtp_rows + (size_t)row * hcd, hcd) == 0;
}

// after a trunk tile: file its final residual rows (wide under hyper-connections) for the head
static bool mtp_save_rows(gpu_t *g, model_t *m, int i, int tn) {
    if (!g->mtp_rows) return true;
    size_t hcd = (size_t)mtp_streams(m) * m->n_embd * sizeof(float);
    if (i + tn > m->n_batch) return true;
    if (cu.StreamSynchronize(g->stream) != 0) return false;   // the tile's kernels first
    return cu.MemcpyDtoD(g->mtp_rows + (size_t)i * hcd, m->hyper_conn ? g->x_hc : g->x,
                         (size_t)tn * hcd) == 0;
}

bool gpu_mtp_queue_pending(model_t *m, int slot) {
    gpu_t *g = m->gpu;
    if (!gpu_mtp_bound(m) || slot < 0 || slot >= m->n_batch) return false;
    size_t hcd = (size_t)mtp_streams(m) * m->n_embd * sizeof(float);
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    return cu.MemcpyDtoD(g->mtp_h + (size_t)slot * hcd, g->mtp_pending, hcd) == 0;
}

bool gpu_mtp_reset(model_t *m, int pos) {
    gpu_t *g = m->gpu;
    if (!gpu_mtp_bound(m)) return false;
    if (dev_kv_paged(g, m, m->n_layer))
        qsa_delta_invalidate_layer(g, m, m->n_layer, pos, 0);
    if (pos != 0) return true;
    size_t hcd = (size_t)mtp_streams(m) * m->n_embd * sizeof(float);
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    return cu.MemsetD8(g->mtp_pending, 0, hcd) == 0;
}

// Run n queued pairs (h from mtp_h, or the chained mtp_hid when chained) at
// positions pos..pos+n-1; want_logits leaves the last row's head logits in
// m->mtp_logits (host) and the last wide residual in mtp_hid.
static bool set_pos(gpu_t *g, int pos, int tn);
bool gpu_mtp_run(model_t *m, bool chained, int slot0, const int32_t *tok, int n, int pos,
                 bool want_logits) {
    gpu_t *g = m->gpu;
    if (!gpu_mtp_bound(m) || n < 1 || n > g->win || (chained && n != 1) ||
        pos < 0 || pos > m->n_ctx - n || slot0 < 0 || slot0 + n > m->n_batch) return false;
    int E = m->n_embd, hc = mtp_streams(m), hcd = hc * E, l = m->n_layer;
    // the block's residual: the wide x_hc, or the narrow x of a plain model
    CUdeviceptr res = m->hyper_conn ? g->x_hc : g->x;
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    // embeddings of the pair tokens, dequantized on the host like stage_x
    size_t ers = ggml_row_size(m->mtp_embd->type, E);
    for (int b = 0; b < n; b++) {
        float *hx = g->h_x + (size_t)b * E;
        int32_t id = tok[b];
        if (id < 0 || id >= m->n_vocab) id = 0;
        dequant_row(m->mtp_embd->type, (uint8_t *)m->mtp_embd->data + (size_t)id * ers, hx, E);
        if (m->mtp_embd->scale != 1.0f) for (int i = 0; i < E; i++) hx[i] *= m->mtp_embd->scale;
    }
    if (cu.MemcpyHtoD(g->mtp_en, g->h_x, sizeof(float) * (size_t)n * E) != 0 ||
        !set_pos(g, pos, n))   // the block's rows start at pos
        return false;
    CUdeviceptr hsrc = chained ? g->mtp_hid : g->mtp_h + (size_t)slot0 * hcd * sizeof(float);
    // the normed embedding goes through xb (not in place: the norm kernel's
    // read and write loops are not guaranteed ordered against each other)
    if (!enc_rmsnorm(g, g->mtp_en, g->xb, g->sw->mtp_enorm, E, m->rms_eps, n, E, E))
        return false;
    {
        float eps = m->rms_eps; int xs = hcd;
        void *pn[] = { &hsrc, &g->mtp_hn, &g->sw->mtp_hnorm, &E, &hc, &eps, &xs, &xs };
        KPARAMS_CHECK(k_rmsnorm_grouped, pn);
        if (!launch(g, g->sw->f_rmsnorm_grouped, hc, n, 1, 256, pn)) return false;
    }
    {
        void *pc[] = { &g->xb, &g->mtp_hn, &g->mtp_cat, &E, &hc };
        KPARAMS_CHECK(k_mtp_cat, pc);
        if (!launch(g, g->sw->f_mtp_cat, hc, n, 1, 256, pc)) return false;
    }
    // eh_proj over the n*hc stream rows straight into the block's wide residual,
    // a tile of columns at a time (the batched matvecs take at most MVB columns)
    for (int r0 = 0; r0 < n * hc; r0 += MVB) {
        int rc = n * hc - r0 < MVB ? n * hc - r0 : MVB;
        if (!enc_mv(g, m, m->mtp_eh_proj, g->mtp_cat + (size_t)r0 * 2 * E * sizeof(float),
                    res + (size_t)r0 * E * sizeof(float), 2 * E, E, 0, rc, 2 * E, E))
            return false;
    }
    if (!fwd_tile(g, m, tok, n, pos, false, l, l + 1)) return false;
    CUdeviceptr last = res + (size_t)(n - 1) * hcd * sizeof(float);
    if (!m->hyper_conn) {
        // one stream (model.c mtp_run): the head norm writes the hidden the
        // next chained step pairs with, and the LM head reads it
        if (!want_logits) return cu.StreamSynchronize(g->stream) == 0;
        if (!enc_rmsnorm(g, last, g->mtp_hid, g->sw->mtp_head_norm, E, m->rms_eps, 1, E, E) ||
            !enc_mv(g, m, m->mtp_head, g->mtp_hid, g->logits, E, m->n_vocab, 0, 1, 0, 0) ||
            cu.StreamSynchronize(g->stream) != 0 ||
            cu.MemcpyDtoH(m->mtp_logits, g->logits, sizeof(float) * (size_t)m->n_vocab) != 0)
            return false;
        return true;
    }
    // the copies below are plain (default-stream) copies: wait for the block
    if (cu.StreamSynchronize(g->stream) != 0) return false;
    if (cu.MemcpyDtoD(g->mtp_hid, last, (size_t)hcd * sizeof(float)) != 0) return false;
    if (want_logits) {
        if (!gpu_hc_mix(g, m, g->sw->mtp_head_norm, m->mtp_hc_head_down, m->mtp_hc_head_up,
                        NULL, last, g->xb, 0, 1)) return false;
        if (!enc_mv(g, m, m->mtp_head, g->xb, g->logits, E, m->n_vocab, 0, 1, 0, 0)) return false;
        if (cu.StreamSynchronize(g->stream) != 0) return false;
        if (cu.MemcpyDtoH(m->mtp_logits, g->logits, sizeof(float) * (size_t)m->n_vocab) != 0)
            return false;
    } else if (cu.StreamSynchronize(g->stream) != 0) {
        return false;
    }
    // The head owns its position clock, independent of trunk verification.
    // Paged KV was stored directly in the head's host rows; chained draft
    // rows are provisional, and catch-up rewrites them with accepted pairs.
    // Its device index is not part of the trunk's KV synchronization.
    return true;
}

// Speculative rollback of the device fold: the forward that advanced it
// copied the pre-forward state to the *_prev buffers, so one forward after
// the snapshot the rollback is a device-to-device copy. More than one
// forward (or none) since the snapshot means the copy is stale: refuse, and
// the caller rebuilds the fold from the history.
bool gpu_recurrent_rollback_mark(model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g) return false;
    if (g->ple4_live && (cu.CtxSetCurrent(g->sw->ctx) != 0 || !ple4_download(g, m))) return false;
    g->fwd_snap = g->fwd_count;
    return true;
}

// Restore the device fold to its state after row r of the last keep-forward
// (r = 0 is after the pending token, r = acc after the last accepted draft):
// no re-fold. false = no checkpoint for that row (caller rolls back instead).
bool gpu_recurrent_restore_row(model_t *m, int r) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || !g->snap_rows || r < 0 || r >= g->snap_valid) return false;
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    qsa_delta_rewind(g, m, m->ssm_snap_pos < 0 ? 0 : m->ssm_snap_pos + r + 1);
    if ((m->granite_hybrid || m->nemotron_h) && g->mamba_state && g->snap_ord) {
        // the round's last row wrote the live half; an earlier row's state
        // and conv window come back from its slot into the half the next
        // forward reads (rec_cur) and the ring
        if (r < g->snap_valid - 1) {
            int cd = m->ssm.inner + 2 * m->ssm.groups * m->ssm.state;
            size_t sl = (size_t)m->ssm.inner * m->ssm.state;
            size_t hl = (size_t)(m->ssm.conv_kernel - 1) * cd;
            for (int l = 0; l < m->n_layer; l++) {
                int o = g->snap_ord[l];
                if (o < 0) continue;
                size_t slot = (size_t)r * g->snap_nrec + o;
                if (cu.MemcpyDtoDAsync(mamba_half(g, m, g->rec_cur) + model_rec_slot(m, l) * sl * sizeof(float),
                                       g->snap_state + slot * sl * sizeof(float),
                                       sl * sizeof(float), g->stream) != 0 ||
                    (hl && cu.MemcpyDtoDAsync(g->mamba_conv + model_rec_slot(m, l) * hl * sizeof(float),
                                              g->snap_hist + slot * hl * sizeof(float),
                                              hl * sizeof(float), g->stream) != 0))
                    return false;
            }
            if (cu.StreamSynchronize(g->stream) != 0) return false;
        }
        g->snap_valid = 0;
        return true;
    }
    if (!m->qwen35) return false;
    int convdim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
    size_t hb = sizeof(float) * model_rec_count(m) * (m->ssm.conv_kernel - 1) * convdim;
    size_t sb = sizeof(float) * model_rec_count(m) * m->ssm.v_heads * m->ssm.state * m->ssm.state;
    if (cu.StreamSynchronize(g->stream) != 0) return false;
    if ((hb && cu.MemcpyDtoD(g->q35_hist, g->snap_hist + (size_t)r * hb, hb) != 0) ||
        cu.MemcpyDtoD(g->q35_state, g->snap_state + (size_t)r * sb, sb) != 0)
        return false;
    g->snap_valid = 0;
    g->ple4_live = false;
    return true;
}

bool gpu_recurrent_rollback(model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || g->fwd_count != g->fwd_snap + 1) return false;
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    qsa_delta_rewind(g, m, m->ssm_snap_pos);
    if (m->qwen35) {
        int convdim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
        size_t hist_bytes = sizeof(float) * model_rec_count(m) * (m->ssm.conv_kernel - 1) * convdim;
        size_t state_bytes = sizeof(float) * model_rec_count(m) * m->ssm.v_heads * m->ssm.state * m->ssm.state;
        if ((hist_bytes && cu.MemcpyDtoD(g->q35_hist, g->q35_hist_prev, hist_bytes) != 0) ||
            cu.MemcpyDtoD(g->q35_state, g->q35_state_prev, state_bytes) != 0)
            return false;
    } else if ((m->granite_hybrid || m->nemotron_h) && g->mamba_state) {
        int cd = m->ssm.inner + 2 * m->ssm.groups * m->ssm.state;
        size_t conv_bytes = sizeof(float) * model_rec_count(m) * (m->ssm.conv_kernel - 1) * cd;
        if (cu.MemcpyDtoD(g->mamba_conv, g->mamba_conv_prev, conv_bytes) != 0)
            return false;
        g->rec_cur = g->rec_prev;   // the forward's input half, untouched by it
    }
    // the restored state is now also the pre-forward state of the next forward
    g->fwd_snap = g->fwd_count;
    if (cu.CtxSynchronize() != 0) return false;
    g->ple4_live = false;
    return true;
}

// R3.68: this backend allocates its KV cache whole, so every row is ready
bool gpu_kv_reserve(model_t *m, int rows, char *why, size_t cap) {
    (void)m; (void)rows; (void)why; (void)cap;
    return true;
}
bool gpu_kv_rows(const model_t *m, int *mapped, int *step) {
    (void)m; (void)mapped; (void)step;
    return false;
}
const char *gpu_last_error(const model_t *m) {
    (void)m;
    return "";
}

void gpu_disable(model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    // S2 (R18.12.2): rescue any device-only KV rows back to the host before
    // releasing the backend. If the device does not answer, unpoison the host
    // cache and mark kv_sync_failed so the current forward fails cleanly
    // instead of continuing on stale host rows.
    if (g && g->kv_dirty_lo < g->kv_dirty_hi) {
        if (!gpu_kv_sync_host(m, g->kv_dirty_hi)) {
            kv_dirty_set(g, m, 0, 0);
            m->kv_sync_failed = true;
            fprintf(stderr, "gpu: failed to sync device KV rows to host: failing current forward\n");
        }
    }
    // KV is now mirrored (or kv_sync_failed is set). The recurrent fold is much larger, so
    // rescue it only on this rare fallback path instead of copying tens of
    // megabytes over PCIe after every generated token: the pre-forward
    // rollback copy is the state the failed forward started from.
    // A failed qwen35 microbatch step has read it already, checked
    // (gpu_recurrent_rescue): a second, unchecked copy is not taken.
    if (g && !g->prev_rescued && g->sw && g->sw->ctx && cu.CtxSetCurrent(g->sw->ctx) == 0)
        recurrent_xfer(g, m, true, true);
    if (g && g->ple4_live && (cu.CtxSetCurrent(g->sw->ctx) != 0 || !ple4_download(g, m)))
        m->kv_sync_failed = true;
    gpu_free(m);
}

// X3: one gather of a decoded token's KV rows, one copy back. It moves the
// same bytes to the same host slots as the per-layer copies, so it is on by
// default; RUNNER_CUDA_KV_GATHER=0 keeps the per-layer copies.
static bool gpu_kv_gather_on(void) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_KV_GATHER");
        on = !(e && *e && strcmp(e, "0") == 0);
    }
    return on == 1;
}
static _Atomic unsigned long g_kvg_tokens;
unsigned long gpu_kv_gather_tokens(void) { return g_kvg_tokens; }

static bool kv_gather_launch(gpu_t *g, model_t *m) {
    void *p[] = { &g->kc, &g->vc, &g->kvg_tab, &g->pos_dev, &g->kvg_dev };
    KPARAMS_CHECK(k_kv_gather, p);
    return launch(g, g->sw->f_kv_gather, (unsigned)m->gpu_layers, 2, 1, 256, p);
}

// Whether an n-row forward's KV rows come back through the gather: up to
// KVG_ROWS rows of one tile. Longer forwards move each layer's rows as
// spans large enough that the per-layer copies cost little per row.
static bool kv_gather_rows_ok(const gpu_t *g, int n, bool partial) {
    return g->kvg_dev && !partial && n >= 1 && n <= KVG_ROWS && n <= g->win;
}

// R3.4.1: an n-row forward's rows, each into its own staging row, from the
// row positions in kvg_pos. It replaces two synchronous copies per layer
// (and span) with one position upload, n launches of the decode gather and
// one copy back; the bytes and the host slots are the per-layer copies'.
static bool kv_gather_rows_launch(gpu_t *g, model_t *m, int pos, int n) {
    // Callers use one row or select through kv_gather_rows_ok; keep the
    // staging extent explicit here as well, including sanitizer builds.
    if (n < 1 || n > KVG_ROWS) return false;
    int hp[KVG_ROWS] = {0};
    for (int r = 0; r < n; r++) hp[r] = pos + r;
    if (cu.MemcpyHtoD(g->kvg_pos, hp, sizeof(int) * (size_t)n) != 0) return false;
    for (int r = 0; r < n; r++) {
        CUdeviceptr pp = g->kvg_pos + (size_t)r * sizeof(int);
        CUdeviceptr out = g->kvg_dev + (size_t)r * g->kvg_bytes;
        void *p[] = { &g->kc, &g->vc, &g->kvg_tab, &pp, &out };
        KPARAMS_CHECK(k_kv_gather, p);
        if (!launch(g, g->sw->f_kv_gather, (unsigned)m->gpu_layers, 2, 1, 256, p)) return false;
    }
    return true;
}

// after the forward synchronized: the rows of positions [pos, pos + n), one
// copy, then into the host cache at their slots (the host cache stays
// authoritative)
static bool qsa_state_move(gpu_t *g, model_t *m, int lo, int hi, bool upload) {
    if (lo >= hi || !m->qsa || !g->qsa_kraw || !m->qsa_kraw) return true;
    const size_t D = (size_t)m->qwen4_index_dim;
    const size_t G = (size_t)m->qsa_groups;
    const int R = m->qsa_ratio;
    const int cap = m->qsa_kraw_cap;
    const int g0 = lo / R, g1 = hi / R;
    const size_t grp_off = (size_t)g0 * D * sizeof(float);
    const size_t grp_b   = g1 > g0 ? (size_t)(g1 - g0) * D * sizeof(float) : 0;
    // raw keys live in a ring of length cap: move only the last min(hi-lo, cap)
    // rows as at most two contiguous spans
    int rlo = (hi - lo > cap) ? hi - cap : lo;
    int s_lo[2], s_hi[2], ns = 0;
    if (hi - rlo >= cap) {
        s_lo[0] = 0; s_hi[0] = cap; ns = 1;
    } else {
        int a = rlo % cap, b = (hi - 1) % cap + 1;
        if (a < b) { s_lo[0] = a; s_hi[0] = b; ns = 1; }
        else { s_lo[0] = a; s_hi[0] = cap; s_lo[1] = 0; s_hi[1] = b; ns = 2; }
    }
    for (int l = 0; l < m->gpu_layers && l < m->n_layer; l++) {
        int slot = m->qsa_slot[l];
        if (slot < 0) continue;
        size_t sraw = (size_t)slot * (size_t)cap * D * sizeof(float);
        size_t sgrp = (size_t)slot * G * D * sizeof(float);
        for (int s = 0; s < ns; s++) {
            size_t roff = (size_t)s_lo[s] * D * sizeof(float);
            size_t rb   = (size_t)(s_hi[s] - s_lo[s]) * D * sizeof(float);
            if (upload) {
                if (cu.MemcpyHtoD(g->qsa_kraw + sraw + roff,
                                  (const uint8_t *)m->qsa_kraw + sraw + roff, rb) != 0)
                    return false;
            } else {
                if (cu.MemcpyDtoH((uint8_t *)m->qsa_kraw + sraw + roff,
                                  g->qsa_kraw + sraw + roff, rb) != 0)
                    return false;
            }
        }
        if (grp_b) {
            if (upload) {
                if (cu.MemcpyHtoD(g->qsa_kgrp + sgrp + grp_off,
                                  (const uint8_t *)m->qsa_kgrp + sgrp + grp_off, grp_b) != 0)
                    return false;
            } else {
                if (cu.MemcpyDtoH((uint8_t *)m->qsa_kgrp + sgrp + grp_off,
                                  g->qsa_kgrp + sgrp + grp_off, grp_b) != 0)
                    return false;
            }
        }
    }
    return true;
}

static bool kv_gather_finish(gpu_t *g, model_t *m, int pos, int n) {
    if (cu.MemcpyDtoH(g->kvg_host, g->kvg_dev, g->kvg_bytes * (size_t)n) != 0) return false;
    const kvg_entry *t = g->h_kvg_tab;
    for (int r = 0; r < n; r++) {
        const uint8_t *row = (const uint8_t *)g->kvg_host + (size_t)r * g->kvg_bytes;
        for (int l = 0; l < m->gpu_layers; l++) {
            size_t slot = (size_t)(t[l].ring > 0 ? (pos + r) % t[l].ring : pos + r);
            const uint8_t *src = row + t[l].stage;
            memcpy((uint8_t *)m->kcache + t[l].koff + slot * t[l].krow, src, t[l].krow);
            memcpy((uint8_t *)m->vcache + t[l].voff + slot * t[l].vrow, src + t[l].krow,
                   t[l].vrow);
        }
    }
    g_kvg_tokens += (unsigned long)n;
    return qsa_state_move(g, m, pos, pos + n, false);
}

// The rows positions [lo, hi) of layer l occupy, as at most two spans of its
// storage. A flat layer's are the rows themselves. A ring layer's are the
// slots those positions write, p % kv_ring: contiguous unless they wrap, and
// the whole ring once the span is as long as it. Both sides address the
// slots the same way, so a span is the same bytes on each.
static int kv_spans(const model_t *m, int l, int lo, int hi, int s_lo[2], int s_hi[2]) {
    if (lo >= hi) return 0;
    if (!model_kv_is_ring(m, l)) { s_lo[0] = lo; s_hi[0] = hi; return 1; }
    int r = m->kv_ring;
    if (hi - lo >= r) { s_lo[0] = 0; s_hi[0] = r; return 1; }
    int a = lo % r, b = (hi - 1) % r + 1;   // slots [a, b), or [a, r) + [0, b)
    if (a < b) { s_lo[0] = a; s_hi[0] = b; return 1; }
    s_lo[0] = a; s_hi[0] = r;
    s_lo[1] = 0; s_hi[1] = b;
    return 2;
}

// one span of layer l's K and V rows between the host cache and the device
static bool kv_move(gpu_t *g, model_t *m, int l, int lo, int hi, bool up) {
    if (dev_kv_paged(g, m, l)) return true;
    size_t krow = model_k_row_bytes(m, l), vrow = model_v_row_bytes_own(m, l);
    size_t hkoff = model_k_byte_off(m, l) + (size_t)lo * krow;
    size_t hvoff = model_v_byte_off(m, l) + (size_t)lo * vrow;
    size_t dkoff = dev_k_byte_off(g, m, l) + (size_t)lo * krow;
    size_t dvoff = dev_v_byte_off(g, m, l) + (size_t)lo * vrow;
    size_t kb = (size_t)(hi - lo) * krow, vb = (size_t)(hi - lo) * vrow;
    // vb is 0 when V is K's table: the K copy already moved its rows
    if (up)
        return cu.MemcpyHtoD(g->kc + dkoff, (uint8_t *)m->kcache + hkoff, kb) == 0 &&
               (vb == 0 || cu.MemcpyHtoD(g->vc + dvoff, (uint8_t *)m->vcache + hvoff, vb) == 0);
    return cu.MemcpyDtoH((uint8_t *)m->kcache + hkoff, g->kc + dkoff, kb) == 0 &&
           (vb == 0 || cu.MemcpyDtoH((uint8_t *)m->vcache + hvoff, g->vc + dvoff, vb) == 0);
}

// upload host KV rows [lo, hi) for every device layer: rows the device does
// not hold as the host does (gpu_forward_batch's kv_rows)
static bool kv_upload(gpu_t *g, model_t *m, int lo, int hi) {
    if (lo >= hi) return true;
    for (int l = 0; l < m->gpu_layers; l++) {
        int a[2], b[2], ns = kv_spans(m, l, lo, hi, a, b);
        for (int s = 0; s < ns; s++)
            if (!kv_move(g, m, l, a[s], b[s], true)) return false;
    }
    return qsa_state_move(g, m, lo, hi, true);
}

// copy device KV rows [lo, hi) back to the (authoritative) host cache
static bool kv_copyback(gpu_t *g, model_t *m, int lo, int hi) {
    if (lo >= hi) return true;
    for (int l = 0; l < m->gpu_layers; l++) {
        int a[2], b[2], ns = kv_spans(m, l, lo, hi, a, b);
        for (int s = 0; s < ns; s++)
            if (!kv_move(g, m, l, a[s], b[s], false)) return false;
    }
    return qsa_state_move(g, m, lo, hi, false);
}

// stage the tile's token embeddings into g->x (host dequant + one HtoD);
// kept outside fwd_tile so graph capture records kernels only
// E-series: run the per-layer-embedding pre-pass on the host over the freshly
// staged embeddings and ship its result. Once per forward, so the transfer is
// n_tokens * n_layer * n_embd_ple floats — 43 KB for a single E4B token.
static bool stage_ple(gpu_t *g, model_t *m, const int32_t *tokens, int tn) {
    if (m->n_embd_ple <= 0) return true;
    size_t per_tok = (size_t)m->n_layer * m->n_embd_ple;
    model_ple_prepass(m, tokens, tn, g->h_x, g->h_ple, g->h_ple_tmp);
    if (m->cpu_mv_failed) return false;
    return cu.MemcpyHtoD(g->ple, g->h_ple,
                         sizeof(float) * (size_t)tn * per_tok) == 0;
}

static bool ple4_prepare(gpu_t *g, model_t *m, int n) {
    g->ple4_step = g->ple4_frame && n == 1 && !m->prefill_pass && m->spec_want_all == 0;
    if (!g->ple4_step) {
        if (!g->ple4_live) return true;
        if (!ple4_download(g, m)) return false;
        memcpy(m->ple4_fwd_snap, m->ple4_conv_hist, g->ple4.history);
        g->ple4_live = false;
        return true;
    }
    if (g->ple4_live) return true;
    if (cu.MemcpyHtoD(ple4_half(g, g->ple4_half), m->ple4_conv_hist, g->ple4.history) != 0)
        return false;
    g->ple4_live = true;
    return true;
}

static bool ple4_stage(gpu_t *g, model_t *m, int32_t token, int pos) {
    if (g->ple4_pending && cu.EventSynchronize(g->ple4_copied) != 0) return false;
    model_ple4_stage(m, token, pos, g->ple4_frame);
    if (cu.MemcpyHtoDAsync(g->ple4_work, g->ple4_frame, g->ple4.frame, g->stream) != 0) return false;
    g->ple4_pending = true;
    if (cu.EventRecord(g->ple4_copied, g->stream) != 0) return false;
    CUdeviceptr no_weights = 0, unused = 0;
    int e = m->n_embd, ed = 0, lanes = 0;
    void *args[] = {&g->ple4_work, &g->x, &g->x_hc, &no_weights, &unused, &e, &ed, &lanes};
    KPARAMS_CHECK(k_ple4_project, args);
    return launch(g, g->sw->f_ple4_project, (unsigned)(4 * e + 255) / 256, 1, 1, 256, args);
}

static bool ple4_compare(gpu_t *g, CUdeviceptr actual, const float *expected,
                         size_t bytes, const char *stage) {
    if (cu.MemcpyDtoH(g->ple4_actual, actual, bytes) != 0) return false;
    if (memcmp(g->ple4_actual, expected, bytes) == 0) return true;
    size_t i = 0;
    while (memcmp(g->ple4_actual + i, expected + i, sizeof(float)) == 0) i++;
    fprintf(stderr, "gpu: PLE parity failure at %s element %zu: CPU %a CUDA %a\n",
            stage, i, expected[i], g->ple4_actual[i]);
    return false;
}

static bool ple4_apply(gpu_t *g, model_t *m, int32_t token, int pos) {
    const layer_t *ly = &m->layers[1];
    int e = m->n_embd, ed = m->ple4_n_heads * m->ple4_head_dim;
    CUdeviceptr result = g->ple4_work + g->ple4.frame;
    CUdeviceptr norms = g->sw->ple4_weights + ly->ple4_key->nbytes + ly->ple4_value->nbytes;
    size_t wide_bytes = sizeof(float) * 4 * (size_t)e;
    CUdeviceptr trace = 0;
    if (g->ple4_ref) {
        if (!ple4_download(g, m) || cu.MemcpyDtoH(m->x_hc, g->x_hc, wide_bytes) != 0 ||
            !model_ple4_block_host(m, 1, &token, 1, pos, g->ple4_ref)) return false;
        trace = result + g->ple4.scratch;
    }
    void *project[] = {&g->ple4_work, &g->x, &g->x_hc, &g->sw->ple4_weights, &result,
                       &e, &ed, &g->ple4.bf16_lanes};
    KPARAMS_CHECK(k_ple4_project, project);
    if (!launch(g, g->sw->f_ple4_project, (unsigned)(5 * e + 7) / 8, 1, 1, 256, project)) return false;
    CUdeviceptr history = ple4_half(g, g->ple4_half), next = ple4_half(g, 1 - g->ple4_half);
    void *apply[] = {&g->x_hc, &result, &norms, &history, &next, &e, &m->rms_eps, &trace};
    KPARAMS_CHECK(k_ple4_apply, apply);
    if (!launch(g, g->sw->f_ple4_apply, 4, 1, 1, 256, apply)) return false;
    if (trace) {
        if (cu.StreamSynchronize(g->stream) != 0 ||
            !ple4_compare(g, trace, g->ple4_ref, g->ple4.trace, "intermediate") ||
            !ple4_compare(g, g->x_hc, m->x_hc, wide_bytes, "residual") ||
            !ple4_compare(g, next, m->ple4_conv_hist, g->ple4.history, "history")) return false;
        g->ple4_checked++;
    }
    return true;
}

static bool stage_x(gpu_t *g, model_t *m, const int32_t *tokens, int tn) {
    size_t ers = ggml_row_size(m->tok_embd->type, m->n_embd);
    for (int b = 0; b < tn; b++) {
        float *hx = g->h_x + (size_t)b * m->n_embd;
        dequant_row(m->tok_embd->type,
                    (uint8_t *)m->tok_embd->data + (size_t)tokens[b] * ers,
                    hx, m->n_embd);
        if (m->tok_embd->scale != 1.0f)
            for (int i = 0; i < m->n_embd; i++) hx[i] *= m->tok_embd->scale;
        model_embd_transform(m, hx);
    }
    if (cu.MemcpyHtoD(g->x, g->h_x, sizeof(float) * tn * m->n_embd) != 0)
        return false;
    if (m->hyper_conn) {
        // the wide residual starts as hc identical copies of the embedding
        size_t hcd = (size_t)m->hc_count * m->n_embd;
        for (int b = 0; b < tn; b++)
            for (int c = 0; c < m->hc_count; c++)
                memcpy(m->x_hc + (size_t)b * hcd + (size_t)c * m->n_embd,
                       g->h_x + (size_t)b * m->n_embd, sizeof(float) * (size_t)m->n_embd);
        if (cu.MemcpyHtoD(g->x_hc, m->x_hc, sizeof(float) * tn * hcd) != 0)
            return false;
    }
    return stage_ple(g, m, tokens, tn);
}

// encode a tile of up to win tokens: matvecs read each weight once for the
// whole tile, and every other kernel takes the token column from the launch
// grid — a tile costs the same number of launches as a single token, which
// matters because WDDM launch overhead dominates small-kernel dispatch. The
// vocab-logits matvec (the single most expensive launch) runs only when the
// caller wants logits, and only for the tile's last token. The caller stages
// x (and, for graph capture, uploads pos) before calling this.
// ----------------------------------------------- sparse-MoE (device routing)
// Encoders for the fused indirect MoE path: routing and expert selection stay
// entirely on the device, so a MoE decode step has no host round-trip and is
// CUDA-graph capturable (the moe-gpu-routing spec's P1).

// Device softmax -> top-k -> renormalize (g->moe_renorm: off under
// expert_weights_norm false) for `tokens` routed columns. The
// kernel is serial per token and mirrors moe_route() bit for bit (see the
// contract comment in kernels.cu).
// Under RUNNER_MOE_REPLAY the replay twin routes instead (the recorded choice
// where the trace holds one, k_moe_route's arithmetic elsewhere); under
// RUNNER_MOE_TRACE the tile's routing is read back and written to the trace.
// layer and col0 (the first routed column within the tile) place each column
// at its position.
// RUNNER_MOE_TRACE on the device paths. A record carries, besides the
// routing, each selected expert's output norm: the L2 norm of its own FFN
// output after the down projection and bias, before the routing weight (and
// gemma-4's down scale), as model.c writes it. enc_moe_route and
// route_trace_host hold a layer's routings here; the path fills in the norms
// where it has the expert outputs, and gpu_moe_ffn / gpu_gemma_moe_ffn write
// the records. A trace run is eager (graph_bad), and every norm costs a sync
// and a copy back. A norm left uncomputed (-1) writes an empty "norms" array.
static void moe_trace_flush(gpu_t *g) {
    for (int r = 0; r < g->tr_n; r++) {
        size_t o = (size_t)r * g->tr_used;
        bool all = true;
        for (int s = 0; s < g->tr_used; s++)
            if (g->tr_norm[o + s] < 0.0f) all = false;   // -1: not computed
        model_moe_trace_route(g->tr_pos[r], g->tr_layer, g->tr_sel + o, g->tr_w + o,
                              all ? g->tr_norm + o : NULL, g->tr_used);
    }
    g->tr_n = 0;
}

static bool moe_trace_add(gpu_t *g, int pos, int layer, const int *sel,
                          const float *w, int used) {
    if (g->tr_n && (layer != g->tr_layer || used != g->tr_used)) moe_trace_flush(g);
    if (g->tr_n + 1 > g->tr_cap || (size_t)(g->tr_n + 1) * used > g->tr_cap_slots) {
        int cap = 2 * (g->tr_n + 1);
        size_t slots = (size_t)cap * used;
        int *p = realloc(g->tr_pos, sizeof(int) * (size_t)cap);
        if (p) g->tr_pos = p;
        int *q = p ? realloc(g->tr_sel, sizeof(int) * slots) : NULL;
        if (q) g->tr_sel = q;
        float *v = q ? realloc(g->tr_w, sizeof(float) * slots) : NULL;
        if (v) g->tr_w = v;
        float *nv = v ? realloc(g->tr_norm, sizeof(float) * slots) : NULL;
        if (!nv) return false;
        g->tr_norm = nv;
        g->tr_cap = cap;
        g->tr_cap_slots = slots;
    }
    size_t o = (size_t)g->tr_n * used;
    g->tr_layer = layer;
    g->tr_used = used;
    g->tr_pos[g->tr_n] = pos;
    memcpy(g->tr_sel + o, sel, sizeof(int) * (size_t)used);
    memcpy(g->tr_w + o, w, sizeof(float) * (size_t)used);
    for (int s = 0; s < used; s++) g->tr_norm[o + s] = -1.0f;
    g->tr_n++;
    return true;
}

// ||v / sc + b||: an output row the device scaled by sc (1 where it did not),
// with the down bias b (NULL where the row has it or the model has none);
// -1, the "not computed" mark, where sc is 0
static float moe_out_norm(const float *v, int n, float sc, const float *b) {
    if (sc == 0.0f) return -1.0f;
    float ss = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = v[i] / sc + (b ? b[i] : 0.0f);
        ss += d * d;
    }
    return sqrtf(ss);
}

// The records rec0 .. rec0 + n - 1 (tile columns), slot-major on the device:
// row (r, s) at src + (r * used + s) * es floats, each scaled by its routing
// weight times dscale[e] (the gemma-4 down scale, NULL elsewhere), the down
// bias not yet added.
static bool moe_trace_norms_slots(gpu_t *g, const layer_t *ly, CUdeviceptr src,
                                  int rec0, int n, int n_embd, int es,
                                  const float *dscale) {
    if (!g->route_trace || n <= 0) return true;
    int used = g->tr_used;
    size_t rows = (size_t)n * used;
    float *h = malloc(sizeof(float) * rows * (size_t)es);
    if (!h) return false;
    bool ok = cu.StreamSynchronize(g->stream) == 0 &&
              cu.MemcpyDtoH(h, src, sizeof(float) * rows * (size_t)es) == 0;
    for (size_t r = 0; ok && r < rows; r++) {
        size_t k = (size_t)rec0 * used + r;
        int e = g->tr_sel[k];
        float sc = g->tr_w[k] * (dscale ? dscale[e] : 1.0f);
        g->tr_norm[k] = moe_out_norm(h + r * (size_t)es, n_embd, sc,
                                     ly->ffn_down_exps_b
                                         ? ly->ffn_down_exps_b + (size_t)e * n_embd : NULL);
    }
    free(h);
    return ok;
}

// Expert e's unscaled output rows for the tile columns tok[0 .. cnt), packed
// at n_embd (the grouped paths), the down bias not yet added.
static bool moe_trace_norms_rows(gpu_t *g, const layer_t *ly, CUdeviceptr src,
                                 const int *tok, int cnt, int e, int n_embd) {
    if (!g->route_trace || cnt <= 0) return true;
    int used = g->tr_used;
    float *h = malloc(sizeof(float) * (size_t)cnt * n_embd);
    if (!h) return false;
    bool ok = cu.StreamSynchronize(g->stream) == 0 &&
              cu.MemcpyDtoH(h, src, sizeof(float) * (size_t)cnt * n_embd) == 0;
    const float *b = ly->ffn_down_exps_b ? ly->ffn_down_exps_b + (size_t)e * n_embd : NULL;
    for (int r = 0; ok && r < cnt; r++)
        for (int s = 0; s < used; s++) {
            size_t k = (size_t)tok[r] * used + s;
            if (g->tr_sel[k] == e)
                g->tr_norm[k] = moe_out_norm(h + (size_t)r * n_embd, n_embd, 1.0f, b);
        }
    free(h);
    return ok;
}

// One slot's output row on the eager paths: record rec, slot s, scaled by sc
// (1 where the weight was applied after the down projection), bias included.
static bool moe_trace_norm_one(gpu_t *g, CUdeviceptr src, int rec, int s,
                               int n_embd, float sc) {
    if (!g->route_trace) return true;
    float *h = malloc(sizeof(float) * (size_t)n_embd);
    if (!h) return false;
    bool ok = cu.StreamSynchronize(g->stream) == 0 &&
              cu.MemcpyDtoH(h, src, sizeof(float) * (size_t)n_embd) == 0;
    if (ok) g->tr_norm[(size_t)rec * g->tr_used + s] = moe_out_norm(h, n_embd, sc, NULL);
    free(h);
    return ok;
}

static bool enc_moe_route(gpu_t *g, CUdeviceptr logits, CUdeviceptr sel,
                          CUdeviceptr selw, int ne, int used, int tokens,
                          int ls, int layer, int col0) {
    bool ok;
    if (g->replay_tab) {
        int pos0 = g->route_pos + col0;
        void *p[] = { &logits, &sel, &selw, &ne, &used, &tokens, &ls, &g->replay_tab,
                      &g->replay_npos, &g->replay_nlayer, &pos0, &layer, &g->replay_cnt,
                      &g->moe_renorm };
                      KPARAMS_CHECK(k_moe_route_replay, p);
        ok = launch(g, g->sw->f_moe_route_replay, (unsigned)(tokens + 31) / 32, 1, 1, 32, p);
    } else {
        void *p[] = { &logits, &sel, &selw, &ne, &used, &tokens, &ls, &g->moe_renorm };
        KPARAMS_CHECK(k_moe_route, p);
        ok = launch(g, g->sw->f_moe_route, (unsigned)(tokens + 31) / 32, 1, 1, 32, p);
    }
    if (!ok || !g->route_trace) return ok;
    if (cu.StreamSynchronize(g->stream) != 0 ||
        cu.MemcpyDtoH(g->h_moe_sel, sel, sizeof(int) * (size_t)tokens * used) != 0 ||
        cu.MemcpyDtoH(g->h_moe_selw, selw, sizeof(float) * (size_t)tokens * used) != 0)
        return false;
    for (int t = 0; t < tokens; t++)
        if (!moe_trace_add(g, g->route_pos + col0 + t, layer, g->h_moe_sel + (size_t)t * used,
                           g->h_moe_selw + (size_t)t * used, used))
            return false;
    return true;
}

// The device's replay counts into model.c's exit report, and reset.
static void route_replay_flush(gpu_t *g) {
    unsigned c[3];
    if (!g->replay_cnt || cu.MemcpyDtoH(c, g->replay_cnt, sizeof c) != 0) return;
    if (c[0] || c[1] || c[2]) {
        model_moe_replay_count(c[0], c[1], c[2]);
        cu.MemsetD8(g->replay_cnt, 0, sizeof c);
    }
}

// The eager paths route on the host: RUNNER_MOE_REPLAY's recorded experts for
// column t (NULL where the trace has none), and the routing written to
// RUNNER_MOE_TRACE with the weights renormalised as applied.
static const int *route_forced_host(const gpu_t *g, int t, int layer, int used) {
    return g->replay_tab ? model_moe_replay_ids(g->route_pos + t, layer, used) : NULL;
}

static bool route_trace_host(gpu_t *g, int t, int layer, const int *sel,
                             const float *selw, float denom, int used) {
    if (!g->route_trace) return true;
    float w[256];
    for (int s = 0; s < used; s++) w[s] = selw[s] / denom;
    return moe_trace_add(g, g->route_pos + t, layer, sel, w, used);
}

// One launch computes every selected expert's matvec: grid.y = expert slot,
// weight base resolved in-kernel from sel[slot] and the fused-3D expert
// byte stride (the moe_expert_weight arithmetic, moved into kernel args).
// base is the whole fused tensor, so binding_find's bounds check covers
// every expert's slice at once.
static bool enc_moe_mv_at(gpu_t *g, gguf_tensor *base, CUdeviceptr weights,
                          uint64_t w_off, uint64_t estride, CUdeviceptr x,
                          CUdeviceptr y, CUdeviceptr sel, int n_in, int n_out,
                          int nslots, int xs, int ys);

static bool enc_moe_mv(gpu_t *g, model_t *m, gguf_tensor *base,
                       uint64_t estride, CUdeviceptr x, CUdeviceptr y,
                       CUdeviceptr sel, int n_in, int n_out, int nslots,
                       int xs, int ys) {
    CUdeviceptr weights = 0;
    uint64_t w_off = 0;
    if (!binding_find(g->sw, m, base, &weights, &w_off)) {
        gpu_first_error("expert tensor '%s' is not resident on the device "
                        "(no binding covers it)", base->name);
        return false;
    }
    return enc_moe_mv_at(g, base, weights, w_off, estride, x, y, sel, n_in, n_out,
                         nslots, xs, ys);
}

// moe-limb (R3.81): ncols columns of x (xs floats apart, n_in each) to the
// limb scratch's columns 0.. (k_moe_limb_quant), at most moe_lcols.
static bool enc_moe_limb_quant(gpu_t *g, CUdeviceptr x, int n_in, int xs, int ncols) {
    if (ncols < 1 || ncols > g->moe_lcols || n_in > g->moe_lin || n_in % 32) {
        gpu_first_error("moe-limb: %d columns of %d do not fit its scratch", ncols, n_in);
        return false;
    }
    void *p[] = { &x, &n_in, &xs, &g->moe_lq, &g->moe_lsc, &g->moe_lflag };
    KPARAMS_CHECK(k_moe_limb_quant, p);
    return launch(g, g->sw->f_moe_limb_quant, (unsigned)ncols, 1, 1, 256, p);
}

// The decode's product (k_moe_limb_q4_0), k_moe_mv_q4_0's launch: grid.y the
// slots, slot s reading limb column (xs ? s : 0). quantize: limb the input
// first (the decode); flagged_only: the prefill's pass for flagged columns,
// over limbs already made.
static bool enc_moe_limb_launch(gpu_t *g, CUdeviceptr weights, uint64_t w_off, uint64_t estride,
                                CUdeviceptr x, CUdeviceptr y, CUdeviceptr sel, int n_in, int n_out,
                                int nslots, int xs, int ys, int flagged_only) {
    moe_args a = { n_in, n_out, w_off, estride, xs, ys };
    void *p[] = { &weights, &x, &a, &sel, &y, &g->moe_lq, &g->moe_lsc, &g->moe_lflag,
                  &flagged_only };
    KPARAMS_CHECK(k_moe_limb_q4_0, p);
    return launch(g, g->sw->f_moe_limb_q4_0, (unsigned)((n_out + 7) / 8), nslots, 1, 256, p);
}

static bool enc_moe_limb_mv(gpu_t *g, CUdeviceptr weights, uint64_t w_off, uint64_t estride,
                            CUdeviceptr x, CUdeviceptr y, CUdeviceptr sel, int n_in, int n_out,
                            int nslots, int xs, int ys, int flagged_only) {
    return enc_moe_limb_quant(g, x, n_in, xs, xs ? nslots : 1) &&
           enc_moe_limb_launch(g, weights, w_off, estride, x, y, sel, n_in, n_out, nslots, xs, ys,
                               flagged_only);
}

// The prefill's product over cnt columns of one expert's slice at weights +
// w_off: in chunks of the scratch's columns, the limbs, the int8 MMA tile
// (compute_80), then the decode kernel over the chunk's columns for the
// flagged ones. Without the tile the decode kernel takes every column: the
// same bits, one column a slot.
static _Atomic unsigned long g_moe_limb_tiles;
unsigned long gpu_moe_limb_tiles(void) { return g_moe_limb_tiles; }
bool gpu_moe_limb_has_tile(const model_t *m) {
    const gpu_t *g = m ? (const gpu_t *)m->gpu : NULL;
    return g && g->sw && g->sw->f_moe_limb_tile != NULL;
}
static bool enc_moe_limb_gemm(gpu_t *g, CUdeviceptr weights, uint64_t w_off, CUdeviceptr x,
                              CUdeviceptr y, int n_in, int n_out, int cnt, int xs, int ys) {
    for (int c0 = 0; c0 < cnt; c0 += g->moe_lcols) {
        int k = cnt - c0 < g->moe_lcols ? cnt - c0 : g->moe_lcols;
        CUdeviceptr xc = x + (size_t)c0 * xs * sizeof(float), yc = y + (size_t)c0 * ys * sizeof(float);
        if (!enc_moe_limb_quant(g, xc, n_in, xs, k)) return false;
        bool tile = g->sw->f_moe_limb_tile != NULL;
        if (tile) {
            // R row tiles of 16 by NT column tiles of 8 a block: the same bits
            // at any R and NT, so the wider tile takes the wider products
            // (measured, R3.81 step 5: 2 by 2 where k > 16 and n_in > 1024)
            bool wide = k > 16 && n_in > 1024 && g->sw->f_moe_limb_tile2;
            int R = wide ? 2 : 1, NT = wide ? 2 : 1;
            unsigned long long woff = w_off;
            void *p[] = { &weights, &woff, &n_in, &n_out, &k, &ys, &yc, &g->moe_lq, &g->moe_lsc };
            KPARAMS_CHECK(k_moe_limb_tile2_q4_0, p);
            KPARAMS_CHECK(k_moe_limb_tile_q4_0, p);
            if (!launch(g, wide ? g->sw->f_moe_limb_tile2 : g->sw->f_moe_limb_tile,
                        (unsigned)((n_out + 16 * R - 1) / (16 * R)), (unsigned)((k + 8 * NT - 1) / (8 * NT)),
                        1, 256, p))
                return false;
            g_moe_limb_tiles++;
            // the flagged columns, k_moe_mv_q4_0's arithmetic (one launch)
            moe_args a = { n_in, n_out, w_off, 0, xs, ys };
            void *pf[] = { &weights, &xc, &a, &yc, &g->moe_lflag, &k };
            KPARAMS_CHECK(k_moe_limb_fix_q4_0, pf);
            if (!launch(g, g->sw->f_moe_limb_fix, (unsigned)((n_out + 7) / 8), 1, 1, 256, pf))
                return false;
        } else if (!enc_moe_limb_launch(g, weights, w_off, 0, xc, yc, g->moe_lsel0, n_in, n_out, k, xs, ys, 0)) {
            return false;
        }
    }
    return true;
}

// enc_moe_mv's launch on an expert stack at weights + w_off, estride bytes an
// expert: the bound tensor's, or a RUNNER_MOE_HOT bank's slots.
static bool enc_moe_mv_at(gpu_t *g, gguf_tensor *base, CUdeviceptr weights,
                          uint64_t w_off, uint64_t estride, CUdeviceptr x,
                          CUdeviceptr y, CUdeviceptr sel, int n_in, int n_out,
                          int nslots, int xs, int ys) {
    if (g->moe_limb_ok && base->type == T_Q4_0)
        return enc_moe_limb_mv(g, weights, w_off, estride, x, y, sel, n_in, n_out, nslots,
                               xs, ys, 0);
    CUfunction f = g->sw->f_moe_mv[base->type];
    if (!f) {
        gpu_first_error("no indirect MoE kernel for quant type %s",
                        ggml_type_name(base->type));
        return false;
    }
    moe_args a = { n_in, n_out, w_off, estride, xs, ys };
    // k_moe_mv_nvfp4 takes the per-tensor companion as a sixth parameter;
    // the others read five and ignore the trailing entry
    float scale = base->scale;
    void *p[] = { &weights, &x, &y, &a, &sel, &scale };
    // the one-lane-per-block types stage the slot's activations once per
    // block of rows (kernels.cu, MOE_LANE_HEAD), so eight rows a block share
    // each copy; each warp's row is computed the same either way
    // (IQ4_XS: its MoE copy is lane-per-block and staged, its dense batch-1
    // kernel is not, so it is named here and not in lane_staged_type)
    int rows = lane_staged_type(base->type) || base->type == T_IQ4_XS ? 8 : 4;
    return launch(g, f, (unsigned)((n_out + rows - 1) / rows), nslots, 1,
                  (unsigned)(32 * rows), p);
}

// Gated activation + routing-weight fold for every slot in one launch.
// dscale is the per-expert down-scale table (gemma-4) or the shared ones
// table; the arithmetic matches the eager actmul+scale launch pair exactly.
// gb/ub are the per-expert gate/up bias tables (gpt-oss) or 0 — the bias
// lands before the activation, mirroring moe_ffn_token on the CPU.
static bool enc_moe_actmul(gpu_t *g, model_t *m, CUdeviceptr gbuf,
                           CUdeviceptr ubuf, int nff, int gss, int uss,
                           CUdeviceptr selw, CUdeviceptr dscale,
                           CUdeviceptr sel, int nslots,
                           CUdeviceptr gb, CUdeviceptr ub) {
    int act = m->ffn_act;  // ACT_* values match the kernel's selector 1:1
    void *p[] = { &gbuf, &ubuf, &nff, &gss, &uss, &act, &selw, &dscale, &sel,
                  &gb, &ub };
    KPARAMS_CHECK(k_moe_actmul, p);
    return launch(g, g->sw->f_moe_actmul, (nff + 255) / 256, nslots, 1, 256, p);
}

// Sum the per-slot down outputs into the token's FFN output, ascending slot
// order — same accumulation order as the eager write-then-add sequence.
// db is the per-expert down-bias table (gpt-oss) or 0; each slot adds
// selw*db[sel] because the routing weight was already folded into the hidden
// before the down matvec (w*(down+db) distributed).
static bool enc_moe_sum(gpu_t *g, CUdeviceptr out, CUdeviceptr eout, int n,
                        int nslots, int es, CUdeviceptr db, CUdeviceptr sel,
                        CUdeviceptr selw) {
    void *p[] = { &out, &eout, &n, &nslots, &es, &db, &sel, &selw };
    KPARAMS_CHECK(k_moe_sum, p);
    return launch(g, g->sw->f_moe_sum, (n + 255) / 256, 1, 1, 256, p);
}

// Fused device-routing MoE FFN (Mixtral/Qwen3 topology, fused-3D layout).
// Reads the RMS-normed input from g->xb (stride xdim) and writes the FFN
// output back into g->xb. Per layer: one router matvec per token (batch-1,
// the certified per-token GEMV arithmetic), one routing kernel for the
// tile, then per token gate/up/actmul/down/sum — six launches a token and
// zero host round-trips, vs the eager path's ~49 launches and one
// sync+DtoH per token.
static inline bool mvb_is_mv_twin(int type);

// The router over a prompt tile, every column the batch-1 call's bits. For
// F32 and F16 (and BF16 off its split-K route) the batch-1 call is f_mv, and
// f_mvb is its twin (mvb_is_mv_twin): one launch over the tile, sixteen
// columns per grid row. enc_mv(batch = tn) would not do it below nine
// columns, where these types have no f_gemvb and its small-batch branch runs
// the batch-1 kernel once per column. Any other type keeps one batch-1 call
// per column.
static bool enc_router(gpu_t *g, model_t *m, gguf_tensor *w, CUdeviceptr x, int xs,
                       CUdeviceptr y, int n_in, int n_out, CUdeviceptr bias, int tn) {
    if (tn > 1 && w->scale == 1.0f && mv_tile_is_twin(g, w, n_in, n_out) && g->sw->f_mvb[w->type]) {
        CUdeviceptr weights = 0;
        uint64_t w_off = 0;
        if (!binding_find(g->sw, m, w, &weights, &w_off)) {
            gpu_first_error("tensor '%s' is not resident on the device "
                            "(no binding covers it)", w->name);
            return false;
        }
        mv_args a = { n_in, n_out, w_off, bias != 0, tn, xs, n_out };
        return launch_tiled(g, g->sw->f_mvb[w->type], (unsigned)((n_out + 3) / 4), 128,
                            weights, x, y, a, bias ? bias : g->sw->dummy, MVT,
                            false, w->scale, true);
    }
    for (int t = 0; t < tn; t++)
        if (!enc_mv(g, m, w, x + (size_t)t * xs * sizeof(float),
                    y + (size_t)t * n_out * sizeof(float), n_in, n_out, bias, 1, xs, n_out))
            return false;
    return true;
}

// Apply the selected weights in slot order, regardless of where the
// router ran. Each token reads its input before overwriting it with the sum.
static bool moe_slot_products(gpu_t *g, model_t *m, const layer_t *ly,
                              int tn, int xdim, int used) {
    int n_embd = m->n_embd, nff = m->n_ff_exp;
    int l = (int)(ly - m->layers);
    uint64_t gstride = (uint64_t)nff *
                       ggml_row_size(ly->ffn_gate_exps->type, n_embd);
    uint64_t ustride = (uint64_t)nff *
                       ggml_row_size(ly->ffn_up_exps->type, n_embd);
    uint64_t dstride = (uint64_t)n_embd *
                       ggml_row_size(ly->ffn_down_exps->type, nff);
    for (int t = 0; t < tn; t++) {
        CUdeviceptr xin  = g->xb + (size_t)t * xdim * sizeof(float);
        CUdeviceptr sel  = g->moe_sel  + (size_t)t * used * sizeof(int);
        CUdeviceptr selw = g->moe_selw + (size_t)t * used * sizeof(float);
        bool ok = enc_moe_mv(g, m, ly->ffn_gate_exps, gstride, xin, g->moe_hb,
                             sel, n_embd, nff, used, 0, nff)
               && enc_moe_mv(g, m, ly->ffn_up_exps, ustride, xin, g->moe_hb2,
                             sel, n_embd, nff, used, 0, nff)
               && enc_moe_actmul(g, m, g->moe_hb, g->moe_hb2, nff, nff, nff,
                                 selw, g->sw->moe_ones, sel, used,
                                 g->sw->geb[l], g->sw->ueb[l])
               && enc_moe_mv(g, m, ly->ffn_down_exps, dstride, g->moe_hb,
                             g->moe_eout, sel, nff, n_embd, used, nff, n_embd)
               && moe_trace_norms_slots(g, ly, g->moe_eout, t, 1, n_embd, n_embd, NULL)
               && enc_moe_sum(g, xin, g->moe_eout, n_embd, used, n_embd,
                              g->sw->deb[l], sel, selw);
        if (!ok) return false;
    }
    return true;
}

static bool gpu_moe_ffn_fused(gpu_t *g, model_t *m, const layer_t *ly,
                              int tn, int xdim) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int l = (int)(ly - m->layers);
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    // gib: the gpt-oss router bias, which applies to the LOGITS before
    // gating (model.c moe_route). k_moe_route takes no bias input, so it
    // has to ride the router matvec, as it already does on the eager and
    // grouped paths and in metal.m.
    if (!enc_router(g, m, ly->ffn_gate_inp, g->xb, xdim, g->moe_logits, n_embd, ne,
                    g->sw->gib[l], tn))
        return false;
    if (!enc_moe_route(g, g->moe_logits, g->moe_sel, g->moe_selw, ne, used,
                       tn, ne, l, 0))
        return false;
    // RUNNER_DEBUG_MOE: fused-path twin of the eager dump above
    if (getenv("RUNNER_DEBUG_MOE")) {
        static _Atomic unsigned dumped;   // ++ is atomic: two dumps, whichever slots
        if (dumped++ < 2) {
            cu.StreamSynchronize(g->stream);
            int hs[256]; float hw[256];
            cu.MemcpyDtoH(hs, g->moe_sel, sizeof(int) * used);
            cu.MemcpyDtoH(hw, g->moe_selw, sizeof(float) * used);
            fprintf(stderr, "FUSED sel :");
            for (int s = 0; s < used; s++) fprintf(stderr, " %d", hs[s]);
            fprintf(stderr, "\nFUSED selw:");
            for (int s = 0; s < used; s++) {
                unsigned u; memcpy(&u, &hw[s], 4);
                fprintf(stderr, " %08x", u);
            }
            fprintf(stderr, "\n");
        }
    }
    return moe_slot_products(g, m, ly, tn, xdim, used);
}

// ------------------------------------------ expert-grouped prefill (P2)
// CUDA port of the CPU cabdad1 grouping: route the tile on device, read the
// tile's routing back ONCE (prefill is never graph-captured, so the single
// sync+DtoH is legal), build per-expert token lists on the host, then run
// each active expert once over its token set with the batched GEMM kernels
// — each expert's weights stream through the SMs once per tile instead of
// once per (token, slot). Accumulation follows the CPU grouped path:
// ascending expert index, routing weight applied at the scatter.

// Read the tile's routing and build the concatenated per-expert token
// lists (ascending expert), uploading them to moe_gidx/moe_gw. Fills
// e_start/e_cnt (ne entries); when fold_dscale is set the per-expert down
// scale (gemma-4) is folded into the scatter weight, exactly as the CPU
// grouped/eager paths compute sc = selw * down_exps_scale[e]. Returns
// false on a CUDA error.
static bool moe_build_groups(gpu_t *g, const layer_t *ly, int tn, int used,
                             int ne, bool fold_dscale, int *e_start,
                             int *e_cnt) {
    if (cu.StreamSynchronize(g->stream) != 0 ||
        cu.MemcpyDtoH(g->h_moe_sel, g->moe_sel,
                      sizeof(int) * (size_t)tn * used) != 0 ||
        cu.MemcpyDtoH(g->h_moe_selw, g->moe_selw,
                      sizeof(float) * (size_t)tn * used) != 0)
        return false;
    int total = 0;
    for (int e = 0; e < ne; e++) {
        e_start[e] = total;
        for (int b = 0; b < tn; b++) {
            const int   *sel  = g->h_moe_sel  + (size_t)b * used;
            const float *selw = g->h_moe_selw + (size_t)b * used;
            for (int s = 0; s < used; s++) {
                if (sel[s] != e) continue;
                g->h_moe_gidx[total] = b;
                g->h_moe_gw[total] = selw[s] *
                    (fold_dscale && ly->down_exps_scale
                         ? ly->down_exps_scale[e] : 1.0f);
                total++;
                break;                          // top-k experts are distinct
            }
        }
        e_cnt[e] = total - e_start[e];
    }
    return cu.MemcpyHtoD(g->moe_gidx, g->h_moe_gidx,
                         sizeof(int) * (size_t)total) == 0 &&
           cu.MemcpyHtoD(g->moe_gw, g->h_moe_gw,
                         sizeof(float) * (size_t)total) == 0;
}

// defined in the decode-microbatch section below; used here for its
// width-classed kernel selection
static bool enc_mv_batch(gpu_t *g, model_t *m, gguf_tensor *w, CUdeviceptr x,
                         CUdeviceptr y, int n_in, int n_out, CUdeviceptr bias,
                         int batch, int xs, int ys);

// Batched matmul for one expert's token set, cnt-aware. The fixed-width
// GEMM kernels compute all MVB columns whatever the batch, so at the small
// counts grouping produces (~1-2 tokens/expert on a 16-token tile) they do
// ~10x the useful FMA work and lose to the per-token path (measured on the
// 3070). Pick the narrowest kernel that covers cnt: the batch-1 GEMV at
// cnt==1, the width-classed f_gemvb twins up to 8, the full GEMM beyond —
// and the TC GEMM whenever it is promoted/forced for this (type, arch),
// since tensor-core MACs make the unused columns nearly free.
// enc_mv for a GEMM whose input columns the previous TC2 GEMM staged, with
// nothing written to them since (the caller's knowledge, scoped to this call)
static bool enc_mv_same_x(gpu_t *g, model_t *m, gguf_tensor *w, CUdeviceptr x,
                          CUdeviceptr y, int n_in, int n_out, CUdeviceptr bias,
                          int batch, int xs, int ys) {
    g->xh_reuse = true;
    bool ok = enc_mv(g, m, w, x, y, n_in, n_out, bias, batch, xs, ys);
    g->xh_reuse = false;
    return ok;
}

static bool enc_moe_gemm(gpu_t *g, model_t *m, gguf_tensor *w, CUdeviceptr x,
                         CUdeviceptr y, int n_in, int n_out, int cnt,
                         int xs, int ys) {
    // a verify round's rows never reach the grouped prefill (gpu_moe_ffn), and
    // if one did, enc_mv's exact block gives every column the batch-1 bits
    if (cnt == 1 || g->exact_rows)
        return enc_mv(g, m, w, x, y, n_in, n_out, 0, cnt, xs, ys);
    if (cnt > 8 || (tc_on(m, w->type) && g->sw->f_gemm_tc[w->type]))
        return enc_mv(g, m, w, x, y, n_in, n_out, 0, cnt, xs, ys);
    // enc_mv_batch REFUSES a type with no width-classed twin, because the
    // decode microbatch owes each sequence the bits a lone step would produce.
    // Grouped expert prefill owes no such thing -- it is tolerance-gated
    // (test-moe-tol), not identity-gated -- so here the tile kernel is still a
    // legitimate fallback and enc_mv picks it. moe_grouped_eligible() admits
    // only Q8_0/Q4_K/Q5_K/Q6_K/Q4_0 today, all of which have twins, so this branch
    // is unreachable; it exists so widening that set cannot silently turn into
    // a hard failure at the first expert.
    if (!g->sw->f_gemvb[batch_width_class(cnt)][w->type])
        return enc_mv(g, m, w, x, y, n_in, n_out, 0, cnt, xs, ys);
    return enc_mv_batch(g, m, w, x, y, n_in, n_out, 0, cnt, xs, ys);
}

static bool enc_moe_gather(gpu_t *g, CUdeviceptr dst, CUdeviceptr src,
                           CUdeviceptr idx, int n, int cnt, int ss, int ds) {
    void *p[] = { &dst, &src, &idx, &n, &ss, &ds };
    KPARAMS_CHECK(k_moe_gather, p);
    return launch(g, g->sw->f_moe_gather, (n + 255) / 256, cnt, 1, 256, p);
}

static bool enc_moe_scatter(gpu_t *g, CUdeviceptr out, CUdeviceptr src,
                            CUdeviceptr idx, CUdeviceptr wts, int n, int cnt,
                            int os, int ss) {
    void *p[] = { &out, &src, &idx, &wts, &n, &os, &ss };
    KPARAMS_CHECK(k_moe_scatter_add, p);
    return launch(g, g->sw->f_moe_scatter, (n + 255) / 256, cnt, 1, 256, p);
}

// Grouped Mixtral/Qwen3 tile: reads the RMS-normed inputs from g->xb
// (stride xdim), writes the FFN outputs back into g->xb, like the other
// gpu_moe_ffn_* variants.
static bool gpu_moe_ffn_grouped(gpu_t *g, model_t *m, const layer_t *ly,
                                int tn, int xdim) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int nff = m->n_ff_exp;
    int l = (int)(ly - m->layers);
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    if (!enc_router(g, m, ly->ffn_gate_inp, g->xb, xdim, g->moe_logits, n_embd, ne,
                    g->sw->gib[l], tn))
        return false;
    if (!enc_moe_route(g, g->moe_logits, g->moe_sel, g->moe_selw, ne, used,
                       tn, ne, l, 0))
        return false;
    int e_start[MOE_ROUTE_MAX], e_cnt[MOE_ROUTE_MAX];   // by expert: ne, up to MOE_ROUTE_MAX
    if (!moe_build_groups(g, ly, tn, used, ne, false, e_start, e_cnt))
        return false;
    if (cu.MemsetD8(g->moe_eout, 0, sizeof(float) * (size_t)tn * n_embd) != 0)
        return false;
    for (int e = 0; e < ne; e++) {
        int cnt = e_cnt[e];
        if (cnt == 0) continue;
        CUdeviceptr idx = g->moe_gidx + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr wts = g->moe_gw   + (size_t)e_start[e] * sizeof(float);
        gguf_tensor gv = moe_expert_weight(ly, 0, e, n_embd, nff);
        gguf_tensor uv = moe_expert_weight(ly, 1, e, n_embd, nff);
        gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
        bool ok = enc_moe_gather(g, g->moe_gath, g->xb, idx, n_embd, cnt,
                                 xdim, n_embd)
               && enc_moe_gemm(g, m, &gv, g->moe_gath, g->moe_hb, n_embd,
                               nff, cnt, n_embd, nff);
        // up reads the gathered columns gate just staged
        g->xh_reuse = true;
        ok = ok && enc_moe_gemm(g, m, &uv, g->moe_gath, g->moe_hb2, n_embd,
                                nff, cnt, n_embd, nff);
        g->xh_reuse = false;
        ok = ok
               && enc_actmul(g, m, g->moe_hb, g->moe_hb2, cnt * nff)
               && enc_moe_gemm(g, m, &dv, g->moe_hb, g->moe_dout, nff,
                               n_embd, cnt, nff, n_embd)
               && moe_trace_norms_rows(g, ly, g->moe_dout, g->h_moe_gidx + e_start[e],
                                       cnt, e, n_embd)
               && enc_moe_scatter(g, g->moe_eout, g->moe_dout, idx, wts,
                                  n_embd, cnt, n_embd, n_embd);
        if (!ok) return false;
    }
    void *p[] = { &g->xb, &g->moe_eout, &n_embd, &xdim, &n_embd };
    KPARAMS_CHECK(k_moe_copy_cols, p);
    return launch(g, g->sw->f_moe_copy, (n_embd + 255) / 256, tn, 1, 256, p);
}

// Grouped gemma-4 dual-branch tile: the dense shared branch batches across
// the whole tile with the ordinary tn-wide kernels (it was per-token
// before), and the routed branch groups by expert over the fused gate_up
// tensor. Reads g->x (un-normed residual), writes dense+routed into g->xb,
// same contract as the other gemma variants.
static bool gpu_gemma_moe_ffn_grouped(gpu_t *g, model_t *m, const layer_t *ly,
                                      int l, int tn, int xdim) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int nff = m->n_ff_exp, dff = ly->n_ff;
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    float eps = m->rms_eps;
    CUdeviceptr xn_b  = g->g_scr;
    CUdeviceptr xn2_b = g->g_scr + (size_t)g->win * n_embd * sizeof(float);
    CUdeviceptr rin_b = g->g_scr + (size_t)2 * g->win * n_embd * sizeof(float);
    // --- dense shared MLP for the whole tile
    bool ok = enc_rmsnorm(g, g->x, xn_b, g->sw->ffn_norm[l], n_embd, eps,
                          tn, n_embd, n_embd)
           && enc_mv(g, m, ly->w_gate, xn_b, g->hb,  n_embd, dff, 0, tn,
                     n_embd, dff)
           && enc_mv_same_x(g, m, ly->w_up, xn_b, g->hb2, n_embd, dff, 0, tn,
                            n_embd, dff)
           && enc_actmul(g, m, g->hb, g->hb2, tn * dff)
           && enc_mv(g, m, ly->w_down, g->hb, g->xb, dff, n_embd, 0, tn,
                     dff, xdim)
           && enc_rmsnorm(g, g->xb, g->xb, g->sw->g_pn1[l], n_embd, eps,
                          tn, xdim, xdim);
    if (!ok) return false;
    // --- routed branch: norms + router for the tile, then group by expert
    ok = enc_rmsnorm(g, g->x, xn2_b, g->sw->g_prn2[l], n_embd, eps, tn,
                     n_embd, n_embd)
      && enc_rmsnorm(g, g->x, rin_b, g->sw->g_gis[l], n_embd, eps, tn,
                     n_embd, n_embd);
    ok = ok && enc_router(g, m, ly->ffn_gate_inp, rin_b, n_embd, g->moe_logits,
                          n_embd, ne, 0, tn);
    ok = ok && enc_moe_route(g, g->moe_logits, g->moe_sel, g->moe_selw, ne,
                             used, tn, ne, l, 0);
    if (!ok) return false;
    int e_start[MOE_ROUTE_MAX], e_cnt[MOE_ROUTE_MAX];   // by expert: ne, up to MOE_ROUTE_MAX
    if (!moe_build_groups(g, ly, tn, used, ne, true, e_start, e_cnt))
        return false;
    if (cu.MemsetD8(g->moe_eout, 0, sizeof(float) * (size_t)tn * n_embd) != 0)
        return false;
    int act = m->ffn_act;  // ACT_* values match the kernel's selector 1:1
    for (int e = 0; e < ne; e++) {
        int cnt = e_cnt[e];
        if (cnt == 0) continue;
        CUdeviceptr idx = g->moe_gidx + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr wts = g->moe_gw   + (size_t)e_start[e] * sizeof(float);
        // fused gate_up expert slice, nbytes clamped (see the eager path)
        gguf_tensor guv = *ly->ffn_gate_up_exps;
        size_t rs = ggml_row_size(guv.type, n_embd);
        guv.data = (uint8_t *)ly->ffn_gate_up_exps->data +
                   (size_t)e * (2 * (size_t)nff) * rs;
        guv.nbytes = (2 * (size_t)nff) * rs;
        gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
        CUdeviceptr up = g->moe_hb + (size_t)nff * sizeof(float);
        int gss = 2 * nff;
        void *pa[] = { &g->moe_hb, &up, &nff, &gss, &gss, &act };
        KPARAMS_CHECK(k_moe_actmul_plain, pa);
        bool eok = enc_moe_gather(g, g->moe_gath, xn2_b, idx, n_embd, cnt,
                                  n_embd, n_embd)
                && enc_moe_gemm(g, m, &guv, g->moe_gath, g->moe_hb, n_embd,
                                2 * nff, cnt, n_embd, 2 * nff)
                && launch(g, g->sw->f_moe_actmul_plain, (nff + 255) / 256,
                          cnt, 1, 256, pa)
                && enc_moe_gemm(g, m, &dv, g->moe_hb, g->moe_dout, nff,
                                n_embd, cnt, 2 * nff, n_embd)
                && moe_trace_norms_rows(g, ly, g->moe_dout, g->h_moe_gidx + e_start[e],
                                        cnt, e, n_embd)
                && enc_moe_scatter(g, g->moe_eout, g->moe_dout, idx, wts,
                                   n_embd, cnt, n_embd, n_embd);
        if (!eok) return false;
    }
    // post_ffw_norm_2 on the routed accumulator, then out (=dense) += routed
    return enc_rmsnorm(g, g->moe_eout, g->moe_eout, g->sw->g_pn2[l], n_embd,
                       eps, tn, n_embd, n_embd)
        && enc_add(g, g->xb, g->moe_eout, n_embd, tn, xdim, n_embd);
}

static bool moe_twin_on(const gpu_t *g, const model_t *m);
static bool moe_host_routed_twin(gpu_t *g, model_t *m, const layer_t *ly,
                                 int tn, int xdim, int used);

// Eager fallback (legacy split expert layout, or an expert tensor type the
// indirect kernels do not cover). Routing — softmax over ALL experts, top-k,
// renormalize (Mixtral/Qwen3; not under expert_weights_norm false) — runs
// on the host from router logits read
// back per token; the per-expert SwiGLU matmuls run on the GPU by pointing
// enc_mv at each expert's slice. Host-dependent routing is why this path
// forces the eager (graph_bad) decode.
static bool gpu_moe_ffn_eager(gpu_t *g, model_t *m, const layer_t *ly, int tn, int xdim) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used, nff = m->n_ff_exp;
    int l = (int)(ly - m->layers);
    // sel[]/selw[] below are MOE_MAX_USED wide and the router logits
    // MOE_ROUTE_MAX wide. The expert count bounds the router, not the
    // selection: clamping ne to the selection width routes a 512-expert model
    // among its first 256 experts only.
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    const bool slots = g->moe_q2_slots && qwen4_q2_slots(ly);
    // A small tile (a speculative verify) routes all its rows in one launch
    // and reads the logits back once, not one sync and copy per row. Only with
    // a width-classed twin of the router's batch-1 kernel, so each row's
    // logits are the bits the per-row launch produces; on Qwen4 slot-parallel
    // layers, enc_router batches the entire tile with batch-1 bits in one sync.
    bool slots_routed = slots && tn > 1 && tn <= g->win;
    bool batched_router = !slots_routed && tn > 1 && tn <= GPU_SMALL_BATCH &&
                          batch_mv_twin_ok(g, ly->ffn_gate_inp) &&
                          g->sw->f_gemvb[batch_width_class(tn)][ly->ffn_gate_inp->type];
    if (slots_routed) {
        if (!enc_router(g, m, ly->ffn_gate_inp, g->xb, xdim, g->moe_logits, n_embd, ne,
                        g->sw->gib[l], tn) ||
            cu.StreamSynchronize(g->stream) != 0 ||
            cu.MemcpyDtoH(g->h_moe_logits, g->moe_logits,
                          sizeof(float) * (size_t)tn * ne) != 0)
            return false;
    } else if (batched_router) {
        if (!enc_mv(g, m, ly->ffn_gate_inp, g->xb, g->moe_logits, n_embd, ne,
                    g->sw->gib[l], tn, xdim, ne))
            return false;
        if (cu.StreamSynchronize(g->stream) != 0) return false;
        if (cu.MemcpyDtoH(g->h_moe_logits, g->moe_logits,
                          sizeof(float) * (size_t)tn * ne) != 0)
            return false;
    }
    for (int t = 0; t < tn; t++) {
        CUdeviceptr xin  = g->xb  + (size_t)t * xdim * sizeof(float);
        CUdeviceptr aout = g->xb2 + (size_t)t * xdim * sizeof(float);
        // A wide tile without slots_routed still uses single-column router products.
        int col = (slots_routed || batched_router) ? t : slots ? t % GPU_SMALL_BATCH : 0;
        float *lg = g->h_moe_logits + (size_t)col * ne;
        if (!slots_routed && !batched_router && col == 0) {
            int count = slots ? (tn - t < GPU_SMALL_BATCH ? tn - t : GPU_SMALL_BATCH) : 1;
            for (int i = 0; i < count; i++)
                if (!enc_mv(g, m, ly->ffn_gate_inp, xin + (size_t)i * xdim * sizeof(float),
                            g->moe_logits + (size_t)i * ne * sizeof(float), n_embd, ne,
                            g->sw->gib[l], 1, xdim, ne))
                    return false;
            if (cu.StreamSynchronize(g->stream) != 0) return false;
            if (cu.MemcpyDtoH(lg, g->moe_logits, sizeof(float) * (size_t)count * ne) != 0)
                return false;
        }
        // softmax over all experts, then top-k with renormalized weights
        float mx = lg[0];
        for (int e = 1; e < ne; e++)
            if (lg[e] > mx) mx = lg[e];
        float ssum = 0.0f;
        for (int e = 0; e < ne; e++) { float p = expf(lg[e] - mx); lg[e] = p; ssum += p; PM_IN_ORDER(ssum); }
        for (int e = 0; e < ne; e++) lg[e] /= ssum;
        int sel[MOE_MAX_USED];
        float selw[MOE_MAX_USED], denom = 0.0f;
        const int *forced = route_forced_host(g, t, l, used);
        unsigned long differed = 0;
        for (int s = 0; s < used; s++) {
            int best = 0;
            float bp = -1.0f;
            for (int e = 0; e < ne; e++)
                if (lg[e] > bp) { bp = lg[e]; best = e; }
            if (forced) {       // RUNNER_MOE_REPLAY: the recorded choice
                differed += forced[s] != best;
                if (forced[s] < ne) { best = forced[s]; bp = lg[best]; }
            }
            sel[s] = best;
            selw[s] = bp;
            denom += bp;
            lg[best] = -1.0f;
        }
        if (forced) model_moe_replay_count((unsigned long)used, differed, 0);
        // expert_weights_norm false (deepseek2): the softmax weights as they
        // are; x / 1.0f is exact, so the weights below are selw unchanged
        if (!m->expert_norm_w) denom = 1.0f;
        if (!route_trace_host(g, t, l, sel, selw, denom, used)) return false;
        // RUNNER_DEBUG_MOE: dump the first two routings' selection + weights
        // as hex — the discriminator that isolated the 2026-07-29 identity
        // regression (device-vs-host expf + reciprocal-math, both 1-ulp).
        // Paired with the same dump in the fused path; bit-compare them.
        if (getenv("RUNNER_DEBUG_MOE")) {
            static _Atomic unsigned dumped;   // ++ is atomic: two dumps, whichever slots
            if (t == 0 && dumped++ < 2) {
                fprintf(stderr, "EAGER sel :");
                for (int s = 0; s < used; s++) fprintf(stderr, " %d", sel[s]);
                fprintf(stderr, "\nEAGER selw:");
                for (int s = 0; s < used; s++) {
                    float w_ = selw[s] / denom;
                    unsigned u; memcpy(&u, &w_, 4);
                    fprintf(stderr, " %08x", u);
                }
                fprintf(stderr, "\n");
            }
        }
        if (slots) {
            for (int s = 0; s < used; s++) {
                g->h_moe_sel[(size_t)t * used + s] = sel[s];
                g->h_moe_selw[(size_t)t * used + s] = selw[s] / denom;
            }
            continue;
        }
        for (int s = 0; s < used; s++) {
            int e = sel[s];
            float w = selw[s] / denom;
            gguf_tensor gv = moe_expert_weight(ly, 0, e, n_embd, nff);
            gguf_tensor uv = moe_expert_weight(ly, 1, e, n_embd, nff);
            gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
            // gpt-oss per-expert bias slices; 0 for every other arch, which
            // keeps the certified unbiased launch sequence byte-for-byte
            CUdeviceptr gb = g->sw->geb[l]
                ? g->sw->geb[l] + (size_t)e * nff * sizeof(float) : 0;
            CUdeviceptr ub = g->sw->ueb[l]
                ? g->sw->ueb[l] + (size_t)e * nff * sizeof(float) : 0;
            CUdeviceptr db = g->sw->deb[l]
                ? g->sw->deb[l] + (size_t)e * n_embd * sizeof(float) : 0;
            bool ok = enc_mv(g, m, &gv, xin, g->hb, n_embd, nff, gb, 1, xdim, nff)
                   && enc_mv(g, m, &uv, xin, g->hb2, n_embd, nff, ub, 1, xdim, nff)
                   && enc_actmul(g, m, g->hb, g->hb2, nff);
            // Down bias must land BEFORE the routing weight scales the
            // output (CPU: out += w*(down(h)+db)). Folding w into the hidden
            // first would leave the bias unscaled, so the biased sequence
            // rides the bias through the down matvec tail and scales after.
            if (!ok) return false;
            if (!db && !enc_scale(g, g->hb, w, nff, 1, nff))   // fold weight into the hidden
                return false;
            CUdeviceptr dst = s == 0 ? aout : g->moe_eout;
            if (!enc_mv(g, m, &dv, g->hb, dst, nff, n_embd, db, 1, nff, n_embd) ||
                !moe_trace_norm_one(g, dst, t, s, n_embd, db ? 1.0f : w))
                return false;
            if (db && !enc_scale(g, dst, w, n_embd, 1, n_embd))
                return false;
            if (s > 0 && !enc_add(g, aout, g->moe_eout, n_embd, 1, n_embd, n_embd))
                return false;
        }
    }
    if (slots) {
        size_t n = (size_t)tn * used;
        if (cu.MemcpyHtoD(g->moe_sel, g->h_moe_sel, n * sizeof(int)) != 0 ||
            cu.MemcpyHtoD(g->moe_selw, g->h_moe_selw, n * sizeof(float)) != 0)
            return false;
        if (tn > 8 && g->moe_twin_ok && moe_twin_on(g, m) && !gpu_q8x_on() &&
            g->h_moe_gpos && g->h_moe_gsel && g->moe_slots &&
            (long)tn * used >= 8L * ne)
            return moe_host_routed_twin(g, m, ly, tn, xdim, used);
        return moe_slot_products(g, m, ly, tn, xdim, used);
    }
    // move the accumulated per-token outputs (in xb2) back into xb for the
    // residual add; sync first so the expert kernels have completed
    if (cu.StreamSynchronize(g->stream) != 0) return false;
    return cu.MemcpyDtoD(g->xb, g->xb2, (size_t)tn * xdim * sizeof(float)) == 0;
}

// ------------------------------------- by-expert prefill, fused-identical
// The fused path streams every token's experts' weights per token, which
// bounds its prefill. This path runs the same arithmetic grouped by expert:
// the routing is read back once and each active expert's columns go through
// the width-classed GEMV twins, eight at a time, each column the batch-1
// kernel's bits. Activation, placement and the slot-order sum are the fused
// path's, so every value and every addition's order is too.
// On by default for gemma4 MoE, gpt-oss, and fully offloaded Qwen4 with
// unscaled IQ3_XXS routed banks when the workspace fits.
// RUNNER_MOE_TWIN=1 takes it on any family, 0 keeps the fused path on all;
// gpu_moe_twin_force overrides both for a test (-1 returns to the switch).
static _Atomic int g_moe_twin_force = -1;
void gpu_moe_twin_force(int on) { g_moe_twin_force = on < 0 ? -1 : on != 0; }
static bool moe_twin_on(const gpu_t *g, const model_t *m) {
    if (g_moe_twin_force >= 0) return g_moe_twin_force == 1;
    static _Atomic int env = -2;
    if (env == -2) {
        const char *e = getenv("RUNNER_MOE_TWIN");
        env = !(e && *e) ? -1 : strcmp(e, "0") != 0;
    }
    if (env >= 0) return env == 1;
    return g->sw->qwen4_twin_default || strcmp(m->arch, "gemma4") == 0 || strcmp(m->arch, "gpt-oss") == 0;
}
static _Atomic unsigned long g_moe_twin_tiles;
unsigned long gpu_moe_twin_tiles(void) { return g_moe_twin_tiles; }

// one projection over cnt columns with each column's batch-1 bits: eight at
// a time through the width-classed twins where the type has them (and is not
// a float type, whose batch-1 route can be split-K), else one batch-1 call a
// column. `expert`: w is an expert slice, which the fused path runs through
// k_moe_mv_<type>; otherwise a dense tensor (gemma-4's shared MLP), which it
// runs through enc_mv's batch-1 dispatch. The two differ only for Q4_0:
// k_moe_mv_q4_0 is k_mv_q4_0's lane-per-block body, while enc_mv picks the
// coalesced k_gemv_q4_0, whose own twins (k_gemvb_q4_0_x*) give its bits.
static bool moe_twin_gemm(gpu_t *g, model_t *m, gguf_tensor *w, bool expert,
                          CUdeviceptr x, CUdeviceptr y, int n_in, int n_out,
                          int cnt, int xs, int ys) {
    bool lane_q40 = expert && w->type == T_Q4_0;
    if (lane_q40 && g->moe_limb_ok) {
        // moe-limb (R3.81): the decode's limb arithmetic for every column
        CUdeviceptr lw = 0;
        uint64_t lo = 0;
        if (!binding_find(g->sw, m, w, &lw, &lo)) {
            gpu_first_error("tensor '%s' is not resident on the device "
                            "(no binding covers it)", w->name);
            return false;
        }
        return enc_moe_limb_gemm(g, lw, lo, x, y, n_in, n_out, cnt, xs, ys);
    }
    bool twins = w->type != T_Q4_0 || lane_q40
               ? moe_twin_type_ok(g->sw, w->type)
               : g->sw->f_gemvb[BW_4][T_Q4_0] && g->sw->f_gemvb[BW_8][T_Q4_0] &&
                 g->sw->f_gemv[T_Q4_0];
    if (!twins) {
        for (int c = 0; c < cnt; c++)
            if (!enc_mv(g, m, w, x + (size_t)c * xs * sizeof(float),
                        y + (size_t)c * ys * sizeof(float), n_in, n_out, 0, 1, xs, ys))
                return false;
        return true;
    }
    CUdeviceptr weights = 0, nob = g->sw->dummy;
    uint64_t w_off = 0;
    if (lane_q40 && !binding_find(g->sw, m, w, &weights, &w_off)) {
        gpu_first_error("tensor '%s' is not resident on the device "
                        "(no binding covers it)", w->name);
        return false;
    }
    for (int c0 = 0; c0 < cnt; c0 += 8) {
        int wd = cnt - c0 < 8 ? cnt - c0 : 8;
        CUdeviceptr xc = x + (size_t)c0 * xs * sizeof(float);
        CUdeviceptr yc = y + (size_t)c0 * ys * sizeof(float);
        bool ok;
        if (lane_q40) {
            // k_moe_mv_q4_0's own body: k_mv_q4_0 for one column (4 rows a
            // block; enc_mv launches it at 8, and a row's bits do not depend
            // on the rows a block holds), its twins for 2 to 8
            mv_args a = { n_in, n_out, w_off, false, wd, xs, ys };
            void *p[] = { &weights, &xc, &yc, &a, &nob };
            KPARAMS_CHECK(k_mv_q4_0, p);
            KPARAMS_CHECK(k_gemvb_q4_0_mv_x4, p);
            KPARAMS_CHECK(k_gemvb_q4_0_mv_x8, p);
            ok = wd == 1
               ? launch(g, g->sw->f_mv[T_Q4_0], (unsigned)((n_out + 3) / 4), 1, 1, 128, p)
               : launch(g, g->sw->f_moe_q4_0_mvb[batch_width_class(wd)],
                        (unsigned)((n_out + GEMM_WARPS - 1) / GEMM_WARPS), 1, 1,
                        GEMM_WARPS * 32, p);
        } else {
            ok = wd == 1 ? enc_mv(g, m, w, xc, yc, n_in, n_out, 0, 1, xs, ys)
                         : enc_mv_batch(g, m, w, xc, yc, n_in, n_out, 0, wd, xs, ys);
        }
        if (!ok) return false;
    }
    return true;
}

static bool moe_twin_pack_host(gpu_t *g, int tn, int used, int ne,
                               int *e_start, int *e_cnt) {
    int total = 0;
    for (int e = 0; e < ne; e++) {
        e_start[e] = total;
        for (int t = 0; t < tn; t++)
            for (int sl = 0; sl < used; sl++) {
                if (g->h_moe_sel[(size_t)t * used + sl] != e) continue;
                g->h_moe_gidx[total] = t;
                g->h_moe_gpos[total] = t * used + sl;
                g->h_moe_gsel[total] = e;
                g->h_moe_gw[total] = g->h_moe_selw[(size_t)t * used + sl];
                total++;
                break;                          // a token's experts are distinct
            }
        e_cnt[e] = total - e_start[e];
    }
    if (cu.MemcpyHtoD(g->moe_gidx, g->h_moe_gidx, sizeof(int) * (size_t)total) != 0 ||
        cu.MemcpyHtoD(g->moe_gpos, g->h_moe_gpos, sizeof(int) * (size_t)total) != 0 ||
        cu.MemcpyHtoD(g->moe_gsel, g->h_moe_gsel, sizeof(int) * (size_t)total) != 0 ||
        cu.MemcpyHtoD(g->moe_gw, g->h_moe_gw, sizeof(float) * (size_t)total) != 0)
        return false;
    return true;
}

// The same grouped (token, slot) order for ordinary sparse MoE and
// Gemma's fused gate/up experts. Every group writes back to its original
// slot so the final sum retains the solo order.
static bool moe_twin_groups(gpu_t *g, int tn, int used, int ne,
                             int *e_start, int *e_cnt) {
    if (cu.StreamSynchronize(g->stream) != 0 ||
        cu.MemcpyDtoH(g->h_moe_sel, g->moe_sel, sizeof(int) * (size_t)tn * used) != 0 ||
        cu.MemcpyDtoH(g->h_moe_selw, g->moe_selw, sizeof(float) * (size_t)tn * used) != 0)
        return false;
    return moe_twin_pack_host(g, tn, used, ne, e_start, e_cnt);
}

static bool moe_twin_run_experts(gpu_t *g, model_t *m, const layer_t *ly,
                                 int tn, int xdim, int used,
                                 const int *e_start, const int *e_cnt) {
    int n_embd = m->n_embd, ne = ly->n_expert, nff = m->n_ff_exp;
    int l = (int)(ly - m->layers);
    if (ne > MOE_ROUTE_MAX) ne = MOE_ROUTE_MAX;
    for (int e = 0; e < ne; e++) {
        int cnt = e_cnt[e];
        if (cnt == 0) continue;
        CUdeviceptr idx = g->moe_gidx + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr pos = g->moe_gpos + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr esl = g->moe_gsel + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr wts = g->moe_gw   + (size_t)e_start[e] * sizeof(float);
        gguf_tensor gv = moe_expert_weight(ly, 0, e, n_embd, nff);
        gguf_tensor uv = moe_expert_weight(ly, 1, e, n_embd, nff);
        gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
        void *pp[] = { &g->moe_slots, &g->moe_dout, &pos, &n_embd, &n_embd };
        KPARAMS_CHECK(k_moe_place, pp);
        bool ok = enc_moe_gather(g, g->moe_gath, g->xb, idx, n_embd, cnt, xdim, n_embd)
               && moe_twin_gemm(g, m, &gv, true, g->moe_gath, g->moe_hb, n_embd, nff, cnt, n_embd, nff)
               && moe_twin_gemm(g, m, &uv, true, g->moe_gath, g->moe_hb2, n_embd, nff, cnt, n_embd, nff)
               && enc_moe_actmul(g, m, g->moe_hb, g->moe_hb2, nff, nff, nff, wts,
                                 g->sw->moe_ones, esl, cnt, g->sw->geb[l], g->sw->ueb[l])
               && moe_twin_gemm(g, m, &dv, true, g->moe_hb, g->moe_dout, nff, n_embd, cnt, nff, n_embd)
               && launch(g, g->sw->f_moe_place, (n_embd + 255) / 256, cnt, 1, 256, pp);
        if (!ok) return false;
    }
    if (!moe_trace_norms_slots(g, ly, g->moe_slots, 0, tn, n_embd, n_embd, NULL))
        return false;
    void *ps[] = { &g->xb, &g->moe_slots, &n_embd, &used, &n_embd, &g->sw->deb[l],
                   &g->moe_sel, &g->moe_selw, &xdim };
    KPARAMS_CHECK(k_moe_sum_tile, ps);
    g_moe_twin_tiles++;
    return launch(g, g->sw->f_moe_sum_tile, (n_embd + 255) / 256, tn, 1, 256, ps);
}

static bool moe_host_routed_twin(gpu_t *g, model_t *m, const layer_t *ly,
                                 int tn, int xdim, int used) {
    int ne = ly->n_expert;
    if (ne > MOE_ROUTE_MAX) ne = MOE_ROUTE_MAX;
    int e_start[MOE_ROUTE_MAX], e_cnt[MOE_ROUTE_MAX];
    return moe_twin_pack_host(g, tn, used, ne, e_start, e_cnt) &&
           moe_twin_run_experts(g, m, ly, tn, xdim, used, e_start, e_cnt);
}

static bool gpu_moe_ffn_twin(gpu_t *g, model_t *m, const layer_t *ly, int tn,
                             int xdim, bool micro) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int l = (int)(ly - m->layers);
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    // routing as the fused path does it: the router with each column's
    // batch-1 bits (the gpt-oss router bias riding it), then the routing
    // kernel for the tile
    bool routed = micro
        ? enc_mv_batch(g, m, ly->ffn_gate_inp, g->xb, g->moe_logits, n_embd, ne,
                       g->sw->gib[l], tn, xdim, ne)
        : enc_router(g, m, ly->ffn_gate_inp, g->xb, xdim, g->moe_logits, n_embd, ne,
                     g->sw->gib[l], tn);
    if (!routed) return false;
    if (!enc_moe_route(g, g->moe_logits, g->moe_sel, g->moe_selw, ne, used,
                       tn, ne, l, 0))
        return false;
    int e_start[MOE_ROUTE_MAX], e_cnt[MOE_ROUTE_MAX];
    if (!moe_twin_groups(g, tn, used, ne, e_start, e_cnt)) return false;
    return moe_twin_run_experts(g, m, ly, tn, xdim, used, e_start, e_cnt);
}

static bool gpu_moe_ffn_path(gpu_t *g, model_t *m, const layer_t *ly, int tn,
                             int xdim) {
    if (g->moe_fused_ok) {
        // grouped: tolerance arithmetic, never a verify round's rows
        if (tn > 1 && g->moe_grouped_ok && !g->exact_rows)
            return gpu_moe_ffn_grouped(g, m, ly, tn, xdim);
        // by expert once the tile averages four or more tokens an expert, the
        // fused path's own bits either way (the int8 activation route has no
        // twins, so it keeps the fused path)
        if (tn > 8 && g->moe_twin_ok && moe_twin_on(g, m) && !gpu_q8x_on() &&
            (long)tn * m->n_expert_used >= 4L * ly->n_expert)
            return gpu_moe_ffn_twin(g, m, ly, tn, xdim, false);
        return gpu_moe_ffn_fused(g, m, ly, tn, xdim);
    }
    return gpu_moe_ffn_eager(g, m, ly, tn, xdim);
}

// The tile's trace records start at its column 0 (moe_trace_norms_*), and
// are written once its path has filled in their norms.
// RUNNER_MOE_HOT_PROF: where a mixed layer's time goes, per layer, printed
// at exit. route = the router, its sync and the routing's read-back and
// remap; host = the host experts, computed while the device runs the hot
// bank; wait = the sync after both; fill = the host terms' upload and the
// sum. Single-thread instrument, like RUNNER_CUDA_PROFILE.
static struct {
    int    on, inited, nl;
    double *t[4];          // per layer: route, host, wait, fill (ms)
    long  *calls, *tok, *hit, *miss;
} hotp;

static double hot_now(void) {
#ifdef _WIN32
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

static void hot_prof_report(void) {
    double sum[4] = {0};
    long calls = 0, tok = 0, hit = 0, miss = 0;
    for (int l = 0; l < hotp.nl; l++) {
        if (!hotp.calls[l]) continue;
        fprintf(stderr, "moe-hot: blk.%d %ld calls %ld tokens, per call route %.3f host %.3f "
                "wait %.3f fill %.3f ms; hit %.3f of %ld routings\n", l, hotp.calls[l],
                hotp.tok[l], hotp.t[0][l] / hotp.calls[l], hotp.t[1][l] / hotp.calls[l],
                hotp.t[2][l] / hotp.calls[l], hotp.t[3][l] / hotp.calls[l],
                (double)hotp.hit[l] / (double)(hotp.hit[l] + hotp.miss[l]),
                hotp.hit[l] + hotp.miss[l]);
        for (int k = 0; k < 4; k++) sum[k] += hotp.t[k][l];
        calls += hotp.calls[l]; tok += hotp.tok[l]; hit += hotp.hit[l]; miss += hotp.miss[l];
    }
    if (calls)
        fprintf(stderr, "moe-hot: all layers %ld calls %ld tokens, ms route %.1f host %.1f "
                "wait %.1f fill %.1f; hit %.3f of %ld routings\n", calls, tok, sum[0], sum[1],
                sum[2], sum[3], (double)hit / (double)(hit + miss), hit + miss);
}

static void hot_prof_init(const model_t *m) {
    if (hotp.inited) return;
    hotp.inited = 1;
    hotp.on = getenv("RUNNER_MOE_HOT_PROF") != NULL;
    if (!hotp.on) return;
    hotp.nl = m->n_layer;
    for (int k = 0; k < 4; k++) hotp.t[k] = calloc((size_t)m->n_layer, sizeof(double));
    hotp.calls = calloc((size_t)m->n_layer, sizeof(long));
    hotp.tok   = calloc((size_t)m->n_layer, sizeof(long));
    hotp.hit   = calloc((size_t)m->n_layer, sizeof(long));
    hotp.miss  = calloc((size_t)m->n_layer, sizeof(long));
    if (!hotp.t[0] || !hotp.t[1] || !hotp.t[2] || !hotp.t[3] || !hotp.calls ||
        !hotp.tok || !hotp.hit || !hotp.miss) {
        hotp.on = 0;
        return;
    }
    atexit(hot_prof_report);
}

// RUNNER_MOE_HOT (R3.30): a host layer whose hot experts sit in a device bank.
// The device routes as the fused path does; the routing comes back, each slot
// is remapped to its bank slot (a host expert's to slot 0, overwritten
// below), and the device runs the fused path's gate, up, activation and down
// kernels on the bank while the host runs the other experts with the CPU
// path's own grouped expert. Their terms (routing weight times down output)
// replace those slots' rows, and k_moe_sum adds the slots in the router's
// order. Reads the normed rows in g->xb and leaves the FFN output there, as
// gpu_moe_ffn_fused does. A slot's bytes are its backend's; the layer's sum
// is neither placement's, and gpu-identity's tolerance is its gate.
static bool gpu_moe_ffn_hot(gpu_t *g, model_t *m, const layer_t *ly, int tn, int xdim) {
    gpu_weights *w = g->sw;
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int nff = m->n_ff_exp;
    int l = (int)(ly - m->layers);
    const int *slot = m->moe_hot_slot + (size_t)l * m->n_expert;
    int S = m->moe_hot_n[l];
    uint64_t gs, us, ds;
    moe_hot_strides(ly, n_embd, nff, &gs, &us, &ds);
    CUdeviceptr bank = w->hot_bank[l];
    hot_prof_init(m);
    double t0 = hotp.on ? hot_now() : 0;
    // h_hot_x is allocated at start to S->xdim (the widest activation width across
    // all layers), so xdim > g->hot_xdim is a defensive guard only — no lazy alloc.
    if (xdim > g->hot_xdim) return false;
    if (!enc_router(g, m, ly->ffn_gate_inp, g->xb, xdim, g->moe_logits, n_embd, ne,
                    w->gib[l], tn) ||
        !enc_moe_route(g, g->moe_logits, g->moe_sel, g->moe_selw, ne, used, tn, ne, l, 0))
        return false;
    size_t nsl = (size_t)tn * used;
    if (cu.StreamSynchronize(g->stream) != 0 ||
        cu.MemcpyDtoH(g->h_moe_sel, g->moe_sel, sizeof(int) * nsl) != 0 ||
        cu.MemcpyDtoH(g->h_moe_selw, g->moe_selw, sizeof(float) * nsl) != 0)
        return false;
    long misses = 0;
    for (size_t i = 0; i < nsl; i++) {
        int e = g->h_moe_sel[i];
        int k = e >= 0 && e < ne ? slot[e] : -1;
        g->h_hot_sel[i] = k >= 0 ? k : 0;
        misses += k < 0;
    }
    if (cu.MemcpyHtoD(g->moe_hot_sel, g->h_hot_sel, sizeof(int) * nsl) != 0 ||
        (misses && cu.MemcpyDtoH(g->h_hot_x, g->xb, sizeof(float) * (size_t)tn * xdim) != 0))
        return false;
    double t1 = hotp.on ? hot_now() : 0, t2 = t1, wait = 0;
    // moe_eout holds max(used, MVB) rows: a chunk of tokens' slots at a time
    int rows = used > g->win ? used : g->win;
    int chunk = rows / used;
    if (chunk < 1) chunk = 1;
    bool host_done = false;
    for (int t0c = 0; t0c < tn; t0c += chunk) {
        int t1c = t0c + chunk < tn ? t0c + chunk : tn;
        for (int t = t0c; t < t1c; t++) {
            CUdeviceptr xin  = g->xb + (size_t)t * xdim * sizeof(float);
            CUdeviceptr hsel = g->moe_hot_sel + (size_t)t * used * sizeof(int);
            CUdeviceptr sel  = g->moe_sel  + (size_t)t * used * sizeof(int);
            CUdeviceptr selw = g->moe_selw + (size_t)t * used * sizeof(float);
            CUdeviceptr eout = g->moe_eout + (size_t)(t - t0c) * used * n_embd * sizeof(float);
            if (!enc_moe_mv_at(g, ly->ffn_gate_exps, bank, 0, gs, xin, g->moe_hb, hsel,
                               n_embd, nff, used, 0, nff) ||
                !enc_moe_mv_at(g, ly->ffn_up_exps, bank, (uint64_t)S * gs, us, xin,
                               g->moe_hb2, hsel, n_embd, nff, used, 0, nff) ||
                !enc_moe_actmul(g, m, g->moe_hb, g->moe_hb2, nff, nff, nff, selw,
                                w->moe_ones, sel, used, 0, 0) ||
                !enc_moe_mv_at(g, ly->ffn_down_exps, bank, (uint64_t)S * (gs + us), ds,
                               g->moe_hb, eout, hsel, nff, n_embd, used, nff, n_embd))
                return false;
        }
        // the host experts of the whole tile, once, while the first chunk runs
        if (!host_done) {
            if (misses && !model_moe_hot_terms(m, l, tn, g->h_hot_x, xdim, g->h_moe_sel,
                                                g->h_moe_selw, g->h_hot_terms))
                return false;
            host_done = true;
            if (hotp.on) t2 = hot_now();
        }
        double ts = hotp.on ? hot_now() : 0;
        if (cu.StreamSynchronize(g->stream) != 0) return false;
        if (hotp.on) wait += hot_now() - ts;
        for (int t = t0c; misses && t < t1c; t++)
            for (int sl = 0; sl < used; sl++) {
                size_t i = (size_t)t * used + sl;
                int e = g->h_moe_sel[i];
                if (e >= 0 && e < ne && slot[e] >= 0) continue;
                CUdeviceptr row = g->moe_eout +
                    ((size_t)(t - t0c) * used + sl) * n_embd * sizeof(float);
                if (cu.MemcpyHtoD(row, g->h_hot_terms + i * n_embd,
                                  sizeof(float) * (size_t)n_embd) != 0)
                    return false;
            }
        for (int t = t0c; t < t1c; t++) {
            CUdeviceptr xin  = g->xb + (size_t)t * xdim * sizeof(float);
            CUdeviceptr sel  = g->moe_sel  + (size_t)t * used * sizeof(int);
            CUdeviceptr selw = g->moe_selw + (size_t)t * used * sizeof(float);
            CUdeviceptr eout = g->moe_eout + (size_t)(t - t0c) * used * n_embd * sizeof(float);
            if (!enc_moe_sum(g, xin, eout, n_embd, used, n_embd, 0, sel, selw)) return false;
        }
    }
    if (hotp.on) {
        double t4 = hot_now();
        hotp.t[0][l] += t1 - t0;
        hotp.t[1][l] += t2 - t1;
        hotp.t[2][l] += wait;
        hotp.t[3][l] += (t4 - t2) - wait;
        hotp.calls[l]++;
        hotp.tok[l] += tn;
        hotp.hit[l] += (long)nsl - misses;
        hotp.miss[l] += misses;
    }
    return true;
}

static bool gpu_moe_ffn(gpu_t *g, model_t *m, const layer_t *ly, int tn,
                        int xdim) {
    if (g->route_trace) moe_trace_flush(g);
    bool ok = gpu_moe_ffn_path(g, m, ly, tn, xdim);
    if (g->route_trace) moe_trace_flush(g);
    return ok;
}

// gemma-4-MoE dual-branch FFN on GPU: a dense GELU shared expert AND a routed
// top-k GELU expert set, each with its own pre/post RMSNorm sandwich, summed.
// Reads the post-attention residual from g->x (UN-normed — each branch norms it
// itself), writes mlp+moe_out into g->xb; the caller then applies post_ffw_norm
// (pfn) and the residual add. Mirrors the CPU gemma_moe_ffn token-for-token.
//
// Fused variant: routing and expert selection on device (k_moe_route +
// indirect matvecs over the fused gate_up tensor), no host round-trip and no
// stream sync — capture-clean, like gpu_moe_ffn_fused.
static bool gpu_gemma_moe_ffn_fused(gpu_t *g, model_t *m, const layer_t *ly,
                                    int l, int tn, int xdim) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int nff = m->n_ff_exp, dff = ly->n_ff;  // dff = dense shared-FFN size
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    float eps = m->rms_eps;
    // fused gate_up expert block: [n_embd -> 2*nff] per expert
    uint64_t gustride = (uint64_t)(2 * (size_t)nff) *
                        ggml_row_size(ly->ffn_gate_up_exps->type, n_embd);
    uint64_t dstride  = (uint64_t)n_embd *
                        ggml_row_size(ly->ffn_down_exps->type, nff);
    CUdeviceptr xn   = g->g_scr + (size_t)0 * n_embd * sizeof(float);
    CUdeviceptr xn2  = g->g_scr + (size_t)1 * n_embd * sizeof(float);
    CUdeviceptr rin  = g->g_scr + (size_t)2 * n_embd * sizeof(float);
    CUdeviceptr mout = g->g_scr + (size_t)3 * n_embd * sizeof(float);
    for (int t = 0; t < tn; t++) {
        // g->x (the residual stream) is n_embd-strided; g->xb is xdim-strided
        CUdeviceptr attn = g->x  + (size_t)t * n_embd * sizeof(float);
        CUdeviceptr out  = g->xb + (size_t)t * xdim   * sizeof(float);
        // --- dense shared MLP: rmsnorm(ffn_norm) -> GELU SwiGLU -> post_ffw_norm_1.
        //     Written straight into `out`; the routed branch is added on top below.
        bool ok = enc_rmsnorm(g, attn, xn, g->sw->ffn_norm[l], n_embd, eps, 1, xdim, n_embd)
               && enc_mv(g, m, ly->w_gate, xn, g->hb,  n_embd, dff, 0, 1, n_embd, dff)
               && enc_mv(g, m, ly->w_up,   xn, g->hb2, n_embd, dff, 0, 1, n_embd, dff)
               && enc_actmul(g, m, g->hb, g->hb2, dff)
               && enc_mv(g, m, ly->w_down, g->hb, out, dff, n_embd, 0, 1, dff, xdim)
               && enc_rmsnorm(g, out, out, g->sw->g_pn1[l], n_embd, eps, 1, xdim, xdim);
        if (!ok) return false;
        // --- routed experts: pre-norm the branch input (pre_norm2); the router
        //     runs on a SEPARATE weightless-rmsnorm(attn) with (1/sqrt(n_embd) *
        //     gate_inp_scale) folded into the uploaded g_gis weight. Selection
        //     runs on device; per-slot scale = selw * down_exps_scale[expert].
        CUdeviceptr lg   = g->moe_logits + (size_t)t * ne * sizeof(float);
        CUdeviceptr sel  = g->moe_sel  + (size_t)t * used * sizeof(int);
        CUdeviceptr selw = g->moe_selw + (size_t)t * used * sizeof(float);
        CUdeviceptr up   = g->moe_hb + (size_t)nff * sizeof(float);
        ok = enc_rmsnorm(g, attn, xn2, g->sw->g_prn2[l], n_embd, eps, 1, xdim, n_embd)
          && enc_rmsnorm(g, attn, rin, g->sw->g_gis[l],  n_embd, eps, 1, xdim, n_embd)
          && enc_mv(g, m, ly->ffn_gate_inp, rin, lg, n_embd, ne, 0, 1, n_embd, ne)
          && enc_moe_route(g, lg, sel, selw, ne, used, 1, ne, l, t)
          && enc_moe_mv(g, m, ly->ffn_gate_up_exps, gustride, xn2, g->moe_hb,
                        sel, n_embd, 2 * nff, used, 0, 2 * nff)
          && enc_moe_actmul(g, m, g->moe_hb, up, nff, 2 * nff, 2 * nff,
                            selw, g->sw->g_dsc[l], sel, used, 0, 0)
          && enc_moe_mv(g, m, ly->ffn_down_exps, dstride, g->moe_hb,
                        g->moe_eout, sel, nff, n_embd, used, 2 * nff, n_embd)
          && moe_trace_norms_slots(g, ly, g->moe_eout, t, 1, n_embd, n_embd,
                                   ly->down_exps_scale)
          && enc_moe_sum(g, mout, g->moe_eout, n_embd, used, n_embd, 0, 0, 0);
        if (!ok) return false;
        // post_ffw_norm_2 on the routed branch, then out (=dense) += routed
        if (!enc_rmsnorm(g, mout, mout, g->sw->g_pn2[l], n_embd, eps, 1, n_embd, n_embd) ||
            !enc_add(g, out, mout, n_embd, 1, xdim, n_embd))
            return false;
    }
    return true;
}

static bool gpu_gemma_moe_ffn_eager(gpu_t *g, model_t *m, const layer_t *ly, int l,
                              int tn, int xdim) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int nff = m->n_ff_exp, dff = ly->n_ff;  // dff = dense shared-FFN size
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    float eps = m->rms_eps;
    CUdeviceptr xn   = g->g_scr + (size_t)0 * n_embd * sizeof(float);
    CUdeviceptr xn2  = g->g_scr + (size_t)1 * n_embd * sizeof(float);
    CUdeviceptr rin  = g->g_scr + (size_t)2 * n_embd * sizeof(float);
    CUdeviceptr mout = g->g_scr + (size_t)3 * n_embd * sizeof(float);
    for (int t = 0; t < tn; t++) {
        // g->x (the residual stream) is n_embd-strided; g->xb is xdim-strided
        CUdeviceptr attn = g->x  + (size_t)t * n_embd * sizeof(float);
        CUdeviceptr out  = g->xb + (size_t)t * xdim   * sizeof(float);
        // --- dense shared MLP: rmsnorm(ffn_norm) -> GELU SwiGLU -> post_ffw_norm_1.
        //     Written straight into `out`; the routed branch is added on top below.
        bool ok = enc_rmsnorm(g, attn, xn, g->sw->ffn_norm[l], n_embd, eps, 1, xdim, n_embd)
               && enc_mv(g, m, ly->w_gate, xn, g->hb,  n_embd, dff, 0, 1, n_embd, dff)
               && enc_mv(g, m, ly->w_up,   xn, g->hb2, n_embd, dff, 0, 1, n_embd, dff)
               && enc_actmul(g, m, g->hb, g->hb2, dff)
               && enc_mv(g, m, ly->w_down, g->hb, out, dff, n_embd, 0, 1, dff, xdim)
               && enc_rmsnorm(g, out, out, g->sw->g_pn1[l], n_embd, eps, 1, xdim, xdim);
        if (!ok) return false;
        // --- routed experts: pre-norm the branch input (pre_norm2); the router
        //     runs on a SEPARATE weightless-rmsnorm(attn) with (1/sqrt(n_embd) *
        //     gate_inp_scale) folded into the uploaded g_gis weight
        ok = enc_rmsnorm(g, attn, xn2, g->sw->g_prn2[l], n_embd, eps, 1, xdim, n_embd)
          && enc_rmsnorm(g, attn, rin, g->sw->g_gis[l],  n_embd, eps, 1, xdim, n_embd)
          && enc_mv(g, m, ly->ffn_gate_inp, rin, g->moe_logits, n_embd, ne, 0, 1, n_embd, ne);
        if (!ok) return false;
        if (cu.StreamSynchronize(g->stream) != 0) return false;
        if (cu.MemcpyDtoH(g->h_moe_logits, g->moe_logits, sizeof(float) * (size_t)ne) != 0)
            return false;
        // softmax over all experts, then top-k with renormalized weights
        float *lg = g->h_moe_logits;
        float mx = lg[0];
        for (int e = 1; e < ne; e++) if (lg[e] > mx) mx = lg[e];
        float ssum = 0.0f;
        for (int e = 0; e < ne; e++) { float p = expf(lg[e] - mx); lg[e] = p; ssum += p; PM_IN_ORDER(ssum); }
        for (int e = 0; e < ne; e++) lg[e] /= ssum;
        int sel[MOE_MAX_USED];
        float selw[MOE_MAX_USED], denom = 0.0f;
        const int *forced = route_forced_host(g, t, l, used);
        unsigned long differed = 0;
        for (int s = 0; s < used; s++) {
            int best = 0; float bp = -1.0f;
            for (int e = 0; e < ne; e++) if (lg[e] > bp) { bp = lg[e]; best = e; }
            if (forced) {       // RUNNER_MOE_REPLAY: the recorded choice
                differed += forced[s] != best;
                if (forced[s] < ne) { best = forced[s]; bp = lg[best]; }
            }
            sel[s] = best; selw[s] = bp; denom += bp; lg[best] = -1.0f;
        }
        if (forced) model_moe_replay_count((unsigned long)used, differed, 0);
        // expert_weights_norm false (deepseek2): the softmax weights as they
        // are; x / 1.0f is exact, so the weights below are selw unchanged
        if (!m->expert_norm_w) denom = 1.0f;
        if (!route_trace_host(g, t, l, sel, selw, denom, used)) return false;
        for (int s = 0; s < used; s++) {
            int e = sel[s];
            float sc = (selw[s] / denom) *
                       (ly->down_exps_scale ? ly->down_exps_scale[e] : 1.0f);
            // fused gate_up expert weight: [n_embd -> 2*nff], gate=[0,nff) up=[nff,2nff)
            gguf_tensor guv = *ly->ffn_gate_up_exps;
            size_t rs = ggml_row_size(guv.type, n_embd);
            guv.data = (uint8_t *)ly->ffn_gate_up_exps->data +
                       (size_t)e * (2 * (size_t)nff) * rs;
            guv.nbytes = (2 * (size_t)nff) * rs;  // clamp to the slice (see moe_expert_weight)
            gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
            CUdeviceptr up = g->hb + (size_t)nff * sizeof(float);
            ok = enc_mv(g, m, &guv, xn2, g->hb, n_embd, 2 * nff, 0, 1, n_embd, 2 * nff)
              && enc_actmul(g, m, g->hb, up, nff)         // GELU(gate)*up -> hb[0,nff)
              && enc_scale(g, g->hb, sc, nff, 1, nff);    // fold selw*down_scale
            if (!ok) return false;
            CUdeviceptr dst = s == 0 ? mout : g->moe_eout;
            if (!enc_mv(g, m, &dv, g->hb, dst, nff, n_embd, 0, 1, nff, n_embd) ||
                !moe_trace_norm_one(g, dst, t, s, n_embd, sc) ||
                (s > 0 && !enc_add(g, mout, g->moe_eout, n_embd, 1, n_embd, n_embd)))
                return false;
        }
        // post_ffw_norm_2 on the routed branch, then out (=dense) += routed
        if (!enc_rmsnorm(g, mout, mout, g->sw->g_pn2[l], n_embd, eps, 1, n_embd, n_embd) ||
            !enc_add(g, out, mout, n_embd, 1, xdim, n_embd))
            return false;
    }
    return cu.StreamSynchronize(g->stream) == 0;
}

// gemma-4's dual-branch tile, fused-identical (moe_twin): the fused path's
// per-token sequence with every per-column step run over the tile (the RMS
// norms, the add and the routing kernel compute each column as they do one
// column), the dense shared MLP and the experts' projections through
// moe_twin_gemm (each column the batch-1 bits), the routed experts grouped
// by expert as in gpu_moe_ffn_twin, and each token's slots summed in slot
// order before post_ffw_norm_2.
// The decode microbatch uses width-classed twins for all dense products;
// the original prefill keeps its existing dispatch, including the >8 route.
static bool gemma_moe_twin_proj(gpu_t *g, model_t *m, gguf_tensor *w, bool micro,
                                CUdeviceptr x, CUdeviceptr y, int ni, int no,
                                int tn, int xs, int ys) {
    return micro ? enc_mv_batch(g, m, w, x, y, ni, no, 0, tn, xs, ys)
                 : moe_twin_gemm(g, m, w, false, x, y, ni, no, tn, xs, ys);
}

static bool gemma_moe_prepare(gpu_t *g, model_t *m, const layer_t *ly,
                              int l, int tn, int xdim, bool micro) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int dff = ly->n_ff;
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne > MOE_ROUTE_MAX) ne = MOE_ROUTE_MAX;
    float eps = m->rms_eps;
    CUdeviceptr xn_b = g->g_scr;
    CUdeviceptr xn2_b = g->g_scr + (size_t)g->win * n_embd * sizeof(float);
    CUdeviceptr rin_b = g->g_scr + (size_t)2 * g->win * n_embd * sizeof(float);
    // --- dense shared MLP for the tile, written into xb, then post_ffw_norm_1
    bool ok = enc_rmsnorm(g, g->x, xn_b, g->sw->ffn_norm[l], n_embd, eps, tn, n_embd, n_embd)
           && gemma_moe_twin_proj(g, m, ly->w_gate, micro, xn_b, g->hb,  n_embd, dff, tn, n_embd, dff)
           && gemma_moe_twin_proj(g, m, ly->w_up,   micro, xn_b, g->hb2, n_embd, dff, tn, n_embd, dff)
           && enc_actmul(g, m, g->hb, g->hb2, tn * dff)
           && gemma_moe_twin_proj(g, m, ly->w_down, micro, g->hb, g->xb, dff, n_embd, tn, dff, xdim)
           && enc_rmsnorm(g, g->xb, g->xb, g->sw->g_pn1[l], n_embd, eps, tn, xdim, xdim);
    // --- routed branch: the two norms, the router (each column's batch-1
    //     bits), routing
    ok = ok && enc_rmsnorm(g, g->x, xn2_b, g->sw->g_prn2[l], n_embd, eps, tn, n_embd, n_embd)
            && enc_rmsnorm(g, g->x, rin_b, g->sw->g_gis[l], n_embd, eps, tn, n_embd, n_embd);
    ok = ok && (micro
             ? enc_mv_batch(g, m, ly->ffn_gate_inp, rin_b, g->moe_logits, n_embd, ne,
                            0, tn, n_embd, ne)
             : enc_router(g, m, ly->ffn_gate_inp, rin_b, n_embd, g->moe_logits,
                          n_embd, ne, 0, tn));
    ok = ok && enc_moe_route(g, g->moe_logits, g->moe_sel, g->moe_selw, ne, used, tn, ne,
                             l, 0);
    return ok;
}

static bool gpu_gemma_moe_ffn_twin(gpu_t *g, model_t *m, const layer_t *ly,
                                   int l, int tn, int xdim, bool micro) {
    int n_embd = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
    int nff = m->n_ff_exp;
    if (used > MOE_MAX_USED) used = MOE_MAX_USED;
    if (ne  > MOE_ROUTE_MAX) ne  = MOE_ROUTE_MAX;
    float eps = m->rms_eps;
    CUdeviceptr xn2_b  = g->g_scr + (size_t)g->win * n_embd * sizeof(float);
    CUdeviceptr mout_b = g->g_scr + (size_t)3 * g->win * n_embd * sizeof(float);
    if (!gemma_moe_prepare(g, m, ly, l, tn, xdim, micro)) return false;
    int e_start[MOE_ROUTE_MAX], e_cnt[MOE_ROUTE_MAX];
    if (!moe_twin_groups(g, tn, used, ne, e_start, e_cnt)) return false;
    for (int e = 0; e < ne; e++) {
        int cnt = e_cnt[e];
        if (cnt == 0) continue;
        CUdeviceptr idx = g->moe_gidx + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr pos = g->moe_gpos + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr esl = g->moe_gsel + (size_t)e_start[e] * sizeof(int);
        CUdeviceptr wts = g->moe_gw   + (size_t)e_start[e] * sizeof(float);
        // the expert's slice of the fused gate_up tensor, as the grouped path cuts it
        gguf_tensor guv = *ly->ffn_gate_up_exps;
        size_t rs = ggml_row_size(guv.type, n_embd);
        guv.data = (uint8_t *)ly->ffn_gate_up_exps->data + (size_t)e * (2 * (size_t)nff) * rs;
        guv.nbytes = (2 * (size_t)nff) * rs;
        gguf_tensor dv = moe_expert_weight(ly, 2, e, n_embd, nff);
        CUdeviceptr up = g->moe_hb + (size_t)nff * sizeof(float);
        void *pp[] = { &g->moe_slots, &g->moe_dout, &pos, &n_embd, &n_embd };
        KPARAMS_CHECK(k_moe_place, pp);
        bool eok = enc_moe_gather(g, g->moe_gath, xn2_b, idx, n_embd, cnt, n_embd, n_embd)
                && moe_twin_gemm(g, m, &guv, true, g->moe_gath, g->moe_hb, n_embd, 2 * nff, cnt,
                                 n_embd, 2 * nff)
                && enc_moe_actmul(g, m, g->moe_hb, up, nff, 2 * nff, 2 * nff, wts,
                                  g->sw->g_dsc[l], esl, cnt, 0, 0)
                && moe_twin_gemm(g, m, &dv, true, g->moe_hb, g->moe_dout, nff, n_embd, cnt,
                                 2 * nff, n_embd)
                && launch(g, g->sw->f_moe_place, (n_embd + 255) / 256, cnt, 1, 256, pp);
        if (!eok) return false;
    }
    // every token's slots in slot order (no down bias on gemma), then
    // post_ffw_norm_2 and dense += routed, all per column
    if (!moe_trace_norms_slots(g, ly, g->moe_slots, 0, tn, n_embd, n_embd,
                               ly->down_exps_scale))
        return false;
    CUdeviceptr zero = 0;
    void *ps[] = { &mout_b, &g->moe_slots, &n_embd, &used, &n_embd, &zero,
                   &g->moe_sel, &g->moe_selw, &n_embd };
    KPARAMS_CHECK(k_moe_sum_tile, ps);
    g_moe_twin_tiles++;
    return launch(g, g->sw->f_moe_sum_tile, (n_embd + 255) / 256, tn, 1, 256, ps)
        && enc_rmsnorm(g, mout_b, mout_b, g->sw->g_pn2[l], n_embd, eps, tn, n_embd, n_embd)
        && enc_add(g, g->xb, mout_b, n_embd, tn, xdim, n_embd);
}

static bool gpu_gemma_moe_ffn_path(gpu_t *g, model_t *m, const layer_t *ly, int l,
                                   int tn, int xdim) {
    if (g->moe_fused_ok) {
        // moe-limb is an identity route: the grouped prefill's tiles are not
        if (tn > 1 && g->moe_grouped_ok && !g->moe_limb_ok && !g->exact_rows)
            return gpu_gemma_moe_ffn_grouped(g, m, ly, l, tn, xdim);
        if (tn > 8 && g->moe_twin_ok && moe_twin_on(g, m) && !gpu_q8x_on() &&
            (long)tn * m->n_expert_used >= 4L * ly->n_expert)
            return gpu_gemma_moe_ffn_twin(g, m, ly, l, tn, xdim, false);
        return gpu_gemma_moe_ffn_fused(g, m, ly, l, tn, xdim);
    }
    return gpu_gemma_moe_ffn_eager(g, m, ly, l, tn, xdim);
}

// The small decode batch often has only one or two columns per expert:
// launching a separate grouped GEMM for each such expert costs hundreds of
// launches per layer. Dispatch the entire set of (token, slot) rows in one
// indirect product, still with the solo expert kernel and its live selected
// IDs. Coincident experts now execute together and can reuse their weights
// in cache. No host routing readback or expert addresses captured in a graph.
//
// Reuse the instance's window-sized expert scratch. Each group here holds
// whole tokens and at most win expert slots, including top-k > 8. The caller
// stages moe_gidx with the constant slot->column map once per decode round.
// Both the fused gate/up layout and separate gate/up layout use the same
// dispatch, actmul, down projection and slot-order sum.
static int moe_micro_token_chunk(int win, int used) {
    return used > 0 && used <= win ? win / used : 0;
}

static void moe_micro_slot_map(int *map, int tn, int used) {
    for (int c = 0; c < tn; c++)
        for (int sl = 0; sl < used; sl++) map[c * used + sl] = c;
}

static bool moe_micro_experts(gpu_t *g, model_t *m, const layer_t *ly, int l,
                               CUdeviceptr x, int xs, CUdeviceptr out, int os,
                               int tn) {
    int ne = ly->n_expert, used = m->n_expert_used;
    int n = m->n_embd, f = m->n_ff_exp;
    int per = moe_micro_token_chunk(g->win, used);
    if (!per || used > ne) return false;
    bool gemma = ly->moe_gemma;
    gguf_tensor *gate = gemma ? ly->ffn_gate_up_exps : ly->ffn_gate_exps;
    int gs = gemma ? 2 * f : f;
    uint64_t gstride = (uint64_t)gs * ggml_row_size(gate->type, n);
    uint64_t dstride = (uint64_t)n * ggml_row_size(ly->ffn_down_exps->type, f);
    for (int t = 0; t < tn; t += per) {
        int cols = tn - t < per ? tn - t : per, slots = cols * used;
        size_t off = (size_t)t * used;
        CUdeviceptr idx = g->moe_gidx + off * sizeof(int);
        CUdeviceptr sel = g->moe_sel + off * sizeof(int);
        CUdeviceptr selw = g->moe_selw + off * sizeof(float);
        CUdeviceptr up = gemma ? g->moe_hb + (size_t)f * sizeof(float) : g->moe_hb2;
        if (!enc_moe_gather(g, g->moe_gath, x, idx, n, slots, xs, n) ||
            !enc_moe_mv(g, m, gate, gstride, g->moe_gath, g->moe_hb, sel,
                        n, gs, slots, n, gs))
            return false;
        if (!gemma) {
            uint64_t ustride = (uint64_t)f * ggml_row_size(ly->ffn_up_exps->type, n);
            if (!enc_moe_mv(g, m, ly->ffn_up_exps, ustride, g->moe_gath, up, sel,
                            n, f, slots, n, f))
                return false;
        }
        if (!enc_moe_actmul(g, m, g->moe_hb, up, f, gs, gs, selw,
                            gemma ? g->sw->g_dsc[l] : g->sw->moe_ones, sel, slots,
                            gemma ? 0 : g->sw->geb[l], gemma ? 0 : g->sw->ueb[l]) ||
            !enc_moe_mv(g, m, ly->ffn_down_exps, dstride, g->moe_hb, g->moe_eout,
                        sel, f, n, slots, gs, n))
            return false;
        CUdeviceptr y = out + (size_t)t * os * sizeof(float);
        CUdeviceptr db = gemma ? 0 : g->sw->deb[l];
        void *ps[] = { &y, &g->moe_eout, &n, &used, &n, &db, &sel, &selw, &os };
        KPARAMS_CHECK(k_moe_sum_tile, ps);
        if (!launch(g, g->sw->f_moe_sum_tile, (n + 255) / 256, cols, 1, 256, ps))
            return false;
    }
    return true;
}

static bool gemma_moe_micro(gpu_t *g, model_t *m, const layer_t *ly, int l,
                            int tn, int xdim, bool grouped) {
    if (grouped) return gpu_gemma_moe_ffn_twin(g, m, ly, l, tn, xdim, true);
    int n = m->n_embd;
    CUdeviceptr xin = g->g_scr + (size_t)g->win * n * sizeof(float);
    CUdeviceptr mout = g->g_scr + (size_t)3 * g->win * n * sizeof(float);
    return gemma_moe_prepare(g, m, ly, l, tn, xdim, true)
        && moe_micro_experts(g, m, ly, l, xin, n, mout, n, tn)
        && enc_rmsnorm(g, mout, mout, g->sw->g_pn2[l], n, m->rms_eps, tn, n, n)
        && enc_add(g, g->xb, mout, n, tn, xdim, n);
}

// Test-only (R3.81, tests/test_cuda_moe_limb.c): one gemma-4 Q4_0 expert's
// product, gate_up (proj 0) or down (1), over cols columns of x through the
// production launches. prefill 0: each column alone through the decode's
// expert matvec (enc_moe_mv, one slot); 1: every column in one call through
// the by-expert prefill's product. route 0: today's (k_moe_mv_q4_0; the
// twins, moe_twin_gemm); 1: the grouped prefill's (enc_moe_gemm, prefill
// only); 2: moe-limb; 3 (R3.83): the instance's own, as its load chose it.
// No CLI path calls it. false: no device, not a gemma-4 Q4_0 expert layer, a
// route this build or instance does not have, or a failed launch.
bool gpu_test_moe_q4_0(model_t *m, int layer, int proj, int expert, int route, int prefill,
                       const float *x, int cols, float *y) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || layer < 0 || layer >= m->n_layer || cols < 1 || route < 0 || route > 3 ||
        (route == 1 && !prefill))
        return false;
    const layer_t *ly = &m->layers[layer];
    if (!m->moe_gemma || !ly->ffn_gate_up_exps || !ly->ffn_down_exps || !g->moe_fused_ok)
        return false;
    int n_embd = m->n_embd, nff = m->n_ff_exp;
    gguf_tensor *base = proj == 0 ? ly->ffn_gate_up_exps : ly->ffn_down_exps;
    if (base->type != T_Q4_0 || expert < 0 || expert >= ly->n_expert) return false;
    if (route == 2 && !g->moe_limb_avail) {
        fprintf(stderr, "gpu: moe-limb is not available on this instance (its load did not take it)\n");
        return false;
    }
    int n_in = proj == 0 ? n_embd : nff, n_out = proj == 0 ? 2 * nff : n_embd;
    uint64_t estride = (uint64_t)n_out * ggml_row_size(base->type, n_in);
    // the expert's slice, as the by-expert prefill cuts it
    gguf_tensor slice = proj == 0 ? *base : moe_expert_weight(ly, 2, expert, n_embd, nff);
    if (proj == 0) {
        slice.data = (uint8_t *)base->data + (size_t)expert * estride;
        slice.nbytes = (size_t)estride;
    }
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    size_t nx = (size_t)cols * n_in, ny = (size_t)cols * n_out;
    CUdeviceptr d_x = 0, d_y = 0, d_sel = 0;
    bool ok = cu.MemAlloc(&d_x, sizeof(float) * nx) == 0 &&
              cu.MemAlloc(&d_y, sizeof(float) * ny) == 0 &&
              cu.MemAlloc(&d_sel, sizeof(int)) == 0 &&
              cu.MemcpyHtoD(d_x, x, sizeof(float) * nx) == 0 &&
              cu.MemcpyHtoD(d_sel, &expert, sizeof(int)) == 0;
    bool limb_was = g->moe_limb_ok;
    if (route != 3) g->moe_limb_ok = route == 2;
    if (ok && !prefill)
        for (int c = 0; ok && c < cols; c++)
            ok = enc_moe_mv(g, m, base, estride, d_x + (size_t)c * n_in * sizeof(float),
                            d_y + (size_t)c * n_out * sizeof(float), d_sel, n_in, n_out, 1, 0, n_out);
    else if (ok && route != 1)
        ok = moe_twin_gemm(g, m, &slice, true, d_x, d_y, n_in, n_out, cols, n_in, n_out);
    else if (ok)
        ok = enc_moe_gemm(g, m, &slice, d_x, d_y, n_in, n_out, cols, n_in, n_out);
    g->moe_limb_ok = limb_was;
    ok = ok && cu.StreamSynchronize(g->stream) == 0 &&
         cu.MemcpyDtoH(y, d_y, sizeof(float) * ny) == 0;
    if (d_x) cu.MemFree(d_x);
    if (d_y) cu.MemFree(d_y);
    if (d_sel) cu.MemFree(d_sel);
    return ok;
}

// as gpu_moe_ffn: the tile's trace records, written with their norms
static bool gpu_gemma_moe_ffn(gpu_t *g, model_t *m, const layer_t *ly, int l,
                              int tn, int xdim) {
    if (g->route_trace) moe_trace_flush(g);
    bool ok = gpu_gemma_moe_ffn_path(g, m, ly, l, tn, xdim);
    if (g->route_trace) moe_trace_flush(g);
    return ok;
}

// Qwen3.5 Gated DeltaNet layer. Learned projections use the same quant-aware
// matvec dispatch as dense attention; only convolution and the recurrent state
// transition are architecture-specific CUDA kernels. Prompt columns are
// advanced in order because both history and state are causal.
static bool gpu_q35_recurrent(gpu_t *g, model_t *m, const layer_t *ly, int l,
                              int tn, int xdim) {
    int sk = m->ssm.state, ng = m->ssm.groups, nh = m->ssm.v_heads;
    int inner = m->ssm.inner, convdim = 2 * sk * ng + inner;
    int histn = m->ssm.conv_kernel - 1;
    CUdeviceptr weight_base = 0;
    uint64_t weight_off = 0;
    if (!binding_find(g->sw, m, ly->ssm_conv, &weight_base, &weight_off))
        return false;
    CUdeviceptr conv_w = weight_base + weight_off;
    int tn_done = 0;   // tokens the whole-tile kernels already advanced

    // each projection, then its adapter delta on its own output, as the
    // CPU walk (qwen35_linear) applies them
    bool ok = enc_mv(g, m, ly->wqkv, g->xb, g->q35_mix,
                     m->n_embd, convdim, 0, tn, xdim, convdim)
           && enc_lora(g, l, LW_QKV, g->xb, g->q35_mix, m->n_embd, convdim,
                       tn, xdim, convdim)
           && enc_mv(g, m, ly->wq_gate, g->xb, g->q35_z,
                     m->n_embd, inner, 0, tn, xdim, inner)
           && enc_lora(g, l, LW_ZGATE, g->xb, g->q35_z, m->n_embd, inner,
                       tn, xdim, inner)
           && enc_mv(g, m, ly->ssm_beta, g->xb, g->q35_beta,
                     m->n_embd, nh, 0, tn, xdim, nh)
           && enc_lora(g, l, LW_BETA, g->xb, g->q35_beta, m->n_embd, nh,
                       tn, xdim, nh)
           && enc_mv(g, m, ly->ssm_alpha, g->xb, g->q35_alpha,
                     m->n_embd, nh, 0, tn, xdim, nh)
           && enc_lora(g, l, LW_ALPHA, g->xb, g->q35_alpha, m->n_embd, nh,
                       tn, xdim, nh);
    if (!ok) return false;

    size_t hist_layer = (size_t)histn * convdim;
    size_t state_layer = (size_t)nh * sk * sk;
    CUdeviceptr hist = g->q35_hist + model_rec_slot(m, l) * hist_layer * sizeof(float);
    CUdeviceptr state = g->q35_state + model_rec_slot(m, l) * state_layer * sizeof(float);
    // the whole tile in one launch per kernel, when no row needs its own
    // checkpoint (speculative keep rows take the loop below, a row a pass)
    bool seq = recur_seq_admits(g, m);
    bool q35_split_ok = seq && sk % Q35D1_COLS == 0 && sk <= Q35D1_MAX_SD &&
                        g->sw->f_q35_delta1 && g->sw->f_q35_delta_norm;
    int kernel = m->ssm.conv_kernel;
    float eps = m->rms_eps;
    int gate_sigmoid = m->hyper_conn ? 1 : 0;   // Qwen3.8's DeltaNet gate
    if (tn > 1 && !g->snap_on && seq) {
        void *pc[] = { &g->q35_mix, &g->q35_cv, &conv_w, &hist, &convdim, &kernel, &tn };
        KPARAMS_CHECK(k_q35_conv_seq, pc);
        void *pd[] = { &g->q35_cv, &g->q35_z, &g->q35_beta, &g->q35_alpha,
                       &g->sw->ssm_dt[l], &g->sw->ssm_a[l], &g->sw->ssm_norm[l],
                       &state, &g->xb2, &sk, &ng, &nh, &eps, &gate_sigmoid, &tn,
                       &convdim, &inner, &xdim };
        KPARAMS_CHECK(k_q35_delta_seq, pd);
        if (!launch(g, g->sw->f_q35_conv_seq, (convdim + 255) / 256, 1, 1, 256, pc) ||
            !launch(g, g->sw->f_q35_delta_seq, nh, 1, 1, 128, pd))
            return false;
        g_recur_seq_dispatches++;
        tn_done = tn;
    }
    for (int t = tn_done; t < tn; t++) {
        CUdeviceptr mix = g->q35_mix + (size_t)t * convdim * sizeof(float);
        CUdeviceptr cv = g->q35_cv + (size_t)t * convdim * sizeof(float);
        CUdeviceptr z = g->q35_z + (size_t)t * inner * sizeof(float);
        CUdeviceptr beta = g->q35_beta + (size_t)t * nh * sizeof(float);
        CUdeviceptr alpha = g->q35_alpha + (size_t)t * nh * sizeof(float);
        CUdeviceptr out = g->xb2 + (size_t)t * xdim * sizeof(float);
        if (seq) {
            // a one-token decode step, or a checkpointed row of a verify
            // round: the whole-tile conv over one token, then the step with
            // each head's columns over several blocks (k_q35_delta1 and its
            // norm, k_q35_delta's arithmetic) where the state width allows,
            // else the whole-tile kernel over one token (GPU_ID_RECUR's
            // identity).
            int one = 1;
            void *pc[] = { &mix, &cv, &conv_w, &hist, &convdim, &kernel, &one };
            KPARAMS_CHECK(k_q35_conv_seq, pc);
            if (!launch(g, g->sw->f_q35_conv_seq, (convdim + 255) / 256, 1, 1, 256, pc))
                return false;
            if (q35_split_ok) {
                void *p1[] = { &cv, &beta, &alpha, &g->sw->ssm_dt[l], &g->sw->ssm_a[l],
                               &state, &out, &sk, &ng, &nh, &eps };
                KPARAMS_CHECK(k_q35_delta1, p1);
                void *p2[] = { &z, &g->sw->ssm_norm[l], &out, &sk, &nh, &eps, &gate_sigmoid };
                KPARAMS_CHECK(k_q35_delta_norm, p2);
                if (!launch(g, g->sw->f_q35_delta1, nh, (unsigned)(sk / Q35D1_COLS), 1, 128, p1) ||
                    !launch(g, g->sw->f_q35_delta_norm, nh, 1, 1, 128, p2))
                    return false;
            } else {
                void *pd[] = { &cv, &z, &beta, &alpha, &g->sw->ssm_dt[l],
                               &g->sw->ssm_a[l], &g->sw->ssm_norm[l], &state, &out,
                               &sk, &ng, &nh, &eps, &gate_sigmoid, &one,
                               &convdim, &inner, &xdim };
                KPARAMS_CHECK(k_q35_delta_seq, pd);
                if (!launch(g, g->sw->f_q35_delta_seq, nh, 1, 1, 128, pd))
                    return false;
            }
            g_recur_seq_dispatches++;
        } else {
            void *pc[] = { &mix, &cv, &conv_w, &hist, &convdim, &kernel };
            KPARAMS_CHECK(k_q35_conv, pc);
            if (!launch(g, g->sw->f_q35_conv, (convdim + 255) / 256,
                        1, 1, 256, pc)) return false;
            void *pd[] = { &cv, &z, &beta, &alpha, &g->sw->ssm_dt[l],
                           &g->sw->ssm_a[l], &g->sw->ssm_norm[l], &state,
                           &out, &sk, &ng, &nh, &eps, &gate_sigmoid };
            KPARAMS_CHECK(k_q35_delta, pd);
            if (!launch(g, g->sw->f_q35_delta, nh, 1, 1, Q35D_COLS, pd)) return false;
        }
        if (g->snap_on && t < g->snap_rows) {
            // checkpoint after this row, in stream order behind the kernels
            size_t hb = sizeof(float) * model_rec_count(m) * hist_layer;
            size_t sb = sizeof(float) * model_rec_count(m) * state_layer;
            if ((hist_layer && cu.MemcpyDtoDAsync(g->snap_hist + (size_t)t * hb + model_rec_slot(m, l) * hist_layer * sizeof(float),
                                                   hist, hist_layer * sizeof(float), g->stream) != 0) ||
                cu.MemcpyDtoDAsync(g->snap_state + (size_t)t * sb + model_rec_slot(m, l) * state_layer * sizeof(float),
                                   state, state_layer * sizeof(float), g->stream) != 0)
                return false;
        }
    }
    return enc_mv(g, m, ly->ssm_out, g->xb2, g->xb, inner, m->n_embd,
                  0, tn, xdim, xdim)
        && enc_lora(g, l, LW_SSMO, g->xb2, g->xb, inner, m->n_embd,
                    tn, xdim, xdim);
}

// One Mamba-2 recurrent layer (granitehybrid / nemotron_h). Mirrors the CPU
// mamba2_ssd_step: in_proj -> per-token (conv1d+silu, SSD scan, silu-gate +
// grouped RMSNormGated) -> out_proj. Conv ring and SSD state are persistent
// device buffers advanced in place; tokens run in order because the state is
// causal. Recurrent layers force graph_bad, so this always runs eagerly.
static bool gpu_mamba2_recurrent(gpu_t *g, model_t *m, const layer_t *ly,
                                 int l, int tn, int xdim) {
    int nh = m->ssm.v_heads, ng = m->ssm.groups, ds = m->ssm.state;
    int inner = m->ssm.inner, hd = inner / nh, gsz = nh / ng;
    int conv_dim = inner + 2 * ng * ds;
    int d_in_proj = 2 * inner + 2 * ng * ds + nh;
    int histn = m->ssm.conv_kernel - 1, kk = m->ssm.conv_kernel;
    int per_g = inner / ng;
    float eps = m->rms_eps;
    CUdeviceptr conv_base = 0; uint64_t conv_off = 0;
    if (!binding_find(g->sw, m, ly->ssm_conv, &conv_base, &conv_off))
        return false;
    CUdeviceptr conv_w = conv_base + conv_off;
    // in_proj: attn-normed input (g->xb) -> zxBCdt (g->mamba_proj)
    if (!enc_mv(g, m, ly->ssm_in, g->xb, g->mamba_proj,
                m->n_embd, d_in_proj, 0, tn, xdim, d_in_proj))
        return false;
    CUdeviceptr ring  = g->mamba_conv +
                        model_rec_slot(m, l) * histn * conv_dim * sizeof(float);
    // the layer's SSD state: read from the forward's input half on its first
    // tile (later tiles continue in the half it writes), written to rec_cur
    size_t soff = model_rec_slot(m, l) * nh * hd * ds * sizeof(float);
    CUdeviceptr state = mamba_half(g, m, g->rec_cur) + soff;
    CUdeviceptr state_in = mamba_half(g, m, g->rec_tile0 ? g->rec_prev : g->rec_cur) + soff;
    CUdeviceptr Aw = g->sw->ssm_a[l], dtw = g->sw->ssm_dt[l];
    CUdeviceptr Dw = g->sw->ssm_D[l], cb = g->sw->ssm_conv_b[l];
    CUdeviceptr gn = g->sw->ssm_gnorm[l];
    // a verify round filing its rows (mamba_snap_ready): rows before the
    // last leave their state and conv window in their slots (row t's at
    // slot t * snap_nrec + this layer's ordinal), the last row writes the
    // live half, on the tile kernels or the per-token ones alike
    bool snap = g->snap_on && g->snap_ord && g->snap_ord[l] >= 0;
    size_t sl = (size_t)nh * hd * ds, hl = (size_t)histn * conv_dim;
    CUdeviceptr ssnap = snap ? g->snap_state + (size_t)g->snap_ord[l] * sl * sizeof(float) : 0;
    CUdeviceptr hsnap = snap && hl ? g->snap_hist + (size_t)g->snap_ord[l] * hl * sizeof(float) : 0;
    int sstride = snap ? (int)((size_t)g->snap_nrec * sl) : 0;
    int hstride = snap ? (int)((size_t)g->snap_nrec * hl) : 0;
    if (tn > 1 && recur_seq_admits(g, m)) {
        // conv and scan over the whole tile, one launch each; the gate and
        // norm read only their own token's row, so one launch with a grid
        // row per token keeps each token's bytes
        void *pc[] = { &g->mamba_proj, &g->mamba_xBC, &conv_w, &cb, &ring,
                       &conv_dim, &inner, &d_in_proj, &kk, &histn, &tn, &hsnap, &hstride };
        KPARAMS_CHECK(k_mamba2_conv_seq, pc);
        void *ps[] = { &g->mamba_xBC, &g->mamba_proj, &Aw, &dtw, &Dw, &state_in, &state,
                       &g->mamba_y, &inner, &hd, &ds, &ng, &gsz, &conv_dim,
                       &d_in_proj, &tn, &ssnap, &sstride };
        KPARAMS_CHECK(k_mamba2_ssd_seq, ps);
        if (!launch(g, g->sw->f_mamba_conv_seq, (conv_dim + 255) / 256, 1, 1, 256, pc) ||
            !launch(g, g->sw->f_mamba_ssd_seq, nh, 1, 1, hd, ps))
            return false;
        int t0 = 0;
        void *pg[] = { &g->mamba_proj, &g->mamba_y, &gn, &inner, &ng, &per_g,
                       &eps, &d_in_proj, &t0 };
        KPARAMS_CHECK(k_mamba2_gate_norm, pg);
        if (!launch(g, g->sw->f_mamba_gate_norm, ng, tn, 1, 256, pg))
            return false;
        g_recur_seq_dispatches++;
        return enc_mv(g, m, ly->ssm_out, g->mamba_y, g->xb, inner, m->n_embd,
                      0, tn, inner, xdim);
    }
    for (int t = 0; t < tn; t++) {
        void *pc[] = { &g->mamba_proj, &g->mamba_xBC, &conv_w, &cb, &ring,
                       &conv_dim, &inner, &d_in_proj, &kk, &histn, &t };
        KPARAMS_CHECK(k_mamba2_conv, pc);
        if (!launch(g, g->sw->f_mamba_conv, (conv_dim + 255) / 256, 1, 1,
                    256, pc)) return false;
        // a filed row writes its slot (the window copied after its conv
        // step), and token t > 0 continues from the row token t - 1 wrote
        bool filed = snap && t < tn - 1;
        if (filed && hl &&
            cu.MemcpyDtoDAsync(hsnap + (size_t)t * hstride * sizeof(float), ring,
                               hl * sizeof(float), g->stream) != 0)
            return false;
        CUdeviceptr sin = t == 0 ? state_in :
                          snap ? ssnap + (size_t)(t - 1) * sstride * sizeof(float) : state;
        CUdeviceptr sout = filed ? ssnap + (size_t)t * sstride * sizeof(float) : state;
        void *ps[] = { &g->mamba_xBC, &g->mamba_proj, &Aw, &dtw, &Dw, &sin, &sout,
                       &g->mamba_y, &inner, &hd, &ds, &ng, &gsz, &conv_dim,
                       &d_in_proj, &t };
        KPARAMS_CHECK(k_mamba2_ssd, ps);
        if (!launch(g, g->sw->f_mamba_ssd, nh, 1, 1, hd, ps)) return false;
        void *pg[] = { &g->mamba_proj, &g->mamba_y, &gn, &inner, &ng, &per_g,
                       &eps, &d_in_proj, &t };
        KPARAMS_CHECK(k_mamba2_gate_norm, pg);
        if (!launch(g, g->sw->f_mamba_gate_norm, ng, 1, 1, 256, pg))
            return false;
    }
    // out_proj: y (g->mamba_y, stride inner) -> g->xb (stride xdim)
    return enc_mv(g, m, ly->ssm_out, g->mamba_y, g->xb, inner, m->n_embd,
                  0, tn, inner, xdim);
}

// ---- qwen4exp hyper-connections on the device (twins of model.c hc_mix /
// hc_combine; the same ops in the same order, the reductions per stream)

// Test-only check of the actual branch buffers before the activation changes
// the down values. The separate inject output uses its own scratch.
static bool hc_check_pair(gpu_t *g, model_t *m, gguf_tensor *down, gguf_tensor *inject,
                          int hcd, int lr, int hc) {
    size_t low_bytes = (size_t)lr * sizeof(float), inj_bytes = (size_t)hc * sizeof(float);
    size_t bytes = low_bytes + inj_bytes;
    uint8_t *packed = malloc(bytes), *separate = malloc(bytes);
    bool ok = packed && separate &&
              cu.StreamSynchronize(g->stream) == 0 &&
              cu.MemcpyDtoH(packed, g->hc_lo, bytes) == 0 &&
              enc_mv(g, m, down, g->hc_xn, g->hc_lo, hcd, lr, 0, 1, hcd, lr) &&
              enc_mv(g, m, inject, g->hc_xn, g->hc_inject, hcd, hc, 0, 1, hcd, hc) &&
              cu.StreamSynchronize(g->stream) == 0 &&
              cu.MemcpyDtoH(separate, g->hc_lo, low_bytes) == 0 &&
              cu.MemcpyDtoH(separate + low_bytes, g->hc_inject, inj_bytes) == 0 &&
              memcmp(packed, separate, bytes) == 0;
    free(packed);
    free(separate);
    if (!ok) gpu_first_error("Qwen4 HC pair test: could not verify identical down and inject bytes");
    g->hc_checked = ok;
    return ok;
}

// mixed (n_embd, stride ys) = mean_c xn_c * sigmoid(W_up silu(W_down xn / hc));
// hc_mix_inject names the inject logits for hc_combine.
static bool gpu_hc_mix(gpu_t *g, model_t *m, CUdeviceptr w_norm,
                       gguf_tensor *w_down, gguf_tensor *w_up, gguf_tensor *w_inject,
                       CUdeviceptr x_hc_rows, CUdeviceptr y, int ys, int tn) {
    int E = m->n_embd, hc = m->hc_count, hcd = hc * E, lr = m->hc_low_rank;
    float eps = m->rms_eps;
    int xs = hcd;
    void *pn[] = { &x_hc_rows, &g->hc_xn, &w_norm, &E, &hc, &eps, &xs, &xs };
    KPARAMS_CHECK(k_rmsnorm_grouped, pn);
    if (!launch(g, g->sw->f_rmsnorm_grouped, hc, tn, 1, 256, pn)) return false;
    // Q8_0's GEMV uses four independent output rows per block. The fused
    // views can therefore use one GEMV with the existing row reduction.
    // For one column the inject output fits past the live rows of hc_lo.
    bool paired = false;
    g->hc_mix_inject = g->hc_inject;
    if (g->hc_pair && tn == 1 && w_inject && w_down->type == T_Q8_0 &&
        w_inject->type == T_Q8_0 && w_down->scale == 1.0f && w_inject->scale == 1.0f &&
        (size_t)g->win * lr >= (size_t)lr + hc &&
        (const uint8_t *)w_down->data + w_down->nbytes == w_inject->data) {
        gguf_tensor both = *w_down;
        both.nbytes += w_inject->nbytes;
        both.ne[1] += hc;
        CUdeviceptr weights;
        uint64_t off;
        // Separate device bindings stay on the separate projections.
        if (binding_find(g->sw, m, &both, &weights, &off)) {
            if (!enc_mv(g, m, &both, g->hc_xn, g->hc_lo, hcd, lr + hc, 0, 1, hcd, lr + hc))
                return false;
            paired = true;
            g->hc_mix_inject = g->hc_lo + (size_t)lr * sizeof(float);
            if (g->hc_check) {
                g->hc_pair_count++;
                if (!g->hc_checked && !hc_check_pair(g, m, w_down, w_inject, hcd, lr, hc))
                    return false;
            }
        }
    }
    if (!paired && !enc_mv(g, m, w_down, g->hc_xn, g->hc_lo, hcd, lr, 0, tn, hcd, lr))
        return false;
    {
        float inv_hc = 1.0f / (float)hc;
        int n = lr;
        void *ps[] = { &g->hc_lo, &inv_hc, &n, &n };
        KPARAMS_CHECK(k_silu_scale, ps);
        if (!launch(g, g->sw->f_silu_scale, (lr + 255) / 256, tn, 1, 256, ps)) return false;
    }
    if (!enc_mv(g, m, w_up, g->hc_lo, g->hc_gate, lr, hcd, 0, tn, lr, hcd)) return false;
    {
        void *pm[] = { &g->hc_xn, &g->hc_gate, &y, &E, &hc, &xs, &ys };
        KPARAMS_CHECK(k_hc_gate_mean, pm);
        if (!launch(g, g->sw->f_hc_gate_mean, (E + 255) / 256, tn, 1, 256, pm)) return false;
    }
    if (w_inject && !paired &&
        !enc_mv(g, m, w_inject, g->hc_xn, g->hc_inject, hcd, hc, 0, tn, hcd, hc)) return false;
    return true;
}

static bool gpu_hc_combine(gpu_t *g, model_t *m, CUdeviceptr block_out, int os, int tn) {
    int E = m->n_embd, hc = m->hc_count, hcd = hc * E;
    void *pc[] = { &g->x_hc, &block_out, &g->hc_mix_inject, &E, &hc, &hcd, &os };
    KPARAMS_CHECK(k_hc_combine, pc);
    return launch(g, g->sw->f_hc_combine, (E + 255) / 256, tn, 1, 256, pc);
}

// Q, through the DeltaNet split on qwen35 (Q and the output gate share one
// projection), else with its adapter delta and the output gate.
static bool tile_q(gpu_t *g, model_t *m, layer_t *ly, int l, int tn,
                   int n_embd, int xdim, int hd, int q_dim) {
    bool ok = true;
    if (m->qwen35) {
        // Q and the output gate share the projection, interleaved per head;
        // the adapter spans the whole output (attn_q's rows), before the split
        ok = ok && enc_mv(g, m, ly->wq, g->xb, g->q35_mix,
                          n_embd, 2 * q_dim, g->sw->bq[l], tn, xdim,
                          2 * q_dim)
                && enc_lora(g, l, LW_Q, g->xb, g->q35_mix, n_embd, 2 * q_dim,
                            tn, xdim, 2 * q_dim);
        int heads = m->n_head, packed_stride = 2 * q_dim, q_stride = q_dim;
        void *ps[] = { &g->q35_mix, &g->q, &g->q35_gate, &heads, &hd,
                       &packed_stride, &q_stride };
        KPARAMS_CHECK(k_q35_split_q, ps);
        ok = ok && launch(g, g->sw->f_q35_split, (q_dim + 255) / 256,
                          tn, 1, 256, ps);
    } else {
        ok = ok && enc_mv(g, m, ly->wq, g->xb, g->q, n_embd, q_dim,
                          g->sw->bq[l], tn, xdim, q_dim)
                && enc_lora(g, l, LW_Q, g->xb, g->q, n_embd, q_dim,
                            tn, xdim, q_dim);
        // the output gate projects the same normed input as Q, and xb is
        // overwritten by wo below, so this must run before attention
        // spark2_5's gate projects to one value per head, not per output
        if (m->attn_out_gate && ly->wq_gate)
            ok = ok && enc_mv_same_x(g, m, ly->wq_gate, g->xb, g->q35_gate,
                                     n_embd, m->attn_gate_heads ? m->n_head : q_dim,
                                     0, tn, xdim, q_dim);
    }
    return ok;
}

// Zero a device buffer in stream order (capturable), or synchronously where
// the driver has no cuMemsetD8Async (see v_from_k_capturable).
static bool enc_zero(gpu_t *g, CUdeviceptr p, size_t bytes) {
    if (cu.MemsetD8Async && g->stream) return cu.MemsetD8Async(p, 0, bytes, g->stream) == 0;
    return cu.MemsetD8(p, 0, bytes) == 0;
}

// K and V with their adapter deltas; gemma4 global layers copy K as V.
static bool tile_kv_proj(gpu_t *g, model_t *m, layer_t *ly, int l, int tn,
                         int n_embd, int xdim, int kv_dim) {
    bool ok = true;
    // xb is Q's input (tile_q, just before): K and V reuse its staging
    ok = ok && enc_mv_same_x(g, m, ly->wk, g->xb, g->kt, n_embd, kv_dim, g->sw->bk[l], tn, xdim, kv_dim)
            && enc_lora(g, l, LW_K, g->xb, g->kt, n_embd, kv_dim, tn, xdim, kv_dim);
    if (ly->wv) {
        ok = ok && enc_mv_same_x(g, m, ly->wv, g->xb, g->vt, n_embd, kv_dim, g->sw->bv[l], tn, xdim, kv_dim)
                && enc_lora(g, l, LW_V, g->xb, g->vt, n_embd, kv_dim, tn, xdim, kv_dim);
    } else {
        // gemma4 global layers have no V projection: V is the raw K
        // (zero + add = device-side copy with the kernels we have)
        ok = ok && enc_zero(g, g->vt, sizeof(float) * (size_t)tn * kv_dim);
        ok = ok && enc_add(g, g->vt, g->kt, kv_dim, tn, kv_dim, kv_dim);
    }
    return ok;
}

// deepseek2's Q, K and V for every column in the naive multi-head latent
// attention (R4.4.5 c1), the device twin of model.c's mla_project: Q in the
// publisher's per-head order into kt, then as [pe | nope] into q; the latent
// and the shared rope key from attn_kv_a_mqa, the latent normed, kv_b's
// per-head [k_nope | v]; then K [k_pe | k_nope] into kt and V [v | 0] into
// vt. Here kv_dim == q_dim (every head owns its K). The q-lora form and the
// absorbed form are refused at admission (cuda_admit, model.c).
static bool tile_mla_project(gpu_t *g, model_t *m, layer_t *ly, int l, int tn,
                             int n_embd, int xdim) {
    int H = m->n_head, hd = model_head_dim(m, l), rd = m->rope_dim, r = m->mla_kv_lora;
    int vd = m->mla_v_dim, kvb = H * (hd - rd + vd);
    int q_dim = model_q_dim(m, l), kv_dim = model_kv_dim(m, l);
    CUdeviceptr kva = g->mla_buf;
    CUdeviceptr lat = kva + sizeof(float) * (size_t)g->win * (size_t)(r + rd);
    CUdeviceptr kvo = lat + sizeof(float) * (size_t)g->win * (size_t)r;
    if (ly->wq_a) return false;
    if (m->mla_absorb) {
        // the absorbed form (R4.4.5 c2): the raw Q [heads x key_length] into
        // the scratch (kvo's place), then per head [q_pe | k_b^T q_nope] into
        // q (hd = rope + kv_lora wide); one KV head [k_pe | latent] into kt
        // and vt (kv_dim = hd)
        int qk = m->mla_qk, kvw = qk - rd + vd, qr_w = H * qk;
        bool ok = enc_mv(g, m, ly->wq, g->xb, kvo, n_embd, qr_w, 0, tn, xdim, qr_w)
               && enc_mv_same_x(g, m, ly->wkv_a, g->xb, kva, n_embd, r + rd, 0, tn, xdim, r + rd)
               && enc_rmsnorm(g, kva, lat, g->sw->mla_kvn[l], r, m->rms_eps, tn, r + rd, r);
        void *pq[] = { &kvo, &g->sw->mla_kvb[l], &g->q, &H, &qk, &rd, &r, &kvw, &q_dim };
        KPARAMS_CHECK(k_mla_q_absorb, pq);
        ok = ok && launch(g, g->sw->f_mla_q_absorb, (unsigned)((hd + 255) / 256), H, tn, 256, pq);
        void *pk[] = { &kva, &lat, &g->kt, &g->vt, &r, &rd, &kv_dim };
        KPARAMS_CHECK(k_mla_kv_absorb, pk);
        ok = ok && launch(g, g->sw->f_mla_kv_absorb, (unsigned)((hd + 255) / 256), tn, 1, 256, pk);
        return ok;
    }
    if (kv_dim != q_dim) return false;
    bool ok = enc_mv(g, m, ly->wq, g->xb, g->kt, n_embd, q_dim, 0, tn, xdim, kv_dim)
           && enc_mv_same_x(g, m, ly->wkv_a, g->xb, kva, n_embd, r + rd, 0, tn, xdim, r + rd)
           && enc_rmsnorm(g, kva, lat, g->sw->mla_kvn[l], r, m->rms_eps, tn, r + rd, r)
           && enc_mv(g, m, ly->wkv_b, lat, kvo, r, kvb, 0, tn, r, kvb);
    unsigned gx = (unsigned)((H * hd + 255) / 256);
    void *pq[] = { &g->kt, &g->q, &H, &hd, &rd, &q_dim };
    KPARAMS_CHECK(k_mla_q, pq);
    ok = ok && launch(g, g->sw->f_mla_q, gx, tn, 1, 256, pq);
    void *pk[] = { &kva, &kvo, &g->kt, &g->vt, &H, &hd, &rd, &r, &vd, &kv_dim };
    KPARAMS_CHECK(k_mla_kv, pk);
    ok = ok && launch(g, g->sw->f_mla_kv, gx, tn, 1, 256, pk);
    return ok;
}

// The V and K norms, K's rotation, and the store into the cache.
static bool tile_kv_store(gpu_t *g, model_t *m, int l, int tn, int pos, int hd,
                          int n_kv, int kv_dim) {
    bool ok = true;
    if (m->v_rmsnorm)
        // weightless per-head RMS norm on V (pre-K-norm values)
        ok = ok && enc_qknorm(g, m, g->vt, g->sw->ones, n_kv, hd, tn, kv_dim);
    if (g->sw->kn[l]) ok = ok && enc_qk_norm(g, m, g->kt, g->sw->kn[l], n_kv, hd, kv_dim, tn, kv_dim);
    if (model_layer_ropes(m, l))
        ok = ok && enc_rope(g, m, g->kt, n_kv, tn, kv_dim, l);

    {
        int q8 = model_kv_kind_k(m), vq8 = model_kv_kind_v(m);   // cache KINDS
        int ku = kv_store_units(q8, kv_dim), vu = kv_store_units(vq8, kv_dim);
        int units = ku > vu ? ku : vu;
        CUdeviceptr *vsrc = model_kv_v_shared(m) ? &g->kt : &g->vt;
        // The optional KV tap is allocated for trunk layers only.
        CUdeviceptr tap = l < m->n_layer ? g->tapdev : 0;
        if (dev_kv_paged(g, m, l)) {
            // Invalidate before the host store, including an overwrite that
            // fails after writing only one of K/V.
            qsa_delta_invalidate_layer(g, m, l, pos, tn);
            // R22.16 PR 4: quantize through the same k_store_kv into the tiny
            // per-tile staging buffer, then copy the bit-identical rows directly
            // into canonical host m->kcache / m->vcache.
            uint64_t l_off = 0, v_off = 0;
            int kring = 0;
            int tst = tap ? m->kv_tap->stride : 0;
            int tnp = tap ? (m->kv_tap->n_pos > pos ? m->kv_tap->n_pos - pos : 0) : 0;
            uint64_t tbase = tap
                           ? ((uint64_t)l * (uint64_t)m->kv_tap->n_pos + (uint64_t)pos) * 2u * (uint64_t)tst
                           : 0;
            void *ps[] = { &g->kt, vsrc, &g->qsa_kv_new_k, &g->qsa_kv_new_v, &kv_dim, &l_off,
                           &g->qsa_pos0, &q8, &kring, &v_off, &vq8, &tap, &tnp, &tst, &tbase };
            KPARAMS_CHECK(k_store_kv, ps);
            ok = ok && launch(g, g->sw->f_store, (units + 63) / 64, tn, 1, 64, ps);
            if (ok && g->stream && cu.StreamSynchronize(g->stream) != 0) ok = false;
            if (ok) {
                size_t krow = model_k_row_bytes(m, l), vrow = model_v_row_bytes_own(m, l);
                size_t hkoff = model_k_byte_off(m, l) + (size_t)pos * krow;
                size_t hvoff = model_v_byte_off(m, l) + (size_t)pos * vrow;
                if (cu.MemcpyDtoH((uint8_t *)m->kcache + hkoff, g->qsa_kv_new_k, (size_t)tn * krow) != 0 ||
                    (vrow > 0 && cu.MemcpyDtoH((uint8_t *)m->vcache + hvoff, g->qsa_kv_new_v, (size_t)tn * vrow) != 0))
                    ok = false;
            }
        } else {
            // cache rows for consecutive positions are contiguous, so the
            // kernel indexes both source column and destination row by grid.y
            uint64_t l_off = dev_k_byte_off(g, m, l), v_off = dev_v_byte_off(g, m, l);
            int kring = model_kv_is_ring(m, l) ? m->kv_ring : 0;
            // R6.161.1: the tap (a test seam, off unless a harness set it)
            int tnp = tap ? m->kv_tap->n_pos : 0, tst = tap ? m->kv_tap->stride : 0;
            uint64_t tbase = tap ? (uint64_t)l * (uint64_t)tnp * 2u * (uint64_t)tst : 0;
            void *ps[] = { &g->kt, vsrc, &g->kc, &g->vc, &kv_dim, &l_off,
                           &g->pos_dev, &q8, &kring, &v_off, &vq8, &tap, &tnp, &tst, &tbase };
            KPARAMS_CHECK(k_store_kv, ps);
            ok = ok && launch(g, g->sw->f_store, (units + 63) / 64, tn, 1, 64, ps);
        }
    }
    return ok;
}

// RUNNER_CUDA_ATTN_TILE: the tiled prefill attention (k_attn_tile*), on by
// default since its float32-reference rows were never further from the
// reference than k_attn's; 0 keeps k_attn. A tolerance route: recorded as
// attn-tile, and --gpu-route reference runs k_attn. Head widths 257 to 512
// (gemma-4's global layers) take k_attn_tile8.

static bool attn_tile_on(void) {
    if (route_pinned(GR_ATTN_TILE) >= 0) return route_pinned(GR_ATTN_TILE);
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_ATTN_TILE");
        on = !(e && *e && strcmp(e, "0") == 0);
    }
    return on == 1;
}

// The tiled prefill attention over a whole tile of tn query columns, or
// false (nothing launched) when it does not apply: switch off, kernel
// absent from the PTX, a head width past 512, an odd head width, or a GQA
// ratio that does not divide. Its launch shape and shared footprint are
// k_attn_tile's (see kernels.cu): 32 query rows of 32-key tiles at head_dim
// <= 128, 16 of 16 at <= 256, 8 of 8 at <= 512, the rows a block's heads
// times its strip of tokens.
static bool tile_attn_tiled(gpu_t *g, model_t *m, int tn, int hd, int n_kv,
                            const attn_args *aa, CUdeviceptr sinks, bool *ok) {
    if (!attn_tile_on() || hd % 2 || n_kv < 1 || m->n_head % n_kv) return false;
    int R = hd <= 128 ? 32 : hd <= 256 ? 16 : hd <= 512 ? 8 : 0;
    CUfunction f = R == 32 ? g->sw->f_attn_tile32 : R == 16 ? g->sw->f_attn_tile16 :
                   R == 8 ? g->sw->f_attn_tile8 : NULL;
    if (!f) return false;
    int G = m->n_head / n_kv;
    int hb = G < R ? G : R, qs = R / hb, ngh = (G + hb - 1) / hb;
    int kw = (int)kv_bytes_of_kind(model_kv_kind_k(m), (size_t)hd);
    int vw = (int)kv_bytes_of_kind(model_kv_kind_v(m), (size_t)hd);
    kw = ((kw + 3) / 4) | 1;
    vw = ((vw + 3) / 4) | 1;
    unsigned smem = (unsigned)sizeof(float) *
                    (unsigned)(R * (hd + 1) + R * (kw > vw ? kw : vw) + R * R + 2 * R);
    if (smem > 48 * 1024) return false;
    attn_args a = *aa;
    void *pa[] = { &g->q, &g->kc, &g->vc, &g->xb2, &a, &g->pos_dev, &sinks,
                   &tn, &hb, &qs };
    *ok = launch_smem(g, f, (unsigned)(n_kv * ngh), (unsigned)((tn + qs - 1) / qs), 1,
                      256, smem, pa);
    if (*ok) g_attn_tiled_dispatches++;
    return true;
}

// RUNNER_CUDA_ATTN_TC: the tensor-core prefill attention (k_attn_tc) for fp16
// caches, ahead of the tiled kernel; it carries Q and P in two halves, which
// reads the same as k_attn where single halves read further from the reference.
// On by default for the families whose long-context float32-reference rows
// passed against attn-tile (about 3x the tile's prefill at 8K). gpt-oss
// failed its row and windowed files have none, so they keep the tile; 1 / 0
// force it on / off everywhere. Rows: docs/tc-promotion-evidence.md.
static bool attn_tc_family(const model_t *m) {
    static const char *const fam[] = { "llama", "qwen2", "qwen3", "qwen3moe", "granite", "phi3" };
    if (!m || m->swa_window > 0) return false;
    for (size_t i = 0; i < sizeof fam / sizeof *fam; i++)
        if (strcmp(m->arch, fam[i]) == 0) return true;
    return false;
}
static bool attn_tc_on(const model_t *m) {
    if (route_pinned(GR_ATTN_TC) >= 0) return route_pinned(GR_ATTN_TC);
    static _Atomic int on = -1;   // -1 unread, 2 unset (the family default)
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_ATTN_TC");
        on = !e || !*e ? 2 : strcmp(e, "0") != 0;
    }
    return on == 2 ? attn_tc_family(m) : on == 1;
}
static _Atomic unsigned long g_attn_tc_dispatches;
unsigned long gpu_attn_tc_dispatches(void) { return g_attn_tc_dispatches; }

// The tensor-core prefill attention over a whole tile, or false when it does
// not apply: switch off, kernel absent, a quantized K or V cache, or a head
// width that is not a multiple of 16 up to 128. 64 query rows a block.
static bool tile_attn_tc(gpu_t *g, model_t *m, int tn, int hd, int n_kv,
                         const attn_args *aa, CUdeviceptr sinks, bool *ok) {
    if (!attn_tc_on(m) ||
        !g->sw->f_attn_tc || model_kv_kind_k(m) || model_kv_kind_v(m) ||
        hd % 16 || hd > 128 || n_kv < 1 || m->n_head % n_kv)
        return false;
    int G = m->n_head / n_kv, R = 64;
    int hb = G < R ? G : R, qs = R / hb, ngh = (G + hb - 1) / hb;
    attn_args a = *aa;
    void *pa[] = { &g->q, &g->kc, &g->vc, &g->xb2, &a, &g->pos_dev, &sinks,
                   &tn, &hb, &qs };
    KPARAMS_CHECK(k_attn_tc, pa);
    *ok = launch_smem(g, g->sw->f_attn_tc, (unsigned)(n_kv * ngh), (unsigned)((tn + qs - 1) / qs),
                      1, 128, AQ_SMEM, pa);
    if (*ok) { g_attn_tc_dispatches++; g_attn_tiled_dispatches++; }
    return true;
}

// RUNNER_CUDA_ATTN_TC_WIDE: the tensor-core prefill attention for head widths
// 256 to 512 (k_attn_tcw), where k_attn_tc does not reach. On by default for
// gemma-4's E-series (its 512-wide global layers), qwen35 at head width 256,
// and deepseek2's absorbed row through k_attn_tcw_mla; 0 keeps the tile
// there, 1 forces it on every model it admits.
// The absorbed MLA row k_attn_tcw_mla takes, as the column its latent starts
// at, or -1: one table (V is the K row, model_kv_v_shared), a rope slice of
// whole 8-wide groups, quarters of the row that are whole k16 steps, and a
// latent of whole 128-wide quarters up to 512, within AW_SMEM(576).
static int tcw_mla_vlo(const model_t *m, int hd) {
    int rd = m->rope_dim, dv = hd - rd;
    if (!model_kv_v_shared(m) || rd < 8 || rd % 8 || hd > 576) return -1;
    return (hd / 4) % 16 == 0 && dv % 128 == 0 && dv <= 512 ? rd : -1;
}

static bool attn_tcw_family(const model_t *m) {
    if (!m) return false;
    if (strcmp(m->arch, "gemma4") == 0) return m->n_embd_ple > 0;
    if (m->deepseek2) return tcw_mla_vlo(m, model_head_dim(m, 0)) >= 0;
    return strcmp(m->arch, "qwen35") == 0 && m->head_dim == 256;
}
static bool attn_tcw_on(const model_t *m) {
    static _Atomic int on = -1;   // -1 unread, 2 unset (the family default)
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_ATTN_TC_WIDE");
        on = !e || !*e ? 2 : strcmp(e, "0") != 0;
    }
    return on == 2 ? attn_tcw_family(m) : on == 1;
}
static _Atomic unsigned long g_attn_tcw_dispatches;
unsigned long gpu_attn_tcw_dispatches(void) { return g_attn_tcw_dispatches; }
static _Atomic unsigned long g_attn_tcw_mla_dispatches;
unsigned long gpu_attn_tcw_mla_dispatches(void) { return g_attn_tcw_mla_dispatches; }

// The wide-head tensor-core prefill attention over a whole tile, or false
// when it does not apply: switch off, kernel absent, a quantized K or V
// cache, sinks, or a head width that is not 256, 384 or 512 (whole 32-wide
// quarters a warp) and not an absorbed MLA row k_attn_tcw_mla takes. 16
// query rows a block.
static bool tile_attn_tcw(gpu_t *g, model_t *m, int tn, int hd, int n_kv,
                          const attn_args *aa, CUdeviceptr sinks, bool *ok) {
    if (!attn_tcw_on(m) || model_kv_kind_k(m) || model_kv_kind_v(m) || sinks ||
        n_kv < 1 || m->n_head % n_kv)
        return false;
    int vlo = g->sw->f_attn_tcw_mla ? tcw_mla_vlo(m, hd) : -1;
    if (vlo < 0 && (!g->sw->f_attn_tcw || hd % 128 || hd < 256 || hd > 512))
        return false;
    int G = m->n_head / n_kv, R = 16;
    int hb = G < R ? G : R, qs = R / hb, ngh = (G + hb - 1) / hb;
    attn_args a = *aa;
    void *pa[] = { &g->q, &g->kc, &g->vc, &g->xb2, &a, &g->pos_dev, &sinks,
                   &tn, &hb, &qs, &vlo };
    KPARAMS_CHECK_AT_LEAST(k_attn_tcw, pa);
    KPARAMS_CHECK(k_attn_tcw_mla, pa);
    *ok = launch_smem(g, vlo >= 0 ? g->sw->f_attn_tcw_mla : g->sw->f_attn_tcw,
                      (unsigned)(n_kv * ngh), (unsigned)((tn + qs - 1) / qs),
                      1, 128, AW_SMEM(hd), pa);
    if (*ok) {
        g_attn_tcw_dispatches++; g_attn_tiled_dispatches++;
        if (vlo >= 0) g_attn_tcw_mla_dispatches++;
    }
    return true;
}

// RUNNER_CUDA_ATTN_DEC: the grouped decode attention (k_attn_dec_gqa, one
// block per KV head and slice serving its query heads), on by default since
// its float32-reference rows matched k_attn_dec's (the same three models);
// 0 keeps k_attn_dec. Recorded as attn-dec.
static bool attn_dec_on(void) {
    if (route_pinned(GR_ATTN_DEC) >= 0) return route_pinned(GR_ATTN_DEC);
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_CUDA_ATTN_DEC");
        on = !(e && *e && strcmp(e, "0") == 0);
    }
    return on == 1;
}
static _Atomic unsigned long g_attn_dec_gqa_dispatches;
unsigned long gpu_attn_dec_gqa_dispatches(void) { return g_attn_dec_gqa_dispatches; }

// The arithmetic routes in force (gpu.h): what a record states and --verify
// checks after it has pinned them. With an instance, sm80 counts only when
// its compute_80 module actually loaded (a device under 8.0 runs TC2's
// compute_75 kernels whatever was asked).
int gpu_route_active(const model_t *m) {
    const gpu_t *g = m ? m->gpu : NULL;
    // TC2 as this instance runs it: auto counts only where the compute_80
    // kernels loaded (there it is the TC route's arithmetic, recorded so a
    // replay elsewhere does not substitute the compute_75 rounding)
    int mode = tc2_mode();
    bool loaded80 = g && g->sw && g->sw->mod80;
    bool tc2 = mode == TC2_FORCED || (mode == TC2_AUTO && loaded80);
    bool sm80 = tc2 && gpu_sm80_on() && (!g || loaded80);
    // moe-tc counts only for its families (elsewhere the TC route's own
    // bits record it), where the TC route is on for the family (tc_on);
    // moe-grouped wherever the instance took the grouped prefill (or,
    // without one, where it would): by default only its family, but a pin
    // or RUNNER_MOE_GROUPED=1 admits any MoE model whose expert types it
    // takes, and a record that left it out replayed another path
    bool mtc = moe_tc_family(m) && tc_on(m, T_Q4_K);
    // moe-limb where the instance took it (or, without one, would); it
    // replaces the grouped prefill on such an instance
    bool mlb = g ? g->moe_limb_ok : moe_limb_wanted(m);
    bool mgr = !mlb && (g ? g->moe_grouped_ok : moe_grouped_eligible(m));
    return (tc2 ? GR_TC2 : 0) | (sm80 ? GR_SM80 : 0) |
           (attn_tile_on() ? GR_ATTN_TILE : 0) | (attn_dec_on() ? GR_ATTN_DEC : 0) |
           (attn_tc_on(m) ? GR_ATTN_TC : 0) | (mtc ? GR_MOE_TC : 0) | (mgr ? GR_MOE_GROUPED : 0) |
           (mlb ? GR_MOE_LIMB : 0);
}

// The dynamic shared memory k_attn_dec_gqa needs for a layer's geometry, or
// 0 when the grouped decode attention does not apply there (off, or a shape
// it does not take: k_attn_dec then). One answer for the solo decode and the
// microbatch (fwd_batch), so a layer runs the same kernel arithmetic in both.
static unsigned attn_dec_gqa_smem(const model_t *m, int hd, int n_kv) {
    enum { TK = 32, GMAX = 8 };
    if (!attn_dec_on() || hd % 2 || hd > 256 || n_kv < 1 || m->n_head % n_kv ||
        m->n_head / n_kv > GMAX)
        return 0;
    int kw = (int)kv_bytes_of_kind(model_kv_kind_k(m), (size_t)hd);
    int vw = (int)kv_bytes_of_kind(model_kv_kind_v(m), (size_t)hd);
    kw = ((kw + 3) / 4) | 1;
    vw = ((vw + 3) / 4) | 1;
    unsigned smem = (unsigned)sizeof(float) *
                    (unsigned)(GMAX * (hd + 4) + 2 * TK * (kw > vw ? kw : vw) + GMAX * TK + GMAX);
    // the 48 KB a launch gets without opting in: f16 at head_dim 256 needs
    // 42,400 B; f32 rows (--kv f32) fit up to head_dim 164 and past it take
    // k_attn_dec
    return smem <= 48 * 1024 ? smem : 0;
}

// The grouped decode attention for the single query column, or false
// (nothing launched) when it does not apply. 32 fixed slices, so the grid
// and the graph that captures it do not depend on the position.
static bool tile_attn_dec_gqa(gpu_t *g, model_t *m, int hd, int n_kv,
                              const attn_args *aa, CUdeviceptr sinks, bool *ok) {
    enum { SPLITS = 32 };
    unsigned smem = attn_dec_gqa_smem(m, hd, n_kv);
    if (!smem || !g->sw->f_attn_dec_gqa || !g->sw->f_attn_merge32) return false;
    attn_args a = *aa;
    void *pd[] = { &g->q, &g->kc, &g->vc, &g->attn_part, &a, &g->pos_dev };
    KPARAMS_CHECK(k_attn_dec_gqa, pd);
    void *pm[] = { &g->xb2, &g->attn_part, &a, &g->pos_dev, &sinks };
    KPARAMS_CHECK(k_attn_merge32, pm);
    *ok = launch_smem(g, g->sw->f_attn_dec_gqa, (unsigned)n_kv, SPLITS, 1, 256, smem, pd) &&
          launch(g, g->sw->f_attn_merge32, (unsigned)m->n_head, 1, 1, 128, pm);
    if (*ok) g_attn_dec_gqa_dispatches++;
    return true;
}

// The absorbed MLA decode (k_attn_dec_mla, R3.31): its dynamic shared memory
// for a layer's geometry, or 0 when it does not apply (decode attention off,
// the kernel absent from the PTX, not the shared one-table layout, or a shape
// it does not take: k_attn_dec then). One answer for the solo decode and the
// verify rows, so a row runs its solo arithmetic. MD_* (above) mirror
// kernels.cu.
static unsigned attn_dec_mla_smem(const gpu_t *g, const model_t *m, int hd, int n_kv) {
    if (!attn_dec_on() || !g->sw->f_attn_dec_mla || !g->sw->f_attn_merge32 ||
        !model_kv_v_shared(m) || n_kv < 1 || m->n_head % n_kv)
        return 0;
    int G = m->n_head / n_kv, vlo = m->rope_dim;
    if (G > MD_GMAX || hd > 640 || hd % 2 || vlo % 2 || vlo < 0 || vlo >= hd ||
        G * (hd - vlo) / 2 > MD_NJ * MD_THREADS)
        return 0;
    int kb = (int)kv_bytes_of_kind(model_kv_kind_k(m), (size_t)hd);
    int bws = ((kb + 3) / 4) | 1;
    unsigned smem = (unsigned)sizeof(float) *
                    (unsigned)(MD_GMAX * (hd + 4) + MD_TK * bws + MD_GMAX * MD_TK + MD_GMAX);
    // MD_SMEM_MAX is what the kernel opted into, sized for f16 rows up to 640
    // wide; f32 rows (--kv f32) past it take k_attn_dec
    return smem <= MD_SMEM_MAX ? smem : 0;
}
static _Atomic unsigned long g_attn_dec_mla_dispatches;
unsigned long gpu_attn_dec_mla_dispatches(void) { return g_attn_dec_mla_dispatches; }

// The absorbed MLA decode for the single query column, or false (nothing
// launched) when it does not apply; its partials are k_attn_dec_gqa's, merged
// by k_attn_merge32
static bool tile_attn_dec_mla(gpu_t *g, model_t *m, int hd, int n_kv,
                              const attn_args *aa, CUdeviceptr sinks, bool *ok) {
    unsigned smem = attn_dec_mla_smem(g, m, hd, n_kv);
    if (!smem) return false;
    attn_args a = *aa;
    int vlo = m->rope_dim;
    void *pd[] = { &g->q, &g->kc, &g->attn_part, &a, &g->pos_dev, &vlo };
    KPARAMS_CHECK(k_attn_dec_mla, pd);
    void *pm[] = { &g->xb2, &g->attn_part, &a, &g->pos_dev, &sinks };
    KPARAMS_CHECK(k_attn_merge32, pm);
    *ok = launch_smem(g, g->sw->f_attn_dec_mla, (unsigned)n_kv, 32, 1, MD_THREADS, smem, pd) &&
          launch(g, g->sw->f_attn_merge32, (unsigned)m->n_head, 1, 1, 128, pm);
    if (*ok) g_attn_dec_mla_dispatches++;
    return true;
}

// Which decode attention a microbatch column runs on a layer: the twin of
// what tile_attn runs for the same column alone. 1: k_attn_dec_gqa_seq (the
// solo decode takes k_attn_dec_gqa there), 0: k_attn_dec_seq (k_attn_dec),
// -1: the solo kernel has no twin in this module, and the layer cannot batch.
// The partials of a column sit at its own offset in attn_part, which the
// grouped split count fills fastest: see the assertion beside it.
_Static_assert(MODEL_BATCH_MAX * 32 <= MVB * ATTN_SPLITS,
               "attn_part holds a full microbatch of grouped decode partials");
static int batch_attn_gqa(const gpu_t *g, const model_t *m, int hd, int n_kv) {
    if (!attn_dec_gqa_smem(m, hd, n_kv) || !g->sw->f_attn_dec_gqa || !g->sw->f_attn_merge32)
        return 0;
    return g->sw->f_attn_dec_gqa_seq && g->sw->f_attn_merge32_seq ? 1 : -1;
}

static _Atomic unsigned long g_exact_verify_tiles;
unsigned long gpu_exact_verify_tiles(void) { return g_exact_verify_tiles; }

// A verify round's attention (exact_rows): every row through the decode
// attention a solo step at its position runs (the grouped kernel where
// tile_attn_dec_gqa takes the layer, else k_attn_dec), as that kernel's
// multi-column twin over the rows' own positions and the one cache
// (vcol_*). Each layer stored all the tile's rows before any row attends,
// and a row reads only up to its own position, so it sees exactly the rows
// its solo step would. Sixteen rows a launch: the grouped partials of
// sixteen fill attn_part.
static bool tile_attn_rows(gpu_t *g, model_t *m, int tn, int hd, int n_kv,
                           const attn_args *aa, CUdeviceptr sinks) {
    int gq = batch_attn_gqa(g, m, hd, n_kv);
    if (gq < 0 || !g->sw->f_attn_dec_seq) {
        gpu_first_error("the decode attention has no multi-row twin in this "
                        "module; refusing the exact verify tile");
        return false;
    }
    attn_args a = *aa;
    bool ok = true;
    unsigned mla = attn_dec_mla_smem(g, m, hd, n_kv);
    if (mla && !g->sw->f_attn_dec_mla_seq) {
        gpu_first_error("the absorbed MLA decode has no multi-row twin in this "
                        "module; refusing the exact verify tile");
        return false;
    }
    int vlo = m->rope_dim;
    for (int c0 = 0; c0 < tn && ok; c0 += 16) {
        unsigned cn = (unsigned)(tn - c0 < 16 ? tn - c0 : 16);
        CUdeviceptr q   = g->q + (size_t)c0 * a.qs * sizeof(float);
        CUdeviceptr out = g->xb2 + (size_t)c0 * a.os * sizeof(float);
        CUdeviceptr pos = g->vcol_pos + (size_t)c0 * sizeof(int);
        CUdeviceptr kcp = g->vcol_kcp + (size_t)c0 * sizeof(uint64_t);
        CUdeviceptr vcp = g->vcol_vcp + (size_t)c0 * sizeof(uint64_t);
        void *pm[] = { &out, &g->attn_part, &a, &pos, &sinks };
        KPARAMS_CHECK(k_attn_merge32_seq, pm);
        KPARAMS_CHECK(k_attn_merge, pm);
        if (mla) {
            void *pg[] = { &q, &kcp, &g->attn_part, &a, &pos, &vlo };
            KPARAMS_CHECK(k_attn_dec_mla_seq, pg);
            ok = launch_smem(g, g->sw->f_attn_dec_mla_seq, (unsigned)n_kv, 32, cn, MD_THREADS, mla, pg) &&
                 launch(g, g->sw->f_attn_merge32_seq, (unsigned)m->n_head, cn, 1, 128, pm);
        } else if (gq) {
            void *pg[] = { &q, &kcp, &vcp, &g->attn_part, &a, &pos };
            KPARAMS_CHECK(k_attn_dec_gqa_seq, pg);
            ok = launch_smem(g, g->sw->f_attn_dec_gqa_seq, (unsigned)n_kv, 32, cn, 256,
                             attn_dec_gqa_smem(m, hd, n_kv), pg) &&
                 launch(g, g->sw->f_attn_merge32_seq, (unsigned)m->n_head, cn, 1, 128, pm);
        } else {
            void *pd[] = { &q, &kcp, &vcp, &g->att, &g->attn_part, &a, &pos };
            KPARAMS_CHECK(k_attn_dec_seq, pd);
            ok = launch(g, g->sw->f_attn_dec_seq, (unsigned)m->n_head, ATTN_SPLITS, cn, 128, pd) &&
                 launch(g, g->sw->f_attn_merge, (unsigned)m->n_head, cn, 1, 128, pm);
        }
    }
    return ok;
}

// RUNNER_CUDA_ATTN_DUMP=<dir> (a development switch) writes, for every prompt
// tile's attention, the kernel's inputs and output as the device holds them:
// Q, this layer's K and V rows up to the tile's last position, the output,
// and a JSON line of geometry and which kernel ran.
// scripts/attn-dump-compare.py reads it. Unset, a tile pays one flag test.
static bool attn_dump(gpu_t *g, model_t *m, int l, int tn, int hd, int n_kv,
                      int q_dim, int xdim, const attn_args *aa, unsigned long tcw0) {
    static const char *_Atomic dir = NULL;
    static _Atomic int read = 0, seq = 0;
    if (!read) { dir = getenv("RUNNER_CUDA_ATTN_DUMP"); read = 1; }
    if (!dir || !*dir || tn < 2) return true;
    if (cu.StreamSynchronize(g->stream) != 0) return false;
    int pos = 0;
    if (cu.MemcpyDtoH(&pos, g->pos_dev, sizeof pos) != 0) return false;
    int kv_dim = n_kv * hd, rows = pos + tn;
    bool fp16 = !aa->q8 && !aa->vq8 && !aa->ring;
    size_t qb = sizeof(float) * (size_t)tn * q_dim, kb = (size_t)rows * kv_dim * 2;
    float *qh = malloc(qb), *oh = malloc(qb), *row = malloc(sizeof(float) * (size_t)xdim);
    unsigned char *kh = fp16 ? malloc(kb) : NULL, *vh = fp16 ? malloc(kb) : NULL;
    bool ok = qh && oh && row && (!fp16 || (kh && vh));
    ok = ok && cu.MemcpyDtoH(qh, g->q, qb) == 0;
    for (int t = 0; ok && t < tn; t++) {
        ok = cu.MemcpyDtoH(row, g->xb2 + (size_t)t * xdim * sizeof(float),
                           sizeof(float) * (size_t)xdim) == 0;
        if (ok) memcpy(oh + (size_t)t * q_dim, row, sizeof(float) * (size_t)q_dim);
    }
    if (ok && fp16)
        ok = cu.MemcpyDtoH(kh, g->kc + aa->l_off, kb) == 0 &&
             cu.MemcpyDtoH(vh, g->vc + aa->v_off, kb) == 0;
    char path[1024];
    int n = seq++;
    const char *ext[] = { "q", "o", "k", "v" };
    const void *buf[] = { qh, oh, kh, vh };
    size_t len[] = { qb, qb, kb, kb };
    for (int i = 0; ok && i < (fp16 ? 4 : 2); i++) {
        snprintf(path, sizeof path, "%s/c%04d-L%02d.%s", dir, n, l, ext[i]);
        FILE *f = plat_fopen(path, "wb");
        ok = f && fwrite(buf[i], 1, len[i], f) == len[i];
        if (f) fclose(f);
    }
    snprintf(path, sizeof path, "%s/meta.jsonl", dir);
    FILE *f = ok ? plat_fopen(path, "a") : NULL;
    if (f) {
        fprintf(f, "{\"call\":%d,\"layer\":%d,\"pos\":%d,\"tn\":%d,\"head_dim\":%d,"
                "\"n_head\":%d,\"n_kv\":%d,\"q_dim\":%d,\"scale\":%.9g,\"window\":%d,"
                "\"ring\":%d,\"kv_fp16\":%s,\"tcw\":%lu}\n", n, l, pos, tn, hd, m->n_head,
                n_kv, q_dim, (double)aa->scale, aa->window, aa->ring, fp16 ? "true" : "false",
                g_attn_tcw_dispatches - tcw0);
        fclose(f);
    }
    free(qh); free(oh); free(row); free(kh); free(vh);
    if (!ok) fprintf(stderr, "attn-dump: failed at call %d layer %d\n", n, l);
    return ok;
}

// R22.13 PR 3d: Qwen4 sparse-attention indexer prep on the device: project Q/K
// from g->xb, per-head norm + RoPE on Q, append raw K rows to g->qsa_kraw, and
// compute group keys into g->qsa_kgrp for every group completed by [pos, pos+tn).
static bool tile_qsa_prep(gpu_t *g, model_t *m, layer_t *ly, int l, int tn, int pos,
                          int n_embd, int xdim) {
    if (!g->qsa_kraw || (l >= m->n_layer && !(l == m->n_layer && m->mtp_ready)) || !ly->idx_wq)
        return true;
    int H = m->qwen4_index_heads, D = m->qwen4_index_dim;
    int R = m->qsa_ratio, G = m->qsa_groups, slot = m->qsa_slot[l];
    if (slot < 0) return true;
    bool ok = true;
    ok = ok && enc_mv(g, m, ly->idx_wq, g->xb, g->qsa_q, n_embd, H * D, 0, tn, xdim, H * D);
    ok = ok && enc_mv_same_x(g, m, ly->idx_wk, g->xb, g->qsa_k, n_embd, D, 0, tn, xdim, D);
    ok = ok && enc_qknorm(g, m, g->qsa_q, g->sw->idx_qn[l], H, D, tn, H * D);
    CUdeviceptr fr = rope_table(g, model_is_swa(m, l));
    int rd = model_qsa_rope_dim(m, l);
    if (ok && rd > 0) {
        rope_args ra = { D, H, rd / 2, m->rope_neox, model_rope_mscale(m, l) };
        int qvs = H * D;
        void *pr[] = { &g->qsa_q, &fr, &ra, &g->pos_dev, &qvs };
        KPARAMS_CHECK(k_rope, pr);
        ok = launch(g, g->sw->f_rope, (unsigned)((ra.half_dim + 31) / 32), (unsigned)H, (unsigned)tn, 32, pr);
    }
    int kraw_cap = m->qsa_kraw_cap;
    CUdeviceptr kraw_slot = g->qsa_kraw + (size_t)slot * (size_t)kraw_cap * (size_t)D * sizeof(float);
    if (ok) {
        int p0 = pos % kraw_cap;
        int n1 = kraw_cap - p0;
        if (n1 > tn) n1 = tn;
        int n2 = tn - n1;
        size_t row_b = (size_t)D * sizeof(float);
        CUresult r = cu.MemcpyDtoDAsync
                   ? cu.MemcpyDtoDAsync(kraw_slot + (size_t)p0 * row_b, g->qsa_k, (size_t)n1 * row_b, g->stream)
                   : cu.MemcpyDtoD(kraw_slot + (size_t)p0 * row_b, g->qsa_k, (size_t)n1 * row_b);
        if (r == 0 && n2 > 0)
            r = cu.MemcpyDtoDAsync
              ? cu.MemcpyDtoDAsync(kraw_slot, g->qsa_k + (size_t)n1 * row_b, (size_t)n2 * row_b, g->stream)
              : cu.MemcpyDtoD(kraw_slot, g->qsa_k + (size_t)n1 * row_b, (size_t)n2 * row_b);
        if (r != 0) { gpu_first_error("QSA raw key copy failed: %s", cu_err(r)); return false; }
    }
    int g0 = pos / R, g1 = (pos + tn) / R, ng = g1 - g0;
    if (ok && ng > 0) {
        CUdeviceptr kgrp_slot = g->qsa_kgrp + (size_t)slot * (size_t)G * (size_t)D * sizeof(float);
        rope_args ka = { D, 1, rd / 2, m->rope_neox, model_rope_mscale(m, l) };
        float eps = m->rms_eps;
        void *pk[] = { &kraw_slot, &kgrp_slot, &g->sw->idx_kn[l], &fr, &ka, &eps, &g0, &R, &D, &kraw_cap };
        KPARAMS_CHECK(k_qsa_kgroup, pk);
        ok = launch(g, g->sw->f_qsa_kgroup, (unsigned)ng, 1, 1, 64, pk);
        if (ok && model_qsa_trace_on()) {
            if (g->stream && cu.StreamSynchronize(g->stream) != 0) return false;
            float *h_kg = malloc((size_t)ng * (size_t)D * sizeof(float));
            if (!h_kg) return false;
            bool cp = cu.MemcpyDtoH(h_kg, kgrp_slot + (size_t)g0 * (size_t)D * sizeof(float),
                                    (size_t)ng * (size_t)D * sizeof(float)) == 0;
            if (cp)
                for (int i = 0; i < ng; i++)
                    model_qsa_trace_key(l, g0 + i, h_kg + (size_t)i * (size_t)D, D);
            free(h_kg);
            if (!cp) return false;
        }
    }
    return ok;
}

// Trace dense QSA rows (either n_ctx < budget + ratio, or a tile/sub-tile whose
// rows all have cg <= gb). Copies qsa_q when live so q-LL.f32 matches CPU.
static bool tile_qsa_trace_dense(gpu_t *g, model_t *m, int l, int pos, int off, int sn) {
    if (!model_qsa_trace_on()) return true;
    const bool live = g->qsa_kraw != 0;
    float *h_q = NULL;
    if (live) {
        size_t qdim = (size_t)m->qwen4_index_heads * (size_t)m->qwen4_index_dim;
        size_t qb = (size_t)sn * qdim * sizeof(float);
        h_q = malloc(qb);
        if (!h_q) return false;
        if (g->stream && cu.StreamSynchronize(g->stream) != 0) { free(h_q); return false; }
        CUdeviceptr qs = g->qsa_q + (size_t)off * qdim * sizeof(float);
        if (cu.MemcpyDtoH(h_q, qs, qb) != 0) { free(h_q); return false; }
    }
    model_qsa_replay_and_trace(m, l, pos + off, sn, live, 0, 0, NULL, NULL, NULL, NULL, NULL, h_q, NULL);
    free(h_q);
    return true;
}

// Sparse attention over [pos, pos + tn) when QSA is live.
// Processes sub-tiles of ATT_COLS columns: dense sub-tiles run k_attn_qsa with
// masked=0 at 256 threads (matching k_attn_qsa_paged's exact reduction order);
// sparse sub-tiles run k_qsa_score -> k_qsa_select -> fault/replay/trace -> k_attn_qsa.
static bool tile_attn_qsa(gpu_t *g, model_t *m, int l, int tn, int pos,
                          int q_dim, int xdim, const attn_args *aa, CUdeviceptr sinks) {
    const int H = m->qwen4_index_heads, D = m->qwen4_index_dim;
    const int R = m->qsa_ratio, gb = m->qsa_budget / R, G = m->qsa_groups;
    const int slot = m->qsa_slot[l];
    const int sub = (g->qsa_plan.score_sub > 0 && g->qsa_plan.score_sub < ATT_COLS)
                  ? g->qsa_plan.score_sub : ATT_COLS;
    const bool replay = model_qsa_replay_on();
    const bool trace  = model_qsa_trace_on();
    CUdeviceptr kgrp_slot = g->qsa_kgrp + (size_t)slot * (size_t)G * (size_t)D * sizeof(float);
    attn_args a = *aa;
    uint8_t *h_keep = NULL;
    float *h_sc = NULL, *h_q = NULL;
    if (replay || trace) {
        h_keep = malloc((size_t)sub * (size_t)G);
        h_sc   = malloc(sizeof(float) * (size_t)sub * (size_t)G);
        if (trace) h_q = malloc(sizeof(float) * (size_t)sub * (size_t)(H * D));
        if (!h_keep || !h_sc || (trace && !h_q)) {
            free(h_keep); free(h_sc); free(h_q);
            return false;
        }
    }
    bool ok = true;
    for (int s = 0; s < tn && ok; s += sub) {
        int sn = tn - s < sub ? tn - s : sub;
        int h_cg[ATT_COLS];
        for (int i = 0; i < sn; i++) h_cg[i] = (pos + s + i + 1) / R;
        int stride = h_cg[sn - 1];
        CUdeviceptr qs = g->q + (size_t)s * (size_t)q_dim * sizeof(float);
        CUdeviceptr os = g->xb2 + (size_t)s * (size_t)xdim * sizeof(float);
        CUdeviceptr ps;
        if (sub < ATT_COLS) {
            // Resident MTP head when trunk is paged (score_sub < ATT_COLS):
            // stage this sub-tile's starting position in g->qsa_pos0[1].
            int b_pos = pos + s;
            if ((g->stream && cu.StreamSynchronize(g->stream) != 0) ||
                cu.MemcpyHtoD(g->qsa_pos0 + sizeof(int), &b_pos, sizeof(int)) != 0) {
                ok = false;
                break;
            }
            ps = g->qsa_pos0 + sizeof(int);
        } else {
            ps = g->pos_dev + (size_t)(s / ATT_COLS) * sizeof(int);
        }
        if (stride <= gb) {
            // Every row in this sub-tile is dense: run k_attn_qsa with masked=0 so
            // resident and paged QSA share the exact 256-thread reduction order on
            // dense rows as well as sparse rows.
            ok = ok && tile_qsa_trace_dense(g, m, l, pos, s, sn);
            if (ok) {
                CUresult mr = cu.MemsetD8Async && g->stream
                            ? cu.MemsetD8Async(g->qsa_masked, 0, sizeof(int) * (size_t)sn, g->stream)
                            : cu.MemsetD8(g->qsa_masked, 0, sizeof(int) * (size_t)sn);
                if (mr != 0) ok = false;
            }
            int Gi0 = 1, Ri0 = R;
            void *pa[] = { &qs, &g->kc, &g->vc, &g->att, &os, &a, &ps, &sinks,
                           &g->qsa_keep, &g->qsa_masked, &Gi0, &Ri0 };
            KPARAMS_CHECK(k_attn_qsa, pa);
            ok = ok && launch(g, g->sw->f_attn_qsa, (unsigned)m->n_head, (unsigned)sn, 1, 256, pa);
            continue;
        }
        if (cu.MemcpyHtoD(g->qsa_cg, h_cg, sizeof(int) * (size_t)sn) != 0) { ok = false; break; }
        CUdeviceptr q_sub = g->qsa_q + (size_t)s * (size_t)(H * D) * sizeof(float);
        unsigned long long threads = (unsigned long long)sn * (unsigned long long)stride * 8ull;
        unsigned sblocks = (unsigned)((threads + 255ull) / 256ull);
        int Hi = H, Di = D, Gi = stride, gbi = gb, sni = sn;
        void *p1[] = { &q_sub, &kgrp_slot, &g->qsa_sc, &g->qsa_cg, &sni, &Hi, &Di, &Gi };
        KPARAMS_CHECK(k_qsa_score, p1);
        ok = ok && launch(g, g->sw->f_qsa_score, sblocks, 1, 1, 256, p1);
        void *p2[] = { &g->qsa_sc, &g->qsa_cg, &gbi, &Gi, &g->qsa_keep,
                       &g->qsa_cut, &g->qsa_gap, &g->qsa_masked, &g->qsa_fault };
        KPARAMS_CHECK(k_qsa_select, p2);
        ok = ok && launch(g, g->sw->f_qsa_select, (unsigned)sn, 1, 1, 1024, p2);
        if (!ok) break;

        if (g->stream && cu.StreamSynchronize(g->stream) != 0) { ok = false; break; }
        int h_fault[ATT_COLS];
        if (cu.MemcpyDtoH(h_fault, g->qsa_fault, sizeof(int) * (size_t)sn) != 0) { ok = false; break; }
        for (int i = 0; i < sn; i++)
            if (h_fault[i]) {
                gpu_first_error("QSA selection fault (negative or NaN score) at layer %d position %d",
                                l, pos + s + i);
                ok = false;
                break;
            }
        if (!ok) break;

        if (replay || trace) {
            int h_masked_i[ATT_COLS];
            uint8_t h_masked[ATT_COLS];
            float h_gap[ATT_COLS], h_cut[ATT_COLS];
            size_t kb = (size_t)sn * (size_t)stride;
            if (cu.MemcpyDtoH(h_masked_i, g->qsa_masked, sizeof(int) * (size_t)sn) != 0 ||
                cu.MemcpyDtoH(h_keep, g->qsa_keep, kb) != 0 ||
                cu.MemcpyDtoH(h_sc, g->qsa_sc, sizeof(float) * kb) != 0 ||
                cu.MemcpyDtoH(h_gap, g->qsa_gap, sizeof(float) * (size_t)sn) != 0 ||
                cu.MemcpyDtoH(h_cut, g->qsa_cut, sizeof(float) * (size_t)sn) != 0 ||
                (trace && cu.MemcpyDtoH(h_q, q_sub, sizeof(float) * (size_t)sn * (size_t)(H * D)) != 0)) {
                ok = false;
                break;
            }
            for (int i = 0; i < sn; i++) h_masked[i] = h_masked_i[i] != 0;
            bool imposed = false;
            model_qsa_replay_and_trace(m, l, pos + s, sn, true, stride, stride,
                                       h_masked, h_keep, h_sc, h_gap, h_cut,
                                       trace ? h_q : NULL, &imposed);
            if (imposed && cu.MemcpyHtoD(g->qsa_keep, h_keep, kb) != 0) { ok = false; break; }
        }

        int Ri = R;
        void *pa[] = { &qs, &g->kc, &g->vc, &g->att, &os, &a, &ps, &sinks,
                       &g->qsa_keep, &g->qsa_masked, &Gi, &Ri };
        KPARAMS_CHECK(k_attn_qsa, pa);
        ok = ok && launch(g, g->sw->f_attn_qsa, (unsigned)m->n_head, (unsigned)sn, 1, 256, pa);
    }
    free(h_keep);
    free(h_sc);
    free(h_q);
    return ok;
}

static bool qsa_stage_upload(gpu_t *g, int count, size_t k_row, size_t v_row) {
    return cu.MemcpyHtoD(g->qsa_stage_k, g->h_qsa_stage_k, (size_t)count * k_row) == 0 &&
           (!v_row || cu.MemcpyHtoD(g->qsa_stage_v, g->h_qsa_stage_v, (size_t)count * v_row) == 0);
}

static void qsa_decode_stage_count(gpu_t *g, int hits, int rows, int runs, size_t row_bytes,
                                   bool scattered) {
    g->qsa_decode_queries++;
    g->qsa_decode_hits += (uint64_t)hits;
    g->qsa_decode_rows += (uint64_t)rows;
    g->qsa_decode_h2d += (uint64_t)rows * row_bytes;
    g->qsa_decode_runs += (uint64_t)runs;
    if (scattered) {
        g->qsa_decode_index_bytes += (uint64_t)rows * sizeof(uint32_t);
        g->qsa_decode_scatters++;
    }
}

static bool qsa_delta_scatter(gpu_t *g, unsigned rows, unsigned k_row, unsigned v_row) {
    size_t bytes = (size_t)rows * (sizeof(uint32_t) + k_row + v_row);
    if (cu.MemcpyHtoDAsync(g->attn_part, g->h_qsa_stage_k, bytes, g->stream) != 0) return false;
    g->qsa_pack_pending = true;
    void *args[] = { &g->qsa_stage_k, &g->qsa_stage_v, &g->attn_part, &rows, &k_row, &v_row };
    KPARAMS_CHECK(k_qsa_stage_scatter, args);
    return launch(g, g->sw->f_qsa_stage_scatter, (rows + 3) / 4, 1, 1, 128, args);
}

// Upload the compacted row map, then the packed misses when present. The
// scatter and paged attention run in order on the same stream.
static bool qsa_paged_flush_batch(gpu_t *g, model_t *m, int b_pos, int q_off, int bn,
                                  int n_staged, int packed_rows, int max_attend, size_t k_row, size_t v_row,
                                  int q_dim, int xdim, const attn_args *aa, CUdeviceptr sinks) {
    if (bn <= 0) return true;
    if (!packed_rows && g->stream && cu.StreamSynchronize(g->stream) != 0) return false;
    if (n_staged > 0 && !qsa_stage_upload(g, n_staged, k_row, v_row)) return false;
    size_t map_b = sizeof(int) * (size_t)bn * (size_t)max_attend;
    if (cu.MemcpyHtoD(g->qsa_row_map, g->h_qsa_row_map, map_b) != 0 ||
        cu.MemcpyHtoD(g->qsa_row_pos, g->h_qsa_row_pos, map_b) != 0 ||
        cu.MemcpyHtoD(g->qsa_row_len, g->h_qsa_row_len, sizeof(int) * (size_t)bn) != 0 ||
        cu.MemcpyHtoD(g->qsa_pos0 + sizeof(int), &b_pos, sizeof(int)) != 0)
        return false;
    if (packed_rows && !qsa_delta_scatter(g, (unsigned)packed_rows, (unsigned)k_row, (unsigned)v_row))
        return false;
    attn_args a = *aa;
    CUdeviceptr qs = g->q + (size_t)q_off * (size_t)q_dim * sizeof(float);
    CUdeviceptr os = g->xb2 + (size_t)q_off * (size_t)xdim * sizeof(float);
    CUdeviceptr ps = g->qsa_pos0 + sizeof(int);
    CUdeviceptr sv = model_kv_v_shared(m) ? g->qsa_stage_k : g->qsa_stage_v;
    int map_stride = max_attend, att_stride = max_attend;
    void *pa[] = { &qs, &g->qsa_stage_k, &sv, &g->att, &os, &a, &ps, &sinks,
                   &g->qsa_row_map, &g->qsa_row_pos, &g->qsa_row_len,
                   &map_stride, &att_stride };
    KPARAMS_CHECK(k_attn_qsa_paged, pa);
    return launch(g, g->sw->f_attn_qsa_paged, (unsigned)m->n_head, (unsigned)bn, 1, 256, pa);
}

static bool qsa_paged_decode_delta(gpu_t *g, model_t *m, int slot, int pos, int t0,
                                   int complete, const uint8_t *keep, const uint8_t *k, const uint8_t *v,
                                   size_t k_row, size_t v_row, int q_dim, int xdim,
                                   const attn_args *aa, CUdeviceptr sinks) {
    const int ratio = m->qsa_ratio, quota = g->qsa_delta_quota;
    const int max_groups = m->qsa_budget / ratio, max_attend = m->qsa_budget + ratio;
    const qsa_stage_slab slab = {slot * quota, quota, g->qsa_dev_slots * quota,
                                  g->qsa_plan.stage_rows / ratio - 1};
    int *picked = g->h_qsa_touched + slab.spill;
    int *misses = picked + max_groups;
    qsa_stage_delta delta;
    bool ok = qsa_stage_select(slab, g->h_qsa_touched + slab.first, keep, t0 / ratio,
                               complete, max_groups, g->h_qsa_grp_slot, picked, misses, &delta);

    int tail_pos = complete * ratio;
    if (tail_pos < t0) tail_pos = t0;
    int tail_rows = pos - tail_pos + 1;
    int tail_slot = delta.spill_next * ratio;
    int n = 0;
    for (int i = 0; ok && i < delta.count; i++) {
        int group = picked[i], row = group * ratio, base = g->h_qsa_grp_slot[group] * ratio;
        for (int r = 0; r < ratio; r++) {
            if (row + r < t0) continue;
            g->h_qsa_row_map[n] = base + r;
            g->h_qsa_row_pos[n++] = row + r;
        }
    }
    for (int i = 0; ok && i < tail_rows; i++) {
        g->h_qsa_row_map[n] = tail_slot + i;
        g->h_qsa_row_pos[n++] = tail_pos + i;
    }
    g->h_qsa_row_len[0] = n;
    int rows = delta.missed * ratio + tail_rows;
    if (ok) {
        qsa_stage_pack(g->h_qsa_stage_k, k, v, k_row, v_row, ratio, misses, delta.missed,
                       g->h_qsa_grp_slot, tail_pos, tail_slot, tail_rows);
        ok = qsa_paged_flush_batch(g, m, pos, 0, 1, 0, rows, max_attend, k_row, v_row,
                                   q_dim, xdim, aa, sinks);
    }
    for (int i = 0; i < delta.count; i++) g->h_qsa_grp_slot[picked[i]] = -1;
    if (ok) qsa_decode_stage_count(g, (delta.count - delta.missed) * ratio,
                                    rows, rows > 0, k_row + v_row, rows > 0);
    else qsa_delta_reset(g);
    return ok;
}

// Paged QSA attention over [pos, pos + tn): runs k_qsa_score -> k_qsa_select on
// device in sub-tiles of score_sub (16), gathers the deduplicated union of kept
// K/V groups from canonical host m->kcache/vcache into the bounded shared staging
// buffer (flushing cleanly whenever a batch reaches stage_rows), and launches
// k_attn_qsa_paged (bit-identical to resident k_attn_qsa).
static bool tile_attn_qsa_paged(gpu_t *g, model_t *m, int l, int tn, int pos,
                                int q_dim, int xdim, const attn_args *aa, CUdeviceptr sinks) {
    const int H = m->qwen4_index_heads, D = m->qwen4_index_dim;
    const int R = m->qsa_ratio, gb = m->qsa_budget / R, G = m->qsa_groups;
    const int slot = m->qsa_slot[l];
    const int score_sub = g->qsa_plan.score_sub > 0 ? g->qsa_plan.score_sub : QSA_PAGED_SCORE_SUB;
    const int max_attend = m->qsa_budget + R;
    const int stage_cap = g->qsa_plan.stage_rows;
    const size_t k_row = model_k_row_bytes(m, l), v_row = model_v_row_bytes_own(m, l);
    if (slot < 0 || slot >= m->qsa_n_slots || pos < 0 || tn < 1 ||
        tn > g->win || pos > m->n_ctx - tn || stage_cap < max_attend ||
        G != g->h_qsa_grp_cap || score_sub > ATT_COLS ||
        k_row > g->qsa_stage_k_row || v_row > g->qsa_stage_v_row) return false;
    const uint8_t *h_kc = (const uint8_t *)m->kcache + model_k_byte_off(m, l);
    const uint8_t *h_vc = v_row ? (const uint8_t *)m->vcache + model_v_byte_off(m, l) : NULL;
    const bool sparse_decode = tn == 1 && (pos + 1) / R > gb;
    // A cached group must use the common physical row stride. Other shapes
    // and prefill use the original whole-stage batches and clear the tags.
    const bool delta = sparse_decode && g->qsa_delta_quota > 0 && slot < g->qsa_dev_slots &&
                       !model_kv_is_ring(m, l) &&
                       k_row == g->qsa_stage_k_row && v_row == g->qsa_stage_v_row;
    if (!delta) {
        // Bulk staging can write the same host frame before its first flush.
        if (g->qsa_pack_pending && cu.StreamSynchronize(g->stream) != 0) return false;
        g->qsa_pack_pending = false;
        qsa_delta_reset(g);
    }
    const bool replay = model_qsa_replay_on();
    const bool trace  = model_qsa_trace_on();
    CUdeviceptr kgrp_slot = g->qsa_kgrp + (size_t)slot * (size_t)G * (size_t)D * sizeof(float);
    float *h_sc = NULL, *h_q = NULL;
    if (replay || trace) {
        h_sc = malloc(sizeof(float) * (size_t)score_sub * (size_t)G);
        if (trace) h_q = malloc(sizeof(float) * (size_t)score_sub * (size_t)(H * D));
        if (!h_sc || (trace && !h_q)) {
            free(h_sc); free(h_q);
            return false;
        }
    }
    bool ok = true;
    int n_touched = 0;
    for (int s = 0; s < tn && ok; s += score_sub) {
        int sn = tn - s < score_sub ? tn - s : score_sub;
        int h_cg[ATT_COLS], h_masked_i[ATT_COLS];
        for (int i = 0; i < sn; i++) {
            h_cg[i] = (pos + s + i + 1) / R;
            h_masked_i[i] = 0;
        }
        int stride = h_cg[sn - 1];
        if (stride <= gb) {
            ok = ok && tile_qsa_trace_dense(g, m, l, pos, s, sn);
            if (!ok) break;
        } else {
            if (cu.MemcpyHtoD(g->qsa_cg, h_cg, sizeof(int) * (size_t)sn) != 0) { ok = false; break; }
            CUdeviceptr q_sub = g->qsa_q + (size_t)s * (size_t)(H * D) * sizeof(float);
            unsigned long long threads = (unsigned long long)sn * (unsigned long long)stride * 8ull;
            unsigned sblocks = (unsigned)((threads + 255ull) / 256ull);
            int Hi = H, Di = D, Gi = stride, gbi = gb, sni = sn;
            void *p1[] = { &q_sub, &kgrp_slot, &g->qsa_sc, &g->qsa_cg, &sni, &Hi, &Di, &Gi };
            KPARAMS_CHECK(k_qsa_score, p1);
            ok = ok && launch(g, g->sw->f_qsa_score, sblocks, 1, 1, 256, p1);
            void *p2[] = { &g->qsa_sc, &g->qsa_cg, &gbi, &Gi, &g->qsa_keep,
                           &g->qsa_cut, &g->qsa_gap, &g->qsa_masked, &g->qsa_fault };
            KPARAMS_CHECK(k_qsa_select, p2);
            ok = ok && launch(g, g->sw->f_qsa_select, (unsigned)sn, 1, 1, 1024, p2);
            if (!ok) break;

            if ((g->stream || g->qsa_pack_pending) &&
                cu.StreamSynchronize(g->stream) != 0) { ok = false; break; }
            g->qsa_pack_pending = false;
            int h_fault[ATT_COLS];
            if (cu.MemcpyDtoH(h_fault, g->qsa_fault, sizeof(int) * (size_t)sn) != 0) { ok = false; break; }
            for (int i = 0; i < sn; i++)
                if (h_fault[i]) {
                    gpu_first_error("QSA selection fault (negative or NaN score) at layer %d position %d",
                                    l, pos + s + i);
                    ok = false;
                    break;
                }
            if (!ok) break;

            size_t kb = (size_t)sn * (size_t)stride;
            if (cu.MemcpyDtoH(h_masked_i, g->qsa_masked, sizeof(int) * (size_t)sn) != 0 ||
                cu.MemcpyDtoH(g->h_qsa_keep, g->qsa_keep, kb) != 0) {
                ok = false;
                break;
            }
            if (replay || trace) {
                uint8_t h_masked[ATT_COLS];
                float h_gap[ATT_COLS], h_cut[ATT_COLS];
                if (cu.MemcpyDtoH(h_sc, g->qsa_sc, sizeof(float) * kb) != 0 ||
                    cu.MemcpyDtoH(h_gap, g->qsa_gap, sizeof(float) * (size_t)sn) != 0 ||
                    cu.MemcpyDtoH(h_cut, g->qsa_cut, sizeof(float) * (size_t)sn) != 0 ||
                    (trace && cu.MemcpyDtoH(h_q, q_sub, sizeof(float) * (size_t)sn * (size_t)(H * D)) != 0)) {
                    ok = false;
                    break;
                }
                for (int i = 0; i < sn; i++) h_masked[i] = h_masked_i[i] != 0;
                bool imposed = false;
                model_qsa_replay_and_trace(m, l, pos + s, sn, true, stride, stride,
                                           h_masked, g->h_qsa_keep, h_sc, h_gap, h_cut,
                                           trace ? h_q : NULL, &imposed);
            }
        }

        if (delta) {
            int t0 = aa->window > 0 && pos >= aa->window ? pos - aa->window + 1 : 0;
            ok = h_masked_i[0] && qsa_paged_decode_delta(g, m, slot, pos, t0, stride, g->h_qsa_keep,
                                                        h_kc, h_vc, k_row, v_row, q_dim, xdim, aa, sinks);
            break;
        }

        int b0 = 0, n_staged = 0;
        for (int i = 0; i < sn && ok; i++) {
            if (i > b0 && n_staged + max_attend > stage_cap) {
                ok = qsa_paged_flush_batch(g, m, pos + s + b0, s + b0, i - b0, n_staged, 0,
                                           max_attend, k_row, v_row, q_dim, xdim, aa, sinks);
                for (int ti = 0; ti < n_touched; ti++)
                    g->h_qsa_grp_slot[g->h_qsa_touched[ti]] = -1;
                n_touched = 0;
                n_staged = 0;
                b0 = i;
                if (!ok) break;
            }
            int p = pos + s + i;
            int t0 = (aa->window > 0 && p - aa->window + 1 > 0) ? p - aa->window + 1 : 0;
            int cg_i = h_cg[i];
            bool masked = (stride > gb) && (h_masked_i[i] != 0);
            if (cg_i > gb && !masked) { ok = false; break; }
            const uint8_t *kp = masked ? g->h_qsa_keep + (size_t)i * (size_t)stride : NULL;
            int bi = i - b0;
            int *rm = g->h_qsa_row_map + (size_t)bi * (size_t)max_attend;
            int *rp = g->h_qsa_row_pos + (size_t)bi * (size_t)max_attend;
            int mlen = 0;
            int g_start = t0 / R;
            for (int gi = g_start; gi < cg_i; gi++) {
                if (kp && !kp[gi]) continue;
                int base_slot = g->h_qsa_grp_slot[gi];
                if (base_slot < 0) {
                    if (n_staged > stage_cap - R || n_touched >= stage_cap) {
                        ok = false;
                        break;
                    }
                    base_slot = n_staged;
                    size_t row0 = (size_t)gi * (size_t)R;
                    memcpy(g->h_qsa_stage_k + (size_t)base_slot * k_row,
                           h_kc + row0 * k_row, (size_t)R * k_row);
                    if (v_row > 0)
                        memcpy(g->h_qsa_stage_v + (size_t)base_slot * v_row,
                               h_vc + row0 * v_row, (size_t)R * v_row);
                    g->h_qsa_grp_slot[gi] = base_slot;
                    g->h_qsa_touched[n_touched++] = gi;
                    n_staged += R;
                }
                for (int r = 0; r < R; r++) {
                    int t = gi * R + r;
                    if (t < t0) continue;
                    if (mlen >= max_attend) { ok = false; break; }
                    rm[mlen] = base_slot + r;
                    rp[mlen] = t;
                    mlen++;
                }
                if (!ok) break;
            }
            if (!ok) break;
            int tail0 = cg_i * R;
            if (tail0 < t0) tail0 = t0;
            for (int t = tail0; t <= p; t++) {
                if (n_staged >= stage_cap || mlen >= max_attend) { ok = false; break; }
                int st = n_staged++;
                memcpy(g->h_qsa_stage_k + (size_t)st * k_row, h_kc + (size_t)t * k_row, k_row);
                if (v_row > 0)
                    memcpy(g->h_qsa_stage_v + (size_t)st * v_row, h_vc + (size_t)t * v_row, v_row);
                rm[mlen] = st;
                rp[mlen] = t;
                mlen++;
            }
            g->h_qsa_row_len[bi] = mlen;
        }
        if (ok && b0 < sn) {
            ok = qsa_paged_flush_batch(g, m, pos + s + b0, s + b0, sn - b0, n_staged, 0,
                                       max_attend, k_row, v_row, q_dim, xdim, aa, sinks);
            if (ok && sparse_decode)
                qsa_decode_stage_count(g, 0, n_staged, n_staged > 0 ? 1 + (v_row > 0) : 0,
                                       k_row + v_row, false);
        }
        // Forget every staged group even on failure. The next call may be
        // another layer or the predictor at a rewound/provisional position.
        for (int ti = 0; ti < n_touched; ti++)
            g->h_qsa_grp_slot[g->h_qsa_touched[ti]] = -1;
        n_touched = 0;
    }
    if (!delta || !ok) qsa_delta_reset(g);
    free(h_sc);
    free(h_q);
    return ok;
}

// Attention over the cache: flash-decoding at a single token (split, then
// merge), the tiled prefill kernel or k_attn for a prompt tile.
static bool tile_attn(gpu_t *g, model_t *m, int l, int tn, int pos, int hd, int n_kv,
                      int q_dim, int xdim, bool local) {
    bool ok = true;
    {
        attn_args aa = { hd, m->n_head, n_kv, m->n_ctx,
                         (uint64_t)dev_k_byte_off(g, m, l),
                         model_attn_scale(m, l), q_dim, xdim,
                         local ? m->swa_window : 0, model_kv_kind_k(m),
                         model_kv_is_ring(m, l) ? m->kv_ring : 0,
                         (uint64_t)dev_v_byte_off(g, m, l), model_kv_kind_v(m) };
        // Decode (tn==1, one query, long KV): flash-decoding — split the KV
        // range across ATTN_SPLITS blocks/head (higher occupancy, coalesced)
        // then merge partials. Prefill (tn>1) already runs n_head*tn blocks,
        // so it keeps the single-pass k_attn. tn is the tile size (constant
        // at graph-capture time), not per-token state, so this branch is
        // capture-safe.
        // gpt-oss attention sinks for this layer (0 elsewhere): the sink
        // joins the softmax at the normalization point — inside k_attn's
        // single reduction, or at k_attn_merge's global merge (the split
        // partials carry no normalization, so k_attn_dec is untouched)
        CUdeviceptr sinks = g->sw->sinks[l];
        unsigned long tcw0 = g_attn_tcw_dispatches;
        bool qsa_layer = (l < m->n_layer || (l == m->n_layer && m->mtp_ready)) &&
                         m->layers[l].idx_wq != NULL;
        if (qsa_layer && g->qsa_kraw) {
            ok = dev_kv_paged(g, m, l)
               ? tile_attn_qsa_paged(g, m, l, tn, pos, q_dim, xdim, &aa, sinks)
               : tile_attn_qsa(g, m, l, tn, pos, q_dim, xdim, &aa, sinks);
        } else {
            if (qsa_layer) ok = ok && tile_qsa_trace_dense(g, m, l, pos, 0, tn);
            if (!ok) return false;
            if (tn > 1 && g->exact_rows) {
                ok = tile_attn_rows(g, m, tn, hd, n_kv, &aa, sinks);
            } else if (tn == 1 && tile_attn_dec_mla(g, m, hd, n_kv, &aa, sinks, &ok)) {
                // ran (or failed): the absorbed MLA slices, then their merge
            } else if (tn == 1 && tile_attn_dec_gqa(g, m, hd, n_kv, &aa, sinks, &ok)) {
                // ran (or failed): grouped slices, then their merge
            } else if (tn == 1) {
                void *pd[] = { &g->q, &g->kc, &g->vc, &g->att, &g->attn_part,
                               &aa, &g->pos_dev };
                KPARAMS_CHECK(k_attn_dec, pd);
                ok = ok && launch(g, g->sw->f_attn_dec, m->n_head, ATTN_SPLITS, 1, 128, pd);
                void *pm[] = { &g->xb2, &g->attn_part, &aa, &g->pos_dev, &sinks };
                KPARAMS_CHECK(k_attn_merge, pm);
                ok = ok && launch(g, g->sw->f_attn_merge, m->n_head, 1, 1, 128, pm);
            } else if (tile_attn_tcw(g, m, tn, hd, n_kv, &aa, sinks, &ok)) {
                // ran (or failed) on the tensor cores, a wide head
            } else if (tile_attn_tc(g, m, tn, hd, n_kv, &aa, sinks, &ok)) {
                // ran (or failed) on the tensor cores over the whole tile
            } else if (tile_attn_tiled(g, m, tn, hd, n_kv, &aa, sinks, &ok)) {
                // ran (or failed) as one launch over the whole tile
            } else {
                // one launch per ATT_COLS query columns over the shared score
                // scratch; set_pos left each sub-tile's start at pos_dev[s/ATT_COLS]
                for (int s = 0; s < tn && ok; s += ATT_COLS) {
                    int sn = tn - s < ATT_COLS ? tn - s : ATT_COLS;
                    CUdeviceptr qs = g->q + (size_t)s * q_dim * sizeof(float);
                    CUdeviceptr os = g->xb2 + (size_t)s * xdim * sizeof(float);
                    CUdeviceptr ps = g->pos_dev + (size_t)(s / ATT_COLS) * sizeof(int);
                    void *pa[] = { &qs, &g->kc, &g->vc, &g->att, &os, &aa, &ps, &sinks };
                    KPARAMS_CHECK(k_attn, pa);
                    ok = launch(g, g->sw->f_attn, m->n_head, sn, 1, 128, pa);
                }
            }
        }
        if (ok && tn > 1) ok = attn_dump(g, m, l, tn, hd, n_kv, q_dim, xdim, &aa, tcw0);
    }
    return ok;
}

// The output gate and the output projection with its adapter delta.
static bool tile_attn_out(gpu_t *g, model_t *m, layer_t *ly, int l, int tn,
                          int n_embd, int q_dim, int xdim) {
    bool ok = true;
    if (m->attn_gate_heads && ly->wq_gate) {
        // one sigmoid per head over its head_dim outputs (spark2_5)
        int gate_stride = q_dim, hd = model_head_dim(m, l);
        void *pg[] = { &g->xb2, &g->q35_gate, &q_dim, &hd, &xdim, &gate_stride };
        KPARAMS_CHECK(k_head_attn_gate, pg);
        ok = ok && launch(g, g->sw->f_head_gate, (q_dim + 255) / 256,
                          tn, 1, 256, pg);
    } else if (m->qwen35 || (m->attn_out_gate && ly->wq_gate)) {
        int gate_stride = q_dim;
        void *pg[] = { &g->xb2, &g->q35_gate, &q_dim, &xdim, &gate_stride };
        KPARAMS_CHECK(k_q35_attn_gate, pg);
        ok = ok && launch(g, g->sw->f_q35_gate, (q_dim + 255) / 256,
                          tn, 1, 256, pg);
    }

    if (m->deepseek2) {
        // each head's first mla_v_dim outputs (the rest is V's zero pad),
        // packed for attn_output as model.c's attn_output packs them
        int H = m->n_head, hd = model_head_dim(m, l), vd = m->mla_v_dim, pw = H * vd;
        int r = m->mla_kv_lora, rd = m->rope_dim, kvb = H * (hd - rd + vd);
        int mid = m->mla_absorb ? H * m->mla_qk : kvb;
        CUdeviceptr pv = g->mla_buf + sizeof(float) * (size_t)g->win *
                         (size_t)(r + rd + r + mid);
        if (m->mla_absorb) {
            // each head's output latent through its v-rows (R4.4.5 c2)
            int qn = m->mla_qk - rd;
            void *pa[] = { &g->xb2, &g->sw->mla_kvb[l], &pv, &H, &rd, &r, &qn, &vd, &xdim };
            KPARAMS_CHECK(k_mla_v_absorb, pa);
            ok = launch(g, g->sw->f_mla_v_absorb, (unsigned)((vd + 7) / 8), H, tn, 256, pa);
        } else {
            void *pp[] = { &g->xb2, &pv, &H, &hd, &vd, &xdim };
            KPARAMS_CHECK(k_mla_pack_v, pp);
            ok = launch(g, g->sw->f_mla_pack_v, (unsigned)((pw + 255) / 256), tn, 1, 256, pp);
        }
        return ok && enc_mv(g, m, ly->wo, pv, g->xb, pw, n_embd, g->sw->bo[l], tn, pw, xdim);
    }
    ok = ok && enc_mv(g, m, ly->wo, g->xb2, g->xb, q_dim, n_embd, g->sw->bo[l], tn, xdim, xdim)
            && enc_lora(g, l, LW_O, g->xb2, g->xb, q_dim, n_embd, tn, xdim, xdim);
    return ok;
}

// A branch's tail, the same after attention and after the FFN: its post-norm
// (when the layer has one), the granite muP scale, and the residual add, or
// the hyper-connection streams' combine.
static bool tile_branch_out(gpu_t *g, model_t *m, CUdeviceptr post_norm, int tn,
                            int xdim) {
    int n_embd = m->n_embd;
    bool ok = true;
    if (post_norm)
        ok = ok && enc_rmsnorm(g, g->xb, g->xb, post_norm, n_embd, m->post_norm_eps,
                               tn, xdim, xdim);
    if (m->resid_scale != 1.0f)  // granite muP branch scale
        ok = ok && enc_scale(g, g->xb, m->resid_scale, n_embd, tn, xdim);
    if (m->hyper_conn) ok = ok && gpu_hc_combine(g, m, g->xb, xdim, tn);
    else ok = ok && enc_add(g, g->x, g->xb, n_embd, tn, n_embd, xdim);
    return ok;
}

// The shared expert, the device twin of shexp_add, added into the routed
// experts' output.
static bool tile_shexp(gpu_t *g, model_t *m, layer_t *ly, int tn, int xdim,
                        bool micro) {
    int n_embd = m->n_embd;
    bool ok = true;
    // A microbatch uses the decode projections, not the tolerance-oriented
    // prefill GEMM, for the same shared FFN and its optional sigmoid gate.
    bool (*project)(gpu_t *, model_t *, gguf_tensor *, CUdeviceptr, CUdeviceptr,
                    int, int, CUdeviceptr, int, int, int) = micro ? enc_mv_batch : enc_mv;
    // the device twin of shexp_add:
    // out += sigmoid(gate_inp_shexp . in) * down(act(gate(in)) * up(in)),
    // or without the sigmoid where the file has no gate_inp_shexp
    int nf = m->n_ff_shexp;
    ok = ok && project(g, m, ly->w_up_shexp, g->shexp_in, g->shexp_u, n_embd, nf, 0, tn, xdim, nf)
            && project(g, m, ly->w_gate_shexp, g->shexp_in, g->shexp_g, n_embd, nf, 0, tn, xdim, nf)
            && enc_actmul(g, m, g->shexp_g, g->shexp_u, tn * nf)
            && project(g, m, ly->w_down_shexp, g->shexp_g, g->shexp_o, nf, n_embd, 0, tn, nf, n_embd);
    if (!ly->ffn_gate_inp_shexp)    // DeepSeek-style, ungated (R4.4.5 c0b)
        return ok && enc_add(g, g->xb, g->shexp_o, n_embd, tn, xdim, n_embd);
    ok = ok && project(g, m, ly->ffn_gate_inp_shexp, g->shexp_in, g->shexp_gate, n_embd, 1, 0, tn, xdim, 1);
    if (ok) {
        int vs = n_embd;
        void *pa[] = { &g->xb, &g->shexp_o, &g->shexp_gate, &n_embd, &xdim, &vs };
        KPARAMS_CHECK(k_axpy_sigmoid, pa);
        ok = launch(g, g->sw->f_axpy_sigmoid, (n_embd + 255) / 256, tn, 1, 256, pa);
    }
    return ok;
}

// The dense FFN's input projections: up alone for a gate-less FFN (relu2,
// xIELU), else gate and up, each with its adapter delta. The layer's own
// width (gemma-4 E2B varies it per layer); rows keep the model-wide stride
// m->n_ff, the widest layer, which the buffers are sized by.
static bool tile_ffn_in(gpu_t *g, model_t *m, layer_t *ly, int l, int tn, int xdim) {
    int n_embd = m->n_embd, nff = ly->n_ff;
    bool ok = true;
    if (!ly->w_gate) {
        ok = ok && enc_mv(g, m, ly->w_up, g->xb, g->hb,
                          n_embd, nff, 0, tn, xdim, m->n_ff)
                && enc_lora(g, l, LW_UP, g->xb, g->hb, n_embd, nff,
                            tn, xdim, m->n_ff);
    } else {
        ok = ok && enc_mv(g, m, ly->w_gate, g->xb, g->hb,
                          n_embd, nff, 0, tn, xdim, m->n_ff)
                && enc_lora(g, l, LW_GATE, g->xb, g->hb, n_embd, nff,
                            tn, xdim, m->n_ff);
        ok = ok && enc_mv_same_x(g, m, ly->w_up, g->xb, g->hb2,
                                 n_embd, nff, 0, tn, xdim, m->n_ff)
                && enc_lora(g, l, LW_UP, g->xb, g->hb2, n_embd, nff,
                            tn, xdim, m->n_ff);
    }
    return ok;
}

// The dense FFN's activation: relu2 or xIELU on a gate-less FFN, else the
// gated product. Over whole m->n_ff rows: on a narrower layer the columns
// past its width hold stale values nothing reads.
static bool tile_ffn_act(gpu_t *g, model_t *m, layer_t *ly, int l, int tn) {
    if (!ly->w_gate) {
        if (m->ffn_relu2)
            return enc_relu2(g, g->hb, tn * m->n_ff);
        return enc_xielu(g, g->hb, tn * m->n_ff,
                         m->xielu_an[l], m->xielu_ap[l],
                         m->xielu_b[l], m->xielu_eps[l]);
    }
    return enc_actmul(g, m, g->hb, g->hb2, tn * m->n_ff);
}

static bool fwd_tile(gpu_t *g, model_t *m, const int32_t *tokens, int tn,
                     int pos, bool want_logits, int l0, int l1) {
    (void)tokens; (void)pos;
    int n_embd = m->n_embd;
    int xdim = model_xdim(m, 0);
    for (int l = 0; l < m->n_layer; l++)
        if (model_q_dim(m, l) > xdim) xdim = model_q_dim(m, l);

    bool ok = true;
    prof_mark(g, -1);   // tile anchor: delta to the first group is charged below
    for (int l = l0; l < l1 && ok; l++) {
        layer_t *ly = &m->layers[l];
        bool local  = model_is_swa(m, l);
        int hd      = model_head_dim(m, l);
        int n_kv    = model_n_head_kv(m, l);
        int q_dim   = model_q_dim(m, l);
        int kv_dim  = model_kv_dim(m, l);

        // --remove-sublayer attn:N: the block has no attention, so its whole
        // branch (pre-norm, attention, post-norm, residual add) is skipped and
        // the residual passes through. It jumps past the branch only, unlike
        // the nemotron_h jump below, so the FFN dispatch that follows (host or
        // device experts, gemma's dual-branch FFN) still runs as it would.
        // The block's KV is not allocated: its per-layer KV width is 0.
        if (m->l_no_attn && m->l_no_attn[l]) goto attention_removed;
        // nemotron_h MLP-only block: its device FFN, or, for a nemotron_h_moe
        // block whose experts are on the host (--cpu-moe, R3.43a), the host
        // branch below that routes and runs them (model_moe_ffn_cpu)
        if (ly->skip_mixer) {
            if (ly->is_moe && moe_on_host(m, l) && !moe_hot_on(m, l)) goto attention_removed;
            goto mamba_mlp;
        }
        if (m->hyper_conn) {
            size_t hcd = (size_t)m->hc_count * n_embd;
            if (ly->ple4) {
                if (g->ple4_step) {
                    if (!ple4_apply(g, m, tokens[0], pos)) return false;
                } else {
                    if (cu.StreamSynchronize(g->stream) != 0 ||
                        cu.MemcpyDtoH(m->x_hc, g->x_hc, sizeof(float) * tn * hcd) != 0 ||
                        !model_ple4_block_host(m, l, tokens, tn, pos, NULL) ||
                        cu.MemcpyHtoD(g->x_hc, m->x_hc, sizeof(float) * tn * hcd) != 0)
                        return false;
                    g->ple4_host_rows += (uint64_t)tn;
                    g->ple4_barriers++;
                }
            }
            ok = ok && gpu_hc_mix(g, m, g->sw->hc_an[l], ly->hc_attn_down, ly->hc_attn_up,
                                  ly->hc_attn_inject, g->x_hc, g->xb, xdim, tn);
        } else
        ok = ok && enc_branch_in(g, m, g->sw->attn_norm[l], n_embd, tn, xdim);
        prof_mark(g, PH_NORM);
        if (ly->recurrent) {
            ok = ok && (m->qwen35
                        ? gpu_q35_recurrent(g, m, ly, l, tn, xdim)
                        : gpu_mamba2_recurrent(g, m, ly, l, tn, xdim));
            prof_mark(g, PH_MATVEC);
            goto attention_done;
        }
        // deepseek2 builds Q, K and V together from the latent pair
        if (m->deepseek2) ok = ok && tile_mla_project(g, m, ly, l, tn, n_embd, xdim);
        else ok = ok && tile_q(g, m, ly, l, tn, n_embd, xdim, hd, q_dim);
        // gemma4 E-series shared-KV layers project Q as usual but compute no
        // K/V: they attend over the cache an earlier layer filled, which the
        // aliased model_kv_byte_off() below already resolves to.
        bool owns_kv = model_kv_owner(m, l) == l;
        if (!owns_kv) goto kv_done;
        if (!m->deepseek2) ok = ok && tile_kv_proj(g, m, ly, l, tn, n_embd, xdim, kv_dim);
        prof_mark(g, PH_MATVEC);
        ok = ok && tile_kv_store(g, m, l, tn, pos, hd, n_kv, kv_dim);
    kv_done:
        if (g->sw->qn[l]) ok = ok && enc_qk_norm(g, m, g->q, g->sw->qn[l], m->n_head, hd, q_dim, tn, q_dim);
        prof_mark(g, PH_NORM);
        ok = ok && enc_rope_or_temp(g, m, g->q, m->n_head, tn, q_dim, l,
                                    pos, enc_rope);
        prof_mark(g, PH_ROPE);

        if ((l < m->n_layer || (l == m->n_layer && m->mtp_ready)) && ly->idx_wq)
            ok = ok && tile_qsa_prep(g, m, ly, l, tn, pos, n_embd, xdim);

        ok = ok && tile_attn(g, m, l, tn, pos, hd, n_kv, q_dim, xdim, local);
        prof_mark(g, PH_ATTN);

        ok = ok && tile_attn_out(g, m, ly, l, tn, n_embd, q_dim, xdim);
        prof_mark(g, PH_MATVEC);
    attention_done:
        ok = ok && tile_branch_out(g, m, g->sw->pan[l], tn, xdim);
        prof_mark(g, PH_ELEM);
    attention_removed:
        // nemotron_h SSM/attention blocks, and --remove-sublayer mlp:N
        if (ly->skip_ffn) goto mamba_tail;

        if (moe_hot_on(m, l) && g->sw->hot_bank[l]) {
            // RUNNER_MOE_HOT: the device norms and routes; the hot bank and
            // the host share the experts (gpu_moe_ffn_hot)
            ok = ok && enc_rmsnorm(g, g->x, g->xb, g->sw->ffn_norm[l], n_embd, m->rms_eps,
                                   tn, n_embd, xdim);
            prof_mark(g, PH_NORM);
            if (ok && g->route_trace) moe_trace_flush(g);
            ok = ok && gpu_moe_ffn_hot(g, m, ly, tn, xdim);
            if (ok && g->route_trace) moe_trace_flush(g);
            prof_mark(g, PH_HOSTMOE);
            goto ffn_done;
        }
        if (ly->is_moe && moe_on_host(m, l) && m->hyper_conn) {
            // qwen4exp: the device mixes the FFN input, the host runs the
            // routed + shared experts on that tile, the device scatters the
            // FFN output into the four streams
            ok = ok && gpu_hc_mix(g, m, g->sw->hc_fn[l], ly->hc_ffn_down, ly->hc_ffn_up,
                                  ly->hc_ffn_inject, g->x_hc, g->xb, xdim, tn);
            if (!ok) return false;
            prof_mark(g, PH_MATVEC);
            if (cu.StreamSynchronize(g->stream) != 0 ||
                cu.MemcpyDtoH(m->xb, g->xb, sizeof(float) * (size_t)tn * xdim) != 0 ||
                !model_moe_ffn_cpu_premixed(m, l, tn) ||
                cu.MemcpyHtoD(g->xb, m->xb, sizeof(float) * (size_t)tn * xdim) != 0)
                return false;
            prof_mark(g, PH_HOSTMOE);
            ok = ok && gpu_hc_combine(g, m, g->xb, xdim, tn);
            prof_mark(g, PH_MATVEC);
            continue;
        }
        if (ly->is_moe && moe_on_host(m, l)) {
            // Tensor-role boundary: attention has updated the residual and KV
            // on-device. Move only the small activation tile to the host, run
            // the sparse expert FFN against mmap-resident weights, and resume
            // the next layer on CUDA. This is the 30B-on-small-VRAM path.
            prof_mark(g, PH_MATVEC);
            if (cu.StreamSynchronize(g->stream) != 0 ||
                cu.MemcpyDtoH(m->x, g->x,
                              sizeof(float) * (size_t)tn * n_embd) != 0 ||
                !model_moe_ffn_cpu(m, l, tn) ||
                cu.MemcpyHtoD(g->x, m->x,
                              sizeof(float) * (size_t)tn * n_embd) != 0)
                return false;
            prof_mark(g, PH_HOSTMOE);
            continue;
        }

        if (ly->moe_gemma) {
            // dual-branch FFN norms itself off g->x (the un-normed residual)
            ok = ok && gpu_gemma_moe_ffn(g, m, ly, l, tn, xdim);
            prof_mark(g, PH_MATVEC);
            goto ffn_done;
        }
    mamba_mlp:
        if (m->hyper_conn)
            ok = ok && gpu_hc_mix(g, m, g->sw->hc_fn[l], ly->hc_ffn_down, ly->hc_ffn_up,
                                  ly->hc_ffn_inject, g->x_hc, g->xb, xdim, tn);
        else
        ok = ok && enc_branch_in(g, m, g->sw->ffn_norm[l], n_embd, tn, xdim);
        prof_mark(g, PH_NORM);
        if (ly->is_moe) {
            // The shared expert reads the normed input the routed experts
            // then overwrite, so it is copied first, in stream order on the
            // instance's stream: a decode graph records the copy, which the
            // synchronous cuMemcpyDtoD could not be. A driver without the
            // async call keeps the synchronous one (and the eager decode).
            bool shexp = ly->w_up_shexp && g->shexp_in;
            size_t shexp_bytes = sizeof(float) * (size_t)tn * xdim;
            if (shexp && (cu.MemcpyDtoDAsync
                              ? cu.MemcpyDtoDAsync(g->shexp_in, g->xb, shexp_bytes, g->stream)
                              : cu.MemcpyDtoD(g->shexp_in, g->xb, shexp_bytes)) != 0)
                return false;
            ok = ok && gpu_moe_ffn(g, m, ly, tn, xdim);  // writes FFN output into g->xb
            if (ok && shexp) ok = tile_shexp(g, m, ly, tn, xdim, false);
            prof_mark(g, PH_MATVEC);
        } else {
            ok = ok && tile_ffn_in(g, m, ly, l, tn, xdim);
            prof_mark(g, PH_MATVEC);
            ok = ok && tile_ffn_act(g, m, ly, l, tn);
            prof_mark(g, PH_ELEM);
            ok = ok && enc_mv(g, m, ly->w_down, g->hb, g->xb, ly->n_ff, n_embd, 0, tn, m->n_ff, xdim)
                    && enc_lora(g, l, LW_DOWN, g->hb, g->xb, ly->n_ff, n_embd, tn, m->n_ff, xdim);
            prof_mark(g, PH_MATVEC);
        }
    ffn_done:
        ok = ok && tile_branch_out(g, m, g->sw->pfn[l], tn, xdim);
    mamba_tail:
        ok = ok && enc_ple(g, m, ly, l, tn, xdim);
        if (ly->out_scale != 1.0f && ly->out_scale != 0.0f)
            // gemma4: whole-layer output scalar, applied after both residuals
            ok = ok && enc_scale(g, g->x, ly->out_scale, n_embd, tn, n_embd);
        prof_mark(g, PH_ELEM);
    }

    if (m->spec_want_all >= tn && tn <= m->spec_batch && l1 >= m->n_layer) {
        // speculative verify (model_forward_batch_keep): every row's head,
        // row r's logits at g->logits + r * n_vocab (gpu_spec_logits)
        if (m->hyper_conn)
            ok = ok && gpu_hc_mix(g, m, g->sw->hc_head_norm, m->hc_head_down, m->hc_head_up,
                                  NULL, g->x_hc, g->xb, xdim, tn);
        else
            ok = ok && enc_rmsnorm(g, g->x, g->xb, g->sw->out_norm, n_embd, m->rms_eps,
                                   tn, n_embd, xdim);
        prof_mark(g, PH_NORM);
        ok = ok && enc_mv(g, m, m->output, g->xb, g->logits, n_embd, m->n_vocab, 0, tn, xdim, m->n_vocab);
        prof_mark(g, PH_LOGITS);
    } else if (want_logits) {
        CUdeviceptr xlast = g->x + (size_t)(tn - 1) * n_embd * sizeof(float);
        if (m->hyper_conn) {
            // the final mixer is the output norm: last row of the wide residual
            CUdeviceptr xhl = g->x_hc + (size_t)(tn - 1) * m->hc_count * n_embd * sizeof(float);
            ok = ok && gpu_hc_mix(g, m, g->sw->hc_head_norm, m->hc_head_down, m->hc_head_up,
                                  NULL, xhl, g->xb, 0, 1);
        } else
        ok = ok && enc_rmsnorm(g, xlast, g->xb, g->sw->out_norm, n_embd, m->rms_eps,
                               1, 0, 0);
        prof_mark(g, PH_NORM);
        ok = ok && enc_mv(g, m, m->output, g->xb, g->logits, n_embd, m->n_vocab, 0, 1, 0, 0);
        prof_mark(g, PH_LOGITS);
    }
    return ok;
}

// ==========================================================================
// Cross-sequence decode microbatch
// ==========================================================================
// One decode step for N independent sequences in one pass over the weights.
// Almost nothing new is allocated: the batch adds the per-column positions,
// the two per-column KV base pointers and N rows of logits, and borrows the
// lead sequence's scratch, stream and graph slot. So a sequence must not be
// decoded both ways at once (the public API says so).
// Sequences are named per call, so membership can change every step
// (continuous batching): positions and KV pointers live in device memory, so
// changing them does not invalidate a graph, captured per microbatch width.
// The lead's adapter weights are shared across columns, not across model
// lifetimes. An identical reload may allocate new device addresses, so the
// generation (and the owning backend) matters even if the adapter ID is unchanged.
typedef struct {
    gpu_t *gpu;
    uint64_t generation, id;
} batch_lora_member;

struct gpu_batch {
    batch_lora_member *lora_members;
    bool        lora_changed_said;
    model_t   **seqs;              // borrowed: the caller owns these
    int         n;                 // sequences enrolled at create time
    gpu_t      *lead;              // whose scratch/stream/KV machinery is used
    gpu_weights *sw;
    int         n_vocab, n_embd, xdim;
    CUdeviceptr logits_n;          // [MVB][n_vocab]
    CUdeviceptr pos_d;             // [MVB] per-column position
    CUdeviceptr kcp_d, vcp_d;      // [MVB] per-column KV base pointers
    float      *h_logits;          // [MVB][n_vocab] host staging
    int         h_pos[MVB];
    uint64_t    h_kcp[MVB], h_vcp[MVB];
    // one captured graph per microbatch width: grid shapes and mv_args.batch
    // are baked in at capture, but positions and KV pointers are not, so a
    // graph stays valid across steps and across a change of membership
    CUgraph     graph[MVB + 1];
    CUgraphExec gexec[MVB + 1];
    bool        graph_bad;
    bool        moe_grouped, moe_limb;
    int         moe_renorm;
    const char *graph_why;      // why graph_bad was set by design (none: a failure set it)
    bool        graph_why_said;
    // R4.40.3: this step's columns [0, rope_split) are on the short factor set
    // (or a one-set model's only table), [rope_split, n) on the long one
    // (gpu_batch_decode orders them so). enc_rope_batch launches once per set
    // present, so the split is baked into a graph like its width: each width's
    // graph records the split it was captured with and is captured again when
    // a step's split differs. A one-set model's split is always its width.
    int         rope_split;
    int         graph_split[MVB + 1];
    // R3.82: this step's column c is the sequence whose device state col_g[c]
    // holds (qwen35's mixer steps each column's own recurrent state); how many
    // members took their pre-forward snapshot this call; whether the step got
    // past that preparation (from there a failure may have advanced every
    // member's state); and whether the last call failed so
    // (gpu_batch_failed_stepped)
    gpu_t      *col_g[MVB];
    int         q35_prepared;
    bool        q35_launched;
    bool        failed_stepped;
};

// enc_mv_batch reproduces the batch-1 result by launching the multi-column
// twin of the kernel the batch-1 path uses. A type with a decode GEMV but no
// width-classed twin has no such kernel: refuse the microbatch at create time
// and let the caller decode those sequences one at a time. The set is empty
// today; the check stays for the next type that grows a decode GEMV.
// Where there is no decode GEMV the batch-1 path runs f_mv, and f_mvb is its
// twin only where the _b kernel applies the same per-element weight in the
// same order: F32, F16 and BF16. Every quantized _b kernel folds the block
// scale into each term while its batch-1 partner keeps it outside the block
// sum: the same values in another association, so different bits. Those
// types batch via f_gemvb or decode one sequence at a time; it is not fixed
// in the kernel, because k_mv_*_b is also the prefill tile kernel and
// changing its arithmetic changes certified prefill.
// Q2_K's and Q3_K's _b tiles are term-exact too but are not admitted: they
// measured 0.17x to 0.63x of sequential decode. Q3_K batches through its
// k_gemv twin; Q2_K decodes its sequences one at a time.
static inline bool mvb_is_mv_twin(int type) {
    return type == T_F32 || type == T_F16 || type == T_BF16;
}

// Every f_gemvb is the twin of the batch-1 kernel enc_mv picks: f_gemv where a
// type has one (the K-quants, Q8_0, Q4_0, IQ4_XS), f_mv otherwise (BF16, MXFP4
// and the codebook i-quants' lane kernels).
static bool batch_mv_twin_ok(const gpu_t *g, const gguf_tensor *t) {
    if (!t) return true;
    int type = t->type;
    if (type < 0 || type >= KT_N) return false;
    if (!mv_twin_route(g, t, (int)t->ne[0], (int)t->ne[1])) return false;
    const gpu_weights *sw = g->sw;
    // the microbatch is at most MODEL_BATCH_MAX (8) columns: BW_4 and BW_8
    if (sw->f_gemvb[BW_4][type] && sw->f_gemvb[BW_8][type]) return true;
    return !sw->f_gemv[type] && mvb_is_mv_twin(type) && sw->f_mvb[type];
}

// Every member must be decodable in one launch against one weight upload:
// same shared weights, full offload (a partial split has to hand the boundary
// activation back to the CPU per sequence, which is a different kernel shape),
// and the batched kernels present. A no here is not a failure — the caller
// decodes these sequences one at a time, exactly as before.
// RUNNER_BATCH_QWEN35=0: qwen35 sequences decline the decode microbatch and
// decode one at a time, as before R3.82. Read once, when the process first
// creates a batch, and asked only then: a batch already created keeps
// batching, so it is set before the process starts (the server makes its
// batch at startup). It moves no byte: the microbatch gives every column the
// bits of its sequence decoded alone (test-cuda-batch-q35), which is why it
// sits in the inert set (compat.c).
static bool batch_q35_on(void) {
    static _Atomic int on = -1;
    if (on < 0) {
        const char *e = getenv("RUNNER_BATCH_QWEN35");
        on = !(e && *e && strcmp(e, "0") == 0);
    }
    return on == 1;
}

// R3.82.1: collect every distinct tensor type whose matvec lacks a width-classed
// batched kernel (or whose route is not twin-eligible) across the whole model so
// the decline reason names all missing types (e.g. "Q2_K, IQ1_M") at once.
typedef struct {
    int  no_kernel[KT_N];
    int  n_no_kernel;
    int  no_route[KT_N];
    int  n_no_route;
    bool unknown_type;
} batch_type_miss;

static void batch_miss_add(int *arr, int *cnt, int type) {
    for (int i = 0; i < *cnt; i++)
        if (arr[i] == type) return;
    if (*cnt < KT_N) arr[(*cnt)++] = type;
}

static void batch_check_tensor(const gpu_t *g, const gguf_tensor *t,
                               batch_type_miss *miss) {
    if (!t) return;
    int type = t->type;
    if (type < 0 || type >= KT_N) {
        miss->unknown_type = true;
        return;
    }
    const gpu_weights *sw = g->sw;
    bool has_kernel = (sw->f_gemvb[BW_4][type] && sw->f_gemvb[BW_8][type]) ||
                      (!sw->f_gemv[type] && mvb_is_mv_twin(type) && sw->f_mvb[type]);
    if (!has_kernel) {
        batch_miss_add(miss->no_kernel, &miss->n_no_kernel, type);
        return;
    }
    if (!mv_twin_route(g, t, (int)t->ne[0], (int)t->ne[1]))
        batch_miss_add(miss->no_route, &miss->n_no_route, type);
}

static bool batch_miss_any(const batch_type_miss *miss) {
    return miss->n_no_kernel > 0 || miss->n_no_route > 0 || miss->unknown_type;
}

static void batch_format_miss(const batch_type_miss *miss, char *why, size_t cap) {
    if (!why || !cap) return;
    bool missing_k = miss->n_no_kernel > 0 || miss->unknown_type;
    const char *prefix = missing_k
        ? "tensor types lack batched kernels: "
        : "tensor routes lack batched twins: ";
    const int *arr = missing_k ? miss->no_kernel : miss->no_route;
    int cnt = missing_k ? miss->n_no_kernel : miss->n_no_route;
    size_t pos = 0;
    int w = snprintf(why, cap, "%s", prefix);
    if (w > 0) pos = (size_t)w < cap ? (size_t)w : cap - 1;
    for (int i = 0; i < cnt && pos + 1 < cap; i++) {
        w = snprintf(why + pos, cap - pos, "%s%s", i ? ", " : "", ggml_type_name(arr[i]));
        if (w > 0) pos += (size_t)w < cap - pos ? (size_t)w : cap - pos - 1;
    }
    if (miss->unknown_type && pos + 1 < cap)
        snprintf(why + pos, cap - pos, "%sunknown", cnt ? ", " : "");
}

// A qwen35 recurrent layer in the microbatch: its four input projections, its
// output projection and the FFN take the width-classed twins, and the mixer
// itself is the solo step's kernels launched once per column
// (fwd_batch_q35_mixer), so it needs those kernels and nothing new.
static bool batch_q35_mixer_check(const gpu_t *g, const model_t *m, const layer_t *ly,
                                  batch_type_miss *miss, char *why, size_t why_cap) {
    if (!ly->wqkv || !ly->wq_gate || !ly->ssm_beta || !ly->ssm_alpha || !ly->ssm_out ||
        !ly->ssm_conv || !ly->w_gate || !ly->w_up || !ly->w_down) {
        if (why && why_cap)
            snprintf(why, why_cap, "qwen35 recurrent layer missing required projections");
        return false;
    }
    // the question the step asks (fwd_batch_q35_mixer, as gpu_q35_recurrent):
    // the whole-tile pair where recur_seq_admits takes it (RUNNER_CUDA_RECUR_SEQ,
    // the shape limits, both kernels loaded; the column-split delta1 only where
    // its own check passes, else the pair's delta), else the legacy pair
    if (!recur_seq_admits(g, m) && !(g->sw->f_q35_conv && g->sw->f_q35_delta)) {
        if (why && why_cap)
            snprintf(why, why_cap, "qwen35 recurrent mixer kernels not available");
        return false;
    }
    const gguf_tensor *ws[] = { ly->wqkv, ly->wq_gate, ly->ssm_beta, ly->ssm_alpha,
                                ly->ssm_out, ly->w_gate, ly->w_up, ly->w_down };
    for (size_t k = 0; k < sizeof(ws) / sizeof(*ws); k++)
        batch_check_tensor(g, ws[k], miss);
    return true;
}

// Adapter weights live per sequence. At batch creation compare the actual
// hooked tensors and effective scale, not the prefix-cache ID (which rounds
// the user scale and hashes the file). The lead's one copy is then sufficient
// for every column. Per-request borrowed adapters remain a host-only feature.
static const char *batch_lora_check(const model_t *m, const model_t *lead) {
    const gpu_t *g = m->gpu;
    if (m->lora_borrowed)
        return "borrowed LoRA adapter has no CUDA microbatch path";
    if (!!m->lora != !!lead->lora)
        return "slots have different LoRA adapters";
    if (!m->lora)
        return g->lora_a ? "LoRA device binding differs from the model" : NULL;
    if (!g->lora_a || !g->lora_b || !g->lora_r_of || !g->lora_scale ||
        !g->lora_t || g->win < BATCH_MAX_COLS ||
        g->lora_n != m->n_layer * LW_SLOTS ||
        !g->sw->f_lora_a || !g->sw->f_lora_b)
        return "LoRA device binding or scratch unavailable for microbatch";

    for (int l = 0; l < m->n_layer; l++) {
        bool recurrent = m->qwen35 && m->layers[l].recurrent;
        for (int sl = 0; sl < LW_SLOTS; sl++) {
            const float *a = NULL, *b = NULL, *la = NULL, *lb = NULL;
            int r = 0, ni = 0, no = 0, lr = 0, li = 0, lo = 0;
            float scale = 0.0f, ls = 0.0f;
            bool has = model_lora_slot(m, l, sl, &a, &b, &r, &scale, &ni, &no);
            size_t idx = (size_t)l * LW_SLOTS + (size_t)sl;
            if (!has) {
                if (g->lora_a[idx] || g->lora_b[idx])
                    return "LoRA device binding differs from the model";
            } else {
                // Exactly the sites of fwd_batch and fwd_batch_q35_mixer.
                bool covered = sl >= LW_GATE && sl <= LW_DOWN;
                if (recurrent) covered |= sl >= LW_QKV && sl <= LW_SSMO;
                else covered |= sl >= LW_Q && sl <= LW_O &&
                    ((sl != LW_K && sl != LW_V) || model_kv_owner(m, l) == l);
                if (!covered)
                    return "LoRA target has no CUDA microbatch projection";
                if (!g->lora_a[idx] || !g->lora_b[idx] || r > g->lora_r ||
                    r != g->lora_r_of[idx] ||
                    memcmp(&scale, &g->lora_scale[idx], sizeof scale))
                    return "LoRA device binding differs from the model";
            }
            if (m == lead) continue;
            bool lead_has = model_lora_slot(lead, l, sl, &la, &lb, &lr, &ls, &li, &lo);
            if (has != lead_has ||
                (has && (r != lr || ni != li || no != lo ||
                         memcmp(&scale, &ls, sizeof scale) ||
                         memcmp(a, la, sizeof(float) * (size_t)r * ni) ||
                         memcmp(b, lb, sizeof(float) * (size_t)r * no))))
                return "slots have different LoRA adapters or effective scales";
        }
    }
    return NULL;
}

// The fused indirect kernels carry the solo expert arithmetic, including the
// optional limb route. Only fully resident, untraced banks with the required
// scratch and supported layout can share that execution across requests.
static const char *batch_moe_check(const gpu_t *g, const model_t *m) {
    if (m->cpu_moe || m->moe_hot_n)
        return "MoE host-spilled experts (--cpu-moe) have no CUDA microbatch path";
    if (m->n_embd_ple > 0)
        return "MoE per-layer embeddings have no CUDA microbatch path";
    if (m->n_removed > 0)
        return "MoE removed sublayers have no CUDA microbatch path";
    if (m->qwen35 || m->lfm2 || m->granite_hybrid || m->nemotron_h)
        return "MoE hybrid token mixer has no CUDA sparse microbatch path";
    if (m->moe_latent > 0)
        return "latent MoE expert projections have no CUDA microbatch path";
    if (!model_moe_router_is_plain_any_norm(m)) {
        if (m->expert_gating != EXPERT_GATE_SOFTMAX)
            return "MoE router activation is not softmax (requires host gating)";
        if (m->n_expert_groups > 1)
            return "MoE router expert groups require host gating";
        return "MoE router weight scaling requires host gating";
    }
    if (!g->moe_fused_ok || !g->sw->f_moe_route || !g->sw->f_moe_actmul ||
        !g->sw->f_moe_gather || !g->sw->f_moe_sum_tile)
        return "MoE requires fused device expert routing (no eager or split-layout microbatch)";
    if (g->route_trace || g->replay_tab)
        return "MoE trace or replay requires sequential GPU forwards";
    if (m->n_expert < 1 || m->n_expert > MOE_ROUTE_MAX ||
        m->n_expert_used < 1 || m->n_expert_used > MOE_MAX_USED ||
        m->n_expert_used > m->n_expert || m->n_ff_exp < 1 ||
        g->win < MODEL_BATCH_MAX || !moe_micro_token_chunk(g->win, m->n_expert_used) ||
        !g->moe_gidx || !g->h_moe_gidx ||
        !g->moe_gath || !g->moe_hb || !g->moe_eout || !g->moe_sel ||
        !g->moe_selw || !g->moe_logits || (m->moe_gemma && !g->g_scr))
        return "MoE expert geometry or device scratch has no microbatch path";
    if (g->moe_limb_ok && (g->moe_lcols < g->win || !g->sw->f_moe_limb_quant ||
                           !g->sw->f_moe_limb_q4_0))
        return "MoE limb scratch or kernels unavailable for microbatch";
    for (int l = 0; l < m->n_layer; l++) {
        const layer_t *ly = &m->layers[l];
        if (ly->skip_mixer || ly->skip_ffn || (m->l_no_attn && m->l_no_attn[l]))
            return "MoE layer with omitted attention or FFN has no microbatch path";
        if (!ly->is_moe && !ly->moe_gemma) continue;
        if (!ly->is_moe || ly->moe_split ||
            !ly->ffn_gate_inp || !ly->ffn_down_exps || ly->exp_probs_b ||
            ly->n_expert < m->n_expert_used || ly->n_expert > m->n_expert ||
            (ly->n_ff_exp > 0 && ly->n_ff_exp != m->n_ff_exp))
            return "MoE layer layout or selection bias has no CUDA microbatch path";
        if (ly->moe_gemma) {
            if (!ly->ffn_gate_up_exps ||
                !g->sw->g_pn1 || !g->sw->g_prn2 || !g->sw->g_pn2 ||
                !g->sw->g_gis || !g->sw->g_dsc || !g->sw->g_pn1[l] ||
                !g->sw->g_prn2[l] || !g->sw->g_pn2[l] ||
                !g->sw->g_gis[l] || !g->sw->g_dsc[l])
                return "Gemma-4 MoE fused gate/up or branch norms unavailable for microbatch";
        } else {
            if (!ly->ffn_gate_exps || !ly->ffn_up_exps || !g->moe_hb2 ||
                !g->sw->moe_ones || !g->sw->gib || !g->sw->geb ||
                !g->sw->ueb || !g->sw->deb ||
                (ly->ffn_gate_inp_b && !g->sw->gib[l]) ||
                (ly->ffn_gate_exps_b && !g->sw->geb[l]) ||
                (ly->ffn_up_exps_b && !g->sw->ueb[l]) ||
                (ly->ffn_down_exps_b && !g->sw->deb[l]))
                return "MoE separate expert projection or bias binding unavailable for microbatch";
            if (ly->w_up_shexp || ly->w_gate_shexp || ly->w_down_shexp ||
                ly->ffn_gate_inp_shexp) {
                if (m->n_ff_shexp < 1 || !ly->w_up_shexp ||
                    !ly->w_gate_shexp || !ly->w_down_shexp ||
                    !g->shexp_in || !g->shexp_g || !g->shexp_u || !g->shexp_o ||
                    (ly->ffn_gate_inp_shexp && (!g->shexp_gate || !g->sw->f_axpy_sigmoid)))
                    return "MoE shared expert layout or scratch unavailable for microbatch";
            }
        }
        const gguf_tensor *w[] = {
            ly->moe_gemma ? ly->ffn_gate_up_exps : ly->ffn_gate_exps,
            ly->moe_gemma ? NULL : ly->ffn_up_exps, ly->ffn_down_exps,
        };
        for (size_t j = 0; j < sizeof(w)/sizeof(*w); j++)
            if (w[j] && (!moe_indirect_type_ok(w[j]->type) || !g->sw->f_moe_mv[w[j]->type]))
                return "MoE expert type lacks the solo indirect kernel";
    }
    return NULL;
}

// The same density threshold that the grouped exact prefill uses. Sparse
// decode (e.g. 64 picks across 128 experts) stays graphable; heavily reused
// banks use the existing by-expert GEMM twins instead. Decide at creation
// because the grouped path reads routing back and cannot capture a graph.
static bool batch_moe_groups(const gpu_t *g, const model_t *m) {
    return m->n_expert > 0 && g->moe_twin_ok && moe_twin_on(g, m) && !gpu_q8x_on() &&
           g->moe_slots && g->moe_gpos && g->moe_gsel &&
           g->h_moe_gsel && g->h_moe_gpos && g->h_moe_sel && g->h_moe_selw &&
           g->h_moe_gw && g->moe_gw && g->moe_dout && g->sw->f_moe_place &&
           (long)MODEL_BATCH_MAX * m->n_expert_used >= 4L * m->n_expert;
}

static bool batch_eligible(model_t **seqs, int n, gpu_t **lead_out,
                           char *why, size_t why_cap) {
    if (why && why_cap) why[0] = '\0';
    if (n < 1) {
        if (why && why_cap) snprintf(why, why_cap, "fewer than 1 slot");
        return false;
    }
    if (seqs[0] && seqs[0]->ink2) {
        if (why && why_cap)
            snprintf(why, why_cap, "Inkling 2 runs one stream at a time (no decode microbatch)");
        return false;
    }
    if (seqs[0] && seqs[0]->hyper_conn) {
        if (why && why_cap)
            snprintf(why, why_cap, "qwen4exp hyper-connections have no microbatch path");
        return false;
    }
    if (seqs[0] && seqs[0]->qsa) {
        if (why && why_cap)
            snprintf(why, why_cap, "qwen4exp sparse attention has no microbatch path");
        return false;
    }
    gpu_t *lead = NULL;
    for (int i = 0; i < n; i++) {
        model_t *m = seqs[i];
        if (!m || !m->gpu) {
            if (why && why_cap) snprintf(why, why_cap, "no GPU offload (CPU route)");
            return false;
        }
        gpu_t *g = m->gpu;
        if (m->gpu_layers < m->n_layer) {
            if (why && why_cap)
                snprintf(why, why_cap,
                         "partial GPU offload (%d/%d layers on GPU; microbatch requires full offload)",
                         m->gpu_layers, m->n_layer);
            return false;
        }
        // MoE projections do not carry the dense/mixer adapter hooks.
        // Keep adapted expert models sequential rather than drop a delta.
        if (m->lora && m->n_expert > 0) {
            if (why && why_cap)
                snprintf(why, why_cap, "LoRA adapter on MoE model has no CUDA microbatch path");
            return false;
        }
        // fwd_batch covers dense FFNs, Gemma-4's dual branch and standard
        // separate gate/up/down expert banks. It neither projects the
        // attention output gate nor skips rope on nope_on_full layers:
        // keep all of those on fwd_tile. qwen35 has a mixer path since R3.82
        // (fwd_batch_q35_mixer: each column the solo step's kernels on its
        // own sequence's state), off with RUNNER_BATCH_QWEN35=0; the Mamba-2
        // hybrids are still declined as a family: fwd_batch has no mixer
        // path for them and would hand a recurrent layer's NULL attention
        // weights to enc_mv_batch as dense tensors. NoPE-stepped models are
        // declined here too (enc_rope_batch ropes every layer), and so is any
        // attention temperature (mistral3's scales every layer's Q by a
        // per-position factor fwd_batch does not apply); the same check in
        // gpu_batch_decode stays as the runtime backstop.
        if (m->n_expert > 0 || m->moe_gemma) {
            const char *moe_why = batch_moe_check(g, m);
            if (moe_why) {
                if (why && why_cap) snprintf(why, why_cap, "%s", moe_why);
                return false;
            }
        }
        if (m->qwen35 && !batch_q35_on()) {
            if (why && why_cap) snprintf(why, why_cap, "disabled by RUNNER_BATCH_QWEN35=0");
            return false;
        }
        if (m->deepseek2) {
            if (why && why_cap)
                snprintf(why, why_cap, "DeepSeek-2 MLA architecture has no microbatch path");
            return false;
        }
        if (m->granite_hybrid || m->nemotron_h) {
            if (why && why_cap)
                snprintf(why, why_cap, "Mamba-2 hybrid architecture has no microbatch path");
            return false;
        }
        if (m->attn_out_gate) {
            if (why && why_cap)
                snprintf(why, why_cap, "attention output gate has no microbatch path");
            return false;
        }
        if (m->nope_on_full || m->no_rope_layer_step > 0) {
            if (why && why_cap)
                snprintf(why, why_cap, "NoPE layers have no microbatch path");
            return false;
        }
        if (m->attn_temp_scale != 0.0f) {
            if (why && why_cap)
                snprintf(why, why_cap, "per-position attention temperature has no microbatch path");
            return false;
        }
        // Each column rotates from its own set's table (enc_rope_batch,
        // R4.40.3). This runs once, when the batch is made: the members' sets
        // can change after it, so gpu_batch_decode reads them on every step
        // (the split, and a refusal of a table the device does not hold).
        if (g->rope_set < 0) {
            if (why && why_cap) snprintf(why, why_cap, "RoPE table not resident on device");
            return false;
        }
        if (!lead) lead = g;
        // one upload, one geometry: a member from a different registry entry
        // would index a different weight blob with this one's offsets
        else if (g->sw != lead->sw) {
            if (why && why_cap)
                snprintf(why, why_cap, "slots do not share one device weight upload");
            return false;
        }
        const char *lora_why = batch_lora_check(m, seqs[0]);
        if (lora_why) {
            if (why && why_cap) snprintf(why, why_cap, "%s", lora_why);
            return false;
        }
        if (m->n_expert > 0 && (g->moe_limb_ok != lead->moe_limb_ok ||
                             g->moe_renorm != lead->moe_renorm)) {
            if (why && why_cap) snprintf(why, why_cap, "MoE slots use different expert arithmetic routes");
            return false;
        }
        if (!g->sw->f_rope_seq || !g->sw->f_store_seq || !g->sw->f_attn_dec_seq) {
            if (why && why_cap)
                snprintf(why, why_cap, "microbatch CUDA kernels not available in this build");
            return false;
        }
        // Scan all layers and the output head so every tensor type lacking a
        // batched twin is reported together (R3.82.1(e)).
        batch_type_miss miss = {0};
        batch_check_tensor(g, m->output, &miss);
        for (int l = 0; l < m->n_layer; l++) {
            const layer_t *ly = &m->layers[l];
            if (m->qwen35 && ly->recurrent) {
                // R3.82: the mixer steps each column with the solo step's
                // kernels (fwd_batch_q35_mixer); its projections and the
                // FFN take the width-classed twins
                if (!batch_q35_mixer_check(g, m, ly, &miss, why, why_cap)) return false;
                continue;
            }
            // the decode attention the layer runs alone needs its twin here
            if (batch_attn_gqa(g, m, model_head_dim(m, l), model_n_head_kv(m, l)) < 0) {
                if (why && why_cap)
                    snprintf(why, why_cap,
                             "attention head geometry (head_dim=%d, n_head_kv=%d) has no microbatch kernel",
                             model_head_dim(m, l), model_n_head_kv(m, l));
                return false;
            }
            // qwen35's Q carries the output gate interleaved per head
            if (m->qwen35 && (!g->sw->f_q35_split || !g->sw->f_q35_gate)) {
                if (why && why_cap)
                    snprintf(why, why_cap, "qwen35 attention gate kernels not available");
                return false;
            }
            // A standard routed FFN has no dense gate/up/down tensors; its
            // expert stack was checked above. The dense and Gemma branches
            // still require all three (Apertus has no dense gate).
            bool routed = ly->is_moe && !ly->moe_gemma;
            if (!ly->wq || !ly->wo ||
                (!routed && (!ly->w_gate || !ly->w_up || !ly->w_down)) ||
                (model_kv_owner(m, l) == l && !ly->wk)) {
                if (why && why_cap)
                    snprintf(why, why_cap, "ungated or non-standard transformer layer has no microbatch path");
                return false;
            }
            const gguf_tensor *ws[] = { ly->wq, ly->wk, ly->wv, ly->wo,
                                        routed ? NULL : ly->w_gate,
                                        routed ? NULL : ly->w_up,
                                        routed ? NULL : ly->w_down,
                                        ly->is_moe ? ly->ffn_gate_inp : NULL,
                                        ly->w_gate_shexp, ly->w_up_shexp,
                                        ly->w_down_shexp, ly->ffn_gate_inp_shexp };
            for (size_t k = 0; k < sizeof(ws) / sizeof(*ws); k++)
                batch_check_tensor(g, ws[k], &miss);
        }
        if (batch_miss_any(&miss)) {
            batch_format_miss(&miss, why, why_cap);
            return false;
        }
    }
    *lead_out = lead;
    return true;
}

// D8 slice 4: the position grid. The mvt kernels parallelize over n_in
// alone, so a 1536-wide projection is six 256-thread blocks and most of the
// device idles; positions are the free second dimension, and the kernel's
// strided t loop makes ANY gridDim.y produce the same bytes, so this is a
// scheduling choice and never a numerical one. CUDA's grid.y limit is
// 65535; a window past that is covered by the stride.
static unsigned mvt_grid_y(int batch) {
    return batch > 65535 ? 65535u : (unsigned)(batch < 1 ? 1 : batch);
}

// ------------------------------------- adapter residency (D2 on CUDA)
// Called once, after model_lora_load has parsed the adapter and before any
// forward. Uploads A and B for every GPU-resident (layer, slot) that carries
// one and allocates the inner-projection scratch; a host layer is skipped
// (its host hook applies the same delta). Fails loudly: an unadapted model
// served quietly looks exactly like a weak adapter.
// A decode graph records the forward it captured, adapter launches included
// or not, so bind and unbind drop any graph captured before them and the
// next decode captures again.
static void lora_graphs_drop(gpu_t *g) {
    for (int i = 0; i < 2; i++) {
        if (g->gexec[i]) { cu.GraphExecDestroy(g->gexec[i]); g->gexec[i] = NULL; }
        if (g->graph[i]) { cu.GraphDestroy(g->graph[i]); g->graph[i] = NULL; }
    }
}

bool gpu_lora_bind(model_t *m) {
    gpu_t *g = m->gpu;
    if (!g) return false;
    if (!g->sw->f_lora_a || !g->sw->f_lora_b) {
        fprintf(stderr, "error: this build's embedded kernels have no "
                "adapter path; run with --gpu off\n");
        return false;
    }
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    g->lora_generation++;
    size_t n = (size_t)m->n_layer * LW_SLOTS;
    g->lora_n = (int)n;
    g->lora_a = calloc(n, sizeof(*g->lora_a));
    g->lora_b = calloc(n, sizeof(*g->lora_b));
    g->lora_r_of = calloc(n, sizeof(*g->lora_r_of));
    g->lora_scale = calloc(n, sizeof(*g->lora_scale));
    if (!g->lora_a || !g->lora_b || !g->lora_r_of || !g->lora_scale) {
        gpu_lora_unbind(m);
        return false;
    }
    int G = m->gpu_layers < m->n_layer ? m->gpu_layers : m->n_layer;
    size_t bytes = 0;
    for (int l = 0; l < G; l++) {
        for (int sl = 0; sl < LW_SLOTS; sl++) {
            const float *a = NULL, *b = NULL;
            int r = 0, n_in = 0, n_out = 0;
            float scale = 0.0f;
            if (!model_lora_slot(m, l, sl, &a, &b, &r, &scale, &n_in, &n_out))
                continue;
            if (r > LORA_R_DEV_MAX) {
                fprintf(stderr, "error: adapter rank %d exceeds the device "
                        "path's %d; run with --gpu off\n", r, LORA_R_DEV_MAX);
                gpu_lora_unbind(m);
                return false;
            }
            size_t na = sizeof(float) * (size_t)r * (size_t)n_in;
            size_t nb = sizeof(float) * (size_t)n_out * (size_t)r;
            size_t idx = (size_t)l * LW_SLOTS + (size_t)sl;
            const char *lora_oom = getenv("RUNNER_TEST_GPU_LORA_OOM");
            bool inject_oom = lora_oom && *lora_oom && strcmp(lora_oom, "0") != 0;
            if (inject_oom ||
                cu.MemAlloc(&g->lora_a[idx], na) != 0 ||
                cu.MemcpyHtoD(g->lora_a[idx], a, na) != 0 ||
                cu.MemAlloc(&g->lora_b[idx], nb) != 0 ||
                cu.MemcpyHtoD(g->lora_b[idx], b, nb) != 0) {
                fprintf(stderr, "error: cannot place the adapter in VRAM "
                        "(%.1f MB placed); run with --gpu off\n", bytes / 1e6);
                gpu_lora_unbind(m);
                return false;
            }
            g->lora_r_of[idx] = r;
            g->lora_scale[idx] = scale;
            if (r > g->lora_r) g->lora_r = r;
            bytes += na + nb;
        }
    }
    if (!g->lora_r) {          // adapter loaded, nothing on the device half
        gpu_lora_unbind(m);
        return true;
    }
    if (cu.MemAlloc(&g->lora_t,
                    sizeof(float) * (size_t)g->win * (size_t)g->lora_r) != 0) {
        fprintf(stderr, "error: cannot place the adapter scratch in VRAM; "
                "run with --gpu off\n");
        gpu_lora_unbind(m);
        return false;
    }
    lora_graphs_drop(g);       // a graph captured before the adapter lacks its launches
    fprintf(stderr, "gpu: adapter on device for %d block%s (%.1f MB VRAM)\n",
            G, G == 1 ? "" : "s", bytes / 1e6);
    return true;
}

void gpu_lora_unbind(model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g) return;
    if (g->lora_a || g->lora_b || g->lora_t || g->gexec[0] || g->gexec[1])
        cu.CtxSetCurrent(g->sw->ctx);
    lora_graphs_drop(g);       // a graph with the adapter's launches reads what is freed next
    lora_dev_release(g);
}

// ------------------- canonical-order forward matvec (R8.7.1 slice 1)
// y[row] = dot(W[row], x) in EXACTLY the association vec_dot uses under
// RUNNER_CANON_KERNELS, so the two agree bit for bit rather than closely.
// Synchronous and allocating its own scratch: this is the correctness and
// throughput primitive, not the integrated training forward, the same way
// gpu_mvt was before slices 2 to 4 consumed it.
//
// false = no backend, no kernel for this type (F32, F16, Q8_0, and since
// R12.1b Q4_0, Q4_K, Q5_K and Q6_K have a canonical order), or the tensor is
// not device-resident.
bool gpu_mvcanon(model_t *m, const gguf_tensor *w, const float *x, float *y,
                 int n_in, int n_out) {
    gpu_t *g = m->gpu;
    if (!g || !w || w->type >= KT_N || !g->sw->f_mvcanon[w->type]) return false;
    if (w->scale != 1.0f) return false;   // a scaled tensor is not this path
    CUdeviceptr weights = 0;
    uint64_t w_off = 0;
    if (!binding_find(g->sw, m, w, &weights, &w_off)) return false;
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    CUdeviceptr d_x = 0, d_y = 0;
    if (cu.MemAlloc(&d_x, sizeof(float) * (size_t)n_in) != 0) return false;
    if (cu.MemAlloc(&d_y, sizeof(float) * (size_t)n_out) != 0) {
        cu.MemFree(d_x);
        return false;
    }
    int row_bytes = (int)ggml_row_size(w->type, n_in);
    bool ok = cu.MemcpyHtoD(d_x, x, sizeof(float) * (size_t)n_in) == 0;
    if (ok) {
        void *p[] = { &weights, &d_x, &d_y, &n_in, &n_out, &w_off, &row_bytes };
        KPARAMS_CHECK(k_mvcanon_f16, p);
        KPARAMS_CHECK(k_mvcanon_f32, p);
        KPARAMS_CHECK(k_mvcanon_q4_0, p);
        KPARAMS_CHECK(k_mvcanon_q4_K, p);
        KPARAMS_CHECK(k_mvcanon_q5_K, p);
        KPARAMS_CHECK(k_mvcanon_q6_K, p);
        KPARAMS_CHECK(k_mvcanon_q8_0, p);
        // 8 lanes per row, 256 threads = 32 rows per block
        int threads = 256, rows = threads / 8;
        unsigned blocks = (unsigned)((n_out + rows - 1) / rows);
        ok = launch(g, g->sw->f_mvcanon[w->type], blocks, 1, 1, threads, p) &&
             cu.CtxSynchronize() == 0 &&
             cu.MemcpyDtoH(y, d_y, sizeof(float) * (size_t)n_out) == 0;
    }
    cu.MemFree(d_x);
    cu.MemFree(d_y);
    return ok;
}

// R6.62, test-only (gpu.h): one enc_mv of w over tn columns, so a test can
// compare a prompt's product with tn batch-1 calls on the route the device
// picks for each (split-K among them on qwen4exp)
bool gpu_test_mv(model_t *m, gguf_tensor *w, const float *x, float *y,
                 int n_in, int n_out, int tn) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || !w || tn < 1 || n_in < 1 || n_out < 1) return false;
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    size_t nx = (size_t)tn * n_in, ny = (size_t)tn * n_out;
    CUdeviceptr d_x = 0, d_y = 0;
    // x in whole MVT-column tiles. The float tile kernels (k_mv_f32_b,
    // k_mv_f16_b, k_mv_bf16_b) read every column of a tile whatever a.batch
    // and store only the batch's (MV_FMA, MV_TAIL_B): a caller owns whole
    // tiles. The engine's do, their x a plane of g->win columns, a multiple
    // of 64. An exact x of 17 columns was read 15 columns past its end, and
    // faulted on an RTX 5070 (R6.62's 1024-wide control).
    if (cu.MemAlloc(&d_x, sizeof(float) * (size_t)((tn + MVT - 1) / MVT * MVT) * n_in) != 0) return false;
    if (cu.MemAlloc(&d_y, sizeof(float) * ny) != 0) {
        cu.MemFree(d_x);
        return false;
    }
    bool ok = cu.MemcpyHtoD(d_x, x, sizeof(float) * nx) == 0 &&
              enc_mv(g, m, w, d_x, d_y, n_in, n_out, 0, tn, n_in, n_out) &&
              cu.CtxSynchronize() == 0 &&
              cu.MemcpyDtoH(y, d_y, sizeof(float) * ny) == 0;
    cu.MemFree(d_x);
    cu.MemFree(d_y);
    return ok;
}

// ------------------- transposed matvec for training (adaptation D8 slice 1)
// dx[t][i] += sum_j W[j][i]*dy[t][j] on the device, with the accumulator
// chain identical to the CPU trainer (start from dx, serial j, skip zero
// dy). Synchronous, allocates its scratch per call: this is the correctness
// and throughput primitive, not yet the integrated training path.
bool gpu_mvt(model_t *m, const gguf_tensor *w, const float *dy, float *dx,
             int n_in, int n_out, int batch) {
    gpu_t *g = m->gpu;
    if (!g || !w || w->type >= KT_N || !g->sw->f_mvt[w->type]) return false;
    CUdeviceptr weights = 0;
    uint64_t w_off = 0;
    if (!binding_find(g->sw, m, w, &weights, &w_off)) return false;
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    CUdeviceptr d_dy = 0, d_dx = 0;
    size_t ny = sizeof(float) * (size_t)batch * n_out;
    size_t nx = sizeof(float) * (size_t)batch * n_in;
    if (cu.MemAlloc(&d_dy, ny) != 0) return false;
    if (cu.MemAlloc(&d_dx, nx) != 0) { cu.MemFree(d_dy); return false; }
    bool ok = cu.MemcpyHtoD(d_dy, dy, ny) == 0 &&
              cu.MemcpyHtoD(d_dx, dx, nx) == 0;
    if (ok) {
        mv_args a = { n_in, n_out, w_off, 0, batch, n_out, n_in };
        CUdeviceptr bias = g->sw->dummy;
        void *p[] = { &weights, &d_dy, &d_dx, &a, &bias };
        KPARAMS_CHECK(k_mvt_bf16, p);
        KPARAMS_CHECK(k_mvt_f16, p);
        KPARAMS_CHECK(k_mvt_f32, p);
        KPARAMS_CHECK(k_mvt_q4_0, p);
        KPARAMS_CHECK(k_mvt_q4_K, p);
        KPARAMS_CHECK(k_mvt_q6_K, p);
        KPARAMS_CHECK(k_mvt_q8_0, p);
        int threads = 256;
        int blocks = (n_in + threads - 1) / threads;
        ok = launch(g, g->sw->f_mvt[w->type], blocks, mvt_grid_y(batch), 1,
                    threads, p) &&
             cu.CtxSynchronize() == 0 &&
             cu.MemcpyDtoH(dx, d_dx, nx) == 0;
    }
    cu.MemFree(d_dy);
    cu.MemFree(d_dx);
    return ok;
}

// ------------------- training GPU context
// --train keeps the model CPU-resident, but the backward's dominant
// primitive has a device twin that is bit-identical to the CPU chain. This
// context is its own CUDA state, independent of the serving backend: each
// weight tensor is uploaded once on first use (per-call uploads drowned the
// kernel win) and the dy/dx scratch is reused. A tensor that cannot go to
// the device stays on the CPU path, which produces the same bytes.

// A cached upload is known by the bytes it holds, not by the descriptor
// that pointed at them: a MoE expert reaches the backward as a view of the
// fused expert tensor (moe_expert_weight), built per call, so every expert
// of a layer arrives in a descriptor at the same address. Keyed by that
// address, the first expert's weights served every later expert.
typedef struct {
    const void *data;
    size_t      nbytes;
    CUdeviceptr dev;
} tg_slot;

// R8.21: the DeltaNet recurrence's device buffers (train_gpu_t.dn)
enum { DN_CV, DN_BETA, DN_DECAY, DN_STATE, DN_Y, DN_CKPT, DN_SB, DN_DY, DN_DQ,
       DN_DK, DN_DV, DN_DBETA, DN_DDEC, DN_NBUF };
// the attention backward's device buffers (train_gpu_t.ab)
enum { AB_K, AB_V, AB_Q, AB_DAO, AB_DQ, AB_DK, AB_DV, AB_P, AB_DS, AB_NBUF };

// A forward layer's recurrent state, kept on the device between the rounds
// of a step (known by its host buffer). at says which copy is current: the
// host's (upload it before the next round), the device's (the host's is
// stale until gpu_train_dn_pull), zero (a reset: clear the device copy), or
// lost (a device failure after the device copy was the only current one).
enum { TDN_AT_HOST, TDN_AT_DEV, TDN_AT_ZERO, TDN_AT_LOST };
typedef struct {
    const float *host;
    CUdeviceptr  dev;
    size_t       bytes;
    int          at;
} tdn_slot;

typedef struct {
    CUcontext   ctx;              // primary context, retained on device 0
    CUdevice    dev;
    CUmodule    mod;
    // R8.19 (kernels_train.cuh): the transposed product, the CPU chain's
    // bits, and the batch-invariant forward product, for every type the
    // CPU trainer decodes
    CUfunction  f_tmvt[KT_N], f_tmm[KT_N], f_tmmw[KT_N];
    // R8.20 attempt 3: the register-blocked forward product and its narrow
    // twin (one arithmetic, so either gives a column the same bits)
    CUfunction  f_tmmr[KT_N], f_tmmrn[KT_N];
    // the transposed product's register-blocked twins, --train-gpu only
    CUfunction  f_tmvtr[KT_N], f_tmvtrn[KT_N];
    // R8.21: the DeltaNet recurrence (k_tdn_fw, k_tdn_bw) and its buffers.
    // A recompute leaves its inputs and checkpoints there for the same
    // layer's reverse sweep; dn_owner names the recompute they belong to
    CUfunction  f_tdn_fw, f_tdn_bw;
    CUdeviceptr dn[DN_NBUF];
    size_t      dn_cap[DN_NBUF];
    const float *dn_owner;
    int         dn_T;
    bool        dn_noted;
    double      t_dn;             // RUNNER_TRAIN_PROF: wall inside the calls
    long        n_dn, n_dn_failed;   // the record: calls run, calls failed
    // R8.24.1 B1: a gated FFN's activation and its adjoint, host-chain twins
    CUfunction  f_tffn_fw, f_tffn_bw;
    CUfunction  f_trn_fw, f_trn_bw;     // R8.24.1 B2, rmsnorm and its adjoint
    CUfunction  f_trope;                // R8.24.1 B3, rope and its adjoint
    CUfunction  f_tkv;                  // R8.24.1 B8, the training K/V store
    CUfunction  f_tattn;                // R8.24.1 B4, the forward's attention
    int         tattn_dyn;              // the dynamic shared memory k_tattn may take, bytes
    CUfunction  f_tadd;                 // R8.24.1 B R0, the residual add
    // R8.24.1 B R1, the resident forward round: its planes (a round's rows),
    // the step's training K/V rows, and the frozen per-layer norm weights and
    // the rope tables on the device
    CUdeviceptr rp[9];
    size_t      rp_cap[9];
    CUdeviceptr res_k, res_v, res_fr, res_frl;
    size_t      res_k_cap, res_v_cap, res_fr_cap, res_frl_cap;
    int         res_T;
    double      t_res;                  // the resident rounds' wall time (the profile's device share)
    // R2: the step's tape on the device ([n_layer][T][n_embd], each layer's
    // input), dx across the backward's layers, and the backward's planes
    CUdeviceptr res_tape, res_dx, rb[15];
    size_t      res_tape_cap, res_dx_cap, rb_cap[15];
    struct rtab { CUdeviceptr an, fn, qn, kn; size_t an_c, fn_c, qn_c, kn_c; } *res_tab;
    int         res_tab_n;              // its layers (gpu_train_free drops each)
    CUfunction  f_thead;                // R8.24.1 B5, the head
    CUfunction  f_tadam;                // R8.24.1 B7, AdamW
    // R4 of the resident step: AdamW on the device. Its segments are the
    // sites' A and B in the host's table order (per layer Q K V O gate up
    // down, each A then B); the moments live in two arenas laid out so (OA_M
    // 0, OA_V 1) and are kept across steps. Each segment's offset and length
    // (floats) in them, its site and half (site * 2, + 1 for B), each site's
    // first segment (-1: none); the finite check's tables on the device (the
    // segments' gradient addresses, their lengths, its flag) and the
    // addresses as uploaded
    CUfunction  f_tscale, f_tfinite;
    CUdeviceptr oa[2], ot[3];
    size_t      oa_cap[2], ot_cap[3];
    uint64_t   *o_off, *o_len, *o_gptr;
    int        *o_seg_site, *o_site_seg;
    int         o_nseg;
    size_t      o_n;                    // the arenas' floats; 0 until laid out
    // R3 of the resident step: the head's planes for a round's scored rows
    // (RH_*), the output norm and the suppress list on the device (frozen:
    // up once), the round gpu_train_res_round last ran (the head reads its
    // final hidden there), and the head's rounds for the record of a test
    CUdeviceptr rh[12];
    size_t      rh_cap[12];
    bool        rh_frozen;
    int         res_last_pos, res_last_n;
    long        n_res_head;
    // R8.24.1 B6: the adapter at a site (k_tlora_t, _y, _tb, _ga, _gb, _dx)
    CUfunction  f_tlora[6];
    // R8.24.1 B: the device-resident FFN. The FFN sites' adapters for a
    // backward (A, B, ga, gb per layer and site: gate, up, down), and one set
    // of planes the layers reuse in turn (FB_*); model_need is every tensor's
    // bytes, which the arena must hold for the device FFN to run
    struct tsite {
        CUdeviceptr a, b, ga, gb;
        size_t cap_a, cap_b, cap_ga, cap_gb;
        int r, n_in, n_out;
        float s;
        bool live;
    } *site;
    int         n_site;
    CUdeviceptr fb[12];
    size_t      fb_cap[12];
    size_t      model_need;
    // the attention backward (k_tab_p, k_tab_dq, k_tab_dkv) and its buffers
    CUfunction  f_tab_p, f_tab_dq, f_tab_dkv;
    CUdeviceptr ab[AB_NBUF];
    size_t      ab_cap[AB_NBUF];
    long        n_ab, n_ab_failed;
    bool        ab_noted;
    double      t_ab;
    tdn_slot   *dn_slot;          // the forward's states, one a layer
    int         n_dn_slot, cap_dn_slot;
    CUdeviceptr dummy;            // zeroed no-bias operand
    tg_slot    *cache;
    int         n_cache, cap_cache;
    CUdeviceptr d_dy, d_dx;
    size_t      cap_dy, cap_dx;
    // R8.24.1: gpu_train_mm_parts' output rows, one buffer a part
    CUdeviceptr d_yp[GPU_MM_PARTS];
    size_t      cap_yp[GPU_MM_PARTS];
    // R8.24.1 A4: host ranges registered for the run (gpu_train_pin), and
    // the pinned blocks gpu_train_host_buf hands out, one a slot
    void      **pin_p;
    int         n_pin, cap_pin;
    size_t      pin_bytes;
    void       *hbuf[GPU_TRAIN_HBUF];
    size_t      hbuf_cap[GPU_TRAIN_HBUF];
    float      *h_x, *h_y;        // the forward's packed host rows
    size_t      cap_hx, cap_hy;
    // RUNNER_TRAIN_PROF: wall time inside the two calls (transfers and the
    // sync included) and their counts, since the last gpu_train_prof
    double      t_mm, t_mvt, k_mm, k_mvt;   // k_: the launch and its sync alone
    long        n_mm, n_mvt;
    size_t      vram_used, vram_budget;
    bool        budget_noted, budget_set;
    // one device arena of min(budget, the model's tensor bytes), reserved at
    // the start: a tensor fits or not by the budget and the order of first
    // use alone, never by what else holds memory later in the run
    CUdeviceptr arena;
    size_t      arena_size;
    // the tensors that stayed on the CPU (by host address), for the record:
    // which tensors fit decides the adapter's bits (their products take the
    // CPU's order), and the free VRAM at the run's start decides which fit
    const void **cpu_kept;
    int         n_cpu, cap_cpu;
    size_t      cpu_bytes;
} train_gpu_t;

bool gpu_train_init(model_t *m) {
    if (m->train_gpu) return true;
    m->train_gpu_err = 1;   // until a device is up: none usable
    if (!cu_load() || cu.Init(0) != 0) return false;
    int n = 0;
    if (cu.DeviceGetCount(&n) != 0 || n < 1) return false;
    train_gpu_t *t = calloc(1, sizeof(*t));
    if (!t) return false;
    if (cu.DeviceGet(&t->dev, 0) != 0 ||
        cu.PrimaryCtxRetain(&t->ctx, t->dev) != 0) {
        free(t);
        return false;
    }
    if (cu.CtxSetCurrent(t->ctx) != 0 ||
        !module_cc_ok(t->dev, GPU_CUDA_MIN_CC_MAJOR, GPU_CUDA_MIN_CC_MINOR,
                      "k_ptx_src (compute_75, training)") ||
        module_load_noted(&t->mod, k_ptx_src, "k_ptx_src (compute_75, training)") != 0 ||
        cu.MemAlloc(&t->dummy, 4) != 0 ||
        cu.MemsetD8(t->dummy, 0, 4) != 0) {
        cu.PrimaryCtxRelease(t->dev);
        free(t);
        return false;
    }
    static const struct { int type; const char *mvt, *mm, *mmw; } FNS[] = {
        { T_F32, "k_tmvt_f32", "k_tmm_f32", "k_tmmw_f32" },
        { T_F16, "k_tmvt_f16", "k_tmm_f16", "k_tmmw_f16" },
        { T_BF16, "k_tmvt_bf16", "k_tmm_bf16", "k_tmmw_bf16" },
        { T_Q8_0, "k_tmvt_q8_0", "k_tmm_q8_0", "k_tmmw_q8_0" },
        { T_Q4_0, "k_tmvt_q4_0", "k_tmm_q4_0", "k_tmmw_q4_0" },
        { T_Q4_1, "k_tmvt_q4_1", "k_tmm_q4_1", "k_tmmw_q4_1" },
        { T_Q5_0, "k_tmvt_q5_0", "k_tmm_q5_0", "k_tmmw_q5_0" },
        { T_Q5_1, "k_tmvt_q5_1", "k_tmm_q5_1", "k_tmmw_q5_1" },
        { T_Q2_K, "k_tmvt_q2_K", "k_tmm_q2_K", "k_tmmw_q2_K" },
        { T_Q3_K, "k_tmvt_q3_K", "k_tmm_q3_K", "k_tmmw_q3_K" },
        { T_Q4_K, "k_tmvt_q4_K", "k_tmm_q4_K", "k_tmmw_q4_K" },
        { T_Q5_K, "k_tmvt_q5_K", "k_tmm_q5_K", "k_tmmw_q5_K" },
        { T_Q6_K, "k_tmvt_q6_K", "k_tmm_q6_K", "k_tmmw_q6_K" },
        { T_IQ4_NL, "k_tmvt_iq4_nl", "k_tmm_iq4_nl", "k_tmmw_iq4_nl" },
        { T_IQ4_XS, "k_tmvt_iq4_xs", "k_tmm_iq4_xs", "k_tmmw_iq4_xs" },
        { T_IQ2_XXS, "k_tmvt_iq2_xxs", "k_tmm_iq2_xxs", "k_tmmw_iq2_xxs" },
        { T_IQ2_XS, "k_tmvt_iq2_xs", "k_tmm_iq2_xs", "k_tmmw_iq2_xs" },
        { T_IQ2_S, "k_tmvt_iq2_s", "k_tmm_iq2_s", "k_tmmw_iq2_s" },
        { T_IQ3_XXS, "k_tmvt_iq3_xxs", "k_tmm_iq3_xxs", "k_tmmw_iq3_xxs" },
        { T_IQ3_S, "k_tmvt_iq3_s", "k_tmm_iq3_s", "k_tmmw_iq3_s" },
        { T_IQ1_S, "k_tmvt_iq1_s", "k_tmm_iq1_s", "k_tmmw_iq1_s" },
        { T_IQ1_M, "k_tmvt_iq1_m", "k_tmm_iq1_m", "k_tmmw_iq1_m" },
        { T_MXFP4, "k_tmvt_mxfp4", "k_tmm_mxfp4", "k_tmmw_mxfp4" },
        { T_NVFP4, "k_tmvt_nvfp4", "k_tmm_nvfp4", "k_tmmw_nvfp4" },
        { T_Q2_0, "k_tmvt_q2_0", "k_tmm_q2_0", "k_tmmw_q2_0" },
    };
    if (cu.ModuleGetFunction(&t->f_tab_p, t->mod, "k_tab_p") != 0 ||
        cu.ModuleGetFunction(&t->f_tab_dq, t->mod, "k_tab_dq") != 0 ||
        cu.ModuleGetFunction(&t->f_tab_dkv, t->mod, "k_tab_dkv") != 0)
        t->f_tab_p = t->f_tab_dq = t->f_tab_dkv = NULL;
    if (cu.ModuleGetFunction(&t->f_tffn_fw, t->mod, "k_tffn_fw") != 0 ||
        cu.ModuleGetFunction(&t->f_tffn_bw, t->mod, "k_tffn_bw") != 0)
        t->f_tffn_fw = t->f_tffn_bw = NULL;
    if (cu.ModuleGetFunction(&t->f_trn_fw, t->mod, "k_trn_fw") != 0 ||
        cu.ModuleGetFunction(&t->f_trn_bw, t->mod, "k_trn_bw") != 0)
        t->f_trn_fw = t->f_trn_bw = NULL;
    if (cu.ModuleGetFunction(&t->f_trope, t->mod, "k_trope") != 0) t->f_trope = NULL;
    if (cu.ModuleGetFunction(&t->f_tkv, t->mod, "k_tkv_store") != 0) t->f_tkv = NULL;
    if (cu.ModuleGetFunction(&t->f_tadd, t->mod, "k_tadd") != 0) t->f_tadd = NULL;
    if (cu.ModuleGetFunction(&t->f_tattn, t->mod, "k_tattn") != 0) t->f_tattn = NULL;
    // k_tattn (the second reader's F1): its scores take 4 bytes a key of dynamic
    // shared memory beside its own static arrays (qs and two scalars, about
    // 2 KiB), and 12288 keys, the attention scope's largest span, are 48 KiB of
    // scores: past a block's default 48 KiB together. Opt in to the device's
    // per-block maximum less the kernel's static use (Turing's 64 KiB, the
    // minimum, holds it); a span past what the device gives declines.
    t->tattn_dyn = 48 * 1024 - 4096;   // without the attributes: under the default, with room
    if (t->f_tattn && cu.FuncGetAttribute && cu.FuncSetAttribute && cu.DeviceGetAttribute) {
        int st = 0, optin = 0;
        if (cu.FuncGetAttribute(&st, CU_FUNC_ATTR_STATIC_SMEM, t->f_tattn) == 0 &&
            cu.DeviceGetAttribute(&optin, CU_DEV_ATTR_SMEM_OPTIN, t->dev) == 0 && optin > st &&
            cu.FuncSetAttribute(t->f_tattn, CU_FUNC_ATTR_MAX_DYN_SMEM, optin - st) == 0)
            t->tattn_dyn = optin - st;
    }
    if (cu.ModuleGetFunction(&t->f_thead, t->mod, "k_thead") != 0) t->f_thead = NULL;
    if (cu.ModuleGetFunction(&t->f_tadam, t->mod, "k_tadam") != 0) t->f_tadam = NULL;
    if (cu.ModuleGetFunction(&t->f_tscale, t->mod, "k_tscale") != 0) t->f_tscale = NULL;
    if (cu.ModuleGetFunction(&t->f_tfinite, t->mod, "k_tfinite") != 0) t->f_tfinite = NULL;
    {
        static const char *const LN[6] = { "k_tlora_t", "k_tlora_y", "k_tlora_tb",
                                           "k_tlora_ga", "k_tlora_gb", "k_tlora_dx" };
        for (int i = 0; i < 6; i++)
            if (cu.ModuleGetFunction(&t->f_tlora[i], t->mod, LN[i]) != 0) {
                for (int k = 0; k < 6; k++) t->f_tlora[k] = NULL;
                break;
            }
    }
    if (cu.ModuleGetFunction(&t->f_tdn_fw, t->mod, "k_tdn_fw") != 0 ||
        cu.ModuleGetFunction(&t->f_tdn_bw, t->mod, "k_tdn_bw") != 0)
        t->f_tdn_fw = t->f_tdn_bw = NULL;
    for (size_t i = 0; i < sizeof(FNS) / sizeof(*FNS); i++) {
        if (cu.ModuleGetFunction(&t->f_tmvt[FNS[i].type], t->mod,
                                 FNS[i].mvt) != 0)
            t->f_tmvt[FNS[i].type] = NULL;
        if (cu.ModuleGetFunction(&t->f_tmm[FNS[i].type], t->mod,
                                 FNS[i].mm) != 0)
            t->f_tmm[FNS[i].type] = NULL;
        if (cu.ModuleGetFunction(&t->f_tmmw[FNS[i].type], t->mod,
                                 FNS[i].mmw) != 0)
            t->f_tmmw[FNS[i].type] = NULL;
        char nm[48];
        snprintf(nm, sizeof nm, "k_tmmr_%s", FNS[i].mm + 6);
        if (cu.ModuleGetFunction(&t->f_tmmr[FNS[i].type], t->mod, nm) != 0)
            t->f_tmmr[FNS[i].type] = NULL;
        snprintf(nm, sizeof nm, "k_tmmrn_%s", FNS[i].mm + 6);
        if (cu.ModuleGetFunction(&t->f_tmmrn[FNS[i].type], t->mod, nm) != 0)
            t->f_tmmrn[FNS[i].type] = NULL;
        snprintf(nm, sizeof nm, "k_tmvtr_%s", FNS[i].mm + 6);
        if (cu.ModuleGetFunction(&t->f_tmvtr[FNS[i].type], t->mod, nm) != 0)
            t->f_tmvtr[FNS[i].type] = NULL;
        snprintf(nm, sizeof nm, "k_tmvtrn_%s", FNS[i].mm + 6);
        if (cu.ModuleGetFunction(&t->f_tmvtrn[FNS[i].type], t->mod, nm) != 0)
            t->f_tmvtrn[FNS[i].type] = NULL;
    }
    size_t free_b = 0, total_b = 0;
    if (cu.MemGetInfo(&free_b, &total_b) != 0) free_b = 0;
    // leave a margin for the driver and anyone sharing the card. The budget
    // decides which weights the device holds and so the adapter's bits:
    // --train-gpu-budget names it, else the free memory measured here does,
    // and the record carries it either way
    size_t avail = free_b > (512u << 20) ? free_b - (512u << 20) : 0;
    if (m->train_gpu_budget) {
        if (m->train_gpu_budget > avail) {
            fprintf(stderr, "error: --train-gpu-budget %llu is more than "
                    "this device has free (%llu bytes, less a 512 MB "
                    "margin)\n", (unsigned long long)m->train_gpu_budget,
                    (unsigned long long)avail);
            m->train_gpu_err = 2;
            cu.MemFree(t->dummy);
            cu.ModuleUnload(t->mod);
            cu.PrimaryCtxRelease(t->dev);
            free(t);
            return false;
        }
        t->vram_budget = (size_t)m->train_gpu_budget;
        t->budget_set = true;
    } else {
        t->vram_budget = avail;
    }
    // the arena: no more than the model's tensors can use (a caller with
    // no model file, test-train-gpu, gets the budget it set)
    size_t need = 0;
    for (uint64_t i = 0; i < m->gf.n_tensors; i++)
        need += ((size_t)m->gf.tensors[i].nbytes + 255) & ~(size_t)255;
    if (!m->gf.n_tensors) need = t->vram_budget;
    t->model_need = need;
    t->arena_size = need < t->vram_budget ? need : t->vram_budget;
    if (t->arena_size && cu.MemAlloc(&t->arena, t->arena_size) != 0) {
        fprintf(stderr, "error: --train-gpu could not reserve %llu bytes "
                "on the device\n", (unsigned long long)t->arena_size);
        m->train_gpu_err = 2;
        cu.MemFree(t->dummy);
        cu.ModuleUnload(t->mod);
        cu.PrimaryCtxRelease(t->dev);
        free(t);
        return false;
    }
    char name[128] = "CUDA GPU";
    gpu_available(name, sizeof(name));
    fprintf(stderr, "train-gpu: %s, weights cached on first use (budget "
            "%.1f GB%s, %.1f GB reserved)\n", name, t->vram_budget / 1e9,
            t->budget_set ? ", --train-gpu-budget" : ", the free memory",
            t->arena_size / 1e9);
    m->train_gpu = t;
    m->train_gpu_err = 0;
    return true;
}

static void tg_drop(CUdeviceptr *buf, size_t *cap);
// the resident step's frozen per-layer norm copies, and their table
static void res_tab_drop(train_gpu_t *t) {
    for (int l = 0; t->res_tab && l < t->res_tab_n; l++) {
        struct rtab *r = &t->res_tab[l];
        tg_drop(&r->an, &r->an_c);
        tg_drop(&r->fn, &r->fn_c);
        tg_drop(&r->qn, &r->qn_c);
        tg_drop(&r->kn, &r->kn_c);
    }
    free(t->res_tab);
    t->res_tab = NULL;
    t->res_tab_n = 0;
}
void gpu_train_free(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    if (!t) return;
    if (cu.CtxSetCurrent(t->ctx) == 0) {
        if (t->arena) cu.MemFree(t->arena);
        tg_drop(&t->d_dy, &t->cap_dy);
        tg_drop(&t->d_dx, &t->cap_dx);
        for (int i = 0; i < GPU_MM_PARTS; i++) tg_drop(&t->d_yp[i], &t->cap_yp[i]);
        for (int i = 0; i < t->n_site; i++) {
            tg_drop(&t->site[i].a, &t->site[i].cap_a);
            tg_drop(&t->site[i].b, &t->site[i].cap_b);
            tg_drop(&t->site[i].ga, &t->site[i].cap_ga);
            tg_drop(&t->site[i].gb, &t->site[i].cap_gb);
        }
        for (size_t i = 0; i < sizeof t->fb / sizeof *t->fb; i++) tg_drop(&t->fb[i], &t->fb_cap[i]);
        // the resident step's planes (R1, R2) and the frozen per-layer copies
        for (size_t i = 0; i < sizeof t->rp / sizeof *t->rp; i++) tg_drop(&t->rp[i], &t->rp_cap[i]);
        for (size_t i = 0; i < sizeof t->rb / sizeof *t->rb; i++) tg_drop(&t->rb[i], &t->rb_cap[i]);
        for (size_t i = 0; i < sizeof t->rh / sizeof *t->rh; i++) tg_drop(&t->rh[i], &t->rh_cap[i]);
        tg_drop(&t->res_k, &t->res_k_cap);
        tg_drop(&t->res_v, &t->res_v_cap);
        tg_drop(&t->res_fr, &t->res_fr_cap);
        tg_drop(&t->res_frl, &t->res_frl_cap);
        tg_drop(&t->res_tape, &t->res_tape_cap);
        tg_drop(&t->res_dx, &t->res_dx_cap);
        res_tab_drop(t);
        for (int i = 0; i < 2; i++) tg_drop(&t->oa[i], &t->oa_cap[i]);   // R4's arenas
        for (int i = 0; i < 3; i++) tg_drop(&t->ot[i], &t->ot_cap[i]);
        for (int i = 0; i < t->n_pin; i++) cu.MemHostUnregister(t->pin_p[i]);
        for (int i = 0; i < GPU_TRAIN_HBUF; i++)
            if (t->hbuf[i]) cu.MemFreeHost(t->hbuf[i]);
        for (int i = 0; i < DN_NBUF; i++) tg_drop(&t->dn[i], &t->dn_cap[i]);
        for (int i = 0; i < t->n_dn_slot; i++) cu.MemFree(t->dn_slot[i].dev);
        for (int i = 0; i < AB_NBUF; i++) tg_drop(&t->ab[i], &t->ab_cap[i]);
        cu.MemFree(t->dummy);
        cu.ModuleUnload(t->mod);
    }
    cu.PrimaryCtxRelease(t->dev);
    free(t->res_tab);   // the host table, if the context could not be made current
    free(t->o_off); free(t->o_len); free(t->o_gptr); free(t->o_seg_site); free(t->o_site_seg);
    free(t->site);
    free(t->pin_p);
    free(t->cache);
    free(t->dn_slot);
    free(t->cpu_kept);
    free(t->h_x);
    free(t->h_y);
    free(t);
    m->train_gpu = NULL;
}

// a tensor the budget kept on the CPU, counted once
static void tg_kept(train_gpu_t *t, const gguf_tensor *w) {
    for (int i = 0; i < t->n_cpu; i++)
        if (t->cpu_kept[i] == w->data) return;
    if (t->n_cpu == t->cap_cpu) {
        int cap = t->cap_cpu ? t->cap_cpu * 2 : 64;
        const void **c = realloc(t->cpu_kept, sizeof(*c) * (size_t)cap);
        if (!c) return;
        t->cpu_kept = c;
        t->cap_cpu = cap;
    }
    t->cpu_kept[t->n_cpu++] = w->data;
    t->cpu_bytes += w->nbytes;
}

void gpu_train_placement(model_t *m, int *on_dev, size_t *dev_bytes,
                         int *on_cpu, size_t *cpu_bytes, size_t *budget,
                         bool *budget_set) {
    train_gpu_t *t = m->train_gpu;
    *on_dev = t ? t->n_cache : 0;
    *dev_bytes = t ? t->vram_used : 0;
    *on_cpu = t ? t->n_cpu : 0;
    *cpu_bytes = t ? t->cpu_bytes : 0;
    *budget = t ? t->vram_budget : 0;
    *budget_set = t && t->budget_set;
}

// R8.24.1 A4: a host range the run's copies read or write, registered with
// the driver once (steady copies at pinned speed: 23 to 28 GB/s against 11
// to 14 pageable on an RTX 5070 host) and unregistered by gpu_train_free.
// Registering per call costs more than it saves there, so this is for
// buffers that outlive the context. false: it stays pageable.
bool gpu_train_pin(model_t *m, void *p, size_t bytes) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !p || !bytes || !cu.MemHostRegister || !cu.MemHostUnregister)
        return false;
    if (t->n_pin == t->cap_pin) {
        int cap = t->cap_pin ? t->cap_pin * 2 : 8;
        void **np = realloc(t->pin_p, sizeof(*np) * (size_t)cap);
        if (!np) return false;
        t->pin_p = np;
        t->cap_pin = cap;
    }
    if (cu.CtxSetCurrent(t->ctx) != 0 || cu.MemHostRegister(p, bytes, 0) != 0)
        return false;
    t->pin_p[t->n_pin++] = p;
    t->pin_bytes += bytes;
    return true;
}

// R8.24.1 A4: slot's pinned block of at least bytes, the context's own and
// handed out again on the next call (what it held is not kept when it
// grows); NULL when none can be had, and the caller allocates as before.
void *gpu_train_host_buf(model_t *m, int slot, size_t bytes) {
    train_gpu_t *t = m->train_gpu;
    if (!t || slot < 0 || slot >= GPU_TRAIN_HBUF || !bytes ||
        !cu.MemAllocHost || !cu.MemFreeHost)
        return NULL;
    if (t->hbuf_cap[slot] >= bytes) return t->hbuf[slot];
    if (cu.CtxSetCurrent(t->ctx) != 0) return NULL;
    if (t->hbuf[slot]) cu.MemFreeHost(t->hbuf[slot]);
    t->hbuf[slot] = NULL;
    t->hbuf_cap[slot] = 0;
    // grown in whole MiB, so a slightly longer row does not allocate again
    size_t cap = (bytes + ((size_t)1 << 20) - 1) & ~(((size_t)1 << 20) - 1);
    if (cu.MemAllocHost(&t->hbuf[slot], cap) != 0) {
        t->hbuf[slot] = NULL;
        return NULL;
    }
    t->hbuf_cap[slot] = cap;
    return t->hbuf[slot];
}

// R8.24.1 B1: the twins on device rows (no sync): h = act(g)*u over n
// floats, and dg = dh*u*act'(g), du = dh*act(g)
static bool tffn_fw_launch(train_gpu_t *t, CUdeviceptr g, CUdeviceptr u,
                           CUdeviceptr h, int n, int act) {
    tffn_args a = { n, act };
    void *p[] = { &g, &u, &h, &a };
    KPARAMS_CHECK(k_tffn_fw, p);
    return t->f_tffn_fw &&
           cu.LaunchKernel(t->f_tffn_fw, (unsigned)((n + 255) / 256), 1, 1, 256,
                           1, 1, 0, NULL, p, NULL) == 0;
}
static bool tffn_bw_launch(train_gpu_t *t, CUdeviceptr g, CUdeviceptr u,
                           CUdeviceptr dh, CUdeviceptr dg, CUdeviceptr du,
                           int n, int act) {
    tffn_args a = { n, act };
    void *p[] = { &g, &u, &dh, &dg, &du, &a };
    KPARAMS_CHECK(k_tffn_bw, p);
    return t->f_tffn_bw &&
           cu.LaunchKernel(t->f_tffn_bw, (unsigned)((n + 255) / 256), 1, 1, 256,
                           1, 1, 0, NULL, p, NULL) == 0;
}

// R8.24.1 B6: one of the adapter kernels over its element count (no sync)
enum { TL_T, TL_Y, TL_TB, TL_GA, TL_GB, TL_DX };
static bool tlora_launch(train_gpu_t *t, int which, CUdeviceptr p0, CUdeviceptr p1,
                         CUdeviceptr p2, const tlora_args *a) {
    if (!t->f_tlora[which]) return false;
    long n = which == TL_T || which == TL_TB ? (long)a->nb * a->r
           : which == TL_Y  ? (long)a->nb * a->n_out
           : which == TL_GA ? (long)a->r * a->n_in
           : which == TL_GB ? (long)a->n_out * a->r : (long)a->nb * a->n_in;
    tlora_args av = *a;
    void *p[] = { &p0, &p1, &p2, &av };
    return cu.LaunchKernel(t->f_tlora[which], (unsigned)((n + 127) / 128), 1, 1, 128,
                           1, 1, 0, NULL, p, NULL) == 0;
}

// R8.24.1 B6, for the kernel gate: one site's adapter on host arrays (sent,
// run, brought back), the host's order of passes: y += s B (A x); tb = B^T dy;
// tf = A x; ga, gb accumulate; dx += s A^T tb. x and dx rows n_in apart, y and
// dy rows n_out apart. false: no context or no kernel in this PTX.
bool gpu_train_lora_check(model_t *m, int r, int n_in, int n_out, int nb, float s,
                          const float *A, const float *B, const float *x,
                          const float *dy, float *y, float *ga, float *gb, float *dx) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tlora[0] || r < 1 || nb < 1 || cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    size_t sz[10] = { (size_t)r * n_in, (size_t)n_out * r, (size_t)nb * n_in,
                      (size_t)nb * n_out, (size_t)nb * n_out, (size_t)r * n_in,
                      (size_t)n_out * r, (size_t)nb * n_in, (size_t)nb * r,
                      (size_t)nb * r };
    const float *src[8] = { A, B, x, dy, y, ga, gb, dx };
    CUdeviceptr d[10] = {0};
    bool ok = true;
    for (int i = 0; i < 10 && ok; i++) ok = cu.MemAlloc(&d[i], sizeof(float) * sz[i]) == 0;
    for (int i = 0; i < 8 && ok; i++)
        ok = cu.MemcpyHtoD(d[i], src[i], sizeof(float) * sz[i]) == 0;
    tlora_args a = { n_in, n_out, r, nb, n_in, n_out, s };
    // d: 0 A, 1 B, 2 x, 3 dy, 4 y, 5 ga, 6 gb, 7 dx, 8 t (then tf), 9 tb
    ok = ok && tlora_launch(t, TL_T, d[0], d[2], d[8], &a) &&
         tlora_launch(t, TL_Y, d[1], d[8], d[4], &a) &&
         tlora_launch(t, TL_TB, d[1], d[3], d[9], &a) &&
         tlora_launch(t, TL_T, d[0], d[2], d[8], &a) &&
         tlora_launch(t, TL_GA, d[9], d[2], d[5], &a) &&
         tlora_launch(t, TL_GB, d[3], d[8], d[6], &a) &&
         tlora_launch(t, TL_DX, d[0], d[9], d[7], &a) &&
         cu.CtxSynchronize() == 0 &&
         cu.MemcpyDtoH(y, d[4], sizeof(float) * sz[4]) == 0 &&
         cu.MemcpyDtoH(ga, d[5], sizeof(float) * sz[5]) == 0 &&
         cu.MemcpyDtoH(gb, d[6], sizeof(float) * sz[6]) == 0 &&
         cu.MemcpyDtoH(dx, d[7], sizeof(float) * sz[7]) == 0;
    for (int i = 0; i < 10; i++)
        if (d[i]) cu.MemFree(d[i]);
    return ok;
}

// R8.24.1 B2 (kernels_train.cuh k_trn_fw / k_trn_bw): a block a row, its
// chains run by one thread in the host's order, then the row's elements by
// the block. TRN_THREADS is the kernels' __launch_bounds__.
#define TRN_THREADS 128
static bool trn_fw_launch(train_gpu_t *t, CUdeviceptr x, CUdeviceptr w,
                          CUdeviceptr y, const trn_args *a) {
    trn_args aa = *a;
    void *p[] = { &x, &w, &y, &aa };
    KPARAMS_CHECK(k_trn_fw, p);
    return t->f_trn_fw && a->rows > 0 &&
           cu.LaunchKernel(t->f_trn_fw, (unsigned)a->rows, 1, 1, TRN_THREADS, 1, 1, 0,
                           NULL, p, NULL) == 0;
}
static bool trn_bw_launch(train_gpu_t *t, CUdeviceptr x, CUdeviceptr w,
                          CUdeviceptr dy, CUdeviceptr dx, const trn_args *a) {
    trn_args aa = *a;
    void *p[] = { &x, &w, &dy, &dx, &aa };
    KPARAMS_CHECK(k_trn_bw, p);
    return t->f_trn_bw && a->rows > 0 &&
           cu.LaunchKernel(t->f_trn_bw, (unsigned)a->rows, 1, 1, TRN_THREADS, 1, 1, 0,
                           NULL, p, NULL) == 0;
}

// R8.24.1 B2, for the kernel gate: the forward into y and the adjoint added
// into dx, on host rows (sent, run, brought back). false: no context or no
// kernel in this PTX.
bool gpu_train_rmsnorm_check(model_t *m, const trn_args *a, const float *x,
                             const float *w, const float *dy, float *y, float *dx) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_trn_fw || !t->f_trn_bw || a->n < 1 || a->rows < 1 ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    size_t last = (size_t)(a->rows - 1);
    size_t nx = sizeof(float) * (last * a->x_stride + a->n);
    size_t ny = sizeof(float) * (last * a->y_stride + a->n);
    size_t ndy = sizeof(float) * (last * a->dy_stride + a->n);
    size_t ndx = sizeof(float) * (last * a->dx_stride + a->n);
    size_t nw = sizeof(float) * (size_t)a->n;
    CUdeviceptr d[5] = {0};   // x, w, y, dy, dx
    size_t sz[5] = { nx, nw, ny, ndy, ndx };
    bool ok = true;
    for (int i = 0; i < 5 && ok; i++)
        if (i != 1 || w) ok = cu.MemAlloc(&d[i], sz[i]) == 0;
    ok = ok && cu.MemcpyHtoD(d[0], x, nx) == 0 && (!w || cu.MemcpyHtoD(d[1], w, nw) == 0) &&
         cu.MemsetD8(d[2], 0, ny) == 0 && cu.MemcpyHtoD(d[3], dy, ndy) == 0 &&
         cu.MemcpyHtoD(d[4], dx, ndx) == 0 &&
         trn_fw_launch(t, d[0], d[1], d[2], a) && trn_bw_launch(t, d[0], d[1], d[3], d[4], a) &&
         cu.CtxSynchronize() == 0 && cu.MemcpyDtoH(y, d[2], ny) == 0 &&
         cu.MemcpyDtoH(dx, d[4], ndx) == 0;
    for (int i = 0; i < 5; i++)
        if (d[i]) cu.MemFree(d[i]);
    return ok;
}

// R8.24.1 B3 (kernels_train.cuh k_trope): a thread a (position, pair), its
// angle's sin and cos once, then the pair in every head.
#define TROPE_THREADS 128
static bool trope_launch(train_gpu_t *t, CUdeviceptr v, CUdeviceptr fr,
                         const trope_args *a) {
    trope_args aa = *a;
    void *p[] = { &v, &fr, &aa };
    KPARAMS_CHECK(k_trope, p);
    size_t n = (size_t)a->T * (size_t)a->half_dim;
    return t->f_trope && n > 0 &&
           cu.LaunchKernel(t->f_trope, (unsigned)((n + TROPE_THREADS - 1) / TROPE_THREADS),
                           1, 1, TROPE_THREADS, 1, 1, 0, NULL, p, NULL) == 0;
}

// R8.24.1 B3, for the kernel gate: the rows sent, rotated in place, brought
// back. false: no context or no kernel in this PTX.
bool gpu_train_rope_check(model_t *m, const trope_args *a, const float *fr, float *v) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_trope || a->T < 1 || a->half_dim < 1 || a->n_heads < 1 ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    size_t nv = sizeof(float) * ((size_t)(a->T - 1) * a->stride +
                                 (size_t)a->n_heads * a->head_dim);
    size_t nf = sizeof(float) * (size_t)a->half_dim;
    CUdeviceptr dv = 0, df = 0;
    bool ok = cu.MemAlloc(&dv, nv) == 0 && cu.MemAlloc(&df, nf) == 0 &&
              cu.MemcpyHtoD(dv, v, nv) == 0 && cu.MemcpyHtoD(df, fr, nf) == 0 &&
              trope_launch(t, dv, df, a) && cu.CtxSynchronize() == 0 &&
              cu.MemcpyDtoH(v, dv, nv) == 0;
    if (dv) cu.MemFree(dv);
    if (df) cu.MemFree(df);
    return ok;
}

// R8.24.1 B8 (kernels_train.cuh k_tkv_store): a thread an element.
#define TKV_THREADS 256
static bool tkv_launch(train_gpu_t *t, CUdeviceptr src, CUdeviceptr dst, const tkv_args *a) {
    tkv_args aa = *a;
    void *p[] = { &src, &dst, &aa };
    KPARAMS_CHECK(k_tkv_store, p);
    size_t n = (size_t)a->rows * (size_t)a->n;
    return t->f_tkv && n > 0 && n <= 0x7fffffffu &&   // the kernel indexes in int
           cu.LaunchKernel(t->f_tkv, (unsigned)((n + TKV_THREADS - 1) / TKV_THREADS), 1, 1,
                           TKV_THREADS, 1, 1, 0, NULL, p, NULL) == 0;
}

// R8.24.1 B R0 (kernels_train.cuh k_tadd): a thread an element.
#define TADD_THREADS 256
static bool tadd_launch(train_gpu_t *t, CUdeviceptr x, CUdeviceptr y, const tadd_args *a) {
    tadd_args aa = *a;
    void *p[] = { &x, &y, &aa };
    KPARAMS_CHECK(k_tadd, p);
    size_t n = (size_t)a->rows * (size_t)a->n;
    return t->f_tadd && n > 0 && n <= 0x7fffffffu &&
           cu.LaunchKernel(t->f_tadd, (unsigned)((n + TADD_THREADS - 1) / TADD_THREADS), 1, 1,
                           TADD_THREADS, 1, 1, 0, NULL, p, NULL) == 0;
}
// R8.24.1 B R0, for the kernel gate: x (host rows) += y, sent, run, brought
// back. false: no context or no kernel in this PTX.
bool gpu_train_add_check(model_t *m, const tadd_args *a, float *x, const float *y) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tadd || a->rows < 1 || a->n < 1 || cu.CtxSetCurrent(t->ctx) != 0) return false;
    size_t last = (size_t)(a->rows - 1);
    size_t nx = sizeof(float) * (last * (size_t)a->x_stride + (size_t)a->n);
    size_t ny = sizeof(float) * (last * (size_t)a->y_stride + (size_t)a->n);
    CUdeviceptr dx = 0, dy = 0;
    bool ok = cu.MemAlloc(&dx, nx) == 0 && cu.MemAlloc(&dy, ny) == 0 &&
              cu.MemcpyHtoD(dx, x, nx) == 0 && cu.MemcpyHtoD(dy, y, ny) == 0 &&
              tadd_launch(t, dx, dy, a) && cu.CtxSynchronize() == 0 &&
              cu.MemcpyDtoH(x, dx, nx) == 0;
    if (dx) cu.MemFree(dx);
    if (dy) cu.MemFree(dy);
    return ok;
}

// R8.24.1 B8, for the kernel gate: a->rows rows of a->n host floats stored
// into dst's rows in the cache's kind (0 f16, 3 f32), dst sent first so the
// bytes between rows come back as they went. false: no context, no kernel in
// this PTX, or a kind the store does not cover.
bool gpu_train_kv_store_check(model_t *m, const tkv_args *a, const float *src,
                              unsigned char *dst) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tkv || a->rows < 1 || a->n < 1 || (a->kind != 0 && a->kind != 3) ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    size_t last = (size_t)(a->rows - 1);
    size_t ns = sizeof(float) * (last * (size_t)a->src_stride + (size_t)a->n);
    size_t nd = last * (size_t)a->row_bytes + (size_t)a->n * (a->kind == 3 ? 4 : 2);
    CUdeviceptr ds = 0, dd = 0;
    bool ok = cu.MemAlloc(&ds, ns) == 0 && cu.MemAlloc(&dd, nd) == 0 &&
              cu.MemcpyHtoD(ds, src, ns) == 0 && cu.MemcpyHtoD(dd, dst, nd) == 0 &&
              tkv_launch(t, ds, dd, a) && cu.CtxSynchronize() == 0 &&
              cu.MemcpyDtoH(dst, dd, nd) == 0;
    if (ds) cu.MemFree(ds);
    if (dd) cu.MemFree(dd);
    return ok;
}

// R8.24.1 B7 (kernels_train.cuh k_tadam): AdamW a thread an element
#define TADAM_THREADS 256
bool gpu_train_adam_check(model_t *m, const tadam_args *a, float *th, const float *g,
                          float *mo, float *vo) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tadam || a->n < 1 || cu.CtxSetCurrent(t->ctx) != 0) return false;
    size_t nb = sizeof(float) * (size_t)a->n;
    CUdeviceptr d[4] = {0};   // th, g, m, v
    bool ok = true;
    for (int i = 0; i < 4 && ok; i++) ok = cu.MemAlloc(&d[i], nb) == 0;
    ok = ok && cu.MemcpyHtoD(d[0], th, nb) == 0 && cu.MemcpyHtoD(d[1], g, nb) == 0 &&
         cu.MemcpyHtoD(d[2], mo, nb) == 0 && cu.MemcpyHtoD(d[3], vo, nb) == 0;
    if (ok) {
        tadam_args aa = *a;
        void *p[] = { &d[0], &d[1], &d[2], &d[3], &aa };
        KPARAMS_CHECK(k_tadam, p);
        unsigned blocks = (unsigned)((a->n + TADAM_THREADS - 1) / TADAM_THREADS);
        ok = cu.LaunchKernel(t->f_tadam, blocks, 1, 1, TADAM_THREADS, 1, 1, 0, NULL, p,
                             NULL) == 0 && cu.CtxSynchronize() == 0 &&
             cu.MemcpyDtoH(th, d[0], nb) == 0 && cu.MemcpyDtoH(mo, d[2], nb) == 0 &&
             cu.MemcpyDtoH(vo, d[3], nb) == 0;
    }
    for (int i = 0; i < 4; i++)
        if (d[i]) cu.MemFree(d[i]);
    return ok;
}
// R4 (kernels_train.cuh k_tscale): a thread an element
bool gpu_train_scale_check(model_t *m, float *g, size_t n, float f) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tscale || n < 1 || cu.CtxSetCurrent(t->ctx) != 0) return false;
    size_t nb = sizeof(float) * n;
    CUdeviceptr d = 0;
    bool ok = cu.MemAlloc(&d, nb) == 0 && cu.MemcpyHtoD(d, g, nb) == 0;
    if (ok) {
        unsigned long long nn = n;
        float ff = f;
        void *p[] = { &d, &nn, &ff };
        KPARAMS_CHECK(k_tscale, p);
        ok = cu.LaunchKernel(t->f_tscale, (unsigned)((n + TADAM_THREADS - 1) / TADAM_THREADS), 1, 1,
                             TADAM_THREADS, 1, 1, 0, NULL, p, NULL) == 0 &&
             cu.CtxSynchronize() == 0 && cu.MemcpyDtoH(g, d, nb) == 0;
    }
    if (d) cu.MemFree(d);
    return ok;
}

// R8.24.1 B5 (kernels_train.cuh k_thead): a block a row.
#define THEAD_THREADS 256
// R8.24.1 B5, for the kernel gate: the rows, targets, weights and suppressed
// ids sent, the head run, the rows (adjoints in place), the normalizers and
// the target logits brought back. false: no context or no kernel in this PTX.
bool gpu_train_head_check(model_t *m, const thead_args *a, float *z, const int32_t *targets,
                          const float *pos_w, const int32_t *suppress, double *lse,
                          float *z_target) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_thead || a->V < 1 || a->rows < 1 || a->stride < a->V ||
        a->n_suppress < 0 || cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    size_t nz = sizeof(float) * ((size_t)(a->rows - 1) * a->stride + a->V);
    size_t nr = (size_t)a->rows;
    CUdeviceptr d[7] = {0};   // z, th, targets, pos_w, suppress, lse, z_target
    size_t sz[7] = { nz, a->softcap > 0 ? nz : 0, sizeof(int32_t) * nr,
                     pos_w ? sizeof(float) * nr : 0,
                     sizeof(int32_t) * (size_t)a->n_suppress, sizeof(double) * nr,
                     sizeof(float) * nr };
    bool ok = true;
    for (int i = 0; i < 7 && ok; i++)
        if (sz[i]) ok = cu.MemAlloc(&d[i], sz[i]) == 0;
    ok = ok && cu.MemcpyHtoD(d[0], z, nz) == 0 &&
         cu.MemcpyHtoD(d[2], targets, sz[2]) == 0 &&
         (!pos_w || cu.MemcpyHtoD(d[3], pos_w, sz[3]) == 0) &&
         (!a->n_suppress || cu.MemcpyHtoD(d[4], suppress, sz[4]) == 0) &&
         cu.MemsetD8(d[5], 0, sz[5]) == 0 && cu.MemsetD8(d[6], 0, sz[6]) == 0;
    if (ok) {
        thead_args aa = *a;
        void *p[] = { &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &aa };
        KPARAMS_CHECK(k_thead, p);
        ok = cu.LaunchKernel(t->f_thead, (unsigned)a->rows, 1, 1, THEAD_THREADS, 1, 1, 0,
                             NULL, p, NULL) == 0 && cu.CtxSynchronize() == 0 &&
             cu.MemcpyDtoH(z, d[0], nz) == 0 && cu.MemcpyDtoH(lse, d[5], sz[5]) == 0 &&
             cu.MemcpyDtoH(z_target, d[6], sz[6]) == 0;
    }
    for (int i = 0; i < 7; i++)
        if (d[i]) cu.MemFree(d[i]);
    return ok;
}

// R8.24.1 B4 (kernels_train.cuh k_tattn): a block a (position, head); the
// span's probabilities in dynamic shared memory (T floats at most).
#define TATTN_THREADS 128
#define TATTN_MAX_HD 512
static bool tattn_launch(train_gpu_t *t, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr q,
                         CUdeviceptr ao, const tattn_args *a) {
    tattn_args aa = *a;
    void *p[] = { &kc, &vc, &q, &ao, &aa };
    KPARAMS_CHECK(k_tattn, p);
    // the scores of the longest span a query of this launch reads: its
    // window where one applies, else every row up to the chunk's last
    size_t rows = (size_t)a->pos0 + (size_t)a->T;
    size_t span = a->swa > 0 && (size_t)a->swa < rows ? (size_t)a->swa : rows;
    size_t dyn = sizeof(float) * span;
    return t->f_tattn && dyn <= (size_t)t->tattn_dyn &&
           cu.LaunchKernel(t->f_tattn, (unsigned)a->T, (unsigned)a->n_head, 1, TATTN_THREADS,
                           1, 1, (unsigned)dyn, NULL, p, NULL) == 0;
}

// R8.24.1 B4, for the kernel gate: K, V and q sent, the attention run, ao
// brought back. false: no context, no kernel in this PTX, or a shape or kind
// the kernel does not take (f16 and f32 rows; head width and span within its
// shared memory).
bool gpu_train_attn_fw_check(model_t *m, const tattn_args *a, const void *kc,
                             const void *vc, const float *q, float *ao) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tattn || a->T < 1 || a->hd < 1 || a->hd > TATTN_MAX_HD ||
        a->kv_mul < 1 || a->n_head % a->kv_mul || a->pos0 < 0 || a->pos0 + a->T > 12288 ||
        (a->kind_k != 0 && a->kind_k != 3) || (a->kind_v != 0 && a->kind_v != 3) ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    size_t rows = (size_t)a->pos0 + (size_t)a->T;   // every key a query of the chunk reads
    size_t nk = rows * a->k_row_b, nv = rows * a->v_row_b;
    size_t nq = sizeof(float) * (size_t)a->T * (size_t)a->q_dim;
    CUdeviceptr d[4] = {0};   // K, V, q, ao
    size_t sz[4] = { nk, nv, nq, nq };
    bool ok = true;
    for (int i = 0; i < 4 && ok; i++) ok = cu.MemAlloc(&d[i], sz[i]) == 0;
    ok = ok && cu.MemcpyHtoD(d[0], kc, nk) == 0 && cu.MemcpyHtoD(d[1], vc, nv) == 0 &&
         cu.MemcpyHtoD(d[2], q, nq) == 0 && cu.MemsetD8(d[3], 0, nq) == 0 &&
         tattn_launch(t, d[0], d[1], d[2], d[3], a) && cu.CtxSynchronize() == 0 &&
         cu.MemcpyDtoH(ao, d[3], nq) == 0;
    for (int i = 0; i < 4; i++)
        if (d[i]) cu.MemFree(d[i]);
    return ok;
}

// R8.24.1 B1, for the kernel gate: the twins over n host floats (sent, run,
// brought back). false: no context, no kernel in this PTX, or an activation
// the twins do not cover (ACT_SILU only).
bool gpu_train_ffn_check(model_t *m, int act, const float *g, const float *u,
                         const float *dh, float *h, float *dg, float *du, int n) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tffn_fw || !t->f_tffn_bw || act != ACT_SILU || n < 1 ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    size_t nb = sizeof(float) * (size_t)n;
    CUdeviceptr d[6] = {0};
    bool ok = true;
    for (int i = 0; i < 6 && ok; i++) ok = cu.MemAlloc(&d[i], nb) == 0;
    ok = ok && cu.MemcpyHtoD(d[0], g, nb) == 0 && cu.MemcpyHtoD(d[1], u, nb) == 0 &&
         cu.MemcpyHtoD(d[2], dh, nb) == 0 &&
         tffn_fw_launch(t, d[0], d[1], d[3], n, act) &&
         tffn_bw_launch(t, d[0], d[1], d[2], d[4], d[5], n, act) &&
         cu.CtxSynchronize() == 0 && cu.MemcpyDtoH(h, d[3], nb) == 0 &&
         cu.MemcpyDtoH(dg, d[4], nb) == 0 && cu.MemcpyDtoH(du, d[5], nb) == 0;
    for (int i = 0; i < 6; i++)
        if (d[i]) cu.MemFree(d[i]);
    return ok;
}

// the bytes the training contexts' scratch planes hold now (tg_scratch's, until
// tg_drop): gpu_train_free must bring it back to 0 (#935: the resident planes
// were never freed), and tests/test_lora_grad.c reads it after a free. Atomic:
// one context's trainer calls these from its own thread, but nothing stops two
// contexts in one process from doing so at once
static _Atomic size_t tg_live_bytes;
static bool tg_scratch(CUdeviceptr *buf, size_t *cap, size_t need) {
    if (*cap >= need) return true;
    if (*buf) { cu.MemFree(*buf); tg_live_bytes -= *cap; }
    *buf = 0;
    *cap = 0;
    if (cu.MemAlloc(buf, need) != 0) return false;
    *cap = need;
    tg_live_bytes += need;
    return true;
}
static void tg_drop(CUdeviceptr *buf, size_t *cap) {
    if (*buf) { cu.MemFree(*buf); tg_live_bytes -= *cap; }
    *buf = 0;
    *cap = 0;
}
size_t gpu_train_scratch_bytes(void) { return tg_live_bytes; }

// The tensor's device copy, uploaded on its first use and cached for the
// run; 0 when it does not fit the budget (it then stays on the CPU, for the
// whole run: the budget only fills). Known by host address and size, so the
// host bytes must outlive the context (a mapped model file's do); a buffer
// freed and handed out again at the same address would hit the old copy.
static CUdeviceptr tg_weights(train_gpu_t *t, const gguf_tensor *w) {
    for (int i = 0; i < t->n_cache; i++)
        if (t->cache[i].data == w->data && t->cache[i].nbytes == w->nbytes)
            return t->cache[i].dev;
    size_t span = ((size_t)w->nbytes + 255) & ~(size_t)255;
    if (t->vram_used + span > t->arena_size) {
        if (!t->budget_noted) {
            t->budget_noted = true;
            fprintf(stderr, "train-gpu: VRAM budget reached after %.1f "
                    "GB, remaining tensors train on the CPU (the adapter's "
                    "bits depend on this split; the record names it)\n",
                    t->vram_used / 1e9);
        }
        tg_kept(t, w);
        return 0;
    }
    if (t->n_cache == t->cap_cache) {
        int cap = t->cap_cache ? t->cap_cache * 2 : 64;
        tg_slot *c = realloc(t->cache, sizeof(tg_slot) * (size_t)cap);
        if (!c) return 0;
        t->cache = c;
        t->cap_cache = cap;
    }
    CUdeviceptr weights = t->arena + t->vram_used;
    if (cu.MemcpyHtoD(weights, w->data, w->nbytes) != 0) return 0;
    t->cache[t->n_cache].data = w->data;
    t->cache[t->n_cache].nbytes = w->nbytes;
    t->cache[t->n_cache].dev = weights;
    t->n_cache++;
    t->vram_used += span;
    return weights;
}

static bool train_mvt(train_gpu_t *t, const gguf_tensor *w, const float *dy,
                      float *dx, int n_in, int n_out, int nb, bool dev,
                      bool zero);
static bool tmvt_launch(train_gpu_t *t, const gguf_tensor *w, CUdeviceptr weights,
                        CUdeviceptr d_dy, CUdeviceptr d_dx, int n_in, int n_out,
                        int nb, bool dev);

static bool train_mvt_call(model_t *m, const gguf_tensor *w, const float *dy,
                           float *dx, int n_in, int n_out, int nb, bool zero) {
    train_gpu_t *t = m->train_gpu;
    // the kernel reads raw rows: a scaled tensor (stored * scale) is the
    // CPU chain's, which multiplies the decoded row first
    if (!t || !w || w->scale != 1.0f || w->type >= KT_N || !t->f_tmvt[w->type])
        return false;
    double t0 = plat_now();
    bool ok = train_mvt(t, w, dy, dx, n_in, n_out, nb, m->train_dev, zero);
    t->t_mvt += plat_now() - t0;
    t->n_mvt += ok;
    return ok;
}

bool gpu_train_mvt(model_t *m, const gguf_tensor *w, const float *dy,
                   float *dx, int n_in, int n_out, int nb) {
    return train_mvt_call(m, w, dy, dx, n_in, n_out, nb, false);
}

bool gpu_train_mvt0(model_t *m, const gguf_tensor *w, const float *dy,
                    float *dx, int n_in, int n_out, int nb) {
    return train_mvt_call(m, w, dy, dx, n_in, n_out, nb, true);
}

// NemoChonk trains on the CPU route on CUDA builds (--train-gpu is Metal's for it)
long gpu_train_mvt_done(model_t *m) { (void)m; return 0; }

bool gpu_train_nc_mxfp4(model_t *m, const gguf_tensor *w, const void *xq, int rows, float *y, int n_in, int n_out,
                        bool act) {
    (void)m; (void)w; (void)xq; (void)rows; (void)y; (void)n_in; (void)n_out; (void)act;
    return false;
}

static bool train_mvt(train_gpu_t *t, const gguf_tensor *w, const float *dy,
                      float *dx, int n_in, int n_out, int nb, bool dev,
                      bool zero) {
    if (cu.CtxSetCurrent(t->ctx) != 0) return false;
    CUdeviceptr weights = tg_weights(t, w);
    if (!weights) return false;
    size_t ny = sizeof(float) * (size_t)nb * n_out;
    size_t nx = sizeof(float) * (size_t)nb * n_in;
    if (!tg_scratch(&t->d_dy, &t->cap_dy, ny) ||
        !tg_scratch(&t->d_dx, &t->cap_dx, nx))
        return false;
    // a zero start is cleared on the device (all-zero bytes are +0.0f, what
    // the caller holds), not sent
    if (cu.MemcpyHtoD(t->d_dy, dy, ny) != 0 ||
        (zero ? cu.MemsetD8(t->d_dx, 0, nx) : cu.MemcpyHtoD(t->d_dx, dx, nx)) != 0)
        return false;
    double k0 = plat_now();
    if (!tmvt_launch(t, w, weights, t->d_dy, t->d_dx, n_in, n_out, nb, dev) ||
        cu.CtxSynchronize() != 0)
        return false;
    t->k_mvt += plat_now() - k0;
    return cu.MemcpyDtoH(dx, t->d_dx, nx) == 0;
}

// One transposed product's launch, dy and dx on the device (no sync):
// dx[t][i] += sum_j W[j][i] dy[t][j].
// --train-gpu takes the register-blocked twins (k_tmvtr past 32 columns,
// k_tmvtrn up to them); the assist (RUNNER_TRAIN_GPU=1) keeps k_tmvt, the
// CPU chain's bits. RUNNER_TRAIN_MVT_KERNEL=chain takes k_tmvt in device
// mode too, for comparison (read per call, like RUNNER_TRAIN_MM_KERNEL).
static bool tmvt_launch(train_gpu_t *t, const gguf_tensor *w, CUdeviceptr weights,
                        CUdeviceptr d_dy, CUdeviceptr d_dx, int n_in, int n_out,
                        int nb, bool dev) {
    mv_args a = { n_in, n_out, 0, 0, nb, n_out, n_in };
    void *p[] = { &weights, &d_dy, &d_dx, &a, &t->dummy };
    const char *ke = getenv("RUNNER_TRAIN_MVT_KERNEL");
    bool tile = dev && !(ke && !strcmp(ke, "chain")) && t->f_tmvtr[w->type] &&
                t->f_tmvtrn[w->type];
    CUfunction f;
    unsigned blocks, rows, threads;
    if (tile) {
        int ncb = nb > 2 * TMR_BNN ? TMR_BN : TMR_BNN;
        f = ncb == TMR_BN ? t->f_tmvtr[w->type] : t->f_tmvtrn[w->type];
        blocks = (unsigned)((n_in + TMR_BM - 1) / TMR_BM);
        rows = (unsigned)((nb + ncb - 1) / ncb);
        threads = TMR_KS * 64;
    } else {
        f = t->f_tmvt[w->type];
        blocks = (unsigned)((n_in + TV_IT - 1) / TV_IT);
        rows = (unsigned)((nb + TV_TT - 1) / TV_TT);
        threads = TV_IT * TV_TT / 8;
    }
    return cu.LaunchKernel(f, blocks, rows, 1, threads, 1, 1, 0, NULL, p, NULL) == 0;
}

static bool tg_host(float **buf, size_t *cap, size_t n) {
    if (*cap >= n) return true;
    float *b = realloc(*buf, sizeof(float) * n);
    if (!b) return false;
    *buf = b;
    *cap = n;
    return true;
}

static bool train_mm(train_gpu_t *t, const gguf_tensor *w, const float *x,
                     int x_stride, float *y, int y_stride, int n_in, int n_out,
                     const float *bias, int nb);

bool gpu_train_mm(model_t *m, const gguf_tensor *w, const float *x,
                  int x_stride, float *y, int y_stride, int n_in, int n_out,
                  const float *bias, int nb) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !w || nb < 1 || w->scale != 1.0f || w->type >= KT_N ||
        !t->f_tmm[w->type])
        return false;
    double t0 = plat_now();
    bool ok = train_mm(t, w, x, x_stride, y, y_stride, n_in, n_out, bias, nb);
    t->t_mm += plat_now() - t0;
    t->n_mm += ok;
    return ok;
}

void gpu_train_prof(model_t *m, double *t_mm, long *n_mm, double *t_mvt,
                    long *n_mvt, double *k_mm, double *k_mvt) {
    train_gpu_t *t = m->train_gpu;
    *t_mm = t ? t->t_mm : 0;
    *n_mm = t ? t->n_mm : 0;
    *t_mvt = t ? t->t_mvt : 0;
    *n_mvt = t ? t->n_mvt : 0;
    *k_mm = t ? t->k_mm : 0;
    *k_mvt = t ? t->k_mvt : 0;
    if (t) {
        t->t_mm = t->t_mvt = t->k_mm = t->k_mvt = 0;
        t->n_mm = t->n_mvt = 0;
    }
}

double gpu_train_dev_wall(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    return t ? t->t_mm + t->t_mvt + t->t_dn + t->t_ab + t->t_res : 0;
}

// ------------------- R8.21: the DeltaNet recurrence of a training step
// (kernels_train.cuh k_tdn_fw / k_tdn_bw). The shapes the kernels take: a
// head as wide as its key group, a whole number of TDN_ROWS rows, at most
// TDN_MAX_HV; anything else stays on the CPU (decided by the model's shape,
// so the same for every call of a run).
static bool tdn_shape_ok(const tdn_args *a) {
    return a->T >= 1 && a->C >= 1 && a->nh >= 1 && a->ng >= 1 &&
           a->hv == a->sk && a->hv >= TDN_ROWS && a->hv % TDN_ROWS == 0 &&
           a->hv <= TDN_MAX_HV;
}

bool gpu_train_dn_ok(model_t *m, const tdn_args *a) {
    train_gpu_t *t = m->train_gpu;
    return t && t->f_tdn_fw && t->f_tdn_bw && tdn_shape_ok(a);
}

// A call that failed on the device leaves that part of the step to the
// CPU, which the caller does; say so once, so a run whose values mix the
// two is never silent about it.
static void tdn_note(train_gpu_t *t, const char *what) {
    if (t->dn_noted) return;
    t->dn_noted = true;
    fprintf(stderr, "train-gpu: the DeltaNet recurrence's %s failed on the "
            "device and ran on the CPU (this run's values mix the two)\n", what);
}

static bool tdn_buf(train_gpu_t *t, int i, size_t need) {
    return tg_scratch(&t->dn[i], &t->dn_cap[i], need);
}

// the device copy of the forward state at host, made on first use (the
// host's copy current); a host buffer of another size at the same address
// is a new state
static tdn_slot *tdn_slot_for(train_gpu_t *t, const float *host, size_t bytes) {
    for (int i = 0; i < t->n_dn_slot; i++) {
        tdn_slot *s = &t->dn_slot[i];
        if (s->host != host) continue;
        if (s->bytes != bytes) {
            cu.MemFree(s->dev);
            s->dev = 0;
            if (cu.MemAlloc(&s->dev, bytes) != 0) {
                *s = t->dn_slot[--t->n_dn_slot];   // dropped
                return NULL;
            }
            s->bytes = bytes;
            s->at = TDN_AT_HOST;
        }
        return s;
    }
    if (t->n_dn_slot == t->cap_dn_slot) {
        int cap = t->cap_dn_slot ? t->cap_dn_slot * 2 : 64;
        tdn_slot *s = realloc(t->dn_slot, sizeof(*s) * (size_t)cap);
        if (!s) return NULL;
        t->dn_slot = s;
        t->cap_dn_slot = cap;
    }
    tdn_slot *s = &t->dn_slot[t->n_dn_slot];
    if (cu.MemAlloc(&s->dev, bytes) != 0) return NULL;
    s->host = host;
    s->bytes = bytes;
    s->at = TDN_AT_HOST;
    t->n_dn_slot++;
    return s;
}

bool gpu_train_dn_pull(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->n_dn_slot) return true;
    if (cu.CtxSetCurrent(t->ctx) != 0) return false;
    bool ok = true;
    for (int i = 0; i < t->n_dn_slot; i++) {
        tdn_slot *s = &t->dn_slot[i];
        if (s->at == TDN_AT_LOST) ok = false;
        if (s->at != TDN_AT_DEV) continue;
        if (cu.MemcpyDtoH((void *)s->host, s->dev, s->bytes) == 0) s->at = TDN_AT_HOST;
        else ok = false;
    }
    return ok;
}

void gpu_train_dn_reset(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    for (int i = 0; t && i < t->n_dn_slot; i++) t->dn_slot[i].at = TDN_AT_ZERO;
}

static bool train_dn_fw(train_gpu_t *t, const tdn_args *a, const float *cv,
                        const float *beta, const float *decay, float *state,
                        float *y) {
    if (cu.CtxSetCurrent(t->ctx) != 0) return false;
    size_t T = (size_t)a->T, hh = (size_t)a->hv * (size_t)a->hv;
    size_t ncv = sizeof(float) * T * (size_t)a->convdim;
    size_t ng = sizeof(float) * T * (size_t)a->nh;
    size_t ny = sizeof(float) * T * (size_t)a->inner;
    size_t ns = sizeof(float) * (size_t)a->nh * hh;
    size_t nseg = (T + (size_t)a->C - 1) / (size_t)a->C;
    size_t nqk = sizeof(float) * (size_t)a->nh * T * (size_t)a->sk;
    bool rec = !state;   // the recompute: from zero, checkpoints kept
    t->dn_owner = NULL;
    // a forward round's state stays on the device for the next round
    tdn_slot *sl = rec ? NULL : tdn_slot_for(t, state, ns);
    if (!rec && !sl) return false;
    if (!tdn_buf(t, DN_CV, ncv) || !tdn_buf(t, DN_BETA, ng) ||
        !tdn_buf(t, DN_DECAY, ng) || (rec && !tdn_buf(t, DN_STATE, ns)) ||
        !tdn_buf(t, DN_Y, ny))
        return false;
    // the recompute takes the reverse sweep's buffers too, so a sweep that
    // follows has them
    if (rec && (!tdn_buf(t, DN_CKPT, nseg * ns) ||
                !tdn_buf(t, DN_SB, (size_t)a->C * ns) ||
                !tdn_buf(t, DN_DY, ny) || !tdn_buf(t, DN_DQ, nqk) ||
                !tdn_buf(t, DN_DK, nqk) || !tdn_buf(t, DN_DV, ny) ||
                !tdn_buf(t, DN_DBETA, ng) || !tdn_buf(t, DN_DDEC, ng)))
        return false;
    if (cu.MemcpyHtoD(t->dn[DN_CV], cv, ncv) != 0 ||
        cu.MemcpyHtoD(t->dn[DN_BETA], beta, ng) != 0 ||
        cu.MemcpyHtoD(t->dn[DN_DECAY], decay, ng) != 0)
        return false;
    int prior = sl ? sl->at : TDN_AT_HOST;
    if (prior == TDN_AT_LOST ||
        (sl && prior == TDN_AT_HOST && cu.MemcpyHtoD(sl->dev, state, ns) != 0) ||
        (sl && prior == TDN_AT_ZERO && cu.MemsetD8(sl->dev, 0, ns) != 0))
        return false;
    CUdeviceptr st = sl ? sl->dev : t->dn[DN_STATE];
    CUdeviceptr ck = rec ? t->dn[DN_CKPT] : 0;
    tdn_args aa = *a;
    int load = !rec;
    void *p[] = { &t->dn[DN_CV], &t->dn[DN_BETA], &t->dn[DN_DECAY], &st,
                  &t->dn[DN_Y], &ck, &aa, &load };
    KPARAMS_CHECK(k_tdn_fw, p);
    unsigned gy = (unsigned)((a->hv + TDN_ROWS * TDN_FW_WARPS - 1) /
                             (TDN_ROWS * TDN_FW_WARPS));
    if (cu.LaunchKernel(t->f_tdn_fw, (unsigned)a->nh, gy, 1,
                        TDN_FW_WARPS * 32, 1, 1, 0, NULL, p, NULL) != 0 ||
        cu.CtxSynchronize() != 0 ||
        cu.MemcpyDtoH(y, t->dn[DN_Y], ny) != 0) {
        // the kernel may have run: a state only the device held is gone; a
        // host-current or reset state is still the host's
        if (sl) sl->at = prior == TDN_AT_DEV ? TDN_AT_LOST : TDN_AT_HOST;
        return false;
    }
    if (sl) sl->at = TDN_AT_DEV;
    if (rec) {
        t->dn_owner = cv;
        t->dn_T = a->T;
    }
    return true;
}

bool gpu_train_dn_fw(model_t *m, const tdn_args *a, const float *cv,
                     const float *beta, const float *decay, float *state,
                     float *y) {
    train_gpu_t *t = m->train_gpu;
    if (!gpu_train_dn_ok(m, a)) return false;
    double t0 = plat_now();
    bool ok = train_dn_fw(t, a, cv, beta, decay, state, y);
    t->t_dn += plat_now() - t0;
    if (ok) t->n_dn++;
    else {
        t->n_dn_failed++;
        tdn_note(t, state ? "forward" : "recompute");
    }
    return ok;
}

static bool train_dn_bw(train_gpu_t *t, const tdn_args *a, const float *dy,
                        float *dq, float *dk, float *dv, float *dbeta,
                        float *ddecay) {
    if (cu.CtxSetCurrent(t->ctx) != 0) return false;
    size_t T = (size_t)a->T;
    size_t ny = sizeof(float) * T * (size_t)a->inner;
    size_t ng = sizeof(float) * T * (size_t)a->nh;
    size_t nqk = sizeof(float) * (size_t)a->nh * T * (size_t)a->sk;
    if (cu.MemcpyHtoD(t->dn[DN_DY], dy, ny) != 0) return false;
    tdn_args aa = *a;
    void *p[] = { &t->dn[DN_CV], &t->dn[DN_BETA], &t->dn[DN_DECAY],
                  &t->dn[DN_CKPT], &t->dn[DN_SB], &t->dn[DN_DY], &t->dn[DN_DQ],
                  &t->dn[DN_DK], &t->dn[DN_DV], &t->dn[DN_DBETA],
                  &t->dn[DN_DDEC], &aa };
    KPARAMS_CHECK(k_tdn_bw, p);
    return cu.LaunchKernel(t->f_tdn_bw, (unsigned)a->nh, 1, 1,
                           (unsigned)(a->hv / TDN_ROWS * 32), 1, 1, 0, NULL, p,
                           NULL) == 0 &&
           cu.CtxSynchronize() == 0 &&
           cu.MemcpyDtoH(dq, t->dn[DN_DQ], nqk) == 0 &&
           cu.MemcpyDtoH(dk, t->dn[DN_DK], nqk) == 0 &&
           cu.MemcpyDtoH(dv, t->dn[DN_DV], ny) == 0 &&
           cu.MemcpyDtoH(dbeta, t->dn[DN_DBETA], ng) == 0 &&
           cu.MemcpyDtoH(ddecay, t->dn[DN_DDEC], ng) == 0;
}

bool gpu_train_dn_bw(model_t *m, const tdn_args *a, const float *cv,
                     const float *dy, float *dq, float *dk, float *dv,
                     float *dbeta, float *ddecay) {
    train_gpu_t *t = m->train_gpu;
    // only on the device recompute of these very inputs: its checkpoints
    // are the states the sweep starts from
    if (!gpu_train_dn_ok(m, a) || !cv || t->dn_owner != cv || t->dn_T != a->T)
        return false;
    double t0 = plat_now();
    bool ok = train_dn_bw(t, a, dy, dq, dk, dv, dbeta, ddecay);
    t->dn_owner = NULL;
    t->t_dn += plat_now() - t0;
    if (ok) t->n_dn++;
    else {
        t->n_dn_failed++;
        tdn_note(t, "reverse sweep");
    }
    return ok;
}

// ------------------- the attention backward of a training step
// (kernels_train.cuh k_tab_*): the window in blocks of TAB_TB positions, each
// block's probabilities and score gradients, then dq for its rows and dK /
// dV's terms from them, the blocks in ascending order.
static bool tab_buf(train_gpu_t *t, int i, size_t need) {
    return tg_scratch(&t->ab[i], &t->ab_cap[i], need);
}

// the score and softmax backward's kernels over device planes: K and V
// rows, q, dao in; dq, dk, dv accumulated (their starting values as given).
// The probabilities' scratch is the context's (AB_P, AB_DS). No sync.
static bool attn_bw_core(train_gpu_t *t, const tab_args *a, CUdeviceptr K, CUdeviceptr V,
                         CUdeviceptr Q, CUdeviceptr DAO, CUdeviceptr DQ, CUdeviceptr DK,
                         CUdeviceptr DV) {
    size_t T = (size_t)a->T, H = (size_t)a->n_head;
    size_t tb = T < TAB_TB ? T : TAB_TB;
    size_t np = sizeof(float) * tb * H * T;
    if (!tab_buf(t, AB_P, np) || !tab_buf(t, AB_DS, np)) return false;
    CUdeviceptr P = t->ab[AB_P], DS = t->ab[AB_DS];
    tab_args aa = *a;
    unsigned nkvh = (unsigned)(a->n_head / a->kv_mul);
    for (int tb0 = 0; tb0 < a->T; tb0 += TAB_TB) {
        int tbn = a->T - tb0 < TAB_TB ? a->T - tb0 : TAB_TB;
        void *pp[] = { &K, &V, &Q, &DAO, &P, &DS, &aa, &tb0 };
        KPARAMS_CHECK(k_tab_p, pp);
        void *pq[] = { &K, &DS, &DQ, &aa, &tb0 };
        KPARAMS_CHECK(k_tab_dq, pq);
        void *pk[] = { &Q, &DAO, &P, &DS, &DK, &DV, &aa, &tb0, &tbn };
        KPARAMS_CHECK(k_tab_dkv, pk);
        if (cu.LaunchKernel(t->f_tab_p, (unsigned)tbn, (unsigned)a->n_head, 1,
                            TAB_THREADS, 1, 1, 0, NULL, pp, NULL) != 0 ||
            cu.LaunchKernel(t->f_tab_dq, (unsigned)tbn, (unsigned)a->n_head, 1,
                            TAB_THREADS, 1, 1, 0, NULL, pq, NULL) != 0 ||
            cu.LaunchKernel(t->f_tab_dkv, (unsigned)(tb0 + tbn), nkvh, 1,
                            TAB_THREADS, 1, 1, 0, NULL, pk, NULL) != 0)
            return false;
    }
    return true;
}

static bool train_attn_bw(train_gpu_t *t, const tab_args *a, const void *kc,
                          const void *vc, const float *q, const float *dao,
                          float *dq, float *dk, float *dv) {
    if (cu.CtxSetCurrent(t->ctx) != 0) return false;
    size_t T = (size_t)a->T;
    size_t nk = T * a->k_row_b, nv = T * a->v_row_b;
    size_t nq = sizeof(float) * T * (size_t)a->q_dim;
    size_t nkv = sizeof(float) * T * (size_t)a->kv_dim;
    if (!tab_buf(t, AB_K, nk) || !tab_buf(t, AB_V, nv) || !tab_buf(t, AB_Q, nq) ||
        !tab_buf(t, AB_DAO, nq) || !tab_buf(t, AB_DQ, nq) || !tab_buf(t, AB_DK, nkv) ||
        !tab_buf(t, AB_DV, nkv))
        return false;
    if (cu.MemcpyHtoD(t->ab[AB_K], kc, nk) != 0 || cu.MemcpyHtoD(t->ab[AB_V], vc, nv) != 0 ||
        cu.MemcpyHtoD(t->ab[AB_Q], q, nq) != 0 || cu.MemcpyHtoD(t->ab[AB_DAO], dao, nq) != 0 ||
        cu.MemcpyHtoD(t->ab[AB_DQ], dq, nq) != 0 || cu.MemcpyHtoD(t->ab[AB_DK], dk, nkv) != 0 ||
        cu.MemcpyHtoD(t->ab[AB_DV], dv, nkv) != 0)
        return false;
    if (!attn_bw_core(t, a, t->ab[AB_K], t->ab[AB_V], t->ab[AB_Q], t->ab[AB_DAO], t->ab[AB_DQ],
                      t->ab[AB_DK], t->ab[AB_DV]))
        return false;
    // all three come back before any lands, so a failed copy leaves the
    // caller's sums as they were for the CPU to add into
    size_t nh = (nq + 2 * nkv) / sizeof(float);
    if (!tg_host(&t->h_y, &t->cap_hy, nh)) return false;
    float *hq = t->h_y, *hk = hq + nq / sizeof(float), *hv = hk + nkv / sizeof(float);
    if (cu.CtxSynchronize() != 0 || cu.MemcpyDtoH(hq, t->ab[AB_DQ], nq) != 0 ||
        cu.MemcpyDtoH(hk, t->ab[AB_DK], nkv) != 0 ||
        cu.MemcpyDtoH(hv, t->ab[AB_DV], nkv) != 0)
        return false;
    memcpy(dq, hq, nq);
    memcpy(dk, hk, nkv);
    memcpy(dv, hv, nkv);
    return true;
}

bool gpu_train_attn_bw(model_t *m, const tab_args *a, const void *kc,
                       const void *vc, const float *q, const float *dao,
                       float *dq, float *dk, float *dv) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->f_tab_p || a->T < 1 || a->hd < 1 || a->hd > TAB_MAX_HD ||
        a->kv_mul < 1 || a->n_head % a->kv_mul)
        return false;
    double t0 = plat_now();
    bool ok = train_attn_bw(t, a, kc, vc, q, dao, dq, dk, dv);
    t->t_ab += plat_now() - t0;
    if (ok) t->n_ab++;
    else {
        t->n_ab_failed++;
        if (!t->ab_noted) {
            t->ab_noted = true;
            fprintf(stderr, "train-gpu: the attention backward failed on the "
                    "device and ran on the CPU (this run's values mix the two)\n");
        }
    }
    return ok;
}

void gpu_train_attn_counts(model_t *m, long *dev, long *failed) {
    train_gpu_t *t = m->train_gpu;
    *dev = t ? t->n_ab : 0;
    *failed = t ? t->n_ab_failed : 0;
}

void gpu_train_dn_counts(model_t *m, long *dev, long *failed) {
    train_gpu_t *t = m->train_gpu;
    *dev = t ? t->n_dn : 0;
    *failed = t ? t->n_dn_failed : 0;
}

// One forward product's launch, x and y on the device (no sync).
// The register-blocked kernels (k_tmmr, k_tmmrn past 32 columns and up
// to them); RUNNER_TRAIN_MM_KERNEL=warp takes the per-warp ones instead
// (k_tmm, k_tmmw past one 16-column tile), the arithmetic before R8.20
// attempt 3, for comparison. Within a family every column gets the same
// bits from either kernel; the two families differ, so one family serves
// a whole run (read per call so test-train-gpu can compare them).
static bool tmm_launch(train_gpu_t *t, const gguf_tensor *w, CUdeviceptr weights,
                       CUdeviceptr d_x, CUdeviceptr d_y, int n_in, int n_out,
                       int nb) {
    mv_args a = { n_in, n_out, 0, 0, nb, n_in, n_out };
    void *p[] = { &weights, &d_x, &d_y, &a, &t->dummy };
    const char *ke = getenv("RUNNER_TRAIN_MM_KERNEL");
    bool warp = (ke && !strcmp(ke, "warp")) || !t->f_tmmr[w->type] ||
                !t->f_tmmrn[w->type];
    CUfunction f;
    unsigned blocks, cols, threads;
    if (warp) {
        bool wide = nb > TMM_NC && t->f_tmmw[w->type];
        int ncb = wide ? TMM_NCW : TMM_NC;
        f = wide ? t->f_tmmw[w->type] : t->f_tmm[w->type];
        blocks = (unsigned)((n_out + TMM_WARPS * TMM_RW - 1) / (TMM_WARPS * TMM_RW));
        cols = (unsigned)((nb + ncb - 1) / ncb);
        threads = TMM_WARPS * 32;
    } else {
        int ncb = nb > 2 * TMR_BNN ? TMR_BN : TMR_BNN;
        f = ncb == TMR_BN ? t->f_tmmr[w->type] : t->f_tmmrn[w->type];
        blocks = (unsigned)((n_out + TMR_BM - 1) / TMR_BM);
        cols = (unsigned)((nb + ncb - 1) / ncb);
        threads = TMR_KS * 64;
    }
    return cu.LaunchKernel(f, blocks, cols, 1, threads, 1, 1, 0, NULL, p, NULL) == 0;
}

// A product's rows from the device into y (after the sync). R8.24.1: rows
// packed as the device wrote them land in place (y is overwritten, so a
// failed copy leaves nothing the CPU's retry reads); the bias is the same
// one add per element as the staged path's.
static bool tmm_land(train_gpu_t *t, CUdeviceptr d_y, float *y, int y_stride,
                     int n_out, const float *bias, int nb) {
    size_t ny = (size_t)nb * n_out;
    if (y_stride == n_out) {
        if (cu.MemcpyDtoH(y, d_y, sizeof(float) * ny) != 0) return false;
        if (bias)
            for (int c = 0; c < nb; c++) {
                float *dst = y + (size_t)c * n_out;
                for (int j = 0; j < n_out; j++) dst[j] += bias[j];
            }
        return true;
    }
    if (cu.MemcpyDtoH(t->h_y, d_y, sizeof(float) * ny) != 0)
        return false;
    for (int c = 0; c < nb; c++) {
        const float *src = t->h_y + (size_t)c * n_out;
        float *dst = y + (size_t)c * y_stride;
        if (bias)
            for (int j = 0; j < n_out; j++) dst[j] = src[j] + bias[j];
        else
            memcpy(dst, src, sizeof(float) * (size_t)n_out);
    }
    return true;
}

static bool train_mm(train_gpu_t *t, const gguf_tensor *w, const float *x,
                     int x_stride, float *y, int y_stride, int n_in, int n_out,
                     const float *bias, int nb) {
    if (cu.CtxSetCurrent(t->ctx) != 0) return false;
    CUdeviceptr weights = tg_weights(t, w);
    if (!weights) return false;
    size_t nx = (size_t)nb * n_in, ny = (size_t)nb * n_out;
    if (!tg_scratch(&t->d_dx, &t->cap_dx, sizeof(float) * nx) ||
        !tg_scratch(&t->d_dy, &t->cap_dy, sizeof(float) * ny) ||
        !tg_host(&t->h_y, &t->cap_hy, ny))
        return false;
    const float *xp = x;
    if (x_stride != n_in) {
        if (!tg_host(&t->h_x, &t->cap_hx, nx)) return false;
        for (int c = 0; c < nb; c++)
            memcpy(t->h_x + (size_t)c * n_in, x + (size_t)c * x_stride,
                   sizeof(float) * (size_t)n_in);
        xp = t->h_x;
    }
    if (cu.MemcpyHtoD(t->d_dx, xp, sizeof(float) * nx) != 0) return false;
    double k0 = plat_now();
    if (!tmm_launch(t, w, weights, t->d_dx, t->d_dy, n_in, n_out, nb) ||
        cu.CtxSynchronize() != 0)
        return false;
    t->k_mm += plat_now() - k0;
    return tmm_land(t, t->d_dy, y, y_stride, n_out, bias, nb);
}

// R8.24.1: several products of ONE input in one round trip (the forward's
// Q/K/V and gate/up, the recompute's): x goes up once, each part's kernel
// writes its own device rows, one sync, and each part's rows come back.
// Part s is train_mm's product bit for bit (the same kernel and launch for
// its weights and nb, the same x). The weights are looked up in the parts'
// order, as one call each would, so the budget's split is unchanged; a part
// that is not on the device is left out of the result for the caller.
unsigned gpu_train_mm_parts(model_t *m, const gpu_mm_part *p, int np,
                            const float *x, int x_stride, int n_in, int nb) {
    train_gpu_t *t = m->train_gpu;
    if (!t || nb < 1 || np < 1 || np > GPU_MM_PARTS) return 0;
    double t0 = plat_now();
    unsigned want = 0;
    CUdeviceptr wts[GPU_MM_PARTS] = {0};
    size_t ny_max = 0;
    if (cu.CtxSetCurrent(t->ctx) != 0) return 0;
    for (int s = 0; s < np; s++) {
        const gguf_tensor *w = p[s].w;
        if (!w || w->scale != 1.0f || w->type >= KT_N || !t->f_tmm[w->type])
            continue;
        if (!(wts[s] = tg_weights(t, w))) continue;
        want |= 1u << s;
        size_t ny = (size_t)nb * p[s].n_out;
        if (ny > ny_max) ny_max = ny;
        if (!tg_scratch(&t->d_yp[s], &t->cap_yp[s], sizeof(float) * ny)) return 0;
    }
    if (!want) return 0;
    size_t nx = (size_t)nb * n_in;
    if (!tg_scratch(&t->d_dx, &t->cap_dx, sizeof(float) * nx) ||
        !tg_host(&t->h_y, &t->cap_hy, ny_max))
        return 0;
    const float *xp = x;
    if (x_stride != n_in) {
        if (!tg_host(&t->h_x, &t->cap_hx, nx)) return 0;
        for (int c = 0; c < nb; c++)
            memcpy(t->h_x + (size_t)c * n_in, x + (size_t)c * x_stride,
                   sizeof(float) * (size_t)n_in);
        xp = t->h_x;
    }
    if (cu.MemcpyHtoD(t->d_dx, xp, sizeof(float) * nx) != 0) return 0;
    double k0 = plat_now();
    for (int s = 0; s < np; s++)
        if ((want >> s & 1) &&
            !tmm_launch(t, p[s].w, wts[s], t->d_dx, t->d_yp[s], n_in, p[s].n_out, nb))
            return 0;
    if (cu.CtxSynchronize() != 0) return 0;
    t->k_mm += plat_now() - k0;
    for (int s = 0; s < np; s++)
        if ((want >> s & 1) &&
            !tmm_land(t, t->d_yp[s], p[s].y, p[s].y_stride, p[s].n_out, p[s].bias, nb))
            return 0;
    t->t_mm += plat_now() - t0;
    for (int s = 0; s < np; s++) t->n_mm += want >> s & 1;
    return want;
}

// ---- R8.24.1 B: the device-resident FFN of a gated SiLU layer
// (B1 + B6 + the products). The planes FB_X (the normed input, n_embd wide),
// FB_G, FB_U, FB_H (gate, up, activation), FB_Y (the down output, or the
// backward's dbr), FB_DH, FB_DG, FB_DU (their gradients), FB_DX (dxn2), FB_T
// (the adapter's t / tf and tb, 2 x nb x r).
// FB_R, FB_NW: the layer driver's norm slot (the residual rows, the norm's
// weight), filled only when the norm runs on the device
enum { FB_X, FB_G, FB_U, FB_H, FB_Y, FB_DH, FB_DG, FB_DU, FB_DX, FB_T, FB_R, FB_NW };

// Whether the device FFN can run: its kernels are in this PTX and the arena
// holds every tensor (so it never changes which weights the device holds,
// which decides the adapter's bits)
bool gpu_train_ffn_dev_ok(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    return t && t->f_tffn_fw && t->f_tffn_bw && t->f_tlora[0] &&
           t->arena_size >= t->model_need;
}

static struct tsite *tg_site(train_gpu_t *t, int n_layer, int l, int which) {
    if (!t->site) {
        // a layer's sites: 0 gate, 1 up, 2 down (the FFN slot), 3 Q, 4 K, 5 V,
        // 6 O (the resident step, R8.24.1 B R1)
        t->site = calloc((size_t)n_layer * 7, sizeof(*t->site));
        if (!t->site) return NULL;
        t->n_site = n_layer * 7;
    }
    int i = l * 7 + which;
    return i >= 0 && i < t->n_site ? &t->site[i] : NULL;
}

// A site's adapter for a backward: A, B and the gradients so far go up (the
// gradients' chains continue from the host's values), r 0: no adapter there
bool gpu_train_site_push(model_t *m, int l, int which, const float *a,
                         const float *b, const float *ga, const float *gb,
                         int r, int n_in, int n_out, float s) {
    train_gpu_t *t = m->train_gpu;
    if (!t || cu.CtxSetCurrent(t->ctx) != 0) return false;
    struct tsite *st = tg_site(t, m->n_layer, l, which);
    if (!st) return false;
    st->live = false;
    st->r = r;
    if (!r) return true;
    size_t na = sizeof(float) * (size_t)r * n_in, nb = sizeof(float) * (size_t)n_out * r;
    if (!tg_scratch(&st->a, &st->cap_a, na) || !tg_scratch(&st->b, &st->cap_b, nb) ||
        !tg_scratch(&st->ga, &st->cap_ga, na) || !tg_scratch(&st->gb, &st->cap_gb, nb))
        return false;
    if (cu.MemcpyHtoD(st->a, a, na) != 0 || cu.MemcpyHtoD(st->b, b, nb) != 0 ||
        cu.MemcpyHtoD(st->ga, ga, na) != 0 || cu.MemcpyHtoD(st->gb, gb, nb) != 0)
        return false;
    st->n_in = n_in;
    st->n_out = n_out;
    st->s = s;
    st->live = true;
    return true;
}

// ... and its gradients back to the host at the backward's end
bool gpu_train_site_pull(model_t *m, int l, int which, float *ga, float *gb) {
    train_gpu_t *t = m->train_gpu;
    if (!t || cu.CtxSetCurrent(t->ctx) != 0) return false;
    struct tsite *st = tg_site(t, m->n_layer, l, which);
    if (!st) return false;
    if (!st->live) return st->r == 0;
    st->live = false;
    size_t na = sizeof(float) * (size_t)st->r * st->n_in;
    size_t nb = sizeof(float) * (size_t)st->n_out * st->r;
    return cu.CtxSynchronize() == 0 && cu.MemcpyDtoH(ga, st->ga, na) == 0 &&
           cu.MemcpyDtoH(gb, st->gb, nb) == 0;
}

static bool fb_get(train_gpu_t *t, int i, size_t floats) {
    return tg_scratch(&t->fb[i], &t->fb_cap[i], sizeof(float) * (floats ? floats : 1));
}

// the site's forward delta: y += s B (A x), x rows x_stride apart, y n_out
static bool site_fw(train_gpu_t *t, const struct tsite *st, CUdeviceptr x, int x_stride,
                    CUdeviceptr y, int nb) {
    if (!st || !st->r) return true;
    if (!st->live) return false;
    tlora_args a = { st->n_in, st->n_out, st->r, nb, x_stride, st->n_out, st->s };
    return tlora_launch(t, TL_T, st->a, x, t->fb[FB_T], &a) &&
           tlora_launch(t, TL_Y, st->b, t->fb[FB_T], y, &a);
}

// the site's backward (lsb_proj, lsb_ga, lsb_gb, lsb_dx in that order)
static bool site_bw(train_gpu_t *t, struct tsite *st, CUdeviceptr x, CUdeviceptr dy,
                    CUdeviceptr dx, int nb) {
    if (!st || !st->r) return true;
    if (!st->live) return false;
    tlora_args a = { st->n_in, st->n_out, st->r, nb, st->n_in, st->n_out, st->s };
    CUdeviceptr tf = t->fb[FB_T], tb = t->fb[FB_T] + sizeof(float) * (size_t)nb * st->r;
    return tlora_launch(t, TL_TB, st->b, dy, tb, &a) &&
           tlora_launch(t, TL_T, st->a, x, tf, &a) &&
           tlora_launch(t, TL_GA, tb, x, st->ga, &a) &&
           tlora_launch(t, TL_GB, dy, tf, st->gb, &a) &&
           tlora_launch(t, TL_DX, st->a, tb, dx, &a);
}

static bool fb_planes(train_gpu_t *t, int E, int nff, int nb, int r_max) {
    size_t ne = (size_t)nb * E, nf = (size_t)nb * nff;
    return fb_get(t, FB_X, ne) && fb_get(t, FB_G, nf) && fb_get(t, FB_U, nf) &&
           fb_get(t, FB_H, nf) && fb_get(t, FB_Y, ne) && fb_get(t, FB_DH, nf) &&
           fb_get(t, FB_DG, nf) && fb_get(t, FB_DU, nf) && fb_get(t, FB_DX, ne) &&
           fb_get(t, FB_T, (size_t)2 * nb * (r_max > 0 ? r_max : 1));
}

static int site_rmax(train_gpu_t *t, int n_layer, int l) {
    int r = 0;
    for (int w = 0; w < 7; w++) {
        struct tsite *st = tg_site(t, n_layer, l, w);
        if (st && st->r > r) r = st->r;
    }
    return r;
}

// gate and up of FB_X, their adapters, the activation into FB_H (the
// forward's order: both products, the gate's delta, the up's, act(g)*u)
static bool ffn_front(train_gpu_t *t, int n_layer, int l, const gguf_tensor *wg,
                      const gguf_tensor *wu, int E, int nff, int nb) {
    CUdeviceptr pg = tg_weights(t, wg), pu = pg ? tg_weights(t, wu) : 0;
    return pg && pu &&
           tmm_launch(t, wg, pg, t->fb[FB_X], t->fb[FB_G], E, nff, nb) &&
           tmm_launch(t, wu, pu, t->fb[FB_X], t->fb[FB_U], E, nff, nb) &&
           site_fw(t, tg_site(t, n_layer, l, 0), t->fb[FB_X], E, t->fb[FB_G], nb) &&
           site_fw(t, tg_site(t, n_layer, l, 1), t->fb[FB_X], E, t->fb[FB_U], nb) &&
           tffn_fw_launch(t, t->fb[FB_G], t->fb[FB_U], t->fb[FB_H], nb * nff, ACT_SILU);
}

// R8.24.1 B: the taped forward's FFN of layer l on the device: x (n_embd of
// each row, rows x_stride apart) in, the down output (with its adapter) into
// y (rows y_stride apart). y may be x. false before y is touched. norm: x is
// the residual and the FFN's RMS norm (weight nw, NULL the weightless form,
// eps) runs first, on the device (B2's k_trn_fw: model.c rmsnorm's twin)
static bool ffn_fw_core(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                        const gguf_tensor *wd, bool norm, const float *nw, float eps,
                        const float *x, int x_stride, float *y, int y_stride, int E, int nff,
                        int nb) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !wg || !wu || !wd || nb < 1 || (norm && !t->f_trn_fw) ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    double t0 = plat_now();
    size_t ne = (size_t)nb * E;
    int in = norm ? FB_R : FB_X;
    if (!fb_planes(t, E, nff, nb, site_rmax(t, m->n_layer, l)) ||
        (norm && (!fb_get(t, FB_R, ne) || !fb_get(t, FB_NW, (size_t)E))) ||
        !tg_host(&t->h_x, &t->cap_hx, ne) || !tg_host(&t->h_y, &t->cap_hy, ne))
        return false;
    for (int b = 0; b < nb; b++)
        memcpy(t->h_x + (size_t)b * E, x + (size_t)b * x_stride, sizeof(float) * (size_t)E);
    CUdeviceptr pd = tg_weights(t, wd);
    if (!pd || cu.MemcpyHtoD(t->fb[in], t->h_x, sizeof(float) * ne) != 0 ||
        (norm && nw && cu.MemcpyHtoD(t->fb[FB_NW], nw, sizeof(float) * (size_t)E) != 0))
        return false;
    double k0 = plat_now();
    trn_args na = { E, nb, E, E, E, E, eps };
    if ((norm && !trn_fw_launch(t, t->fb[FB_R], nw ? t->fb[FB_NW] : 0, t->fb[FB_X], &na)) ||
        !ffn_front(t, m->n_layer, l, wg, wu, E, nff, nb) ||
        !tmm_launch(t, wd, pd, t->fb[FB_H], t->fb[FB_Y], nff, E, nb) ||
        !site_fw(t, tg_site(t, m->n_layer, l, 2), t->fb[FB_H], nff, t->fb[FB_Y], nb) ||
        cu.CtxSynchronize() != 0)
        return false;
    t->k_mm += plat_now() - k0;
    if (cu.MemcpyDtoH(t->h_y, t->fb[FB_Y], sizeof(float) * ne) != 0) return false;
    for (int b = 0; b < nb; b++)
        memcpy(y + (size_t)b * y_stride, t->h_y + (size_t)b * E, sizeof(float) * (size_t)E);
    t->t_mm += plat_now() - t0;
    t->n_mm += 3;
    return true;
}
bool gpu_train_ffn_fw(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                      const gguf_tensor *wd, const float *x, int x_stride, float *y,
                      int y_stride, int E, int nff, int nb) {
    return ffn_fw_core(m, l, wg, wu, wd, false, NULL, 0.0f, x, x_stride, y, y_stride, E,
                       nff, nb);
}
// R8.24.1 B, the layer driver's first slot: the FFN's RMS norm and the FFN in
// one call, x the residual rows (B2's kernel; false before y is touched)
bool gpu_train_ffn_fw_norm(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                           const gguf_tensor *wd, const float *nw, float eps, const float *x,
                           int x_stride, float *y, int y_stride, int E, int nff, int nb) {
    return ffn_fw_core(m, l, wg, wu, wd, true, nw, eps, x, x_stride, y, y_stride, E, nff, nb);
}

// ---- R8.24.1 B, R1 of the resident step (out/r8241/B-resident-design.md):
// a taped forward round on device planes. The round's rows go up once (x0,
// after the host's embedding); every layer runs on the device, each op the
// host's twin (B1, B2, B3, B4, B6, B8, k_tadd); the tape's rows and the
// training K/V rows stay on the device for the resident backward (R2), the
// final hidden comes down for the host's head. model.c decides the scope
// (model_resident_why); a round that fails fails the step.
enum { RP_X, RP_XN, RP_Q, RP_Q2, RP_K, RP_K2, RP_V, RP_AO, RP_OB, RP_N };

// the device bytes the step's planes may take beside what is held now
size_t gpu_train_res_avail(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    size_t f = 0, tot = 0;
    if (!t || !cu.MemGetInfo || cu.CtxSetCurrent(t->ctx) != 0 || cu.MemGetInfo(&f, &tot) != 0)
        return 0;
    const size_t margin = (size_t)256 << 20;   // the products' own scratch and the driver's
    return f > margin ? f - margin : 0;
}

static bool res_up(CUdeviceptr *d, size_t *cap, const float *h, size_t n) {
    return tg_scratch(d, cap, sizeof(float) * (n ? n : 1)) &&
           (!h || !n || cu.MemcpyHtoD(*d, h, sizeof(float) * n) == 0);
}

// the step's planes: the training K/V rows for T positions, the norm weights
// (frozen: uploaded once a run), this window's rope tables
bool gpu_train_res_begin(model_t *m, int T) {
    train_gpu_t *t = m->train_gpu;
    if (!t || T < 1 || !t->f_trn_fw || !t->f_trope || !t->f_tkv || !t->f_tattn || !t->f_tadd ||
        !t->f_tlora[0] || cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    int L = m->n_layer, E = m->n_embd, hd = model_head_dim(m, 0);
    size_t krb = model_k_row_bytes(m, 0), vrb = model_v_row_bytes(m, 0);
    if (!tg_scratch(&t->res_k, &t->res_k_cap, (size_t)L * T * krb) ||
        !tg_scratch(&t->res_v, &t->res_v_cap, (size_t)L * T * vrb) ||
        !tg_scratch(&t->res_tape, &t->res_tape_cap, sizeof(float) * (size_t)L * T * E) ||
        !tg_scratch(&t->res_dx, &t->res_dx_cap, sizeof(float) * (size_t)T * E))
        return false;
    if (!t->res_tab) {
        t->res_tab = calloc((size_t)L, sizeof(*t->res_tab));
        if (!t->res_tab) return false;
        t->res_tab_n = L;
        for (int l = 0; l < L; l++) {
            const layer_t *ly = &m->layers[l];
            struct rtab *r = &t->res_tab[l];
            if (!res_up(&r->an, &r->an_c, ly->attn_norm_w, ly->attn_norm_w ? (size_t)E : 0) ||
                !res_up(&r->fn, &r->fn_c, ly->ffn_norm_w, ly->ffn_norm_w ? (size_t)E : 0) ||
                !res_up(&r->qn, &r->qn_c, ly->qnorm_w, ly->qnorm_w ? (size_t)hd : 0) ||
                !res_up(&r->kn, &r->kn_c, ly->knorm_w, ly->knorm_w ? (size_t)hd : 0)) {
                res_tab_drop(t);   // every layer's copies so far, then the table: the next step starts clean
                return false;
            }
        }
    }
    int half = model_rope_dim(m, 0) / 2;
    if (!res_up(&t->res_fr, &t->res_fr_cap, m->rope_inv_freq, m->rope_inv_freq ? (size_t)half : 0) ||
        !res_up(&t->res_frl, &t->res_frl_cap, m->rope_inv_freq_local,
                m->rope_inv_freq_local ? (size_t)half : 0))
        return false;
    t->res_T = T;
    return true;
}

// one taped forward round of n rows at position pos, every layer on the
// device: m->x (the round's embedded rows) in, the final hidden back in
// m->x; each layer's input rows into the device's tape and its K/V rows
// into the step's device rows. false: the step fails.
bool gpu_train_res_round(model_t *m, int n, int pos) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->res_tab || n < 1 || pos < 0 || pos + n > t->res_T ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    double t0 = plat_now();
    int L = m->n_layer, E = m->n_embd, T = t->res_T;
    int hd = model_head_dim(m, 0), nh = m->n_head, nkv = model_n_head_kv(m, 0);
    int q_dim = model_q_dim(m, 0), kv_dim = model_kv_dim(m, 0);
    size_t ne = (size_t)n * E, nq = (size_t)n * q_dim, nk = (size_t)n * kv_dim;
    size_t sz[RP_N] = { ne, ne, nq, nq, nk, nk, nk, nq, ne };
    for (int i = 0; i < RP_N; i++)
        if (!tg_scratch(&t->rp[i], &t->rp_cap[i], sizeof(float) * sz[i])) return false;
    if (cu.MemcpyHtoD(t->rp[RP_X], m->x, sizeof(float) * ne) != 0) return false;
    tadd_args xa = { n, E, E, E };
    for (int l = 0; l < L; l++) {
        const layer_t *ly = &m->layers[l];
        int nff = ly->n_ff;
        if (!fb_planes(t, E, nff, n, site_rmax(t, L, l))) return false;
        // the tape's rows: the layer's input, kept on the device for the
        // resident backward (R2: the host's tape keeps only its last plane)
        if (cu.MemcpyDtoD(t->res_tape + sizeof(float) * ((size_t)l * T + pos) * E, t->rp[RP_X],
                          sizeof(float) * ne) != 0)
            return false;
        // the attention's input norm, Q K V and their adapters
        trn_args na = { E, n, E, E, E, E, m->rms_eps };
        CUdeviceptr pq = tg_weights(t, ly->wq), pk = pq ? tg_weights(t, ly->wk) : 0;
        CUdeviceptr pv = pk ? tg_weights(t, ly->wv) : 0;
        if (!pv || !trn_fw_launch(t, t->rp[RP_X], t->res_tab[l].an, t->rp[RP_XN], &na) ||
            !tmm_launch(t, ly->wq, pq, t->rp[RP_XN], t->rp[RP_Q], E, q_dim, n) ||
            !site_fw(t, tg_site(t, L, l, 3), t->rp[RP_XN], E, t->rp[RP_Q], n) ||
            !tmm_launch(t, ly->wk, pk, t->rp[RP_XN], t->rp[RP_K], E, kv_dim, n) ||
            !site_fw(t, tg_site(t, L, l, 4), t->rp[RP_XN], E, t->rp[RP_K], n) ||
            !tmm_launch(t, ly->wv, pv, t->rp[RP_XN], t->rp[RP_V], E, kv_dim, n) ||
            !site_fw(t, tg_site(t, L, l, 5), t->rp[RP_XN], E, t->rp[RP_V], n))
            return false;
        // the Q and K norms (a row a head), then rope
        CUdeviceptr q = t->rp[RP_Q], k = t->rp[RP_K];
        if (ly->qnorm_w) {
            trn_args qa = { hd, n * nh, hd, hd, hd, hd, m->rms_eps };
            if (!trn_fw_launch(t, q, t->res_tab[l].qn, t->rp[RP_Q2], &qa)) return false;
            q = t->rp[RP_Q2];
        }
        if (ly->knorm_w) {
            trn_args ka = { hd, n * nkv, hd, hd, hd, hd, m->rms_eps };
            if (!trn_fw_launch(t, k, t->res_tab[l].kn, t->rp[RP_K2], &ka)) return false;
            k = t->rp[RP_K2];
        }
        if (model_layer_ropes(m, l)) {
            CUdeviceptr fr = model_is_swa(m, l) ? (m->rope_inv_freq_local ? t->res_frl : 0)
                                                : (m->rope_inv_freq ? t->res_fr : 0);
            int half = model_rope_dim(m, l) / 2;
            float ms = model_rope_mscale(m, l);
            trope_args ra = { nh, hd, half, m->rope_neox, n, pos, q_dim, 0, ms };
            trope_args rb = { nkv, hd, half, m->rope_neox, n, pos, kv_dim, 0, ms };
            if (!fr || !trope_launch(t, q, fr, &ra) || !trope_launch(t, k, fr, &rb)) return false;
        }
        // the K/V store into the step's rows (the resident backward reads them there)
        int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
        size_t krb = model_k_row_bytes(m, l), vrb = model_v_row_bytes(m, l);
        CUdeviceptr kl = t->res_k + (size_t)l * T * krb, vl = t->res_v + (size_t)l * T * vrb;
        CUdeviceptr dk = kl + (size_t)pos * krb, dv = vl + (size_t)pos * vrb;
        tkv_args ka2 = { n, kv_dim, kv_dim, kk, (ka_u64)krb }, va2 = { n, kv_dim, kv_dim, vk, (ka_u64)vrb };
        if (!tkv_launch(t, k, dk, &ka2) || !tkv_launch(t, t->rp[RP_V], dv, &va2)) return false;
        // the attention over rows 0 .. pos + n - 1, O and its adapter, the add
        tattn_args aa = { n, nh, nh / nkv, hd, q_dim, kv_dim, model_is_swa(m, l) ? m->swa_window : 0,
                          (ka_u64)krb, (ka_u64)vrb, model_attn_scale(m, l), kk, vk, pos };
        CUdeviceptr po = tg_weights(t, ly->wo);
        if (!po || !tattn_launch(t, kl, vl, q, t->rp[RP_AO], &aa) ||
            !tmm_launch(t, ly->wo, po, t->rp[RP_AO], t->rp[RP_OB], q_dim, E, n) ||
            !site_fw(t, tg_site(t, L, l, 6), t->rp[RP_AO], q_dim, t->rp[RP_OB], n) ||
            !tadd_launch(t, t->rp[RP_X], t->rp[RP_OB], &xa))
            return false;
        // the FFN: its norm, gate and up with their adapters and the
        // activation, down and its adapter, the add
        trn_args fa = { E, n, E, E, E, E, m->rms_eps };
        CUdeviceptr pd = tg_weights(t, ly->w_down);
        if (!pd || !trn_fw_launch(t, t->rp[RP_X], t->res_tab[l].fn, t->fb[FB_X], &fa) ||
            !ffn_front(t, L, l, ly->w_gate, ly->w_up, E, nff, n) ||
            !tmm_launch(t, ly->w_down, pd, t->fb[FB_H], t->fb[FB_Y], nff, E, n) ||
            !site_fw(t, tg_site(t, L, l, 2), t->fb[FB_H], nff, t->fb[FB_Y], n) ||
            !tadd_launch(t, t->rp[RP_X], t->fb[FB_Y], &xa))
            return false;
    }
    bool ok = cu.CtxSynchronize() == 0 && cu.MemcpyDtoH(m->x, t->rp[RP_X], sizeof(float) * ne) == 0;
    t->t_res += plat_now() - t0;   // its own bucket: the product calls' split stays theirs
    t->res_last_pos = ok ? pos : -1;   // R3: the head reads this round's final hidden in rp[RP_X]
    t->res_last_n = ok ? n : 0;
    return ok;
}
// ---- R8.24.1 B, R2 of the resident step: the backward over the device's
// tape and K/V rows. dx (the head's adjoint, from the host) goes up once;
// each layer recomputes its forward internals from its tape plane and runs
// its backward on device planes, every op in the host's order (lbw_recompute,
// lbw_ffn_and_output, lbw_attention, lbw_projections, lbw_input_grad), each
// the host's twin; dx stays on the device across the layers. The sites'
// gradients accumulate on the device and come back once (model.c pulls them).
enum { RB_XN1, RB_Q, RB_QP, RB_KP, RB_AO, RB_OB, RB_XA, RB_DXA, RB_DAO, RB_DQ, RB_DQ2, RB_DK,
       RB_DK2, RB_DV, RB_DXN1, RB_N };

bool gpu_train_res_bw_begin(model_t *m, const float *dx, int T) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->res_tab || T != t->res_T || cu.CtxSetCurrent(t->ctx) != 0) return false;
    if (!dx) return true;   // R3: the device head already wrote the plane
    return cu.MemcpyHtoD(t->res_dx, dx, sizeof(float) * (size_t)T * m->n_embd) == 0;
}

// ---- R3 of the resident step: the head on the device, per forward round,
// on the round's scored rows (the rows head_rows_bw takes): gathered from the
// round's final hidden by runs, the output norm (B2), the logits product, the
// head's twin (B5: the transforms, the row's normalizer and target logit, the
// adjoint in place), the transposed product and the norm's adjoint into
// zeroed rows, scattered into the step's dx plane. Every op the host's twin,
// so the step's bits are the host head's in a T3 build.
enum { RH_X, RH_XN, RH_LG, RH_TH, RH_DHN, RH_DXC, RH_TG, RH_PW, RH_LSE, RH_ZT, RH_ONW, RH_SUP, RH_N };
_Static_assert(RH_N == sizeof(((train_gpu_t *)0)->rh) / sizeof(CUdeviceptr), "rh[] holds RH_N planes");
const char *gpu_train_res_head_begin(model_t *m, int rows) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->res_tab || rows < 1 || cu.CtxSetCurrent(t->ctx) != 0) return "no resident step";
    if (!t->f_thead) return "the head's kernel is not in this PTX";
    if (!m->out_norm_w || m->out_norm_b) return "an output norm other than a weighted RMS norm";
    if (!m->output || !tg_weights(t, m->output)) return "the output weights are not on the device";
    size_t E = (size_t)m->n_embd, V = (size_t)m->n_vocab, r = (size_t)rows;
    size_t ns = m->n_suppress > 0 ? (size_t)m->n_suppress : 1;
    size_t sz[RH_N] = { 4 * r * E, 4 * r * E, 4 * r * V, m->logit_softcap > 0 ? 4 * r * V : 4,
                        4 * r * E, 4 * r * E, 4 * r, 4 * r, 8 * r, 4 * r, 4 * E, 4 * ns };
    for (int i = 0; i < RH_N; i++)
        if (!tg_scratch(&t->rh[i], &t->rh_cap[i], sz[i])) return "the device cannot hold the head's planes";
    if (!t->rh_frozen) {
        if (cu.MemcpyHtoD(t->rh[RH_ONW], m->out_norm_w, 4 * E) != 0 ||
            (m->n_suppress > 0 &&
             cu.MemcpyHtoD(t->rh[RH_SUP], m->suppress, 4 * (size_t)m->n_suppress) != 0))
            return "the output norm or the suppressed ids could not go up";
        t->rh_frozen = true;
    }
    // the rows no scored position writes stay +0, as the host's calloc'd dx
    if (cu.MemsetD8(t->res_dx, 0, 4 * (size_t)t->res_T * E) != 0) return "the dx plane could not be zeroed";
    return NULL;
}
bool gpu_train_res_head(model_t *m, int n, int pos, const int *run_b, const int *run_len, int nruns,
                        const int32_t *targets, const float *pos_w, int nc, double *lse, float *z_target) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->res_tab || nc < 1 || nruns < 1 || pos != t->res_last_pos || n != t->res_last_n ||
        cu.CtxSetCurrent(t->ctx) != 0)
        return false;
    double t0 = plat_now();
    int E = m->n_embd, V = m->n_vocab;
    size_t fe = sizeof(float) * (size_t)nc * E;
    CUdeviceptr pout = tg_weights(t, m->output);
    if (!pout) return false;
    int c = 0;
    for (int k = 0; k < nruns; k++) {
        if (run_b[k] < 0 || run_len[k] < 1 || run_b[k] + run_len[k] > n ||
            cu.MemcpyDtoD(t->rh[RH_X] + sizeof(float) * (size_t)c * E,
                          t->rp[RP_X] + sizeof(float) * (size_t)run_b[k] * E,
                          sizeof(float) * (size_t)run_len[k] * E) != 0)
            return false;
        c += run_len[k];
    }
    if (c != nc) return false;
    trn_args na = { E, nc, E, E, E, E, m->rms_eps };
    thead_args ha = { V, nc, V, m->n_suppress, m->logit_scale, m->logit_softcap };
    CUdeviceptr th = m->logit_softcap > 0 ? t->rh[RH_TH] : 0, pw = pos_w ? t->rh[RH_PW] : 0;
    void *p[] = { &t->rh[RH_LG], &th, &t->rh[RH_TG], &pw, &t->rh[RH_SUP], &t->rh[RH_LSE],
                  &t->rh[RH_ZT], &ha };
    KPARAMS_CHECK(k_thead, p);
    if (!trn_fw_launch(t, t->rh[RH_X], t->rh[RH_ONW], t->rh[RH_XN], &na) ||
        !tmm_launch(t, m->output, pout, t->rh[RH_XN], t->rh[RH_LG], E, V, nc) ||
        cu.MemcpyHtoD(t->rh[RH_TG], targets, sizeof(int32_t) * (size_t)nc) != 0 ||
        (pos_w && cu.MemcpyHtoD(t->rh[RH_PW], pos_w, sizeof(float) * (size_t)nc) != 0) ||
        cu.LaunchKernel(t->f_thead, (unsigned)nc, 1, 1, THEAD_THREADS, 1, 1, 0, NULL, p, NULL) != 0 ||
        cu.MemsetD8(t->rh[RH_DHN], 0, fe) != 0 ||
        !tmvt_launch(t, m->output, pout, t->rh[RH_LG], t->rh[RH_DHN], E, V, nc, true) ||
        cu.MemsetD8(t->rh[RH_DXC], 0, fe) != 0 ||
        !trn_bw_launch(t, t->rh[RH_X], t->rh[RH_ONW], t->rh[RH_DHN], t->rh[RH_DXC], &na))
        return false;
    c = 0;
    for (int k = 0; k < nruns; k++) {
        if (cu.MemcpyDtoD(t->res_dx + sizeof(float) * ((size_t)pos + run_b[k]) * E,
                          t->rh[RH_DXC] + sizeof(float) * (size_t)c * E,
                          sizeof(float) * (size_t)run_len[k] * E) != 0)
            return false;
        c += run_len[k];
    }
    bool ok = cu.CtxSynchronize() == 0 &&
              cu.MemcpyDtoH(lse, t->rh[RH_LSE], sizeof(double) * (size_t)nc) == 0 &&
              cu.MemcpyDtoH(z_target, t->rh[RH_ZT], sizeof(float) * (size_t)nc) == 0;
    t->t_res += plat_now() - t0;
    if (ok) t->n_res_head++;
    return ok;
}

// layer l's backward: the step's dx (the gradient at the layer's output) in,
// the gradient at its input out, both in the device's dx plane
bool gpu_train_res_layer_bw(model_t *m, int l) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !t->res_tab || cu.CtxSetCurrent(t->ctx) != 0) return false;
    double t0 = plat_now();
    const layer_t *ly = &m->layers[l];
    int L = m->n_layer, E = m->n_embd, T = t->res_T, nff = ly->n_ff;
    int hd = model_head_dim(m, l), nh = m->n_head, nkv = model_n_head_kv(m, l);
    int q_dim = model_q_dim(m, l), kv_dim = model_kv_dim(m, l);
    size_t fe = sizeof(float) * (size_t)T * E, fq = sizeof(float) * (size_t)T * q_dim;
    size_t fk = sizeof(float) * (size_t)T * kv_dim;
    size_t sz[RB_N] = { fe, fq, fq, fk, fq, fe, fe, fe, fq, fq, fq, fk, fk, fk, fe };
    for (int i = 0; i < RB_N; i++)
        if (!tg_scratch(&t->rb[i], &t->rb_cap[i], sz[i])) return false;
    if (!fb_planes(t, E, nff, T, site_rmax(t, L, l))) return false;
    CUdeviceptr X = t->res_tape + sizeof(float) * (size_t)l * T * E, DX = t->res_dx;
    CUdeviceptr pq = tg_weights(t, ly->wq), pk = pq ? tg_weights(t, ly->wk) : 0;
    CUdeviceptr pv = pk ? tg_weights(t, ly->wv) : 0, po = pv ? tg_weights(t, ly->wo) : 0;
    CUdeviceptr pg = po ? tg_weights(t, ly->w_gate) : 0, pu = pg ? tg_weights(t, ly->w_up) : 0;
    CUdeviceptr pd = pu ? tg_weights(t, ly->w_down) : 0;
    if (!pd) return false;
    size_t krb = model_k_row_bytes(m, l), vrb = model_v_row_bytes(m, l);
    CUdeviceptr kl = t->res_k + (size_t)l * T * krb, vl = t->res_v + (size_t)l * T * vrb;
    int kk = model_kv_kind_k(m), vk = model_kv_kind_v(m);
    int swa = model_is_swa(m, l) ? m->swa_window : 0;
    float scale = model_attn_scale(m, l);
    bool ropes = model_layer_ropes(m, l);
    CUdeviceptr fr = model_is_swa(m, l) ? (m->rope_inv_freq_local ? t->res_frl : 0)
                                        : (m->rope_inv_freq ? t->res_fr : 0);
    int half = model_rope_dim(m, l) / 2;
    float ms = model_rope_mscale(m, l);
    if (ropes && !fr) return false;
    // the attention backward's own bounds (gpu_train_attn_bw's on the slot path)
    if (!t->f_tab_p || hd < 1 || hd > TAB_MAX_HD || nkv < 1 || nh % nkv) return false;
    trn_args ne_a = { E, T, E, E, E, E, m->rms_eps };
    tadd_args xa_a = { T, E, E, E };
    // ---- the recompute (lbw_recompute): the attention norm, Q and its
    // adapter, its norm and rope; K before its norm where the K norm's adjoint
    // needs it; the attention over the cache's rows; O and its adapter; the
    // residual; the FFN norm and front
    CUdeviceptr Q = t->rb[RB_Q];
    if (!trn_fw_launch(t, X, t->res_tab[l].an, t->rb[RB_XN1], &ne_a) ||
        !tmm_launch(t, ly->wq, pq, t->rb[RB_XN1], Q, E, q_dim, T) ||
        !site_fw(t, tg_site(t, L, l, 3), t->rb[RB_XN1], E, Q, T))
        return false;
    if (ly->qnorm_w) {   // qpre kept for the norm's adjoint, q normed from it
        trn_args qa = { hd, T * nh, hd, hd, hd, hd, m->rms_eps };
        if (cu.MemcpyDtoD(t->rb[RB_QP], Q, fq) != 0 ||
            !trn_fw_launch(t, t->rb[RB_QP], t->res_tab[l].qn, Q, &qa))
            return false;
    }
    trope_args rq = { nh, hd, half, m->rope_neox, T, 0, q_dim, 0, ms };
    if (ropes && !trope_launch(t, Q, fr, &rq)) return false;
    if (ly->knorm_w &&
        (!tmm_launch(t, ly->wk, pk, t->rb[RB_XN1], t->rb[RB_KP], E, kv_dim, T) ||
         !site_fw(t, tg_site(t, L, l, 4), t->rb[RB_XN1], E, t->rb[RB_KP], T)))
        return false;
    tattn_args aa = { T, nh, nh / nkv, hd, q_dim, kv_dim, swa, (ka_u64)krb, (ka_u64)vrb, scale,
                      kk, vk, 0 };
    trn_args fn_a = { E, T, E, E, E, E, m->rms_eps };
    if (!tattn_launch(t, kl, vl, Q, t->rb[RB_AO], &aa) ||
        !tmm_launch(t, ly->wo, po, t->rb[RB_AO], t->rb[RB_OB], q_dim, E, T) ||
        !site_fw(t, tg_site(t, L, l, 6), t->rb[RB_AO], q_dim, t->rb[RB_OB], T) ||
        cu.MemcpyDtoD(t->rb[RB_XA], X, fe) != 0 ||
        !tadd_launch(t, t->rb[RB_XA], t->rb[RB_OB], &xa_a) ||
        !trn_fw_launch(t, t->rb[RB_XA], t->res_tab[l].fn, t->fb[FB_X], &fn_a) ||
        !ffn_front(t, L, l, ly->w_gate, ly->w_up, E, nff, T))
        return false;
    // ---- the FFN and its norm (lbw_ffn_and_output): the branch's gradient is
    // dx itself (no residual scale, no sandwich norm in scope); down, the
    // activation's adjoint, gate, up into dxn2; dxa = dx + the norm's adjoint
    size_t nf = sizeof(float) * (size_t)T * nff;
    if (cu.MemcpyDtoD(t->fb[FB_Y], DX, fe) != 0 || cu.MemsetD8(t->fb[FB_DH], 0, nf) != 0 ||
        !tmvt_launch(t, ly->w_down, pd, t->fb[FB_Y], t->fb[FB_DH], nff, E, T, true) ||
        !site_bw(t, tg_site(t, L, l, 2), t->fb[FB_H], t->fb[FB_Y], t->fb[FB_DH], T) ||
        !tffn_bw_launch(t, t->fb[FB_G], t->fb[FB_U], t->fb[FB_DH], t->fb[FB_DG], t->fb[FB_DU],
                        T * nff, ACT_SILU) ||
        cu.MemsetD8(t->fb[FB_DX], 0, fe) != 0 ||
        !tmvt_launch(t, ly->w_gate, pg, t->fb[FB_DG], t->fb[FB_DX], E, nff, T, true) ||
        !site_bw(t, tg_site(t, L, l, 0), t->fb[FB_X], t->fb[FB_DG], t->fb[FB_DX], T) ||
        !tmvt_launch(t, ly->w_up, pu, t->fb[FB_DU], t->fb[FB_DX], E, nff, T, true) ||
        !site_bw(t, tg_site(t, L, l, 1), t->fb[FB_X], t->fb[FB_DU], t->fb[FB_DX], T) ||
        cu.MemcpyDtoD(t->rb[RB_DXA], DX, fe) != 0 ||
        !trn_bw_launch(t, t->rb[RB_XA], t->res_tab[l].fn, t->fb[FB_DX], t->rb[RB_DXA], &fn_a))
        return false;
    // ---- O: its transpose and its adapter's backward into dao (zero-started)
    if (cu.MemsetD8(t->rb[RB_DAO], 0, fq) != 0 ||
        !tmvt_launch(t, ly->wo, po, t->rb[RB_DXA], t->rb[RB_DAO], q_dim, E, T, true) ||
        !site_bw(t, tg_site(t, L, l, 6), t->rb[RB_AO], t->rb[RB_DXA], t->rb[RB_DAO], T))
        return false;
    // ---- the attention's backward (lbw_attention) on the cache's rows
    tab_args ta = { T, nh, nh / nkv, hd, q_dim, kv_dim, swa, (unsigned long long)krb,
                    (unsigned long long)vrb, scale };
    if (cu.MemsetD8(t->rb[RB_DQ], 0, fq) != 0 || cu.MemsetD8(t->rb[RB_DK], 0, fk) != 0 ||
        cu.MemsetD8(t->rb[RB_DV], 0, fk) != 0 ||
        !attn_bw_core(t, &ta, kl, vl, Q, t->rb[RB_DAO], t->rb[RB_DQ], t->rb[RB_DK], t->rb[RB_DV]))
        return false;
    t->n_ab++;   // the record's attention_device_calls, a layer's backward as on the slot path
    // ---- the projections (lbw_projections): rope's adjoint on dq and dk, the
    // Q and K norms' adjoints per head into fresh rows, then Q (zero-started
    // dxn1), K and V: each transpose, then its adapter's backward
    trope_args uq = { nh, hd, half, m->rope_neox, T, 0, q_dim, 1, ms };
    trope_args uk = { nkv, hd, half, m->rope_neox, T, 0, kv_dim, 1, ms };
    if (ropes && (!trope_launch(t, t->rb[RB_DQ], fr, &uq) || !trope_launch(t, t->rb[RB_DK], fr, &uk)))
        return false;
    CUdeviceptr dq = t->rb[RB_DQ], dk = t->rb[RB_DK];
    if (ly->qnorm_w) {
        trn_args qa = { hd, T * nh, hd, hd, hd, hd, m->rms_eps };
        if (cu.MemsetD8(t->rb[RB_DQ2], 0, fq) != 0 ||
            !trn_bw_launch(t, t->rb[RB_QP], t->res_tab[l].qn, dq, t->rb[RB_DQ2], &qa))
            return false;
        dq = t->rb[RB_DQ2];
    }
    if (ly->knorm_w) {
        trn_args ka = { hd, T * nkv, hd, hd, hd, hd, m->rms_eps };
        if (cu.MemsetD8(t->rb[RB_DK2], 0, fk) != 0 ||
            !trn_bw_launch(t, t->rb[RB_KP], t->res_tab[l].kn, dk, t->rb[RB_DK2], &ka))
            return false;
        dk = t->rb[RB_DK2];
    }
    if (cu.MemsetD8(t->rb[RB_DXN1], 0, fe) != 0 ||
        !tmvt_launch(t, ly->wq, pq, dq, t->rb[RB_DXN1], E, q_dim, T, true) ||
        !site_bw(t, tg_site(t, L, l, 3), t->rb[RB_XN1], dq, t->rb[RB_DXN1], T) ||
        !tmvt_launch(t, ly->wk, pk, dk, t->rb[RB_DXN1], E, kv_dim, T, true) ||
        !site_bw(t, tg_site(t, L, l, 4), t->rb[RB_XN1], dk, t->rb[RB_DXN1], T) ||
        !tmvt_launch(t, ly->wv, pv, t->rb[RB_DV], t->rb[RB_DXN1], E, kv_dim, T, true) ||
        !site_bw(t, tg_site(t, L, l, 5), t->rb[RB_XN1], t->rb[RB_DV], t->rb[RB_DXN1], T))
        return false;
    // ---- the input (lbw_input_grad): dx = dxa + the attention norm's adjoint
    if (cu.MemcpyDtoD(DX, t->rb[RB_DXA], fe) != 0 ||
        !trn_bw_launch(t, X, t->res_tab[l].an, t->rb[RB_DXN1], DX, &ne_a))
        return false;
    t->t_res += plat_now() - t0;
    return true;
}

// the end of a resident backward: every launch done (the sites' gradients
// then come back through gpu_train_site_pull)
bool gpu_train_res_bw_end(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    return t && cu.CtxSetCurrent(t->ctx) == 0 && cu.CtxSynchronize() == 0;
}

// ---- R4 of the resident step: the optimizer on the device (gpu.h)
bool gpu_train_res_adam_ok(model_t *m) {
    train_gpu_t *t = m->train_gpu;
    return t && t->f_tadam && t->f_tscale && t->f_tfinite && t->site && m->n_layer >= 1;
}

// The moments' layout, from the sites the step pushed: once a run (an
// adapter's shapes do not change within one), the moments zeroed. The order
// is the host's table order: per layer the slots ascending (Q K V O gate up
// down, the sites 3 4 5 6 0 1 2), each A then B.
static bool res_opt_layout(train_gpu_t *t, int n_layer) {
    if (t->o_n) return true;
    static const int ord[7] = { 3, 4, 5, 6, 0, 1, 2 };
    size_t cap = (size_t)n_layer * 14;
    free(t->o_off); free(t->o_len); free(t->o_gptr); free(t->o_seg_site); free(t->o_site_seg);
    t->o_off = calloc(cap, sizeof *t->o_off);
    t->o_len = calloc(cap, sizeof *t->o_len);
    t->o_gptr = calloc(cap, sizeof *t->o_gptr);
    t->o_seg_site = calloc(cap, sizeof *t->o_seg_site);
    t->o_site_seg = calloc((size_t)n_layer * 7, sizeof *t->o_site_seg);
    if (!t->o_off || !t->o_len || !t->o_gptr || !t->o_seg_site || !t->o_site_seg) return false;
    size_t off = 0;
    int k = 0;
    for (int l = 0; l < n_layer; l++) {
        for (int w = 0; w < 7; w++) {
            int si = l * 7 + ord[w];
            t->o_site_seg[si] = -1;
            struct tsite *st = tg_site(t, n_layer, l, ord[w]);
            if (!st || !st->r) continue;
            t->o_site_seg[si] = k;
            t->o_off[k] = off; t->o_len[k] = (uint64_t)st->r * (uint64_t)st->n_in;
            t->o_seg_site[k] = si * 2; off += t->o_len[k]; k++;
            t->o_off[k] = off; t->o_len[k] = (uint64_t)st->n_out * (uint64_t)st->r;
            t->o_seg_site[k] = si * 2 + 1; off += t->o_len[k]; k++;
        }
    }
    if (!k) return false;
    size_t fb = sizeof(float) * off;
    if (!tg_scratch(&t->oa[0], &t->oa_cap[0], fb) || !tg_scratch(&t->oa[1], &t->oa_cap[1], fb) ||
        !tg_scratch(&t->ot[0], &t->ot_cap[0], sizeof(uint64_t) * (size_t)k) ||
        !tg_scratch(&t->ot[1], &t->ot_cap[1], sizeof(uint64_t) * (size_t)k) ||
        !tg_scratch(&t->ot[2], &t->ot_cap[2], sizeof(int)) ||
        cu.MemsetD8(t->oa[0], 0, fb) != 0 || cu.MemsetD8(t->oa[1], 0, fb) != 0 ||
        cu.MemcpyHtoD(t->ot[1], t->o_len, sizeof(uint64_t) * (size_t)k) != 0)
        return false;
    t->o_nseg = k;
    t->o_n = off;
    return true;
}

// the finite check's table of the segments' gradient addresses: the sites'
// ga and gb, up again only when a site's buffer moved since it was taken
static bool res_opt_gptr(train_gpu_t *t) {
    bool moved = false;
    for (int k = 0; k < t->o_nseg; k++) {
        const struct tsite *st = &t->site[t->o_seg_site[k] / 2];
        uint64_t p = (uint64_t)((t->o_seg_site[k] & 1) ? st->gb : st->ga);
        if (p != t->o_gptr[k]) { t->o_gptr[k] = p; moved = true; }
    }
    return !moved || cu.MemcpyHtoD(t->ot[0], t->o_gptr, sizeof(uint64_t) * (size_t)t->o_nseg) == 0;
}

// a site's first segment (A; B is the next), -1 for a site without an adapter
static bool res_opt_site(train_gpu_t *t, int n_layer, int l, int which, int *k) {
    if (l < 0 || l >= n_layer || which < 0 || which >= 7 || !res_opt_layout(t, n_layer)) return false;
    *k = t->o_site_seg[l * 7 + which];
    return true;
}

// the moments' arena (OA_M 0, OA_V 1) of ma, va, mb, vb in turn, and the segment
static CUdeviceptr res_opt_moment(train_gpu_t *t, int k, int i, size_t *n) {
    int s = k + (i >= 2);
    *n = (size_t)t->o_len[s];
    return t->oa[i & 1] + sizeof(float) * (size_t)t->o_off[s];
}

bool gpu_train_res_optim_put(model_t *m, int l, int which, const float *ma, const float *va,
                             const float *mb, const float *vb) {
    train_gpu_t *t = m->train_gpu;
    int k = -1;
    if (!t || !t->site || cu.CtxSetCurrent(t->ctx) != 0 || !res_opt_site(t, m->n_layer, l, which, &k))
        return false;
    if (k < 0) return true;
    const float *src[4] = { ma, va, mb, vb };
    for (int i = 0; i < 4; i++) {
        size_t n = 0;
        CUdeviceptr d = res_opt_moment(t, k, i, &n);
        if (src[i] ? cu.MemcpyHtoD(d, src[i], sizeof(float) * n) != 0
                   : cu.MemsetD8(d, 0, sizeof(float) * n) != 0)
            return false;
    }
    return true;
}

bool gpu_train_res_optim_get(model_t *m, int l, int which, float *ma, float *va, float *mb,
                             float *vb) {
    train_gpu_t *t = m->train_gpu;
    int k = -1;
    if (!t || !t->site || cu.CtxSetCurrent(t->ctx) != 0 || !res_opt_site(t, m->n_layer, l, which, &k) ||
        cu.CtxSynchronize() != 0)
        return false;
    if (k < 0) return true;
    float *dst[4] = { ma, va, mb, vb };
    for (int i = 0; i < 4; i++) {
        size_t n = 0;
        CUdeviceptr d = res_opt_moment(t, k, i, &n);
        if (!dst[i] || cu.MemcpyDtoH(dst[i], d, sizeof(float) * n) != 0) return false;
    }
    return true;
}

int gpu_train_res_adam(model_t *m, float scale, const tadam_args *a, bool plant_nan) {
    train_gpu_t *t = m->train_gpu;
    if (!gpu_train_res_adam_ok(m) || cu.CtxSetCurrent(t->ctx) != 0 || !res_opt_layout(t, m->n_layer) ||
        !res_opt_gptr(t))
        return -1;
    // RUNNER_TRAIN_PROF: each phase's wall time, a sync after each (the bytes
    // are the same either way)
    static int opt_prof = -1;
    if (opt_prof < 0) opt_prof = getenv("RUNNER_TRAIN_PROF") != NULL;
    double p0 = plat_now(), p1 = p0, p2 = p0;
    if (plant_nan) {   // the test seam: the first segment's first gradient, the device's copy
        float nan;
        uint32_t qb = 0x7fc00000u;
        memcpy(&nan, &qb, sizeof nan);
        if (cu.MemcpyHtoD((CUdeviceptr)t->o_gptr[0], &nan, sizeof nan) != 0) return -1;
    }
    // the mean's scale on each site's own gradients, in place (the next step's
    // windows push the host's afresh)
    for (int k = 0; scale != 1.0f && k < t->o_nseg; k++) {
        CUdeviceptr g = (CUdeviceptr)t->o_gptr[k];
        unsigned long long n = t->o_len[k];
        float f = scale;
        void *p[] = { &g, &n, &f };
        KPARAMS_CHECK(k_tscale, p);
        if (cu.LaunchKernel(t->f_tscale, (unsigned)((n + TADAM_THREADS - 1) / TADAM_THREADS), 1, 1,
                            TADAM_THREADS, 1, 1, 0, NULL, p, NULL) != 0)
            return -1;
    }
    if (opt_prof) {
        if (cu.CtxSynchronize() != 0) return -1;
        p1 = plat_now();
    }
    // the device's copy finite, before AdamW reads it
    int one = 1, ok = 0, ns = t->o_nseg;
    void *pf[] = { &t->ot[0], &t->ot[1], &ns, &t->ot[2] };
    KPARAMS_CHECK(k_tfinite, pf);
    if (cu.MemcpyHtoD(t->ot[2], &one, sizeof one) != 0 ||
        cu.LaunchKernel(t->f_tfinite, 64, (unsigned)ns, 1, TADAM_THREADS, 1, 1, 0, NULL, pf, NULL) != 0 ||
        cu.CtxSynchronize() != 0 || cu.MemcpyDtoH(&ok, t->ot[2], sizeof ok) != 0)
        return -1;
    p2 = plat_now();
    if (!ok) return 0;
    // AdamW a segment at a time: the site's A or B in place, its gradients, its
    // slice of the moments
    for (int k = 0; k < t->o_nseg; k++) {
        const struct tsite *st = &t->site[t->o_seg_site[k] / 2];
        size_t o = sizeof(float) * (size_t)t->o_off[k];
        CUdeviceptr th = (t->o_seg_site[k] & 1) ? st->b : st->a;
        CUdeviceptr g = (CUdeviceptr)t->o_gptr[k], mo = t->oa[0] + o, vo = t->oa[1] + o;
        tadam_args aa = *a;
        aa.n = t->o_len[k];
        void *p[] = { &th, &g, &mo, &vo, &aa };
        KPARAMS_CHECK(k_tadam, p);
        if (cu.LaunchKernel(t->f_tadam, (unsigned)((aa.n + TADAM_THREADS - 1) / TADAM_THREADS), 1, 1,
                            TADAM_THREADS, 1, 1, 0, NULL, p, NULL) != 0)
            return -1;
    }
    if (cu.CtxSynchronize() != 0) return -1;
    if (opt_prof)
        fprintf(stderr, "train-prof: device optimizer: scale %.3fs, finite check %.3fs, AdamW %.3fs "
                "(%d segments)\n", p1 - p0, p2 - p1, plat_now() - p2, t->o_nseg);
    return 1;
}

bool gpu_train_site_ab_pull(model_t *m, int l, int which, float *a, float *b) {
    train_gpu_t *t = m->train_gpu;
    if (!t || cu.CtxSetCurrent(t->ctx) != 0) return false;
    struct tsite *st = tg_site(t, m->n_layer, l, which);
    if (!st) return false;
    if (!st->r) return true;
    return cu.CtxSynchronize() == 0 &&
           cu.MemcpyDtoH(a, st->a, sizeof(float) * (size_t)st->r * st->n_in) == 0 &&
           cu.MemcpyDtoH(b, st->b, sizeof(float) * (size_t)st->n_out * st->r) == 0;
}
// R8.24.1 B: the backward's recompute of layer l's FFN front: xn2 (T rows of
// n_embd, packed) goes up and stays, with g, u and act(g)*u, for the sites
bool gpu_train_ffn_recompute(model_t *m, int l, const gguf_tensor *wg,
                             const gguf_tensor *wu, const float *xn2, int E, int nff,
                             int T) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !wg || !wu || T < 1 || cu.CtxSetCurrent(t->ctx) != 0) return false;
    double t0 = plat_now();
    if (!fb_planes(t, E, nff, T, site_rmax(t, m->n_layer, l)) ||
        cu.MemcpyHtoD(t->fb[FB_X], xn2, sizeof(float) * (size_t)T * E) != 0)
        return false;
    double k0 = plat_now();
    if (!ffn_front(t, m->n_layer, l, wg, wu, E, nff, T)) return false;
    t->k_mm += plat_now() - k0;
    t->t_mm += plat_now() - t0;
    t->n_mm += 2;
    return true;
}

// R8.24.1 B: layer l's FFN sites backward on the device, in the host's order
// (lbw_ffn_and_output): dbr (T packed rows) up; down: dh from zero by the
// transposed product, the down adapter (x = act(g)*u); dg, du (B1); gate:
// dxn2 from zero, the gate adapter (x = xn2); up: into dxn2, the up adapter;
// dxn2 back. The sites' ga and gb accumulate on the device.
bool gpu_train_ffn_bw(model_t *m, int l, const gguf_tensor *wg, const gguf_tensor *wu,
                      const gguf_tensor *wd, const float *dbr, float *dxn2, int E,
                      int nff, int T) {
    train_gpu_t *t = m->train_gpu;
    if (!t || !wg || !wu || !wd || T < 1 || cu.CtxSetCurrent(t->ctx) != 0) return false;
    double t0 = plat_now();
    CUdeviceptr pg = tg_weights(t, wg), pu = pg ? tg_weights(t, wu) : 0;
    CUdeviceptr pd = pu ? tg_weights(t, wd) : 0;
    size_t ne = sizeof(float) * (size_t)T * E, nf = sizeof(float) * (size_t)T * nff;
    if (!pd || cu.MemcpyHtoD(t->fb[FB_Y], dbr, ne) != 0) return false;
    double k0 = plat_now();
    bool ok = cu.MemsetD8(t->fb[FB_DH], 0, nf) == 0 &&
              tmvt_launch(t, wd, pd, t->fb[FB_Y], t->fb[FB_DH], nff, E, T, true) &&
              site_bw(t, tg_site(t, m->n_layer, l, 2), t->fb[FB_H], t->fb[FB_Y],
                      t->fb[FB_DH], T) &&
              tffn_bw_launch(t, t->fb[FB_G], t->fb[FB_U], t->fb[FB_DH], t->fb[FB_DG],
                             t->fb[FB_DU], T * nff, ACT_SILU) &&
              cu.MemsetD8(t->fb[FB_DX], 0, ne) == 0 &&
              tmvt_launch(t, wg, pg, t->fb[FB_DG], t->fb[FB_DX], E, nff, T, true) &&
              site_bw(t, tg_site(t, m->n_layer, l, 0), t->fb[FB_X], t->fb[FB_DG],
                      t->fb[FB_DX], T) &&
              tmvt_launch(t, wu, pu, t->fb[FB_DU], t->fb[FB_DX], E, nff, T, true) &&
              site_bw(t, tg_site(t, m->n_layer, l, 1), t->fb[FB_X], t->fb[FB_DU],
                      t->fb[FB_DX], T) &&
              cu.CtxSynchronize() == 0;
    if (!ok) return false;
    t->k_mvt += plat_now() - k0;
    if (cu.MemcpyDtoH(dxn2, t->fb[FB_DX], ne) != 0) return false;
    t->t_mvt += plat_now() - t0;
    t->n_mvt += 3;
    return true;
}

// Discrete VRAM: the hidden states and per-row logits live device-side and
// the CPU verify walk cannot read them without copies the design does not
// want on this path. Full-offload speculative decoding stays refused here.
// Speculative verify on CUDA: a full split emits every row's head into
// g->logits (fwd_tile, spec_want_all) and gpu_forward_batch brings the rows
// to h_logits; the walk reads them by row. A partial split hands the
// boundary rows to the CPU, which serves the walk itself.
bool gpu_spec_keep_ok(const model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    return g && m->gpu_layers >= m->n_layer && m->spec_batch <= MVB;
}

// cuda_fwd_tiles copies each tile's final residual to the host, the copy a
// partial split makes at its boundary. The wide hyper-connection residual
// is not handed.
bool gpu_hidden_rows_ok(const model_t *m) {
    return m && m->gpu && !m->hyper_conn;
}

// The selections enc_mv and the MoE path make for this instance (plan P1;
// docs/kernel-routes.md has each one's obligation): whether one-token decode
// replays its graph, the tensor-core GEMM's mode (promoted per type and
// architecture, forced on, or off), the int8-activation GEMVs, the
// small-batch twins, and the MoE prefill path (eager, fused, by-expert where
// a tile admits it, or grouped).
const char *gpu_route_detail(const model_t *m) {
    const gpu_t *g = m ? m->gpu : NULL;
    if (!g) return "";
    static _Thread_local char buf[240];
    if (g_tc_state == TC_ENV_UNSET) (void)tc_on(m, T_Q4_K);   // reads the env once
    // window: the prompt columns one pass of the device layers takes
    // (model_gpu_window); tc_cols: the column tile each tensor-core GEMM
    // launch covers inside it, so a window of 512 is 8 such launches
    // tc: the promoted, forced or off state, then "+nvfp4" where
    // RUNNER_CUDA_TC_NVFP4=1 forces NVFP4's route and "-nvfp4" where =0 holds
    // it off; i8: the int8 tensor-core prefill (RUNNER_CUDA_I8) armed, its
    // kernels loaded and its buffers made, so a receipt names that route;
    // " attn_wide=on" where k_attn_tcw takes some layer of this model
    bool wide = false;
    if (attn_tcw_on(m) && !model_kv_kind_k(m) && !model_kv_kind_v(m))
        for (int l = 0; l < m->n_layer && !wide; l++) {
            int hd = model_head_dim(m, l);
            wide = !(g->sw->sinks && g->sw->sinks[l]) &&
                   ((g->sw->f_attn_tcw && hd % 128 == 0 && hd >= 256 && hd <= 512) ||
                    (g->sw->f_attn_tcw_mla && tcw_mla_vlo(m, hd) >= 0));
        }
    snprintf(buf, sizeof buf, "graph=%s tc=%s%s tc2=%s q8x=%s i8=%s small_batch=%s attn_tile=%s%s "
             "window=%d tc_cols=%d%s%s%s",
             g->graph_bad ? "off" : g->gexec[0] || g->gexec[1] ? "replay" : "none",
             g_tc_state < 0 || moe_tc_family(m)
                 ? (moe_tc_family(m) ? (tc_on(m, T_Q4_K) ? "moe-tc" : "off")
                                     : tc_default_takes(m) ? "taken" : "off")
                 : g_tc_state ? "forced" : "off",
             g_tc_state >= 0 || tc_nvfp4_env() < 0 ? "" : tc_nvfp4_env() ? "+nvfp4" : "-nvfp4",
             !g->xh ? "off" : g->sw->mod80 ? "on-sm80" : "on",
             gpu_q8x_on() ? "on" : "off", g->i8_xq && g->sw->f_quant_i8 ? "on" : "off",
             "on",   // small_batch: always since R18.8.11; the token stays for receipts
             attn_tc_on(m) ? (attn_dec_on() ? "tc+dec" : "tc")
             : attn_tile_on() ? (attn_dec_on() ? "on+dec" : "on") : (attn_dec_on() ? "dec" : "off"),
             wide ? " attn_wide=on" : "",
             g->win, g->xh ? G2_BN : TC_N,
             m->n_expert > 0 ? " moe=" : "",
             m->n_expert > 0 ? (g->moe_q2_slots ? "eager+slots"
                                : !g->moe_fused_ok ? "eager" : g->moe_grouped_ok ? "grouped"
                                : g->moe_twin_ok && moe_twin_on(g, m) ? "by-expert" : "fused") : "",
             recur_seq_admits(g, m) ? " recur=tile" : "");
    return buf;
}
void gpu_kv_host_wrote(model_t *m, int lo) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g) return;
    if (lo < 0) lo = 0;
    qsa_delta_rewind(g, m, lo);
    kv_dirty_clamp_below(g, m, lo);
    if (lo < g->kv_rows) g->kv_rows = lo;
}

bool gpu_kv_sync_host(model_t *m, int upto) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || g->kv_dirty_lo >= g->kv_dirty_hi) return true;
    int hi = (upto < 0 || upto > g->kv_dirty_hi) ? g->kv_dirty_hi : upto;
    if (hi <= g->kv_dirty_lo) return true;
    if (atomic_load(&g_test_fail_kv_sync)) return false;
    if (!g->sw || !g->sw->ctx || cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    if (g->stream && cu.StreamSynchronize(g->stream) != 0) return false;
    int lo = g->kv_dirty_lo;
    // Unpoison [lo, hi) before cuMemcpyDtoH writes host kcache/vcache; re-poison
    // on error so an unsynced row can never be read in sanitized builds.
    kv_asan_mark(m, lo, hi, false);
    bool ok = kv_copyback(g, m, lo, hi);
    if (!ok) {
        kv_asan_mark(m, lo, hi, true);
        return false;
    }
    g->kv_dirty_lo = hi;
    if (g->kv_dirty_lo >= g->kv_dirty_hi) { g->kv_dirty_lo = 0; g->kv_dirty_hi = 0; }
    return true;
}

void gpu_kv_dirty_range(const model_t *m, int *lo, int *hi) {
    const gpu_t *g = m ? m->gpu : NULL;
    int dlo = (g && g->kv_dirty_lo < g->kv_dirty_hi) ? g->kv_dirty_lo : 0;
    int dhi = (g && g->kv_dirty_lo < g->kv_dirty_hi) ? g->kv_dirty_hi : 0;
    if (lo) *lo = dlo;
    if (hi) *hi = dhi;
}

void gpu_test_set_kv_sync_fail(bool on) {
    atomic_store(&g_test_fail_kv_sync, on);
}

float *gpu_spec_logits(model_t *m, int row) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || !g->h_logits || row < 0 || row >= m->spec_batch) return NULL;
    return g->h_logits + (size_t)row * m->n_vocab;
}

// The host half of gpu_batch_create: the member table and the batch's own
// reference to the upload, which batch_release_device gives back after the
// graphs and buffers are destroyed (gpu_batch_free, on a partial create too).
// No driver call (tests/test_batch_owner.c runs it without one).
static gpu_batch *batch_host_new(model_t **seqs, int n, gpu_t *lead) {
    gpu_batch *b = calloc(1, sizeof(gpu_batch));
    if (!b) {
        fprintf(stderr, "gpu: CUDA batch state allocation failed — using "
                "sequential GPU forwards\n");
        return NULL;
    }
    b->seqs = malloc(sizeof(model_t *) * (size_t)n);
    if (!b->seqs) {
        fprintf(stderr, "gpu: CUDA batch sequence-table allocation failed — "
                "using sequential GPU forwards\n");
        free(b);
        return NULL;
    }
    b->lora_members = calloc((size_t)n, sizeof(*b->lora_members));
    if (!b->lora_members) {
        free(b->seqs);
        free(b);
        return NULL;
    }
    memcpy(b->seqs, seqs, sizeof(model_t *) * (size_t)n);
    for (int i = 0; i < n; i++) {
        gpu_t *g = seqs[i]->gpu;
        b->lora_members[i] = (batch_lora_member){
            g, g ? g->lora_generation : 0, seqs[i]->lora_id
        };
    }
    b->n = n;
    b->lead = lead;
    b->sw = lead->sw;
    shared_retain(b->sw);
    model_t *m0 = seqs[0];
    b->n_vocab = m0->n_vocab;
    b->n_embd  = m0->n_embd;
    b->xdim = model_xdim(m0, 0);
    for (int l = 0; l < m0->n_layer; l++)
        if (model_q_dim(m0, l) > b->xdim) b->xdim = model_q_dim(m0, l);
    return b;
}

gpu_batch *gpu_batch_create(model_t **seqs, int n, char *why, size_t why_cap) {
    gpu_t *lead = NULL;
    if (!batch_eligible(seqs, n, &lead, why, why_cap)) return NULL;
    model_t *m0 = seqs[0];
    gpu_batch *b = batch_host_new(seqs, n, lead);
    if (!b) {
        if (why && why_cap) snprintf(why, why_cap, "CUDA batch host allocation failed");
        return NULL;
    }

    CUresult ctx_rc = cu.CtxSetCurrent(b->sw->ctx);
    if (ctx_rc != 0) {
        fprintf(stderr, "gpu: CUDA batch context selection failed: %s — "
                "using sequential GPU forwards\n", cu_err(ctx_rc));
        if (why && why_cap) snprintf(why, why_cap, "CUDA batch context selection failed");
        goto fail;
    }
    CK(cu.MemAlloc(&b->logits_n, sizeof(float) * (size_t)MVB * b->n_vocab));
    CK(cu.MemAlloc(&b->pos_d, sizeof(int) * MVB));
    CK(cu.MemAlloc(&b->kcp_d, sizeof(uint64_t) * MVB));
    CK(cu.MemAlloc(&b->vcp_d, sizeof(uint64_t) * MVB));
    b->h_logits = malloc(sizeof(float) * (size_t)MVB * b->n_vocab);
    if (!b->h_logits) {
        fprintf(stderr, "gpu: CUDA batch host-logit allocation failed — using "
                "sequential GPU forwards\n");
        if (why && why_cap) snprintf(why, why_cap, "CUDA batch host-logit allocation failed");
        goto fail;
    }
    // no stream means no graphs; plain launches still work, just slower.
    // gemma4's V-copy path (ly->wv == NULL) uses a synchronous MemsetD8 that
    // cannot be captured, same as the solo decode graph refuses it.
    b->graph_bad = lead->stream == NULL || !cu_graphs_ok();
    if (b->graph_bad) b->graph_why = "no stream to capture on (or the driver has no graph API)";
    for (int l = 0; l < m0->n_layer; l++)
        if (!m0->layers[l].wv && !v_from_k_capturable(m0, l)) {
            b->graph_bad = true;
            if (!b->graph_why)
                b->graph_why = "a layer without a V projection that is not built on the stream (a synchronous memset)";
        }
    if (m0->n_ff_shexp > 0 && !cu.MemcpyDtoDAsync) {
        b->graph_bad = true;
        if (!b->graph_why) b->graph_why = "shared expert input requires a synchronous device copy";
    }
    b->moe_limb = lead->moe_limb_ok;
    b->moe_renorm = lead->moe_renorm;
    b->moe_grouped = batch_moe_groups(lead, m0);
    if (b->moe_grouped) {
        b->graph_bad = true;
        if (!b->graph_why) b->graph_why = "grouped MoE reads back live expert routing";
    }
    // R3.82: each column's mixer launch names its own sequence's recurrent
    // state, a pointer a captured graph would hold across a change of members
    if (m0->qwen35) {
        b->graph_bad = true;
        if (!b->graph_why)
            b->graph_why = "qwen35's recurrent mixer (each column's launch names its own sequence's state)";
    }
    return b;

fail:
    if (why && why_cap && !why[0])
        snprintf(why, why_cap, "CUDA batch device allocation failed");
    gpu_batch_free(b);
    return NULL;
}

bool gpu_batch_tiles_used(const gpu_batch *b) { (void)b; return false; }

// The batch's device side: its graphs and buffers, destroyed in the upload's
// context while the batch's reference still keeps that context, then the
// reference. Afterwards the batch is a host shell that declines every step
// (gpu_batch_decode). Idempotent.
static void batch_release_device(gpu_batch *b) {
    if (!b->sw) return;
    if (b->sw->ctx) cu.CtxSetCurrent(b->sw->ctx);
    for (int i = 0; i <= MVB; i++) {
        if (b->gexec[i] && cu.GraphExecDestroy) cu.GraphExecDestroy(b->gexec[i]);
        if (b->graph[i] && cu.GraphDestroy) cu.GraphDestroy(b->graph[i]);
        b->gexec[i] = NULL; b->graph[i] = NULL;
    }
    CUdeviceptr bufs[] = { b->logits_n, b->pos_d, b->kcp_d, b->vcp_d };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(*bufs); i++)
        if (bufs[i]) cu.MemFree(bufs[i]);
    b->logits_n = b->pos_d = b->kcp_d = b->vcp_d = 0;
    gpu_weights *w = b->sw;
    b->sw = NULL;
    shared_release(w);
}

void gpu_batch_free(gpu_batch *b) {
    if (!b) return;
    batch_release_device(b);
    free(b->h_logits);
    free(b->lora_members);
    free(b->seqs);
    free(b);
}

// The lead supplies the scratch and the graphs, so a batch whose lead gave up
// its backend (gpu_runtime_failure) can never step again. Its device side goes
// at once rather than at gpu_batch_free, which a server reaches only when it
// stops: the batch's reference would otherwise keep the upload resident after
// every member released it.
void gpu_batch_release_orphaned(gpu_batch *b) {
    if (b && b->sw && b->n > 0 && b->seqs[0]->gpu != b->lead) batch_release_device(b);
}

bool gpu_batch_is_orphaned(const gpu_batch *b) {
    return !b || !b->sw;
}

// Matvec for a decode microbatch. The selection rule is the whole correctness
// argument: pick the MULTI-COLUMN TWIN of whatever kernel gpu_forward_batch
// would have picked at batch 1 — f_gemvb where f_gemv exists, f_mvb otherwise
// — so each column reproduces the lone-token result bit for bit. It must never
// reach for f_gemm: the prefill GEMM is faster and reassociates the reduction,
// which is exactly the trade this path exists to refuse.
static bool enc_mv_batch(gpu_t *g, model_t *m, gguf_tensor *w, CUdeviceptr x,
                         CUdeviceptr y, int n_in, int n_out, CUdeviceptr bias,
                         int batch, int xs, int ys) {
    CUdeviceptr weights = 0;
    uint64_t w_off = 0;
    if (!binding_find(g->sw, m, w, &weights, &w_off)) {
        gpu_first_error("tensor '%s' is not resident on the device "
                        "(no binding covers it)", w->name);
        return false;
    }
    mv_args a = { n_in, n_out, w_off, bias != 0, batch, xs, ys };
    CUdeviceptr bp = bias ? bias : g->sw->dummy;
    void *p[] = { &weights, &x, &y, &a, &bp };
    KPARAMS_CHECK(k_mv_bf16_b, p);
    KPARAMS_CHECK(k_mv_f16_b, p);
    KPARAMS_CHECK(k_mv_f32_b, p);
    // GEMM-shaped twins stage x in shared memory and give 8 rows per block;
    // without that, MVB scattered global x-loads per decoded weight make a
    // microbatch L1-bound and it loses to running the sequences separately.
    CUfunction f = batch >= 2 && batch <= 8 && g->sw->f_gemvx[batch][w->type]
                 ? g->sw->f_gemvx[batch][w->type]
                 : g->sw->f_gemvb[batch_width_class(batch)][w->type];
    // rows a warp: the codebook i-quant twins take IQ_TWR (2) (kernels.cu),
    // the Q3_K, IQ4_XS, Q8_0, Q4_0 and BF16 ones KQ_TWR / DQ_TWR of their
    // class width (kernel_args.h)
    bool iq2r = w->type == T_IQ2_XXS || w->type == T_IQ2_XS || w->type == T_IQ2_S ||
                w->type == T_IQ3_XXS || w->type == T_IQ3_S;
    int cls_nc = 4 << batch_width_class(batch);
    // Q4_K, Q5_K and Q6_K take rows a warp and warps a block (KQ_DBR, KQ_DBW)
    // by the width the kernel was built for: the exact 5 to 7, or the class
    bool kq = w->type == T_Q4_K || w->type == T_Q5_K || w->type == T_Q6_K;
    bool exact = batch >= 2 && batch <= 8 && f && f == g->sw->f_gemvx[batch][w->type];
    int kq_nc = exact ? batch : cls_nc;
    unsigned rpw = iq2r ? 2
                 : kq ? KQ_DBR(kq_nc)
                 : w->type == T_Q3_K || w->type == T_IQ4_XS ? KQ_TWR(cls_nc)
                 : w->type == T_Q8_0 || w->type == T_Q4_0 || w->type == T_BF16
                   ? DQ_TWR(cls_nc) : 1;
    unsigned wpb = kq ? KQ_DBW(kq_nc) : GEMM_WARPS;
    unsigned rpb = wpb * rpw;
    if (f) return launch(g, f, (n_out + rpb - 1) / rpb, 1, 1, wpb * 32, p);
    // No width-classed twin. f_mvb is the right answer only where it really is
    // f_mv's twin (see mvb_is_mv_twin) — for a quantized type it is a different
    // association and therefore different bits, which is exactly what this path
    // exists to refuse. batch_eligible() declines such a model at
    // gpu_batch_create time and the caller decodes its sequences one at a time,
    // so reaching here means that check has drifted: name the tensor rather
    // than silently return different numbers.
    if (mvb_is_mv_twin(w->type) && g->sw->f_mvb[w->type])
        return launch(g, g->sw->f_mvb[w->type], (n_out + 3) / 4, 1, 1, 128, p);
    gpu_first_error("tensor '%s' has no batched kernel that is bitwise the "
                    "batch-1 kernel; refusing the microbatch", w->name);
    return false;
}

static bool enc_rope_batch(gpu_batch *B, model_t *m, CUdeviceptr v, int n_heads,
                           int batch, int vs, int l) {
    gpu_t *g = B->lead;
    bool local = model_is_swa(m, l);
    rope_args a = { model_head_dim(m, l), n_heads, model_rope_dim(m, l) / 2,
                    m->rope_neox, model_rope_mscale(m, l) };
    // R4.40.3: one launch per factor set present, each over its own columns
    // (B->rope_split). k_rope_seq rotates each column in its own block from
    // its own position, so a column's bits do not depend on the launch it is
    // in; a batch on one set issues the single launch it always did.
    int k = B->rope_split < batch ? B->rope_split : batch;
    for (int set = 0; set < 2; set++) {
        int c0 = set ? k : 0, nc = set ? batch - k : k;
        if (nc <= 0) continue;
        CUdeviceptr fr = rope_table_of(B->sw, set, local);
        CUdeviceptr vc = v + (CUdeviceptr)((size_t)c0 * (size_t)vs * sizeof(float));
        CUdeviceptr pc = B->pos_d + (CUdeviceptr)((size_t)c0 * sizeof(int));
        void *p[] = { &vc, &fr, &a, &pc, &vs };
        KPARAMS_CHECK(k_rope_seq, p);
        if (!launch(g, g->sw->f_rope_seq, (a.half_dim + 31) / 32, n_heads, nc, 32, p)) return false;
    }
    return true;
}

// R3.82: a qwen35 recurrent layer over the microbatch's columns. The input
// projections and the output projection are each one launch of the
// width-classed twins; the mixer between them is exactly what a lone decode
// step runs in gpu_q35_recurrent (tn == 1): the conv over one token, then the
// DeltaNet step (k_q35_delta1 and its norm where the state width allows, else
// the whole-tile kernel over one token), here launched once per column with
// THAT column's sequence's conv history and state (B->col_g). No kernel reads
// another column, and each column's launch is the solo launch's arguments with
// the lead's scratch in place of its own, so a column's state after the step
// is its solo step's bits.
static bool fwd_batch_q35_mixer(gpu_batch *B, model_t *m, const layer_t *ly, int l, int tn) {
    gpu_t *g = B->lead;
    int xdim = B->xdim;
    int sk = m->ssm.state, ng = m->ssm.groups, nh = m->ssm.v_heads;
    int inner = m->ssm.inner, convdim = 2 * sk * ng + inner;
    int histn = m->ssm.conv_kernel - 1;
    CUdeviceptr weight_base = 0;
    uint64_t weight_off = 0;
    if (!binding_find(g->sw, m, ly->ssm_conv, &weight_base, &weight_off))
        return false;
    CUdeviceptr conv_w = weight_base + weight_off;
    bool ok = enc_mv_batch(g, m, ly->wqkv, g->xb, g->q35_mix, m->n_embd, convdim, 0, tn, xdim, convdim)
           && enc_lora(g, l, LW_QKV, g->xb, g->q35_mix, m->n_embd, convdim, tn, xdim, convdim)
           && enc_mv_batch(g, m, ly->wq_gate, g->xb, g->q35_z, m->n_embd, inner, 0, tn, xdim, inner)
           && enc_lora(g, l, LW_ZGATE, g->xb, g->q35_z, m->n_embd, inner, tn, xdim, inner)
           && enc_mv_batch(g, m, ly->ssm_beta, g->xb, g->q35_beta, m->n_embd, nh, 0, tn, xdim, nh)
           && enc_lora(g, l, LW_BETA, g->xb, g->q35_beta, m->n_embd, nh, tn, xdim, nh)
           && enc_mv_batch(g, m, ly->ssm_alpha, g->xb, g->q35_alpha, m->n_embd, nh, 0, tn, xdim, nh)
           && enc_lora(g, l, LW_ALPHA, g->xb, g->q35_alpha, m->n_embd, nh, tn, xdim, nh);
    if (!ok) return false;
    size_t hist_layer = (size_t)histn * convdim;
    size_t state_layer = (size_t)nh * sk * sk;
    int kernel = m->ssm.conv_kernel, one = 1;
    float eps = m->rms_eps;
    int gate_sigmoid = m->hyper_conn ? 1 : 0;
    for (int c = 0; c < tn; c++) {
        gpu_t *gc = B->col_g[c];
        if (!gc || gc->sw != g->sw) return false;
        CUdeviceptr hist = gc->q35_hist + model_rec_slot(m, l) * hist_layer * sizeof(float);
        CUdeviceptr state = gc->q35_state + model_rec_slot(m, l) * state_layer * sizeof(float);
        CUdeviceptr mix = g->q35_mix + (size_t)c * convdim * sizeof(float);
        CUdeviceptr cv = g->q35_cv + (size_t)c * convdim * sizeof(float);
        CUdeviceptr z = g->q35_z + (size_t)c * inner * sizeof(float);
        CUdeviceptr beta = g->q35_beta + (size_t)c * nh * sizeof(float);
        CUdeviceptr alpha = g->q35_alpha + (size_t)c * nh * sizeof(float);
        CUdeviceptr out = g->xb2 + (size_t)c * xdim * sizeof(float);
        // the branch the column's own solo step takes (gpu_q35_recurrent)
        bool seq = recur_seq_admits(gc, m);
        bool split_ok = seq && sk % Q35D1_COLS == 0 && sk <= Q35D1_MAX_SD &&
                        g->sw->f_q35_delta1 && g->sw->f_q35_delta_norm;
        if (seq) {
            void *pc[] = { &mix, &cv, &conv_w, &hist, &convdim, &kernel, &one };
            KPARAMS_CHECK(k_q35_conv_seq, pc);
            if (!launch(g, g->sw->f_q35_conv_seq, (convdim + 255) / 256, 1, 1, 256, pc))
                return false;
            if (split_ok) {
                void *p1[] = { &cv, &beta, &alpha, &g->sw->ssm_dt[l], &g->sw->ssm_a[l],
                               &state, &out, &sk, &ng, &nh, &eps };
                KPARAMS_CHECK(k_q35_delta1, p1);
                void *p2[] = { &z, &g->sw->ssm_norm[l], &out, &sk, &nh, &eps, &gate_sigmoid };
                KPARAMS_CHECK(k_q35_delta_norm, p2);
                if (!launch(g, g->sw->f_q35_delta1, nh, (unsigned)(sk / Q35D1_COLS), 1, 128, p1) ||
                    !launch(g, g->sw->f_q35_delta_norm, nh, 1, 1, 128, p2))
                    return false;
            } else {
                void *pd[] = { &cv, &z, &beta, &alpha, &g->sw->ssm_dt[l],
                               &g->sw->ssm_a[l], &g->sw->ssm_norm[l], &state, &out,
                               &sk, &ng, &nh, &eps, &gate_sigmoid, &one,
                               &convdim, &inner, &xdim };
                KPARAMS_CHECK(k_q35_delta_seq, pd);
                if (!launch(g, g->sw->f_q35_delta_seq, nh, 1, 1, 128, pd))
                    return false;
            }
            g_recur_seq_dispatches++;
        } else {
            void *pc[] = { &mix, &cv, &conv_w, &hist, &convdim, &kernel };
            KPARAMS_CHECK(k_q35_conv, pc);
            if (!launch(g, g->sw->f_q35_conv, (convdim + 255) / 256, 1, 1, 256, pc))
                return false;
            void *pd[] = { &cv, &z, &beta, &alpha, &g->sw->ssm_dt[l],
                           &g->sw->ssm_a[l], &g->sw->ssm_norm[l], &state,
                           &out, &sk, &ng, &nh, &eps, &gate_sigmoid };
            KPARAMS_CHECK(k_q35_delta, pd);
            if (!launch(g, g->sw->f_q35_delta, nh, 1, 1, Q35D_COLS, pd)) return false;
        }
    }
    return enc_mv_batch(g, m, ly->ssm_out, g->xb2, g->xb, inner, m->n_embd, 0, tn, xdim, xdim)
        && enc_lora(g, l, LW_SSMO, g->xb2, g->xb, inner, m->n_embd, tn, xdim, xdim);
}

// Standard sparse FFN (Mellum, Qwen3-MoE, Mixtral layouts). The caller
// has normalized g->xb as in fwd_tile. Preserve that input for an always-on
// shared expert before the routed branch overwrites it. The grouped and
// flattened dispatches both use the fused solo slot arithmetic.
static bool batch_sparse_ffn(gpu_t *g, model_t *m, layer_t *ly, int l,
                              int tn, int xdim, bool grouped) {
    bool shared = ly->w_up_shexp != NULL;
    if (shared) {
        size_t bytes = sizeof(float) * (size_t)tn * xdim;
        if ((cu.MemcpyDtoDAsync
                ? cu.MemcpyDtoDAsync(g->shexp_in, g->xb, bytes, g->stream)
                : cu.MemcpyDtoD(g->shexp_in, g->xb, bytes)) != 0)
            return false;
    }
    bool ok;
    if (grouped) ok = gpu_moe_ffn_twin(g, m, ly, tn, xdim, true);
    else {
        int n = m->n_embd, ne = ly->n_expert, used = m->n_expert_used;
        ok = enc_mv_batch(g, m, ly->ffn_gate_inp, g->xb, g->moe_logits,
                          n, ne, g->sw->gib[l], tn, xdim, ne)
          && enc_moe_route(g, g->moe_logits, g->moe_sel, g->moe_selw,
                           ne, used, tn, ne, l, 0)
          && moe_micro_experts(g, m, ly, l, g->xb, xdim, g->xb, xdim, tn);
    }
    return ok && (!shared || tile_shexp(g, m, ly, tn, xdim, true));
}

// The layer loop, structurally fwd_tile with tn = the microbatch width. Only
// the position-bearing and KV-bearing kernels differ; every other launch is
// the same call with a wider batch, and each already treats its columns
// independently. Logits are produced for EVERY column, not just the last —
// a microbatch has N answers, not one.
static bool fwd_batch(gpu_batch *B, model_t *m, int tn) {
    gpu_t *g = B->lead;
    int n_embd = B->n_embd, xdim = B->xdim;
    bool ok = true;

    for (int l = 0; l < m->n_layer && ok; l++) {
        layer_t *ly = &m->layers[l];
        bool local  = model_is_swa(m, l);
        int hd      = model_head_dim(m, l);
        int n_kv    = model_n_head_kv(m, l);
        int q_dim   = model_q_dim(m, l);
        int kv_dim  = model_kv_dim(m, l);

        ok = ok && enc_branch_in(g, m, g->sw->attn_norm[l], n_embd, tn, xdim);
        if (m->qwen35 && ly->recurrent) {
            ok = ok && fwd_batch_q35_mixer(B, m, ly, l, tn);
            goto mixer_done;
        }
        if (m->qwen35) {
            // Q and the output gate share the projection, interleaved per
            // head, as tile_q splits them
            int heads = m->n_head, packed_stride = 2 * q_dim, q_stride = q_dim;
            void *ps[] = { &g->q35_mix, &g->q, &g->q35_gate, &heads, &hd,
                           &packed_stride, &q_stride };
            KPARAMS_CHECK(k_q35_split_q, ps);
            ok = ok && enc_mv_batch(g, m, ly->wq, g->xb, g->q35_mix, n_embd, 2 * q_dim,
                                    g->sw->bq[l], tn, xdim, 2 * q_dim)
                    && enc_lora(g, l, LW_Q, g->xb, g->q35_mix, n_embd, 2 * q_dim, tn, xdim, 2 * q_dim)
                    && launch(g, g->sw->f_q35_split, (q_dim + 255) / 256, tn, 1, 256, ps);
        } else
        ok = ok && enc_mv_batch(g, m, ly->wq, g->xb, g->q,  n_embd, q_dim,  g->sw->bq[l], tn, xdim, q_dim)
                && enc_lora(g, l, LW_Q, g->xb, g->q, n_embd, q_dim, tn, xdim, q_dim);
        // shared-KV layers: Q only, then attend over the owning layer's rows
        if (model_kv_owner(m, l) == l) {
        ok = ok && enc_mv_batch(g, m, ly->wk, g->xb, g->kt, n_embd, kv_dim, g->sw->bk[l], tn, xdim, kv_dim)
                && enc_lora(g, l, LW_K, g->xb, g->kt, n_embd, kv_dim, tn, xdim, kv_dim);
        if (ly->wv) {
            ok = ok && enc_mv_batch(g, m, ly->wv, g->xb, g->vt, n_embd, kv_dim, g->sw->bv[l], tn, xdim, kv_dim)
                    && enc_lora(g, l, LW_V, g->xb, g->vt, n_embd, kv_dim, tn, xdim, kv_dim);
        } else {
            ok = ok && enc_zero(g, g->vt, sizeof(float) * (size_t)tn * kv_dim);
            ok = ok && enc_add(g, g->vt, g->kt, kv_dim, tn, kv_dim, kv_dim);
        }
        if (m->v_rmsnorm)
            ok = ok && enc_qknorm(g, m, g->vt, g->sw->ones, n_kv, hd, tn, kv_dim);
        if (g->sw->kn[l]) ok = ok && enc_qk_norm(g, m, g->kt, g->sw->kn[l], n_kv, hd, kv_dim, tn, kv_dim);
        ok = ok && enc_rope_batch(B, m, g->kt, n_kv, tn, kv_dim, l);

        {   // each column stores into its own sequence's cache at its own row
            uint64_t l_off = model_k_byte_off(m, l), v_off = model_v_byte_off(m, l);
            int q8 = model_kv_kind_k(m), vq8 = model_kv_kind_v(m);   // cache KINDS
            int ku = kv_store_units(q8, kv_dim), vu = kv_store_units(vq8, kv_dim);
            int units = ku > vu ? ku : vu;
            int kring = model_kv_is_ring(m, l) ? m->kv_ring : 0;
            void *ps[] = { &g->kt, &g->vt, &B->kcp_d, &B->vcp_d, &kv_dim,
                           &l_off, &B->pos_d, &q8, &kring, &v_off, &vq8 };
            KPARAMS_CHECK(k_store_kv_seq, ps);
            ok = ok && launch(g, g->sw->f_store_seq, (units + 63) / 64, tn, 1, 64, ps);
        }
        }
        if (g->sw->qn[l]) ok = ok && enc_qk_norm(g, m, g->q, g->sw->qn[l], m->n_head, hd, q_dim, tn, q_dim);
        ok = ok && enc_rope_batch(B, m, g->q, m->n_head, tn, q_dim, l);
        {   // flash-decoding over N sequences: grid (head, split, sequence).
            // The extra grid dimension is free occupancy — a solo decode step
            // leaves most of the GPU idle, which is the headroom batching eats.
            attn_args aa = { hd, m->n_head, n_kv, m->n_ctx,
                             (uint64_t)model_k_byte_off(m, l),
                             model_attn_scale(m, l), q_dim, xdim,
                             local ? m->swa_window : 0, model_kv_kind_k(m),
                             model_kv_is_ring(m, l) ? m->kv_ring : 0,
                             (uint64_t)model_v_byte_off(m, l), model_kv_kind_v(m) };
            CUdeviceptr sinks = g->sw->sinks[l];
            void *pm[] = { &g->xb2, &g->attn_part, &aa, &B->pos_d, &sinks };
            KPARAMS_CHECK(k_attn_merge32_seq, pm);
            KPARAMS_CHECK(k_attn_merge, pm);
            if (batch_attn_gqa(g, m, hd, n_kv) > 0) {
                // the grouped decode attention, as tile_attn runs it alone
                void *pg[] = { &g->q, &B->kcp_d, &B->vcp_d, &g->attn_part, &aa, &B->pos_d };
                KPARAMS_CHECK(k_attn_dec_gqa_seq, pg);
                ok = ok && launch_smem(g, g->sw->f_attn_dec_gqa_seq, (unsigned)n_kv, 32,
                                       (unsigned)tn, 256, attn_dec_gqa_smem(m, hd, n_kv), pg);
                ok = ok && launch(g, g->sw->f_attn_merge32_seq, m->n_head, tn, 1, 128, pm);
            } else {
                void *pd[] = { &g->q, &B->kcp_d, &B->vcp_d, &g->att, &g->attn_part,
                               &aa, &B->pos_d };
                KPARAMS_CHECK(k_attn_dec_seq, pd);
                ok = ok && launch(g, g->sw->f_attn_dec_seq, m->n_head, ATTN_SPLITS, tn, 128, pd);
                // k_attn_merge reads neither position nor cache, so the
                // unbatched kernel serves here unchanged
                ok = ok && launch(g, g->sw->f_attn_merge, m->n_head, tn, 1, 128, pm);
            }
        }

        if (m->qwen35) {
            // the sigmoid output gate, as tile_attn_out applies it
            int gate_stride = q_dim;
            void *pg[] = { &g->xb2, &g->q35_gate, &q_dim, &xdim, &gate_stride };
            KPARAMS_CHECK(k_q35_attn_gate, pg);
            ok = ok && launch(g, g->sw->f_q35_gate, (q_dim + 255) / 256, tn, 1, 256, pg);
        }
        ok = ok && enc_mv_batch(g, m, ly->wo, g->xb2, g->xb, q_dim, n_embd, g->sw->bo[l], tn, xdim, xdim)
                && enc_lora(g, l, LW_O, g->xb2, g->xb, q_dim, n_embd, tn, xdim, xdim);
    mixer_done:
        if (g->sw->pan[l])
            ok = ok && enc_rmsnorm(g, g->xb, g->xb, g->sw->pan[l], n_embd, m->post_norm_eps, tn, xdim, xdim);
        if (m->resid_scale != 1.0f)
            ok = ok && enc_scale(g, g->xb, m->resid_scale, n_embd, tn, xdim);
        ok = ok && enc_add(g, g->x, g->xb, n_embd, tn, n_embd, xdim);

        if (ly->moe_gemma) {
            bool grouped = B->moe_grouped &&
                           (long)tn * m->n_expert_used >= 4L * m->n_expert;
            ok = ok && gemma_moe_micro(g, m, ly, l, tn, xdim, grouped);
            goto batch_ffn_done;
        }
        ok = ok && enc_branch_in(g, m, g->sw->ffn_norm[l], n_embd, tn, xdim);
        if (ly->is_moe) {
            bool grouped = B->moe_grouped &&
                           (long)tn * m->n_expert_used >= 4L * m->n_expert;
            ok = ok && batch_sparse_ffn(g, m, ly, l, tn, xdim, grouped);
            goto batch_ffn_done;
        }
        ok = ok && enc_mv_batch(g, m, ly->w_gate, g->xb, g->hb,  n_embd, ly->n_ff, 0, tn, xdim, m->n_ff)
                && enc_lora(g, l, LW_GATE, g->xb, g->hb, n_embd, ly->n_ff, tn, xdim, m->n_ff);
        ok = ok && enc_mv_batch(g, m, ly->w_up,   g->xb, g->hb2, n_embd, ly->n_ff, 0, tn, xdim, m->n_ff)
                && enc_lora(g, l, LW_UP, g->xb, g->hb2, n_embd, ly->n_ff, tn, xdim, m->n_ff);
        ok = ok && enc_actmul(g, m, g->hb, g->hb2, tn * m->n_ff);
        ok = ok && enc_mv_batch(g, m, ly->w_down, g->hb, g->xb, ly->n_ff, n_embd, 0, tn, m->n_ff, xdim)
                && enc_lora(g, l, LW_DOWN, g->hb, g->xb, ly->n_ff, n_embd, tn, m->n_ff, xdim);
    batch_ffn_done:
        if (g->sw->pfn[l])
            ok = ok && enc_rmsnorm(g, g->xb, g->xb, g->sw->pfn[l], n_embd, m->post_norm_eps, tn, xdim, xdim);
        if (m->resid_scale != 1.0f)
            ok = ok && enc_scale(g, g->xb, m->resid_scale, n_embd, tn, xdim);
        ok = ok && enc_add(g, g->x, g->xb, n_embd, tn, n_embd, xdim);
        ok = ok && enc_ple(g, m, ly, l, tn, xdim);
        if (ly->out_scale != 1.0f && ly->out_scale != 0.0f)
            ok = ok && enc_scale(g, g->x, ly->out_scale, n_embd, tn, n_embd);
    }

    ok = ok && enc_rmsnorm(g, g->x, g->xb, g->sw->out_norm, n_embd, m->rms_eps,
                           tn, n_embd, xdim);
    ok = ok && enc_mv_batch(g, m, m->output, g->xb, B->logits_n, n_embd,
                            B->n_vocab, 0, tn, xdim, B->n_vocab);
    return ok;
}

// Stage the microbatch's token embeddings: column i is sequence idx[i]'s token.
// Identical arithmetic to stage_x, just gathering from N different callers.
static bool stage_x_batch(gpu_batch *B, model_t *m, const int32_t *tok, int n) {
    gpu_t *g = B->lead;
    size_t ers = ggml_row_size(m->tok_embd->type, m->n_embd);
    for (int b = 0; b < n; b++) {
        float *hx = g->h_x + (size_t)b * m->n_embd;
        dequant_row(m->tok_embd->type,
                    (uint8_t *)m->tok_embd->data + (size_t)tok[b] * ers,
                    hx, m->n_embd);
        model_embd_transform(m, hx);
    }
    if (cu.MemcpyHtoD(g->x, g->h_x, sizeof(float) * (size_t)n * m->n_embd) != 0)
        return false;
    return stage_ple(g, m, tok, n);
}

static bool batch_decode_cols(gpu_batch *b, const int *idx, const int32_t *tok,
                              const int *pos, int n, float **out);

// The step's columns in factor-set order (R4.40.3): the sequences on the short
// set (or a one-set model's only table) first, then those on the long one,
// each group in the caller's order; b->rope_split is where the long ones
// start. Every other launch of the microbatch treats its columns alike, and
// model_batch_decode promises each column the bits of its sequence alone, so
// the order is the rope's business only. RUNNER_TEST_BATCH_REVERSE=1 reverses
// the order of a batch on one set: the seam whose gate shows a column's place
// moves no bits (tests/test_cuda_batch_columns.c).
bool gpu_batch_decode(gpu_batch *b, const int *idx, const int32_t *tok,
                      const int *pos, int n, float **out) {
    if (!b || n < 1 || n > BATCH_MAX_COLS) return false;
    int set[BATCH_MAX_COLS], ord[BATCH_MAX_COLS], k = 0, c = 0;
    for (int i = 0; i < n; i++) {
        if (idx[i] < 0 || idx[i] >= b->n || !b->seqs[idx[i]]) return false;
        const gpu_t *gi = b->seqs[idx[i]]->gpu;
        set[i] = gi ? gi->rope_set : 0;
        if (set[i] < 0) return false;
        k += set[i] == 0;
    }
    for (int s = 0; s < 2; s++)
        for (int i = 0; i < n; i++) if (set[i] == s) ord[c++] = i;
    const char *rev = getenv("RUNNER_TEST_BATCH_REVERSE");
    if (rev && !strcmp(rev, "1") && (k == 0 || k == n))
        for (int i = 0; i < n / 2; i++) { int t = ord[i]; ord[i] = ord[n - 1 - i]; ord[n - 1 - i] = t; }
    b->rope_split = k;
    bool same = true;
    for (int i = 0; i < n; i++) same = same && ord[i] == i;
    if (same) return batch_decode_cols(b, idx, tok, pos, n, out);
    int pidx[BATCH_MAX_COLS], ppos[BATCH_MAX_COLS];
    int32_t ptok[BATCH_MAX_COLS];
    float *pout[BATCH_MAX_COLS];
    for (int i = 0; i < n; i++) { pidx[i] = idx[ord[i]]; ptok[i] = tok[ord[i]]; ppos[i] = pos[ord[i]]; }
    if (!batch_decode_cols(b, pidx, ptok, ppos, n, pout)) return false;
    for (int i = 0; i < n; i++) out[ord[i]] = pout[i];
    return true;
}

static bool cuda_fwd_prepare(gpu_t *g, model_t *m, int n, int pos);
static int inject_fail_ordinal(void);
static bool batch_decode_cols_run(gpu_batch *b, const int *idx, const int32_t *tok,
                                  const int *pos, int n, float **out);

// a qwen35 member's recurrent state back to its pre-forward snapshot
// (cuda_fwd_prepare took it), as gpu_recurrent_rollback restores it
// RUNNER_TEST_Q35_ROLLBACK_FAIL=N (a test seam): the Nth rollback read in the
// process of a member's pre-step recurrent state after a failed qwen35
// microbatch step copies the conv history, then fails the state copy, the
// partial copy a device fault can leave; N=2 fails the second member after the
// first was rescued and released (tests/test_cuda_batch_q35.c, fault-rollback)
static bool q35_rollback_seam(void) {
    static int calls;
    const char *e = getenv("RUNNER_TEST_Q35_ROLLBACK_FAIL");
    int nth = e ? atoi(e) : 0;
    return nth > 0 && ++calls == nth;
}

// The pre-forward snapshot (cuda_fwd_prepare took it) to the host's fold
// buffers, every copy checked: the state the failed forward started from, as
// gpu_disable reads it on the solo path. On success gpu_disable does not read
// it again. False: the host holds no verified pre-step state.
bool gpu_recurrent_rescue(model_t *m) {
    gpu_t *g = m ? m->gpu : NULL;
    if (!g || !m->qwen35) return true;
    if (!g->sw || !g->sw->ctx || cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    int convdim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
    size_t conv_layer = (size_t)(m->ssm.conv_kernel - 1) * convdim;
    size_t state_layer = (size_t)m->ssm.v_heads * m->ssm.state * m->ssm.state;
    bool seam = q35_rollback_seam();
    for (int l = 0; l < m->gpu_layers; l++) {
        if (!m->layers[l].recurrent) continue;
        size_t slot = model_rec_slot(m, l);
        if (conv_layer && cu.MemcpyDtoH(m->ssm_conv_state + slot * conv_layer,
                                        g->q35_hist_prev + slot * conv_layer * sizeof(float),
                                        conv_layer * sizeof(float)) != 0)
            return false;
        if (seam) return false;
        if (cu.MemcpyDtoH(m->ssm_state_mem + slot * state_layer,
                          g->q35_state_prev + slot * state_layer * sizeof(float),
                          state_layer * sizeof(float)) != 0)
            return false;
    }
    g->prev_rescued = true;
    return true;
}

bool gpu_batch_failed_stepped(const gpu_batch *b) { return b && b->failed_stepped; }

// A failed step's members. Before the step got past its preparation, nothing
// was stepped: a member that took its snapshot holds the same state, and its
// forward count is given back (the solo step the caller runs counts its own).
// After, any member's state may have advanced, and the device cannot tell how
// far: the call reports it (gpu_batch_failed_stepped), and the caller recovers
// each member as the solo protocol does, from the snapshot, never by decoding
// it again on the device (model_batch_decode).
static bool batch_decode_cols(gpu_batch *b, const int *idx, const int32_t *tok,
                              const int *pos, int n, float **out) {
    if (!b) return false;
    b->q35_prepared = 0;
    b->q35_launched = false;
    b->failed_stepped = false;
    if (batch_decode_cols_run(b, idx, tok, pos, n, out)) return true;
    if (b->q35_launched) b->failed_stepped = true;
    else
        for (int i = 0; i < b->q35_prepared; i++) {
            gpu_t *gi = b->seqs[idx[i]]->gpu;
            if (gi) gi->fwd_count--;
        }
    b->q35_prepared = 0;
    return false;
}

// Check before touching any KV or launching a graph. A changed lead makes
// every captured graph stale, even if the new adapter has the same ID. Keep
// the old graph handles for destruction with the batch's own context, but
// never replay them. A changed non-lead member only declines steps that use
// it. Width one always uses the current slot's solo path.
static bool batch_lora_unchanged(const gpu_batch *b, int i) {
    const model_t *m = b->seqs[i];
    const batch_lora_member *old = &b->lora_members[i];
    const gpu_t *g = m->gpu;
    return g && g == old->gpu && g->lora_generation == old->generation &&
           m->lora_id == old->id;
}

static bool batch_decode_cols_run(gpu_batch *b, const int *idx, const int32_t *tok,
                                  const int *pos, int n, float **out) {
    if (!b || n < 1 || n > BATCH_MAX_COLS) return false;
    // idx[] is caller-supplied and selects members of b->seqs[0, b->n): a bogus
    // index would dereference a wild model_t* below. Reject the whole batch
    // rather than launch against garbage — the caller then decodes sequentially.
    for (int i = 0; i < n; i++)
        if (idx[i] < 0 || idx[i] >= b->n) return false;
    // NoPE layers, and mistral3's every layer, need a per-token Q scale
    // derived from each column's position, and this path keeps positions on
    // the device. Decline rather than scale with the wrong factor; the caller
    // decodes sequentially, which is the same retreat it already takes for a
    // bad index.
    if (b->n > 0 && b->seqs[idx[0]] &&
        (b->seqs[idx[0]]->no_rope_layer_step > 0 ||
         b->seqs[idx[0]]->nope_on_full ||
         b->seqs[idx[0]]->attn_temp_scale != 0.0f))
        return false;
    // A microbatch of one is just a decode step with extra staging, and the
    // solo path is better at it: narrower matvec kernels, x straight from
    // global, and a graph that is already warm. Hand it over rather than
    // charge a lightly loaded server for machinery it is not using.
    // R3.82: not for qwen35. A failed device forward here would leave its
    // recurrent state stepped with no recovery: the one member declines,
    // before anything ran, and model_batch_decode's fallback runs the solo
    // forward, whose failure the model layer recovers (gpu_runtime_failure).
    if (n == 1 && b->seqs[idx[0]]->qwen35) return false;
    if (n == 1) {
        model_t *m = b->seqs[idx[0]];
        float *lg = NULL;
        if (!gpu_forward_batch(m, tok, 1, pos[0], true, &lg) || !lg) return false;
        out[0] = lg;
        return true;
    }
    if (!b->sw) return false;   // the device side was released (gpu_batch_release_orphaned)
    gpu_t *g = b->lead;
    model_t *m0 = b->seqs[0];
    // The lead supplies the scratch and the graphs. If it fell back to the CPU
    // since this batch was created its buffers are gone, and the batch has to
    // decline rather than launch against freed memory — the caller then decodes
    // sequentially, which is where that sequence already is.
    if (m0->gpu != g) return false;
    bool adapters_unchanged = batch_lora_unchanged(b, 0);
    for (int i = 0; adapters_unchanged && i < n; i++)
        adapters_unchanged = batch_lora_unchanged(b, idx[i]);
    if (!adapters_unchanged) {
        if (!b->lora_changed_said) {
            fprintf(stderr, "gpu: LoRA binding changed after microbatch creation; "
                    "using sequential forwards for affected steps\n");
            b->lora_changed_said = true;
        }
        return false;
    }
    if (m0->n_expert > 0 && (!g->moe_fused_ok || g->moe_limb_ok != b->moe_limb ||
                           g->moe_renorm != b->moe_renorm ||
                           m0->cpu_moe || g->route_trace || g->replay_tab))
        return false;
    if (cu.CtxSetCurrent(b->sw->ctx) != 0) return false;

    // Bring each sequence's device KV in line with its host cache. This is the
    // same contract gpu_forward_batch keeps — the host copy is authoritative —
    // applied per member: a sequence that decoded its previous token in this
    // same slot is already contiguous and costs nothing, while one that was
    // just prefilled on the CPU, rewound, or swapped in resyncs [0, pos).
    for (int i = 0; i < n; i++) {
        model_t *m = b->seqs[idx[i]];
        gpu_t   *gi = m->gpu;
        if (!gi || gi->sw != b->sw || m->gpu_layers < m->n_layer) return false;
        if (m0->n_expert > 0 && (!gi->moe_fused_ok || gi->moe_limb_ok != b->moe_limb ||
                              gi->moe_renorm != b->moe_renorm || m->cpu_moe ||
                              gi->route_trace || gi->replay_tab))
            return false;
        if (pos[i] < 0 || pos[i] >= m->n_ctx) return false;
        if (pos[i] > gi->kv_rows && !kv_upload(gi, m, gi->kv_rows, pos[i])) return false;
        b->h_pos[i] = pos[i];
        b->h_kcp[i] = (uint64_t)gi->kc;
        b->h_vcp[i] = (uint64_t)gi->vc;
    }
    // pad the unused columns with column 0's sequence: the kernels compute
    // them (grid dimensions are captured into the graph) and the results are
    // discarded, but they must address real memory
    for (int i = n; i < MVB; i++) {
        b->h_pos[i] = b->h_pos[0];
        b->h_kcp[i] = b->h_kcp[0];
        b->h_vcp[i] = b->h_vcp[0];
    }
    if (m0->qwen35) {
        // R3.82: what a solo step does before its forward, member by member
        // (cuda_fwd_prepare): the pre-forward snapshot of the recurrent state
        // a failure restores, and the forward count. A sequence's first
        // forward resets its fold on the solo path, so a step at position 0
        // is not batched; nor is a keep-forward, which files per-row states.
        for (int i = 0; i < n; i++) if (pos[i] == 0) return false;
        for (int i = 0; i < n; i++) {
            model_t *m = b->seqs[idx[i]];
            gpu_t *gi = m->gpu;
            if (!cuda_fwd_prepare(gi, m, 1, pos[i])) return false;
            b->q35_prepared = i + 1;
            if (gi->snap_on) return false;
            b->col_g[i] = gi;
        }
        // from here a failure may have stepped any member (batch_decode_cols)
        b->q35_launched = true;
        if (cu.CtxSetCurrent(b->sw->ctx) != 0) return false;
    }

    // The indirect expert path uses a constant slot-to-column map, uploaded
    // again before every step (the lead's prefill can reuse this scratch).
    // Neither it nor the captured graph depends on a host expert choice.
    if (m0->n_expert > 0 && !(b->moe_grouped &&
                           (long)n * m0->n_expert_used >= 4L * m0->n_expert)) {
        int used = m0->n_expert_used;
        moe_micro_slot_map(g->h_moe_gidx, n, used);
        if (cu.MemcpyHtoD(g->moe_gidx, g->h_moe_gidx, sizeof(int) * (size_t)n * used) != 0)
            return false;
    }

    if (!stage_x_batch(b, m0, tok, n) ||
        cu.MemcpyHtoD(b->pos_d, b->h_pos, sizeof(int) * MVB) != 0 ||
        cu.MemcpyHtoD(b->kcp_d, b->h_kcp, sizeof(uint64_t) * MVB) != 0 ||
        cu.MemcpyHtoD(b->vcp_d, b->h_vcp, sizeof(uint64_t) * MVB) != 0)
        return false;

    // Capture once per microbatch width. Launch overhead is the thing batching
    // is fighting — a solo decode step is already graph-captured, so a batched
    // step issuing ~500 plain launches would hand back much of what it won.
    bool ran = false;
    if (b->graph_bad) graph_eager_note("batch", b->graph_why, &b->graph_why_said);
    if (!b->graph_bad && !prof.on) {   // see the note on the solo path above
        // the split between the sets is baked in like the width (R4.40.3);
        // RUNNER_TEST_ROPE_GRAPH_STALE=1 keeps the old graph, the mutant G7
        // of tests/test_cuda_longrope.c has to catch
        if (b->gexec[n] && b->graph_split[n] != b->rope_split &&
            !getenv("RUNNER_TEST_ROPE_GRAPH_STALE")) {
            cu.GraphExecDestroy(b->gexec[n]);
            cu.GraphDestroy(b->graph[n]);
            b->gexec[n] = NULL;
            b->graph[n] = NULL;
        }
        if (!b->gexec[n]) {
            b->graph_split[n] = b->rope_split;
            prof.capturing = 1;
            CUresult r = 0;
            const char *stage = NULL;
            if ((r = capture_begin(g->stream)) != 0) stage = "the start";
            else if (!fwd_batch(b, m0, n)) stage = "the forward";
            else if ((r = capture_end(g->stream, &b->graph[n])) != 0) stage = "the end";
            else if ((r = cu.GraphInstantiateWithFlags(&b->gexec[n], b->graph[n], 0)) != 0)
                stage = "instantiation";
            if (stage) {
                CUgraph junk = NULL;
                CUresult re = capture_end(g->stream, &junk);
                if (junk && junk != b->graph[n]) cu.GraphDestroy(junk);
                b->graph_bad = true;
                graph_capture_failed("batch", stage, r ? r : re);
            }
            prof.capturing = 0;
        }
        if (b->gexec[n])
            ran = cu.GraphLaunch(b->gexec[n], g->stream) == 0 &&
                  cu.StreamSynchronize(g->stream) == 0;
        if (!ran && !b->graph_bad) {
            b->graph_bad = true;
            graph_launch_failed("batch");
        }
    }
    if (!ran) {
        if (!fwd_batch(b, m0, n)) {
            fprintf(stderr, "gpu: batched decode failed — falling back\n");
            return false;
        }
        if (cu.CtxSynchronize() != 0) return false;
    }
    // RUNNER_CUDA_INJECT_FAILURE on a qwen35 microbatch step, as on the solo
    // paths: the failure lands after the step changed every member's
    // recurrent state, so the failure path has to give each member exactly
    // one logical step (tests/test_cuda_batch_q35.c, fault modes)
    if (m0->qwen35) {
        int inj = inject_fail_ordinal();
        if (inj) {
            fprintf(stderr, "gpu: injected CUDA runtime failure at device forward %d "
                            "(a qwen35 decode microbatch)\n", inj);
            return false;
        }
    }

    // Each sequence's newly written KV row goes back to its own host cache, so
    // any member can leave the batch and continue on the CPU or in a solo
    // forward without noticing it was ever batched. Through each member's
    // gather (R3.4.1): its row gathered on the device, one wait for all of
    // them, one copy back each, instead of two copies per layer per member.
    bool gathered = false;
    for (int i = 0; i < n; i++) {
        model_t *m = b->seqs[idx[i]];
        if (kv_gather_rows_ok(m->gpu, 1, false)) {
            if (!kv_gather_rows_launch(m->gpu, m, pos[i], 1)) return false;
            gathered = true;
        }
    }
    if (gathered && cu.CtxSynchronize() != 0) return false;
    for (int i = 0; i < n; i++) {
        model_t *m = b->seqs[idx[i]];
        gpu_t   *gi = m->gpu;
        kv_dirty_clamp_below(gi, m, pos[i]);
        if (kv_gather_rows_ok(gi, 1, false) ? !kv_gather_finish(gi, m, pos[i], 1)
                                            : !kv_copyback(gi, m, pos[i], pos[i] + 1))
            return false;
        gi->kv_rows = pos[i] + 1;
    }
    if (cu.MemcpyDtoH(b->h_logits, b->logits_n,
                      sizeof(float) * (size_t)n * b->n_vocab) != 0)
        return false;
    for (int i = 0; i < n; i++)
        out[i] = b->h_logits + (size_t)i * b->n_vocab;
    return true;
}

// Fault-injection hook, debug builds and torture runs only.
// RUNNER_CUDA_INJECT_FAILURE=N fails the Nth device forward and returns its
// ordinal; unset or 0 disables it, and a non-numeric value means 1.
// N > 1 is the case worth having: the first device forward is the prefill
// tile, and failing at decode is what exercises the rollback (the recurrent
// snapshot, a device KV the host must resync).
// Counted across every slot; the budget is taken with a compare-and-swap so
// two slots never both spend its last failure.
static int inject_fail_ordinal(void) {
    static _Atomic int budget = -1;  // -1 unread, then the calls left until the failure
    static _Atomic int seen = 0;
    if (budget < 0) {
        const char *s = getenv("RUNNER_CUDA_INJECT_FAILURE");
        int v = s ? (atoi(s) > 0 ? atoi(s) : 1) : 0;
        atomic_compare_exchange_strong(&budget, &(int){ -1 }, v);
    }
    for (int left = budget; left > 0; ) {
        if (atomic_compare_exchange_weak(&budget, &left, left - 1)) {
            int n = ++seen;
            return left == 1 ? n : 0;
        }
    }
    return 0;
}

// The device copy of a tile's positions: its first row's, then the start of
// every later ATT_COLS-column attention sub-tile. Every writer of pos_dev
// goes through here so a sub-tile can never read a stale start.
static bool set_pos(gpu_t *g, int pos, int tn) {
    g->route_pos = pos;
    int hp[GPU_WINDOW_MAX / ATT_COLS];
    int n = (tn + ATT_COLS - 1) / ATT_COLS;
    if (n < 1) n = 1;
    if (n > (g->win + ATT_COLS - 1) / ATT_COLS) return false;
    for (int j = 0; j < n; j++) hp[j] = pos + j * ATT_COLS;
    return cu.MemcpyHtoD(g->pos_dev, hp, sizeof(int) * (size_t)n) == 0;
}

// Whether an n-row keep-forward on a Mamba-2 hybrid files its rows: rows
// 0 .. n-2 write their SSD state into per-row slots and the last row the
// live half, so a partially accepted round restores the state after its last
// kept row (gpu_recurrent_restore_row), not by rolling back and re-folding.
// The slots are allocated by the first verify round, so plain decoding never
// holds them; a failed allocation leaves the re-fold.
static bool mamba_snap_ready(gpu_t *g, model_t *m, int n) {
    int rows = (m->spec_batch < 8 ? m->spec_batch : 8) - 1;
    if (n < 2 || n - 1 > rows || g->snap_failed || m->gpu_layers < m->n_layer ||
        !cu.MemcpyDtoDAsync)
        return false;
    if (g->snap_rows) return true;
    int cd = m->ssm.inner + 2 * m->ssm.groups * m->ssm.state;
    size_t sl = (size_t)m->ssm.inner * m->ssm.state;
    size_t hl = (size_t)(m->ssm.conv_kernel - 1) * cd;
    int nrec = 0;
    g->snap_ord = malloc(sizeof(int) * (size_t)m->n_layer);
    if (g->snap_ord)
        for (int l = 0; l < m->n_layer; l++)
            g->snap_ord[l] = m->layers[l].recurrent ? nrec++ : -1;
    size_t slots = (size_t)rows * nrec;
    if ((size_t)nrec * sl > INT_MAX || (size_t)nrec * hl > INT_MAX) {
        // the tile kernels take a row's stride (nrec slots) as an int
        free(g->snap_ord);
        g->snap_ord = NULL;
        g->snap_failed = true;
        fprintf(stderr, "gpu: a verify row's recurrent state passes 2^31 floats; a "
                "partially accepted speculative round re-folds its kept rows\n");
        return false;
    }
    const char *snap_oom = getenv("RUNNER_TEST_GPU_MAMBA_SNAP_OOM");
    bool inject_snap_oom = snap_oom && *snap_oom && strcmp(snap_oom, "0") != 0;
    if (!g->snap_ord || !nrec || inject_snap_oom ||
        cu.MemAlloc(&g->snap_state, sizeof(float) * sl * slots) != 0 ||
        cu.MemAlloc(&g->snap_hist, sizeof(float) * (hl ? hl : 1) * slots) != 0) {
        if (g->snap_state) cu.MemFree(g->snap_state);
        free(g->snap_ord);
        g->snap_state = 0;
        g->snap_ord = NULL;
        g->snap_failed = true;
        fprintf(stderr, "gpu: no room for the verify checkpoints (%.0f MB); a partially "
                "accepted speculative round re-folds its kept rows\n",
                (double)sizeof(float) * (sl + hl) * (double)slots / 1e6);
        return false;
    }
    g->snap_nrec = nrec;
    g->snap_rows = rows;
    return true;
}

// The recurrent state reset at a new sequence and snapshot before every
// forward (the rollback a failed or rejected forward restores), the
// keep-forward's checkpoint flags.
static bool cuda_fwd_prepare(gpu_t *g, model_t *m, int n, int pos) {
    if (g->rope_set < 0) return false;   // a table the device does not hold (gpu_rope_changed)
    if (cu.CtxSetCurrent(g->sw->ctx) != 0) return false;
    if (pos < g->kv_rows) qsa_delta_rewind(g, m, pos);
    g->xh_src = 0;
    if (m->qwen35 && pos == 0) {
        int convdim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
        size_t hist_elems = model_rec_count(m) * (m->ssm.conv_kernel - 1) * convdim;
        size_t state_elems = model_rec_count(m) * m->ssm.v_heads *
                             m->ssm.state * m->ssm.state;
        if ((hist_elems && cu.MemsetD8(g->q35_hist, 0,
                                      hist_elems * sizeof(float)) != 0) ||
            cu.MemsetD8(g->q35_state, 0, state_elems * sizeof(float)) != 0)
            return false;
    }
    if (m->qwen35) {
        int convdim = 2 * m->ssm.state * m->ssm.groups + m->ssm.inner;
        size_t hist_bytes = sizeof(float) * model_rec_count(m) *
                            (m->ssm.conv_kernel - 1) * convdim;
        size_t state_bytes = sizeof(float) * model_rec_count(m) *
                             m->ssm.v_heads * m->ssm.state * m->ssm.state;
        if ((hist_bytes && cu.MemcpyDtoD(g->q35_hist_prev, g->q35_hist,
                                        hist_bytes) != 0) ||
            cu.MemcpyDtoD(g->q35_state_prev, g->q35_state, state_bytes) != 0)
            return false;
    }
    g->fwd_count++;
    // a keep-forward (speculative verify) files per-row checkpoints
    g->snap_on = m->spec_want_all >= n &&
                 (m->qwen35 ? g->snap_rows > 0 && n <= g->snap_rows
                            : (m->granite_hybrid || m->nemotron_h) && g->mamba_state &&
                              mamba_snap_ready(g, m, n));
    g->snap_valid = 0;
    if ((m->granite_hybrid || m->nemotron_h) && g->mamba_state) {
        int cd = m->ssm.inner + 2 * m->ssm.groups * m->ssm.state;
        size_t conv_bytes = sizeof(float) * model_rec_count(m) *
                            (m->ssm.conv_kernel - 1) * cd;
        size_t state_bytes = sizeof(float) * model_rec_count(m) *
                             m->ssm.inner * m->ssm.state;
        int src = g->rec_cur;
        if (pos == 0) {
            if ((conv_bytes && cu.MemsetD8(g->mamba_conv, 0, conv_bytes) != 0) ||
                cu.MemsetD8(mamba_half(g, m, src), 0, state_bytes) != 0) return false;
        }
        if (conv_bytes && cu.MemcpyDtoD(g->mamba_conv_prev, g->mamba_conv,
                                        conv_bytes) != 0)
            return false;
        // the state is double-buffered instead of copied: read src, write
        // the other half (see gpu_t.rec_cur)
        g->rec_prev = src;
        g->rec_cur = 1 - src;
        g->rec_tile0 = true;
    }
    return true;
}

// A single-token decode through the captured graph (capturing it on first
// use): 1 served, 0 not served (the plain path runs), -1 failed.
static int cuda_fwd_graph_decode(gpu_t *g, model_t *m, const int32_t *tokens,
                                 int pos, float **logits, int m_, double t_fwd0) {
    double ts0 = prof.on ? prof_now() : 0;
    if (!stage_x(g, m, tokens, 1) || !set_pos(g, pos, 1)) return -1;
    if (prof.on) prof.t_stage[m_] += prof_now() - ts0;
    // a double-buffered Mamba-2 state alternates halves every forward: one
    // graph per parity (the half this forward writes)
    int gi = (m->granite_hybrid || m->nemotron_h) && g->mamba_state ? g->rec_cur : 0;
    // The attention temperature is a host value the graph holds:
    // enc_rope_or_temp computes it from pos and passes it to k_scale. It
    // steps every floor_scale positions, so a graph captured before a step
    // would replay the old factor: capture again when the factor moves.
    float temp = model_attn_temp(m, pos);
    // The rope table is a kernel argument the graph holds too (R4.40.2): a
    // graph captured on one factor set would replay it on the other, so a
    // set change captures again. RUNNER_TEST_ROPE_GRAPH_STALE=1 keeps the old
    // graph: the mutant tests/test_cuda_longrope.c has to catch.
    bool set_moved = g->gexec[gi] && g->graph_set[gi] != g->rope_set &&
                     !getenv("RUNNER_TEST_ROPE_GRAPH_STALE");
    if (g->gexec[gi] && (g->graph_temp[gi] != temp || set_moved)) {
        cu.GraphExecDestroy(g->gexec[gi]);
        cu.GraphDestroy(g->graph[gi]);
        g->gexec[gi] = NULL;
        g->graph[gi] = NULL;
    }
    if (!g->gexec[gi]) {
        g->graph_temp[gi] = temp;
        g->graph_set[gi] = g->rope_set;
        prof.capturing = 1;
        // capture records the launch sequence without executing it; the
        // recorded graph is position-invariant because pos lives in device
        // memory, so one capture serves every decode token.
        // THREAD_LOCAL (1), not GLOBAL (0): GLOBAL forbids synchronous CUDA
        // calls from every other thread for the capture window, so another
        // slot's forward would fail and drop that slot to the CPU.
        // capture_begin's exclusion is the other half (see above).
        CUresult r = 0;
        const char *stage = NULL;
        if ((r = capture_begin(g->stream)) != 0) stage = "the start";
        else if (!fwd_tile(g, m, tokens, 1, pos, true, 0, m->gpu_layers)) stage = "the forward";
        else if (g->kvg_dev && !kv_gather_launch(g, m)) stage = "the KV gather";
        else if ((r = capture_end(g->stream, &g->graph[gi])) != 0) stage = "the end";
        else if ((r = cu.GraphInstantiateWithFlags(&g->gexec[gi], g->graph[gi], 0)) != 0)
            stage = "instantiation";
        if (stage) {
            CUgraph junk = NULL;
            CUresult re = capture_end(g->stream, &junk); // ensure capture ended
            if (junk && junk != g->graph[gi]) cu.GraphDestroy(junk);
            g->graph_bad = true;
            graph_capture_failed("decode", stage, r ? r : re);
        }
        prof.capturing = 0;
    }
    if (g->gexec[gi]) {
        double tg0 = prof.on ? prof_now() : 0;
        bool gl = cu.GraphLaunch(g->gexec[gi], g->stream) == 0 &&
                  cu.StreamSynchronize(g->stream) == 0;
        if (prof.on) prof.t_sync[m_] += prof_now() - tg0;
        if (gl) {
            if (!mtp_save_rows(g, m, 0, 1)) return -1;
            double tc0 = prof.on ? prof_now() : 0;
            kv_dirty_clamp_below(g, m, pos);
            if (g->kvg_dev ? !kv_gather_finish(g, m, pos, 1) : !kv_copyback(g, m, pos, pos + 1))
                return -1;
            if (prof.on) prof.t_copyback[m_] += prof_now() - tc0;
            g->kv_rows = pos + 1;
            double tl0 = prof.on ? prof_now() : 0;
            if (cu.MemcpyDtoH(g->h_logits, g->logits, sizeof(float) * m->n_vocab) != 0)
                return -1;
            if (prof.on) {
                prof.t_logitscp[m_] += prof_now() - tl0;
                prof.n_tokens[m_] += 1; prof.n_tiles[m_] += 1;
                prof.wall_ms[m_] += prof_now() - t_fwd0;
                prof_flush();
            }
            // Steady-state decode returns here, so the hook has to be
            // checked on this path too — otherwise no injected failure can
            // ever land after prefill, which is the only interesting place
            // for one to land.
            int ginj = inject_fail_ordinal();
            if (ginj) {
                fprintf(stderr, "gpu: injected CUDA runtime failure at "
                                "device forward %d — falling back to CPU\n",
                        ginj);
                return -1;
            }
            if (logits) *logits = g->h_logits;
            return 1;
        }
    }
    if (!g->graph_bad) { g->graph_bad = true; graph_launch_failed("decode"); }
    return 0;
}

// A verify round's rows (tile_attn_rows): position pos + c and the
// instance's own cache for row c; the unused entries repeat row 0's.
static bool set_rows(gpu_t *g, int pos, int tn) {
    g->route_pos = pos;
    int hp[MVB];
    uint64_t hk[MVB], hv[MVB];
    for (int c = 0; c < MVB; c++) {
        hp[c] = pos + (c < tn ? c : 0);
        hk[c] = (uint64_t)g->kc;
        hv[c] = (uint64_t)g->vc;
    }
    return cu.MemcpyHtoD(g->vcol_pos, hp, sizeof hp) == 0 &&
           cu.MemcpyHtoD(g->vcol_kcp, hk, sizeof hk) == 0 &&
           cu.MemcpyHtoD(g->vcol_vcp, hv, sizeof hv) == 0;
}

static bool cuda_fwd_tiles_run(gpu_t *g, model_t *m, const int32_t *tokens, int n,
                               int pos, bool want_logits, bool partial, int m_);

// The batch in tiles of the instance's prompt window (model_gpu_window):
// stage, run the device layers, hand a partial split's boundary activation
// to the host.
static bool cuda_fwd_tiles(gpu_t *g, model_t *m, const int32_t *tokens, int n,
                           int pos, bool want_logits, bool partial, int m_) {
    // a speculative verify round (model_forward_verify) or the walk's re-fold
    // of its kept rows (model_forward_refold) in one tile: its rows in the
    // one-token decode arithmetic (enc_mv, tile_attn_rows, the MoE dispatch),
    // so each row's bits are a solo step's at its position
    int saved_fwd_pos = m->fwd_pos;
    g->exact_rows = m->spec_exact && n > 1 && n <= g->win && n <= MVB;
    bool ok = cuda_fwd_tiles_run(g, m, tokens, n, pos, want_logits, partial, m_);
    g->exact_rows = false;
    m->fwd_pos = saved_fwd_pos;
    return ok;
}

static bool cuda_fwd_tiles_run(gpu_t *g, model_t *m, const int32_t *tokens, int n,
                               int pos, bool want_logits, bool partial, int m_) {
    bool wide_tc = g->xh != 0 && g->sw && g->sw->mod80 != NULL &&
                   gpu_tc2_wide_on() && !g->ple4_step && !g->exact_rows;
    int tn = 0;
    for (int i = 0; i < n; i += tn) {
        tn = model_gpu_tile_step(g->win, n - i, wide_tc);
        bool last = i + tn == n;
        int p = pos + i;
        m->fwd_pos = p;
        // device runs layers [0, gpu_layers); logits only when it owns the whole
        // model (partial hands the boundary activation back to the CPU)
        double ts0 = prof.on ? prof_now() : 0;
        bool sok = g->ple4_step ? set_pos(g, p, tn) && ple4_stage(g, m, tokens[i], p)
                                : stage_x(g, m, tokens + i, tn) && set_pos(g, p, tn) &&
                                  (!g->exact_rows || set_rows(g, p, tn));
        if (sok && g->exact_rows) g_exact_verify_tiles++;
        if (prof.on) { prof.t_stage[m_] += prof_now() - ts0; prof.n_tiles[m_] += 1;
                       prof.n_tokens[m_] += tn; }
        if (!sok ||
            !fwd_tile(g, m, tokens + i, tn, p,
                      want_logits && last && !partial, 0, m->gpu_layers)) {
            fprintf(stderr, "gpu: kernel launch failed — falling back to CPU\n");
            return false;
        }
        g->rec_tile0 = false;
        if (!mtp_save_rows(g, m, i, tn)) return false;
        // one tile when the gather takes the rows (n <= KVG_ROWS <= win);
        // skipped when S2 defers host copy-back for this prefill.
        if (!kv_lazy_prefill_ok(g, m, n, partial) && kv_gather_rows_ok(g, n, partial) &&
            !(n == 1 ? kv_gather_launch(g, m) : kv_gather_rows_launch(g, m, p, n)))
            return false;
        int inj = inject_fail_ordinal();
        if (inj) {
            // Deterministic ownership/state-machine hook: fail after recurrent
            // state changed, so the caller must restore the pre-forward device
            // snapshot before recomputing this same tile on the CPU.
            fprintf(stderr, "gpu: injected CUDA runtime failure at device "
                            "forward %d — falling back to CPU\n", inj);
            return false;
        }
        // partial: copy this tile's post-boundary activation to the host
        // buffer so the CPU layer loop can continue from gpu_layers. Under
        // hyper-connections the residual is the wide x_hc (hc * n_embd per
        // row), not x: handing x over leaves the CPU layers a stale stream.
        if (partial) {
            if (m->hyper_conn) {
                size_t hcd = (size_t)m->hc_count * m->n_embd;
                if (cu.MemcpyDtoH(m->x_hc + (size_t)i * hcd, g->x_hc,
                                  sizeof(float) * tn * hcd) != 0)
                    return false;
            } else if (cu.MemcpyDtoH((uint8_t *)m->x + (size_t)i * m->n_embd * sizeof(float),
                                     g->x, sizeof(float) * tn * m->n_embd) != 0) {
                return false;
            }
        } else if (m->want_hidden && !m->hyper_conn) {
            // model_hidden_states: every row's final residual, the tile's
            // kernels finished first (as mtp_save_rows waits for them)
            if (cu.StreamSynchronize(g->stream) != 0 ||
                cu.MemcpyDtoH((uint8_t *)m->x + (size_t)i * m->n_embd * sizeof(float),
                              g->x, sizeof(float) * tn * m->n_embd) != 0)
                return false;
        }
    }
    return true;
}

// The forward synchronized, the KV rows copied back (the host cache stays
// authoritative), the logits read.
static bool cuda_fwd_finish(gpu_t *g, model_t *m, int n, int pos, bool want_logits,
                            bool partial, float **logits, int m_, double t_fwd0) {
    double tsy0 = prof.on ? prof_now() : 0;
    if (cu.CtxSynchronize() != 0) {
        fprintf(stderr, "gpu: forward failed — falling back to CPU\n");
        return false;
    }
    if (prof.on) { prof.t_sync[m_] += prof_now() - tsy0; prof_flush(); }
    route_replay_flush(g);

    bool lazy = kv_lazy_prefill_ok(g, m, n, partial);
    if (g->snap_on) { g->snap_valid = n; g->snap_on = 0; }
    // S2 (R18.12.2): on prefill of f32/f16 K/V on a fully device-resident dense
    // model, leave the KV rows on the device and record [pos, pos + n) as dirty
    // (ASan-poisoned in sanitized builds) until a save or fallback syncs them.
    // Decode and all other cache kinds/models keep eager host copy-back.
    if (lazy) {
        int nlo = (g->kv_dirty_lo < g->kv_dirty_hi && g->kv_dirty_lo < pos) ? g->kv_dirty_lo : pos;
        kv_dirty_set(g, m, nlo, pos + n);
    } else {
        double tc0 = prof.on ? prof_now() : 0;
        kv_dirty_clamp_below(g, m, pos);
        if (kv_gather_rows_ok(g, n, partial) ? !kv_gather_finish(g, m, pos, n)
                                             : !kv_copyback(g, m, pos, pos + n))
            return false;
        if (prof.on) prof.t_copyback[m_] += prof_now() - tc0;
    }
    g->kv_rows = pos + n;

    if (want_logits && !partial) {
        double tl0 = prof.on ? prof_now() : 0;
        if (cu.MemcpyDtoH(g->h_logits, g->logits, sizeof(float) * m->n_vocab) != 0)
            return false;
        if (prof.on) prof.t_logitscp[m_] += prof_now() - tl0;
        if (logits) *logits = g->h_logits;
    } else if (m->spec_want_all >= n && n <= m->spec_batch && !partial) {
        // the verify walk's rows, read lazily by gpu_spec_logits
        if (cu.MemcpyDtoH(g->h_logits, g->logits, sizeof(float) * (size_t)n * m->n_vocab) != 0)
            return false;
    }
    if (prof.on) prof.wall_ms[m_] += prof_now() - t_fwd0;
    if (g->ple4_step) {
        g->ple4_half = 1 - g->ple4_half;
        g->ple4_device_rows++;
        g->ple4_step = false;
    }
    return true;
}

bool gpu_forward_batch(model_t *m, const int32_t *tokens, int n, int pos,
                       bool want_logits, float **logits) {
    gpu_t *g = m->gpu;
    if (logits) *logits = NULL;
    if (n < 1) return true;
    // A prior recoverable GPU failure runs gpu_disable(), which frees the
    // context and clears m->gpu. Decline rather than deref a NULL g (the
    // batch path re-checks m0->gpu for the same reason).
    if (!g) return false;

    if (pos == 0) g->ple4_live = false;
    if (!cuda_fwd_prepare(g, m, n, pos) || !ple4_prepare(g, m, n)) return false;
    if (prof.on && !prof.inited) prof_init();
    prof.cur_mode = (n == 1) ? M_SINGLE : M_BATCH;
    int m_ = prof.cur_mode;
    double t_fwd0 = prof.on ? prof_now() : 0;

    // the rows this forward reads that the device does not hold as the host
    // does (rows past its last forward, a snapshot the host installed):
    // [kv_rows, pos).
    // A position at or below kv_rows needs none: the rows under it are the
    // host's, and the forward writes its own.
    if (pos > g->kv_rows && !kv_upload(g, m, g->kv_rows, pos)) return false;

    bool partial = m->gpu_layers < m->n_layer;
    // !prof.on: a replayed CUDA graph never re-enters the instrumented launch
    // path, so its phase counters stay 0: profiling runs decode eagerly. The
    // absolute decode wall is then pessimistic; the phase split is what the
    // profile is for.
    // !snap_on: a keep-forward's per-row checkpoints are copies the decode
    // graph does not hold
    if (n == 1 && want_logits && !partial && !g->graph_bad && g->stream &&
        !g->snap_on && !prof.on && !getenv("RUNNER_CUDA_GRAPH_OFF")) {
        int served = cuda_fwd_graph_decode(g, m, tokens, pos, logits, m_, t_fwd0);
        if (served) return served > 0;
    } else if (n == 1 && want_logits && !partial && graph_capture_required()) {
        // eager by design: say why once (graph_why); a graph_bad no rule
        // named was set by a failure, which ended the process under the switch
        const char *why = g->graph_bad ? g->graph_why
                        : !g->stream ? "no stream to capture on (or the driver has no graph API)"
                        : g->snap_on ? "a keep-forward's per-row checkpoints"
                        : prof.on ? "the profiler runs decode eagerly"
                        : "RUNNER_CUDA_GRAPH_OFF";
        graph_eager_note("decode", why, &g->graph_why_said);
    }

    if (!cuda_fwd_tiles(g, m, tokens, n, pos, want_logits, partial, m_)) return false;
    return cuda_fwd_finish(g, m, n, pos, want_logits, partial, logits, m_, t_fwd0);
}

// ================================================================ R4.48.9: Inkling 2 Mini's weights on the device
// (gpu.h). The stored rows go up byte for byte; the primary context is retained for the handle's life.
// scale_src (R4.48.47.3 (a1)): the host array the device factors were copied from, so a call can tell its own array
// alloc (R4.48.47.4, TEST-ONLY): the allocation when rows sits past its start (gpu_ink2_test_put_offset); 0: rows is it
typedef struct { CUdeviceptr rows, scale; size_t bytes; int n_scale; const float *scale_src; CUdeviceptr alloc; } ink2_dev_tensor;
// R4.48.64.21: the two-pass prompt core's geometry (src/kernels.cu INK2_PQ, INK2_PS, INK2_PT) and the shared memory
// each pass declares (INK2_PM_SMEM, INK2_PC_SMEM: kernels.cu asserts its own layout to these numbers)
// R4.48.64.22.6: the four Inkling CUDA switches (RUNNER_INKLING2_CUDA_DENSE_RB, _DECODE_WIDE, _DENSE_GROUP and
// _UPLOAD_MERGE) are ON by default: the value "0" turns one off; unset, empty, "1" or any other value leaves it on
static bool ink2_switch_on(const char *v) {   // v: the switch's getenv value
    return !(v && !strcmp(v, "0"));
}
// R4.48.64.22.6 (TEST-ONLY, gpu.h): the row-blocked dense launches and the grouped decode projections in this process
static long g_ink2_dense_rbs, g_ink2_dense_groups;
#define INK2_PQ_HOST 16
#define INK2_PS_HOST 2048
#define INK2_PT_HOST 256
#define INK2_PM_SMEM_HOST 46720
#define INK2_PC_SMEM_HOST 86784
struct gpu_ink2 {
    CUdevice dev; CUcontext ctx; ink2_dev_tensor *t; int n, cap; size_t bytes;
    CUmodule mod; CUfunction mv[KT_N];   // G2a: the batch-1 matvecs of the types Inkling's views take
    CUdeviceptr dx, dy; size_t dx_cap, dy_cap;   // the activations and the outputs, grown as needed
    // G2b step 1, the expert body: the gather and the weighted scatter-add of the MoE glue, Inkling's SwiGLU; the
    // chunk's x and out, the gathered columns, gate_up's and down's outputs, the experts' position lists and weights
    CUfunction f_gather, f_scatter, f_swiglu;
    CUdeviceptr ex, eo, exe, eact, edn, eidx, ew;
    size_t ex_cap, eo_cap, exe_cap, eact_cap, edn_cap, eidx_cap, ew_cap;
    // D2, the fused body: the segmented products, the per-position scatter, the call's int tables (positions, experts,
    // per-position column lists) and the experts' factors; exp_ref (TEST-ONLY) runs the former per-expert launches
    CUfunction mvseg[KT_N], f_scatter_pos;
    CUdeviceptr eint, esc;
    size_t eint_cap, esc_cap;
    int exp_ref;
    // P1a: the house's batched BF16 product and its segmented expert twin; mv_ref (TEST-ONLY) keeps every product on
    // the per-column launches, the reference
    CUfunction mvb_bf16;
    CUfunction mvb_f32;   // R4.48.39.1: mainstream's k_mv_f32_b, the F32 products batched (absent: per column)
    int mv_ref;
    long n_mvb;   // TEST-ONLY observation: the products (and the expert body's tiled products) run batched so far
    // P1b: the batched NVFP4 product and its segmented expert twin (each column in k_mv_nvfp4's order)
    CUfunction mvb_nvfp4, mvsegb_nvfp4;
    CUfunction mvsegt_nvfp4;   // R4.48.47 stage B: the re-blocked NVFP4 expert tile, the decode body's rows
    CUfunction mvseg_nvfp4_shipped;   // R4.48.33 TEST-ONLY: k_mvseg_nvfp4, the shipped decode body, for (ws)
    CUfunction mvsegt_iq3_xxs;   // R4.48.47 stage C (X2): the IQ3_XXS expert tile, the decode body's rows
    CUfunction mvsegt_iq4_nl;    // R4.48.47.4: the IQ4_NL expert tile, the decode body's rows
    int test_put_off;            // R4.48.47.4 TEST-ONLY: the next puts' rows this many bytes past their allocation
    CUdeviceptr test_segt_work;   // TEST-ONLY (X2): a device int the IQ3_XXS tile adds its computed columns to
    // R4.48.39 stage 2: a dense product's decode GEMV (k_gemv_*) and its width-classed twins (k_gemvb_*_x4 / x8 / x16,
    // every column the GEMV's bits), for the types that have them; the expert stacks keep mv / mvseg
    CUfunction mvd[KT_N], mvdb[3][KT_N];
    // R4.48.64.22.5: Q6_K's 16-column twin ROW-BLOCKED (k_gemvb_q6_K_rb4: 4 rows a warp, every column of a product in one
    // launch, each column the GEMV's bits), which a dense Q6_K product of two or more columns takes under
    // RUNNER_INKLING2_CUDA_DENSE_RB (on by default since R4.48.64.22.6; "0": the 16-column twin mvdb, the same bits)
    CUfunction mvdb_rb_q6k;
    bool dense_rb;
    long n_dense_rb;   // TEST-ONLY count of its dispatches (gpu_ink2_test_dense_rb)
    // R4.48.39 stage 2, experts (1): a SCALED stack's segmented kernel (the factors esc) where its type has one apart
    // from mvseg (IQ3_XXS); NVFP4's mvseg takes the factors itself
    CUfunction mvseg_s[KT_N];
    // D1a: the loop's message gates (the norms, the combination with the host's tanh; TEST-ONLY the bare tanh), and
    // their buffers: x, msg, gh, d, fa, ga, out
    CUfunction f_msgnorm, f_msgcomb, f_ptanh;
    CUdeviceptr mx, mm, mgh, md, mfa, mga, mout;
    size_t mx_cap, mm_cap, mgh_cap, md_cap, mfa_cap, mga_cap, mout_cap;
    // D1b: the router (scores, top-k, the expert body's tables; TEST-ONLY the bare exp) and its buffers: scores,
    // weights, choices, per-position counts, margins, int scratch (counts, offsets, tile offsets, the header), bias
    CUfunction f_rscores, f_rtopk, f_rtables, f_pexpf;
    CUdeviceptr rsc, rwt, rch, rpc, rmg, rsm, rbr, rcol;
    size_t rsc_cap, rwt_cap, rch_cap, rpc_cap, rmg_cap, rsm_cap, rbr_cap, rcol_cap;
    CUfunction f_rms, f_dattn, f_sconv, f_cstore, f_add, f_softcap;   // D1d.1: the step's remaining ops
    // D1d.2b, TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_DEVFORM=1 at bind): the host forms of the attention block, the
    // device-routed expert body and the message steps upload into PRIVATE device scratch and call their cores with
    // those pointers, so a core that reads a handle buffer instead of its argument reads stale rows. =2 / 3 / 4 as 1,
    // and for the core's call the block's aq / the body's exe / the message steps' mgh shows a capacity of 0 (the
    // core must refuse a short buffer, F3). n_devform: the seam's calls (block, expert body, message steps)
    int test_devform;
    long n_devform[3];
    // D1d.3a: the expert body's BOUNDED kernels (kernels.cu's *_n twins: the live counts read on the device, no count
    // back to the host), for the types Inkling's stacks use (BF16, NVFP4); test_bounded (TEST-ONLY,
    // gpu_ink2_test_bounded) puts the host form on them; n_body_readback: the sized body's count readbacks so far
    CUfunction mvseg_n[KT_N], mvsegb_nvfp4_n, f_gather_n, f_swiglu_n;
    int test_bounded;
    long n_body_readback;
    // D1d.3b: the resident decode step: its program (gpu_ink2_step_set: the plan, the walk's slab lists, the scratch),
    // the index-list depth read, and its counters: steps run, host transfers in steps, host transfers inside their
    // applications' loop (the bar: 0)
    struct ink2_step_prog *step;
    CUfunction f_dattn_ix;
    long n_steps, n_step_xfer, n_step_app_xfer;
    // R4.48.47 stage A: the resident prompt's program (gpu_ink2_prompt_set) and its counters: calls, the reads'
    // 2-D copies, and the host transfers inside the applications' loop (the bar: 0)
    struct ink2_prompt_prog *prompt;
    long n_prompts, n_prompt_copies, n_prompt_app_xfer;
    // G2b step 2a, the attention core: the chunk's queries, bias bank, sinks, positions and output (the K/V go
    // straight into the instance's ring, gpu_ink2_kv)
    // (the decode fix) the core as two kernels, k_ink2_attn_logits then k_ink2_attn, over the stored logits alg; the
    // former single kernel f_attn_ref is the TEST-ONLY reference (gpu_ink2_test_attn_ref)
    CUfunction f_attn, f_attn_lg, f_attn_ref;
    CUfunction f_attn_q8, f_attn_lg_q8, f_attn_ref_q8, f_kvst_q8;   // R4.48.8.5: the q8 rings' cores and store
    // R4.48.47 attention: the logits at T > 1 by query tiles (absent: the per-key kernels); TEST-ONLY
    // RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE=1 keeps the per-key kernels; the tiled launches counted
    CUfunction f_attn_lg_t, f_attn_lg_q8_t;
    bool attn_tile_off;
    // R4.48.64.20: the core at one query by K/V head (k_ink2_attn_dlg[_q8], then k_ink2_attn_dcore[_q8]); absent, or
    // TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1: the pair above at T = 1 too. The launches counted
    CUfunction f_attn_dlg, f_attn_dlg_q8, f_attn_dcore, f_attn_dcore_q8;
    bool attn_dcore_off;
    // R4.48.64.22.7 (D2): with RUNNER_INKLING2_CUDA_DECODE_WIDE on (the default since R4.48.64.22.6; "0" off), over a q8
    // ring whose rows are a multiple of 4 bytes, the core by k_ink2_attn_dcore_w_q8 (the same values, the V reads wide,
    // eight staging warps); off or absent: k_ink2_attn_dcore_q8 (gpu_ink2_test_attn_wide_dcore sets it in tests). The
    // launches counted
    CUfunction f_attn_dcore_w_q8;
    bool attn_dcw_on;
    // R4.48.64.22.10.1: with RUNNER_INKLING2_CUDA_UPLOAD_MERGE on (the default since R4.48.64.22.6; "0" off), a decode
    // step's uploads that land in one reserved buffer go up as ONE copy each: an attention block's three input rows (q,
    // k and v contiguous in bxq), a message step's x rows and message rows (contiguous in mx), the expert body's tables
    // with its row (the row after the tables in eint). The same bytes reach the same kernels; no buffer grows for it
    // (each merge only where the reserved capacity holds it, at T = 1), so the fit is unchanged. Off or absent: today's
    // separate copies (gpu_ink2_test_upload_merge sets it in tests). The merged uploads counted
    bool up_merge_on;
    // R4.48.64.21: the core at T > 1 in two passes with no stored logits (k_ink2_attn_pmax[_q8], each row's maximum
    // over a split of its keys into apm; then k_ink2_attn_pcore[_q8]), at Inkling 2 Mini's shape; absent, or TEST-ONLY
    // RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1: the pair above at T > 1. The launches counted
    CUfunction f_attn_pmax, f_attn_pmax_q8, f_attn_pcore, f_attn_pcore_q8;
    bool attn_pcore_off;
    CUdeviceptr apm; size_t apm_cap;
    CUfunction f_dense_group;
    bool dense_group;
    long n_dense_apps, n_grouped_apps;
    unsigned char *hq; size_t hq_cap;   // R4.48.8.5: a chunk's K or V as q8 rows on the host (gpu_ink2_attn)
    CUdeviceptr aq, arl, ask, apos, aatt, alg;
    size_t aq_cap, arl_cap, ask_cap, apos_cap, aatt_cap, alg_cap;
    int apos_n, apos_v; CUdeviceptr apos_at;   // R4.48.47.3 (a2): what ink2_apos_put last wrote into apos (n 0: unknown)
    int attn_ref;
    // G2b step 2b, the block's glue: its kernels and the chunk's inputs, K/V linear and dynamic rows, K, V, the
    // relative states, the gate rows and the output
    CUfunction f_sclip, f_kvconv, f_kvnorm, f_bank, f_gate;
    CUdeviceptr bxq, bxk, bxv, blin, bdyn, bk, bv, brs, bga, bout;
    size_t bxq_cap, bxk_cap, bxv_cap, blin_cap, bdyn_cap, bk_cap, bv_cap, brs_cap, bga_cap, bout_cap;
    pthread_mutex_t mu;
};

gpu_ink2 *gpu_ink2_bind(void) {
    int n = 0;
    if (!cu_load() || cu.Init(0) != 0 || cu.DeviceGetCount(&n) != 0 || n < 1) return NULL;
    gpu_ink2 *h = calloc(1, sizeof *h);
    if (!h) return NULL;
    if (cu.DeviceGet(&h->dev, 0) != 0 || cu.PrimaryCtxRetain(&h->ctx, h->dev) != 0) { free(h); return NULL; }
    if (cu.CtxSetCurrent(h->ctx) != 0 || !module_cc_ok(h->dev, GPU_CUDA_MIN_CC_MAJOR, GPU_CUDA_MIN_CC_MINOR,
                                                        "k_ptx_src (compute_75)") ||
        module_load_noted(&h->mod, k_ptx_src, "k_ptx_src (compute_75)") != 0) {
        cu.PrimaryCtxRelease(h->dev);
        free(h);
        return NULL;
    }
    static const struct { int type; const char *name; } mv[] = {
        { T_F32, "k_mv_f32" }, { T_BF16, "k_mv_bf16" }, { T_Q8_0, "k_mv_q8_0" }, { T_NVFP4, "k_mv_nvfp4" },
        { T_IQ3_XXS, "k_mv_iq3_xxs" }, { T_IQ3_S, "k_mv_iq3_s" },   // R4.48.39 stage 2: IQ3_S
        { T_IQ4_NL, "k_mv_iq4_nl" },   // R4.48.39 stage 2: IQ4_NL
        { T_IQ4_XS, "k_gemv_iq4_xs" },   // R4.48.39 stage 2: IQ4_XS, its decode GEMV (the stacks' per-expert reference)
        // R4.48.39 stage 2, experts (4) and (5): Q4_K its decode GEMV (dense Q4_K keeps mvd, the same kernel), Q5_0 its
        // lane-dense batch-1 kernel (a dense Q5_0 product runs on the device too)
        { T_Q4_K, "k_gemv_q4_K" }, { T_Q5_0, "k_mv_q5_0" },
    };
    for (size_t k = 0; k < sizeof mv / sizeof *mv; k++)
        if (cu.ModuleGetFunction(&h->mv[mv[k].type], h->mod, mv[k].name) != 0) h->mv[mv[k].type] = NULL;
    // R4.48.39 stage 2: the dense products' decode GEMV and its twins, the house's (enc_mv's batch-1 and microbatch
    // kernels); a type takes them only with all four, else its dense products keep mv
    static const struct { int type; const char *gemv, *x4, *x8, *x16; } dg[] = {
        { T_Q8_0, "k_gemv_q8_0", "k_gemvb_q8_0_x4", "k_gemvb_q8_0_x8", "k_gemvb_q8_0_x16" },
        { T_Q4_K, "k_gemv_q4_K", "k_gemvb_q4_K_x4", "k_gemvb_q4_K_x8", "k_gemvb_q4_K_x16" },   // dense only
        { T_Q5_K, "k_gemv_q5_K", "k_gemvb_q5_K_x4", "k_gemvb_q5_K_x8", "k_gemvb_q5_K_x16" },   // dense only
        { T_Q6_K, "k_gemv_q6_K", "k_gemvb_q6_K_x4", "k_gemvb_q6_K_x8", "k_gemvb_q6_K_x16" },   // dense only
        { T_IQ4_XS, "k_gemv_iq4_xs", "k_gemvb_iq4_xs_x4", "k_gemvb_iq4_xs_x8", "k_gemvb_iq4_xs_x16" },   // R4.48.39 (3)
    };
    for (size_t k = 0; k < sizeof dg / sizeof *dg; k++) {
        const int ty = dg[k].type;
        const bool all = cu.ModuleGetFunction(&h->mvd[ty], h->mod, dg[k].gemv) == 0 &&
                         cu.ModuleGetFunction(&h->mvdb[0][ty], h->mod, dg[k].x4) == 0 &&
                         cu.ModuleGetFunction(&h->mvdb[1][ty], h->mod, dg[k].x8) == 0 &&
                         cu.ModuleGetFunction(&h->mvdb[2][ty], h->mod, dg[k].x16) == 0;
        if (!all) h->mvd[ty] = h->mvdb[0][ty] = h->mvdb[1][ty] = h->mvdb[2][ty] = NULL;
    }
    if (!h->mvdb[2][T_Q6_K] || cu.ModuleGetFunction(&h->mvdb_rb_q6k, h->mod, "k_gemvb_q6_K_rb4") != 0) h->mvdb_rb_q6k = NULL;
    {
        const bool rb_on = ink2_switch_on(getenv("RUNNER_INKLING2_CUDA_DENSE_RB"));   // R4.48.64.22.6: on by default
        h->dense_rb = rb_on && h->mvdb_rb_q6k;
        if (!rb_on) fprintf(stderr, "inkling2 cuda: RUNNER_INKLING2_CUDA_DENSE_RB=0: dense Q6_K products not row-blocked\n");
    }
    // D2: the segmented twins of the same five, for the expert body's fused launches
    static const struct { int type; const char *name; } ms[] = {
        { T_F32, "k_mvseg_f32" }, { T_BF16, "k_mvseg_bf16" }, { T_Q8_0, "k_mvseg_q8_0" }, { T_NVFP4, "k_mvseg_nvfp4_w" },
        { T_IQ3_XXS, "k_mvseg_iq3_xxs" }, { T_IQ3_S, "k_mvseg_iq3_s" }, { T_IQ4_NL, "k_mvseg_iq4_nl" },
        { T_IQ4_XS, "k_mvseg_iq4_xs" },
        { T_Q4_K, "k_mvseg_q4_K" }, { T_Q5_0, "k_mvseg_q5_0" },   // R4.48.39 stage 2, experts (4) and (5): unscaled only
    };
    for (size_t k = 0; k < sizeof ms / sizeof *ms; k++)
        if (cu.ModuleGetFunction(&h->mvseg[ms[k].type], h->mod, ms[k].name) != 0) h->mvseg[ms[k].type] = NULL;
    if (cu.ModuleGetFunction(&h->mvseg_s[T_IQ3_XXS], h->mod, "k_mvseg_iq3_xxs_s") != 0) h->mvseg_s[T_IQ3_XXS] = NULL;
    if (cu.ModuleGetFunction(&h->mvseg_s[T_IQ3_S], h->mod, "k_mvseg_iq3_s_s") != 0) h->mvseg_s[T_IQ3_S] = NULL;
    if (cu.ModuleGetFunction(&h->mvseg_s[T_IQ4_NL], h->mod, "k_mvseg_iq4_nl_s") != 0) h->mvseg_s[T_IQ4_NL] = NULL;
    if (cu.ModuleGetFunction(&h->mvseg_s[T_IQ4_XS], h->mod, "k_mvseg_iq4_xs_s") != 0) h->mvseg_s[T_IQ4_XS] = NULL;
    if (cu.ModuleGetFunction(&h->f_scatter_pos, h->mod, "k_moe_scatter_pos") != 0) h->f_scatter_pos = NULL;
    if (cu.ModuleGetFunction(&h->mvb_bf16, h->mod, "k_mv_bf16_b") != 0) h->mvb_bf16 = NULL;
    if (cu.ModuleGetFunction(&h->mvb_f32, h->mod, "k_mv_f32_b") != 0) h->mvb_f32 = NULL;
    if (cu.ModuleGetFunction(&h->mvb_nvfp4, h->mod, "k_ink2_mv_nvfp4_b") != 0) h->mvb_nvfp4 = NULL;
    if (cu.ModuleGetFunction(&h->mvsegb_nvfp4, h->mod, "k_mvsegb_nvfp4") != 0) h->mvsegb_nvfp4 = NULL;
    if (cu.ModuleGetFunction(&h->mvsegt_nvfp4, h->mod, "k_mvsegt_nvfp4") != 0) h->mvsegt_nvfp4 = NULL;
    // R4.48.33: NVFP4's decode body is k_mvseg_nvfp4_w (the shipped body's arithmetic, its block read as words); the
    // shipped kernel stays in reach of the test that holds the two equal
    if (cu.ModuleGetFunction(&h->mvseg_nvfp4_shipped, h->mod, "k_mvseg_nvfp4") != 0) h->mvseg_nvfp4_shipped = NULL;
    if (cu.ModuleGetFunction(&h->mvsegt_iq3_xxs, h->mod, "k_mvsegt_iq3_xxs") != 0) h->mvsegt_iq3_xxs = NULL;
    if (cu.ModuleGetFunction(&h->mvsegt_iq4_nl, h->mod, "k_mvsegt_iq4_nl") != 0) h->mvsegt_iq4_nl = NULL;
    if (cu.ModuleGetFunction(&h->f_msgnorm, h->mod, "k_ink2_msg_norm") != 0) h->f_msgnorm = NULL;
    if (cu.ModuleGetFunction(&h->f_msgcomb, h->mod, "k_ink2_msg_comb") != 0) h->f_msgcomb = NULL;
    if (cu.ModuleGetFunction(&h->f_ptanh, h->mod, "k_ink2_test_ptanh") != 0) h->f_ptanh = NULL;
    if (cu.ModuleGetFunction(&h->f_rscores, h->mod, "k_ink2_route_scores") != 0) h->f_rscores = NULL;
    if (cu.ModuleGetFunction(&h->f_rtopk, h->mod, "k_ink2_route_topk") != 0) h->f_rtopk = NULL;
    if (cu.ModuleGetFunction(&h->f_rtables, h->mod, "k_ink2_route_tables") != 0) h->f_rtables = NULL;
    {   // D1d.1
        static const char *const nm[6] = { "k_ink2_rms_rows", "k_ink2_depth_attn", "k_ink2_short_conv",
                                           "k_ink2_conv_store", "k_ink2_add", "k_ink2_softcap" };
        CUfunction *f[6] = { &h->f_rms, &h->f_dattn, &h->f_sconv, &h->f_cstore, &h->f_add, &h->f_softcap };
        for (int k = 0; k < 6; k++) if (cu.ModuleGetFunction(f[k], h->mod, nm[k]) != 0) *f[k] = NULL;
    }
    {   // D1d.3a: the bounded twins (absent: the bounded body refuses)
        const struct { CUfunction *f; const char *name; } bn[] = {
            { &h->mvseg_n[T_BF16], "k_mvseg_bf16_n" }, { &h->mvseg_n[T_NVFP4], "k_mvseg_nvfp4_n" },
            { &h->mvsegb_nvfp4_n, "k_mvsegb_nvfp4_n" }, { &h->f_gather_n, "k_ink2_gather_n" },
            { &h->f_swiglu_n, "k_ink2_swiglu_n" }, { &h->f_dattn_ix, "k_ink2_depth_attn_ix" } };
        for (size_t k = 0; k < sizeof bn / sizeof *bn; k++)
            if (cu.ModuleGetFunction(bn[k].f, h->mod, bn[k].name) != 0) *bn[k].f = NULL;
    }
    {
        const char *df = getenv("RUNNER_INKLING2_CUDA_TEST_DEVFORM");
        h->test_devform = df && df[0] >= '1' && df[0] <= '4' && !df[1] ? df[0] - '0' : 0;
    }
    if (cu.ModuleGetFunction(&h->f_pexpf, h->mod, "k_ink2_test_pexpf") != 0) h->f_pexpf = NULL;
    if (cu.ModuleGetFunction(&h->f_gather, h->mod, "k_moe_gather") != 0) h->f_gather = NULL;
    if (cu.ModuleGetFunction(&h->f_scatter, h->mod, "k_moe_scatter_add") != 0) h->f_scatter = NULL;
    if (cu.ModuleGetFunction(&h->f_swiglu, h->mod, "k_ink2_swiglu") != 0) h->f_swiglu = NULL;
    if (cu.ModuleGetFunction(&h->f_attn, h->mod, "k_ink2_attn") != 0) h->f_attn = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_lg, h->mod, "k_ink2_attn_logits") != 0) h->f_attn_lg = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_q8, h->mod, "k_ink2_attn_q8") != 0) h->f_attn_q8 = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_lg_q8, h->mod, "k_ink2_attn_logits_q8") != 0) h->f_attn_lg_q8 = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_lg_t, h->mod, "k_ink2_attn_logits_t") != 0) h->f_attn_lg_t = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_lg_q8_t, h->mod, "k_ink2_attn_logits_q8_t") != 0) h->f_attn_lg_q8_t = NULL;
    {
        const char *nt_ = getenv("RUNNER_INKLING2_CUDA_TEST_NO_ATTN_TILE");
        h->attn_tile_off = nt_ && !strcmp(nt_, "1");
    }
    if (cu.ModuleGetFunction(&h->f_attn_dlg, h->mod, "k_ink2_attn_dlg") != 0) h->f_attn_dlg = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_dlg_q8, h->mod, "k_ink2_attn_dlg_q8") != 0) h->f_attn_dlg_q8 = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_dcore, h->mod, "k_ink2_attn_dcore") != 0) h->f_attn_dcore = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_dcore_q8, h->mod, "k_ink2_attn_dcore_q8") != 0) h->f_attn_dcore_q8 = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_dcore_w_q8, h->mod, "k_ink2_attn_dcore_w_q8") != 0) h->f_attn_dcore_w_q8 = NULL;
    {
        const char *nd_ = getenv("RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE");
        h->attn_dcore_off = nd_ && !strcmp(nd_, "1");
        const bool dw_on = ink2_switch_on(getenv("RUNNER_INKLING2_CUDA_DECODE_WIDE"));   // R4.48.64.22.6: on by default
        h->attn_dcw_on = dw_on && h->f_attn_dcore_w_q8;
        if (!dw_on) fprintf(stderr, "inkling2 cuda: RUNNER_INKLING2_CUDA_DECODE_WIDE=0: the decode core over a q8 ring not wide\n");
        h->up_merge_on = ink2_switch_on(getenv("RUNNER_INKLING2_CUDA_UPLOAD_MERGE"));   // R4.48.64.22.6: on by default
        if (!h->up_merge_on)
            fprintf(stderr, "inkling2 cuda: RUNNER_INKLING2_CUDA_UPLOAD_MERGE=0: a decode step's uploads not merged\n");
    }
    {
        // R4.48.64.21: each pass takes more shared memory than a launch gets by default (INK2_PM_SMEM_HOST,
        // INK2_PC_SMEM_HOST); a kernel the driver will not give it to is treated as absent (the pair runs)
        static const struct { size_t off; const char *name; int smem; } pc[] = {
            { offsetof(gpu_ink2, f_attn_pmax), "k_ink2_attn_pmax", INK2_PM_SMEM_HOST },
            { offsetof(gpu_ink2, f_attn_pmax_q8), "k_ink2_attn_pmax_q8", INK2_PM_SMEM_HOST },
            { offsetof(gpu_ink2, f_attn_pcore), "k_ink2_attn_pcore", INK2_PC_SMEM_HOST },
            { offsetof(gpu_ink2, f_attn_pcore_q8), "k_ink2_attn_pcore_q8", INK2_PC_SMEM_HOST },
        };
        for (size_t k = 0; k < sizeof pc / sizeof *pc; k++) {
            CUfunction *f = (CUfunction *)((char *)h + pc[k].off);
            if (cu.ModuleGetFunction(f, h->mod, pc[k].name) != 0 || !cu.FuncSetAttribute ||
                cu.FuncSetAttribute(*f, CU_FUNC_ATTR_MAX_DYN_SMEM, pc[k].smem) != 0)
                *f = NULL;
        }
        const char *np_ = getenv("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE");
        h->attn_pcore_off = np_ && !strcmp(np_, "1");
    }
    if (cu.ModuleGetFunction(&h->f_attn_ref_q8, h->mod, "k_ink2_attn_ref_q8") != 0) h->f_attn_ref_q8 = NULL;
    if (cu.ModuleGetFunction(&h->f_dense_group, h->mod, "k_ink2_dense_group") != 0) h->f_dense_group = NULL;
    const bool dg_on = ink2_switch_on(getenv("RUNNER_INKLING2_CUDA_DENSE_GROUP"));   // R4.48.64.22.6: on by default
    h->dense_group = h->f_dense_group && dg_on;
    if (!dg_on) fprintf(stderr, "inkling2 cuda: RUNNER_INKLING2_CUDA_DENSE_GROUP=0: independent decode projections not grouped\n");
    if (cu.ModuleGetFunction(&h->f_kvst_q8, h->mod, "k_ink2_kv_store_q8") != 0) h->f_kvst_q8 = NULL;
    if (cu.ModuleGetFunction(&h->f_attn_ref, h->mod, "k_ink2_attn_ref") != 0) h->f_attn_ref = NULL;
    static const struct { size_t off; const char *name; } gl[] = {
        { offsetof(gpu_ink2, f_sclip), "k_ink2_scaled_clip" }, { offsetof(gpu_ink2, f_kvconv), "k_ink2_kv_conv" },
        { offsetof(gpu_ink2, f_kvnorm), "k_ink2_kv_norm" }, { offsetof(gpu_ink2, f_bank), "k_ink2_bank" },
        { offsetof(gpu_ink2, f_gate), "k_ink2_gate" },
    };
    for (size_t k = 0; k < sizeof gl / sizeof *gl; k++) {
        CUfunction *f = (CUfunction *)((char *)h + gl[k].off);
        if (cu.ModuleGetFunction(f, h->mod, gl[k].name) != 0) *f = NULL;
    }
    pthread_mutex_init(&h->mu, NULL);
    return h;
}
static unsigned long ink2_grow_n;   // TEST-ONLY: the buffers ink2_grow has allocated (gpu_ink2_test_grow_count)
// R4.48.53.1 TEST-ONLY (gpu_ink2_test_refuse_alloc; the model arms it at its first forward from
// RUNNER_INKLING2_CUDA_TEST_ALLOC_FAIL): 1, every device allocation the route asks for from then on is refused, as a
// driver with no memory left refuses it (a buffer already big enough asks for none); 2, every buffer check is refused
// as such an allocation too, whether or not its buffer would have grown. Each refusal is said on stderr.
static int ink2_refuse;
void gpu_ink2_test_refuse_alloc(int mode) { __atomic_store_n(&ink2_refuse, mode, __ATOMIC_RELAXED); }
static bool ink2_refused(size_t bytes) {
    if (!__atomic_load_n(&ink2_refuse, __ATOMIC_RELAXED)) return false;
    fprintf(stderr, "TEST-ONLY: inkling2_loop: a device allocation of %zu bytes after the load, refused\n", bytes);
    return true;
}
static CUresult ink2_mem_alloc(CUdeviceptr *p, size_t bytes) {   // the route's device allocations but its buffers'
    if (ink2_refused(bytes)) { *p = 0; return 2; }   // CUDA_ERROR_OUT_OF_MEMORY
    return cu.MemAlloc(p, bytes);
}
static bool ink2_grow(CUdeviceptr *p, size_t *cap, size_t need) {
    if (need <= *cap && __atomic_load_n(&ink2_refuse, __ATOMIC_RELAXED) < 2) return true;
    if (ink2_refused(need)) return false;   // the buffer as it was
    __atomic_add_fetch(&ink2_grow_n, 1, __ATOMIC_RELAXED);
    if (*p) cu.MemFree(*p);
    *p = 0;
    *cap = 0;
    if (cu.MemAlloc(p, need) != 0) return false;
    *cap = need;
    return true;
}
// D1d.2b: the TEST-ONLY seam's private scratch (test_devform): n_alloc floats zeroed, the first n of src (src NULL:
// all zero); *d 0 on failure. Freed with ink2_scratch_free.
static bool ink2_scratch(CUdeviceptr *d, const float *src, size_t n, size_t n_alloc) {
    *d = 0;
    if (cu.MemAlloc(d, sizeof(float) * (n_alloc ? n_alloc : 1)) != 0) { *d = 0; return false; }
    if (cu.MemsetD8(*d, 0, sizeof(float) * (n_alloc ? n_alloc : 1)) != 0 ||
        (src && n && cu.MemcpyHtoD(*d, src, sizeof(float) * n) != 0)) {
        cu.MemFree(*d);
        *d = 0;
        return false;
    }
    return true;
}
static void ink2_scratch_free(CUdeviceptr *d, int n) {
    for (int k = 0; k < n; k++)
        if (d[k]) { cu.MemFree(d[k]); d[k] = 0; }
}
// n columns of y = scale * W[rows at w_off] . x, one batch-1 launch per column in the shapes cuda.c's enc_mv gives
// these kernels: one warp a row, 4 rows a 128-thread block; the lane-staged NVFP4 8 rows a 256-thread block; the
// lane-level i-quant 8 rows a 128-thread block. Column c reads x + c * xs, writes y + c * n_out.
// P1a: a BF16 product of at least INK2_MVB_MIN columns runs as ONE launch of the house's batched k_mv_bf16_b (16 columns
// a block, MV_FMA: each column's sum the batch-1 kernel's, measured bit for bit), unless the test asks for the
// per-column launches (gpu_ink2_test_mv_ref). k_mv_bf16_b reads x for all 16 columns of its last tile: every x buffer
// a product reads carries INK2_XPAD columns of padding past its last (gpu_ink2_reserve*, the grows below).
#define INK2_MVB_MIN 16
#define INK2_XPAD 16
// R4.48.9.3: the threads of k_ink2_rms_rows' and k_ink2_msg_norm's blocks, one block a norm (a launch is n norms wide)
#define INK2_NORM_THREADS 256
// R4.48.39 stage 2: a dense product of a type with the house's decode GEMV (h->mvd): the GEMV a column at a time at
// one column (a decode step) or under the per-column reference (mv_ref), else its width-classed twins in chunks of 16
// columns (k_gemvb_*_x4 / x8 / x16 by the chunk's width, enc_mv_batch's launch shapes: Q8_0 DQ_TWR rows a warp and
// GEMM_WARPS warps, the K rungs KQ_DBR / KQ_DBW), every column the GEMV's bits. One batched dispatch a call.
static bool ink2_mv_dense(gpu_ink2 *h, int type, CUdeviceptr w, uint64_t w_off, int n_in, int n_out, int n,
                          CUdeviceptr x, int xs, CUdeviceptr y) {
    bool ok = true;
    // R4.48.64.22.5: with RUNNER_INKLING2_CUDA_DENSE_RB on (the default) a dense Q6_K product of two or more columns is ONE launch of the
    // row-blocked twin (16 columns a block over grid.y, 4 rows a warp, 8 warps a block); each column is the GEMV's bits as
    // below. "0": the 16-column twins below
    if (n >= 2 && !h->mv_ref && type == T_Q6_K && h->dense_rb && (n + 15) / 16 <= 65535) {
        h->n_mvb++;
        h->n_dense_rb++;
        __atomic_add_fetch(&g_ink2_dense_rbs, 1, __ATOMIC_RELAXED);
        mv_args a = { n_in, n_out, w_off, 0, n, xs, n_out };
        void *p[] = { &w, &x, &y, &a, &x };
        return cu.LaunchKernel(h->mvdb_rb_q6k, ((unsigned)n_out + 31) / 32, (unsigned)((n + 15) / 16), 1, 256, 1, 1, 0,
                               NULL, p, NULL) == 0;
    }
    if (n >= 2 && !h->mv_ref) {
        h->n_mvb++;
        const bool kq = type == T_Q4_K || type == T_Q5_K || type == T_Q6_K;
        for (int c0 = 0; ok && c0 < n; c0 += 16) {
            const int cn = n - c0 < 16 ? n - c0 : 16, cls = cn <= 4 ? 0 : cn <= 8 ? 1 : 2, cls_nc = 4 << cls;
            const CUfunction f = h->mvdb[cls][type];
            const unsigned rpw = kq ? KQ_DBR(cls_nc) : type == T_IQ4_XS ? KQ_TWR(cls_nc) : DQ_TWR(cls_nc),
                           wpb = kq ? KQ_DBW(cls_nc) : GEMM_WARPS;   // enc_mv_batch's shapes
            const unsigned rpb = rpw * wpb;
            CUdeviceptr xc = x + sizeof(float) * (size_t)c0 * (size_t)xs;
            CUdeviceptr yc = y + sizeof(float) * (size_t)c0 * (size_t)n_out;
            mv_args a = { n_in, n_out, w_off, 0, cn, xs, n_out };
            void *p[] = { &w, &xc, &yc, &a, &x };
            ok = f && cu.LaunchKernel(f, ((unsigned)n_out + rpb - 1) / rpb, 1, 1, wpb * 32, 1, 1, 0, NULL, p,
                                      NULL) == 0;
        }
        return ok;
    }
    for (int t = 0; ok && t < n; t++) {   // k_gemv_*: a warp a row, 4 rows a 128-thread block, as enc_mv
        CUdeviceptr xc = x + sizeof(float) * (size_t)t * (size_t)xs, yc = y + sizeof(float) * (size_t)t * (size_t)n_out;
        mv_args a = { n_in, n_out, w_off, 0, 1, n_in, n_out };
        void *p[] = { &w, &xc, &yc, &a, &x };
        ok = cu.LaunchKernel(h->mvd[type], ((unsigned)n_out + 3) / 4, 1, 1, 128, 1, 1, 0, NULL, p, NULL) == 0;
    }
    return ok;
}
// dense: a dense product (ink2_mv_dense for a type that has it); false for the expert body's per-expert reference,
// which keeps the batch-1 body its segmented kernels twin
static bool ink2_mv_cols_xs2(gpu_ink2 *h, int type, CUdeviceptr w, uint64_t w_off, int n_in, int n_out, int n,
                             CUdeviceptr x, int xs, CUdeviceptr y, float scale, bool dense) {
    if (dense && h->mvd[type]) return ink2_mv_dense(h, type, w, w_off, n_in, n_out, n, x, xs, y);   // no factor
    // R4.48.39.1: and F32 (mainstream's k_mv_f32_b, the same 16-column tiles and launch shape): each column is
    // k_mv_f32's own sums, lane by lane over the row and the same warp tree, so its bits are the per-column launch's
    const CUfunction fb_ = type == T_BF16 ? h->mvb_bf16 : type == T_F32 ? h->mvb_f32 : NULL;
    if (fb_ && n >= INK2_MVB_MIN && !h->mv_ref) {
        mv_args a = { n_in, n_out, w_off, 0, n, xs, n_out };
        void *p[] = { &w, &x, &y, &a, &x };
        bool ok = true;
        h->n_mvb++;
        for (int t0 = 0; ok && t0 < n; t0 += 16 * 65535) {   // grid.y: 16-column tiles, at most 65535 a launch
            const int nt = n - t0 < 16 * 65535 ? n - t0 : 16 * 65535;
            CUdeviceptr xc = x + sizeof(float) * (size_t)t0 * (size_t)xs, yc = y + sizeof(float) * (size_t)t0 * (size_t)n_out;
            a.batch = nt;
            p[1] = &xc; p[2] = &yc;
            ok = cu.LaunchKernel(fb_, ((unsigned)n_out + 3) / 4, (unsigned)((nt + 15) / 16), 1, 128, 1, 1, 0, NULL, p,
                                 NULL) == 0;
        }
        (void)scale;   // BF16 and F32 take no factor (gpu_ink2_lin refuses one)
        return ok;
    }
    // P1b: the same for NVFP4 (k_ink2_mv_nvfp4_b, 8 rows a 256-thread block, the factor its trailing parameter)
    if (type == T_NVFP4 && n >= INK2_MVB_MIN && h->mvb_nvfp4 && !h->mv_ref) {
        mv_args a = { n_in, n_out, w_off, 0, n, xs, n_out };
        void *p[] = { &w, &x, &y, &a, &x, &scale };
        bool ok = true;
        h->n_mvb++;
        for (int t0 = 0; ok && t0 < n; t0 += 16 * 65535) {
            const int nt = n - t0 < 16 * 65535 ? n - t0 : 16 * 65535;
            CUdeviceptr xc = x + sizeof(float) * (size_t)t0 * (size_t)xs, yc = y + sizeof(float) * (size_t)t0 * (size_t)n_out;
            a.batch = nt;
            p[1] = &xc; p[2] = &yc;
            ok = cu.LaunchKernel(h->mvb_nvfp4, ((unsigned)n_out + 7) / 8, (unsigned)((nt + 15) / 16), 1, 256, 1, 1, 0, NULL, p,
                                 NULL) == 0;
        }
        return ok;
    }
    unsigned rpb = 4, block = 128;
    if (type == T_NVFP4 || type == T_IQ4_NL || type == T_Q5_0) { rpb = 8; block = 256; }   // a lane a block, the column staged
    else if (type == T_IQ3_XXS || type == T_IQ3_S) rpb = 8;   // IQ_LANE_MV1: 4 warps of IQ_ROWS rows
    bool ok = true;
    for (int t = 0; ok && t < n; t++) {
        CUdeviceptr xc = x + sizeof(float) * (size_t)t * (size_t)xs, yc = y + sizeof(float) * (size_t)t * (size_t)n_out;
        mv_args a = { n_in, n_out, w_off, 0, 1, n_in, n_out };
        void *p[] = { &w, &xc, &yc, &a, &x, &scale };
        ok = cu.LaunchKernel(h->mv[type], ((unsigned)n_out + rpb - 1) / rpb, 1, 1, block, 1, 1, 0, NULL, p, NULL) == 0;
    }
    return ok;
}
static bool ink2_mv_cols_xs(gpu_ink2 *h, int type, CUdeviceptr w, uint64_t w_off, int n_in, int n_out, int n,
                            CUdeviceptr x, int xs, CUdeviceptr y, float scale) {
    return ink2_mv_cols_xs2(h, type, w, w_off, n_in, n_out, n, x, xs, y, scale, true);
}
static bool ink2_mv_cols(gpu_ink2 *h, int type, CUdeviceptr w, uint64_t w_off, int n_in, int n_out, int n,
                         CUdeviceptr x, CUdeviceptr y, float scale) {
    return ink2_mv_cols_xs(h, type, w, w_off, n_in, n_out, n, x, n_in, y, scale);
}
bool gpu_ink2_lin(gpu_ink2 *h, int i, int type, size_t row_bytes, int64_t row0, int n_out, int n_in, int T,
                  const float *x, float *y, float scale) {
    if (!h || i < 0 || i >= h->n || type < 0 || type >= KT_N || !gpu_ink2_runs(h, type) || T <= 0 || n_out <= 0 ||
        (scale != 1.0f && type != T_NVFP4))
        return false;
    pthread_mutex_lock(&h->mu);
    // the columns in groups the reserved buffers hold (gpu_ink2_reserve; at least one column): a product wider than
    // the reservation's T rows (the head's vocabulary at T > 1, a keep-all forward) runs a group at a time instead of
    // growing the buffers to T of its rows. Each column is its own batch-1 product, so the grouping changes no bit.
    // (the x buffer keeps INK2_XPAD columns of padding past a group's last: the batched kernel reads them; an x buffer
    // with no room for a column past its padding counts as unreserved, as a short y buffer does: it grows to T columns)
    const size_t cx = sizeof(float) * (size_t)n_in, cy = sizeof(float) * (size_t)n_out, xcols = h->dx_cap / cx;
    int G = T;
    if (xcols > INK2_XPAD && xcols - INK2_XPAD < (size_t)G) G = (int)(xcols - INK2_XPAD);
    if (h->dy_cap >= cy && h->dy_cap / cy < (size_t)G) G = (int)(h->dy_cap / cy);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_grow(&h->dx, &h->dx_cap, cx * ((size_t)G + INK2_XPAD)) &&
              ink2_grow(&h->dy, &h->dy_cap, cy * (size_t)G);
    for (int t0 = 0; ok && t0 < T; t0 += G) {
        const int g = T - t0 < G ? T - t0 : G;
        ok = cu.MemcpyHtoD(h->dx, x + (size_t)t0 * n_in, cx * (size_t)g) == 0 &&
             ink2_mv_cols(h, type, h->t[i].rows, (uint64_t)row0 * row_bytes, n_in, n_out, g, h->dx, h->dy, scale) &&
             cu.MemcpyDtoH(y + (size_t)t0 * n_out, h->dy, cy * (size_t)g) == 0;   // the null stream: after its launches
    }
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// D2: a segmented product over nc columns (k_mvseg_*, in the batch-1 kernels' launch shapes): column j's expert
// d_ex[j], its weights at j's expert * w_es bytes into w, x at x + j * xcs, y at y + j * ycs; esc the experts' NVFP4
// factors (0: 1). grid.y at most 65535 columns a launch.
// (columns jb..nc-1 only: P1a puts the tiled experts' columns first)
static bool ink2_mvseg(gpu_ink2 *h, int type, CUdeviceptr w, int n_in, int n_out, int jb, int nc, CUdeviceptr x,
                       int xcs, CUdeviceptr y, int ycs, CUdeviceptr d_ex, uint64_t w_es, CUdeviceptr esc) {
    unsigned rpb = 4, block = 128;
    if (type == T_NVFP4 || type == T_IQ4_NL || type == T_Q5_0) { rpb = 8; block = 256; }   // a lane a block, the column staged
    else if (type == T_IQ3_XXS || type == T_IQ3_S) rpb = 8;   // IQ_LANE_MV1: 4 warps of IQ_ROWS rows
    mv_args a = { n_in, n_out, 0, 0, 1, n_in, n_out };
    // R4.48.39 stage 2, experts (1): a scaled stack of a type whose mvseg takes no factor runs its _s twin (the same
    // launch shape; its factor its trailing parameter). No twin: refused (placement keeps such a stack on the host)
    // R4.48.33: NVFP4's decode body (k_mvseg_nvfp4_w) reads each lane's block as 4-byte words, so it assumes the
    // stack's device address plus its offset, and the expert stride, are 4-aligned (cuMemAlloc's addresses are, and a
    // row is nb * 36 bytes); otherwise the launch takes the shipped byte kernel, whose bits it equals. With no shipped
    // kernel in the module it DECLINES (false, no launch), and the load never marks such a stack for the device
    // (gpu_ink2_nvfp4_words_ok, inkling2_model.c dev_mark), so it stays the host's
    const bool w4 = type != T_NVFP4 || ((w + a.w_off) % 4 == 0 && w_es % 4 == 0);
    const CUfunction f = esc && type != T_NVFP4 ? h->mvseg_s[type] : w4 ? h->mvseg[type] : h->mvseg_nvfp4_shipped;
    if (!f) return false;
    bool ok = true;
    for (int j0 = jb; ok && j0 < nc; j0 += 65535) {
        const unsigned g = (unsigned)(nc - j0 < 65535 ? nc - j0 : 65535);
        void *p[] = { &w, &x, &y, &a, &x, &d_ex, &w_es, &xcs, &ycs, &j0, &esc };
        ok = cu.LaunchKernel(f, ((unsigned)n_out + rpb - 1) / rpb, g, 1, block, 1, 1, 0, NULL, p, NULL) == 0;
    }
    return ok;
}
// D1d.3a: ink2_mvseg BOUNDED (k_mvseg_*_n): launched over nb columns from the first, the live ones [*jsd, *jed) read
// on the device (jsd 0: from column 0); the same per-column launch shape and arithmetic
static bool ink2_mvseg_n(gpu_ink2 *h, int type, CUdeviceptr w, int n_in, int n_out, int nb, CUdeviceptr x, int xcs,
                         CUdeviceptr y, int ycs, CUdeviceptr d_ex, uint64_t w_es, CUdeviceptr esc, CUdeviceptr jsd,
                         CUdeviceptr jed) {
    if ((type != T_BF16 && type != T_NVFP4) || !h->mvseg_n[type]) return false;
    const unsigned rpb = type == T_NVFP4 ? 8 : 4, block = type == T_NVFP4 ? 256 : 128;
    mv_args a = { n_in, n_out, 0, 0, 1, n_in, n_out };
    bool ok = true;
    for (int j0 = 0; ok && j0 < nb; j0 += 65535) {
        const unsigned g = (unsigned)(nb - j0 < 65535 ? nb - j0 : 65535);
        void *pn[] = { &w, &x, &y, &a, &x, &d_ex, &w_es, &xcs, &ycs, &j0, &esc, &jsd, &jed };   // NVFP4: esc
        void *pb[] = { &w, &x, &y, &a, &x, &d_ex, &w_es, &xcs, &ycs, &j0, &jsd, &jed };         // BF16: none
        ok = cu.LaunchKernel(h->mvseg_n[type], ((unsigned)n_out + rpb - 1) / rpb, g, 1, block, 1, 1, 0, NULL,
                             type == T_NVFP4 ? pn : pb, NULL) == 0;
    }
    return ok;
}
// P1b: a segmented product over ntile tiles (tile {first column, count <= 16, expert}) by k_mvsegb_nvfp4 (8 rows a
// 256-thread block, esc the experts' factors or 0); x carries INK2_XPAD columns of padding past its last. Only NVFP4
// stacks tile: a BF16 tile (P1a's k_mvsegb_bf16) measured 1.06x the per-column segmented launch and was removed.
static CUfunction ink2_segb_fn(const gpu_ink2 *h, int type) {
    return type == T_NVFP4 ? h->mvsegb_nvfp4 : NULL;
}
// R4.48.47 stage C: the SIZED body's tile kernel for a stack type (the bounded body keeps ink2_segb_fn): NVFP4 the
// re-blocked tile (P1b's without it), IQ3_XXS the in-warp IQ tile (X2); NULL: the type's columns run one at a time
static CUfunction ink2_segt_fn(const gpu_ink2 *h, int type) {
    if (type == T_NVFP4) return h->mvsegt_nvfp4 ? h->mvsegt_nvfp4 : h->mvsegb_nvfp4;
    if (type == T_IQ4_NL) return h->mvsegt_iq4_nl;   // R4.48.47.4
    return type == T_IQ3_XXS ? h->mvsegt_iq3_xxs : NULL;
}
// R4.48.39 stage 2, experts (1): the tile for a stack with or without factors. Only NVFP4's tiles take them (the
// IQ3_XXS tile's trailing parameter is a test counter), so a scaled stack of another type runs a column at a time
static CUfunction ink2_segt_fn_f(const gpu_ink2 *h, int type, bool scaled) {
    return scaled && type != T_NVFP4 ? NULL : ink2_segt_fn(h, type);
}
static bool ink2_mvsegt(gpu_ink2 *h, int type, CUdeviceptr w, int n_in, int n_out, int ntile, CUdeviceptr x, int xcs,
                        CUdeviceptr y, int ycs, CUdeviceptr d_tiles, uint64_t w_es, CUdeviceptr esc);
static bool ink2_mvsegb(gpu_ink2 *h, int type, CUdeviceptr w, int n_in, int n_out, int ntile, CUdeviceptr x, int xcs,
                        CUdeviceptr y, int ycs, CUdeviceptr d_tiles, uint64_t w_es, CUdeviceptr esc) {
    // R4.48.47 stage B: an NVFP4 stack's tiles run the re-blocked tile, whose rows are the decode body's as these are
    // (the sized body only: the bounded launches, ink2_mvsegb_n, keep k_mvsegb_nvfp4_n)
    if ((type == T_NVFP4 && h->mvsegt_nvfp4) || (type == T_IQ3_XXS && h->mvsegt_iq3_xxs) ||
        (type == T_IQ4_NL && h->mvsegt_iq4_nl))
        return ink2_mvsegt(h, type, w, n_in, n_out, ntile, x, xcs, y, ycs, d_tiles, w_es, esc);
    const unsigned rpb = 8, block = 256;
    mv_args a = { n_in, n_out, 0, 0, 1, n_in, n_out };
    bool ok = true;
    h->n_mvb++;
    for (int k0 = 0; ok && k0 < ntile; k0 += 65535) {
        const unsigned g = (unsigned)(ntile - k0 < 65535 ? ntile - k0 : 65535);
        void *p[] = { &w, &x, &y, &a, &x, &d_tiles, &w_es, &xcs, &ycs, &k0, &esc };
        ok = cu.LaunchKernel(ink2_segb_fn(h, type), ((unsigned)n_out + rpb - 1) / rpb, g, 1, block, 1, 1, 0, NULL, p, NULL) == 0;
    }
    return ok;
}
// R4.48.47 stages B and C: the re-blocked expert tiles over ntile tiles of ink2_mvsegb's table ({first column, count
// <= 16, expert}), each row they write the decode body's bit for bit (kernels.cu):
// - k_mvsegt_nvfp4: 64 rows a 128-thread block, a thread one row and 8 of the tile's columns (src/nvfp4_segt.h).
// - k_mvsegt_iq3_xxs: 32 rows a 512-thread block (16 warps of IQ_TWR rows), the house's IQ twins' body.
#define INK2_SEGT_ROWS 64
#define INK2_SEGT_IQ_ROWS 32
// R4.48.47 stage B: the column count from which the SIZED expert body tiles an NVFP4 expert. It is 2 with the
// re-blocked tile, which computes only a tile's live columns and writes the decode body's rows at any count. It is
// INK2_MVB_MIN (16) without it, because k_mvsegb_nvfp4 computes all 16 of a tile's columns. One column stays on the
// decode body's per-column launch, so a decode step (T = 1) is unchanged; the bounded body (the resident step's)
// keeps INK2_MVB_MIN
#define INK2_SEGT_MIN 2
static int ink2_tile_min(const gpu_ink2 *h) {
    return h->mvsegt_nvfp4 || h->mvsegt_iq3_xxs || h->mvsegt_iq4_nl ? INK2_SEGT_MIN : INK2_MVB_MIN;   // stage C, R4.48.47.4
}
static bool ink2_mvsegt(gpu_ink2 *h, int type, CUdeviceptr w, int n_in, int n_out, int ntile, CUdeviceptr x, int xcs,
                        CUdeviceptr y, int ycs, CUdeviceptr d_tiles, uint64_t w_es, CUdeviceptr esc) {
    const CUfunction f = type == T_NVFP4 ? h->mvsegt_nvfp4 : type == T_IQ3_XXS ? h->mvsegt_iq3_xxs
                       : type == T_IQ4_NL ? h->mvsegt_iq4_nl : NULL;
    if (!f) return false;
    const bool nvt = type == T_NVFP4 || type == T_IQ4_NL;   // R4.48.47.4: the IQ4_NL tile takes NVFP4's frame
    const unsigned rpb = nvt ? INK2_SEGT_ROWS : INK2_SEGT_IQ_ROWS, block = nvt ? 128 : 512;
    mv_args a = { n_in, n_out, 0, 0, 1, n_in, n_out };
    bool ok = true;
    h->n_mvb++;
    for (int k0 = 0; ok && k0 < ntile; k0 += 65535) {
        const unsigned g = (unsigned)(ntile - k0 < 65535 ? ntile - k0 : 65535);
        void *pn[] = { &w, &x, &y, &a, &x, &d_tiles, &w_es, &xcs, &ycs, &k0, &esc };
        void *pi[] = { &w, &x, &y, &a, &x, &d_tiles, &w_es, &xcs, &ycs, &k0, &h->test_segt_work };   // 0 but in a test
        ok = cu.LaunchKernel(f, ((unsigned)n_out + rpb - 1) / rpb, g, 1, block, 1, 1, 0, NULL,
                             nvt ? pn : pi, NULL) == 0;
    }
    return ok;
}
// D1d.3a: ink2_mvsegb BOUNDED (k_mvsegb_nvfp4_n): launched over ntb tiles (the tile bound), the live ones below *knd
static bool ink2_mvsegb_n(gpu_ink2 *h, int type, CUdeviceptr w, int n_in, int n_out, int ntb, CUdeviceptr x, int xcs,
                          CUdeviceptr y, int ycs, CUdeviceptr d_tiles, uint64_t w_es, CUdeviceptr esc, CUdeviceptr knd) {
    if (type != T_NVFP4 || !h->mvsegb_nvfp4_n) return false;
    const unsigned rpb = 8, block = 256;
    mv_args a = { n_in, n_out, 0, 0, 1, n_in, n_out };
    bool ok = true;
    for (int k0 = 0; ok && k0 < ntb; k0 += 65535) {
        const unsigned g = (unsigned)(ntb - k0 < 65535 ? ntb - k0 : 65535);
        void *p[] = { &w, &x, &y, &a, &x, &d_tiles, &w_es, &xcs, &ycs, &k0, &esc, &knd };
        ok = cu.LaunchKernel(h->mvsegb_nvfp4_n, ((unsigned)n_out + rpb - 1) / rpb, g, 1, block, 1, 1, 0, NULL, p, NULL) == 0;
    }
    return ok;
}
// D2, the fused expert body: the columns are the (expert, position) pairs expert-major (idx, off, wv as the caller
// built them); five launches whatever the experts: gather, segmented gate_up, SwiGLU, segmented down, and the weighted
// sum per position over its columns in ascending expert order (k_moe_scatter_pos). P1b: with an NVFP4 stack the
// columns are renumbered, the experts with at least ink2_tile_min columns first (their NVFP4 products as tiles of 16
// columns: k_mvsegt_nvfp4 from 2 columns since R4.48.47, k_mvsegb_nvfp4 from 16 before), then the rest (one
// segmented launch a column); within each group expert-major as before.
// Each position still adds its experts in ascending expert order (its list below), so the renumbering changes no sum.
static bool ink2_experts_launch(gpu_ink2 *h, int i13, int i2, int type13, int type2, size_t rb13, size_t rb2, int H,
                                int F, int E, int T, int nall, int ntile, int nbig, CUdeviceptr d_idx, CUdeviceptr d_ex,
                                CUdeviceptr d_po, CUdeviceptr d_pl, CUdeviceptr d_tl, CUdeviceptr esc13, CUdeviceptr esc2,
                                float gate_cap, float up_cap, CUdeviceptr dx, CUdeviceptr dout, CUdeviceptr dcnt,
                                CUdeviceptr d_ew);
// R4.48.64.22.10.1 (TEST-ONLY): the merged uploads made (h->up_merge_on): [0] attention inputs, [1] message rows, [2] the
// expert body's tables with its row
static long g_ink2_up_merges[3];
static bool ink2_experts_fused(gpu_ink2 *h, int i13, int i2, int type13, int type2, size_t rb13, size_t rb2, int H,
                               int F, int E, int T, const float *x, const int *idx, const int *off, const float *wv,
                               int nall, const float *s13, const float *s2, float gate_cap, float up_cap, float *out) {
    const bool tiled = !h->mv_ref && (ink2_segt_fn_f(h, type13, s13) || ink2_segt_fn_f(h, type2, s2));
    const int tmin = ink2_tile_min(h);
    int nbig = 0, ntile = 0;
    for (int e = 0; tiled && e < E; e++)
        if (off[e + 1] - off[e] >= tmin) { nbig += off[e + 1] - off[e]; ntile += (off[e + 1] - off[e] + 15) / 16; }
    // the call's int table: [positions nall][experts nall][per-position offsets T + 1][per-position columns nall]
    // [tiles 3 ntile]; nj: the new column of the caller's column j
    const size_t ni = 3 * (size_t)nall + (size_t)T + 1 + 3 * (size_t)ntile;
    int *tab = malloc(sizeof(int) * ni), *cur = malloc(sizeof(int) * ((size_t)T + 1));
    int *nj = malloc(sizeof(int) * ((size_t)nall + 1));
    float *wn = malloc(sizeof(float) * ((size_t)nall + 1));
    if (!tab || !cur || !nj || !wn) { free(tab); free(cur); free(nj); free(wn); return false; }
    int *t_ex = tab + nall, *t_po = tab + 2 * (size_t)nall, *t_pl = t_po + T + 1, *t_tl = t_pl + nall;
    for (int e = 0, jb = 0, js = nbig; e < E; e++) {
        const int n = off[e + 1] - off[e], big = tiled && n >= tmin;
        int *base = big ? &jb : &js;
        for (int k = 0; k < n; k++) nj[off[e] + k] = *base + k;
        *base += n;
    }
    for (int t = 0; t <= T; t++) t_po[t] = 0;
    for (int e = 0; e < E; e++)
        for (int j = off[e]; j < off[e + 1]; j++) { tab[nj[j]] = idx[j]; t_ex[nj[j]] = e; wn[nj[j]] = wv[j]; t_po[idx[j] + 1]++; }
    for (int t = 0; t < T; t++) { t_po[t + 1] += t_po[t]; cur[t] = t_po[t]; }
    for (int e = 0; e < E; e++)   // experts ascending: each position's list in ascending expert order
        for (int j = off[e]; j < off[e + 1]; j++) t_pl[cur[idx[j]]++] = nj[j];
    for (int e = 0, k = 0; tiled && e < E; e++) {   // the tiled experts' columns, 16 a tile
        const int n = off[e + 1] - off[e];
        if (n < tmin) continue;
        for (int c = 0; c < n; c += 16, k++) {
            t_tl[3 * k] = nj[off[e]] + c; t_tl[3 * k + 1] = n - c < 16 ? n - c : 16; t_tl[3 * k + 2] = e;
        }
    }
    free(cur); free(nj);
    pthread_mutex_lock(&h->mu);
    const size_t fb = sizeof(float), fi = sizeof(int);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_grow(&h->ex, &h->ex_cap, fb * (size_t)T * H) &&
              ink2_grow(&h->eo, &h->eo_cap, fb * (size_t)T * H) && ink2_grow(&h->exe, &h->exe_cap, fb * ((size_t)nall + INK2_XPAD) * H) &&
              ink2_grow(&h->eact, &h->eact_cap, fb * ((size_t)nall + INK2_XPAD) * 2 * F) &&
              ink2_grow(&h->edn, &h->edn_cap, fb * (size_t)nall * H) && ink2_grow(&h->ew, &h->ew_cap, fb * ((size_t)nall + 1)) &&
              ink2_grow(&h->esc, &h->esc_cap, fb * 2 * (size_t)E);
    // R4.48.47.3 (a3): the int table and the columns' weights in one upload, the weights right after the table in the
    // table's buffer (gpu_ink2_reserve_experts reserves 4 * (3 * (T * E + 1) + T + 1 + 3 * (T * U / 16 + E)) bytes
    // there; the largest call needs 4 * (3 * T * U + T + 1 + 3 * (T * U / 16 + E)) for the table and 4 * T * U for
    // the weights, so the reserve is 4 * (T * (3 * E - 4 * U) + 3) bytes ahead whenever 3 * E > 4 * U: Inkling's
    // E 128, U 8; the grow below is a guard, never taken); (a1): a stack's per-expert factors are on the device since
    // its load, read there only when the caller passes the very host array they were copied from (scale_src), else
    // uploaded as before (test-inkling2-cuda (sc): the copies byte for byte; (fa): another array's own values)
    const size_t tb = fi * ni, wbytes = fb * (size_t)nall;
    if (ok && tb + wbytes > h->eint_cap) ok = ink2_grow(&h->eint, &h->eint_cap, tb + wbytes);
    // R4.48.64.22.10.1: merged (the switch, T = 1, not the TEST-ONLY seam), the row x goes up in the same copy, at the
    // first 16-byte boundary after the weights, when the table's buffer holds it as reserved (never grown for it)
    const size_t TH = (size_t)T * H, xo = (tb + wbytes + 15) & ~(size_t)15;
    const bool dv = h->test_devform != 0, mrg = ok && h->up_merge_on && T == 1 && !dv && xo + fb * TH <= h->eint_cap;
    const size_t ub = mrg ? xo + fb * TH : tb + wbytes;
    unsigned char *up = ok ? calloc(ub + 1, 1) : NULL;
    if (up) { memcpy(up, tab, tb); if (nall) memcpy(up + tb, wn, wbytes); if (mrg) memcpy(up + xo, x, fb * TH); }
    ok = ok && up && cu.MemcpyHtoD(h->eint, up, ub) == 0;
    free(up);
    if (ok && mrg) __atomic_add_fetch(&g_ink2_up_merges[2], 1, __ATOMIC_RELAXED);
    const CUdeviceptr d_ew = h->eint + tb;
    const bool own13 = s13 && h->t[i13].scale && h->t[i13].n_scale == E && h->t[i13].scale_src == s13,
               own2 = s2 && h->t[i2].scale && h->t[i2].n_scale == E && h->t[i2].scale_src == s2;
    ok = ok && (!s13 || own13 || cu.MemcpyHtoD(h->esc, s13, fb * (size_t)E) == 0) &&
         (!s2 || own2 || cu.MemcpyHtoD(h->esc + fb * (size_t)E, s2, fb * (size_t)E) == 0);
    const CUdeviceptr esc13 = !s13 ? 0 : own13 ? h->t[i13].scale : h->esc;
    const CUdeviceptr esc2 = !s2 ? 0 : own2 ? h->t[i2].scale : h->esc + fb * (size_t)E;
    free(tab); free(wn);
    // x in and the accumulator zeroed: the handle's ex / eo (merged: x already in eint at xo), or (TEST-ONLY seam)
    // private scratch
    CUdeviceptr sc[2] = { 0, 0 };
    ok = ok && (dv ? ink2_scratch(&sc[0], x, TH, TH) && ink2_scratch(&sc[1], NULL, 0, TH)
                   : (mrg || cu.MemcpyHtoD(h->ex, x, fb * TH) == 0) && cu.MemsetD8(h->eo, 0, fb * TH) == 0);
    const CUdeviceptr dx = dv ? sc[0] : mrg ? h->eint + xo : h->ex, dout = dv ? sc[1] : h->eo;
    if (dv) h->n_devform[1]++;
    const CUdeviceptr d_po = h->eint + fi * 2 * (size_t)nall, d_pl = d_po + fi * ((size_t)T + 1);
    ok = ok && ink2_experts_launch(h, i13, i2, type13, type2, rb13, rb2, H, F, E, T, nall, ntile, tiled ? nbig : 0,
                                   h->eint, h->eint + fi * (size_t)nall, d_po, d_pl, d_pl + fi * (size_t)nall,
                                   esc13, esc2, gate_cap, up_cap, dx, dout, 0, d_ew) &&
         cu.MemcpyDtoH(out, dout, fb * TH) == 0;   // the null stream: after every launch above
    ink2_scratch_free(sc, 2);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// the expert body's launches over device tables (ink2_experts_fused's, or the device router's, D1b): the T positions'
// rows at dx, the accumulator dout ([T][H], zeroed by the caller), the columns' weights in h->ew; idx/ex/po/pl/tiles
// where given; nbig the tiled experts' columns (0: none tiled); the rows left in dout (D1d.2b: the caller downloads,
// or the resident step reads them there). Under h->mu, the context current, the scratch (exe, eact, edn) reserved for
// nall columns by the caller.
static bool ink2_experts_launch(gpu_ink2 *h, int i13, int i2, int type13, int type2, size_t rb13, size_t rb2, int H,
                                int F, int E, int T, int nall, int ntile, int nbig, CUdeviceptr d_idx, CUdeviceptr d_ex,
                                CUdeviceptr d_po, CUdeviceptr d_pl, CUdeviceptr d_tl, CUdeviceptr esc13, CUdeviceptr esc2,
                                float gate_cap, float up_cap, CUdeviceptr dx, CUdeviceptr dout, CUdeviceptr dcnt,
                                CUdeviceptr d_ew) {
    (void)E;
    const size_t fb = sizeof(float), fi = sizeof(int);
    bool ok = true;
    if (dcnt) {
        // D1d.3a, BOUNDED (dcnt: the device header {nall, ntile, nbig} the router's tables kernel wrote): nall here is
        // the column bound (NC), ntile the tile bound (0: no tiled launch), nbig nonzero when the tables are tiled.
        // Every launch is sized by its bound and its kernel reads the live count on the device: no host decision.
        CUdeviceptr dn = dcnt, dnt = dcnt + fi, dnb = dcnt + 2 * fi;   // (not const: launch arguments)
        const bool t13 = nbig && ink2_segb_fn(h, type13), t2 = nbig && ink2_segb_fn(h, type2);
        if (!h->f_gather_n || !h->f_swiglu_n || nall <= 0) return false;
        int nh = H, ss = H, ds = H, f2 = 2 * F, nf = F;
        for (int j0 = 0; ok && j0 < nall; j0 += 65535) {
            const unsigned g = (unsigned)(nall - j0 < 65535 ? nall - j0 : 65535);
            CUdeviceptr dst = h->exe + fb * (size_t)j0 * H, di = d_idx + fi * (size_t)j0;
            void *pg[] = { &dst, &dx, &di, &nh, &ss, &ds, &j0, &dn };
            KPARAMS_CHECK(k_ink2_gather_n, pg);
            ok = cu.LaunchKernel(h->f_gather_n, ((unsigned)H + 255) / 256, g, 1, 256, 1, 1, 0, NULL, pg, NULL) == 0;
        }
        ok = ok && (!t13 || !ntile || ink2_mvsegb_n(h, type13, h->t[i13].rows, H, 2 * F, ntile, h->exe, H, h->eact,
                                                     2 * F, d_tl, (uint64_t)2 * F * rb13, esc13, dnt));
        ok = ok && ink2_mvseg_n(h, type13, h->t[i13].rows, H, 2 * F, nall, h->exe, H, h->eact, 2 * F, d_ex,
                                (uint64_t)2 * F * rb13, esc13, t13 ? dnb : 0, dn);
        for (int j0 = 0; ok && j0 < nall; j0 += 65535) {
            const unsigned g = (unsigned)(nall - j0 < 65535 ? nall - j0 : 65535);
            CUdeviceptr act = h->eact + fb * (size_t)j0 * 2 * F;
            void *ps[] = { &act, &nf, &f2, &gate_cap, &up_cap, &j0, &dn };
            KPARAMS_CHECK(k_ink2_swiglu_n, ps);
            ok = cu.LaunchKernel(h->f_swiglu_n, ((unsigned)F + 255) / 256, g, 1, 256, 1, 1, 0, NULL, ps, NULL) == 0;
        }
        ok = ok && (!t2 || !ntile || ink2_mvsegb_n(h, type2, h->t[i2].rows, F, H, ntile, h->eact, 2 * F, h->edn, H,
                                                    d_tl, (uint64_t)H * rb2, esc2, dnt));
        ok = ok && ink2_mvseg_n(h, type2, h->t[i2].rows, F, H, nall, h->eact, 2 * F, h->edn, H, d_ex,
                                (uint64_t)H * rb2, esc2, t2 ? dnb : 0, dn);
        for (int p0 = 0; ok && p0 < T; p0 += 65535) {   // the weighted sum: per position, its lists on the device already
            const unsigned g = (unsigned)(T - p0 < 65535 ? T - p0 : 65535);
            CUdeviceptr o = dout + fb * (size_t)p0 * H, po = d_po + fi * (size_t)p0;
            void *pa[] = { &o, &h->edn, &po, &d_pl, &d_ew, &nh, &ss, &ds };
            KPARAMS_CHECK(k_moe_scatter_pos, pa);
            ok = cu.LaunchKernel(h->f_scatter_pos, ((unsigned)H + 255) / 256, g, 1, 256, 1, 1, 0, NULL, pa, NULL) == 0;
        }
        return ok;
    }
    const int jb13 = nbig && ink2_segt_fn_f(h, type13, esc13) ? nbig : 0,
              jb2 = nbig && ink2_segt_fn_f(h, type2, esc2) ? nbig : 0;
    int nh = H, ss = H, ds = H, f2 = 2 * F, nf = F;
    for (int j0 = 0; ok && j0 < nall; j0 += 65535) {   // the gather: column j = x[idx[j]]
        const unsigned g = (unsigned)(nall - j0 < 65535 ? nall - j0 : 65535);
        CUdeviceptr dst = h->exe + fb * (size_t)j0 * H, di = d_idx + fi * (size_t)j0;
        void *pg[] = { &dst, &dx, &di, &nh, &ss, &ds };
        KPARAMS_CHECK(k_moe_gather, pg);
        ok = cu.LaunchKernel(h->f_gather, ((unsigned)H + 255) / 256, g, 1, 256, 1, 1, 0, NULL, pg, NULL) == 0;
    }
    ok = ok && (!jb13 || ink2_mvsegb(h, type13, h->t[i13].rows, H, 2 * F, ntile, h->exe, H, h->eact, 2 * F, d_tl,
                                     (uint64_t)2 * F * rb13, esc13));
    ok = ok && (!nall || ink2_mvseg(h, type13, h->t[i13].rows, H, 2 * F, jb13, nall, h->exe, H, h->eact, 2 * F, d_ex,
                                    (uint64_t)2 * F * rb13, esc13));
    for (int j0 = 0; ok && j0 < nall; j0 += 65535) {
        const unsigned g = (unsigned)(nall - j0 < 65535 ? nall - j0 : 65535);
        CUdeviceptr act = h->eact + fb * (size_t)j0 * 2 * F;
        void *ps[] = { &act, &nf, &f2, &gate_cap, &up_cap };
        KPARAMS_CHECK(k_ink2_swiglu, ps);
        ok = cu.LaunchKernel(h->f_swiglu, ((unsigned)F + 255) / 256, g, 1, 256, 1, 1, 0, NULL, ps, NULL) == 0;
    }
    // down reads each column's first F values of its 2F-wide row
    ok = ok && (!jb2 || ink2_mvsegb(h, type2, h->t[i2].rows, F, H, ntile, h->eact, 2 * F, h->edn, H, d_tl,
                                    (uint64_t)H * rb2, esc2));
    ok = ok && (!nall || ink2_mvseg(h, type2, h->t[i2].rows, F, H, jb2, nall, h->eact, 2 * F, h->edn, H, d_ex,
                                    (uint64_t)H * rb2, esc2));
    for (int p0 = 0; ok && nall && p0 < T; p0 += 65535) {   // positions p0.., their offsets from d_po + p0
        const unsigned g = (unsigned)(T - p0 < 65535 ? T - p0 : 65535);
        CUdeviceptr o = dout + fb * (size_t)p0 * H, po = d_po + fi * (size_t)p0;
        void *pa[] = { &o, &h->edn, &po, &d_pl, &d_ew, &nh, &ss, &ds };
        KPARAMS_CHECK(k_moe_scatter_pos, pa);
        ok = cu.LaunchKernel(h->f_scatter_pos, ((unsigned)H + 255) / 256, g, 1, 256, 1, 1, 0, NULL, pa, NULL) == 0;
    }
    return ok;
}
void gpu_ink2_test_experts_ref(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->exp_ref = on;
    pthread_mutex_unlock(&h->mu);
}
void gpu_ink2_test_mv_ref(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->mv_ref = on;
    pthread_mutex_unlock(&h->mu);
}
long gpu_ink2_test_dense_rb(gpu_ink2 *h, int on) {
    if (!h || !h->mvdb_rb_q6k) return -1;
    pthread_mutex_lock(&h->mu);
    if (on >= 0) h->dense_rb = on != 0;
    const long n = h->n_dense_rb;
    pthread_mutex_unlock(&h->mu);
    return n;
}
// TEST-ONLY (gpu.h, D1d.3a): the device-routed expert body on its bounded launches (on) or its sized ones (off, the
// default), and the sized body's count readbacks so far
void gpu_ink2_test_bounded(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->test_bounded = on;
    pthread_mutex_unlock(&h->mu);
}
// TEST-ONLY (D1d.3a): poison the expert body's scratch: the gathered x, the activations and the down products all
// 0xFF bytes (NaN), the int tables all 1 (a stray tile reads {column 1, count 1, expert 1}), so a launch the body skips
// or cuts short, or one that reads past its live count, shows in the rows instead of reusing an earlier call's values
bool gpu_ink2_test_poison_body(gpu_ink2 *h) {
    if (!h) return false;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && (!h->exe || cu.MemsetD8(h->exe, 0xFF, h->exe_cap) == 0) &&
              (!h->eact || cu.MemsetD8(h->eact, 0xFF, h->eact_cap) == 0) && (!h->edn || cu.MemsetD8(h->edn, 0xFF, h->edn_cap) == 0);
    if (ok && h->eint && h->eint_cap) {
        const size_t n = h->eint_cap / sizeof(int);
        int *ones = malloc(sizeof(int) * n);
        for (size_t i = 0; ones && i < n; i++) ones[i] = 1;
        ok = ones && cu.MemcpyHtoD(h->eint, ones, sizeof(int) * n) == 0;
        free(ones);
    }
    pthread_mutex_unlock(&h->mu);
    return ok;
}
long gpu_ink2_test_body_readbacks(gpu_ink2 *h) {
    if (!h) return -1;
    pthread_mutex_lock(&h->mu);
    const long n = h->n_body_readback;
    pthread_mutex_unlock(&h->mu);
    return n;
}
// TEST-ONLY (gpu.h, D1d.2b): the device-form seam's level on this handle (0 off) and its calls so far
int gpu_ink2_test_devform(gpu_ink2 *h, long calls[3]) {
    if (!h) return -1;
    pthread_mutex_lock(&h->mu);
    const int lv = h->test_devform;
    if (calls) for (int k = 0; k < 3; k++) calls[k] = h->n_devform[k];
    pthread_mutex_unlock(&h->mu);
    return lv;
}
// TEST-ONLY (gpu.h): the batched dispatches so far, and the padded buffers' capacities in bytes
long gpu_ink2_test_stats(gpu_ink2 *h, size_t caps[5]) {
    if (!h) return -1;
    pthread_mutex_lock(&h->mu);
    const long n = h->n_mvb;
    if (caps) {
        caps[0] = h->dx_cap; caps[1] = h->aatt_cap; caps[2] = h->exe_cap; caps[3] = h->eact_cap; caps[4] = h->alg_cap;
    }
    pthread_mutex_unlock(&h->mu);
    return n;
}
// D1a (gpu.h): one message step on the device, ink2_message_steps_c's fast path operation for operation
// D1d.2: the message steps on device rows (dx: the n_roles x T x rows role-major, contiguous; dm the same for the
// messages; dout the same out): the norms, each role's three products, the combination; no upload, no download (the
// resident step's form; gpu_ink2_msg_steps uploads into h->mx / h->mm and downloads h->mout around it). Under h->mu,
// the context current; its scratch (mgh, md, mfa, mga) must hold n_roles x T rows already (ink2_msg_grow): a short
// one is REFUSED, never grown here (D1d.2b).
#define INK2_MSG_ROLES 3   // the message step's most roles (q, k, v; ink2_msg_call's n_roles <= 3)
static size_t ink2_msg_need(int which, size_t rows, int H, int r) {   // 0 mgh, 1 md, 2 mfa / mga
    const size_t fb = sizeof(float);
    // gh and d feed products: INK2_XPAD columns of padding past their last (the batched kernels read them)
    return which == 0 ? fb * (rows + INK2_XPAD) * 2 * (size_t)H : which == 1 ? fb * (rows + INK2_XPAD) * (size_t)r : fb * rows * H;
}
static bool ink2_msg_grow(gpu_ink2 *h, size_t rows, int H, int r) {
    return ink2_grow(&h->mgh, &h->mgh_cap, ink2_msg_need(0, rows, H, r)) && ink2_grow(&h->md, &h->md_cap, ink2_msg_need(1, rows, H, r)) &&
           ink2_grow(&h->mfa, &h->mfa_cap, ink2_msg_need(2, rows, H, r)) && ink2_grow(&h->mga, &h->mga_cap, ink2_msg_need(2, rows, H, r));
}
// R4.48.54 (gpu.h): the message step's seven buffers at a chunk of T, for its most roles (3): mx, mm, mout and the
// scratch ink2_msg_grow sizes, so a forward of at most T columns allocates none of them
bool gpu_ink2_reserve_msg(gpu_ink2 *h, int T, int H, int r) {
    if (!h || T <= 0 || H <= 0 || r <= 0 || cu.CtxSetCurrent(h->ctx) != 0) return false;
    const size_t fb = sizeof(float), rows = (size_t)INK2_MSG_ROLES * (size_t)T, n = rows * (size_t)H;
    pthread_mutex_lock(&h->mu);
    const bool ok = ink2_grow(&h->mx, &h->mx_cap, fb * n) && ink2_grow(&h->mm, &h->mm_cap, fb * n) &&
                    ink2_grow(&h->mout, &h->mout_cap, fb * n) && ink2_msg_grow(h, rows, H, r);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
static bool ink2_msg_core(gpu_ink2 *h, int n_roles, int T, int H, int r, float eps, const gpu_ink2_msg_role *roles,
                          CUdeviceptr dx, CUdeviceptr dm, CUdeviceptr dout) {
    const size_t fb = sizeof(float), rows = (size_t)n_roles * T, TH = (size_t)T * H;
    bool ok = dx && dm && dout && h->mgh_cap >= ink2_msg_need(0, rows, H, r) && h->md_cap >= ink2_msg_need(1, rows, H, r) &&
              h->mfa_cap >= ink2_msg_need(2, rows, H, r) && h->mga_cap >= ink2_msg_need(2, rows, H, r);
    int nr = (int)rows, hh = H;
    float e = eps;
    void *pn[] = { &dx, &dm, &h->mgh, &nr, &hh, &e };
    KPARAMS_CHECK(k_ink2_msg_norm, pn);
    ok = ok && cu.LaunchKernel(h->f_msgnorm, (unsigned)(2 * rows), 1, 1, INK2_NORM_THREADS, 1, 1, 0, NULL, pn, NULL) == 0;
    for (int k = 0; ok && k < n_roles; k++) {   // per role: d = wd gh, fa = wf d, ga = wg d (the products' own kernels)
        const gpu_ink2_msg_role *ro = &roles[k];
        CUdeviceptr gh = h->mgh + fb * (size_t)k * T * 2 * H, d = h->md + fb * (size_t)k * T * r;
        ok = ink2_mv_cols(h, ro->t_d, h->t[ro->i_d].rows, 0, 2 * H, r, T, gh, d, ro->s_d) &&
             ink2_mv_cols(h, ro->t_f, h->t[ro->i_f].rows, 0, r, H, T, d, h->mfa + fb * (size_t)k * TH, ro->s_f) &&
             ink2_mv_cols(h, ro->t_g, h->t[ro->i_g].rows, 0, r, H, T, d, h->mga + fb * (size_t)k * TH, ro->s_g);
    }
    int n = (int)(rows * H);
    void *pc[] = { &h->mfa, &h->mga, &dx, &dm, &dout, &n };
    KPARAMS_CHECK(k_ink2_msg_comb, pc);
    ok = ok && cu.LaunchKernel(h->f_msgcomb, (unsigned)((rows * H + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, pc, NULL) == 0;
    return ok;
}
bool gpu_ink2_msg_steps(gpu_ink2 *h, int n_roles, int T, int H, int r, float eps, const gpu_ink2_msg_role *roles,
                        const float *const *xs, const float *const *ms, size_t ms_stride, float *const *outs) {
    if (!h || !h->f_msgnorm || !h->f_msgcomb || n_roles < 1 || n_roles > 3 || T <= 0 || H <= 0 || r <= 0 || !roles ||
        !xs || !ms || !outs || ms_stride < (size_t)H)
        return false;
    for (int k = 0; k < n_roles; k++) {
        const int iv[3] = { roles[k].i_d, roles[k].i_f, roles[k].i_g }, tv[3] = { roles[k].t_d, roles[k].t_f, roles[k].t_g };
        for (int u = 0; u < 3; u++)
            if (iv[u] < 0 || iv[u] >= h->n || tv[u] < 0 || tv[u] >= KT_N || !gpu_ink2_runs(h, tv[u])) return false;
        if (!xs[k] || !ms[k] || !outs[k]) return false;
    }
    const size_t fb = sizeof(float), rows = (size_t)n_roles * T, TH = (size_t)T * H;
    // the x rows and the message rows, role-major and contiguous: one upload of each
    float *stage = malloc(fb * 2 * rows * (size_t)H);
    if (!stage) return false;
    for (int k = 0; k < n_roles; k++) {
        memcpy(stage + (size_t)k * TH, xs[k], fb * TH);
        for (int t = 0; t < T; t++)
            memcpy(stage + rows * H + (size_t)k * TH + (size_t)t * H, ms[k] + (size_t)t * ms_stride, fb * (size_t)H);
    }
    pthread_mutex_lock(&h->mu);
    const size_t n = rows * H;
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_grow(&h->mx, &h->mx_cap, fb * n) &&
              ink2_grow(&h->mm, &h->mm_cap, fb * n) && ink2_grow(&h->mout, &h->mout_cap, fb * n) &&
              ink2_msg_grow(h, rows, H, r);
    // the rows in: the handle's mx / mm, or (TEST-ONLY seam) private scratch, with private rows out
    CUdeviceptr sc[3] = { 0, 0, 0 };
    const bool dv = h->test_devform != 0;
    // R4.48.64.22.10.1: merged (the switch, T = 1, not the seam), the stage's two halves in ONE upload into mx, the
    // messages at mx + n, when mx holds both as reserved (never grown for it)
    const bool mrg = ok && h->up_merge_on && T == 1 && !dv && fb * 2 * n <= h->mx_cap;
    ok = ok && (dv ? ink2_scratch(&sc[0], stage, n, n) && ink2_scratch(&sc[1], stage + n, n, n) && ink2_scratch(&sc[2], NULL, 0, n)
                   : mrg ? cu.MemcpyHtoD(h->mx, stage, fb * 2 * n) == 0
                         : cu.MemcpyHtoD(h->mx, stage, fb * n) == 0 && cu.MemcpyHtoD(h->mm, stage + n, fb * n) == 0);
    if (ok && mrg) __atomic_add_fetch(&g_ink2_up_merges[1], 1, __ATOMIC_RELAXED);
    const CUdeviceptr dx = dv ? sc[0] : h->mx, dm = dv ? sc[1] : mrg ? h->mx + fb * n : h->mm, dout = dv ? sc[2] : h->mout;
    if (dv) h->n_devform[2]++;
    const size_t keep = h->mgh_cap;
    if (h->test_devform == 4) h->mgh_cap = 0;   // TEST-ONLY: the core sees a short scratch
    ok = ok && ink2_msg_core(h, n_roles, T, H, r, eps, roles, dx, dm, dout);
    h->mgh_cap = keep;
    ok = ok && cu.MemcpyDtoH(stage, dout, fb * n) == 0;   // the null stream: after every launch above
    ink2_scratch_free(sc, 3);
    pthread_mutex_unlock(&h->mu);
    for (int k = 0; ok && k < n_roles; k++) memcpy(outs[k], stage + (size_t)k * TH, fb * TH);
    free(stage);
    return ok;
}
bool gpu_ink2_msg_ok(const gpu_ink2 *h) { return h && h->f_msgnorm && h->f_msgcomb; }
// D1b: the router's scores and choices on the device for T positions of x (at dx; D1d.2b: an argument, no longer
// h->ex), the bias at dbr: rsc, rch, rwt, rpc, and rmg when want_mg. Under h->mu, the context current, the buffers grown.
static bool ink2_route_launch(gpu_ink2 *h, int ir, int E, int H, int K, int T, float scale, bool want_mg,
                              CUdeviceptr dx, CUdeviceptr dbr) {
    int e_ = E, h_ = H, k_ = K, t_ = T;
    float sc_ = scale;
    CUdeviceptr wr = h->t[ir].rows, lg = 0, mg = want_mg ? h->rmg : 0;
    void *ps[] = { &wr, &dx, &h->rsc, &lg, &e_, &h_, &t_ };
    KPARAMS_CHECK(k_ink2_route_scores, ps);
    void *pt[] = { &h->rsc, &dbr, &h->rch, &h->rwt, &h->rpc, &mg, &e_, &k_, &sc_, &t_ };
    KPARAMS_CHECK(k_ink2_route_topk, pt);
    // D1b.1: the scores a block of 32 experts x 8 positions, the grid 1-D (T on grid.x, the second read's F1); the
    // top-k a warp a position, 4 a block
    const unsigned long long nsb = (unsigned long long)((E + 31) / 32) * (unsigned long long)((T + 7) / 8);
    if (nsb > 0x7fffffffull) return false;
    return cu.LaunchKernel(h->f_rscores, (unsigned)nsb, 1, 1, 256, 1, 1, 0, NULL, ps, NULL) == 0 &&
           cu.LaunchKernel(h->f_rtopk, ((unsigned)T + 3) / 4, 1, 1, 128, 1, 1, 0, NULL, pt, NULL) == 0;
}
static bool ink2_route_grow(gpu_ink2 *h, int E, int T) {
    const size_t te = (size_t)T * E;
    return ink2_grow(&h->rsc, &h->rsc_cap, sizeof(float) * te) && ink2_grow(&h->rwt, &h->rwt_cap, sizeof(float) * te) &&
           ink2_grow(&h->rch, &h->rch_cap, te) && ink2_grow(&h->rpc, &h->rpc_cap, sizeof(int) * (size_t)T) &&
           ink2_grow(&h->rmg, &h->rmg_cap, sizeof(float) * (size_t)T) &&
           ink2_grow(&h->rsm, &h->rsm_cap, sizeof(int) * (3 * (size_t)E + 3)) && ink2_grow(&h->rbr, &h->rbr_cap, sizeof(float) * (size_t)E) &&
           ink2_grow(&h->rcol, &h->rcol_cap, sizeof(int) * te);   // D1b.1: the tables' column numbers
}
bool gpu_ink2_route_ok(const gpu_ink2 *h) { return h && h->f_rscores && h->f_rtopk && h->f_rtables; }
// D1d.2b: the device router, then the expert body from its choices, on device rows: the T positions' rows at dx, the
// router's bias at dbr, the NVFP4 experts' factors at d13 / d2 (0: none), the rows into dout ([T][H], zeroed here);
// the choices left in h->rch, the margins (want_mg) in h->rmg. Under h->mu, the context current. The router's and
// the body's scratch must hold T positions already (gpu_ink2_reserve_experts, or the host form's grows): a short
// one is REFUSED, never grown here (a grow frees what a buffer holds). The resident step's form; the host form
// gpu_ink2_route_experts wraps it. The counts that size the launches are still read back (D1d.3a bounds them).
static bool ink2_route_experts_core(gpu_ink2 *h, int ir, float scale, int K, int i13, int i2, int type13, int type2,
                                    size_t rb13, size_t rb2, int H, int F, int E, int T, CUdeviceptr dx, CUdeviceptr dbr,
                                    CUdeviceptr d13, CUdeviceptr d2, float gate_cap, float up_cap, bool want_mg,
                                    CUdeviceptr dout, bool bounded) {
    const size_t fb = sizeof(float), fi = sizeof(int), NC = (size_t)T * K, te = (size_t)T * E;
    const size_t ni = 3 * NC + (size_t)T + 1 + 3 * (NC / 16 + (size_t)E);
    if (!dx || !dbr || !dout || h->rsc_cap < fb * te || h->rwt_cap < fb * te || h->rch_cap < te ||
        h->rpc_cap < fi * (size_t)T || h->rmg_cap < fb * (size_t)T || h->rsm_cap < fi * (3 * (size_t)E + 3) ||
        h->rcol_cap < fi * te || h->exe_cap < fb * (NC + INK2_XPAD) * H || h->eact_cap < fb * (NC + INK2_XPAD) * 2 * F ||
        h->edn_cap < fb * NC * H || h->ew_cap < fb * (NC + 1) || h->eint_cap < fi * ni)
        return false;
    bool ok = cu.MemsetD8(dout, 0, fb * (size_t)T * H) == 0 &&
              ink2_route_launch(h, ir, E, H, K, T, scale, want_mg, dx, dbr);
    // the expert body's tables from the choices (k_ink2_route_tables, ink2_experts_fused's host loops' order)
    const int tiled = !h->mv_ref && (ink2_segt_fn_f(h, type13, d13) || ink2_segt_fn_f(h, type2, d2));   // the tables
    // R4.48.47 stage B: the sized body's threshold (ink2_tile_min); the bounded body's stays INK2_MVB_MIN, as its
    // tile bound below assumes
    int e_ = E, t_ = T, k_ = K, tl_ = tiled, mvb = bounded ? INK2_MVB_MIN : ink2_tile_min(h);
    CUdeviceptr cnt = h->rsm, offp = h->rsm + fi * (size_t)E, toff = h->rsm + fi * 2 * (size_t)E, hdr = h->rsm + fi * 3 * (size_t)E;
    void *pb[] = { &h->rch, &h->rwt, &h->rpc, &h->eint, &h->ew, &cnt, &offp, &toff, &hdr, &h->rcol, &e_, &t_, &k_, &tl_, &mvb };
    KPARAMS_CHECK(k_ink2_route_tables, pb);
    ok = ok && cu.LaunchKernel(h->f_rtables, 1, 1, 1, 256, 1, 1, 0, NULL, pb, NULL) == 0;
    const CUdeviceptr d_po = h->eint + fi * 2 * NC, d_pl = d_po + fi * ((size_t)T + 1);
    if (bounded) {
        // D1d.3a: no count back to the host. The bounds: NC columns, and the tile bound NC / 16 + E only when the
        // tables can tile (tiled, and T >= INK2_MVB_MIN: below it no expert reaches a tile's minimum, a fact of the
        // shape, not of the data)
        const int tb = tiled && T >= INK2_MVB_MIN ? (int)(NC / 16 + (size_t)E) : 0;
        return ok && ink2_experts_launch(h, i13, i2, type13, type2, rb13, rb2, H, F, E, T, (int)NC, tb, tiled,
                                         h->eint, h->eint + fi * NC, d_po, d_pl, d_pl + fi * NC, d13, d2, gate_cap,
                                         up_cap, dx, dout, hdr, h->ew);
    }
    int hd[3] = { 0, 0, 0 };
    ok = ok && cu.MemcpyDtoH(hd, hdr, sizeof hd) == 0;   // the counts that size the launches (the one sync before them)
    h->n_body_readback++;
    return ok && hd[0] >= 0 && (size_t)hd[0] <= NC &&
           ink2_experts_launch(h, i13, i2, type13, type2, rb13, rb2, H, F, E, T, hd[0], hd[1], hd[2], h->eint,
                               h->eint + fi * NC, d_po, d_pl, d_pl + fi * NC, d13, d2, gate_cap, up_cap, dx, dout, 0,
                               h->ew);
}
// D1b (gpu.h): the router on the device, then the expert body from its choices, one call
bool gpu_ink2_route_experts(gpu_ink2 *h, int ir, const float *br, float scale, int K, int i13, int i2, int type13,
                            int type2, size_t rb13, size_t rb2, int H, int F, int E, int T, const float *x,
                            const float *s13, const float *s2, float gate_cap, float up_cap, float *out,
                            unsigned char *chosen_out, float *margin_out) {
    if (!h || !gpu_ink2_route_ok(h) || !gpu_ink2_experts_ok(h) || !h->f_scatter_pos || ir < 0 || ir >= h->n ||
        i13 < 0 || i13 >= h->n || i2 < 0 || i2 >= h->n || type13 < 0 || type13 >= KT_N || type2 < 0 || type2 >= KT_N ||
        !h->mv[type13] || !h->mv[type2] || !h->mvseg[type13] || !h->mvseg[type2] || T <= 0 || H <= 0 || F <= 0 ||
        E <= 0 || K < 1 || K > E || !br || !x || !out || (s13 && !gpu_ink2_seg_scaled(h, type13)) ||
        (s2 && !gpu_ink2_seg_scaled(h, type2)))   // R4.48.39 stage 2: a scaled stack where its kernel takes factors
        return false;
    const size_t fb = sizeof(float), fi = sizeof(int), NC = (size_t)T * K, TH = (size_t)T * H;
    const size_t ni = 3 * NC + (size_t)T + 1 + 3 * (NC / 16 + (size_t)E);
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_route_grow(h, E, T) &&
              ink2_grow(&h->ex, &h->ex_cap, fb * TH) && ink2_grow(&h->eo, &h->eo_cap, fb * TH) &&
              ink2_grow(&h->exe, &h->exe_cap, fb * (NC + INK2_XPAD) * H) && ink2_grow(&h->eact, &h->eact_cap, fb * (NC + INK2_XPAD) * 2 * F) &&
              ink2_grow(&h->edn, &h->edn_cap, fb * NC * H) && ink2_grow(&h->ew, &h->ew_cap, fb * (NC + 1)) &&
              ink2_grow(&h->eint, &h->eint_cap, fi * ni) && ink2_grow(&h->esc, &h->esc_cap, fb * 2 * (size_t)E) &&
              cu.MemcpyHtoD(h->rbr, br, fb * (size_t)E) == 0 &&
              (!s13 || cu.MemcpyHtoD(h->esc, s13, fb * (size_t)E) == 0) &&
              (!s2 || cu.MemcpyHtoD(h->esc + fb * (size_t)E, s2, fb * (size_t)E) == 0);
    // x in: the handle's ex, or (TEST-ONLY seam) private scratch, with private rows out
    CUdeviceptr sc[2] = { 0, 0 };
    const bool dv = h->test_devform != 0;
    ok = ok && (dv ? ink2_scratch(&sc[0], x, TH, TH) && ink2_scratch(&sc[1], NULL, 0, TH)
                   : cu.MemcpyHtoD(h->ex, x, fb * TH) == 0);
    const CUdeviceptr dx = dv ? sc[0] : h->ex, dout = dv ? sc[1] : h->eo;
    if (dv) h->n_devform[1]++;
    const size_t keep = h->exe_cap;
    if (h->test_devform == 3) h->exe_cap = 0;   // TEST-ONLY: the core sees a short scratch
    ok = ok && ink2_route_experts_core(h, ir, scale, K, i13, i2, type13, type2, rb13, rb2, H, F, E, T, dx, h->rbr,
                                       s13 ? h->esc : 0, s2 ? h->esc + fb * (size_t)E : 0, gate_cap, up_cap,
                                       margin_out != NULL, dout, h->test_bounded != 0);
    h->exe_cap = keep;
    ok = ok && cu.MemcpyDtoH(out, dout, fb * TH) == 0 &&   // the null stream: after every launch above
         (!chosen_out || cu.MemcpyDtoH(chosen_out, h->rch, (size_t)T * E) == 0) &&
         (!margin_out || cu.MemcpyDtoH(margin_out, h->rmg, fb * (size_t)T) == 0);
    ink2_scratch_free(sc, 2);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// TEST-ONLY (D1b): the device router alone on T positions of x: its scores, choices and weights downloaded
bool gpu_ink2_test_route(gpu_ink2 *h, int ir, const float *br, float scale, int K, int E, int H, int T, const float *x,
                         float *sc, unsigned char *chosen, float *wt) {
    if (!h || !gpu_ink2_route_ok(h) || ir < 0 || ir >= h->n || T <= 0 || E <= 0 || H <= 0 || K < 1 || K > E || !br || !x ||
        !sc || !chosen || !wt)
        return false;
    const size_t fb = sizeof(float), te = (size_t)T * E;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_route_grow(h, E, T) && ink2_grow(&h->ex, &h->ex_cap, fb * (size_t)T * H) &&
              cu.MemcpyHtoD(h->ex, x, fb * (size_t)T * H) == 0 && cu.MemcpyHtoD(h->rbr, br, fb * (size_t)E) == 0 &&
              ink2_route_launch(h, ir, E, H, K, T, scale, false, h->ex, h->rbr) && cu.MemcpyDtoH(sc, h->rsc, fb * te) == 0 &&
              cu.MemcpyDtoH(chosen, h->rch, te) == 0 && cu.MemcpyDtoH(wt, h->rwt, fb * te) == 0;
    pthread_mutex_unlock(&h->mu);
    return ok;
}
bool gpu_ink2_test_pexpf(gpu_ink2 *h, const float *x, float *y, int n) {
    if (!h || !h->f_pexpf || n <= 0 || !x || !y) return false;
    const size_t fb = sizeof(float);
    CUdeviceptr dx = 0, dy = 0;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && cu.MemAlloc(&dx, fb * (size_t)n) == 0 && cu.MemAlloc(&dy, fb * (size_t)n) == 0 &&
              cu.MemcpyHtoD(dx, x, fb * (size_t)n) == 0;
    void *p[] = { &dx, &dy, &n };
    KPARAMS_CHECK(k_ink2_test_pexpf, p);
    ok = ok && cu.LaunchKernel(h->f_pexpf, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, p, NULL) == 0 &&
         cu.MemcpyDtoH(y, dy, fb * (size_t)n) == 0;
    if (dx) cu.MemFree(dx);
    if (dy) cu.MemFree(dy);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// ---- D1d.1 TEST-ONLY entries (gpu.h): each of the step's ops on host arrays, the device's bits back ----
// a device copy of n floats of src (src NULL: zeroed); 0 on failure
static CUdeviceptr d1d_put(const float *src, size_t n) {
    CUdeviceptr d = 0;
    if (cu.MemAlloc(&d, sizeof(float) * (n ? n : 1)) != 0) return 0;
    if ((src ? cu.MemcpyHtoD(d, src, sizeof(float) * n) : cu.MemsetD8(d, 0, sizeof(float) * n)) != 0) { cu.MemFree(d); return 0; }
    return d;
}
bool gpu_ink2_test_rms_rows(gpu_ink2 *h, const float *x, const float *wt, float *y, int n_rows, int H, float eps) {
    if (!h || !h->f_rms || n_rows <= 0 || H <= 0 || !x || !y) return false;
    const size_t n = (size_t)n_rows * H;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    CUdeviceptr dx = ok ? d1d_put(x, n) : 0, dw = ok && wt ? d1d_put(wt, (size_t)H) : 0, dy = ok ? d1d_put(NULL, n) : 0;
    ok = ok && dx && dy && (!wt || dw);
    void *p[] = { &dx, &dw, &dy, &n_rows, &H, &eps };
    KPARAMS_CHECK(k_ink2_rms_rows, p);
    ok = ok && cu.LaunchKernel(h->f_rms, (unsigned)n_rows, 1, 1, INK2_NORM_THREADS, 1, 1, 0, NULL, p, NULL) == 0 &&
         cu.MemcpyDtoH(y, dy, sizeof(float) * n) == 0;
    if (dx) cu.MemFree(dx);
    if (dw) cu.MemFree(dw);
    if (dy) cu.MemFree(dy);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// TEST-ONLY (R4.48.47 stages B and C): one segmented product of an NVFP4 or IQ3_XXS stack two ways on the same inputs.
// w: E experts of n_out rows (n_in / 64 * 36 bytes a row for NVFP4, n_in / 256 * 98 for IQ3_XXS), expert-major; cnt[e]
// expert e's columns, the columns expert-major in x [ncol][n_in] (ncol their sum); esc the experts' factors (NVFP4
// only) or NULL. y_tile: each expert's columns in tiles of 16 through the expert tile (ink2_mvsegt); y_ref: one launch
// a column through the decode body (k_mvseg_nvfp4 / k_mvseg_iq3_xxs, ink2_mvseg). Both [ncol][n_out]. *tile_cols
// (given): the columns the IQ3_XXS tile reports it computed, over all its tiles (X2: only the live ones; -1 for
// NVFP4). false when the tile kernel is not in the module, or a call fails.
// TEST-ONLY (R4.48.33): one NVFP4 segmented product through the route's decode body (y_route) and through the shipped
// k_mvseg_nvfp4 (y_shipped), on the same inputs, both one launch a column (gpu_ink2_test_segt's reference side). false
// when the shipped kernel is not in the module or a call fails.
bool gpu_ink2_test_seg_vs_shipped(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                  const int *cnt, const float *x, float *y_route, float *y_shipped) {
    if (!h || !h->mvseg_nvfp4_shipped || !h->mvseg[T_NVFP4] || !cnt || E <= 0 || n_out <= 0) return false;
    long ncol = 0;
    for (int e = 0; e < E; e++) ncol += cnt[e];
    float *yt = malloc(sizeof(float) * (size_t)(ncol > 0 ? ncol : 1) * (size_t)n_out);
    if (!yt) return false;
    bool ok = gpu_ink2_test_segt(h, T_NVFP4, w, n_in, n_out, E, esc, cnt, x, yt, y_route, NULL);
    const CUfunction route = h->mvseg[T_NVFP4];
    h->mvseg[T_NVFP4] = h->mvseg_nvfp4_shipped;
    ok = ok && gpu_ink2_test_segt(h, T_NVFP4, w, n_in, n_out, E, esc, cnt, x, yt, y_shipped, NULL);
    h->mvseg[T_NVFP4] = route;
    free(yt);
    return ok;
}
// TEST-ONLY (R4.48.33): one NVFP4 segmented product with the stack's device address off a 4-byte boundary by off
// bytes (1 to 3), through the route's launch (y_route) and through the shipped k_mvseg_nvfp4 at the same address
// (y_shipped). false when the shipped kernel is not in the module or a call fails (a word read off its boundary fails).
bool gpu_ink2_test_seg_misaligned(gpu_ink2 *h, const void *w, int n_in, int n_out, int E, const float *esc,
                                  const int *cnt, const float *x, int off, float *y_route, float *y_shipped) {
    if (!h || !h->mvseg_nvfp4_shipped || !h->mvseg[T_NVFP4] || !w || !cnt || !x || !y_route || !y_shipped || off < 1 ||
        off > 3 || n_in <= 0 || n_in % 64 || n_out <= 0 || E <= 0)
        return false;
    int ncol = 0;
    for (int e = 0; e < E; e++) { if (cnt[e] < 0) return false; ncol += cnt[e]; }
    if (ncol <= 0) return false;
    const size_t rb = (size_t)n_in / 64 * 36, wn = (size_t)E * n_out * rb, fb = sizeof(float), fi = sizeof(int);
    const size_t xn = ((size_t)ncol + INK2_XPAD) * n_in, yn = (size_t)ncol * n_out;
    int *ex = malloc(fi * (size_t)ncol);
    if (!ex) return false;
    for (int e = 0, j = 0; e < E; e++) for (int c = 0; c < cnt[e]; c++) ex[j++] = e;
    CUdeviceptr dw = 0, dx = 0, dy = 0, dex = 0, desc = 0;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && cu.MemAlloc(&dw, wn + 4) == 0 && cu.MemcpyHtoD(dw + (CUdeviceptr)off, w, wn) == 0 &&
              cu.MemAlloc(&dx, fb * xn) == 0 && cu.MemsetD8(dx, 0, fb * xn) == 0 &&
              cu.MemcpyHtoD(dx, x, fb * (size_t)ncol * n_in) == 0 && cu.MemAlloc(&dy, fb * yn) == 0 &&
              cu.MemAlloc(&dex, fi * (size_t)ncol) == 0 && cu.MemcpyHtoD(dex, ex, fi * (size_t)ncol) == 0 &&
              (!esc || (cu.MemAlloc(&desc, fb * (size_t)E) == 0 && cu.MemcpyHtoD(desc, esc, fb * (size_t)E) == 0));
    const uint64_t w_es = (uint64_t)n_out * rb;
    ok = ok && ink2_mvseg(h, T_NVFP4, dw + (CUdeviceptr)off, n_in, n_out, 0, ncol, dx, n_in, dy, n_out, dex, w_es, desc) &&
         cu.MemcpyDtoH(y_route, dy, fb * yn) == 0;
    const CUfunction route = h->mvseg[T_NVFP4];
    h->mvseg[T_NVFP4] = h->mvseg_nvfp4_shipped;
    ok = ok && ink2_mvseg(h, T_NVFP4, dw + (CUdeviceptr)off, n_in, n_out, 0, ncol, dx, n_in, dy, n_out, dex, w_es, desc) &&
         cu.MemcpyDtoH(y_shipped, dy, fb * yn) == 0;
    h->mvseg[T_NVFP4] = route;
    CUdeviceptr all[] = { dw, dx, dy, dex, desc };
    for (size_t k = 0; k < sizeof all / sizeof *all; k++) if (all[k]) cu.MemFree(all[k]);
    pthread_mutex_unlock(&h->mu);
    free(ex);
    return ok;
}
// TEST-ONLY (R4.48.47.4): whether the sized expert body tiles a stack of this type, with or without per-expert factors
// R4.48.47.4 (gpu.h): whether device tensor i's rows start at an even address. Every device read of an IQ4_NL block
// (the decode body's, the tile's, the dense product's) takes the block's f16 scale as one 2-byte load, so an IQ4_NL
// tensor is only read on the device from an even address (cuMemAlloc's are; its rows and expert stride are multiples
// of the 18-byte block, so even too)
// R4.48.33 (gpu.h): whether NVFP4 device tensor i's decode body can read it: its rows 4-aligned for the word body, or
// the shipped byte kernel in the module for any address
bool gpu_ink2_nvfp4_words_ok(const gpu_ink2 *h, int i) {
    return h && i >= 0 && i < h->n && h->t[i].rows && (h->mvseg_nvfp4_shipped || h->t[i].rows % 4 == 0);
}
bool gpu_ink2_even(const gpu_ink2 *h, int i) {
    return h && i >= 0 && i < h->n && h->t[i].rows && h->t[i].rows % 2 == 0;   // a released tensor (0) is not
}
// R4.48.47.4 (gpu.h): device tensor i's memory released at load (an IQ4_NL tensor at an odd address, which no kernel
// may read): its index stays, holding nothing
void gpu_ink2_release_view(gpu_ink2 *h, int i) {
    if (!h || i < 0 || i >= h->n || !h->t[i].rows || cu.CtxSetCurrent(h->ctx) != 0) return;
    cu.MemFree(h->t[i].alloc ? h->t[i].alloc : h->t[i].rows);
    if (h->t[i].scale) cu.MemFree(h->t[i].scale);
    h->t[i].rows = h->t[i].alloc = h->t[i].scale = 0;
    h->t[i].bytes = 0;
}
// TEST-ONLY (R4.48.47.4): the next puts' rows off bytes past their allocation's start (0: at it)
void gpu_ink2_test_put_offset(gpu_ink2 *h, int off) { if (h) h->test_put_off = off; }
// R4.48.71 (gpu.h): the contraction check is the Metal library's; CUDA's kernels are built without fast math
bool gpu_ink2_test_contract(gpu_ink2 *h, bool control, const float *a, const float *b, const float *c, const float *d,
                            float *y0, float *y1, float *y2, int n) {
    (void)h; (void)control; (void)a; (void)b; (void)c; (void)d; (void)y0; (void)y1; (void)y2; (void)n;
    return false;
}
bool gpu_ink2_test_tiles(const gpu_ink2 *h, int type, bool scaled) {
    return h && type >= 0 && type < KT_N && ink2_segt_fn_f(h, type, scaled) != NULL;
}
bool gpu_ink2_test_segt(gpu_ink2 *h, int type, const void *w, int n_in, int n_out, int E, const float *esc,
                        const int *cnt, const float *x, float *y_tile, float *y_ref, long *tile_cols) {
    const int bk = type == T_NVFP4 ? 64 : type == T_IQ4_NL ? 32 : 256;
    const CUfunction tf = !h ? NULL : ink2_segt_fn_f(h, type, esc != NULL);   // R4.48.47.4: the sized body's tile
    if (!tf || !h->mvseg[type] || (esc && type != T_NVFP4) || n_in <= 0 || n_in % bk || n_out <= 0 || E <= 0 || !w ||
        !cnt || !x || !y_tile || !y_ref)
        return false;
    int ncol = 0, ntile = 0;
    for (int e = 0; e < E; e++) {
        if (cnt[e] < 0) return false;
        ncol += cnt[e];
        ntile += (cnt[e] + 15) / 16;
    }
    if (ncol <= 0) return false;
    const size_t rb = (size_t)n_in / (size_t)bk * (type == T_NVFP4 ? 36 : type == T_IQ4_NL ? 18 : 98), wn = (size_t)E * n_out * rb;
    const size_t fb = sizeof(float), fi = sizeof(int);
    int *ex = malloc(fi * (size_t)ncol), *tl = malloc(fi * 3 * (size_t)ntile);
    if (!ex || !tl) { free(ex); free(tl); return false; }
    for (int e = 0, j = 0, k = 0; e < E; e++) {
        for (int c = 0; c < cnt[e]; c += 16, k++) {
            tl[3 * k] = j + c; tl[3 * k + 1] = cnt[e] - c < 16 ? cnt[e] - c : 16; tl[3 * k + 2] = e;
        }
        for (int c = 0; c < cnt[e]; c++) ex[j + c] = e;
        j += cnt[e];
    }
    const size_t xn = ((size_t)ncol + INK2_XPAD) * n_in, yn = (size_t)ncol * n_out;
    const uint64_t w_es = (uint64_t)n_out * rb;
    CUdeviceptr dw = 0, dx = 0, dyt = 0, dyr = 0, dex = 0, dtl = 0, desc = 0, dwk = 0;
    int wk = 0;
    if (tile_cols) *tile_cols = -1;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && cu.MemAlloc(&dw, wn) == 0 && cu.MemcpyHtoD(dw, w, wn) == 0 &&
              cu.MemAlloc(&dx, fb * xn) == 0 && cu.MemsetD8(dx, 0, fb * xn) == 0 &&
              cu.MemcpyHtoD(dx, x, fb * (size_t)ncol * n_in) == 0 && cu.MemAlloc(&dyt, fb * yn) == 0 &&
              cu.MemAlloc(&dyr, fb * yn) == 0 && cu.MemAlloc(&dex, fi * (size_t)ncol) == 0 &&
              cu.MemcpyHtoD(dex, ex, fi * (size_t)ncol) == 0 && cu.MemAlloc(&dtl, fi * 3 * (size_t)ntile) == 0 &&
              cu.MemcpyHtoD(dtl, tl, fi * 3 * (size_t)ntile) == 0 &&
              (!esc || (cu.MemAlloc(&desc, fb * (size_t)E) == 0 && cu.MemcpyHtoD(desc, esc, fb * (size_t)E) == 0));
    const bool counted = ok && type == T_IQ3_XXS && tile_cols && cu.MemAlloc(&dwk, fi) == 0 &&
                         cu.MemsetD8(dwk, 0, fi) == 0;
    if (counted) h->test_segt_work = dwk;
    ok = ok && ink2_mvsegt(h, type, dw, n_in, n_out, ntile, dx, n_in, dyt, n_out, dtl, w_es, desc);
    h->test_segt_work = 0;
    ok = ok && ink2_mvseg(h, type, dw, n_in, n_out, 0, ncol, dx, n_in, dyr, n_out, dex, w_es, desc) &&
         cu.MemcpyDtoH(y_tile, dyt, fb * yn) == 0 && cu.MemcpyDtoH(y_ref, dyr, fb * yn) == 0 &&
         (!counted || cu.MemcpyDtoH(&wk, dwk, fi) == 0);
    if (ok && counted) *tile_cols = wk;
    const CUdeviceptr all[] = { dw, dx, dyt, dyr, dex, dtl, desc, dwk };
    for (size_t i = 0; i < sizeof all / sizeof *all; i++)
        if (all[i]) cu.MemFree(all[i]);
    pthread_mutex_unlock(&h->mu);
    free(ex);
    free(tl);
    return ok;
}
// the depth attention as the host's block read / message input does it: the T positions' states [T][n_kv][H] normed
// (unweighted, eps 1e-6), then the nq queries; out [nq][T][H] (ois T H, ots H) or [T][nq][H] (ois H, ots nq H)
bool gpu_ink2_test_depth_attn(gpu_ink2 *h, const float *q, int nq, const float *states, int n_kv, int H, int T,
                              float scale, float *out, int ois, int ots) {
    if (!h || !h->f_rms || !h->f_dattn || nq <= 0 || n_kv <= 0 || H <= 0 || T <= 0 || !q || !states || !out) return false;
    const size_t ns = (size_t)T * n_kv * H, no = (size_t)nq * T * H;
    int rows = T * n_kv;
    float eps = 1e-6f;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    CUdeviceptr dq = ok ? d1d_put(q, (size_t)nq * H) : 0, ds = ok ? d1d_put(states, ns) : 0, dn = ok ? d1d_put(NULL, ns) : 0,
                dout = ok ? d1d_put(NULL, no) : 0, nul = 0;
    ok = ok && dq && ds && dn && dout;
    void *pr[] = { &ds, &nul, &dn, &rows, &H, &eps };
    KPARAMS_CHECK(k_ink2_rms_rows, pr);
    void *pa[] = { &dq, &dn, &dout, &nq, &n_kv, &H, &scale, &ois, &ots };
    KPARAMS_CHECK(k_ink2_depth_attn, pa);
    ok = ok && cu.LaunchKernel(h->f_rms, (unsigned)rows, 1, 1, INK2_NORM_THREADS, 1, 1, 0, NULL, pr, NULL) == 0 &&
         cu.LaunchKernel(h->f_dattn, (unsigned)nq, (unsigned)T, 1, 256, 1, 1, (unsigned)(sizeof(float) * (size_t)n_kv),
                         NULL, pa, NULL) == 0 &&
         cu.MemcpyDtoH(out, dout, sizeof(float) * no) == 0;
    CUdeviceptr fr[4] = { dq, ds, dn, dout };
    for (int k = 0; k < 4; k++) if (fr[k]) cu.MemFree(fr[k]);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// the short convolution with its history, then the history store: hist [(K - 1)][C] in and out (NULL: no history)
bool gpu_ink2_test_short_conv(gpu_ink2 *h, const float *cw, int C, int K, int T, const float *lin, float *out, int p0,
                              float *hist, float div) {
    if (!h || !h->f_sconv || !h->f_cstore || C <= 0 || K < 1 || T <= 0 || !cw || !lin || !out) return false;
    const size_t nh = (size_t)(K > 1 ? K - 1 : 1) * C;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    CUdeviceptr dw = ok ? d1d_put(cw, (size_t)C * K) : 0, dl = ok ? d1d_put(lin, (size_t)T * C) : 0,
                dout = ok ? d1d_put(NULL, (size_t)T * C) : 0, dh = ok && hist ? d1d_put(hist, nh) : 0;
    ok = ok && dw && dl && dout && (!hist || dh);
    void *ps[] = { &dw, &dl, &dout, &dh, &C, &K, &T, &p0, &div };
    KPARAMS_CHECK(k_ink2_short_conv, ps);
    ok = ok && cu.LaunchKernel(h->f_sconv, (unsigned)((C + 127) / 128), (unsigned)T, 1, 128, 1, 1, 0, NULL, ps, NULL) == 0;
    if (ok && hist && K > 1) {
        const int ns = T < K - 1 ? T : K - 1;
        void *pt[] = { &dh, &dl, &C, &K, &T, &p0 };
        KPARAMS_CHECK(k_ink2_conv_store, pt);
        ok = cu.LaunchKernel(h->f_cstore, (unsigned)((C + 127) / 128), (unsigned)ns, 1, 128, 1, 1, 0, NULL, pt, NULL) == 0 &&
             cu.MemcpyDtoH(hist, dh, sizeof(float) * nh) == 0;
    }
    ok = ok && cu.MemcpyDtoH(out, dout, sizeof(float) * (size_t)T * C) == 0;
    CUdeviceptr fr[4] = { dw, dl, dout, dh };
    for (int k = 0; k < 4; k++) if (fr[k]) cu.MemFree(fr[k]);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// the residual add (a + b into out) and the softcap in place, over n values
bool gpu_ink2_test_add_softcap(gpu_ink2 *h, const float *a, const float *b, float *sum, float *v, int n, float cap) {
    if (!h || !h->f_add || !h->f_softcap || n <= 0 || !a || !b || !sum || !v) return false;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    CUdeviceptr da = ok ? d1d_put(a, (size_t)n) : 0, db = ok ? d1d_put(b, (size_t)n) : 0, ds = ok ? d1d_put(NULL, (size_t)n) : 0,
                dv = ok ? d1d_put(v, (size_t)n) : 0;
    ok = ok && da && db && ds && dv;
    void *pa[] = { &da, &db, &ds, &n }, *pc[] = { &dv, &n, &cap };
    KPARAMS_CHECK(k_ink2_softcap, pc);
    KPARAMS_CHECK(k_ink2_add, pa);
    ok = ok && cu.LaunchKernel(h->f_add, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, pa, NULL) == 0 &&
         cu.LaunchKernel(h->f_softcap, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, pc, NULL) == 0 &&
         cu.MemcpyDtoH(sum, ds, sizeof(float) * (size_t)n) == 0 && cu.MemcpyDtoH(v, dv, sizeof(float) * (size_t)n) == 0;
    CUdeviceptr fr[4] = { da, db, ds, dv };
    for (int k = 0; k < 4; k++) if (fr[k]) cu.MemFree(fr[k]);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
bool gpu_ink2_test_ptanh(gpu_ink2 *h, const float *x, float *y, int n) {
    if (!h || !h->f_ptanh || n <= 0 || !x || !y) return false;
    const size_t fb = sizeof(float);
    CUdeviceptr dx = 0, dy = 0;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && cu.MemAlloc(&dx, fb * (size_t)n) == 0 && cu.MemAlloc(&dy, fb * (size_t)n) == 0 &&
              cu.MemcpyHtoD(dx, x, fb * (size_t)n) == 0;
    void *p[] = { &dx, &dy, &n };
    KPARAMS_CHECK(k_ink2_test_ptanh, p);
    ok = ok && cu.LaunchKernel(h->f_ptanh, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, p, NULL) == 0 &&
         cu.MemcpyDtoH(y, dy, fb * (size_t)n) == 0;
    if (dx) cu.MemFree(dx);
    if (dy) cu.MemFree(dy);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// TEST-ONLY (R4.48.9.2, gpu.h): the expert body's SwiGLU in place over cols columns of act ([cols][2F]: the gates,
// then the ups), through k_ink2_swiglu (bounded 0) or the fused body's k_ink2_swiglu_n (1, every column live), the
// launches gpu_ink2_experts makes
bool gpu_ink2_test_swiglu(gpu_ink2 *h, float *act, int F, int cols, float gate_cap, float up_cap, int bounded) {
    CUfunction f = !h ? NULL : bounded ? h->f_swiglu_n : h->f_swiglu;
    if (!f || F <= 0 || cols <= 0 || cols > 65535 || !act) return false;
    const size_t bytes = sizeof(float) * (size_t)cols * 2 * (size_t)F;
    int cs = 2 * F, j0 = 0;
    CUdeviceptr da = 0, djed = 0;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && cu.MemAlloc(&da, bytes) == 0 && cu.MemcpyHtoD(da, act, bytes) == 0 &&
              (!bounded || (cu.MemAlloc(&djed, sizeof(int)) == 0 && cu.MemcpyHtoD(djed, &cols, sizeof(int)) == 0));
    void *p[] = { &da, &F, &cs, &gate_cap, &up_cap, &j0, &djed };
    ok = ok && cu.LaunchKernel(f, (unsigned)((F + 255) / 256), (unsigned)cols, 1, 256, 1, 1, 0, NULL, p, NULL) == 0 &&
         cu.MemcpyDtoH(act, da, bytes) == 0;
    if (da) cu.MemFree(da);
    if (djed) cu.MemFree(djed);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// G2b step 1 (gpu.h): the expert body of one application, the router's choice given. Per used expert in ascending
// index, as ink2_experts_fast: its positions gathered (k_moe_gather), gate_up a column at a time, Inkling's SwiGLU,
// down a column at a time, out[position] += weight * down (k_moe_scatter_add, one launch per expert on the null
// stream, so a position's sum runs in ascending expert index and no two launches write at once).
bool gpu_ink2_experts(gpu_ink2 *h, int i13, int i2, int type13, int type2, size_t rb13, size_t rb2, int H, int F,
                      int E, int T, const float *x, const unsigned char *chosen, const float *wt, const float *s13,
                      const float *s2, float gate_cap, float up_cap, float *out) {
    if (!h || !h->f_gather || !h->f_scatter || !h->f_swiglu || i13 < 0 || i13 >= h->n || i2 < 0 || i2 >= h->n ||
        type13 < 0 || type13 >= KT_N || type2 < 0 || type2 >= KT_N || !h->mv[type13] || !h->mv[type2] || T <= 0 ||
        H <= 0 || F <= 0 || E <= 0 || !x || !chosen || !wt || !out ||
        ((s13 && !gpu_ink2_seg_scaled(h, type13)) || (s2 && !gpu_ink2_seg_scaled(h, type2))))   // R4.48.39 stage 2
        return false;
    // the experts' position lists and weights, concatenated in ascending expert order: one upload for the call
    int *idx = malloc(sizeof(int) * (size_t)T * (size_t)E), *off = malloc(sizeof(int) * ((size_t)E + 1));
    float *wv = malloc(sizeof(float) * (size_t)T * (size_t)E);
    int nall = 0;
    for (int e = 0; idx && off && wv && e < E; e++) {
        off[e] = nall;
        for (int t = 0; t < T; t++)
            if (chosen[(size_t)t * E + e]) { idx[nall] = t; wv[nall] = wt[(size_t)t * E + e]; nall++; }
    }
    if (!idx || !off || !wv) { free(idx); free(off); free(wv); return false; }
    off[E] = nall;
    // TEST-ONLY (RUNNER_INKLING2_CUDA_TEST_DUP_IDX=1): the first list with two positions repeats its first, so the
    // check below is seen to refuse
    const char *dup = getenv("RUNNER_INKLING2_CUDA_TEST_DUP_IDX");
    for (int e = 0; dup && !strcmp(dup, "1") && e < E; e++)
        if (off[e + 1] - off[e] >= 2) { idx[off[e] + 1] = idx[off[e]]; break; }
    // k_moe_scatter_add is a plain += with no atomics: it is right only if ONE launch's positions are all different
    // (two of its columns on one position would race). Hence one launch PER EXPERT, in ascending expert index on the
    // null stream, each list from one ascending scan of the positions. Checked, not assumed: every launch's list is
    // strictly ascending (so unique), or the call refuses.
    for (int e = 0; e < E; e++)
        for (int j = off[e] + 1; j < off[e + 1]; j++)
            if (idx[j] <= idx[j - 1]) { free(idx); free(off); free(wv); return false; }
    if (!h->exp_ref && h->mvseg[type13] && h->mvseg[type2] && h->f_scatter_pos) {
        const bool ok = ink2_experts_fused(h, i13, i2, type13, type2, rb13, rb2, H, F, E, T, x, idx, off, wv, nall, s13,
                                           s2, gate_cap, up_cap, out);
        free(idx); free(off); free(wv);
        return ok;
    }
    // the former per-expert launches: TEST-ONLY since D2 (gpu_ink2_test_experts_ref), the reference the fused body
    // must equal byte for byte
    pthread_mutex_lock(&h->mu);
    const size_t fb = sizeof(float);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_grow(&h->ex, &h->ex_cap, fb * (size_t)T * H) &&
              ink2_grow(&h->eo, &h->eo_cap, fb * (size_t)T * H) && ink2_grow(&h->exe, &h->exe_cap, fb * ((size_t)T + INK2_XPAD) * H) &&
              ink2_grow(&h->eact, &h->eact_cap, fb * ((size_t)T + INK2_XPAD) * 2 * F) && ink2_grow(&h->edn, &h->edn_cap, fb * (size_t)T * H) &&
              ink2_grow(&h->eidx, &h->eidx_cap, sizeof(int) * ((size_t)nall + 1)) &&
              ink2_grow(&h->ew, &h->ew_cap, fb * ((size_t)nall + 1)) &&
              cu.MemcpyHtoD(h->ex, x, fb * (size_t)T * H) == 0 && cu.MemsetD8(h->eo, 0, fb * (size_t)T * H) == 0 &&
              (!nall || (cu.MemcpyHtoD(h->eidx, idx, sizeof(int) * (size_t)nall) == 0 &&
                         cu.MemcpyHtoD(h->ew, wv, fb * (size_t)nall) == 0));
    for (int e = 0; ok && e < E; e++) {
        const int n = off[e + 1] - off[e];
        if (!n) continue;
        CUdeviceptr di = h->eidx + sizeof(int) * (size_t)off[e], dw = h->ew + fb * (size_t)off[e];
        int nh = H, ss = H, ds = H, f2 = 2 * F, nf = F;
        void *pg[] = { &h->exe, &h->ex, &di, &nh, &ss, &ds };
        KPARAMS_CHECK(k_moe_gather, pg);
        ok = cu.LaunchKernel(h->f_gather, ((unsigned)H + 255) / 256, (unsigned)n, 1, 256, 1, 1, 0, NULL, pg, NULL) == 0;
        ok = ok && ink2_mv_cols_xs2(h, type13, h->t[i13].rows, (uint64_t)e * 2 * F * rb13, H, 2 * F, n, h->exe, H,
                                    h->eact, s13 ? s13[e] : 1.0f, false);
        void *ps[] = { &h->eact, &nf, &f2, &gate_cap, &up_cap };
        KPARAMS_CHECK(k_ink2_swiglu, ps);
        ok = ok && cu.LaunchKernel(h->f_swiglu, ((unsigned)F + 255) / 256, (unsigned)n, 1, 256, 1, 1, 0, NULL, ps, NULL) == 0;
        // down reads each column's first F values of its 2F-wide row (its x stride is 2F)
        ok = ok && ink2_mv_cols_xs2(h, type2, h->t[i2].rows, (uint64_t)e * H * rb2, F, H, n, h->eact, 2 * F, h->edn,
                                    s2 ? s2[e] : 1.0f, false);
        void *pa[] = { &h->eo, &h->edn, &di, &dw, &nh, &ss, &ds };
        KPARAMS_CHECK(k_moe_scatter_add, pa);
        ok = ok && cu.LaunchKernel(h->f_scatter, ((unsigned)H + 255) / 256, (unsigned)n, 1, 256, 1, 1, 0, NULL, pa, NULL) == 0;
    }
    ok = ok && cu.MemcpyDtoH(out, h->eo, fb * (size_t)T * H) == 0;   // the null stream: after every launch above
    pthread_mutex_unlock(&h->mu);
    free(idx); free(off); free(wv);
    return ok;
}
bool gpu_ink2_experts_ok(const gpu_ink2 *h) { return h && h->f_gather && h->f_scatter && h->f_swiglu; }
// G2b step 2a (gpu.h): an instance's K/V, one ring per application on the device (row j % rows[a] holds position j)
// G2b step 2b: and the K and V convolutions' histories, a ring of hist_rows (conv_k - 1) rows of C each per
// application (position u in row u % hist_rows: ink2_cache's layout); 0 hist_rows: none (2a's callers)
struct gpu_ink2_kv { gpu_ink2 *h; int n_app; int *rows, *C; CUdeviceptr *k, *v, *hk, *hv; int hist_rows; size_t bytes;
                     // R4.48.8.5: the rings' kind (0 float32, 1 q8), and the packed applications' one allocation per
                     // side (packed[a]: a's ring is at an offset in kpack / vpack, not its own allocation)
                     int kind; CUdeviceptr kpack, vpack; unsigned char *packed;
                     // D1d.3b: the post convolutions' device copies, [n_app][2][post_rows][post_H] (0 until
                     // gpu_ink2_kv_post_init)
                     CUdeviceptr post; int post_rows, post_H; size_t post_bytes; };
// D1d.3b: application app's post convolution k (0 post_attention, 1 post_mlp) history on the device
static CUdeviceptr ink2_kv_post(const gpu_ink2_kv *kv, int app, int k) {
    return kv->post + sizeof(float) * ((size_t)app * 2 + (size_t)k) * (size_t)kv->post_rows * (size_t)kv->post_H;
}
bool gpu_ink2_kv_post_init(gpu_ink2_kv *kv, int H, int hist_rows) {
    if (!kv || !kv->h || H <= 0 || hist_rows <= 0 || cu.CtxSetCurrent(kv->h->ctx) != 0) return false;
    if (kv->post) return kv->post_H == H && kv->post_rows == hist_rows;
    const size_t b = sizeof(float) * (size_t)kv->n_app * 2 * (size_t)hist_rows * (size_t)H;
    if (ink2_mem_alloc(&kv->post, b) != 0) { kv->post = 0; return false; }
    if (cu.MemsetD8(kv->post, 0, b) != 0) { cu.MemFree(kv->post); kv->post = 0; return false; }
    kv->post_H = H; kv->post_rows = hist_rows; kv->post_bytes = b;
    kv->bytes += b;   // the slot's own bytes (the fit counts them with its rings: dev_instance_bytes' step part)
    return true;
}
bool gpu_ink2_kv_post_sync(gpu_ink2_kv *kv, float *host, int up) {
    if (!kv || !kv->post || !host) return false;
    gpu_ink2 *h = kv->h;
    pthread_mutex_lock(&h->mu);
    const bool ok = cu.CtxSetCurrent(h->ctx) == 0 &&
                    (up ? cu.MemcpyHtoD(kv->post, host, kv->post_bytes) : cu.MemcpyDtoH(host, kv->post, kv->post_bytes)) == 0;
    pthread_mutex_unlock(&h->mu);
    return ok;
}
size_t gpu_ink2_kv_post_bytes(const gpu_ink2_kv *kv) { return kv ? kv->post_bytes : 0; }
// a ring row's bytes in a kind
static size_t ink2_ring_rb(int C, int kind) { return kind == 1 ? (size_t)(C / 32) * 34 : sizeof(float) * (size_t)C; }
// Capture only distinct physical rows the round can overwrite. The history
// rings are small and copied whole, including the post-convolution device
// copy. A full-state gate uses n == 0, in physical rather than logical order.
static int ink2_journal_count(int rows, int n) {
    if (n == GPU_INK2_HISTORY_ONLY) return 0;
    return n == 0 || n > rows ? rows : n;
}

size_t gpu_ink2_kv_journal_bytes(const gpu_ink2_kv *kv, int n) {
    if (!kv || n < GPU_INK2_HISTORY_ONLY) return 0;
    size_t bytes = kv->post_bytes;
    for (int a = 0; a < kv->n_app; a++) {
        int count = ink2_journal_count(kv->rows[a], n);
        bytes += 2 * ((size_t)count * ink2_ring_rb(kv->C[a], kv->kind) +
                     sizeof(float) * (size_t)kv->hist_rows * (size_t)kv->C[a]);
    }
    return bytes;
}

static bool ink2_journal_copy(CUdeviceptr d, unsigned char **host, size_t bytes, bool restore) {
    if (!bytes) return true;
    bool ok = (restore ? cu.MemcpyHtoD(d, *host, bytes) : cu.MemcpyDtoH(*host, d, bytes)) == 0;
    *host += bytes;
    return ok;
}

bool gpu_ink2_kv_journal(gpu_ink2_kv *kv, int pos, int n, void *buf, bool restore) {
    if (!kv || !buf || pos < 0 || n < GPU_INK2_HISTORY_ONLY) return false;
    gpu_ink2 *h = kv->h;
    unsigned char *host = buf;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    for (int a = 0; ok && a < kv->n_app; a++) {
        const int R = kv->rows[a], count = ink2_journal_count(R, n);
        const int first = n == 0 ? 0 : pos % R, lead = count < R - first ? count : R - first;
        const size_t rb = ink2_ring_rb(kv->C[a], kv->kind);
        for (int side = 0; ok && side < 2; side++) {
            CUdeviceptr d = side ? kv->v[a] : kv->k[a];
            ok = ink2_journal_copy(d + (size_t)first * rb, &host, (size_t)lead * rb, restore) &&
                 ink2_journal_copy(d, &host, (size_t)(count - lead) * rb, restore);
        }
        const size_t hb = sizeof(float) * (size_t)kv->hist_rows * (size_t)kv->C[a];
        ok = ok && ink2_journal_copy(kv->hk[a], &host, hb, restore) &&
                   ink2_journal_copy(kv->hv[a], &host, hb, restore);
    }
    ok = ok && ink2_journal_copy(kv->post, &host, kv->post_bytes, restore);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// TEST-ONLY (R4.48.8.5): T rows x [T][C] through k_ink2_kv_store_q8 into a zeroed q8 ring of R rows from ring row s0
// (the wrap in the kernel), the whole ring back into ring_out (R rows of C/32 * 34 bytes)
bool gpu_ink2_test_kv_store_q8(gpu_ink2 *h, const float *x, int T, int C, int R, int s0, unsigned char *ring_out) {
    if (!h || !h->f_kvst_q8 || !x || !ring_out || T <= 0 || T > R || C <= 0 || C % 32 || s0 < 0 || s0 >= R ||
        cu.CtxSetCurrent(h->ctx) != 0)
        return false;
    const size_t xb = sizeof(float) * (size_t)T * (size_t)C, rb = ink2_ring_rb(C, 1) * (size_t)R;
    CUdeviceptr dx = 0, dr = 0;
    bool ok = cu.MemAlloc(&dx, xb) == 0 && cu.MemAlloc(&dr, rb) == 0 && cu.MemsetD8(dr, 0, rb) == 0 &&
              cu.MemcpyHtoD(dx, x, xb) == 0;
    int tt = T, cc = C, rr = R, ss = s0;
    void *p[] = { &dx, &dr, &tt, &cc, &rr, &ss };
    KPARAMS_CHECK(k_ink2_kv_store_q8, p);
    ok = ok && cu.LaunchKernel(h->f_kvst_q8, (unsigned)((C / 32 + 127) / 128), (unsigned)T, 1, 128, 1, 1, 0, NULL, p, NULL) == 0 &&
         cu.MemcpyDtoH(ring_out, dr, rb) == 0;
    if (dx) cu.MemFree(dx);
    if (dr) cu.MemFree(dr);
    return ok;
}
bool gpu_ink2_kvq8_ok(const gpu_ink2 *h) {
    return h && h->f_attn_q8 && h->f_attn_lg_q8 && h->f_kvst_q8 && (!h->attn_ref || h->f_attn_ref_q8);
}
gpu_ink2_kv *gpu_ink2_kv_new(gpu_ink2 *h, int n_app, const int *rows, const int *C, int hist_rows, int kind,
                             const unsigned char *pack) {
    if (!h || n_app <= 0 || !rows || !C || hist_rows < 0 || (kind != 0 && kind != 1) || (kind == 1 && !gpu_ink2_kvq8_ok(h)) ||
        cu.CtxSetCurrent(h->ctx) != 0)
        return NULL;
    for (int a = 0; a < n_app; a++) if (kind == 1 && C[a] % 32) return NULL;
    gpu_ink2_kv *kv = calloc(1, sizeof *kv);
    if (!kv) return NULL;
    kv->h = h; kv->n_app = n_app; kv->hist_rows = hist_rows; kv->kind = kind;
    kv->rows = malloc(sizeof(int) * (size_t)n_app); kv->C = malloc(sizeof(int) * (size_t)n_app);
    kv->k = calloc((size_t)n_app, sizeof(CUdeviceptr)); kv->v = calloc((size_t)n_app, sizeof(CUdeviceptr));
    kv->hk = calloc((size_t)n_app, sizeof(CUdeviceptr)); kv->hv = calloc((size_t)n_app, sizeof(CUdeviceptr));
    kv->packed = calloc((size_t)n_app, 1);
    bool ok = kv->rows && kv->C && kv->k && kv->v && kv->hk && kv->hv && kv->packed;
    // the packed applications' offsets, each at a GPU_INK2_RING_ALIGN boundary, and their one allocation per side
    size_t packed_b = 0;
    for (int a = 0; ok && a < n_app; a++) {
        ok = rows[a] > 0 && C[a] > 0;
        if (ok && pack && pack[a]) {
            packed_b = (packed_b + GPU_INK2_RING_ALIGN - 1) / GPU_INK2_RING_ALIGN * GPU_INK2_RING_ALIGN;
            packed_b += ink2_ring_rb(C[a], kind) * (size_t)rows[a];
        }
    }
    if (ok && packed_b) {
        ok = ink2_mem_alloc(&kv->kpack, packed_b) == 0 && ink2_mem_alloc(&kv->vpack, packed_b) == 0;
        if (ok) kv->bytes += 2 * packed_b;
    }
    size_t off = 0;
    for (int a = 0; ok && a < n_app; a++) {
        kv->rows[a] = rows[a]; kv->C[a] = C[a];
        const size_t b = ink2_ring_rb(C[a], kind) * (size_t)rows[a];
        if (pack && pack[a]) {
            off = (off + GPU_INK2_RING_ALIGN - 1) / GPU_INK2_RING_ALIGN * GPU_INK2_RING_ALIGN;
            kv->k[a] = kv->kpack + off; kv->v[a] = kv->vpack + off;
            kv->packed[a] = 1;
            off += b;
        } else {
            ok = ink2_mem_alloc(&kv->k[a], b) == 0 && ink2_mem_alloc(&kv->v[a], b) == 0;
            if (ok) kv->bytes += 2 * b;
        }
        if (ok && hist_rows > 0) {
            const size_t hb = sizeof(float) * (size_t)hist_rows * (size_t)C[a];
            ok = ink2_mem_alloc(&kv->hk[a], hb) == 0 && ink2_mem_alloc(&kv->hv[a], hb) == 0;
            if (ok) kv->bytes += 2 * hb;
        }
    }
    if (!ok) { gpu_ink2_kv_free(kv); return NULL; }
    return kv;
}
size_t gpu_ink2_kv_bytes(const gpu_ink2_kv *kv) { return kv ? kv->bytes : 0; }
void gpu_ink2_kv_free(gpu_ink2_kv *kv) {
    if (!kv) return;
    if (kv->h && cu.CtxSetCurrent(kv->h->ctx) == 0)
        for (int a = 0; a < kv->n_app; a++) {
            const bool own = !(kv->packed && kv->packed[a]);   // a packed ring is freed with its allocation, below
            if (own && kv->k && kv->k[a]) cu.MemFree(kv->k[a]);
            if (own && kv->v && kv->v[a]) cu.MemFree(kv->v[a]);
            if (kv->hk && kv->hk[a]) cu.MemFree(kv->hk[a]);
            if (kv->hv && kv->hv[a]) cu.MemFree(kv->hv[a]);
        }
    if (kv->h && cu.CtxSetCurrent(kv->h->ctx) == 0) {
        if (kv->post) cu.MemFree(kv->post);
        if (kv->kpack) cu.MemFree(kv->kpack);
        if (kv->vpack) cu.MemFree(kv->vpack);
    }
    free(kv->rows); free(kv->C); free(kv->k); free(kv->v); free(kv->hk); free(kv->hv); free(kv->packed); free(kv);
}
bool gpu_ink2_attn_ok(const gpu_ink2 *h) { return h && h->f_attn && h->f_attn_lg; }
// the stored logits' buffer: a chunk's queries x nh x the most keys a query admits, at most this many bytes (the core
// then runs its queries in groups the buffer holds; at least one query, the one case that grows it). After the pair
// (k_ink2_attn[_q8]) a row holds e = expf(logit - max), written in place; after the one-query core by K/V head
// (k_ink2_attn_dcore[_q8], R4.48.64.20) it still holds the logits. Nothing reads it after the core either way: scratch.
#define INK2_LOGITS_CAP ((size_t)16 << 20)
static size_t ink2_logits_bytes(int T, int nh, int nk_max) {
    const size_t one = sizeof(float) * (size_t)nh * (size_t)nk_max, all = one * (size_t)T;
    return all <= INK2_LOGITS_CAP ? all : one > INK2_LOGITS_CAP ? one : INK2_LOGITS_CAP / one * one;
}
// R4.48.47.3 (a2): the attention's T positions into h->apos (under h->mu). One decode token's applications all ask for
// the same position, so the upload is skipped when the buffer already holds exactly it: one position, the same buffer,
// written last by this helper. Every other writer of h->apos (the resident step and prompt) clears the record first.
static bool ink2_apos_put(gpu_ink2 *h, const int *pos, int T) {
    if (T == 1 && h->apos_n == 1 && h->apos_at == h->apos && h->apos_v == pos[0]) return true;
    h->apos_n = 0;
    if (cu.MemcpyHtoD(h->apos, pos, sizeof(int) * (size_t)T) != 0) return false;
    h->apos_n = T; h->apos_v = pos[0]; h->apos_at = h->apos;
    return true;
}
// R4.48.64.21: the key splits of the prompt core's first pass for a block whose keys span `span` (at most nk_max: a
// query admits at most that many, and a block's 16 queries lie within one chunk of it)
static int ink2_pc_splits(int span) { return (span + INK2_PS_HOST - 1) / INK2_PS_HOST; }
bool gpu_ink2_reserve_attn(gpu_ink2 *h, int T, int Q, int nh, int ext, int nk_max) {
    if (!h || T <= 0 || Q <= 0 || nh <= 0 || ext <= 0 || nk_max <= 0 || cu.CtxSetCurrent(h->ctx) != 0) return false;
    const size_t fb = sizeof(float);
    pthread_mutex_lock(&h->mu);
    const bool ok = ink2_grow(&h->aq, &h->aq_cap, fb * (size_t)T * Q) && ink2_grow(&h->aatt, &h->aatt_cap, fb * ((size_t)T + INK2_XPAD) * Q) &&
                    ink2_grow(&h->arl, &h->arl_cap, fb * (size_t)T * nh * ext) && ink2_grow(&h->ask, &h->ask_cap, fb * (size_t)T * nh) &&
                    ink2_grow(&h->apos, &h->apos_cap, sizeof(int) * (size_t)T) &&
                    ink2_grow(&h->alg, &h->alg_cap, ink2_logits_bytes(T, nh, nk_max)) &&
                    ink2_grow(&h->apm, &h->apm_cap, fb * (size_t)T * nh * ink2_pc_splits(nk_max));
    pthread_mutex_unlock(&h->mu);
    return ok;
}
const char *gpu_ink2_prompt_core_why(gpu_ink2 *h) {
    if (!h) return "no device handle";
    if (h->attn_pcore_off) return "TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1";
    if (!h->f_attn_pmax || !h->f_attn_pmax_q8 || !h->f_attn_pcore || !h->f_attn_pcore_q8)
        return "this card does not give its kernels the shared memory they need";
    return NULL;
}
void gpu_ink2_test_attn_ref(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->attn_ref = on && h->f_attn_ref;
    pthread_mutex_unlock(&h->mu);
}
void gpu_ink2_test_attn_wide_dcore(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->attn_dcw_on = on && h->f_attn_dcore_w_q8;
    pthread_mutex_unlock(&h->mu);
}
// R4.48.64.22.10.1 TEST-ONLY (gpu.h): the merged uploads on (1) or off (0), as RUNNER_INKLING2_CUDA_UPLOAD_MERGE=1 sets
void gpu_ink2_test_upload_merge(gpu_ink2 *h, int on) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->up_merge_on = on != 0;
    pthread_mutex_unlock(&h->mu);
}
bool gpu_ink2_reserve_block(gpu_ink2 *h, int T, int H, int C, int R, int nhdr, int Q) {
    if (!h || T <= 0 || H <= 0 || C <= 0 || R <= 0 || nhdr <= 0 || Q <= 0 || cu.CtxSetCurrent(h->ctx) != 0) return false;
    const size_t fb = sizeof(float), t = (size_t)T;
    pthread_mutex_lock(&h->mu);   // gpu_ink2_attn_block's ten buffers at a chunk of T
    const bool ok = ink2_grow(&h->bxq, &h->bxq_cap, fb * (t + INK2_XPAD) * H) && ink2_grow(&h->bxk, &h->bxk_cap, fb * (t + INK2_XPAD) * H) &&
                    ink2_grow(&h->bxv, &h->bxv_cap, fb * (t + INK2_XPAD) * H) && ink2_grow(&h->blin, &h->blin_cap, fb * t * C) &&
                    ink2_grow(&h->bdyn, &h->bdyn_cap, fb * t * R) && ink2_grow(&h->bk, &h->bk_cap, fb * t * C) &&
                    ink2_grow(&h->bv, &h->bv_cap, fb * t * C) && ink2_grow(&h->brs, &h->brs_cap, fb * t * nhdr) &&
                    ink2_grow(&h->bga, &h->bga_cap, fb * t * Q) && ink2_grow(&h->bout, &h->bout_cap, fb * t * H);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
size_t gpu_ink2_block_bytes(gpu_ink2 *h) {
    if (!h) return 0;
    pthread_mutex_lock(&h->mu);
    const size_t b = h->bxq_cap + h->bxk_cap + h->bxv_cap + h->blin_cap + h->bdyn_cap + h->bk_cap + h->bv_cap +
                     h->brs_cap + h->bga_cap + h->bout_cap;
    pthread_mutex_unlock(&h->mu);
    return b;
}
// the kernel's argument block (src/kernels.cu k_ink2_attn): the same fields in the same order
typedef struct { int nh, nkv, hd, C, Q, R, window, global, ext; float scale; } ink2_attn_args_host;
// the core over application app's ring, its queries, bank, sinks and positions in h->aq, arl, ask, apos (T of them,
// from p0), into h->aatt (under h->mu, the context current): per group of queries the logits kernel, then the core
// (each query reads only its own keys and logits, so the grouping changes no bit); the reference kernel instead when
// the test asks for it
static long g_ink2_attn_tiles;   // R4.48.47 attention (TEST-ONLY): the tiled logits launches in this process
static long g_ink2_attn_dcores;  // R4.48.64.20 (TEST-ONLY): the one-query cores by K/V head launched in this process
static long g_ink2_attn_dcws;    // R4.48.64.22.7 (TEST-ONLY): of those, the wide q8 cores (k_ink2_attn_dcore_w_q8)
static long g_ink2_attn_pcores;  // R4.48.64.21 (TEST-ONLY): the two-pass prompt cores launched in this process
// R4.48.64.20: the kernels' bounds (src/kernels.cu INK2_DL_HD, INK2_DC_G); R4.48.64.24: the logits' keys a block
// (INK2_DL_K) and the core's threads (INK2_DC_T); the rings 16-byte aligned (GPU_INK2_RING_ALIGN gives 256)
#define INK2_DL_HD_HOST 128
#define INK2_DC_G_HOST 4
#define INK2_DL_K_HOST 64
#define INK2_DC_T_HOST 256
#define INK2_DW_T_HOST 384   // R4.48.64.22.7: k_ink2_attn_dcore_w_q8's threads (src/kernels.cu INK2_DW_T)
static bool ink2_core_launch(gpu_ink2 *h, gpu_ink2_kv *kv, int app, int T, int p0, int nh, int nkv, int hd,
                             int window, int global, int ext, float scale) {
    ink2_attn_args_host a = { nh, nkv, hd, kv->C[app], nh * hd, kv->rows[app], window, global, ext, scale };
    const bool q8 = kv->kind == 1;   // R4.48.8.5: a q8 ring's twins (the same arguments, the rings as bytes)
    if (h->attn_ref) {
        void *p[] = { &h->aq, &kv->k[app], &kv->v[app], &h->arl, &h->ask, &h->apos, &h->aatt, &a };
        KPARAMS_CHECK(k_ink2_attn_ref, p);
        KPARAMS_CHECK(k_ink2_attn_ref_q8, p);
        return cu.LaunchKernel(q8 ? h->f_attn_ref_q8 : h->f_attn_ref, (unsigned)T, (unsigned)nh, 1, 32, 1, 1, 0, NULL, p,
                               NULL) == 0;
    }
    // R4.48.64.21: T > 1 at Inkling 2 Mini's shape (head_dim 128, 3 heads a K/V head): the core in two passes and no
    // stored logits, the whole chunk one launch each (src/kernels.cu). A block of INK2_PQ_HOST queries reads its keys
    // from its first query's lo to its last query, one span of the ring: at most a window plus 15 keys (a sliding
    // ring holds a window less one plus the chunk) or the call's keys (a full layer's ring holds the context)
    const CUfunction fpm = q8 ? h->f_attn_pmax_q8 : h->f_attn_pmax, fpc = q8 ? h->f_attn_pcore_q8 : h->f_attn_pcore;
    if (T > 1 && fpm && fpc && !h->attn_pcore_off && hd == 128 && nh == 3 * nkv && (kv->k[app] & 15) == 0 &&
        (kv->v[app] & 15) == 0) {
        int span = 0;
        for (int i0 = 0; i0 < T; i0 += INK2_PQ_HOST) {
            const int pf = p0 + i0, pl = p0 + (i0 + INK2_PQ_HOST - 1 < T - 1 ? i0 + INK2_PQ_HOST - 1 : T - 1);
            const int lof = global ? 0 : (pf - window + 1 > 0 ? pf - window + 1 : 0);
            if (pl - lof + 1 > span) span = pl - lof + 1;
        }
        int ns = ink2_pc_splits(span), tt = T;
        if (span <= a.R && ink2_grow(&h->apm, &h->apm_cap, sizeof(float) * (size_t)T * (size_t)nh * (size_t)ns)) {
            void *p1[] = { &h->aq, &kv->k[app], &h->arl, &h->apos, &h->apm, &tt, &ns, &a };
            void *p2[] = { &h->aq, &kv->k[app], &kv->v[app], &h->arl, &h->ask, &h->apos, &h->apm, &h->aatt, &tt, &ns, &a };
            const unsigned nqt = (unsigned)((T + INK2_PQ_HOST - 1) / INK2_PQ_HOST);
            __atomic_add_fetch(&g_ink2_attn_pcores, 1, __ATOMIC_RELAXED);
            return cu.LaunchKernel(fpm, nqt, (unsigned)nkv, (unsigned)ns, INK2_PT_HOST, 1, 1, INK2_PM_SMEM_HOST, NULL, p1,
                                   NULL) == 0 &&
                   cu.LaunchKernel(fpc, nqt, (unsigned)nkv, 1, INK2_PT_HOST, 1, 1, INK2_PC_SMEM_HOST, NULL, p2, NULL) == 0;
        }
    }
    int nks = global ? p0 + T : (window < p0 + T ? window : p0 + T);   // the most keys a query of the call admits
    const size_t fb = sizeof(float), per_q = fb * (size_t)nh * (size_t)nks;
    // the queries in groups the buffer holds; a buffer not reserved for this many keys (a direct caller, or keys past
    // the reservation's nk_max) grows to INK2_LOGITS_CAP's bound, not to all T queries (at least one query)
    const size_t lcap = h->alg_cap >= per_q ? h->alg_cap : ink2_logits_bytes(T, nh, nks);
    int G = T;
    if (lcap / per_q < (size_t)G) G = (int)(lcap / per_q);
    if (!ink2_grow(&h->alg, &h->alg_cap, per_q * (size_t)G)) return false;
    // R4.48.64.20: one query (decode, and its sliding calls): the logits by K/V head tiles, then the core by (32
    // dimensions, K/V head), today's values in today's order (src/kernels.cu); the keys within one turn of the ring
    const CUfunction fdl = q8 ? h->f_attn_dlg_q8 : h->f_attn_dlg, fdc = q8 ? h->f_attn_dcore_q8 : h->f_attn_dcore;
    if (T == 1 && fdl && fdc && !h->attn_dcore_off && hd % 32 == 0 && hd <= INK2_DL_HD_HOST && nh % nkv == 0 &&
        nh / nkv <= INK2_DC_G_HOST && nks <= a.R && (kv->k[app] & 15) == 0 && (kv->v[app] & 15) == 0) {
        void *pl[] = { &h->aq, &kv->k[app], &h->arl, &h->apos, &h->alg, &nks, &a };
        void *pc[] = { &kv->v[app], &h->ask, &h->apos, &h->alg, &h->aatt, &nks, &a };
        KPARAMS_CHECK(k_ink2_attn_dcore_w_q8, pc);
        // R4.48.64.22.7: under the switch, a q8 ring whose rows are a multiple of 4 bytes (C a multiple of 64): the wide
        // core, the same values
        const bool wide = q8 && h->f_attn_dcore_w_q8 && h->attn_dcw_on && a.C % 64 == 0;
        __atomic_add_fetch(&g_ink2_attn_dcores, 1, __ATOMIC_RELAXED);
        if (wide) __atomic_add_fetch(&g_ink2_attn_dcws, 1, __ATOMIC_RELAXED);
        return cu.LaunchKernel(fdl, ((unsigned)nks + INK2_DL_K_HOST - 1) / INK2_DL_K_HOST, (unsigned)nkv, 1, 128, 1, 1, 0,
                               NULL, pl, NULL) == 0 &&
               cu.LaunchKernel(wide ? h->f_attn_dcore_w_q8 : fdc, (unsigned)hd / 32, (unsigned)nkv, 1,
                               wide ? INK2_DW_T_HOST : INK2_DC_T_HOST, 1, 1, 0, NULL, pc, NULL) == 0;
    }
    const unsigned nt = (unsigned)((hd + 31) / 32 * 32);
    bool ok = true;
    for (int g0 = 0; ok && g0 < T; g0 += G) {
        const int g = T - g0 < G ? T - g0 : G;
        CUdeviceptr q = h->aq + fb * (size_t)g0 * (size_t)a.Q, rl = h->arl + fb * (size_t)g0 * (size_t)nh * (size_t)ext;
        CUdeviceptr sk = h->ask + fb * (size_t)g0 * (size_t)nh, ps = h->apos + sizeof(int) * (size_t)g0;
        CUdeviceptr at = h->aatt + fb * (size_t)g0 * (size_t)a.Q;
        void *pl[] = { &q, &kv->k[app], &rl, &ps, &h->alg, &nks, &a };
        KPARAMS_CHECK(k_ink2_attn_logits, pl);
        KPARAMS_CHECK(k_ink2_attn_logits_q8, pl);
        void *pc[] = { &kv->v[app], &sk, &ps, &h->alg, &at, &nks, &a };
        KPARAMS_CHECK(k_ink2_attn, pc);
        KPARAMS_CHECK(k_ink2_attn_q8, pc);
        // R4.48.47 attention: at T > 1 the logits by query tiles, each the per-key kernel's own bits
        const CUfunction ft = q8 ? h->f_attn_lg_q8_t : h->f_attn_lg_t;
        if (g >= 2 && hd <= 128 && ft && !h->attn_tile_off) {
            int gg = g;
            void *plt[] = { &q, &kv->k[app], &rl, &ps, &h->alg, &nks, &gg, &a };
            ok = cu.LaunchKernel(ft, ((unsigned)nks + 15 + 63) / 64, (unsigned)nh, ((unsigned)g + 15) / 16, 256, 1, 1, 0, NULL,
                                 plt, NULL) == 0;
            __atomic_add_fetch(&g_ink2_attn_tiles, 1, __ATOMIC_RELAXED);
        } else {
            ok = cu.LaunchKernel(q8 ? h->f_attn_lg_q8 : h->f_attn_lg, ((unsigned)nks + 127) / 128, (unsigned)nh, (unsigned)g,
                                 128, 1, 1, 0, NULL, pl, NULL) == 0;
        }
        ok = ok && cu.LaunchKernel(q8 ? h->f_attn_q8 : h->f_attn, (unsigned)g, (unsigned)nh, 1, nt, 1, 1, 0, NULL, pc, NULL) == 0;
    }
    return ok;
}
bool gpu_ink2_attn(gpu_ink2 *h, gpu_ink2_kv *kv, int app, int T, const int *pos, const float *q, const float *k,
                   const float *v, const float *rl, const float *sk, float *att, int nh, int nkv, int hd, int window,
                   int global, int ext, float scale) {
    if (!h || !kv || kv->h != h || !h->f_attn || (!h->attn_ref && !h->f_attn_lg) ||
        app < 0 || app >= kv->n_app || T <= 0 || !pos || !q || !k || !v ||
        !rl || !sk || !att || nh <= 0 || nkv <= 0 || nh % nkv || hd <= 0 || hd > 256 || ext <= 0 ||
        kv->C[app] != nkv * hd)
        return false;
    const int R = kv->rows[app], C = kv->C[app], Q = nh * hd;
    for (int t = 0; t < T; t++) if (pos[t] != pos[0] + t || pos[t] < 0) return false;   // consecutive, as the engine's
    if (T > R) return false;
    pthread_mutex_lock(&h->mu);
    const size_t fb = sizeof(float);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_grow(&h->aq, &h->aq_cap, fb * (size_t)T * Q) &&
              ink2_grow(&h->aatt, &h->aatt_cap, fb * ((size_t)T + INK2_XPAD) * Q) && ink2_grow(&h->arl, &h->arl_cap, fb * (size_t)T * nh * ext) &&
              ink2_grow(&h->ask, &h->ask_cap, fb * (size_t)T * nh) && ink2_grow(&h->apos, &h->apos_cap, sizeof(int) * (size_t)T) &&
              cu.MemcpyHtoD(h->aq, q, fb * (size_t)T * Q) == 0 && cu.MemcpyHtoD(h->arl, rl, fb * (size_t)T * nh * ext) == 0 &&
              cu.MemcpyHtoD(h->ask, sk, fb * (size_t)T * nh) == 0 && ink2_apos_put(h, pos, T);
    // this chunk's K and V into the ring: consecutive positions, so at most two runs (the second from row 0). A q8
    // ring takes the rows quantized here by the host's own q8_quant_row (R4.48.8.5), each side in turn through hq
    const int s0 = pos[0] % R, n1 = T < R - s0 ? T : R - s0;
    const size_t row = ink2_ring_rb(C, kv->kind);
    for (int side = 0; ok && side < 2; side++) {
        const float *x = side ? v : k;
        const unsigned char *src = (const unsigned char *)x;
        if (kv->kind == 1) {
            if (h->hq_cap < row * (size_t)T) {
                unsigned char *g = realloc(h->hq, row * (size_t)T);
                if (!g) { ok = false; break; }
                h->hq = g; h->hq_cap = row * (size_t)T;
            }
            for (int t = 0; t < T; t++) q8_quant_row(x + (size_t)t * C, h->hq + row * (size_t)t, C);
            src = h->hq;
        }
        const CUdeviceptr ring = side ? kv->v[app] : kv->k[app];
        ok = cu.MemcpyHtoD(ring + row * (size_t)s0, src, row * (size_t)n1) == 0 &&
             (n1 == T || cu.MemcpyHtoD(ring, src + row * (size_t)n1, row * (size_t)(T - n1)) == 0);
    }
    ok = ok && ink2_core_launch(h, kv, app, T, pos[0], nh, nkv, hd, window, global, ext, scale);
    ok = ok && cu.MemcpyDtoH(att, h->aatt, fb * (size_t)T * Q) == 0;   // the null stream: after the launch
    pthread_mutex_unlock(&h->mu);
    return ok;
}
void gpu_ink2_release_experts(gpu_ink2 *h) {
    if (!h || cu.CtxSetCurrent(h->ctx) != 0) return;
    pthread_mutex_lock(&h->mu);
    CUdeviceptr *b[] = { &h->ex, &h->eo, &h->exe, &h->eact, &h->edn, &h->eidx, &h->ew, &h->eint, &h->esc,
                         &h->rsc, &h->rwt, &h->rch, &h->rpc, &h->rmg, &h->rsm, &h->rbr, &h->rcol };
    size_t *c[] = { &h->ex_cap, &h->eo_cap, &h->exe_cap, &h->eact_cap, &h->edn_cap, &h->eidx_cap, &h->ew_cap,
                    &h->eint_cap, &h->esc_cap, &h->rsc_cap, &h->rwt_cap, &h->rch_cap, &h->rpc_cap, &h->rmg_cap,
                    &h->rsm_cap, &h->rbr_cap, &h->rcol_cap };
    for (size_t k = 0; k < sizeof b / sizeof *b; k++) { if (*b[k]) cu.MemFree(*b[k]); *b[k] = 0; *c[k] = 0; }
    pthread_mutex_unlock(&h->mu);
}
bool gpu_ink2_block_ok(const gpu_ink2 *h) {
    return h && h->f_attn && h->f_attn_lg && h->f_sclip && h->f_kvconv && h->f_kvnorm && h->f_bank && h->f_gate;
}
// one view's product over T device columns x (n_in each) into y (n_out each); false for a view the handle lacks
static bool ink2_block_mv(gpu_ink2 *h, const gpu_ink2_block *b, int role, int n_in, int n_out, int T, CUdeviceptr x,
                          CUdeviceptr y) {
    const int i = b->vi[role], type = b->vtype[role];
    if (i < 0 || i >= h->n || type < 0 || type >= KT_N || !gpu_ink2_runs(h, type)) return false;
    return ink2_mv_cols(h, type, h->t[i].rows, 0, n_in, n_out, T, x, y, 1.0f);
}
static bool ink2_launch_dense_group(gpu_ink2 *h, ink2_dense_group *group) {
    unsigned blocks = 0;
    for (int j = 0; j < INK2_DENSE_PRODUCTS; j++) {
        const unsigned needed = ((unsigned)group->products[j].n_out + 3) / 4;
        if (needed > blocks) blocks = needed;
    }
    void *args[] = { group };
    KPARAMS_CHECK(k_ink2_dense_group, args);
    return cu.LaunchKernel(h->f_dense_group, blocks, INK2_DENSE_PRODUCTS, 1, 128, 1, 1, 0, NULL, args, NULL) == 0;
}
bool gpu_ink2_test_dense_group(gpu_ink2 *h, const int *views, const int *types, const int *n_in,
                               const int *n_out, const float *const *inputs, long *diffs) {
    if (!h || !h->f_dense_group || cu.CtxSetCurrent(h->ctx) != 0) return false;
    CUdeviceptr sc[3 * INK2_DENSE_PRODUCTS] = {0};
    ink2_dense_group group = {0};
    bool ok = true;
    for (int j = 0; ok && j < INK2_DENSE_PRODUCTS; j++) {
        if (views[j] < 0 || views[j] >= h->n) { ok = false; break; }
        ok = ink2_scratch(&sc[3*j], inputs[j], (size_t)n_in[j], (size_t)n_in[j]) &&
             ink2_scratch(&sc[3*j+1], NULL, 0, (size_t)n_out[j]) &&
             ink2_scratch(&sc[3*j+2], NULL, 0, (size_t)n_out[j]);
        if (ok) group.products[j] = (ink2_dense_product){ h->t[views[j]].rows, sc[3*j], sc[3*j+1], n_in[j], n_out[j], types[j] };
    }
    ok = ok && ink2_launch_dense_group(h, &group);
    for (int j = 0; ok && j < INK2_DENSE_PRODUCTS; j++) {
        const size_t bytes = sizeof(float) * (size_t)n_out[j];
        float *a = malloc(bytes), *b = malloc(bytes);
        ok = a && b && ink2_mv_cols(h, types[j], h->t[views[j]].rows, 0, n_in[j], n_out[j], 1, sc[3*j], sc[3*j+2], 1.0f) &&
             cu.MemcpyDtoH(a, sc[3*j+1], bytes) == 0 && cu.MemcpyDtoH(b, sc[3*j+2], bytes) == 0;
        if (ok) {
            diffs[j] = 0;
            for (int r = 0; r < n_out[j]; r++) diffs[j] += memcmp(a+r, b+r, sizeof(float)) != 0;
        }
        free(a); free(b);
    }
    ink2_scratch_free(sc, 3 * INK2_DENSE_PRODUCTS);
    return ok;
}
// The five inputs have independent outputs. The second linear scratch row
// keeps V live while the existing K convolution and history store run.
static bool ink2_block_dense_group(gpu_ink2 *h, const gpu_ink2_block *b, int H, int Q, int C, int rel,
                                  CUdeviceptr xq, CUdeviceptr xk, CUdeviceptr xv, bool *grouped) {
    *grouped = false;
    if (!h->dense_group || h->mv_ref || h->blin_cap < 2 * sizeof(float) * (size_t)C)
        return true;
    const int roles[] = { GI2_Q, GI2_K, GI2_V, GI2_R, GI2_G };
    const int widths[] = { Q, C, C, rel, Q };
    const CUdeviceptr inputs[] = { xq, xk, xv, xq, xq };
    const CUdeviceptr outputs[] = { h->aq, h->blin, h->blin + sizeof(float) * (size_t)C, h->brs, h->bga };
    ink2_dense_group group = {0};
    for (int j = 0; j < INK2_DENSE_PRODUCTS; j++) {
        const int i = b->vi[roles[j]], type = b->vtype[roles[j]];
        if (i < 0 || i >= h->n || !gpu_ink2_runs(h, type) ||
            (type != T_Q4_K && type != T_Q5_K && type != T_Q6_K && type != T_Q8_0 && type != T_BF16))
            return true;
        group.products[j] = (ink2_dense_product){ h->t[i].rows, inputs[j], outputs[j], H, widths[j], type };
    }
    *grouped = true;
    __atomic_add_fetch(&g_ink2_dense_groups, 1, __ATOMIC_RELAXED);
    return ink2_launch_dense_group(h, &group);
}
static bool ink2_launch1(CUfunction f, unsigned gx, unsigned gy, void **p) {
    return cu.LaunchKernel(f, gx, gy, 1, 128, 1, 1, 0, NULL, p, NULL) == 0;
}
// the block's shape and the instance's ring, as both forms check them
static bool ink2_block_args_ok(const gpu_ink2 *h, const gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T) {
    if (!h || !kv || kv->h != h || !b || !gpu_ink2_block_ok(h) || app < 0 || app >= kv->n_app || T <= 0 ||
        kv->hist_rows != b->K - 1 || b->K < 2 || b->nh <= 0 || b->nkv <= 0 || b->nh % b->nkv || b->hd <= 0 ||
        b->hd > 256 || kv->C[app] != b->nkv * b->hd || T > kv->rows[app])
        return false;
    for (int k = 0; k < GI2_NF; k++) if (b->fi[k] < 0 || b->fi[k] >= h->n) return false;
    return true;
}
// D1d.2b: the attention block on device rows: the q / k / v inputs at dxq / dxk / dxv (a sliding layer's shared
// input: the same pointer; each with INK2_XPAD rows of padding past T, the products read them), the T positions from
// p0 already in h->apos, the rows into dout ([T][H]). Under h->mu, the context current. The block's intermediates must
// hold T positions already (gpu_ink2_reserve_block / reserve_attn, or the host form's grows): a short one is REFUSED,
// never grown here (a grow frees what a buffer holds; only the logits scratch, which holds no caller rows, grows in
// ink2_core_launch). The resident step's form; the host form gpu_ink2_attn_block wraps it.
static bool ink2_block_core(gpu_ink2 *h, gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T, int p0,
                            CUdeviceptr dxq, CUdeviceptr dxk, CUdeviceptr dxv, CUdeviceptr dout, bool per_op) {
    if (!ink2_block_args_ok(h, kv, app, b, T) || p0 < 0 || !dxq || !dxk || !dxv || !dout) return false;
    const int H = b->H, nh = b->nh, nkv = b->nkv, hd = b->hd, K = b->K, C = nkv * hd, Q = nh * hd, dr = b->dr,
              ext = b->ext, R = nkv * K;
    const size_t fb = sizeof(float), t = (size_t)T;
    if (h->blin_cap < fb * t * C || h->bdyn_cap < fb * t * R || h->bk_cap < fb * t * C || h->bv_cap < fb * t * C ||
        h->brs_cap < fb * t * nh * dr || h->bga_cap < fb * t * Q || h->aq_cap < fb * t * Q ||
        h->aatt_cap < fb * (t + INK2_XPAD) * Q || h->arl_cap < fb * t * nh * ext || h->ask_cap < fb * t * nh ||
        h->apos_cap < sizeof(int) * t)
        return false;
    bool grouped = false;
    bool ok = !per_op || T != 1 || ink2_block_dense_group(h, b, H, Q, C, nh * dr, dxq, dxk, dxv, &grouped);
    int full = b->global ? 1 : 0;
    float alpha = b->log_alpha, floor_ = b->log_floor, thr = b->qk_clip, rthr = b->rel_clip, eps = b->eps;
    // Q: the product, then per head the scale, the clip, tau
    ok = ok && (grouped || ink2_block_mv(h, b, GI2_Q, H, Q, T, dxq, h->aq));
    {
        int n = nh, d = hd, rs = Q;
        void *p[] = { &h->aq, &h->t[b->fi[GI2_QS]].rows, &n, &d, &rs, &thr, &full, &alpha, &floor_, &h->apos };
        ok = ok && cu.LaunchKernel(h->f_sclip, (unsigned)nh, (unsigned)T, 1, 32, 1, 1, 0, NULL, p, NULL) == 0;
    }
    // K and V: linear, (full) the dynamic taps, the convolution over the history, the norm, the history stored
    const float div = (float)sqrt((double)(full ? 2 * K + 1 : K + 1));
    for (int kvi = 0; ok && kvi < 2; kvi++) {
        CUdeviceptr x = kvi ? dxv : dxk, z = kvi ? h->bv : h->bk, hist = kvi ? kv->hv[app] : kv->hk[app];
        CUdeviceptr taps = h->t[b->fi[kvi ? GI2_VC : GI2_KC]].rows;
        CUdeviceptr linear = h->blin + (grouped && kvi ? fb * (size_t)C : 0);
        ok = grouped || ink2_block_mv(h, b, kvi ? GI2_V : GI2_K, H, C, T, x, linear);
        if (ok && full) ok = ink2_block_mv(h, b, kvi ? GI2_VD : GI2_KD, H, R, T, x, h->bdyn);
        int c = C, k = K, hdd = hd, nk = nkv, pp = p0, fu = full;
        float dv = div;
        void *pc[] = { &linear, &hist, &h->bdyn, &taps, &z, &c, &k, &hdd, &nk, &pp, &fu, &dv };
        ok = ok && ink2_launch1(h->f_kvconv, ((unsigned)C + 127) / 128, (unsigned)T, pc);
        int kind = kvi;
        void *pn[] = { &z, &nk, &hdd, &c, &thr, &eps, &kind };
        ok = ok && ink2_launch1(h->f_kvnorm, ((unsigned)nkv + 127) / 128, (unsigned)T, pn);
        // ink2_conv_hist_store: the chunk's last K - 1 linear rows into the ring (after the conv read it)
        for (int u = T - (K - 1) < 0 ? 0 : T - (K - 1); ok && u < T; u++)
            ok = cu.MemcpyDtoD(hist + fb * (size_t)C * (size_t)((p0 + u) % (K - 1)), linear + fb * (size_t)C * (size_t)u,
                               fb * (size_t)C) == 0;
    }
    // the bank: the relative states' product, their scaled clip, rl = rs . proj
    ok = ok && (grouped || ink2_block_mv(h, b, GI2_R, H, nh * dr, T, dxq, h->brs));
    {
        int n = nh, d = dr, rs = nh * dr;
        void *p[] = { &h->brs, &h->t[b->fi[GI2_RS]].rows, &n, &d, &rs, &rthr, &full, &alpha, &floor_, &h->apos };
        ok = ok && cu.LaunchKernel(h->f_sclip, (unsigned)nh, (unsigned)T, 1, 32, 1, 1, 0, NULL, p, NULL) == 0;
        int e = ext;
        void *pb[] = { &h->brs, &h->t[b->fi[GI2_RP]].rows, &h->arl, &n, &d, &e };
        ok = ok && ink2_launch1(h->f_bank, ((unsigned)(nh * ext) + 127) / 128, (unsigned)T, pb);
    }
    // the sinks, the ring, the core
    ok = ok && ink2_block_mv(h, b, GI2_S, H, nh, T, dxq, h->ask);
    const int Rr = kv->rows[app], s0 = p0 % Rr, n1 = T < Rr - s0 ? T : Rr - s0;
    if (kv->kind == 1) {
        // R4.48.8.5: the chunk's rows quantized into the q8 ring by k_ink2_kv_store_q8 (the wrap in the kernel)
        int cc = C, tt = T, rr = Rr, ss = s0;
        void *pk[] = { &h->bk, &kv->k[app], &tt, &cc, &rr, &ss }, *pv[] = { &h->bv, &kv->v[app], &tt, &cc, &rr, &ss };
        KPARAMS_CHECK(k_ink2_kv_store_q8, pv);
        KPARAMS_CHECK(k_ink2_kv_store_q8, pk);
        const unsigned gx = (unsigned)((C / 32 + 127) / 128);
        ok = ok && cu.LaunchKernel(h->f_kvst_q8, gx, (unsigned)T, 1, 128, 1, 1, 0, NULL, pk, NULL) == 0 &&
             cu.LaunchKernel(h->f_kvst_q8, gx, (unsigned)T, 1, 128, 1, 1, 0, NULL, pv, NULL) == 0;
    } else {
        const size_t row = fb * (size_t)C;
        ok = ok && cu.MemcpyDtoD(kv->k[app] + row * (size_t)s0, h->bk, row * (size_t)n1) == 0 &&
             cu.MemcpyDtoD(kv->v[app] + row * (size_t)s0, h->bv, row * (size_t)n1) == 0;
        if (ok && n1 < T)
            ok = cu.MemcpyDtoD(kv->k[app], h->bk + row * (size_t)n1, row * (size_t)(T - n1)) == 0 &&
                 cu.MemcpyDtoD(kv->v[app], h->bv + row * (size_t)n1, row * (size_t)(T - n1)) == 0;
    }
    ok = ok && ink2_core_launch(h, kv, app, T, p0, nh, nkv, hd, b->window, full, ext, b->scale);
    // o_proj: att times sigmoid(gate_proj(xq)), then the product
    ok = ok && (grouped || ink2_block_mv(h, b, GI2_G, H, Q, T, dxq, h->bga));
    {
        int n = T * Q;
        void *p[] = { &h->aatt, &h->bga, &n };
        ok = ok && ink2_launch1(h->f_gate, ((unsigned)n + 127) / 128, 1, p);
    }
    ok = ok && ink2_block_mv(h, b, GI2_O, Q, H, T, h->aatt, dout);
    if (ok && per_op && T == 1) {
        h->n_dense_apps++;
        h->n_grouped_apps += grouped;
    }
    return ok;
}
bool gpu_ink2_attn_block(gpu_ink2 *h, gpu_ink2_kv *kv, int app, const gpu_ink2_block *b, int T, const int *pos,
                         const float *xq, const float *xk, const float *xv, float *out) {
    if (!ink2_block_args_ok(h, kv, app, b, T) || !pos || !xq || !xk || !xv || !out) return false;
    for (int t = 0; t < T; t++) if (pos[t] != pos[0] + t || pos[t] < 0) return false;
    const int H = b->H, nh = b->nh, C = b->nkv * b->hd, Q = nh * b->hd, dr = b->dr, ext = b->ext, R = b->nkv * b->K;
    const size_t fb = sizeof(float), n = (size_t)T * H, TH = fb * n, nx = n + (size_t)INK2_XPAD * H;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 &&
              ink2_grow(&h->bxq, &h->bxq_cap, fb * nx) && ink2_grow(&h->bxk, &h->bxk_cap, fb * nx) &&
              ink2_grow(&h->bxv, &h->bxv_cap, fb * nx) &&
              ink2_grow(&h->blin, &h->blin_cap, fb * (size_t)T * C) && ink2_grow(&h->bdyn, &h->bdyn_cap, fb * (size_t)T * R) &&
              ink2_grow(&h->bk, &h->bk_cap, fb * (size_t)T * C) && ink2_grow(&h->bv, &h->bv_cap, fb * (size_t)T * C) &&
              ink2_grow(&h->brs, &h->brs_cap, fb * (size_t)T * nh * dr) && ink2_grow(&h->bga, &h->bga_cap, fb * (size_t)T * Q) &&
              ink2_grow(&h->bout, &h->bout_cap, TH) && ink2_grow(&h->aq, &h->aq_cap, fb * (size_t)T * Q) &&
              ink2_grow(&h->aatt, &h->aatt_cap, fb * ((size_t)T + INK2_XPAD) * Q) && ink2_grow(&h->arl, &h->arl_cap, fb * (size_t)T * nh * ext) &&
              ink2_grow(&h->ask, &h->ask_cap, fb * (size_t)T * nh) && ink2_grow(&h->apos, &h->apos_cap, sizeof(int) * (size_t)T);
    // the inputs: one upload of a sliding layer's shared input (k and / or v the same rows as q, or v as k): into the
    // handle's bxq / bxk / bxv, or (TEST-ONLY seam) private scratch, with private rows out
    const bool kq = xk == xq, vq = xv == xq, vk = !vq && xv == xk, dv = h->test_devform != 0;
    // R4.48.64.22.10.1: merged (the switch, T = 1, not the seam), three different rows that are contiguous on the host
    // go up in ONE copy into bxq: k at bxq + TH, v at bxq + 2 TH, each with its padding rows after it inside bxq as
    // reserved (never grown for it; the block's kernels only read their inputs). The padding: after q now sit k's rows
    // where q's padding rows were, and after k sit v's. Today those padding rows hold whatever the last call left, so no
    // output can depend on them; and at T = 1 none is even read (every product is its batch-1 kernel, one column: the
    // batched kernels that read padding run at 2 or more columns, ink2_mv_dense and ink2_mv_cols_xs2). A dependence
    // would show in test-inkling2-cuda (ah): the seam's private scratch, whose padding is zeroed and never written,
    // gives rows byte-identical to the handle's
    const bool mrg = ok && h->up_merge_on && T == 1 && !dv && !kq && !vq && !vk && xk == xq + n && xv == xq + 2 * n &&
                     fb * (3 * n + (size_t)INK2_XPAD * H) <= h->bxq_cap;
    CUdeviceptr sc[4] = { 0, 0, 0, 0 };
    ok = ok && (dv ? ink2_scratch(&sc[0], xq, n, nx) && (kq || ink2_scratch(&sc[1], xk, n, nx)) &&
                         (vq || vk || ink2_scratch(&sc[2], xv, n, nx)) && ink2_scratch(&sc[3], NULL, 0, n)
                   : mrg ? cu.MemcpyHtoD(h->bxq, xq, 3 * TH) == 0
                         : cu.MemcpyHtoD(h->bxq, xq, TH) == 0 && (kq || cu.MemcpyHtoD(h->bxk, xk, TH) == 0) &&
                               (vq || vk || cu.MemcpyHtoD(h->bxv, xv, TH) == 0)) &&
         ink2_apos_put(h, pos, T);
    if (ok && mrg) __atomic_add_fetch(&g_ink2_up_merges[0], 1, __ATOMIC_RELAXED);
    const CUdeviceptr q = dv ? sc[0] : h->bxq, k = kq ? q : dv ? sc[1] : mrg ? h->bxq + TH : h->bxk,
                      v = vq ? q : vk ? k : dv ? sc[2] : mrg ? h->bxq + 2 * TH : h->bxv;
    const CUdeviceptr dout = dv ? sc[3] : h->bout;
    if (dv) h->n_devform[0]++;
    const size_t keep = h->aq_cap;
    if (h->test_devform == 2) h->aq_cap = 0;   // TEST-ONLY: the core sees a short buffer
    ok = ok && ink2_block_core(h, kv, app, b, T, pos[0], q, k, v, dout, true);
    h->aq_cap = keep;
    ok = ok && cu.MemcpyDtoH(out, dout, TH) == 0;   // the null stream: after every launch above
    ink2_scratch_free(sc, 4);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
bool gpu_ink2_test_scaled_clip(gpu_ink2 *h, float *y, const float *scale, int T, int n, int d, int rs,
                               float thr, int full, float alpha, float floor_, const int *pos) {
    if (!h || !h->f_sclip || !y || !scale || !pos || T <= 0 || n <= 0 || d <= 0 || rs < n * d) return false;
    pthread_mutex_lock(&h->mu);
    CUdeviceptr dy = 0, ds = 0, dp = 0;
    const size_t yb = sizeof(float) * (size_t)T * (size_t)rs;
    const size_t sb = sizeof(float) * (size_t)n * (size_t)d;
    const size_t pb = sizeof(int) * (size_t)T;
    bool ok = cu.CtxSetCurrent(h->ctx) == 0 && ink2_mem_alloc(&dy, yb) == 0 && ink2_mem_alloc(&ds, sb) == 0 &&
              ink2_mem_alloc(&dp, pb) == 0 && cu.MemcpyHtoD(dy, y, yb) == 0 && cu.MemcpyHtoD(ds, scale, sb) == 0 &&
              cu.MemcpyHtoD(dp, pos, pb) == 0;
    if (ok) {
        void *p[] = { &dy, &ds, &n, &d, &rs, &thr, &full, &alpha, &floor_, &dp };
        ok = cu.LaunchKernel(h->f_sclip, (unsigned)n, (unsigned)T, 1, 32, 1, 1, 0, NULL, p, NULL) == 0 &&
             cu.MemcpyDtoH(y, dy, yb) == 0;
    }
    if (dp) cu.MemFree(dp);
    if (ds) cu.MemFree(ds);
    if (dy) cu.MemFree(dy);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// ================================================================ D1d.3b: the resident decode step (gpu.h)
// One position's whole forward on the device, src/inkling2.c's ink2_forward_chunk_lora and ink2_decoder_layer_lora at
// T == 1 operation for operation, each op a D1d.1 / D1d.2b kernel or core already held bit for bit to the host.
// THE WALK (the passes' restarts, which block state each read sees) depends only on the shape, so gpu_ink2_step_set
// runs it once on the host: every appended block state gets its own normed row (normed once when appended: a read's
// output is a weighted sum of the NORMED states), the current hidden state is normed into one shared row before each
// read, and each read's state list (the rows' numbers) goes up once with the plan. A step then packs nothing.
// THE RAW ROWS: the hidden state ping-pong, the pre-loop state, the pre-pre-loop state and the previous pass's final
// state (the engine's h, hn, pre_h, pre2_h, last_h), each with INK2_XPAD rows of padding (they feed products).
enum { ST_H0, ST_H1, ST_PRE, ST_PRE2, ST_LAST, ST_NRAW };
#define INK2_MAX_APP_STEP 256   // the walk's block-state lists (the engine's maxb = n_app + 1)
typedef struct {
    int x, y;            // the raw slots in and out (the layer's x and its out)
    int attn_off, attn_n, mlp_off, mlp_n, msg_off, msg_n;   // the reads' lists in the index buffer (msg_n 0: none)
    int append;          // the normed row the layer's input becomes at a block boundary (-1: none)
    int restart;         // 0 none; 1 the first pass's start (pre_h = h); 2 a later pass's (last_h = h, h = pre_h)
    int pre2_after;      // copy the layer's out to pre2_h after it (the engine's a + 2 == loop_start)
} ink2_step_app_prog;
struct ink2_step_prog {
    gpu_ink2_step_plan P;
    gpu_ink2_step_app *app;            // the plan's copy
    ink2_step_app_prog *ap;            // [n_app]
    int final_off, final_n, final_x;   // the final read's list and its raw slot
    int n_norm;                        // normed rows: the appended states, then the partial's (the last)
    CUdeviceptr ix;                    // the lists (ints)
    CUdeviceptr raw;                   // ST_NRAW raw rows of SR floats
    CUdeviceptr normed;                // n_norm rows of H
    CUdeviceptr qkv;                   // 3 rows of SR (the block's inputs)
    CUdeviceptr rd, gt, msgs;          // 3, 3, 4 rows of H
    CUdeviceptr att, res, mi, g2, mo, g3, fin;   // a row of H each
    CUdeviceptr hn;                    // a row of SR (the head's input)
    CUdeviceptr logits;                // V floats
    size_t SR;                         // a padded raw row's floats: (1 + INK2_XPAD) * H
    size_t alloc[16];                  // the program's allocations as made (the stage-3 read's F1: a real counter)
    int n_alloc;
};
// one of the program's allocations, recorded
static bool st_alloc(struct ink2_step_prog *S, CUdeviceptr *p, size_t bytes) {
    if (ink2_mem_alloc(p, bytes) != 0) { *p = 0; return false; }
    if (S->n_alloc < 16) S->alloc[S->n_alloc++] = bytes;
    return true;
}
static void ink2_step_free(gpu_ink2 *h) {
    struct ink2_step_prog *S = h->step;
    if (!S) return;
    const CUdeviceptr f[] = { S->ix, S->raw, S->normed, S->qkv, S->rd, S->gt, S->msgs, S->att, S->res, S->mi, S->g2,
                              S->mo, S->g3, S->fin, S->hn, S->logits };
    for (size_t k = 0; k < sizeof f / sizeof *f; k++) if (f[k]) cu.MemFree(f[k]);
    free(S->app); free(S->ap); free(S);
    h->step = NULL;
}
// the engine's walk (ink2_forward_chunk_lora), with row numbers for its slabs: cur[] the appended block states' normed
// rows, prev[] the previous pass's; the partial (the state read with them) is row `part` (the step's n + 1, after at
// most n + 1 appended rows, the engine's maxb; R4.48.47 stage A, the resident prompt's: the appended count, its slabs
// packed). ix: the reads' lists, at most (n + 2) x (3 (n + 2) + 1) ints; ap[n]: each application's program; fin: the
// final read's list (offset, length) and raw slot; *n_rows: the appended rows. Returns the lists' length, -1 on a walk
// past its lists. The step and the prompt both walk through it, so they walk the engine one way.
static int ink2_walk(const gpu_ink2_step_app *app, int n, int loop_start, int part, int *ix, ink2_step_app_prog *ap,
                     int fin[3], int *n_rows) {
    int cur[INK2_MAX_APP_STEP], prev[INK2_MAX_APP_STEP], nb = 0, n_prev = 0, pre_nb = 0, n_app_rows = 0, nix = 0;
    int hs = ST_H1, hns = ST_H0;   // after the embedding's norm the engine's h is the second slab
    if (n + 1 > INK2_MAX_APP_STEP) return -1;
    for (int a = 0; a < n; a++) {
        const gpu_ink2_step_app *A = &app[a];
        ink2_step_app_prog *Q = &ap[a];
        Q->append = -1; Q->msg_n = 0; Q->restart = 0;
        if (A->loop && A->block == loop_start) {
            if (A->pass == 0) { Q->restart = 1; pre_nb = nb; }
            else {
                n_prev = nb - pre_nb - 1;
                if (n_prev < 0) return -1;
                for (int j = 0; j < n_prev; j++) prev[j] = cur[pre_nb + 1 + j];
                Q->restart = 2;   // last_h = h; h = pre_h (copied into h's slot)
                nb = pre_nb;
            }
        }
        if (A->loop && A->pass > 0) {
            Q->msg_off = nix; Q->msg_n = n_prev + 1;
            for (int j = 0; j < n_prev; j++) ix[nix++] = prev[j];
            ix[nix++] = part;
        }
        Q->x = hs; Q->y = hns;
        Q->attn_off = nix; Q->attn_n = A->block > 0 ? nb + 1 : 0;
        if (A->block > 0) { for (int j = 0; j < nb; j++) ix[nix++] = cur[j]; ix[nix++] = part; }
        Q->mlp_off = nix;
        for (int j = 0; j < nb; j++) ix[nix++] = cur[j];
        if (A->boundary) { Q->append = n_app_rows; ix[nix++] = n_app_rows; }
        ix[nix++] = part;
        Q->mlp_n = nix - Q->mlp_off;
        if (A->boundary) {
            if (nb >= INK2_MAX_APP_STEP) return -1;
            cur[nb++] = n_app_rows++;
        }
        Q->pre2_after = a + 2 == loop_start;
        const int t = hs; hs = hns; hns = t;
    }
    fin[0] = nix; fin[1] = nb + 1; fin[2] = hs;
    for (int j = 0; j < nb; j++) ix[nix++] = cur[j];
    ix[nix++] = part;
    *n_rows = n_app_rows;
    return nix;
}
bool gpu_ink2_step_set(gpu_ink2 *h, const gpu_ink2_step_plan *P) {
    if (!h || !P || !P->app || P->n_app <= 0 || P->H <= 0 || P->V <= 0 || P->conv_k < 2 || !h->f_dattn_ix || !h->f_rms ||
        !h->f_sconv || !h->f_cstore || !h->f_add || !h->f_softcap || !gpu_ink2_block_ok(h) || !gpu_ink2_route_ok(h) ||
        !h->f_gather_n || !h->f_swiglu_n || !h->f_scatter_pos || !h->f_msgnorm || !h->f_msgcomb)
        return false;
    pthread_mutex_lock(&h->mu);
    if (h->step) {   // one program a handle: the copy's instances share its plan
        const bool same = h->step->P.n_app == P->n_app && h->step->P.H == P->H && h->step->P.V == P->V;
        pthread_mutex_unlock(&h->mu);
        return same;
    }
    const int n = P->n_app, H = P->H;
    struct ink2_step_prog *S = calloc(1, sizeof *S);
    int *ix = malloc(sizeof(int) * (size_t)(n + 2) * (size_t)(3 * (n + 2) + 1)), nix = 0;
    bool ok = S && ix && cu.CtxSetCurrent(h->ctx) == 0;
    if (ok) {
        S->P = *P;
        S->app = malloc(sizeof *S->app * (size_t)n);
        S->ap = calloc((size_t)n, sizeof *S->ap);
        ok = S->app && S->ap;
    }
    if (ok) {
        memcpy(S->app, P->app, sizeof *S->app * (size_t)n);
        S->P.app = S->app;
        // the engine's walk, its partial at row n + 1 (after at most n + 1 appended rows, the engine's maxb)
        int fin[3], n_rows = 0;
        nix = ink2_walk(S->app, n, P->loop_start, n + 1, ix, S->ap, fin, &n_rows);
        ok = nix >= 0;
        if (ok) { S->final_off = fin[0]; S->final_n = fin[1]; S->final_x = fin[2]; S->n_norm = n + 2; }
    }
    const size_t fb = sizeof(float);
    if (!S || !ix) {
        free(ix);
        if (S) { free(S->app); free(S->ap); free(S); }
        pthread_mutex_unlock(&h->mu);
        return false;
    }
    S->SR = (size_t)(1 + INK2_XPAD) * (size_t)H;
    ok = ok && st_alloc(S, &S->ix, sizeof(int) * (size_t)nix) && cu.MemcpyHtoD(S->ix, ix, sizeof(int) * (size_t)nix) == 0;
    ok = ok && st_alloc(S, &S->raw, fb * S->SR * ST_NRAW) && cu.MemsetD8(S->raw, 0, fb * S->SR * ST_NRAW) == 0 &&
         st_alloc(S, &S->normed, fb * (size_t)S->n_norm * H) && st_alloc(S, &S->qkv, fb * 3 * S->SR) &&
         cu.MemsetD8(S->qkv, 0, fb * 3 * S->SR) == 0 &&
         st_alloc(S, &S->rd, fb * 3 * (size_t)H) && st_alloc(S, &S->gt, fb * 3 * (size_t)H) &&
         st_alloc(S, &S->msgs, fb * 4 * (size_t)H);
    CUdeviceptr *one[] = { &S->att, &S->res, &S->mi, &S->g2, &S->mo, &S->g3, &S->fin };
    for (size_t k = 0; ok && k < sizeof one / sizeof *one; k++) ok = st_alloc(S, one[k], fb * (size_t)H);
    ok = ok && st_alloc(S, &S->hn, fb * S->SR) && cu.MemsetD8(S->hn, 0, fb * S->SR) == 0 &&
         st_alloc(S, &S->logits, fb * (size_t)P->V);
    // the cores' scratch at one position, reserved here so a step grows nothing (the cores refuse a short buffer)
    int maxC = 0, maxR = 0, maxQ = 0, maxnh = 0, maxdr = 0, maxext = 0;
    for (int a = 0; a < n; a++) {
        const gpu_ink2_block *b = &S->app[a].blk;
        const int C = b->nkv * b->hd, R = b->nkv * b->K, Q = b->nh * b->hd;
        if (C > maxC) maxC = C;
        if (R > maxR) maxR = R;
        if (Q > maxQ) maxQ = Q;
        if (b->nh > maxnh) maxnh = b->nh;
        if (b->nh * b->dr > maxdr) maxdr = b->nh * b->dr;
        if (b->ext > maxext) maxext = b->ext;
    }
    ok = ok && ink2_grow(&h->blin, &h->blin_cap, fb * (size_t)maxC) && ink2_grow(&h->bdyn, &h->bdyn_cap, fb * (size_t)maxR) &&
         ink2_grow(&h->bk, &h->bk_cap, fb * (size_t)maxC) && ink2_grow(&h->bv, &h->bv_cap, fb * (size_t)maxC) &&
         ink2_grow(&h->brs, &h->brs_cap, fb * (size_t)maxdr) && ink2_grow(&h->bga, &h->bga_cap, fb * (size_t)maxQ) &&
         ink2_grow(&h->aq, &h->aq_cap, fb * (size_t)maxQ) && ink2_grow(&h->aatt, &h->aatt_cap, fb * (1 + (size_t)INK2_XPAD) * maxQ) &&
         ink2_grow(&h->arl, &h->arl_cap, fb * (size_t)maxnh * maxext) && ink2_grow(&h->ask, &h->ask_cap, fb * (size_t)maxnh) &&
         ink2_grow(&h->apos, &h->apos_cap, sizeof(int)) && ink2_msg_grow(h, 3, H, P->rank) &&
         ink2_route_grow(h, P->E, 1);
    {
        const size_t NC = (size_t)P->K, ni = 3 * NC + 2 + 3 * (NC / 16 + (size_t)P->E);
        ok = ok && ink2_grow(&h->exe, &h->exe_cap, fb * (NC + INK2_XPAD) * H) &&
             ink2_grow(&h->eact, &h->eact_cap, fb * (NC + INK2_XPAD) * 2 * (size_t)P->F) &&
             ink2_grow(&h->edn, &h->edn_cap, fb * NC * H) && ink2_grow(&h->ew, &h->ew_cap, fb * (NC + 1)) &&
             ink2_grow(&h->eint, &h->eint_cap, sizeof(int) * ni);
    }
    free(ix);
    if (ok) h->step = S;
    else if (S) { h->step = S; ink2_step_free(h); }
    pthread_mutex_unlock(&h->mu);
    return ok;
}
bool gpu_ink2_step_ready(const gpu_ink2 *h) { return h && h->step; }
// the allocations gpu_ink2_step_set makes for its program at this shape, in its order (the fit rounds each by the
// driver's rule; the stage-3 read's F1). The index list is its bound: the walk's lists never exceed it. Returns 16.
int gpu_ink2_step_sizes(int n_app, int H, int V, size_t out[16]) {
    if (n_app <= 0 || H <= 0 || V <= 0 || !out) return 0;
    const size_t fb = sizeof(float), SR = (size_t)(1 + INK2_XPAD) * (size_t)H, n = (size_t)n_app, h = (size_t)H;
    const size_t s[16] = { sizeof(int) * (n + 2) * (3 * (n + 2) + 1), fb * SR * ST_NRAW, fb * (n + 2) * h, fb * 3 * SR,
                           fb * 3 * h, fb * 3 * h, fb * 4 * h, fb * h, fb * h, fb * h, fb * h, fb * h, fb * h, fb * h,
                           fb * SR, fb * (size_t)V };
    memcpy(out, s, sizeof s);
    return 16;
}
// ================================================================ R4.48.47 stage A: the resident prompt's layout
// The prompt program is the step's at T positions (gpu_ink2_prompt below). Its regions, in floats, at program width Tp:
//   raw     4 slabs of [Tp][H]: the hidden state ping-pong, the pre-loop state, the previous pass's final state (the
//           step's ST_PRE2 is written by the step and read by none of the prompt's ops: the prompt keeps no copy)
//   normed  n_rows + 1 slabs of [Tp][H]: every appended block state normed once, then the partial's (the walk's `part`)
//   act     the rows of one application (res, mi, mo, g3 [Tp][H]; g2 [Tp + XPAD][H], a product's input), then after the
//           last the head's (fin [Tp][H], hn [Tp + XPAD][H], the logits of head_cols columns): in the attention core's
//           relative-bank scratch (arl), which is dead outside the block core, when it is large enough
//   rdp     a read's pack [Tp][max_list][H] (the listed states for k_ink2_depth_attn), then the loop's fourth message
//           role [Tp][H]: in the expert body's scratch (exe), dead outside the moe core, when it is large enough
// The rest live in buffers the fit already charges: the block's inputs and output (bxq / bxk / bxv / bout), the reads'
// rows and the message step's (mx, mm, mout). A region its scratch cannot hold is allocated, and counted.
// TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PROMPT_HEAD_COLS: the head's columns a piece of a keep-all prompt (default 16), so
// the rows are shown not to depend on the piece.
static int ink2_prompt_head_cols(int Tp) {
    const char *v = getenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_HEAD_COLS");
    int c = v && *v ? atoi(v) : 16;
    if (c < 1) c = 1;
    return c < Tp ? c : Tp;
}
#define INK2_PROMPT_RAW 4   // the raw slabs: ST_H0, ST_H1, ST_PRE, and ST_LAST in ST_PRE2's place
typedef struct {
    size_t raw, normed, act, rdp;   // floats
    int nix, n_rows, max_list, head_cols;
    bool act_own, rdp_own;          // allocated (true) or in arl / exe
} ink2_prompt_layout;
// the walk with its partial at row n_rows (the appended slabs packed), and the regions at width Tp; h NULL: no scratch
// to alias. ix ((n + 2) x (3 (n + 2) + 1) ints) and ap[n] receive the walk. False: a walk past its lists.
static bool ink2_prompt_layout_of(const gpu_ink2 *h, const gpu_ink2_step_app *app, int n, int loop_start, int H, int V,
                                  int Tp, int *ix, ink2_step_app_prog *ap, int fin[3], ink2_prompt_layout *L) {
    int n_rows = 0;
    if (n <= 0 || H <= 0 || V <= 0 || Tp <= 0 || ink2_walk(app, n, loop_start, n + 1, ix, ap, fin, &n_rows) < 0) return false;
    const int nix = ink2_walk(app, n, loop_start, n_rows, ix, ap, fin, &n_rows);
    if (nix < 0) return false;
    int ml = fin[1];
    for (int a = 0; a < n; a++) {
        if (ap[a].attn_n > ml) ml = ap[a].attn_n;
        if (ap[a].mlp_n > ml) ml = ap[a].mlp_n;
        if (ap[a].msg_n > ml) ml = ap[a].msg_n;
    }
    const size_t tp = (size_t)Tp, hh = (size_t)H, xp = (size_t)INK2_XPAD;
    L->nix = nix; L->n_rows = n_rows; L->max_list = ml; L->head_cols = ink2_prompt_head_cols(Tp);
    L->raw = (size_t)INK2_PROMPT_RAW * tp * hh;
    L->normed = ((size_t)n_rows + 1) * tp * hh;
    const size_t act_app = (5 * tp + xp) * hh, act_head = (2 * tp + xp) * hh + (size_t)L->head_cols * (size_t)V;
    L->act = act_app > act_head ? act_app : act_head;
    L->rdp = ((size_t)ml + 1) * tp * hh;
    L->act_own = !h || h->arl_cap < sizeof(float) * L->act;
    L->rdp_own = !h || h->exe_cap < sizeof(float) * L->rdp;
    return true;
}
// the kernels and the driver entry the resident prompt's program takes (the step's, at T, and the 2-D copy)
bool gpu_ink2_prompt_ok(const gpu_ink2 *h) {
    return h && cu.Memcpy2D && h->f_rms && h->f_dattn && h->f_sconv && h->f_cstore && h->f_add && h->f_softcap &&
           gpu_ink2_block_ok(h) && gpu_ink2_route_ok(h) && h->f_msgnorm && h->f_msgcomb && gpu_ink2_experts_ok(h);
}
int gpu_ink2_prompt_sizes(const gpu_ink2 *h, const gpu_ink2_step_app *app, int n_app, int loop_start, int H, int V, int Tp,
                          size_t out[4]) {
    if (!app || !out || n_app <= 0 || n_app + 1 > INK2_MAX_APP_STEP) return 0;
    int *ix = malloc(sizeof(int) * (size_t)(n_app + 2) * (size_t)(3 * (n_app + 2) + 1)), fin[3];
    ink2_step_app_prog *ap = calloc((size_t)n_app, sizeof *ap);
    ink2_prompt_layout L;
    const bool ok = ix && ap && ink2_prompt_layout_of(h, app, n_app, loop_start, H, V, Tp, ix, ap, fin, &L);
    free(ix); free(ap);
    if (!ok) return 0;
    const size_t fb = sizeof(float);
    int k = 0;
    out[k++] = fb * L.raw;
    out[k++] = fb * L.normed;
    if (L.act_own) out[k++] = fb * L.act;
    if (L.rdp_own) out[k++] = fb * L.rdp;
    return k;
}
// TEST-ONLY (gpu.h): the program's allocations as gpu_ink2_step_set made them (the index list at its real length),
// and a device tensor's bytes
int gpu_ink2_test_step_allocs(gpu_ink2 *h, size_t out[16]) {
    if (!h || !out) return -1;
    pthread_mutex_lock(&h->mu);
    const int n = h->step ? h->step->n_alloc : 0;
    if (h->step) memcpy(out, h->step->alloc, sizeof(size_t) * (size_t)n);
    pthread_mutex_unlock(&h->mu);
    return n;
}
size_t gpu_ink2_test_tensor_bytes(gpu_ink2 *h, int i) {
    if (!h || i < 0 || i >= h->n) return 0;
    return h->t[i].bytes + sizeof(float) * (size_t)h->t[i].n_scale;
}
// one host transfer of the step, counted (in_app: inside the applications' loop, the bar's per-application count)
static bool st_htod(gpu_ink2 *h, CUdeviceptr d, const void *s, size_t b, bool in_app) {
    h->n_step_xfer++; if (in_app) h->n_step_app_xfer++;
    return cu.MemcpyHtoD(d, s, b) == 0;
}
static bool st_dtoh(gpu_ink2 *h, void *d, CUdeviceptr s, size_t b, bool in_app) {
    h->n_step_xfer++; if (in_app) h->n_step_app_xfer++;
    return cu.MemcpyDtoH(d, s, b) == 0;
}
static bool st_rms(gpu_ink2 *h, CUdeviceptr x, CUdeviceptr wt, CUdeviceptr y, int H, float eps) {
    int one = 1;
    void *p[] = { &x, &wt, &y, &one, &H, &eps };
    KPARAMS_CHECK(k_ink2_rms_rows, p);
    return cu.LaunchKernel(h->f_rms, 1, 1, 1, INK2_NORM_THREADS, 1, 1, 0, NULL, p, NULL) == 0;
}
// R4.48.9.3: k_ink2_depth_attn_ix's tile for n_kv states: the largest multiple of 32 (at most 1024, at least 32) whose
// shared memory (n_kv scores, a tile of q, n_kv padded tiles) stays within 12,000 floats, under the 48 KiB a launch
// takes without opting in (n_kv at its most, INK2_MAX_APP_STEP + 1: 35,080 bytes at the floor of 32)
static int ink2_dattn_tile(int nkv) {
    int t = ((12000 - nkv) / (nkv + 1) - 1) / 32 * 32;
    return t < 32 ? 32 : t > 1024 ? 1024 : t;
}
static size_t ink2_dattn_smem(int nkv, int tile) {
    return sizeof(float) * ((size_t)nkv + (size_t)tile + (size_t)nkv * (size_t)(tile + 1));
}
// a depth read at one position: the partial normed into row PART, then the queries over the listed normed rows
static bool st_read(gpu_ink2 *h, const struct ink2_step_prog *S, CUdeviceptr q, int nq, CUdeviceptr partial, int off,
                    int nkv, CUdeviceptr out) {
    const size_t fb = sizeof(float);
    int H = S->P.H, ois = S->P.H, tile = ink2_dattn_tile(nkv);
    CUdeviceptr nrm = S->normed, part = S->normed + fb * (size_t)(S->n_norm - 1) * H, lst = S->ix + sizeof(int) * (size_t)off;
    float sc = S->P.read_scale;
    void *pa[] = { &q, &nrm, &lst, &out, &nq, &nkv, &H, &sc, &ois, &tile };
    KPARAMS_CHECK(k_ink2_depth_attn_ix, pa);
    return st_rms(h, partial, 0, part, H, 1e-6f) &&
           cu.LaunchKernel(h->f_dattn_ix, (unsigned)nq, 1, 1, 256, 1, 1, (unsigned)ink2_dattn_smem(nkv, tile), NULL, pa,
                           NULL) == 0;
}
// R4.48.9.3 TEST-ONLY (gpu.h): the step's indexed depth read over host arrays: the n_pool states normed on the device
// (k_ink2_rms_rows, unweighted, eps 1e-6, as the step norms each when written), then k_ink2_depth_attn_ix at its tile
// (ink2_dattn_tile) for the nq queries over the n_kv rows the list ix names; out [nq][H]
bool gpu_ink2_test_depth_attn_ix(gpu_ink2 *h, const float *q, int nq, const float *states, int n_pool, const int *ix,
                                 int n_kv, int H, float scale, float *out) {
    if (!h || !h->f_rms || !h->f_dattn_ix || nq <= 0 || n_pool <= 0 || n_kv <= 0 || n_kv > INK2_MAX_APP_STEP + 1 ||
        H <= 0 || !q || !states || !ix || !out)
        return false;
    for (int j = 0; j < n_kv; j++) if (ix[j] < 0 || ix[j] >= n_pool) return false;
    const size_t ns = (size_t)n_pool * H;
    int rows = n_pool, tile = ink2_dattn_tile(n_kv), ois = H;
    float eps = 1e-6f;
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    CUdeviceptr dq = ok ? d1d_put(q, (size_t)nq * H) : 0, ds = ok ? d1d_put(states, ns) : 0, dn = ok ? d1d_put(NULL, ns) : 0,
                dout = ok ? d1d_put(NULL, (size_t)nq * H) : 0, dix = 0, nul = 0;
    ok = ok && dq && ds && dn && dout && cu.MemAlloc(&dix, sizeof(int) * (size_t)n_kv) == 0 &&
         cu.MemcpyHtoD(dix, ix, sizeof(int) * (size_t)n_kv) == 0;
    void *pr[] = { &ds, &nul, &dn, &rows, &H, &eps };
    KPARAMS_CHECK(k_ink2_rms_rows, pr);
    void *pa[] = { &dq, &dn, &dix, &dout, &nq, &n_kv, &H, &scale, &ois, &tile };
    KPARAMS_CHECK(k_ink2_depth_attn_ix, pa);
    ok = ok && cu.LaunchKernel(h->f_rms, (unsigned)rows, 1, 1, INK2_NORM_THREADS, 1, 1, 0, NULL, pr, NULL) == 0 &&
         cu.LaunchKernel(h->f_dattn_ix, (unsigned)nq, 1, 1, 256, 1, 1, (unsigned)ink2_dattn_smem(n_kv, tile), NULL, pa,
                         NULL) == 0 &&
         cu.MemcpyDtoH(out, dout, sizeof(float) * (size_t)nq * H) == 0;
    CUdeviceptr fr[5] = { dq, ds, dn, dout, dix };
    for (int k = 0; k < 5; k++) if (fr[k]) cu.MemFree(fr[k]);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// the post convolution k of application a at one position: y = conv(x) over its device history, then the store
static bool st_conv(gpu_ink2 *h, gpu_ink2_kv *kv, const struct ink2_step_prog *S, int a, int k, int p0, CUdeviceptr x,
                    CUdeviceptr y) {
    CUdeviceptr cw = h->t[S->app[a].i_conv[k]].rows, hist = ink2_kv_post(kv, a, k);
    int C = S->P.H, K = S->P.conv_k, T = 1, pp = p0;
    float div = (float)sqrt((double)(K + 1));   // the host's ink2_short_conv
    void *ps[] = { &cw, &x, &y, &hist, &C, &K, &T, &pp, &div };
    KPARAMS_CHECK(k_ink2_short_conv, ps);
    void *pt[] = { &hist, &x, &C, &K, &T, &pp };
    KPARAMS_CHECK(k_ink2_conv_store, pt);
    return cu.LaunchKernel(h->f_sconv, (unsigned)((C + 127) / 128), 1, 1, 128, 1, 1, 0, NULL, ps, NULL) == 0 &&
           cu.LaunchKernel(h->f_cstore, (unsigned)((C + 127) / 128), 1, 1, 128, 1, 1, 0, NULL, pt, NULL) == 0;
}
static bool st_add(gpu_ink2 *h, CUdeviceptr a, CUdeviceptr b, CUdeviceptr out, int n) {
    void *p[] = { &a, &b, &out, &n };
    KPARAMS_CHECK(k_ink2_add, p);
    return cu.LaunchKernel(h->f_add, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, p, NULL) == 0;
}
static bool st_copy(CUdeviceptr d, CUdeviceptr s, size_t floats) { return cu.MemcpyDtoD(d, s, sizeof(float) * floats) == 0; }
bool gpu_ink2_step(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, const float *emb_row, float *logits) {
    if (!h || !h->step || !kv || kv->h != h || !kv->post || p0 < 0 || !emb_row || !logits) return false;
    const struct ink2_step_prog *S = h->step;
    const gpu_ink2_step_plan *P = &S->P;
    const int H = P->H, n = P->n_app;
    if (kv->n_app != n || kv->post_H != H || kv->post_rows != P->conv_k - 1) return false;
    const size_t fb = sizeof(float);
#define RAW(s_) (S->raw + fb * S->SR * (size_t)(s_))
#define TEN(i_) (h->t[(i_)].rows)
    // F1: ONE lock for the whole step (the cores use the handle's scratch, which every slot shares)
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    // the step's inputs: the embedding row (host-dequantized, as the engine) and the position (the cores' apos)
    h->apos_n = 0;   // (a2): the step writes h->apos itself
    ok = ok && st_htod(h, RAW(ST_H0), emb_row, fb * (size_t)H, false) && st_htod(h, h->apos, &p0, sizeof(int), false);
    ok = ok && st_rms(h, RAW(ST_H0), TEN(P->i_embed_norm), RAW(ST_H1), H, P->eps) && st_copy(RAW(ST_PRE2), RAW(ST_H1), (size_t)H);
    for (int a = 0; ok && a < n; a++) {
        const gpu_ink2_step_app *A = &S->app[a];
        const ink2_step_app_prog *Q = &S->ap[a];
        if (Q->restart == 1) ok = st_copy(RAW(ST_PRE), RAW(Q->x), (size_t)H);
        else if (Q->restart == 2)
            ok = st_copy(RAW(ST_LAST), RAW(Q->x), (size_t)H) &&
                 st_copy(RAW(Q->x), RAW(ST_PRE), (size_t)H);   // (the INK2_MISWIRE_RESTART control is not taken here)
        const bool msg = A->loop && A->pass > 0;
        if (ok && msg)   // the message input: 4 queries of this loop layer over the previous pass's states + last_h
            ok = st_read(h, S, TEN(P->i_msg_q) + fb * (size_t)(A->block - P->loop_start) * 4 * H, 4, RAW(ST_LAST),
                         Q->msg_off, Q->msg_n, S->msgs);
        const CUdeviceptr x = RAW(Q->x), y = RAW(Q->y);
        // 1. the attention inputs: attention_input (1 or 3 queries), or at layer 0 x itself (q = k = v = x)
        if (ok && A->block > 0) ok = st_read(h, S, TEN(A->i_read_q), A->n_read, x, Q->attn_off, Q->attn_n, S->rd);
        else for (int r = 0; ok && r < A->n_read; r++) ok = st_copy(S->rd + fb * (size_t)r * H, x, (size_t)H);
        // 2. the q / k / v message gates (the sliding layer's one read for all three), then the input norms
        if (ok && msg) {
            for (int r = A->n_read; ok && r < 3; r++) ok = st_copy(S->rd + fb * (size_t)r * H, S->rd, (size_t)H);
            ok = ok && ink2_msg_core(h, 3, 1, H, P->rank, P->eps, A->gate, S->rd, S->msgs, S->gt);
            for (int r = 0; ok && r < 3; r++)
                ok = st_rms(h, S->gt + fb * (size_t)r * H, TEN(A->i_norm[A->global ? r : 0]), S->qkv + fb * S->SR * (size_t)r,
                            H, P->eps);
        } else if (ok) {
            for (int r = 0; ok && r < (A->global ? 3 : 1); r++)
                ok = st_rms(h, S->rd + fb * (size_t)r * H, TEN(A->i_norm[r]), S->qkv + fb * S->SR * (size_t)r, H, P->eps);
        }
        // 3. the attention block (a sliding layer without messages: one input for q, k and v), post_attention_conv
        const bool three = A->global || msg;
        ok = ok && ink2_block_core(h, kv, a, &A->blk, 1, p0, S->qkv, three ? S->qkv + fb * S->SR : S->qkv,
                                   three ? S->qkv + fb * 2 * S->SR : S->qkv, S->att, false) &&
             st_conv(h, kv, S, a, 0, p0, S->att, S->res);
        // 4. the residual, or at a block boundary x appended to the block states (its normed row)
        if (ok && Q->append >= 0) ok = st_rms(h, x, 0, S->normed + fb * (size_t)Q->append * H, H, 1e-6f);
        else if (ok) ok = st_add(h, x, S->res, S->res, H);
        // 5. mlp_input, (later passes) the mlp gate, post_attention_layernorm, the experts, post_mlp_conv, the out
        ok = ok && st_read(h, S, TEN(A->i_mlp_q), 1, S->res, Q->mlp_off, Q->mlp_n, S->mi);
        CUdeviceptr mi = S->mi;
        if (ok && msg) { ok = ink2_msg_core(h, 1, 1, H, P->rank, P->eps, &A->gate[3], S->mi, S->msgs + fb * 3 * (size_t)H, S->gt); mi = S->gt; }
        ok = ok && st_rms(h, mi, TEN(A->i_post_norm), S->g2, H, P->eps) &&
             ink2_route_experts_core(h, A->ir, P->route_scale, P->K, A->i13, A->i2, A->t13, A->t2, A->rb13, A->rb2, H,
                                     P->F, P->E, 1, S->g2, TEN(A->i_br), A->f13 ? h->t[A->i13].scale : 0,
                                     A->f2 ? h->t[A->i2].scale : 0, P->gate_cap, P->up_cap, false, S->mo, true) &&
             st_conv(h, kv, S, a, 1, p0, S->mo, S->g3) && st_add(h, S->res, S->g3, y, H);
        if (ok && Q->pre2_after) ok = st_copy(RAW(ST_PRE2), y, (size_t)H);
    }
    // final_input over the block states and the last hidden state, model.norm, the head, the softcap; the row down
    ok = ok && st_read(h, S, TEN(P->i_final_q), 1, RAW(S->final_x), S->final_off, S->final_n, S->fin) &&
         st_rms(h, S->fin, TEN(P->i_norm), S->hn, H, P->eps) &&
         ink2_mv_cols(h, P->t_head, TEN(P->i_head), 0, H, P->V, 1, S->hn, S->logits, 1.0f);
    if (ok) {
        int V = P->V;
        float cap = P->final_cap;
        CUdeviceptr lg = S->logits;
        void *p[] = { &lg, &V, &cap };
        KPARAMS_CHECK(k_ink2_softcap, p);
        ok = cu.LaunchKernel(h->f_softcap, (unsigned)((V + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, p, NULL) == 0 &&
             st_dtoh(h, logits, S->logits, fb * (size_t)P->V, false);   // the null stream: after every launch above
    }
    if (ok) h->n_steps++;
    pthread_mutex_unlock(&h->mu);
#undef RAW
#undef TEN
    return ok;
}
// TEST-ONLY (gpu.h): the steps run, their host transfers, and those inside the applications' loop (want 0)
void gpu_ink2_test_step_stats(gpu_ink2 *h, long out[3]) {
    if (!h || !out) return;
    pthread_mutex_lock(&h->mu);
    out[0] = h->n_steps; out[1] = h->n_step_xfer; out[2] = h->n_step_app_xfer;
    pthread_mutex_unlock(&h->mu);
}
// ================================================================ R4.48.47 stage A: the resident prompt (gpu.h)
// The decode step's program (gpu_ink2_step above) at T positions, operation for operation: each core at its own T
// argument (the block core, the message core, the router and the T > 1 expert body with its segment tiles), the norms,
// the convolutions and the adds over T rows, and the depth reads through the multi-position k_ink2_depth_attn over a
// pack of the listed normed states ([T][n][H], packed by 2-D device copies; k_ink2_depth_attn_ix is not used). The walk
// is the step's (ink2_walk), its normed rows packed (the partial at row n_rows). Regions: ink2_prompt_layout_of.
struct ink2_prompt_prog {
    gpu_ink2_step_plan P;
    gpu_ink2_step_app *app;            // the plan's copy
    ink2_step_app_prog *ap;            // [n_app]
    int *hix;                          // the reads' lists, on the host: a read's pack is host-issued copies
    int Tp, fin[3];                    // the width; the final read (offset, length, raw slot)
    ink2_prompt_layout L;
    CUdeviceptr raw, normed, act, rdp; // act / rdp in the handle's arl / exe unless L.act_own / L.rdp_own
    size_t alloc[4];                   // the program's allocations as made
    int n_alloc;
    bool poison;                       // TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PROMPT_POISON=1 (gpu_ink2_prompt_set)
};
static void ink2_prompt_free(gpu_ink2 *h) {
    struct ink2_prompt_prog *S = h->prompt;
    if (!S) return;
    if (S->raw) cu.MemFree(S->raw);
    if (S->normed) cu.MemFree(S->normed);
    if (S->L.act_own && S->act) cu.MemFree(S->act);
    if (S->L.rdp_own && S->rdp) cu.MemFree(S->rdp);
    free(S->app); free(S->ap); free(S->hix); free(S);
    h->prompt = NULL;
}
static bool pr_alloc(struct ink2_prompt_prog *S, CUdeviceptr *p, size_t bytes) {
    if (ink2_mem_alloc(p, bytes) != 0) { *p = 0; return false; }
    if (S->n_alloc < 4) S->alloc[S->n_alloc++] = bytes;
    return true;
}
bool gpu_ink2_prompt_set(gpu_ink2 *h, const gpu_ink2_step_plan *P, int Tp) {
    if (!h || !P || !P->app || P->n_app <= 0 || P->H <= 0 || P->V <= 0 || P->conv_k < 2 || Tp < 2 || !gpu_ink2_prompt_ok(h))
        return false;
    pthread_mutex_lock(&h->mu);
    if (h->prompt) {   // one program a handle: the copy's instances share it
        const bool same = h->prompt->P.n_app == P->n_app && h->prompt->P.H == P->H && h->prompt->P.V == P->V &&
                          h->prompt->Tp == Tp;
        pthread_mutex_unlock(&h->mu);
        return same;
    }
    const int n = P->n_app, H = P->H;
    const size_t fb = sizeof(float), tp = (size_t)Tp, hh = (size_t)H, xp = (size_t)INK2_XPAD;
    struct ink2_prompt_prog *S = calloc(1, sizeof *S);
    bool ok = S && cu.CtxSetCurrent(h->ctx) == 0;
    if (ok) {
        S->P = *P;
        S->Tp = Tp;
        S->app = malloc(sizeof *S->app * (size_t)n);
        S->ap = calloc((size_t)n, sizeof *S->ap);
        S->hix = malloc(sizeof(int) * (size_t)(n + 2) * (size_t)(3 * (n + 2) + 1));
        ok = S->app && S->ap && S->hix;
    }
    if (ok) {
        memcpy(S->app, P->app, sizeof *S->app * (size_t)n);
        S->P.app = S->app;
        ok = ink2_prompt_layout_of(h, S->app, n, P->loop_start, H, P->V, Tp, S->hix, S->ap, S->fin, &S->L);
    }
    // the buffers the program writes that the fit charges already: the block's inputs (with their padding) and
    // output, the reads' and the messages' rows (3 roles), the positions; a short one keeps today's route
    ok = ok && h->bxq_cap >= fb * (tp + xp) * hh && h->bxk_cap >= fb * (tp + xp) * hh && h->bxv_cap >= fb * (tp + xp) * hh &&
         h->bout_cap >= fb * tp * hh && h->mx_cap >= fb * 3 * tp * hh && h->mm_cap >= fb * 3 * tp * hh &&
         h->mout_cap >= fb * 3 * tp * hh && h->apos_cap >= sizeof(int) * tp;
    ok = ok && pr_alloc(S, &S->raw, fb * S->L.raw) && pr_alloc(S, &S->normed, fb * S->L.normed);
    ok = ok && (S->L.act_own ? pr_alloc(S, &S->act, fb * S->L.act) : (S->act = h->arl) != 0);
    ok = ok && (S->L.rdp_own ? pr_alloc(S, &S->rdp, fb * S->L.rdp) : (S->rdp = h->exe) != 0);
    if (S) {
        const char *pv = getenv("RUNNER_INKLING2_CUDA_TEST_PROMPT_POISON");
        S->poison = pv && !strcmp(pv, "1");
    }
    if (ok) h->prompt = S;
    else if (S) { h->prompt = S; ink2_prompt_free(h); }
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// the program's allocations as made (TEST-ONLY, gpu.h: the allocated-against-fit witness), and its counters
int gpu_ink2_test_prompt_allocs(gpu_ink2 *h, size_t out[4]) {
    if (!h || !out) return -1;
    pthread_mutex_lock(&h->mu);
    const int n = h->prompt ? h->prompt->n_alloc : 0;
    if (h->prompt) memcpy(out, h->prompt->alloc, sizeof(size_t) * (size_t)n);
    pthread_mutex_unlock(&h->mu);
    return n;
}
long gpu_ink2_test_attn_tiles(gpu_ink2 *h) { (void)h; return __atomic_load_n(&g_ink2_attn_tiles, __ATOMIC_RELAXED); }
long gpu_ink2_test_attn_dcores(gpu_ink2 *h) { (void)h; return __atomic_load_n(&g_ink2_attn_dcores, __ATOMIC_RELAXED); }
long gpu_ink2_test_attn_dcws(gpu_ink2 *h) { (void)h; return __atomic_load_n(&g_ink2_attn_dcws, __ATOMIC_RELAXED); }
long gpu_ink2_test_dense_rbs(gpu_ink2 *h) { (void)h; return __atomic_load_n(&g_ink2_dense_rbs, __ATOMIC_RELAXED); }
long gpu_ink2_test_dense_groups(gpu_ink2 *h) { (void)h; return __atomic_load_n(&g_ink2_dense_groups, __ATOMIC_RELAXED); }
void gpu_ink2_test_upload_merges(gpu_ink2 *h, long out[3]) {
    (void)h;
    for (int k = 0; out && k < 3; k++) out[k] = __atomic_load_n(&g_ink2_up_merges[k], __ATOMIC_RELAXED);
}
long gpu_ink2_test_attn_pcores(gpu_ink2 *h) { (void)h; return __atomic_load_n(&g_ink2_attn_pcores, __ATOMIC_RELAXED); }
void gpu_ink2_test_prompt_stats(gpu_ink2 *h, long out[3]) {
    if (!h || !out) return;
    pthread_mutex_lock(&h->mu);
    out[0] = h->n_prompts; out[1] = h->n_prompt_copies; out[2] = h->n_prompt_app_xfer;
    pthread_mutex_unlock(&h->mu);
}
static bool pr_rms(gpu_ink2 *h, CUdeviceptr x, CUdeviceptr wt, CUdeviceptr y, int rows, int H, float eps) {
    void *p[] = { &x, &wt, &y, &rows, &H, &eps };
    KPARAMS_CHECK(k_ink2_rms_rows, p);
    return cu.LaunchKernel(h->f_rms, (unsigned)rows, 1, 1, INK2_NORM_THREADS, 1, 1, 0, NULL, p, NULL) == 0;
}
// a read's states: the partial's T rows normed (unweighted, eps 1e-6) into the partial's slab, then the n listed slabs'
// first T rows into the pack as [T][n][H], one 2-D copy a listed slab
static bool pr_pack(gpu_ink2 *h, struct ink2_prompt_prog *S, int T, CUdeviceptr partial, int off, int nkv) {
    const size_t fb = sizeof(float), H = (size_t)S->P.H, slab = (size_t)S->Tp * H;
    bool ok = pr_rms(h, partial, 0, S->normed + fb * slab * (size_t)S->L.n_rows, T, (int)H, 1e-6f);
    for (int j = 0; ok && j < nkv; j++) {
        cu_memcpy2d c;
        memset(&c, 0, sizeof c);
        c.srcMemoryType = 2; c.srcDevice = S->normed + fb * slab * (size_t)S->hix[off + j]; c.srcPitch = fb * H;
        c.dstMemoryType = 2; c.dstDevice = S->rdp + fb * (size_t)j * H; c.dstPitch = fb * (size_t)nkv * H;
        c.WidthInBytes = fb * H; c.Height = (size_t)T;
        ok = cu.Memcpy2D(&c) == 0;
        h->n_prompt_copies++;
    }
    return ok;
}
// the nq queries over the pack (n states) at T positions; out[i * ois + t * H + h]
static bool pr_attend(gpu_ink2 *h, const struct ink2_prompt_prog *S, int T, CUdeviceptr q, int nq, int nkv,
                      CUdeviceptr out, int ois) {
    CUdeviceptr pk = S->rdp;
    int H = S->P.H, nq_ = nq, nk = nkv, oi = ois, ot = S->P.H;
    float sc = S->P.read_scale;
    void *pa[] = { &q, &pk, &out, &nq_, &nk, &H, &sc, &oi, &ot };
    KPARAMS_CHECK(k_ink2_depth_attn, pa);
    return cu.LaunchKernel(h->f_dattn, (unsigned)nq, (unsigned)T, 1, 256, 1, 1, (unsigned)(sizeof(float) * (size_t)nkv),
                           NULL, pa, NULL) == 0;
}
// the post convolution k of application a at T positions: y = conv(x) over its device history, then the store
static bool pr_conv(gpu_ink2 *h, gpu_ink2_kv *kv, const struct ink2_prompt_prog *S, int a, int k, int p0, int T,
                    CUdeviceptr x, CUdeviceptr y) {
    CUdeviceptr cw = h->t[S->app[a].i_conv[k]].rows, hist = ink2_kv_post(kv, a, k);
    int C = S->P.H, K = S->P.conv_k, TT = T, pp = p0;
    float div = (float)sqrt((double)(K + 1));   // the host's ink2_short_conv
    const int ns = T < K - 1 ? T : K - 1;
    void *ps[] = { &cw, &x, &y, &hist, &C, &K, &TT, &pp, &div };
    KPARAMS_CHECK(k_ink2_short_conv, ps);
    void *pt[] = { &hist, &x, &C, &K, &TT, &pp };
    KPARAMS_CHECK(k_ink2_conv_store, pt);
    return cu.LaunchKernel(h->f_sconv, (unsigned)((C + 127) / 128), (unsigned)T, 1, 128, 1, 1, 0, NULL, ps, NULL) == 0 &&
           cu.LaunchKernel(h->f_cstore, (unsigned)((C + 127) / 128), (unsigned)ns, 1, 128, 1, 1, 0, NULL, pt, NULL) == 0;
}
// TEST-ONLY (the extra aliases' proof): a scratch region overwritten (NaN bytes) when its owning core returns
static bool pr_poison(const struct ink2_prompt_prog *S, CUdeviceptr d, size_t bytes) {
    return !S->poison || !d || cu.MemsetD8(d, 0xFF, bytes) == 0;
}
bool gpu_ink2_prompt(gpu_ink2 *h, gpu_ink2_kv *kv, int p0, int T, const float *emb_rows, float *logits, int last_only) {
    if (!h || !h->prompt || !kv || kv->h != h || !kv->post || p0 < 0 || T < 2 || !emb_rows) return false;
    struct ink2_prompt_prog *S = h->prompt;
    const gpu_ink2_step_plan *P = &S->P;
    const int H = P->H, n = P->n_app;
    if (T > S->Tp || kv->n_app != n || kv->post_H != H || kv->post_rows != P->conv_k - 1) return false;
    const size_t fb = sizeof(float), TH = (size_t)T * H, slab = (size_t)S->Tp * H, xp = (size_t)INK2_XPAD;
    int *pos = malloc(sizeof(int) * (size_t)T);
    if (!pos) return false;
    for (int t = 0; t < T; t++) pos[t] = p0 + t;
    // the raw slots: ST_LAST in ST_PRE2's place (the prompt writes no pre-pre-loop copy: no op of it reads one)
#define PRAW(s_) (S->raw + fb * slab * (size_t)((s_) == ST_LAST ? ST_PRE2 : (s_)))
#define PTEN(i_) (h->t[(i_)].rows)
    const CUdeviceptr res = S->act, mi = S->act + fb * slab, mo = S->act + fb * 2 * slab, g3 = S->act + fb * 3 * slab,
                      g2 = S->act + fb * 4 * slab;
    const CUdeviceptr m3 = S->rdp + fb * slab * (size_t)S->L.max_list;   // the fourth message role
    const CUdeviceptr qkv[3] = { h->bxq, h->bxk, h->bxv };
    // ONE lock for the whole prompt (the cores use the handle's scratch, which every slot shares)
    pthread_mutex_lock(&h->mu);
    bool ok = cu.CtxSetCurrent(h->ctx) == 0;
    h->apos_n = 0;   // (a2): the resident prompt writes h->apos itself
    ok = ok && cu.MemcpyHtoD(PRAW(ST_H0), emb_rows, fb * TH) == 0 &&
         cu.MemcpyHtoD(h->apos, pos, sizeof(int) * (size_t)T) == 0;
    ok = ok && pr_rms(h, PRAW(ST_H0), PTEN(P->i_embed_norm), PRAW(ST_H1), T, H, P->eps);
    for (int a = 0; ok && a < n; a++) {
        const gpu_ink2_step_app *A = &S->app[a];
        const ink2_step_app_prog *Q = &S->ap[a];
        if (Q->restart == 1) ok = st_copy(PRAW(ST_PRE), PRAW(Q->x), TH);
        else if (Q->restart == 2) ok = st_copy(PRAW(ST_LAST), PRAW(Q->x), TH) && st_copy(PRAW(Q->x), PRAW(ST_PRE), TH);
        const bool msg = A->loop && A->pass > 0;
        if (ok && msg) {   // the message input: 4 queries over the previous pass's states + last_h (roles 0-2, then 3)
            const CUdeviceptr q = PTEN(P->i_msg_q) + fb * (size_t)(A->block - P->loop_start) * 4 * H;
            ok = pr_pack(h, S, T, PRAW(ST_LAST), Q->msg_off, Q->msg_n) &&
                 pr_attend(h, S, T, q, 3, Q->msg_n, h->mm, (int)TH) &&
                 pr_attend(h, S, T, q + fb * 3 * (size_t)H, 1, Q->msg_n, m3, (int)TH);
        }
        const CUdeviceptr x = PRAW(Q->x), y = PRAW(Q->y), rd = h->mx;
        // 1. the attention inputs: attention_input (1 or 3 queries), or at layer 0 x itself
        if (ok && A->block > 0)
            ok = pr_pack(h, S, T, x, Q->attn_off, Q->attn_n) &&
                 pr_attend(h, S, T, PTEN(A->i_read_q), A->n_read, Q->attn_n, rd, (int)TH);
        else for (int r = 0; ok && r < A->n_read; r++) ok = st_copy(rd + fb * (size_t)r * TH, x, TH);
        // 2. the q / k / v message gates (the sliding layer's one read for all three), then the input norms
        if (ok && msg) {
            for (int r = A->n_read; ok && r < 3; r++) ok = st_copy(rd + fb * (size_t)r * TH, rd, TH);
            ok = ok && ink2_msg_core(h, 3, T, H, P->rank, P->eps, A->gate, rd, h->mm, h->mout);
            for (int r = 0; ok && r < 3; r++)
                ok = pr_rms(h, h->mout + fb * (size_t)r * TH, PTEN(A->i_norm[A->global ? r : 0]), qkv[r], T, H, P->eps);
        } else if (ok) {
            for (int r = 0; ok && r < (A->global ? 3 : 1); r++)
                ok = pr_rms(h, rd + fb * (size_t)r * TH, PTEN(A->i_norm[r]), qkv[r], T, H, P->eps);
        }
        // 3. the attention block (a sliding layer without messages: one input for q, k and v), post_attention_conv
        const bool three = A->global || msg;
        ok = ok && ink2_block_core(h, kv, a, &A->blk, T, p0, qkv[0], three ? qkv[1] : qkv[0], three ? qkv[2] : qkv[0],
                                   h->bout, false) &&
             pr_poison(S, h->arl, h->arl_cap) && pr_conv(h, kv, S, a, 0, p0, T, h->bout, res);
        // 4. the residual, or at a block boundary x appended to the block states (its normed slab)
        if (ok && Q->append >= 0) ok = pr_rms(h, x, 0, S->normed + fb * slab * (size_t)Q->append, T, H, 1e-6f);
        else if (ok) ok = st_add(h, x, res, res, (int)TH);
        // 5. mlp_input, (later passes) the mlp gate, post_attention_layernorm, the experts, post_mlp_conv, the out
        ok = ok && pr_pack(h, S, T, res, Q->mlp_off, Q->mlp_n) && pr_attend(h, S, T, PTEN(A->i_mlp_q), 1, Q->mlp_n, mi, (int)TH);
        CUdeviceptr mx2 = mi;
        if (ok && msg) { ok = ink2_msg_core(h, 1, T, H, P->rank, P->eps, &A->gate[3], mi, m3, h->mout); mx2 = h->mout; }
        ok = ok && pr_rms(h, mx2, PTEN(A->i_post_norm), g2, T, H, P->eps) &&
             cu.MemsetD8(g2 + fb * TH, 0, fb * xp * (size_t)H) == 0 &&   // the padding the router's product reads
             ink2_route_experts_core(h, A->ir, P->route_scale, P->K, A->i13, A->i2, A->t13, A->t2, A->rb13, A->rb2, H,
                                     P->F, P->E, T, g2, PTEN(A->i_br), A->f13 ? h->t[A->i13].scale : 0,
                                     A->f2 ? h->t[A->i2].scale : 0, P->gate_cap, P->up_cap, false, mo, false) &&
             pr_poison(S, h->exe, h->exe_cap) && pr_conv(h, kv, S, a, 1, p0, T, mo, g3) && st_add(h, res, g3, y, (int)TH);
    }
    // final_input over the block states and the last hidden state, then (logits wanted) model.norm, the head in
    // pieces of head_cols columns (each column its own product: the pieces change no bit), the softcap, the rows down
    const CUdeviceptr fin = S->act, hn = S->act + fb * slab, lg = S->act + fb * (2 * slab + xp * (size_t)H);
    ok = ok && pr_pack(h, S, T, PRAW(S->fin[2]), S->fin[0], S->fin[1]) &&
         pr_attend(h, S, T, PTEN(P->i_final_q), 1, S->fin[1], fin, (int)TH);
    if (ok && logits) {
        const int rows = last_only ? 1 : T;
        int V = P->V;
        float cap = P->final_cap;
        ok = pr_rms(h, last_only ? fin + fb * (TH - (size_t)H) : fin, PTEN(P->i_norm), hn, rows, H, P->eps) &&
             cu.MemsetD8(hn + fb * (size_t)rows * H, 0, fb * xp * (size_t)H) == 0;
        for (int c0 = 0; ok && c0 < rows; c0 += S->L.head_cols) {
            const int nc = rows - c0 < S->L.head_cols ? rows - c0 : S->L.head_cols;
            int nv = nc * V;
            CUdeviceptr lgc = lg;
            void *pc[] = { &lgc, &nv, &cap };
            KPARAMS_CHECK(k_ink2_softcap, pc);
            ok = ink2_mv_cols(h, P->t_head, PTEN(P->i_head), 0, H, V, nc, hn + fb * (size_t)c0 * H, lg, 1.0f) &&
                 cu.LaunchKernel(h->f_softcap, (unsigned)((nv + 255) / 256), 1, 1, 256, 1, 1, 0, NULL, pc, NULL) == 0 &&
                 cu.MemcpyDtoH(logits + (size_t)c0 * V, lg, fb * (size_t)nv) == 0;   // the null stream: after its launches
        }
    }
    if (ok) h->n_prompts++;
    pthread_mutex_unlock(&h->mu);
    free(pos);
#undef PRAW
#undef PTEN
    return ok;
}
bool gpu_ink2_reserve_experts(gpu_ink2 *h, int T, int H, int F, int E, int U) {
    if (!h || T <= 0 || H <= 0 || F <= 0 || E <= 0 || U <= 0 || U > E || cu.CtxSetCurrent(h->ctx) != 0) return false;
    const size_t fb = sizeof(float), th = fb * (size_t)T * (size_t)H, te = (size_t)T * (size_t)E + 1;
    const size_t nc = (size_t)T * (size_t)U;   // the fused body's columns: every position's U experts at once
    pthread_mutex_lock(&h->mu);
    // the position lists and weights at their most (every position choosing every expert): T * E + 1 of each; the
    // fused body's int tables (positions, experts, per-position lists and their offsets) and the experts' factors
    const bool ok = ink2_grow(&h->ex, &h->ex_cap, th) && ink2_grow(&h->eo, &h->eo_cap, th) &&
                    ink2_grow(&h->exe, &h->exe_cap, fb * (nc + INK2_XPAD) * (size_t)H) &&
                    ink2_grow(&h->eact, &h->eact_cap, fb * (nc + INK2_XPAD) * 2 * (size_t)F) &&
                    ink2_grow(&h->edn, &h->edn_cap, fb * nc * (size_t)H) && ink2_grow(&h->eidx, &h->eidx_cap, sizeof(int) * te) &&
                    ink2_grow(&h->ew, &h->ew_cap, fb * te) &&
                    ink2_grow(&h->eint, &h->eint_cap, sizeof(int) * (3 * te + (size_t)T + 1 + 3 * (nc / 16 + (size_t)E))) &&
                    ink2_route_grow(h, E, T) &&   // D1b: the router's buffers, counted with the body's
                    ink2_grow(&h->esc, &h->esc_cap, fb * 2 * (size_t)E);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
int gpu_ink2_put(gpu_ink2 *h, const void *rows, size_t bytes, const float *scale, int n_scale) {
    if (!h || !rows || !bytes || (n_scale && !scale) || cu.CtxSetCurrent(h->ctx) != 0) return -1;
    if (h->n == h->cap) {
        const int cap = h->cap ? 2 * h->cap : 256;
        ink2_dev_tensor *nt = realloc(h->t, sizeof *nt * (size_t)cap);
        if (!nt) return -1;
        h->t = nt;
        h->cap = cap;
    }
    ink2_dev_tensor d = { 0, 0, bytes, n_scale, n_scale ? scale : NULL, 0 };
    if (h->test_put_off) {   // TEST-ONLY: the rows test_put_off bytes past the allocation's start
        if (ink2_mem_alloc(&d.alloc, bytes + 4) != 0) return -1;
        d.rows = d.alloc + (CUdeviceptr)h->test_put_off;
    } else if (ink2_mem_alloc(&d.rows, bytes) != 0) return -1;
    if (cu.MemcpyHtoD(d.rows, rows, bytes) != 0) { cu.MemFree(d.alloc ? d.alloc : d.rows); return -1; }
    if (n_scale) {
        const size_t sb = sizeof(float) * (size_t)n_scale;
        if (ink2_mem_alloc(&d.scale, sb) != 0) { cu.MemFree(d.alloc ? d.alloc : d.rows); return -1; }
        if (cu.MemcpyHtoD(d.scale, scale, sb) != 0) { cu.MemFree(d.scale); cu.MemFree(d.alloc ? d.alloc : d.rows); return -1; }
    }
    h->t[h->n] = d;
    h->bytes += bytes + sizeof(float) * (size_t)n_scale;
    return h->n++;
}
bool gpu_ink2_get(gpu_ink2 *h, int i, void *rows, size_t bytes, float *scale, int n_scale) {
    if (!h || i < 0 || i >= h->n || bytes != h->t[i].bytes || (scale && n_scale != h->t[i].n_scale)) return false;
    if (cu.CtxSetCurrent(h->ctx) != 0 || cu.MemcpyDtoH(rows, h->t[i].rows, bytes) != 0) return false;
    if (scale && n_scale && cu.MemcpyDtoH(scale, h->t[i].scale, sizeof(float) * (size_t)n_scale) != 0) return false;
    return true;
}
size_t gpu_ink2_bytes(const gpu_ink2 *h) { return h ? h->bytes : 0; }
int gpu_ink2_count(const gpu_ink2 *h) { return h ? h->n : 0; }
// R4.48.39 stage 2, experts (1) (gpu.h): whether a stack of this type with per-expert factors runs on the device: NVFP4's
// segmented kernel takes them, IQ3_XXS has its _s twin
bool gpu_ink2_seg_scaled(const gpu_ink2 *h, int type) {
    return h && type >= 0 && type < KT_N && h->mvseg[type] && (type == T_NVFP4 || h->mvseg_s[type]);
}
// R4.48.39 stage 2 (gpu.h): an expert stack of this type runs on the device only with its segmented kernel too
bool gpu_ink2_seg_runs(const gpu_ink2 *h, int type) {
    return h && type >= 0 && type < KT_N && h->mv[type] && h->mvseg[type];
}
bool gpu_ink2_runs(const gpu_ink2 *h, int type) {
    return h && type >= 0 && type < KT_N && (h->mv[type] || h->mvd[type]);   // R4.48.39 stage 2: or a dense GEMV
}
bool gpu_ink2_reserve(gpu_ink2 *h, size_t x_bytes, size_t y_bytes) {
    if (!h || cu.CtxSetCurrent(h->ctx) != 0) return false;
    pthread_mutex_lock(&h->mu);
    const bool ok = ink2_grow(&h->dx, &h->dx_cap, x_bytes) && ink2_grow(&h->dy, &h->dy_cap, y_bytes);
    pthread_mutex_unlock(&h->mu);
    return ok;
}
// R4.48.8.5 / R4.48.45: the handle's grown buffers (the products', experts', router's, attention's, block's and
// message's) one by one, each as asked (caps[k], at most max of them); the count. What a placement's reservations
// took before it read the free memory: the fit passes each through the driver's rounding (inkling2_model.c
// dev_alloc_bytes), as it does the weights
// R4.48.54 (gpu.h): TEST-ONLY, the Inkling handles' buffer allocations by ink2_grow so far, process-wide
unsigned long gpu_ink2_test_grow_count(void) { return __atomic_load_n(&ink2_grow_n, __ATOMIC_RELAXED); }
int gpu_ink2_reserved_caps(gpu_ink2 *h, size_t *caps, int max) {
    if (!h || !caps) return 0;
    pthread_mutex_lock(&h->mu);
    const size_t c[] = { h->dx_cap, h->dy_cap, h->ex_cap, h->eo_cap, h->exe_cap, h->eact_cap, h->edn_cap, h->eidx_cap,
                         h->ew_cap, h->eint_cap, h->esc_cap, h->mx_cap, h->mm_cap, h->mgh_cap, h->md_cap, h->mfa_cap,
                         h->mga_cap, h->mout_cap, h->rsc_cap, h->rwt_cap, h->rch_cap, h->rpc_cap, h->rmg_cap, h->rsm_cap,
                         h->rbr_cap, h->rcol_cap, h->aq_cap, h->arl_cap, h->ask_cap, h->apos_cap, h->aatt_cap, h->alg_cap,
                         h->apm_cap, h->bxq_cap, h->bxk_cap, h->bxv_cap, h->blin_cap, h->bdyn_cap, h->bk_cap, h->bv_cap, h->brs_cap,
                         h->bga_cap, h->bout_cap };
    pthread_mutex_unlock(&h->mu);
    int n = 0;
    for (size_t k = 0; k < sizeof c / sizeof *c && n < max; k++) caps[n++] = c[k];
    return n;
}
size_t gpu_ink2_lin_out_bytes(gpu_ink2 *h) {
    if (!h) return 0;
    pthread_mutex_lock(&h->mu);
    const size_t b = h->dy_cap;
    pthread_mutex_unlock(&h->mu);
    return b;
}
void gpu_ink2_free(gpu_ink2 *h) {
    if (!h) return;
    const char *report = getenv("RUNNER_INKLING2_CUDA_TEST_DENSE_COUNTS");
    if (report && !strcmp(report, "1") && h->n_dense_apps)
        fprintf(stderr, "inkling2_loop: attention dense applications %ld, grouped %ld, launches %ld\n",
                h->n_dense_apps, h->n_grouped_apps, 6 * h->n_dense_apps - 4 * h->n_grouped_apps);
    if (cu.CtxSetCurrent(h->ctx) == 0) {
        ink2_step_free(h);   // D1d.3b: the resident step's program
        ink2_prompt_free(h);   // R4.48.47 stage A: the resident prompt's
        for (int i = 0; i < h->n; i++) {
            if (h->t[i].rows) cu.MemFree(h->t[i].alloc ? h->t[i].alloc : h->t[i].rows);
            if (h->t[i].scale) cu.MemFree(h->t[i].scale);
        }
        if (h->dx) cu.MemFree(h->dx);
        if (h->dy) cu.MemFree(h->dy);
        const CUdeviceptr eb[] = { h->ex, h->eo, h->exe, h->eact, h->edn, h->eidx, h->ew, h->eint, h->esc,
                                   h->aq, h->arl, h->ask, h->apos, h->aatt, h->alg, h->apm, h->bxq, h->bxk, h->bxv, h->blin,
                                   h->bdyn, h->bk, h->bv, h->brs, h->bga, h->bout, h->mx, h->mm, h->mgh, h->md,
                                   h->mfa, h->mga, h->mout, h->rsc, h->rwt, h->rch, h->rpc, h->rmg, h->rsm, h->rbr, h->rcol };
        for (size_t k = 0; k < sizeof eb / sizeof *eb; k++)
            if (eb[k]) cu.MemFree(eb[k]);
        if (h->mod) cu.ModuleUnload(h->mod);
    }
    pthread_mutex_destroy(&h->mu);
    cu.PrimaryCtxRelease(h->dev);
    free(h->t);
    free(h->hq);
    free(h);
}

// -----------------------------------------------------------------------------
// NemoChonk ("nemochonk") sm_120 CUDA device context and kernel launcher
// -----------------------------------------------------------------------------
#include "nemochonk_ptx.h"

struct gpu_nc {
    CUdevice   dev;
    CUcontext  ctx;
    CUmodule   mod;
    CUfunction fn[GPU_NC_K_COUNT];
    CUstream   streams[2];
    bool       has_stream[2];
};

gpu_nc *gpu_nc_open(void) {
    int n = 0;
    if (!cu_load() || cu.Init(0) != 0 || cu.DeviceGetCount(&n) != 0 || n < 1)
        return NULL;
    gpu_nc *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    if (cu.DeviceGet(&g->dev, 0) != 0) { free(g); return NULL; }
    if (!module_cc_ok(g->dev, 12, 0, "g_nemochonk_ptx_src (sm_120)")) {
        free(g);
        return NULL;
    }
    if (cu.PrimaryCtxRetain(&g->ctx, g->dev) != 0) { free(g); return NULL; }
    if (cu.CtxSetCurrent(g->ctx) != 0 ||
        module_load_noted(&g->mod, g_nemochonk_ptx_src, "g_nemochonk_ptx_src (sm_120)") != 0) {
        cu.PrimaryCtxRelease(g->dev);
        free(g);
        return NULL;
    }
    static const char *const k_names[GPU_NC_K_COUNT] = {
        [GPU_NC_K_EMBED]     = "nc_embed_init_streams",
        [GPU_NC_K_HC_READ]   = "nc_hc_read_rmsnorm",
        [GPU_NC_K_RMSNORM]   = "nc_rmsnorm_rows",
        [GPU_NC_K_HC_WRITE]  = "nc_hc_write",
        [GPU_NC_K_ADD]       = "nc_add_inplace",
        [GPU_NC_K_CRELU2]    = "nc_clamped_relu2",
        [GPU_NC_K_MV_Q8]     = "nc_matvec_q8_0",
        [GPU_NC_K_MV_BF16]   = "nc_matvec_bf16",
        [GPU_NC_K_GDP_CONV]  = "nc_gdp_conv_silu",
        [GPU_NC_K_GDP_PREP]  = "nc_gdp_prep_qkv_gates",
        [GPU_NC_K_GDP_RECUR] = "nc_gdp_recur_fused",
        [GPU_NC_K_MQA_STORE] = "nc_mqa_store_kv",
        [GPU_NC_K_MQA_DENSE] = "nc_mqa_dense_causal",
        [GPU_NC_K_MOE_ROUTE] = "nc_moe_route_and_quant",
        [GPU_NC_K_QUANT_Q8]  = "nc_quantize_q8_rows",
        [GPU_NC_K_MXFP4_W1]      = "nc_mxfp4_hot_w1_act",
        [GPU_NC_K_MXFP4_W2]      = "nc_mxfp4_hot_w2",
        [GPU_NC_K_MOE_COMB]      = "nc_moe_combine_topk",
        [GPU_NC_K_LAYERNORM]     = "nc_layernorm_rows",
        [GPU_NC_K_MQA_STORE_FP8] = "nc_mqa_store_fp8",
        [GPU_NC_K_DSA_PREP_Q]    = "nc_dsa_prep_q_fp8",
        [GPU_NC_K_DSA_SCORE]      = "nc_dsa_score_keys",
        [GPU_NC_K_DSA_TOPK]       = "nc_dsa_topk_select",
        [GPU_NC_K_MQA_SPARSE]     = "nc_mqa_sparse_attn",
        [GPU_NC_K_MTP_PREP]       = "nc_mtp_prep_concat",
        [GPU_NC_K_MTP_STORE_BF16] = "nc_mtp_mqa_store_bf16",
        [GPU_NC_K_MTP_ATTN_BF16]  = "nc_mtp_mqa_attn_bf16",
    };
    for (int i = 0; i < GPU_NC_K_COUNT; i++) {
        if (cu.ModuleGetFunction(&g->fn[i], g->mod, k_names[i]) != 0 || !g->fn[i]) {
            gpu_nc_close(g);
            return NULL;
        }
    }
    if (cu.FuncSetAttribute) {
        // Allow up to 64 KiB dynamic shared memory on MQA dense kernel (>48 KiB default)
        (void)cu.FuncSetAttribute(g->fn[GPU_NC_K_MQA_DENSE], 8 /* MAX_DYNAMIC_SHARED_SIZE_BYTES */, 65536);
    }
    if (cu.StreamCreate) {
        for (int s = 0; s < 2; s++) {
            unsigned sflags = (s == 0) ? 0u /* CU_STREAM_DEFAULT */ : 1u /* CU_STREAM_NON_BLOCKING */;
            if (cu.StreamCreate(&g->streams[s], sflags) == 0)
                g->has_stream[s] = true;
        }
    }
    return g;
}

void gpu_nc_close(gpu_nc *g) {
    if (!g) return;
    if (cu.CtxSetCurrent(g->ctx) == 0) {
        for (int s = 0; s < 2; s++) {
            if (g->has_stream[s] && cu.StreamDestroy)
                cu.StreamDestroy(g->streams[s]);
        }
        if (g->mod) cu.ModuleUnload(g->mod);
    }
    cu.PrimaryCtxRelease(g->dev);
    free(g);
}

bool gpu_nc_activate(gpu_nc *g) {
    return g && cu.CtxSetCurrent(g->ctx) == 0;
}

bool gpu_nc_alloc(gpu_nc *g, uint64_t *dptr, size_t nbytes) {
    if (!dptr) return false;
    *dptr = 0;
    if (!g || nbytes == 0 || cu.CtxSetCurrent(g->ctx) != 0) return false;
    CUdeviceptr p = 0;
    if (cu.MemAlloc(&p, nbytes) != 0) return false;
    *dptr = (uint64_t)p;
    return true;
}

void gpu_nc_free_ptr(gpu_nc *g, uint64_t dptr) {
    if (!g || !dptr) return;
    if (cu.CtxSetCurrent(g->ctx) == 0)
        cu.MemFree((CUdeviceptr)dptr);
}

void *gpu_nc_host_alloc(gpu_nc *g, size_t nbytes, bool *pinned_out) {
    if (pinned_out) *pinned_out = false;
    if (nbytes == 0) return NULL;
    if (g && cu.MemAllocHost && cu.CtxSetCurrent(g->ctx) == 0) {
        void *p = NULL;
        if (cu.MemAllocHost(&p, nbytes) == 0 && p) {
            if (pinned_out) *pinned_out = true;
            return p;
        }
    }
    return malloc(nbytes);
}

void gpu_nc_host_free(gpu_nc *g, void *ptr, bool pinned) {
    if (!ptr) return;
    if (pinned && g && cu.MemFreeHost && cu.CtxSetCurrent(g->ctx) == 0) {
        cu.MemFreeHost(ptr);
        return;
    }
    free(ptr);
}

bool gpu_nc_htod(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes) {
    if (!nbytes) return true;
    return g && dst && src && cu.CtxSetCurrent(g->ctx) == 0 &&
           cu.MemcpyHtoD((CUdeviceptr)dst, src, nbytes) == 0 &&
           cu.CtxSynchronize() == 0;
}

bool gpu_nc_htod_async(gpu_nc *g, uint64_t dst, const void *src, size_t nbytes, int stream_id) {
    if (!nbytes) return true;
    if (!g || !dst || !src || cu.CtxSetCurrent(g->ctx) != 0) return false;
    int sid = (stream_id == 1) ? 1 : 0;
    if (cu.MemcpyHtoDAsync && g->has_stream[sid])
        return cu.MemcpyHtoDAsync((CUdeviceptr)dst, src, nbytes, g->streams[sid]) == 0;
    return cu.MemcpyHtoD((CUdeviceptr)dst, src, nbytes) == 0;
}

bool gpu_nc_dtoh(gpu_nc *g, void *dst, uint64_t src, size_t nbytes) {
    if (!nbytes) return true;
    return g && dst && src && cu.CtxSetCurrent(g->ctx) == 0 &&
           cu.MemcpyDtoH(dst, (CUdeviceptr)src, nbytes) == 0;
}

bool gpu_nc_dtoh_async(gpu_nc *g, void *dst, uint64_t src, size_t nbytes, int stream_id) {
    if (!nbytes) return true;
    if (!g || !dst || !src || cu.CtxSetCurrent(g->ctx) != 0) return false;
    int sid = (stream_id == 1) ? 1 : 0;
    if (g->has_stream[sid] && cu.StreamSynchronize) {
        if (cu.StreamSynchronize(g->streams[sid]) != 0) return false;
    }
    return cu.MemcpyDtoH(dst, (CUdeviceptr)src, nbytes) == 0;
}

bool gpu_nc_dtod_async(gpu_nc *g, uint64_t dst, uint64_t src, size_t nbytes, int stream_id) {
    if (!nbytes) return true;
    if (!g || !dst || !src || cu.CtxSetCurrent(g->ctx) != 0) return false;
    int sid = (stream_id == 1) ? 1 : 0;
    if (cu.MemcpyDtoDAsync && g->has_stream[sid])
        return cu.MemcpyDtoDAsync((CUdeviceptr)dst, (CUdeviceptr)src, nbytes, g->streams[sid]) == 0;
    return cu.MemcpyDtoD((CUdeviceptr)dst, (CUdeviceptr)src, nbytes) == 0;
}

bool gpu_nc_memset_zero(gpu_nc *g, uint64_t dst, size_t nbytes) {
    if (!nbytes) return true;
    return g && dst && cu.CtxSetCurrent(g->ctx) == 0 &&
           cu.MemsetD8((CUdeviceptr)dst, 0, nbytes) == 0 &&
           cu.CtxSynchronize() == 0;
}

bool gpu_nc_launch(gpu_nc *g, int kid, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned smem,
                   int stream_id, void **args) {
    if (!g || kid < 0 || kid >= GPU_NC_K_COUNT || !g->fn[kid]) return false;
    if (gx == 0 || gy == 0 || gz == 0) return true;
    if (cu.CtxSetCurrent(g->ctx) != 0) return false;
    int sid = (stream_id == 1) ? 1 : 0;
    CUstream st = g->has_stream[sid] ? g->streams[sid] : NULL;
    return cu.LaunchKernel(g->fn[kid], gx, gy, gz, bx, by, bz, smem, st, args, NULL) == 0;
}

bool gpu_nc_sync_stream(gpu_nc *g, int stream_id) {
    if (!g || cu.CtxSetCurrent(g->ctx) != 0) return false;
    int sid = (stream_id == 1) ? 1 : 0;
    if (g->has_stream[sid] && cu.StreamSynchronize)
        return cu.StreamSynchronize(g->streams[sid]) == 0;
    return cu.CtxSynchronize() == 0;
}

bool gpu_nc_sync(gpu_nc *g) {
    return g && cu.CtxSetCurrent(g->ctx) == 0 && cu.CtxSynchronize() == 0;
}

// Inkling 2 Mini's --train-gpu is Metal's (no device product here)
int gpu_train_ink2_place(model_t *m, const float *data, size_t floats, const char *name) {
    (void)m; (void)data; (void)floats; (void)name;
    return -1;
}
void gpu_train_count_cpu(model_t *m, int n, size_t bytes) { (void)m; (void)n; (void)bytes; }
int gpu_train_ink2_rows(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *x, size_t xs,
                        float *y, size_t ys, unsigned char *flags) {
    (void)m; (void)slot; (void)row0; (void)n_out; (void)n_in; (void)T; (void)x; (void)xs; (void)y; (void)ys; (void)flags;
    return -1;
}
int gpu_train_ink2_mvT(model_t *m, int slot, size_t row0, int n_out, int n_in, int T, const float *dy,
                       const float *dx_in, float *dx_out, unsigned char *flags) {
    (void)m; (void)slot; (void)row0; (void)n_out; (void)n_in; (void)T; (void)dy; (void)dx_in; (void)dx_out; (void)flags;
    return -1;
}
void gpu_train_ink2_demote(model_t *m, int slot) { (void)m; (void)slot; }

// Inkling's adapter delta runs on the host here (Metal's gpu_ink2_lora runs it on the device)
bool gpu_ink2_lora_ok(const gpu_ink2 *h) { (void)h; return false; }
gpu_ink2_lora_pair *gpu_ink2_lora_pair_new(gpu_ink2 *h, const float *a, size_t na, const float *b, size_t nb) {
    (void)h; (void)a; (void)na; (void)b; (void)nb;
    return NULL;
}
void gpu_ink2_lora_pair_free(gpu_ink2_lora_pair *p) { (void)p; }
size_t gpu_ink2_lora_pair_bytes(const gpu_ink2_lora_pair *p) { (void)p; return 0; }
long gpu_ink2_lora_pairs_live(void) { return 0; }
bool gpu_ink2_lora(gpu_ink2 *h, const gpu_ink2_lora_pair *p, int r, float scale, int n_out, int n_in, int T,
                   const float *x, float *y) {
    (void)h; (void)p; (void)r; (void)scale; (void)n_out; (void)n_in; (void)T; (void)x; (void)y;
    return false;
}

// Inkling's expert products under --train-gpu are Metal's (they decline here)
int gpu_train_ink2_expert_rows(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                               const float *x, float *y, unsigned char *flags) {
    (void)m; (void)layer; (void)stack; (void)e; (void)W; (void)n_out; (void)n_in; (void)T; (void)x; (void)y; (void)flags;
    return 1;
}
int gpu_train_ink2_expert_mvT(model_t *m, int layer, int stack, int e, const float *W, int n_out, int n_in, int T,
                              const float *dy, const float *dx_in, float *dx_out, unsigned char *flags) {
    (void)m; (void)layer; (void)stack; (void)e; (void)W; (void)n_out; (void)n_in; (void)T; (void)dy; (void)dx_in;
    (void)dx_out; (void)flags;
    return 1;
}
void gpu_train_ink2_expert_cap(model_t *m, size_t bound) { (void)m; (void)bound; }
void gpu_train_ink2_experts_off(model_t *m) { (void)m; }
void gpu_train_ink2_expert_stats(model_t *m, long *uploads, long *evictions, size_t *peak, size_t *cap, bool *off) {
    (void)m;
    *uploads = *evictions = 0;
    *peak = *cap = 0;
    *off = false;
}
