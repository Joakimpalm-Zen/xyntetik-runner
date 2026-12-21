// Independent macOS readings for test_phys_footprint.py. Use SDK types for
// both calls. Runner itself asks task_info for TASK_VM_INFO.
#ifdef __APPLE__
#include <errno.h>
#include <libproc.h>
#include <mach/vm_statistics.h>
#include <stdint.h>
#include <sys/proc_info.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

int kernel_footprint(int pid, uint64_t *bytes) {
    struct rusage_info_v4 usage = {0};
    if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&usage))
        return errno ? errno : EIO;
    *bytes = usage.ri_phys_footprint;
    return 0;
}

int accelerator_dirty(int pid, uint64_t *bytes) {
    uint64_t page = (uint64_t)getpagesize();
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    uint64_t addr = 0;
    *bytes = 0;
    for (;;) {
        struct proc_regioninfo r = {0};
        errno = 0;
        int n = proc_pidinfo(pid, PROC_PIDREGIONINFO, addr, &r, sizeof r);
        // End of a nonempty map. A vanished process or short record is an error.
        if (n == 0 && addr && errno == EINVAL) return 0;
        if (n != sizeof r) return errno ? errno : EIO;
        if (r.pri_address < addr || !r.pri_size || r.pri_address > UINT64_MAX - r.pri_size)
            return EOVERFLOW;
        if (r.pri_user_tag == VM_MEMORY_IOACCELERATOR)
            *bytes += r.pri_pages_dirtied * page;
        addr = r.pri_address + r.pri_size;
        if (clock_gettime_nsec_np(CLOCK_MONOTONIC) - start > 1000000000) return ETIMEDOUT;
    }
}
#endif
