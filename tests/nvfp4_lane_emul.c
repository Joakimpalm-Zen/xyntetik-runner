// R4.48.33 twin stage 1: the host half of test-inkling2-cuda's (tw) check. One NVFP4 row in the frozen lane map A'
// (NV_MAP_A2, src/nvfp4_lane.h), the expert's factor in the tail, as k_mvseg_nvfp4_a2 computes it. Compiled on its
// own, uncontracted and without fast-math (the test itself takes the runner's flags), so the host multiplies and
// adds exactly what the kernel's explicit operations do.
#include "nvfp4_lane.h"

float nvfp4_lane_emul_a2(const unsigned char *row, const float *x, int n_in, float factor) {
    return nv_tail(nv_emul_row(NV_MAP_A2, row, x, n_in), factor, 0, 0.0f);
}
