// The harness tests/test_qsa_score.py drives (R22.11 PR 3b): one row's canonical selection by src/qsa_score.c, the
// strict object every build links. Reads, little-endian on stdin: int32 H, D, cg, gb, then q (H*D floats) and the
// group keys (cg*D floats). Writes on stdout: the cg scores (float bits), the cg keep bytes, then the gap (float bits).
// The Python side holds every bit to an exact rational reference of the tree written in src/qsa_score.h.
#include "qsa_score.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static int read_all(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    int32_t hdr[4];
    if (!read_all(hdr, sizeof hdr)) { fprintf(stderr, "test-qsa-score: short header\n"); return 2; }
    const int H = hdr[0], D = hdr[1], cg = hdr[2], gb = hdr[3];
    if (H < 1 || H > 64 || D < 1 || D > 4096 || cg < 2 || cg > 1 << 20 || gb < 1 || gb >= cg) {
        fprintf(stderr, "test-qsa-score: bad shape H %d D %d cg %d gb %d\n", H, D, cg, gb);
        return 2;
    }
    float *q = malloc(sizeof(float) * (size_t)H * (size_t)D);
    float *keys = malloc(sizeof(float) * (size_t)cg * (size_t)D);
    float *sc = malloc(sizeof(float) * (size_t)cg), *work = malloc(sizeof(float) * (size_t)cg);
    uint8_t *keep = malloc((size_t)cg);
    if (!q || !keys || !sc || !work || !keep) { fprintf(stderr, "test-qsa-score: out of memory\n"); return 2; }
    if (!read_all(q, sizeof(float) * (size_t)H * (size_t)D) || !read_all(keys, sizeof(float) * (size_t)cg * (size_t)D)) {
        fprintf(stderr, "test-qsa-score: short input\n");
        return 2;
    }
    float gap = qsa_select_row(q, keys, H, D, cg, gb, sc, work, keep);
    fwrite(sc, sizeof(float), (size_t)cg, stdout);
    fwrite(keep, 1, (size_t)cg, stdout);
    fwrite(&gap, sizeof gap, 1, stdout);
    free(q); free(keys); free(sc); free(work); free(keep);
    return fflush(stdout) == 0 ? 0 : 1;
}
