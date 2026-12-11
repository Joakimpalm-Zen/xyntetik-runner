// DSpark companion for Inkling 2 Mini. Owns the draft only, never target KV.
#ifndef RUNNER_DSPARK_H
#define RUNNER_DSPARK_H
#include "model.h"
typedef struct dspark dspark;
bool dspark_file(const char *path);
uint64_t dspark_fit_bytes(const char *path, int ctx, int batch, uint64_t *host);
dspark *dspark_load(const char *path, model_t *target);
void dspark_free(dspark *d);
void dspark_reset(dspark *d);
bool dspark_propose(dspark *d, int anchor, int pos, int32_t out[7]);
void dspark_disable(dspark *d);
void dspark_mute(dspark *d);
bool dspark_available(const dspark *d);
bool dspark_faulted(const dspark *d);
// C gate allocation injection for the companion-owned load arena only.
void dspark_test_alloc_fail_at(int ordinal);
int dspark_test_alloc_count(void);
// Completed draft reads, device-to-host bytes, committed queue H2D and D2D bytes.
void dspark_test_transfers(const dspark *d, uint64_t counts[4]);
bool dspark_test_device_argmax(dspark *d);
// Time-based rolling acceptance breaker, independent of model state.
typedef struct {
    double t1, d, v, worst, debt, costs[8];
    int accepted[8], count, at, pause, probes, pauses, solos, rounds;
    int total_accepted, emitted[8], budget_tokens;
    bool disabled, resample;
} dspark_breaker;
void dspark_breaker_solo(dspark_breaker *b, double seconds, bool calibrate);
bool dspark_breaker_probe(dspark_breaker *b, int remaining);
void dspark_breaker_round(dspark_breaker *b, int accept, int emitted, double draft,
                          double verify, double total);
#endif
