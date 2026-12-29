// Optional paired diagnostic for GGUF derive. A complete run owns the task
// snapshot and both outcome vectors. No inference state survives a side.
#ifndef RUNNER_DERIVE_TASK_H
#define RUNNER_DERIVE_TASK_H
#include "json.h"

typedef struct derive_task derive_task;
derive_task *derive_task_open(const char *path, int ctx, int threads);
bool derive_task_parent(derive_task *t, const char *parent, const char *binary,
                        const sbuf *identity, const char *previous);
bool derive_task_write(derive_task *t, const char *file, sbuf *out);
void derive_task_free(derive_task *t);
#endif
