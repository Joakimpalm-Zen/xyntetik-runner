#ifndef RUNNER_PLE4_TRACE_H
#define RUNNER_PLE4_TRACE_H

// Test evidence: one wide row at each stage, followed by three values
// (scaled dot, signed square root and sigmoid) per stream.
enum {
    PLE4_RAW_KEY, PLE4_RAW_VALUE, PLE4_NORM_KEY, PLE4_NORM_QUERY,
    PLE4_GATED, PLE4_NORM_CONV, PLE4_CONV, PLE4_SILU, PLE4_TRACE_ROWS
};

#endif
