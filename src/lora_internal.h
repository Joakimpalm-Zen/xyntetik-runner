// Private table shared by the adapter loader and memory planner.
#ifndef RUNNER_LORA_INTERNAL_H
#define RUNNER_LORA_INTERNAL_H

#define LORA_R_MAX 512
struct lora_w {
    float *a, *b;   // a: [r][n_in] row-major, b: [n_out][r] row-major
    float *ga, *gb; // D3 gradient accumulators, same shapes (NULL until used)
    float *ma, *va, *mb, *vb;  // D4 AdamW first/second moments (lazy)
    int    r;       // 0 = no adapter on this slot
    float  scale;   // (alpha / r) * user scale, folded at load
    float  scale_saved;  // model_lora_bypass parks `scale` here
};

#endif
