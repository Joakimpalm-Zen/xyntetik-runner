// Token sampling: temperature, top-k, top-p, repeat penalty, optional
// validity-constrained selection (used for JSON mode), and the per-family
// defaults that seed all of the above.
#include "sample.h"
#include "arch.h"
#include "fpclass.h"
#include "template.h"   // TMPL_* — the detected template outranks the name

#include <ctype.h>
#include <math.h>
#include "pmath.h"
#include "pm_order.h"   // PM_IN_ORDER: sums a portable build keeps in order (R6.86)
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}
static float rng_f32(uint64_t *s) {
    return (rng_next(s) >> 40) / 16777216.0f;
}

uint64_t sampler_seed_state(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return z ? z : 1;
}

void sampler_reset(sampler *s) {
    s->n_recent = 0;
    s->recent_head = 0;
}

void sampler_accept(sampler *s, int tok) {
    s->recent[s->recent_head] = tok;
    s->recent_head = (s->recent_head + 1) % 256;
    if (s->n_recent < 256) s->n_recent++;
}

static int tok_cmp(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

typedef struct { float p; int id; } cand_t;

// TEST-ONLY (tests/test_sample_order.c): comparison sorts of the whole vocabulary the sampler has run. R4.48.50: the
// unfiltered sampler's overflow fell back to one, ~18 ms a token on a 200K vocabulary; it now ranks the vocabulary
// with cand_rank_all instead, and none is run.
_Atomic unsigned long sample_test_full_sorts;   // concurrent slots sample at once: relaxed atomic adds
// TEST-ONLY (tests/test_sample_order.c): rank the full vocabulary with qsort, as the sampler did before R4.48.50, so a
// test compares the two rankings' picks inside one build (any compiler, any ISA) rather than against recorded picks
int sample_test_force_qsort;

// cand_cmp's order as one unsigned key, ascending: a scaled logit descending, NaN after every real value, and -0.0
// equal to +0.0 (cand_cmp compares them equal). Ids break ties, which the stable sort below keeps.
// The bits are read once through fp_bits_f32's barrier and changed only as integers. A float rewrite such as
// `if (p == 0.0f) p = 0.0f;` is a no-op under -ffast-math's no-signed-zeros and is deleted (Apple Clang always, GCC
// once inlined into the radix loop), which ranked -0.0 after +0.0. The zero test itself stays a float compare: it is
// what cand_cmp does, so where the FPU flushes subnormals (a -ffast-math binary on x86 Linux) they tie with zero here
// exactly as there.
static inline uint32_t cand_key(float p) {
    uint32_t b = fp_bits_f32(p);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFFFFFFFu;   // a NaN: after every real value (none has this key)
    if (p == 0.0f) b = 0;                                      // +-0 (and flushed subnormals) rank as +0.0
    const uint32_t asc = (b & 0x80000000u) ? ~b : (b | 0x80000000u);   // ascending in the value
    return ~asc;                                                        // descending
}

// R4.48.50: the whole vocabulary in cand_cmp's order, element for element, without a comparison sort. c[] must come
// in ascending id order (as every caller builds it). An LSD radix sort, four stable 8-bit passes over cand_key, keeps
// that order among equal keys, which is cand_cmp's tie-break, so the result equals qsort(c, n, ..., cand_cmp)'s exactly
// (cand_cmp is a total order: the sorted array is unique) at O(n) cost: about 1 ms where the qsort took ~18 ms on a
// 200,058-entry vocabulary. false: out of memory, c[] untouched.
static bool cand_rank_all(cand_t *c, int n) {
    cand_t *tmp = malloc(sizeof(cand_t) * (size_t)n);
    if (!tmp) return false;
    cand_t *src = c, *dst = tmp;
    for (int shift = 0; shift < 32; shift += 8) {
        size_t cnt[257] = { 0 };
        for (int i = 0; i < n; i++) cnt[((cand_key(src[i].p) >> shift) & 0xFF) + 1]++;
        for (int b = 0; b < 256; b++) cnt[b + 1] += cnt[b];
        for (int i = 0; i < n; i++) dst[cnt[(cand_key(src[i].p) >> shift) & 0xFF]++] = src[i];
        cand_t *t = src; src = dst; dst = t;
    }
    // four passes: the sorted array is back in c[]
    free(tmp);
    return true;
}

static int cand_cmp(const void *a, const void *b) {
    const cand_t *x = a, *y = b;
    // A NaN logit (a poisoned upstream activation) must not reach qsort as
    // an incomparable value: `x->p != y->p` is true for NaN while BOTH
    // directed comparisons are false, so the comparator loses antisymmetry
    // and qsort's behavior is undefined. Rank NaN below every real value
    // instead — a poisoned candidate sorts last and the order stays total.
    int xn = fp_isnan(x->p), yn = fp_isnan(y->p);
    if (xn | yn) {
        if (xn != yn) return xn ? 1 : -1;
    } else if (x->p != y->p) {
        return y->p > x->p ? 1 : -1;
    }
    return x->id - y->id;   // deterministic order among exact ties
}

// The `m` best candidates under cand_cmp, sorted, into out[0..m): what the
// first m entries of a full sort of the vocabulary would be, element for
// element, without sorting or copying the vocabulary.
//
// Exact, not approximate: cand_cmp is a TOTAL order (scaled logit descending,
// then id ascending, and ids are unique), so the m-best set is unique and
// sorting it reproduces the prefix of the full sort.
//
// A heap of m with its WORST member at the root, and one pass. A sampled
// token used to cost an n-entry copy and a quickselect over it (1.9 ms at
// 128k entries, 3.5 ms at 262k on an M1), and a constrained one a full sort
// (17 and 37 ms). Almost every entry loses to the root, and that is decided
// on the raw logit: dividing by a positive temperature never reorders two
// values, so an entry whose raw logit is not above the root's cannot beat it
// (equal after scaling, it loses the id tie-break, because the pass visits
// ids in ascending order). Only an entry that passes is scaled and compared
// in full. A NaN at the root compares false with everything, so while one
// sits there every entry takes the full compare.
static void heap_down(cand_t *h, int m, int i) {
    for (;;) {
        int l = 2 * i + 1, r = l + 1, w = i;
        if (l < m && cand_cmp(&h[l], &h[w]) > 0) w = l;
        if (r < m && cand_cmp(&h[r], &h[w]) > 0) w = r;
        if (w == i) return;
        cand_t t = h[i]; h[i] = h[w]; h[w] = t;
        i = w;
    }
}

static void top_sorted(const float *logits, float temp, int n, int m,
                       cand_t *out) {
    for (int i = 0; i < m; i++) out[i] = (cand_t){ logits[i] / temp, i };
    if (m < n) {
        for (int i = m / 2 - 1; i >= 0; i--) heap_down(out, m, i);
        float raw_worst = logits[out[0].id];
        bool worst_nan = fp_isnan(out[0].p) != 0;
        for (int i = m; i < n; i++) {
            float x = logits[i];
            if (!worst_nan && !(x > raw_worst)) continue;
            cand_t c = { x / temp, i };
            if (cand_cmp(&c, &out[0]) >= 0) continue;
            out[0] = c;
            heap_down(out, m, 0);
            raw_worst = logits[out[0].id];
            worst_nan = fp_isnan(out[0].p) != 0;
        }
    }
    qsort(out, (size_t)m, sizeof(cand_t), cand_cmp);
}

// Sample from `k` candidates carrying temperature-scaled logits in descending
// order: softmax, top-p, min-p, then the roulette pick. `norm_sum` > 0 uses a
// caller-computed softmax denominator (the head fast path passes the whole
// vocabulary's mass so truncation does not change any candidate's share);
// 0 computes it over the k candidates, the historical behavior.
// `r_pre` >= 0 supplies the roulette draw instead of taking one from the RNG.
// The no-filter fast path below has to know the draw before it can size its
// head, and the draw must happen exactly ONCE per sample_pick call whichever
// path ends up running, or a seeded run stops reproducing. `fell_off` reports
// that the cumulative walk never reached `r` — only possible when a caller
// hands in a candidate set that does not carry the whole mass, which is
// precisely the case the fast path has to detect and retreat from.
// R6.91: a NaN logit (a defect upstream) carries no mass, in every build: the
// bit test, which -ffast-math cannot fold away, gives it a share of 0 before
// any sum. A finite logit's mass is exactly the expf it always was, so the
// picks for finite logits do not move. Before this, expf(NaN - mx) turned the
// sum and every share NaN, the roulette walk never reached its draw, and a
// strict build picked the NaN token.
static inline float logit_mass(float v, float mx) { return fp_isnan(v) ? 0.0f : expf(v - mx); }
static inline double logit_mass_d(float v, double top) { return fp_isnan(v) ? 0.0 : exp((double)v - top); }

static int pick_scaled(sampler *s, cand_t *c, int k, float norm_sum,
                       float r_pre, bool *fell_off) {
    // No candidate: nothing to read and nothing to walk. The head path reaches
    // here with k = 0 when no finite logit is admitted (every logit NaN, top-p
    // or min-p on); it retreats on fell_off to the full sort, whose candidates
    // always number at least one. Any other caller gets an error, not a token.
    if (k < 1) {
        if (fell_off) *fell_off = true;
        return -2;
    }
    float mx = c[0].p, sum = 0;
    for (int i = 0; i < k; i++) { c[i].p = logit_mass(c[i].p, mx); sum += c[i].p; PM_IN_ORDER(sum); }
    // every candidate NaN (cand_cmp sorts a NaN last, so c[0] is one only then):
    // no logit is finite, there is no distribution to draw from, and the
    // lowest id is returned, said once
    if (!(sum > 0) && fp_isnan(mx)) {
        static _Atomic int said;
        if (!said++) fprintf(stderr, "sampler: every candidate logit is NaN; returning token %d\n", c[0].id);
        if (fell_off) *fell_off = false;
        return c[0].id;
    }
    if (norm_sum > 0) sum = norm_sum;
    for (int i = 0; i < k; i++) c[i].p /= sum;
    // Pre-temperature / pre-renormalization min-p (Mistral 5 / NemoChonk):
    // c[i].p / c[0].p = exp((z_i - z_0) / T) >= min_p^(1/T)  <=>  exp(z_i - z_0) >= min_p.
    if (s->min_p_before_temp && s->min_p > 0.0f) {
        float t_eff = s->temp > 0.0f ? s->temp : 1.0f;
        float eff_min_p = t_eff == 1.0f ? s->min_p : expf(logf(s->min_p) / t_eff);
        float floor_p = eff_min_p * c[0].p;
        int cut = k;
        for (int i = 1; i < k; i++)
            if (c[i].p < floor_p) { cut = i; break; }
        if (cut < k) {
            k = cut;
            float cum = 0;
            for (int i = 0; i < k; i++) cum += c[i].p;
            for (int i = 0; i < k; i++) c[i].p /= cum;
        }
    }
    // top-p
    if (s->top_p < 1.0f) {
        float cum = 0;
        int cut = k;
        for (int i = 0; i < k; i++) {
            cum += c[i].p;
            if (cum >= s->top_p) { cut = i + 1; break; }
        }
        k = cut;
        cum = 0;
        for (int i = 0; i < k; i++) cum += c[i].p;
        for (int i = 0; i < k; i++) c[i].p /= cum;
    }
    // min-p: drop candidates far less likely than the best one
    if (!s->min_p_before_temp && s->min_p > 0.0f) {
        float floor_p = s->min_p * c[0].p;
        int cut = k;
        for (int i = 1; i < k; i++)
            if (c[i].p < floor_p) { cut = i; break; }
        if (cut < k) {
            k = cut;
            float cum = 0;
            for (int i = 0; i < k; i++) cum += c[i].p;
            for (int i = 0; i < k; i++) c[i].p /= cum;
        }
    }
    // the watermark's tournament (R1.8.1) over exactly the set that survived
    // the filters, renormalised above, so the draw below sees its winner
    // distribution
    if (s->reweight && k > 1) {
        float pb[256];
        int32_t ib[256];
        float *pp = k <= 256 ? pb : malloc(sizeof *pp * (size_t)k);
        int32_t *ii = k <= 256 ? ib : malloc(sizeof *ii * (size_t)k);
        bool ok = pp && ii;
        if (ok) {
            for (int i = 0; i < k; i++) { pp[i] = c[i].p; ii[i] = c[i].id; }
            ok = s->reweight(s->reweight_ud, ii, pp, k);
            if (ok) for (int i = 0; i < k; i++) c[i].p = pp[i];
        }
        if (pp != pb) free(pp);
        if (ii != ib) free(ii);
        if (!ok) return -2;   // allocation failure: an error, not a stop
    }
    float r = r_pre >= 0.0f ? r_pre : rng_f32(&s->rng), cum = 0;
    // a walk whose shares sum short of r (an ULP of rounding) falls off the
    // end: it lands on the last candidate that HAS mass, never a trailing
    // NaN's zero (R6.91). With every candidate's mass above 0 that is c[k-1],
    // as before.
    int last = k - 1;
    while (last > 0 && !(c[last].p > 0)) last--;
    int pick = c[last].id;
    bool hit = false;
    for (int i = 0; i < k; i++) {
        cum += c[i].p;
        if (r < cum) { pick = c[i].id; hit = true; break; }
    }
    if (fell_off) *fell_off = !hit;
    return pick;
}

// A constrained pick with top-k off, decided from the first `k` valid
// candidates in rank order when the rest of the vocabulary cannot change it.
// Returns the token, -2 on an allocation failure, or -3 for "not settled by
// this prefix": the caller ranks further.
//
// Masses are relative to the vocabulary's best entry (`top`, a scaled logit).
// `total` is the whole vocabulary's mass, `seen` the mass of every entry
// ranked so far, valid or not, so the valid entries still unranked carry at
// most R = total - seen. With V the valid mass in hand, the true denominator
// S lies in [V, V + R], and each rule below acts only when its answer is the
// same for every S in that interval, with a 1e-5 margin on both sides so
// float rounding in the caller's arithmetic cannot land on the other side:
//  - top-p: the cutoff is the first candidate whose cumulative mass reaches
//    top_p * S. Once it is located the kept set is renormalised over itself,
//    so S drops out and pick_scaled finishes on the kept set alone.
//  - min-p alone: everything at least min_p times the best valid candidate
//    survives, a threshold on the logit; settled once the ranking has passed
//    below it.
//  - no filter: the draw r lands on the first candidate whose cumulative
//    mass exceeds r * S.
// `worst_ranked` is the scaled logit of the last entry ranked. *r_pre is the
// roulette draw, taken here at most once and handed back so whichever path
// finishes the pick uses the same one.
static int prefix_decide(sampler *s, cand_t *valid, int k, double top,
                         double total, double seen, float worst_ranked,
                         float *r_pre) {
    const double d = 1e-5;
    double V = 0;
    for (int i = 0; i < k; i++) V += logit_mass_d(valid[i].p, top);
    double R = total - seen;
    if (!(R > 0)) R = 0;
    R += 1e-9 * total;   // the two sums were accumulated in different orders
    if (!(V > 0) || !(total > 0)) return -3;
    if (s->top_p < 1.0f) {
        double hi = (double)s->top_p * (V + R) * (1 + d);
        double lo = (double)s->top_p * V * (1 - d), cum = 0;
        for (int j = 0; j < k; j++) {
            double prev = cum;
            cum += logit_mass_d(valid[j].p, top);
            if (cum >= hi) {
                if (j > 0 && !(prev < lo)) return -3;
                float keep = s->top_p;
                s->top_p = 1.0f;   // the cutoff is j; do not look for it again
                int pick = pick_scaled(s, valid, j + 1, 0, *r_pre, NULL);
                s->top_p = keep;
                return pick;
            }
        }
        return -3;
    }
    if (s->min_p > 0.0f) {
        double t_eff = s->temp > 0.0f ? (double)s->temp : 1.0;
        double eff_mp = (s->min_p_before_temp && t_eff != 1.0)
                      ? exp(log((double)s->min_p) / t_eff)
                      : (double)s->min_p;
        double floor_mass = eff_mp * exp((double)valid[0].p - top);
        if (exp((double)worst_ranked - top) < floor_mass * (1 - d))
            return pick_scaled(s, valid, k, 0, *r_pre, NULL);
        return -3;
    }
    if (s->reweight) return -3;
    if (*r_pre < 0.0f) *r_pre = rng_f32(&s->rng);
    double hi = (double)*r_pre * (V + R) * (1 + d);
    double lo = (double)*r_pre * V * (1 - d), cum = 0;
    for (int j = 0; j < k; j++) {
        double prev = cum;
        cum += logit_mass_d(valid[j].p, top);
        if (cum > hi) {
            if (j > 0 && !(prev <= lo)) return -3;
            return valid[j].id;
        }
    }
    return -3;
}

int sample_pick_from_topk(sampler *s, const float *scaled_p, const int32_t *ids, int k) {
    if (!s || !scaled_p || !ids || k < 1 || k > 64) return -2;
    cand_t c[64];
    int m = 0;
    for (int i = 0; i < k; i++) {
        if (ids[i] < 0) break;
        c[m++] = (cand_t){ scaled_p[i], ids[i] };
    }
    if (m < 1) return -2;
    return pick_scaled(s, c, m, 0.0f, -1.0f, NULL);
}

int sample_argmax(const float *x, int n) {
    return fp_argmax_f32(x, n);
}

int sample_second_argmax(const float *x, int n, int exclude_id) {
    if (!x || n <= 1) return -1;
    int best = -1;
    float best_v = 0.0f;
    for (int i = 0; i < n; i++) {
        if (i == exclude_id) continue;
        float v = x[i];
        if (fp_isnan(v)) continue;
        if (best < 0 || v > best_v) {
            best = i;
            best_v = v;
        }
    }
    return best;
}

// SpecInfer sequential residual rejection over ordered candidate children
// q_j = delta_{child_toks[j]} against the exact post-filter target distribution.
// Every token x in [0, V) is emitted with exact marginal probability p_target(x).
static int pick_scaled_tree_residual(sampler *s, cand_t *c, int k, float norm_sum,
                                     const int32_t *child_toks, int n_children,
                                     int *matched_child) {
    if (matched_child) *matched_child = -1;
    if (k < 1) return -2;
    float mx = c[0].p, sum = 0;
    for (int i = 0; i < k; i++) { c[i].p = logit_mass(c[i].p, mx); sum += c[i].p; PM_IN_ORDER(sum); }
    if (!(sum > 0) && fp_isnan(mx)) {
        static _Atomic int said;
        if (!said++) fprintf(stderr, "sampler: every candidate logit is NaN; returning token %d\n", c[0].id);
        return c[0].id;
    }
    if (norm_sum > 0) sum = norm_sum;
    for (int i = 0; i < k; i++) c[i].p /= sum;
    if (s->min_p_before_temp && s->min_p > 0.0f) {
        float t_eff = s->temp > 0.0f ? s->temp : 1.0f;
        float eff_min_p = t_eff == 1.0f ? s->min_p : expf(logf(s->min_p) / t_eff);
        float floor_p = eff_min_p * c[0].p;
        int cut = k;
        for (int i = 1; i < k; i++)
            if (c[i].p < floor_p) { cut = i; break; }
        if (cut < k) {
            k = cut;
            float cum = 0;
            for (int i = 0; i < k; i++) cum += c[i].p;
            for (int i = 0; i < k; i++) c[i].p /= cum;
        }
    }
    if (s->top_p < 1.0f) {
        float cum = 0;
        int cut = k;
        for (int i = 0; i < k; i++) {
            cum += c[i].p;
            if (cum >= s->top_p) { cut = i + 1; break; }
        }
        k = cut;
        cum = 0;
        for (int i = 0; i < k; i++) cum += c[i].p;
        for (int i = 0; i < k; i++) c[i].p /= cum;
    }
    if (!s->min_p_before_temp && s->min_p > 0.0f) {
        float floor_p = s->min_p * c[0].p;
        int cut = k;
        for (int i = 1; i < k; i++)
            if (c[i].p < floor_p) { cut = i; break; }
        if (cut < k) {
            k = cut;
            float cum = 0;
            for (int i = 0; i < k; i++) cum += c[i].p;
            for (int i = 0; i < k; i++) c[i].p /= cum;
        }
    }
    if (s->reweight && k > 1) {
        float pb[256];
        int32_t ib[256];
        float *pp = k <= 256 ? pb : malloc(sizeof *pp * (size_t)k);
        int32_t *ii = k <= 256 ? ib : malloc(sizeof *ii * (size_t)k);
        bool ok = pp && ii;
        if (ok) {
            for (int i = 0; i < k; i++) { pp[i] = c[i].p; ii[i] = c[i].id; }
            ok = s->reweight(s->reweight_ud, ii, pp, k);
            if (ok) for (int i = 0; i < k; i++) c[i].p = pp[i];
        }
        if (pp != pb) free(pp);
        if (ii != ib) free(ii);
        if (!ok) return -2;
    }
    double rem = 0.0;
    for (int i = 0; i < k; i++) rem += (double)c[i].p;
    if (!(rem > 0.0)) return c[0].id;
    for (int j = 0; j < n_children; j++) {
        int32_t ctok = child_toks[j];
        int hit_idx = -1;
        for (int i = 0; i < k; i++) {
            if (c[i].id == ctok) { hit_idx = i; break; }
        }
        double p_cur = (hit_idx >= 0 && rem > 0.0) ? ((double)c[hit_idx].p / rem) : 0.0;
        float u = rng_f32(&s->rng);
        if (p_cur >= 1.0 || (p_cur > 0.0 && (double)u < p_cur)) {
            if (matched_child) *matched_child = j;
            return ctok;
        }
        if (hit_idx >= 0 && c[hit_idx].p > 0.0f) {
            rem -= (double)c[hit_idx].p;
            c[hit_idx].p = 0.0f;
            if (!(rem > 0.0)) {
                if (matched_child) *matched_child = j;
                return ctok;
            }
        }
    }
    float r = rng_f32(&s->rng);
    double cum = 0.0;
    int last = k - 1;
    while (last > 0 && !(c[last].p > 0.0f)) last--;
    int pick = c[last].id;
    for (int i = 0; i < k; i++) {
        if (!(c[i].p > 0.0f)) continue;
        cum += (double)c[i].p / rem;
        if ((double)r < cum) { pick = c[i].id; break; }
    }
    return pick;
}

int sample_pick_tree_from_topk(sampler *s, const float *scaled_p, const int32_t *ids, int k,
                               const int32_t *child_toks, int n_children, int *matched_child) {
    if (matched_child) *matched_child = -1;
    if (!s || !scaled_p || !ids || k < 1 || k > 64) return -2;
    cand_t c[64];
    int m = 0;
    for (int i = 0; i < k; i++) {
        if (ids[i] < 0) break;
        c[m++] = (cand_t){ scaled_p[i], ids[i] };
    }
    if (m < 1) return -2;
    if (n_children <= 0 || !child_toks || s->script != NULL || s->temp <= 0.0f || s->temp < 1e-6f) {
        int tok = (s->temp <= 0.0f || s->temp < 1e-6f) ? c[0].id : pick_scaled(s, c, m, 0.0f, -1.0f, NULL);
        if (tok >= 0 && child_toks)
            for (int j = 0; j < n_children; j++)
                if (child_toks[j] == tok) { if (matched_child) *matched_child = j; break; }
        return tok;
    }
    return pick_scaled_tree_residual(s, c, m, 0.0f, child_toks, n_children, matched_child);
}

// RUNNER_SAMPLE_STATS=1 traces why the head fast path was or was not usable.
// Cached: this sits in the per-token path and getenv is not free.
static bool sample_stats(void) {
    static _Atomic int on = -1;
    if (on < 0) { const char *e = getenv("RUNNER_SAMPLE_STATS"); on = e && *e && strcmp(e, "0") != 0; }
    return on != 0;
}

// Head cap for the large-vocab fast path: distributions whose top-k/top-p
// survivors exceed this fall back to the exact full sort.
#define HEAD_CAP 4096

int sample_pick(sampler *s, float *logits, int n_vocab, sample_ok_fn ok, void *ud) {
    // A scripted reply (sample.h): the next scripted id, or a clean stop once
    // the script is spent. The constraint keeps its veto so a script that
    // walks off a grammar ends the turn rather than corrupting the validator.
    if (s->script) {
        if (s->script_at >= s->script_n) return s->script_fault ? -2 : -1;
        int tok = s->script[s->script_at++];
        if (tok < 0 || tok >= n_vocab) return -1;
        return !ok || ok(ud, tok) ? tok : -1;
    }
    // Greedy is a determinism request: return the model's argmax, unmodified.
    // The repeat penalty exists to add variety to *sampled* output and has no
    // meaning when the caller asked for the single most likely token, so it
    // does not run here. (It used to, which meant `--temp 0` could return a
    // token that was not the argmax — and made an exempt-list necessary just
    // to let a penalised model emit its own stop token.)
    if (s->temp > 0 && s->repeat_penalty != 1.0f) {
        // Once per DISTINCT token, however often it recurs in the window: the
        // reference semantics of transformers' RepetitionPenaltyLogitsProcessor
        // and llama.cpp's penalties sampler. Walking the window directly
        // applied it per occurrence, so a token seen k times was scaled by
        // penalty^k. Sorting a copy puts repeats side by side.
        int32_t win[sizeof(s->recent) / sizeof(*s->recent)];
        int n_win = s->n_recent;
        memcpy(win, s->recent, sizeof(*win) * (size_t)n_win);
        qsort(win, (size_t)n_win, sizeof(*win), tok_cmp);
        for (int i = 0; i < n_win; i++) {
            int tok = win[i];
            if (i > 0 && tok == win[i - 1]) continue;
            // The window is filled from the token stream, whose ids are bounded
            // by the TOKENIZER's vocabulary (or a draft model's) rather than by
            // the length of this logits array. The penalty below writes through
            // `tok`, so an id the logits cannot hold is dropped here — this is
            // the only place recent[] is used as an index, which is why the
            // bound lives at the indexing site instead of in sampler_accept,
            // where n_vocab is not known.
            if (tok < 0 || tok >= n_vocab) continue;
            bool exempt = false;
            for (int k = 0; k < s->n_no_penalty; k++)
                if (s->no_penalty[k] == tok) { exempt = true; break; }
            if (exempt) continue;
            if (logits[tok] > 0) logits[tok] /= s->repeat_penalty;
            else                 logits[tok] *= s->repeat_penalty;
        }
    }

    // fast paths that avoid sorting the whole vocabulary. A temperature so
    // small that logits/temp overflows float (below ~1e-37) is argmax in
    // intent and would otherwise turn every candidate into NaN, which the
    // cumulative walk answers with the LEAST likely token.
    if (s->temp <= 0 || s->temp < 1e-6f) {
        // The first index holding the greatest logit. Finding the value and
        // then its index are two loops a compiler vectorises; the one loop
        // that tracks the index is not (445 us against 20 at 128k entries).
        // A NaN can leave the first loop without a value any entry equals;
        // the index-tracking loop then answers, as it always did.
        int best = sample_argmax(logits, n_vocab);
        if (!ok || ok(ud, best)) return best;
    } else if (ok) {
        // constrained + sampled: quick check whether the unconstrained flow
        // would need filtering at all is not worth it; fall through
    }

    float temp = s->temp > 0 ? s->temp : 1.0f;
    int want_k = (s->top_k > 0 && s->top_k < n_vocab) ? s->top_k : n_vocab;

    // Large-vocab fast path: sorting a 128k-entry vocabulary costs ~12ms per
    // token — it halved Llama-3.2's measured decode rate. Everything top-k /
    // top-p can keep lives in a small head of the distribution, so find that
    // head with counting passes and sort only it. Exactness: the head holds
    // every token above a logit threshold; it is used only once it provably
    // contains the whole surviving set (>= top_k candidates, or at least
    // top_p of the total mass, whose cutoff prefix then lies inside). The
    // whole-vocabulary softmax denominator is passed through, so each
    // candidate's probability is what the full sort would have given it.
    // "No filter at all" -- top-k off, top-p 1.0, min-p off -- used to be the
    // ONE configuration excluded from the fast path, so the case asking for
    // the least work paid a full-vocabulary sort every token. That is what the
    // shipped mistral and gpt-oss presets request, and it cost them 38-48% of
    // decode. It can be served from a head too: the roulette walk stops at the
    // first token whose cumulative mass reaches `r`, so any head carrying more
    // than `r` of the total mass provably contains that token. Draw `r` up
    // front to size the head with; it is passed to whichever path runs, so the
    // RNG still advances exactly once per call and a seeded run is unchanged.
    bool no_filter = want_k >= n_vocab && s->top_p >= 1.0f && s->min_p <= 0.0f;
    float r_pre = -1.0f;
    // A reweight needs every surviving candidate's probability (the
    // tournament's per-layer mean is over all of them), which a no-filter
    // head does not carry; that one configuration takes the full sort.
    bool head_ok = !(no_filter && s->reweight);
    if (no_filter && head_ok && !ok && s->temp > 0 && n_vocab >= 4096)
        r_pre = rng_f32(&s->rng);

    // Every combination now has a head criterion, so the fast path is always
    // worth attempting; it still retreats to the full sort when the head
    // cannot be shown to contain the survivors.
    // top-k is served by selection, not by a threshold head. The head could
    // only satisfy `m >= want_k` by widening until it held k entries, and the
    // loosening schedule multiplies a NEGATIVE log-threshold by 4 — one step
    // takes it from p_max/1024 to p_max/e^27, which admits most of the
    // vocabulary and overflows HEAD_CAP. Measured on Qwen3-8B and
    // Ministral-8B: the first head carries 99% of the mass in ~11 entries,
    // fails `m >= 40`, and the next step overflows. Relaxing the criterion is
    // not available either, because pick_scaled renormalises over exactly the
    // k it is given, so serving 11 where 40 were asked changes every
    // probability. Selection gives the true k in O(n) and is exact.
    if (!ok && s->temp > 0 && want_k < n_vocab) {
        cand_t small[256];
        cand_t *c = want_k <= 256 ? small : malloc(sizeof(cand_t) * (size_t)want_k);
        if (c) {
            top_sorted(logits, temp, n_vocab, want_k, c);
            int pick = pick_scaled(s, c, want_k, 0, r_pre, NULL);
            if (sample_stats()) fprintf(stderr, "[smp select k=%d]", want_k);
            if (c != small) free(c);
            return pick;
        }
        // allocation failed: fall through to the full-sort path below
    }
    if (!ok && head_ok && s->temp > 0 && n_vocab >= 4096) {
        // the max over the finite logits (a NaN is never one, R6.91)
        int i0 = 0;
        while (i0 < n_vocab && fp_isnan(logits[i0])) i0++;
        float mx = i0 < n_vocab ? logits[i0] / temp : 0.0f;
        for (int i = i0 + 1; i < n_vocab; i++) {
            float v = logits[i] / temp;
            if (!fp_isnan(v) && v > mx) mx = v;
        }
        double total = 0;
        for (int i = 0; i < n_vocab; i++) {
            total += logit_mass(logits[i] / temp, mx);
            PM_IN_ORDER(total);
        }
        cand_t *h = malloc(sizeof(cand_t) * HEAD_CAP);
        if (h) {
            float t_log = logf(1.0f / 1024.0f);   // head: p >= p_max/1024
            for (int loosen = 0; loosen < 6; loosen++, t_log *= 4) {
                int m = 0;
                bool overflow = false;
                double head_mass = 0;
                for (int i = 0; i < n_vocab; i++) {
                    float v = logits[i] / temp;
                    if (!fp_isnan(v) && v - mx >= t_log) {   // a NaN is no candidate of the head
                        if (m == HEAD_CAP) { overflow = true; break; }
                        h[m++] = (cand_t){ v, i };
                        head_mass += expf(v - mx);
                        PM_IN_ORDER(head_mass);
                    }
                }
                if (overflow) { if (sample_stats()) fprintf(stderr, "[smp overflow m=%d]", m); break; }   // head too broad: full sort below
                // The head must provably contain the whole surviving set:
                // top_k candidates, or top_p of the mass, or -- with no filter
                // at all -- more mass than the draw `r` needs to land in.
                // Strictly greater, because the walk takes the first token
                // with cum > r and equality would leave it just past the end.
                bool enough;
                // want_k < n_vocab is handled by top_sorted above and never
                // reaches here.
                if (s->top_p < 1.0f)
                    // the top-p cutoff prefix lies inside a head carrying
                    // top_p of the mass
                    enough = head_mass >= (double)s->top_p * total;
                else if (s->min_p > 0.0f)
                    // min-p keeps everything within min_p of the best token,
                    // which is a LOGIT threshold — so a head cut at or below
                    // log(min_p) (or log(min_p)/temp when min_p applies prior
                    // to temperature scaling) provably contains the whole
                    // surviving set, whatever mass it happens to carry
                    enough = t_log <= (s->min_p_before_temp ? logf(s->min_p) / temp
                                                            : logf(s->min_p));
                else
                    // nothing filters: the walk stops at the first token whose
                    // cumulative mass reaches r, so a head carrying more than
                    // r of the total provably contains it
                    enough = head_mass > (double)r_pre * total;
                if (!enough) { if (sample_stats()) fprintf(stderr, "[smp short m=%d mass=%.4f need=%.4f]", m, head_mass/total, no_filter ? (double)r_pre : (double)s->top_p); continue; } // loosen the threshold and retry
                qsort(h, m, sizeof(cand_t), cand_cmp);
                int k = m < want_k ? m : want_k;
                // top_k active: softmax over the k survivors (historical
                // semantics); top_k off: normalize by the whole vocabulary
                bool fell_off = false;
                int pick = pick_scaled(s, h, k,
                                       want_k < n_vocab ? 0 : (float)total,
                                       r_pre, &fell_off);
                // The mass check is done in double while the walk accumulates
                // in float, so a draw sitting within an ulp of the head's edge
                // can still run off it. Retreat to the exact full sort rather
                // than return the head's last token, which is what the walk
                // falls back to and would be silently wrong.
                // (h is freed once, after the loop: freeing it here too was a
                // double free on every retreat, R6.91)
                if (fell_off) { if (sample_stats()) fprintf(stderr, "[smp felloff]"); break; }
                if (sample_stats()) fprintf(stderr, "[smp fast m=%d]", m);
                free(h);
                return pick;
            }
            free(h);
        }
    }

    if (!ok) {
        cand_t *c = malloc(sizeof(cand_t) * n_vocab);
        if (!c) return -2;  // allocation failure — an error, not a stop
        for (int i = 0; i < n_vocab; i++) c[i] = (cand_t){ logits[i] / temp, i };
        // R4.48.50: ranked by cand_rank_all, qsort's exact order at linear cost (the unfiltered sampler reaches here
        // whenever its head overflows, so the old full qsort cost ~18 ms on a 200K vocabulary every few dozen tokens);
        // the comparison sort only if the radix sort's buffer cannot be had
        if (sample_test_force_qsort || !cand_rank_all(c, n_vocab)) {
            atomic_fetch_add_explicit(&sample_test_full_sorts, 1, memory_order_relaxed);
            qsort(c, n_vocab, sizeof(cand_t), cand_cmp);
        }
        int pick = pick_scaled(s, c, want_k, 0, r_pre, NULL);
        free(c);
        return pick;
    }

    // Constrained. The candidates are the VALID entries of the vocabulary in
    // rank order: one for a greedy pick, the first top_k for a sampled one,
    // all of them when top-k is off. A model that is following its grammar
    // has them near the top, so the ranking is produced a prefix at a time:
    // the best 256 (or 4x the need), and eight times as many whenever a
    // prefix does not settle the pick. The filter is asked about the same
    // candidates in the same order as when this sorted the whole vocabulary
    // first, and it is asked about fewer of them.
    //
    // That sort, and with top-k off a filter call per vocabulary entry, ran
    // on every sampled token of a tool call, a JSON-mode reply and any turn
    // with a reasoning budget: 59 tok/s against 172 unconstrained on
    // SmolLM2-135M, 8.3 against 11.6 on Llama-3.2-3B (M1, 2026-10-02).
    int need = s->temp <= 0 ? 1 : want_k;
    // Top-k off: every valid candidate is in the distribution, so a prefix
    // settles the pick only when the entries below it provably cannot change
    // it (prefix_decide). A watermark with no other filter weighs every
    // survivor and takes the whole ranking.
    bool open_ended = need >= n_vocab;
    bool no_filter_c = s->top_p >= 1.0f && s->min_p <= 0.0f;
    cand_t *c = NULL, *valid = NULL;
    int m = need < 64 || open_ended ? 256 : need * 4, checked = 0, k = 0;
    if (open_ended && no_filter_c && s->reweight) m = n_vocab;
    double top = 0, total = 0, seen = 0;
    for (;;) {
        if (m > n_vocab) m = n_vocab;
        if (m == n_vocab && checked > 0) {
            // The last round would sort the whole vocabulary to rank what
            // lies below the `checked` entries already asked about, and in a
            // narrow grammar state (an enum member, a key) the filter turns
            // nearly all of it down: under top-k 20 on Qwen2.5-1.5B, 22 of 26
            // sampled tokens of a schema reply got here, and the sort was two
            // thirds of the constrained step (R3.23). Ask the filter about
            // each remaining entry once and rank only the ones it admits.
            // Every remaining entry ranks below the checked prefix, which is
            // the top `checked` under cand_cmp (a total order), so the
            // admitted ones, sorted, continue `valid` exactly as the full
            // sort would have; the filter is a trial and has no state.
            uint8_t *asked = calloc((size_t)n_vocab, 1);
            cand_t *gv = asked ? realloc(valid, sizeof(cand_t) * (size_t)n_vocab) : NULL;
            if (!gv) { free(asked); free(c); free(valid); return -2; }
            valid = gv;
            for (int i = 0; i < checked; i++) asked[c[i].id] = 1;
            int k0 = k;
            for (int id = 0; id < n_vocab; id++)
                if (!asked[id] && ok(ud, id))
                    valid[k++] = (cand_t){ logits[id] / temp, id };
            free(asked);
            qsort(valid + k0, (size_t)(k - k0), sizeof(cand_t), cand_cmp);
            if (k > need) k = need;
            break;
        }
        cand_t *gc = realloc(c, sizeof(cand_t) * (size_t)m);
        if (gc) c = gc;
        cand_t *gv = gc ? realloc(valid, sizeof(cand_t) * (size_t)m) : NULL;
        if (gv) valid = gv;
        if (!gc || !gv) { free(c); free(valid); return -2; }
        top_sorted(logits, temp, n_vocab, m, c);
        if (open_ended && checked == 0 && m < n_vocab) {
            // the whole vocabulary's mass, relative to its best entry: what
            // bounds how much the unexamined entries can still carry
            top = c[0].p;
            for (int i = 0; i < n_vocab; i++) {
                total += logit_mass(logits[i] / temp, c[0].p);
                PM_IN_ORDER(total);
            }
        }
        for (int i = checked; i < m && k < need; i++) {
            if (open_ended) seen += logit_mass_d(c[i].p, top);
            if (ok(ud, c[i].id)) valid[k++] = c[i];
        }
        checked = m;
        if (k >= need || m == n_vocab) break;
        if (open_ended && k > 0) {
            int pick = prefix_decide(s, valid, k, top, total, seen, c[m - 1].p,
                                     &r_pre);
            if (pick != -3) { free(c); free(valid); return pick; }
        }
        // Top-k on, and a sparse state: fewer than top_k of the entries
        // ranked so far are valid (an enum member, a key, punctuation), which
        // is most tokens of a schema-constrained reply. Whatever valid entries
        // lie below the ranked prefix would join the candidates, but together
        // they carry at most the mass of everything unexamined, so the same
        // bound that settles the open-ended case settles this one: when the
        // cutoff or the draw provably falls inside the prefix, the pick is
        // made here and the rest of the vocabulary is never asked. It used to
        // be asked on every such token, 150,000 validity checks at a time
        // (R3.23 measured 22 of 26 sampled tokens; R6.68.26). Not settled:
        // the rounds and the scan below go on as before, with the same draw.
        if (!open_ended && s->temp > 0 && k > 0) {
            if (!(total > 0)) {   // the vocabulary's mass, once per pick
                top = c[0].p;
                for (int i = 0; i < n_vocab; i++) {
                    total += logit_mass(logits[i] / temp, c[0].p);
                    PM_IN_ORDER(total);
                }
            }
            double seen_k = 0;
            for (int i = 0; i < m; i++) seen_k += logit_mass_d(c[i].p, top);
            int pick = prefix_decide(s, valid, k, top, total, seen_k, c[m - 1].p,
                                     &r_pre);
            if (pick != -3) { free(c); free(valid); return pick; }
        }
        // With top-k on, a prefix cannot settle the pick early, so once the
        // first two rounds have not found `need` admitted entries the rest of
        // the vocabulary is scanned (above) rather than sorted at 16,384
        // first: in the measured enum states that round was the next cost.
        m = !open_ended && m >= 2048 ? n_vocab : m > n_vocab / 8 ? n_vocab : m * 8;
    }
    free(c);
    int pick = k == 0 ? -1
             : s->temp <= 0 ? valid[0].id
             : pick_scaled(s, valid, k, 0, r_pre, NULL);
    free(valid);
    return pick;
}

int sample_pick_tree(sampler *s, float *logits, int n_vocab, sample_ok_fn ok, void *ud,
                     const int32_t *child_toks, int n_children, int *matched_child) {
    if (matched_child) *matched_child = -1;
    if (n_children <= 0 || !child_toks || s->script != NULL || s->temp <= 0.0f || s->temp < 1e-6f) {
        int tok = sample_pick(s, logits, n_vocab, ok, ud);
        if (tok >= 0 && child_toks) {
            for (int j = 0; j < n_children; j++)
                if (child_toks[j] == tok) { if (matched_child) *matched_child = j; break; }
        }
        return tok;
    }
    if (s->repeat_penalty != 1.0f) {
        int32_t win[sizeof(s->recent) / sizeof(*s->recent)];
        int n_win = s->n_recent;
        memcpy(win, s->recent, sizeof(*win) * (size_t)n_win);
        qsort(win, (size_t)n_win, sizeof(*win), tok_cmp);
        for (int i = 0; i < n_win; i++) {
            int tok = win[i];
            if (i > 0 && tok == win[i - 1]) continue;
            if (tok < 0 || tok >= n_vocab) continue;
            bool exempt = false;
            for (int k = 0; k < s->n_no_penalty; k++)
                if (s->no_penalty[k] == tok) { exempt = true; break; }
            if (exempt) continue;
            if (logits[tok] > 0) logits[tok] /= s->repeat_penalty;
            else                 logits[tok] *= s->repeat_penalty;
        }
    }
    float temp = s->temp > 0 ? s->temp : 1.0f;
    int want_k = (s->top_k > 0 && s->top_k < n_vocab) ? s->top_k : n_vocab;
    if (!ok && want_k < n_vocab) {
        cand_t small[256];
        cand_t *c = want_k <= 256 ? small : malloc(sizeof(cand_t) * (size_t)want_k);
        if (c) {
            top_sorted(logits, temp, n_vocab, want_k, c);
            int pick = pick_scaled_tree_residual(s, c, want_k, 0.0f, child_toks, n_children, matched_child);
            if (c != small) free(c);
            return pick;
        }
    }
    cand_t *c = malloc(sizeof(cand_t) * (size_t)n_vocab);
    if (!c) return -2;
    int k = 0;
    if (!ok) {
        for (int i = 0; i < n_vocab; i++) c[i] = (cand_t){ logits[i] / temp, i };
        k = n_vocab;
    } else {
        for (int i = 0; i < n_vocab; i++)
            if (ok(ud, i)) c[k++] = (cand_t){ logits[i] / temp, i };
        if (k == 0) { free(c); return -1; }
    }
    if (sample_test_force_qsort || !cand_rank_all(c, k)) {
        atomic_fetch_add_explicit(&sample_test_full_sorts, 1, memory_order_relaxed);
        qsort(c, (size_t)k, sizeof(cand_t), cand_cmp);
    }
    if (k > want_k) k = want_k;
    int pick = pick_scaled_tree_residual(s, c, k, 0.0f, child_toks, n_children, matched_child);
    free(c);
    return pick;
}

// ------------------------------------------------------ per-family presets
//
// Each entry uses the family's own published recommendation where one exists;
// `source` records which one, and --caps prints it. Where a family publishes
// nothing for a knob, the generic value is kept rather than invented — with
// one deliberate exception, phi3's repeat penalty, explained below.
//
// About repeat_penalty: it divides the raw logit, so the size of the nudge it
// gives is proportional to logit magnitude. Measured over models/, Llama-3.2's
// logits top out near +20 while Phi-3.5's reach about +65, which makes the
// same 1.1 setting roughly three times stronger on Phi-3.5. Penalty p shifts a
// logit x by x*(1 - 1/p); matching 1.1's effect at x=20 (a shift of ~1.8) at
// x=65 needs p ~= 1.03. That is where phi3's number comes from, and it is the
// only value in this table that is calibration rather than citation.
static const sampler_preset PRESETS[] = {
    // runner's historical fixed defaults; the fallback for families that
    // publish nothing. repeat_penalty 1.0 since 2026-09-15: the 1.10 this row
    // carried was runner's calibration, transformers and current llama.cpp
    // default the penalty off, and with a tool schema in the prompt it turned
    // every sampled call on /v1/completions into garbage (R4.12.7). A caller
    // who wants the penalty asks for it.
    { "generic", "runner defaults (no vendor recommendation for this model)",
      0.80f, 0.95f, 0.05f, 1.00f, 40 },

    // Muse-Glimmer-1.5's generation_config.json (meta-models/Muse-Glimmer-1.5-30B@4bc2b405): do_sample, temperature
    // 1.0, top_p 0.95, top_k 64, nothing else -- no min_p and no repetition penalty, so neither is added. Meta's and
    // Unsloth's GGUFs copy the same three into general.sampling.*. Muse-Glimmer-30B keeps the generic preset.
    { "muse15", "Muse-Glimmer-1.5 generation_config.json (temperature 1.0, top_p 0.95, top_k 64)",
      1.00f, 0.95f, 0.00f, 1.00f, 64 },

    // Qwen3 model card, "Best Practices" — thinking-mode settings, since
    // runner surfaces qwen3's thinking channel. (Non-thinking is 0.7/0.8/20.)
    // The card also states repetition_penalty 1.0 and warns against greedy.
    { "qwen3", "Qwen3 model card best practices (thinking mode)",
      0.60f, 0.95f, 0.00f, 1.00f, 20 },

    // OpenAI's gpt-oss model card: temperature 1.0 and top_p 1.0, and it
    // publishes no repetition penalty — which matters beyond taste here,
    // because the generic fallback's 1.10 silently diverges this model from
    // every reference implementation that defaults to 1.0.
    { "gpt-oss", "OpenAI gpt-oss model card (temperature 1.0, top_p 1.0)",
      1.00f, 1.00f, 0.00f, 1.00f, 0 },

    // Qwen2.5-Instruct generation_config.json
    { "qwen2.5", "Qwen2.5-Instruct generation_config.json",
      0.70f, 0.80f, 0.00f, 1.05f, 20 },

    // Meta's Llama-3.x-Instruct generation_config.json ships temperature 0.6
    // and top_p 0.9 and no top_k, so top-k filtering is off here.
    { "llama3", "Llama-3.x-Instruct generation_config.json (Meta); repeat_penalty 1.10 is runner's calibration",
      0.60f, 0.90f, 0.00f, 1.10f, 0 },

    // Mistral publish no sampling params in the v0.3 generation_config; these
    // are the documented Mistral API defaults.
    { "mistral", "Mistral AI API defaults (no params in v0.3 generation_config); repeat_penalty 1.10 is runner's calibration",
      0.70f, 1.00f, 0.00f, 1.10f, 0 },

    // mistralai/Ministral-3-*-Instruct-2512 model card: "We recommend starting
    // with a Temperature of 0.1" (its generation_config.json sets none);
    // nothing else is stated, so the rest are transformers' defaults
    { "ministral3", "Ministral 3 model card (temperature 0.1; no other params stated)",
      0.10f, 1.00f, 0.00f, 1.00f, 0 },

    // mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano Preview) model
    // card: "Recommended sampling: temperature=1.0, top_p=1.0 and min_p=0.005",
    // with min_p evaluated on raw pre-temperature probabilities before scaling.
    { "nemochonk", "Mistral 5 Nano Preview / NemoChonk model card (temperature 1.0, top_p 1.0, min_p 0.005 pre-temp)",
      1.00f, 1.00f, 0.005f, 1.00f, 0 },

    // moonshotai/Kimi-Linear-48B-A3B-Instruct and Kimi-K2-Instruct model cards:
    // recommended instruct temperature 0.6, top_p 1.0, no repetition penalty.
    { "kimi", "Moonshot Kimi-Linear / Kimi K2 model card (temperature 0.6, top_p 1.0)",
      0.60f, 1.00f, 0.00f, 1.00f, 0 },

    // moonshotai/Kimi-K3.1-Pro model card: "Unless otherwise specified, all
    // Kimi K3.1 Pro results use reasoning effort max, temperature = 1.0, and top-p = 0.95."
    { "kimi-k3", "Moonshot Kimi-K3.1-Pro model card (temperature 1.0, top_p 0.95)",
      1.00f, 0.95f, 0.00f, 1.00f, 0 },

    // google/gemma-3-4b-it generation_config.json: top_k 64, top_p 0.95,
    // do_sample, and NO temperature or repetition_penalty key (transformers'
    // defaults, 1.0 and 1.0); the Gemma team's stated optimum adds min_p 0.0
    // with 0.01 optional. This preset carried repeat_penalty 1.10 until
    // 2026-09-14: runner's own calibration wearing the vendor's citation.
    { "gemma3", "Gemma 3 generation_config.json (Google): temperature 1.0, "
                "top_k 64, top_p 0.95, no repetition penalty",
      1.00f, 0.95f, 0.00f, 1.00f, 64 },

    // google/gemma-4-{12B,E4B,26B-A4B,31B}-it generation_config.json, all
    // four identical: temperature 1.0, top_k 64, top_p 0.95, do_sample, no
    // repetition_penalty. Gemma 4 used to inherit Gemma 3's preset, and with
    // it a 1.10 penalty no Gemma config carries; at the family's own
    // temperature 1.0 that penalty turned every native tool call into
    // special-token soup (2026-09-14 Windows report, 12B QAT Q4_0: 0/4 with
    // the penalty, 4/4 without, nothing else changed).
    { "gemma4", "Gemma 4 generation_config.json (Google): temperature 1.0, "
                "top_k 64, top_p 0.95, no repetition penalty",
      1.00f, 0.95f, 0.00f, 1.00f, 64 },

    // Qwen/Qwen3.8-27B generation_config.json and model card, thinking mode
    // (the runner's default for the family): temperature 1.0, top_p 0.95,
    // top_k 20, min_p 0.0, repetition_penalty 1.0. (Instruct mode is 0.7 /
    // 0.8 / 20 with presence_penalty 1.5, which this sampler has no knob
    // for.) A qwen35 file whose name carries "qwen3" used to land on Qwen3's
    // 0.6.
    { "qwen38", "Qwen3.8 generation_config.json and model card (thinking mode)",
      1.00f, 0.95f, 0.00f, 1.00f, 20 },

    // Qwen/Qwen4-35B-A3B generation_config.json (e45bb952): temperature 1.0,
    // top_p 0.95, top_k 20 (R22.11). Chosen by the template (TMPL_QWEN4); the
    // qwen3-coder preset its function-XML declarations otherwise led to was
    // another family's.
    { "qwen4", "Qwen4 generation_config.json",
      1.00f, 0.95f, 0.00f, 1.00f, 20 },

    // Qwen/Qwen3-Coder-30B-A3B-Instruct generation_config.json: temperature
    // 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05. The penalty is NOT
    // taken: measured on the Linux CUDA host 2026-09-15 with the 30B-A3B Q4_K_M,
    // the report's own case A at the config's temperature, this sampler's
    // 1.05 read 0 of 8 well-formed calls (`<function=bash}` where the
    // protocol needs `>`, then an OpenAI-shaped JSON array as prose) and 1.0
    // read 8 of 8; at temperature 0, where the penalty is bypassed, the
    // model's format is clean. Same mechanism as the Gemma 4 finding: a
    // penalty on recently emitted tokens punishes re-typing the protocol's
    // own markers. Why the publisher's stack tolerates the value and this
    // sampler does not is an open question recorded with the evidence.
    { "qwen3-coder", "Qwen3-Coder generation_config.json (temperature 0.7, "
                     "top_p 0.8, top_k 20); repeat_penalty 1.0 by measurement, "
                     "the config's 1.05 corrupts the XML protocol here",
      0.70f, 0.80f, 0.00f, 1.00f, 20 },

    // ibm-granite/granite-4.2-{3b,8b} generation_config.json: temperature
    // 1.0, top_p 0.95, do_sample, nothing else (no top_k, no penalty); the
    // model card says the same "across all tasks and serving backends". It
    // used to fall through to the generic preset and its 1.10 penalty.
    { "granite42", "Granite 4.2 generation_config.json (IBM)",
      1.00f, 0.95f, 0.00f, 1.00f, 0 },

    // nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 generation_config.json:
    // temperature 1.0, top_p 0.95, do_sample, nothing else; the GGUF's
    // general.sampling carries the same two. The same numbers as granite42,
    // whose preset this family was served under until 2026-10-09.
    { "nemotron35", "Nemotron 3.5 Lightning generation_config.json (NVIDIA)",
      1.00f, 0.95f, 0.00f, 1.00f, 0 },

    // Qwen/Qwen3.5-4B model card, "Best Practices", thinking mode for
    // general tasks (the family's default): temperature 1.0, top_p 0.95,
    // top_k 20, min_p 0.0, repetition_penalty 1.0, plus a presence_penalty
    // of 1.5 this sampler has no knob for. The repository ships no
    // generation_config.json. Detected by template since 2026-09-07; until
    // 2026-10-02 the preset still came from the name and a Qwen 3.5 file
    // was served at Qwen3's 0.6, the card's setting for precise coding.
    { "qwen35", "Qwen3.5 model card best practices (thinking mode, general tasks)",
      1.00f, 0.95f, 0.00f, 1.00f, 20 },

    // Qwen/Qwen3.5-0.8B, whose template defaults thinking OFF: the card's
    // non-thinking text setting, temperature 1.0, top_p 1.0, top_k 20, min_p
    // 0.0 (its presence_penalty 2.0 has no knob here either).
    { "qwen35-nothink", "Qwen3.5-0.8B model card best practices (non-thinking mode, text)",
      1.00f, 1.00f, 0.00f, 1.00f, 20 },

    // openbmb/MiniCPM-V-4.7-35B-A3B(-gguf) README, "recommended instruct-mode
    // sampling parameters": temperature 0.7, top_p 0.95, top_k 100, min_p 0.0,
    // repetition_penalty 1.03 (its presence_penalty 0 is this sampler's).
    { "minicpmv", "MiniCPM-V 4.7 README (recommended instruct-mode sampling)",
      0.70f, 0.95f, 0.00f, 1.03f, 100 },

    // Qwen/Qwen3.6-35B-A3B model card, thinking mode for general tasks:
    // temperature 1.0, top_p 0.95, top_k 20, min_p 0.0 (Qwen 3.5's; its
    // presence_penalty 1.5 has no knob here either).
    { "qwen36", "Qwen3.6 model card best practices (thinking mode, general tasks)",
      1.00f, 0.95f, 0.00f, 1.00f, 20 },

    // nvidia/NVIDIA-Nemotron-Nano-9B-v2 model card: temperature 0.6 and
    // top_p 0.95 with reasoning on (the template's default), greedy with
    // reasoning off. No generation_config sampling keys. It used to fall
    // through to the generic preset.
    { "nemotron", "Nemotron Nano 9B v2 model card (reasoning on: temperature 0.6, top_p 0.95)",
      0.60f, 0.95f, 0.00f, 1.00f, 0 },

    // swiss-ai/Apertus-8B-Instruct-2509 model card: "We recommend setting
    // temperature=0.8 and top_p=0.9". Nothing else stated, so top_k and
    // min_p are off rather than the generic 40 and 0.05.
    { "apertus", "Apertus model card recommendation (temperature 0.8, top_p 0.9)",
      0.80f, 0.90f, 0.00f, 1.00f, 0 },

    // Phi-3.5-mini-instruct model card sample inference code, which runs
    // temperature 0.0 / do_sample False. Greedy by default is unusual but it
    // is what Microsoft publish; a caller wanting variety overrides --temp,
    // and the calibrated penalty above is waiting for them when they do.
    { "phi3", "Phi-3.5-mini-instruct model card sample inference args; repeat_penalty 1.03 is runner's calibration",
      0.00f, 1.00f, 0.00f, 1.03f, 0 },

    // SmolLM2-1.7B-Instruct model card: "We suggest to use temperature=0.2,
    // top_p=0.9".
    { "smollm2", "SmolLM2-Instruct model card suggestion; repeat_penalty 1.10 is runner's calibration",
      0.20f, 0.90f, 0.00f, 1.10f, 0 },

    // Mistral's Nemo card is explicit that this family departs from other
    // Mistral models: "Unlike previous Mistral models, Mistral Nemo requires
    // smaller temperatures. We recommend to use a temperature of 0.3." (their
    // sample code runs 0.35). Everything else inherits the mistral preset.
    { "mistral-nemo", "Mistral-Nemo-Instruct-2407 model card (temperature 0.3); repeat_penalty 1.10 is runner's calibration",
      0.30f, 1.00f, 0.00f, 1.10f, 0 },

    // OpenLLM-France Lucie-7B-Instruct generation_config.json:
    // temperature 0.6, top_p 0.9 (do_sample true; nothing else stated).
    { "lucie", "Lucie-7B-Instruct generation_config.json (OpenLLM-France); repeat_penalty 1.10 is runner's calibration",
      0.60f, 0.90f, 0.00f, 1.10f, 0 },

    // BSC salamandra-7b-instruct generation_config.json: temperature 0.6,
    // repetition_penalty 1.2 (no top_p/top_k stated, so both are off).
    { "salamandra", "salamandra-7b-instruct generation_config.json (BSC-LT)",
      0.60f, 1.00f, 0.00f, 1.20f, 0 },

    // OpenGPT-X Teuken-7B-instruct model card usage example:
    // temperature 0.7, top_p 0.95. An example rather than a stated best
    // practice — the weakest citation grade here, but it is what the vendor
    // publishes.
    { "teuken", "Teuken-7B-instruct model card usage example (OpenGPT-X); repeat_penalty 1.10 is runner's calibration",
      0.70f, 0.95f, 0.00f, 1.10f, 0 },

    // Gridcore Syntetik (the preset name is a published-artifact contract
    // and stays "gridcore"): a decoder that compiles requests into
    // auditable execution contracts. A contract compiler wants
    // deterministic, reproducible output under schema enforcement — not
    // creative sampling — so the preset is greedy with no repeat penalty
    // (a penalty on a constrained JSON grammar only distorts a
    // distribution the schema already pins). PROVISIONAL: aligned to the
    // stated "auditable/deterministic" design; may be revised once the
    // model's training settles.
    { "gridcore", "Gridcore Syntetik contract compiler (deterministic)",
      0.00f, 1.00f, 0.00f, 1.00f, 0 },
};
#define N_PRESETS ((int)(sizeof(PRESETS) / sizeof(PRESETS[0])))

const sampler_preset *sampler_preset_at(int i) {
    return i >= 0 && i < N_PRESETS ? &PRESETS[i] : NULL;
}

static const sampler_preset *by_name(const char *name) {
    for (int i = 0; i < N_PRESETS; i++)
        if (!strcmp(PRESETS[i].name, name)) return &PRESETS[i];
    return &PRESETS[0];
}

// case-insensitive substring search over a bounded lowercase copy
static bool has(const char *hay, const char *needle) {
    return hay && strstr(hay, needle) != NULL;
}

// Combined preset-matching identity: general.name plus the load path's
// basename. Quantizer metadata is unreliable — a real community conversion
// shipped general.name "snapshots" (the converter's HF cache directory) —
// and the filename usually still carries the family name. Substring matching
// over both is strictly more informative and no less safe.
void sampler_ident(const char *name, const char *path, char *buf, size_t n) {
    const char *base = NULL;
    if (path) {
        const char *slash = strrchr(path, '/');
        const char *bslash = strrchr(path, '\\');
        base = bslash > slash ? bslash + 1 : slash ? slash + 1 : path;
    }
    snprintf(buf, n, "%s %s", name ? name : "", base ? base : "");
}

const sampler_preset *sampler_preset_for(const char *arch, const char *name,
                                        int tmpl) {
    char lname[128];
    size_t n = name ? strlen(name) : 0;
    if (n >= sizeof(lname)) n = sizeof(lname) - 1;
    for (size_t i = 0; i < n; i++) lname[i] = (char)tolower((unsigned char)name[i]);
    lname[n] = 0;

    if (!arch) arch = "";
    const arch_id id = arch_find(arch)->id;
    // Gridcore Syntetik declares general.architecture "llama" (it is a
    // llama-shaped decoder) and general.name "gridcore-<size>", so the name
    // is what identifies it. Checked first: a suite-native model should never
    // fall through to a vendor preset. "syntetik" is accepted too in case the
    // published name changes to the product name.
    if (has(lname, "gridcore-") || has(lname, "syntetik"))
        return by_name("gridcore");

    // Architectures that name exactly one family.
    if (id == ARCH_NEMOCHONK) return by_name("nemochonk");
    if (id == ARCH_KIMI)      return by_name("kimi-k3");
    if (id == ARCH_GPT_OSS) return by_name("gpt-oss");
    if (id == ARCH_QWEN3)   return by_name("qwen3");
    if (id == ARCH_QWEN2)   return by_name("qwen2.5");
    if (id == ARCH_PHI3)    return by_name("phi3");
    // Families whose preset is the template's: the checkpoint's own
    // template names the family more reliably than its arch (qwen35 serves
    // both Ornith and Qwen 3.8, qwen3moe both Qwen3 and Qwen3-Coder) and
    // than its name.
    if (is_gemma4(tmpl) || id == ARCH_GEMMA4) return by_name("gemma4");
    if (tmpl == TMPL_QWEN38)      return by_name("qwen38");
    if (tmpl == TMPL_QWEN4)       return by_name("qwen4");
    if (tmpl == TMPL_MUSE15)      return by_name("muse15");
    if (tmpl == TMPL_QWEN3_CODER) return by_name("qwen3-coder");
    if (tmpl == TMPL_GRANITE42)   return by_name("granite42");
    if (tmpl == TMPL_NEMOTRON35)  return by_name("nemotron35");
    if (tmpl == TMPL_QWEN35)      return by_name("qwen35");
    if (tmpl == TMPL_QWEN35_NOTHINK) return by_name("qwen35-nothink");
    if (tmpl_minicpmv(tmpl))      return by_name("minicpmv");
    if (tmpl == TMPL_QWEN36)      return by_name("qwen36");
    if (tmpl == TMPL_NEMOTRON)    return by_name("nemotron");
    if (tmpl_apertus(tmpl))       return by_name("apertus");
    if (id == ARCH_GEMMA3) return by_name("gemma3");

    // The DETECTED TEMPLATE, where there is one, outranks every name test
    // below. Both signals answer "which family is this", but the template is
    // read out of the checkpoint while the name is a label a re-quantiser can
    // change; template.c already distinguishes the three Mistral framings by
    // their own text, and sample.c used to re-decide the same question from a
    // substring and disagree. Nemo is the case that bites: its model card
    // calls out temperature 0.3 as a departure from other Mistral models, so a
    // Nemo export whose name lost either "mistral" or "nemo" got the plain
    // Mistral preset at 0.7 while being rendered with the Nemo template.
    if (tmpl == TMPL_MISTRAL_V15) return by_name("nemochonk");
    if (tmpl == TMPL_KIMI_K3) return by_name("kimi-k3");
    if (tmpl == TMPL_KIMI) return by_name("kimi");
    if (tmpl == TMPL_MISTRAL_NEMO) return by_name("mistral-nemo");
    if (tmpl == TMPL_MISTRAL || tmpl == TMPL_MISTRAL_V1)
        return by_name("mistral");
    // the [SYSTEM_PROMPT] form is shared by Ministral 3, Devstral and
    // Magistral, whose cards recommend different settings: the name decides,
    // and only Ministral's is listed
    if (tmpl == TMPL_MISTRAL_SYS)
        return has(lname, "ministral") ? by_name("ministral3") : by_name("mistral");

    // Llama, Mistral and SmolLM2 GGUFs all declare `llama`, so only the model
    // name separates them. Checked before the llama-3 test because "smollm2"
    // and "mistral" never contain it, but a stray "llama" in a merge name
    // would otherwise win.
    // European families that declare `llama` and are separated by name only.
    // Nemo needs BOTH tokens: "nemotron" (NVIDIA) contains "nemo" and must
    // not land on Mistral's temperature recommendation.
    if (has(lname, "nemochonk")) return by_name("nemochonk");
    if (has(lname, "kimi")) return by_name("kimi");
    if (has(lname, "mistral") && has(lname, "nemo"))
        return by_name("mistral-nemo");
    if (has(lname, "lucie"))      return by_name("lucie");
    if (has(lname, "salamandra")) return by_name("salamandra");
    if (has(lname, "teuken"))     return by_name("teuken");
    if (has(lname, "mistral"))  return by_name("mistral");
    if (has(lname, "smollm"))   return by_name("smollm2");
    if (has(lname, "qwen3"))    return by_name("qwen3");
    if (has(lname, "qwen2"))    return by_name("qwen2.5");
    if (has(lname, "gemma-3") || has(lname, "gemma 3")) return by_name("gemma3");
    if (has(lname, "phi-3") || has(lname, "phi 3"))     return by_name("phi3");
    // "llama 3", "llama-3", "llama3" — and not "tinyllama-1.1b", which is a
    // different model with no published settings of its own
    if (has(lname, "llama 3") || has(lname, "llama-3") || has(lname, "llama3"))
        return by_name("llama3");

    return &PRESETS[0];
}

const sampler_preset *sampler_resolve(sampler *s, const char *arch,
                                      const char *name, int tmpl,
                                      const sampler_override *ov) {
    return sampler_resolve_file(s, arch, name, tmpl, NULL, ov);
}

const sampler_preset *sampler_resolve_file(sampler *s, const char *arch,
                                           const char *name, int tmpl,
                                           const sampler_file *file,
                                           const sampler_override *ov) {
    const sampler_preset *p = sampler_preset_for(arch, name, tmpl);
    // A scripted reply (a test hook, sample.h) never survives a resolve: the
    // pointer is per request and a caller resolving a sampler it declared
    // on the stack must not inherit a stale one from the stack's past.
    s->script = NULL;
    s->script_n = s->script_at = 0;
    s->script_fault = false;
    s->temp           = p->temp;
    s->top_p          = p->top_p;
    s->min_p          = p->min_p;
    s->repeat_penalty = p->repeat_penalty;
    s->top_k          = p->top_k;
    s->min_p_before_temp = !strcmp(p->name, "nemochonk");
    if (file) {
        if (file->has_temp)  s->temp  = file->temp;
        if (file->has_top_p) s->top_p = file->top_p;
        if (file->has_min_p) s->min_p = file->min_p;
        if (file->has_top_k) s->top_k = file->top_k;
    }
    if (ov) {
        if (ov->has_temp)           s->temp           = ov->temp;
        if (ov->has_top_p)          s->top_p          = ov->top_p;
        if (ov->has_min_p)          s->min_p          = ov->min_p;
        if (ov->has_top_k)          s->top_k          = ov->top_k;
        if (ov->has_repeat_penalty) s->repeat_penalty = ov->repeat_penalty;
    }
    return p;
}

void sampler_file_describe(const sampler_file *f, char *buf, size_t cap) {
    buf[0] = 0;
    if (!f || !(f->has_temp || f->has_top_p || f->has_min_p || f->has_top_k)) return;
    size_t n = (size_t)snprintf(buf, cap, "from the file (general.sampling.*):");
    const char *sep = " ";
    if (f->has_temp && n < cap)  { n += (size_t)snprintf(buf + n, cap - n, "%stemp %.2f", sep, (double)f->temp); sep = ", "; }
    if (f->has_top_p && n < cap) { n += (size_t)snprintf(buf + n, cap - n, "%stop_p %.2f", sep, (double)f->top_p); sep = ", "; }
    if (f->has_top_k && n < cap) { n += (size_t)snprintf(buf + n, cap - n, "%stop_k %d", sep, f->top_k); sep = ", "; }
    if (f->has_min_p && n < cap) { n += (size_t)snprintf(buf + n, cap - n, "%smin_p %.2f", sep, (double)f->min_p); }
}

void sampler_describe(const sampler *s, const sampler_preset *p,
                      char *buf, size_t cap) {
    // At temp <= 0 every shaping knob is bypassed (greedy argmax; see
    // sample_pick) — say so, or the banner reads as if repeat_penalty
    // applies and a reviewer comparing greedy output against another
    // engine burns time ruling it out. That happened; this line is the fix.
    if (s->temp <= 0) {
        snprintf(buf, cap, "%s (temp %.2f — greedy argmax; top_p/top_k/"
                 "min_p/repeat_penalty inactive)",
                 p ? p->name : "custom", (double)s->temp);
        return;
    }
    snprintf(buf, cap,
             "%s (temp %.2f, top_p %.2f, top_k %d, min_p %.2f, repeat_penalty %.2f)",
             p ? p->name : "custom", (double)s->temp, (double)s->top_p,
             s->top_k, (double)s->min_p, (double)s->repeat_penalty);
}

// TEST-ONLY (tests/test_sample_order.c): rank x[0..n) both ways, cand_rank_all and qsort with cand_cmp, from the
// same ascending-id input; the first index where the two orders differ, -1 when they are the same, -2 out of memory
int sample_test_rank_check(const float *x, int n) {
    cand_t *a = malloc(sizeof(cand_t) * (size_t)n), *b = malloc(sizeof(cand_t) * (size_t)n);
    int r = -2;
    if (a && b) {
        for (int i = 0; i < n; i++) a[i] = b[i] = (cand_t){ x[i], i };
        if (cand_rank_all(a, n)) {
            qsort(b, (size_t)n, sizeof(cand_t), cand_cmp);
            r = -1;
            for (int i = 0; i < n; i++) if (a[i].id != b[i].id) { r = i; break; }
        }
    }
    free(a); free(b);
    return r;
}
