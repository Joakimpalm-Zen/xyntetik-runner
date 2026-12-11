// RNR-010: GGUF typed getters must validate the source type, sign, range, and
// finiteness instead of reinterpreting the union — and gguf_open must reject
// duplicate metadata keys / tensor names. A crafted or corrupt file must not
// turn into huge or type-confused geometry.
#include "runner.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned char *b; size_t n, cap; } buf;
static void bput(buf *w, const void *p, size_t n) {
    if (w->n + n > w->cap) { w->cap = (w->n + n) * 2 + 64; w->b = realloc(w->b, w->cap); assert(w->b); }
    memcpy(w->b + w->n, p, n); w->n += n;
}
static void bu32(buf *w, uint32_t v) { bput(w, &v, 4); }
static void bu64(buf *w, uint64_t v) { bput(w, &v, 8); }
static void bi32(buf *w, int32_t v)  { bput(w, &v, 4); }
static void bf32(buf *w, float v)    { bput(w, &v, 4); }
static void bstr(buf *w, const char *s) { uint64_t n = strlen(s); bu64(w, n); bput(w, s, n); }
static void bstrn(buf *w, const char *s, size_t n) { bu64(w, n); bput(w, s, n); }
static void bkey(buf *w, const char *k, uint32_t type) { bstr(w, k); bu32(w, type); }

// assemble a GGUF from a prebuilt KV blob and tensor-info blob, padded to 32
static void write_gguf(const char *path, buf *kv, uint64_t nkv, buf *ti, uint64_t nt) {
    buf w = {0};
    bu32(&w, 0x46554747); bu32(&w, 3); bu64(&w, nt); bu64(&w, nkv);
    if (kv) bput(&w, kv->b, kv->n);
    if (ti) bput(&w, ti->b, ti->n);
    while (w.n % 32) { unsigned char z = 0; bput(&w, &z, 1); }
    FILE *f = fopen(path, "wb"); assert(f);
    assert(fwrite(w.b, 1, w.n, f) == w.n);
    fclose(f); free(w.b);
}

static void test_getter_validation(void) {
    // one file carrying every awkward scalar type
    buf kv = {0};
    uint64_t n = 0;
    bkey(&kv, "good_u32", GGUF_T_U32);   bu32(&kv, 42);                 n++;
    bkey(&kv, "neg_i32",  GGUF_T_I32);   bi32(&kv, -5);                 n++;
    bkey(&kv, "huge_u64", GGUF_T_U64);   bu64(&kv, (1ull << 40));       n++;
    bkey(&kv, "nan_f32",  GGUF_T_F32);
    { uint32_t nan_bits = 0x7fc00000u; bput(&kv, &nan_bits, 4); }        n++;
    bkey(&kv, "frac_f32", GGUF_T_F32);   bf32(&kv, 3.5f);               n++;
    bkey(&kv, "true_b",   GGUF_T_BOOL);  { unsigned char t = 1; bput(&kv, &t, 1); } n++;
    bkey(&kv, "a_str",    GGUF_T_STR);   bstr(&kv, "hello");            n++;

    const char *path = "getters.gguf";
    write_gguf(path, &kv, n, NULL, 0);
    free(kv.b);

    gguf_file g;
    assert(gguf_open(&g, path));

    // u32: valid unsigned survives; negative / out-of-range / non-integral all
    // fall back to the default rather than becoming garbage geometry
    assert(gguf_get_u32(&g, "good_u32", 99) == 42);
    assert(gguf_get_u32(&g, "neg_i32",  99) == 99);   // -5 must not become 4294967291
    assert(gguf_get_u32(&g, "huge_u64", 99) == 99);   // > UINT32_MAX
    assert(gguf_get_u32(&g, "nan_f32",  99) == 99);
    assert(gguf_get_u32(&g, "frac_f32", 99) == 99);   // 3.5 is not an integer
    assert(gguf_get_u32(&g, "true_b",   99) == 99);   // bool is not a u32
    assert(gguf_get_u32(&g, "a_str",    99) == 99);
    assert(gguf_get_u32(&g, "absent",   99) == 99);

    // f32: floats pass through, ints cast, NaN/non-numeric fall back
    assert(gguf_get_f32(&g, "frac_f32", 0.0f) == 3.5f);
    assert(gguf_get_f32(&g, "neg_i32",  0.0f) == -5.0f);
    assert(gguf_get_f32(&g, "good_u32", 0.0f) == 42.0f);
    assert(gguf_get_f32(&g, "nan_f32",  1.0f) == 1.0f);   // NaN -> default
    assert(gguf_get_f32(&g, "a_str",    1.0f) == 1.0f);

    // bool: only a real bool key answers true
    assert(gguf_get_bool(&g, "true_b",  false) == true);
    assert(gguf_get_bool(&g, "good_u32", false) == false); // u32 is not a bool
    assert(gguf_get_bool(&g, "absent",  true)  == true);

    gguf_close(&g);
    remove(path);
    printf("ok: typed getters validate type/sign/range/finiteness\n");
}

static void test_u32_idx_getter(void) {
    // gemma-4 E2B publishes feed_forward_length as a per-layer ARRAY
    // (6144/12288 alternating); every other export publishes one scalar.
    // The per-index getter must serve both, with the scalar answering every
    // index, and must not let a wrong-typed or short array become geometry.
    buf kv = {0};
    uint64_t n = 0;
    bkey(&kv, "ff_scalar", GGUF_T_U32); bu32(&kv, 7);                    n++;
    bkey(&kv, "ff_arr", GGUF_T_ARR);
    bu32(&kv, GGUF_T_U32); bu64(&kv, 3);
    bu32(&kv, 6144); bu32(&kv, 12288); bu32(&kv, 6144);                  n++;
    bkey(&kv, "ff_i32_arr", GGUF_T_ARR);
    bu32(&kv, GGUF_T_I32); bu64(&kv, 2);
    bi32(&kv, 512); bi32(&kv, -4);                                       n++;
    bkey(&kv, "ff_f32_arr", GGUF_T_ARR);
    bu32(&kv, GGUF_T_F32); bu64(&kv, 2);
    bf32(&kv, 1.0f); bf32(&kv, 2.0f);                                    n++;

    const char *path = "getters-idx.gguf";
    write_gguf(path, &kv, n, NULL, 0);
    free(kv.b);

    gguf_file g;
    assert(gguf_open(&g, path));

    // a scalar answers every index (uniform width models)
    assert(gguf_get_u32_idx(&g, "ff_scalar", 0, 99) == 7);
    assert(gguf_get_u32_idx(&g, "ff_scalar", 34, 99) == 7);
    // an array answers per index
    assert(gguf_get_u32_idx(&g, "ff_arr", 0, 99) == 6144);
    assert(gguf_get_u32_idx(&g, "ff_arr", 1, 99) == 12288);
    assert(gguf_get_u32_idx(&g, "ff_arr", 2, 99) == 6144);
    // out of range is the default, never a read past the array
    assert(gguf_get_u32_idx(&g, "ff_arr", 3, 99) == 99);
    // signed elements validate like the scalar getter: negatives fall back
    assert(gguf_get_u32_idx(&g, "ff_i32_arr", 0, 99) == 512);
    assert(gguf_get_u32_idx(&g, "ff_i32_arr", 1, 99) == 99);
    // float arrays are not integer geometry
    assert(gguf_get_u32_idx(&g, "ff_f32_arr", 0, 99) == 99);
    assert(gguf_get_u32_idx(&g, "absent", 0, 99) == 99);

    gguf_close(&g);
    remove(path);
    printf("ok: per-index u32 getter serves scalar and array forms\n");
}

static void write_tensor_info(buf *ti, const char *name) {
    bstr(ti, name);
    bu32(ti, 1);            // n_dims
    bu64(ti, 1);            // ne[0]
    bu32(ti, 0);            // type F32
    bu64(ti, 0);            // offset
}

static void test_duplicate_keys_rejected(void) {
    buf kv = {0};
    bkey(&kv, "dup.key", GGUF_T_U32); bu32(&kv, 1);
    bkey(&kv, "dup.key", GGUF_T_U32); bu32(&kv, 2);
    const char *path = "dupkey.gguf";
    write_gguf(path, &kv, 2, NULL, 0);
    free(kv.b);
    gguf_file g;
    assert(!gguf_open(&g, path) && "duplicate metadata key must be rejected");
    remove(path);
    printf("ok: duplicate metadata keys rejected\n");
}

static void test_duplicate_tensor_names_rejected(void) {
    buf ti = {0};
    write_tensor_info(&ti, "blk.0.weight");
    write_tensor_info(&ti, "blk.0.weight");
    const char *path = "duptensor.gguf";
    write_gguf(path, NULL, 0, &ti, 2);
    free(ti.b);
    gguf_file g;
    assert(!gguf_open(&g, path) && "duplicate tensor name must be rejected");
    remove(path);
    printf("ok: duplicate tensor names rejected\n");
}

static void test_embedded_nul_identities_rejected(void) {
    gguf_file g;

    // Keys and scalar strings are exposed through strcmp/strlen APIs. Their
    // on-disk length must not describe bytes after a NUL that every consumer
    // would ignore, or a different key/value can masquerade as a trusted one.
    buf kv = {0};
    static const char bad_key[] = "general.architecture\0.not-really";
    bstrn(&kv, bad_key, sizeof(bad_key) - 1);
    bu32(&kv, GGUF_T_STR);
    bstr(&kv, "llama");
    write_gguf("nul-key.gguf", &kv, 1, NULL, 0);
    free(kv.b);
    assert(!gguf_open(&g, "nul-key.gguf"));
    remove("nul-key.gguf");

    kv = (buf){0};
    bkey(&kv, "general.architecture", GGUF_T_STR);
    static const char bad_value[] = "llama\0.not-really";
    bstrn(&kv, bad_value, sizeof(bad_value) - 1);
    write_gguf("nul-value.gguf", &kv, 1, NULL, 0);
    free(kv.b);
    assert(!gguf_open(&g, "nul-value.gguf"));
    remove("nul-value.gguf");

    // Tensor lookup is also C-string based. Use an unsupported type so this
    // minimal fixture needs no data section; the identity check must still be
    // what refuses it.
    buf ti = {0};
    static const char bad_tensor[] = "output.weight\0.decoy";
    bstrn(&ti, bad_tensor, sizeof(bad_tensor) - 1);
    bu32(&ti, 1); bu64(&ti, 1); bu32(&ti, 44); bu64(&ti, 0);
    write_gguf("nul-tensor.gguf", NULL, 0, &ti, 1);
    free(ti.b);
    assert(!gguf_open(&g, "nul-tensor.gguf"));
    remove("nul-tensor.gguf");

    printf("ok: embedded NUL cannot alias GGUF C-string identities\n");
}

// A tensor whose ggml type this build does not know keeps its descriptor (the
// type is "checked at use time" by the loader, which reports it by name), but
// its stored offset is never validated — computing the extent needs a block
// size this build does not have. So the offset must not survive as a pointer:
// it is an arbitrary 64-bit value out of an untrusted file, and every consumer
// of a tensor already treats data == NULL as "nothing to read here".
static void test_unsupported_type_tensor_has_no_data(void) {
    buf ti = {0};
    bstr(&ti, "mystery.weight");
    bu32(&ti, 1);                       // n_dims
    bu64(&ti, 1);                       // ne[0]
    bu32(&ti, 44);                      // a ggml type this build cannot decode
    bu64(&ti, 1ull << 60);              // an offset nowhere near the mapping
    const char *path = "unsupportedtype.gguf";
    write_gguf(path, NULL, 0, &ti, 1);
    free(ti.b);

    gguf_file g;
    assert(gguf_open(&g, path) && "an unknown tensor type is reported by its user");
    gguf_tensor *t = gguf_find_tensor(&g, "mystery.weight");
    assert(t && t->type == 44);
    assert(t->data == NULL && "an unvalidated offset must not become a pointer");
    assert(t->nbytes == 0);
    gguf_close(&g);
    remove(path);
    printf("ok: an undecodable tensor type carries no data pointer\n");
}

// A tensor's data offset must be a multiple of general.alignment (the GGUF
// spec; 32 when the key is absent) and leave its blocks 4-byte aligned: a
// block's fields are read in place (an f16 scale, an F32 value), and an offset
// that breaks either makes every decode read misaligned, undefined behaviour.
// The fuzzer found a file with a Q4_0 norm at offset 131,071 that the loader
// took and the decode then read at an odd address (2026-11-16). Refused by
// name, in the full and in the header-only open; the same file at an aligned
// offset loads (the control).
static void write_two_tensors(const char *path, uint64_t q_off, int align_key) {
    buf kv = {0}, ti = {0};
    uint64_t nkv = 0;
    if (align_key) { bkey(&kv, "general.alignment", 4); bu32(&kv, (uint32_t)align_key); nkv = 1; }
    bstr(&ti, "a.weight"); bu32(&ti, 1); bu64(&ti, 8);  bu32(&ti, 0); bu64(&ti, 0);      // F32, 32 bytes
    bstr(&ti, "b.weight"); bu32(&ti, 1); bu64(&ti, 32); bu32(&ti, 2); bu64(&ti, q_off);  // Q4_0, 18 bytes
    write_gguf(path, &kv, nkv, &ti, 2);
    free(kv.b); free(ti.b);
    FILE *f = fopen(path, "ab"); assert(f);
    unsigned char z[128] = {0};
    assert(fwrite(z, 1, sizeof z, f) == sizeof z);
    fclose(f);
}

static void test_misaligned_tensor_offset_refused(void) {
    const char *path = "misaligned.gguf";
    gguf_file g;
    write_two_tensors(path, 32, 0);
    assert(gguf_open(&g, path) && "the control: the same file with an aligned offset loads");
    gguf_close(&g);
    write_two_tensors(path, 33, 0);
    assert(!gguf_open(&g, path) && "an offset off the default 32-byte alignment must be refused");
    assert(!gguf_open_header(&g, path) && "and refused by the header-only open too");
    write_two_tensors(path, 40, 0);
    assert(!gguf_open(&g, path) && "a multiple of 8 but not of 32 breaks the default alignment");
    write_two_tensors(path, 40, 8);
    assert(gguf_open(&g, path) && "a multiple of the file's own general.alignment loads");
    gguf_close(&g);
    write_two_tensors(path, 33, 1);
    assert(!gguf_open(&g, path) && "general.alignment 1 cannot leave a block misaligned");
    remove(path);
    printf("ok: a tensor offset that breaks the alignment is refused\n");
}

#include "test_stdout.h"
int main(void) {
    test_stdout_by_line();
    test_getter_validation();
    test_u32_idx_getter();
    test_duplicate_keys_rejected();
    test_duplicate_tensor_names_rejected();
    test_embedded_nul_identities_rejected();
    test_unsupported_type_tensor_has_no_data();
    test_misaligned_tensor_offset_refused();
    printf("all gguf getter tests passed\n");
    return 0;
}
