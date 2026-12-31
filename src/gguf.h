// GGUF container: header, metadata key/values, tensor directory.
#ifndef RUNNER_GGUF_H
#define RUNNER_GGUF_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

enum gguf_val_type {
    GGUF_T_U8 = 0, GGUF_T_I8, GGUF_T_U16, GGUF_T_I16, GGUF_T_U32, GGUF_T_I32,
    GGUF_T_F32, GGUF_T_BOOL, GGUF_T_STR, GGUF_T_ARR, GGUF_T_U64, GGUF_T_I64,
    GGUF_T_F64,
};
typedef struct {
    uint64_t n;
    char    *s;             // NUL-terminated copy
} gg_str;

typedef struct {
    char       *key;
    uint32_t    type;       // gguf_val_type
    // scalar value (widened)
    union { uint64_t u64; int64_t i64; double f64; bool b; } v;
    uint64_t    raw;        // original scalar bits for F32/F64 finiteness checks
    gg_str      str;        // GGUF_T_STR
    // GGUF_T_ARR
    uint32_t    arr_type;
    uint64_t    arr_n;
    const void *arr_raw;    // scalar arrays: packed little-endian, points into mmap
    gg_str     *arr_str;    // string arrays: parsed copies
} gguf_kv;

typedef struct {
    char     name[128];
    uint32_t type;          // ggml_type
    uint32_t n_dims;
    uint64_t ne[4];         // ne[0] = row length (fastest dim)
    void    *data;
    uint64_t nbytes;
    float    scale;         // per-tensor companion `<base>.scale` (1.0 = none):
                            // a graph-level operand some exports (NVIDIA
                            // ModelOpt NVFP4) ship beside the weight; the
                            // effective weight is stored * scale
    uint64_t header_offset; // absolute byte offset for header-only split planning, data stays NULL
    bool     has_scale_companion;  // a scalar F32 companion exists, including header-only reads
} gguf_tensor;

typedef struct {
    void       *map;
    size_t      map_size;
    size_t      data_offset; // byte offset of tensor data in `map` (past header)
    char       *map_path;    // exact opened path of `map` (single file or part 0)
    void      **maps;       // split GGUF ownership; NULL for a single file
    size_t     *map_sizes;
    size_t     *map_data_offsets; // per-part tensor data offset; NULL for single file
    char      **map_paths;  // exact opened path per split part; NULL for single file
    uint32_t    n_maps;
    uint64_t    mapped_size; // mapped bytes, or estimated bytes for header-only handles
    uint32_t    version;
    uint64_t    n_tensors, n_kv;
    gguf_kv    *kv;
    gguf_tensor *tensors;
    // Header-only parse (gguf_open_header): the data section was never
    // required to be present, every tensor's `data` is NULL, and `data_bytes`
    // is what the header SAYS the data section spans. Nothing may read tensor
    // contents through such a handle -- the NULL is deliberate, so a mistake
    // faults instead of reading whatever the mapping happens to hold.
    bool        header_only;
    bool        mincore_safe; // every mapped part is owned or writable (kernel 134fca9063ad)
    uint64_t    data_bytes;
} gguf_file;

bool         gguf_open(gguf_file *g, const char *path);
void         gguf_close(gguf_file *g);
gguf_kv     *gguf_get(gguf_file *g, const char *key);
uint32_t     gguf_get_u32 (gguf_file *g, const char *key, uint32_t dflt);
uint32_t     gguf_get_u32_idx(gguf_file *g, const char *key, uint64_t idx,
                              uint32_t dflt);
// Full-width element of an integer array (the qwen4exp PLE hash multipliers
// are 45-bit constants a u32 reader would collapse to the default).
uint64_t     gguf_get_u64_idx(gguf_file *g, const char *key, uint64_t idx,
                              uint64_t dflt);
float        gguf_get_f32 (gguf_file *g, const char *key, float dflt);
bool         gguf_get_bool(gguf_file *g, const char *key, bool dflt);
const char  *gguf_get_str (gguf_file *g, const char *key, const char *dflt);
gguf_tensor *gguf_find_tensor(gguf_file *g, const char *name);
uint64_t     gguf_mapped_size(const gguf_file *g);
// The mappings this handle owns: one for a single file, one per part for a
// split GGUF. Walk them with these rather than reading `map`/`map_size`
// directly -- those describe the FIRST part only, so anything that locks,
// unlocks or measures the whole model (mlock, munlock, residency) must
// iterate. Part `i` past the end is (NULL, 0).
uint32_t     gguf_map_count(const gguf_file *g);
void        *gguf_map_part(const gguf_file *g, uint32_t i, size_t *size);
// Byte offset of the tensor data section within mapping part `i` (skipping
// the GGUF header and metadata prefix). Returns 0 if out of range.
size_t       gguf_map_data_offset(const gguf_file *g, uint32_t i);
const char  *gguf_map_path(const gguf_file *g, uint32_t i);
// Parse metadata and tensor DESCRIPTORS from a file whose data section may be
// absent or short -- a header-only download, or the first few megabytes of a
// remote file. This is a separate read path on purpose: gguf_open() refuses a
// file whose data section does not cover the tensors it declares, and that
// refusal is a safety property (it is what stops a truncated or crafted file
// from pointing a tensor at memory outside the mapping). Nothing here weakens
// it. This path instead answers a different question -- "what would this file
// need if I downloaded it" -- and marks the handle so tensor data cannot be
// read through it. For a split GGUF read every part's header.
bool         gguf_open_header(gguf_file *g, const char *path);
typedef enum {
    GGUF_HEADER_OK,
    GGUF_HEADER_UNREADABLE,
    GGUF_HEADER_INVALID_SPLIT,
    GGUF_HEADER_UNREADABLE_PART,
    GGUF_HEADER_INCONSISTENT_PART,
    GGUF_HEADER_NO_MEMORY,
} gguf_header_error_code;
typedef struct {
    gguf_header_error_code code;
    uint32_t part;              // 1-based when the failure identifies a part
    uint32_t part_count;
} gguf_header_error;
bool         gguf_open_header_with_error(gguf_file *g, const char *path, gguf_header_error *error);
// The path of part i (0-based) of the set `path` belongs to, and the number of parts in *count (1 for a
// single file, whose only part is itself). False for an index past the end, an unreadable header, or a
// split file whose name does not follow <prefix>-NNNNN-of-NNNNN.gguf.
bool         gguf_split_part_path(const char *path, uint32_t i, char *out, size_t cap, uint32_t *count);
// R19.17.1: the name a split set goes by whichever part opens it, the first part's path (<prefix>-00001-of-N.gguf),
// with the set's part count and its bytes (every part's; -1 if a part cannot be read). A single file is itself: 1
// part, its own size. false: the path's header cannot be read.
bool         gguf_set_name(const char *path, char *first, size_t cap, uint32_t *n_parts, long long *bytes);
// Attach a second, independently opened GGUF to `g` as one more mapped part:
// its tensors join g's directory (a name g already has is skipped, g's copy
// wins) and its mapping is owned and unmapped by g from then on. `extra`'s
// metadata is released; read what you need from it BEFORE attaching. Used
// for a companion file that carries blocks the main file does not (the
// NextN/MTP head of a trunk exported without one). Returns false with
// `extra` still open on allocation failure.
bool         gguf_attach(gguf_file *g, gguf_file *extra);
// The header-only equivalent: retain g's metadata, copy only new tensor
// descriptors, and charge their declared bytes (not duplicated weights).
// No tensor data is mapped; extra is closed on success.
bool         gguf_attach_header(gguf_file *g, gguf_file *extra);

#endif // RUNNER_GGUF_H
