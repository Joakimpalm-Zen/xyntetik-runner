// R6.161.21: the worker path must never choose arithmetic based on malloc.
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>

static _Atomic int armed, fail_alloc, alloc_calls, free_calls;
static void *watch_malloc(size_t n) {
    if (atomic_load(&armed)) {
        atomic_fetch_add(&alloc_calls, 1);
        if (atomic_load(&fail_alloc)) return NULL;
    }
    return malloc(n);
}
static void watch_free(void *p) {
    if (atomic_load(&armed)) atomic_fetch_add(&free_calls, 1);
    free(p);
}
#define malloc watch_malloc
#define free watch_free
#include "../src/model.c"
#undef malloc
#undef free
#include "test_stdout.h"

static uint32_t rnd = 0x12345678;
static uint32_t next_word(void) { return rnd = rnd * 1664525u + 1013904223u; }
static float val(void) { return ((int32_t)(next_word() >> 8) - 8388608) * (1.0f / 8388608.0f); }

static void fill_weights(unsigned char *w, int type, int ni, int no) {
    size_t rb = ggml_row_size(type, ni);
    for (int r = 0; r < no; r++) {
        unsigned char *row = w + (size_t)r * rb;
        if (type == T_F32 || type == T_BF16) {
            for (int i = 0; i < ni; i++) {
                float f = val() * .14f;
                uint32_t bits;
                memcpy(&bits, &f, 4);
                if (type == T_F32) memcpy(row + 4*i, &f, 4);
                else { uint16_t bf = (uint16_t)(bits >> 16); memcpy(row + 2*i, &bf, 2); }
            }
        } else {
            size_t bs = ggml_type_size(type);
            for (size_t b = 0; b < rb; b += bs) {
                for (size_t k = 0; k < bs; k++) row[b+k] = (unsigned char)(next_word() >> 24);
                if (type == T_MXFP4) row[b] = 118 + (next_word() % 6);
                else {
                    uint16_t h = f32_to_f16(.013f);
                    memcpy(row+b, &h, 2);
                    if (type == T_Q4_K) memcpy(row+b+2, &h, 2);
                }
            }
        }
    }
}
static int n_fail;
static size_t ordinary_allocs, ordinary_frees, forced_allocs, forced_frees, diff_bf16, words_bf16;
static void ck(bool yes, const char *what) {
    if (!yes) { fprintf(stderr, "FAIL: %s\n", what); n_fail++; }
}
static void run_case(tpool *tp, FILE *dump, int type, int ni, int no, int nb, bool i8) {
    size_t rb = ggml_row_size(type, ni), nx = (size_t)nb*ni, ny = (size_t)nb*no;
    unsigned char *w = malloc(rb*no);
    float *x = malloc(nx*sizeof(float)), *a = malloc(ny*sizeof(float)), *b = malloc(ny*sizeof(float));
    void *xq = i8 ? malloc(i8_act_size(ni)*(size_t)nb) : NULL;
    if (!w || !x || !a || !b || (i8&&!xq)) abort();
    fill_weights(w,type,ni,no);
    for (size_t i=0;i<nx;i++) x[i]=val();
    if (i8) for (int c=0;c<nb;c++) i8_quant_act(x+(size_t)c*ni,(unsigned char *)xq+(size_t)c*i8_act_size(ni),ni);
    gguf_tensor weight = {.type=type,.data=w,.scale=1.0f,.n_dims=2,.ne={(uint64_t)ni,(uint64_t)no,1,1}};
    snprintf(weight.name,sizeof weight.name,"blk.7.ffn_down_exps.weight");
    mv_job job = {.w=&weight,.x=x,.y=a,.n_in=ni,.n_batch=nb,.x_stride=ni,.y_stride=no,.rsz=rb,
                  .xq=xq,.xq_stride=i8?i8_act_size(ni):0};
    atomic_store(&alloc_calls,0);atomic_store(&free_calls,0);
    atomic_store(&fail_alloc,0);atomic_store(&armed,1);
    tpool_run(tp,mv_rows,&job,no);
    atomic_store(&armed,0);
    ordinary_allocs += (size_t)atomic_load(&alloc_calls);
    ordinary_frees += (size_t)atomic_load(&free_calls);
    if(dump) ck(fwrite(a,sizeof(float),ny,dump)==ny,"write baseline bytes");
    job.y=b;
    atomic_store(&alloc_calls,0);atomic_store(&free_calls,0);
    atomic_store(&fail_alloc,1);atomic_store(&armed,1);
    tpool_run(tp,mv_rows,&job,no);
    atomic_store(&armed,0);
    forced_allocs += (size_t)atomic_load(&alloc_calls);
    forced_frees += (size_t)atomic_load(&free_calls);
    size_t diffs=0;
    for(size_t i=0;i<ny;i++)diffs+=memcmp(a+i,b+i,sizeof(float))!=0;
    if(type==T_BF16) {diff_bf16+=diffs;words_bf16+=ny;}
#ifndef MV_RED_BASE
    ck(!atomic_load(&job.failed), "reserved worker scratch remained available");
    ck(!diffs,"forced worker allocation failure leaves every word identical");
#endif
    if(type==T_BF16) printf("BF16 ni=%d cnt=%d out=%d: %zu/%zu words differ\n",ni,nb,no,diffs,ny);
    free(w);free(x);free(a);free(b);free(xq);
}
#ifndef MV_RED_BASE
static void missing_scratch(const char *model_path) {
    // Direct forced absence, with a real grouped BF16 geometry.
    int ni=512,no=16*8,nb=14;
    size_t rb=ggml_row_size(T_BF16,ni);
    unsigned char *w=malloc(rb*no);
    float *x=malloc((size_t)nb*ni*sizeof(float)),*y=malloc((size_t)nb*no*sizeof(float));
    if(!w||!x||!y)abort();
    fill_weights(w,T_BF16,ni,no);
    for(int i=0;i<nb*ni;i++)x[i]=val();
    gguf_tensor weight={.type=T_BF16,.data=w,.scale=1,.ne={512,128,1,1},.n_dims=2};
    snprintf(weight.name,sizeof weight.name,"blk.7.ffn_down_exps.weight");
    mv_job job={.w=&weight,.x=x,.y=y,.n_in=ni,.n_batch=nb,.x_stride=ni,.y_stride=no,.rsz=rb,.expert=198};
    tpool *bare=tpool_create(16);
    if(!bare)abort();
    atomic_store(&armed,1);atomic_store(&alloc_calls,0);atomic_store(&free_calls,0);
    tpool_run(bare,mv_rows,&job,no);
    atomic_store(&armed,0);
    ck(atomic_load(&job.failed),"missing tile arena reported a failed job");
    ck(!atomic_load(&alloc_calls)&&!atomic_load(&free_calls),"missing scratch did not allocate or choose fallback");
    for(int i=0;i<nb*no;i++)ck(y[i]==0,"failed job did not expose stale data");
    tpool_destroy(bare);free(w);free(x);free(y);
    if(!model_path)return;
    model_t m={0};
    model_params p={.gpu_mode=GPU_OFF,.n_ctx=64,.n_batch=16,.n_threads=2};
    if(!model_load(&m,model_path,&p)) {ck(false,"load failure test fixture");return;}
    tpool *reserved=m.tp;
    ck(tpool_scratch_bytes(reserved) == model_mv_scratch_bytes(&m.gf, p.n_threads),
       "fit scratch charge agrees with the allocated pool");
    m.tp=tpool_create(2);m.prefill_pass=true;
    int32_t ids[8]={1,3,4,5,6,7,8,9};
    ck(m.tp&&model_forward_batch(&m,ids,8,0,true)==NULL&&model_forward_failed(&m),
       "missing scratch failed actual prefill and poisoned the sequence");
    ck(model_forward(&m,1,8)==NULL,"poisoned sequence refused a later forward");
    tpool_destroy(m.tp);m.tp=reserved;
    model_kv_host_wrote(&m,0);
    ck(model_forward_batch(&m,ids,8,0,true)!=NULL&&!model_forward_failed(&m),
       "explicit reset with reserved scratch restored the route");
    model_free(&m);
}
#endif
int main(int argc,char **argv) {
    test_stdout_by_line();
    bool write_dump = argc > 1 && strcmp(argv[1], "-");
    FILE *dump = write_dump ? fopen(argv[1], "wb") : NULL;
    if (write_dump && !dump) return 2;
    f16_init();
#ifdef MV_RED_BASE
    tpool *tp=tpool_create(16);
#else
    tpool *tp=mv_pool_create(16,2048);
#endif
    if(!tp || tpool_size(tp)!=16)return 2;
    const int types[]={T_F32,T_BF16,T_Q8_0,T_Q4_K,T_MXFP4};
    const int cols[]={10,11,14};
    for(size_t k=0;k<sizeof types/sizeof *types;k++)
        for(int n=512;n<=2048;n*=4)
            for(size_t c=0;c<sizeof cols/sizeof *cols;c++)run_case(tp,dump,types[k],n,16*19,cols[c],false);
    run_case(tp,dump,T_Q8_0,512,16*7,14,true);
    run_case(tp,dump,T_BF16,512,16*3,11,false);
    tpool_destroy(tp);
    if(dump)fclose(dump);
    printf("mv_rows: normal allocations=%zu normal frees=%zu forced allocations=%zu forced frees=%zu BF16 diffs=%zu/%zu\n",
           ordinary_allocs,ordinary_frees,forced_allocs,forced_frees,diff_bf16,words_bf16);
#ifdef MV_RED_BASE
    // The base intentionally fails this gate; both scratch allocations
    // returning NULL are not reported as a failure by the old worker.
    ck(!diff_bf16 && !ordinary_allocs && !forced_allocs,"base worker silently changed arithmetic / allocated");
#else
    ck(!ordinary_allocs&&!ordinary_frees&&!forced_allocs&&!forced_frees,"no worker allocator calls even under injection");
    missing_scratch(argc>2?argv[2]:NULL);
#endif
    return n_fail?1:0;
}
