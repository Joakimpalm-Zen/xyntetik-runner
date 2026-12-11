// CPU gate and CUDA card gate: real companion proposals plus controlled
// acceptance prefixes are checked against the same instance's solo image.
#include "runner.h"
#include "dspark.h"
#include "engine.h"
#ifdef _WIN32
#define env_set(k,v) _putenv_s(k,v)
#define env_unset(k) _putenv_s(k,"")
#else
#define env_set(k,v) setenv(k,v,1)
#define env_unset(k) unsetenv(k)
#endif
#include "inkling2_model.h"
#include "test_stdout.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 80, P = 16 };
static int best(const float *x,int n) {
    int b=0;for(int i=1;i<n;i++)if(x[i]>x[b])b=i;return b;
}
static bool breaker_test(void) {
    dspark_breaker b={.budget_tokens=256};
    for(int i=0;i<8;i++)dspark_breaker_solo(&b,1,true);
    if(!dspark_breaker_probe(&b,256))return false;
    dspark_breaker_round(&b,0,1,.1,3,3.1);
    if(b.pause!=32||dspark_breaker_probe(&b,250))return false;
    for(int i=0;i<32;i++)dspark_breaker_solo(&b,1,false);
    if(b.pause||!dspark_breaker_probe(&b,210)||!b.resample)return false;
    dspark_breaker_round(&b,7,8,.1,3,3.1);
    if(b.pause||b.probes!=1||b.count!=1)return false;
    for(int i=0;i<8;i++) {
        if(!dspark_breaker_probe(&b,200))return false;
        dspark_breaker_round(&b,7,8,.1,3,3.1);
    }
    if(b.count!=8||b.pause)return false;
    dspark_breaker c={.budget_tokens=256};
    for(int i=0;i<8;i++)dspark_breaker_solo(&c,1,true);
    if(!dspark_breaker_probe(&c,256))return false;
    dspark_breaker_round(&c,0,1,.5,4.7,5.2);
    for(int i=0;i<32;i++)dspark_breaker_solo(&c,1,false);
    return !dspark_breaker_probe(&c,210)&&c.disabled;
}
static bool oom_test(model_t *m,const char *path) {
    dspark *d=dspark_load(path,m);
    if(!d)return false;
    int count=dspark_test_alloc_count();
    dspark_free(d);
    for(int k=0;k<count;k++){
        dspark_test_alloc_fail_at(k);
        d=dspark_load(path,m);
        if(d){dspark_free(d);dspark_test_alloc_fail_at(-1);return false;}
    }
    dspark_test_alloc_fail_at(-1);
    printf("DSpark %d companion allocations failed in turn, all refused\n",count);
    return true;
}
static bool identity(model_t *m,const char *path) {
    bool ok=false;
    dspark *d=NULL;
    size_t state=model_inkling2_test_state_bytes(m), row=(size_t)m->n_vocab*sizeof(float);
    unsigned char *warm=malloc(state),*gold_state=malloc(state),*actual=malloc(state),*zero=malloc(state),*logits=malloc(N*row);
    if(!state||!warm||!gold_state||!actual||!zero||!logits)goto done;
    int32_t prompt[P],gold[N+1],draft[8],check[7];
    for(int i=0;i<P;i++)prompt[i]=(i*37+1)%m->n_vocab;
    float *lg=model_forward_batch(m,prompt,P,0,true);
    if(!lg||!model_inkling2_test_state(m,warm,state,false))goto done;
    gold[0]=best(lg,m->n_vocab);
    for(int i=0;i<N;i++){
        lg=model_forward(m,gold[i],P+i);if(!lg)goto done;
        memcpy(logits+(size_t)i*row,lg,row);
        gold[i+1]=best(lg,m->n_vocab);
    }
    if(!model_inkling2_test_state(m,gold_state,state,false)||
       !model_inkling2_test_state(m,warm,state,true))goto done;
    d=dspark_load(path,m);
    if(!d||!dspark_test_device_argmax(d))goto done;
    lg=model_forward_batch(m,prompt,P,0,true);
    if(!lg||best(lg,m->n_vocab)!=gold[0]||
       !model_inkling2_test_state(m,actual,state,false)||memcmp(warm,actual,state))goto done;
    // Independent context control: generate proposals at each position
    // after only solo commits, then rebuild the same context and verify
    // proposals after mixed rollback/full-accept rounds.
    int32_t solo_drafts[N][7];
    for(int i=0;i<N;i++) {
        if(i+8<=N&&!dspark_propose(d,gold[i],P+i,solo_drafts[i]))goto done;
        lg=model_forward(m,gold[i],P+i);
        if(!lg||memcmp(lg,logits+(size_t)i*row,row))goto done;
    }
    if(!model_inkling2_test_state(m,warm,state,true))goto done;
    dspark_reset(d);
    lg=model_forward_batch(m,prompt,P,0,true);
    if(!lg||best(lg,m->n_vocab)!=gold[0])goto done;
    int full=0,partial=0,reject=0,actual_rounds=0;
    for(int at=0,round=0;at<N;) {
        if(at+8>N) {
            lg=model_forward(m,gold[at],P+at);
            if(!lg||memcmp(lg,logits+(size_t)at*row,row))goto done;
            at++;continue;
        }
        draft[0]=gold[at];
        if(!dspark_propose(d,draft[0],P+at,draft+1)||memcmp(draft+1,solo_drafts[at],7*sizeof *draft))goto done;
        for(int i=1;i<8;i++)if(draft[i]<0||draft[i]>=m->n_vocab)goto done;
        // Explicit zero-commit exercises the discarded tail and the draft
        // cursor. Proposing again at the same anchor must produce the same IDs.
        if(round==0) {
            if(!model_inkling2_test_state(m,actual,state,false)||
               !model_forward_verify(m,draft,8,P+at)||
               !model_inkling2_verify_commit(m,0)||
               !model_inkling2_test_state(m,zero,state,false))goto done;
            if(memcmp(actual,zero,state))goto done;
            if(!dspark_propose(d,draft[0],P+at,check)||memcmp(check,draft+1,sizeof check))goto done;
        }
        int keep=1;
        switch(round%4) {
            case 0: memcpy(draft,gold+at,8*sizeof *draft);keep=8;full++;break;
            case 1: memcpy(draft,gold+at,3*sizeof *draft);
                    draft[3]=(gold[at+3]+1)%m->n_vocab;keep=3;partial++;break;
            case 2: draft[1]=(gold[at+1]+1)%m->n_vocab;keep=1;reject++;break;
            default: while(keep<8&&draft[keep]==gold[at+keep])keep++;
                     actual_rounds++;break;
        }
        if(!model_forward_verify(m,draft,8,P+at))goto done;
        for(int i=0;i<keep;i++) {
            lg=model_spec_row_logits(m,i);
            if(!lg||memcmp(lg,logits+(size_t)(at+i)*row,row))goto done;
        }
        if(!model_inkling2_verify_commit(m,keep))goto done;
        at+=keep;round++;
    }
    if(!model_inkling2_test_state(m,actual,state,false)||memcmp(actual,gold_state,state))goto done;
    printf("DSpark %d greedy tokens, state %zu bytes exact; full=%d partial=%d reject=%d actual=%d\n",
           N,state,full,partial,reject,actual_rounds);
    uint64_t transfers[4];
    dspark_test_transfers(d,transfers);
    if(model_inkling2_cuda(m)) {
        if(!transfers[0]||transfers[1]!=28*transfers[0]||!transfers[3])goto done;
        printf("DSpark resident: %llu draft reads, %llu D2H bytes, %llu queue H2D bytes, %llu queue D2D bytes\n",
               (unsigned long long)transfers[0],(unsigned long long)transfers[1],
               (unsigned long long)transfers[2],(unsigned long long)transfers[3]);
    } else if(transfers[0]||transfers[1]||transfers[2]||transfers[3])goto done;
    ok=full&&partial&&reject&&actual_rounds;
done:
    dspark_free(d);free(warm);free(gold_state);free(actual);free(zero);free(logits);
    return ok;
}

typedef struct { unsigned char bytes[256*512]; size_t n; } rendered;
static int emit(void *ud,const char *b,int n) {
    rendered *r=ud;
    if(n<0||(size_t)n>sizeof r->bytes-r->n)return 1;
    memcpy(r->bytes+r->n,b,(size_t)n);r->n+=(size_t)n;
    return 0;
}
static bool prompt_ids(tokenizer *tok,int32_t *ids,int n,bool prose) {
    static const char code[]=
        "static int lower_bound(const int *a, int n, int key) {\n"
        "    int lo = 0, hi = n;\n"
        "    while (lo < hi) {\n"
        "        int mid = lo + (hi - lo) / 2;\n"
        "        if (a[mid] < key) lo = mid + 1;\n"
        "        else hi = mid;\n"
        "    }\n"
        "    return lo;\n"
        "}\n";
    static const char text[]=
        "The morning light moved across the quiet harbor while a small boat "
        "followed the shore. A visitor sat near the water and described the "
        "changing sky, the distant hills, and the ordinary rhythm of the town. "
        "Later the friends stopped at a cafe and talked about their plans.\n";
    const char *src=prose?text:code;
    size_t len=strlen(src);
    char *p=malloc(len*512+1);if(!p)return false;
    for(int i=0;i<512;i++)memcpy(p+(size_t)i*len,src,len);
    p[len*512]=0;
    bool ok=tok_encode(tok,p,ids,n,true,false)==n;
    free(p);return ok;
}
static size_t diff_count(const unsigned char *a,const unsigned char *b,size_t n) {
    if(!memcmp(a,b,n))return 0;
    size_t count=0;for(size_t i=0;i<n;i++)count+=a[i]!=b[i];return count;
}
static bool engine_identity(model_t *m,const char *path,int warm,int gen,bool prose,bool timing) {
    // One target instance, one placement, and an identical initial physical
    // image. Re-prefill the same tokens with the companion bound to inject
    // the committed features; compare that warm image before every decode.
    tokenizer tk={0};engine e={0};sampler smp={0};
    int32_t *ids=malloc((size_t)warm*sizeof *ids),*gold=malloc((size_t)gen*sizeof *gold);
    size_t bytes=model_inkling2_test_state_bytes(m);
    unsigned char *start=malloc(bytes),*end=malloc(bytes),*got=malloc(bytes);
    rendered *gold_text=calloc(1,sizeof *gold_text),*actual=calloc(1,sizeof *actual);
    bool ok=false;double baseline=0;
    if(!ids||!gold||!bytes||!start||!end||!got||!gold_text||!actual||!tokenizer_init(&tk,&m->gf))goto cleanup;
    if(!prompt_ids(&tk,ids,warm,prose))goto cleanup;
    smp.temp=0;smp.repeat_penalty=1;smp.rng=7;
    if(!engine_init(&e,m,&tk,&smp))goto cleanup;
    e.ignore_eos=true;
    float *lg=engine_feed(&e,ids,warm);
    if(!lg||!model_inkling2_test_state(m,start,bytes,false))goto cleanup;
    if(engine_generate(&e,lg,gen,emit,gold_text,&baseline)!=gen||(e.oom||e.fwd_failed||e.constraint_fault[0])||e.pos!=warm+gen||
       !model_inkling2_test_state(m,end,bytes,false))goto cleanup;
    memcpy(gold,e.hist+warm,(size_t)gen*sizeof *gold);
    for(int mode=0;mode<(timing?1:2);mode++) {
        if(!model_inkling2_test_state(m,start,bytes,true))goto cleanup;
        engine_reset(&e);
        e.dspark=dspark_load(path,m);
        if(!e.dspark)goto cleanup;
        lg=engine_feed(&e,ids,warm);
        if(!lg||!model_inkling2_test_state(m,got,bytes,false)||memcmp(start,got,bytes))goto cleanup;
        if(mode==0)env_set("RUNNER_TEST_DSPARK_BREAKER_OFF","1");else env_unset("RUNNER_TEST_DSPARK_BREAKER_OFF");
        actual->n=0;double elapsed=0;
        int made=engine_generate(&e,lg,gen,emit,actual,&elapsed);
        if(made!=gen||(e.oom||e.fwd_failed||e.constraint_fault[0])||e.pos!=warm+gen||
           !model_inkling2_test_state(m,got,bytes,false))goto cleanup;
        size_t td=0;for(int i=0;i<gen;i++)td+=gold[i]!=e.hist[warm+i];
        size_t bd=actual->n>gold_text->n?actual->n-gold_text->n:gold_text->n-actual->n;
        bd+=diff_count(actual->bytes,gold_text->bytes,actual->n<gold_text->n?actual->n:gold_text->n);
        size_t sd=diff_count(got,end,bytes);
        printf("{\"arm\":\"%s\",\"breaker\":\"%s\",\"tokens\":%d,\"state_bytes\":%zu,"
               "\"token_diffs\":%zu,\"byte_diffs\":%zu,\"state_diffs\":%zu,"
               "\"baseline_s\":%.9f,\"drafted_s\":%.9f,\"speedup\":%.9f,"
               "\"T1_ms\":%.9f,\"D_ms\":%.9f,\"V8_ms\":%.9f,"
               "\"rounds\":%d,\"accepted\":%d,\"drafted\":%d,\"pauses\":%d,\"probes\":%d}\n",
               prose?"prose":"code",mode?"on":"off",gen,bytes,td,bd,sd,
               baseline,elapsed,baseline/elapsed,baseline*1000/gen,e.dspark_metrics.draft*1000,
               e.dspark_metrics.verify*1000,e.dspark_metrics.rounds,e.spec_st.accepted,e.spec_st.drafted,
               e.dspark_metrics.pauses,e.dspark_metrics.probes);
        if(td||bd||sd||dspark_faulted(e.dspark)||(!mode&&!e.dspark_metrics.rounds))goto cleanup;
        dspark_free(e.dspark);e.dspark=NULL;
    }
    ok=true;
cleanup:
    env_unset("RUNNER_TEST_DSPARK_BREAKER_OFF");
    engine_release(&e);tokenizer_free(&tk);
    free(ids);free(gold);free(start);free(end);free(got);free(gold_text);free(actual);
    return ok;
}
int main(int argc,char **argv) {
    test_stdout_by_line();
    if(argc!=4&&argc!=5)return 2;
    bool cpu=!strcmp(argv[3],"cpu"),real=!strcmp(argv[3],"real");
    if((real&&argc!=5)||(!real&&(argc!=4||(!cpu&&strcmp(argv[3],"cuda")))))return 2;
    bool timing=real&&!strcmp(argv[4],"timing"),prose=real&&!strcmp(argv[4],"prose");
    if(real&&!timing&&!prose&&strcmp(argv[4],"code"))return 2;
    model_params p={0};
    p.gpu_mode=cpu?GPU_OFF:GPU_AUTO;
    p.n_ctx=real?4608:320;p.n_batch=real?64:16;p.n_threads=real?8:2;
    p.kv_q8=real;
    p.dspark_reserve=dspark_fit_bytes(argv[2],p.n_ctx,p.n_batch,&p.dspark_host_bytes);
    model_t *m=calloc(1,sizeof *m);
    if(!m)return 1;
    bool ok=breaker_test()&&model_load(m,argv[1],&p)&&model_inkling2_cuda(m)!=cpu&&
        !model_spec_verify_ok(m)&&model_inkling2_verify_enable(m);
    if(ok&&!cpu) {
        char placement=0;
        ok=model_inkling2_cuda_placement(m,&placement,NULL,NULL)&&placement=='W'&&model_inkling2_cuda_host_stacks(m,NULL)==0&&
            model_inkling2_cuda_prompt_width(m)>0;
    }
    if(ok) {
        if(real)ok=engine_identity(m,argv[2],4096,timing?32:256,prose,timing);
        else ok=(!cpu||oom_test(m,argv[2]))&&identity(m,argv[2])&&engine_identity(m,argv[2],16,256,false,false);
    }
    model_free(m);free(m);
    if(!ok)fprintf(stderr,"FAIL: DSpark identity / breaker\n");
    return ok?0:1;
}
