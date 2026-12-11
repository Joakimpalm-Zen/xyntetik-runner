// R22.1.2: the three-block DFlash companion with the DSpark Markov head.
// Context K/V contains only committed target features. Noise lanes never
// enter the cache; the target retains sole authority over emitted tokens.
#include "dspark.h"
#include "inkling2_model.h"
#include "inkling2.h"
#include "gpu.h"
#include "quants.h"
#include "fpclass.h"
#include "compat.h"
#include "pmath.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

enum { BLOCK = 8, TAPS = 4, LAYERS = 3, QUEUE = 64 };
typedef struct {
    const gguf_tensor *mix, *cn, *an, *fn, *qn, *kn, *kcn;
    const gguf_tensor *q, *k, *v, *kc, *vc, *o, *gate, *up, *down;
    uint16_t *keys, *vals;
    int rows;
} draft_layer;
struct dspark {
    gguf_file gf;
    model_t *target;
    int H, F, Q, C, nh, nk, hd, R, V, window, ctx, pos, nq;
    float eps, rope, cap;
    draft_layer l[LAYERS];
    const gguf_tensor *rmix, *rn, *w1, *w2, *b2, *joint, *jb, *mask, *norm, *en, *emb, *head;
    float *queue, *mix, *nkbuf, *nvbuf, *rnn;
    float *x, *xn, *q, *k, *v, *att, *gate, *up, *tmp, *logits;
    float *state, *joint_in, *joint_out, *markov;
    gpu_ink2 *dev, *target_dev;
    gpu_dspark_cache *dev_cache;
    gpu_ink2_kv *target_kv;
    uint16_t *cache_k, *cache_v;
    int head_i, dev_i[58];
    bool bound, failed, muted;
};
static uint64_t round_alloc(uint64_t n) {
    uint64_t a = n >= 1024*1024 ? 2*1024*1024 : 512;
    return ((n + a - 1) / a) * a;
}
bool dspark_file(const char *path) {
    gguf_file g;
    if (!path || !gguf_open_header(&g, path)) return false;
    bool yes = !strcmp(gguf_get_str(&g, "general.architecture", ""), "dflash");
    gguf_close(&g);
    return yes;
}
uint64_t dspark_fit_bytes(const char *path, int ctx, int batch, uint64_t *host) {
    if (host) *host=0;
    gguf_file g;
    if (!path || !gguf_open_header(&g, path)) return 0;
    uint64_t total = 0;
    if (!strcmp(gguf_get_str(&g, "general.architecture", ""), "dflash")) {
        uint64_t H = gguf_get_u32(&g,"dflash.embedding_length",0);
        uint64_t F = gguf_get_u32(&g,"dflash.feed_forward_length",0);
        uint64_t C = (uint64_t)gguf_get_u32(&g,"dflash.attention.head_count_kv",0)*gguf_get_u32(&g,"dflash.attention.key_length",0);
        uint64_t Q = (uint64_t)gguf_get_u32(&g,"dflash.attention.head_count",0)*gguf_get_u32(&g,"dflash.attention.key_length",0);
        uint64_t win = gguf_get_u32(&g,"dflash.attention.sliding_window",0);
        uint64_t V = gguf_get(&g,"tokenizer.ggml.tokens") ? gguf_get(&g,"tokenizer.ggml.tokens")->arr_n : 0;
        // Bounds also used by the loader. Conservative charge for the
        // companion's resident tensors, workspace, independent F16 K/V,
        // target tap slabs and allocator rounding.
        if (H && H <= 8192 && F && F <= 32768 && V && V <= 400000 && C && C<=16384 && Q && Q<=16384 && g.n_tensors == 58) {
            for (uint64_t i = 0; i < g.n_tensors; i++) {
                if(g.tensors[i].nbytes > 512ull*1024*1024) {
                    gguf_close(&g); return 0;
                }
                total += round_alloc(g.tensors[i].nbytes);
            }
            uint64_t B = batch > 0 ? (uint64_t)batch : 256;
            if (ctx > 0 && B > (uint64_t)ctx) B = ctx;
            uint64_t N = ctx>0?(uint64_t)ctx:4096;
            if(win>N)win=N;
            if(host) *host=gguf_mapped_size(&g)+4*C*(N+2*win)
                  + 4*(QUEUE*(5*H+3*C)+8*B*H+32*H+8*(3*H+2*Q+2*C+2*F)+8*V+H+2048);
            const gguf_tensor *w1=gguf_find_tensor(&g,"markov_w1.weight");
            uint64_t R=w1?w1->ne[0]:256;
            uint64_t hd=gguf_get_u32(&g,"dflash.attention.key_length",1);
            if(!hd || hd>256 || R>256 || N>INT_MAX) {gguf_close(&g);return 0;}
            uint64_t local=win+7<N?win+7:N;
            total += round_alloc(gpu_dspark_work_floats((int)H,(int)F,(int)Q,(int)C,(int)R,(int)V,
                                                        (int)(Q/hd),(int)hd,(int)N)*sizeof(float))
                   + 4*round_alloc(2*local*C)+2*round_alloc(2*N*C)
                   + round_alloc(8*N*sizeof(int)) + 2*round_alloc(3*8*sizeof(uint64_t))
                   + round_alloc(7*sizeof(int)) + round_alloc(B*4*H*4) + round_alloc(8*4*H*4);
        }
    }
    gguf_close(&g);
    return total;
}
static bool same_kv(gguf_file *a, gguf_file *b, const char *key, bool required) {
    gguf_kv *x = gguf_get(a,key), *y = gguf_get(b,key);
    if (!x || !y) return !required && !x && !y;
    if (x->type != y->type) return false;
    if (x->type == GGUF_T_STR) return x->str.n == y->str.n && !memcmp(x->str.s,y->str.s,x->str.n);
    if (x->type != GGUF_T_ARR) {
        switch (x->type) {
        case GGUF_T_I8: case GGUF_T_I16: case GGUF_T_I32: case GGUF_T_I64: return x->v.i64 == y->v.i64;
        case GGUF_T_BOOL: return x->v.b == y->v.b;
        case GGUF_T_F32: case GGUF_T_F64: return x->raw == y->raw;
        default: return x->v.u64 == y->v.u64;
        }
    }
    if (x->arr_type != y->arr_type || x->arr_n != y->arr_n) return false;
    if (x->arr_type == GGUF_T_STR) {
        for (uint64_t i=0;i<x->arr_n;i++)
            if (x->arr_str[i].n != y->arr_str[i].n ||
                memcmp(x->arr_str[i].s,y->arr_str[i].s,x->arr_str[i].n)) return false;
    } else {
        for (uint64_t i=0;i<x->arr_n;i++)
            if (gguf_get_u64_idx(a,key,i,UINT64_MAX) != gguf_get_u64_idx(b,key,i,UINT64_MAX)) return false;
    }
    return true;
}
static const gguf_tensor *weight(dspark *d, const char *name, int in, int out, bool vector) {
    const gguf_tensor *w=gguf_find_tensor(&d->gf,name);
    if (!w || w->scale != 1.0f || w->n_dims != (vector ? 1u : 2u) ||
        w->ne[0] != (uint64_t)in || (!vector && w->ne[1] != (uint64_t)out) ||
        (vector ? w->type != T_F32 : (w->type != T_Q8_0 && (d->H==2304 || w->type != T_F32)))) {
        fprintf(stderr,"error: DSpark tensor %s has incompatible shape or format\n",name);
        return NULL;
    }
    return w;
}
static bool tensors(dspark *d) {
    int H=d->H,F=d->F,Q=d->Q,C=d->C,R=d->R,V=d->V,hd=d->hd;
#define GET(dst,name,i,o,v) do { if (!(dst=weight(d,name,i,o,v))) return false; } while(0)
    for (int i=0;i<LAYERS;i++) {
        draft_layer *l=&d->l[i];
        char name[96];
#define LGET(dst,s,a,b,v) do { snprintf(name,sizeof name,"blk.%d.%s.weight",i,s); GET(l->dst,name,a,b,v); } while(0)
        LGET(mix,"ctx_mix",4,1,true); LGET(cn,"ctx_norm",H,1,true);
        LGET(an,"attn_norm",H,1,true); LGET(fn,"ffn_norm",H,1,true);
        LGET(qn,"attn_q_norm",hd,1,true); LGET(kn,"attn_k_norm",hd,1,true); LGET(kcn,"attn_k_ctx_norm",hd,1,true);
        LGET(q,"attn_q",H,Q,false); LGET(k,"attn_k",H,C,false); LGET(v,"attn_v",H,C,false);
        LGET(kc,"attn_k_ctx",H,C,false); LGET(vc,"attn_v_ctx",H,C,false); LGET(o,"attn_output",Q,H,false);
        LGET(gate,"ffn_gate",H,F,false); LGET(up,"ffn_up",H,F,false); LGET(down,"ffn_down",F,H,false);
#undef LGET
    }
    GET(d->rmix,"markov_ctx_mix.weight",4,1,true); GET(d->rn,"markov_ctx_norm.weight",H,1,true);
    GET(d->w1,"markov_w1.weight",R,V,false); GET(d->w2,"markov_w2.weight",R,V,false);
    GET(d->b2,"markov_w2.bias",V,1,true); GET(d->joint,"joint_proj.weight",2*H+2*R,3*R,false);
    GET(d->jb,"joint_proj.bias",3*R,1,true); GET(d->mask,"mask_embd.weight",H,7,false);
    GET(d->norm,"output_norm.weight",H,1,true); GET(d->en,"token_embd_norm.weight",H,1,true);
#undef GET
    return true;
}
typedef struct { const gguf_tensor *w; const float *x; float *y; int B, ni, no; } dot_job;
static void dot_rows(void *ctx,int i0,int i1) {
    const dot_job *j=ctx;
    size_t rb=ggml_row_size(j->w->type,j->ni);
    for(int r=i0;r<i1;r++) {
        const void *row=(const char *)j->w->data+(size_t)r*rb;
        for(int t=0;t<j->B;t++) j->y[(size_t)t*j->no+r]=vec_dot(j->w->type,row,j->x+(size_t)t*j->ni,j->ni);
    }
}
static bool product(dspark *d,const gguf_tensor *w,int n,const float *x,float *y,int out) {
    int in=(int)w->ne[0];
    dot_job j={w,x,y,n,in,out}; tpool_run(d->target->tp,dot_rows,&j,out);
    return true;
}
static void row(const gguf_tensor *w,int id,float *out) {
    int n=(int)w->ne[0];
    dequant_row(w->type,(char *)w->data+(size_t)id*ggml_row_size(w->type,n),out,n);
}
static void norm(float *out,const float *x,const gguf_tensor *w,int n,float eps) {
    float ss=0; for(int i=0;i<n;i++) ss+=x[i]*x[i];
    float s=1.0f/sqrtf(ss/n+eps);
    const float *a=w->data; for(int i=0;i<n;i++) out[i]=x[i]*s*a[i];
}
static void rope(dspark *d,float *x,int pos,int heads) {
    int hd=d->hd, half=hd/2;
    // DFlash base uses normal (split-half / NEOX) RoPE.
    for(int i=0;i<half;i++) {
        float th=(float)pos*powf(d->rope,-2.0f*i/hd), c=cosf(th),s=sinf(th);
        for(int h=0;h<heads;h++) {
            float *z=x+(size_t)h*hd, a=z[i],b=z[i+half];
            z[i]=a*c-b*s; z[i+half]=a*s+b*c;
        }
    }
}
static void mix_features(dspark *d,float *out,const float *src,const gguf_tensor *m,const gguf_tensor *n) {
    const float *w=m->data;
    for(int i=0;i<d->H;i++) {
        float v=0; for(int k=0;k<TAPS;k++) v+=w[k]*src[(size_t)k*d->H+i];
        out[i]=v;
    }
    norm(out,out,n,d->H,d->eps);
}
static bool inject(dspark *d) {
    int n=d->nq,H=d->H,C=d->C;
    if(!n) return true;
    if(d->pos+n>d->ctx) return false;
    if(d->dev_cache) {
        if(!gpu_dspark_cache_inject(d->dev_cache,d->pos,n))return false;
        d->pos+=n;d->nq=0;
        return true;
    }
    for(int a=0;a<LAYERS;a++) {
        draft_layer *l=&d->l[a];
        for(int t=0;t<n;t++) mix_features(d,d->mix+(size_t)t*H,d->queue+(size_t)t*4*H,l->mix,l->cn);
        if(!product(d,l->kc,n,d->mix,d->nkbuf,C)||!product(d,l->vc,n,d->mix,d->nvbuf,C)) return false;
        for(int t=0;t<n;t++) {
            float *k=d->nkbuf+(size_t)t*C,*v=d->nvbuf+(size_t)t*C;
            for(int h=0;h<d->nk;h++) norm(k+(size_t)h*d->hd,k+(size_t)h*d->hd,l->kcn,d->hd,d->eps);
            rope(d,k,d->pos+t,d->nk);
            size_t at=(size_t)((d->pos+t)%l->rows)*C;
            uint16_t *keys=l->keys,*vals=l->vals;
            for(int i=0;i<C;i++) {keys[at+i]=f32_to_f16(k[i]);vals[at+i]=f32_to_f16(v[i]);}
        }
    }
    mix_features(d,d->rnn,d->queue+(size_t)(n-1)*4*H,d->rmix,d->rn);
    d->pos+=n;d->nq=0;
    return true;
}
static void receive_taps(void *ud,int pos,int n,const float *taps,bool verified);
void dspark_reset(dspark *d) {
    if(!d)return;
    d->pos=d->nq=0;
    // A breaker that exhausted this sequence's budget detached its tap
    // sink. Retry at an explicit new sequence, never in a paused forward.
    if(d->muted&&!d->failed&&!d->bound) {
        if(model_inkling2_taps_bind(d->target,receive_taps,d))d->bound=true;
        else dspark_disable(d);
    }
    if(d->bound)d->muted=false;
}
void dspark_disable(dspark *d) {
    if(d && !d->failed) {
        d->failed=true;
        fprintf(stderr,"warning: DSpark companion failed; using sequential target forwards\n");
    }
}
void dspark_mute(dspark *d) {
    if(!d||d->muted)return;
    d->muted=true;
    if(d->bound){model_inkling2_taps_unbind(d->target);d->bound=false;}
}
bool dspark_available(const dspark *d) { return d&&!d->failed&&!d->muted; }
bool dspark_faulted(const dspark *d) { return !d||d->failed; }
static void receive_taps(void *ud,int pos,int n,const float *taps,bool verified) {
    dspark *d=ud; int H=d->H;
    if(n<=0){dspark_disable(d);return;}
    if(pos==0) dspark_reset(d);
    if(d->failed||d->muted) return;
    if(pos!=d->pos+d->nq || pos+n>d->ctx) {dspark_disable(d);return;}
    if(d->dev_cache) {
        for(int at=0;at<n;) {
            int take=n-at<QUEUE-d->nq?n-at:QUEUE-d->nq;
            if(!gpu_dspark_cache_taps(d->dev_cache,d->target_kv,taps,verified,n,at,d->nq,take)) {
                dspark_disable(d);return;
            }
            at+=take;d->nq+=take;
            if(d->nq==QUEUE&&!inject(d)){dspark_disable(d);return;}
        }
        return;
    }
    if(!taps){dspark_disable(d);return;}
    for(int t=0;t<n;t++) {
        for(int k=0;k<4;k++)
            memcpy(d->queue+((size_t)d->nq*4+k)*H,taps+((size_t)k*n+t)*H,(size_t)H*sizeof(float));
        if(++d->nq==QUEUE && !inject(d)){dspark_disable(d);return;}
    }
}
typedef struct { dspark *d; draft_layer *l; int start, pos; } att_job;
static void attention(void *arg,int i0,int i1) {
    att_job *j=arg; dspark *d=j->d; draft_layer *l=j->l; int hd=d->hd;
    for(int i=i0;i<i1;i++) {
        int t=i/d->nh,h=i%d->nh,kh=h/(d->nh/d->nk);
        const float *q=d->q+(size_t)t*d->Q+(size_t)h*hd;
        float *out=d->att+(size_t)t*d->Q+(size_t)h*hd;
        for(int k=0;k<hd;k++) out[k]=0;
        float top=-INFINITY,sum=0,scale=1.0f/sqrtf((float)hd);
        // Online softmax in absolute order, the ephemeral block is visible
        // to every lane. Local layers use the anchor's window for all lanes.
        for(int p=j->start;p<j->pos+BLOCK;p++) {
            const uint16_t *kc=NULL,*vc=NULL;const float *kf=NULL,*vf=NULL;
            if(p<j->pos) {
                size_t at=(size_t)(p%l->rows)*d->C+(size_t)kh*hd;
                kc=l->keys+at;vc=l->vals+at;
            } else {
                size_t at=(size_t)(p-j->pos)*d->C+(size_t)kh*hd;
                kf=d->k+at;vf=d->v+at;
            }
            float dot=0;for(int k=0;k<hd;k++) dot+=q[k]*(kc?f16_to_f32(kc[k]):kf[k]);
            float v=dot*scale,m=v>top?v:top;
            float a=expf(top-m),b=expf(v-m);
            sum=sum*a+b;top=m;
            for(int k=0;k<hd;k++) out[k]=out[k]*a+b*(vc?f16_to_f32(vc[k]):vf[k]);
        }
        for(int k=0;k<hd;k++) out[k]/=sum;
    }
}
static uint32_t ordered_bits(float v) {
    uint32_t u;memcpy(&u,&v,sizeof u);return (u>>31)?~u:u^0x80000000u;
}
static float ordered_float(uint32_t u) {
    u=(u>>31)?u^0x80000000u:~u;float v;memcpy(&v,&u,sizeof v);return v;
}
static float softcap(float v,float cap){return cap*tanhf(v/cap);}
static int markov_best(const float *base,const float *m,const float *bias,int n,float cap) {
    int best=-1;float raw=-INFINITY;
    for(int i=0;i<n;i++){
        float v=base[i]+m[i]+bias[i];
        if(v>raw){raw=v;best=i;}
    }
    if(best<0||!isfinite(raw))return -1;
    if(best==0)return best;
    float top=softcap(raw,cap);
    uint32_t lo=ordered_bits(-INFINITY),hi=ordered_bits(raw);
    while(lo<hi){
        uint32_t mi=lo+(hi-lo)/2;
        if(softcap(ordered_float(mi),cap)>=top)hi=mi;else lo=mi+1;
    }
    float bound=ordered_float(lo);
    for(int i=0;i<best;i++){
        float v=base[i]+m[i]+bias[i];
        if(v>=bound&&softcap(v,cap)==top)return i;
    }
    return best;
}
bool dspark_propose(dspark *d,int anchor,int pos,int32_t out[7]) {
    if(!dspark_available(d)||anchor<0||anchor>=d->V||pos<=0||pos>d->ctx-BLOCK||
        pos!=d->pos+d->nq||!inject(d)) goto fail;
    int H=d->H,C=d->C,Q=d->Q,F=d->F,R=d->R,V=d->V;
    if(d->dev_cache) {
        // The target embedding table is deliberately host-resident. This one
        // input row is staged once; every draft intermediate stays on CUDA.
        row(d->emb,anchor,d->x);
        if(!gpu_dspark_cache_propose(d->dev_cache,anchor,pos,d->x,out))goto fail;
        return true;
    }
    row(d->emb,anchor,d->x);norm(d->x,d->x,d->en,H,d->eps);
    for(int t=1;t<BLOCK;t++) row(d->mask,t-1,d->x+(size_t)t*H);
    for(int a=0;a<LAYERS;a++) {
        draft_layer *l=&d->l[a];
        for(int t=0;t<BLOCK;t++) norm(d->xn+(size_t)t*H,d->x+(size_t)t*H,l->an,H,d->eps);
        if(!product(d,l->q,BLOCK,d->xn,d->q,Q)||!product(d,l->k,BLOCK,d->xn,d->k,C)||
           !product(d,l->v,BLOCK,d->xn,d->v,C)) goto fail;
        for(int t=0;t<BLOCK;t++) {
            float *q=d->q+(size_t)t*Q,*k=d->k+(size_t)t*C;
            for(int h=0;h<d->nh;h++) norm(q+(size_t)h*d->hd,q+(size_t)h*d->hd,l->qn,d->hd,d->eps);
            for(int h=0;h<d->nk;h++) norm(k+(size_t)h*d->hd,k+(size_t)h*d->hd,l->kn,d->hd,d->eps);
            rope(d,q,pos+t,d->nh);rope(d,k,pos+t,d->nk);
        }
        for(int i=0;i<BLOCK*C;i++) {
            d->cache_k[i]=f32_to_f16(d->k[i]);d->cache_v[i]=f32_to_f16(d->v[i]);
            d->k[i]=f16_to_f32(d->cache_k[i]);d->v[i]=f16_to_f32(d->cache_v[i]);
        }
        int start=a!=1&&pos>=d->window?pos-d->window+1:0;
        att_job j={d,l,start,pos};tpool_run(d->target->tp,attention,&j,BLOCK*d->nh);
        if(!product(d,l->o,BLOCK,d->att,d->tmp,H)) goto fail;
        for(int i=0;i<BLOCK*H;i++)d->x[i]+=d->tmp[i];
        for(int t=0;t<BLOCK;t++) norm(d->xn+(size_t)t*H,d->x+(size_t)t*H,l->fn,H,d->eps);
        if(!product(d,l->gate,BLOCK,d->xn,d->gate,F)||!product(d,l->up,BLOCK,d->xn,d->up,F)) goto fail;
        for(int i=0;i<BLOCK*F;i++) {float v=d->gate[i];d->gate[i]=v/(1.0f+expf(-v))*d->up[i];}
        if(!product(d,l->down,BLOCK,d->gate,d->tmp,H)) goto fail;
        for(int i=0;i<BLOCK*H;i++) d->x[i]+=d->tmp[i];
    }
    for(int t=1;t<BLOCK;t++) norm(d->xn+(size_t)t*H,d->x+(size_t)t*H,d->norm,H,d->eps);
    if(!product(d,d->head,7,d->xn+H,d->logits,V)) goto fail;
    memset(d->state,0,(size_t)R*sizeof(float));
    int prev=anchor;
    for(int t=1;t<BLOCK;t++) {
        float *z=d->joint_in;
        memcpy(z,d->state,(size_t)R*sizeof(float));row(d->w1,prev,z+R);
        memcpy(z+2*R,d->xn+(size_t)t*H,(size_t)H*sizeof(float));
        memcpy(z+2*R+H,d->rnn,(size_t)H*sizeof(float));
        if(!product(d,d->joint,1,z,d->joint_out,3*R))goto fail;
        const float *bias=d->jb->data;
        for(int r=0;r<R;r++) {
            float g=1.0f/(1.0f+expf(-(d->joint_out[r]+bias[r])));
            float c=tanhf(d->joint_out[R+r]+bias[R+r]);
            d->state[r]=c+g*(d->state[r]-c);z[r]=tanhf(d->joint_out[2*R+r]+bias[2*R+r]);
        }
        if(!product(d,d->w2,1,z,d->markov,V)) goto fail;
        const float *base=d->logits+(size_t)(t-1)*V,*b2=d->b2->data;
        // The positive softcap is monotone; compute it as specified so ties
        // after the cap also use the lowest real vocabulary ID.
        int best=markov_best(base,d->markov,b2,V,d->cap);
        if(best<0)goto fail;
        out[t-1]=prev=best;
    }
    return true;
fail:
    dspark_disable(d);return false;
}
bool dspark_test_device_argmax(dspark *d) {
    return d&&(!d->dev_cache||gpu_dspark_cache_test_argmax(d->dev_cache));
}
void dspark_test_transfers(const dspark *d,uint64_t counts[4]) {
    gpu_dspark_cache_transfers(d?d->dev_cache:NULL,counts);
}
void dspark_free(dspark *d) {
    if(!d)return;
    if(d->bound)model_inkling2_taps_unbind(d->target);
    gpu_dspark_cache_free(d->dev_cache);
    gpu_ink2_free(d->dev);
    free(d->cache_k);free(d->cache_v);
    for(int a=0;a<LAYERS;a++){free(d->l[a].keys);free(d->l[a].vals);}
    free(d->queue);free(d->mix);free(d->nkbuf);free(d->nvbuf);free(d->rnn);
    free(d->x);free(d->xn);free(d->q);free(d->k);free(d->v);free(d->att);free(d->gate);free(d->up);free(d->tmp);free(d->logits);
    free(d->state);free(d->joint_in);free(d->joint_out);free(d->markov);
    gguf_close(&d->gf);free(d);
}
static _Thread_local int alloc_fail_at=-1, alloc_count;
void dspark_test_alloc_fail_at(int ordinal) { alloc_fail_at=ordinal; }
int dspark_test_alloc_count(void) { return alloc_count; }
static void *draft_alloc(size_t n,bool zero) {
    if(alloc_count++==alloc_fail_at)return NULL;
    return zero?calloc(1,n):malloc(n);
}
dspark *dspark_load(const char *path,model_t *m) {
    alloc_count=0;
    dspark *d=draft_alloc(sizeof *d,true);
    if(!d)return NULL;
    d->target=m;
    if(!m||!m->ink2||m->lora||m->n_batch<8||!gguf_open(&d->gf,path))goto fail;
    gguf_file *g=&d->gf;
#define U(k) ((int)gguf_get_u32(g,"dflash." k,0))
    if(strcmp(gguf_get_str(g,"general.architecture",""),"dflash")||g->n_tensors!=58||
        U("block_count")!=3||U("block_size")!=8||gguf_get_bool(g,"dflash.sample_from_anchor",true)||
        gguf_get_bool(g,"dflash.has_confidence_head",true)||!gguf_get_bool(g,"dflash.has_markov_context",false))goto fail;
    const int taps[4]={5,23,41,48};
    gguf_kv *tap=gguf_get(g,"dflash.target_layers"),*pattern=gguf_get(g,"dflash.attention.sliding_window_pattern");
    if(!tap||tap->type!=GGUF_T_ARR||tap->arr_n!=4||!pattern||pattern->type!=GGUF_T_ARR||
        !pattern->arr_raw||pattern->arr_n!=3||pattern->arr_type!=GGUF_T_BOOL||
        !((const uint8_t *)pattern->arr_raw)[0]||((const uint8_t *)pattern->arr_raw)[1]||!((const uint8_t *)pattern->arr_raw)[2])goto fail;
    for(int k=0;k<4;k++)if(gguf_get_u32_idx(g,"dflash.target_layers",k,0)!=(uint32_t)taps[k])goto fail;
    static const char *keys[]={"tokenizer.ggml.tokens","tokenizer.ggml.token_type","tokenizer.ggml.merges","tokenizer.ggml.model","tokenizer.ggml.pre","tokenizer.ggml.eos_token_id","tokenizer.ggml.eot_token_id","tokenizer.ggml.padding_token_id"};
    for(size_t k=0;k<sizeof keys/sizeof *keys;k++)if(!same_kv(g,&m->gf,keys[k],k<4)){fprintf(stderr,"error: DSpark vocabulary mismatch (%s)\n",keys[k]);goto fail;}
    d->H=U("embedding_length");d->F=U("feed_forward_length");d->nh=U("attention.head_count");d->nk=U("attention.head_count_kv");d->hd=U("attention.key_length");
    d->ctx=m->n_ctx;d->window=U("attention.sliding_window");d->V=m->n_vocab;
    const gguf_tensor *w1=gguf_find_tensor(g,"markov_w1.weight");
    if(!w1||w1->ne[0]>256)goto fail;
    d->R=(int)w1->ne[0];
    d->eps=gguf_get_f32(g,"dflash.attention.layer_norm_rms_epsilon",0);
    d->rope=gguf_get_f32(g,"dflash.rope.freq_base",0);d->cap=gguf_get_f32(g,"dflash.final_logit_softcapping",0);
    if(d->H!=m->n_embd||d->H<1||d->H>8192||d->F<1||d->F>32768||d->nh<1||d->nh>64||d->nk<1||d->nh%d->nk||
        d->hd<2||d->hd>256||d->hd%2||U("attention.value_length")!=d->hd||U("rope.dimension_count")!=d->hd||
        d->window<2||d->window>1048576||d->ctx>U("context_length")||d->V<1||d->V>400000||d->R<1||
        !(d->eps>0&&d->eps<=1e-3f&&d->rope>=1000&&d->cap>0))goto fail;
    const void *shape=NULL,*weights=NULL;
    if(!model_inkling2_parts(m,&shape,&weights))goto fail;
    const ink2_shape *target_shape=shape;
    if(target_shape->n_app!=48)goto fail;
    // The published target and companion geometry, plus the small explicit
    // CI fixture. Do not interpret other DFlash backbones as this one.
    bool real=d->H==2304&&d->F==9216&&d->nh==24&&d->nk==8&&d->hd==128&&
        d->R==256&&d->window==1025&&d->rope==1000000&&d->cap==30&&d->V==200058&&
        target_shape->n_block==24&&target_shape->loop_start==6&&target_shape->loop_end==18;
    bool tiny=d->H==64&&d->F==64&&d->nh==2&&d->nk==1&&d->hd==32&&
        d->R==32&&d->window==17&&d->V==260&&target_shape->n_block==20&&
        target_shape->loop_start==3&&target_shape->loop_end==17;
    if(!real&&!tiny)goto fail;
    if(gguf_get_u32(g,"tokenizer.ggml.mask_token_id",0)>=(uint32_t)d->V)goto fail;
#undef U
    d->Q=d->nh*d->hd;d->C=d->nk*d->hd;
    d->emb=gguf_find_tensor(&m->gf,"token_embd.weight");d->head=gguf_find_tensor(&m->gf,"output.weight");
    if(!d->head)d->head=d->emb;
    if(!d->emb||!d->head||d->emb->ne[0]!=(uint64_t)d->H||d->head->ne[0]!=(uint64_t)d->H||
       d->emb->ne[1]<(uint64_t)d->V||d->head->ne[1]<(uint64_t)d->V||!tensors(d))goto fail;
    int H=d->H,F=d->F,Q=d->Q,C=d->C,R=d->R,V=d->V;
#define A(x,n) do {d->x=draft_alloc(sizeof(float)*(size_t)(n),false);if(!d->x)goto fail;}while(0)
    A(queue,(size_t)QUEUE*4*H);A(mix,(size_t)QUEUE*H);A(nkbuf,(size_t)QUEUE*C);A(nvbuf,(size_t)QUEUE*C);A(rnn,H);
    A(x,BLOCK*H);A(xn,BLOCK*H);A(q,BLOCK*Q);A(k,BLOCK*C);A(v,BLOCK*C);A(att,BLOCK*Q);
    A(gate,BLOCK*F);A(up,BLOCK*F);A(tmp,BLOCK*H);A(logits,(size_t)7*V);
    A(state,R);A(joint_in,2*H+2*R);A(joint_out,3*R);A(markov,V);
    d->cache_k=draft_alloc(sizeof(uint16_t)*(size_t)QUEUE*C,false);
    d->cache_v=draft_alloc(sizeof(uint16_t)*(size_t)QUEUE*C,false);
    if(!d->cache_k||!d->cache_v)goto fail;
#undef A
    // On CUDA all large projections run on the resident product handles;
    // the head is borrowed, never uploaded a second time.
    if(!strcmp(model_backend_name(m),"cuda")) {
        char placement=0;
        if(!model_inkling2_cuda_placement(m,&placement,NULL,NULL)||placement!='W'||
           model_inkling2_cuda_host_stacks(m,NULL)!=0||model_inkling2_cuda_prompt_width(m)<8) {
            fprintf(stderr,"error: DSpark CUDA requires resident experts and an eight-row prompt program\n");
            goto fail;
        }
        d->target_dev=model_inkling2_draft_device(m,&d->head_i,&d->target_kv);
        if(!d->target_dev||!(d->dev=gpu_ink2_bind()))goto fail;
        for(int i=0;i<58;i++) {
            gguf_tensor *w=&g->tensors[i];d->dev_i[i]=-1;
            if((w->n_dims==2&&!gpu_ink2_runs(d->dev,w->type))||
               (d->dev_i[i]=gpu_ink2_put(d->dev,w->data,w->nbytes,NULL,0))<0)goto fail;
        }
        gpu_dspark_plan plan={.H=H,.F=F,.nh=d->nh,.nk=d->nk,.hd=d->hd,.R=R,.V=V,
            .ctx=d->ctx,.window=d->window,.eps=d->eps,.cap=d->cap,
            .head={d->head_i,d->head->type}};
        for(int j=0;j<d->hd/2;j++)plan.rope_freq[j]=powf(d->rope,-2.0f*j/d->hd);
#define DW(w) ((gpu_dspark_weight){d->dev_i[(w)-g->tensors],(w)->type})
#define LP(field) plan.l[a].field=DW(d->l[a].field)
        for(int a=0;a<LAYERS;a++) {
            LP(mix);LP(cn);LP(an);LP(fn);LP(qn);LP(kn);LP(kcn);LP(q);LP(k);LP(v);
            LP(kc);LP(vc);LP(o);LP(gate);LP(up);LP(down);
        }
#undef LP
#define DP(field) plan.field=DW(d->field)
        DP(rmix);DP(rn);DP(w1);DP(w2);DP(b2);DP(joint);DP(jb);DP(mask);DP(norm);DP(en);
#undef DP
#undef DW
        d->dev_cache=gpu_dspark_cache_new(d->dev,d->target_dev,&plan);
        if(!d->dev_cache)goto fail;
    } else for(int a=0;a<LAYERS;a++) {
        draft_layer *l=&d->l[a];l->rows=a==1||d->window>d->ctx?d->ctx:d->window;
        size_t z=(size_t)l->rows*C*sizeof(uint16_t);
        l->keys=draft_alloc(z,false);l->vals=draft_alloc(z,false);if(!l->keys||!l->vals)goto fail;
    }
    if(!model_inkling2_taps_bind(m,receive_taps,d))goto fail;
    d->bound=true;return d;
fail:
    fprintf(stderr,"error: DSpark dflash companion is incompatible with this Inkling 2 Mini route, geometry, vocabulary or available memory\n");
    dspark_free(d);return NULL;
}

// The eight-round window is measured in accepted/proposed tokens, not
// averaged acceptance percentages. Charge the whole round, including
// rollback and draft-context catch-up, to the loss budget.
void dspark_breaker_solo(dspark_breaker *b,double seconds,bool calibrate) {
    if(calibrate && b->solos<8) b->t1=(b->t1*b->solos+seconds)/(b->solos+1);
    else if(b->t1>0) b->debt+=seconds-b->t1;
    b->solos++;
    if(b->pause>0)b->pause--;
}
static double min_accept(const dspark_breaker *b) {
    double a=(b->v+b->d)/b->t1;
    a=(a-1)/7;
    return a<0?0:a>1?1:a;
}
bool dspark_breaker_probe(dspark_breaker *b,int remaining) {
    if(b->disabled||b->pause||b->solos<8||remaining<8||b->t1<=0)return false;
    double worst=b->worst>0?b->worst:6.25*b->t1;
    double budget=b->budget_tokens*(1.0/0.97-1.0)*b->t1;
    if(worst-b->t1>budget-b->debt){b->disabled=true;return false;}
    b->resample=b->count==0&&b->rounds>0;
    if(b->resample)b->probes++;
    return true;
}
void dspark_breaker_round(dspark_breaker *b,int accept,int emitted,double draft,double verify,double total) {
    b->rounds++;b->total_accepted+=accept;
    b->d=draft;b->v=verify;
    if(total>b->worst)b->worst=total;
    b->debt+=total-emitted*b->t1;
    int at=b->at;
    b->accepted[at]=accept;b->costs[at]=total;b->emitted[at]=emitted;
    b->at=(at+1)%8;
    if(b->count<8)b->count++;
    int sum=0, e=0;double cost=0;
    for(int i=0;i<b->count;i++){sum+=b->accepted[i];cost+=b->costs[i];e+=b->emitted[i];}
    double a=(double)sum/(7*b->count);
    bool loss=total>emitted*b->t1;
    if((b->count==1&&loss)||a<min_accept(b)||cost>e*b->t1||
       (b->resample && ((double)accept/7<min_accept(b)+0.05||loss))) {
        b->pause=32;b->pauses++;b->at=b->count=0;
    }
    b->resample=false;
}
