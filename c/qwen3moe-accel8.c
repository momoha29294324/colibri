/* Qwen3-30B-A3B inference engine in pure C, with EXPERT-STREAMING from disk.
 * Forked from olmoe.c: same disk-streaming/quant/LRU-cache skeleton, but with
 * GQA attention (32 query heads / 4 KV heads, explicit head_dim=128 that does
 * NOT equal hidden/n_heads) and per-head QK-RMSNorm before RoPE, instead of
 * OLMoE's plain MHA-shaped attention and whole-vector QK-norm.
 *
 * Densa (embed, attn, router, norme, lm_head) residente in RAM (float32).
 * Expert letti dal disco on-demand via pread+fadvise(DONTNEED), cache LRU per-layer.
 * Matmul multi-thread con OpenMP (niente BLAS).
 *
 * ENV VARS:
 *   PILOT=0/1/2/3 : 0=no prefetch, 1=1-layer lookahead, 2=2-layer, 3=3-layer lookahead
 *   HOT=N         : pin top-N hot experts per layer permanently (never evict)
 *   WARMUP=N      : tokens before hot pinning activates (default 5)
 *   WIDE=N        : prefetch top-K*N candidates (default 1, try 2 or 3)
 *   SMOOTH=F      : EMA coefficient for routing momentum (default 0.3, range 0.0-0.95)
 *   CONF_LIMIT=F  : cumulative gate probability threshold for prefetch cutoff (default 0.92)
 *   (expert queue is sorted by eid for SSD read locality)
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <omp.h>
#endif
#include <time.h>
#include <limits.h>
#include <pthread.h>
#if defined(__APPLE__) || defined(__linux__) || defined(__FreeBSD__)
#include <sys/resource.h>
#include <sys/mman.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#include <unistd.h>
#endif
#include "st.h"

#ifdef _WIN32
#include <windows.h>
#define sleep_ms(ms) Sleep(ms)
#else
#define sleep_ms(ms) usleep((ms) * 1000)
#endif



/* ---------- config ---------- */
typedef struct {
    int hidden, n_layers, n_heads, n_kv_heads, head_dim;
    int n_experts, topk, moe_inter, vocab;
    float theta, eps; int norm_topk;
    int stop_ids[8], n_stop;   /* unused (no model-specific hardcoded stops for Qwen3 —
                                 * chat mode's stop set comes entirely from the tokenizer's
                                 * own special-token flags via sample.h's stops_arm_tok) */
} Cfg;

/* ---------- pesi densi per-layer ---------- */
typedef struct {
    float *in_ln, *post_ln, *q, *k, *v, *o, *qn, *kn, *gate;
} Layer;

/* ---------- cache LRU degli expert (pesi QUANTIZZATI) ----------
 * Ogni weight [out,in] tenuto come int8 (per-riga) + scala float per riga.
 * Cosi' la RAM-cache scende da 4 byte/param (f32) a 1 byte/param: e' il
 * meccanismo che fa stare GLM-5.2 nei 15 GB. dequant-on-use nel matmul. */
/* pinned=1 means this slot is strongly preferred to keep (hot expert); it will
 * not be evicted during normal LRU eviction, but may be displaced under extreme
 * cache pressure when all slots are pinned or in-flight. */
/* ACCEL4: `inuse` marks a slot that the current layer's top-K batch has claimed
 * (either a cache hit it will compute from, or a miss it is loading into). Every
 * LRU victim scan skips it, so a later miss in the SAME batch can never evict a
 * slot an earlier expert of that batch still points at. */
typedef struct { int eid; int pinned; int inuse; int8_t *g, *u, *d; float *gs, *us, *ds; uint64_t used;
                 int drop_eid; } Slot;   /* ACCEL8/MMAP: expert this slot displaced, to unmap */
typedef struct { Slot *slots; int n, cap; } LCache;

typedef struct {
    Cfg c;
    shards S;
    int quant_bits;
    float *embed, *lm_head, *final_norm;
    Layer *L;
    LCache *cache;          /* [n_layers] */
    uint64_t clock, hits, miss;
    float **K, **V; int kv_len, max_t;
    double dense_load_s;
    /* IMPROVEMENT 2: expert frequency heatmap */
    uint32_t *freq;
    int freq_token_count, hot_pinned, hot_n, warmup_tokens;
    int token_count;
    /* PREDICTION IMPROVEMENT A: per-layer EMA of gate logits across tokens.
     * momentum_logits[l*E .. (l+1)*E-1] = EMA of gate outputs for layer l.
     * Used exclusively by the PILOT prefetcher to stabilise routing predictions
     * across tokens; does NOT affect actual MoE routing (pr is unchanged). */
    float *momentum_logits; /* [n_layers * n_experts], EMA of gate logits */
    float pilot_smooth;     /* SMOOTH env: EMA coefficient 0.0-0.9 (default 0.3) */
    uint8_t *is_pinned;     /* [n_layers * n_experts], 1 if expert is globally pinned */
    uint8_t *is_queued;     /* [n_layers * n_experts], 1 if expert is currently in the prefetch queue */
    float pilot_conf_limit; /* CONF_LIMIT env: cumulative gate probability threshold (e.g. 0.92) */
} Model;

static pthread_mutex_t g_pilot_mx = PTHREAD_MUTEX_INITIALIZER;
static struct { int l, e; } pilot_q[4096];
static volatile unsigned pilot_r = 0, pilot_w = 0;
static Model *pilot_m = NULL;
static int g_pilot = 0;
static int g_wide  = 1;  /* IMPROVEMENT 4: top-K * g_wide candidates prefetched */
static int g_stats = 0;  /* ACCEL8: STATS=1 enables decode accounting (diagnostic only) */
/* STATS (loader side): nanosecond accumulators, written from the loader threads. */
static uint64_t l_calls = 0, l_queue_ns = 0, l_w_ns = 0, l_q_ns = 0, l_tot_ns = 0;
static uint64_t l_hist[24];   /* log2 histogram of total enqueue->done latency, in us */

static void pilot_prefetch(Model *m, int lnext, const float *x, int S);
static void *pilot_worker(void *arg);
static void ensure_pilot_worker_started(Model *m);
static void slot_ensure_allocated(Model *m, Slot *s);

static void ensure_pilot_worker_started(Model *m) {
    if (!pilot_m) {
        pilot_m = m;
        pthread_t t;
        if (pthread_create(&t, NULL, pilot_worker, NULL) != 0) {
            fprintf(stderr, "Error: Failed to create pilot prefetch worker thread\n");
            exit(1);
        }
        pthread_detach(t);
    }
}

/* ---------- utility ---------- */
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }
#if defined(__APPLE__)
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0*1024.0); }  /* macOS: byte */
#else
static double rss_gb(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / (1024.0*1024.0); }        /* Linux: KB */
#endif
#if defined(__APPLE__)
/* ru_maxrss is a high-water mark and counts clean, file-backed pages that the
 * OS can drop for free. Report the live numbers too: resident_size is what is
 * mapped in right now, phys_footprint is what macOS charges against memory
 * pressure (dirty + compressed), which is the figure that decides whether this
 * machine starts swapping. */
static void mem_now(double *res_gb, double *foot_gb) {
    *res_gb = *foot_gb = 0;
    mach_task_basic_info_data_t bi; mach_msg_type_number_t c1 = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&bi, &c1) == KERN_SUCCESS)
        *res_gb = bi.resident_size / (1024.0*1024.0*1024.0);
    task_vm_info_data_t vi; mach_msg_type_number_t c2 = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &c2) == KERN_SUCCESS)
        *foot_gb = vi.phys_footprint / (1024.0*1024.0*1024.0);
}
#else
static void mem_now(double *res_gb, double *foot_gb) { *res_gb = *foot_gb = 0; }
#endif

static float *falloc(int64_t n) { float *p = malloc(n*sizeof(float)); if(!p){fprintf(stderr,"OOM %ld\n",(long)n);exit(1);} return p; }

/* chat mode only (main()'s CHAT=1 path): sampling temperature/top-p and the
 * tokenizer + stop-set machinery. g_temp<=0 -> greedy (sample.h's pick_tok),
 * matching the greedy decoding the tiny-model and real-checkpoint validation
 * runs used. Declared before #include "sample.h" — it references these by
 * name, and Cfg/falloc above, without its own extern declarations. */
static float g_temp = 0.6f;   /* TEMP env overrides; Qwen3's own generation_config default */
static float g_nuc  = 0.95f;  /* NUCLEUS env overrides; ditto (top_p in generation_config.json) */
#include "sample.h"

/* ================ ACCEL6: SELF-VERIFIED row-banded parallel SGEMV ============
 * The dense f32 projections (q/k/v/o, router, lm_head) move 4.9 GB of weight
 * bytes per decoded token, and Accelerate runs cblas_sgemv on the CALLING
 * thread only — measured at 49.6% of accel4's main-thread decode time: one core
 * saturating its own ~29 GB/s while the other nine idle.
 *
 * y[o] = dot(W[o,:], x) is independent per row, so the rows can be split into
 * contiguous bands computed in parallel. That is only USABLE here if it is also
 * bit-identical to the single full-height call, and it is not always: Accelerate
 * switches inner kernel below some band height, which changes the order of the
 * length-I reduction. Measured with tools/sgemv_exact_probe.c: q_proj, k/v_proj
 * and lm_head stay exact up to 10 bands, but o_proj (I=4096) diverges at >=6
 * bands (2.1e-4 relative on 1671 of 2048 rows) — and one flipped argmax is
 * enough to send greedy decoding down a different branch.
 *
 * Rather than hardcode a threshold against an undocumented Accelerate heuristic
 * (which could shift with the OS or the chip), the engine PROVES it per shape:
 * on the first call for a given (I, O, alignment) it computes the full-height
 * reference, walks the band count down from the requested one, and adopts the
 * largest count that reproduces the reference byte-for-byte — falling back to
 * the single call if none does. Bit-exactness is therefore guaranteed by
 * construction, not by assumption. */
#ifndef MM_PAR_MIN
#define MM_PAR_MIN (1 << 20)     /* only bother above 1M weights (4 MB) */
#endif
static int mm_bands(void) {
    static int nb = -1;
    if (nb < 0) {
        const char *e = getenv("BLASTH");
        nb = e ? atoi(e) : omp_get_max_threads();
        if (nb < 1) nb = 1;
        if (nb > 64) nb = 64;
    }
    return nb;
}

typedef struct { int I, O, algn, nb; } MMEntry;
static MMEntry mm_tab[64];
static int mm_ntab = 0;
static pthread_mutex_t mm_mx = PTHREAD_MUTEX_INITIALIZER;

static void gemv_banded(float *y, const float *x, const float *W, int I, int O, int nb) {
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < nb; b++) {
        int lo = (int)((int64_t)O * b / nb);
        int hi = (int)((int64_t)O * (b + 1) / nb);
        if (hi > lo)
            cblas_sgemv(CblasRowMajor, CblasNoTrans, hi - lo, I, 1.0f,
                        W + (int64_t)lo * I, I, x, 1, 0.0f, y + lo, 1);
    }
}

/* Largest band count in [2,want] that reproduces the full call byte-for-byte,
 * or 1 if none does. Runs once per (I,O,alignment) on the real weights. */
static int mm_probe(const float *x, const float *W, int I, int O, int want) {
    float *ref = malloc((size_t)O * sizeof(float));
    float *tst = malloc((size_t)O * sizeof(float));
    if (!ref || !tst) { free(ref); free(tst); return 1; }
    cblas_sgemv(CblasRowMajor, CblasNoTrans, O, I, 1.0f, W, I, x, 1, 0.0f, ref, 1);
    int chosen = 1;
    for (int nb = want; nb >= 2; nb--) {
        gemv_banded(tst, x, W, I, O, nb);
        if (!memcmp(ref, tst, (size_t)O * sizeof(float))) { chosen = nb; break; }
    }
    free(ref); free(tst);
    return chosen;
}

/* y[S,O] = x[S,I] @ W^T,  W e' [O,I] row-major */
static void matmul(float *y, const float *x, const float *W, int S, int I, int O) {
#ifdef __APPLE__
    /*
     * Decode path: y[O] = W[O,I] * x[I].
     * Apple Accelerate provides a heavily optimized SGEMV implementation.
     * Keep the original OpenMP path for S > 1 so this experiment isolates
     * decode performance without changing prefill behaviour.
     */
    if (S == 1) {
        int want = mm_bands();
        if (want > 1 && (int64_t)O * I >= MM_PAR_MIN && O >= want) {
            int algn = (int)((uintptr_t)W & 63);
            pthread_mutex_lock(&mm_mx);
            int nb = -1;
            for (int i = 0; i < mm_ntab; i++)
                if (mm_tab[i].I == I && mm_tab[i].O == O && mm_tab[i].algn == algn) { nb = mm_tab[i].nb; break; }
            if (nb < 0) {
                nb = mm_probe(x, W, I, O, want);
                if (mm_ntab < 64) mm_tab[mm_ntab++] = (MMEntry){ I, O, algn, nb };
                fprintf(stderr, "[MM] %dx%d (align %d) -> %d band(s)%s\n", O, I, algn, nb,
                        nb > 1 ? ", verified bit-exact" : ", banding not bit-exact: single call");
            }
            pthread_mutex_unlock(&mm_mx);
            if (nb > 1) { gemv_banded(y, x, W, I, O, nb); return; }
        }
        cblas_sgemv(
            CblasRowMajor,
            CblasNoTrans,
            O, I,
            1.0f,
            W, I,
            x, 1,
            0.0f,
            y, 1
        );
        return;
    }
#endif

    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *w = W + (int64_t)o * I;
        for (int s = 0; s < S; s++) {
            const float *xs = x + (int64_t)s * I;
            float acc = 0.f;
            for (int i = 0; i < I; i++) acc += xs[i] * w[i];
            y[(int64_t)s * O + o] = acc;
        }
    }
}

/* y[1,O] = x[1,I] @ W^T con W quantizzato: q[O,I] int8 + scala per riga.
 * W[o,i] ~= q[o,i]*scale[o]  ->  y[o] = scale[o] * sum_i x[i]*q[o,i].
 * Su ARM: attivazione quantizzata Q8_0 (scala per blocco di 16) + dot int8
 * NEON (sdot dove c'e' dotprod) — stessa famiglia IDOT di glm.c, IDOT=0 per
 * la via scalare byte-esatta. Misurato 2.7x end-to-end su M5. */
#if defined(__ARM_NEON)
#include <arm_neon.h>
static inline int32_t dot_i8_16(const int8_t *a, const int8_t *b) {
    int32x4_t acc = vdupq_n_s32(0);
    int8x16_t va = vld1q_s8(a), vb = vld1q_s8(b);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, va, vb);
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va),  vget_low_s8(vb)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
#endif
    return vaddvq_s32(acc);
}
#endif
static void matmul_q(float *y, const float *x, const int8_t *q, const float *scale, int I, int O) {
#if defined(__ARM_NEON)
    static int idot = -1;
    if (idot < 0) { const char *e = getenv("IDOT"); idot = !(e && *e == '0'); }
    if (idot && I % 16 == 0 && I <= 4096) {
        int nb = I / 16; int8_t xi[4096]; float xs[256];
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b*16;
            float am = 0.f; for (int i = 0; i < 16; i++) { float a = fabsf(xb[i]); if (a > am) am = a; }
            float s = am/127.f; if (s < 1e-12f) s = 1e-12f;
            xs[b] = s; float inv = 1.f/s;
            for (int i = 0; i < 16; i++) xi[b*16+i] = (int8_t)lrintf(xb[i]*inv);
        }
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const int8_t *w = q + (int64_t)o * I;
            float acc = 0.f;
            for (int b = 0; b < nb; b++) acc += xs[b]*(float)dot_i8_16(xi+b*16, w+b*16);
            y[o] = acc * scale[o];
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const int8_t *w = q + (int64_t)o * I;
        float acc = 0.f;
        for (int i = 0; i < I; i++) acc += x[i] * (float)w[i];
        y[o] = acc * scale[o];
    }
}


/* Fused gate_proj + up_proj.
 * Same arithmetic as two matmul_q calls, but quantizes x once
 * and uses one OpenMP region for both expert matrices.
 */
static void matmul_q_pair(
    float *y1, float *y2,
    const float *x,
    const int8_t *q1, const float *scale1,
    const int8_t *q2, const float *scale2,
    int I, int O)
{
#if defined(__ARM_NEON)
    static int idot = -1;
    if (idot < 0) {
        const char *e = getenv("IDOT");
        idot = !(e && *e == '0');
    }

    if (idot && I % 16 == 0 && I <= 4096) {
        int nb = I / 16;
        int8_t xi[4096];
        float xscale[256];

        /* Quantize activation ONCE for both gate and up projections. */
        for (int b = 0; b < nb; b++) {
            const float *xb = x + b * 16;
            float am = 0.f;

            for (int i = 0; i < 16; i++) {
                float a = fabsf(xb[i]);
                if (a > am) am = a;
            }

            float sc = am / 127.f;
            if (sc < 1e-12f) sc = 1e-12f;

            xscale[b] = sc;
            float inv = 1.f / sc;

            for (int i = 0; i < 16; i++)
                xi[b * 16 + i] = (int8_t)lrintf(xb[i] * inv);
        }

        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const int8_t *w1 = q1 + (int64_t)o * I;
            const int8_t *w2 = q2 + (int64_t)o * I;

            float acc1 = 0.f;
            float acc2 = 0.f;

            for (int b = 0; b < nb; b++) {
                const int8_t *xx = xi + b * 16;
                float sc = xscale[b];

                acc1 += sc * (float)dot_i8_16(xx, w1 + b * 16);
                acc2 += sc * (float)dot_i8_16(xx, w2 + b * 16);
            }

            y1[o] = acc1 * scale1[o];
            y2[o] = acc2 * scale2[o];
        }
        return;
    }
#endif

    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const int8_t *w1 = q1 + (int64_t)o * I;
        const int8_t *w2 = q2 + (int64_t)o * I;

        float acc1 = 0.f;
        float acc2 = 0.f;

        for (int i = 0; i < I; i++) {
            acc1 += x[i] * (float)w1[i];
            acc2 += x[i] * (float)w2[i];
        }

        y1[o] = acc1 * scale1[o];
        y2[o] = acc2 * scale2[o];
    }
}

/* quantizza un weight f32 [O,I] -> int8 q[O,I] + scala[O], simmetrica per riga.
 * Replica quant_dequant() del Python: scale = amax(|w|, riga)/qmax, q = round(w/scale). */
static void quantize_rows(const float *w, int8_t *q, float *scale, int O, int I, int bits) {
    int qmax = (1 << (bits - 1)) - 1;     /* 8->127, 4->7, 2->1 */
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++) {
        const float *wr = w + (int64_t)o * I;
        float amax = 0.f; for (int i = 0; i < I; i++) { float a = fabsf(wr[i]); if (a > amax) amax = a; }
        float s = amax / qmax; if (s < 1e-8f) s = 1e-8f;
        scale[o] = s;
        int8_t *qr = q + (int64_t)o * I;
        for (int i = 0; i < I; i++) {
            int v = (int)lrintf(wr[i] / s);
            if (v >  qmax) v =  qmax;
            if (v < -qmax-1) v = -qmax-1;
            qr[i] = (int8_t)v;
        }
    }
}

/* rmsnorm su una riga di lunghezza D, in-place su out (out puo' essere == x) */
static void rmsnorm_row(float *out, const float *x, const float *w, int D, float eps) {
    double ms = 0; for (int i = 0; i < D; i++) ms += (double)x[i]*x[i];
    float r = 1.f / sqrtf((float)(ms / D) + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * r * w[i];
}

static void softmax_row(float *x, int n) {
    float m = -1e30f; for (int i = 0; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0; for (int i = 0; i < n; i++) { x[i] = expf(x[i]-m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

/* ---------- caricamento ---------- */
/* config.json arrives from an untrusted mirror: a missing key was a NULL-deref
 * (json_get(...)->num), so require each dimension present + numeric. */
static double req_num(jval *r, const char *k){
    jval *v=json_get(r,k);
    if(!v||v->t!=J_NUM){ fprintf(stderr,"config.json: missing or non-numeric \"%s\"\n",k); exit(1); }
    return v->num;
}
/* HF has renamed/reshaped a few Qwen3MoeConfig keys across transformers versions
 * (the real Qwen3-30B-A3B checkpoint uses the older flat names; a config.json
 * re-serialized by a newer transformers uses the ones on the right) — accept
 * either so load_cfg works against both. */
static double req_num2(jval *r, const char *k, const char *k_alt){
    jval *v=json_get(r,k);
    if(v && v->t==J_NUM) return v->num;
    return req_num(r,k_alt);
}
static void load_cfg(Cfg *c, const char *snap) {
    char path[2048]; snprintf(path, sizeof(path), "%s/config.json", snap);
    FILE *f = fopen(path, "rb"); if(!f){perror(path);exit(1);}
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    if(n<0 || n>(256L<<20)){ fprintf(stderr,"%s: config.json missing or larger than 256 MB\n",path); exit(1); }  /* SEC-9 */
    char *buf = malloc((size_t)n+1); if(!buf){ fprintf(stderr,"OOM reading %s\n",path); exit(1); }
    if(fread(buf,1,(size_t)n,f)!=(size_t)n){ fprintf(stderr,"%s: short read\n",path); exit(1); } buf[n]=0; fclose(f);
    char *arena=NULL; jval *r = json_parse(buf, &arena);
    c->hidden    = (int)req_num(r,"hidden_size");
    c->n_layers  = (int)req_num(r,"num_hidden_layers");
    c->n_heads   = (int)req_num(r,"num_attention_heads");
    c->n_kv_heads= (int)req_num(r,"num_key_value_heads");
    c->n_experts = (int)req_num2(r,"num_experts","num_local_experts");
    c->topk      = (int)req_num(r,"num_experts_per_tok");
    c->moe_inter = (int)req_num(r,"moe_intermediate_size");
    c->vocab     = (int)req_num(r,"vocab_size");
    /* Qwen3 sets head_dim explicitly and it is NOT hidden/n_heads (e.g. 32
     * heads * 128 head_dim = 4096 != hidden_size 2048) — never derive it. */
    c->head_dim  = (int)req_num(r,"head_dim");
    /* range-check so bad dims can't drive a later malloc(moe_inter*hidden) / div-by-zero */
    if(c->hidden<1||c->hidden>(1<<20) || c->n_heads<1||c->n_heads>(1<<16) ||
       c->moe_inter<1||c->moe_inter>(1<<24) || c->vocab<1||c->vocab>(1<<24) ||
       c->n_layers<1||c->n_layers>4096 || c->n_experts<1||c->n_experts>(1<<20) ||
       c->n_kv_heads<1 || c->topk<1||c->topk>c->n_experts ||
       c->head_dim<1||c->head_dim>(1<<16) ||
       c->n_heads % c->n_kv_heads != 0){
        fprintf(stderr,"config.json: dimension out of range (or n_heads not a multiple of n_kv_heads)\n"); exit(1); }
    /* rope_theta is a flat top-level key in the real Qwen3-30B-A3B checkpoint's
     * config.json, but a config.json re-serialized by a newer transformers nests
     * it under "rope_parameters": {"rope_theta": ...} -- check both. */
    jval *th = json_get(r,"rope_theta");
    if (!th) { jval *rp = json_get(r,"rope_parameters"); if (rp) th = json_get(rp,"rope_theta"); }
    c->theta = th ? (float)th->num : 10000.f;
    jval *ep = json_get(r,"rms_norm_eps"); c->eps   = ep ? (float)ep->num : 1e-5f;
    jval *nt = json_get(r,"norm_topk_prob"); c->norm_topk = (nt && nt->t==J_BOOL) ? nt->boolean : 0;
    free(buf); free(arena);
}

static float *load_t(Model *m, const char *name) {
    int64_t n = st_numel(&m->S, name);
    if (n < 0) { fprintf(stderr, "missing %s\n", name); exit(1); }
    float *p = falloc(n);
    st_read_f32(&m->S, name, p, 0);   /* densa: niente DONTNEED, resta residente */
    return p;
}

static void model_init(Model *m, const char *snap, int cap, int bits) {
    memset(m, 0, sizeof(*m));
    m->quant_bits = bits;
    load_cfg(&m->c, snap);
    st_init(&m->S, snap);
    Cfg *c = &m->c;
    double t0 = now_s();
    m->embed      = load_t(m, "model.embed_tokens.weight");
    m->lm_head    = load_t(m, "lm_head.weight");
    m->final_norm = load_t(m, "model.norm.weight");
    m->L = calloc(c->n_layers, sizeof(Layer));
    char nm[256];
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        #define LD(field, suffix) snprintf(nm,sizeof(nm),"model.layers.%d." suffix,i); l->field = load_t(m,nm)
        LD(in_ln,  "input_layernorm.weight");
        LD(post_ln,"post_attention_layernorm.weight");
        LD(q, "self_attn.q_proj.weight"); LD(k, "self_attn.k_proj.weight");
        LD(v, "self_attn.v_proj.weight"); LD(o, "self_attn.o_proj.weight");
        LD(qn,"self_attn.q_norm.weight"); LD(kn,"self_attn.k_norm.weight");
        LD(gate, "mlp.gate.weight");
        #undef LD
    }
    m->cache = calloc(c->n_layers, sizeof(LCache));
    for (int i = 0; i < c->n_layers; i++) {
        m->cache[i].cap = cap;
        m->cache[i].slots = calloc(cap, sizeof(Slot));
    }
    /* IMPROVEMENT 2: frequency heatmap for hot expert pinning */
    m->freq = calloc((size_t)c->n_layers * c->n_experts, sizeof(uint32_t));
    m->hot_pinned = 0; m->freq_token_count = 0;
    m->hot_n         = getenv("HOT")    ? atoi(getenv("HOT"))    : 0;
    m->warmup_tokens = getenv("WARMUP") ? atoi(getenv("WARMUP")) : 5;
    m->token_count = 0;
    /* PREDICTION A: routing momentum — EMA of gate logits across tokens.
     * Initialized to zero; first token sets EMA = fresh logits. */
    m->momentum_logits = calloc((size_t)c->n_layers * c->n_experts, sizeof(float));
    float sv = getenv("SMOOTH") ? (float)atof(getenv("SMOOTH")) : 0.3f;
    if (sv < 0.f) sv = 0.f; if (sv > 0.95f) sv = 0.95f;
    m->pilot_smooth = sv;
    m->is_pinned = calloc((size_t)c->n_layers * c->n_experts, sizeof(uint8_t));
    m->is_queued = calloc((size_t)c->n_layers * c->n_experts, sizeof(uint8_t));
    float cl = getenv("CONF_LIMIT") ? (float)atof(getenv("CONF_LIMIT")) : 0.92f;
    if (cl < 0.1f) cl = 0.1f; if (cl > 1.0f) cl = 1.0f;
    m->pilot_conf_limit = cl;
    m->dense_load_s = now_s() - t0;

    // Persistent Hot Pinning: try to load hot_pinned.bin
    char pinpath[512];
    snprintf(pinpath, sizeof(pinpath), "%s/hot_pinned.bin", snap);
    FILE *pinf = fopen(pinpath, "rb");
    if (pinf) {
        size_t expected_size = (size_t)c->n_layers * c->n_experts;
        if (fread(m->is_pinned, 1, expected_size, pinf) == expected_size) {
            m->hot_pinned = 1;
            printf("[HOT] Loaded persistent pinning from %s\n", pinpath);
            
            if (g_pilot) {
                ensure_pilot_worker_started(m);
                for (int l = 0; l < c->n_layers; l++) {
                    for (int e = 0; e < c->n_experts; e++) {
                        if (m->is_pinned[l * c->n_experts + e]) {
                            unsigned w = __atomic_load_n(&pilot_w, __ATOMIC_RELAXED);
                            unsigned r = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
                            if (w - r < 4096) {
                                pilot_q[w & 4095].l = l; pilot_q[w & 4095].e = e;
                                pthread_mutex_lock(&g_pilot_mx);
                                m->is_queued[l * c->n_experts + e] = 1;
                                pthread_mutex_unlock(&g_pilot_mx);
                                __atomic_store_n(&pilot_w, w + 1, __ATOMIC_RELEASE);
                            }
                        }
                    }
                }
                printf("[HOT] Pre-loading pinned experts into cache...\n");
                double t_wait = now_s();
                while (1) {
                    unsigned r = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
                    unsigned w = __atomic_load_n(&pilot_w, __ATOMIC_ACQUIRE);
                    if (r == w) break;
                    sleep_ms(2);
                }
                printf("[HOT] Pre-loaded in %.1fs!\n", now_s() - t_wait);
            }
        }
        fclose(pinf);
    }
}

/* ================= ACCEL8 EXP-2: experts computed IN PLACE from a mapping ====
 * Measured on ACCEL7 (STATS=1, cache=10) plus tools/expert_read_probe:
 *
 *   - decode moves ~8.5 GB/token, and both compute paths already run at
 *     72-80 GB/s, i.e. at this machine's practical memory-bandwidth ceiling;
 *   - of that, 1.77 GB/token is pure overhead: every cache miss pread()s
 *     4.72 MB out of the macOS unified buffer cache INTO a slot (4.72 MB read
 *     + 4.72 MB written) and the matmul then reads that second copy back;
 *   - a warm 4.72 MB pread costs 0.298 ms, while faulting the same range into
 *     a MAP_PRIVATE mapping costs 0.340 ms and moves NO data at all (the UBC
 *     page is simply mapped), after which the matmul streams it at 39 GB/s
 *     instead of the 15.8 GB/s the copy path sustains.
 *
 * So the copy buys nothing: the bytes are already in RAM, in the page cache,
 * and the engine copies them to read them. Here a slot stops owning a buffer
 * and instead points into the mapping; "loading" an expert is a prefault, and
 * evicting one is madvise(MADV_DONTNEED) on the pages it held. Cache capacity,
 * LRU order, the loader pool, the claim/wait protocol and the per-layer slot
 * budget are all unchanged, so resident expert bytes stay at cap*layers*4.72 MB
 * — but they are now clean, file-backed and evictable instead of anonymous.
 *
 * The matmuls receive the same bytes in the same order, so decode is bit-exact.
 * Opt-in with MMAP=1. */
static int g_mmap = 0;
static void   *mm_base[1024];     /* fd -> mapping base (fds are small ints) */
static int64_t mm_size[1024];
typedef struct { int8_t *w; float *s; int fd; int64_t off; } EMap;
static EMap  *emap = NULL;        /* [n_layers * n_experts], resolved once */
static int64_t emap_wbytes = 0;   /* 4.72 MB: the g|u|d block of one expert */
static float *emap_scales = NULL; /* set only when the mapped .qs is misaligned */

#define MM_PAGE 16384L

static void expert_map_fault(const int8_t *p, int64_t n) {
    volatile int8_t sink = 0;
    for (int64_t i = 0; i < n; i += MM_PAGE) sink += p[i];
    sink += p[n - 1];
    (void)sink;
}

/* Give back only the pages this expert fully owns: rounding inwards keeps a
 * neighbour's bytes mapped (dropping them would merely cost a refault, but
 * this keeps eviction accounting honest). */
static void expert_map_drop(const int8_t *p, int64_t n) {
    uintptr_t a = ((uintptr_t)p + MM_PAGE - 1) & ~(uintptr_t)(MM_PAGE - 1);
    uintptr_t b = ((uintptr_t)p + n) & ~(uintptr_t)(MM_PAGE - 1);
    if (b <= a) return;
    if (g_stats) {   /* report once what the kernel actually honours */
        static int said = 0;
        if (!__atomic_fetch_add(&said, 1, __ATOMIC_RELAXED)) {
            int r1 = -1, r2 = -1;
#if defined(MADV_FREE_REUSABLE)
            r1 = madvise((void *)a, b - a, MADV_FREE_REUSABLE);
#endif
            if (r1 != 0) r2 = madvise((void *)a, b - a, MADV_DONTNEED);
            fprintf(stderr, "[MMAP] evict: MADV_FREE_REUSABLE=%d MADV_DONTNEED=%d (0 = honoured)\n", r1, r2);
            return;
        }
    }
#if defined(MADV_FREE_REUSABLE)
    /* FREE_REUSABLE is the Darwin call that genuinely returns pages, but it is
     * refused (-1) on a file-backed MAP_PRIVATE mapping — measured here. Try it
     * once, then stop paying for a syscall that always fails and fall back to
     * DONTNEED, which the kernel accepts but treats as advisory for file pages.
     * Residency is therefore left to the OS reclaim path: these pages are clean
     * and file-backed, so it drops them for free rather than swapping. */
    static int reusable_ok = 1;
    if (reusable_ok) {
        if (madvise((void *)a, b - a, MADV_FREE_REUSABLE) == 0) return;
        reusable_ok = 0;
    }
#endif
    madvise((void *)a, b - a, MADV_DONTNEED);
}

/* Map every shard once and resolve all (layer, expert) byte ranges up front.
 * The same exact-size checks as load_expert_merged run here, so a crafted
 * container can never hand the matmul a range of the wrong length. */
static void expert_map_init(Model *m) {
    Cfg *c = &m->c;
    int64_t ng = (int64_t)c->moe_inter * c->hidden, nd = (int64_t)c->hidden * c->moe_inter;
    emap_wbytes = ng + ng + nd;
    int64_t want_s = (int64_t)c->moe_inter + c->moe_inter + c->hidden;

    for (int i = 0; i < m->S.nfd; i++) {
        int fd = m->S.fds[i];
        if (fd < 0 || fd >= 1024) { fprintf(stderr, "MMAP: fd %d out of range\n", fd); exit(1); }
        struct stat stt;
        if (fstat(fd, &stt) != 0) { perror("fstat"); exit(1); }
        void *b = mmap(NULL, (size_t)stt.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (b == MAP_FAILED) { perror("mmap shard"); exit(1); }
        mm_base[fd] = b; mm_size[fd] = stt.st_size;
    }

    emap = calloc((size_t)c->n_layers * c->n_experts, sizeof(EMap));
    if (!emap) { fprintf(stderr, "OOM: expert map table\n"); exit(1); }
    int misaligned = 0;
    for (int l = 0; l < c->n_layers; l++) {
        for (int e = 0; e < c->n_experts; e++) {
            char nm[256], qsnm[256];
            snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.merged_weight", l, e);
            snprintf(qsnm, sizeof(qsnm), "model.layers.%d.mlp.experts.%d.qs", l, e);
            st_tensor *tw = st_find(&m->S, nm), *ts = st_find(&m->S, qsnm);
            if (!tw || tw->nbytes != emap_wbytes) {
                fprintf(stderr, "%s: expert weight is %lld bytes — expected %lld, refusing\n",
                        nm, (long long)(tw ? tw->nbytes : -1), (long long)emap_wbytes); exit(1); }
            if (!ts || ts->numel != want_s || ts->dtype != 2) {
                fprintf(stderr, "%s: scale array is %lld elems (dtype %d) — expected %lld F32, refusing\n",
                        qsnm, (long long)(ts ? ts->numel : -1), ts ? ts->dtype : -1, (long long)want_s); exit(1); }
            if (tw->off + tw->nbytes > mm_size[tw->fd] || ts->off + ts->nbytes > mm_size[ts->fd]) {
                fprintf(stderr, "%s: tensor extends past end of mapped shard, refusing\n", nm); exit(1); }
            EMap *E = &emap[(int64_t)l * c->n_experts + e];
            E->w = (int8_t *)mm_base[tw->fd] + tw->off;
            E->s = (float  *)((char *)mm_base[ts->fd] + ts->off);
            E->fd = tw->fd; E->off = tw->off;
            if ((uintptr_t)E->s & 3u) misaligned++;
        }
    }

    /* The scale vectors are read as float[]; if the container put them on an
     * unaligned offset, copy them out once (88 MB) rather than rely on
     * unaligned float loads. Same bytes either way. */
    if (misaligned) {
        emap_scales = falloc((int64_t)c->n_layers * c->n_experts * want_s);
        for (int64_t i = 0; i < (int64_t)c->n_layers * c->n_experts; i++) {
            float *dst = emap_scales + i * want_s;
            memcpy(dst, emap[i].s, (size_t)want_s * sizeof(float));
            emap[i].s = dst;
        }
    }
    fprintf(stderr, "[MMAP] %d shards mapped | expert block %.2f MB | scales %s\n",
            m->S.nfd, emap_wbytes / 1e6, misaligned ? "copied (unaligned in file)" : "in place");
}

/* Install a mapped expert into a slot and make its pages resident. Replaces
 * the 4.72 MB copy; the slot owns no buffer of its own in this mode. */
static void expert_map_install(Model *m, int layer, int eid, Slot *s) {
    Cfg *c = &m->c;
    int I = c->moe_inter, D = c->hidden;
    if (s->drop_eid >= 0 && s->drop_eid != eid)
        expert_map_drop(emap[(int64_t)layer * c->n_experts + s->drop_eid].w, emap_wbytes);
    s->drop_eid = -1;
    EMap *E = &emap[(int64_t)layer * c->n_experts + eid];
    s->g = E->w; s->u = E->w + (int64_t)I * D; s->d = E->w + 2 * (int64_t)I * D;
    s->gs = E->s; s->us = E->s + I; s->ds = E->s + 2 * I;
    /* Faulting 288 pages one at a time turns a cold expert into 288 random
     * 16 KB reads (measured: 8-32 ms). Ask the kernel for the whole range up
     * front — on macOS this is F_RDADVISE, one sequential read into the
     * unified buffer cache — so the touches below are all minor faults. */
    posix_fadvise(E->fd, E->off, emap_wbytes, POSIX_FADV_WILLNEED);
    expert_map_fault(E->w, emap_wbytes);
}

static void slot_ensure_allocated(Model *m, Slot *s) {
    if (g_mmap) { s->drop_eid = -1; s->pinned = 0; return; }   /* no buffer to own */
    if (s->g) return;
    Cfg *c = &m->c;
    int64_t ng = (int64_t)c->moe_inter * c->hidden;
    int64_t nd = (int64_t)c->hidden * c->moe_inter;
    int8_t *w_block = malloc(ng + ng + nd);
    if (!w_block) {
        fprintf(stderr, "Error: Out of memory allocating slot weights block\n");
        exit(1);
    }
    s->g = w_block;
    s->u = w_block + ng;
    s->d = w_block + ng + ng;
    float *s_block = falloc(c->moe_inter + c->moe_inter + c->hidden);
    s->gs = s_block;
    s->us = s_block + c->moe_inter;
    s->ds = s_block + c->moe_inter + c->moe_inter;
    s->pinned = 0;
}

static void load_expert_merged(Model *m, int layer, int eid, Slot *s) {
    if (g_mmap) { expert_map_install(m, layer, eid, s); return; }
    char nm[256], qsnm[256];
    snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.merged_weight", layer, eid);
    snprintf(qsnm, sizeof(qsnm), "model.layers.%d.mlp.experts.%d.qs", layer, eid);
    /* SEC: st_init skips its numel*esz==nbytes cross-check for dtype-3 (U8/I8)
     * tensors, so a crafted header from an untrusted mirror can declare nbytes
     * far larger than the config-sized destination and st_read_raw would write
     * past w_block (heap overflow); an oversized .qs likewise overruns s->gs.
     * slot_ensure_allocated sizes those buffers exactly ng+ng+nd bytes and
     * inter+inter+hidden floats, so require an exact match. Reject, never
     * repair — same contract as qt_resolve_fmt in the GLM engine. */
    Cfg *cc = &m->c;
    int64_t ng = (int64_t)cc->moe_inter * cc->hidden, nd = (int64_t)cc->hidden * cc->moe_inter;
    int64_t want_w = ng + ng + nd;
    int64_t want_s = (int64_t)cc->moe_inter + cc->moe_inter + cc->hidden;
    st_tensor *tw = st_find(&m->S, nm), *ts = st_find(&m->S, qsnm);
    if (!tw || tw->nbytes != want_w) {
        fprintf(stderr, "%s: expert weight is %lld bytes — expected %lld for [moe_inter=%d,hidden=%d], "
                "refusing (untrusted container)\n", nm, (long long)(tw ? tw->nbytes : -1),
                (long long)want_w, cc->moe_inter, cc->hidden); exit(1); }
    if (!ts || ts->numel != want_s) {
        fprintf(stderr, "%s: scale array is %lld elems — expected %lld, refusing (untrusted container)\n",
                qsnm, (long long)(ts ? ts->numel : -1), (long long)want_s); exit(1); }
    if (g_stats) {
        double a = now_s();
        st_read_raw(&m->S, nm, s->g, 1);
        double b = now_s();
        st_read_f32(&m->S, qsnm, s->gs, 0);
        double c2 = now_s();
        __atomic_fetch_add(&l_w_ns, (uint64_t)((b - a) * 1e9), __ATOMIC_RELAXED);
        __atomic_fetch_add(&l_q_ns, (uint64_t)((c2 - b) * 1e9), __ATOMIC_RELAXED);
        return;
    }
    st_read_raw(&m->S, nm, s->g, 1);
    st_read_f32(&m->S, qsnm, s->gs, 0);  /* scales are F32; use typed reader for dtype safety */
}

/* ACCEL8: one contiguous BYTE STRIPE of an expert's weight block, for the
 * striped loader path below. chunk 0 also fetches the 14 KB scale vector.
 * s->g is the base of the single g|u|d allocation, so stripe [lo,hi) of the
 * tensor maps to (char*)s->g + lo. The same exact-size checks as
 * load_expert_merged are re-run here: no stripe may write outside the slot,
 * whatever a crafted container header claims. */
static void load_expert_chunk(Model *m, int layer, int eid, Slot *s, int chunk, int nchunk) {
    if (g_mmap) {   /* nothing to stripe: a mapped expert is installed whole */
        if (chunk == 0) expert_map_install(m, layer, eid, s);
        return;
    }
    char nm[256];
    snprintf(nm, sizeof(nm), "model.layers.%d.mlp.experts.%d.merged_weight", layer, eid);
    Cfg *cc = &m->c;
    int64_t ng = (int64_t)cc->moe_inter * cc->hidden, nd = (int64_t)cc->hidden * cc->moe_inter;
    int64_t want_w = ng + ng + nd;
    st_tensor *tw = st_find(&m->S, nm);
    if (!tw || tw->nbytes != want_w) {
        fprintf(stderr, "%s: expert weight is %lld bytes — expected %lld for [moe_inter=%d,hidden=%d], "
                "refusing (untrusted container)\n", nm, (long long)(tw ? tw->nbytes : -1),
                (long long)want_w, cc->moe_inter, cc->hidden); exit(1); }

    if (chunk == 0) {
        char qsnm[256];
        snprintf(qsnm, sizeof(qsnm), "model.layers.%d.mlp.experts.%d.qs", layer, eid);
        int64_t want_s = (int64_t)cc->moe_inter + cc->moe_inter + cc->hidden;
        st_tensor *ts = st_find(&m->S, qsnm);
        if (!ts || ts->numel != want_s) {
            fprintf(stderr, "%s: scale array is %lld elems — expected %lld, refusing (untrusted container)\n",
                    qsnm, (long long)(ts ? ts->numel : -1), (long long)want_s); exit(1); }
        double a = g_stats ? now_s() : 0;
        st_read_f32(&m->S, qsnm, s->gs, 0);
        if (g_stats) __atomic_fetch_add(&l_q_ns, (uint64_t)((now_s() - a) * 1e9), __ATOMIC_RELAXED);
    }

    int64_t lo = want_w * chunk / nchunk, hi = want_w * (chunk + 1) / nchunk;
    if (hi <= lo) return;
    double a = g_stats ? now_s() : 0;
    st_pread_full(tw->fd, (char *)s->g + lo, hi - lo, tw->off + lo, "pread expert stripe");
    if (g_stats) __atomic_fetch_add(&l_w_ns, (uint64_t)((now_s() - a) * 1e9), __ATOMIC_RELAXED);
}

/* ---------- cache expert: ritorna i pesi quantizzati (q+scale) da cache o disco ---------- */
static void expert_get(Model *m, int layer, int eid, Slot **out) {
    LCache *lc = &m->cache[layer];
    pthread_mutex_lock(&g_pilot_mx);
    for (int i = 0; i < lc->n; i++) if (lc->slots[i].eid == eid) {
        m->hits++; lc->slots[i].used = ++m->clock; *out = &lc->slots[i];
        pthread_mutex_unlock(&g_pilot_mx);
        return;
    }
    m->miss++;
    Cfg *c = &m->c;
    Slot *s;
    if (lc->n < lc->cap) {
        s = &lc->slots[lc->n++];
        slot_ensure_allocated(m, s);
    } else {
        /* LRU eviction — skip pinned, in-flight (eid==-1) and batch-claimed slots */
        int lru = -1;
        for (int i = 0; i < lc->n; i++) {
            if (lc->slots[i].pinned || lc->slots[i].eid < 0 || lc->slots[i].inuse) continue;
            if (lru < 0 || lc->slots[i].used < lc->slots[lru].used) lru = i;
        }
        if (lru < 0) {
            /* All slots are pinned or in-flight; find oldest non-in-flight slot
             * (may be pinned, but never select one currently being loaded). */
            for (int i = 0; i < lc->n; i++) {
                if (lc->slots[i].eid < 0 || lc->slots[i].inuse) continue; /* never evict in-flight/claimed */
                if (lru < 0 || lc->slots[i].used < lc->slots[lru].used) lru = i;
            }
        }
        if (lru < 0) lru = 0; /* absolute last resort: all in-flight, evict slot 0 */
        s = &lc->slots[lru];
        s->pinned = 0;
        if (g_mmap) s->drop_eid = s->eid;   /* pages to hand back once replaced */
    }
    s->eid = -1;
    s->used = ++m->clock;
    pthread_mutex_unlock(&g_pilot_mx);

    load_expert_merged(m, layer, eid, s);

    pthread_mutex_lock(&g_pilot_mx);
    s->eid = eid;
    s->pinned = m->is_pinned[layer * c->n_experts + eid];
    s->used = ++m->clock;
    *out = s;
    pthread_mutex_unlock(&g_pilot_mx);
}

/* ================= ACCEL4: asynchronous expert loader pool =================
 * Baseline decode is strictly serial per expert:
 *     read 4.5 MB (blocking pread)  ->  compute  ->  read  ->  compute ...
 * so every byte of expert I/O is paid on the critical path at queue depth 1.
 * Measured here: pread is 36% of the main thread's decode time.
 *
 * The whole top-K set is known the instant the router has run, so this claims
 * all K slots up front and hands the misses to a pool of loader threads. The
 * main thread then computes expert 0,1,2,... and only blocks when it reaches
 * one whose load has not landed yet. Reads therefore run concurrently with each
 * other (deeper SSD queue, parallel page-cache copies) AND with the compute of
 * the earlier experts of the same layer.
 *
 * Arithmetic is untouched: the same experts are used, in the same order, with
 * the same accumulation sequence. Only WHEN the bytes arrive changes, so decode
 * output stays bit-exact. */
typedef struct {
    int layer, eid;
    Slot *slot;
    int done;                 /* guarded by elp_mx */
    int chunks_left;          /* ACCEL8: stripes still outstanding (atomic) */
    double t_enq;             /* STATS only: when the request was queued */
} ELoad;

/* ================= ACCEL8 EXP-1: STRIPED expert loads =================
 * Measured on ACCEL7 (STATS=1, cache=10): one 4.5 MB expert read costs 0.80 ms
 * and the whole top-K set is handed to the pool in a single burst, so a layer's
 * ~3.9 misses are read CONCURRENTLY and therefore all LAND AT ROUGHLY THE SAME
 * TIME (enqueue->done = 1.00 ms for every one of them). The main thread eats
 * them in k order, so it parks for the full latency of the batch before it can
 * compute anything: elp_wait = 10.8 s of a 32.8 s decode (33%).
 *
 * The pool is not short of bandwidth (loaders measured 31% busy) — it is
 * assigning work the wrong way round. So cut each expert read into STRIPE
 * contiguous byte ranges and queue them in k order: the loaders now finish
 * expert 0 in ~1/STRIPE of the time, then expert 1, and so on. Completion
 * becomes STAGGERED IN THE ORDER THE MAIN THREAD CONSUMES instead of
 * simultaneous, so the main thread starts computing after ~0.2 ms instead of
 * ~1.0 ms and the remaining reads hide behind that compute.
 *
 * Same bytes, same destination buffer, same experts, same accumulation order —
 * only WHICH thread copies which byte range changes, so decode stays bit-exact.
 */
typedef struct { ELoad *r; int chunk, nchunk; } ELPItem;

#define ELP_QCAP 512
static ELPItem elp_q[ELP_QCAP];
static unsigned elp_r = 0, elp_w = 0;
static pthread_mutex_t elp_mx     = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  elp_work   = PTHREAD_COND_INITIALIZER;  /* work available */
static pthread_cond_t  elp_landed = PTHREAD_COND_INITIALIZER;  /* a load completed */
static Model *elp_m = NULL;
static int elp_n = 0;          /* live loader threads; 0 = pool disabled */

static void *elp_worker(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&elp_mx);
        while (elp_r == elp_w) pthread_cond_wait(&elp_work, &elp_mx);
        ELPItem it = elp_q[elp_r % ELP_QCAP];
        elp_r++;
        pthread_mutex_unlock(&elp_mx);
        ELoad *rq = it.r;

        double t_deq = g_stats ? now_s() : 0;
        load_expert_chunk(elp_m, rq->layer, rq->eid, rq->slot, it.chunk, it.nchunk);
        if (g_stats && it.chunk == 0)
            __atomic_fetch_add(&l_queue_ns, (uint64_t)((t_deq - rq->t_enq) * 1e9), __ATOMIC_RELAXED);

        /* Only the stripe that lands last publishes the slot and wakes the
         * consumer: until then some byte range of the expert is still missing. */
        if (__atomic_sub_fetch(&rq->chunks_left, 1, __ATOMIC_ACQ_REL) != 0) continue;

        if (g_stats) {
            uint64_t tns = (uint64_t)((now_s() - rq->t_enq) * 1e9);
            __atomic_fetch_add(&l_tot_ns, tns, __ATOMIC_RELAXED);
            __atomic_fetch_add(&l_calls, 1, __ATOMIC_RELAXED);
            uint64_t us = tns / 1000; int b = 0;
            while (us > 1 && b < 23) { us >>= 1; b++; }
            __atomic_fetch_add(&l_hist[b], 1, __ATOMIC_RELAXED);
        }

        pthread_mutex_lock(&g_pilot_mx);
        rq->slot->eid    = rq->eid;
        rq->slot->pinned = elp_m->is_pinned[rq->layer * elp_m->c.n_experts + rq->eid];
        rq->slot->used   = ++elp_m->clock;
        pthread_mutex_unlock(&g_pilot_mx);

        pthread_mutex_lock(&elp_mx);
        rq->done = 1;
        pthread_cond_broadcast(&elp_landed);
        pthread_mutex_unlock(&elp_mx);
    }
    return NULL;
}

static int elp_want(void) {
    int n = getenv("LOADERS") ? atoi(getenv("LOADERS")) : 4;
    if (n < 0) n = 0;
    if (n > 16) n = 16;
    return n;
}

/* Stripes per expert read. Default = loader count: request 0 then occupies the
 * whole pool and completes in ~1/LOADERS of a single-threaded read. More than
 * that only adds syscalls, since the pool cannot retire stripes any faster. */
static int elp_stripe(void) {
    static int ns = -1;
    if (ns < 0) {
        const char *e = getenv("STRIPE");
        ns = e ? atoi(e) : 0;
        if (ns < 1) ns = elp_want() > 0 ? elp_want() : 1;
        if (ns > 16) ns = 16;
    }
    return ns;
}

/* ACCEL7: thread budget.
 * The OpenMP compute team and the expert loader pool contend for the same
 * cores, and measured here oversubscription costs far more than under-use:
 * 10 OMP threads + 4 loaders on 10 cores runs at 5.01 tok/s, 6 + 4 at 6.89.
 * So default the team to (cores - loaders) rather than to every core.
 *
 * A decoded token also crosses ~1000 short parallel regions (two per expert,
 * plus the dense projections), and libomp's default block time lets the team
 * fall asleep between them — the wake-up then shows up as 33.7% of the main
 * thread sitting in __psynch_cvwait at the join barrier. Keep the team spinning
 * instead; worth +6% on its own here.
 *
 * Both defaults yield to OMP_NUM_THREADS / KMP_BLOCKTIME / OMP_WAIT_POLICY if
 * the caller sets them, and neither touches arithmetic: every parallel loop
 * partitions independent output rows, so results are thread-count invariant. */
static void thread_budget_init(void) {
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    if (cores < 1) cores = 1;
    int team = (int)cores - elp_want();
    if (team < 1) team = 1;
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(team);
    if (!getenv("KMP_BLOCKTIME") && !getenv("OMP_WAIT_POLICY")) kmp_set_blocktime(INT_MAX);
    fprintf(stderr, "[THREADS] %ld cores | OpenMP team %d | expert loaders %d | spin-wait %s\n",
            cores, omp_get_max_threads(), elp_want(),
            (!getenv("KMP_BLOCKTIME") && !getenv("OMP_WAIT_POLICY")) ? "on" : "env");
}

static void elp_start(Model *m) {
    int n = elp_want();
    if (n == 0) return;                 /* LOADERS=0 -> serial baseline path */
    elp_m = m;
    for (int i = 0; i < n; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, elp_worker, NULL) != 0) {
            fprintf(stderr, "Error: failed to create expert loader thread %d\n", i);
            exit(1);
        }
        pthread_detach(t);
        elp_n++;
    }
}

/* Claim the slots for one top-K set and queue the misses.
 * sl[kk]   -> slot to compute from, or NULL if this kk must fall back to the
 *             serial expert_get() path (no evictable victim was available).
 * rq[kk].done == 1 means "nothing to wait for".
 * Returns the number of async loads queued. */
static int elp_claim_batch(Model *m, int layer, const int *idx, int K, Slot **sl, ELoad *rq) {
    LCache *lc = &m->cache[layer];
    ELoad *queued[64];
    int nq = 0;

    pthread_mutex_lock(&g_pilot_mx);
    for (int kk = 0; kk < K; kk++) {
        rq[kk].done = 1; sl[kk] = NULL;
        int eid = idx[kk];
        if (eid < 0) continue;                       /* caller falls back */

        Slot *hit = NULL;
        for (int i = 0; i < lc->n; i++) if (lc->slots[i].eid == eid) { hit = &lc->slots[i]; break; }
        if (hit) {
            m->hits++;
            hit->used = ++m->clock;
            hit->inuse = 1;                          /* protect from this batch's own evictions */
            sl[kk] = hit;
            continue;
        }

        m->miss++;
        Slot *s = NULL;
        if (lc->n < lc->cap) {
            s = &lc->slots[lc->n++];
            slot_ensure_allocated(m, s);
        } else {
            int lru = -1;
            for (int i = 0; i < lc->n; i++) {
                if (lc->slots[i].pinned || lc->slots[i].eid < 0 || lc->slots[i].inuse) continue;
                if (lru < 0 || lc->slots[i].used < lc->slots[lru].used) lru = i;
            }
            if (lru < 0) for (int i = 0; i < lc->n; i++) {   /* all pinned: ignore pinned, never in-flight/claimed */
                if (lc->slots[i].eid < 0 || lc->slots[i].inuse) continue;
                if (lru < 0 || lc->slots[i].used < lc->slots[lru].used) lru = i;
            }
            if (lru < 0) { m->miss--; continue; }    /* no victim: serial fallback for this kk */
            s = &lc->slots[lru];
            s->pinned = 0;
            if (g_mmap) s->drop_eid = s->eid;   /* pages to hand back once replaced */
        }
        s->eid = -1;                                 /* in-flight */
        s->used = ++m->clock;
        s->inuse = 1;
        sl[kk] = s;
        rq[kk].layer = layer; rq[kk].eid = eid; rq[kk].slot = s; rq[kk].done = 0;
        queued[nq++] = &rq[kk];
    }
    pthread_mutex_unlock(&g_pilot_mx);

    if (nq) {   /* enqueue expert-major, stripe-minor: the pool drains expert 0
                 * to completion before starting expert 1, which is exactly the
                 * order the caller below consumes them in. */
        int ns = elp_stripe();
        if (nq * ns > ELP_QCAP) ns = ELP_QCAP / nq;   /* never overrun the ring */
        if (ns < 1) ns = 1;
        double te = g_stats ? now_s() : 0;
        for (int i = 0; i < nq; i++) {
            queued[i]->chunks_left = ns;
            if (g_stats) queued[i]->t_enq = te;
        }
        pthread_mutex_lock(&elp_mx);
        for (int i = 0; i < nq; i++)
            for (int csl = 0; csl < ns; csl++)
                elp_q[elp_w++ % ELP_QCAP] = (ELPItem){ queued[i], csl, ns };
        pthread_cond_broadcast(&elp_work);
        pthread_mutex_unlock(&elp_mx);
    }
    return nq;
}

static void elp_wait(ELoad *r) {
    pthread_mutex_lock(&elp_mx);
    while (!r->done) pthread_cond_wait(&elp_landed, &elp_mx);
    pthread_mutex_unlock(&elp_mx);
}

/* Non-blocking landing test — used by the STATS accounting below (and by the
 * ready-first scheduler once it exists) to ask "has this load arrived yet?"
 * without parking the caller. */
static int elp_ready(ELoad *r) {
    pthread_mutex_lock(&elp_mx);
    int d = r->done;
    pthread_mutex_unlock(&elp_mx);
    return d;
}

/* ================= ACCEL8 STATS: main-thread decode accounting =================
 * Purely diagnostic. Enabled by STATS=1; every counter below is written only
 * from the main thread inside moe(), so it costs 2 clock_gettime() per expert
 * when on and a single predictable branch when off. No arithmetic touched. */
static double s_wait_s = 0;            /* total seconds parked in elp_wait      */
static double s_exp_compute_s = 0;     /* total seconds computing experts       */
static double s_moe_s = 0;             /* total seconds in the top-K loop       */
static uint64_t s_batches = 0;         /* number of (layer,token) batches       */
static uint64_t s_waits = 0;           /* waits that actually blocked           */
static double s_wait_by_k[64];         /* blocked seconds, by position kk       */
static uint64_t s_miss_by_k[64];       /* misses, by position kk                */
static uint64_t s_nmiss_hist[65];      /* histogram of misses per batch         */
/* "Coverable": while the main thread was blocked on expert kk, how many of the
 * still-uncomputed experts kk+1..K-1 were ALREADY resident? That product is the
 * work a ready-first scheduler could have run instead of parking. */
static double s_cover_s = 0;           /* blocked seconds with >=1 expert ready */
static uint64_t s_cover_slots = 0;     /* sum of ready-expert counts at block   */
static uint64_t s_cover_events = 0;

static void elp_release_batch(Model *m, int layer, Slot **sl, int K) {
    pthread_mutex_lock(&g_pilot_mx);
    for (int kk = 0; kk < K; kk++) if (sl[kk]) sl[kk]->inuse = 0;
    pthread_mutex_unlock(&g_pilot_mx);
}

/* ---------- IMPROVEMENT 2: pin top-N hot experts per layer ---------- */
static void pin_hot_experts(Model *m) {
    Cfg *c = &m->c;
    if (m->hot_n <= 0 || m->hot_pinned) return;
    m->hot_pinned = 1;
    
    int is_dynamic = (m->hot_n >= 100);
    double thresh = is_dynamic ? (double)m->hot_n / 1000.0 : 0.0;
    
    int pinned_total = 0;
    for (int l = 0; l < c->n_layers; l++) {
        uint32_t *freq_l = m->freq + (int64_t)l * c->n_experts;
        
        uint64_t layer_total = 0;
        for (int e = 0; e < c->n_experts; e++) layer_total += freq_l[e];
        if (layer_total == 0) continue;
        
        int max_pin = m->cache[l].cap - 8;
        if (max_pin < 4) max_pin = 4;
        
        int hn = is_dynamic ? max_pin : (m->hot_n < c->n_experts ? m->hot_n : c->n_experts);
        if (hn > 256) hn = 256;
        int hot_eids[256];
        int actual_hn = 0;
        
        for (int k = 0; k < hn; k++) {
            int best = -1; uint32_t bv = 0;
            for (int e = 0; e < c->n_experts; e++) {
                int already = 0;
                for (int j = 0; j < k; j++) if (hot_eids[j] == e) { already = 1; break; }
                if (!already && freq_l[e] > bv) { bv = freq_l[e]; best = e; }
            }
            if (best < 0 || bv == 0) break;
            if (is_dynamic && bv < thresh * layer_total) break;
            hot_eids[k] = best;
            actual_hn++;
        }
        
        for (int k = 0; k < actual_hn; k++) {
            int eid = hot_eids[k];
            m->is_pinned[l * c->n_experts + eid] = 1;

            LCache *lc = &m->cache[l];
            int found = 0;
            pthread_mutex_lock(&g_pilot_mx);
            for (int i = 0; i < lc->n; i++) {
                if (lc->slots[i].eid == eid) { lc->slots[i].pinned = 1; found = 1; break; }
            }
            pthread_mutex_unlock(&g_pilot_mx);
            if (!found && g_pilot > 0) {
                /* Only enqueue when the prefetch worker is active (PILOT>0). */
                ensure_pilot_worker_started(m);
                unsigned w = __atomic_load_n(&pilot_w, __ATOMIC_RELAXED);
                unsigned r = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
                int gidx = l * c->n_experts + eid;
                pthread_mutex_lock(&g_pilot_mx);
                int already = m->is_queued[gidx];
                if (!already && w - r < 4096) {
                    pilot_q[w & 4095].l = l; pilot_q[w & 4095].e = eid;
                    m->is_queued[gidx] = 1;
                    __atomic_store_n(&pilot_w, w + 1, __ATOMIC_RELEASE);
                }
                pthread_mutex_unlock(&g_pilot_mx);
            }
            pinned_total++;
        }
    }
    if (is_dynamic) {
        printf("[HOT] Dynamic Pinned %d experts total (thresh=%.1f%%) after %d warmup tokens\n",
               pinned_total, thresh * 100.0, m->freq_token_count);
    } else {
        printf("[HOT] Pinned %d experts (top-%d/layer) after %d warmup tokens\n",
               pinned_total, m->hot_n, m->freq_token_count);
    }
}


/* ---------- RoPE su un vettore di una testa (head_dim) a posizione assoluta pos ---------- */
static void rope_head(float *x, int pos, const Cfg *c) {
    int h = c->head_dim / 2;
    for (int j = 0; j < h; j++) {
        float inv = powf(c->theta, -2.0f * j / c->head_dim);
        float ang = pos * inv, cs = cosf(ang), sn = sinf(ang);
        float a = x[j], b = x[j+h];
        x[j]   = a*cs - b*sn;
        x[j+h] = b*cs + a*sn;
    }
}

/* attenzione sui token nuovi x[S,hidden]; pos_base = posizione assoluta del primo token nuovo.
 * GQA: H query head, KVH<H key/value head (gruppo di size G=H/KVH condivide la stessa KV).
 * Dq=H*hd e Dkv=KVH*hd NON coincidono con D=hidden (Qwen3: 32*128=4096, 4*128=512, hidden=2048) —
 * mai assumere Dq==Dkv==D come faceva olmoe.c (li' vero perche' n_kv_heads==n_heads li'). */
static void attention(Model *m, Layer *l, int layer, float *x, int S, int pos_base, float *out) {
    Cfg *c = &m->c;
    int H = c->n_heads, KVH = c->n_kv_heads, hd = c->head_dim, D = c->hidden;
    int Dq = H*hd, Dkv = KVH*hd, G = H/KVH;   /* G: query heads per kv head (load_cfg garantisce H%KVH==0) */
    float *q = falloc((int64_t)S*Dq), *k = falloc((int64_t)S*Dkv), *vv = falloc((int64_t)S*Dkv);
    matmul(q, x, l->q, S, D, Dq);
    matmul(k, x, l->k, S, D, Dkv);
    matmul(vv, x, l->v, S, D, Dkv);
    /* qk-norm PER TESTA (l->qn/l->kn sono lunghi hd, condivisi da ogni testa), poi RoPE sulla
     * stessa fetta — l'ordine conta: norm prima, rotazione dopo, mai il contrario. */
    for (int s = 0; s < S; s++) {
        int pos = pos_base + s;
        for (int hh = 0; hh < H; hh++) {
            float *qh = q + (int64_t)s*Dq + hh*hd;
            rmsnorm_row(qh, qh, l->qn, hd, c->eps);
            rope_head(qh, pos, c);
        }
        for (int hh = 0; hh < KVH; hh++) {
            float *kh = k + (int64_t)s*Dkv + hh*hd;
            rmsnorm_row(kh, kh, l->kn, hd, c->eps);
            rope_head(kh, pos, c);
        }
    }
    /* scrive k,v nella kv-cache (dimensionata per KVH, non H) alle posizioni pos_base..pos_base+S-1 */
    for (int s = 0; s < S; s++) for (int hh = 0; hh < KVH; hh++) {
        int t = pos_base + s;
        memcpy(m->K[layer] + ((int64_t)hh*m->max_t + t)*hd, k + (int64_t)s*Dkv + hh*hd, hd*sizeof(float));
        memcpy(m->V[layer] + ((int64_t)hh*m->max_t + t)*hd, vv + (int64_t)s*Dkv + hh*hd, hd*sizeof(float));
    }
    int Tk = pos_base + S;             /* numero di key totali disponibili */
    float scale = 1.f / sqrtf((float)hd);
    float *ctx = falloc((int64_t)S*Dq);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int hh = 0; hh < H; hh++) {
        for (int s = 0; s < S; s++) {
            int qpos = pos_base + s;
            int kvh = hh / G;                          /* GQA: mappa la query head al suo gruppo kv */
            const float *qv = q + (int64_t)s*Dq + hh*hd;
            float sc[4096];
            for (int t = 0; t <= qpos; t++) {          /* causale: t <= qpos */
                const float *kv = m->K[layer] + ((int64_t)kvh*m->max_t + t)*hd;
                float acc = 0; for (int dd = 0; dd < hd; dd++) acc += qv[dd]*kv[dd];
                sc[t] = acc * scale;
            }
            softmax_row(sc, qpos+1);
            float *cx = ctx + (int64_t)s*Dq + hh*hd;
            for (int dd = 0; dd < hd; dd++) cx[dd] = 0;
            for (int t = 0; t <= qpos; t++) {
                const float *vrow = m->V[layer] + ((int64_t)kvh*m->max_t + t)*hd;
                float a = sc[t];
                for (int dd = 0; dd < hd; dd++) cx[dd] += a * vrow[dd];
            }
        }
    }
    (void)Tk;
    matmul(out, ctx, l->o, S, Dq, D);
    free(q); free(k); free(vv); free(ctx);
}

/* MoE sui token x[S,hidden] -> out[S,hidden] */
static void moe(Model *m, Layer *l, int layer, float *x, int S, float *out) {
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts, K = c->topk, I = c->moe_inter;
    float *logits = falloc((int64_t)S*E);
    matmul(logits, x, l->gate, S, D, E);
    memset(out, 0, (int64_t)S*D*sizeof(float));
    float *g = falloc(I), *u = falloc(I), *hh = falloc(D);
    for (int s = 0; s < S; s++) {
        float *pr = logits + (int64_t)s*E;
        if (m->momentum_logits && m->pilot_smooth > 0.f) {
            float *ema = m->momentum_logits + (int64_t)layer * E;
            int is_zero = 1;
            for (int e = 0; e < E; e++) { if (ema[e] != 0.f) { is_zero = 0; break; } }
            if (is_zero) {
                for (int e = 0; e < E; e++) ema[e] = pr[e];
            } else {
                for (int e = 0; e < E; e++) {
                    ema[e] = (1.f - m->pilot_smooth) * pr[e] + m->pilot_smooth * ema[e];
                }
            }
        }

        softmax_row(pr, E);
        /* top-K indici (selezione parziale) */
        int idx[64]; float val[64];
        for (int kk = 0; kk < K; kk++) {
            int best = -1; float bv = -1e30f;
            for (int e = 0; e < E; e++) {
                int taken = 0; for (int j = 0; j < kk; j++) if (idx[j]==e){taken=1;break;}
                if (!taken && pr[e] > bv) { bv = pr[e]; best = e; }
            }
            idx[kk] = best; val[kk] = bv;
        }
        if (c->norm_topk) { float sm=0; for(int kk=0;kk<K;kk++) sm+=val[kk]; for(int kk=0;kk<K;kk++) val[kk]/=sm; }
        /* IMPROVEMENT 2: update activation heatmap (before pinning activates) */
        if (!m->hot_pinned && m->freq) {
            uint32_t *freq_l = m->freq + (int64_t)layer * E;
            for (int kk = 0; kk < K; kk++) if (idx[kk] >= 0) freq_l[idx[kk]]++;
        }
        const float *xs = x + (int64_t)s*D;
        /* ACCEL4: claim all K slots and hand the misses to the loader pool before
         * touching the first expert, so their reads overlap the compute below. */
        Slot *sl[64]; ELoad rq[64];
        int batched = (elp_n > 0 && K <= 64 && m->cache[layer].cap >= K);
        if (batched) elp_claim_batch(m, layer, idx, K, sl, rq);
        double t_moe0 = 0;
        if (g_stats && batched) {
            t_moe0 = now_s();
            s_batches++;
            int nm = 0;
            for (int kk = 0; kk < K; kk++) if (sl[kk] && !rq[kk].done) { nm++; s_miss_by_k[kk]++; }
            s_nmiss_hist[nm <= 64 ? nm : 64]++;
        }
        for (int kk = 0; kk < K; kk++) {
            Slot *e;
            if (batched && sl[kk]) {
                if (g_stats && !elp_ready(&rq[kk])) {
                    int nready = 0;
                    for (int j = kk + 1; j < K; j++) if (sl[j] && elp_ready(&rq[j])) nready++;
                    double w0 = now_s();
                    elp_wait(&rq[kk]);
                    double dw = now_s() - w0;
                    s_wait_s += dw; s_wait_by_k[kk] += dw; s_waits++;
                    if (nready > 0) { s_cover_s += dw; s_cover_slots += nready; s_cover_events++; }
                } else elp_wait(&rq[kk]);
                e = sl[kk];
            }
            else expert_get(m, layer, idx[kk], &e);   /* fallback: no victim, or pool off */
            double t_c0 = g_stats ? now_s() : 0;
            matmul_q_pair(
                g, u, xs,
                e->g, e->gs,
                e->u, e->us,
                D, I
            ); /* fused gate_proj + up_proj */
            for (int i = 0; i < I; i++) { float gv = g[i]; g[i] = (gv / (1.f + expf(-gv))) * u[i]; }
            matmul_q(hh, g, e->d, e->ds, I, D);     /* down_proj [D,I] */
            float w = val[kk];
            float *os = out + (int64_t)s*D;
            for (int d = 0; d < D; d++) os[d] += w * hh[d];
            if (g_stats) s_exp_compute_s += now_s() - t_c0;
        }
        if (g_stats && batched) s_moe_s += now_s() - t_moe0;
        if (batched) elp_release_batch(m, layer, sl, K);
    }
    free(logits); free(g); free(u); free(hh);
}

static float *step(Model *m, const int *ids, int S, int pos_base) {
    Cfg *c = &m->c; int D = c->hidden;
    if (g_pilot && m->token_count > 0) {
        /* Flush stale prefetch requests: clear is_queued so pilot_realload
         * will skip any entries still sitting in pilot_q for the previous
         * token.  We deliberately do NOT move pilot_w backwards; that would
         * break the ring-buffer invariant (pilot_r could exceed pilot_w if
         * the worker consumed an entry concurrently).  The worker will drain
         * the stale slots harmlessly because pilot_realload already exits
         * early when the expert is already cached or is_queued is clear. */
        pthread_mutex_lock(&g_pilot_mx);
        memset(m->is_queued, 0, (size_t)c->n_layers * c->n_experts);
        pthread_mutex_unlock(&g_pilot_mx);
    }
    float *x = falloc((int64_t)S*D);
    for (int s = 0; s < S; s++) memcpy(x + (int64_t)s*D, m->embed + (int64_t)ids[s]*D, D*sizeof(float));
    float *nrm = falloc((int64_t)S*D), *tmp = falloc((int64_t)S*D);
    for (int i = 0; i < c->n_layers; i++) {
        Layer *l = &m->L[i];
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->in_ln, D, c->eps);
        attention(m, l, i, nrm, S, pos_base, tmp);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];
        /* IMPROVEMENT 1: PILOT=1 -> 1-layer lookahead */
        if (g_pilot >= 1 && S <= 8 && i + 1 < c->n_layers)
            pilot_prefetch(m, i + 1, x, S);
        for (int s = 0; s < S; s++) rmsnorm_row(nrm + (int64_t)s*D, x + (int64_t)s*D, l->post_ln, D, c->eps);
        moe(m, l, i, nrm, S, tmp);
        for (int64_t j = 0; j < (int64_t)S*D; j++) x[j] += tmp[j];

        /* PREDICTION IMPROVEMENT C (Residual gate trick):
         * PILOT=2 -> prefetch layer i+2 using completed state x (containing MoE residual). */
        if (g_pilot >= 2 && S <= 8 && i + 2 < c->n_layers)
            pilot_prefetch(m, i + 2, x, S);
        if (g_pilot >= 3 && S <= 8 && i + 3 < c->n_layers)
            pilot_prefetch(m, i + 3, x, S);
        
    }
    /* count actual tokens processed (S>1 during prefill) */
    m->token_count += S; m->freq_token_count += S;
    if (!m->hot_pinned && m->hot_n > 0 && m->freq_token_count >= m->warmup_tokens)
        pin_hot_experts(m);
    m->kv_len = pos_base + S;
    float *last = falloc(D);
    rmsnorm_row(last, x + (int64_t)(S-1)*D, m->final_norm, D, c->eps);
    float *logit = falloc(c->vocab);
    matmul(logit, last, m->lm_head, 1, D, c->vocab);
    free(x); free(nrm); free(tmp); free(last);
    return logit;
}

static void pilot_realload(Model *m, int layer, int eid) {
    LCache *lc = &m->cache[layer];
    Cfg *c = &m->c;

    pthread_mutex_lock(&g_pilot_mx);
    /* Early-exit if entry was flushed (is_queued cleared) while waiting. */
    if (!m->is_queued[layer * c->n_experts + eid]) {
        pthread_mutex_unlock(&g_pilot_mx);
        return;
    }
    for (int i = 0; i < lc->n; i++) {
        if (lc->slots[i].eid == eid) {
            m->is_queued[layer * c->n_experts + eid] = 0;
            pthread_mutex_unlock(&g_pilot_mx);
            return;
        }
    }
    Slot *s;
    if (lc->n < lc->cap) {
        s = &lc->slots[lc->n++];
        slot_ensure_allocated(m, s);
    } else {
        /* LRU eviction — skip pinned, in-flight (eid==-1) and batch-claimed slots */
        int lru = -1;
        for (int i = 0; i < lc->n; i++) {
            if (lc->slots[i].pinned || lc->slots[i].eid < 0 || lc->slots[i].inuse) continue;
            if (lru < 0 || lc->slots[i].used < lc->slots[lru].used) lru = i;
        }
        if (lru < 0) {
            m->is_queued[layer * c->n_experts + eid] = 0;
            pthread_mutex_unlock(&g_pilot_mx);
            return; /* all pinned/in-flight, skip */
        }
        s = &lc->slots[lru]; s->pinned = 0;
        if (g_mmap) s->drop_eid = s->eid;   /* pages to hand back once replaced */
    }
    s->eid = -1; s->used = ++m->clock;
    pthread_mutex_unlock(&g_pilot_mx);

    load_expert_merged(m, layer, eid, s);

    pthread_mutex_lock(&g_pilot_mx);
    s->eid = eid;
    s->pinned = m->is_pinned[layer * c->n_experts + eid];
    s->used = ++m->clock;
    m->is_queued[layer * c->n_experts + eid] = 0;
    pthread_mutex_unlock(&g_pilot_mx);
}

static void *pilot_worker(void *arg) {
    (void)arg;
    while (1) {
        unsigned r = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
        unsigned w = __atomic_load_n(&pilot_w, __ATOMIC_ACQUIRE);
        if (r == w) {
            sleep_ms(1);
            continue;
        }
        int layer = pilot_q[r & 4095].l;
        int eid = pilot_q[r & 4095].e;
        pilot_realload(pilot_m, layer, eid);
        __atomic_store_n(&pilot_r, r + 1, __ATOMIC_RELEASE);
    }
    return NULL;
}

static void pilot_prefetch(Model *m, int lnext, const float *x, int S) {
    if (lnext < 0 || lnext >= m->c.n_layers) return;
    Cfg *c = &m->c; int D = c->hidden, E = c->n_experts;
    ensure_pilot_worker_started(m);
    float *logits = falloc((int64_t)S * E);
    Layer *l = &m->L[lnext];

    // PREDICTION IMPROVEMENT B: Apply RMSNorm to x using destination layer's post_ln
    // This scales inputs to the distribution expected by l->gate.
    float *nrm_x = falloc((int64_t)S * D);
    for (int s = 0; s < S; s++) {
        rmsnorm_row(nrm_x + (int64_t)s * D, x + (int64_t)s * D, l->post_ln, D, c->eps);
    }

    matmul(logits, nrm_x, l->gate, S, D, E);
    free(nrm_x);

    for (int s = 0; s < S; s++) {
        float *pr = logits + (int64_t)s * E;

        // PREDICTION IMPROVEMENT A: Apply routing momentum (EMA of gate logits)
        float *blended = pr;
        float *ema = m->momentum_logits + (int64_t)lnext * E;
        if (m->pilot_smooth > 0.f) {
            blended = falloc(E);
            int is_zero = 1;
            for (int e = 0; e < E; e++) { if (ema[e] != 0.f) { is_zero = 0; break; } }
            if (is_zero) {
                for (int e = 0; e < E; e++) {
                    ema[e] = pr[e];
                    blended[e] = pr[e];
                }
            } else {
                for (int e = 0; e < E; e++) {
                    blended[e] = (1.f - m->pilot_smooth) * pr[e] + m->pilot_smooth * ema[e];
                    ema[e] = blended[e]; // update EMA
                }
            }
        }

        int cand = 0;
        int idx[128];

        float max_logit = -1e30f;
        for (int e = 0; e < E; e++) { if (blended[e] > max_logit) max_logit = blended[e]; }
        float *exps = falloc(E);
        float sum_exps = 0.f;
        for (int e = 0; e < E; e++) {
            exps[e] = expf(blended[e] - max_logit);
            sum_exps += exps[e];
        }

        float cum_sum = 0.f;
        int min_cand = c->topk;
        int max_cand = c->topk * g_wide;
        if (max_cand < min_cand) max_cand = min_cand;
        if (max_cand > 128) max_cand = 128; /* idx[] buffer bound */
        if (max_cand > E) max_cand = E;

        for (int kk = 0; kk < max_cand; kk++) {
            int best = -1; float bv = -1.f;
            for (int e = 0; e < E; e++) {
                int taken = 0; for (int j = 0; j < kk; j++) if (idx[j] == e) { taken=1; break; }
                if (!taken && exps[e] > bv) { bv = exps[e]; best = e; }
            }
            if (best < 0) break;
            idx[kk] = best;
            cum_sum += bv;
            cand++;
            if (cum_sum >= m->pilot_conf_limit * sum_exps && cand >= min_cand) {
                break;
            }
        }
        free(exps);

        if (blended != pr) free(blended);

        /* IMPROVEMENT 5: sort candidates by eid for sequential SSD read locality */
        for (int a = 0; a < cand-1; a++)
            for (int b = a+1; b < cand; b++)
                if (idx[b] >= 0 && (idx[a] < 0 || idx[a] > idx[b])) { int t = idx[a]; idx[a] = idx[b]; idx[b] = t; }

        for (int kk = 0; kk < cand; kk++) {
            int eid = idx[kk];
            if (eid < 0) continue;
            int found = 0;
            pthread_mutex_lock(&g_pilot_mx);
            LCache *lc = &m->cache[lnext];
            for (int z = 0; z < lc->n; z++) {
                if (lc->slots[z].eid == eid) { found = 1; break; }
            }
            pthread_mutex_unlock(&g_pilot_mx);
            if (!found) {
                int gidx = lnext * E + eid;
                pthread_mutex_lock(&g_pilot_mx);
                int already_queued = m->is_queued[gidx];
                if (!already_queued) {
                    m->is_queued[gidx] = 1;
                }
                pthread_mutex_unlock(&g_pilot_mx);

                if (!already_queued) {
                    unsigned w2 = __atomic_load_n(&pilot_w, __ATOMIC_RELAXED);
                    unsigned r2 = __atomic_load_n(&pilot_r, __ATOMIC_ACQUIRE);
                    if (w2 - r2 < 4096) {
                        pilot_q[w2 & 4095].l = lnext;
                        pilot_q[w2 & 4095].e = eid;
                        __atomic_store_n(&pilot_w, w2 + 1, __ATOMIC_RELEASE);
                    } else {
                        pthread_mutex_lock(&g_pilot_mx);
                        m->is_queued[gidx] = 0;
                        pthread_mutex_unlock(&g_pilot_mx);
                    }
                }
            }
        }
    }
    free(logits);
}


/* generazione greedy. prompt[np] -> riempie out[np+n_new] */
static void generate(Model *m, const int *prompt, int np, int n_new, int *out) {
    Cfg *c = &m->c;
    m->max_t = np + n_new;
    m->K = calloc(c->n_layers, sizeof(float*)); m->V = calloc(c->n_layers, sizeof(float*));
    for (int i = 0; i < c->n_layers; i++) {
        m->K[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
        m->V[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
    }
    for (int i = 0; i < np; i++) out[i] = prompt[i];
    float *logit = step(m, prompt, np, 0);          /* PREFILL */
    int len = np;
    for (int s = 0; s < n_new; s++) {
        int best = 0; float bv = logit[0];
        for (int i = 1; i < c->vocab; i++) if (logit[i] > bv) { bv = logit[i]; best = i; }
        free(logit);
        out[len++] = best;
        if (s == n_new - 1) break;
        int one = best;
        logit = step(m, &one, 1, len - 1);          /* DECODE */
    }
}

/* teacher-forced NLL of full_ids[np..nfull): feed the REFERENCE token at each step
 * (never the argmax), accumulate -log softmax(logits)[next_ref]. A loss meter for
 * throughput experiments: same engine path as decode, so hit rate/speed stay
 * comparable, but quality is measured as perplexity instead of exact-match.
 * Cross-checked vs HF transformers bf16 on identical token ids: engine (int8
 * experts) 12.11 ppl vs reference 12.25 (#108). Enabled by PPL=1. */
static int tf_nll(Model *m, const int *full, int nfull, int np, double *nll_out) {
    Cfg *c = &m->c;
    m->max_t = nfull;
    m->K = calloc(c->n_layers, sizeof(float*)); m->V = calloc(c->n_layers, sizeof(float*));
    for (int i = 0; i < c->n_layers; i++) {
        m->K[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
        m->V[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
    }
    double nll = 0; int scored = 0;
    float *logit = step(m, full, np, 0);              /* prefill on the prompt */
    for (int i = np; i < nfull; i++) {
        /* log softmax(logit)[full[i]] without materializing the softmax */
        float mx = logit[0]; for (int v = 1; v < c->vocab; v++) if (logit[v] > mx) mx = logit[v];
        double Z = 0; for (int v = 0; v < c->vocab; v++) Z += exp((double)logit[v] - mx);
        nll += -((double)logit[full[i]] - mx - log(Z));
        scored++;
        free(logit); logit = NULL;
        if (i == nfull - 1) break;
        logit = step(m, &full[i], 1, i);              /* teacher forcing */
    }
    if (logit) free(logit);
    *nll_out = nll / scored;
    return scored;
}

/* ---------- interactive chat mode (CHAT=1) ---------- */
/* ChatML turn wrapper — Qwen3's real template, confirmed against the tokenizer's
 * own <|im_start|>/<|im_end|> special tokens (id 151644/151645, both marked
 * "special": true in tokenizer_config.json, so sample.h's stops_arm_tok arms
 * <|im_end|> as a hard stop automatically — no hardcoded ids needed here).
 * No system-turn support in this first cut: every turn is a plain user/assistant
 * exchange. <think>...</think> is NOT a stop token (marked "special": false —
 * real content) so reasoning output prints through like any other text. */
static int fmt_user_turn(char *out, int cap, const char *msg) {
    int n = snprintf(out, cap, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", msg);
    return (n < 0 || n >= cap) ? -1 : n;
}

/* KV cache is allocated ONCE for ctx_cap and never reallocated — hist_len only
 * grows (or resets to 0 on /reset), so every turn after the first reuses the
 * previous turns' cached keys/values instead of re-processing them: real
 * multi-turn context, not a fresh generate() call per message.
 * ctx_cap is capped at 4096 by the caller: attention()'s per-head score buffer
 * (sc[4096]) is fixed-size, so any absolute position >= 4096 would overflow it. */
static void run_chat(Model *m, Tok *T, int ctx_cap) {
    Cfg *c = &m->c;
    m->max_t = ctx_cap;
    m->K = calloc(c->n_layers, sizeof(float*)); m->V = calloc(c->n_layers, sizeof(float*));
    for (int i = 0; i < c->n_layers; i++) {
        m->K[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
        m->V[i] = falloc((int64_t)c->n_kv_heads * m->max_t * c->head_dim);
    }

    int tok_eos = tok_id_of(T, "<|im_end|>");
    stops_arm_tok(c, tok_eos, T);

    int max_new = getenv("MAX_NEW") ? atoi(getenv("MAX_NEW")) : 512;
    if (max_new < 1) max_new = 1;

    int *hist = malloc((size_t)ctx_cap * sizeof(int));
    int hist_len = 0;

    char *line = malloc(8192);
    char *turn = malloc(8192 + 64);
    int  *newids = malloc(8192 * sizeof(int));
    int  *gen = malloc((size_t)max_new * sizeof(int));
    char *outbuf = malloc(65536);

    fprintf(stderr, "qwen3moe chat — SNAP=%s, ctx=%d, TEMP=%.2f, NUCLEUS=%.2f\n"
                     "  type a message and press enter; /reset clears context; Ctrl-D exits\n",
            getenv("SNAP"), ctx_cap, g_temp, g_nuc);

    for (;;) {
        printf("\n> "); fflush(stdout);
        if (!fgets(line, 8192, stdin)) break;
        size_t L = strlen(line);
        while (L > 0 && (line[L-1] == '\n' || line[L-1] == '\r')) line[--L] = 0;
        if (L == 0) continue;
        if (!strcmp(line, "/reset")) { hist_len = 0; fprintf(stderr, "[chat] context reset\n"); continue; }

        int tn = fmt_user_turn(turn, 8192 + 64, line);
        if (tn < 0) { fprintf(stderr, "[chat] message too long, skipped\n"); continue; }
        int nn = tok_encode(T, turn, tn, newids, 8192);

        if (hist_len + nn + max_new > ctx_cap) {
            fprintf(stderr, "[chat] context window full (%d/%d tokens) — /reset to start over\n",
                    hist_len + nn, ctx_cap);
            continue;
        }

        double prefill_t0 = now_s();
        float *logit = step(m, newids, nn, hist_len);
        double prefill_s = now_s() - prefill_t0;
        hist_len += nn;

        unsigned long long hits0 = m->hits;
        unsigned long long miss0 = m->miss;
        if (g_stats) {   /* measure decode only: drop everything prefill accrued */
            s_wait_s = s_exp_compute_s = s_moe_s = s_cover_s = 0;
            s_batches = s_waits = s_cover_slots = s_cover_events = 0;
            memset(s_wait_by_k, 0, sizeof s_wait_by_k);
            memset(s_miss_by_k, 0, sizeof s_miss_by_k);
            memset(s_nmiss_hist, 0, sizeof s_nmiss_hist);
            l_calls = l_queue_ns = l_w_ns = l_q_ns = l_tot_ns = 0;
            memset(l_hist, 0, sizeof l_hist);
        }
        double decode_t0 = now_s();

        /* Every token counted in hist_len must have gone through step() exactly
         * once (that's what writes its KV-cache slot) — otherwise a later turn's
         * attention would read an uninitialized slot. So even on the turn's LAST
         * token we still call step() once to populate its KV before breaking;
         * only its returned logit (which nothing will consume) is discarded. */
        int ngen = 0;
        for (int s = 0; s < max_new; s++) {
            int nt = pick_tok(logit, c->vocab, -1);
            free(logit); logit = NULL;
            if (is_stop(nt)) break;
            hist[hist_len] = nt; gen[ngen++] = nt; hist_len++;
            int room_left = (s < max_new - 1) && (hist_len < ctx_cap);
            logit = step(m, &nt, 1, hist_len - 1);
            if (!room_left) {
                if (hist_len >= ctx_cap) fprintf(stderr, "\n[chat] context window full mid-reply — /reset to start over\n");
                free(logit); logit = NULL;
                break;
            }
        }

        double decode_s = now_s() - decode_t0;
        unsigned long long dh = m->hits - hits0;
        unsigned long long dm = m->miss - miss0;
        double cache_rate = (dh + dm) ? 100.0 * dh / (dh + dm) : 0.0;

        int outn = tok_decode(T, gen, ngen, outbuf, 65535);
        outbuf[outn] = 0;
        printf("%s\n", outbuf);
        fprintf(stderr,
                "[bench] generated=%d | decode=%.2fs | %.2f tok/s | prefill=%.2fs | cache=%.1f%% | RSS=%.2f GB\n",
                ngen, decode_s, decode_s > 0 ? ngen / decode_s : 0.0,
                prefill_s, cache_rate, rss_gb());
        { double r, f; mem_now(&r, &f);
          fprintf(stderr, "[mem] peak_rss=%.2f GB | resident_now=%.2f GB | phys_footprint=%.2f GB\n",
                  rss_gb(), r, f); }
        if (g_stats) {
            fprintf(stderr,
                    "[stats] decode=%.2fs | moe_loop=%.2fs (%.1f%%) | expert_compute=%.2fs (%.1f%%) | "
                    "elp_wait=%.2fs (%.1f%%) over %llu blocks / %llu batches\n",
                    decode_s, s_moe_s, 100.0*s_moe_s/decode_s,
                    s_exp_compute_s, 100.0*s_exp_compute_s/decode_s,
                    s_wait_s, 100.0*s_wait_s/decode_s,
                    (unsigned long long)s_waits, (unsigned long long)s_batches);
            fprintf(stderr,
                    "[stats] blocked-with-work-available: %.2fs (%.1f%% of decode, %.1f%% of wait) "
                    "over %llu events, avg %.2f experts ready | avg expert compute %.3f ms\n",
                    s_cover_s, 100.0*s_cover_s/decode_s,
                    s_wait_s > 0 ? 100.0*s_cover_s/s_wait_s : 0.0,
                    (unsigned long long)s_cover_events,
                    s_cover_events ? (double)s_cover_slots/s_cover_events : 0.0,
                    s_batches ? 1000.0*s_exp_compute_s/(s_batches*(double)c->topk) : 0.0);
            fprintf(stderr, "[stats] wait_ms by position k:");
            for (int k = 0; k < c->topk; k++) fprintf(stderr, " %.0f", 1000.0*s_wait_by_k[k]);
            fprintf(stderr, "\n[stats] miss count by position k:");
            for (int k = 0; k < c->topk; k++) fprintf(stderr, " %llu", (unsigned long long)s_miss_by_k[k]);
            fprintf(stderr, "\n[stats] misses/batch histogram:");
            for (int k = 0; k <= c->topk; k++) fprintf(stderr, " %d:%llu", k, (unsigned long long)s_nmiss_hist[k]);
            double lc = l_calls ? (double)l_calls : 1.0;
            fprintf(stderr,
                    "\n[loader] %llu loads | enq->deq %.3f ms | 4.5MB read %.3f ms | 14KB qs read %.3f ms "
                    "| enq->done %.3f ms | raw MB/s %.0f | loader busy %.0f%% of %d threads\n",
                    (unsigned long long)l_calls, l_queue_ns/lc/1e6, l_w_ns/lc/1e6, l_q_ns/lc/1e6,
                    l_tot_ns/lc/1e6,
                    l_w_ns ? (l_calls * 4.5 * 1e9 / (l_w_ns/1e9) / 1e6 / 1e3) : 0.0,
                    100.0*((l_w_ns + l_q_ns)/1e9)/(decode_s * (elp_n ? elp_n : 1)), elp_n);
            fprintf(stderr, "[loader] latency log2-us histogram:");
            for (int b = 0; b < 24; b++) if (l_hist[b]) fprintf(stderr, " %d-%dus:%llu", 1<<b, 1<<(b+1), (unsigned long long)l_hist[b]);
            fprintf(stderr, "\n");
        }
        fflush(stdout);
    }
    free(line); free(turn); free(newids); free(gen); free(outbuf); free(hist);
}

/* ---------- lettura ref.json ---------- */
static int *read_int_array(jval *o, const char *key, int *n_out) {
    jval *a = json_get(o, key);
    int *r = malloc(a->len * sizeof(int));
    for (int i = 0; i < a->len; i++) r[i] = (int)a->kids[i]->num;
    *n_out = a->len; return r;
}

int main(int argc, char **argv) {
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "set SNAP=<snapshot directory>\n"); return 1; }
    g_stats = getenv("STATS") ? atoi(getenv("STATS")) : 0;
    g_mmap  = getenv("MMAP")  ? atoi(getenv("MMAP"))  : 1;   /* ACCEL8 default: zero-copy experts (MMAP=0 = ACCEL7 copy path) */
    g_pilot = getenv("PILOT") ? atoi(getenv("PILOT")) : 0;
    g_wide  = getenv("WIDE")  ? atoi(getenv("WIDE"))  : 1;
    if (g_wide < 1) g_wide = 1;
    if (g_wide > 4) g_wide = 4;
    int hot_n  = getenv("HOT")   ? atoi(getenv("HOT"))   : 0;
    int cap    = argc > 1 ? atoi(argv[1]) : 16;
    int bits   = argc > 2 ? atoi(argv[2]) : 8;
    if (bits < 2 || bits > 8) {
        fprintf(stderr, "quant_bits must be 2..8 (got %d)\n", bits);
        return 1;
    }

    if (getenv("CHAT")) {   /* interactive mode: bypasses the ref.json harness entirely */
        g_temp = getenv("TEMP")    ? (float)atof(getenv("TEMP"))    : g_temp;
        g_nuc  = getenv("NUCLEUS") ? (float)atof(getenv("NUCLEUS")) : g_nuc;
        int ctx_cap = getenv("CTX") ? atoi(getenv("CTX")) : 4096;
        if (ctx_cap < 1 || ctx_cap > 4096) {   /* attention()'s sc[4096] score buffer hard-caps this */
            fprintf(stderr, "CTX must be 1..4096 (got %d)\n", ctx_cap);
            return 1;
        }
        Model m; model_init(&m, snap, cap, bits);
        if (g_mmap) expert_map_init(&m);   /* ACCEL8 EXP-2: zero-copy expert access */
        thread_budget_init();
        elp_start(&m);   /* ACCEL4: async expert loader pool */
        printf("resident weights loaded in %.1fs | RSS after load: %.2f GB\n", m.dense_load_s, rss_gb());
        Tok T;
        char tokpath[2048]; snprintf(tokpath, sizeof(tokpath), "%s/tokenizer.json", snap);
        tok_load(&T, tokpath);
        run_chat(&m, &T, ctx_cap);
        return 0;
    }

    const char *refpath = argc > 3 ? argv[3] : "ref.json";

    float smooth = getenv("SMOOTH") ? (float)atof(getenv("SMOOTH")) : 0.3f;
    float conf   = getenv("CONF_LIMIT") ? (float)atof(getenv("CONF_LIMIT")) : 0.92f;

    printf("== Streaming C engine v2.2 | cache=%d/layer bits=%d pilot=%d wide=%d hot=%d smooth=%.2f conf=%.2f ==\n",
           cap, bits, g_pilot, g_wide, hot_n, smooth, conf);

    FILE *f = fopen(refpath, "rb"); if (!f) { perror(refpath); return 1; }
    fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    char *buf=malloc(n+1); if (fread(buf,1,n,f)!=(size_t)n) {} buf[n]=0; fclose(f);
    char *arena=NULL; jval *ref = json_parse(buf, &arena);
    int np, nfull; int *prompt = read_int_array(ref,"prompt_ids",&np); int *full = read_int_array(ref,"full_ids",&nfull);
    int n_new = nfull - np;

    Model m; model_init(&m, snap, cap, bits);
    thread_budget_init();
    elp_start(&m);   /* ACCEL4: async expert loader pool */
    printf("resident weights loaded in %.1fs | RSS after load: %.2f GB\n", m.dense_load_s, rss_gb());

    if (getenv("PPL") && atoi(getenv("PPL")) == 1) {   /* loss-meter mode: teacher-forced NLL */
        double nll; double t = now_s();
        int scored = tf_nll(&m, full, nfull, np, &nll);
        double dt = now_s() - t;
        double tot = m.hits + m.miss;
        printf("TF-NLL: %.4f nats/token over %d tokens  |  ppl = %.2f\n", nll, scored, exp(nll));
        printf("Expert cache hit rate: %.1f%%  (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
               (unsigned long long)m.hits, (unsigned long long)m.miss);
        printf("Speed: %.2f tok/s (%.1fs for %d tokens) | PEAK RSS: %.2f GB\n", scored/dt, dt, scored, rss_gb());
        free(buf); free(arena);
        return 0;
    }

    int *out = malloc((np + n_new) * sizeof(int));
    double t = now_s();
    generate(&m, prompt, np, n_new, out);
    double dt = now_s() - t;

    int match = 0;
    printf("\nReference: ");  for (int i=np;i<nfull;i++) printf("%d ", full[i]);
    printf("\nC engine : ");  for (int i=np;i<nfull;i++) { printf("%d ", out[i]); if (out[i]==full[i]) match++; }
    printf("\nMatching tokens: %d/%d\n", match, n_new);
    double tot = m.hits + m.miss;
    printf("\nPEAK RSS: %.2f GB\n", rss_gb());
    printf("Expert cache hit rate: %.1f%%  (hit=%llu miss=%llu)\n", tot?100.0*m.hits/tot:0.0,
           (unsigned long long)m.hits, (unsigned long long)m.miss);


    // Persistent Hot Pinning: save dynamic pinning if newly created
    if (m.hot_pinned) {
        char pinpath[512];
        snprintf(pinpath, sizeof(pinpath), "%s/hot_pinned.bin", snap);
        FILE *pinf_chk = fopen(pinpath, "rb");
        if (!pinf_chk) {
            FILE *pinf_save = fopen(pinpath, "wb");
            if (pinf_save) {
                size_t expected_size = (size_t)m.c.n_layers * m.c.n_experts;
                fwrite(m.is_pinned, 1, expected_size, pinf_save);
                fclose(pinf_save);
                printf("[HOT] Saved persistent pinning to %s\n", pinpath);
            }
        } else {
            fclose(pinf_chk);
        }
    }

    printf("Speed: %.2f tok/s (%.1fs for %d tokens)\n", n_new/dt, dt, n_new);
    free(buf); free(arena);
    return 0;
}
