/* Probe: is a row-banded cblas_sgemv bit-identical to one full-height call?
 *
 * The qwen3moe decode path calls cblas_sgemv once per dense projection, and
 * Accelerate runs it on the calling thread only. Splitting the output rows
 * across threads is arithmetically the same reduction per row, but only if
 * Accelerate picks the same inner kernel for a band of M rows as for the full
 * height. That is what this checks, for the exact shapes the engine uses and
 * for several band counts / band-boundary alignments.
 *
 * build: clang -O3 sgemv_exact_probe.c -o sgemv_exact_probe -framework Accelerate -lm
 */
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static uint64_t rs = 88172645463325252ULL;
static float frnd(void) {                     /* xorshift -> [-1,1) */
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (float)((int32_t)(rs >> 32)) / 2147483648.0f;
}

/* full-height reference call */
static void gemv_full(float *y, const float *W, const float *x, int I, int O) {
    cblas_sgemv(CblasRowMajor, CblasNoTrans, O, I, 1.0f, W, I, x, 1, 0.0f, y, 1);
}

/* banded: nb contiguous row bands, boundaries snapped to a multiple of `align` */
static void gemv_band(float *y, const float *W, const float *x, int I, int O, int nb, int align) {
    for (int b = 0; b < nb; b++) {
        int64_t lo = (int64_t)O * b / nb, hi = (int64_t)O * (b + 1) / nb;
        if (align > 1) {
            lo = (lo / align) * align;
            hi = (b == nb - 1) ? O : (hi / align) * align;
        }
        if (hi > lo)
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)(hi - lo), I, 1.0f,
                        W + lo * I, I, x, 1, 0.0f, y + lo, 1);
    }
}

int main(void) {
    struct { int O, I; const char *name; } shapes[] = {
        {4096,  2048, "q_proj"},
        { 512,  2048, "k_proj/v_proj"},
        {2048,  4096, "o_proj"},
        { 128,  2048, "router gate"},
        {151936,2048, "lm_head"},
    };
    int bands[] = {2, 3, 4, 6, 8, 10};
    int aligns[] = {1, 8, 16, 64, 256};

    for (unsigned s = 0; s < sizeof(shapes)/sizeof(*shapes); s++) {
        int O = shapes[s].O, I = shapes[s].I;
        float *W = malloc((size_t)O * I * sizeof(float));
        float *x = malloc((size_t)I * sizeof(float));
        float *y0 = malloc((size_t)O * sizeof(float));
        float *y1 = malloc((size_t)O * sizeof(float));
        if (!W || !x || !y0 || !y1) { fprintf(stderr, "OOM\n"); return 1; }
        for (int64_t i = 0; i < (int64_t)O * I; i++) W[i] = frnd() * 0.05f;
        for (int i = 0; i < I; i++) x[i] = frnd();
        gemv_full(y0, W, x, I, O);

        printf("== %-14s O=%6d I=%4d ==\n", shapes[s].name, O, I);
        for (unsigned a = 0; a < sizeof(aligns)/sizeof(*aligns); a++) {
            printf("   align=%-4d :", aligns[a]);
            for (unsigned b = 0; b < sizeof(bands)/sizeof(*bands); b++) {
                memset(y1, 0, (size_t)O * sizeof(float));
                gemv_band(y1, W, x, I, O, bands[b], aligns[a]);
                int bad = memcmp(y0, y1, (size_t)O * sizeof(float)) != 0;
                int ndiff = 0; double maxrel = 0;
                if (bad) for (int o = 0; o < O; o++) if (y0[o] != y1[o]) {
                    ndiff++;
                    double d = fabs((double)y0[o] - y1[o]) / (fabs((double)y0[o]) + 1e-30);
                    if (d > maxrel) maxrel = d;
                }
                if (bad) printf("  nb=%d:DIFF(%d rows,%.1e)", bands[b], ndiff, maxrel);
                else     printf("  nb=%d:exact", bands[b]);
            }
            printf("\n");
        }
        free(W); free(x); free(y0); free(y1);
    }
    return 0;
}
