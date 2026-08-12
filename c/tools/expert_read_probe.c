/* expert_read_probe — how fast can we actually get a 4.5 MB expert into a
 * buffer on this machine?
 *
 * The engine's loader pool measures 5.6 GB/s per thread for one 4.718 MB
 * pread(), and that number sets the whole decode stall: a layer's ~3.9 misses
 * are read in a burst the main thread cannot cover. Before restructuring
 * anything, establish the ceiling — is 5.6 GB/s the hardware, or the pread
 * path? Compares, on the real shard files:
 *
 *   pread  x1..xN threads, warm page cache   (what the engine does today)
 *   mmap + memcpy, warm                      (same bytes, no VM copyout)
 *   memcpy RAM->RAM                          (pure bandwidth reference)
 *
 * Read-only, touches nothing the engine owns.
 *   cc -O3 -Xclang -fopenmp -I$(brew --prefix libomp)/include tools/expert_read_probe.c \
 *      -o tools/expert_read_probe -L$(brew --prefix libomp)/lib -lomp
 *   SNAP=~/Models/... tools/expert_read_probe
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>

#define EXPERT_BYTES 4718592L      /* 768*2048*2 + 2048*768, the merged_weight block */

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }

int main(void) {
    const char *snap = getenv("SNAP");
    if (!snap) { fprintf(stderr, "set SNAP=<snapshot dir>\n"); return 1; }
    char path[4096];
    snprintf(path, sizeof path, "%s/model-00003.safetensors", snap);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return 1; }
    struct stat st; fstat(fd, &st);
    long fsize = st.st_size;

    int REP = 24;
    /* Work inside a window well past the header/qs block, aligned to the
     * expert stride so successive reps hit distinct experts. */
    long base = 200L << 20;
    long span = fsize - base - EXPERT_BYTES;
    if (span < EXPERT_BYTES * 64) { fprintf(stderr, "shard too small\n"); return 1; }

    printf("file %s (%.1f GB)  expert block = %.2f MB\n", path, fsize/1e9, EXPERT_BYTES/1e6);

    /* ---- warm the window we will reuse ---- */
    char *warm = malloc(EXPERT_BYTES);
    for (int i = 0; i < REP; i++) {
        long off = base + (long)i * EXPERT_BYTES;
        if (pread(fd, warm, EXPERT_BYTES, off) != EXPERT_BYTES) { perror("warm"); return 1; }
    }

    /* ---- 1. single-thread pread, warm ---- */
    {
        double t = now_s();
        for (int i = 0; i < REP; i++)
            pread(fd, warm, EXPERT_BYTES, base + (long)i * EXPERT_BYTES);
        double dt = now_s() - t;
        printf("pread   1 thread  warm : %6.3f ms/expert  %7.1f MB/s\n",
               1000.0*dt/REP, REP*EXPERT_BYTES/dt/1e6);
    }

    /* ---- 2. N threads, each its own expert and its own destination ---- */
    for (int nt = 2; nt <= 8; nt += 2) {
        char **bufs = malloc(nt * sizeof(char*));
        for (int i = 0; i < nt; i++) bufs[i] = malloc(EXPERT_BYTES);
        omp_set_num_threads(nt);
        double t = now_s();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < REP; i++)
            pread(fd, bufs[omp_get_thread_num()], EXPERT_BYTES, base + (long)i * EXPERT_BYTES);
        double dt = now_s() - t;
        printf("pread  %2d threads warm : %6.3f ms/expert  %7.1f MB/s aggregate (%6.1f MB/s per thread)\n",
               nt, 1000.0*dt/REP*nt, REP*EXPERT_BYTES/dt/1e6, REP*EXPERT_BYTES/dt/1e6/nt);
        for (int i = 0; i < nt; i++) free(bufs[i]);
        free(bufs);
    }

    /* ---- 3. N threads splitting ONE expert (what STRIPE did) ---- */
    for (int nt = 2; nt <= 4; nt += 2) {
        omp_set_num_threads(nt);
        double t = now_s();
        for (int i = 0; i < REP; i++) {
            long off = base + (long)i * EXPERT_BYTES;
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nt; c++) {
                long lo = EXPERT_BYTES * c / nt, hi = EXPERT_BYTES * (c+1) / nt;
                pread(fd, warm + lo, hi - lo, off + lo);
            }
        }
        double dt = now_s() - t;
        printf("pread   1 expert /%d thr: %6.3f ms/expert  %7.1f MB/s\n",
               nt, 1000.0*dt/REP, REP*EXPERT_BYTES/dt/1e6);
    }

    /* ---- 4. mmap + memcpy, warm ---- */
    {
        long mlen = (long)REP * EXPERT_BYTES;
        void *map = mmap(NULL, mlen, PROT_READ, MAP_PRIVATE, fd, base);
        if (map == MAP_FAILED) { perror("mmap"); }
        else {
            for (int i = 0; i < REP; i++) memcpy(warm, (char*)map + (long)i*EXPERT_BYTES, EXPERT_BYTES);  /* fault in */
            double t = now_s();
            for (int i = 0; i < REP; i++) memcpy(warm, (char*)map + (long)i*EXPERT_BYTES, EXPERT_BYTES);
            double dt = now_s() - t;
            printf("mmap+memcpy 1 thread   : %6.3f ms/expert  %7.1f MB/s\n",
                   1000.0*dt/REP, REP*EXPERT_BYTES/dt/1e6);
            munmap(map, mlen);
        }
    }

    /* ---- 4b. COLD reads: F_NOCACHE twin fd bypasses the unified buffer cache,
     * so every byte comes off the SSD. This is the 38% of the engine's reads
     * that actually gate decode. Does splitting one expert across threads (i.e.
     * raising device queue depth on a single logical read) shorten it? ---- */
    {
        int nfd = open(path, O_RDONLY);
        fcntl(nfd, F_NOCACHE, 1);
        long cbase = 400L << 20;   /* fresh window, 16K-aligned */
        int CREP = 12;
        double t = now_s();
        for (int i = 0; i < CREP; i++)
            pread(nfd, warm, EXPERT_BYTES, cbase + (long)i * EXPERT_BYTES);
        double dt = now_s() - t;
        printf("SSD  1 thread  1 expert: %6.3f ms/expert  %7.1f MB/s   <- cold, QD1\n",
               1000.0*dt/CREP, CREP*EXPERT_BYTES/dt/1e6);

        for (int nt = 2; nt <= 8; nt += 2) {
            omp_set_num_threads(nt);
            long b2 = cbase + (long)(nt) * 64L * EXPERT_BYTES;
            char **bufs = malloc(nt * sizeof(char*));
            for (int i = 0; i < nt; i++) bufs[i] = malloc(EXPERT_BYTES);
            t = now_s();
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < CREP; i++)
                pread(nfd, bufs[omp_get_thread_num()], EXPERT_BYTES, b2 + (long)i * EXPERT_BYTES);
            dt = now_s() - t;
            printf("SSD %2d threads %d experts: %6.3f ms/expert  %7.1f MB/s   <- cold, QD%d\n",
                   nt, nt, 1000.0*dt/CREP*nt, CREP*EXPERT_BYTES/dt/1e6, nt);
            for (int i = 0; i < nt; i++) free(bufs[i]);
            free(bufs);
        }
        for (int nt = 2; nt <= 8; nt += 2) {
            omp_set_num_threads(nt);
            long b3 = cbase + (long)(nt + 40) * 64L * EXPERT_BYTES;
            t = now_s();
            for (int i = 0; i < CREP; i++) {
                long off = b3 + (long)i * EXPERT_BYTES;
                #pragma omp parallel for schedule(static)
                for (int c = 0; c < nt; c++) {
                    long lo = EXPERT_BYTES * c / nt, hi = EXPERT_BYTES * (c+1) / nt;
                    pread(nfd, warm + lo, hi - lo, off + lo);
                }
            }
            dt = now_s() - t;
            printf("SSD %2d threads 1 expert : %6.3f ms/expert  %7.1f MB/s   <- cold, STRIPE=%d\n",
                   nt, 1000.0*dt/CREP, CREP*EXPERT_BYTES/dt/1e6, nt);
        }
        close(nfd);
    }

    /* ---- 4c. Is a mapped expert usable IN PLACE? The engine copies every miss
     * into a slot (4.72 MB read + 4.72 MB write) and then the matmul reads the
     * slot again. Computing straight out of the mapping would delete that copy
     * — but only if faulting the range in is cheap. Measure the fault path:
     * drop the resident pages, then stream the range as the matmul would. ---- */
    {
        long mlen = (long)REP * EXPERT_BYTES;
        void *map = mmap(NULL, mlen, PROT_READ, MAP_PRIVATE, fd, base);
        if (map == MAP_FAILED) perror("mmap");
        else {
            volatile long sink = 0;
            /* warm the mapping once */
            for (long i = 0; i < mlen; i += 4096) sink += ((char*)map)[i];
            madvise(map, mlen, MADV_DONTNEED);          /* drop resident pages */
            double t = now_s();
            for (long i = 0; i < mlen; i += 64) sink += ((char*)map)[i];   /* fault + stream */
            double dt = now_s() - t;
            printf("mmap stream after DONTNEED: %6.3f ms/expert  %7.1f MB/s  <- fault path\n",
                   1000.0*dt/REP, REP*EXPERT_BYTES/dt/1e6);
            t = now_s();
            for (long i = 0; i < mlen; i += 64) sink += ((char*)map)[i];   /* now resident */
            dt = now_s() - t;
            printf("mmap stream resident      : %6.3f ms/expert  %7.1f MB/s  <- what the matmul would see\n",
                   1000.0*dt/REP, REP*EXPERT_BYTES/dt/1e6);
            (void)sink;
            munmap(map, mlen);
        }
    }

    /* ---- 5. plain RAM->RAM memcpy reference ---- */
    {
        char *src = malloc(EXPERT_BYTES); memset(src, 1, EXPERT_BYTES);
        double t = now_s();
        for (int i = 0; i < REP; i++) memcpy(warm, src, EXPERT_BYTES);
        double dt = now_s() - t;
        printf("memcpy RAM->RAM 1 thread: %6.3f ms/expert  %7.1f MB/s\n",
               1000.0*dt/REP, REP*EXPERT_BYTES/dt/1e6);
        free(src);
    }
    close(fd); free(warm);
    return 0;
}
