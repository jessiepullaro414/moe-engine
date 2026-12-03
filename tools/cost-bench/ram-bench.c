// ram-bench: how fast can T threads read memory on this machine, the way the CPU reads expert weights?
//   ram-bench MODEL.gguf [threads=8] [GiB per pass=2]
// Three sources, each read as expert-sized chunks (4.27 MiB) at random offsets, summed 8 bytes at a time:
//   anon-huge : anonymous memory with transparent huge pages (2 MiB pages)
//   anon-4k   : anonymous memory with 4 KiB pages
//   file-mmap : the memory-mapped model file, from the page cache (what llama.cpp reads)
// Every source is read once to warm it, then timed over 3 passes (best and median GB/s).
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHUNK ((size_t) (4.27 * 1024 * 1024) & ~(size_t) 63)

typedef struct { const uint8_t * base; size_t * offs; int n; uint64_t sum; } job_t;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void * reader(void * arg) {
    job_t * j = arg;
    uint64_t a = 0, b = 0, c = 0, d = 0;
    for (int k = 0; k < j->n; k++) {
        const uint64_t * p = (const uint64_t *) (j->base + j->offs[k]);
        for (size_t i = 0; i < CHUNK / 8; i += 4) { a += p[i]; b += p[i + 1]; c += p[i + 2]; d += p[i + 3]; }
    }
    j->sum = a ^ b ^ c ^ d;
    return NULL;
}

static double pass(const uint8_t * base, size_t span, int threads, int per_thread, unsigned seed) {
    pthread_t th[64]; job_t jobs[64];
    srand(seed);
    for (int t = 0; t < threads; t++) {
        jobs[t].base = base; jobs[t].n = per_thread; jobs[t].offs = malloc(per_thread * sizeof(size_t));
        for (int k = 0; k < per_thread; k++) {
            jobs[t].offs[k] = ((size_t) rand() * 4096ull) % (span - CHUNK) & ~(size_t) 4095;
        }
    }
    double t0 = now();
    for (int t = 0; t < threads; t++) pthread_create(&th[t], NULL, reader, &jobs[t]);
    for (int t = 0; t < threads; t++) pthread_join(th[t], NULL);
    double dt = now() - t0;
    for (int t = 0; t < threads; t++) free(jobs[t].offs);
    return (double) threads * per_thread * CHUNK / dt / 1e9;
}

static void bench(const char * label, const uint8_t * base, size_t span, int threads, int per_thread) {
    pass(base, span, threads, per_thread, 1);   // warm: the same offsets as the timed passes
    double r[3];
    for (int i = 0; i < 3; i++) r[i] = pass(base, span, threads, per_thread, 1);
    double best = r[0] > r[1] ? (r[0] > r[2] ? r[0] : r[2]) : (r[1] > r[2] ? r[1] : r[2]);
    double worst = r[0] < r[1] ? (r[0] < r[2] ? r[0] : r[2]) : (r[1] < r[2] ? r[1] : r[2]);
    double med = r[0] + r[1] + r[2] - best - worst;
    printf("  %-10s %2d threads: best %5.1f GB/s, median %5.1f GB/s\n", label, threads, best, med);
}

int main(int argc, char ** argv) {
    if (argc < 2) { printf("usage: ram-bench MODEL.gguf [threads] [GiB per pass]\n"); return 1; }
    int threads = argc > 2 ? atoi(argv[2]) : 8;
    double gib = argc > 3 ? atof(argv[3]) : 2.0;
    int per_thread = (int) (gib * (1ull << 30) / CHUNK / threads);
    size_t span = 3ull << 30;   // 3 GiB of each source, chunks picked at random inside it

    for (int huge = 1; huge >= 0; huge--) {
        uint8_t * m = mmap(NULL, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) { perror("mmap"); return 1; }
        madvise(m, span, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
        for (size_t i = 0; i < span; i += 4096) m[i] = (uint8_t) i;   // fault every page in
        bench(huge ? "anon-huge" : "anon-4k", m, span, threads, per_thread);
        munmap(m, span);
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    const uint8_t * f = mmap(NULL, span + (1ull << 30), PROT_READ, MAP_SHARED, fd, 0);
    if (f == MAP_FAILED) { perror("mmap file"); return 1; }
    bench("file-mmap", f + (1ull << 30), span, threads, per_thread);   // skip the first GiB (metadata, dense weights)
    return 0;
}
