// Runs the assembly kernels of kernels/*.S against the ones llama.cpp would use.
//   harness list
//   harness check [type]              bit for bit against the engine's kernel, on hard and random blocks and,
//                                     with MODEL=file.gguf, on real rows
//   harness bench [type]              one core, data in L1 and in L2: cycles, instructions, port 0 and 5 uops
//   harness multi [type]              one core: a row against 1 to 8 tokens, cycles per token
//   harness unpack [type]             one core: a block of weights into a tile of llama.cpp's, its C code against ours
//   harness token MODEL.gguf [-t 1,2,4,6,8] [-n tokens]
//                                     the expert products of generated tokens, from the real file, as ggml threads them
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>
#include "harness.h"

static vec_dot_t engine[NTYPES], generic[NTYPES];

static void load_engine(void) {
    const char * dir = getenv("BIN") ? getenv("BIN") : BIN_DIR;
    char path[1024];
    snprintf(path, sizeof path, "%s/libggml-base.so", dir); dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    snprintf(path, sizeof path, "%s/libggml-cpu.so", dir);
    void * h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "%s\n", dlerror()); exit(1); }
    void (*init)(void) = (void (*)(void)) dlsym(h, "ggml_cpu_init");
    if (init) init();
    for (int t = 0; t < NTYPES; t++) {
        char g[128];
        snprintf(g, sizeof g, "%s_generic", TYPES[t].symbol);
        engine[t]  = (vec_dot_t) dlsym(h, TYPES[t].symbol);
        generic[t] = (vec_dot_t) dlsym(h, g);
        if (!engine[t] || !generic[t]) { fprintf(stderr, "no %s in %s\n", TYPES[t].symbol, path); exit(1); }
    }
}

// llama.cpp's tile code, from libreftiles.so beside the harness (ref_tiles.cpp)
static size_t tile_size, tile_q, tile_scales, tile_d, tile_rows, tile_group;
static void (*ref_unpack)(int type, const void * x, size_t bx, int n_rows, int num_k, void * tile);
static void (*ref_correction)(int n_rows, int num_k, void * tile);
static void load_tiles(void) {
    char path[1024]; ssize_t n = readlink("/proc/self/exe", path, sizeof path - 32); path[n > 0 ? n : 0] = 0;
    char * end = strrchr(path, '/'); strcpy(end ? end + 1 : path, "libreftiles.so");
    void * h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "%s\n", dlerror()); exit(1); }
    size_t l[6]; ((void (*)(size_t *)) dlsym(h, "ref_layout"))(l);
    tile_size = l[0]; tile_q = l[1]; tile_scales = l[2]; tile_d = l[3]; tile_rows = l[4]; tile_group = l[5];
    ref_unpack = (void (*)(int, const void *, size_t, int, int, void *)) dlsym(h, "ref_unpack");
    ref_correction = (void (*)(int, int, void *)) dlsym(h, "ref_correction");
}
static void our_unpack(int t, const void * x, size_t bx, int n_rows, int num_k, uint8_t * tile) {
    unpack_tile(t, x, bx, n_rows, num_k, tile + tile_q, (int32_t *) (tile + tile_scales), (float *) (tile + tile_d));
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---- GGUF: just the tensor table ------------------------------------------------------------------------------
typedef struct { char name[96]; uint32_t type; uint64_t ne[4], off; const uint8_t * data; } tensor;
typedef struct { tensor * t; int n; const uint8_t * map; size_t size; } gguf;

static const uint8_t * rd(const uint8_t ** p, size_t n) { const uint8_t * q = *p; *p += n; return q; }
static uint32_t u32(const uint8_t ** p) { uint32_t v; memcpy(&v, rd(p, 4), 4); return v; }
static uint64_t u64(const uint8_t ** p) { uint64_t v; memcpy(&v, rd(p, 8), 8); return v; }
static void skip_value(const uint8_t ** p, uint32_t t) {
    static const int size[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { uint64_t n = u64(p); rd(p, n); }
    else if (t == 9) { uint32_t e = u32(p); uint64_t n = u64(p); while (n--) skip_value(p, e); }
    else if (t < 13) rd(p, size[t]);
    else { fprintf(stderr, "bad GGUF value type %u\n", t); exit(1); }
}
static gguf open_gguf(const char * path) {
    gguf g = { 0 };
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); exit(1); }
    g.size = st.st_size;
    g.map = mmap(NULL, g.size, PROT_READ, MAP_SHARED, fd, 0); close(fd);
    if (g.map == MAP_FAILED) { perror("mmap"); exit(1); }
    const uint8_t * p = g.map;
    if (memcmp(rd(&p, 4), "GGUF", 4)) { fprintf(stderr, "%s: not a GGUF\n", path); exit(1); }
    u32(&p); g.n = u64(&p); uint64_t nkv = u64(&p); uint32_t align = 32;
    while (nkv--) {
        uint64_t n = u64(&p); const uint8_t * k = rd(&p, n); uint32_t t = u32(&p);
        if (n == 17 && !memcmp(k, "general.alignment", 17)) { const uint8_t * q = p; align = u32(&q); }
        skip_value(&p, t);
    }
    g.t = calloc(g.n, sizeof(tensor));
    for (int i = 0; i < g.n; i++) {
        tensor * t = &g.t[i]; uint64_t n = u64(&p); const uint8_t * s = rd(&p, n);
        memcpy(t->name, s, n < 95 ? n : 95);
        uint32_t nd = u32(&p);
        for (uint32_t d = 0; d < 4; d++) t->ne[d] = d < nd ? u64(&p) : 1;
        t->type = u32(&p); t->off = u64(&p);
    }
    size_t base = ((size_t) (p - g.map) + align - 1) / align * align;
    for (int i = 0; i < g.n; i++) g.t[i].data = g.map + base + g.t[i].off;
    return g;
}

// ---- test data ------------------------------------------------------------------------------------------------
static void random_y(q8k * y, int nb, int extreme) {
    for (int b = 0; b < nb; b++) {
        y[b].d = (float) ((double) (int64_t) rnd() / 9.2e18 * 0.1);
        for (int i = 0; i < QK; i++) y[b].qs[i] = extreme ? (rnd() & 1 ? 127 : -127) : (int) (rnd() % 255) - 127;
        for (int i = 0; i < QK / 16; i++) { int s = 0; for (int j = 0; j < 16; j++) s += y[b].qs[16 * i + j]; y[b].bsums[i] = s; }
    }
}
static void random_x(uint8_t * x, int t, int nb) {
    for (int i = 0; i < nb * TYPES[t].block; i++) x[i] = rnd() >> 32;
    for (int b = 0; b < nb; b++) {   // a finite half in +-[2^-10, 1), as real block scales are
        uint16_t d = (rnd() & 0x8000) | ((5 + rnd() % 10) << 10) | (rnd() & 0x3ff);
        memcpy(x + b * TYPES[t].block, &d, 2);
    }
}
// n bytes that end right at an unmapped page, so that any read past a block faults
static uint8_t * guarded(size_t n) {
    size_t pg = 4096, len = (n + pg - 1) / pg * pg;
    uint8_t * m = mmap(NULL, len + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect(m + len, pg, PROT_NONE);
    return m + len - n;
}

static int same(vec_dot_t f, int t, int n, const void * x, const void * y, long * bad, const char * what) {
    float a = 0, b = 0;
    engine[t](n, &a, 0, x, 0, y, 0, 1);
    f(n, &b, 0, x, 0, y, 0, 1);
    if (!memcmp(&a, &b, 4)) return 1;
    if ((*bad)++ < 5) printf("    DIFFERS (%s, n %d): engine %.9g  ours %.9g\n", what, n, a, b);
    return 0;
}

static const double FULL[NTYPES] = { 62 * 31 * 0.25, 15 * 31, 127 * 32 };   // largest |weight| of each type
static int check(const char * only, const char * model) {
    int failed = 0;
    gguf g = { 0 };
    if (model) g = open_gguf(model);
    for (int k = 0; k < NKERNELS; k++) {
        if (only && strcmp(only, KERNELS[k].type)) continue;
        int t = 0; while (t < NTYPES && strcmp(TYPES[t].name, KERNELS[k].type)) t++;
        if (t == NTYPES) { printf("%s: unknown type, add it to TYPES\n", KERNELS[k].type); failed++; continue; }
        vec_dot_t f = KERNELS[k].fn;
        const int sz = TYPES[t].block; long bad = 0, n = 0, real = 0; double worst = 0;
        // every value of every byte of a block, against activations at both extremes
        uint8_t * x = guarded(sz * 8); q8k * y = (q8k *) guarded(sizeof(q8k) * 8);
        for (int pos = 2; pos < sz; pos++) for (int v = 0; v < 256; v++) {
            random_x(x + 7 * sz, t, 1); x[7 * sz + pos] = v;
            random_y(y + 7, 1, v & 1);
            same(f, t, QK, x + 7 * sz, y + 7, &bad, "one byte swept"); n++;
        }
        // rows of one to eight blocks, ending at an unmapped page
        for (int i = 0; i < 200000; i++) {
            int nb = 1 + rnd() % 8; uint8_t * xx = x + (8 - nb) * sz; q8k * yy = y + 8 - nb;
            random_x(xx, t, nb); random_y(yy, nb, i % 4 == 0);
            same(f, t, nb * QK, xx, yy, &bad, "random"); n++;
            if (i < 2000) {   // and both against ggml's plain C, which sums in another order
                float a, b; double scale = 0;
                f(nb * QK, &a, 0, xx, 0, yy, 0, 1); generic[t](nb * QK, &b, 0, xx, 0, yy, 0, 1);
                for (int j = 0; j < nb; j++) scale += fabs(yy[j].d) * QK * 127 * FULL[t];   // full scale, for a block scale of 1
                double e = fabs((double) a - b) / scale; if (e > worst) worst = e;
            }
        }
        for (int i = 0; i < g.n; i++) {
            const tensor * T = &g.t[i];
            if (T->type != (uint32_t) TYPES[t].ggml_type || T->ne[0] % QK || T->ne[0] > 8 * QK) continue;
            size_t row = T->ne[0] / QK * sz, rows = T->ne[1] * T->ne[2];
            for (int r = 0; r < 2000; r++) {
                random_y(y, T->ne[0] / QK, 0);
                same(f, t, T->ne[0], T->data + rnd() % rows * row, y, &bad, T->name); real++;
            }
        }
        printf("%-8s %-8s %s  %ld synthetic and %ld real rows, %ld differ; off plain C by %.0e of full scale\n",
               KERNELS[k].type, KERNELS[k].variant, bad ? "FAIL" : "ok  ", n, real, bad, worst);
        failed += bad != 0 || worst > 1e-6;
    }
    // the several-token kernels: every output against the engine's kernel for that token alone
    for (int t = 0; t < NTYPES; t++) {
        if (only && strcmp(only, TYPES[t].name)) continue;
        const int sz = TYPES[t].block; long bad = 0, n = 0, real = 0;
        uint8_t * x = guarded(sz * 8); q8k * y[MULTI_MAX];
        for (int j = 0; j < MULTI_MAX; j++) y[j] = (q8k *) guarded(sizeof(q8k) * 8);
        for (int N = 2; N <= MULTI_MAX; N++) {
            for (int i = 0; i < 60000; i++) {
                int nb = 1 + rnd() % 8; uint8_t * xx = x + (8 - nb) * sz; const q8k * yy[MULTI_MAX]; float out[MULTI_MAX + 1];
                random_x(xx, t, nb); if (i % 8 == 0) memset(xx + 2, i & 8 ? 0xff : 0, sz - 2);     // largest indexes and scales, or none
                for (int j = 0; j < N; j++) { q8k * q = y[j] + 8 - nb; random_y(q, nb, (i + j) % 4 == 0); yy[j] = q; }
                out[N] = 1234.5f; MULTIS[t][N](nb, xx, yy, out); n += N;
                if (out[N] != 1234.5f) { printf("    %s x%d writes past its output\n", TYPES[t].name, N); bad++; }
                for (int j = 0; j < N; j++) { float a; engine[t](nb * QK, &a, 0, xx, 0, yy[j], 0, 1);
                    if (memcmp(&a, &out[j], 4) && bad++ < 5) printf("    DIFFERS (%s x%d, token %d, %d blocks): engine %.9g  ours %.9g\n", TYPES[t].name, N, j, nb, a, out[j]); }
            }
            for (int i = 0; i < g.n; i++) {
                const tensor * T = &g.t[i];
                if (T->type != (uint32_t) TYPES[t].ggml_type || T->ne[0] % QK || T->ne[0] > 8 * QK) continue;
                const int nb = T->ne[0] / QK; size_t row = nb * sz, rows = T->ne[1] * T->ne[2];
                for (int r = 0; r < 300; r++) {
                    const uint8_t * xx = T->data + rnd() % rows * row; const q8k * yy[MULTI_MAX]; float out[MULTI_MAX];
                    for (int j = 0; j < N; j++) { random_y(y[j] + 8 - nb, nb, 0); yy[j] = y[j] + 8 - nb; }
                    MULTIS[t][N](nb, xx, yy, out); real += N;
                    for (int j = 0; j < N; j++) { float a; engine[t](T->ne[0], &a, 0, xx, 0, yy[j], 0, 1);
                        if (memcmp(&a, &out[j], 4) && bad++ < 5) printf("    DIFFERS (%s x%d, token %d)\n", T->name, N, j); }
                }
            }
        }
        printf("%-8s x2 to x8 %s  %ld synthetic and %ld real products, %ld differ\n", TYPES[t].name, bad ? "FAIL" : "ok  ", n, real, bad);
        failed += bad != 0;
    }
    // the unpacking for the tiles: the whole tile against llama.cpp's, also the parts neither should touch
    load_tiles();
    uint8_t * ta = aligned_alloc(64, tile_size), * tb = aligned_alloc(64, tile_size);
    for (int t = 0; t < NTYPES; t++) {
        if (only && strcmp(only, TYPES[t].name)) continue;
        const int sz = TYPES[t].block; long bad = 0, n = 0, real = 0;
        enum { SPAN = 24 };                                  // rows are up to 24 blocks apart
        uint8_t * x = guarded((size_t) sz * SPAN * 64);      // the last row's last block ends at an unmapped page
        memset(ta, 0xa5, tile_size); memset(tb, 0xa5, tile_size);
        #define TILE(x_, bx_, rows_, k_, what) do { \
            const uint8_t * from = (x_); \
            ref_unpack(TYPES[t].ggml_type, from, bx_, rows_, k_, ta); our_unpack(t, from, bx_, rows_, k_, tb); \
            if (memcmp(ta, tb, tile_size)) { if (bad++ < 5) printf("    DIFFERS (%s, %s, %d rows x %d blocks)\n", TYPES[t].name, what, rows_, k_); memcpy(tb, ta, tile_size); } } while (0)
        for (int pos = 2; pos < sz; pos++) for (int v = 0; v < 256; v++) {
            uint8_t * xx = x + (size_t) sz * (SPAN * 64 - 1);
            random_x(xx, t, 1); xx[pos] = v; TILE(xx, sz, 1, 1, "one byte swept"); n++;
        }
        for (int i = 0; i < 20000; i++) {
            int k = i % 3 ? 1 : 1 + rnd() % 15, rows = 1 + rnd() % (k > 1 ? 16 : 64), apart = k + rnd() % (SPAN + 1 - k);
            uint8_t * xx = x + (size_t) sz * (SPAN * 64 - ((rows - 1) * apart + k));
            random_x(xx, t, (rows - 1) * apart + k); if (i % 64 == 0) memset(xx + 2, i & 64 ? 0xff : 0, sz - 2);
            TILE(xx, (size_t) apart * sz, rows, k, "random"); n += rows * k;
        }
        for (int i = 0; i < g.n; i++) {
            const tensor * T = &g.t[i];
            if (T->type != (uint32_t) TYPES[t].ggml_type || T->ne[0] % QK) continue;
            const int nb = T->ne[0] / QK; size_t row = (size_t) nb * sz, rows = T->ne[1] * T->ne[2];
            for (int r = 0; r < 60; r++) {
                int k = r % 2 ? 1 : nb < 15 ? nb : 15, nr = k > 1 ? 16 : 64; if ((size_t) nr > rows) continue;
                TILE(T->data + rnd() % (rows - nr + 1) * row + (k == 1 ? rnd() % nb * sz : 0), row, nr, k, T->name); real += nr * k;
            }
        }
        printf("%-8s tiles    %s  %ld synthetic and %ld real blocks, %ld tiles differ\n", TYPES[t].name, bad ? "FAIL" : "ok  ", n, real, bad);
        failed += bad != 0;
    }
    return failed;
}

// ---- single core ----------------------------------------------------------------------------------------------
enum { NEV = 4 };
static int ev_fd[NEV] = { -1, -1, -1, -1 };
static void counters_open(void) {
    static const struct { uint32_t type; uint64_t config; } ev[NEV] = {
        { PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES }, { PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS },
        { PERF_TYPE_RAW, 0x01a1 }, { PERF_TYPE_RAW, 0x20a1 },   // UOPS_DISPATCHED.PORT_0, .PORT_5 (Ice Lake, Tiger Lake)
    };
    for (int i = 0; i < NEV; i++) {
        struct perf_event_attr a = { .type = ev[i].type, .size = sizeof a, .config = ev[i].config, .disabled = i == 0, .exclude_kernel = 1, .exclude_hv = 1 };
        ev_fd[i] = syscall(SYS_perf_event_open, &a, 0, -1, ev_fd[0], 0);
        if (ev_fd[i] < 0) { perror("perf_event_open"); exit(1); }
    }
}
static void measure(vec_dot_t f, int t, int n, const uint8_t * x, int rows, const q8k * y, int reps, double out[NEV], double * secs) {
    size_t row = (size_t) n / QK * TYPES[t].block; float s; volatile float sink;
    for (int r = 0; r < rows; r++) { f(n, &s, 0, x + r * row, 0, y, 0, 1); sink = s; }
    ioctl(ev_fd[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP); ioctl(ev_fd[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
    double t0 = now();
    for (int i = 0; i < reps; i++) for (int r = 0; r < rows; r++) { f(n, &s, 0, x + r * row, 0, y, 0, 1); sink = s; }
    *secs = now() - t0; (void) sink;
    ioctl(ev_fd[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
    for (int i = 0; i < NEV; i++) { uint64_t v = 0; if (read(ev_fd[i], &v, 8) != 8) v = 0; out[i] = (double) v / reps / rows / (n / QK); }
}
static void bench(const char * only) {
    cpu_set_t c; CPU_ZERO(&c); CPU_SET(2, &c); sched_setaffinity(0, sizeof c, &c);
    counters_open();
    const int n = 2048;
    printf("rows of %d weights, per 256-weight block (medians of 9)\n%-8s %-8s %-4s %8s %8s %8s %8s %8s\n", n, "", "", "data", "cycles", "instr", "port 0", "port 5", "GB/s");
    for (int t = 0; t < NTYPES; t++) {
        if (only && strcmp(only, TYPES[t].name)) continue;
        uint8_t * x = aligned_alloc(4096, 1 << 20); q8k * y = aligned_alloc(64, 8 * sizeof(q8k) + 64);
        random_x(x, t, (1 << 20) / TYPES[t].block); random_y(y, 8, 0);
        for (int big = 0; big < 2; big++) for (int k = -1; k < NKERNELS; k++) {
            if (k >= 0 && strcmp(KERNELS[k].type, TYPES[t].name)) continue;
            vec_dot_t f = k < 0 ? engine[t] : KERNELS[k].fn;
            int rows = big ? 512 : 16; double m[9][NEV + 1];      // 512 rows = one expert's gate or up matrix
            for (int i = 0; i < 9; i++) { double s; measure(f, t, n, x, rows, y, big ? 40 : 1280, m[i], &s); m[i][NEV] = rows * (big ? 40. : 1280.) * 8 * TYPES[t].block / s / 1e9; }
            double med[NEV + 1];
            for (int e = 0; e <= NEV; e++) { double v[9]; for (int i = 0; i < 9; i++) v[i] = m[i][e];
                for (int i = 1; i < 9; i++) for (int j = i; j && v[j] < v[j - 1]; j--) { double q = v[j]; v[j] = v[j - 1]; v[j - 1] = q; }
                med[e] = v[4]; }
            printf("%-8s %-8s %-4s %8.1f %8.1f %8.1f %8.1f %8.1f\n", TYPES[t].name, k < 0 ? "engine" : KERNELS[k].variant, big ? "L2" : "L1", med[0], med[1], med[2], med[3], med[4]);
        }
        free(x); free(y);
    }
}

static void bench_multi(const char * only) {
    cpu_set_t c; CPU_ZERO(&c); CPU_SET(2, &c); sched_setaffinity(0, sizeof c, &c);
    counters_open();
    enum { NB = 8, ROWS = 16 };
    printf("16 rows of 2048 weights in L1 against N tokens, per 256-weight block and token (medians of 9)\n%-8s %-7s %8s %8s %8s %8s\n", "", "tokens", "cycles", "instr", "port 0", "port 5");
    for (int t = 0; t < NTYPES; t++) {
        if (only && strcmp(only, TYPES[t].name)) continue;
        const int row = NB * TYPES[t].block;
        uint8_t * x = aligned_alloc(4096, 1 << 20); q8k * y = aligned_alloc(64, MULTI_MAX * NB * sizeof(q8k) + 64);
        random_x(x, t, NB * ROWS); random_y(y, MULTI_MAX * NB, 0);
        vec_dot_t one = NULL;
        for (int k = 0; k < NKERNELS; k++) if (!strcmp(KERNELS[k].type, TYPES[t].name) && !strcmp(KERNELS[k].variant, "vbmi")) one = KERNELS[k].fn;
        for (int N = 1; N <= MULTI_MAX; N++) {
            const q8k * yy[MULTI_MAX]; float out[MULTI_MAX]; volatile float sink; double m[9][NEV];
            for (int j = 0; j < N; j++) yy[j] = y + j * NB;
            for (int i = 0; i < 9; i++) {
                for (int rep = -20; rep < 1000; rep++) {
                    if (!rep) { ioctl(ev_fd[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP); ioctl(ev_fd[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP); }
                    for (int r = 0; r < ROWS; r++) { if (N == 1) one(NB * QK, out, 0, x + r * row, 0, y, 0, 1); else MULTIS[t][N](NB, x + r * row, yy, out); sink = out[0]; }
                }
                ioctl(ev_fd[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP); (void) sink;
                for (int e = 0; e < NEV; e++) { uint64_t v = 0; if (read(ev_fd[e], &v, 8) != 8) v = 0; m[i][e] = (double) v / 1000 / ROWS / NB / N; }
            }
            double med[NEV];
            for (int e = 0; e < NEV; e++) { double v[9]; for (int i = 0; i < 9; i++) v[i] = m[i][e];
                for (int i = 1; i < 9; i++) for (int j = i; j && v[j] < v[j - 1]; j--) { double q = v[j]; v[j] = v[j - 1]; v[j - 1] = q; }
                med[e] = v[4]; }
            printf("%-8s %-7d %8.1f %8.1f %8.1f %8.1f\n", TYPES[t].name, N, med[0], med[1], med[2], med[3]);
        }
        free(x); free(y);
    }
}

static void bench_unpack(const char * only) {
    cpu_set_t c; CPU_ZERO(&c); CPU_SET(2, &c); sched_setaffinity(0, sizeof c, &c);
    counters_open(); load_tiles();
    enum { NB = 8 };
    printf("one block of 256 weights into a tile; rows of 2048 weights, the data in L2 (medians of 9)\n%-8s %-10s %-22s %8s %8s %8s %8s\n", "", "tile", "", "cycles", "instr", "port 0", "port 5");
    uint8_t * tile = aligned_alloc(64, tile_size); memset(tile, 0, tile_size);
    for (int t = 0; t < NTYPES; t++) {
        if (only && strcmp(only, TYPES[t].name)) continue;
        const size_t row = (size_t) NB * TYPES[t].block;
        uint8_t * x = aligned_alloc(4096, 1 << 20); random_x(x, t, NB * 512);
        for (int narrow = 0; narrow < 2; narrow++) for (int arm = 0; arm < 3; arm++) {
            if (arm == 1 && t == 2) continue;            // IQ4_XS has no correction
            const int k = narrow ? 2 : 1, nr = narrow ? 16 : 64; double m[9][NEV];
            for (int i = 0; i < 9; i++) {
                for (int rep = -2; rep < 60; rep++) {
                    if (!rep) { ioctl(ev_fd[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP); ioctl(ev_fd[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP); }
                    for (int b = 0; b < NB; b += k) for (int r = 0; r < 512; r += nr) {   // as the server does: a column of blocks at a time
                        const uint8_t * xx = x + r * row + b * TYPES[t].block;
                        if (arm == 0) ref_unpack(TYPES[t].ggml_type, xx, row, nr, k, tile);
                        else if (arm == 1) ref_correction(nr, k, tile);
                        else our_unpack(t, xx, row, nr, k, tile);
                    }
                }
                ioctl(ev_fd[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
                for (int e = 0; e < NEV; e++) { uint64_t v = 0; if (read(ev_fd[e], &v, 8) != 8) v = 0; m[i][e] = (double) v / 60 / 512 / NB; }
            }
            double med[NEV];
            for (int e = 0; e < NEV; e++) { double v[9]; for (int i = 0; i < 9; i++) v[i] = m[i][e];
                for (int i = 1; i < 9; i++) for (int j = i; j && v[j] < v[j - 1]; j--) { double q = v[j]; v[j] = v[j - 1]; v[j - 1] = q; }
                med[e] = v[4]; }
            static const char * name[3] = { "llama.cpp's C", "  + its correction", "ours" };
            printf("%-8s %-10s %-22s %8.1f %8.1f %8.1f %8.1f\n", TYPES[t].name, narrow ? "16 x 2" : "64 x 1", name[arm], med[0], med[1], med[2], med[3]);
        }
        free(x);
    }
}

// ---- the expert products of a token ---------------------------------------------------------------------------
enum { MAXT = 64, USED = 8, HOT = 64 };   // 8 experts a token, drawn from 64 per layer so that they stay in the page cache
typedef struct { const tensor * t; int type; } op;
static op ops[512]; static int nops;
static struct { vec_dot_t f[NTYPES]; int nth, tokens; uint64_t seed; atomic_int at; atomic_int stop; double ms[512]; } job;
static _Alignas(64) atomic_int bar_n; static _Alignas(64) atomic_int bar_pass;
static q8k act[8]; static float * outbuf;
static _Alignas(64) int pick[512][64][USED];

static void barrier(void) {          // spins, as ggml's OpenMP barrier does while it generates
    int pass = atomic_load_explicit(&bar_pass, memory_order_relaxed);
    if (atomic_fetch_add(&bar_n, 1) == job.nth - 1) { atomic_store(&bar_n, 0); atomic_fetch_add(&bar_pass, 1); }
    else while (atomic_load_explicit(&bar_pass, memory_order_acquire) == pass) _mm_pause();
}
static void * worker(void * arg) {
    int ith = (int) (intptr_t) arg;
    cpu_set_t c; CPU_ZERO(&c); CPU_SET(ith, &c); sched_setaffinity(0, sizeof c, &c);   // cores first, then their siblings
    for (int tok = 0; tok < job.tokens; tok++) {
        barrier();
        double t0 = now();
        for (int o = 0; o < nops; o++) {
            const tensor * T = ops[o].t; const int ty = ops[o].type;
            const size_t row = T->ne[0] / QK * TYPES[ty].block; const int nr = T->ne[1], dr = (nr + job.nth - 1) / job.nth;
            for (int e = 0; e < USED; e++) {
                const uint8_t * x = T->data + (size_t) pick[tok][o / 3][e] * nr * row;
                float * d = outbuf + e * 2048;
                for (int r = dr * ith; r < dr * (ith + 1) && r < nr; r++) job.f[ty](T->ne[0], d + r, 0, x + r * row, 0, act, 0, 1);
            }
            barrier();
        }
        if (ith == 0) job.ms[tok] = (now() - t0) * 1e3;
    }
    return NULL;
}
static double run_tokens(int nth, int tokens) {
    pthread_t th[MAXT];
    job.nth = nth; job.tokens = tokens;
    for (intptr_t i = 0; i < nth; i++) pthread_create(&th[i], NULL, worker, (void *) i);
    for (int i = 0; i < nth; i++) pthread_join(th[i], NULL);
    for (int i = 1; i < tokens; i++) for (int j = i; j && job.ms[j] < job.ms[j - 1]; j--) { double q = job.ms[j]; job.ms[j] = job.ms[j - 1]; job.ms[j - 1] = q; }
    return job.ms[tokens / 2];
}
static void token(const char * path, const char * threads, int tokens) {
    gguf g = open_gguf(path); double bytes = 0;
    static const char * part[3] = { "gate", "up", "down" };
    for (int l = 0; l < 160; l++) {
        op o[3]; int ok = 1;
        for (int p = 0; p < 3; p++) {
            char nm[96]; snprintf(nm, sizeof nm, "blk.%d.ffn_%s_exps.weight", l, part[p]); o[p].t = NULL; o[p].type = -1;
            for (int i = 0; i < g.n; i++) if (!strcmp(g.t[i].name, nm)) o[p].t = &g.t[i];
            for (int t = 0; o[p].t && t < NTYPES; t++) if ((uint32_t) TYPES[t].ggml_type == o[p].t->type) o[p].type = t;
            ok &= o[p].type >= 0;
        }
        if (!ok) continue;
        for (int p = 0; p < 3; p++) { ops[nops++] = o[p]; bytes += (double) USED * o[p].t->ne[1] * (o[p].t->ne[0] / QK) * TYPES[o[p].type].block; }
    }
    if (!nops) { printf("no layer whose experts are all of known types\n"); return; }
    if (tokens > 60) tokens = 60;
    const int nl = nops / 3, ne = ops[0].t->ne[2];
    for (int l = 0; l < nl; l++) {
        int hot[HOT]; for (int i = 0; i < HOT; i++) hot[i] = (int) (((uint64_t) i * ne + rnd() % ne) / HOT) % ne;
        for (int k = 0; k < tokens; k++) for (int e = 0; e < USED; e++) pick[k][l][e] = hot[(e * (HOT / USED) + rnd() % (HOT / USED)) % HOT];
    }
    outbuf = aligned_alloc(64, USED * 2048 * 4); random_y(act, 8, 0);
    printf("%d layers, %d experts each, %.0f MB a token, %d tokens; median ms a token (GB/s)\n", nl, USED, bytes / 1e6, tokens);
    for (int t = 0; t < NTYPES; t++) job.f[t] = engine[t];
    run_tokens(8, tokens);   // reads everything in
    printf("%-8s %22s %22s %8s\n", "threads", "engine", "ours (vbmi)", "");
    char * list = strdup(threads);
    for (char * s = strtok(list, ","); s; s = strtok(NULL, ",")) {
        int nth = atoi(s); double best[2][5];
        for (int rep = 0; rep < 5; rep++) for (int arm = 0; arm < 2; arm++) {
            int a = (rep & 1) ^ arm;   // A B, B A, ... so that drift hits both
            for (int t = 0; t < NTYPES; t++) {
                job.f[t] = engine[t];
                for (int k = 0; a && k < NKERNELS; k++) if (!strcmp(KERNELS[k].type, TYPES[t].name) && !strcmp(KERNELS[k].variant, "vbmi")) job.f[t] = KERNELS[k].fn;
            }
            best[a][rep] = run_tokens(nth, tokens);
        }
        double m[2];
        for (int a = 0; a < 2; a++) { for (int i = 1; i < 5; i++) for (int j = i; j && best[a][j] < best[a][j - 1]; j--) { double q = best[a][j]; best[a][j] = best[a][j - 1]; best[a][j - 1] = q; } m[a] = best[a][2]; }
        printf("%-8d %14.2f (%4.1f) %14.2f (%4.1f) %7.2fx   ranges %.2f-%.2f, %.2f-%.2f\n", nth, m[0], bytes / m[0] / 1e6, m[1], bytes / m[1] / 1e6, m[0] / m[1], best[0][0], best[0][4], best[1][0], best[1][4]);
        fflush(stdout);
    }
}

int main(int argc, char ** argv) {
    const char * cmd = argc > 1 ? argv[1] : "list", * arg = argc > 2 ? argv[2] : NULL;
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (!strcmp(cmd, "list")) { for (int k = 0; k < NKERNELS; k++) printf("%s %s\n", KERNELS[k].type, KERNELS[k].variant); return 0; }
    if (!cpu_ok()) { fprintf(stderr, "this CPU lacks AVX-512 VBMI, VNNI or GFNI\n"); return 1; }
    load_engine();
    if (!strcmp(cmd, "check")) return check(arg, getenv("MODEL")) != 0;
    if (!strcmp(cmd, "bench")) { bench(arg); return 0; }
    if (!strcmp(cmd, "multi")) { bench_multi(arg); return 0; }
    if (!strcmp(cmd, "unpack")) { bench_unpack(arg); return 0; }
    if (!strcmp(cmd, "token") && arg) {
        const char * th = "1,2,4,6,8"; int n = 40;
        for (int i = 3; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "-t")) th = argv[i + 1]; if (!strcmp(argv[i], "-n")) n = atoi(argv[i + 1]); }
        token(arg, th, n); return 0;
    }
    fprintf(stderr, "harness list | check [type] | bench [type] | multi [type] | unpack [type] | token MODEL.gguf [-t 1,2,4,6,8] [-n tokens]\n");
    return 2;
}
