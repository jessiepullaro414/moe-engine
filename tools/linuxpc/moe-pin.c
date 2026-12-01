// moe-pin: keeps the hot experts of a GGUF model locked in RAM while llama.cpp memory-maps the same file.
//
// A model larger than RAM can run memory-mapped from the NVMe, but Linux's page cache knows nothing about
// experts: reading a prompt touches nearly all of them and pushes the hot ones out. moe-pin maps the same
// file, takes a usage profile ("layer expert count" lines, hottest first or in any order), and mlock()s the
// byte ranges of the most used experts, every expert tensor of their layer, until the budget is spent. The
// pages are the page cache's own, so llama-server's mapping of the file finds them resident. Needs a memlock
// limit at least as large as the budget (ulimit -l).
//
//   gcc -O2 -o moe-pin moe-pin.c
//   ./moe-pin MODEL.gguf PROFILE.txt BUDGET_MIB      (runs until Ctrl+C / SIGTERM)
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { char name[128]; uint64_t off, size; uint64_t n_expert; int layer; } tensor;
typedef struct { int layer, expert; double count; } hot;

static const uint8_t * p;
static size_t pos, file_size;

static uint32_t u32(void) { uint32_t v; memcpy(&v, p + pos, 4); pos += 4; return v; }
static uint64_t u64(void) { uint64_t v; memcpy(&v, p + pos, 8); pos += 8; return v; }
static void str(char * out, size_t cap) {
    uint64_t n = u64();
    if (out) { size_t k = n < cap - 1 ? n : cap - 1; memcpy(out, p + pos, k); out[k] = 0; }
    pos += n;
}
static const int type_size[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
static void skip(uint32_t t) {
    if (t == 8) { str(NULL, 0); return; }
    if (t == 9) {
        uint32_t at = u32(); uint64_t n = u64();
        if (at != 8 && at != 9) { pos += (size_t) n * type_size[at]; return; }
        for (uint64_t i = 0; i < n; i++) skip(at);
        return;
    }
    pos += type_size[t];
}

static volatile sig_atomic_t stop;
static void on_signal(int s) { (void) s; stop = 1; }

static int by_count(const void * a, const void * b) {
    const hot * x = a, * y = b;
    return x->count < y->count ? 1 : x->count > y->count ? -1 : 0;
}
static int by_off(const void * a, const void * b) {
    const tensor * x = a, * y = b;
    return x->off < y->off ? -1 : x->off > y->off;
}

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s MODEL.gguf PROFILE.txt BUDGET_MIB\n", argv[0]); return 1; }
    const uint64_t budget = (uint64_t) atof(argv[3]) * 1024 * 1024;

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror(argv[1]); return 1; }
    struct stat st; fstat(fd, &st); file_size = st.st_size;
    p = mmap(NULL, file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); return 1; }

    // GGUF header: magic, version, tensor count, kv count; then the kvs, then the tensor infos
    if (memcmp(p, "GGUF", 4)) { fprintf(stderr, "not a GGUF file\n"); return 1; }
    pos = 4; u32();
    uint64_t n_tensors = u64(), n_kv = u64();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        char key[256]; str(key, sizeof key);
        uint32_t t = u32();
        if (!strcmp(key, "general.alignment") && t == 4) { alignment = u32(); continue; }
        skip(t);
    }
    tensor * ts = calloc(n_tensors, sizeof *ts);
    for (uint64_t i = 0; i < n_tensors; i++) {
        str(ts[i].name, sizeof ts[i].name);
        uint32_t nd = u32(); uint64_t last = 1;
        for (uint32_t d = 0; d < nd; d++) last = u64();
        u32();                      // type
        ts[i].off = u64();
        ts[i].n_expert = last;      // the experts are the last dimension of an _exps tensor
        ts[i].layer = -1;
        int l;
        if (strstr(ts[i].name, "_exps") && sscanf(ts[i].name, "blk.%d.", &l) == 1) ts[i].layer = l;
    }
    const uint64_t data = (pos + alignment - 1) / alignment * alignment;
    qsort(ts, n_tensors, sizeof *ts, by_off);
    for (uint64_t i = 0; i < n_tensors; i++) {
        ts[i].size = (i + 1 < n_tensors ? ts[i + 1].off : file_size - data) - ts[i].off;
    }

    // the profile, hottest first
    FILE * pf = fopen(argv[2], "r");
    if (!pf) { perror(argv[2]); return 1; }
    size_t n_hot = 0, cap = 4096; hot * hs = malloc(cap * sizeof *hs);
    double total_uses = 0;
    while (fscanf(pf, "%d %d %lf", &hs[n_hot].layer, &hs[n_hot].expert, &hs[n_hot].count) == 3) {
        total_uses += hs[n_hot].count;
        if (++n_hot == cap) hs = realloc(hs, (cap *= 2) * sizeof *hs);
    }
    fclose(pf);
    qsort(hs, n_hot, sizeof *hs, by_count);

    const long page = sysconf(_SC_PAGESIZE);
    uint64_t locked = 0; double covered = 0; size_t n_locked = 0; int failed = 0;
    for (size_t h = 0; h < n_hot && !failed; h++) {
        uint64_t need = 0;
        for (uint64_t i = 0; i < n_tensors; i++) {
            if (ts[i].layer == hs[h].layer) need += ts[i].size / ts[i].n_expert;
        }
        if (need == 0 || locked + need > budget) continue;
        for (uint64_t i = 0; i < n_tensors; i++) {
            if (ts[i].layer != hs[h].layer) continue;
            const uint64_t per = ts[i].size / ts[i].n_expert;
            uint64_t a = data + ts[i].off + (uint64_t) hs[h].expert * per;
            uint64_t b = a + per;
            a = a / page * page;
            const uint8_t * start = p + a;
            madvise((void *) start, b - a, MADV_WILLNEED);
            if (mlock(start, b - a) != 0) {
                fprintf(stderr, "mlock failed after %.2f GiB: %s (ulimit -l is %s KiB?)\n",
                        locked / 1073741824.0, strerror(errno), "the memlock limit");
                failed = 1;
                break;
            }
        }
        if (!failed) { locked += need; covered += hs[h].count; n_locked++; }
    }
    printf("moe-pin: locked %zu of %zu profiled experts, %.2f GiB, covering %.1f%% of the profiled uses\n",
           n_locked, n_hot, locked / 1073741824.0, total_uses > 0 ? 100.0 * covered / total_uses : 0.0);
    fflush(stdout);

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    while (!stop) pause();
    munlockall();
    return 0;
}
