// staged-bench: host-to-GPU upload of a memory-mapped file's pages (the page cache, as llama.cpp's
// op offload copies mmap'd expert weights), plain vs through a ring of pinned staging buffers.
//   staged-bench FILE [offset_GiB] [GiB]
// Warms the range first (reads it), then uploads it in 512 MiB pieces, 3 times per method.
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void copy_threads(char * dst, const char * src, size_t n, int threads) {
    if (threads <= 1) { memcpy(dst, src, n); return; }
    std::vector<std::thread> t;
    size_t part = (n / threads + 4095) & ~(size_t) 4095;
    for (int i = 0; i < threads; i++) {
        size_t o = i * part; if (o >= n) break;
        size_t l = std::min(part, n - o);
        t.emplace_back([=] { memcpy(dst + o, src + o, l); });
    }
    for (auto & x : t) x.join();
}

int main(int argc, char ** argv) {
    if (argc < 2) { printf("usage: staged-bench FILE [offset_GiB] [GiB]\n"); return 1; }
    const size_t GiB = 1ull << 30, piece = 512ull << 20;
    const size_t off = (size_t) (argc > 2 ? atof(argv[2]) * GiB : 1 * GiB);
    const size_t len = (size_t) (argc > 3 ? atof(argv[3]) * GiB : 2 * GiB);
    int fd = open(argv[1], O_RDONLY); if (fd < 0) { perror("open"); return 1; }
    char * map = (char *) mmap(nullptr, off + len, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    const char * src = map + off;
    volatile unsigned long sink = 0;
    for (size_t i = 0; i < len; i += 4096) sink += src[i];   // warm the page cache
    char * dev; CK(cudaMalloc(&dev, piece));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    printf("%.2f GiB of %s, warm, uploaded in 512 MiB pieces\n", len / (double) GiB, argv[1]);

    auto report = [&](const char * label, auto fn) {
        std::vector<double> r;
        for (int rep = 0; rep < 3; rep++) {
            double t0 = now();
            for (size_t o = 0; o < len; o += piece) fn(src + o, std::min(piece, len - o));
            CK(cudaStreamSynchronize(st));
            r.push_back(len / (now() - t0) / 1e9);
        }
        std::sort(r.begin(), r.end());
        printf("  %-44s %.2f GB/s (median of 3)\n", label, r[1]);
    };

    report("plain cudaMemcpyAsync from the mapping", [&](const char * s, size_t n) {
        CK(cudaMemcpyAsync(dev, s, n, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st));
    });

    for (size_t chunk_mib : {4, 16, 32}) {
        for (int depth : {2, 4}) {
            for (int threads : {1, 2}) {
                const size_t chunk = chunk_mib << 20;
                std::vector<char *> pin(depth); std::vector<cudaEvent_t> ev(depth);
                for (int k = 0; k < depth; k++) { CK(cudaMallocHost(&pin[k], chunk)); CK(cudaEventCreateWithFlags(&ev[k], cudaEventDisableTiming)); }
                std::vector<bool> used(depth, false);
                char label[96]; snprintf(label, sizeof label, "pinned ring %zu MiB x %d, memcpy %d thread%s", chunk_mib, depth, threads, threads > 1 ? "s" : "");
                int k = 0;
                report(label, [&](const char * s, size_t n) {
                    for (size_t o = 0; o < n; o += chunk) {
                        size_t l = std::min(chunk, n - o);
                        if (used[k]) CK(cudaEventSynchronize(ev[k]));
                        copy_threads(pin[k], s + o, l, threads);
                        CK(cudaMemcpyAsync(dev + o, pin[k], l, cudaMemcpyHostToDevice, st));
                        CK(cudaEventRecord(ev[k], st)); used[k] = true;
                        k = (k + 1) % depth;
                    }
                    CK(cudaStreamSynchronize(st));
                });
                for (int j = 0; j < depth; j++) { CK(cudaFreeHost(pin[j])); CK(cudaEventDestroy(ev[j])); }
            }
        }
    }
    (void) sink;
    return 0;
}
