// pcie-bench: host-to-GPU copy time for one expert-sized block (12.64 MiB by default),
// from pinned and from ordinary (pageable) memory, one at a time and several in flight.
//   pcie-bench [bytes] [reps]
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// Reads `n` uint4 from (possibly host-mapped) memory, as a kernel streaming expert weights would.
__global__ void read_all(const uint4 * p, size_t n, unsigned * out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678) *out = acc; // keep the loads
}

// one copy kernel like moe_cache_copy: 3 banks of one expert, read from host memory, written to VRAM
__global__ void copy3(const uint4 * a, const uint4 * b, const uint4 * c, uint4 * d, size_t n) {
    const uint4 * src = blockIdx.y == 0 ? a : blockIdx.y == 1 ? b : c;
    uint4 * dst = d + blockIdx.y*n;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// same, but each block copies one contiguous chunk, so it walks the host pages in order
__global__ void copy3_chunked(const uint4 * a, const uint4 * b, const uint4 * c, uint4 * d, size_t n) {
    const uint4 * src = blockIdx.y == 0 ? a : blockIdx.y == 1 ? b : c;
    uint4 * dst = d + blockIdx.y*n;
    const size_t per = (n + gridDim.x - 1) / gridDim.x;
    const size_t i0 = blockIdx.x * per, i1 = i0 + per < n ? i0 + per : n;
    for (size_t i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// pcie-bench big [GiB]: expert-sized reads at random offsets of one big pinned buffer (like -lm none model weights)
static int big(double gib) {
    const size_t total = (size_t) (gib * (1ull << 30)), part = 4406400, n = part / 16;
    char * host; CK(cudaMallocHost(&host, total));
    for (size_t i = 0; i < total; i += 4096) host[i] = (char) i;
    char * dev; CK(cudaMalloc(&dev, 3 * part));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    srand(1);
    auto off = [&]() { return ((size_t) rand() * 7919 % (total / part - 1)) * part; };
    for (int mode = 0; mode < 6; ++mode) {
        std::vector<double> ms;
        for (int r = 0; r < 60; ++r) {
            const size_t o0 = off(), o1 = off(), o2 = off();
            CK(cudaEventRecord(a, s));
            if (mode == 0) {
                CK(cudaMemcpyAsync(dev, host + o0, part, cudaMemcpyHostToDevice, s));
                CK(cudaMemcpyAsync(dev + part, host + o1, part, cudaMemcpyHostToDevice, s));
                CK(cudaMemcpyAsync(dev + 2 * part, host + o2, part, cudaMemcpyHostToDevice, s));
            } else if (mode <= 2) {
                copy3<<<dim3(mode == 1 ? 128 : 1024, 3), 256, 0, s>>>((const uint4 *) (host + o0), (const uint4 *) (host + o1), (const uint4 *) (host + o2), (uint4 *) dev, n);
            } else {
                const int blocks = mode == 3 ? 64 : mode == 4 ? 256 : 1024;
                copy3_chunked<<<dim3(blocks, 3), 256, 0, s>>>((const uint4 *) (host + o0), (const uint4 *) (host + o1), (const uint4 *) (host + o2), (uint4 *) dev, n);
            }
            CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
            float t; CK(cudaEventElapsedTime(&t, a, b)); ms.push_back(t);
        }
        const double m = median(ms);
        const char * name[] = { "copy engine (3 x cudaMemcpyAsync)", "copy kernel, 128 x 3 blocks", "copy kernel, 1024 x 3 blocks",
                                "chunked kernel, 64 x 3 blocks", "chunked kernel, 256 x 3 blocks", "chunked kernel, 1024 x 3 blocks" };
        printf("%.1f GiB pinned buffer, one expert (3 x %.2f MiB) at random offsets, %-34s %.3f ms = %.2f GB/s\n",
            gib, part / 1048576.0, name[mode], m, 3 * part / (m / 1000) / 1e9);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "big") == 0) {
        return big(argc > 2 ? atof(argv[2]) : 9.0);
    }
    const size_t bytes = argc > 1 ? strtoull(argv[1], 0, 10) : (size_t) (12.64 * 1024 * 1024);
    const int reps = argc > 2 ? atoi(argv[2]) : 50;
    const int N = 16; // distinct source blocks, so nothing is served from a cache
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("GPU %s, PCIe gen? link width n/a in WSL; block %.2f MiB, %d reps\n", p.name, bytes / 1048576.0, reps);

    char * dev; CK(cudaMalloc(&dev, bytes * N));
    std::vector<char *> pageable(N), pinned(N);
    for (int i = 0; i < N; i++) {
        pageable[i] = (char *) malloc(bytes); memset(pageable[i], i, bytes);
        CK(cudaMallocHost(&pinned[i], bytes)); memset(pinned[i], i, bytes);
    }
    cudaStream_t s[4]; for (auto & x : s) CK(cudaStreamCreate(&x));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));

    auto one = [&](std::vector<char *> & src, const char * label) {
        std::vector<double> ms;
        for (int r = 0; r < reps; r++) {
            const int i = r % N;
            CK(cudaEventRecord(a, s[0]));
            CK(cudaMemcpyAsync(dev + i * bytes, src[i], bytes, cudaMemcpyHostToDevice, s[0]));
            CK(cudaEventRecord(b, s[0]));
            CK(cudaEventSynchronize(b));
            float t; CK(cudaEventElapsedTime(&t, a, b)); ms.push_back(t);
        }
        const double m = median(ms);
        printf("%-28s median %.3f ms per block = %.2f GB/s\n", label, m, bytes / (m / 1000) / 1e9);
    };
    one(pageable, "pageable, one at a time");
    one(pinned,   "pinned, one at a time");

    // 4 blocks in flight on 4 streams (what a prefetcher would do)
    std::vector<double> ms;
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 4; k++) {
            const int i = (r * 4 + k) % N;
            CK(cudaMemcpyAsync(dev + i * bytes, pinned[i], bytes, cudaMemcpyHostToDevice, s[k]));
        }
        CK(cudaDeviceSynchronize());
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    const double m = median(ms);
    printf("%-28s median %.3f ms for 4 blocks = %.2f GB/s\n", "pinned, 4 streams", m, 4 * bytes / (m / 1000) / 1e9);

    // small copy latency
    ms.clear();
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(a, s[0]));
        CK(cudaMemcpyAsync(dev, pinned[0], 4096, cudaMemcpyHostToDevice, s[0]));
        CK(cudaEventRecord(b, s[0])); CK(cudaEventSynchronize(b));
        float t; CK(cudaEventElapsedTime(&t, a, b)); ms.push_back(t);
    }
    printf("%-28s median %.3f ms\n", "4 KiB copy latency", median(ms));

    // zero-copy: a kernel reads pinned host memory directly over PCIe (no copy into VRAM)
    unsigned * dout; CK(cudaMalloc(&dout, 4));
    for (int grid : { 128, 512, 2048 }) {
        ms.clear();
        for (int r = 0; r < reps; r++) {
            const int i = r % N;
            CK(cudaEventRecord(a, s[0]));
            read_all<<<grid, 256, 0, s[0]>>>((const uint4 *) pinned[i], bytes / 16, dout);
            CK(cudaEventRecord(b, s[0])); CK(cudaEventSynchronize(b));
            float t; CK(cudaEventElapsedTime(&t, a, b)); ms.push_back(t);
        }
        const double m = median(ms);
        printf("zero-copy kernel read, %4d blocks: median %.3f ms per block = %.2f GB/s\n", grid, m, bytes / (m / 1000) / 1e9);
    }
    ms.clear();
    for (int r = 0; r < reps; r++) {
        const int i = r % N;
        CK(cudaEventRecord(a, s[0]));
        read_all<<<512, 256, 0, s[0]>>>((const uint4 *) (dev + i * bytes), bytes / 16, dout);
        CK(cudaEventRecord(b, s[0])); CK(cudaEventSynchronize(b));
        float t; CK(cudaEventElapsedTime(&t, a, b)); ms.push_back(t);
    }
    printf("%-28s median %.3f ms per block (VRAM, for comparison)\n", "kernel read from VRAM", median(ms));
    return 0;
}
