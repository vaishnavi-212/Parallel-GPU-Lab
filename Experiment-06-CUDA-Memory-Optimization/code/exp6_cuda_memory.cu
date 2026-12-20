#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kTransposeTile = 32;
constexpr int kMatmulTile = 16;
constexpr int kTransposeRepeats = 20;
constexpr int kMatmulRepeats = 5;

void checkCuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 " CUDA error in " + expression + ": " + cudaGetErrorString(status));
    }
}
#define CUDA_CHECK(call) checkCuda((call), #call, __FILE__, __LINE__)

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : ptr_(nullptr) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)));
    }
    ~DeviceBuffer() { if (ptr_) cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
private:
    T* ptr_;
};

class PinnedFloats {
public:
    explicit PinnedFloats(std::size_t count) : ptr_(nullptr) {
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&ptr_), count * sizeof(float)));
    }
    ~PinnedFloats() { if (ptr_) cudaFreeHost(ptr_); }
    PinnedFloats(const PinnedFloats&) = delete;
    PinnedFloats& operator=(const PinnedFloats&) = delete;
    float* get() { return ptr_; }
private:
    float* ptr_;
};

class Event {
public:
    Event() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~Event() { if (event_) cudaEventDestroy(event_); }
    cudaEvent_t get() const { return event_; }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
private:
    cudaEvent_t event_{};
};

__global__ void transposeUncoalesced(const float* input, float* output, int n) {
    const int x = blockIdx.x * kTransposeTile + threadIdx.x;
    const int y = blockIdx.y * kTransposeTile + threadIdx.y;
    if (x < n && y < n) output[x * n + y] = input[y * n + x];
}

__global__ void transposeCoalesced(const float* input, float* output, int n) {
    __shared__ float tile[kTransposeTile][kTransposeTile + 1];
    const int x = blockIdx.x * kTransposeTile + threadIdx.x;
    const int y = blockIdx.y * kTransposeTile + threadIdx.y;
    if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = input[y * n + x];
    __syncthreads();
    const int outX = blockIdx.y * kTransposeTile + threadIdx.x;
    const int outY = blockIdx.x * kTransposeTile + threadIdx.y;
    if (outX < n && outY < n) output[outY * n + outX] = tile[threadIdx.x][threadIdx.y];
}

__global__ void matmulNaive(const float* a, const float* b, float* c, int n) {
    const int row = blockIdx.y * kMatmulTile + threadIdx.y;
    const int col = blockIdx.x * kMatmulTile + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) sum += a[row * n + k] * b[k * n + col];
        c[row * n + col] = sum;
    }
}

template <typename Launch>
float timeTranspose(Launch launch, dim3 grid, dim3 block,
                    const float* input, float* output, int n) {
    launch(grid, block, input, output, n); // warm-up launch
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    Event start, stop;
    CUDA_CHECK(cudaEventRecord(start.get()));
    for (int r = 0; r < kTransposeRepeats; ++r) launch(grid, block, input, output, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));
    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, start.get(), stop.get()));
    return elapsedMs / kTransposeRepeats;
}

float timeMatmul(const float* a, const float* b, float* c, int n, dim3 grid, dim3 block) {
    matmulNaive<<<grid, block>>>(a, b, c, n); // warm-up launch
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    Event start, stop;
    CUDA_CHECK(cudaEventRecord(start.get()));
    for (int r = 0; r < kMatmulRepeats; ++r) matmulNaive<<<grid, block>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));
    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, start.get(), stop.get()));
    return elapsedMs / kMatmulRepeats;
}

float timeCopy(const float* host, float* device, std::size_t bytes, cudaMemcpyKind direction) {
    Event start, stop;
    CUDA_CHECK(cudaEventRecord(start.get()));
    CUDA_CHECK(cudaMemcpyAsync(device, host, bytes, direction));
    CUDA_CHECK(cudaEventRecord(stop.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));
    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, start.get(), stop.get()));
    return elapsedMs;
}

bool checkTranspose(const float* input, const float* output, int n, double& maxError) {
    maxError = 0.0;
    bool correct = true;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const double error = std::fabs(static_cast<double>(output[c * n + r]) - input[r * n + c]);
            maxError = std::max(maxError, error);
            if (error != 0.0) correct = false;
        }
    }
    return correct;
}

bool checkMatmulCpuReference(const float* a, const float* b, const float* c, int n,
                             double& maxAbsError, int& checked) {
    // Deterministic spread of samples, matching the manual's sampled CPU reference check.
    maxAbsError = 0.0;
    checked = 0;
    for (int t = 0; t < 20; ++t) {
        const int row = static_cast<int>((static_cast<long long>(t) * 7919 + 17) % n);
        const int col = static_cast<int>((static_cast<long long>(t) * 3571 + 29) % n);
        double reference = 0.0;
        for (int k = 0; k < n; ++k)
            reference += static_cast<double>(a[row * n + k]) * b[k * n + col];
        const double error = std::fabs(reference - c[row * n + col]);
        maxAbsError = std::max(maxAbsError, error);
        ++checked;
        if (error > 1.0e-3 * std::fabs(reference) + 1.0e-3) return false;
    }
    return true;
}

std::size_t checkedElementCount(int n) {
    if (n <= 0) throw std::invalid_argument("matrix dimensions must be positive");
    const std::size_t side = static_cast<std::size_t>(n);
    if (side > std::numeric_limits<std::size_t>::max() / side / sizeof(float))
        throw std::invalid_argument("matrix dimension is too large");
    return side * side;
}

} // namespace

int main(int argc, char** argv) {
    try {
        int transposeN = 4096;
        int matmulN = 1024;
        if (argc > 1) transposeN = std::atoi(argv[1]);
        if (argc > 2) matmulN = std::atoi(argv[2]);
        const std::size_t transposeCount = checkedElementCount(transposeN);
        const std::size_t matmulCount = checkedElementCount(matmulN);

        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        std::printf("GPU: %s (compute capability %d.%d)\n", properties.name, properties.major, properties.minor);

        PinnedFloats hInput(transposeCount), hTranspose(transposeCount);
        for (std::size_t i = 0; i < transposeCount; ++i) hInput.get()[i] = static_cast<float>(i % 1000);
        DeviceBuffer<float> dInput(transposeCount), dTranspose(transposeCount);
        const std::size_t transposeBytes = transposeCount * sizeof(float);
        const float transposeH2dMs = timeCopy(hInput.get(), dInput.get(), transposeBytes, cudaMemcpyHostToDevice);
        const dim3 transposeBlock(kTransposeTile, kTransposeTile);
        const dim3 transposeGrid((transposeN + kTransposeTile - 1) / kTransposeTile,
                                 (transposeN + kTransposeTile - 1) / kTransposeTile);

        const float uncoalescedMs = timeTranspose([](dim3 grid, dim3 block, const float* in, float* out, int n) {
                                                      transposeUncoalesced<<<grid, block>>>(in, out, n);
                                                  }, transposeGrid, transposeBlock,
                                                  dInput.get(), dTranspose.get(), transposeN);
        CUDA_CHECK(cudaMemcpy(hTranspose.get(), dTranspose.get(), transposeBytes, cudaMemcpyDeviceToHost));
        double uncoalescedError = 0.0;
        const bool uncoalescedPass = checkTranspose(hInput.get(), hTranspose.get(), transposeN, uncoalescedError);
        Event transposeD2hStart, transposeD2hStop;
        CUDA_CHECK(cudaEventRecord(transposeD2hStart.get()));
        CUDA_CHECK(cudaMemcpyAsync(hTranspose.get(), dTranspose.get(), transposeBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(transposeD2hStop.get()));
        CUDA_CHECK(cudaEventSynchronize(transposeD2hStop.get()));
        float transposeD2hMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&transposeD2hMs, transposeD2hStart.get(), transposeD2hStop.get()));

        const float coalescedMs = timeTranspose([](dim3 grid, dim3 block, const float* in, float* out, int n) {
                                                    transposeCoalesced<<<grid, block>>>(in, out, n);
                                                }, transposeGrid, transposeBlock,
                                                dInput.get(), dTranspose.get(), transposeN);
        CUDA_CHECK(cudaMemcpy(hTranspose.get(), dTranspose.get(), transposeBytes, cudaMemcpyDeviceToHost));
        double coalescedError = 0.0;
        const bool coalescedPass = checkTranspose(hInput.get(), hTranspose.get(), transposeN, coalescedError);
        const double transposeGb = (2.0 * static_cast<double>(transposeBytes)) / (uncoalescedMs * 1.0e6);
        const double coalescedGb = (2.0 * static_cast<double>(transposeBytes)) / (coalescedMs * 1.0e6);
        const double transposeH2dGb = static_cast<double>(transposeBytes) / (transposeH2dMs * 1.0e6);
        const double transposeD2hGb = static_cast<double>(transposeBytes) / (transposeD2hMs * 1.0e6);

        std::printf("\n=== PART A: Matrix transpose (N = %d) ===\n", transposeN);
        std::printf("Block/grid: %dx%d threads, %dx%d blocks\n", kTransposeTile, kTransposeTile,
                    (transposeN + kTransposeTile - 1) / kTransposeTile,
                    (transposeN + kTransposeTile - 1) / kTransposeTile);
        std::printf("Uncoalesced: %.6f ms | %.3f GB/s | max abs error %.6g | %s\n",
                    uncoalescedMs, transposeGb, uncoalescedError, uncoalescedPass ? "PASS" : "FAIL");
        std::printf("Coalesced:   %.6f ms | %.3f GB/s | max abs error %.6g | %s\n",
                    coalescedMs, coalescedGb, coalescedError, coalescedPass ? "PASS" : "FAIL");
        std::printf("Transpose H2D: %.6f ms | %.3f GB/s; D2H: %.6f ms | %.3f GB/s (one %zu-byte copy each)\n",
                    transposeH2dMs, transposeH2dGb, transposeD2hMs, transposeD2hGb, transposeBytes);
        std::printf("Speedup (uncoalesced/coalesced): %.3fx\n", uncoalescedMs / coalescedMs);

        PinnedFloats hA(matmulCount), hB(matmulCount), hC(matmulCount);
        for (std::size_t i = 0; i < matmulCount; ++i) {
            hA.get()[i] = static_cast<float>((i * 17 + 13) % 101) / 101.0f;
            hB.get()[i] = static_cast<float>((i * 29 + 7) % 103) / 103.0f;
        }
        DeviceBuffer<float> dA(matmulCount), dB(matmulCount), dC(matmulCount);
        const std::size_t matmulBytes = matmulCount * sizeof(float);
        const float matmulH2dAMs = timeCopy(hA.get(), dA.get(), matmulBytes, cudaMemcpyHostToDevice);
        const float matmulH2dBMs = timeCopy(hB.get(), dB.get(), matmulBytes, cudaMemcpyHostToDevice);
        const dim3 matmulBlock(kMatmulTile, kMatmulTile);
        const dim3 matmulGrid((matmulN + kMatmulTile - 1) / kMatmulTile,
                              (matmulN + kMatmulTile - 1) / kMatmulTile);
        const float matmulMs = timeMatmul(dA.get(), dB.get(), dC.get(), matmulN, matmulGrid, matmulBlock);
        const float matmulD2hMs = timeCopy(dC.get(), hC.get(), matmulBytes, cudaMemcpyDeviceToHost);
        double matmulError = 0.0;
        int checked = 0;
        const bool matmulPass = checkMatmulCpuReference(hA.get(), hB.get(), hC.get(), matmulN, matmulError, checked);
        const double gflops = (2.0 * matmulN * matmulN * static_cast<double>(matmulN)) / (matmulMs * 1.0e6);
        const double matmulH2dBytesPerSecond = 2.0 * static_cast<double>(matmulBytes) /
                                               ((matmulH2dAMs + matmulH2dBMs) / 1000.0);
        const double matmulD2hBytesPerSecond = static_cast<double>(matmulBytes) / (matmulD2hMs / 1000.0);

        std::printf("\n=== PART B: Naive matrix multiplication (N = %d) ===\n", matmulN);
        std::printf("Block/grid: %dx%d threads, %dx%d blocks\n", kMatmulTile, kMatmulTile,
                    (matmulN + kMatmulTile - 1) / kMatmulTile,
                    (matmulN + kMatmulTile - 1) / kMatmulTile);
        std::printf("Naive matmul: %.6f ms | %.3f GFLOPS | checked %d CPU-reference samples | max abs error %.6g | %s\n",
                    matmulMs, gflops, checked, matmulError, matmulPass ? "PASS" : "FAIL");
        std::printf("A+B H2D time: %.6f ms | effective transfer rate %.3f GB/s\n",
                    matmulH2dAMs + matmulH2dBMs, matmulH2dBytesPerSecond / 1.0e9);
        std::printf("C D2H time: %.6f ms | effective transfer rate %.3f GB/s\n",
                    matmulD2hMs, matmulD2hBytesPerSecond / 1.0e9);
        std::printf("\nSummary: transpose speedup %.3fx; naive matrix multiplication is the manual's baseline kernel.\n",
                    uncoalescedMs / coalescedMs);
        return (uncoalescedPass && coalescedPass && matmulPass) ? 0 : 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ERROR: %s\n", error.what());
        return 1;
    }
}
