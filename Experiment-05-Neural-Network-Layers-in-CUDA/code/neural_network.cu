#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kBatch = 256;
constexpr int kInput = 128;
constexpr int kHidden = 64;
constexpr int kOutput = 10;
constexpr int kRepeats = 20;
constexpr float kTolerance = 1.0e-4f;
constexpr int kTile = 16;
constexpr int kVectorBlock = 256;

void checkCuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 ": " + expression + ": " + cudaGetErrorString(status));
    }
}

#define CUDA_CHECK(expression) checkCuda((expression), #expression, __FILE__, __LINE__)

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : pointer_(nullptr) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)));
    }
    ~DeviceBuffer() { if (pointer_ != nullptr) cudaFree(pointer_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() { return pointer_; }
    const T* get() const { return pointer_; }

private:
    T* pointer_;
};

class Event {
public:
    Event() { CUDA_CHECK(cudaEventCreate(&event_)); }
    ~Event() { if (event_ != nullptr) cudaEventDestroy(event_); }
    cudaEvent_t get() const { return event_; }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

private:
    cudaEvent_t event_{};
};

__global__ void matmulBiasKernel(const float* a, const float* b, const float* bias,
                                 float* out, int rows, int inner, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < rows && col < cols) {
        float sum = bias[col];
        for (int k = 0; k < inner; ++k) sum += a[row * inner + k] * b[k * cols + col];
        out[row * cols + col] = sum;
    }
}

__global__ void reluKernel(const float* input, float* output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = fmaxf(0.0f, input[i]);
}

__device__ float stableSigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

__global__ void sigmoidKernel(const float* input, float* output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = stableSigmoid(input[i]);
}

void launchMatmulBias(const float* a, const float* b, const float* bias, float* out,
                      int rows, int inner, int cols) {
    const dim3 block(kTile, kTile);
    const dim3 grid((cols + kTile - 1) / kTile, (rows + kTile - 1) / kTile);
    matmulBiasKernel<<<grid, block>>>(a, b, bias, out, rows, inner, cols);
    CUDA_CHECK(cudaGetLastError());
}

void launchRelu(const float* input, float* output, int count) {
    reluKernel<<<(count + kVectorBlock - 1) / kVectorBlock, kVectorBlock>>>(input, output, count);
    CUDA_CHECK(cudaGetLastError());
}

void launchSigmoid(const float* input, float* output, int count) {
    sigmoidKernel<<<(count + kVectorBlock - 1) / kVectorBlock, kVectorBlock>>>(input, output, count);
    CUDA_CHECK(cudaGetLastError());
}

float hostSigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    const float e = std::exp(x);
    return e / (1.0f + e);
}

void cpuMatmulBias(const float* a, const float* b, const float* bias, float* out,
                   int rows, int inner, int cols) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float sum = bias[c];
            for (int k = 0; k < inner; ++k) sum += a[r * inner + k] * b[k * cols + c];
            out[r * cols + c] = sum;
        }
    }
}

void cpuForward(const std::vector<float>& x, const std::vector<float>& w1,
                const std::vector<float>& b1, const std::vector<float>& w2,
                const std::vector<float>& b2, std::vector<float>& z1,
                std::vector<float>& hidden, std::vector<float>& z2,
                std::vector<float>& output) {
    cpuMatmulBias(x.data(), w1.data(), b1.data(), z1.data(), kBatch, kInput, kHidden);
    for (std::size_t i = 0; i < z1.size(); ++i) hidden[i] = std::max(0.0f, z1[i]);
    cpuMatmulBias(hidden.data(), w2.data(), b2.data(), z2.data(), kBatch, kHidden, kOutput);
    for (std::size_t i = 0; i < z2.size(); ++i) output[i] = hostSigmoid(z2[i]);
}

void gpuForward(const float* x, const float* w1, const float* b1, const float* w2,
                const float* b2, float* z1, float* hidden, float* z2, float* output) {
    launchMatmulBias(x, w1, b1, z1, kBatch, kInput, kHidden);
    launchRelu(z1, hidden, kBatch * kHidden);
    launchMatmulBias(hidden, w2, b2, z2, kBatch, kHidden, kOutput);
    launchSigmoid(z2, output, kBatch * kOutput);
}

bool closeEnough(float actual, float expected, float tolerance = kTolerance) {
    return std::fabs(actual - expected) <= tolerance;
}

void validateSmallKernels() {
    const float a[] = {1, 2, 3, 4, 5, 6};
    const float b[] = {1, 2, 3, 4, 5, 6};
    const float bias[] = {1, -1};
    const float expected[] = {23, 27, 50, 63};
    DeviceBuffer<float> da(6), db(6), dbias(2), dout(4);
    CUDA_CHECK(cudaMemcpy(da.get(), a, sizeof(a), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db.get(), b, sizeof(b), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbias.get(), bias, sizeof(bias), cudaMemcpyHostToDevice));
    launchMatmulBias(da.get(), db.get(), dbias.get(), dout.get(), 2, 3, 2);
    float actual[4]{};
    CUDA_CHECK(cudaMemcpy(actual, dout.get(), sizeof(actual), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; ++i) {
        if (!closeEnough(actual[i], expected[i])) throw std::runtime_error("Small matmul+bias validation failed");
    }
    std::cout << "Small matrix+bias kernel: PASS (23, 27, 50, 63)\n";

    const float reluInput[] = {-2, 0, 3, -4, 5};
    const float reluExpected[] = {0, 0, 3, 0, 5};
    DeviceBuffer<float> drIn(5), drOut(5);
    CUDA_CHECK(cudaMemcpy(drIn.get(), reluInput, sizeof(reluInput), cudaMemcpyHostToDevice));
    launchRelu(drIn.get(), drOut.get(), 5);
    float reluActual[5]{};
    CUDA_CHECK(cudaMemcpy(reluActual, drOut.get(), sizeof(reluActual), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 5; ++i) {
        if (!closeEnough(reluActual[i], reluExpected[i])) throw std::runtime_error("ReLU validation failed");
    }
    std::cout << "ReLU kernel: PASS\n";

    const float sigmoidInput[] = {-2, 0, 2};
    const float sigmoidExpected[] = {0.119203f, 0.5f, 0.880797f};
    DeviceBuffer<float> dsIn(3), dsOut(3);
    CUDA_CHECK(cudaMemcpy(dsIn.get(), sigmoidInput, sizeof(sigmoidInput), cudaMemcpyHostToDevice));
    launchSigmoid(dsIn.get(), dsOut.get(), 3);
    float sigmoidActual[3]{};
    CUDA_CHECK(cudaMemcpy(sigmoidActual, dsOut.get(), sizeof(sigmoidActual), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 3; ++i) {
        if (!closeEnough(sigmoidActual[i], sigmoidExpected[i])) throw std::runtime_error("Sigmoid validation failed");
    }
    std::cout << "Stable sigmoid kernel: PASS\n";
}

template <typename Function>
double averageMilliseconds(Function&& function, int repeats) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) function();
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count() / repeats;
}

} // namespace

int main() {
    try {
        int deviceCount = 0;
        CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
        if (deviceCount == 0) throw std::runtime_error("No CUDA-capable NVIDIA GPU was detected");
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
        std::cout << "CUDA device: " << properties.name << "\n";
        validateSmallKernels();

        std::vector<float> x(kBatch * kInput), w1(kInput * kHidden), b1(kHidden);
        std::vector<float> w2(kHidden * kOutput), b2(kOutput);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = 0.5f * std::sin(static_cast<float>(i) * 0.013f);
        for (std::size_t i = 0; i < w1.size(); ++i) w1[i] = 0.08f * std::cos(static_cast<float>(i) * 0.017f);
        for (int i = 0; i < kHidden; ++i) b1[i] = 0.01f * (i % 7);
        for (std::size_t i = 0; i < w2.size(); ++i) w2[i] = 0.10f * std::sin(static_cast<float>(i) * 0.019f);
        for (int i = 0; i < kOutput; ++i) b2[i] = 0.02f * (i % 5);

        std::vector<float> cpuZ1(kBatch * kHidden), cpuHidden(kBatch * kHidden);
        std::vector<float> cpuZ2(kBatch * kOutput), cpuOutput(kBatch * kOutput);
        const double cpuMs = averageMilliseconds([&] {
            cpuForward(x, w1, b1, w2, b2, cpuZ1, cpuHidden, cpuZ2, cpuOutput);
        }, kRepeats);

        DeviceBuffer<float> dx(x.size()), dw1(w1.size()), db1(b1.size()), dw2(w2.size()), db2(b2.size());
        DeviceBuffer<float> dz1(kBatch * kHidden), dhidden(kBatch * kHidden);
        DeviceBuffer<float> dz2(kBatch * kOutput), doutput(kBatch * kOutput);
        std::vector<float> gpuOutput(kBatch * kOutput);

        // Keep inputs resident for kernel-only timing. Warm up once before recording.
        CUDA_CHECK(cudaMemcpy(dx.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw1.get(), w1.data(), w1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db1.get(), b1.data(), b1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw2.get(), w2.data(), w2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db2.get(), b2.data(), b2.size() * sizeof(float), cudaMemcpyHostToDevice));
        gpuForward(dx.get(), dw1.get(), db1.get(), dw2.get(), db2.get(), dz1.get(), dhidden.get(), dz2.get(), doutput.get());
        CUDA_CHECK(cudaDeviceSynchronize());

        Event startEvent, stopEvent;
        CUDA_CHECK(cudaEventRecord(startEvent.get()));
        for (int i = 0; i < kRepeats; ++i)
            gpuForward(dx.get(), dw1.get(), db1.get(), dw2.get(), db2.get(), dz1.get(), dhidden.get(), dz2.get(), doutput.get());
        CUDA_CHECK(cudaEventRecord(stopEvent.get()));
        CUDA_CHECK(cudaEventSynchronize(stopEvent.get()));
        float kernelTotalMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernelTotalMs, startEvent.get(), stopEvent.get()));
        const double kernelMs = kernelTotalMs / kRepeats;

        double h2dMs = 0.0;
        double d2hMs = 0.0;
        const double endToEndMs = averageMilliseconds([&] {
            auto t0 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemcpy(dx.get(), x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dw1.get(), w1.data(), w1.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(db1.get(), b1.data(), b1.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dw2.get(), w2.data(), w2.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(db2.get(), b2.data(), b2.size() * sizeof(float), cudaMemcpyHostToDevice));
            auto t1 = std::chrono::steady_clock::now();
            gpuForward(dx.get(), dw1.get(), db1.get(), dw2.get(), db2.get(), dz1.get(), dhidden.get(), dz2.get(), doutput.get());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto t2 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemcpy(gpuOutput.data(), doutput.get(), gpuOutput.size() * sizeof(float), cudaMemcpyDeviceToHost));
            auto t3 = std::chrono::steady_clock::now();
            h2dMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
            d2hMs += std::chrono::duration<double, std::milli>(t3 - t2).count();
        }, kRepeats);
        h2dMs /= kRepeats;
        d2hMs /= kRepeats;
        CUDA_CHECK(cudaDeviceSynchronize());

        float maxAbsError = 0.0f;
        for (std::size_t i = 0; i < gpuOutput.size(); ++i)
            maxAbsError = std::max(maxAbsError, std::fabs(gpuOutput[i] - cpuOutput[i]));
        const bool correct = maxAbsError < kTolerance;

        std::cout << std::fixed << std::setprecision(6)
                  << "\nNetwork: batch=" << kBatch << ", input=" << kInput
                  << ", hidden=" << kHidden << ", output=" << kOutput << "\n"
                  << "Matmul block: " << kTile << "x" << kTile << " threads\n"
                  << "Layer 1 grid: " << (kHidden + kTile - 1) / kTile << "x" << (kBatch + kTile - 1) / kTile << " blocks\n"
                  << "Layer 2 grid: " << (kOutput + kTile - 1) / kTile << "x" << (kBatch + kTile - 1) / kTile << " blocks\n"
                  << "Activation block: " << kVectorBlock << " threads\n"
                  << "CPU forward average (ms): " << cpuMs << "\n"
                  << "GPU kernels only average (ms): " << kernelMs << "\n"
                  << "Host-to-device transfer average (ms): " << h2dMs << "\n"
                  << "Device-to-host transfer average (ms): " << d2hMs << "\n"
                  << "GPU end-to-end average (ms): " << endToEndMs << "\n"
                  << "CPU/GPU-kernel speedup: " << cpuMs / kernelMs << "x\n"
                  << "CPU/GPU-end-to-end speedup: " << cpuMs / endToEndMs << "x\n"
                  << "Maximum absolute error: " << maxAbsError << "\n"
                  << "Forward-pass correctness (< " << kTolerance << "): " << (correct ? "PASS" : "FAIL") << "\n"
                  << "First 10 output values:";
        for (int i = 0; i < 10; ++i) std::cout << " " << gpuOutput[i];
        std::cout << "\n";
        return correct ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << "\n";
        return 1;
    }
}
