#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "utils.h"

namespace bench {

constexpr int kDefaultWarmup = 3;
constexpr int kDefaultRepeat = 10;
constexpr float kAutoMinWarmupMs = 50.0f;
constexpr int kAutoMaxWarmupIters = 50;
constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;

struct Config {
    int warmup = kDefaultWarmup;
    bool warmup_explicit = false;
    int repeat = kDefaultRepeat;
    bool l2_flush = true;
    cublasMath_t math_mode = CUBLAS_DEFAULT_MATH;
    double beta = 0.0;
    bool beta_explicit = false;
    bool inplace = false;
    bool help = false;
};

struct Stats {
    double mean_ms = 0.0;
    double median_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double std_ms = 0.0;
    int warmup_runs = 0;
    int repeat_runs = 0;
};

inline bool parse_positive_int(const std::string &text, int &value) {
    if (text.empty()) {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0' || parsed <= 0 || parsed > INT_MAX) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

inline bool parse_nonneg_int(const std::string &text, int &value) {
    if (text.empty()) {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0' || parsed < 0 || parsed > INT_MAX) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

inline bool parse_double(const std::string &text, double &value) {
    if (text.empty()) {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    const double parsed = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0' || !std::isfinite(parsed)) {
        return false;
    }
    value = parsed;
    return true;
}

inline bool parse_side(const std::string &text, cublasSideMode_t &side) {
    if (text == "L" || text == "l") {
        side = CUBLAS_SIDE_LEFT;
        return true;
    }
    if (text == "R" || text == "r") {
        side = CUBLAS_SIDE_RIGHT;
        return true;
    }
    return false;
}

inline bool parse_uplo(const std::string &text, cublasFillMode_t &uplo) {
    if (text == "L" || text == "l") {
        uplo = CUBLAS_FILL_MODE_LOWER;
        return true;
    }
    if (text == "U" || text == "u") {
        uplo = CUBLAS_FILL_MODE_UPPER;
        return true;
    }
    return false;
}

inline bool parse_trans(const std::string &text, cublasOperation_t &op) {
    if (text == "N" || text == "n") {
        op = CUBLAS_OP_N;
        return true;
    }
    if (text == "T" || text == "t") {
        op = CUBLAS_OP_T;
        return true;
    }
    return false;
}

inline bool parse_diag(const std::string &text, cublasDiagType_t &diag) {
    if (text == "N" || text == "n") {
        diag = CUBLAS_DIAG_NON_UNIT;
        return true;
    }
    if (text == "U" || text == "u") {
        diag = CUBLAS_DIAG_UNIT;
        return true;
    }
    return false;
}

inline const char *side_str(cublasSideMode_t side) {
    return side == CUBLAS_SIDE_LEFT ? "L" : "R";
}

inline const char *uplo_str(cublasFillMode_t uplo) {
    return uplo == CUBLAS_FILL_MODE_LOWER ? "L" : "U";
}

inline const char *trans_str(cublasOperation_t op) {
    return op == CUBLAS_OP_N ? "N" : "T";
}

inline const char *diag_str(cublasDiagType_t diag) {
    return diag == CUBLAS_DIAG_NON_UNIT ? "N" : "U";
}

inline const char *math_mode_str(cublasMath_t mode) {
    switch (mode) {
        case CUBLAS_DEFAULT_MATH:
            return "default";
        case CUBLAS_TF32_TENSOR_OP_MATH:
            return "tf32";
        case CUBLAS_PEDANTIC_MATH:
            return "pedantic";
        default:
            return "custom";
    }
}

inline bool parse_math_mode(const std::string &text, cublasMath_t &mode) {
    if (text == "default") {
        mode = CUBLAS_DEFAULT_MATH;
        return true;
    }
    if (text == "tf32") {
        mode = CUBLAS_TF32_TENSOR_OP_MATH;
        return true;
    }
    if (text == "pedantic") {
        mode = CUBLAS_PEDANTIC_MATH;
        return true;
    }
    return false;
}

// Separates optional --flag arguments from positional arguments.
inline bool parse_common_options(int argc, char *argv[], Config &cfg,
                                 std::vector<std::string> &positional,
                                 bool allow_beta = true,
                                 bool allow_inplace = false) {
    positional.clear();
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            cfg.help = true;
            return true;
        }
        if (arg.rfind("--warmup=", 0) == 0) {
            if (!parse_nonneg_int(arg.substr(9), cfg.warmup)) {
                std::cerr << "Invalid value for --warmup: " << arg << std::endl;
                return false;
            }
            cfg.warmup_explicit = true;
        } else if (arg.rfind("--repeat=", 0) == 0) {
            if (!parse_positive_int(arg.substr(9), cfg.repeat)) {
                std::cerr << "Invalid value for --repeat: " << arg << std::endl;
                return false;
            }
        } else if (arg == "--l2-flush") {
            cfg.l2_flush = true;
        } else if (arg == "--no-l2-flush") {
            cfg.l2_flush = false;
        } else if (arg.rfind("--math=", 0) == 0) {
            if (!parse_math_mode(arg.substr(7), cfg.math_mode)) {
                std::cerr << "Invalid value for --math (expected default|tf32|pedantic): "
                          << arg << std::endl;
                return false;
            }
        } else if (allow_beta && arg.rfind("--beta=", 0) == 0) {
            if (!parse_double(arg.substr(7), cfg.beta)) {
                std::cerr << "Invalid value for --beta: " << arg << std::endl;
                return false;
            }
            cfg.beta_explicit = true;
        } else if (allow_inplace && arg == "--inplace") {
            cfg.inplace = true;
        } else if (arg.rfind("--", 0) == 0) {
            std::cerr << "Unknown option: " << arg << std::endl;
            return false;
        } else {
            positional.push_back(arg);
        }
    }
    return true;
}

inline std::string common_options_help(bool allow_beta = true, bool allow_inplace = false) {
    std::ostringstream oss;
    oss << "  Options:\n"
        << "    --warmup=N                 Warmup iterations (default: " << kDefaultWarmup
        << ", auto-extended >= " << static_cast<int>(kAutoMinWarmupMs) << " ms)\n"
        << "    --repeat=N                 Timed iterations (default: " << kDefaultRepeat << ")\n"
        << "    --l2-flush / --no-l2-flush Flush L2 cache between repeats (default: on)\n"
        << "    --math=default|tf32|pedantic  cuBLAS math mode (default: default)\n";
    if (allow_beta) {
        oss << "    --beta=VAL                 Scalar beta value\n";
    }
    if (allow_inplace) {
        oss << "    --inplace                  Use in-place TRMM (C aliases B)\n";
    }
    return oss.str();
}

template <typename T>
inline bool safe_matrix_elements(int dim1, int dim2, size_t &elements) {
    if (dim1 <= 0 || dim2 <= 0) {
        return false;
    }
    const size_t d1 = static_cast<size_t>(dim1);
    const size_t d2 = static_cast<size_t>(dim2);
    const size_t max_elems = std::numeric_limits<size_t>::max() / sizeof(T);
    if (d1 > max_elems / d2) {
        return false;
    }
    elements = d1 * d2;
    return true;
}

template <typename T>
inline void fill_uniform(T *d_ptr, size_t elements, cudaStream_t stream,
                         unsigned long long seed);

template <>
inline void fill_uniform<double>(double *d_ptr, size_t elements, cudaStream_t stream,
                                 unsigned long long seed) {
    curandGenerator_t gen;
    CURAND_CHECK(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(gen, seed));
    CURAND_CHECK(curandSetStream(gen, stream));
    CURAND_CHECK(curandGenerateUniformDouble(gen, d_ptr, elements));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CURAND_CHECK(curandDestroyGenerator(gen));
}

template <>
inline void fill_uniform<float>(float *d_ptr, size_t elements, cudaStream_t stream,
                                unsigned long long seed) {
    curandGenerator_t gen;
    CURAND_CHECK(curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT));
    CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(gen, seed));
    CURAND_CHECK(curandSetStream(gen, stream));
    CURAND_CHECK(curandGenerateUniform(gen, d_ptr, elements));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CURAND_CHECK(curandDestroyGenerator(gen));
}

// Fast sampled NaN/Inf check across a device buffer.
template <typename T>
__global__ void sample_finite_kernel(const T *data, size_t count, size_t step, int *non_finite) {
    const size_t idx =
        (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * step;
    if (idx < count && !isfinite(data[idx])) {
        atomicExch(non_finite, 1);
    }
}

template <typename T>
inline bool check_finite_sample(const T *d_data, size_t count, cudaStream_t stream) {
    if (count == 0) {
        return true;
    }
    constexpr size_t kMaxSamples = 65536;
    const size_t step = count > kMaxSamples ? (count + kMaxSamples - 1) / kMaxSamples : 1;
    const size_t num_samples = (count + step - 1) / step;

    int *d_flag = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flag, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(d_flag, 0, sizeof(int), stream));

    constexpr int kBlock = 256;
    const unsigned int grid = static_cast<unsigned int>((num_samples + kBlock - 1) / kBlock);
    sample_finite_kernel<<<grid, kBlock, 0, stream>>>(d_data, count, step, d_flag);
    CUDA_CHECK_LAST_ERROR();

    int h_flag = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h_flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_flag));
    return h_flag == 0;
}

class L2Flusher {
public:
    explicit L2Flusher(bool enabled) : enabled_(enabled) {
        if (!enabled_) {
            return;
        }
        int dev = 0;
        int l2_bytes = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
        if (l2_bytes > 0) {
            // Allocate 2x L2 capacity so memset reliably evicts cached lines.
            bytes_ = static_cast<size_t>(l2_bytes) * 2ULL;
            if (cudaMalloc(&buf_, bytes_) != cudaSuccess) {
                // Gracefully fall back if GPU memory is nearly full.
                cudaGetLastError();
                buf_ = nullptr;
                bytes_ = 0;
                enabled_ = false;
            }
        } else {
            enabled_ = false;
        }
    }

    ~L2Flusher() {
        if (buf_ != nullptr) {
            cudaFree(buf_);
        }
    }

    L2Flusher(const L2Flusher &) = delete;
    L2Flusher &operator=(const L2Flusher &) = delete;

    void flush(cudaStream_t stream) const {
        if (enabled_ && buf_ != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(buf_, 0, bytes_, stream));
        }
    }

    bool active() const { return enabled_ && buf_ != nullptr; }

private:
    bool enabled_ = false;
    void *buf_ = nullptr;
    size_t bytes_ = 0;
};

struct Context {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    void *workspace = nullptr;
    size_t workspace_bytes = 0;

    explicit Context(cublasMath_t math_mode) {
        CUBLAS_CHECK(cublasCreate(&handle));
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        CUBLAS_CHECK(cublasSetMathMode(handle, math_mode));
        if (cudaMalloc(&workspace, kCublasWorkspaceBytes) == cudaSuccess) {
            workspace_bytes = kCublasWorkspaceBytes;
            CUBLAS_CHECK(cublasSetWorkspace(handle, workspace, workspace_bytes));
        } else {
            cudaGetLastError();
            workspace = nullptr;
            workspace_bytes = 0;
        }
    }

    ~Context() {
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
        if (workspace != nullptr) {
            cudaFree(workspace);
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }

    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;
};

template <typename OpFn, typename PreIterFn>
inline Stats run_benchmark(cudaStream_t stream, const Config &cfg, const L2Flusher &flusher,
                           OpFn &&op, PreIterFn &&pre_iter) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    Stats stats;

    // Warmup phase: run at least cfg.warmup times; if warmup wasn't explicitly set,
    // extend up to kAutoMinWarmupMs / kAutoMaxWarmupIters so GPU clocks boost for small sizes.
    float warmup_total_ms = 0.0f;
    const int max_warmup =
        cfg.warmup_explicit ? cfg.warmup : std::max(cfg.warmup, kAutoMaxWarmupIters);
    for (int i = 0; i < max_warmup; ++i) {
        if (i >= cfg.warmup && (cfg.warmup_explicit || warmup_total_ms >= kAutoMinWarmupMs)) {
            break;
        }
        pre_iter();
        CUDA_CHECK(cudaEventRecord(start, stream));
        op();
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK_LAST_ERROR();
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        warmup_total_ms += elapsed_ms;
        ++stats.warmup_runs;
    }

    std::vector<double> samples;
    samples.reserve(cfg.repeat);
    for (int i = 0; i < cfg.repeat; ++i) {
        pre_iter();
        flusher.flush(stream);

        CUDA_CHECK(cudaEventRecord(start, stream));
        op();
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK_LAST_ERROR();

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        samples.push_back(static_cast<double>(elapsed_ms));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    stats.repeat_runs = static_cast<int>(samples.size());
    if (!samples.empty()) {
        double sum = 0.0;
        for (double v : samples) {
            sum += v;
        }
        stats.mean_ms = sum / samples.size();

        double sq_diff = 0.0;
        for (double v : samples) {
            const double d = v - stats.mean_ms;
            sq_diff += d * d;
        }
        stats.std_ms =
            samples.size() > 1 ? std::sqrt(sq_diff / (samples.size() - 1)) : 0.0;

        std::sort(samples.begin(), samples.end());
        stats.min_ms = samples.front();
        stats.max_ms = samples.back();
        const size_t mid = samples.size() / 2;
        if (samples.size() % 2 == 1) {
            stats.median_ms = samples[mid];
        } else {
            stats.median_ms = 0.5 * (samples[mid - 1] + samples[mid]);
        }
    }

    return stats;
}

template <typename OpFn>
inline Stats run_benchmark(cudaStream_t stream, const Config &cfg, const L2Flusher &flusher,
                           OpFn &&op) {
    return run_benchmark(stream, cfg, flusher, std::forward<OpFn>(op), []() {});
}

inline std::string format_latency_stats(const Stats &s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "latency: " << s.median_ms << " ms"
        << " (mean: " << s.mean_ms
        << ", min: " << s.min_ms
        << ", std: " << s.std_ms << ")";
    return oss.str();
}

}  // namespace bench
