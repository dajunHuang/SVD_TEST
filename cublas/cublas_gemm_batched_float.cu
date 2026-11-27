#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "bench_utils.h"

namespace {

void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog
              << " [m n k nm nn [transA=N|T [transB=N|T]]] [options]\n"
              << bench::common_options_help(/*allow_beta=*/true);
}

}  // namespace

int main(int argc, char *argv[]) {
    bench::Config cfg;
    std::vector<std::string> pos;
    if (!bench::parse_common_options(argc, argv, cfg, pos, /*allow_beta=*/true)) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }
    if (cfg.help) {
        print_usage(argv[0]);
        return EXIT_SUCCESS;
    }

    int m = 32768, n = 32768, k = 32768;
    int nm = 1024, nn = 1024;
    cublasOperation_t transA = CUBLAS_OP_N;
    cublasOperation_t transB = CUBLAS_OP_N;

    if ((!pos.empty() && (pos.size() < 5 || pos.size() > 7)) ||
        (pos.size() >= 5 &&
         (!bench::parse_positive_int(pos[0], m) || !bench::parse_positive_int(pos[1], n) ||
          !bench::parse_positive_int(pos[2], k) || !bench::parse_positive_int(pos[3], nm) ||
          !bench::parse_positive_int(pos[4], nn))) ||
        (pos.size() >= 6 && !bench::parse_trans(pos[5], transA)) ||
        (pos.size() >= 7 && !bench::parse_trans(pos[6], transB))) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    if (m % nm != 0 || n % nn != 0) {
        std::cerr << "Error: m must be divisible by nm and n must be divisible by nn "
                  << "(got m=" << m << ", nm=" << nm << ", n=" << n << ", nn=" << nn << ")"
                  << std::endl;
        return EXIT_FAILURE;
    }

    const int lda = transA == CUBLAS_OP_N ? m : k;
    const int ldb = transB == CUBLAS_OP_N ? k : n;
    const int ldc = m;

    size_t a_elems = 0, b_elems = 0, c_elems = 0;
    if (!bench::safe_matrix_elements<float>(m, k, a_elems) ||
        !bench::safe_matrix_elements<float>(k, n, b_elems) ||
        !bench::safe_matrix_elements<float>(m, n, c_elems)) {
        std::cerr << "Matrix allocation size is too large" << std::endl;
        return EXIT_FAILURE;
    }

    const int loop_m = m / nm;
    const int loop_n = n / nn;
    const long long batch_count_ll = static_cast<long long>(loop_m) * loop_n;
    if (batch_count_ll > std::numeric_limits<int>::max()) {
        std::cerr << "Batch count exceeds INT_MAX" << std::endl;
        return EXIT_FAILURE;
    }
    const int batch_count = static_cast<int>(batch_count_ll);

    const float alpha = 1.0f;
    const float beta = static_cast<float>(cfg.beta);

    bench::Context ctx(cfg.math_mode);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_C_init = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(float) * a_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_B), sizeof(float) * b_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C), sizeof(float) * c_elems));

    bench::fill_uniform(d_A, a_elems, ctx.stream, 3000ULL);
    bench::fill_uniform(d_B, b_elems, ctx.stream, 3001ULL);
    if (beta != 0.0f) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C_init), sizeof(float) * c_elems));
        bench::fill_uniform(d_C_init, c_elems, ctx.stream, 3002ULL);
    }

    std::vector<const float *> h_Aarray(static_cast<size_t>(batch_count));
    std::vector<const float *> h_Barray(static_cast<size_t>(batch_count));
    std::vector<float *> h_Carray(static_cast<size_t>(batch_count));

    for (int i = 0; i < loop_m; ++i) {
        const size_t a_offset = transA == CUBLAS_OP_N
                                    ? static_cast<size_t>(i) * nm
                                    : static_cast<size_t>(i) * nm * static_cast<size_t>(lda);
        for (int j = 0; j < loop_n; ++j) {
            const size_t b_offset = transB == CUBLAS_OP_N
                                        ? static_cast<size_t>(j) * nn * static_cast<size_t>(ldb)
                                        : static_cast<size_t>(j) * nn;
            const size_t c_offset =
                static_cast<size_t>(i) * nm + static_cast<size_t>(j) * nn * static_cast<size_t>(ldc);
            const size_t idx = static_cast<size_t>(i) * loop_n + j;
            h_Aarray[idx] = d_A + a_offset;
            h_Barray[idx] = d_B + b_offset;
            h_Carray[idx] = d_C + c_offset;
        }
    }

    const float **d_Aarray = nullptr;
    const float **d_Barray = nullptr;
    float **d_Carray = nullptr;
    const size_t ptr_bytes = sizeof(float *) * static_cast<size_t>(batch_count);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_Aarray), ptr_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_Barray), ptr_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_Carray), ptr_bytes));
    CUDA_CHECK(
        cudaMemcpyAsync(d_Aarray, h_Aarray.data(), ptr_bytes, cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_Barray, h_Barray.data(), ptr_bytes, cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_Carray, h_Carray.data(), ptr_bytes, cudaMemcpyHostToDevice, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    bench::L2Flusher flusher(cfg.l2_flush);

    auto pre_iter = [&]() {
        if (d_C_init != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_C, d_C_init, sizeof(float) * c_elems,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
        }
    };
    auto op = [&]() {
        CUBLAS_CHECK(cublasSgemmBatched(ctx.handle, transA, transB, nm, nn, k, &alpha, d_Aarray,
                                        lda, d_Barray, ldb, &beta, d_Carray, ldc, batch_count));
    };

    const bench::Stats stats = bench::run_benchmark(ctx.stream, cfg, flusher, op, pre_iter);
    if (!bench::check_finite_sample(d_C, c_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in output C!" << std::endl;
    }

    const double flops = 2.0 * static_cast<double>(m) * n * k;
    const double tflops = flops / stats.median_ms / 1e9;

    std::cout << "[cublas batched sgemm] m: " << m << ", n: " << n << ", k: " << k
              << ", nm: " << nm << ", nn: " << nn << ", batches: " << batch_count
              << ", transA: " << bench::trans_str(transA)
              << ", transB: " << bench::trans_str(transB)
              << ", beta: " << beta
              << ", math: " << bench::math_mode_str(cfg.math_mode)
              << ", l2_flush: " << (flusher.active() ? "on" : "off")
              << ", " << bench::format_latency_stats(stats)
              << ", Effective TFLOPS: " << std::fixed << std::setprecision(2) << tflops
              << " TFLOPS" << std::endl;

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    if (d_C_init != nullptr) {
        CUDA_CHECK(cudaFree(d_C_init));
    }
    CUDA_CHECK(cudaFree(d_Aarray));
    CUDA_CHECK(cudaFree(d_Barray));
    CUDA_CHECK(cudaFree(d_Carray));

    return EXIT_SUCCESS;
}
