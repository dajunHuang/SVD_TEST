#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "bench_utils.h"

namespace {

void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog
              << " [m n k [transA=N|T [transB=N|T]]] [options]\n"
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
    cublasOperation_t transA = CUBLAS_OP_N;
    cublasOperation_t transB = CUBLAS_OP_N;

    if ((!pos.empty() && (pos.size() < 3 || pos.size() > 5)) ||
        (pos.size() >= 3 &&
         (!bench::parse_positive_int(pos[0], m) || !bench::parse_positive_int(pos[1], n) ||
          !bench::parse_positive_int(pos[2], k))) ||
        (pos.size() >= 4 && !bench::parse_trans(pos[3], transA)) ||
        (pos.size() >= 5 && !bench::parse_trans(pos[4], transB))) {
        print_usage(argv[0]);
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

    bench::L2Flusher flusher(cfg.l2_flush);

    auto pre_iter = [&]() {
        if (d_C_init != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_C, d_C_init, sizeof(float) * c_elems,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
        }
    };
    auto op = [&]() {
        CUBLAS_CHECK(cublasSgemm(ctx.handle, transA, transB, m, n, k, &alpha, d_A, lda, d_B, ldb,
                                 &beta, d_C, ldc));
    };

    const bench::Stats stats = bench::run_benchmark(ctx.stream, cfg, flusher, op, pre_iter);
    if (!bench::check_finite_sample(d_C, c_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in output C!" << std::endl;
    }

    const double flops = 2.0 * static_cast<double>(m) * n * k;
    const double tflops = flops / stats.median_ms / 1e9;

    std::cout << "[cublas sgemm] m: " << m << ", n: " << n << ", k: " << k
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

    return EXIT_SUCCESS;
}
