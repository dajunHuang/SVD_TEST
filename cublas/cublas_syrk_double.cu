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
    std::cerr << "Usage: " << prog << " [n k [uplo=L|U [trans=N|T]]] [options]\n"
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

    int n = 16384, k = 16384;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
    cublasOperation_t trans = CUBLAS_OP_N;

    if ((!pos.empty() && (pos.size() < 2 || pos.size() > 4)) ||
        (pos.size() >= 2 &&
         (!bench::parse_positive_int(pos[0], n) || !bench::parse_positive_int(pos[1], k))) ||
        (pos.size() >= 3 && !bench::parse_uplo(pos[2], uplo)) ||
        (pos.size() >= 4 && !bench::parse_trans(pos[3], trans))) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    // Column-major: C = alpha * A * A^T + beta * C (N), or
    //               C = alpha * A^T * A + beta * C (T).
    const int lda = trans == CUBLAS_OP_N ? n : k;
    const int ldc = n;

    size_t a_elems = 0, c_elems = 0;
    if (!bench::safe_matrix_elements<double>(n, k, a_elems) ||
        !bench::safe_matrix_elements<double>(n, n, c_elems)) {
        std::cerr << "Matrix allocation size is too large" << std::endl;
        return EXIT_FAILURE;
    }

    const double alpha = 1.0;
    const double beta = cfg.beta;

    bench::Context ctx(cfg.math_mode);

    double *d_A = nullptr, *d_C = nullptr, *d_C_init = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(double) * a_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C), sizeof(double) * c_elems));

    bench::fill_uniform(d_A, a_elems, ctx.stream, 3000ULL);
    if (beta != 0.0) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C_init), sizeof(double) * c_elems));
        bench::fill_uniform(d_C_init, c_elems, ctx.stream, 3001ULL);
    } else {
        CUDA_CHECK(cudaMemsetAsync(d_C, 0, sizeof(double) * c_elems, ctx.stream));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    }

    bench::L2Flusher flusher(cfg.l2_flush);

    auto pre_iter = [&]() {
        if (d_C_init != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_C, d_C_init, sizeof(double) * c_elems,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
        }
    };
    auto op = [&]() {
        CUBLAS_CHECK(
            cublasDsyrk(ctx.handle, uplo, trans, n, k, &alpha, d_A, lda, &beta, d_C, ldc));
    };

    const bench::Stats stats = bench::run_benchmark(ctx.stream, cfg, flusher, op, pre_iter);
    if (!bench::check_finite_sample(d_C, c_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in output C!" << std::endl;
    }

    // SYRK updates one triangle of n x n: k * n * (n + 1) ~ n^2 * k FLOPs.
    const double flops = static_cast<double>(n) * n * k;
    const double tflops = flops / stats.median_ms / 1e9;

    std::cout << "[cublas dsyrk] n: " << n << ", k: " << k
              << ", uplo: " << bench::uplo_str(uplo)
              << ", trans: " << bench::trans_str(trans)
              << ", beta: " << beta
              << ", math: " << bench::math_mode_str(cfg.math_mode)
              << ", l2_flush: " << (flusher.active() ? "on" : "off")
              << ", " << bench::format_latency_stats(stats)
              << ", Effective TFLOPS: " << std::fixed << std::setprecision(2) << tflops
              << " TFLOPS" << std::endl;

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_C));
    if (d_C_init != nullptr) {
        CUDA_CHECK(cudaFree(d_C_init));
    }

    return EXIT_SUCCESS;
}
