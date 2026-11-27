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
    std::cerr << "Usage: " << prog << " [m n [side=L|R [uplo=L|U]]] [options]\n"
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

    int m = 32768, n = 32768;
    cublasSideMode_t side = CUBLAS_SIDE_LEFT;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;

    if ((!pos.empty() && (pos.size() < 2 || pos.size() > 4)) ||
        (pos.size() >= 2 &&
         (!bench::parse_positive_int(pos[0], m) || !bench::parse_positive_int(pos[1], n))) ||
        (pos.size() >= 3 && !bench::parse_side(pos[2], side)) ||
        (pos.size() >= 4 && !bench::parse_uplo(pos[3], uplo))) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    // Column-major: C = alpha * A * B + beta * C (left), or
    //               C = alpha * B * A + beta * C (right).
    const int k = side == CUBLAS_SIDE_LEFT ? m : n;
    const int lda = k, ldb = m, ldc = m;

    size_t a_elems = 0, bc_elems = 0;
    if (!bench::safe_matrix_elements<float>(lda, k, a_elems) ||
        !bench::safe_matrix_elements<float>(m, n, bc_elems)) {
        std::cerr << "Matrix allocation size is too large" << std::endl;
        return EXIT_FAILURE;
    }

    const float alpha = 1.0f;
    const float beta = static_cast<float>(cfg.beta);

    bench::Context ctx(cfg.math_mode);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_C_init = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(float) * a_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_B), sizeof(float) * bc_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C), sizeof(float) * bc_elems));

    // SYMM reads only the selected triangle of A and implicitly mirrors it.
    bench::fill_uniform(d_A, a_elems, ctx.stream, 3000ULL);
    bench::fill_uniform(d_B, bc_elems, ctx.stream, 3001ULL);
    if (beta != 0.0f) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C_init), sizeof(float) * bc_elems));
        bench::fill_uniform(d_C_init, bc_elems, ctx.stream, 3002ULL);
    }

    bench::L2Flusher flusher(cfg.l2_flush);

    auto pre_iter = [&]() {
        if (d_C_init != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_C, d_C_init, sizeof(float) * bc_elems,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
        }
    };
    auto op = [&]() {
        CUBLAS_CHECK(cublasSsymm(ctx.handle, side, uplo, m, n, &alpha, d_A, lda, d_B, ldb, &beta,
                                 d_C, ldc));
    };

    const bench::Stats stats = bench::run_benchmark(ctx.stream, cfg, flusher, op, pre_iter);
    if (!bench::check_finite_sample(d_C, bc_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in output C!" << std::endl;
    }

    // Symmetry reduces A's stored input, not the dense product's FLOP count.
    const double flops = 2.0 * static_cast<double>(m) * n * k;
    const double tflops = flops / stats.median_ms / 1e9;

    std::cout << "[cublas ssymm] m: " << m << ", n: " << n
              << ", side: " << bench::side_str(side)
              << ", uplo: " << bench::uplo_str(uplo)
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
