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
              << " [m n [side=L|R [uplo=L|U [trans=N|T [diag=N|U]]]]] [options]\n"
              << bench::common_options_help(/*allow_beta=*/false, /*allow_inplace=*/true);
}

}  // namespace

int main(int argc, char *argv[]) {
    bench::Config cfg;
    std::vector<std::string> pos;
    if (!bench::parse_common_options(argc, argv, cfg, pos, /*allow_beta=*/false,
                                     /*allow_inplace=*/true)) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }
    if (cfg.help) {
        print_usage(argv[0]);
        return EXIT_SUCCESS;
    }

    int m = 16384, n = 16384;
    cublasSideMode_t side = CUBLAS_SIDE_LEFT;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
    cublasOperation_t trans = CUBLAS_OP_N;
    cublasDiagType_t diag = CUBLAS_DIAG_NON_UNIT;

    if ((!pos.empty() && (pos.size() < 2 || pos.size() > 6)) ||
        (pos.size() >= 2 &&
         (!bench::parse_positive_int(pos[0], m) || !bench::parse_positive_int(pos[1], n))) ||
        (pos.size() >= 3 && !bench::parse_side(pos[2], side)) ||
        (pos.size() >= 4 && !bench::parse_uplo(pos[3], uplo)) ||
        (pos.size() >= 5 && !bench::parse_trans(pos[4], trans)) ||
        (pos.size() >= 6 && !bench::parse_diag(pos[5], diag))) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    // Column-major: C = alpha * op(A) * B (left), or
    //               C = alpha * B * op(A) (right).
    const int k = side == CUBLAS_SIDE_LEFT ? m : n;
    const int lda = k, ldb = m, ldc = m;

    size_t a_elems = 0, bc_elems = 0;
    if (!bench::safe_matrix_elements<double>(lda, k, a_elems) ||
        !bench::safe_matrix_elements<double>(m, n, bc_elems)) {
        std::cerr << "Matrix allocation size is too large" << std::endl;
        return EXIT_FAILURE;
    }

    const double alpha = 1.0;

    bench::Context ctx(cfg.math_mode);

    double *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_B_init = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(double) * a_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_B), sizeof(double) * bc_elems));

    // TRMM reads only the selected triangle of A.
    bench::fill_uniform(d_A, a_elems, ctx.stream, 3000ULL);
    if (cfg.inplace) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_B_init), sizeof(double) * bc_elems));
        bench::fill_uniform(d_B_init, bc_elems, ctx.stream, 3001ULL);
        d_C = d_B;
    } else {
        bench::fill_uniform(d_B, bc_elems, ctx.stream, 3001ULL);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_C), sizeof(double) * bc_elems));
    }

    bench::L2Flusher flusher(cfg.l2_flush);

    auto pre_iter = [&]() {
        if (d_B_init != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_B, d_B_init, sizeof(double) * bc_elems,
                                       cudaMemcpyDeviceToDevice, ctx.stream));
        }
    };
    auto op = [&]() {
        CUBLAS_CHECK(cublasDtrmm(ctx.handle, side, uplo, trans, diag, m, n, &alpha, d_A, lda, d_B,
                                 ldb, d_C, ldc));
    };

    const bench::Stats stats = bench::run_benchmark(ctx.stream, cfg, flusher, op, pre_iter);
    if (!bench::check_finite_sample(d_C, bc_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in output C!" << std::endl;
    }

    // Triangular multiplication performs half the FLOPs of dense GEMM: m * n * k.
    const double flops = static_cast<double>(m) * n * k;
    const double tflops = flops / stats.median_ms / 1e9;

    std::cout << "[cublas dtrmm] m: " << m << ", n: " << n
              << ", side: " << bench::side_str(side)
              << ", uplo: " << bench::uplo_str(uplo)
              << ", trans: " << bench::trans_str(trans)
              << ", diag: " << bench::diag_str(diag)
              << ", mode: " << (cfg.inplace ? "inplace" : "out-of-place")
              << ", math: " << bench::math_mode_str(cfg.math_mode)
              << ", l2_flush: " << (flusher.active() ? "on" : "off")
              << ", " << bench::format_latency_stats(stats)
              << ", Effective TFLOPS: " << std::fixed << std::setprecision(2) << tflops
              << " TFLOPS" << std::endl;

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    if (d_B_init != nullptr) {
        CUDA_CHECK(cudaFree(d_B_init));
    } else {
        CUDA_CHECK(cudaFree(d_C));
    }

    return EXIT_SUCCESS;
}
