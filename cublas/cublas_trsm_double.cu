#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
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
              << bench::common_options_help(/*allow_beta=*/false);
}

// Keep A strictly diagonally dominant (both row-wise and column-wise) so
// TRSM stays well-conditioned without NaN/Inf/denormals.
__global__ void make_diag_dominant_trsm(double *A, int k, int lda) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= k) {
        return;
    }
    const double scale = 0.5 / static_cast<double>(k);
    for (int col = blockIdx.y * blockDim.y + threadIdx.y; col < k;
         col += blockDim.y * gridDim.y) {
        const size_t idx = static_cast<size_t>(col) * lda + row;
        const double val = A[idx];
        if (row == col) {
            A[idx] = 1.0 + 0.25 * val;
        } else {
            A[idx] = (val - 0.5) * scale;
        }
    }
}

}  // namespace

int main(int argc, char *argv[]) {
    bench::Config cfg;
    std::vector<std::string> pos;
    if (!bench::parse_common_options(argc, argv, cfg, pos, /*allow_beta=*/false)) {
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

    // Column-major in-place solve:
    //   op(A) * X = alpha * B (left), or X * op(A) = alpha * B (right).
    const int k = side == CUBLAS_SIDE_LEFT ? m : n;
    const int lda = k, ldb = m;

    size_t a_elems = 0, b_elems = 0;
    if (!bench::safe_matrix_elements<double>(lda, k, a_elems) ||
        !bench::safe_matrix_elements<double>(m, n, b_elems)) {
        std::cerr << "Matrix allocation size is too large" << std::endl;
        return EXIT_FAILURE;
    }

    const double alpha = 1.0;

    bench::Context ctx(cfg.math_mode);

    double *d_A = nullptr, *d_B = nullptr, *d_B_init = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(double) * a_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_B), sizeof(double) * b_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_B_init), sizeof(double) * b_elems));

    bench::fill_uniform(d_A, a_elems, ctx.stream, 3000ULL);
    bench::fill_uniform(d_B_init, b_elems, ctx.stream, 3001ULL);

    const dim3 block(32, 8);
    const dim3 grid(
        static_cast<unsigned int>((k + block.x - 1) / block.x),
        static_cast<unsigned int>(std::min<int>((k + block.y - 1) / block.y, 65535)));
    make_diag_dominant_trsm<<<grid, block, 0, ctx.stream>>>(d_A, k, lda);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    bench::L2Flusher flusher(cfg.l2_flush);

    auto pre_iter = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(d_B, d_B_init, sizeof(double) * b_elems,
                                   cudaMemcpyDeviceToDevice, ctx.stream));
    };
    auto op = [&]() {
        CUBLAS_CHECK(cublasDtrsm(ctx.handle, side, uplo, trans, diag, m, n, &alpha, d_A, lda, d_B,
                                 ldb));
    };

    const bench::Stats stats = bench::run_benchmark(ctx.stream, cfg, flusher, op, pre_iter);
    if (!bench::check_finite_sample(d_B, b_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in output B!" << std::endl;
    }

    // Triangular solve FLOP count: m * n * k (k = m for left, k = n for right).
    const double flops = static_cast<double>(m) * n * k;
    const double tflops = flops / stats.median_ms / 1e9;

    std::cout << "[cublas dtrsm] m: " << m << ", n: " << n
              << ", side: " << bench::side_str(side)
              << ", uplo: " << bench::uplo_str(uplo)
              << ", trans: " << bench::trans_str(trans)
              << ", diag: " << bench::diag_str(diag)
              << ", math: " << bench::math_mode_str(cfg.math_mode)
              << ", l2_flush: " << (flusher.active() ? "on" : "off")
              << ", " << bench::format_latency_stats(stats)
              << ", Effective TFLOPS: " << std::fixed << std::setprecision(2) << tflops
              << " TFLOPS" << std::endl;

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_B_init));

    return EXIT_SUCCESS;
}
