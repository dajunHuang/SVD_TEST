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
    std::cerr << "Usage: " << prog << " [n k nb] [options]\n"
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

    int n = 16384, k = 16384, nb = 512;
    if ((!pos.empty() && pos.size() != 3) ||
        (pos.size() == 3 &&
         (!bench::parse_positive_int(pos[0], n) || !bench::parse_positive_int(pos[1], k) ||
          !bench::parse_positive_int(pos[2], nb)))) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    if (nb > n) {
        std::cerr << "Error: nb (" << nb << ") must be <= n (" << n << ")" << std::endl;
        return EXIT_FAILURE;
    }
    if (n % nb != 0) {
        std::cerr << "Note: n (" << n << ") is not divisible by nb (" << nb
                  << "); benchmarking " << (n / nb) << " full diagonal blocks." << std::endl;
    }

    const int lda = n, ldc = n;
    const int batch_count = n / nb;

    size_t a_elems = 0, c_elems = 0;
    if (!bench::safe_matrix_elements<double>(lda, k, a_elems) ||
        !bench::safe_matrix_elements<double>(ldc, n, c_elems)) {
        std::cerr << "Matrix allocation size is too large" << std::endl;
        return EXIT_FAILURE;
    }

    const double alpha = 1.0;
    const double beta = cfg.beta;
    const long long strideA = static_cast<long long>(nb);
    const long long strideC =
        static_cast<long long>(nb) + static_cast<long long>(nb) * static_cast<long long>(ldc);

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

    auto loop_op = [&]() {
        for (int j = 0; j < batch_count; ++j) {
            const size_t a_off = static_cast<size_t>(j) * nb;
            const size_t c_off =
                static_cast<size_t>(j) * nb + static_cast<size_t>(j) * nb * static_cast<size_t>(ldc);
            CUBLAS_CHECK(cublasDgemm(ctx.handle, CUBLAS_OP_N, CUBLAS_OP_T, nb, nb, k, &alpha,
                                     d_A + a_off, lda, d_A + a_off, lda, &beta, d_C + c_off, ldc));
        }
    };

    auto strided_op = [&]() {
        CUBLAS_CHECK(cublasDgemmStridedBatched(ctx.handle, CUBLAS_OP_N, CUBLAS_OP_T, nb, nb, k,
                                               &alpha, d_A, lda, strideA, d_A, lda, strideA, &beta,
                                               d_C, ldc, strideC, batch_count));
    };

    const double flops = 2.0 * static_cast<double>(batch_count) * nb * nb * k;

    const bench::Stats loop_stats =
        bench::run_benchmark(ctx.stream, cfg, flusher, loop_op, pre_iter);
    if (!bench::check_finite_sample(d_C, c_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in loop dgemm output C!" << std::endl;
    }

    const bench::Stats batched_stats =
        bench::run_benchmark(ctx.stream, cfg, flusher, strided_op, pre_iter);
    if (!bench::check_finite_sample(d_C, c_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in strided batched dgemm output C!"
                  << std::endl;
    }

    auto print_result = [&](const char *label, const bench::Stats &s) {
        std::cout << label << " n: " << n << ", k: " << k << ", nb: " << nb
                  << ", batches: " << batch_count << ", beta: " << std::defaultfloat << beta
                  << ", math: " << bench::math_mode_str(cfg.math_mode)
                  << ", l2_flush: " << (flusher.active() ? "on" : "off")
                  << ", " << bench::format_latency_stats(s)
                  << ", Effective TFLOPS: " << std::fixed << std::setprecision(2)
                  << flops / s.median_ms / 1e9 << " TFLOPS" << std::defaultfloat << std::endl;
    };

    print_result("[cublas loop dgemm]           ", loop_stats);
    print_result("[cublas strided_batched dgemm]", batched_stats);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_C));
    if (d_C_init != nullptr) {
        CUDA_CHECK(cudaFree(d_C_init));
    }

    return EXIT_SUCCESS;
}
