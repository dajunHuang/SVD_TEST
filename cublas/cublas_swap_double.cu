#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "bench_utils.h"

namespace {

void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [m n nb] [options]\n"
              << bench::common_options_help(/*allow_beta=*/false);
}

std::vector<int> generate_pivot_indices(int nb, int m) {
    std::mt19937 rng(3000U);
    std::vector<int> ipiv(static_cast<size_t>(nb), 0);
    if (m <= 1) {
        return ipiv;
    }
    for (int i = 0; i < nb; ++i) {
        if (i < m - 1) {
            std::uniform_int_distribution<int> dist(i + 1, m - 1);
            ipiv[static_cast<size_t>(i)] = dist(rng);
        } else {
            std::uniform_int_distribution<int> dist(0, m - 2);
            ipiv[static_cast<size_t>(i)] = dist(rng);
        }
    }
    return ipiv;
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

    int m = 16384, n = 16384, nb = 1024;
    if ((!pos.empty() && pos.size() != 3) ||
        (pos.size() == 3 &&
         (!bench::parse_positive_int(pos[0], m) || !bench::parse_positive_int(pos[1], n) ||
          !bench::parse_positive_int(pos[2], nb)))) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    if (nb > m) {
        std::cerr << "Error: nb (" << nb << ") must be <= m (" << m << ")" << std::endl;
        return EXIT_FAILURE;
    }

    const int lda = m;
    size_t a_elems = 0;
    if (!bench::safe_matrix_elements<double>(lda, n, a_elems)) {
        std::cerr << "Matrix allocation size is too large" << std::endl;
        return EXIT_FAILURE;
    }

    const std::vector<int> h_ipiv = generate_pivot_indices(nb, m);

    bench::Context ctx(cfg.math_mode);

    double *d_A_init = nullptr, *d_A = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A_init), sizeof(double) * a_elems));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_A), sizeof(double) * a_elems));
    bench::fill_uniform(d_A_init, a_elems, ctx.stream, 3000ULL);

    bench::L2Flusher flusher(cfg.l2_flush);

    auto pre_iter = [&]() {
        CUDA_CHECK(cudaMemcpyAsync(d_A, d_A_init, sizeof(double) * a_elems,
                                   cudaMemcpyDeviceToDevice, ctx.stream));
    };
    auto op = [&]() {
        for (int i = 0; i < nb; ++i) {
            const int target = h_ipiv[static_cast<size_t>(i)];
            CUBLAS_CHECK(cublasDswap(ctx.handle, n, d_A + i, lda, d_A + target, lda));
        }
    };

    const bench::Stats stats = bench::run_benchmark(ctx.stream, cfg, flusher, op, pre_iter);
    if (!bench::check_finite_sample(d_A, a_elems, ctx.stream)) {
        std::cerr << "Warning: non-finite values detected in output A!" << std::endl;
    }

    // Each row swap reads and writes 2 * n elements -> 4 * n * sizeof(double) bytes.
    const double total_bytes = 4.0 * static_cast<double>(nb) * n * sizeof(double);
    const double bw_gbps = total_bytes / stats.median_ms / 1e6;

    std::cout << "[cublas dswap] m: " << m << ", n: " << n << ", nb: " << nb
              << ", l2_flush: " << (flusher.active() ? "on" : "off")
              << ", " << bench::format_latency_stats(stats)
              << ", Effective Bandwidth: " << std::fixed << std::setprecision(2) << bw_gbps
              << " GB/s" << std::endl;

    CUDA_CHECK(cudaFree(d_A_init));
    CUDA_CHECK(cudaFree(d_A));

    return EXIT_SUCCESS;
}
