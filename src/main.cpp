#include "NeuroCore/Allocator.hpp"
#include "NeuroCore/Tensor.hpp"
#include "NeuroCore/Kernels.hpp"

#include <iostream>
#include <iomanip>
#include <random>
#include <chrono>
#include <cmath>

using namespace NeuroCore;

// ---------------------------------------------------------------------
// Helper: fill tensor with random floats in [-1, 1]
// ---------------------------------------------------------------------
void random_fill(Tensor& t, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (std::size_t i = 0; i < t.rows(); ++i) {
        for (std::size_t j = 0; j < t.cols(); ++j) {
            t.at(i, j) = dist(rng);
        }
    }
}

// ---------------------------------------------------------------------
// Check correctness: maximum relative error between two tensors
// ---------------------------------------------------------------------
bool verify(const Tensor& C_simd, const Tensor& C_naive, float eps = 1e-5f) {
    if (C_simd.rows() != C_naive.rows() || C_simd.cols() != C_naive.cols())
        return false;
    float max_err = 0.0f;
    for (std::size_t i = 0; i < C_simd.rows(); ++i) {
        for (std::size_t j = 0; j < C_simd.cols(); ++j) {
            float v_simd = C_simd.at(i, j);
            float v_naive = C_naive.at(i, j);
            float err = std::abs(v_simd - v_naive);
            if (err > max_err) max_err = err;
        }
    }
    if (max_err > eps) {
        std::cerr << "Verification failed! Max error = " << max_err << std::endl;
        return false;
    }
    std::cout << "Verification passed. Max error = " << max_err << std::endl;
    return true;
}

// ---------------------------------------------------------------------
// Benchmark: measure GFLOPS of a matmul kernel
// ---------------------------------------------------------------------
double benchmark_matmul(const char* name,
                        void (*kernel)(const float*, const float*, float*, std::size_t, std::size_t, std::size_t),
                        const Tensor& A, const Tensor& B, Tensor& C,
                        std::size_t M, std::size_t N, std::size_t K,
                        int warmup = 2, int repeats = 5)
{
    // Warm‑up runs
    for (int i = 0; i < warmup; ++i) {
        kernel(A.data(), B.data(), C.data(), M, N, K);
    }

    // Timed runs
    double total_time = 0.0;
    for (int i = 0; i < repeats; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        kernel(A.data(), B.data(), C.data(), M, N, K);
        auto end = std::chrono::high_resolution_clock::now();
        total_time += std::chrono::duration<double>(end - start).count();
    }
    double avg_time = total_time / repeats;

    // GFLOPS = 2 * M * N * K / time (in seconds) / 1e9
    double gflops = 2.0 * M * N * K / avg_time / 1e9;
    std::cout << std::setw(12) << name << " : " << std::fixed << std::setprecision(2)
              << avg_time * 1000 << " ms, " << std::setprecision(2) << gflops << " GFLOPS\n";
    return gflops;
}

// ---------------------------------------------------------------------
int main() {
    std::cout << "NeuroCore-HPC Benchmark Suite\n"
              << "==============================\n\n";

    // Matrix dimensions (square for simplicity)
    constexpr std::size_t M = 256;
    constexpr std::size_t N = 256;
    constexpr std::size_t K = 256;
    constexpr std::size_t total_elements = M * N + M * K + K * N; // A, B, C_simd, C_naive
    constexpr std::size_t bytes_needed = total_elements * sizeof(float) + 1024 * 1024; // margin

    // Create arena (enough for all tensors)
    ArenaAllocator arena(bytes_needed);

    // Allocate tensors
    Tensor A(arena, M, K);
    Tensor B(arena, K, N);
    Tensor C_simd(arena, M, N);
    Tensor C_naive(arena, M, N);

    // Fill with random data
    std::random_device rd;
    std::mt19937 rng(rd());
    random_fill(A, rng);
    random_fill(B, rng);

    std::cout << "Matrix size: " << M << "x" << K << " * " << K << "x" << N << "\n\n";

    // Verify correctness
    std::cout << "--- Correctness check ---\n";
    matmul_naive(A.data(), B.data(), C_naive.data(), M, N, K);
    matmul_simd(A.data(), B.data(), C_simd.data(), M, N, K);
    verify(C_simd, C_naive);

    std::cout << "\n--- Performance (GFLOPS) ---\n";
    // Re‑run to reset C_simd (C_naive remains untouched, but we use fresh run)
    benchmark_matmul("Naive", matmul_naive, A, B, C_naive, M, N, K);
    benchmark_matmul("SIMD Tiled", matmul_simd, A, B, C_simd, M, N, K);

    // Optional: test ReLU (just to show it works)
    std::cout << "\n--- ReLU activation test (first 16 elements) ---\n";
    Tensor X(arena, 1, 16);
    for (std::size_t i = 0; i < X.size(); ++i) {
        X.data()[i] = static_cast<float>(static_cast<int>(i) - 8); // -8 .. 7
        std::cout << std::setw(4) << X.data()[i] << " ";
    }
    std::cout << "\nAfter ReLU:\n";
    relu_activation(X.data(), X.size());
    for (std::size_t i = 0; i < X.size(); ++i) {
        std::cout << std::setw(4) << X.data()[i] << " ";
    }
    std::cout << "\n";

    return 0;
}