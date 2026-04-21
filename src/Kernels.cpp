#include "NeuroCore/Kernels.hpp"
#include <immintrin.h>   // AVX intrinsics

namespace NeuroCore {

// ------------------------------------------------------------
// Naive baseline
// ------------------------------------------------------------
void matmul_naive(const float* A, const float* B, float* C,
                  std::size_t M, std::size_t N, std::size_t K) noexcept {
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < K; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// ------------------------------------------------------------
// SIMD Matmul (CORRECT + STABLE)
// ------------------------------------------------------------
void matmul_simd(const float* A, const float* B, float* C,
                 std::size_t M, std::size_t N, std::size_t K) noexcept {

    // Initialize output
    for (std::size_t i = 0; i < M * N; ++i)
        C[i] = 0.0f;

    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {

            __m256 a_broadcast = _mm256_set1_ps(A[i * K + k]);

            std::size_t j = 0;

            // Vectorized loop
            for (; j + 8 <= N; j += 8) {
                __m256 b_vec = _mm256_loadu_ps(&B[k * N + j]);
                __m256 c_vec = _mm256_loadu_ps(&C[i * N + j]);

                __m256 prod = _mm256_mul_ps(a_broadcast, b_vec);
                c_vec = _mm256_add_ps(c_vec, prod);

                _mm256_storeu_ps(&C[i * N + j], c_vec);
            }

            // Remainder
            for (; j < N; ++j) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

// ------------------------------------------------------------
// ReLU Activation
// ------------------------------------------------------------
void relu_activation(float* data, std::size_t size) noexcept {
    const __m256 zero = _mm256_setzero_ps();

    std::size_t i = 0;

    for (; i + 8 <= size; i += 8) {
        __m256 x = _mm256_loadu_ps(&data[i]);
        __m256 result = _mm256_max_ps(x, zero);
        _mm256_storeu_ps(&data[i], result);
    }

    for (; i < size; ++i) {
        if (data[i] < 0.0f)
            data[i] = 0.0f;
    }
}

} // namespace NeuroCore