#pragma once

#include <cstddef>

namespace NeuroCore {

// Naive triple-loop matmul (baseline)
void matmul_naive(const float* A, const float* B, float* C,
                  std::size_t M, std::size_t N, std::size_t K) noexcept;

// SIMD AVX-256 matmul (correct + stable version)
void matmul_simd(const float* A, const float* B, float* C,
                 std::size_t M, std::size_t N, std::size_t K) noexcept;

// ReLU activation
void relu_activation(float* data, std::size_t size) noexcept;

} // namespace NeuroCore