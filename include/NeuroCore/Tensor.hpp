#pragma once

#include "Allocator.hpp"
#include <cstddef>
#include <cstring>
#include <stdexcept>

namespace NeuroCore {

/**
 * Row‑major tensor with explicit 32‑byte alignment for SIMD.
 * All memory is provided by an ArenaAllocator – no `new` or `std::vector` inside inference.
 */
class Tensor {
public:
    Tensor() noexcept
        : m_data(nullptr), m_rows(0), m_cols(0)
    {}

    Tensor(ArenaAllocator& arena, std::size_t rows, std::size_t cols)
        : m_rows(rows), m_cols(cols)
    {
        const std::size_t num_elements = rows * cols;
        const std::size_t size_bytes = num_elements * sizeof(float);

        // [INTERVIEW TALKING POINT]: 32‑byte alignment ensures AVX loads/stores are optimal
        // and never cross cache line boundaries.
        m_data = static_cast<float*>(arena.allocate(size_bytes, 32));
        if (!m_data) {
            throw std::bad_alloc();
        }
    }

    // No deep copy – tensor is non‑copyable (move only)
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    Tensor(Tensor&& other) noexcept
        : m_data(std::exchange(other.m_data, nullptr))
        , m_rows(std::exchange(other.m_rows, 0))
        , m_cols(std::exchange(other.m_cols, 0))
    {}

    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            m_data = std::exchange(other.m_data, nullptr);
            m_rows = std::exchange(other.m_rows, 0);
            m_cols = std::exchange(other.m_cols, 0);
        }
        return *this;
    }

    // Element access (row‑major)
    float& at(std::size_t row, std::size_t col) noexcept {
        return m_data[row * m_cols + col];
    }
    const float& at(std::size_t row, std::size_t col) const noexcept {
        return m_data[row * m_cols + col];
    }

    // Raw pointer for kernel access
    float* data() noexcept { return m_data; }
    const float* data() const noexcept { return m_data; }

    std::size_t rows() const noexcept { return m_rows; }
    std::size_t cols() const noexcept { return m_cols; }
    std::size_t size() const noexcept { return m_rows * m_cols; }

    // Fill the entire tensor with a constant value
    void fill(float value) noexcept {
        for (std::size_t i = 0; i < size(); ++i) {
            m_data[i] = value;
        }
    }

private:
    float* m_data;
    std::size_t m_rows;
    std::size_t m_cols;
};

} // namespace NeuroCore