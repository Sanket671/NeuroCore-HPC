#pragma once

#include <cstddef>
#include <new>
#include <utility>
#include <stdexcept>
#include <memory>          // for std::align

#ifdef _WIN32
#include <malloc.h>        // _aligned_malloc, _aligned_free
#else
#include <cstdlib>         // std::aligned_alloc, std::free
#endif

namespace NeuroCore {

/**
 * Arena allocator: pre‑allocates a large block of memory and serves
 * aligned allocations from it. No dynamic allocations after construction.
 * All memory is freed when the arena is destroyed.
 */
class ArenaAllocator {
public:
    // [INTERVIEW TALKING POINT]: using aligned_alloc (or _aligned_malloc on Windows)
    // guarantees 32‑byte alignment for the whole block, enabling SIMD loads/stores.
    explicit ArenaAllocator(std::size_t total_bytes)
        : m_total(total_bytes)
        , m_used(0)
    {
        if (total_bytes == 0)
            throw std::bad_alloc();

        std::size_t alignment = 32;
        // Ensure total_bytes is a multiple of alignment (required on some platforms)
        std::size_t size_aligned = ((total_bytes + alignment - 1) / alignment) * alignment;

#ifdef _WIN32
        m_buffer = _aligned_malloc(size_aligned, alignment);
#else
        m_buffer = std::aligned_alloc(alignment, size_aligned);
#endif
        if (!m_buffer)
            throw std::bad_alloc();
    }

    // Non‑copyable, movable
    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;
    ArenaAllocator(ArenaAllocator&& other) noexcept
        : m_buffer(std::exchange(other.m_buffer, nullptr))
        , m_total(std::exchange(other.m_total, 0))
        , m_used(std::exchange(other.m_used, 0))
    {}

    ArenaAllocator& operator=(ArenaAllocator&& other) noexcept {
        if (this != &other) {
#ifdef _WIN32
            _aligned_free(m_buffer);
#else
            std::free(m_buffer);
#endif
            m_buffer = std::exchange(other.m_buffer, nullptr);
            m_total = std::exchange(other.m_total, 0);
            m_used = std::exchange(other.m_used, 0);
        }
        return *this;
    }

    ~ArenaAllocator() {
#ifdef _WIN32
        _aligned_free(m_buffer);
#else
        std::free(m_buffer);
#endif
    }

    // Allocate a block of `size` bytes with given alignment (must be power of two).
    // Returns nullptr if out of memory.
    void* allocate(std::size_t size, std::size_t alignment = alignof(std::max_align_t)) noexcept {
        // Align the current offset forward
        std::size_t space = m_total - m_used;
        void* current = static_cast<char*>(m_buffer) + m_used;
        if (std::align(alignment, size, current, space)) {
            m_used = static_cast<char*>(current) - static_cast<char*>(m_buffer) + size;
            return current;
        }
        return nullptr; // not enough space
    }

    // Reset the arena – all previously allocated memory becomes reusable.
    void reset() noexcept {
        m_used = 0;
    }

    std::size_t used() const noexcept { return m_used; }
    std::size_t total() const noexcept { return m_total; }

private:
    void* m_buffer;
    std::size_t m_total;
    std::size_t m_used;
};

} // namespace NeuroCore