# NeuroCore-HPC

> High-performance CPU matrix multiply using AVX2 intrinsics, plus a branchless ReLU.

This repository contains a small benchmark demonstrating a hand-optimized AVX2 SIMD
implementation of matrix multiplication and a ReLU activation. It is written in
portable C++17 and uses a simple arena allocator and 32-byte aligned tensors for
maximum SIMD throughput.

## Highlights
- Correct, vectorized AVX2 matmul (`matmul_simd`) with same results as naive.
- ReLU activation implemented branchlessly using `_mm256_max_ps`.
- Arena allocator and 32-byte alignment to ensure optimal AVX loads/stores.
- CMake-based build; MSVC and GCC/Clang flags already set in `CMakeLists.txt`.

## Performance (example)
- Naive → ~0.08 GFLOPS
- SIMD → ~1.36 GFLOPS

That is roughly a ~17x speedup in this microbenchmark on AVX2-capable hardware.

## Files
- `CMakeLists.txt` — build config and compiler flags for AVX2
- `include/NeuroCore/Allocator.hpp` — arena allocator (32-byte aligned)
- `include/NeuroCore/Tensor.hpp` — small row-major tensor wrapper
- `include/NeuroCore/Kernels.hpp` — kernel declarations
- `src/Kernels.cpp` — naive + AVX2 SIMD matmul and ReLU
- `src/main.cpp` — benchmark, verification and small demo

## Build

Requirements: `cmake` >= 3.12, a compiler with AVX2 support (Intel/AMD CPU with AVX2).

Linux / macOS (GCC or Clang):

```
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j$(nproc)
./NeuroCore-HPC
```

Windows (Visual Studio generator):

```
mkdir build
cd build
cmake -G "Visual Studio 17 2022" -A x64 -S .. -B .
cmake --build . --config Release
.\Release\NeuroCore-HPC.exe
```

Notes:
- The project already adds the recommended compile options: `/arch:AVX2 /fp:fast` for MSVC and
  `-O3 -mavx2 -mfma` for GCC/Clang in `CMakeLists.txt`.
- Ensure your CPU supports AVX2 before running the SIMD kernel.

## How it works (brief)
- Kernel loop order: for each output row `i`, iterate over `k`, broadcast `A[i,k]` and
  vector-multiply a contiguous `B[k, j .. j+7]` slice, accumulating into `C[i, j .. j+7]`.
- Uses `_mm256_set1_ps` (broadcast), `_mm256_loadu_ps`/`_mm256_storeu_ps` (loads/stores),
  and `_mm256_mul_ps` / `_mm256_add_ps` for fused vector work.
- The ReLU uses `_mm256_max_ps(x, zero)` — branchless and vectorized.

## Interview talking points
- Data-Level Parallelism: processing 8 floats per AVX2 register.
- Register utilization: broadcasting scalars into registers to avoid scalar stores/loads.
- Memory throughput: contiguous loads with `loadu` and 32-byte alignment for cache-friendly access.
- Branch elimination: ReLU is implemented with a single vector max instruction.
- Arithmetic intensity: increases FLOPs per memory access, which is why SIMD wins.

## Verify & Benchmark
The `src/main.cpp` performs a correctness check (max error) and prints per-kernel GFLOPS.

## GitHub / push tips
1. Create a repo on GitHub (or use `gh repo create`).
2. Ignore build artifacts (see `.gitignore`).
3. Initial push example:

```
git init
git add .
git commit -m "Initial commit: add NeuroCore-HPC SIMD matmul"
git remote add origin <your-repo-url>
git branch -M main
git push -u origin main
```

## License
No license file is included by default. Add `LICENSE` (for example MIT) if you want
to make this repo public with explicit reuse terms.

---

If you want, I can also add an `LICENSE` file, create the initial commit, and push
to a GitHub repo for you.
