cmake_minimum_required(VERSION 3.12)
project(NeuroCore-HPC LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# First define the executable
add_executable(NeuroCore-HPC
    src/main.cpp
    src/Kernels.cpp
)

# Then specify include directories
target_include_directories(NeuroCore-HPC PRIVATE include)

# Compiler flags for maximum performance and SIMD
if(MSVC)
    # MSVC uses /arch:AVX2 for AVX2 + FMA, /fp:fast for faster math
    target_compile_options(NeuroCore-HPC PRIVATE /arch:AVX2 /fp:fast /O2)
else()
    target_compile_options(NeuroCore-HPC PRIVATE -O3 -mavx2 -mfma)
endif()