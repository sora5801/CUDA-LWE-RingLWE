# =============================================================================
#  CMakeLists.txt  -  Cross-platform build script (Windows + Linux).
# -----------------------------------------------------------------------------
#  CMake is a build-system GENERATOR: it reads this file and emits the native
#  build files for your platform (a Visual Studio solution, a Ninja build, or
#  Unix Makefiles). It is the most portable way to build a CUDA project, and on
#  Windows it can produce the very same kind of .sln that lives in vs/.
#
#  TYPICAL USAGE (from the repository root):
#       cmake -S . -B build                 # configure (auto-detects your GPU)
#       cmake --build build --config Release # compile
#       ./build/demo            (Linux)   or   build\Release\Demo.exe (Windows)
#       ./build/tests           (Linux)   or   build\Release\Tests.exe(Windows)
#
#  To target a specific GPU architecture explicitly, pass e.g.
#       cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75
#  (75 = Turing / RTX 20-series, 86 = Ampere / RTX 30, 89 = Ada / RTX 40).
# =============================================================================

cmake_minimum_required(VERSION 3.20)

# Declare a project that uses BOTH the C++ and the CUDA "languages". Naming CUDA
# here makes CMake locate nvcc and treat .cu files as CUDA automatically.
project(CUDA_LWE_RingLWE LANGUAGES CXX CUDA)

# --- Language standards ------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# --- Target GPU architecture -------------------------------------------------
# If the caller did not specify, default to "native": CMake detects the GPU in
# the build machine and compiles exactly for it. Override on the command line
# (see header) when building for a different card or for portability.
#
# IMPORTANT: the "native" keyword was only introduced in CMake 3.24. On 3.20-3.23
# it would be forwarded verbatim to nvcc (which rejects "arch=native") and the
# build would fail. So we only use "native" when CMake is new enough, and fall
# back to an explicit Turing (sm_75) target on older CMake. Change the fallback
# value, or pass -DCMAKE_CUDA_ARCHITECTURES=<arch>, to suit your GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
endif()

# --- Where to find the project headers --------------------------------------
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# --- The reusable library: the four scheme/support modules -------------------
# Building these once into a static library and linking both executables against
# it avoids compiling the same .cu files twice.
add_library(lwe_cuda STATIC
    src/rng.cu
    src/lwe.cu
    src/ntt.cu
    src/ringlwe.cu
)

# --- The demo executable -----------------------------------------------------
add_executable(demo demo/demo.cu)
target_link_libraries(demo PRIVATE lwe_cuda)

# --- The test executable -----------------------------------------------------
add_executable(tests tests/tests.cu)
target_link_libraries(tests PRIVATE lwe_cuda)

# --- Register the tests with CTest so `ctest` runs them ----------------------
enable_testing()
add_test(NAME correctness COMMAND tests)

# Friendly summary printed at configure time.
message(STATUS "CUDA-LWE-RingLWE configured.")
message(STATUS "  CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  Build with:  cmake --build <dir> --config Release")
