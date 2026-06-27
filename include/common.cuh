// ============================================================================
//  common.cuh
// ----------------------------------------------------------------------------
//  PURPOSE
//      This header is the "foundation layer" that every other file in the
//      project includes. It centralises three things that we would otherwise
//      have to repeat everywhere:
//
//          1. The standard C/C++ and CUDA headers we always need.
//          2. A robust error-checking macro (CUDA_CHECK) so that *every* CUDA
//             API call is validated. On the GPU, an unchecked error early in
//             the program often shows up much later as garbage data or a crash
//             with a confusing message. Checking immediately is the single most
//             valuable debugging habit in CUDA programming.
//          3. A small set of convenience helpers (timing, ceil-division) that
//             are used by many kernels and host functions.
//
//  WHY A .cuh FILE?
//      The ".cuh" extension is the conventional name for a "CUDA header".
//      It is just a normal header file, but the name signals to a human reader
//      (and to some build systems) that it contains CUDA-specific code such as
//      __device__ / __host__ qualifiers. We mark inline helpers with those
//      qualifiers so they can be compiled into BOTH the CPU code and the GPU
//      code from a single definition.
//
//  MENTAL MODEL OF A CUDA PROGRAM (for newcomers)
//      A CUDA program has two "worlds":
//          * The HOST   = the CPU and its RAM.
//          * The DEVICE = the GPU and its on-board VRAM (8 GB on an RTX 2080S).
//      You cannot directly dereference a device pointer on the host, nor a host
//      pointer on the device. Data must be copied across the PCIe bus with
//      cudaMemcpy. Functions are tagged:
//          __host__   -> compiled for the CPU (the default).
//          __global__ -> a "kernel": called from the host, runs on the device.
//          __device__ -> a helper that runs on the device, called from kernels.
//      A function may be tagged __host__ __device__ to compile for both.
// ============================================================================

#pragma once  // Ensure this header is textually included at most once per
              // translation unit, even if several files #include it.

// ---- Standard library headers -------------------------------------------------
#include <cstdint>   // Fixed-width integer types: uint32_t, uint64_t, int32_t ...
                     // We use these everywhere because cryptography cares about
                     // the EXACT number of bits in a value (e.g. a coefficient
                     // mod q must fit in 32 bits), and "int"/"long" sizes vary
                     // between platforms.
#include <cstdio>    // printf / fprintf for logging and error messages.
#include <cstdlib>   // exit, malloc/free, EXIT_FAILURE.
#include <cstring>   // memset / memcpy on host buffers.

// ---- CUDA runtime header ------------------------------------------------------
#include <cuda_runtime.h>  // The CUDA Runtime API: cudaMalloc, cudaMemcpy,
                           // cudaDeviceSynchronize, cudaEvent_t, etc. This is
                           // the higher-level of the two CUDA host APIs (the
                           // other being the lower-level "Driver API"). The
                           // Runtime API is what almost all CUDA code uses.

// ============================================================================
//  CUDA_CHECK : verify the return code of a CUDA Runtime API call.
// ----------------------------------------------------------------------------
//  Almost every cuda* function returns a cudaError_t. cudaSuccess (== 0) means
//  "ok". Anything else is a problem (out of memory, invalid argument, a kernel
//  that crashed earlier, ...). This macro wraps a call, inspects the result,
//  and aborts with a precise file/line message if it failed.
//
//  The "do { ... } while(0)" wrapper is a classic C idiom: it turns the macro
//  body into a single statement so that the macro behaves correctly even when
//  used without braces, e.g.  if (cond) CUDA_CHECK(foo()); else bar();
// ============================================================================
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _cuda_check_err = (call);                                   \
        if (_cuda_check_err != cudaSuccess) {                                   \
            fprintf(stderr,                                                     \
                    "[CUDA ERROR] %s:%d: '%s' failed -> %s (%d)\n",            \
                    __FILE__, __LINE__, #call,                                  \
                    cudaGetErrorString(_cuda_check_err),                        \
                    (int)_cuda_check_err);                                      \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ============================================================================
//  CUDA_CHECK_KERNEL : verify that the most recent kernel launch succeeded.
// ----------------------------------------------------------------------------
//  Kernel launches (the  myKernel<<<grid, block>>>(...)  syntax) do NOT return
//  a cudaError_t. Errors surface in two separate ways:
//      * "Launch errors" (e.g. too many threads requested) are reported by
//        cudaGetLastError() immediately after the launch.
//      * "Execution errors" (e.g. an illegal memory access inside the kernel)
//        are asynchronous and only observed once we synchronise with the device
//        via cudaDeviceSynchronize().
//  This macro checks both, so a misbehaving kernel is caught right away during
//  development. (In a high-performance release build you might remove the
//  synchronise to allow the CPU and GPU to overlap; for a teaching project,
//  correctness and clear errors win.)
// ============================================================================
#define CUDA_CHECK_KERNEL()                                                     \
    do {                                                                        \
        CUDA_CHECK(cudaGetLastError());                                         \
        CUDA_CHECK(cudaDeviceSynchronize());                                    \
    } while (0)

// ============================================================================
//  ceil_div : integer ceiling division, i.e. ceil(a / b) for non-negative a.
// ----------------------------------------------------------------------------
//  This is THE most common arithmetic in CUDA launch configuration. To process
//  N elements with blocks of B threads each, you need ceil(N / B) blocks so
//  that no element is left out (the last block may be partially idle, which is
//  why kernels always guard with "if (index < N) return;"). Plain (a / b)
//  would round down and drop the final partial block.
// ----------------------------------------------------------------------------
//  Tagged __host__ __device__ so it can be used both when configuring a launch
//  on the CPU and inside device code if ever needed.
// ============================================================================
__host__ __device__ __forceinline__ int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// ============================================================================
//  CudaTimer : a tiny RAII-style helper to measure GPU execution time.
// ----------------------------------------------------------------------------
//  GPU work is asynchronous, so timing it with a CPU clock is unreliable. The
//  correct tool is a pair of CUDA "events" recorded into the GPU's command
//  stream; the elapsed time between them is measured by the device itself.
//
//  Usage:
//      CudaTimer t; t.start();
//      myKernel<<<...>>>(...);
//      float ms = t.stop();   // milliseconds spent on the GPU
// ============================================================================
struct CudaTimer {
    cudaEvent_t begin_event;  // Marks the start point in the GPU stream.
    cudaEvent_t end_event;    // Marks the end point in the GPU stream.

    CudaTimer() {
        // cudaEventCreate allocates a lightweight timestamp object on the GPU.
        CUDA_CHECK(cudaEventCreate(&begin_event));
        CUDA_CHECK(cudaEventCreate(&end_event));
    }

    ~CudaTimer() {
        // Always release GPU resources we created. Forgetting this leaks event
        // handles; harmless for a short demo but bad practice to teach.
        cudaEventDestroy(begin_event);
        cudaEventDestroy(end_event);
    }

    // Record the "start" timestamp into the default stream (stream 0).
    void start() { CUDA_CHECK(cudaEventRecord(begin_event)); }

    // Record "stop", wait for the GPU to reach it, and return elapsed ms.
    float stop() {
        CUDA_CHECK(cudaEventRecord(end_event));
        // Block the CPU until the GPU has actually finished everything up to
        // end_event; only then is the timestamp meaningful.
        CUDA_CHECK(cudaEventSynchronize(end_event));
        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin_event, end_event));
        return milliseconds;
    }
};
