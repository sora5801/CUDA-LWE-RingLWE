// ============================================================================
//  rng.cu  -  Implementation of the parallel array-filling RNG launchers.
// ----------------------------------------------------------------------------
//  The heavy lifting (the actual random math) lives as inline device functions
//  in include/rng.cuh. This file only provides:
//      * three small KERNELS, each of which assigns one output element to one
//        GPU thread and calls the matching inline sampler;
//      * three HOST wrapper functions that compute a launch configuration and
//        fire the kernel.
//
//  WHY ONE THREAD PER ELEMENT?
//      Sampling element i is completely independent of element j thanks to the
//      counter-based design (each uses counter = its own index). That is the
//      ideal shape for a GPU: "embarrassingly parallel", no communication, no
//      synchronisation. We launch ceil(count / BLOCK) blocks of BLOCK threads
//      and let the hardware schedule them.
// ============================================================================

#include "rng.cuh"
#include "common.cuh"

// A standard 1-D thread-block size. 256 is a sweet spot on most NVIDIA GPUs:
// large enough to hide memory latency, small enough to allow many blocks to be
// resident on a streaming multiprocessor at once.
#define RNG_BLOCK 256

// ----------------------------------------------------------------------------
//  Kernel: fill an array with uniform values in [0, q).
// ----------------------------------------------------------------------------
//  The launch creates (possibly) more threads than elements because the block
//  count is rounded up. The guard `if (i < count)` makes every surplus thread
//  in the final block do nothing, which is the standard CUDA bounds pattern.
// ----------------------------------------------------------------------------
__global__ void kernel_fill_uniform(uint32_t* out, int count, uint32_t q,
                                    uint64_t seed, uint64_t stream) {
    // Global element index = which block we are in, times block width, plus our
    // lane within the block.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = rng_uniform_modq(seed, stream, (uint64_t)i, q);
    }
}

// ----------------------------------------------------------------------------
//  Kernel: fill an array with discrete-Gaussian noise, already reduced into Z_q.
// ----------------------------------------------------------------------------
__global__ void kernel_fill_gaussian(uint32_t* out, int count, uint32_t q,
                                     double sigma, uint64_t seed,
                                     uint64_t stream) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        int32_t e = rng_gaussian_int(seed, stream, (uint64_t)i, sigma);
        out[i] = to_modq_signed(e, q);   // store -1 as q-1, etc.
    }
}

// ----------------------------------------------------------------------------
//  Kernel: fill an array with uniform bits in {0, 1}.
// ----------------------------------------------------------------------------
__global__ void kernel_fill_binary(uint32_t* out, int count,
                                   uint64_t seed, uint64_t stream) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = rng_bit(seed, stream, (uint64_t)i);
    }
}

// ============================================================================
//  HOST WRAPPERS
//  Each computes the number of blocks needed and launches its kernel, then
//  checks for launch/exec errors via CUDA_CHECK_KERNEL (defined in common.cuh).
// ============================================================================

void rng_fill_uniform(uint32_t* d_out, int count, uint32_t q,
                      uint64_t seed, uint64_t stream) {
    int blocks = ceil_div(count, RNG_BLOCK);
    kernel_fill_uniform<<<blocks, RNG_BLOCK>>>(d_out, count, q, seed, stream);
    CUDA_CHECK_KERNEL();
}

void rng_fill_gaussian(uint32_t* d_out, int count, uint32_t q, double sigma,
                       uint64_t seed, uint64_t stream) {
    int blocks = ceil_div(count, RNG_BLOCK);
    kernel_fill_gaussian<<<blocks, RNG_BLOCK>>>(d_out, count, q, sigma,
                                                seed, stream);
    CUDA_CHECK_KERNEL();
}

void rng_fill_binary(uint32_t* d_out, int count,
                     uint64_t seed, uint64_t stream) {
    int blocks = ceil_div(count, RNG_BLOCK);
    kernel_fill_binary<<<blocks, RNG_BLOCK>>>(d_out, count, seed, stream);
    CUDA_CHECK_KERNEL();
}
