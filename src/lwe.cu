// ============================================================================
//  lwe.cu  -  GPU implementation of Regev's plain-LWE public-key encryption.
// ----------------------------------------------------------------------------
//  This file contains:
//      * four CUDA kernels (keygen-b, encrypt-U, encrypt-v, decrypt), and one
//        small kernel for the homomorphic-addition bonus;
//      * the host orchestration functions declared in include/lwe.cuh, which
//        allocate device memory, draw randomness, launch the kernels, and move
//        results back to the CPU.
//
//  Read this together with lwe.cuh, which states the math and the memory
//  layouts. Here we focus on HOW each step is parallelised.
// ============================================================================

#include "lwe.cuh"
#include "common.cuh"
#include "modarith.cuh"
#include "rng.cuh"

// Block size for the simple 1-D kernels (keygen rows, v entries, decrypt bits).
#define LWE_BLOCK 256
// For the 2-D U kernel we make threads vary over the coordinate index k along
// x (so consecutive threads read consecutive columns of A -> coalesced loads)
// and over the ciphertext index j along y.
#define LWE_TILE_X 128

// ============================================================================
//  KERNEL 1 - keygen: compute b = A*s + e, one thread per row i of A.
// ----------------------------------------------------------------------------
//  b[i] = ( sum over k of A[i][k]*s[k] ) + e[i]   (all mod q)
//  Each thread owns one row, walks the n columns accumulating the dot product,
//  then adds that row's pre-sampled error. The row's n elements A[i*n + k] are
//  contiguous, so each thread streams through memory nicely; different threads
//  (different i) start n apart, which is fine for this one-time setup step.
// ============================================================================
__global__ void kernel_lwe_keygen_b(const uint32_t* __restrict__ A,
                                     const uint32_t* __restrict__ s,
                                     const uint32_t* __restrict__ e,
                                     uint32_t* __restrict__ b,
                                     int n, int m, uint32_t q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // which row / sample
    if (i >= m) return;

    uint32_t acc = 0;
    for (int k = 0; k < n; ++k) {
        // acc += A[i][k] * s[k]   (mod q); widen the index to size_t for safety
        acc = mod_add(acc, mod_mul(A[(size_t)i * n + k], s[k], q), q);
    }
    b[i] = mod_add(acc, e[i], q);   // add this equation's noise
}

// ============================================================================
//  KERNEL 2 - encrypt, vector part: U = A^T R, one thread per entry U[k][j].
// ----------------------------------------------------------------------------
//  U[k][j] = sum over i of A[i][k] * R[i][j]   (mod q)
//      k  (coordinate, 0..n-1)        -> threadIdx.x + block-row  (fast-varying)
//      j  (which ciphertext, 0..N-1)  -> blockIdx.x
//  GRID-DIMENSION CHOICE: we deliberately put the (potentially huge) ciphertext
//  index j on grid.x and the coordinate-tiles on grid.y. gridDim.y and .z are
//  capped at 65535 on all NVIDIA GPUs, while gridDim.x reaches 2^31-1; mapping
//  num_bits to .x lets us encrypt very large messages in one launch. (An
//  earlier version mapped j to grid.y and broke for num_bits > 65535.)
//  COALESCING is unchanged: threadIdx.x still maps to consecutive k, so the
//  warp's reads of A[i*n + k] hit ADJACENT addresses (one coalesced 128-byte
//  load), while R[i*N + j] is identical across the warp (j fixed) and broadcast.
//  Index products are widened to size_t so they never overflow 32 bits even when
//  the matrices are large (the host allocations are already sized with size_t).
// ============================================================================
__global__ void kernel_lwe_encrypt_U(const uint32_t* __restrict__ A,
                                      const uint32_t* __restrict__ R,
                                      uint32_t* __restrict__ U,
                                      int n, int m, int num_bits, uint32_t q) {
    int k = blockIdx.y * blockDim.x + threadIdx.x;  // coordinate within u
    int j = blockIdx.x;                             // which ciphertext / bit
    if (k >= n || j >= num_bits) return;

    uint32_t acc = 0;
    for (int i = 0; i < m; ++i) {
        // A[i][k] = A[i*n + k]; R[i][j] = R[i*num_bits + j]
        size_t a_idx = (size_t)i * n + k;
        size_t r_idx = (size_t)i * num_bits + j;
        acc = mod_add(acc, mod_mul(A[a_idx], R[r_idx], q), q);
    }
    U[(size_t)k * num_bits + j] = acc;
}

// ============================================================================
//  KERNEL 3 - encrypt, scalar part: v[j] = b^T r_j + msg[j]*floor(q/2).
// ----------------------------------------------------------------------------
//  One thread per ciphertext j. It accumulates b[i]*R[i][j] over all m rows,
//  then adds the encoded message bit. floor(q/2) places a 1-bit halfway around
//  the modulus from a 0-bit, maximising the noise margin between them.
// ============================================================================
__global__ void kernel_lwe_encrypt_v(const uint32_t* __restrict__ b,
                                      const uint32_t* __restrict__ R,
                                      const uint32_t* __restrict__ msg,
                                      uint32_t* __restrict__ v,
                                      int m, int num_bits, uint32_t q) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // which ciphertext / bit
    if (j >= num_bits) return;

    uint32_t acc = 0;
    for (int i = 0; i < m; ++i) {
        acc = mod_add(acc, mod_mul(b[i], R[(size_t)i * num_bits + j], q), q);
    }
    uint32_t encoded = mod_mul(msg[j], q_half(q), q);  // 0 -> 0, 1 -> floor(q/2)
    v[j] = mod_add(acc, encoded, q);
}

// ============================================================================
//  KERNEL 4 - decrypt: recover each bit from (U, v) using the secret s.
// ----------------------------------------------------------------------------
//  d = v[j] - sum_k s[k]*U[k][j]   (mod q)
//  Then decode by proximity: is d closer to floor(q/2) (bit 1) or to 0 (bit 0)?
//  We measure the CIRCULAR distance to 0 (min(d, q-d), since q-1 is "near" 0)
//  and the distance to floor(q/2), and pick whichever is closer.
// ============================================================================
__global__ void kernel_lwe_decrypt(const uint32_t* __restrict__ U,
                                   const uint32_t* __restrict__ v,
                                   const uint32_t* __restrict__ s,
                                   uint32_t* __restrict__ out_bits,
                                   int n, int num_bits, uint32_t q) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // which ciphertext / bit
    if (j >= num_bits) return;

    uint32_t d = v[j];
    for (int k = 0; k < n; ++k) {
        d = mod_sub(d, mod_mul(s[k], U[(size_t)k * num_bits + j], q), q);
    }

    uint32_t half          = q_half(q);                      // floor(q/2)
    uint32_t dist_to_zero  = (d < q - d) ? d : (q - d);      // circular dist to 0
    uint32_t dist_to_half  = (d > half) ? (d - half) : (half - d);
    out_bits[j] = (dist_to_half < dist_to_zero) ? 1u : 0u;
}

// ============================================================================
//  KERNEL 5 - homomorphic addition: componentwise add two ciphertexts mod q.
// ----------------------------------------------------------------------------
//  Adding ciphertexts adds the underlying plaintexts: bit_a*half + bit_b*half.
//  Since 2*floor(q/2) ~ q ~ 0 (mod q), two 1-bits cancel to ~0, so the result
//  decrypts to bit_a XOR bit_b. The noise also adds, so only a limited number
//  of such operations can be chained before it overwhelms the margin -- the
//  fundamental tension that fully homomorphic encryption must manage.
//  Here we add both the U arrays (length n*num_bits) and the v arrays
//  (length num_bits) in one flat pass; `total` covers the U region and the v
//  region is appended logically by the caller's two launches.
// ============================================================================
__global__ void kernel_vec_add_modq(const uint32_t* __restrict__ a,
                                     const uint32_t* __restrict__ b,
                                     uint32_t* __restrict__ out,
                                     int total, uint32_t q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = mod_add(a[i], b[i], q);
}

// ============================================================================
//  HOST: lwe_keygen
// ============================================================================
void lwe_keygen(LweKeys* keys, const LweParams* p, uint64_t seed) {
    keys->params = *p;
    const int n = p->n, m = p->m;
    const uint32_t q = p->q;

    // Allocate the public matrix, secret, and public vector on the device.
    CUDA_CHECK(cudaMalloc(&keys->d_A, (size_t)m * n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&keys->d_s, (size_t)n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&keys->d_b, (size_t)m * sizeof(uint32_t)));

    // A scratch buffer for the per-row error e (consumed by the keygen kernel).
    uint32_t* d_e = nullptr;
    CUDA_CHECK(cudaMalloc(&d_e, (size_t)m * sizeof(uint32_t)));

    // Draw all randomness. Distinct RNG streams keep A, s and e independent.
    rng_fill_uniform (keys->d_A, m * n, q,            seed, RNG_STREAM_MATRIX);
    rng_fill_gaussian(keys->d_s, n,    q, p->sigma,   seed, RNG_STREAM_SECRET);
    rng_fill_gaussian(d_e,       m,    q, p->sigma,   seed, RNG_STREAM_ERROR);

    // b = A*s + e
    int blocks = ceil_div(m, LWE_BLOCK);
    kernel_lwe_keygen_b<<<blocks, LWE_BLOCK>>>(keys->d_A, keys->d_s, d_e,
                                               keys->d_b, n, m, q);
    CUDA_CHECK_KERNEL();

    CUDA_CHECK(cudaFree(d_e));  // error vector is not needed after building b
}

// ============================================================================
//  HOST: lwe_encrypt
// ============================================================================
void lwe_encrypt(LweCiphertext* ct, const LweKeys* keys,
                 const uint32_t* h_msg_bits, int num_bits, uint64_t seed) {
    const int n = keys->params.n, m = keys->params.m;
    const uint32_t q = keys->params.q;
    ct->num_bits = num_bits;

    // Ciphertext storage.
    CUDA_CHECK(cudaMalloc(&ct->d_U, (size_t)n * num_bits * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ct->d_v, (size_t)num_bits     * sizeof(uint32_t)));

    // The binary selection matrix R (m x num_bits): column j is the r vector
    // for ciphertext j. Each entry is an independent fair coin flip.
    uint32_t* d_R = nullptr;
    CUDA_CHECK(cudaMalloc(&d_R, (size_t)m * num_bits * sizeof(uint32_t)));
    rng_fill_binary(d_R, m * num_bits, seed, RNG_STREAM_R);

    // Copy the message bits to the device.
    uint32_t* d_msg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_msg, (size_t)num_bits * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_msg, h_msg_bits,
                          (size_t)num_bits * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));

    // U = A^T R : 2-D launch. grid.x = ciphertext index (can be very large),
    // grid.y = coordinate tiles (small). See kernel comment for why j is on x.
    dim3 blockU(LWE_TILE_X, 1, 1);
    dim3 gridU(num_bits, ceil_div(n, LWE_TILE_X), 1);
    kernel_lwe_encrypt_U<<<gridU, blockU>>>(keys->d_A, d_R, ct->d_U,
                                            n, m, num_bits, q);
    CUDA_CHECK_KERNEL();

    // v = b^T R + encode(msg) : 1-D launch over ciphertexts.
    int blocksV = ceil_div(num_bits, LWE_BLOCK);
    kernel_lwe_encrypt_v<<<blocksV, LWE_BLOCK>>>(keys->d_b, d_R, d_msg, ct->d_v,
                                                 m, num_bits, q);
    CUDA_CHECK_KERNEL();

    CUDA_CHECK(cudaFree(d_R));
    CUDA_CHECK(cudaFree(d_msg));
}

// ============================================================================
//  HOST: lwe_decrypt
// ============================================================================
void lwe_decrypt(uint32_t* h_out_bits, const LweCiphertext* ct,
                 const LweKeys* keys) {
    const int n = keys->params.n;
    const uint32_t q = keys->params.q;
    const int num_bits = ct->num_bits;

    uint32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)num_bits * sizeof(uint32_t)));

    int blocks = ceil_div(num_bits, LWE_BLOCK);
    kernel_lwe_decrypt<<<blocks, LWE_BLOCK>>>(ct->d_U, ct->d_v, keys->d_s,
                                              d_out, n, num_bits, q);
    CUDA_CHECK_KERNEL();

    CUDA_CHECK(cudaMemcpy(h_out_bits, d_out,
                          (size_t)num_bits * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
}

// ============================================================================
//  HOST: lwe_homomorphic_add
// ============================================================================
void lwe_homomorphic_add(LweCiphertext* out, const LweCiphertext* a,
                         const LweCiphertext* b, const LweParams* p) {
    const int n = p->n;
    const uint32_t q = p->q;
    const int num_bits = a->num_bits;   // assumed equal to b->num_bits
    out->num_bits = num_bits;

    CUDA_CHECK(cudaMalloc(&out->d_U, (size_t)n * num_bits * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&out->d_v, (size_t)num_bits     * sizeof(uint32_t)));

    int totalU = n * num_bits;
    kernel_vec_add_modq<<<ceil_div(totalU, LWE_BLOCK), LWE_BLOCK>>>(
        a->d_U, b->d_U, out->d_U, totalU, q);
    CUDA_CHECK_KERNEL();

    kernel_vec_add_modq<<<ceil_div(num_bits, LWE_BLOCK), LWE_BLOCK>>>(
        a->d_v, b->d_v, out->d_v, num_bits, q);
    CUDA_CHECK_KERNEL();
}

// ============================================================================
//  HOST: resource cleanup
// ============================================================================
void lwe_free_keys(LweKeys* keys) {
    if (keys->d_A) { cudaFree(keys->d_A); keys->d_A = nullptr; }
    if (keys->d_s) { cudaFree(keys->d_s); keys->d_s = nullptr; }
    if (keys->d_b) { cudaFree(keys->d_b); keys->d_b = nullptr; }
}

void lwe_free_ciphertext(LweCiphertext* ct) {
    if (ct->d_U) { cudaFree(ct->d_U); ct->d_U = nullptr; }
    if (ct->d_v) { cudaFree(ct->d_v); ct->d_v = nullptr; }
}
