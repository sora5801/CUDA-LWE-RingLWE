// ============================================================================
//  ringlwe.cu  -  GPU implementation of Ring-LWE (LPR) encryption.
// ----------------------------------------------------------------------------
//  This builds directly on ntt.cu for polynomial multiplication. The file has:
//      * small elementwise helper kernels (add, sub, broadcast-multiply,
//        encode, decode);
//      * the host orchestration for keygen / encrypt / decrypt, which chains
//        NTT transforms and elementwise kernels into the LPR formulas.
//  Read alongside ringlwe.cuh for the math and data layout.
// ============================================================================

#include "ringlwe.cuh"
#include "common.cuh"
#include "modarith.cuh"
#include "ntt.cuh"
#include "rng.cuh"

#define RING_BLOCK 256

// ----------------------------------------------------------------------------
//  Elementwise add / subtract mod q over `total` entries.
// ----------------------------------------------------------------------------
__global__ void kernel_poly_add(const uint32_t* __restrict__ a,
                                const uint32_t* __restrict__ b,
                                uint32_t* __restrict__ out,
                                int total, uint32_t q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = mod_add(a[i], b[i], q);
}

__global__ void kernel_poly_sub(const uint32_t* __restrict__ a,
                                const uint32_t* __restrict__ b,
                                uint32_t* __restrict__ out,
                                int total, uint32_t q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = mod_sub(a[i], b[i], q);
}

// ----------------------------------------------------------------------------
//  Broadcast pointwise multiply in the NTT domain:
//      out[msg*n + i] = single[i] * batched[msg*n + i]   (mod q)
//  `single` is one cached transform (length n, e.g. NTT(a)); `batched` holds
//  `batch` transformed polynomials. The fixed polynomial is "broadcast" across
//  every message by indexing it with (global index mod n).
// ----------------------------------------------------------------------------
__global__ void kernel_broadcast_mul(const uint32_t* __restrict__ single,
                                     const uint32_t* __restrict__ batched,
                                     uint32_t* __restrict__ out,
                                     int n, int total, uint32_t q) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < total) out[g] = mod_mul(single[g % n], batched[g], q);
}

// ----------------------------------------------------------------------------
//  Encode message bits into plaintext polynomials: M[i] = bit_i * floor(q/2).
//  A 0 bit maps to 0, a 1 bit to floor(q/2), maximising the decode margin.
// ----------------------------------------------------------------------------
__global__ void kernel_ring_encode(const uint32_t* __restrict__ msg,
                                   uint32_t* __restrict__ out,
                                   int total, uint32_t q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = mod_mul(msg[i], q_half(q), q);
}

// ----------------------------------------------------------------------------
//  Decode: turn each noisy coefficient of d = v - u*s back into a bit by asking
//  whether it is closer to floor(q/2) (bit 1) or to 0 (bit 0), using circular
//  distance (so values just below q count as "near 0").
// ----------------------------------------------------------------------------
__global__ void kernel_ring_decode(const uint32_t* __restrict__ d,
                                   uint32_t* __restrict__ bits,
                                   int total, uint32_t q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    uint32_t x = d[i];
    uint32_t half         = q_half(q);
    uint32_t dist_to_zero = (x < q - x) ? x : (q - x);
    uint32_t dist_to_half = (x > half) ? (x - half) : (half - x);
    bits[i] = (dist_to_half < dist_to_zero) ? 1u : 0u;
}

// small helpers to launch the flat kernels
static inline void launch_add(const uint32_t* a, const uint32_t* b,
                              uint32_t* o, int total, uint32_t q) {
    kernel_poly_add<<<ceil_div(total, RING_BLOCK), RING_BLOCK>>>(a, b, o, total, q);
    CUDA_CHECK_KERNEL();
}
static inline void launch_sub(const uint32_t* a, const uint32_t* b,
                              uint32_t* o, int total, uint32_t q) {
    kernel_poly_sub<<<ceil_div(total, RING_BLOCK), RING_BLOCK>>>(a, b, o, total, q);
    CUDA_CHECK_KERNEL();
}

// ============================================================================
//  HOST: ring_keygen
// ----------------------------------------------------------------------------
//  1. Sample a (uniform), s and e (small).
//  2. b = a*s + e            (polynomial multiply via NTT, then add noise).
//  3. Cache NTT(a), NTT(b), NTT(s) for fast encrypt/decrypt.
// ============================================================================
void ring_keygen(RingLweKeys* keys, NttContext* ctx,
                 const RingLweParams* p, uint64_t seed) {
    keys->params = *p;
    const int n = p->n;
    const uint32_t q = p->q;
    const size_t bytes = (size_t)n * sizeof(uint32_t);

    CUDA_CHECK(cudaMalloc(&keys->d_a,     bytes));
    CUDA_CHECK(cudaMalloc(&keys->d_b,     bytes));
    CUDA_CHECK(cudaMalloc(&keys->d_s,     bytes));
    CUDA_CHECK(cudaMalloc(&keys->d_a_ntt, bytes));
    CUDA_CHECK(cudaMalloc(&keys->d_b_ntt, bytes));
    CUDA_CHECK(cudaMalloc(&keys->d_s_ntt, bytes));

    // Sample the three polynomials.
    uint32_t* d_e = nullptr;
    CUDA_CHECK(cudaMalloc(&d_e, bytes));
    rng_fill_uniform (keys->d_a, n, q,           seed, RNG_STREAM_MATRIX);
    rng_fill_gaussian(keys->d_s, n, q, p->sigma, seed, RNG_STREAM_SECRET);
    rng_fill_gaussian(d_e,       n, q, p->sigma, seed, RNG_STREAM_ERROR);

    // b = a*s + e.  ntt_poly_mul gives the negacyclic product a*s; then add e.
    uint32_t* d_as = nullptr;
    CUDA_CHECK(cudaMalloc(&d_as, bytes));
    ntt_poly_mul(ctx, keys->d_a, keys->d_s, d_as, 1);
    launch_add(d_as, d_e, keys->d_b, n, q);
    CUDA_CHECK(cudaFree(d_as));
    CUDA_CHECK(cudaFree(d_e));

    // Cache the transforms (copy then forward-transform in place).
    CUDA_CHECK(cudaMemcpy(keys->d_a_ntt, keys->d_a, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(keys->d_b_ntt, keys->d_b, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(keys->d_s_ntt, keys->d_s, bytes, cudaMemcpyDeviceToDevice));
    ntt_forward(ctx, keys->d_a_ntt, 1);
    ntt_forward(ctx, keys->d_b_ntt, 1);
    ntt_forward(ctx, keys->d_s_ntt, 1);
}

// ============================================================================
//  HOST: ring_encrypt
// ----------------------------------------------------------------------------
//  For a batch of B messages:
//      r, e1, e2 <- small (B*n each)
//      u = a*r + e1 ;  v = b*r + e2 + encode(msg)
//  We transform r once, broadcast-multiply against cached NTT(a) and NTT(b),
//  inverse-transform to get a*r and b*r, then add the noise and message.
// ============================================================================
void ring_encrypt(RingLweCiphertext* ct, const RingLweKeys* keys,
                  NttContext* ctx, const uint32_t* h_msg_bits, int batch,
                  uint64_t seed) {
    const int n = keys->params.n;
    const uint32_t q = keys->params.q;
    const double sigma = keys->params.sigma;
    const int total = n * batch;
    const size_t tot_bytes = (size_t)total * sizeof(uint32_t);
    ct->batch = batch;

    CUDA_CHECK(cudaMalloc(&ct->d_u, tot_bytes));
    CUDA_CHECK(cudaMalloc(&ct->d_v, tot_bytes));

    // Fresh per-message randomness.
    uint32_t *d_r = nullptr, *d_e1 = nullptr, *d_e2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_r,  tot_bytes));
    CUDA_CHECK(cudaMalloc(&d_e1, tot_bytes));
    CUDA_CHECK(cudaMalloc(&d_e2, tot_bytes));
    rng_fill_gaussian(d_r,  total, q, sigma, seed, RNG_STREAM_R);
    rng_fill_gaussian(d_e1, total, q, sigma, seed, RNG_STREAM_E1);
    rng_fill_gaussian(d_e2, total, q, sigma, seed, RNG_STREAM_E2);

    // Encode the message bits into plaintext polynomials M (B*n).
    uint32_t* d_msg = nullptr;
    uint32_t* d_M   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_msg, tot_bytes));
    CUDA_CHECK(cudaMalloc(&d_M,   tot_bytes));
    CUDA_CHECK(cudaMemcpy(d_msg, h_msg_bits, tot_bytes, cudaMemcpyHostToDevice));
    kernel_ring_encode<<<ceil_div(total, RING_BLOCK), RING_BLOCK>>>(d_msg, d_M, total, q);
    CUDA_CHECK_KERNEL();

    // r_ntt = NTT(r)   (transform the whole batch in place on a copy).
    uint32_t* d_r_ntt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_r_ntt, tot_bytes));
    CUDA_CHECK(cudaMemcpy(d_r_ntt, d_r, tot_bytes, cudaMemcpyDeviceToDevice));
    ntt_forward(ctx, d_r_ntt, batch);

    // u = INTT( NTT(a) (.) NTT(r) ) + e1
    uint32_t* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tot_bytes));
    kernel_broadcast_mul<<<ceil_div(total, RING_BLOCK), RING_BLOCK>>>(
        keys->d_a_ntt, d_r_ntt, d_tmp, n, total, q);
    CUDA_CHECK_KERNEL();
    ntt_inverse(ctx, d_tmp, batch);          // d_tmp = a*r (coefficient domain)
    launch_add(d_tmp, d_e1, ct->d_u, total, q);

    // v = INTT( NTT(b) (.) NTT(r) ) + e2 + M
    kernel_broadcast_mul<<<ceil_div(total, RING_BLOCK), RING_BLOCK>>>(
        keys->d_b_ntt, d_r_ntt, d_tmp, n, total, q);
    CUDA_CHECK_KERNEL();
    ntt_inverse(ctx, d_tmp, batch);          // d_tmp = b*r
    launch_add(d_tmp, d_e2, d_tmp, total, q);   // + e2
    launch_add(d_tmp, d_M,  ct->d_v, total, q); // + M

    CUDA_CHECK(cudaFree(d_r));
    CUDA_CHECK(cudaFree(d_e1));
    CUDA_CHECK(cudaFree(d_e2));
    CUDA_CHECK(cudaFree(d_msg));
    CUDA_CHECK(cudaFree(d_M));
    CUDA_CHECK(cudaFree(d_r_ntt));
    CUDA_CHECK(cudaFree(d_tmp));
}

// ============================================================================
//  HOST: ring_decrypt
// ----------------------------------------------------------------------------
//  d = v - u*s ; then decode each coefficient to a bit.
//  u*s is computed as INTT( NTT(u) (.) NTT(s) ), reusing the cached NTT(s).
// ============================================================================
void ring_decrypt(uint32_t* h_out_bits, const RingLweCiphertext* ct,
                  const RingLweKeys* keys, NttContext* ctx) {
    const int n = keys->params.n;
    const uint32_t q = keys->params.q;
    const int batch = ct->batch;
    const int total = n * batch;
    const size_t tot_bytes = (size_t)total * sizeof(uint32_t);

    // u_ntt = NTT(u)
    uint32_t* d_u_ntt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u_ntt, tot_bytes));
    CUDA_CHECK(cudaMemcpy(d_u_ntt, ct->d_u, tot_bytes, cudaMemcpyDeviceToDevice));
    ntt_forward(ctx, d_u_ntt, batch);

    // us = INTT( NTT(u) (.) NTT(s) )
    uint32_t* d_us = nullptr;
    CUDA_CHECK(cudaMalloc(&d_us, tot_bytes));
    kernel_broadcast_mul<<<ceil_div(total, RING_BLOCK), RING_BLOCK>>>(
        keys->d_s_ntt, d_u_ntt, d_us, n, total, q);
    CUDA_CHECK_KERNEL();
    ntt_inverse(ctx, d_us, batch);

    // d = v - us
    uint32_t* d_d = nullptr;
    CUDA_CHECK(cudaMalloc(&d_d, tot_bytes));
    launch_sub(ct->d_v, d_us, d_d, total, q);

    // decode -> bits
    uint32_t* d_bits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bits, tot_bytes));
    kernel_ring_decode<<<ceil_div(total, RING_BLOCK), RING_BLOCK>>>(d_d, d_bits, total, q);
    CUDA_CHECK_KERNEL();

    CUDA_CHECK(cudaMemcpy(h_out_bits, d_bits, tot_bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_u_ntt));
    CUDA_CHECK(cudaFree(d_us));
    CUDA_CHECK(cudaFree(d_d));
    CUDA_CHECK(cudaFree(d_bits));
}

// ============================================================================
//  HOST: cleanup
// ============================================================================
void ring_free_keys(RingLweKeys* keys) {
    cudaFree(keys->d_a);     keys->d_a = nullptr;
    cudaFree(keys->d_b);     keys->d_b = nullptr;
    cudaFree(keys->d_s);     keys->d_s = nullptr;
    cudaFree(keys->d_a_ntt); keys->d_a_ntt = nullptr;
    cudaFree(keys->d_b_ntt); keys->d_b_ntt = nullptr;
    cudaFree(keys->d_s_ntt); keys->d_s_ntt = nullptr;
}

void ring_free_ciphertext(RingLweCiphertext* ct) {
    cudaFree(ct->d_u); ct->d_u = nullptr;
    cudaFree(ct->d_v); ct->d_v = nullptr;
}
