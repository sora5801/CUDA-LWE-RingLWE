// ============================================================================
//  ntt.cu  -  Implementation of the negacyclic NTT on the GPU.
// ----------------------------------------------------------------------------
//  Layout of this file:
//      1. Host helpers (run on the CPU during ntt_init):
//           - factor_and_find_generator : find a generator of Z_q^*.
//           - bit_reverse               : reverse the low `bits` bits of x.
//      2. CUDA kernels:
//           - kernel_ntt_forward  (Cooley-Tukey butterflies, in shared memory)
//           - kernel_ntt_inverse  (Gentleman-Sande butterflies + 1/n scaling)
//           - kernel_pointwise_mul
//      3. Host API: ntt_init, ntt_forward, ntt_inverse, ntt_pointwise_mul,
//         ntt_poly_mul, ntt_destroy.
//
//  The algorithm follows Longa & Naehrig, "Speeding up the Number Theoretic
//  Transform for Faster Ideal Lattice-Based Cryptography" (2016). The crucial
//  property we rely on (and verify in tests/tests.cu against a schoolbook
//  multiply) is:   INTT( NTT(a) (.) NTT(b) )  ==  a * b  mod (x^n + 1).
// ============================================================================

#include "ntt.cuh"
#include "common.cuh"
#include "modarith.cuh"

// Threads per block when scaling/pointwise (1-D) kernels run.
#define NTT_FLAT_BLOCK 256

// ----------------------------------------------------------------------------
//  HOST HELPER: find a generator g of the multiplicative group Z_q^*.
// ----------------------------------------------------------------------------
//  Z_q^* (the nonzero residues mod a prime q) is cyclic of order q-1. A
//  GENERATOR is an element whose powers run through the entire group. We need
//  one to manufacture roots of unity: if g generates the group then
//  g^((q-1)/d) is a primitive d-th root of unity for any d dividing q-1.
//
//  TEST FOR A GENERATOR: g is a generator iff, for every prime p dividing q-1,
//  g^((q-1)/p) != 1. (If it were 1 for some p, g's order would divide
//  (q-1)/p < q-1, so g would not generate the whole group.) So we first factor
//  q-1 into its distinct primes by trial division (q-1 is small), then test
//  candidates g = 2, 3, 5, ... until one passes.
// ----------------------------------------------------------------------------
static uint32_t factor_and_find_generator(uint32_t q) {
    uint32_t phi = q - 1;              // order of the group
    uint32_t distinct_primes[32];      // distinct prime factors of q-1
    int num_primes = 0;

    // ---- Trial-division factorisation of q-1 (distinct primes only) ----
    uint32_t temp = phi;
    for (uint32_t p = 2; (uint64_t)p * p <= temp; ++p) {
        if (temp % p == 0) {
            distinct_primes[num_primes++] = p;
            while (temp % p == 0) temp /= p;   // strip all copies of p
        }
    }
    if (temp > 1) distinct_primes[num_primes++] = temp;  // leftover prime

    // ---- Scan candidates for a generator ----
    for (uint32_t g = 2; g < q; ++g) {
        bool is_generator = true;
        for (int k = 0; k < num_primes; ++k) {
            if (mod_pow(g, phi / distinct_primes[k], q) == 1u) {
                is_generator = false;   // order too small -> not a generator
                break;
            }
        }
        if (is_generator) return g;
    }
    // Unreachable for a valid prime q, but keep the compiler happy.
    return 0;
}

// ----------------------------------------------------------------------------
//  HOST HELPER: bit-reverse the low `bits` bits of x.
// ----------------------------------------------------------------------------
//  Example with bits = 3:  x = 0b001 (1) -> 0b100 (4);  0b011 (3) -> 0b110 (6).
//  The iterative in-place NTT visits twiddle factors in bit-reversed index
//  order, so we precompute the twiddle tables already permuted that way.
// ----------------------------------------------------------------------------
static uint32_t bit_reverse(uint32_t x, int bits) {
    uint32_t r = 0;
    for (int i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

// ============================================================================
//  KERNEL: forward NTT (Cooley-Tukey, decimation-in-time).
// ----------------------------------------------------------------------------
//  One block per polynomial; blockDim.x == n/2 threads; the polynomial is
//  staged in dynamic shared memory. Each of the log2(n) stages performs n/2
//  butterflies, one per thread:
//
//        U  = a[j]
//        V  = a[j+t] * S        (S = the stage/group twiddle)
//        a[j]   = U + V         (mod q)
//        a[j+t] = U - V         (mod q)
//
//  The triple (m, t, i) from the textbook nested loops is recovered from the
//  flat thread id: there are m groups of t butterflies, m*t == n/2 always, so
//      i    = tid / t        (which group)
//      joff = tid % t        (offset inside the group)
//      j    = 2*i*t + joff   (the "top" index of this butterfly)
//      S    = psi_rev[m + i] (twiddle for this group, precomputed)
//  Output is in bit-reversed coefficient order (the standard CT output order),
//  which is fine because the inverse transform consumes that order directly.
// ============================================================================
__global__ void kernel_ntt_forward(uint32_t* __restrict__ data,
                                   const uint32_t* __restrict__ psi_rev,
                                   int n, int log_n, uint32_t q) {
    extern __shared__ uint32_t s_a[];          // size n*sizeof(uint32_t)
    int tid    = threadIdx.x;                  // 0 .. n/2 - 1
    int stride = blockDim.x;                   // == n/2
    size_t off = (size_t)blockIdx.x * n;       // start of this poly in global mem

    // Stage the polynomial into shared memory (each thread loads two entries).
    for (int idx = tid; idx < n; idx += stride) s_a[idx] = data[off + idx];
    __syncthreads();

    int t = n;                                 // half-size of the current block
    for (int m = 1; m < n; m <<= 1) {          // log2(n) stages
        t >>= 1;                               // t = n/2, n/4, ..., 1
        int i    = tid / t;                    // group index in [0, m)
        int joff = tid % t;                    // position within the group
        int j    = 2 * i * t + joff;           // top index of the butterfly
        uint32_t S = psi_rev[m + i];           // twiddle for this group

        uint32_t U = s_a[j];
        uint32_t V = mod_mul(s_a[j + t], S, q);
        s_a[j]     = mod_add(U, V, q);
        s_a[j + t] = mod_sub(U, V, q);
        __syncthreads();                       // all butterflies of this stage
                                               // must finish before the next
    }

    // Write the transformed polynomial back to global memory.
    for (int idx = tid; idx < n; idx += stride) data[off + idx] = s_a[idx];
}

// ============================================================================
//  KERNEL: inverse NTT (Gentleman-Sande, decimation-in-frequency) + 1/n scale.
// ----------------------------------------------------------------------------
//  Mirrors the forward kernel but with the GS butterfly, which multiplies the
//  DIFFERENCE by the twiddle:
//
//        U = a[j]
//        V = a[j+t]
//        a[j]   = U + V                  (mod q)
//        a[j+t] = (U - V) * S            (mod q)
//
//  Stages run with m = n, n/2, ..., 2 and t = 1, 2, ..., n/2. After the last
//  stage every coefficient is multiplied by n_inv to complete the inverse
//  (the transform pair is only a true inverse up to a factor of n).
// ============================================================================
__global__ void kernel_ntt_inverse(uint32_t* __restrict__ data,
                                   const uint32_t* __restrict__ psi_inv_rev,
                                   int n, int log_n, uint32_t q, uint32_t n_inv) {
    extern __shared__ uint32_t s_a[];
    int tid    = threadIdx.x;
    int stride = blockDim.x;                   // == n/2
    size_t off = (size_t)blockIdx.x * n;

    for (int idx = tid; idx < n; idx += stride) s_a[idx] = data[off + idx];
    __syncthreads();

    int t = 1;                                 // grows 1,2,4,...,n/2
    for (int m = n; m > 1; m >>= 1) {          // log2(n) stages
        int h    = m >> 1;                     // number of groups this stage
        int i    = tid / t;                    // group index in [0, h)
        int joff = tid % t;
        int j1   = 2 * i * t;
        int j    = j1 + joff;                  // top index
        uint32_t S = psi_inv_rev[h + i];       // inverse twiddle

        uint32_t U = s_a[j];
        uint32_t V = s_a[j + t];
        s_a[j]     = mod_add(U, V, q);
        s_a[j + t] = mod_mul(mod_sub(U, V, q), S, q);
        __syncthreads();
        t <<= 1;
    }

    // Final 1/n normalisation, then store.
    for (int idx = tid; idx < n; idx += stride)
        s_a[idx] = mod_mul(s_a[idx], n_inv, q);
    __syncthreads();
    for (int idx = tid; idx < n; idx += stride) data[off + idx] = s_a[idx];
}

// ============================================================================
//  KERNEL: pointwise multiply, out[i] = a[i]*b[i] mod q.
// ============================================================================
__global__ void kernel_pointwise_mul(const uint32_t* __restrict__ a,
                                     const uint32_t* __restrict__ b,
                                     uint32_t* __restrict__ out,
                                     int total, uint32_t q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = mod_mul(a[i], b[i], q);
}

// ============================================================================
//  HOST: ntt_init
// ============================================================================
void ntt_init(NttContext* ctx, const RingLweParams* p) {
    const int n = p->n;
    const uint32_t q = p->q;

    // Determine log2(n) and sanity-check that n is a power of two.
    int log_n = 0;
    while ((1 << log_n) < n) ++log_n;
    if ((1 << log_n) != n) {
        fprintf(stderr, "[NTT] n=%d is not a power of two\n", n);
        exit(EXIT_FAILURE);
    }

    // The NTT exists only if 2n divides q-1 (so a primitive 2n-th root exists).
    if ((q - 1) % (2u * (uint32_t)n) != 0) {
        fprintf(stderr, "[NTT] 2n=%d does not divide q-1=%u; no NTT for these "
                        "parameters\n", 2 * n, q - 1);
        exit(EXIT_FAILURE);
    }

    // The single-block transform kernels launch n/2 threads, and CUDA caps a
    // block at 1024 threads -> this shared-memory design supports n <= 2048.
    // (With our q=12289 the check above already forces n <= 2048, but we assert
    // it explicitly so a learner who swaps in a larger NTT-friendly prime gets a
    // clear message instead of a raw cudaErrorInvalidConfiguration. A larger n
    // would need a multi-block NTT; see docs/04-cuda-design.md.)
    if (n / 2 > 1024) {
        fprintf(stderr, "[NTT] n=%d needs n/2=%d threads per block, over the "
                        "1024 limit; this single-block NTT supports n<=2048\n",
                        n, n / 2);
        exit(EXIT_FAILURE);
    }

    ctx->n     = n;
    ctx->log_n = log_n;
    ctx->q     = q;

    // psi = g^((q-1)/(2n)) is a primitive 2n-th root of unity.
    uint32_t g = factor_and_find_generator(q);
    ctx->psi     = mod_pow(g, (q - 1) / (2u * (uint32_t)n), q);
    ctx->psi_inv = mod_inv(ctx->psi, q);
    ctx->n_inv   = mod_inv((uint32_t)n, q);

    // Self-check: psi must satisfy psi^n = -1 = q-1. If this fails the tables
    // would be wrong, so we catch it loudly here rather than via silent
    // decryption failures later.
    if (mod_pow(ctx->psi, (uint32_t)n, q) != q - 1u) {
        fprintf(stderr, "[NTT] internal error: psi^n != -1 (bad root)\n");
        exit(EXIT_FAILURE);
    }

    // Build the bit-reversed twiddle tables on the host.
    //   psi_rev[i]     = psi^{bitrev(i)}
    //   psi_inv_rev[i] = psi_inv^{bitrev(i)}
    uint32_t* h_psi_rev     = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
    uint32_t* h_psi_inv_rev = (uint32_t*)malloc((size_t)n * sizeof(uint32_t));
    for (int i = 0; i < n; ++i) {
        uint32_t r = bit_reverse((uint32_t)i, log_n);
        h_psi_rev[i]     = mod_pow(ctx->psi,     r, q);
        h_psi_inv_rev[i] = mod_pow(ctx->psi_inv, r, q);
    }

    // Upload the tables to the device and free the host copies.
    CUDA_CHECK(cudaMalloc(&ctx->d_psi_rev,     (size_t)n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ctx->d_psi_inv_rev, (size_t)n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(ctx->d_psi_rev, h_psi_rev,
                          (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_psi_inv_rev, h_psi_inv_rev,
                          (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    free(h_psi_rev);
    free(h_psi_inv_rev);
}

// ----------------------------------------------------------------------------
//  Internal launcher shared by forward/inverse: one block per polynomial,
//  n/2 threads, n*sizeof(uint32_t) bytes of dynamic shared memory per block.
// ----------------------------------------------------------------------------
void ntt_forward(NttContext* ctx, uint32_t* d_data, int batch) {
    int threads = ctx->n / 2;
    size_t shmem = (size_t)ctx->n * sizeof(uint32_t);
    kernel_ntt_forward<<<batch, threads, shmem>>>(d_data, ctx->d_psi_rev,
                                                  ctx->n, ctx->log_n, ctx->q);
    CUDA_CHECK_KERNEL();
}

void ntt_inverse(NttContext* ctx, uint32_t* d_data, int batch) {
    int threads = ctx->n / 2;
    size_t shmem = (size_t)ctx->n * sizeof(uint32_t);
    kernel_ntt_inverse<<<batch, threads, shmem>>>(d_data, ctx->d_psi_inv_rev,
                                                  ctx->n, ctx->log_n, ctx->q,
                                                  ctx->n_inv);
    CUDA_CHECK_KERNEL();
}

void ntt_pointwise_mul(NttContext* ctx, const uint32_t* d_a,
                       const uint32_t* d_b, uint32_t* d_out, int batch) {
    int total = ctx->n * batch;
    int blocks = ceil_div(total, NTT_FLAT_BLOCK);
    kernel_pointwise_mul<<<blocks, NTT_FLAT_BLOCK>>>(d_a, d_b, d_out, total,
                                                     ctx->q);
    CUDA_CHECK_KERNEL();
}

// ----------------------------------------------------------------------------
//  ntt_poly_mul: full negacyclic multiply via transform / pointwise / inverse.
//  We copy a and b into scratch buffers so the caller's inputs are preserved,
//  transform the copies, multiply pointwise into d_out, and inverse-transform.
// ----------------------------------------------------------------------------
void ntt_poly_mul(NttContext* ctx, const uint32_t* d_a, const uint32_t* d_b,
                  uint32_t* d_out, int batch) {
    size_t bytes = (size_t)ctx->n * batch * sizeof(uint32_t);
    uint32_t *ta = nullptr, *tb = nullptr;
    CUDA_CHECK(cudaMalloc(&ta, bytes));
    CUDA_CHECK(cudaMalloc(&tb, bytes));
    CUDA_CHECK(cudaMemcpy(ta, d_a, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(tb, d_b, bytes, cudaMemcpyDeviceToDevice));

    ntt_forward(ctx, ta, batch);
    ntt_forward(ctx, tb, batch);
    ntt_pointwise_mul(ctx, ta, tb, d_out, batch);  // multiply in NTT domain
    ntt_inverse(ctx, d_out, batch);                // back to coefficient domain

    CUDA_CHECK(cudaFree(ta));
    CUDA_CHECK(cudaFree(tb));
}

// ============================================================================
//  HOST: ntt_destroy
// ============================================================================
void ntt_destroy(NttContext* ctx) {
    if (ctx->d_psi_rev)     { cudaFree(ctx->d_psi_rev);     ctx->d_psi_rev = nullptr; }
    if (ctx->d_psi_inv_rev) { cudaFree(ctx->d_psi_inv_rev); ctx->d_psi_inv_rev = nullptr; }
}
