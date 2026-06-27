// ============================================================================
//  ntt.cuh  -  Negacyclic Number Theoretic Transform (the FFT of cryptography)
// ----------------------------------------------------------------------------
//  WHY DO WE NEED THIS?
//      Ring-LWE multiplies polynomials in  R_q = Z_q[x] / (x^n + 1).  Done the
//      schoolbook way, multiplying two degree-(n-1) polynomials costs O(n^2)
//      coefficient multiplications. With n = 1024 that is ~10^6 multiplies per
//      product, and we do many products. The NTT does it in O(n log n) instead
//      -- the very same idea as the FFT, but performed over the integers mod a
//      prime q rather than over complex numbers, so the results are EXACT (no
//      floating-point round-off, which would be fatal for decryption).
//
//  THE CORE IDEA
//      A polynomial multiply is a CONVOLUTION of coefficient vectors. The
//      convolution theorem says: transform both inputs, multiply them
//      POINTWISE (cheap, O(n)), then inverse-transform. So
//          a * b  =  INTT( NTT(a) (.) NTT(b) ).
//      The "transform" is evaluation at the n-th roots of unity; over Z_q those
//      roots exist when q is prime and n | (q-1). We pick q = 12289 precisely
//      so the roots exist.
//
//  "NEGACYCLIC" -- the x^n + 1 twist
//      Ordinary convolution computes products modulo x^n - 1 (cyclic). Our ring
//      is modulo x^n + 1, where x^n = -1, so high-degree terms wrap around with
//      a MINUS sign. The standard fix is to use a primitive 2n-th root of unity
//      psi (so psi^n = -1) and weave its powers into the butterflies. We use
//      the well-known Cooley-Tukey (forward) / Gentleman-Sande (inverse)
//      formulation of Longa & Naehrig, which folds the psi weighting into the
//      transform so no separate pre/post scaling pass is needed.
//
//  ROOT OF UNITY VOCABULARY (all mod q)
//      psi      : a primitive 2n-th root of unity, psi^(2n)=1 and psi^n = -1.
//      psi_inv  : its inverse, used by the inverse transform.
//      n_inv    : the inverse of n, the 1/n normalisation the inverse needs.
//      The forward transform reads a table of psi powers in BIT-REVERSED order;
//      the inverse reads psi_inv powers likewise. Bit-reversal is what lets the
//      iterative in-place algorithm visit twiddles in the right sequence.
//
//  GPU STRATEGY
//      One CUDA BLOCK transforms one polynomial. The polynomial lives in fast
//      shared memory for the duration; n/2 threads each perform exactly one
//      "butterfly" per stage, with a __syncthreads() between the log2(n) stages.
//      A whole BATCH of polynomials is transformed at once -- block b handles
//      polynomial b -- which is how we get throughput when encrypting many
//      messages in parallel.
// ============================================================================

#pragma once
#include <cstdint>
#include "params.h"

// ----------------------------------------------------------------------------
//  NttContext : everything needed to run forward/inverse transforms for a fixed
//  (n, q). Build it once with ntt_init, reuse it for every polynomial, then
//  release it with ntt_destroy.
// ----------------------------------------------------------------------------
typedef struct NttContext {
    int      n;        // transform length (ring degree); a power of two
    int      log_n;    // log2(n); the number of butterfly stages
    uint32_t q;        // modulus
    uint32_t psi;      // primitive 2n-th root of unity mod q
    uint32_t psi_inv;  // psi^{-1} mod q
    uint32_t n_inv;    // n^{-1} mod q (inverse-transform normalisation)

    // Device-side twiddle tables, each of length n. Entry i holds the relevant
    // root raised to the bit-reversal of i (see ntt.cu for how they are built).
    uint32_t* d_psi_rev;      // forward twiddles: psi^{bitrev(i)}
    uint32_t* d_psi_inv_rev;  // inverse twiddles: psi_inv^{bitrev(i)}
} NttContext;

// ============================================================================
//  PUBLIC API  (implemented in src/ntt.cu)
// ============================================================================

// Build the context for the given Ring-LWE parameters: find a primitive root,
// derive psi / psi_inv / n_inv, precompute both twiddle tables on the host, and
// upload them to the device. Aborts if the parameters do not admit an NTT
// (i.e. if 2n does not divide q-1).
void ntt_init(NttContext* ctx, const RingLweParams* p);

// In-place forward transform of `batch` polynomials stored contiguously as
// d_data[b*n + i]. After this call each polynomial is in the "NTT domain"
// (its values at the roots of unity), in bit-reversed coefficient order.
void ntt_forward(NttContext* ctx, uint32_t* d_data, int batch);

// In-place inverse transform of `batch` polynomials, undoing ntt_forward
// (including the 1/n normalisation). Returns coefficients to normal order.
void ntt_inverse(NttContext* ctx, uint32_t* d_data, int batch);

// Pointwise (Hadamard) product in the NTT domain: out[i] = a[i]*b[i] mod q,
// over batch*n elements. This is the cheap O(n) step that, sandwiched between a
// forward and an inverse transform, realises full polynomial multiplication.
void ntt_pointwise_mul(NttContext* ctx, const uint32_t* d_a,
                       const uint32_t* d_b, uint32_t* d_out, int batch);

// Convenience: full negacyclic polynomial multiply d_out = d_a * d_b for
// `batch` independent polynomial pairs. Internally forwards copies of a and b,
// multiplies pointwise, and inverse-transforms. d_a and d_b are left unchanged.
void ntt_poly_mul(NttContext* ctx, const uint32_t* d_a, const uint32_t* d_b,
                  uint32_t* d_out, int batch);

// Release the device twiddle tables.
void ntt_destroy(NttContext* ctx);
