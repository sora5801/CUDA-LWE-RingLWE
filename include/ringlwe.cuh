// ============================================================================
//  ringlwe.cuh  -  Ring-LWE public-key encryption (the LPR / NewHope style)
// ----------------------------------------------------------------------------
//  FROM MATRICES TO POLYNOMIALS
//      Plain LWE stores a big random matrix A and does matrix-vector products.
//      Ring-LWE replaces A with a single random POLYNOMIAL a in
//          R_q = Z_q[x] / (x^n + 1),
//      and replaces every matrix-vector product with a single POLYNOMIAL
//      MULTIPLICATION (computed in O(n log n) by the NTT in ntt.cuh). This
//      shrinks the public key from O(n^2) numbers to O(n), and lets ONE
//      ciphertext carry n message bits at once (one bit per coefficient).
//
//  THE SCHEME (LPR encryption)
//      KeyGen : a <- uniform in R_q ;  s, e <- small.   b = a*s + e.
//               Public key (a, b), secret key s.
//      Encrypt(message bits m_0..m_{n-1}):
//               encode M = sum m_i * floor(q/2) * x^i
//               r, e1, e2 <- small
//               u = a*r + e1
//               v = b*r + e2 + M
//               ciphertext (u, v)
//      Decrypt: d = v - u*s
//               = (a*s+e)*r + e2 + M - (a*r+e1)*s
//               = M + (e*r + e2 - e1*s)         [the a*r*s terms cancel]
//               Each coefficient of d is M's coefficient plus small noise, so
//               proximity to floor(q/2) reveals each message bit.
//
//  WHY THE NOISE STAYS MANAGEABLE
//      The leftover noise e*r - e1*s + e2 is a sum of products of SMALL
//      polynomials. Each coefficient is a sum of ~n tiny terms, so its standard
//      deviation grows like sqrt(n)*sigma^2 -- for n=1024, sigma=3 that is a few
//      hundred, comfortably below the decoding threshold q/4 ~ 3072. Hence
//      decryption essentially never fails (probability ~ 10^-11 per polynomial).
//
//  PERFORMANCE NOTE: KEYS LIVE IN TWO FORMS
//      We keep a, b, s both as ordinary coefficient arrays (the mathematical
//      objects) AND pre-transformed into the NTT domain (d_*_ntt). Encryption
//      and decryption then only need to transform the *fresh* per-message
//      polynomials, multiply pointwise against the cached transforms, and
//      inverse-transform -- saving repeated transforms of the fixed keys.
// ============================================================================

#pragma once
#include <cstdint>
#include "params.h"
#include "ntt.cuh"

// ----------------------------------------------------------------------------
//  RingLweKeys : key material in both coefficient and NTT domains.
//  Every pointer is DEVICE memory; each array has length n (the ring degree).
// ----------------------------------------------------------------------------
typedef struct RingLweKeys {
    uint32_t* d_a;       // public polynomial a, coefficient domain
    uint32_t* d_b;       // public polynomial b = a*s + e, coefficient domain
    uint32_t* d_s;       // secret polynomial s, coefficient domain (SECRET)
    uint32_t* d_a_ntt;   // NTT(a), cached for fast encryption
    uint32_t* d_b_ntt;   // NTT(b), cached for fast encryption
    uint32_t* d_s_ntt;   // NTT(s), cached for fast decryption
    RingLweParams params;
} RingLweKeys;

// ----------------------------------------------------------------------------
//  RingLweCiphertext : a batch of `batch` ciphertexts, each two polynomials.
//  d_u and d_v are stored contiguously as [message][coefficient], i.e.
//  d_u[msg*n + i] is coefficient i of u for message `msg`.
// ----------------------------------------------------------------------------
typedef struct RingLweCiphertext {
    uint32_t* d_u;   // batch*n
    uint32_t* d_v;   // batch*n
    int       batch; // number of independent messages packed here
} RingLweCiphertext;

// ============================================================================
//  PUBLIC API  (implemented in src/ringlwe.cu). All take an already-initialised
//  NttContext (from ntt_init) matching params.n / params.q.
// ============================================================================

// Generate a key pair on the GPU and pre-compute the cached NTT transforms.
void ring_keygen(RingLweKeys* keys, NttContext* ctx,
                 const RingLweParams* p, uint64_t seed);

// Encrypt `batch` messages. h_msg_bits holds batch*n bits (0/1) in host memory,
// laid out as [message][coefficient]. Allocates ct's device buffers.
//   seed : drives the fresh per-message randomness r, e1, e2.
void ring_encrypt(RingLweCiphertext* ct, const RingLweKeys* keys,
                  NttContext* ctx, const uint32_t* h_msg_bits, int batch,
                  uint64_t seed);

// Decrypt back into batch*n bits written to host memory at h_out_bits.
void ring_decrypt(uint32_t* h_out_bits, const RingLweCiphertext* ct,
                  const RingLweKeys* keys, NttContext* ctx);

// Release device memory.
void ring_free_keys(RingLweKeys* keys);
void ring_free_ciphertext(RingLweCiphertext* ct);
