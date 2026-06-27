// ============================================================================
//  params.h  -  Scheme parameters for plain LWE and Ring-LWE
// ----------------------------------------------------------------------------
//  A lattice cryptosystem is defined by a handful of numbers. Choosing them is
//  a balance between THREE competing pressures:
//
//      * SECURITY   - bigger dimension n and the right noise level make the
//                     underlying lattice problem hard for an attacker.
//      * CORRECTNESS- the noise must stay small enough that decryption recovers
//                     the message; too much noise and bits flip.
//      * PERFORMANCE- bigger parameters mean more arithmetic.
//
//  This header gathers those numbers into small structs plus "default" factory
//  functions, so the rest of the code never hard-codes magic constants and a
//  learner can change one place to experiment.
//
//  NOTE ON SECURITY LEVEL
//      The defaults here are chosen so the DEMO runs fast and ALWAYS decrypts
//      correctly, and so the math is easy to follow. They are in the right
//      ballpark of real schemes (our Ring-LWE n=1024, q=12289 matches the
//      historical "NewHope" proposal) but this code is a STUDY TOOL, not a
//      hardened library. Do not protect real secrets with it: it has no
//      constant-time guarantees, no side-channel hardening, and the parameters
//      have not been re-validated against the latest cryptanalysis.
// ============================================================================

#pragma once
#include <cstdint>

// ----------------------------------------------------------------------------
//  HD : a portable "host + device" qualifier.
//  When this header is compiled by the CUDA compiler (nvcc defines __CUDACC__)
//  we expand HD to `__host__ __device__` so the marked function can be called
//  from BOTH CPU and GPU code. When compiled by a plain C++ compiler the macro
//  vanishes, so the same header still works in a non-CUDA translation unit.
//  Only functions genuinely needed on the device carry it (e.g. q_half, used
//  inside encryption/decryption kernels). The struct factories below are host-
//  only and stay unqualified.
// ----------------------------------------------------------------------------
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// ============================================================================
//  LweParams : parameters of the plain ("unstructured") LWE scheme.
// ----------------------------------------------------------------------------
//  Plain LWE works with a random matrix A of shape (m x n) over Z_q.
//      n     - the SECRET DIMENSION. The secret key s is a vector of length n.
//              This is the main security parameter: the attacker faces an
//              n-dimensional lattice problem.
//      m     - the NUMBER OF SAMPLES (rows of A). The public key contains m
//              equations b = A*s + e. Encryption combines a random subset of
//              these m rows. m must exceed n for the scheme to be sound; we use
//              m = 2n. More rows -> stronger hiding, but bigger keys.
//      q     - the MODULUS. All arithmetic is mod q. We use a prime so that the
//              same q can also serve as an NTT-friendly modulus in Ring-LWE.
//      sigma - the standard deviation of the discrete-Gaussian ERROR added to
//              each public-key equation. The error is what makes LWE hard:
//              without it, the system b = A*s would be trivially solvable by
//              Gaussian elimination. Too large and decryption fails; too small
//              and it is insecure. ~3.2 is a standard textbook value.
// ============================================================================
typedef struct LweParams {
    int      n;      // secret dimension
    int      m;      // number of LWE samples / rows of A
    uint32_t q;      // modulus (prime)
    double   sigma;  // discrete-Gaussian noise standard deviation
} LweParams;

// Factory for the default plain-LWE parameter set.
// Marked `static inline` so this definition can live in a header and be
// included by multiple translation units without a linker clash.
static inline LweParams lwe_default_params(void) {
    LweParams p;
    p.n     = 512;     // 512-dimensional secret
    p.m     = 1024;    // 2n samples
    p.q     = 12289;   // prime modulus (= 3*2^12 + 1)
    p.sigma = 3.2;     // standard noise width
    return p;
}

// ============================================================================
//  RingLweParams : parameters of the Ring-LWE scheme.
// ----------------------------------------------------------------------------
//  Ring-LWE replaces the big random MATRIX A with a single random POLYNOMIAL a
//  in the ring  R_q = Z_q[x] / (x^n + 1).  Each element is a polynomial of
//  degree < n with coefficients in Z_q. The "x^n + 1" means multiplication is
//  NEGACYCLIC: when a product's degree reaches n, the term wraps around to
//  degree 0 with a MINUS sign (because x^n = -1 in this ring). This structure
//  is what lets a single polynomial multiply do the work of an entire matrix-
//  vector product, and it is computed in O(n log n) by the NTT.
//
//      n     - the ring degree AND the number of message bits packed into one
//              ciphertext. Must be a power of two so the NTT works.
//      q     - the modulus. For the NTT to exist we need a primitive 2n-th root
//              of unity mod q, which requires  2n | (q - 1).  With q = 12289 we
//              have q - 1 = 12288 = 3 * 2^12, so 2n divides q-1 for any power-of-
//              two n up to 2048. (n=1024 -> 2n=2048, and 12288/2048 = 6. Good.)
//      sigma - noise width. Slightly smaller than plain LWE's here because the
//              decryption noise in Ring-LWE grows with n (products of two small
//              polynomials), so we keep a comfortable safety margin.
// ============================================================================
typedef struct RingLweParams {
    int      n;      // ring degree / power of two / bits per ciphertext
    uint32_t q;      // NTT-friendly prime modulus
    double   sigma;  // discrete-Gaussian noise standard deviation
} RingLweParams;

// Factory for the default Ring-LWE parameter set (NewHope-style sizing).
static inline RingLweParams ringlwe_default_params(void) {
    RingLweParams p;
    p.n     = 1024;    // degree-1024 polynomials => 1024 message bits / ciphertext
    p.q     = 12289;   // same NTT-friendly prime as above
    p.sigma = 3.0;     // a touch smaller; keeps decryption failure astronomically rare
    return p;
}

// ----------------------------------------------------------------------------
//  Helper: the "half modulus" rounded down, floor(q/2).
// ----------------------------------------------------------------------------
//  Both schemes encode a message bit b in {0,1} as the value b * floor(q/2).
//  So a 0 bit sits near 0 and a 1 bit sits near q/2. After decryption we look
//  at how close the noisy value is to 0 vs q/2 to recover the bit. floor(q/2)
//  is therefore the single most important encoding constant; we centralise it
//  here so encoder and decoder can never disagree.
// ----------------------------------------------------------------------------
HD static inline uint32_t q_half(uint32_t q) {
    return q >> 1;  // floor(q/2); for q=12289 this is 6144
}
