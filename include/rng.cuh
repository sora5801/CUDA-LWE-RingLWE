// ============================================================================
//  rng.cuh  -  Parallel random number generation and noise sampling on the GPU
// ----------------------------------------------------------------------------
//  WHAT RANDOMNESS DO LATTICE SCHEMES NEED?
//      * UNIFORM values in [0, q):  the public matrix/polynomial A, which must
//        look completely random.
//      * SMALL "GAUSSIAN" values:   the secret s and the error e, drawn from a
//        narrow discrete Gaussian centred at 0 (most samples are -3..+3). The
//        error is the secret sauce that makes LWE hard.
//      * BINARY values {0,1}:       the random selection vector r used when
//        encrypting in the plain-LWE (Regev) scheme.
//
//  THE GPU RNG CHALLENGE
//      A classic CPU RNG keeps a mutable "state" and advances it on every call.
//      That is a disaster on a GPU where tens of thousands of threads would
//      fight over one shared state. The modern fix is a COUNTER-BASED RNG
//      (CBRNG): instead of evolving a state, we treat the random stream as a
//      pure function  rng(seed, stream, counter) -> bits.  Any thread can jump
//      directly to "its" random number with no coordination, the result is
//      perfectly reproducible (great for debugging and for unit tests), and
//      there is no contention. We implement a small, well-known mixing function
//      (SplitMix64) as that pure function.
//
//      * seed    : one 64-bit value chosen per program run (or fixed for
//                  reproducibility).
//      * stream  : which logical quantity we are sampling (secret vs error vs
//                  matrix ...), so independent quantities use independent random
//                  substreams even with the same seed.
//      * counter : usually the array index, so element i gets its own draw.
//
//  This header defines the device-side primitives as inline functions plus the
//  declarations of the host-side "fill an array" launchers implemented in
//  rng.cu.
// ============================================================================

#pragma once
#include <cstdint>
#include <math.h>      // log, sqrt, cos, rint  (works in both host and device)
#include "modarith.cuh"

// Named substream identifiers. Using distinct stream ids for distinct purposes
// guarantees that, even under the same seed, the secret key and the error and
// the public matrix are drawn from statistically independent sequences. The
// exact numeric values are arbitrary; they only need to differ.
#define RNG_STREAM_MATRIX    1ull   // uniform A (plain LWE) / polynomial a (ring)
#define RNG_STREAM_SECRET    2ull   // secret key s
#define RNG_STREAM_ERROR     3ull   // public-key error e
#define RNG_STREAM_R         4ull   // encryption randomness r
#define RNG_STREAM_E1        5ull   // encryption error e1 (ring)
#define RNG_STREAM_E2        6ull   // encryption error e2 (ring)

// 2*pi as a literal, since M_PI is not guaranteed to be defined by <math.h>.
#define RNG_TWO_PI 6.28318530717958647692

// ----------------------------------------------------------------------------
//  splitmix64 : the core bit-mixing / hashing function.
// ----------------------------------------------------------------------------
//  Given any 64-bit input, this scrambles it into a well-distributed 64-bit
//  output. It is the finalizer from Sebastiano Vigna's SplitMix64 generator:
//  a sequence of "xor-shift then multiply by a large odd constant" steps that
//  thoroughly diffuses every input bit across the output. It is NOT a
//  cryptographic hash (do not use it where adversarial collision-resistance is
//  needed), but it is excellent and extremely fast for sampling, simulation and
//  this kind of teaching code.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;                 // add the golden-ratio constant
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x =  x ^ (x >> 31);
    return x;
}

// ----------------------------------------------------------------------------
//  rng_bits : the pure counter-based generator, rng(seed, stream, counter).
// ----------------------------------------------------------------------------
//  We fold the three inputs into one 64-bit word (multiplying stream and
//  counter by distinct large odd constants so they occupy the word differently)
//  and pass the result through TWO rounds of splitmix64 for good measure. The
//  output is a full 64-bit pseudo-random word that depends deterministically on
//  all three inputs.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint64_t rng_bits(uint64_t seed, uint64_t stream, uint64_t counter) {
    uint64_t mixed = seed
                   ^ (stream  * 0x9E3779B97F4A7C15ull)
                   ^ (counter * 0xD1B54A32D192ED03ull);
    return splitmix64(splitmix64(mixed));
}

// ----------------------------------------------------------------------------
//  rng_open01 : convert a 64-bit word to a double in the OPEN interval (0, 1).
// ----------------------------------------------------------------------------
//  We keep the top 53 bits (the mantissa width of a double) and shift them into
//  [0, 1). Adding 0.5 of a step before scaling nudges the value strictly inside
//  (0, 1); this matters for Box-Muller below, which calls log() and must never
//  receive exactly 0.
//  2^53 = 9007199254740992.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
double rng_open01(uint64_t bits) {
    return ((double)(bits >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// ----------------------------------------------------------------------------
//  rng_uniform_modq : a uniform integer in [0, q).
// ----------------------------------------------------------------------------
//  We simply reduce a 64-bit random word modulo q. There is a tiny "modulo
//  bias" because 2^64 is not an exact multiple of q, but with q < 2^14 the bias
//  is on the order of q / 2^64 ~ 10^-15 and utterly negligible for this purpose
//  (a production library that needs perfect uniformity would use rejection
//  sampling instead).
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t rng_uniform_modq(uint64_t seed, uint64_t stream, uint64_t counter,
                          uint32_t q) {
    return mod_reduce(rng_bits(seed, stream, counter), q);
}

// ----------------------------------------------------------------------------
//  rng_bit : a single uniform random bit in {0, 1}.
// ----------------------------------------------------------------------------
//  The least-significant bit of a well-mixed word is itself an unbiased coin
//  flip. Used to build the binary selection vector r in plain-LWE encryption.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t rng_bit(uint64_t seed, uint64_t stream, uint64_t counter) {
    return (uint32_t)(rng_bits(seed, stream, counter) & 1ull);
}

// ----------------------------------------------------------------------------
//  to_modq_signed : map a SIGNED integer (e.g. a noise sample -4..+4) into Z_q.
// ----------------------------------------------------------------------------
//  Noise samples are centred at zero and can be negative. In Z_q a value of -1
//  is represented as q-1, -2 as q-2, and so on. This helper performs that
//  reduction safely for any signed input.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t to_modq_signed(int32_t v, uint32_t q) {
    int32_t r = v % (int32_t)q;     // r in (-q, q)
    if (r < 0) r += (int32_t)q;     // shift negatives into [0, q)
    return (uint32_t)r;
}

// ----------------------------------------------------------------------------
//  rng_gaussian_int : an integer sample from a discrete Gaussian of width sigma.
// ----------------------------------------------------------------------------
//  METHOD: the Box-Muller transform. Given two independent uniforms u1, u2 in
//  (0,1), the value
//          z = sqrt(-2 ln u1) * cos(2*pi*u2)
//  is a standard normal sample (mean 0, variance 1). We scale by sigma and
//  ROUND to the nearest integer to obtain a "rounded Gaussian", a simple and
//  perfectly adequate discrete error distribution for teaching LWE. (Real
//  high-assurance schemes often use a centred binomial distribution instead,
//  which is constant-time and avoids floating point; we discuss that trade-off
//  in the docs.)
//
//  We derive the two required uniforms from ONE counter by re-hashing the base
//  word with two different tweaks, so the caller still only manages a single
//  (stream, counter) coordinate per sample.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
int32_t rng_gaussian_int(uint64_t seed, uint64_t stream, uint64_t counter,
                         double sigma) {
    uint64_t base = rng_bits(seed, stream, counter);
    double u1 = rng_open01(splitmix64(base ^ 0xA5A5A5A5A5A5A5A5ull));
    double u2 = rng_open01(splitmix64(base ^ 0x5A5A5A5A5A5A5A5Aull));
    double z  = sqrt(-2.0 * log(u1)) * cos(RNG_TWO_PI * u2);  // standard normal
    return (int32_t)rint(z * sigma);                          // round to nearest
}

// ============================================================================
//  HOST-SIDE LAUNCHERS  (implemented in src/rng.cu)
// ----------------------------------------------------------------------------
//  These convenience functions fill an entire DEVICE array in parallel, one
//  CUDA thread per element, using the element index as the counter. They hide
//  the launch configuration so the scheme code reads cleanly.
//      d_out  : pointer to a device buffer of `count` uint32_t values.
//      count  : number of elements to generate.
//      q      : modulus (for the uniform/gaussian variants).
//      sigma  : Gaussian width (gaussian variant only).
//      seed   : per-run seed.
//      stream : which logical quantity (use the RNG_STREAM_* constants).
// ============================================================================
void rng_fill_uniform (uint32_t* d_out, int count, uint32_t q,
                       uint64_t seed, uint64_t stream);

void rng_fill_gaussian(uint32_t* d_out, int count, uint32_t q, double sigma,
                       uint64_t seed, uint64_t stream);

void rng_fill_binary  (uint32_t* d_out, int count,
                       uint64_t seed, uint64_t stream);
