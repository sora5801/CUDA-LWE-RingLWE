// ============================================================================
//  modarith.cuh  -  Modular arithmetic over Z_q (the integers modulo q)
// ----------------------------------------------------------------------------
//  WHY THIS FILE EXISTS
//      Every lattice scheme in this project computes with integers "modulo q":
//      a fixed prime such as q = 12289. A value x in Z_q is any integer in the
//      range [0, q). Addition, subtraction and multiplication all "wrap around"
//      so the result stays in that range. This file provides correct, overflow-
//      safe implementations of those operations, plus modular exponentiation
//      and modular inverse, which we need to build the Number Theoretic
//      Transform (NTT) later.
//
//  KEY DESIGN DECISION: header-only, inline, __host__ __device__
//      Each function is defined here as `__host__ __device__ __forceinline__`.
//          * __host__ __device__  -> the SAME source compiles for CPU and GPU.
//            We genuinely need both: the host computes NTT twiddle-factor tables
//            and verifies results; the device runs the bulk arithmetic.
//          * __forceinline__      -> the compiler pastes the body directly into
//            the caller. These functions are tiny and called billions of times,
//            so a real function call (with its register save/restore) would be
//            pure overhead. Inlining also lets the compiler keep intermediate
//            values in registers.
//      Because the definitions live entirely in the header and are inline,
//      including this file from many .cu files does NOT cause "multiple
//      definition" linker errors and does NOT require CUDA relocatable device
//      code / device linking. This keeps the build simple.
//
//  NUMBER REPRESENTATION
//      A coefficient mod q is stored in a uint32_t. With q < 2^31 every value
//      fits comfortably. Products of two such values can be as large as
//      (2^31-1)^2 ~ 2^62, which overflows 32 bits, so we compute products in a
//      uint64_t before reducing. This "widen, multiply, reduce" pattern is the
//      heart of safe modular multiplication.
// ============================================================================

#pragma once
#include <cstdint>

// ----------------------------------------------------------------------------
//  mod_add : (a + b) mod q
// ----------------------------------------------------------------------------
//  PRECONDITION: 0 <= a < q and 0 <= b < q (both already reduced).
//  Since a, b < q < 2^31, the sum a + b < 2^32 and never overflows a uint32_t.
//  If the sum reached or exceeded q we subtract q exactly once to wrap it back
//  into [0, q). We deliberately avoid the "% q" operator here: a single compare
//  and conditional subtract is much cheaper than a hardware integer division,
//  and on the GPU division is especially expensive.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t mod_add(uint32_t a, uint32_t b, uint32_t q) {
    uint32_t s = a + b;          // safe: a + b < 2q < 2^32
    return (s >= q) ? (s - q) : s;
}

// ----------------------------------------------------------------------------
//  mod_sub : (a - b) mod q
// ----------------------------------------------------------------------------
//  PRECONDITION: 0 <= a < q and 0 <= b < q.
//  If a >= b the difference is already in range. Otherwise a - b would be
//  negative; in unsigned arithmetic that wraps to a huge number, so instead we
//  compute a + q - b, which lands back in [0, q). Again, no "%" needed.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t mod_sub(uint32_t a, uint32_t b, uint32_t q) {
    return (a >= b) ? (a - b) : (a + q - b);
}

// ----------------------------------------------------------------------------
//  mod_mul : (a * b) mod q
// ----------------------------------------------------------------------------
//  PRECONDITION: 0 <= a, b < q with q < 2^31 (true for all our moduli).
//  The product a*b can be up to ~2^62, so we widen one operand to uint64_t to
//  force a 64-bit multiply, then reduce with a single "%". This is the simplest
//  CORRECT modular multiply. It uses one 64-bit integer division (the "%"),
//  which is not the fastest possible (Barrett or Montgomery reduction avoid the
//  division), but it is unambiguous and easy to verify. We discuss the faster
//  alternatives in docs/03-ring-lwe-and-ntt.md; clarity first.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t mod_mul(uint32_t a, uint32_t b, uint32_t q) {
    uint64_t product = (uint64_t)a * (uint64_t)b;  // exact 64-bit product
    return (uint32_t)(product % (uint64_t)q);      // fold back into [0, q)
}

// ----------------------------------------------------------------------------
//  mod_reduce : map an arbitrary unsigned value into [0, q)
// ----------------------------------------------------------------------------
//  Useful when a value might not yet be reduced (e.g. freshly generated random
//  bits). Uses one "%". Inputs here are bounded by 2^64.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t mod_reduce(uint64_t x, uint32_t q) {
    return (uint32_t)(x % (uint64_t)q);
}

// ----------------------------------------------------------------------------
//  mod_pow : modular exponentiation, base^exp mod q
// ----------------------------------------------------------------------------
//  Computes base^exp mod q using "square-and-multiply" (a.k.a. binary
//  exponentiation). Instead of multiplying `base` by itself `exp` times
//  (O(exp) work), we walk the bits of `exp`: square the running accumulator at
//  every step, and multiply in the current power of `base` whenever the bit is
//  set. This costs O(log exp) multiplications.
//
//  We need this for two things:
//      * Finding NTT roots of unity (raising a generator to a power).
//      * Computing modular inverses via Fermat's Little Theorem (see mod_inv).
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t mod_pow(uint32_t base, uint32_t exp, uint32_t q) {
    uint32_t result = 1u;          // multiplicative identity
    base = base % q;               // ensure base is reduced
    while (exp > 0u) {
        if (exp & 1u) {            // if the lowest bit of exp is set ...
            result = mod_mul(result, base, q);  // ... fold in this power
        }
        base = mod_mul(base, base, q);  // square the base for the next bit
        exp >>= 1u;                     // advance to the next bit of exp
    }
    return result;
}

// ----------------------------------------------------------------------------
//  mod_inv : modular multiplicative inverse, a^{-1} mod q  (q must be PRIME)
// ----------------------------------------------------------------------------
//  We use Fermat's Little Theorem: if q is prime and a is not a multiple of q,
//  then  a^(q-1) = 1 (mod q),  hence  a^(q-2) = a^{-1} (mod q).
//  So the inverse is just a modular exponentiation. All our moduli (e.g. 12289)
//  are prime, so this is valid. (For a composite modulus you would instead use
//  the Extended Euclidean Algorithm.)
//
//  We need inverses to compute psi^{-1} and n^{-1} for the inverse NTT.
// ----------------------------------------------------------------------------
__host__ __device__ __forceinline__
uint32_t mod_inv(uint32_t a, uint32_t q) {
    return mod_pow(a, q - 2u, q);
}
