// ============================================================================
//  lwe.cuh  -  Plain (matrix) LWE public-key encryption: Regev's scheme
// ----------------------------------------------------------------------------
//  THE SCHEME IN ONE PARAGRAPH
//      Pick a random matrix A (m x n) over Z_q and a small secret vector s
//      (length n). Publish A together with b = A*s + e, where e is small noise.
//      Recovering s from (A, b) is the "Learning With Errors" problem, believed
//      hard even for quantum computers. To ENCRYPT one message bit, pick a
//      random 0/1 vector r (length m) and send the pair
//          u = A^T r          (length n)
//          v = b^T r + bit*floor(q/2)   (a single value)
//      To DECRYPT, compute  v - s^T u (mod q). Algebraically this equals
//          (A s + e)^T r + bit*floor(q/2) - s^T A^T r
//        = e^T r + bit*floor(q/2),
//      because s^T A^T r and (A s)^T r are the same number and cancel. The
//      leftover e^T r is small, so the result sits near 0 (bit 0) or near
//      floor(q/2) (bit 1), and we read off the bit by proximity.
//
//  WHY IT MAPS SO WELL ONTO A GPU
//      The expensive steps are matrix-vector products. We ENCRYPT MANY BITS AT
//      ONCE: stack the per-bit r vectors as columns of a matrix R, and then
//      U = A^T R becomes a single matrix-matrix product. Every entry of U is an
//      independent dot product -> one GPU thread each. This is exactly the kind
//      of dense linear algebra GPUs were built for.
//
//  MEMORY LAYOUTS (all row-major, all on the DEVICE)
//      A : m*n   uint32   A[i*n + k] is row i, column k
//      s : n     uint32   secret
//      b : m     uint32   public vector
//      For a batch of `num_bits` ciphertexts:
//      U : n*num_bits  uint32   U[k*num_bits + j] = coordinate k of ct j
//      v : num_bits    uint32   the scalar part of ct j
// ============================================================================

#pragma once
#include <cstdint>
#include "params.h"

// ----------------------------------------------------------------------------
//  LweKeys : a key pair plus the parameters that produced it.
// ----------------------------------------------------------------------------
//  All three pointers refer to DEVICE memory. The secret s is part of this
//  struct purely for convenience in a demo; in a real system the secret would
//  never sit next to the public key.
// ----------------------------------------------------------------------------
typedef struct LweKeys {
    uint32_t* d_A;     // device matrix A, size m*n  (PUBLIC)
    uint32_t* d_s;     // device secret s, size n    (SECRET)
    uint32_t* d_b;     // device vector b, size m    (PUBLIC)
    LweParams params;  // n, m, q, sigma used to build the keys
} LweKeys;

// ----------------------------------------------------------------------------
//  LweCiphertext : a batch of `num_bits` independently encrypted bits.
// ----------------------------------------------------------------------------
typedef struct LweCiphertext {
    uint32_t* d_U;     // device, size n*num_bits  (the vector parts)
    uint32_t* d_v;     // device, size num_bits    (the scalar parts)
    int       num_bits;// how many bits this ciphertext batch carries
} LweCiphertext;

// ============================================================================
//  PUBLIC API  (implemented in src/lwe.cu)
// ============================================================================

// Generate a fresh key pair on the GPU. Allocates device memory inside `keys`;
// the caller must later release it with lwe_free_keys.
//   seed : controls all randomness; reuse the same seed to reproduce a key.
void lwe_keygen(LweKeys* keys, const LweParams* p, uint64_t seed);

// Encrypt `num_bits` message bits (each h_msg_bits[j] must be 0 or 1, supplied
// in HOST memory). Allocates the ciphertext buffers inside `ct`.
//   seed : controls the per-bit random selection vectors r. Use a DIFFERENT
//          seed (or fresh randomness) for every encryption in real use, so the
//          same message never encrypts to the same ciphertext.
void lwe_encrypt(LweCiphertext* ct, const LweKeys* keys,
                 const uint32_t* h_msg_bits, int num_bits, uint64_t seed);

// Decrypt a ciphertext batch back into `num_bits` bits, written to HOST memory
// at h_out_bits (which must have room for ct->num_bits entries).
void lwe_decrypt(uint32_t* h_out_bits, const LweCiphertext* ct,
                 const LweKeys* keys);

// BONUS: homomorphic addition. Produces a ciphertext whose decryption is the
// bitwise XOR of the two inputs' messages, WITHOUT ever decrypting them. This
// demonstrates the additive homomorphism at the heart of all LWE-based fully
// homomorphic encryption. Both inputs must have the same num_bits.
void lwe_homomorphic_add(LweCiphertext* out, const LweCiphertext* a,
                         const LweCiphertext* b, const LweParams* p);

// Release the device memory held by a key pair / ciphertext.
void lwe_free_keys(LweKeys* keys);
void lwe_free_ciphertext(LweCiphertext* ct);
