// ============================================================================
//  tests.cu  -  Correctness test suite (the project's safety net).
// ----------------------------------------------------------------------------
//  Cryptographic code is unforgiving: a single off-by-one in a twiddle table or
//  a sign error in the negacyclic wrap silently corrupts results. These tests
//  pin down correctness by checking each layer against an INDEPENDENT reference:
//
//    1. Modular arithmetic   : spot-check add/sub/mul/pow/inv by hand.
//    2. NTT round-trip       : INTT(NTT(a)) must return the original a.
//    3. NTT vs schoolbook    : NTT-based multiply must equal an O(n^2) reference
//                              negacyclic multiply on random inputs.
//    4. Plain-LWE round-trip : decrypt(encrypt(m)) == m over many random bits.
//    5. Ring-LWE round-trip  : same, for a batch of polynomial messages.
//    6. LWE homomorphic XOR  : decrypt(c1 + c2) == m1 XOR m2.
//
//  The program prints PASS/FAIL per test and returns a non-zero exit code if
//  anything fails, so it doubles as a CI gate.
// ============================================================================

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "common.cuh"
#include "modarith.cuh"
#include "params.h"
#include "rng.cuh"
#include "ntt.cuh"
#include "lwe.cuh"
#include "ringlwe.cuh"

// Global counters so a single process can report an overall pass/fail summary.
static int g_tests = 0;
static int g_failures = 0;

// CHECK: record a boolean assertion with a label.
#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        ++g_tests;                                                              \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            printf("    [FAIL] %s\n", (msg));                                   \
        }                                                                       \
    } while (0)

// ---- small host utilities --------------------------------------------------

// Copy a device uint32 array to a freshly allocated host vector.
static std::vector<uint32_t> dev_to_host(const uint32_t* d, int count) {
    std::vector<uint32_t> h(count);
    CUDA_CHECK(cudaMemcpy(h.data(), d, (size_t)count * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    return h;
}

// Schoolbook negacyclic polynomial multiply on the host: the O(n^2) reference
// for ring multiplication modulo (x^n + 1). When i+j >= n the term wraps with a
// MINUS sign because x^n = -1.
static std::vector<uint32_t> schoolbook_negacyclic(const std::vector<uint32_t>& a,
                                                   const std::vector<uint32_t>& b,
                                                   int n, uint32_t q) {
    std::vector<uint32_t> c(n, 0u);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            uint32_t prod = mod_mul(a[i], b[j], q);
            int k = i + j;
            if (k < n) c[k]     = mod_add(c[k], prod, q);       // x^k term
            else       c[k - n] = mod_sub(c[k - n], prod, q);   // wraps to -prod
        }
    }
    return c;
}

// ============================================================================
//  TEST 1: modular arithmetic
// ============================================================================
static void test_modarith() {
    printf("[1] modular arithmetic\n");
    const uint32_t q = 12289;
    CHECK(mod_add(12288, 5, q) == 4,            "mod_add wrap");
    CHECK(mod_sub(3, 10, q) == q - 7,           "mod_sub negative");
    CHECK(mod_mul(12288, 12288, q) == 1,        "mod_mul (-1)*(-1)=1");
    CHECK(mod_pow(3, 0, q) == 1,                "mod_pow exp0");
    // a * a^{-1} == 1 for several a
    bool inv_ok = true;
    for (uint32_t a = 1; a < 50; ++a)
        if (mod_mul(a, mod_inv(a, q), q) != 1) inv_ok = false;
    CHECK(inv_ok, "mod_inv (a * a^-1 == 1)");
}

// ============================================================================
//  TEST 2 & 3: NTT round-trip and NTT-multiply vs schoolbook
// ============================================================================
static void test_ntt() {
    printf("[2/3] NTT round-trip and multiplication\n");
    RingLweParams p = ringlwe_default_params();
    const int n = p.n;
    const uint32_t q = p.q;

    NttContext ctx;
    ntt_init(&ctx, &p);

    // --- random polynomial a, and a copy we keep for comparison ---
    uint32_t* d_a = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, (size_t)n * sizeof(uint32_t)));
    rng_fill_uniform(d_a, n, q, /*seed=*/123, RNG_STREAM_MATRIX);
    std::vector<uint32_t> a_before = dev_to_host(d_a, n);

    // --- round trip: INTT(NTT(a)) == a ---
    ntt_forward(&ctx, d_a, 1);
    ntt_inverse(&ctx, d_a, 1);
    std::vector<uint32_t> a_after = dev_to_host(d_a, n);
    bool roundtrip_ok = true;
    for (int i = 0; i < n; ++i)
        if (a_before[i] != a_after[i]) { roundtrip_ok = false; break; }
    CHECK(roundtrip_ok, "INTT(NTT(a)) == a");

    // --- multiply: NTT-based vs schoolbook on random a, b ---
    CUDA_CHECK(cudaMemcpy(d_a, a_before.data(), (size_t)n * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));               // restore a
    uint32_t* d_b   = nullptr;
    uint32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_b,   (size_t)n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)n * sizeof(uint32_t)));
    rng_fill_uniform(d_b, n, q, /*seed=*/456, RNG_STREAM_SECRET);
    std::vector<uint32_t> b_host = dev_to_host(d_b, n);

    ntt_poly_mul(&ctx, d_a, d_b, d_out, 1);
    std::vector<uint32_t> got = dev_to_host(d_out, n);
    std::vector<uint32_t> want = schoolbook_negacyclic(a_before, b_host, n, q);

    bool mul_ok = true;
    for (int i = 0; i < n; ++i)
        if (got[i] != want[i]) { mul_ok = false; break; }
    CHECK(mul_ok, "NTT multiply == schoolbook negacyclic multiply");

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    ntt_destroy(&ctx);
}

// ============================================================================
//  TEST 4 & 6: plain-LWE round-trip and homomorphic XOR
// ============================================================================
static void test_lwe() {
    printf("[4/6] plain-LWE round-trip and homomorphic XOR\n");
    LweParams p = lwe_default_params();

    LweKeys keys;
    lwe_keygen(&keys, &p, /*seed=*/2024);

    // Random message of many bits.
    const int N = 4096;
    std::vector<uint32_t> msg(N), out(N);
    for (int i = 0; i < N; ++i) msg[i] = (uint32_t)(rng_bit(7, 1, i));

    LweCiphertext ct;
    lwe_encrypt(&ct, &keys, msg.data(), N, /*seed=*/99);
    lwe_decrypt(out.data(), &ct, &keys);

    bool rt_ok = true;
    for (int i = 0; i < N; ++i) if (out[i] != msg[i]) { rt_ok = false; break; }
    CHECK(rt_ok, "LWE decrypt(encrypt(m)) == m");

    // Homomorphic XOR: encrypt two messages, add ciphertexts, decrypt -> XOR.
    std::vector<uint32_t> m1(N), m2(N), xr(N);
    for (int i = 0; i < N; ++i) { m1[i] = rng_bit(11, 1, i); m2[i] = rng_bit(22, 1, i); }
    LweCiphertext c1, c2, csum;
    lwe_encrypt(&c1, &keys, m1.data(), N, /*seed=*/100);
    lwe_encrypt(&c2, &keys, m2.data(), N, /*seed=*/200);
    lwe_homomorphic_add(&csum, &c1, &c2, &p);
    lwe_decrypt(xr.data(), &csum, &keys);

    bool xor_ok = true;
    for (int i = 0; i < N; ++i)
        if (xr[i] != (m1[i] ^ m2[i])) { xor_ok = false; break; }
    CHECK(xor_ok, "LWE decrypt(c1 + c2) == m1 XOR m2");

    lwe_free_ciphertext(&ct);
    lwe_free_ciphertext(&c1);
    lwe_free_ciphertext(&c2);
    lwe_free_ciphertext(&csum);
    lwe_free_keys(&keys);
}

// ============================================================================
//  TEST 5: Ring-LWE round-trip (batch of messages)
// ============================================================================
static void test_ringlwe() {
    printf("[5] Ring-LWE round-trip\n");
    RingLweParams p = ringlwe_default_params();
    const int n = p.n;
    const int batch = 8;
    const int total = n * batch;

    NttContext ctx;
    ntt_init(&ctx, &p);

    RingLweKeys keys;
    ring_keygen(&keys, &ctx, &p, /*seed=*/555);

    std::vector<uint32_t> msg(total), out(total);
    for (int i = 0; i < total; ++i) msg[i] = rng_bit(33, 1, i);

    RingLweCiphertext ct;
    ring_encrypt(&ct, &keys, &ctx, msg.data(), batch, /*seed=*/777);
    ring_decrypt(out.data(), &ct, &keys, &ctx);

    int mismatches = 0;
    for (int i = 0; i < total; ++i) if (out[i] != msg[i]) ++mismatches;
    if (mismatches) printf("    (ring mismatches: %d / %d bits)\n", mismatches, total);
    CHECK(mismatches == 0, "Ring-LWE decrypt(encrypt(m)) == m");

    ring_free_ciphertext(&ct);
    ring_free_keys(&keys);
    ntt_destroy(&ctx);
}

// ============================================================================
//  main: run all tests, print a summary, return non-zero on any failure.
// ============================================================================
int main() {
    printf("==================================================\n");
    printf("  CUDA-LWE-RingLWE  -  correctness test suite\n");
    printf("==================================================\n");

    test_modarith();
    test_ntt();
    test_lwe();
    test_ringlwe();

    printf("--------------------------------------------------\n");
    printf("  %d checks, %d failures\n", g_tests, g_failures);
    printf("  RESULT: %s\n", (g_failures == 0) ? "ALL TESTS PASSED" : "FAILURES");
    printf("==================================================\n");
    return (g_failures == 0) ? 0 : 1;
}
