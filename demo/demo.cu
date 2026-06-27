// ============================================================================
//  demo.cu  -  A guided, end-to-end showcase of the whole project.
// ----------------------------------------------------------------------------
//  Run this executable to see, in one place:
//      * the GPU it is running on;
//      * plain-LWE: encrypting/decrypting a real text message, a peek at how
//        random the ciphertext looks, and the additive homomorphism (XOR);
//      * Ring-LWE: a single ciphertext that carries 1024 bits at once, the NTT
//        roots that make it work, and a batched-throughput measurement.
//
//  The program is written to be READ as much as run: each section narrates what
//  it is doing and why, mirroring the math in the docs/ folder. It depends only
//  on the public APIs in the include/ headers -- never on kernel internals --
//  which is exactly how a real application would consume the library.
// ============================================================================

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "common.cuh"
#include "modarith.cuh"
#include "params.h"
#include "rng.cuh"
#include "ntt.cuh"
#include "lwe.cuh"
#include "ringlwe.cuh"

// ----------------------------------------------------------------------------
//  Helpers: convert between an ASCII string and a vector of bits (0/1).
//  We use MSB-first within each byte so the bit stream reads in natural order.
// ----------------------------------------------------------------------------
static std::vector<uint32_t> text_to_bits(const std::string& text) {
    std::vector<uint32_t> bits;
    bits.reserve(text.size() * 8);
    for (unsigned char c : text)
        for (int b = 7; b >= 0; --b)
            bits.push_back((c >> b) & 1u);
    return bits;
}

static std::string bits_to_text(const std::vector<uint32_t>& bits, int nbits) {
    std::string out;
    for (int i = 0; i + 8 <= nbits; i += 8) {
        unsigned char c = 0;
        for (int b = 0; b < 8; ++b) c = (unsigned char)((c << 1) | (bits[i + b] & 1u));
        out.push_back((char)c);
    }
    return out;
}

// Pretty section header.
static void banner(const char* title) {
    printf("\n");
    printf("============================================================\n");
    printf("  %s\n", title);
    printf("============================================================\n");
}

// ============================================================================
//  Print which GPU we are on and a few key limits, so the reader can connect
//  the timings below to real hardware.
// ============================================================================
static void print_gpu_info() {
    banner("GPU INFORMATION");
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("  Device              : %s\n", prop.name);
    printf("  Compute capability  : %d.%d\n", prop.major, prop.minor);
    printf("  Multiprocessors(SM) : %d\n", prop.multiProcessorCount);
    printf("  Global memory       : %.1f GB\n",
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("  Max threads / block : %d\n", prop.maxThreadsPerBlock);
    printf("  Shared mem / block  : %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("  Warp size           : %d\n", prop.warpSize);
}

// ============================================================================
//  SECTION 1 : Plain LWE (Regev) public-key encryption of a text message.
// ============================================================================
static void demo_plain_lwe() {
    banner("PLAIN LWE  (Regev public-key encryption)");
    LweParams p = lwe_default_params();
    printf("  Parameters: n=%d (secret dim), m=%d (samples), q=%u, sigma=%.2f\n",
           p.n, p.m, p.q, p.sigma);
    printf("  Public key A is an %d x %d matrix over Z_q (~%.1f MB).\n",
           p.m, p.n, (double)p.m * p.n * sizeof(uint32_t) / (1024.0 * 1024.0));
    printf("  Each message BIT becomes its own ciphertext (u in Z_q^%d, v in Z_q).\n", p.n);

    // --- message ---
    std::string message = "Lattice crypto on a GPU!";
    std::vector<uint32_t> bits = text_to_bits(message);
    int N = (int)bits.size();
    printf("\n  Message  : \"%s\"  (%zu bytes -> %d bits, encrypted in parallel)\n",
           message.c_str(), message.size(), N);

    // --- key generation (timed) ---
    LweKeys keys;
    CudaTimer t;
    t.start();
    lwe_keygen(&keys, &p, /*seed=*/0xABCDEF);
    float t_keygen = t.stop();

    // --- encryption (timed) ---
    LweCiphertext ct;
    t.start();
    lwe_encrypt(&ct, &keys, bits.data(), N, /*seed=*/0x123456);
    float t_enc = t.stop();

    // --- peek at the ciphertext: it should look like uniform noise ---
    std::vector<uint32_t> v_sample(8);
    CUDA_CHECK(cudaMemcpy(v_sample.data(), ct.d_v, 8 * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
    printf("\n  First 8 ciphertext scalars v[j] (look uniformly random in [0,%u)):\n   ", p.q);
    for (int i = 0; i < 8; ++i) printf(" %5u", v_sample[i]);
    printf("\n");

    // --- decryption (timed) ---
    std::vector<uint32_t> out(N);
    t.start();
    lwe_decrypt(out.data(), &ct, &keys);
    float t_dec = t.stop();

    // --- verify ---
    int errors = 0;
    for (int i = 0; i < N; ++i) if (out[i] != bits[i]) ++errors;
    std::string recovered = bits_to_text(out, N);
    printf("\n  Recovered: \"%s\"\n", recovered.c_str());
    printf("  Bit errors: %d / %d   ->  %s\n", errors, N,
           errors == 0 ? "PERFECT ROUND-TRIP" : "DECRYPTION FAILED");
    printf("\n  Timings (GPU):  keygen %.3f ms | encrypt %.3f ms | decrypt %.3f ms\n",
           t_keygen, t_enc, t_dec);

    // --- homomorphic XOR demonstration ---
    printf("\n  -- Additive homomorphism: add two ciphertexts WITHOUT decrypting --\n");
    const int K = 16;
    std::vector<uint32_t> a(K), b(K), x(K);
    for (int i = 0; i < K; ++i) { a[i] = rng_bit(1, 1, i); b[i] = rng_bit(2, 1, i); }
    LweCiphertext ca, cb, cs;
    lwe_encrypt(&ca, &keys, a.data(), K, 0x1);
    lwe_encrypt(&cb, &keys, b.data(), K, 0x2);
    lwe_homomorphic_add(&cs, &ca, &cb, &p);
    lwe_decrypt(x.data(), &cs, &keys);
    printf("     a       : "); for (int i = 0; i < K; ++i) printf("%u", a[i]); printf("\n");
    printf("     b       : "); for (int i = 0; i < K; ++i) printf("%u", b[i]); printf("\n");
    printf("     dec(a+b): "); for (int i = 0; i < K; ++i) printf("%u", x[i]); printf("\n");
    printf("     a XOR b : "); for (int i = 0; i < K; ++i) printf("%u", a[i] ^ b[i]); printf("\n");
    int xerr = 0; for (int i = 0; i < K; ++i) if (x[i] != (a[i] ^ b[i])) ++xerr;
    printf("     -> homomorphic XOR %s\n", xerr == 0 ? "matches" : "MISMATCH");

    lwe_free_ciphertext(&ct);
    lwe_free_ciphertext(&ca);
    lwe_free_ciphertext(&cb);
    lwe_free_ciphertext(&cs);
    lwe_free_keys(&keys);
}

// ============================================================================
//  SECTION 2 : Ring-LWE encryption (1024 bits per ciphertext) + throughput.
// ============================================================================
static void demo_ring_lwe() {
    banner("RING-LWE  (polynomial encryption powered by the NTT)");
    RingLweParams p = ringlwe_default_params();

    // Build the NTT context and report the roots of unity it discovered.
    NttContext ctx;
    ntt_init(&ctx, &p);
    printf("  Parameters: n=%d (ring degree), q=%u, sigma=%.2f\n", p.n, p.q, p.sigma);
    printf("  Ring R_q = Z_q[x]/(x^%d + 1).  One ciphertext carries %d message bits.\n",
           p.n, p.n);
    printf("  NTT roots: psi=%u (primitive 2n-th root), psi^-1=%u, n^-1=%u\n",
           ctx.psi, ctx.psi_inv, ctx.n_inv);
    printf("  (sanity: psi^n mod q = %u, which is q-1 = -1 as required)\n",
           mod_pow(ctx.psi, p.n, p.q));

    // --- a one-polynomial message: text padded to n bits ---
    std::string message = "Ring-LWE packs many bits into one ciphertext via the NTT.";
    std::vector<uint32_t> bits = text_to_bits(message);
    bits.resize(p.n, 0u);                 // zero-pad up to n coefficients
    printf("\n  Message  : \"%s\"\n", message.c_str());

    RingLweKeys keys;
    CudaTimer t;
    t.start(); ring_keygen(&keys, &ctx, &p, /*seed=*/0xC0FFEE); float t_kg = t.stop();

    RingLweCiphertext ct;
    t.start(); ring_encrypt(&ct, &keys, &ctx, bits.data(), 1, /*seed=*/0xBEEF); float t_en = t.stop();

    std::vector<uint32_t> out(p.n);
    t.start(); ring_decrypt(out.data(), &ct, &keys, &ctx); float t_de = t.stop();

    int errors = 0; for (int i = 0; i < p.n; ++i) if (out[i] != bits[i]) ++errors;
    std::string recovered = bits_to_text(out, p.n);
    printf("  Recovered: \"%s\"\n", recovered.c_str());
    printf("  Bit errors: %d / %d   ->  %s\n", errors, p.n,
           errors == 0 ? "PERFECT ROUND-TRIP" : "DECRYPTION FAILED");
    printf("  Timings (GPU):  keygen %.3f ms | encrypt %.3f ms | decrypt %.3f ms\n",
           t_kg, t_en, t_de);

    // --- batched throughput: encrypt many messages at once ---
    printf("\n  -- Batched throughput: encrypt a batch of messages in parallel --\n");
    const int batch = 512;
    const int total = p.n * batch;
    std::vector<uint32_t> bigmsg(total), bigout(total);
    for (int i = 0; i < total; ++i) bigmsg[i] = rng_bit(9, 1, i);

    RingLweCiphertext bct;
    t.start();
    ring_encrypt(&bct, &keys, &ctx, bigmsg.data(), batch, /*seed=*/0xD00D);
    float t_batch_enc = t.stop();
    ring_decrypt(bigout.data(), &bct, &keys, &ctx);

    int berr = 0; for (int i = 0; i < total; ++i) if (bigout[i] != bigmsg[i]) ++berr;
    double bits_enc = (double)total;
    printf("     batch=%d messages, %d bits total\n", batch, total);
    printf("     encrypt time: %.3f ms  ->  %.1f million bits/sec\n",
           t_batch_enc, bits_enc / (t_batch_enc / 1000.0) / 1e6);
    printf("     batch bit errors: %d  ->  %s\n", berr, berr == 0 ? "all correct" : "FAILED");

    ring_free_ciphertext(&ct);
    ring_free_ciphertext(&bct);
    ring_free_keys(&keys);
    ntt_destroy(&ctx);
}

// ============================================================================
//  main
// ============================================================================
int main() {
    banner("CUDA-LWE-RingLWE  -  Lattice Cryptography on the GPU");
    printf("  A didactic CUDA C++ implementation of LWE and Ring-LWE.\n");
    printf("  See README.md and docs/ for the full theory.\n");

    print_gpu_info();
    demo_plain_lwe();
    demo_ring_lwe();

    banner("DONE");
    printf("  Everything above ran on the GPU. Read the source in src/ and\n");
    printf("  include/ -- every file is commented line-by-line for study.\n\n");
    return 0;
}
