# 00 · Overview — how to read this repository as a course

This project is meant to be *studied*, not just run. This page suggests a path
through it and explains the design philosophy so the rest makes sense.

## The learning goal

By the end you should be able to:

1. Explain **why** LWE is hard and how noise creates that hardness.
2. Derive the **Regev** encryption/decryption identity yourself.
3. Explain how **Ring-LWE** compresses a matrix into one polynomial.
4. Understand the **NTT** well enough to debug a butterfly.
5. Read CUDA kernels and reason about **memory coalescing, shared memory, and
   launch configuration** — the three levers that decide GPU performance.

## A suggested reading order

| Step | Read | Then look at |
|---|---|---|
| 1 | [`01-math-background.md`](01-math-background.md) | [`include/modarith.cuh`](../include/modarith.cuh) |
| 2 | [`02-plain-lwe.md`](02-plain-lwe.md) | [`include/lwe.cuh`](../include/lwe.cuh), [`src/lwe.cu`](../src/lwe.cu) |
| 3 | [`03-ring-lwe-and-ntt.md`](03-ring-lwe-and-ntt.md) | [`src/ntt.cu`](../src/ntt.cu), [`src/ringlwe.cu`](../src/ringlwe.cu) |
| 4 | [`04-cuda-design.md`](04-cuda-design.md) | every `__global__` kernel |
| 5 | [`05-build-and-run.md`](05-build-and-run.md) | build it and change a parameter |

After reading, run `tests` and `demo`, then **break something on purpose** — flip
a sign in a butterfly, drop a `__syncthreads()`, mis-size a launch — and watch
the test suite catch it. That is the fastest way to build intuition.

## Design philosophy

- **Correctness is proven by an independent reference.** The NTT is checked
  against an `O(n²)` schoolbook multiply; encryption is checked by full
  round-trips. A scheme that "looks right" but silently corrupts one bit in a
  thousand is worthless, so every layer has a test that does not share code with
  the thing it tests. See [`tests/tests.cu`](../tests/tests.cu).

- **Clarity beats cleverness.** We use a plain `%` for modular reduction instead
  of Montgomery/Barrett, keep keys and ciphertexts in the most natural memory
  layout, and avoid kernel fusion. Each of those is a known optimisation; we
  point them out in the docs and leave them as exercises rather than obscuring
  the math.

- **One definition, two worlds.** Small arithmetic helpers are
  `__host__ __device__` so the *same* source runs on the CPU (building tables,
  testing) and the GPU (the heavy lifting). This is a recurring CUDA pattern
  worth internalising.

- **Counter-based randomness.** Instead of a mutable RNG state that thousands of
  threads would fight over, randomness is a pure function `rng(seed, stream,
  index)`. Any thread computes its own draws with zero coordination, and runs
  are perfectly reproducible. See [`include/rng.cuh`](../include/rng.cuh).

## What this is NOT

It is not a production cryptographic library. It omits constant-time execution,
a CSPRNG, the Fujisaki-Okamoto transform that real KEMs use for chosen-
ciphertext security, and validated parameters. The [README](../README.md#security-notes)
lists the gaps. For real post-quantum crypto, use a vetted ML-KEM/ML-DSA
implementation.
