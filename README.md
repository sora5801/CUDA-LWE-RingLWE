# CUDA-LWE-RingLWE

**A didactic, fully-commented CUDA C++ implementation of lattice-based cryptography — plain LWE (Regev) and Ring-LWE (LPR) — accelerated on the GPU, with a hand-rolled negacyclic Number Theoretic Transform (NTT).**

This repository is built as **CUDA C++ study material**. Every file is commented line-by-line: not just *what* the code does, but *why* — the math behind each step, the memory-layout and parallelism decisions, and how the pieces fit together. It compiles and runs on a real GPU, ships a Visual Studio solution **and** a CMake build, and includes a self-checking test suite plus a guided demo.

> ⚠️ **Educational only.** This code is for learning. It is **not** constant-time, **not** side-channel hardened, and its parameters have not been re-validated against current cryptanalysis. Do not protect real secrets with it.

---

## Table of contents

- [What you get](#what-you-get)
- [Quick start](#quick-start)
- [What the demo prints](#what-the-demo-prints)
- [How it works (the 5-minute theory)](#how-it-works-the-5-minute-theory)
- [Repository layout](#repository-layout)
- [Parameters](#parameters)
- [Performance](#performance-measured-on-an-rtx-2080-super)
- [The deeper docs](#the-deeper-docs)
- [Security notes](#security-notes)
- [License](#license)

---

## What you get

| Component | File(s) | What it teaches |
|---|---|---|
| Modular arithmetic over `Z_q` | [`include/modarith.cuh`](include/modarith.cuh) | overflow-safe add/sub/mul, fast modpow, Fermat inverse, `__host__ __device__` reuse |
| Parallel RNG + noise sampling | [`include/rng.cuh`](include/rng.cuh), [`src/rng.cu`](src/rng.cu) | counter-based RNG (no shared state), discrete Gaussian via Box-Muller |
| Plain LWE (Regev) | [`include/lwe.cuh`](include/lwe.cuh), [`src/lwe.cu`](src/lwe.cu) | matrix-vector encryption, coalesced loads, additive homomorphism |
| Negacyclic NTT | [`include/ntt.cuh`](include/ntt.cuh), [`src/ntt.cu`](src/ntt.cu) | the FFT-over-a-prime, shared-memory butterflies, roots of unity |
| Ring-LWE (LPR) | [`include/ringlwe.cuh`](include/ringlwe.cuh), [`src/ringlwe.cu`](src/ringlwe.cu) | polynomial encryption, NTT-domain key caching, 1024 bits/ciphertext |
| Demo | [`demo/demo.cu`](demo/demo.cu) | end-to-end showcase with timings |
| Tests | [`tests/tests.cu`](tests/tests.cu) | correctness vs independent references |

---

## Quick start

You need an **NVIDIA GPU**, the **CUDA Toolkit** (`nvcc` on your `PATH`), and a host C++ compiler. Pick any one of the three build paths below.

### Option A — one-click batch script (Windows, simplest)

```bat
build_and_run.bat
```

This finds Visual Studio, sets up the environment, compiles with `nvcc`, runs the tests, then runs the demo. If your GPU is not Turing, edit the `ARCH` line at the top (e.g. `sm_86` for RTX 30-series).

### Option B — Visual Studio (Windows)

Open [`vs/CUDA-LWE-RingLWE.sln`](vs/CUDA-LWE-RingLWE.sln), pick the **Release / x64** configuration, set **Demo** (or **Tests**) as the startup project, and press **F5**. The projects import the CUDA MSBuild integration (pinned to **13.3** via a single `<LweCudaVersion>` property in each `.vcxproj` — change it if your toolkit differs) and target `sm_75`; change the *CUDA C/C++ → Device → Code Generation* setting for a different GPU.

### Option C — CMake (Windows or Linux)

```bash
cmake -S . -B build
cmake --build build --config Release
# then run:
./build/demo            # Linux
./build/tests           # Linux
# build\Release\Demo.exe and build\Release\Tests.exe on Windows
```

CMake auto-detects your GPU architecture (`native`) when CMake is **≥ 3.24**; on older CMake it falls back to `sm_75`. Override either way with `-DCMAKE_CUDA_ARCHITECTURES=75`.

### Compile by hand (any platform)

```bash
nvcc -std=c++17 -arch=sm_75 -I include \
     src/rng.cu src/lwe.cu src/ntt.cu src/ringlwe.cu demo/demo.cu -o demo
```

---

## What the demo prints

Real output from the reference machine (RTX 2080 SUPER, CUDA 13.3):

```
  PLAIN LWE  (Regev public-key encryption)
  Parameters: n=512 (secret dim), m=1024 (samples), q=12289, sigma=3.20
  Message  : "Lattice crypto on a GPU!"  (24 bytes -> 192 bits, encrypted in parallel)
  Recovered: "Lattice crypto on a GPU!"
  Bit errors: 0 / 192   ->  PERFECT ROUND-TRIP
  Timings (GPU):  keygen 1.303 ms | encrypt 1.100 ms | decrypt 0.200 ms
     dec(a+b): 1101011000011100
     a XOR b : 1101011000011100      <- homomorphic addition, no decryption!

  RING-LWE  (polynomial encryption powered by the NTT)
  Parameters: n=1024 (ring degree), q=12289, sigma=3.00
  NTT roots: psi=1945 (primitive 2n-th root), psi^-1=4050, n^-1=12277
  (sanity: psi^n mod q = 12288, which is q-1 = -1 as required)
  Recovered: "Ring-LWE packs many bits into one ciphertext via the NTT."
  Bit errors: 0 / 1024   ->  PERFECT ROUND-TRIP
     batch=512 messages, 524288 bits total
     encrypt time: 4.897 ms  ->  107.1 million bits/sec
```

And the test suite:

```
  10 checks, 0 failures
  RESULT: ALL TESTS PASSED
```

---

## How it works (the 5-minute theory)

**Learning With Errors (LWE).** Pick a random matrix `A` and a secret vector `s`. Publish `A` and `b = A·s + e`, where `e` is small noise. Recovering `s` from `(A, b)` is the LWE problem — believed hard even for quantum computers, which is why these schemes are *post-quantum*. The noise `e` is essential: without it, `b = A·s` would fall instantly to Gaussian elimination.

**Encrypting a bit (Regev).** Choose a random 0/1 vector `r`. Send `u = Aᵀr` and `v = bᵀr + bit·⌊q/2⌋`. To decrypt, compute `v − sᵀu`. The `s`-terms cancel algebraically, leaving `eᵀr + bit·⌊q/2⌋` — a small number near `0` (bit 0) or near `⌊q/2⌋` (bit 1). Read the bit by proximity.

**Ring-LWE.** Replace the big matrix `A` with a single *polynomial* `a` in `R_q = Z_q[x]/(xⁿ+1)`. One polynomial multiply now does the work of an entire matrix-vector product, the public key shrinks from `O(n²)` to `O(n)`, and **one ciphertext carries `n` message bits** (one per coefficient).

**The NTT.** Polynomial multiplication is convolution, which is `O(n²)` the naive way. The Number Theoretic Transform is the FFT performed in `Z_q` instead of `ℂ`: transform both operands, multiply pointwise (`O(n)`), inverse-transform. Because it works over integers mod a prime, the results are **exact** — no floating-point round-off, which would wreck decryption. The `xⁿ+1` ("negacyclic") structure is handled by weaving powers of a `2n`-th root of unity `ψ` into the butterflies.

Full treatments with worked examples are in [`docs/`](docs/).

---

## Repository layout

```
LWE/
├── README.md                  <- you are here
├── LICENSE                    <- MIT (+ educational-use note)
├── CMakeLists.txt             <- cross-platform build
├── build_and_run.bat          <- one-click Windows build+run
├── .gitignore
├── include/                   <- public headers (heavily commented)
│   ├── common.cuh             <- error checking, timing, helpers
│   ├── modarith.cuh           <- modular arithmetic (host + device)
│   ├── params.h               <- parameter sets
│   ├── rng.cuh                <- counter-based RNG + Gaussian sampler
│   ├── lwe.cuh                <- plain-LWE API
│   ├── ntt.cuh                <- NTT API
│   └── ringlwe.cuh            <- Ring-LWE API
├── src/                       <- CUDA kernels + host orchestration
│   ├── rng.cu  lwe.cu  ntt.cu  ringlwe.cu
├── demo/demo.cu               <- the guided showcase
├── tests/tests.cu             <- correctness suite (CI gate)
├── vs/                        <- hand-written Visual Studio solution
│   ├── CUDA-LWE-RingLWE.sln
│   ├── Demo.vcxproj
│   └── Tests.vcxproj
└── docs/                      <- the didactic deep-dives + changelog
```

---

## Parameters

| Scheme | `n` | `m` | `q` | `σ` | bits / ciphertext |
|---|---|---|---|---|---|
| Plain LWE | 512 | 1024 | 12289 | 3.2 | 1 |
| Ring-LWE | 1024 | — | 12289 | 3.0 | 1024 |

`q = 12289 = 3·2¹² + 1` is prime and "NTT-friendly": `q−1` is divisible by `2n`, so a primitive `2n`-th root of unity exists. (These are the historical *NewHope* sizes.) Change them in [`include/params.h`](include/params.h) and re-run the tests to explore the correctness/noise trade-off.

---

## Performance (measured on an RTX 2080 SUPER)

| Operation | Size | Time |
|---|---|---|
| LWE keygen | A = 1024×512 | ~1.3 ms |
| LWE encrypt | 192 bits | ~1.1 ms |
| LWE decrypt | 192 bits | ~0.2 ms |
| Ring-LWE keygen | n=1024 | ~3.0 ms |
| Ring-LWE encrypt | 1024 bits | ~0.56 ms |
| Ring-LWE batch encrypt | 512×1024 bits | ~4.9 ms (**107 M bits/s**) |

These are unoptimised, clarity-first numbers (simple `%`-based modular reduction, no Montgomery/Barrett, no kernel fusion). They exist to show the *shape* of GPU acceleration, not to set records — see [`docs/04-cuda-design.md`](docs/04-cuda-design.md) for the optimisation ideas left as exercises.

---

## The deeper docs

| Doc | Contents |
|---|---|
| [`docs/00-overview.md`](docs/00-overview.md) | how to read this repo as a course |
| [`docs/01-math-background.md`](docs/01-math-background.md) | lattices, `Z_q`, discrete Gaussians, why LWE is hard |
| [`docs/02-plain-lwe.md`](docs/02-plain-lwe.md) | Regev encryption, derived step by step, with the noise budget |
| [`docs/03-ring-lwe-and-ntt.md`](docs/03-ring-lwe-and-ntt.md) | rings, negacyclic convolution, and the NTT butterflies in full |
| [`docs/04-cuda-design.md`](docs/04-cuda-design.md) | kernels, memory coalescing, shared memory, launch configs |
| [`docs/05-build-and-run.md`](docs/05-build-and-run.md) | all three build paths and how to change the GPU target |
| [`docs/changelog/`](docs/changelog/) | a dated note for every push describing what changed |

---

## Security notes

This is a teaching implementation. Known gaps vs a production library:

- **Not constant-time.** Modular reduction uses `%`, decoding branches on data; both leak timing.
- **RNG is not cryptographically secure.** SplitMix64 is great for sampling but is not a CSPRNG, and the seed is fixed in the demo for reproducibility.
- **No formal parameter validation, no IND-CCA transform, no failure-rate proof.** The defaults decrypt reliably but are chosen for clarity and speed of demonstration.

For real post-quantum cryptography use a vetted library implementing the standardised **ML-KEM (Kyber)** / **ML-DSA (Dilithium)**.

---

## License

MIT — see [`LICENSE`](LICENSE). Educational use is the point; attribution is appreciated.
