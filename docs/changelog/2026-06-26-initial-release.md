# 2026-06-26 — Initial release

The first public version of **CUDA-LWE-RingLWE**: a complete, didactic, GPU-
accelerated implementation of lattice-based cryptography, verified end-to-end on
an RTX 2080 SUPER with CUDA 13.3.

## What was added

### Core library (`include/` + `src/`)
- **`common.cuh`** — `CUDA_CHECK` / `CUDA_CHECK_KERNEL` error macros, a
  `CudaTimer` (CUDA-event based), and `ceil_div`. The foundation every other
  file builds on.
- **`modarith.cuh`** — overflow-safe modular arithmetic over `Z_q`
  (`mod_add/sub/mul/reduce`), `mod_pow` (square-and-multiply), and `mod_inv`
  (Fermat). All `__host__ __device__` so host and device share one definition.
- **`params.h`** — `LweParams` and `RingLweParams` structs with NewHope-style
  defaults, plus the `q_half` encoding constant and a portable `HD` qualifier.
- **`rng.cuh` / `rng.cu`** — a counter-based RNG (SplitMix64) needing no shared
  state, uniform/binary samplers, and a discrete-Gaussian sampler via Box-Muller;
  with parallel "fill an array" launchers.
- **`lwe.cuh` / `lwe.cu`** — plain LWE (Regev): keygen, batched encrypt
  (`U = AᵀR` as a matrix-matrix product), decrypt, and a homomorphic-addition
  (XOR) bonus. The encryption kernel is written for coalesced global loads.
- **`ntt.cuh` / `ntt.cu`** — a negacyclic Number Theoretic Transform: host-side
  primitive-root discovery, bit-reversed twiddle tables, and shared-memory
  Cooley–Tukey (forward) / Gentleman–Sande (inverse) butterfly kernels, plus a
  full `ntt_poly_mul`.
- **`ringlwe.cuh` / `ringlwe.cu`** — Ring-LWE (LPR): keygen with NTT-domain key
  caching, batched encrypt/decrypt, packing `n = 1024` bits per ciphertext.

### Demo (`demo/demo.cu`)
A guided, narrated showcase: GPU info, plain-LWE text round-trip, ciphertext
randomness peek, homomorphic XOR, Ring-LWE 1024-bit round-trip with the NTT root
sanity check, and a batched-throughput measurement (~107 M bits/s).

### Tests (`tests/tests.cu`)
A self-checking suite that validates each layer against an **independent**
reference: modular-arithmetic spot checks, `INTT(NTT(a)) == a`, NTT multiply vs
schoolbook negacyclic multiply, plain-LWE and Ring-LWE round-trips, and
homomorphic XOR. **10 checks, 0 failures.**

### Build infrastructure
- **`vs/`** — a hand-written Visual Studio solution (`CUDA-LWE-RingLWE.sln`) with
  `Demo.vcxproj` and `Tests.vcxproj`, importing the CUDA 13.3 MSBuild
  integration (toolset v145, `sm_75`). Verified to build with MSBuild.
- **`CMakeLists.txt`** — cross-platform build (auto-detects GPU arch), with CTest
  integration.
- **`build_and_run.bat`** — one-click Windows build+run using `vswhere` + `nvcc`.
- **`.gitignore`**, **`LICENSE`** (MIT + educational note).

### Documentation (`docs/`)
- `00-overview.md` — how to study the repo.
- `01-math-background.md` — `Z_q`, lattices, LWE hardness, discrete Gaussians,
  the `⌊q/2⌋` encoding.
- `02-plain-lwe.md` — Regev derived step by step, with the noise budget.
- `03-ring-lwe-and-ntt.md` — the ring, negacyclic convolution, roots of unity,
  the butterflies, and the LPR scheme with its noise analysis.
- `04-cuda-design.md` — occupancy, coalescing, shared memory, and the
  optimisation exercises left open.
- `05-build-and-run.md` — all three build paths and troubleshooting.

## Verification performed

- `nvcc` command-line build: **clean**.
- Visual Studio MSBuild (Release|x64): **clean**, both executables produced.
- `Tests.exe`: **10/10 checks pass**.
- `Demo.exe`: plain-LWE and Ring-LWE perfect round-trips, homomorphic XOR
  matches, batched throughput ~107 M bits/s.

## Hardening from an adversarial review pass

Before release the repo went through a multi-agent adversarial review (crypto
correctness, CUDA/GPU correctness, doc-vs-code accuracy, build portability), with
each finding independently verified. Confirmed issues were fixed:

- **LWE encryption grid limit.** `kernel_lwe_encrypt_U` mapped the ciphertext
  index to `gridDim.y` (capped at 65535), so messages > 65535 bits failed to
  launch. The index now rides on `gridDim.x` (limit 2³¹−1); coalescing is
  unchanged.
- **`size_t` index hardening.** Flat array indices in the LWE kernels are now
  widened to `size_t`, matching the `size_t`-sized host allocations, so large
  matrices cannot overflow 32-bit index arithmetic.
- **NTT thread-limit guard.** `ntt_init` now emits a clear error if `n > 2048`
  (which would need > 1024 threads per block) instead of a raw CUDA config error.
- **CMake `native` portability.** `native` GPU auto-detect requires CMake ≥ 3.24;
  on older CMake the build now falls back to `sm_75` instead of failing.
- **VS CUDA-version pin.** Each `.vcxproj` now derives its CUDA `<Import>` lines
  from a single `<CudaToolkitVersion>` property — one place to change per project.
- **`.gitignore` correctness.** Removed inline (trailing) comments, which git
  treats as part of the pattern, silently disabling two ignore rules.
- **Batch-script output dir.** `build_and_run.bat` now writes to `build_bat\` to
  avoid colliding with CMake's `build\` tree.

(Crypto correctness was additionally confirmed empirically: the NTT is validated
against a schoolbook negacyclic multiply and both schemes round-trip with zero
bit errors — see the test suite.)

## Known limitations

Educational implementation: not constant-time, RNG is not a CSPRNG, parameters
not validated for production. See the [README security notes](../../README.md#security-notes).
