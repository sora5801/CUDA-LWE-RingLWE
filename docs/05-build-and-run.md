# 05 · Build and run

Three ways to build, plus how to retarget your GPU and troubleshoot. The
reference environment is **Windows 11, Visual Studio 2026 (toolset v145), CUDA
Toolkit 13.3, RTX 2080 SUPER (sm_75)**, but nothing here is specific to that
machine except the architecture number.

## Prerequisites

- An **NVIDIA GPU** and a recent **driver**.
- The **CUDA Toolkit** (provides `nvcc`). Confirm with `nvcc --version`.
- A **host C++ compiler**: MSVC (Visual Studio "Desktop development with C++"
  workload) on Windows, or `g++`/`clang++` on Linux.
- Optional: **CMake ≥ 3.20** (use **≥ 3.24** to get the `native` GPU
  auto-detect; on CMake 3.20–3.23 the build falls back to an explicit `sm_75`
  target, which you can override with `-DCMAKE_CUDA_ARCHITECTURES=<arch>`).

## Knowing your GPU architecture

Everything compiles for a specific *compute capability*. Find yours with
`nvidia-smi --query-gpu=compute_cap --format=csv`, then map it:

| GPU family | Compute cap | nvcc flag | CMake value |
|---|---|---|---|
| GTX 10 (Pascal) | 6.1 | `sm_61` | `61` |
| RTX 20 (Turing) | 7.5 | `sm_75` | `75` |
| RTX 30 (Ampere) | 8.6 | `sm_86` | `86` |
| RTX 40 (Ada) | 8.9 | `sm_89` | `89` |

The defaults in this repo target **`sm_75`**. Change one place per build path
(shown below) to match your card.

---

## Path A — `build_and_run.bat` (Windows, zero config)

From the repo root:

```bat
build_and_run.bat
```

It locates Visual Studio via `vswhere`, loads the MSVC environment, compiles the
tests and demo with `nvcc` into `build_bat\` (kept separate from CMake's
`build\` tree), then runs both. To retarget the GPU,
edit the first line: `set ARCH=sm_86`.

---

## Path B — Visual Studio solution

1. Open [`vs/CUDA-LWE-RingLWE.sln`](../vs/CUDA-LWE-RingLWE.sln).
2. Set the configuration to **Release** and platform **x64**.
3. Right-click **Demo** (or **Tests**) → *Set as Startup Project*.
4. Press **F5** (run) or **Ctrl+Shift+B** (build).

Outputs land in `build_vs\x64\Release\`. The two `.vcxproj` files import the CUDA
MSBuild integration; the `.cu` files are listed as `<CudaCompile>` items so
MSBuild routes them to `nvcc`. To retarget the GPU, change the `CodeGeneration`
value (e.g. `compute_86,sm_86`) in the projects, or in the IDE under
*Project → Properties → CUDA C/C++ → Device → Code Generation*.

> **Using a different CUDA Toolkit version?** The projects default to **13.3**.
> Each `.vcxproj` has a single `<LweCudaVersion>13.3</LweCudaVersion>`
> property near the top that drives both CUDA `<Import>` lines — change just that
> one value (per project) to match your installed toolkit, or use the CMake path
> (Path C), which discovers the toolkit automatically and is version-agnostic.

> The solution requires the CUDA Toolkit's Visual Studio integration to be
> installed (it places `CUDA <version>.props/.targets` into VS's
> `BuildCustomizations` folder). The CUDA installer does this automatically when
> Visual Studio is present.

---

## Path C — CMake (Windows or Linux)

```bash
cmake -S . -B build                       # configure (auto-detects your GPU)
cmake --build build --config Release      # compile
ctest --test-dir build -C Release         # run the test suite via CTest
```

Run the binaries directly:

- Linux: `./build/demo`, `./build/tests`
- Windows: `build\Release\Demo.exe`, `build\Release\Tests.exe`

To pin an architecture instead of auto-detect:
`cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86`.

---

## Compile by hand

```bash
nvcc -std=c++17 -arch=sm_75 -I include \
     src/rng.cu src/lwe.cu src/ntt.cu src/ringlwe.cu demo/demo.cu -o demo
```

Swap `demo/demo.cu` for `tests/tests.cu` to build the test runner. Because all
device-side helpers are inline in the headers, there is **no need for relocatable
device code (`-rdc=true`) or a separate device-link step** — each `.cu` compiles
independently.

---

## Expected output

`tests` ends with:

```
  10 checks, 0 failures
  RESULT: ALL TESTS PASSED
```

and returns exit code 0 (non-zero on any failure, so it works as a CI gate).
`demo` prints the GPU info, the plain-LWE and Ring-LWE round-trips, the
homomorphic-XOR check, and a batched-throughput figure.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `nvcc: command not found` | CUDA Toolkit not on `PATH`. Re-open shell after install, or use the bat script which loads the env. |
| `no kernel image is available for execution on the device` | Built for the wrong architecture. Set the flag/value to your GPU's compute cap (table above). |
| MSBuild: `CUDA 13.3.props not found` | A different CUDA version is installed. Set the `<LweCudaVersion>` property in each `.vcxproj` to your toolkit version, or build via CMake. |
| `cl.exe not found` when running `nvcc` by hand | Run from a *Developer Command Prompt*, or run `vcvars64.bat` first (the bat script does this for you). |
| Linker warning about `/LTCG` | Harmless; whole-program optimisation had nothing to do. |

---

Back to the [overview](00-overview.md) · [README](../README.md).
