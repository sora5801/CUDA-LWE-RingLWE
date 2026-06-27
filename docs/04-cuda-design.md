# 04 · CUDA design — the GPU engineering decisions

This page is the "CUDA C++ study" core: how the cryptography maps onto the
hardware, and the three levers that decide performance — **occupancy**,
**memory coalescing**, and **shared memory**.

## The execution model in one picture

```
grid  ──► many blocks  ──► each block: many threads (in warps of 32)
                              │
                              ├─ registers      (per-thread, fastest)
                              ├─ shared memory  (per-block, fast, ~48 KB)
                              └─ global memory  (per-GPU, large, slow ~hundreds of cycles)
```

A kernel launch `kernel<<<grid, block, shmem>>>(...)` says "run this function in
`grid × block` threads." Threads in a block can cooperate through shared memory
and `__syncthreads()`; threads in different blocks cannot (cheaply).

## Lever 1 — One thread per independent output

Most of our kernels are *embarrassingly parallel*: each output element is an
independent computation, so we assign **one thread per output** and guard the
tail:

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < count) out[i] = ...;        // surplus threads in the last block idle
```

This is the shape of `rng_fill_*`, the elementwise add/sub/encode/decode kernels,
and the pointwise multiply. Block size 256 is the default — large enough to hide
global-memory latency, small enough that many blocks stay resident per SM.

## Lever 2 — Memory coalescing in the LWE encryption kernel

When the 32 threads of a warp access global memory, the hardware merges their
loads into as few 128-byte transactions as possible — **if** consecutive threads
touch consecutive addresses. That is *coalescing*, and getting it right is often
a 5–10× difference.

Look at `kernel_lwe_encrypt_U`, computing `U[k][j] = Σᵢ A[i][k]·R[i][j]`:

```cpp
int k = blockIdx.y * blockDim.x + threadIdx.x;  // coordinate (FAST via threadIdx.x)
int j = blockIdx.x;                             // which ciphertext (on grid.x)
...
acc += A[(size_t)i*n + k] · R[(size_t)i*num_bits + j];
```

We deliberately made **`k` follow `threadIdx.x`** (the fast-varying lane).
Within a warp, `k` takes 32 consecutive values, so `A[i*n + k]` reads 32
*adjacent* `uint32`s — one coalesced 128-byte transaction. Meanwhile
`R[i*num_bits + j]` is the *same* address for every thread in the warp (`j` is
fixed), so the hardware broadcasts it. If we had instead mapped `j` to the fast
lane, the `A` loads would have been strided by `n` and the kernel would crawl.
**The layout and the index mapping are chosen together.**

Two further details visible above: the ciphertext index `j` rides on **`grid.x`**
(not `grid.y`) because `gridDim.y`/`.z` are capped at 65535 while `gridDim.x`
reaches 2³¹−1 — so we can encrypt arbitrarily many bits in one launch. And the
flat indices are widened with `(size_t)` so the address math cannot overflow a
32-bit `int` for large matrices (the host allocations are sized with `size_t`
too; mixing `size_t` sizing with `int` indexing is a classic latent CUDA bug).

`kernel_lwe_keygen_b` (one thread per matrix row) is the opposite case: across
threads the loads are strided, which is sub-optimal — but keygen runs once, so we
keep it simple and spend our attention on the hot path.

## Lever 3 — Shared memory in the NTT

The NTT touches every coefficient `log₂n` times. Re-reading them from global
memory each stage would be ruinous. Instead, `kernel_ntt_forward` /
`kernel_ntt_inverse` stage the whole polynomial into **shared memory** once, do
all `log₂n` stages there, and write back once:

```cpp
extern __shared__ uint32_t s_a[];                 // n × 4 bytes per block
for (int idx = tid; idx < n; idx += blockDim.x)   // cooperative load
    s_a[idx] = data[off + idx];
__syncthreads();
... butterflies on s_a, __syncthreads() between stages ...
```

Key points worth internalising:

- **One block per polynomial.** `blockIdx.x` selects the polynomial; a whole
  batch transforms in one launch. This is how Ring-LWE batch encryption hits
  ~107 M bits/s — every message is an independent block.
- **`n/2` threads, one butterfly each per stage.** Because `m·t = n/2` is
  invariant across stages, the thread→butterfly mapping (group `i = tid/t`,
  offset `tid%t`) is uniform and branch-free.
- **`__syncthreads()` between stages is mandatory.** Stage `k+1` reads values
  stage `k` wrote; without the barrier you get a data race and wrong (often
  *intermittently* wrong) results. Removing it is a great way to watch the test
  suite catch a race.
- **Shared-memory budget.** For `n = 1024`, `s_a` is `4 KB` — well under the
  48 KB/block the RTX 2080 SUPER offers, so occupancy is not shared-memory
  bound. Larger `n` would eventually pressure this and motivate a multi-block
  NTT (an exercise).

## Correctness infrastructure

- **`CUDA_CHECK` / `CUDA_CHECK_KERNEL`** ([`common.cuh`](../include/common.cuh))
  wrap every API call and every launch. Kernel launches don't return an error
  code; errors surface via `cudaGetLastError()` (launch problems) and
  `cudaDeviceSynchronize()` (execution problems), so we check both. Unchecked
  CUDA errors are the #1 source of baffling bugs.
- **`__host__ __device__` helpers** let the host build twiddle tables with the
  exact same `mod_pow` the device uses — no chance of a host/device mismatch.
- **`__restrict__`** on kernel pointer parameters promises the compiler the
  buffers don't alias, enabling more aggressive load/store scheduling.

## Performance, honestly

The numbers in the [README](../README.md#performance-measured-on-an-rtx-2080-super)
are *clarity-first*. Deliberately left on the table:

| Optimisation | Why we skipped it | Expected win |
|---|---|---|
| Montgomery/Barrett reduction | `%` is readable | large — removes integer division from the hot loop |
| Kernel fusion (e.g. multiply+add) | separate kernels read clearly | medium — fewer global round-trips |
| Keeping ciphertexts in NTT domain | we round-trip for clarity | medium |
| `cudaStream` overlap of H2D/compute | one default stream is simpler | latency hiding for big batches |
| Warp-level NTT for small `n` | shared-memory version is general | small-`n` throughput |

Each is a worthwhile exercise — and the test suite is your safety net while you
try them.

---

Next: [`05-build-and-run.md`](05-build-and-run.md).
