# 02 · Plain LWE — Regev encryption, derived step by step

This page walks through the scheme implemented in
[`src/lwe.cu`](../src/lwe.cu) / [`include/lwe.cuh`](../include/lwe.cuh). Read it
with those files open.

## The objects

| Symbol | Shape | Secret? | In code |
|---|---|---|---|
| `A` | `m × n` matrix over `Z_q` | public | `d_A` (row-major `m·n`) |
| `s` | length-`n` vector | **secret** | `d_s` |
| `e` | length-`m` vector, small | discarded after keygen | `d_e` |
| `b` | length-`m` vector | public | `d_b` |

With our defaults `n = 512`, `m = 1024`, `q = 12289`, `σ = 3.2`.

## Key generation

```
sample A uniformly in Z_q^{m×n}
sample s, e small (discrete Gaussian)
b = A·s + e        (mod q)
public key = (A, b)        secret key = s
```

In code this is `lwe_keygen`. The matrix-vector product `b = A·s` is done by
`kernel_lwe_keygen_b`, one GPU thread per row `i`:

```
b[i] = ( Σ_k A[i][k]·s[k] ) + e[i]        (mod q)
```

> **Note on the secret distribution.** Regev's original scheme samples `s`
> uniformly; we instead sample `s` *small* (the "normal form", as used by Kyber/
> NewHope). It makes no difference to correctness because, as we'll see, `s`
> cancels during decryption. Small secrets are also what modern schemes use.

## Encryption of one bit

To encrypt a bit `μ`:

```
sample r ∈ {0,1}^m        (a random subset of the m equations)
u = Aᵀ·r                   (length n)
v = bᵀ·r + μ·⌊q/2⌋         (a single Z_q value)
ciphertext = (u, v)
```

Intuition: `r` selects a random subset of the public equations and adds them up.
The sum is itself a valid (noisier) LWE equation, into which we inject the
message via the `⌊q/2⌋` encoding from [`01`](01-math-background.md#5-encoding-a-bit-the-q2-trick).

**Batching for the GPU.** We encrypt many bits at once. Stacking the per-bit `r`
vectors as the columns of a matrix `R` (`m × num_bits`) turns `U = AᵀR` into one
matrix-matrix product — every entry an independent dot product, ideal for the
GPU. That is `kernel_lwe_encrypt_U`; the scalar parts are `kernel_lwe_encrypt_v`.

## Decryption — why it works

Compute, using the secret `s`:

```
d = v − sᵀ·u        (mod q)
```

Substitute the definitions:

```
d = (bᵀr + μ⌊q/2⌋) − sᵀ(Aᵀr)
  = ((As + e)ᵀ r) + μ⌊q/2⌋ − sᵀAᵀr
  = (As)ᵀr + eᵀr + μ⌊q/2⌋ − sᵀAᵀr
```

Now `(As)ᵀr = sᵀAᵀr` — they are the same scalar — so they **cancel**:

```
d = μ·⌊q/2⌋ + eᵀr        (mod q)
```

`eᵀr` is a sum of a random subset of the small errors, so it is still small. The
value `d` therefore sits near `0` (if `μ=0`) or near `⌊q/2⌋` (if `μ=1`), and we
recover `μ` by proximity. This is `kernel_lwe_decrypt`.

## The noise budget (does it actually decrypt?)

The leftover noise is `eᵀr = Σ rᵢ·eᵢ`, a sum of about `m/2` independent
Gaussians (those `i` with `rᵢ = 1`), each with standard deviation `σ`. So its
standard deviation is roughly

```
σ · sqrt(m/2) = 3.2 · sqrt(512) ≈ 72
```

Decryption fails only if this exceeds the `q/4 ≈ 3072` margin. Since `72` is
~43× below the threshold (about a 43-σ event), failure is astronomically
unlikely — which is exactly why the demo shows `0 / 192` bit errors every run.

## The additive homomorphism (bonus)

Add two ciphertexts componentwise (`kernel_vec_add_modq`):

```
(u₁,v₁) + (u₂,v₂) = (u₁+u₂, v₁+v₂)
```

Decrypting the sum gives `μ₁·⌊q/2⌋ + μ₂·⌊q/2⌋ + noise`. Because
`2·⌊q/2⌋ ≈ q ≈ 0 (mod q)`, two 1-bits cancel — so the result decrypts to
`μ₁ XOR μ₂`. The demo verifies this. The catch: **the noise also adds**, so only
a bounded number of operations can be chained before the budget is exhausted.
Managing that growth (via bootstrapping) is the entire subject of *fully
homomorphic encryption*.

## Sizes and costs

- Public key `A` is `m·n = 524288` values ≈ **2 MB**. This `O(n²)` blow-up is the
  practical weakness that Ring-LWE fixes next.
- Each encrypted **bit** costs `O(m·n)` work for `U` and `O(m)` for `v`.

---

Next: [`03-ring-lwe-and-ntt.md`](03-ring-lwe-and-ntt.md) — compress `A` into a
single polynomial and multiply it in `O(n log n)`.
