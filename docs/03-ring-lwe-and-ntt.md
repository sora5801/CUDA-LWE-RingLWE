# 03 · Ring-LWE and the NTT

This is the deepest part of the project. We replace the matrix `A` with a single
polynomial, then build the Number Theoretic Transform that makes polynomial
multiplication fast and **exact**. Read with [`src/ntt.cu`](../src/ntt.cu) and
[`src/ringlwe.cu`](../src/ringlwe.cu) open.

---

## Part A — The ring `R_q = Z_q[x]/(xⁿ + 1)`

Elements of `R_q` are polynomials of degree `< n` with coefficients in `Z_q`:

```
a(x) = a₀ + a₁x + a₂x² + … + a_{n−1}x^{n−1}
```

We add them coefficientwise. We multiply them like ordinary polynomials, then
reduce modulo `xⁿ + 1`. That reduction rule is simply:

```
xⁿ = −1
```

So whenever a product term reaches degree `n` or higher, it folds back down with
a **sign flip**. For example with `n = 4`: `x³ · x² = x⁵ = x · x⁴ = x · (−1) =
−x` (since `x⁴ = −1`). A degree-5 term lands at degree `5 − 4 = 1` with a minus
sign. This "wrap with a minus sign" is called **negacyclic** convolution. The
schoolbook version is in
`schoolbook_negacyclic` in [`tests/tests.cu`](../tests/tests.cu):

```
c[i+j] += a[i]·b[j]        if i+j < n
c[i+j−n] −= a[i]·b[j]      if i+j ≥ n     (the negacyclic wrap)
```

That double loop is `O(n²)`. For `n = 1024` it is ~10⁶ multiplies per product —
too slow when we do many. Enter the NTT.

---

## Part B — Roots of unity over `Z_q`

The FFT evaluates a polynomial at the complex roots of unity. The NTT does the
same trick with roots of unity **in `Z_q`**, which keeps everything exact
integers.

An `n`-th root of unity `ω` satisfies `ωⁿ = 1`. A **primitive** one also has no
smaller power equal to 1. Such an `ω` exists in `Z_q` iff `n | (q−1)`. For the
negacyclic ring we need a primitive **`2n`-th** root `ψ` with

```
ψ^{2n} = 1     and     ψⁿ = −1
```

the latter being exactly the `xⁿ = −1` rule encoded as a number. This requires
`2n | (q−1)`. With `q = 12289`, `q−1 = 12288 = 3·2¹²`, so `2n = 2048` divides it
for `n = 1024`. 

### How the code finds `ψ`

`ntt_init` in [`src/ntt.cu`](../src/ntt.cu):

1. **Find a generator `g` of `Z_q^*`.** `Z_q^*` (nonzero residues) is cyclic of
   order `q−1`. `g` is a generator iff `g^{(q−1)/p} ≠ 1` for every prime `p`
   dividing `q−1`. We factor `q−1` by trial division and scan `g = 2, 3, …`.
2. **Raise it:** `ψ = g^{(q−1)/(2n)}` is then a primitive `2n`-th root.
3. **Self-check:** assert `ψⁿ = q−1` (i.e. `−1`). The demo prints this:
   `psi=1945, psi^n mod q = 12288`. ✔

We also precompute `ψ⁻¹` and `n⁻¹` (both via Fermat inverse) for the inverse
transform.

---

## Part C — The transform itself

The convolution theorem gives the whole strategy:

```
a · b  =  INTT( NTT(a) ⊙ NTT(b) )
```

where `⊙` is **pointwise** (coefficientwise) multiplication — cheap, `O(n)`. The
transforms are `O(n log n)`, so the whole multiply is `O(n log n)`.

### Butterflies

Both transforms are built from a 2-element operation called a **butterfly**.
We use the Longa–Naehrig formulation, which folds the `ψ` weighting directly into
the butterflies (no separate pre/post scaling pass):

- **Forward** (Cooley–Tukey, `kernel_ntt_forward`):
  ```
  U = a[j]
  V = a[j+t]·S        (S = a twiddle factor)
  a[j]   = U + V
  a[j+t] = U − V
  ```
- **Inverse** (Gentleman–Sande, `kernel_ntt_inverse`):
  ```
  U = a[j]
  V = a[j+t]
  a[j]   = U + V
  a[j+t] = (U − V)·S
  ```

The forward runs `log₂n` stages with `m = 1, 2, …, n/2` and `t = n/2, …, 1`; the
inverse runs them in reverse and finishes by multiplying every coefficient by
`n⁻¹`. Each stage performs exactly `n/2` butterflies.

### The twiddle tables and bit-reversal

The twiddle `S` for stage `m`, group `i` is `ψ` raised to a **bit-reversed**
index. We precompute, on the host:

```
psi_rev[i]     = ψ^{bitrev(i)}        (forward)
psi_inv_rev[i] = (ψ⁻¹)^{bitrev(i)}    (inverse)
```

`bitrev` reverses the low `log₂n` bits of `i` (e.g. with 3 bits, `1 = 001 →
100 = 4`). Bit-reversal is what lets the iterative in-place algorithm read
twiddles in the right order. The forward transform therefore outputs
coefficients in bit-reversed order — which is fine, because the inverse consumes
that order directly. (We never need an explicit reordering pass.)

### Mapping butterflies to GPU threads

One CUDA **block** transforms one polynomial; the polynomial lives in shared
memory; `n/2` **threads** each do one butterfly per stage, with a
`__syncthreads()` between stages. From a thread's flat id we recover its
butterfly: with `m` groups of `t` butterflies each (`m·t = n/2` always),

```
i    = tid / t           (group)
joff = tid % t           (offset in group)
j    = 2·i·t + joff       (the "top" index)
S    = psi_rev[m + i]     (the group twiddle)
```

This is why the kernels look the way they do. See
[`04-cuda-design.md`](04-cuda-design.md) for the memory/occupancy reasoning.

### How we know it's correct

`tests/tests.cu` checks two independent things:

1. **Round-trip:** `INTT(NTT(a)) == a`.
2. **Against schoolbook:** `ntt_poly_mul(a,b) == schoolbook_negacyclic(a,b)` on
   random inputs.

Both pass for `n = 1024`, which pins down the twiddle tables, the bit-reversal,
the negacyclic sign handling, and the `n⁻¹` scaling all at once.

---

## Part D — Ring-LWE (the LPR scheme)

Now the payoff. The scheme in [`src/ringlwe.cu`](../src/ringlwe.cu):

```
KeyGen:  a ← uniform in R_q ;  s, e ← small
         b = a·s + e
         public (a, b),  secret s

Encrypt(message bits m₀…m_{n−1}):
         M = Σ mᵢ·⌊q/2⌋·xⁱ            (encode, one bit per coefficient)
         r, e₁, e₂ ← small
         u = a·r + e₁
         v = b·r + e₂ + M
         ciphertext (u, v)

Decrypt: d = v − u·s ;  decode each coefficient of d to a bit
```

### Why decryption works

```
d = v − u·s
  = (b·r + e₂ + M) − (a·r + e₁)·s
  = (a·s + e)·r + e₂ + M − a·r·s − e₁·s
  = M + (e·r + e₂ − e₁·s)          [the a·r·s terms cancel]
```

So each coefficient of `d` is the encoded message bit plus a small noise
polynomial `e·r − e₁·s + e₂`. Decode by proximity to `⌊q/2⌋`, exactly as in plain
LWE — but now **all `n = 1024` bits at once**.

### Noise budget

Each coefficient of a product of two small polynomials is a sum of `n` tiny
terms, so its standard deviation grows like `sqrt(n)·σ²`. With `n = 1024`,
`σ = 3.0`:

```
sqrt(1024)·3² = 32·9 = 288
```

The total noise `e·r − e₁·s + e₂` has std ≈ `sqrt(2·288² + σ²) ≈ 407`, versus the
`q/4 ≈ 3072` threshold — about a 7.5-σ margin, giving a per-bit failure
probability around `10⁻¹⁴` and per-ciphertext around `10⁻¹¹`. That is why the
demo decrypts 1024 bits with zero errors.

### Performance note: keys cached in the NTT domain

Transforming `a`, `b`, `s` on every operation would be wasteful since they never
change. `ring_keygen` therefore caches `NTT(a)`, `NTT(b)`, `NTT(s)`
(`d_a_ntt` etc.). Encryption then only transforms the *fresh* `r`, multiplies
pointwise against the cached transforms (`kernel_broadcast_mul` broadcasts the
single key polynomial across the whole message batch), and inverse-transforms.

---

## Where to go further

- **Faster modular reduction.** We use `%`. Montgomery or Barrett reduction
  replaces the division with multiplies and shifts — a great next exercise.
- **Centred binomial noise.** Replace Box-Muller with a CBD sampler (sum of
  random bits) for constant-time, float-free noise, as Kyber does.
- **A full KEM.** Wrap this PKE in the Fujisaki–Okamoto transform to get
  IND-CCA2 security and you have essentially the structure of ML-KEM (Kyber).

---

Next: [`04-cuda-design.md`](04-cuda-design.md) — the GPU engineering.
