# 01 · Math background — lattices, `Z_q`, Gaussians, and why LWE is hard

You do not need a cryptography degree to follow this code, but a handful of
ideas recur everywhere. This page builds them from scratch.

## 1. Arithmetic modulo `q` (the ring `Z_q`)

All values live in `Z_q = {0, 1, …, q−1}`, the integers "mod `q`". Addition,
subtraction and multiplication wrap around to stay in that range:

```
(a + b) mod q,   (a − b) mod q,   (a · b) mod q
```

Two facts we lean on constantly:

- **`−x` is represented as `q − x`.** A small negative noise value `−3` is stored
  as `q − 3`. The helper `to_modq_signed` in [`rng.cuh`](../include/rng.cuh) does
  this conversion.
- **When `q` is prime, every nonzero element has a multiplicative inverse.** We
  compute it with Fermat's Little Theorem: `a⁻¹ = a^(q−2) mod q`. See `mod_inv`
  in [`modarith.cuh`](../include/modarith.cuh).

Our modulus is `q = 12289`, which is prime. The code never assumes a specific
`q`; it derives everything (inverses, roots of unity) from it.

## 2. Vectors, matrices, and lattices

A **lattice** is the set of all integer combinations of some basis vectors —
think of an infinite, perfectly regular grid of points in `n`-dimensional space.
Two computational problems on lattices are believed hard, even for quantum
computers:

- **SVP** (Shortest Vector Problem): find the shortest nonzero grid point.
- **CVP** (Closest Vector Problem): given an arbitrary point, find the nearest
  grid point.

LWE is a clever "randomised" cousin of CVP. Its hardness is what we hide secrets
behind.

## 3. Learning With Errors (LWE), informally

Imagine you are given many noisy linear equations in a secret vector `s`:

```
a₁·s ≈ b₁
a₂·s ≈ b₂
   ⋮
```

Each `aᵢ` is a known random vector, each `bᵢ = aᵢ·s + eᵢ (mod q)`, and each `eᵢ`
is a *small* error. **Without** the errors this is just a linear system —
solvable in seconds by Gaussian elimination. **With** the errors, recovering `s`
becomes the LWE problem, and no efficient algorithm is known (classical or
quantum). Stacking the `aᵢ` as rows of a matrix `A`:

```
b = A·s + e        (mod q)
```

That single equation is the public key of plain LWE. Everything else is
engineering around it.

> **The error is the whole point.** Too little noise → insecure (the system is
> nearly linear). Too much noise → decryption fails (the signal drowns). The
> standard deviation `σ` is the dial that balances the two.

## 4. The discrete Gaussian (the noise distribution)

The errors `e` are drawn from a **discrete Gaussian**: integers near 0 are most
likely, and the probability falls off like a bell curve with standard deviation
`σ`. With `σ ≈ 3.2`, the overwhelming majority of samples lie in `[−10, 10]`.

We generate them with the **Box-Muller transform**: two uniform random numbers
`u₁, u₂ ∈ (0,1)` produce a standard normal sample

```
z = sqrt(−2·ln u₁) · cos(2π·u₂)
```

which we scale by `σ` and round to the nearest integer. See `rng_gaussian_int`
in [`rng.cuh`](../include/rng.cuh). (Production schemes such as Kyber often use a
*centred binomial distribution* instead — integer-only and constant-time — which
we mention in [`03-ring-lwe-and-ntt.md`](03-ring-lwe-and-ntt.md).)

## 5. Encoding a bit: the `⌊q/2⌋` trick

We need to hide a bit `μ ∈ {0,1}` inside a `Z_q` value that will accumulate some
noise. The trick: place the two possible messages as **far apart as possible** on
the circle of residues mod `q`:

```
μ = 0  →  encode as 0
μ = 1  →  encode as ⌊q/2⌋   (= 6144 for q = 12289)
```

A noisy measurement then lands near `0` or near `⌊q/2⌋`. As long as the noise is
smaller than `q/4`, we decode correctly by asking *which encoded value is
closer*. This `q/4` gap is the **noise budget**, and every design choice (how big
`σ` is, how many terms accumulate) is really a fight to keep the noise inside it.

```
  0            q/4           q/2          3q/4           q
  |─────────────|─────────────|─────────────|─────────────|
  decode 0   <--|             |             |-->  decode 0
               decode 1  <----┴---->  decode 1
```

## 6. Why this is "post-quantum"

Shor's algorithm breaks RSA and elliptic-curve crypto by solving factoring and
discrete logs on a quantum computer. Lattice problems have **no known efficient
quantum algorithm**. That is why LWE/Ring-LWE underpin the NIST post-quantum
standards **ML-KEM (Kyber)** and **ML-DSA (Dilithium)**. This repo implements the
textbook ancestors of those schemes so you can see the machinery without the
production hardening.

---

Next: [`02-plain-lwe.md`](02-plain-lwe.md) — Regev encryption, derived line by
line, with the exact noise budget for our parameters.
