#pragma once
// ============================================================================
// Bitcoin Cash 2019 Schnorr verification -- CUDA device implementation
// ============================================================================
// NOT BIP-340. Spec: https://upgradespecs.bitcoincashnode.org/2019-05-15-schnorr/
// CPU reference: secp256k1::bch_schnorr_verify (src/cpu/src/bch_schnorr.cpp).
//
//   sig = r[32] || s[32] (big-endian), pubkey = 33-byte SEC1 compressed
//   fail if r >= p, s >= n or s == 0, or the key does not decompress
//   e = SHA256(r || pubkey33 || msg32) mod n       (97 bytes, two blocks)
//   R = s*G - e*P                                  (bch_dual_mul_comb)
//   fail if R = O, if R.y is not a quadratic residue, or if x(R) != r
//
// No field inversion: R = (X, Y, Z) Jacobian, y = Y/Z^3 = (Y*Z)/Z^4 and Z^4 is
// a square, so QR(y) == QR(Y*Z); and x(R) == r  <=>  X == r*Z^2 (r < p).
//
// The dual multiplication is BCH-specific (the shared shamir_double_mul_glv
// used by the other verifiers is unchanged): s*G comes from a precomputed
// two-tooth comb table (bch_schnorr_gtable.cuh) that the batch kernel stages
// in shared memory once per block, and -e*P from a GLV split with Booth-
// recoded 4-bit windows over a per-thread [1..8]*P table. No per-thread table
// is built for G and there is no 1-bit scan.
//
// VARIABLE TIME -- PUBLIC DATA ONLY. Every input of a verification is public
// (CLAUDE.md CT-VERIFY); ct:: primitives here would be a performance bug.
//
// 64-bit limb mode only.
// ============================================================================

#include "ecdsa.cuh"   // sha256_compress, scalar/field byte helpers, glv_decompose
#include "bch_schnorr_gtable.cuh"

#if !SECP256K1_CUDA_LIMBS_32

namespace secp256k1 {
namespace cuda {

// e = SHA256(r32 || pub33 || msg32), 97 bytes = two SHA-256 blocks, no
// streaming context. Bit length 97 * 8 = 776 = 0x0308.
__device__ inline void bch_schnorr_challenge_hash(
    const uint8_t r32[32], const uint8_t pub33[33], const uint8_t msg32[32],
    uint8_t out32[32])
{
    uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    uint8_t block[64];
    for (int i = 0; i < 32; ++i) block[i]      = r32[i];
    for (int i = 0; i < 32; ++i) block[32 + i] = pub33[i];
    sha256_compress(h, block);

    block[0] = pub33[32];
    for (int i = 0; i < 32; ++i) block[1 + i] = msg32[i];
    block[33] = 0x80u;
    for (int i = 34; i < 62; ++i) block[i] = 0u;
    block[62] = 0x03u;
    block[63] = 0x08u;
    sha256_compress(h, block);

    for (int i = 0; i < 8; ++i) {
        out32[i * 4    ] = (uint8_t)(h[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(h[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(h[i] >>  8);
        out32[i * 4 + 3] = (uint8_t)(h[i]);
    }
}

// a and b compared as canonical field elements (both normalised by field_to_bytes).
__device__ inline bool bch_field_eq_var(const FieldElement* a, const FieldElement* b) {
    uint8_t ab[32], bb[32];
    field_to_bytes(a, ab);
    field_to_bytes(b, bb);
    unsigned diff = 0;
    for (int i = 0; i < 32; ++i) diff |= (unsigned)(ab[i] ^ bb[i]);
    return diff == 0;
}

// Quadratic-residue test of a nonzero field element: sqrt(v)^2 == v, where
// field_sqrt is v^((p+1)/4) (the same exponentiation cost as Euler's criterion).
__device__ inline bool bch_field_is_qr_var(const FieldElement* v) {
    FieldElement root, sq;
    field_sqrt(v, &root);
    field_sqr(&root, &sq);
    return bch_field_eq_var(&sq, v);
}

// ---------------------------------------------------------------------------
// Windowed dual multiplication for BCH verify: r = s*G + b*Q.
// ---------------------------------------------------------------------------
//   s*G  two-tooth comb: window i (0..31) adds T[nib_i(s_lo) + 16*nib_i(s_hi)]
//        from the 256-entry table at gcomb (bch_schnorr_gtable.cuh layout;
//        shared memory when the batch kernel staged it, global otherwise).
//   b*Q  GLV split b = k1 + k2*lambda, each half Booth-recoded into signed
//        4-bit digits d in [-8, 8]; |d|*Q comes from a per-thread affine table
//        [1..8]*Q built with one batched inversion, and lambda*(|d|*Q) is
//        (beta*x, y), formed at lookup time.
//   One chain: window 32 holds only the top Booth digits, windows 31..0 do 4
//   doublings, then the comb addition and the two Q additions.
//
// Booth digit i of k (b(-1) = 0):
//   d_i = b(4i-1) + b(4i) + 2 b(4i+1) + 4 b(4i+2) - 8 b(4i+3),
//   sum_{i < W} d_i * 16^i = k  for every k < 2^(4W-1).
// GLV halves are below 2^129, so W = 33 windows cover them. A half at or above
// 2^131 (not produced by glv_decompose) takes W = 65 windows with k1 = b and
// k2 = 0, so the routine is exact for every b in [0, n).
//
// Every addition goes through jacobian_add_mixed_unchecked, which handles
// R == A (doubling) and R == -A (infinity); an infinite accumulator takes the
// addend directly and skips doublings. Q must be a curve point given in affine
// coordinates (z = 1), s in [1, n). VARIABLE TIME -- PUBLIC DATA ONLY.

constexpr int BCH_DUAL_WINDOWS     = 33;
constexpr int BCH_DUAL_WINDOWS_MAX = 65;
constexpr int BCH_QTAB             = 8;   // [1..8]*Q

// Nibble i (bits 4i..4i+3) of a 256-bit value given as limbs; 0 for i >= 64.
__device__ __forceinline__ uint32_t bch_nibble(
    uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3, int i)
{
    const uint64_t w = (i < 16) ? l0 : (i < 32) ? l1 : (i < 48) ? l2 : (i < 64) ? l3 : 0ULL;
    return static_cast<uint32_t>(w >> ((i & 15) * 4)) & 15u;
}

// Booth digit i of the 256-bit value (l0..l3), in [-8, 8].
__device__ __forceinline__ int bch_booth_digit(
    uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3, int i)
{
    const uint32_t n  = bch_nibble(l0, l1, l2, l3, i);
    const uint32_t lo = (i > 0) ? (bch_nibble(l0, l1, l2, l3, i - 1) >> 3) : 0u;
    return static_cast<int>(n + lo) - static_cast<int>((n & 8u) << 1);
}

// Comb entry idx (1..255) as an affine point in the field domain of the build.
__device__ __forceinline__ void bch_gcomb_load(
    const uint64_t* __restrict__ gcomb, uint32_t idx, AffinePoint* out)
{
#if SECP256K1_CUDA_USE_MONTGOMERY
    AffinePoint raw;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        raw.x.limbs[l] = gcomb[l * BCH_GCOMB_ENTRIES + idx];
        raw.y.limbs[l] = gcomb[(4 + l) * BCH_GCOMB_ENTRIES + idx];
    }
    field_to_mont(&raw.x, &out->x);
    field_to_mont(&raw.y, &out->y);
#else
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        out->x.limbs[l] = gcomb[l * BCH_GCOMB_ENTRIES + idx];
        out->y.limbs[l] = gcomb[(4 + l) * BCH_GCOMB_ENTRIES + idx];
    }
#endif
}

// Batch kernels stage the comb table into shared memory once per block. Every
// thread of the block must call this (it ends in __syncthreads()).
__device__ __forceinline__ void bch_gcomb_stage(uint64_t* smem) {
    for (int j = static_cast<int>(threadIdx.x); j < BCH_GCOMB_WORDS;
         j += static_cast<int>(blockDim.x))
        smem[j] = BCH_GCOMB_TABLE[j];
    __syncthreads();
}

__device__ __forceinline__ void bch_qtab_put(
    AffinePoint* qt, FieldElement* zs, int m, const JacobianPoint* j)
{
    qt[m - 1].x = j->x;
    qt[m - 1].y = j->y;
    zs[m - 2]   = j->z;
}

__device__ __forceinline__ void bch_qtab_get(
    const AffinePoint* qt, const FieldElement* zs, int m, JacobianPoint* j)
{
    j->x = qt[m - 1].x;
    j->y = qt[m - 1].y;
    j->z = zs[m - 2];
    j->infinity = false;
}

// Force-inlined copies of jacobian_double_unchecked / jacobian_add_mixed_unchecked
// (secp256k1.cuh), same formulas. The batch kernel caps registers through
// __launch_bounds__(128, 3); under separable compilation (-rdc) the shared
// routines are emitted as callable functions with their own, larger register
// count, which ptxas rejects from a capped kernel. Inlined copies are compiled
// under the kernel's cap and leave the shared routines (and every other
// verifier) untouched. In-place use (r == p) is safe: outputs are written last.

// Doubling, dbl-2001-b (a = 0). Precondition: p finite, Y != 0.
__device__ __forceinline__ void bch_jac_double(const JacobianPoint* p, JacobianPoint* r) {
    FieldElement S, M, X3, Y3, Z3, YY, YYYY, t1;
    field_sqr(&p->y, &YY);
    field_mul(&p->x, &YY, &S);
    field_add(&S, &S, &S);
    field_add(&S, &S, &S);
    field_sqr(&p->x, &M);
    field_add(&M, &M, &t1);
    field_add(&M, &t1, &M);
    field_sqr(&M, &X3);
    field_add(&S, &S, &t1);
    field_sub(&X3, &t1, &X3);
    field_sqr(&YY, &YYYY);
    field_add(&YYYY, &YYYY, &t1);
    field_add(&t1, &t1, &t1);
    field_add(&t1, &t1, &t1);
    field_sub(&S, &X3, &S);
    field_mul(&M, &S, &Y3);
    field_sub(&Y3, &t1, &Y3);
    field_mul(&p->y, &p->z, &Z3);
    field_add(&Z3, &Z3, &Z3);
    r->x = X3;
    r->y = Y3;
    r->z = Z3;
    r->infinity = false;
}

// Mixed addition p (Jacobian, finite) + q (affine). p == q doubles, p == -q
// gives r = O (r->infinity = true).
__device__ __forceinline__ void bch_jac_add_mixed(
    const JacobianPoint* p, const AffinePoint* q, JacobianPoint* r)
{
    FieldElement z1z1, u2, s2, h, hh, i, j, rr, v;
    FieldElement X3, Y3, Z3, t1, t2;
    field_sqr(&p->z, &z1z1);
    field_mul(&q->x, &z1z1, &u2);
    field_mul(&p->z, &z1z1, &t1);
    field_mul(&q->y, &t1, &s2);
    field_sub(&u2, &p->x, &h);
    if (field_is_zero(&h)) {
        field_sub(&s2, &p->y, &t1);
        if (field_is_zero(&t1)) {
            bch_jac_double(p, r);
            return;
        }
        r->infinity = true;
        return;
    }
    field_sqr(&h, &hh);
    field_add(&hh, &hh, &i);
    field_add(&i, &i, &i);
    field_mul(&h, &i, &j);
    field_sub(&s2, &p->y, &t1);
    field_add(&t1, &t1, &rr);
    field_mul(&p->x, &i, &v);
    field_sqr(&rr, &X3);
    field_sub(&X3, &j, &X3);
    field_add(&v, &v, &t1);
    field_sub(&X3, &t1, &X3);
    field_sub(&v, &X3, &t1);
    field_mul(&rr, &t1, &Y3);
    field_mul(&p->y, &j, &t2);
    field_add(&t2, &t2, &t2);
    field_sub(&Y3, &t2, &Y3);
    field_add(&p->z, &h, &t1);
    field_sqr(&t1, &Z3);
    field_sub(&Z3, &z1z1, &Z3);
    field_sub(&Z3, &hh, &Z3);
    r->x = X3;
    r->y = Y3;
    r->z = Z3;
    r->infinity = false;
}

__device__ __forceinline__ void bch_dual_mul_comb(
    const uint64_t* __restrict__ gcomb, const Scalar* s,
    const AffinePoint* Q, const Scalar* b, JacobianPoint* r)
{
    // -- GLV split of b; window count ------------------------------------------
    uint64_t k1[4], k2[4];
    bool n1, n2;
    int nw;
    {
        const GLVDecomposition d = glv_decompose(b);
        const bool fits =
            ((d.k1.limbs[3] | (d.k1.limbs[2] >> 3)) == 0ULL) &&
            ((d.k2.limbs[3] | (d.k2.limbs[2] >> 3)) == 0ULL);
        if (fits) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) { k1[l] = d.k1.limbs[l]; k2[l] = d.k2.limbs[l]; }
            n1 = d.k1_neg; n2 = d.k2_neg; nw = BCH_DUAL_WINDOWS;
        } else {
            #pragma unroll
            for (int l = 0; l < 4; ++l) { k1[l] = b->limbs[l]; k2[l] = 0ULL; }
            n1 = false; n2 = false; nw = BCH_DUAL_WINDOWS_MAX;
        }
    }

    // -- per-thread affine table qt[m-1] = m*Q, m = 1..8 -------------------------
    // m*Q != O and m*Q != +-Q for m = 2..8 (prime group order), so the
    // doublings and mixed additions below never hit a degenerate case.
    AffinePoint qt[BCH_QTAB];
    {
        FieldElement zs[BCH_QTAB - 1];   // Z of 2Q..8Q
        qt[0] = *Q;

        // m even: m*Q = 2 * (m/2)*Q; m odd: m*Q = (m-1)*Q + Q. One loop keeps a
        // single inlined copy of each point operation.
        #pragma unroll 1
        for (int m = 2; m <= BCH_QTAB; ++m) {
            JacobianPoint src, dst;
            if (m == 2) {
                src.x = Q->x; src.y = Q->y; field_set_one(&src.z); src.infinity = false;
            } else {
                bch_qtab_get(qt, zs, (m & 1) ? m - 1 : m / 2, &src);
            }
            if (m & 1) bch_jac_add_mixed(&src, Q, &dst);
            else       bch_jac_double(&src, &dst);
            bch_qtab_put(qt, zs, m, &dst);
        }

        // Montgomery batch inversion of the seven Z values. Variable-time
        // inverse: Q and b are public (verification input).
        FieldElement acc[BCH_QTAB - 1];
        acc[0] = zs[0];
        #pragma unroll 1
        for (int i = 1; i < BCH_QTAB - 1; ++i) field_mul(&acc[i - 1], &zs[i], &acc[i]);
        FieldElement inv;
        field_inv_var(&acc[BCH_QTAB - 2], &inv);
        #pragma unroll 1
        for (int i = BCH_QTAB - 2; i >= 0; --i) {
            FieldElement zi, zi2, zi3, t;
            if (i > 0) {
                field_mul(&inv, &acc[i - 1], &zi);
                field_mul(&inv, &zs[i], &t);
                inv = t;
            } else {
                zi = inv;
            }
            field_sqr(&zi, &zi2);
            field_mul(&zi2, &zi, &zi3);
            field_mul(&qt[i + 1].x, &zi2, &t);  qt[i + 1].x = t;
            field_mul(&qt[i + 1].y, &zi3, &t);  qt[i + 1].y = t;
        }
    }

    FieldElement beta;
    beta.limbs[0] = BETA[0]; beta.limbs[1] = BETA[1];
    beta.limbs[2] = BETA[2]; beta.limbs[3] = BETA[3];

    // -- main chain ------------------------------------------------------------
    r->infinity = true;
    field_set_zero(&r->x);
    field_set_one(&r->y);
    field_set_zero(&r->z);

    #pragma unroll 1
    for (int i = nw - 1; i >= 0; --i) {
        if (!r->infinity) {
            #pragma unroll 1
            for (int dbl = 0; dbl < 4; ++dbl) bch_jac_double(r, r);
        }

        // t = 0: comb entry for s; t = 1: k1 digit (Q); t = 2: k2 digit (lambda*Q).
        #pragma unroll 1
        for (int t = 0; t < 3; ++t) {
            AffinePoint a;
            bool have = false;
            if (t == 0) {
                if (i < 32) {
                    const uint32_t idx =
                        bch_nibble(s->limbs[0], s->limbs[1], 0ULL, 0ULL, i) |
                        (bch_nibble(s->limbs[2], s->limbs[3], 0ULL, 0ULL, i) << 4);
                    if (idx != 0u) { bch_gcomb_load(gcomb, idx, &a); have = true; }
                }
            } else {
                const bool second = (t == 2);
                const int dg = bch_booth_digit(second ? k2[0] : k1[0], second ? k2[1] : k1[1],
                                               second ? k2[2] : k1[2], second ? k2[3] : k1[3], i);
                if (dg != 0) {
                    a = qt[(dg < 0 ? -dg : dg) - 1];
                    if (second) {
                        FieldElement bx;
                        field_mul(&a.x, &beta, &bx);
                        a.x = bx;
                    }
                    if ((dg < 0) != (second ? n2 : n1)) field_negate(&a.y, &a.y);
                    have = true;
                }
            }
            if (have) {
                if (r->infinity) {
                    r->x = a.x; r->y = a.y;
                    field_set_one(&r->z);
                    r->infinity = false;
                } else {
                    bch_jac_add_mixed(r, &a, r);
                }
            }
        }
    }
}

// Full verification of one BCH 2019 Schnorr signature on wire-form inputs.
// gcomb: the comb table (bch_schnorr_gtable.cuh layout), shared or global.
// Force-inlined so that it is compiled under the batch kernel's register cap
// (see bch_jac_double).
__device__ __forceinline__ bool bch_schnorr_verify_device(
    const uint8_t sig64[64], const uint8_t msg32[32], const uint8_t pub33[33],
    const uint64_t* __restrict__ gcomb)
{
    // r < p (the x check compares r as a field element).
    FieldElement r_fe;
    if (!field_from_bytes_strict(sig64, &r_fe)) return false;

    // 0 < s < n.
    Scalar s;
    if (!scalar_from_bytes_strict_nonzero(sig64 + 32, &s)) return false;

    // Canonical compressed key: prefix 02/03, x < p, x on the curve.
    if (pub33[0] != 0x02u && pub33[0] != 0x03u) return false;
    {
        FieldElement x_chk;
        if (!field_from_bytes_strict(pub33 + 1, &x_chk)) return false;
    }
    AffinePoint Q;
    {
        JacobianPoint P;   // affine x, y with z = 1
        if (!point_from_compressed(pub33, &P)) return false;
        Q.x = P.x;
        Q.y = P.y;
    }

    // e = SHA256(r || pubkey33 || msg32) mod n.
    Scalar neg_e;
    {
        uint8_t e_hash[32];
        bch_schnorr_challenge_hash(sig64, pub33, msg32, e_hash);
        Scalar e;
        scalar_from_bytes(e_hash, &e);
        scalar_negate(&e, &neg_e);
    }

    // R = s*G - e*P.
    JacobianPoint R;
    bch_dual_mul_comb(gcomb, &s, &Q, &neg_e, &R);
    if (R.infinity) return false;

    // R.y must be a quadratic residue: Jacobi(Y*Z), no affine conversion.
    // Y != 0 for every finite point (the group has odd prime order).
    FieldElement yz;
    field_mul(&R.y, &R.z, &yz);
    if (!bch_field_is_qr_var(&yz)) return false;

    // x(R) == r  <=>  X == r*Z^2.
    FieldElement zz, r_dom, rzz;
    field_sqr(&R.z, &zz);
#if SECP256K1_CUDA_USE_MONTGOMERY
    field_to_mont(&r_fe, &r_dom);     // same domain as R's coordinates
#else
    r_dom = r_fe;
#endif
    field_mul(&r_dom, &zz, &rzz);
    return bch_field_eq_var(&rzz, &R.x);
}

// Same verdict, comb table read from global memory (callers that do not stage
// it in shared memory).
__device__ inline bool bch_schnorr_verify_device(
    const uint8_t sig64[64], const uint8_t msg32[32], const uint8_t pub33[33])
{
    return bch_schnorr_verify_device(sig64, msg32, pub33, BCH_GCOMB_TABLE);
}

} // namespace cuda
} // namespace secp256k1

#endif // !SECP256K1_CUDA_LIMBS_32
