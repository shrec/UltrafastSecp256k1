// =============================================================================
// UltrafastSecp256k1 Metal -- Extended Scalar, Crypto & MSM Operations
// =============================================================================
// This file extends the Metal shaders with all missing functionality:
//
// Layer 1: Serialization (scalar_from_bytes, scalar_to_bytes, field_to_bytes)
//          + field_sqrt (modular square root)
// Layer 2: Scalar mod-n algebra (negate, mul, inverse, add, sub, eq, ge, etc.)
//          + GLV endomorphism (decompose)
// Layer 3: SHA-256 streaming + HMAC-SHA256 + RFC 6979
// Layer 4: ECDSA sign/verify + precomputed generator mul
// Layer 5: Schnorr BIP-340 + ECDH + Key Recovery + MSM/Pippenger
//
// Depends on: secp256k1_point.h (which includes secp256k1_field.h)
// Uses 8x32-bit limbs (uint) -- matching existing Metal convention.
// Apple Silicon GPU-optimized: no 64-bit int in hot loops.
// =============================================================================

#pragma once

#include "secp256k1_point.h"

// =============================================================================
// Forward declarations -- defined in secp256k1_ct_sign.h
// =============================================================================
// These are referenced by inline ecdsa_sign / schnorr_sign / ecdsa_sign_recoverable
// wrappers below. Their bodies live in secp256k1_ct_sign.h, which is included
// after this header in secp256k1_kernels.metal.
//
// SECP256K1_METAL_SCAN_ONLY (GitHub issue #335): a loadable-library consumer
// that embeds only this "extended" header subset (field/point/hash160 +
// this file) to build a scan-only kernel -- e.g. a BIP-352 batch scanner --
// never includes secp256k1_ct_sign.h and never calls ecdsa_sign/schnorr_sign/
// ecdsa_sign_recoverable. Compiling those wrapper bodies (which reference the
// undefined ct_*_metal symbols below) into such a TU fails at metallib link
// time even though nothing calls them, because Metal's AIR compiler does not
// guarantee dead-stripping of unused non-kernel functions with unresolved
// callees. Defining SECP256K1_METAL_SCAN_ONLY before including this header
// excludes the three forward declarations AND their wrapper definitions
// below (ecdsa_sign, schnorr_sign, ecdsa_sign_recoverable), restoring
// self-containment for a scan-only build. The DEFAULT build (this repo's own
// secp256k1_kernels.metallib, which always includes secp256k1_ct_sign.h) never
// defines this macro, so its signing kernels are unaffected either way.
#ifndef SECP256K1_METAL_SCAN_ONLY
inline bool ct_ecdsa_sign_metal(thread const uchar msg_hash[32],
                                thread const Scalar256 &priv,
                                thread Scalar256 &r_out,
                                thread Scalar256 &s_out);

inline bool ct_schnorr_sign_metal(thread const Scalar256 &priv,
                                  thread const uchar msg[32],
                                  thread const uchar aux_rand[32],
                                  thread uchar sig_out[64]);

inline bool ct_ecdsa_sign_recoverable_metal(thread const uchar msg_hash[32],
                                            thread const Scalar256 &priv,
                                            thread Scalar256 &r_out,
                                            thread Scalar256 &s_out,
                                            thread int &recid_out);
#endif // !SECP256K1_METAL_SCAN_ONLY

// =============================================================================
// Constants -- 8x32 little-endian
// =============================================================================

// secp256k1 order n
constant uint SECP256K1_N[8] = {
    0xD0364141u, 0xBFD25E8Cu, 0xAF48A03Bu, 0xBAAEDCE6u,
    0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
};

// n/2 (half order for low-S)
constant uint HALF_N[8] = {
    0x681B20A0u, 0xDFE92F46u, 0x57A4501Du, 0x5D576E73u,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu
};

// n - 2 (for inversion via Fermat)
constant uint N_MINUS_2[8] = {
    0xD036413Fu, 0xBFD25E8Cu, 0xAF48A03Bu, 0xBAAEDCE6u,
    0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
};

// SHA-256 round constants
constant uint K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

// =============================================================================
// LAYER 1: Serialization + field_sqrt
// =============================================================================

// Big-endian 32 bytes -> Scalar256 (8x32 LE limbs) with branchless mod-n
inline Scalar256 scalar_from_bytes(thread const uchar bytes[32]) {
    Scalar256 s;
    for (int i = 0; i < 8; i++) {
        int base = (7 - i) * 4;
        s.limbs[i] = (uint(bytes[base]) << 24) | (uint(bytes[base+1]) << 16)
                    | (uint(bytes[base+2]) << 8) | uint(bytes[base+3]);
    }
    // Branchless reduction: if s >= n, subtract n
    ulong borrow = 0;
    uint tmp[8];
    for (int i = 0; i < 8; i++) {
        ulong d = ulong(s.limbs[i]) - ulong(SECP256K1_N[i]) - borrow;
        tmp[i] = uint(d);
        borrow = (d >> 63);
    }
    uint mask = -(uint(borrow == 0)); // if no borrow -> s >= n -> use subtracted
    uint nmask = ~mask;
    for (int i = 0; i < 8; i++)
        s.limbs[i] = (tmp[i] & mask) | (s.limbs[i] & nmask);
    return s;
}

// Overload for device address space pointers (kernel buffers)
inline Scalar256 scalar_from_bytes(device const uchar* bytes) {
    uchar local_bytes[32];
    for (int i = 0; i < 32; i++) local_bytes[i] = bytes[i];
    return scalar_from_bytes(local_bytes);
}

// Scalar256 -> big-endian 32 bytes
inline void scalar_to_bytes(thread const Scalar256 &s, thread uchar out[32]) {
    for (int i = 0; i < 8; i++) {
        uint limb = s.limbs[7 - i];
        out[i*4+0] = uchar(limb >> 24);
        out[i*4+1] = uchar(limb >> 16);
        out[i*4+2] = uchar(limb >> 8);
        out[i*4+3] = uchar(limb);
    }
}

// FieldElement -> big-endian 32 bytes (normalizes mod p before serialization)
inline void field_to_bytes(thread const FieldElement &f, thread uchar out[32]) {
    // p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
    // In 8x32-bit limbs (little-endian limb order):
    // limbs[0..7] = {0xFFFFFC2F, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFF,
    //                0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF}
    const uint P[8] = {
        0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
    };

    // Three branchless conditional subtractions to handle magnitude <= 4.
    // A single subtraction is insufficient when the input has accumulated
    // magnitude > 1 (value >= 2p) through sequences of field_add or
    // jacobian_to_affine intermediate computations (issue #225).
    // Three passes cover all values < 4p, which exceeds any realistic
    // accumulation from the arithmetic in this shader.
    uint cur[8];
    for (int i = 0; i < 8; i++) cur[i] = f.limbs[i];

    for (int pass = 0; pass < 3; pass++) {
        uint tmp[8];
        uint borrow = 0;
        for (int i = 0; i < 8; i++) {
            uint a = cur[i];
            uint b = P[i] + borrow;
            uint underflow = (borrow && b == 0) ? 1u : 0u;
            tmp[i] = a - b;
            borrow = (a < b || underflow) ? 1u : 0u;
        }
        uint mask = (borrow == 0) ? 0xFFFFFFFFu : 0u;
        for (int i = 0; i < 8; i++)
            cur[i] = (tmp[i] & mask) | (cur[i] & ~mask);
    }

    for (int i = 0; i < 8; i++) {
        uint limb = cur[7 - i];
        out[i*4+0] = uchar(limb >> 24);
        out[i*4+1] = uchar(limb >> 16);
        out[i*4+2] = uchar(limb >> 8);
        out[i*4+3] = uchar(limb);
    }
}

// Overload for device address space output (kernel buffers)
inline void field_to_bytes(thread const FieldElement &f, device uchar* out) {
    uchar local_out[32];
    field_to_bytes(f, local_out);
    for (int i = 0; i < 32; i++) out[i] = local_out[i];
}

// Scalar256 is-zero check
inline bool scalar256_is_zero(thread const Scalar256 &s) {
    uint d = 0;
    for (int i = 0; i < 8; i++) d |= s.limbs[i];
    return d == 0;
}

// Field square root: a^((p+1)/4) via optimized addition chain
inline FieldElement field_sqrt(thread const FieldElement &a) {
    FieldElement x2 = field_sqr(a);
    x2 = field_mul(x2, a);          // a^3

    FieldElement x3 = field_sqr(x2);
    x3 = field_mul(x3, a);          // a^7

    FieldElement t = field_sqr_n(x3, 3);
    FieldElement x6 = field_mul(t, x3);

    t = field_sqr_n(x6, 3);
    FieldElement x9 = field_mul(t, x3);

    t = field_sqr_n(x9, 2);
    FieldElement x11 = field_mul(t, x2);

    t = field_sqr_n(x11, 11);
    FieldElement x22 = field_mul(t, x11);

    t = field_sqr_n(x22, 22);
    FieldElement x44 = field_mul(t, x22);

    t = field_sqr_n(x44, 44);
    FieldElement x88 = field_mul(t, x44);

    t = field_sqr_n(x88, 88);
    FieldElement x176 = field_mul(t, x88);

    t = field_sqr_n(x176, 44);
    FieldElement x220 = field_mul(t, x44);

    t = field_sqr_n(x220, 2);
    FieldElement x222 = field_mul(t, x2);

    // x223
    t = field_sqr(x222);
    t = field_mul(t, a);
    t = field_sqr(t);

    t = field_sqr_n(t, 22);
    t = field_mul(t, x22);

    FieldElement a12 = field_sqr(x2);
    a12 = field_sqr(a12);

    t = field_sqr_n(t, 8);
    return field_mul(t, a12);
}

// =============================================================================
// LAYER 2: Scalar mod-n Algebra (8x32-bit limbs)
// =============================================================================

// Scalar negate: r = n - a (if a != 0)
inline Scalar256 scalar_negate(thread const Scalar256 &a) {
    Scalar256 r;
    bool iz = scalar256_is_zero(a);
    ulong borrow = 0;
    for (int i = 0; i < 8; i++) {
        ulong d = ulong(SECP256K1_N[i]) - ulong(a.limbs[i]) - borrow;
        r.limbs[i] = uint(d);
        borrow = (d >> 63);
    }
    if (iz) for (int i = 0; i < 8; i++) r.limbs[i] = 0;
    return r;
}

// Scalar add mod n: r = (a + b) mod n
inline Scalar256 scalar_add_mod_n(thread const Scalar256 &a, thread const Scalar256 &b) {
    Scalar256 r;
    ulong carry = 0;
    for (int i = 0; i < 8; i++) {
        ulong s = ulong(a.limbs[i]) + ulong(b.limbs[i]) + carry;
        r.limbs[i] = uint(s);
        carry = s >> 32;
    }
    // Reduce: if r >= n or carry, subtract n
    ulong borrow = 0;
    uint tmp[8];
    for (int i = 0; i < 8; i++) {
        ulong d = ulong(r.limbs[i]) - ulong(SECP256K1_N[i]) - borrow;
        tmp[i] = uint(d);
        borrow = (d >> 63);
    }
    uint use_sub = uint(carry) | uint(borrow == 0);
    uint mask = -use_sub;
    uint nmask = ~mask;
    for (int i = 0; i < 8; i++)
        r.limbs[i] = (tmp[i] & mask) | (r.limbs[i] & nmask);
    return r;
}

// Scalar sub mod n
inline Scalar256 scalar_sub_mod_n(thread const Scalar256 &a, thread const Scalar256 &b) {
    Scalar256 r;
    ulong borrow = 0;
    for (int i = 0; i < 8; i++) {
        ulong d = ulong(a.limbs[i]) - ulong(b.limbs[i]) - borrow;
        r.limbs[i] = uint(d);
        borrow = (d >> 63);
    }
    // If borrow, add n back
    uint mask = -(uint(borrow));
    ulong carry = 0;
    for (int i = 0; i < 8; i++) {
        ulong s = ulong(r.limbs[i]) + ulong(SECP256K1_N[i] & mask) + carry;
        r.limbs[i] = uint(s);
        carry = s >> 32;
    }
    return r;
}

// Scalar multiply mod n (256x256->512 via 8x8 schoolbook with Barrett reduction)
inline Scalar256 scalar_mul_mod_n(thread const Scalar256 &a, thread const Scalar256 &b) {
    // Full 512-bit product in 16 x 32-bit limbs
    uint prod[16];
    for (int i = 0; i < 16; i++) prod[i] = 0;

    for (int i = 0; i < 8; i++) {
        ulong carry = 0;
        for (int j = 0; j < 8; j++) {
            ulong p = ulong(a.limbs[i]) * ulong(b.limbs[j])
                    + ulong(prod[i+j]) + carry;
            prod[i+j] = uint(p);
            carry = p >> 32;
        }
        prod[i+8] = uint(carry);
    }

    // Solinas reduction: n = 2^256 - c, so 2^256 ≡ c (mod n)
    // c = 2^256 - n in LE 32-bit limbs (129 bits, 5 limbs):
    const uint C[5] = {0x2FC9BEBFu, 0x402DA173u, 0x50B75FC4u, 0x45512319u, 0x00000001u};

    // Strategy: prod = hi * 2^256 + lo ≡ hi * c + lo (mod n).
    // Repeat until value fits in ≤257 bits, then conditional-subtract n.
    // Round 1: fold prod[8..15] via c → result ≤ 13 limbs (< 2^386)
    // Round 2: fold w[8..12]   via c → result ≤ 10 limbs (< 2^260)
    // Round 3: fold w[8..9]    via c → result ≤  9 limbs (< 2^257)

    uint w[14];
    for (int i = 0; i < 8; i++) w[i] = prod[i];
    for (int i = 8; i < 14; i++) w[i] = 0;

    // Round 1: accumulate prod[8..15] * c into w
    // CT-P2-01: BRANCHLESS (mirrors the OpenCL fix). No `if (h==0) continue;` and no
    // data-dependent `&& carry` loop bound — both branch on the secret-derived product
    // (key-dependent warp divergence). Multiplying by a zero limb is a no-op and
    // propagating carry over a fixed span (adding carry==0 is a no-op) is identical.
    for (int i = 0; i < 8; i++) {
        uint h = prod[8 + i];
        ulong carry = 0;
        for (int j = 0; j < 5; j++) {
            ulong p = ulong(h) * ulong(C[j]) + ulong(w[i + j]) + carry;
            w[i + j] = uint(p);
            carry = p >> 32;
        }
        for (int k = i + 5; k < 14; k++) {
            ulong s = ulong(w[k]) + carry;
            w[k] = uint(s);
            carry = s >> 32;
        }
    }

    // Round 2: fold w[8..13] via c
    uint hi[6];
    for (int i = 0; i < 6; i++) hi[i] = w[8 + i];
    for (int i = 8; i < 14; i++) w[i] = 0;

    for (int i = 0; i < 6; i++) {
        ulong carry = 0;   // CT-P2-01: no `if (hi[i]==0) continue;` (secret-derived)
        for (int j = 0; j < 5; j++) {
            int pos = i + j;
            if (pos >= 14) break;   // public loop-index bound — constant-time
            ulong p = ulong(hi[i]) * ulong(C[j]) + ulong(w[pos]) + carry;
            w[pos] = uint(p);
            carry = p >> 32;
        }
        for (int k = i + 5; k < 14; k++) {
            ulong s = ulong(w[k]) + carry;
            w[k] = uint(s);
            carry = s >> 32;
        }
    }

    // Round 3: fold w[8..13] via c (values are small now)
    for (int i = 0; i < 6; i++) hi[i] = w[8 + i];
    for (int i = 8; i < 14; i++) w[i] = 0;

    for (int i = 0; i < 6; i++) {
        ulong carry = 0;   // CT-P2-01: no `if (hi[i]==0) continue;` (secret-derived)
        for (int j = 0; j < 5; j++) {
            int pos = i + j;
            if (pos >= 14) break;   // public loop-index bound — constant-time
            ulong p = ulong(hi[i]) * ulong(C[j]) + ulong(w[pos]) + carry;
            w[pos] = uint(p);
            carry = p >> 32;
        }
        for (int k = i + 5; k < 14; k++) {
            ulong s = ulong(w[k]) + carry;
            w[k] = uint(s);
            carry = s >> 32;
        }
    }

    // Result in w[0..8], with w[8] ≤ 1 (value < 2^257 < 2n).
    Scalar256 r;
    for (int i = 0; i < 8; i++) r.limbs[i] = w[i];
    uint overflow = w[8];

    // Conditional subtract n at most twice
    for (int pass = 0; pass < 2; pass++) {
        ulong borrow = 0;
        uint tmp[8];
        for (int i = 0; i < 8; i++) {
            ulong d = ulong(r.limbs[i]) - ulong(SECP256K1_N[i]) - borrow;
            tmp[i] = uint(d);
            borrow = (d >> 63);
        }
        ulong d_over = ulong(overflow) - borrow;
        bool do_sub = (d_over >> 63) == 0;
        uint mask = do_sub ? 0xFFFFFFFFu : 0u;
        uint nmask = ~mask;
        for (int i = 0; i < 8; i++)
            r.limbs[i] = (tmp[i] & mask) | (r.limbs[i] & nmask);
        overflow = do_sub ? uint(d_over) : overflow;
    }

    return r;
}

// Scalar inverse mod n: a^(n-2) via binary exponentiation
inline Scalar256 scalar_inverse(thread const Scalar256 &a) {
    Scalar256 result;
    result.limbs[0] = 1;
    for (int i = 1; i < 8; i++) result.limbs[i] = 0;

    Scalar256 base = a;
    for (int i = 0; i < 8; i++) {
        for (int bit = 0; bit < 32; bit++) {
            if ((N_MINUS_2[i] >> bit) & 1u) {
                result = scalar_mul_mod_n(result, base);
            }
            base = scalar_mul_mod_n(base, base);
        }
    }
    return result;
}

// a^-1 mod n. VARIABLE TIME, PUBLIC DATA ONLY: never a private key, nonce,
// signing share or ECDH scalar (see modinv30_var_impl in secp256k1_field.h).
// Same value as scalar_inverse for every input (0 for a == 0 mod n).
inline Scalar256 scalar_inv_var(thread const Scalar256 &a) {
    Scalar256 r;
    modinv30_var_impl(a.limbs, r.limbs, true, MODINV30_MAX_ITERS);
    return r;
}

// Jacobian -> affine for a PUBLIC point; same results as jacobian_to_affine,
// bit for bit, including (0, 0) for infinity. VARIABLE TIME: the point must be
// public AND must not be the output of a secret scalar multiplication (k*G,
// sk*G, sk*P), whose Z depends on the secret. Verification code only; every
// shared helper and every secret-bearing path keeps jacobian_to_affine.
// Z == 1 exactly (parsed or lifted points) skips the inversion: the inverse
// of 1 is 1, so x and y are still put through the same multiplications.
inline AffinePoint jacobian_to_affine_var(thread const JacobianPoint &p) {
    AffinePoint r;
    if (p.infinity != 0) {
        r.x = field_zero();
        r.y = field_zero();
        return r;
    }

    bool z_is_one = (p.z.limbs[0] == 1u);
    for (int i = 1; i < 8; i++) z_is_one = z_is_one && (p.z.limbs[i] == 0u);
    FieldElement z_inv = z_is_one ? field_one() : field_inv_var(p.z);
    FieldElement z_inv2 = field_sqr(z_inv);
    FieldElement z_inv3 = field_mul(z_inv2, z_inv);

    r.x = field_mul(p.x, z_inv2);
    r.y = field_mul(p.y, z_inv3);
    return r;
}

// Scalar utilities
inline bool scalar256_is_even(thread const Scalar256 &s) { return (s.limbs[0] & 1u) == 0; }

inline bool scalar256_eq(thread const Scalar256 &a, thread const Scalar256 &b) {
    uint d = 0;
    for (int i = 0; i < 8; i++) d |= (a.limbs[i] ^ b.limbs[i]);
    return d == 0;
}

inline int scalar256_bitlen(thread const Scalar256 &s) {
    for (int i = 7; i >= 0; i--) {
        if (s.limbs[i] != 0) {
            int bits = 32;
            uint v = s.limbs[i];
            while (!(v >> 31)) { v <<= 1; bits--; }
            return i * 32 + bits;
        }
    }
    return 0;
}

inline bool scalar256_ge(thread const Scalar256 &a, thread const Scalar256 &b) {
    for (int i = 7; i >= 0; i--) {
        if (a.limbs[i] > b.limbs[i]) return true;
        if (a.limbs[i] < b.limbs[i]) return false;
    }
    return true; // equal
}

inline bool scalar_is_low_s(thread const Scalar256 &s) {
    for (int i = 7; i >= 0; i--) {
        if (s.limbs[i] > HALF_N[i]) return false;
        if (s.limbs[i] < HALF_N[i]) return true;
    }
    return true;
}

// Branchless mask: all-ones if s > n/2, all-zeros otherwise (P1-SEC-002 fix).
// No early-exit — eliminates warp divergence on secret-derived values of s = f(k,d).
inline uint scalar_is_high_mask_metal(thread const Scalar256& s) {
    uint gt = 0u;
    uint eq_so_far = ~0u;
    for (int i = 7; i >= 0; --i) {
        uint a_gt_h = (s.limbs[i] > HALF_N[i]) ? ~0u : 0u;
        uint a_eq_h = (s.limbs[i] == HALF_N[i]) ? ~0u : 0u;
        gt |= (a_gt_h & eq_so_far);
        eq_so_far &= a_eq_h;
    }
    return gt;
}

// =============================================================================
// wNAF Helpers for GLV Scalar Multiplication
// =============================================================================

// Extract count bits at bit position pos from 8x32 LE scalar.
// count in [1,5]. Positions beyond 255 return 0.
inline uint scalar_get_bits_256(thread const Scalar256 &s, int pos, int count) {
    int limb_idx = pos >> 5;
    int bit_off  = pos & 31;
    uint val = 0;
    if (limb_idx < 8) {
        val = s.limbs[limb_idx] >> bit_off;
        if (bit_off + count > 32 && limb_idx + 1 < 8) {
            val |= s.limbs[limb_idx + 1] << (32 - bit_off);
        }
    }
    return val & ((1u << count) - 1);
}

// Encode scalar into width-w wNAF (windowed Non-Adjacent Form).
// Digits are odd values in [-(2^(w-1)-1) .. +(2^(w-1)-1)].
// Output zero-filled to max_len. Uses char to minimize register pressure.
inline void wnaf_encode(thread const Scalar256 &s, int w,
                         thread char *out, int max_len) {
    for (int i = 0; i < max_len; i++) out[i] = 0;

    int carry = 0;
    int bit = 0;

    while (bit < max_len) {
        uint b = scalar_get_bits_256(s, bit, 1);
        if (int(b) == carry) {
            bit++;
            continue;
        }

        int now = w;
        if (now > max_len - bit) now = max_len - bit;

        int word = int(scalar_get_bits_256(s, bit, now)) + carry;
        carry = word >> (w - 1);
        word -= carry << w;

        out[bit] = char(word);
        bit += now;
    }
}

// Mixed addition P (Jacobian) + Q (Affine) -> Result + H z-ratio.
// hmv formula: 8M + 3S. Z3 = Z1 * H where H = U2 - X1.
// Used by build_wnaf_table_zr for the z-ratio precomputed table technique.
inline JacobianPoint jacobian_add_mixed_h(thread const JacobianPoint &p,
                                           thread const AffinePoint &q,
                                           thread FieldElement &h_out) {
    if (p.infinity != 0) {
        JacobianPoint r;
        r.x = q.x; r.y = q.y;
        r.z = field_one();
        r.infinity = 0;
        h_out = field_one();
        return r;
    }

    FieldElement z1z1 = field_sqr(p.z);
    FieldElement u2 = field_mul(q.x, z1z1);
    FieldElement z1_cubed = field_mul(p.z, z1z1);
    FieldElement s2 = field_mul(q.y, z1_cubed);

    if (field_eq(p.x, u2)) {
        h_out = field_one();
        if (field_eq(p.y, s2)) return jacobian_double(p);
        return point_at_infinity();
    }

    FieldElement h = field_sub(u2, p.x);
    h_out = h;

    FieldElement hh = field_sqr(h);
    FieldElement hhh = field_mul(h, hh);
    FieldElement rr = field_sub(s2, p.y);
    FieldElement v = field_mul(p.x, hh);

    FieldElement t1 = field_add(v, v);
    FieldElement X3 = field_sqr(rr);
    X3 = field_sub(X3, hhh);
    X3 = field_sub(X3, t1);

    t1 = field_mul(p.y, hhh);
    FieldElement v_minus_x3 = field_sub(v, X3);
    FieldElement Y3 = field_mul(rr, v_minus_x3);
    Y3 = field_sub(Y3, t1);

    FieldElement Z3 = field_mul(p.z, h);

    JacobianPoint r;
    r.x = X3; r.y = Y3; r.z = Z3;
    r.infinity = 0;
    return r;
}

// Build odd-multiple table [1P, 3P, ..., (2*n-1)*P] using the z-ratio technique.
// All table entries share an implied Z = globalz. Zero field inversions.
inline void build_wnaf_table_zr(thread const AffinePoint &base,
                                  thread AffinePoint *tbl, int table_size,
                                  thread FieldElement &globalz) {
    JacobianPoint P_jac;
    P_jac.x = base.x; P_jac.y = base.y;
    P_jac.z = field_one(); P_jac.infinity = 0;

    JacobianPoint D = jacobian_double(P_jac);

    FieldElement C = D.z;
    FieldElement C2 = field_sqr(C);
    FieldElement C3 = field_mul(C2, C);

    AffinePoint d_aff;
    d_aff.x = D.x; d_aff.y = D.y;

    JacobianPoint ai;
    ai.x = field_mul(base.x, C2);
    ai.y = field_mul(base.y, C3);
    ai.z = field_one();
    ai.infinity = 0;

    tbl[0].x = ai.x;
    tbl[0].y = ai.y;

    FieldElement zr[8];
    zr[0] = C;

    for (int i = 1; i < table_size; i++) {
        FieldElement h;
        ai = jacobian_add_mixed_h(ai, d_aff, h);
        tbl[i].x = ai.x;
        tbl[i].y = ai.y;
        zr[i] = h;
    }

    globalz = field_mul(ai.z, C);

    FieldElement zs = zr[table_size - 1];
    for (int idx = table_size - 2; idx >= 0; --idx) {
        if (idx != table_size - 2) {
            zs = field_mul(zs, zr[idx + 1]);
        }
        FieldElement zs2 = field_sqr(zs);
        FieldElement zs3 = field_mul(zs2, zs);
        tbl[idx].x = field_mul(tbl[idx].x, zs2);
        tbl[idx].y = field_mul(tbl[idx].y, zs3);
    }
}

// =============================================================================
// GLV Endomorphism (Jacobian version)
// =============================================================================

inline JacobianPoint apply_endomorphism_jac(thread const JacobianPoint &p) {
    FieldElement beta;
    for (int i = 0; i < 8; i++) beta.limbs[i] = BETA_LIMBS[i];
    JacobianPoint r;
    r.x = field_mul(p.x, beta);
    r.y = p.y;
    r.z = p.z;
    r.infinity = p.infinity;
    return r;
}

// =============================================================================
// GLV Decomposition + Accelerated Scalar Multiplication
// =============================================================================

// GLV constants in 8x32 LE limb order

// lambda: [lambda]*P = (beta*Px, Py)
// LAMBDA = 0x5363ad4cc05c30e0_a5261c028812645a_122e22ea20816678_df02967c1b23bd72
constant uint LAMBDA_LIMBS[8] = {
    0x1B23BD72u, 0xDF02967Cu, 0x20816678u, 0x122E22EAu,
    0x8812645Au, 0xA5261C02u, 0xC05C30E0u, 0x5363AD4Cu
};

// GLV lattice vectors g1, g2
constant uint GLV_G1_LIMBS[8] = {
    0x45DBB031u, 0xE893209Au, 0x71E8CA7Fu, 0x3DAA8A14u,
    0x9284EB15u, 0xE86C90E4u, 0xA7D46BCDu, 0x3086D221u
};
constant uint GLV_G2_LIMBS[8] = {
    0x8AC47F71u, 0x1571B4AEu, 0x9DF506C6u, 0x221208ACu,
    0x0ABFE4C4u, 0x6F547FA9u, 0x010E8828u, 0xE4437ED6u
};
// -b1 and -b2 vectors
constant uint GLV_MB1_LIMBS[8] = {
    0x0ABFE4C3u, 0x6F547FA9u, 0x010E8828u, 0xE4437ED6u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
};
constant uint GLV_MB2_LIMBS[8] = {
    0x3DB1562Cu, 0xD765CDA8u, 0x0774346Du, 0x8A280AC5u,
    0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
};

// (a * b) >> 384 with rounding (bit 383) — 8x8 schoolbook, 32-bit limbs
// Both a and b are 8-limb (256-bit) LE. Product is 16 limbs (512-bit).
// Result = prod[12..15] (with rounding from prod[11] MSB), zero-extended to 8 limbs.
inline Scalar256 mul_shift_384(thread const Scalar256 &a, constant const uint b[8]) {
    uint prod[16];
    for (int i = 0; i < 16; i++) prod[i] = 0;

    for (int i = 0; i < 8; i++) {
        uint carry = 0;
        for (int j = 0; j < 8; j++) {
            uint lo = a.limbs[i] * b[j];
            uint hi = mulhi(a.limbs[i], b[j]);
            uint s = prod[i+j] + lo;
            uint c1 = (s < prod[i+j]) ? 1u : 0u;
            s += carry;
            uint c2 = (s < carry) ? 1u : 0u;
            prod[i+j] = s;
            carry = hi + c1 + c2;
        }
        prod[i+8] = carry;
    }

    Scalar256 result;
    result.limbs[0] = prod[12]; result.limbs[1] = prod[13];
    result.limbs[2] = prod[14]; result.limbs[3] = prod[15];
    result.limbs[4] = 0; result.limbs[5] = 0;
    result.limbs[6] = 0; result.limbs[7] = 0;

    // Rounding: if bit 383 (= bit 31 of limb 11) is set, round up
    if (prod[11] >> 31) {
        uint c = 1;
        for (int i = 0; i < 4 && c; i++) {
            uint s = result.limbs[i] + c;
            c = (s < result.limbs[i]) ? 1u : 0u;
            result.limbs[i] = s;
        }
    }
    return result;
}

// GLV decomposition: k = k1 + k2*lambda (mod n), |k1|,|k2| ~ 128 bits
// Uses Babai rounding with lattice vectors G1, G2
inline void glv_decompose(thread const Scalar256 &k,
                           thread Scalar256 &k1, thread Scalar256 &k2,
                           thread int &k1_neg, thread int &k2_neg) {
    // c1 = round(k * g1 / 2^384), c2 = round(k * g2 / 2^384)
    Scalar256 c1 = mul_shift_384(k, GLV_G1_LIMBS);
    Scalar256 c2 = mul_shift_384(k, GLV_G2_LIMBS);

    // Reduce mod n if needed
    Scalar256 order;
    for (int i = 0; i < 8; i++) order.limbs[i] = SECP256K1_N[i];
    if (scalar256_ge(c1, order)) c1 = scalar_sub_mod_n(c1, order);
    if (scalar256_ge(c2, order)) c2 = scalar_sub_mod_n(c2, order);

    // k2_mod = c1*(-b1) + c2*(-b2) mod n
    Scalar256 mb1, mb2;
    for (int i = 0; i < 8; i++) { mb1.limbs[i] = GLV_MB1_LIMBS[i]; mb2.limbs[i] = GLV_MB2_LIMBS[i]; }
    Scalar256 t1 = scalar_mul_mod_n(c1, mb1);
    Scalar256 t2 = scalar_mul_mod_n(c2, mb2);
    Scalar256 k2_mod = scalar_add_mod_n(t1, t2);

    // Pick shorter k2
    Scalar256 k2_neg_val = scalar_negate(k2_mod);
    k2_neg = (scalar256_bitlen(k2_neg_val) < scalar256_bitlen(k2_mod)) ? 1 : 0;
    Scalar256 k2_abs = k2_neg ? k2_neg_val : k2_mod;
    Scalar256 k2_signed = k2_neg ? scalar_negate(k2_abs) : k2_abs;

    // k1 = k - lambda*k2_signed mod n
    Scalar256 lambda_s;
    for (int i = 0; i < 8; i++) lambda_s.limbs[i] = LAMBDA_LIMBS[i];
    Scalar256 lk2 = scalar_mul_mod_n(lambda_s, k2_signed);
    Scalar256 k1_mod = scalar_sub_mod_n(k, lk2);

    // Pick shorter k1
    Scalar256 k1_neg_val = scalar_negate(k1_mod);
    k1_neg = (scalar256_bitlen(k1_neg_val) < scalar256_bitlen(k1_mod)) ? 1 : 0;
    Scalar256 k1_abs = k1_neg ? k1_neg_val : k1_mod;

    k1 = k1_abs;
    k2 = k2_abs;
}

// GLV-accelerated scalar multiplication: k*P
// Uses interleaved binary w/ mixed additions for ~30% fewer doublings
inline JacobianPoint scalar_mul_glv(thread const AffinePoint &base,
                                     thread const Scalar256 &k) {
    if (scalar256_is_zero(k)) return point_at_infinity();

    Scalar256 k1, k2;
    int k1_neg, k2_neg;
    glv_decompose(k, k1, k2, k1_neg, k2_neg);

    // Build base P, negate if k1 is negative
    AffinePoint P = base;
    if (k1_neg) P.y = field_negate(P.y);

    // Build phi(P) = (beta*x, (+/-)y)
    FieldElement beta;
    for (int i = 0; i < 8; i++) beta.limbs[i] = BETA_LIMBS[i];
    AffinePoint phiP;
    phiP.x = field_mul(P.x, beta);
    phiP.y = (k1_neg != k2_neg) ? field_negate(P.y) : P.y;

    // Find max bit length
    int bl1 = scalar256_bitlen(k1);
    int bl2 = scalar256_bitlen(k2);
    int max_bit = (bl1 > bl2) ? bl1 : bl2;

    // Interleaved binary double-and-add with mixed additions
    JacobianPoint R = point_at_infinity();
    for (int i = max_bit - 1; i >= 0; --i) {
        if (R.infinity == 0) R = jacobian_double(R);

        uint b1 = (k1.limbs[i >> 5] >> (i & 31)) & 1u;
        uint b2 = (k2.limbs[i >> 5] >> (i & 31)) & 1u;

        if (b1) R = jacobian_add_mixed(R, P);
        if (b2) R = jacobian_add_mixed(R, phiP);
    }
    return R;
}

// device address space overload
inline JacobianPoint scalar_mul_glv(device const AffinePoint &base,
                                     thread const Scalar256 &k) {
    AffinePoint local_base = base;
    return scalar_mul_glv(local_base, k);
}

// a*A + b*B as one Shamir dual multiplication: both scalars are GLV-split
// exactly as in scalar_mul_glv (same decomposition, endomorphism and sign
// handling) and the four half-length scalars share one doubling chain
// (interleaved binary double-and-add with mixed additions, which handle the
// doubling and P + (-P) cases). Returns infinity when a*A + b*B is.
// VARIABLE TIME: public scalars and points only (verification / recovery).
inline JacobianPoint dual_scalar_mul_glv(thread const AffinePoint &A, thread const Scalar256 &a,
                                         thread const AffinePoint &B, thread const Scalar256 &b) {
    Scalar256 a1, a2, b1, b2;
    int a1_neg, a2_neg, b1_neg, b2_neg;
    glv_decompose(a, a1, a2, a1_neg, a2_neg);
    glv_decompose(b, b1, b2, b1_neg, b2_neg);

    FieldElement beta;
    for (int i = 0; i < 8; i++) beta.limbs[i] = BETA_LIMBS[i];

    // A1 = (+/-)A, A2 = (+/-)phi(A); likewise for B (as in scalar_mul_glv)
    AffinePoint A1 = A;
    if (a1_neg) A1.y = field_negate(A1.y);
    AffinePoint A2;
    A2.x = field_mul(A1.x, beta);
    A2.y = (a1_neg != a2_neg) ? field_negate(A1.y) : A1.y;

    AffinePoint B1 = B;
    if (b1_neg) B1.y = field_negate(B1.y);
    AffinePoint B2;
    B2.x = field_mul(B1.x, beta);
    B2.y = (b1_neg != b2_neg) ? field_negate(B1.y) : B1.y;

    int max_bit = scalar256_bitlen(a1);
    int bl = scalar256_bitlen(a2); if (bl > max_bit) max_bit = bl;
    bl = scalar256_bitlen(b1);     if (bl > max_bit) max_bit = bl;
    bl = scalar256_bitlen(b2);     if (bl > max_bit) max_bit = bl;

    JacobianPoint R = point_at_infinity();
    for (int i = max_bit - 1; i >= 0; --i) {
        if (R.infinity == 0) R = jacobian_double(R);

        const int w = i >> 5, sh = i & 31;
        if ((a1.limbs[w] >> sh) & 1u) R = jacobian_add_mixed(R, A1);
        if ((a2.limbs[w] >> sh) & 1u) R = jacobian_add_mixed(R, A2);
        if ((b1.limbs[w] >> sh) & 1u) R = jacobian_add_mixed(R, B1);
        if ((b2.limbs[w] >> sh) & 1u) R = jacobian_add_mixed(R, B2);
    }
    return R;
}

// Precomputed generator multiplication (4-bit window)
inline JacobianPoint scalar_mul_generator_windowed(thread const Scalar256 &k) {
    AffinePoint G = generator_affine();

    AffinePoint table[16];
    for (int i = 0; i < 8; i++) { table[0].x.limbs[i] = 0; table[0].y.limbs[i] = 0; }
    table[1] = G;

    JacobianPoint jp;
    jp.x = G.x; jp.y = G.y; jp.z = field_one(); jp.infinity = 0;
    JacobianPoint j2 = jacobian_double(jp);
    table[2] = jacobian_to_affine(j2);

    for (int i = 3; i < 16; i++) {
        JacobianPoint prev;
        prev.x = table[i-1].x; prev.y = table[i-1].y; prev.z = field_one(); prev.infinity = 0;
        JacobianPoint sum = jacobian_add_mixed(prev, G);
        table[i] = jacobian_to_affine(sum);
    }

    JacobianPoint r = point_at_infinity();
    bool started = false;

    for (int limb = 7; limb >= 0; limb--) {
        uint w = k.limbs[limb];
        for (int nib = 7; nib >= 0; nib--) {
            uint idx = (w >> (nib * 4)) & 0xFu;
            if (started) {
                r = jacobian_double(r);
                r = jacobian_double(r);
                r = jacobian_double(r);
                r = jacobian_double(r);
            }
            if (idx != 0) {
                AffinePoint selected = affine_select(table, idx);
                if (!started) {
                    r.x = selected.x; r.y = selected.y;
                    r.z = field_one(); r.infinity = 0;
                    started = true;
                } else {
                    r = jacobian_add_mixed(r, selected);
                }
            }
        }
    }
    return r;
}

// =============================================================================
// LAYER 3: SHA-256 Streaming + HMAC + RFC 6979
// =============================================================================

struct SHA256Ctx {
    uint h[8];
    uchar buf[64];
    uint buf_len;
    uint total_len_lo;
    uint total_len_hi;
};

inline uint sha256_rotr(uint x, uint n) { return (x >> n) | (x << (32 - n)); }
inline uint sha256_ch(uint x, uint y, uint z) { return (x & y) ^ (~x & z); }
inline uint sha256_maj(uint x, uint y, uint z) { return (x & y) ^ (x & z) ^ (y & z); }
inline uint sha256_bsig0(uint x) { return sha256_rotr(x,2) ^ sha256_rotr(x,13) ^ sha256_rotr(x,22); }
inline uint sha256_bsig1(uint x) { return sha256_rotr(x,6) ^ sha256_rotr(x,11) ^ sha256_rotr(x,25); }
inline uint sha256_ssig0(uint x) { return sha256_rotr(x,7) ^ sha256_rotr(x,18) ^ (x >> 3); }
inline uint sha256_ssig1(uint x) { return sha256_rotr(x,17) ^ sha256_rotr(x,19) ^ (x >> 10); }

inline void sha256_compress(thread SHA256Ctx &ctx, thread const uchar block[64]) {
    uint w[64];
    for (int i = 0; i < 16; i++)
        w[i] = (uint(block[i*4]) << 24) | (uint(block[i*4+1]) << 16)
             | (uint(block[i*4+2]) << 8) | uint(block[i*4+3]);
    for (int i = 16; i < 64; i++)
        w[i] = sha256_ssig1(w[i-2]) + w[i-7] + sha256_ssig0(w[i-15]) + w[i-16];

    uint a=ctx.h[0], b=ctx.h[1], c=ctx.h[2], d=ctx.h[3];
    uint e=ctx.h[4], f=ctx.h[5], g=ctx.h[6], h=ctx.h[7];

    for (int i = 0; i < 64; i++) {
        uint t1 = h + sha256_bsig1(e) + sha256_ch(e,f,g) + K256[i] + w[i];
        uint t2 = sha256_bsig0(a) + sha256_maj(a,b,c);
        h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }

    ctx.h[0]+=a; ctx.h[1]+=b; ctx.h[2]+=c; ctx.h[3]+=d;
    ctx.h[4]+=e; ctx.h[5]+=f; ctx.h[6]+=g; ctx.h[7]+=h;
}

inline void sha256_init(thread SHA256Ctx &ctx) {
    ctx.h[0]=0x6a09e667u; ctx.h[1]=0xbb67ae85u;
    ctx.h[2]=0x3c6ef372u; ctx.h[3]=0xa54ff53au;
    ctx.h[4]=0x510e527fu; ctx.h[5]=0x9b05688cu;
    ctx.h[6]=0x1f83d9abu; ctx.h[7]=0x5be0cd19u;
    ctx.buf_len = 0; ctx.total_len_lo = 0; ctx.total_len_hi = 0;
}

inline void sha256_update(thread SHA256Ctx &ctx, thread const uchar* data, uint len) {
    ctx.total_len_lo += len;
    if (ctx.total_len_lo < len) ctx.total_len_hi++; // overflow
    uint i = 0;
    if (ctx.buf_len > 0) {
        while (ctx.buf_len < 64 && i < len) ctx.buf[ctx.buf_len++] = data[i++];
        if (ctx.buf_len == 64) { sha256_compress(ctx, ctx.buf); ctx.buf_len = 0; }
    }
    while (i + 64 <= len) { sha256_compress(ctx, data + i); i += 64; }
    while (i < len) ctx.buf[ctx.buf_len++] = data[i++];
}

inline void sha256_final(thread SHA256Ctx &ctx, thread uchar out[32]) {
    ulong bits = (ulong(ctx.total_len_hi) << 32) | ulong(ctx.total_len_lo);
    bits *= 8;
    uchar pad = 0x80;
    sha256_update(ctx, &pad, 1);
    uchar zero = 0;
    while (ctx.buf_len != 56) sha256_update(ctx, &zero, 1);
    uchar len_bytes[8];
    for (int i = 0; i < 8; i++) len_bytes[i] = uchar(bits >> (56 - i*8));
    sha256_update(ctx, len_bytes, 8);

    for (int i = 0; i < 8; i++) {
        out[i*4+0] = uchar(ctx.h[i] >> 24);
        out[i*4+1] = uchar(ctx.h[i] >> 16);
        out[i*4+2] = uchar(ctx.h[i] >> 8);
        out[i*4+3] = uchar(ctx.h[i]);
    }
}

inline void hmac_sha256(thread const uchar* key, uint key_len,
                         thread const uchar* msg, uint msg_len,
                         thread uchar out[32]) {
    uchar k_pad[64];
    uchar key_hash[32];
    if (key_len > 64) {
        SHA256Ctx kctx; sha256_init(kctx);
        sha256_update(kctx, key, key_len);
        sha256_final(kctx, key_hash);
        key = key_hash; key_len = 32;
    }
    for (uint i = 0; i < 64; i++) k_pad[i] = (i < key_len ? key[i] : 0) ^ 0x36;
    SHA256Ctx ictx; sha256_init(ictx);
    sha256_update(ictx, k_pad, 64);
    sha256_update(ictx, msg, msg_len);
    uchar inner[32];
    sha256_final(ictx, inner);

    for (uint i = 0; i < 64; i++) k_pad[i] = (i < key_len ? key[i] : 0) ^ 0x5c;
    SHA256Ctx octx; sha256_init(octx);
    sha256_update(octx, k_pad, 64);
    sha256_update(octx, inner, 32);
    sha256_final(octx, out);
}

inline void rfc6979_nonce(thread const Scalar256 &priv, thread const uchar msg_hash[32],
                           thread Scalar256 &k_out) {
    uchar priv_bytes[32];
    scalar_to_bytes(priv, priv_bytes);

    uchar V[32], K_[32];
    for (int i = 0; i < 32; i++) { V[i] = 0x01; K_[i] = 0x00; }

    uchar hmac_input[97];
    for (int i = 0; i < 32; i++) hmac_input[i] = V[i];
    hmac_input[32] = 0x00;
    for (int i = 0; i < 32; i++) hmac_input[33+i] = priv_bytes[i];
    for (int i = 0; i < 32; i++) hmac_input[65+i] = msg_hash[i];
    hmac_sha256(K_, 32, hmac_input, 97, K_);
    hmac_sha256(K_, 32, V, 32, V);

    for (int i = 0; i < 32; i++) hmac_input[i] = V[i];
    hmac_input[32] = 0x01;
    hmac_sha256(K_, 32, hmac_input, 97, K_);
    hmac_sha256(K_, 32, V, 32, V);

    for (int attempt = 0; attempt < 100; attempt++) {
        hmac_sha256(K_, 32, V, 32, V);
        k_out = scalar_from_bytes(V);
        if (!scalar256_is_zero(k_out)) {
            Scalar256 order;
            for (int i = 0; i < 8; i++) order.limbs[i] = SECP256K1_N[i];
            if (!scalar256_ge(k_out, order)) return;
        }
        uchar retry_input[33];
        for (int i = 0; i < 32; i++) retry_input[i] = V[i];
        retry_input[32] = 0x00;
        hmac_sha256(K_, 32, retry_input, 33, K_);
        hmac_sha256(K_, 32, V, 32, V);
    }
}

// =============================================================================
// LAYER 4: ECDSA Sign / Verify
// =============================================================================

struct ECDSASignature {
    Scalar256 r;
    Scalar256 s;
};

#ifndef SECP256K1_METAL_SCAN_ONLY
inline bool ecdsa_sign(thread const uchar msg_hash[32], thread const Scalar256 &priv,
                        thread ECDSASignature &sig) {
    if (scalar256_is_zero(priv)) return false;
    return ct_ecdsa_sign_metal(msg_hash, priv, sig.r, sig.s);
}
#endif // !SECP256K1_METAL_SCAN_ONLY

// x(R) mod n == r for a non-infinity Jacobian R = (X, Y, Z), without inverting
// Z. x = X/Z^2 is in [0, p) and p < 2n, so x mod n == r iff x == r, or
// x == r + n and r + n < p (i.e. r < p - n). Each candidate c (< p) is tested
// projectively as X == c*Z^2 (mod p), compared as canonical bytes. r must be
// in [1, n); ecdsa_verify checks that first. Same verdict as the affine check
// (CUDA / OpenCL ecdsa_jacobian_x_eq_r_var). Variable time; public data only.
inline bool ecdsa_jacobian_x_eq_r_var(thread const JacobianPoint &R,
                                      thread const Scalar256 &r) {
    // p - n = 0x14551231950B75FC4402DA1722FC9BAEE, 8 x 32-bit LE limbs.
    const uint P_MINUS_N[8] = {
        0x2FC9BAEEu, 0x402DA172u, 0x50B75FC4u, 0x45512319u,
        0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u
    };

    FieldElement zz = field_sqr(R.z);
    uchar x_bytes[32];
    field_to_bytes(R.x, x_bytes);                // canonical X mod p

    FieldElement cand;                           // candidate x: r, then r + n
    for (int i = 0; i < 8; i++) cand.limbs[i] = r.limbs[i];
    for (int pass = 0; pass < 2; pass++) {
        // cand < p in both passes, so it is a canonical field element.
        FieldElement czz = field_mul(cand, zz);
        uchar czz_bytes[32];
        field_to_bytes(czz, czz_bytes);
        bool eq = true;
        for (int i = 0; i < 32; i++) eq = eq && (czz_bytes[i] == x_bytes[i]);
        if (eq) return true;
        if (pass == 1) break;

        // x == r + n is only possible when r < p - n.
        bool lt = false;
        for (int i = 7; i >= 0; i--) {
            if (r.limbs[i] != P_MINUS_N[i]) { lt = r.limbs[i] < P_MINUS_N[i]; break; }
        }
        if (!lt) return false;
        // cand = r + n; r < p - n, so r + n < p < 2^256 (no carry out).
        ulong carry = 0;
        for (int i = 0; i < 8; i++) {
            ulong s = ulong(r.limbs[i]) + ulong(SECP256K1_N[i]) + carry;
            cand.limbs[i] = uint(s);
            carry = s >> 32;
        }
    }
    return false;
}

// All inputs (signature, public key, message hash) are public: the
// inversions here use the variable-time SafeGCD (CT-VERIFY).
inline bool ecdsa_verify(thread const uchar msg_hash[32], thread const JacobianPoint &pubkey,
                          thread const ECDSASignature &sig) {
    if (scalar256_is_zero(sig.r) || scalar256_is_zero(sig.s)) return false;

    // Reject out-of-range compact scalars (r >= n or s >= n) so every Metal
    // verify route matches the strict compact-parse contract of CUDA/OpenCL
    // (batch_compressed + lbtc collect previously reduced s+n mod n here).
    Scalar256 order_n;
    for (int i = 0; i < 8; i++) order_n.limbs[i] = SECP256K1_N[i];
    if (scalar256_ge(sig.r, order_n) || scalar256_ge(sig.s, order_n)) return false;

    Scalar256 z = scalar_from_bytes(msg_hash);
    Scalar256 s_inv = scalar_inv_var(sig.s);
    Scalar256 u1 = scalar_mul_mod_n(z, s_inv);
    Scalar256 u2 = scalar_mul_mod_n(sig.r, s_inv);

    AffinePoint G = generator_affine();
    JacobianPoint u1G = scalar_mul_glv(G, u1);

    // Z == 1 (parsed keys, every in-tree caller) skips the inversion.
    AffinePoint pub_aff = jacobian_to_affine_var(pubkey);
    JacobianPoint u2Q = scalar_mul_glv(pub_aff, u2);

    JacobianPoint R = jacobian_add(u1G, u2Q);
    if (R.infinity != 0) return false;

    // x(R) mod n == r, checked projectively: no inversion of R.z.
    return ecdsa_jacobian_x_eq_r_var(R, sig.r);
}

// =============================================================================
// LAYER 5a: Tagged Hash + Schnorr BIP-340
// =============================================================================

inline void tagged_hash(thread const uchar* tag, uint tag_len,
                         thread const uchar* data, uint data_len,
                         thread uchar out[32]) {
    uchar tag_hash[32];
    SHA256Ctx ctx; sha256_init(ctx);
    sha256_update(ctx, tag, tag_len);
    sha256_final(ctx, tag_hash);

    sha256_init(ctx);
    sha256_update(ctx, tag_hash, 32);
    sha256_update(ctx, tag_hash, 32);
    sha256_update(ctx, data, data_len);
    sha256_final(ctx, out);
}

// BIP-340 tagged hash midstate precomputation.
// SHA256(tag||tag) for each BIP-340 tag is exactly 64 bytes (one block).
// These midstates are the SHA-256 internal state after compressing that block,
// saving 2 compressions per tagged_hash call.
constant uint BIP340_MIDSTATES[3][8] = {
    // "BIP0340/aux"
    {0x24dd3219U, 0x4eba7e70U, 0xca0fabb9U, 0x0fa3166dU,
     0x3afbe4b1U, 0x4c44df97U, 0x4aac2739U, 0x249e850aU},
    // "BIP0340/nonce"
    {0x46615b35U, 0xf4bfbff7U, 0x9f8dc671U, 0x83627ab3U,
     0x60217180U, 0x57358661U, 0x21a29e54U, 0x68b07b4cU},
    // "BIP0340/challenge"
    {0x9cecba11U, 0x23925381U, 0x11679112U, 0xd1627e0fU,
     0x97c87550U, 0x003cc765U, 0x90f61164U, 0x33e9b66aU},
};

inline void tagged_hash_fast(int tag_idx,
                              thread const uchar* data, uint data_len,
                              thread uchar out[32]) {
    SHA256Ctx ctx;
    for (int i = 0; i < 8; i++) ctx.h[i] = BIP340_MIDSTATES[tag_idx][i];
    ctx.buf_len = 0;
    ctx.total_len_lo = 64;
    ctx.total_len_hi = 0;
    sha256_update(ctx, data, data_len);
    sha256_final(ctx, out);
}

inline bool lift_x(thread const uchar x_bytes[32], thread JacobianPoint &p) {
    FieldElement x;
    for (int i = 0; i < 8; i++) {
        int base = (7 - i) * 4;
        x.limbs[i] = (uint(x_bytes[base]) << 24) | (uint(x_bytes[base+1]) << 16)
                    | (uint(x_bytes[base+2]) << 8) | uint(x_bytes[base+3]);
    }

    FieldElement x2 = field_sqr(x);
    FieldElement x3 = field_mul(x2, x);
    FieldElement seven = field_zero(); seven.limbs[0] = 7;
    FieldElement y2 = field_add(x3, seven);
    FieldElement y = field_sqrt(y2);

    // Verify: y^2 == y2 (compare via normalized bytes to handle unreduced limbs)
    FieldElement y_check = field_sqr(y);
    uchar yc_bytes[32], y2_bytes[32];
    field_to_bytes(y_check, yc_bytes);
    field_to_bytes(y2, y2_bytes);
    bool valid = true;
    for (int i = 0; i < 32; i++)
        if (yc_bytes[i] != y2_bytes[i]) valid = false;
    if (!valid) return false;

    // Ensure even Y
    uchar y_bytes[32];
    field_to_bytes(y, y_bytes);
    if (y_bytes[31] & 1) y = field_negate(y);

    p.x = x; p.y = y; p.z = field_one(); p.infinity = 0;
    return true;
}

// Overload for device address space pointers (kernel buffers)
inline bool lift_x(device const uchar* x_bytes_dev, thread JacobianPoint &p) {
    uchar local_bytes[32];
    for (int i = 0; i < 32; i++) local_bytes[i] = x_bytes_dev[i];
    return lift_x(local_bytes, p);
}

struct SchnorrSignature {
    uchar r[32];
    Scalar256 s;
};

#ifndef SECP256K1_METAL_SCAN_ONLY
inline bool schnorr_sign(thread const Scalar256 &priv, thread const uchar msg[32],
                          thread const uchar aux_rand[32], thread SchnorrSignature &sig) {
    if (scalar256_is_zero(priv)) return false;
    uchar sig_bytes[64];
    if (!ct_schnorr_sign_metal(priv, msg, aux_rand, sig_bytes)) return false;
    for (int i = 0; i < 32; ++i) sig.r[i] = sig_bytes[i];
    sig.s = scalar_from_bytes(sig_bytes + 32);
    return true;
}
#endif // !SECP256K1_METAL_SCAN_ONLY

inline bool schnorr_verify(thread const uchar pubkey_x[32], thread const uchar msg[32],
                             thread const SchnorrSignature &sig) {
    if (scalar256_is_zero(sig.s)) return false;

    JacobianPoint P;
    if (!lift_x(pubkey_x, P)) return false;

    uchar challenge_input[96];
    for (int i = 0; i < 32; i++) challenge_input[i] = sig.r[i];
    for (int i = 0; i < 32; i++) challenge_input[32+i] = pubkey_x[i];
    for (int i = 0; i < 32; i++) challenge_input[64+i] = msg[i];

    uchar e_hash[32];
    tagged_hash_fast(2, challenge_input, 96, e_hash);
    Scalar256 e = scalar_from_bytes(e_hash);

    AffinePoint G = generator_affine();
    JacobianPoint sG = scalar_mul_glv(G, sig.s);

    // P comes from lift_x (Z == 1): no inversion, x and y are canonicalized.
    AffinePoint p_aff = jacobian_to_affine_var(P);
    JacobianPoint eP = scalar_mul_glv(p_aff, e);

    // Negate eP
    eP.y = field_negate(eP.y);

    JacobianPoint Rpt = jacobian_add(sG, eP);
    if (Rpt.infinity != 0) return false;

    // R = s*G - e*P from the signature, the x-only key and the message: public.
    AffinePoint Rpt_aff = jacobian_to_affine_var(Rpt);
    uchar ry_bytes[32];
    field_to_bytes(Rpt_aff.y, ry_bytes);
    if (ry_bytes[31] & 1) return false;

    uchar rx_bytes[32];
    field_to_bytes(Rpt_aff.x, rx_bytes);
    for (int i = 0; i < 32; i++)
        if (rx_bytes[i] != sig.r[i]) return false;

    return true;
}

// =============================================================================
// LAYER 5b: ECDH
// =============================================================================

// P1-SEC-001 FIX: constant-time scalar multiplication for ECDH on a variable
// base point (AffinePoint input).  The GLV/wNAF path (scalar_mul_glv) is
// variable-time and MUST NOT be used when the scalar is a private key.
// Bit-by-bit double-and-add with constant-time cmov (no data-dependent branches
// on the scalar value).  Metal uses 8×32-bit limbs (limbs[0] = LSW).
inline JacobianPoint ct_ecdh_scalar_mul_metal(thread const AffinePoint &pk,
                                               thread const Scalar256 &sk)
{
    // Lift affine peer pubkey to Jacobian (Z=1).
    JacobianPoint P;
    P.x = pk.x; P.y = pk.y; P.z = field_one(); P.infinity = 0;

    JacobianPoint R = point_at_infinity();

    for (int i = 255; i >= 0; --i) {
        R = jacobian_double(R);
        JacobianPoint T = jacobian_add(R, P);

        // CT select: pick T if bit i of sk is 1, keep R otherwise.
        int word = i >> 5;          // which 32-bit limb (0 = LSW)
        int off  = i & 31;
        uint bit = (sk.limbs[word] >> off) & 1u;
        uint mask = -(uint)bit;     // 0xFFFFFFFF if bit=1, 0x00000000 if bit=0
        for (int j = 0; j < 8; ++j) {
            R.x.limbs[j] ^= mask & (R.x.limbs[j] ^ T.x.limbs[j]);
            R.y.limbs[j] ^= mask & (R.y.limbs[j] ^ T.y.limbs[j]);
            R.z.limbs[j] ^= mask & (R.z.limbs[j] ^ T.z.limbs[j]);
        }
        R.infinity = (R.infinity & ~mask) | (T.infinity & mask);
    }
    return R;
}

inline bool ecdh_compute_raw(thread const Scalar256 &priv, thread const AffinePoint &peer,
                              thread uchar out[32]) {
    JacobianPoint shared = ct_ecdh_scalar_mul_metal(peer, priv);  // P1-SEC-001: CT path
    if (shared.infinity != 0) return false;
    AffinePoint shared_aff = jacobian_to_affine(shared);
    field_to_bytes(shared_aff.x, out);
    return true;
}

inline bool ecdh_compute_xonly(thread const Scalar256 &priv, thread const AffinePoint &peer,
                                thread uchar out[32]) {
    uchar x_bytes[32];
    if (!ecdh_compute_raw(priv, peer, x_bytes)) return false;
    SHA256Ctx ctx; sha256_init(ctx);
    sha256_update(ctx, x_bytes, 32);
    sha256_final(ctx, out);
    return true;
}

inline bool ecdh_compute(thread const Scalar256 &priv, thread const AffinePoint &peer,
                          thread uchar out[32]) {
    // C8 FIX: compute both x and y affine coordinates so we can derive the
    // correct compressed-point prefix (0x02 even / 0x03 odd).
    // ecdh_compute_raw only returns x — do the full affine conversion here.
    // P1-SEC-001 FIX: use CT path — private key is secret, VT wNAF is banned here.
    JacobianPoint shared = ct_ecdh_scalar_mul_metal(peer, priv);  // P1-SEC-001: CT path
    if (shared.infinity != 0) return false;

    FieldElement z_inv  = field_inv(shared.z);
    FieldElement z_inv2 = field_sqr(z_inv);
    FieldElement z_inv3 = field_mul(z_inv, z_inv2);
    AffinePoint aff;
    aff.x        = field_mul(shared.x, z_inv2);
    aff.y        = field_mul(shared.y, z_inv3);

    uchar x_bytes[32];
    field_to_bytes(aff.x, x_bytes);
    uchar y_bytes[32];
    field_to_bytes(aff.y, y_bytes);

    // Prefix encodes Y parity: 0x02 = even, 0x03 = odd
    uchar prefix = (y_bytes[31] & 1u) ? 0x03u : 0x02u;

    SHA256Ctx ctx; sha256_init(ctx);
    sha256_update(ctx, &prefix, 1);
    sha256_update(ctx, x_bytes, 32);
    sha256_final(ctx, out);
    return true;
}

// =============================================================================
// LAYER 5c: Key Recovery
// =============================================================================

struct RecoverableSignature {
    ECDSASignature sig;
    int recid;
};

inline bool lift_x_field(thread const FieldElement &x_fe, int parity, thread JacobianPoint &p) {
    FieldElement x2 = field_sqr(x_fe);
    FieldElement x3 = field_mul(x2, x_fe);
    FieldElement seven = field_zero(); seven.limbs[0] = 7;
    FieldElement y2 = field_add(x3, seven);
    FieldElement y = field_sqrt(y2);

    // Verify: y^2 == y2 (compare via normalized bytes to handle unreduced limbs)
    FieldElement y_check = field_sqr(y);
    uchar yc_bytes2[32], y2_bytes2[32];
    field_to_bytes(y_check, yc_bytes2);
    field_to_bytes(y2, y2_bytes2);
    bool valid = true;
    for (int i = 0; i < 32; i++)
        if (yc_bytes2[i] != y2_bytes2[i]) valid = false;
    if (!valid) return false;

    uchar y_bytes[32];
    field_to_bytes(y, y_bytes);
    bool y_is_odd = (y_bytes[31] & 1) != 0;
    if ((parity != 0) != y_is_odd) y = field_negate(y);

    p.x = x_fe; p.y = y; p.z = field_one(); p.infinity = 0;
    return true;
}

#ifndef SECP256K1_METAL_SCAN_ONLY
inline bool ecdsa_sign_recoverable(thread const uchar msg_hash[32], thread const Scalar256 &priv,
                                     thread RecoverableSignature &rsig) {
    if (scalar256_is_zero(priv)) return false;
    return ct_ecdsa_sign_recoverable_metal(msg_hash, priv, rsig.sig.r, rsig.sig.s, rsig.recid);
}
#endif // !SECP256K1_METAL_SCAN_ONLY

inline bool ecdsa_recover(thread const uchar msg_hash[32], thread const ECDSASignature &sig,
                            int recid, thread JacobianPoint &Q) {
    if (recid < 0 || recid > 3) return false;
    if (scalar256_is_zero(sig.r) || scalar256_is_zero(sig.s)) return false;

    // Reconstruct R.x as FieldElement
    uchar r_bytes[32];
    scalar_to_bytes(sig.r, r_bytes);
    FieldElement rx_fe;
    for (int i = 0; i < 8; i++) {
        int base = (7 - i) * 4;
        rx_fe.limbs[i] = (uint(r_bytes[base]) << 24) | (uint(r_bytes[base+1]) << 16)
                        | (uint(r_bytes[base+2]) << 8) | uint(r_bytes[base+3]);
    }

    if (recid & 2) {
        // Add n to rx_fe
        FieldElement n_fe;
        for (int i = 0; i < 8; i++) n_fe.limbs[i] = SECP256K1_N[i];
        rx_fe = field_add(rx_fe, n_fe);
    }

    JacobianPoint Rpt;
    if (!lift_x_field(rx_fe, recid & 1, Rpt)) return false;

    // Q = r^-1 * (s*R - z*G) = u1*G + u2*R with u1 = -z*r^-1, u2 = s*r^-1:
    // one dual multiplication and one inversion of r, as in verification.
    // Every input (r, s, recid, the message hash) is public.
    Scalar256 z = scalar_from_bytes(msg_hash);
    Scalar256 r_inv = scalar_inv_var(sig.r);
    Scalar256 z_r_inv = scalar_mul_mod_n(z, r_inv);
    Scalar256 u1 = scalar_negate(z_r_inv);
    Scalar256 u2 = scalar_mul_mod_n(sig.s, r_inv);

    // Rpt has Z == 1, so this costs no inversion; it only canonicalizes x, y.
    AffinePoint r_aff = jacobian_to_affine_var(Rpt);
    AffinePoint G = generator_affine();
    Q = dual_scalar_mul_glv(G, u1, r_aff, u2);

    if (Q.infinity != 0) return false;
    return true;
}

// =============================================================================
// LAYER 5d: MSM (Multi-Scalar Multiplication)
// =============================================================================

inline uint scalar_get_window(thread const Scalar256 &s, int window_idx, int c) {
    int bit_offset = window_idx * c;
    int limb_idx = bit_offset / 32;
    int bit_idx = bit_offset % 32;
    if (limb_idx >= 8) return 0;

    uint val = (s.limbs[limb_idx] >> bit_idx) & ((1u << c) - 1);
    int bits_from_first = 32 - bit_idx;
    if (bits_from_first < c && limb_idx + 1 < 8) {
        int remaining = c - bits_from_first;
        val |= (s.limbs[limb_idx+1] & ((1u << remaining) - 1)) << bits_from_first;
    }
    return val;
}

inline JacobianPoint msm_naive(thread const Scalar256* scalars, thread const AffinePoint* points,
                                int n) {
    JacobianPoint result = point_at_infinity();
    for (int i = 0; i < n; i++) {
        if (scalar256_is_zero(scalars[i])) continue;
        JacobianPoint tmp = scalar_mul_glv(points[i], scalars[i]);
        result = jacobian_add(result, tmp);
    }
    return result;
}

inline JacobianPoint msm_pippenger(thread const Scalar256* scalars, thread const AffinePoint* points,
                                     int n, thread JacobianPoint* buckets, int c) {
    int num_buckets = 1 << c;
    int num_windows = (256 + c - 1) / c;

    JacobianPoint result = point_at_infinity();

    for (int w = num_windows - 1; w >= 0; w--) {
        if (result.infinity == 0) {
            for (int d = 0; d < c; d++)
                result = jacobian_double(result);
        }

        for (int b = 0; b < num_buckets; b++)
            buckets[b] = point_at_infinity();

        for (int i = 0; i < n; i++) {
            uint digit = scalar_get_window(scalars[i], w, c);
            if (digit == 0) continue;
            JacobianPoint jp;
            jp.x = points[i].x; jp.y = points[i].y;
            jp.z = field_one(); jp.infinity = 0;
            buckets[digit] = jacobian_add(buckets[digit], jp);
        }

        JacobianPoint running_sum = point_at_infinity();
        JacobianPoint partial_sum = point_at_infinity();

        for (int b = num_buckets - 1; b >= 1; b--) {
            running_sum = jacobian_add(running_sum, buckets[b]);
            partial_sum = jacobian_add(partial_sum, running_sum);
        }

        result = jacobian_add(result, partial_sum);
    }
    return result;
}

// =============================================================================
// Adapter overloads for batch kernel calling conventions
// =============================================================================

// ecdsa_sign: separated Scalar256 r/s outputs
#ifndef SECP256K1_METAL_SCAN_ONLY
inline bool ecdsa_sign(thread const Scalar256 &msg_scalar, thread const Scalar256 &priv,
                        thread Scalar256 &r_out, thread Scalar256 &s_out) {
    uchar msg_hash[32];
    scalar_to_bytes(msg_scalar, msg_hash);
    ECDSASignature sig;
    if (!ecdsa_sign(msg_hash, priv, sig)) return false;
    r_out = sig.r;
    s_out = sig.s;
    return true;
}
#endif // !SECP256K1_METAL_SCAN_ONLY

// ecdsa_verify: AffinePoint pubkey + separated Scalar256 r/s
inline bool ecdsa_verify(thread const Scalar256 &msg_scalar, thread const AffinePoint &pub,
                          thread const Scalar256 &r, thread const Scalar256 &s) {
    uchar msg_hash[32];
    scalar_to_bytes(msg_scalar, msg_hash);
    JacobianPoint pub_jac;
    pub_jac.x = pub.x; pub_jac.y = pub.y; pub_jac.z = field_one(); pub_jac.infinity = 0;
    ECDSASignature sig;
    sig.r = r; sig.s = s;
    return ecdsa_verify(msg_hash, pub_jac, sig);
}

// schnorr_sign: Scalar256 msg + priv -> separated Scalar256 r/s
#ifndef SECP256K1_METAL_SCAN_ONLY
inline bool schnorr_sign(thread const Scalar256 &msg_scalar, thread const Scalar256 &priv,
                          thread Scalar256 &sig_rx, thread Scalar256 &sig_s) {
    uchar msg_hash[32], aux[32];
    scalar_to_bytes(msg_scalar, msg_hash);
    // SECURITY FIX (CRITICAL-1): do NOT use private key as aux_rand.
    // Zero aux for deterministic nonce derivation without leaking key material.
    for (int i = 0; i < 32; i++) aux[i] = 0;
    SchnorrSignature sig;
    if (!schnorr_sign(priv, msg_hash, aux, sig)) return false;
    sig_rx = scalar_from_bytes(sig.r);
    sig_s = sig.s;
    return true;
}
#endif // !SECP256K1_METAL_SCAN_ONLY

// schnorr_verify: Scalar msg + FieldElement pubkey_x + separated r/s
inline bool schnorr_verify(thread const Scalar256 &msg_scalar, thread const FieldElement &pubkey_x,
                            thread const Scalar256 &sig_rx, thread const Scalar256 &sig_s) {
    uchar msg_hash[32], pk_bytes[32];
    scalar_to_bytes(msg_scalar, msg_hash);
    field_to_bytes(pubkey_x, pk_bytes);
    SchnorrSignature sig;
    uchar rx_bytes[32];
    scalar_to_bytes(sig_rx, rx_bytes);
    for (int i = 0; i < 32; i++) sig.r[i] = rx_bytes[i];
    sig.s = sig_s;
    return schnorr_verify(pk_bytes, msg_hash, sig);
}

// ecdh_shared_secret_xonly: returns raw x coordinate as FieldElement
// P1-SEC-001 FIX: use CT path — private key is secret, VT wNAF is banned here.
inline FieldElement ecdh_shared_secret_xonly(thread const Scalar256 &priv,
                                              thread const AffinePoint &peer) {
    JacobianPoint shared = ct_ecdh_scalar_mul_metal(peer, priv);  // P1-SEC-001: CT path
    AffinePoint shared_aff = jacobian_to_affine(shared);
    return shared_aff.x;
}

// ecdsa_recover: separated Scalar256 r/s + recid -> AffinePoint output
inline bool ecdsa_recover(thread const Scalar256 &msg_scalar, thread const Scalar256 &r,
                           thread const Scalar256 &s, uint recid,
                           thread AffinePoint &recovered) {
    uchar msg_hash[32];
    scalar_to_bytes(msg_scalar, msg_hash);
    ECDSASignature sig;
    sig.r = r; sig.s = s;
    JacobianPoint Q;
    if (!ecdsa_recover(msg_hash, sig, (int)recid, Q)) return false;
    // Q is built from r, s, recid and the message hash only: public.
    recovered = jacobian_to_affine_var(Q);
    return true;
}

// =============================================================================
// Metal Compute Kernels -- Extended Operations
// =============================================================================

#ifndef SECP256K1_METAL_SCAN_ONLY
kernel void ecdsa_sign_kernel(
    device const uchar* msg_hashes       [[buffer(0)]],
    device const Scalar256* private_keys  [[buffer(1)]],
    device ECDSASignature* signatures     [[buffer(2)]],
    device int* success_flags             [[buffer(3)]],
    constant uint& count                  [[buffer(4)]],
    uint gid                              [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uchar msg[32];
    for (int i = 0; i < 32; i++) msg[i] = msg_hashes[gid * 32 + i];
    Scalar256 priv = private_keys[gid];
    ECDSASignature sig;
    // GPU guardrail 9: a failed slot is flagged 0 and its output is all zero
    // (ecdsa_sign returns before writing sig for d == 0).
    bool const ok = ecdsa_sign(msg, priv, sig);
    if (!ok) {
        for (int i = 0; i < 8; i++) { sig.r.limbs[i] = 0u; sig.s.limbs[i] = 0u; }
    }
    success_flags[gid] = ok ? 1 : 0;
    signatures[gid] = sig;
    for (int i = 0; i < 8; i++) priv.limbs[i] = 0u;
}
#endif // !SECP256K1_METAL_SCAN_ONLY

kernel void ecdsa_verify_kernel(
    device const uchar* msg_hashes          [[buffer(0)]],
    device const JacobianPoint* pubkeys     [[buffer(1)]],
    device const ECDSASignature* signatures [[buffer(2)]],
    device int* results                     [[buffer(3)]],
    constant uint& count                    [[buffer(4)]],
    uint gid                                [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uchar msg[32];
    for (int i = 0; i < 32; i++) msg[i] = msg_hashes[gid * 32 + i];
    JacobianPoint pub = pubkeys[gid];
    ECDSASignature sig = signatures[gid];
    results[gid] = ecdsa_verify(msg, pub, sig) ? 1 : 0;
}

#ifndef SECP256K1_METAL_SCAN_ONLY
kernel void schnorr_sign_kernel(
    device const uchar* messages        [[buffer(0)]],
    device const Scalar256* private_keys [[buffer(1)]],
    device const uchar* aux_rands       [[buffer(2)]],
    device SchnorrSignature* signatures [[buffer(3)]],
    device int* success_flags           [[buffer(4)]],
    constant uint& count                [[buffer(5)]],
    uint gid                            [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uchar msg[32], aux[32];
    for (int i = 0; i < 32; i++) { msg[i] = messages[gid*32+i]; aux[i] = aux_rands[gid*32+i]; }
    Scalar256 priv = private_keys[gid];
    SchnorrSignature sig;
    // GPU guardrail 9: a failed slot is flagged 0 and its output is all zero
    // (schnorr_sign returns before writing sig on failure).
    bool const ok = schnorr_sign(priv, msg, aux, sig);
    if (!ok) {
        for (int i = 0; i < 32; i++) sig.r[i] = 0;
        for (int i = 0; i < 8; i++) sig.s.limbs[i] = 0u;
    }
    success_flags[gid] = ok ? 1 : 0;
    signatures[gid] = sig;
    for (int i = 0; i < 8; i++) priv.limbs[i] = 0u;
}
#endif // !SECP256K1_METAL_SCAN_ONLY

kernel void schnorr_verify_kernel(
    device const uchar* pubkeys_x        [[buffer(0)]],
    device const uchar* messages         [[buffer(1)]],
    device const SchnorrSignature* sigs  [[buffer(2)]],
    device int* results                  [[buffer(3)]],
    constant uint& count                 [[buffer(4)]],
    uint gid                             [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    uchar pk[32], msg[32];
    for (int i = 0; i < 32; i++) { pk[i] = pubkeys_x[gid*32+i]; msg[i] = messages[gid*32+i]; }
    SchnorrSignature sig = sigs[gid];
    results[gid] = schnorr_verify(pk, msg, sig) ? 1 : 0;
}

kernel void generator_mul_windowed_kernel(
    device const Scalar256* scalars [[buffer(0)]],
    device JacobianPoint* results   [[buffer(1)]],
    constant uint& count            [[buffer(2)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    Scalar256 k = scalars[gid];
    results[gid] = scalar_mul_generator_windowed(k);
}
