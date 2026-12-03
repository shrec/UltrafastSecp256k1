// =============================================================================
// UltrafastSecp256k1 Metal — GPU Compute Kernels (Accelerated)
// =============================================================================
// Metal compute shaders for secp256k1 batch operations on Apple Silicon.
//
// ACCELERATION TECHNIQUES:
//   - Comba product scanning in field_mul/field_sqr (see secp256k1_field.h)
//   - 4-bit windowed scalar_mul (see secp256k1_point.h)
//   - Proper O(1) per-thread offset via scalar multiplication
//   - Chunked batch inverse — one threadgroup per chunk
//
// Kernels:
//   1.  scalar_mul_batch       — Batch scalar multiplication
//   2.  generator_mul_batch    — Batch G×k multiplication
//   3.  field_mul_bench        — Field multiplication benchmark
//   4.  field_sqr_bench        — Field squaring benchmark
//   4b. field_add_bench        — Field addition benchmark
//   4c. field_sub_bench        — Field subtraction benchmark
//   4d. field_inv_bench        — Field inversion benchmark
//   5.  batch_inverse          — Chunked Montgomery batch inverse
//   6.  point_add_kernel       — Point addition (testing)
//   7.  point_double_kernel    — Point doubling (testing)
// =============================================================================

#include <metal_stdlib>
#include "secp256k1_field.h"
#include "secp256k1_point.h"
#include "secp256k1_extended.h"
#include "secp256k1_hash160.h"
#include "secp256k1_zk.h"
#include "secp256k1_bip324.h"
#include "secp256k1_ct_ops.h"
#include "secp256k1_ct_field.h"
#include "secp256k1_ct_scalar.h"
#include "secp256k1_ct_point.h"
#include "secp256k1_ct_sign.h"

using namespace metal;

// ── Forward declarations (used by compressed-pubkey kernels before definitions)

inline bool lbtc_be32_lt_field_p(device const uchar* x);
inline bool lbtc_point_from_compressed(device const uchar* pub,
                                       thread JacobianPoint &p);

// =============================================================================
// Kernel 1: Batch Scalar Multiplication — P × k for N points
// =============================================================================

kernel void scalar_mul_batch(
    device const AffinePoint *bases    [[buffer(0)]],
    device const Scalar256 *scalars    [[buffer(1)]],
    device AffinePoint *results        [[buffer(2)]],
    constant uint &count               [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    AffinePoint base = bases[tid];
    Scalar256 k = scalars[tid];

    JacobianPoint jac = scalar_mul_glv(base, k);
    results[tid] = jacobian_to_affine(jac);
}

// scalar_mul_batch_compressed — GPU-side pubkey decompression + scalar mul
kernel void scalar_mul_batch_compressed(
    device const uchar *pubkeys33      [[buffer(0)]],
    device const Scalar256 *scalars    [[buffer(1)]],
    device AffinePoint *results        [[buffer(2)]],
    constant uint &count               [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    // Decompress pubkey on GPU (33-byte SEC1 → JacobianPoint)
    JacobianPoint pub;
    if (!lbtc_point_from_compressed(pubkeys33 + tid * 33, pub)) {
        AffinePoint zero = {};
        results[tid] = zero;
        return;
    }

    // Convert Jacobian (z=1 after decompress) → AffinePoint
    AffinePoint base;
    base.x = pub.x;
    base.y = pub.y;

    Scalar256 k = scalars[tid];
    JacobianPoint jac = scalar_mul_glv(base, k);
    results[tid] = jacobian_to_affine(jac);
}

// =============================================================================
// Kernel 3: Batch Generator Multiplication — G × k for N scalars
// =============================================================================

kernel void generator_mul_batch(
    device const Scalar256 *scalars    [[buffer(0)]],
    device AffinePoint *results        [[buffer(1)]],
    constant uint &count               [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 k = scalars[tid];

    // CT generator mul: scalars may be private keys (pubkey derivation path)
    CTJacobianPoint ct_jac = ct_generator_mul_metal(k);
    FieldElement ax, ay;
    ct_jacobian_to_affine_metal(ct_jac, ax, ay);
    AffinePoint res;
    res.x = ax; res.y = ay;
    results[tid] = res;
}

// =============================================================================
// Kernel 4: Field Multiplication Benchmark
// =============================================================================

kernel void field_mul_bench(
    device const FieldElement *a_arr  [[buffer(0)]],
    device const FieldElement *b_arr  [[buffer(1)]],
    device FieldElement *r_arr        [[buffer(2)]],
    constant uint &count              [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    FieldElement a = a_arr[tid];
    FieldElement b = b_arr[tid];
    r_arr[tid] = field_mul(a, b);
}

// =============================================================================
// Kernel 5: Field Squaring Benchmark
// =============================================================================

kernel void field_sqr_bench(
    device const FieldElement *a_arr  [[buffer(0)]],
    device FieldElement *r_arr        [[buffer(1)]],
    constant uint &count              [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    FieldElement a = a_arr[tid];
    r_arr[tid] = field_sqr(a);
}

// =============================================================================
// Kernel 5b: Field Addition Benchmark
// =============================================================================

kernel void field_add_bench(
    device const FieldElement *a_arr  [[buffer(0)]],
    device const FieldElement *b_arr  [[buffer(1)]],
    device FieldElement *r_arr        [[buffer(2)]],
    constant uint &count              [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    FieldElement a = a_arr[tid];
    FieldElement b = b_arr[tid];
    r_arr[tid] = field_add(a, b);
}

// =============================================================================
// Kernel 5c: Field Subtraction Benchmark
// =============================================================================

kernel void field_sub_bench(
    device const FieldElement *a_arr  [[buffer(0)]],
    device const FieldElement *b_arr  [[buffer(1)]],
    device FieldElement *r_arr        [[buffer(2)]],
    constant uint &count              [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    FieldElement a = a_arr[tid];
    FieldElement b = b_arr[tid];
    r_arr[tid] = field_sub(a, b);
}

// =============================================================================
// Kernel 5d: Field Inversion Benchmark
// =============================================================================

kernel void field_inv_bench(
    device const FieldElement *a_arr  [[buffer(0)]],
    device FieldElement *r_arr        [[buffer(1)]],
    constant uint &count              [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    FieldElement a = a_arr[tid];
    r_arr[tid] = field_inv(a);
}

// =============================================================================
// Kernel 5e: Variable-time inverse self-check (test hook, public test data)
// =============================================================================
// For each 256-bit input a (8 x 32-bit LE limbs, reduced or not) writes 40
// words at out[tid * 40]:
//   [0..7]   field_inv_var(a)          [8..15]  field_inv(a)
//   [16..23] scalar_inv_var(a)         [24..31] scalar_inverse(a)
//   [32] outer iterations mod p        [33] outer iterations mod n
//   [34] 1 if the core capped one iteration short returns 0 (mod p)
//   [35] the same mod n
//   [36] 1 if a * field_inv_var(a) == 1 mod p, or a == 0 mod p and the
//        result is 0
//   [37] the same mod n for scalar_inv_var
//   [38] 1 if the in-place (aliased) field inversion equals [0..7]
//   [39] 0
// Read by test_inv_var in src/metal/tests/metal_extended_test.mm.

kernel void inv_var_check_kernel(
    device const FieldElement *a_arr  [[buffer(0)]],
    device uint *out                  [[buffer(1)]],
    constant uint &count              [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    FieldElement a = a_arr[tid];
    Scalar256 sa;
    for (int i = 0; i < 8; i++) sa.limbs[i] = a.limbs[i];

    FieldElement fv = field_inv_var(a);
    FieldElement ff = field_inv(a);
    Scalar256 sv = scalar_inv_var(sa);
    Scalar256 sf = scalar_inverse(sa);

    uint r8[8];
    int it_p = modinv30_var_impl(a.limbs, r8, false, MODINV30_MAX_ITERS);
    modinv30_var_impl(a.limbs, r8, false, it_p - 1);
    uint short_p = 0;
    for (int i = 0; i < 8; i++) short_p |= r8[i];
    int it_n = modinv30_var_impl(sa.limbs, r8, true, MODINV30_MAX_ITERS);
    modinv30_var_impl(sa.limbs, r8, true, it_n - 1);
    uint short_n = 0;
    for (int i = 0; i < 8; i++) short_n |= r8[i];

    // a * a^-1 == 1, or a == 0 mod M and a^-1 == 0
    FieldElement fone = field_one();
    FieldElement fprod = field_mul(a, fv);
    FieldElement a_mod_p = field_mul(a, fone);          // a reduced mod p
    bool a_zero_p = field_is_zero(a_mod_p);
    bool ok_p = a_zero_p ? field_is_zero(fv) : field_eq(fprod, fone);
    Scalar256 sone;
    for (int i = 0; i < 8; i++) sone.limbs[i] = 0;
    sone.limbs[0] = 1;
    Scalar256 sprod = scalar_mul_mod_n(sa, sv);
    Scalar256 a_mod_n = scalar_mul_mod_n(sa, sone);     // a reduced mod n
    bool a_zero_n = scalar256_is_zero(a_mod_n);
    bool ok_n = a_zero_n ? scalar256_is_zero(sv) : scalar256_eq(sprod, sone);

    FieldElement al = a;
    modinv30_var_impl(al.limbs, al.limbs, false, MODINV30_MAX_ITERS);

    const uint base = tid * 40u;
    for (int i = 0; i < 8; i++) {
        out[base + i]      = fv.limbs[i];
        out[base + 8 + i]  = ff.limbs[i];
        out[base + 16 + i] = sv.limbs[i];
        out[base + 24 + i] = sf.limbs[i];
    }
    out[base + 32] = uint(it_p);
    out[base + 33] = uint(it_n);
    out[base + 34] = (short_p == 0u) ? 1u : 0u;
    out[base + 35] = (short_n == 0u) ? 1u : 0u;
    out[base + 36] = ok_p ? 1u : 0u;
    out[base + 37] = ok_n ? 1u : 0u;
    out[base + 38] = field_eq(al, fv) ? 1u : 0u;
    out[base + 39] = 0u;
}

// =============================================================================
// Kernel 6: Chunked Batch Field Inverse
// =============================================================================
// ACCELERATION: Each threadgroup handles one chunk of the array.
// The chunk_size is passed as uniform — each threadgroup uses Montgomery's
// trick internally (1 inversion per chunk).
//
// For N elements with chunk_size C:
//   - Launch N/C threadgroups, each with 1 thread
//   - Total inversions: N/C instead of 1 (slightly more, but parallel!)
//
// With 256 chunks on Apple Silicon (256 threadgroups), this saturates the
// GPU while keeping inversion count manageable.
// =============================================================================

struct BatchInvParams {
    uint total_count;
    uint chunk_size;
};

kernel void batch_inverse(
    device FieldElement *elements     [[buffer(0)]],
    device FieldElement *scratch      [[buffer(1)]],
    constant BatchInvParams &params   [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint start = tgid * params.chunk_size;
    uint end = min(start + params.chunk_size, params.total_count);
    if (start >= end) return;
    uint count = end - start;

    // Forward pass: prefix products (copy device→thread for field_mul)
    FieldElement acc = elements[start];
    scratch[start] = acc;
    for (uint i = 1; i < count; i++) {
        FieldElement el = elements[start + i];
        acc = field_mul(acc, el);
        scratch[start + i] = acc;
    }

    // Single inversion of the chunk product
    FieldElement s_last = scratch[start + count - 1];
    FieldElement inv = field_inv(s_last);

    // Backward pass: recover individual inverses
    for (uint i = count - 1; i > 0; i--) {
        FieldElement s_prev = scratch[start + i - 1];
        FieldElement el_i = elements[start + i];
        FieldElement tmp = field_mul(inv, s_prev);
        inv = field_mul(inv, el_i);
        elements[start + i] = tmp;
    }
    elements[start] = inv;
}

// =============================================================================
// Kernel 7: Point Addition Kernel (for testing)
// =============================================================================

kernel void point_add_kernel(
    device const JacobianPoint *a_arr  [[buffer(0)]],
    device const JacobianPoint *b_arr  [[buffer(1)]],
    device JacobianPoint *r_arr        [[buffer(2)]],
    constant uint &count               [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    // Copy device→thread for address space compatibility
    JacobianPoint a_local = a_arr[tid];
    JacobianPoint b_local = b_arr[tid];
    r_arr[tid] = jacobian_add(a_local, b_local);
}

// =============================================================================
// Kernel 8: Point Doubling Kernel (for testing)
// =============================================================================

kernel void point_double_kernel(
    device const JacobianPoint *a_arr  [[buffer(0)]],
    device JacobianPoint *r_arr        [[buffer(1)]],
    constant uint &count               [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    JacobianPoint a_local = a_arr[tid];
    r_arr[tid] = jacobian_double(a_local);
}

// =============================================================================
// Kernel 9: Batch ECDSA Sign
// =============================================================================

kernel void ecdsa_sign_batch(
    device const uchar *msg_hashes     [[buffer(0)]],   // N × 32 bytes
    device const uchar *privkeys       [[buffer(1)]],   // N × 32 bytes
    device uchar *signatures           [[buffer(2)]],   // N × 64 bytes (r ∥ s)
    constant uint &count               [[buffer(3)]],
    device bool *results               [[buffer(4)]],   // N per-slot success flags (Guardrail 9)
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    // Load private key as Scalar256; load msg bytes directly for CT call
    Scalar256 sec;
    uchar msg_bytes[32];
    for (int i = 0; i < 8; i++) {
        uint idx = tid * 32 + i * 4;
        // msg bytes: big-endian from buffer
        msg_bytes[i*4 + 0] = msg_hashes[idx];
        msg_bytes[i*4 + 1] = msg_hashes[idx+1];
        msg_bytes[i*4 + 2] = msg_hashes[idx+2];
        msg_bytes[i*4 + 3] = msg_hashes[idx+3];
        sec.limbs[7 - i] = ((uint)privkeys[idx] << 24) |
                            ((uint)privkeys[idx+1] << 16) |
                            ((uint)privkeys[idx+2] << 8) |
                            ((uint)privkeys[idx+3]);
    }

    Scalar256 r_sig, s_sig;
    // GPU Guardrail 8: CT signing mandatory — variable-time ecdsa_sign() banned on secret nonces.
    // SECURITY FIX (CRITICAL-2 + HIGH-1): use CT signing path; zero output on failure (fail-closed)
    bool ok = ct_ecdsa_sign_metal(msg_bytes, sec, r_sig, s_sig);
    if (!ok) {
        for (int z = 0; z < 8; z++) { r_sig.limbs[z] = 0; s_sig.limbs[z] = 0; }
    }

    // GPU Guardrail 9: write per-slot success flag so host can distinguish
    // signing failure (output zeroed) from a legitimately zero signature.
    results[tid] = ok;

    // Write r ∥ s as big-endian
    uint out_off = tid * 64;
    for (int i = 0; i < 8; i++) {
        uint rv = r_sig.limbs[7 - i];
        signatures[out_off + i*4 + 0] = (uchar)(rv >> 24);
        signatures[out_off + i*4 + 1] = (uchar)(rv >> 16);
        signatures[out_off + i*4 + 2] = (uchar)(rv >> 8);
        signatures[out_off + i*4 + 3] = (uchar)(rv);
    }
    for (int i = 0; i < 8; i++) {
        uint sv = s_sig.limbs[7 - i];
        signatures[out_off + 32 + i*4 + 0] = (uchar)(sv >> 24);
        signatures[out_off + 32 + i*4 + 1] = (uchar)(sv >> 16);
        signatures[out_off + 32 + i*4 + 2] = (uchar)(sv >> 8);
        signatures[out_off + 32 + i*4 + 3] = (uchar)(sv);
    }
}

// =============================================================================
// Kernel 10: Batch ECDSA Verify
// =============================================================================

inline bool lbtc_be32_lt_field_p(device const uchar* x) {
    const uchar P[32] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xfe, 0xff, 0xff, 0xfc, 0x2f
    };
    for (int i = 0; i < 32; ++i) {
        if (x[i] < P[i]) return true;
        if (x[i] > P[i]) return false;
    }
    return false;
}

inline bool lbtc_point_from_compressed(device const uchar* pub,
                                       thread JacobianPoint &p) {
    const uchar prefix = pub[0];
    if (prefix != 0x02 && prefix != 0x03) return false;
    if (!lbtc_be32_lt_field_p(pub + 1)) return false;
    if (!lift_x(pub + 1, p)) return false;
    if (prefix == 0x03) p.y = field_negate(p.y);
    return true;
}

// Opaque (libsecp256k1 in-memory, little-endian) scalar load, the same as the
// CPU oracle (batch_verify.cpp opaque_scalar_le -> Scalar::from_limbs): a value
// >= n is reduced by one subtraction of n (2^256 < 2n, so one is enough), and
// the zero test runs AFTER the reduction (raw n reduces to 0 and is rejected).
// Rejecting a raw value >= n here made the GPU refuse opaque rows the CPU
// accepts (e.g. r = x(R) in [n, p)). Same branchless subtraction as
// scalar_from_bytes.
inline bool lbtc_parse_opaque_scalar(device const uchar* opaque,
                                     thread Scalar256 &out) {
    for (int i = 0; i < 8; ++i) {
        uint v = 0;
        v |= uint(opaque[i * 4 + 0]);
        v |= uint(opaque[i * 4 + 1]) << 8;
        v |= uint(opaque[i * 4 + 2]) << 16;
        v |= uint(opaque[i * 4 + 3]) << 24;
        out.limbs[i] = v;
    }
    ulong borrow = 0;
    uint tmp[8];
    for (int i = 0; i < 8; i++) {
        ulong d = ulong(out.limbs[i]) - ulong(SECP256K1_N[i]) - borrow;
        tmp[i] = uint(d);
        borrow = (d >> 63);
    }
    uint mask = -(uint(borrow == 0)); // no borrow -> out >= n -> use subtracted
    uint nmask = ~mask;
    for (int i = 0; i < 8; i++)
        out.limbs[i] = (tmp[i] & mask) | (out.limbs[i] & nmask);
    if (scalar256_is_zero(out)) return false;
    return true;
}

inline bool lbtc_parse_opaque_signature(device const uchar* opaque,
                                        thread ECDSASignature &sig) {
    if (!lbtc_parse_opaque_scalar(opaque, sig.r)) return false;
    if (!lbtc_parse_opaque_scalar(opaque + 32, sig.s)) return false;
    // Libbitcoin consensus/direct opaque verification accepts both low-S and
    // high-S ECDSA forms. Low-S standardness belongs above this path; the device
    // parser rejects only a scalar that is zero mod n, not a valid high-S twin.
    return true;
}

kernel void ecdsa_verify_batch(
    device const uchar *msg_hashes     [[buffer(0)]],   // N × 32
    device const uchar *pubkeys        [[buffer(1)]],   // N × 64 (x ∥ y, uncompressed coords)
    device const uchar *signatures     [[buffer(2)]],   // N × 64 (r ∥ s)
    device uint *results               [[buffer(3)]],   // N × 1 (0=invalid, 1=valid)
    constant uint &count               [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 msg, r_sig, s_sig;
    AffinePoint pub;

    uint base_msg = tid * 32;
    uint base_pub = tid * 64;
    uint base_sig = tid * 64;

    for (int i = 0; i < 8; i++) {
        msg.limbs[7 - i] = ((uint)msg_hashes[base_msg + i*4] << 24) |
                            ((uint)msg_hashes[base_msg + i*4+1] << 16) |
                            ((uint)msg_hashes[base_msg + i*4+2] << 8) |
                            ((uint)msg_hashes[base_msg + i*4+3]);

        pub.x.limbs[7 - i] = ((uint)pubkeys[base_pub + i*4] << 24) |
                              ((uint)pubkeys[base_pub + i*4+1] << 16) |
                              ((uint)pubkeys[base_pub + i*4+2] << 8) |
                              ((uint)pubkeys[base_pub + i*4+3]);
        pub.y.limbs[7 - i] = ((uint)pubkeys[base_pub + 32 + i*4] << 24) |
                              ((uint)pubkeys[base_pub + 32 + i*4+1] << 16) |
                              ((uint)pubkeys[base_pub + 32 + i*4+2] << 8) |
                              ((uint)pubkeys[base_pub + 32 + i*4+3]);

        r_sig.limbs[7 - i] = ((uint)signatures[base_sig + i*4] << 24) |
                              ((uint)signatures[base_sig + i*4+1] << 16) |
                              ((uint)signatures[base_sig + i*4+2] << 8) |
                              ((uint)signatures[base_sig + i*4+3]);
        s_sig.limbs[7 - i] = ((uint)signatures[base_sig + 32 + i*4] << 24) |
                              ((uint)signatures[base_sig + 32 + i*4+1] << 16) |
                              ((uint)signatures[base_sig + 32 + i*4+2] << 8) |
                              ((uint)signatures[base_sig + 32 + i*4+3]);
    }

    results[tid] = ecdsa_verify(msg, pub, r_sig, s_sig) ? 1u : 0u;
}

// ecdsa_verify_batch_compressed — GPU-side pubkey decompression variant.
// Takes 33-byte SEC1 compressed pubkeys directly (no CPU decompress).
// Decompresses via lbtc_point_from_compressed in registers → verify.
kernel void ecdsa_verify_batch_compressed(
    device const uchar *msg_hashes     [[buffer(0)]],   // N × 32
    device const uchar *pubkeys33      [[buffer(1)]],   // N × 33 (SEC1 compressed)
    device const uchar *signatures     [[buffer(2)]],   // N × 64 (r ∥ s)
    device uint *results               [[buffer(3)]],   // N × 1
    constant uint &count               [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    // Parse message
    Scalar256 msg;
    uint base_msg = tid * 32;
    for (int i = 0; i < 8; i++) {
        msg.limbs[7 - i] = ((uint)msg_hashes[base_msg + i*4] << 24) |
                            ((uint)msg_hashes[base_msg + i*4+1] << 16) |
                            ((uint)msg_hashes[base_msg + i*4+2] << 8) |
                            ((uint)msg_hashes[base_msg + i*4+3]);
    }

    // Decompress pubkey (33-byte SEC1 → JacobianPoint)
    JacobianPoint pub;
    if (!lbtc_point_from_compressed(pubkeys33 + tid * 33, pub)) {
        results[tid] = 0u;
        return;
    }

    // Parse signature
    Scalar256 r_sig, s_sig;
    uint base_sig = tid * 64;
    for (int i = 0; i < 8; i++) {
        r_sig.limbs[7 - i] = ((uint)signatures[base_sig + i*4] << 24) |
                              ((uint)signatures[base_sig + i*4+1] << 16) |
                              ((uint)signatures[base_sig + i*4+2] << 8) |
                              ((uint)signatures[base_sig + i*4+3]);
        s_sig.limbs[7 - i] = ((uint)signatures[base_sig + 32 + i*4] << 24) |
                              ((uint)signatures[base_sig + 32 + i*4+1] << 16) |
                              ((uint)signatures[base_sig + 32 + i*4+2] << 8) |
                              ((uint)signatures[base_sig + 32 + i*4+3]);
    }

    results[tid] = ecdsa_verify(msg, AffinePoint{pub.x, pub.y}, r_sig, s_sig) ? 1u : 0u;
}

// -----------------------------------------------------------------------------
// Bitcoin Cash 2019 Schnorr verification (NOT BIP-340)
//   https://upgradespecs.bitcoincashnode.org/2019-05-15-schnorr/
// Line-for-line mirror of bch_schnorr_verify_impl in
// src/opencl/kernels/secp256k1_extended.cl (CPU reference:
// secp256k1::bch_schnorr_verify). Per item: fail if r >= p, s >= n or s == 0,
// or the key does not decompress; e = SHA256(r || pubkey33 || msg32) mod n;
// R = s*G - e*P (GLV dual mul); fail if R = O, if Y*Z is not a quadratic
// residue, or if X != r*Z^2. No field inversion. VARIABLE TIME -- PUBLIC DATA.
// NOT runtime-verified: Metal is not compiled on Linux CI hosts.
// -----------------------------------------------------------------------------
inline bool bch_field_eq_var(thread const FieldElement &a, thread const FieldElement &b) {
    uchar ab[32], bb[32];
    field_to_bytes(a, ab);
    field_to_bytes(b, bb);
    uint diff = 0;
    for (int i = 0; i < 32; i++) diff |= uint(ab[i] ^ bb[i]);
    return diff == 0;
}

inline bool bch_schnorr_verify_metal(device const uchar* sig64,
                                     device const uchar* msg32,
                                     device const uchar* pub33) {
    // r < p; r as a canonical field element for the projective x check.
    if (!lbtc_be32_lt_field_p(sig64)) return false;
    FieldElement r_fe;
    for (int i = 0; i < 8; i++) {
        r_fe.limbs[7 - i] = (uint(sig64[i * 4]) << 24) | (uint(sig64[i * 4 + 1]) << 16) |
                            (uint(sig64[i * 4 + 2]) << 8) | uint(sig64[i * 4 + 3]);
    }

    // 0 < s < n.
    Scalar256 s;
    for (int i = 0; i < 8; i++) {
        s.limbs[7 - i] = (uint(sig64[32 + i * 4]) << 24) | (uint(sig64[32 + i * 4 + 1]) << 16) |
                         (uint(sig64[32 + i * 4 + 2]) << 8) | uint(sig64[32 + i * 4 + 3]);
    }
    if (scalar256_is_zero(s)) return false;
    Scalar256 order_n;
    for (int i = 0; i < 8; i++) order_n.limbs[i] = SECP256K1_N[i];
    if (scalar256_ge(s, order_n)) return false;

    // Canonical compressed key (prefix 02/03, x < p, on the curve); Z = 1.
    JacobianPoint P;
    if (!lbtc_point_from_compressed(pub33, P)) return false;

    // e = SHA256(r || pubkey33 || msg32) mod n. Bit length 776 = 0x0308.
    SHA256Ctx hctx;
    sha256_init(hctx);
    uchar block[64];
    for (int i = 0; i < 32; i++) block[i]      = sig64[i];
    for (int i = 0; i < 32; i++) block[32 + i] = pub33[i];
    sha256_compress(hctx, block);
    block[0] = pub33[32];
    for (int i = 0; i < 32; i++) block[1 + i] = msg32[i];
    block[33] = 0x80;
    for (int i = 34; i < 62; i++) block[i] = 0;
    block[62] = 0x03;
    block[63] = 0x08;
    sha256_compress(hctx, block);
    uchar e_hash[32];
    for (int i = 0; i < 8; i++) {
        e_hash[i * 4]     = uchar(hctx.h[i] >> 24);
        e_hash[i * 4 + 1] = uchar(hctx.h[i] >> 16);
        e_hash[i * 4 + 2] = uchar(hctx.h[i] >> 8);
        e_hash[i * 4 + 3] = uchar(hctx.h[i]);
    }
    Scalar256 e = scalar_from_bytes(e_hash);
    Scalar256 neg_e = scalar_negate(e);

    // R = s*G - e*P.
    AffinePoint G = generator_affine();
    AffinePoint p_aff = AffinePoint{P.x, P.y};
    JacobianPoint R = dual_scalar_mul_glv(G, s, p_aff, neg_e);
    if (R.infinity != 0) return false;

    // R.y quadratic residue: sqrt(Y*Z)^2 == Y*Z (Y != 0 for a finite point).
    FieldElement yz = field_mul(R.y, R.z);
    FieldElement root = field_sqrt(yz);
    FieldElement sq = field_sqr(root);
    if (!bch_field_eq_var(sq, yz)) return false;

    // x(R) == r  <=>  X == r*Z^2.
    FieldElement zz = field_sqr(R.z);
    FieldElement rzz = field_mul(r_fe, zz);
    return bch_field_eq_var(rzz, R.x);
}

// One thread per signature; results[i] = 1 valid / 0 invalid.
kernel void bch_schnorr_verify_batch(
    device const uchar *msgs32         [[buffer(0)]],   // N × 32
    device const uchar *pubkeys33      [[buffer(1)]],   // N × 33 (SEC1 compressed)
    device const uchar *sigs64         [[buffer(2)]],   // N × 64 (r ∥ s)
    device uint *results               [[buffer(3)]],   // N × 1
    constant uint &count               [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    const ulong i = ulong(tid);
    results[tid] = bch_schnorr_verify_metal(sigs64 + i * 64, msgs32 + i * 32,
                                            pubkeys33 + i * 33) ? 1u : 0u;
}

kernel void ecdsa_verify_lbtc_rows(
    device const uchar *rows           [[buffer(0)]],
    constant ulong &stride             [[buffer(1)]],
    device uint *results               [[buffer(2)]],
    constant uint &count               [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    device const uchar* row = rows + (ulong(tid) * stride);
    uchar msg_bytes[32];
    for (int i = 0; i < 32; ++i) msg_bytes[i] = row[i];

    JacobianPoint pub;
    ECDSASignature sig;
    const bool ok = lbtc_point_from_compressed(row + 32, pub) &&
                    lbtc_parse_opaque_signature(row + 65, sig);
    results[tid] = ok && ecdsa_verify(msg_bytes, pub, sig) ? 1u : 0u;
}

// libbitcoin ECDSA COLUMN verify — Structure-of-Arrays sibling of
// ecdsa_verify_lbtc_rows: three separate column spans. Opaque-LE signature and
// 33-byte compressed pubkey are parsed device-side. 64-bit (ulong) row offsets.
kernel void ecdsa_verify_lbtc_columns(
    device const uchar *digests32      [[buffer(0)]],   // N × 32
    device const uchar *pubkeys33      [[buffer(1)]],   // N × 33 (compressed)
    device const uchar *sigs64         [[buffer(2)]],   // N × 64 (opaque LE r||s)
    device uint *results               [[buffer(3)]],
    constant uint &count               [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    uchar msg_bytes[32];
    for (int i = 0; i < 32; ++i) msg_bytes[i] = digests32[ulong(tid) * 32 + i];

    JacobianPoint pub;
    ECDSASignature sig;
    const bool ok = lbtc_point_from_compressed(pubkeys33 + ulong(tid) * 33, pub) &&
                    lbtc_parse_opaque_signature(sigs64 + ulong(tid) * 64, sig);
    results[tid] = ok && ecdsa_verify(msg_bytes, pub, sig) ? 1u : 0u;
}

// libbitcoin Schnorr COLUMN verify — digests32 | xonly32 | sigs64 (BIP-340).
// Mirrors schnorr_verify_batch's device-side big-endian parse (R.x, s), but with
// explicit column naming and self-consistent buffer order (buffer(0)=digests).
kernel void schnorr_verify_lbtc_columns(
    device const uchar *digests32      [[buffer(0)]],   // N × 32
    device const uchar *xonly32        [[buffer(1)]],   // N × 32 (x-only)
    device const uchar *sigs64         [[buffer(2)]],   // N × 64 (BIP-340 R.x||s)
    device uint *results               [[buffer(3)]],
    constant uint &count               [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 msg, pub_x, sig_rx, sig_s;
    for (int i = 0; i < 8; i++) {
        // 64-bit (ulong) row offsets: match ecdsa_verify_lbtc_columns and keep
        // large batches (>~67M rows) from overflowing 32-bit index math.
        ulong mi = ulong(tid) * 32 + i * 4;
        msg.limbs[7 - i]   = ((uint)digests32[mi] << 24) |
                             ((uint)digests32[mi+1] << 16) |
                             ((uint)digests32[mi+2] << 8) |
                             ((uint)digests32[mi+3]);
        pub_x.limbs[7 - i] = ((uint)xonly32[mi] << 24) |
                             ((uint)xonly32[mi+1] << 16) |
                             ((uint)xonly32[mi+2] << 8) |
                             ((uint)xonly32[mi+3]);
        ulong si = ulong(tid) * 64 + i * 4;
        sig_rx.limbs[7 - i] = ((uint)sigs64[si] << 24) |
                              ((uint)sigs64[si+1] << 16) |
                              ((uint)sigs64[si+2] << 8) |
                              ((uint)sigs64[si+3]);
        sig_s.limbs[7 - i] = ((uint)sigs64[si + 32] << 24) |
                             ((uint)sigs64[si + 32 + 1] << 16) |
                             ((uint)sigs64[si + 32 + 2] << 8) |
                             ((uint)sigs64[si + 32 + 3]);
    }

    // BIP-340 strict: reject s == 0 and s >= n before verifying so the column
    // verdict is byte-identical to the CPU reference (SchnorrSignature::parse_strict
    // via parse_schnorr_bip340_entry) and the OpenCL/CUDA backends. Without this,
    // a malleated s' ≡ s (mod n) with s' >= n maps to the same point as a valid s
    // and would be a GPU-only false-accept (signature malleability / consensus split).
    Scalar256 n_order;
    for (int i = 0; i < 8; ++i) n_order.limbs[i] = SECP256K1_N[i];
    if (scalar256_is_zero(sig_s) || scalar256_ge(sig_s, n_order)) {
        results[tid] = 0u;
        return;
    }

    FieldElement px;
    for (int i = 0; i < 8; i++) px.limbs[i] = pub_x.limbs[i];

    results[tid] = schnorr_verify(msg, px, sig_rx, sig_s) ? 1u : 0u;
}

// =============================================================================
// libbitcoin COLLECT verify (ECDSA + Schnorr) — SoA siblings of the *_columns
// kernels. PUBLIC-DATA, variable-time (all inputs public). The VERDICT is
// bit-for-bit identical to ecdsa_verify_lbtc_columns / schnorr_verify_lbtc_columns
// (and _verify_batch, and the CUDA collect kernels secp256k1.cu:255/274); ONLY
// the output ENCODING differs:
//   - column kernels write 1/0 into a WRITE-ONLY results buffer the host clears
//     to 0 up front;
//   - collect kernels take a 1-byte-per-row key_cells buffer the host SEEDS with
//     the caller's non-zero markers, and write 0 ONLY on a VALID verdict. An
//     INVALID / strict-rejected row is LEFT seeded (the rejected id survives) —
//     this is why the collect override MUST NOT memset key_buffer to 0 (0==VALID
//     here, so a blanket zero would be a mass false-accept).
// buffer(5) ran_flag is an unconditional "kernel executed" canary: because
// MetalRuntime::dispatch_sync is void and only cerr-logs a command-buffer fault,
// a collect row that keeps its seed is indistinguishable from a never-run thread.
// The host seeds ran_flag=0 and treats a surviving 0 after the dispatch as an
// operational failure -> non-Ok GpuError (CPU fallback), never an all-reject
// verdict. Every thread stamps it before the count guard.
// =============================================================================

kernel void lbtc_ecdsa_verify_collect(
    device const uchar *digests32      [[buffer(0)]],   // N × 32
    device const uchar *pubkeys33      [[buffer(1)]],   // N × 33 (compressed)
    device const uchar *sigs64         [[buffer(2)]],   // N × 64 (COMPACT big-endian r||s)
    device uchar *key_cells            [[buffer(3)]],   // N × 1 (seeded non-zero; valid->0)
    constant uint &count               [[buffer(4)]],
    device atomic_uint *ran_flag       [[buffer(5)]],   // fault canary (host seeds 0)
    uint tid [[thread_position_in_grid]]
) {
    atomic_store_explicit(ran_flag, 1u, memory_order_relaxed);
    if (tid >= count) return;

    // COMPACT (big-endian r||s) sig + big-endian msg + compressed-pubkey decompress
    // — matching ufsecp_gpu_ecdsa_verify_batch (kernel ecdsa_verify_batch_compressed)
    // and the CUDA collect (bytes_to_ecdsa_sig over compact[64]). NOT the opaque/
    // little-endian columns parse, which would mis-parse every row so no valid sig
    // ever collects.
    Scalar256 msg;
    for (int i = 0; i < 8; i++) {
        uint b = ulong(tid) * 32 + i * 4;
        msg.limbs[7 - i] = ((uint)digests32[b] << 24) | ((uint)digests32[b+1] << 16) |
                           ((uint)digests32[b+2] << 8) | ((uint)digests32[b+3]);
    }
    JacobianPoint pub;
    if (!lbtc_point_from_compressed(pubkeys33 + ulong(tid) * 33, pub))
        return;   // bad pubkey -> invalid -> leave key_cells[tid] seeded
    Scalar256 r_sig, s_sig;
    uint bs = ulong(tid) * 64;
    for (int i = 0; i < 8; i++) {
        r_sig.limbs[7 - i] = ((uint)sigs64[bs + i*4] << 24) | ((uint)sigs64[bs + i*4+1] << 16) |
                             ((uint)sigs64[bs + i*4+2] << 8) | ((uint)sigs64[bs + i*4+3]);
        s_sig.limbs[7 - i] = ((uint)sigs64[bs+32 + i*4] << 24) | ((uint)sigs64[bs+32 + i*4+1] << 16) |
                             ((uint)sigs64[bs+32 + i*4+2] << 8) | ((uint)sigs64[bs+32 + i*4+3]);
    }
    if (ecdsa_verify(msg, AffinePoint{pub.x, pub.y}, r_sig, s_sig))
        key_cells[tid] = 0u;   // valid -> zero (collect contract)
    // invalid -> leave key_cells[tid] as seeded (rejected id survives)
}

kernel void lbtc_schnorr_verify_collect(
    device const uchar *digests32      [[buffer(0)]],   // N × 32
    device const uchar *xonly32        [[buffer(1)]],   // N × 32 (x-only)
    device const uchar *sigs64         [[buffer(2)]],   // N × 64 (BIP-340 R.x||s)
    device uchar *key_cells            [[buffer(3)]],   // N × 1 (seeded non-zero; valid->0)
    constant uint &count               [[buffer(4)]],
    device atomic_uint *ran_flag       [[buffer(5)]],   // fault canary (host seeds 0)
    uint tid [[thread_position_in_grid]]
) {
    atomic_store_explicit(ran_flag, 1u, memory_order_relaxed);
    if (tid >= count) return;

    Scalar256 msg, pub_x, sig_rx, sig_s;
    for (int i = 0; i < 8; i++) {
        ulong mi = ulong(tid) * 32 + i * 4;
        msg.limbs[7 - i]   = ((uint)digests32[mi] << 24) |
                             ((uint)digests32[mi+1] << 16) |
                             ((uint)digests32[mi+2] << 8) |
                             ((uint)digests32[mi+3]);
        pub_x.limbs[7 - i] = ((uint)xonly32[mi] << 24) |
                             ((uint)xonly32[mi+1] << 16) |
                             ((uint)xonly32[mi+2] << 8) |
                             ((uint)xonly32[mi+3]);
        ulong si = ulong(tid) * 64 + i * 4;
        sig_rx.limbs[7 - i] = ((uint)sigs64[si] << 24) |
                              ((uint)sigs64[si+1] << 16) |
                              ((uint)sigs64[si+2] << 8) |
                              ((uint)sigs64[si+3]);
        sig_s.limbs[7 - i] = ((uint)sigs64[si + 32] << 24) |
                             ((uint)sigs64[si + 32 + 1] << 16) |
                             ((uint)sigs64[si + 32 + 2] << 8) |
                             ((uint)sigs64[si + 32 + 3]);
    }

    // BIP-340 strict: reject s == 0 and s >= n (byte-identical to the column
    // kernel / CPU reference). COLLECT delta vs the column kernel: on reject do a
    // bare return so key_cells[tid] KEEPS its non-zero seed (rejected -> survives);
    // writing 0 here would be a false-accept.
    Scalar256 n_order;
    for (int i = 0; i < 8; ++i) n_order.limbs[i] = SECP256K1_N[i];
    if (scalar256_is_zero(sig_s) || scalar256_ge(sig_s, n_order))
        return;   // leave seeded

    FieldElement px;
    for (int i = 0; i < 8; i++) px.limbs[i] = pub_x.limbs[i];

    if (schnorr_verify(msg, px, sig_rx, sig_s))
        key_cells[tid] = 0u;   // valid -> zero (collect contract)
    // invalid -> leave key_cells[tid] as seeded (rejected id survives)
}

// =============================================================================
// libbitcoin-bridge PUBLIC-DATA batch ops (native Metal parity with the CUDA
// reference in src/gpu/src/gpu_backend_cuda.cu kernels @715-779). All six are
// variable-time on public data (x-only/compressed pubkeys, taproot commitment
// tuples, tagged-hash messages, hash256 preimages) — no secret is touched, so
// VT device helpers (lift_x, RAW scalar_from_bytes, windowed k*G, mixed add,
// streaming SHA-256) are correct. THREE parity invariants mirror CUDA exactly:
//   (1) x < p is an EXTERNAL gate (lbtc_be32_lt_field_p) applied BEFORE lift_x,
//       because lift_x only reduces mod p and would otherwise accept x >= p;
//   (2) the tweak is a RAW scalar reduced by a single conditional -n
//       (scalar_from_bytes), never rejected;
//   (3) the tag hash is fed TWICE then the message (SHA256(th||th||msg)) — the
//       host precomputes th = SHA256(tag); we never re-hash the tag here.
// Result buffers for the validate ops are `device uint*` (uint32, sentinel-
// capable) so the host can seed 0xFFFFFFFF and detect a command-buffer fault
// that dispatch_sync silently swallows; the host narrows uint32 -> uint8.
// =============================================================================

// x-only key validation: results[i] = 1 iff keys32[i] is a valid BIP-340 x-only
// key (x < p AND even-y lift_x on curve). Mirrors lbtc_xonly_validate_kernel.
kernel void lbtc_xonly_validate(
    device const uchar *keys32   [[buffer(0)]],   // N × 32
    device uint *results         [[buffer(1)]],
    constant uint &count         [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    device const uchar* x = keys32 + ulong(tid) * 32;
    JacobianPoint p;
    // External x<p gate BEFORE lift_x (invariant 1); && short-circuits like CUDA.
    results[tid] = (lbtc_be32_lt_field_p(x) && lift_x(x, p)) ? 1u : 0u;
}

// Compressed pubkey validation: results[i] = 1 iff prefix in {2,3}, x < p, and
// x lifts on-curve. Prefix parity is NOT checked against the lifted point —
// byte-identical to lbtc_pubkey_validate_kernel.
kernel void lbtc_pubkey_validate(
    device const uchar *pubkeys33 [[buffer(0)]],  // N × 33
    device uint *results          [[buffer(1)]],
    constant uint &count          [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    device const uchar* p = pubkeys33 + ulong(tid) * 33;
    uchar pfx = p[0];
    bool ok = (pfx == 0x02 || pfx == 0x03) && lbtc_be32_lt_field_p(p + 1);
    if (ok) { JacobianPoint J; ok = lift_x(p + 1, J); }
    results[tid] = ok ? 1u : 0u;
}

// BIP-341 commitment tweak-add-check: results[i] = 1 iff
// x(lift_x_even(internal_i) + tweak_i*G) == tweaked_x_i AND its y-parity ==
// parity[i]. RAW tweak (invariant 2). Mirrors lbtc_commitment_kernel; the
// jacobian->affine extract + parity compress is done inline (matches CUDA
// point_to_compressed) so no zk.h dependency is needed.
kernel void lbtc_commitment_verify(
    device const uchar *ix    [[buffer(0)]],   // N × 32 internal x
    device const uchar *tw    [[buffer(1)]],   // N × 32 tweak (RAW)
    device const uchar *tx    [[buffer(2)]],   // N × 32 tweaked x (expected)
    device const uchar *par   [[buffer(3)]],   // N × 1 expected y-parity
    device uint *res          [[buffer(4)]],
    constant uint &count      [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    device const uchar* ixp = ix + ulong(tid) * 32;
    JacobianPoint P;
    // even-y internal, x<p gate BEFORE lift_x (invariant 1)
    if (!lbtc_be32_lt_field_p(ixp) || !lift_x(ixp, P)) { res[tid] = 0u; return; }
    // Q = tweak*G + P via the PROVEN pattern ecdsa_verify() uses on Metal
    // (generator_affine + scalar_mul_glv + FULL jacobian_add). Deliberately NOT
    // scalar_mul_generator_windowed + jacobian_add_mixed: the OpenCL sibling's
    // mixed add (point_add_mixed_unchecked) mis-handled certain Jacobian Z (e.g.
    // 4*G, 7*G verified wrong on-device) and was replaced by the Shamir path;
    // jacobian_add is the full, verify-exercised add. lift_x returns P as a z==1
    // Jacobian, usable directly as the second addend.
    AffinePoint Gaff = generator_affine();
    Scalar256 s = scalar_from_bytes(tw + ulong(tid) * 32);   // RAW tweak mod-n (invariant 2)
    JacobianPoint twG = scalar_mul_glv(Gaff, s);             // tweak*G, variable-time
    JacobianPoint Q = jacobian_add(twG, P);                  // tweak*G + P (full add)
    if (Q.infinity != 0) { res[tid] = 0u; return; }
    // Taproot commitment check: the internal key and the tweak are public.
    AffinePoint Qa = jacobian_to_affine_var(Q);
    thread uchar xb[32];
    thread uchar yb[32];
    field_to_bytes(Qa.x, xb);
    field_to_bytes(Qa.y, yb);
    uchar want = (par[tid] != 0) ? 0x03 : 0x02;
    uchar yprefix = (yb[31] & 1u) ? 0x03 : 0x02;             // BE serialize: LSB = parity
    uint ok = (yprefix == want) ? 1u : 0u;
    for (uint j = 0; j < 32; ++j)
        if (xb[j] != tx[ulong(tid) * 32 + j]) ok = 0u;
    res[tid] = ok;
}

// Taproot tagged hash (fixed msg length): out[i] = SHA256(th||th||msg_i).
// Mirrors lbtc_tagged_hash_kernel. Uses the streaming SHA256Ctx (NOT
// sha256_oneshot, which only handles <128-byte inputs; th||th||msg reaches
// 320 bytes). Inputs are copied device->thread because sha256_update needs a
// thread pointer.
kernel void lbtc_tagged_hash(
    device const uchar *th    [[buffer(0)]],   // 32 (host-precomputed SHA256(tag))
    device const uchar *msgs  [[buffer(1)]],   // N × msg_len
    constant uint &msg_len    [[buffer(2)]],   // host-guarded [1,256]
    device uchar *out         [[buffer(3)]],   // N × 32
    constant uint &count      [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    thread uchar th32[32];
    for (uint j = 0; j < 32; ++j) th32[j] = th[j];
    thread uchar mbuf[256];
    for (uint j = 0; j < msg_len; ++j) mbuf[j] = msgs[ulong(tid) * msg_len + j];
    SHA256Ctx ctx; sha256_init(ctx);
    sha256_update(ctx, th32, 32);                 // tag hash TWICE (invariant 3)
    sha256_update(ctx, th32, 32);
    sha256_update(ctx, mbuf, msg_len);
    thread uchar h[32];
    sha256_final(ctx, h);
    for (uint j = 0; j < 32; ++j) out[ulong(tid) * 32 + j] = h[j];
}

// Taproot tagged hash with per-item message length (TapLeaf scripts):
// out[i] = SHA256(th||th||msg_i[0..L)) with L = min(lens[i], 256) — the same
// silent per-item clamp as lbtc_tagged_hash_var_kernel. lens[i] may exceed
// stride (reads into the neighbouring row, caller responsibility, matches CUDA).
kernel void lbtc_tagged_hash_var(
    device const uchar *th    [[buffer(0)]],   // 32
    device const uchar *msgs  [[buffer(1)]],   // N × stride
    device const uint *lens   [[buffer(2)]],   // N (little-endian uint32)
    constant uint &stride     [[buffer(3)]],   // host-guarded [1,256]
    device uchar *out         [[buffer(4)]],   // N × 32
    constant uint &count      [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    uint L = lens[tid];
    if (L > 256u) L = 256u;                        // silent clamp, matches CUDA
    thread uchar th32[32];
    for (uint j = 0; j < 32; ++j) th32[j] = th[j];
    thread uchar mbuf[256];
    for (uint j = 0; j < L; ++j) mbuf[j] = msgs[ulong(tid) * stride + j];
    SHA256Ctx ctx; sha256_init(ctx);
    sha256_update(ctx, th32, 32);                 // tag hash TWICE (invariant 3)
    sha256_update(ctx, th32, 32);
    sha256_update(ctx, mbuf, L);
    thread uchar h[32];
    sha256_final(ctx, h);
    for (uint j = 0; j < 32; ++j) out[ulong(tid) * 32 + j] = h[j];
}

// HASH256 (double SHA-256) of fixed-length inputs (merkle node hashing):
// out[i] = SHA256(SHA256(inputs_i)). NO tag prefix. Mirrors lbtc_hash256_kernel.
// device->thread copy is mandatory (sha256_update needs a thread pointer).
kernel void lbtc_hash256(
    device const uchar *inputs [[buffer(0)]],   // N × input_len
    constant uint &input_len   [[buffer(1)]],   // host-guarded [1,320]
    device uchar *out          [[buffer(2)]],   // N × 32
    constant uint &count       [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    thread uchar in[320];
    for (uint j = 0; j < input_len; ++j) in[j] = inputs[ulong(tid) * input_len + j];
    SHA256Ctx ctx1; sha256_init(ctx1);
    sha256_update(ctx1, in, input_len);
    thread uchar h1[32];
    sha256_final(ctx1, h1);                        // SHA256(input)
    SHA256Ctx ctx2; sha256_init(ctx2);
    sha256_update(ctx2, h1, 32);
    thread uchar h2[32];
    sha256_final(ctx2, h2);                        // SHA256(SHA256(input))
    for (uint j = 0; j < 32; ++j) out[ulong(tid) * 32 + j] = h2[j];
}

// out[i] = SHA256(SHA256(left32[i] || right32[i])) — Merkle pair parent hash, SoA layout.
kernel void lbtc_merkle_pair(
    device const uchar *left32  [[buffer(0)]],   // N × 32
    device const uchar *right32 [[buffer(1)]],   // N × 32
    device uchar *out           [[buffer(2)]],   // N × 32
    constant uint &count        [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    thread uchar combined[64];
    for (uint j = 0; j < 32; ++j) combined[j]      = left32[ulong(tid) * 32 + j];
    for (uint j = 0; j < 32; ++j) combined[32 + j] = right32[ulong(tid) * 32 + j];
    SHA256Ctx ctx1; sha256_init(ctx1);
    sha256_update(ctx1, combined, 64);
    thread uchar h1[32];
    sha256_final(ctx1, h1);
    SHA256Ctx ctx2; sha256_init(ctx2);
    sha256_update(ctx2, h1, 32);
    thread uchar h2[32];
    sha256_final(ctx2, h2);
    for (uint j = 0; j < 32; ++j) out[ulong(tid) * 32 + j] = h2[j];
}

// sha256_update_device: streams SHA-256 blocks directly from `device` memory.
// The real sha256_update (secp256k1_extended.h) only accepts a `thread const
// uchar*` pointer, so lbtc_hash256/lbtc_tagged_hash_var copy each row into a
// small fixed thread-local buffer first (host-capped at <=320 bytes). That
// copy-into-thread-buffer pattern does NOT scale to hash256_var, whose rows
// may be multi-megabyte — `thread` storage is limited and per-row size is
// unbounded. Instead this streams one 64-byte compression block at a time
// through a fixed thread-local scratch buffer (O(1) thread memory regardless
// of row length), reusing the existing sha256_compress unchanged. Mirrors the
// real sha256_update's buffering logic exactly, just sourced from `device`.
inline void sha256_update_device(thread SHA256Ctx &ctx, device const uchar *data, uint len) {
    ctx.total_len_lo += len;
    if (ctx.total_len_lo < len) ctx.total_len_hi++; // overflow
    uint i = 0;
    if (ctx.buf_len > 0) {
        while (ctx.buf_len < 64 && i < len) ctx.buf[ctx.buf_len++] = data[i++];
        if (ctx.buf_len == 64) { sha256_compress(ctx, ctx.buf); ctx.buf_len = 0; }
    }
    thread uchar blk[64];   // fixed-size scratch reused per block, NOT sized to len
    while (i + 64 <= len) {
        for (uint j = 0; j < 64; ++j) blk[j] = data[i + j];
        sha256_compress(ctx, blk);
        i += 64;
    }
    while (i < len) ctx.buf[ctx.buf_len++] = data[i++];
}

// HASH256 (double SHA-256) of variable-length inputs, batched with a common
// row stride (rows may be multi-megabyte — see sha256_update_device above):
// out[i] = SHA256(SHA256(inputs[i*stride .. i*stride+input_lens[i]))). NO tag
// prefix, no transaction parsing — pure public-data hashing. input_lens[i] is
// expected <= stride (host contract, same convention as lbtc_tagged_hash_var).
kernel void lbtc_hash256_var(
    device const uchar *inputs     [[buffer(0)]],   // N × stride
    device const uint *input_lens  [[buffer(1)]],   // N (bytes to hash per row)
    constant uint &stride          [[buffer(2)]],   // host-guarded row stride
    device uchar *out              [[buffer(3)]],   // N × 32
    constant uint &count           [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    uint len = input_lens[tid];
    SHA256Ctx ctx1; sha256_init(ctx1);
    sha256_update_device(ctx1, inputs + ulong(tid) * stride, len);
    thread uchar h1[32];
    sha256_final(ctx1, h1);                        // SHA256(input)
    SHA256Ctx ctx2; sha256_init(ctx2);
    sha256_update(ctx2, h1, 32);                    // h1 is thread-local, real sha256_update is fine here
    thread uchar h2[32];
    sha256_final(ctx2, h2);                         // SHA256(SHA256(input))
    for (uint j = 0; j < 32; ++j) out[ulong(tid) * 32 + j] = h2[j];
}

// HASH256 (double SHA-256) of a descriptor-shaped concatenation of per-row
// field columns — Bitcoin sighash preimage hashing. The host pre-parses the
// descriptor (same grammar as libbitcoin.hpp's CPU parser) and gathers every
// referenced field's column into one packed buffer (columns copied verbatim,
// never a row-assembled preimage) plus four small per-field metadata arrays,
// since this codebase has no argument-buffer/pointer-array precedent on
// Metal. Each thread streams its row's fields directly from packed_cols
// through one running SHA-256 context via sha256_update_device — no per-row
// preimage buffer, so preimage length is effectively unbounded on-device
// (the host still enforces the 4 MiB/row policy cap before dispatch).
// Public data only, no secret material.
//
//   col_offsets[fi]     byte offset of field fi's column within packed_cols
//   strides[fi]         per-row byte stride of field fi within packed_cols
//   fixed_lens[fi]      0 => variable-length field (read real length below)
//   varlen_offsets[fi]  element offset of field fi's lengths within packed_varlens
kernel void lbtc_sighash_descriptor(
    device const ulong *col_offsets     [[buffer(0)]],
    device const uint  *strides         [[buffer(1)]],
    device const uint  *fixed_lens      [[buffer(2)]],
    device const uint  *varlen_offsets  [[buffer(3)]],
    constant uint &num_fields           [[buffer(4)]],
    device const uchar *packed_cols     [[buffer(5)]],
    device const uint  *packed_varlens  [[buffer(6)]],
    constant uint &count                [[buffer(7)]],
    device uchar *out32                 [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    SHA256Ctx inner; sha256_init(inner);
    for (uint fi = 0; fi < num_fields; ++fi) {
        uint stride = strides[fi];
        uint fixed_len = fixed_lens[fi];
        uint len = (fixed_len > 0) ? fixed_len : packed_varlens[varlen_offsets[fi] + tid];
        if (len > stride) len = stride;   // defense in depth: host already enforces var_len<=stride
        device const uchar *ptr = packed_cols + col_offsets[fi] + ulong(tid) * stride;
        sha256_update_device(inner, ptr, len);
    }
    thread uchar h1[32];
    sha256_final(inner, h1);                        // SHA256(concatenated fields)

    SHA256Ctx outer; sha256_init(outer);
    sha256_update(outer, h1, 32);
    thread uchar h2[32];
    sha256_final(outer, h2);                         // SHA256(SHA256(concatenated fields))
    for (uint j = 0; j < 32; ++j) out32[ulong(tid) * 32 + j] = h2[j];
}

// =============================================================================
// Kernel 11: Batch Schnorr Sign (BIP-340)
// =============================================================================

kernel void schnorr_sign_batch(
    device const uchar *msg_hashes     [[buffer(0)]],   // N × 32
    device const uchar *privkeys       [[buffer(1)]],   // N × 32
    device uchar *signatures           [[buffer(2)]],   // N × 64 (R.x ∥ s)
    constant uint &count               [[buffer(3)]],
    device bool *results               [[buffer(4)]],   // N per-slot success flags (GPU-Guardrail-9)
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    // Load private key as Scalar256; load msg bytes directly for CT call
    Scalar256 sec;
    uchar msg_bytes[32];
    for (int i = 0; i < 8; i++) {
        uint idx = tid * 32 + i * 4;
        // msg bytes: big-endian from buffer
        msg_bytes[i*4 + 0] = msg_hashes[idx];
        msg_bytes[i*4 + 1] = msg_hashes[idx+1];
        msg_bytes[i*4 + 2] = msg_hashes[idx+2];
        msg_bytes[i*4 + 3] = msg_hashes[idx+3];
        sec.limbs[7 - i] = ((uint)privkeys[idx] << 24) |
                            ((uint)privkeys[idx+1] << 16) |
                            ((uint)privkeys[idx+2] << 8) |
                            ((uint)privkeys[idx+3]);
    }

    // Zero aux_rand for deterministic BIP-340 nonce (no aux entropy in batch)
    uchar aux_rand[32];
    for (int i = 0; i < 32; i++) aux_rand[i] = 0;

    uchar sig_bytes[64];
    // GPU Guardrail 8: CT signing mandatory — variable-time schnorr_sign() banned on secret nonces.
    // SECURITY FIX (CRITICAL-2 + HIGH-1): use CT signing path; zero output on failure (fail-closed)
    bool ok = ct_schnorr_sign_metal(sec, msg_bytes, aux_rand, sig_bytes);

    // GPU Guardrail 9: write per-slot success flag so host can distinguish
    // signing failure (output zeroed) from a legitimately zero signature.
    // Matches ecdsa_sign_batch results[[buffer(4)]] pattern.
    results[tid] = ok;

    uint out_off = tid * 64;
    if (ok) {
        for (int i = 0; i < 64; i++) signatures[out_off + i] = sig_bytes[i];
    } else {
        for (int i = 0; i < 64; i++) signatures[out_off + i] = 0;
    }
}

// =============================================================================
// Kernel 12: Batch Schnorr Verify (BIP-340)
// =============================================================================

kernel void schnorr_verify_batch(
    device const uchar *msg_hashes     [[buffer(0)]],   // N × 32
    device const uchar *pubkeys_x      [[buffer(1)]],   // N × 32 (x-only)
    device const uchar *signatures     [[buffer(2)]],   // N × 64 (R.x ∥ s)
    device uint *results               [[buffer(3)]],
    constant uint &count               [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 msg, pub_x, sig_rx, sig_s;
    for (int i = 0; i < 8; i++) {
        uint mi = tid * 32 + i * 4;
        msg.limbs[7 - i] = ((uint)msg_hashes[mi] << 24) |
                            ((uint)msg_hashes[mi+1] << 16) |
                            ((uint)msg_hashes[mi+2] << 8) |
                            ((uint)msg_hashes[mi+3]);

        pub_x.limbs[7 - i] = ((uint)pubkeys_x[mi] << 24) |
                              ((uint)pubkeys_x[mi+1] << 16) |
                              ((uint)pubkeys_x[mi+2] << 8) |
                              ((uint)pubkeys_x[mi+3]);

        uint si = tid * 64 + i * 4;
        sig_rx.limbs[7 - i] = ((uint)signatures[si] << 24) |
                               ((uint)signatures[si+1] << 16) |
                               ((uint)signatures[si+2] << 8) |
                               ((uint)signatures[si+3]);
        sig_s.limbs[7 - i] = ((uint)signatures[si + 32] << 24) |
                              ((uint)signatures[si + 32 +1] << 16) |
                              ((uint)signatures[si + 32 +2] << 8) |
                              ((uint)signatures[si + 32 +3]);
    }

    // Convert pub_x to FieldElement for schnorr_verify
    FieldElement px;
    for (int i = 0; i < 8; i++) px.limbs[i] = pub_x.limbs[i];

    results[tid] = schnorr_verify(msg, px, sig_rx, sig_s) ? 1u : 0u;
}

// =============================================================================
// Kernel 13: Batch ECDH Shared Secret
// =============================================================================

kernel void ecdh_batch(
    device const uchar *privkeys       [[buffer(0)]],   // N × 32
    device const uchar *pubkeys        [[buffer(1)]],   // N × 64 (x ∥ y)
    device uchar *shared_secrets       [[buffer(2)]],   // N × 32 (x-only)
    constant uint &count               [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 sec;
    AffinePoint pub;
    for (int i = 0; i < 8; i++) {
        uint ki = tid * 32 + i * 4;
        sec.limbs[7 - i] = ((uint)privkeys[ki] << 24) |
                            ((uint)privkeys[ki+1] << 16) |
                            ((uint)privkeys[ki+2] << 8) |
                            ((uint)privkeys[ki+3]);

        uint pi = tid * 64 + i * 4;
        pub.x.limbs[7 - i] = ((uint)pubkeys[pi] << 24) |
                              ((uint)pubkeys[pi+1] << 16) |
                              ((uint)pubkeys[pi+2] << 8) |
                              ((uint)pubkeys[pi+3]);
        uint yi = tid * 64 + 32 + i * 4;
        pub.y.limbs[7 - i] = ((uint)pubkeys[yi] << 24) |
                              ((uint)pubkeys[yi+1] << 16) |
                              ((uint)pubkeys[yi+2] << 8) |
                              ((uint)pubkeys[yi+3]);
    }

    FieldElement shared_x = ecdh_shared_secret_xonly(sec, pub);

    // Output x as big-endian
    uint out_off = tid * 32;
    for (int i = 0; i < 8; i++) {
        uint v = shared_x.limbs[7 - i];
        shared_secrets[out_off + i*4 + 0] = (uchar)(v >> 24);
        shared_secrets[out_off + i*4 + 1] = (uchar)(v >> 16);
        shared_secrets[out_off + i*4 + 2] = (uchar)(v >> 8);
        shared_secrets[out_off + i*4 + 3] = (uchar)(v);
    }
}

// =============================================================================
// Kernel 14: Batch Hash160 of public keys
// =============================================================================

kernel void hash160_batch(
    device const uchar *pubkeys        [[buffer(0)]],
    device uchar *hashes               [[buffer(1)]],   // N × 20
    constant uint &stride              [[buffer(2)]],   // 33 or 65
    constant uint &count               [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    uchar pk[65];
    const uint pk_len = (stride <= 65u) ? stride : 65u;
    for (uint i = 0; i < pk_len; ++i) {
        pk[i] = pubkeys[tid * stride + i];
    }

    uchar h160[20];
    hash160_pubkey(pk, pk_len, h160);

    for (int i = 0; i < 20; ++i) {
        hashes[tid * 20 + i] = h160[i];
    }
}

// =============================================================================
// Kernel 15: Batch Key Recovery
// =============================================================================

kernel void ecrecover_batch(
    device const uchar *msg_hashes     [[buffer(0)]],   // N × 32
    device const uchar *signatures     [[buffer(1)]],   // N × 64 (r ∥ s)
    device const uint *recids          [[buffer(2)]],    // N × 1 (recovery id 0-3)
    device uchar *pubkeys              [[buffer(3)]],    // N × 64 (x ∥ y)
    device uint *valid                 [[buffer(4)]],    // N × 1 (0=fail, 1=ok)
    constant uint &count               [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 msg, r_sig, s_sig;
    for (int i = 0; i < 8; i++) {
        uint mi = tid * 32 + i * 4;
        msg.limbs[7 - i] = ((uint)msg_hashes[mi] << 24) |
                            ((uint)msg_hashes[mi+1] << 16) |
                            ((uint)msg_hashes[mi+2] << 8) |
                            ((uint)msg_hashes[mi+3]);

        uint si = tid * 64 + i * 4;
        r_sig.limbs[7 - i] = ((uint)signatures[si] << 24) |
                              ((uint)signatures[si+1] << 16) |
                              ((uint)signatures[si+2] << 8) |
                              ((uint)signatures[si+3]);
        s_sig.limbs[7 - i] = ((uint)signatures[si + 32] << 24) |
                              ((uint)signatures[si + 32 +1] << 16) |
                              ((uint)signatures[si + 32 +2] << 8) |
                              ((uint)signatures[si + 32 +3]);
    }

    AffinePoint recovered;
    bool ok = ecdsa_recover(msg, r_sig, s_sig, recids[tid], recovered);
    valid[tid] = ok ? 1u : 0u;

    if (ok) {
        uint out_off = tid * 64;
        for (int i = 0; i < 8; i++) {
            uint xv = recovered.x.limbs[7 - i];
            pubkeys[out_off + i*4 + 0] = (uchar)(xv >> 24);
            pubkeys[out_off + i*4 + 1] = (uchar)(xv >> 16);
            pubkeys[out_off + i*4 + 2] = (uchar)(xv >> 8);
            pubkeys[out_off + i*4 + 3] = (uchar)(xv);
        }
        for (int i = 0; i < 8; i++) {
            uint yv = recovered.y.limbs[7 - i];
            pubkeys[out_off + 32 + i*4 + 0] = (uchar)(yv >> 24);
            pubkeys[out_off + 32 + i*4 + 1] = (uchar)(yv >> 16);
            pubkeys[out_off + 32 + i*4 + 2] = (uchar)(yv >> 8);
            pubkeys[out_off + 32 + i*4 + 3] = (uchar)(yv);
        }
    }
}

// =============================================================================
// Kernel 16: SHA-256 Benchmark
// =============================================================================

kernel void sha256_bench(
    device const uchar *inputs         [[buffer(0)]],   // N × 64 bytes
    device uchar *outputs              [[buffer(1)]],   // N × 32 bytes
    constant uint &count               [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    uchar data[64];
    for (int i = 0; i < 64; i++) data[i] = inputs[tid * 64 + i];

    uchar hash[32];
    sha256_oneshot(data, 64, hash);

    for (int i = 0; i < 32; i++) outputs[tid * 32 + i] = hash[i];
}

// =============================================================================
// Kernel 17: Hash160 Benchmark
// =============================================================================

kernel void hash160_bench(
    device const uchar *inputs         [[buffer(0)]],   // N × 33 bytes (compressed pubkeys)
    device uchar *outputs              [[buffer(1)]],   // N × 20 bytes
    constant uint &count               [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    uchar pk[33];
    for (int i = 0; i < 33; i++) pk[i] = inputs[tid * 33 + i];

    uchar h160[20];
    hash160_pubkey(pk, 33, h160);

    for (int i = 0; i < 20; i++) outputs[tid * 20 + i] = h160[i];
}

// =============================================================================
// Kernel 18: ECDSA Sign Benchmark (sign + verify round-trip)
// =============================================================================

kernel void ecdsa_bench(
    device const uchar *msg_hashes     [[buffer(0)]],
    device const uchar *privkeys       [[buffer(1)]],
    device uint *results               [[buffer(2)]],
    constant uint &count               [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 msg, sec;
    for (int i = 0; i < 8; i++) {
        uint idx = tid * 32 + i * 4;
        msg.limbs[7 - i] = ((uint)msg_hashes[idx] << 24) |
                            ((uint)msg_hashes[idx+1] << 16) |
                            ((uint)msg_hashes[idx+2] << 8) |
                            ((uint)msg_hashes[idx+3]);
        sec.limbs[7 - i] = ((uint)privkeys[idx] << 24) |
                            ((uint)privkeys[idx+1] << 16) |
                            ((uint)privkeys[idx+2] << 8) |
                            ((uint)privkeys[idx+3]);
    }

    // Sign
    Scalar256 r_sig, s_sig;
    ecdsa_sign(msg, sec, r_sig, s_sig);

    // Derive public key
    AffinePoint gen = generator_affine();
    JacobianPoint pub_jac = scalar_mul_glv(gen, sec);
    AffinePoint pub_aff = jacobian_to_affine(pub_jac);

    // Verify
    results[tid] = ecdsa_verify(msg, pub_aff, r_sig, s_sig) ? 1u : 0u;
}

// =============================================================================
// Kernel 19: ZK Knowledge Proof -- Batch Prove
// =============================================================================

kernel void zk_knowledge_prove_batch(
    device const uchar *secrets        [[buffer(0)]],
    device const uchar *pubkeys        [[buffer(1)]],
    device const uchar *messages       [[buffer(2)]],
    device const uchar *aux_rands      [[buffer(3)]],
    device uchar *proof_rx_out         [[buffer(4)]],
    device uchar *proof_s_out          [[buffer(5)]],
    device uint *results               [[buffer(6)]],
    constant uint &count               [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 sec = scalar_from_bytes(secrets + tid * 32);
    // CT generator mul: sec is witness randomness (secret)
    CTJacobianPoint pk_ct = ct_generator_mul_metal(sec);
    FieldElement pkx, pky;
    ct_jacobian_to_affine_metal(pk_ct, pkx, pky);
    JacobianPoint pk; pk.x = pkx; pk.y = pky; pk.z = field_one(); pk.infinity = 0;

    uchar msg[32], aux[32];
    for (int i = 0; i < 32; ++i) { msg[i] = messages[tid * 32 + i]; aux[i] = aux_rands[tid * 32 + i]; }

    AffinePoint G = generator_affine();
    ZKKnowledgeProof proof;
    bool ok = zk_knowledge_prove(sec, pk, G, msg, aux, proof);

    for (int i = 0; i < 32; ++i) proof_rx_out[tid * 32 + i] = proof.rx[i];
    uchar s_bytes[32];
    scalar_to_bytes(proof.s, s_bytes);
    for (int i = 0; i < 32; ++i) proof_s_out[tid * 32 + i] = s_bytes[i];
    results[tid] = ok ? 1u : 0u;
}

// =============================================================================
// Kernel 20: ZK Knowledge Proof -- Batch Verify
// =============================================================================

kernel void zk_knowledge_verify_batch(
    device const uchar *proof_rx_in    [[buffer(0)]],
    device const uchar *proof_s_in     [[buffer(1)]],
    device const uchar *pubkeys        [[buffer(2)]],
    device const uchar *messages       [[buffer(3)]],
    device uint *results               [[buffer(4)]],
    constant uint &count               [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    ZKKnowledgeProof proof;
    for (int i = 0; i < 32; ++i) proof.rx[i] = proof_rx_in[tid * 32 + i];
    uchar s_bytes[32];
    for (int i = 0; i < 32; ++i) s_bytes[i] = proof_s_in[tid * 32 + i];
    proof.s = scalar_from_bytes(s_bytes);

    // pubkeys contains 32-byte x-coordinates; use lift_x to recover the full point.
    JacobianPoint pk;
    lift_x(pubkeys + tid * 32, pk);

    uchar msg[32];
    for (int i = 0; i < 32; ++i) msg[i] = messages[tid * 32 + i];

    AffinePoint G = generator_affine();
    results[tid] = zk_knowledge_verify(proof, pk, G, msg) ? 1u : 0u;
}

// =============================================================================
// Kernel 21: ZK DLEQ Proof -- Batch Prove
// =============================================================================

kernel void zk_dleq_prove_batch(
    device const uchar *secrets        [[buffer(0)]],
    device const uchar *aux_rands      [[buffer(1)]],
    device uchar *proof_e_out          [[buffer(2)]],
    device uchar *proof_s_out          [[buffer(3)]],
    device uint *results               [[buffer(4)]],
    constant uint &count               [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 sec = scalar_from_bytes(secrets + tid * 32);
    uchar aux[32];
    for (int i = 0; i < 32; ++i) aux[i] = aux_rands[tid * 32 + i];

    AffinePoint G = generator_affine();
    // H = second generator (deterministic derivation)
    uchar h_tag[] = {'Z','K','/','d','l','e','q','/','H'};
    uchar h_hash[32];
    tagged_hash(h_tag, 9, h_tag, 9, h_hash);
    JacobianPoint H_jac;
    lift_x(h_hash, H_jac);
    AffinePoint H = jacobian_to_affine(H_jac);

    JacobianPoint P = scalar_mul(G, sec);
    JacobianPoint Q = scalar_mul(H, sec);

    ZKDLEQProof proof;
    bool ok = zk_dleq_prove(sec, G, H, P, Q, aux, proof);

    uchar e_bytes[32], s_bytes[32];
    scalar_to_bytes(proof.e, e_bytes);
    scalar_to_bytes(proof.s, s_bytes);
    for (int i = 0; i < 32; ++i) { proof_e_out[tid * 32 + i] = e_bytes[i]; proof_s_out[tid * 32 + i] = s_bytes[i]; }
    results[tid] = ok ? 1u : 0u;
}

// =============================================================================
// Kernel 22: ZK DLEQ Proof -- Batch Verify
// =============================================================================

kernel void zk_dleq_verify_batch(
    device const uchar *proof_e_in     [[buffer(0)]],
    device const uchar *proof_s_in     [[buffer(1)]],
    device const uchar *pubkeys_P      [[buffer(2)]],
    device const uchar *pubkeys_Q      [[buffer(3)]],
    device uint *results               [[buffer(4)]],
    constant uint &count               [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    ZKDLEQProof proof;
    uchar e_bytes[32], s_bytes[32];
    for (int i = 0; i < 32; ++i) { e_bytes[i] = proof_e_in[tid * 32 + i]; s_bytes[i] = proof_s_in[tid * 32 + i]; }
    proof.e = scalar_from_bytes(e_bytes);
    proof.s = scalar_from_bytes(s_bytes);

    AffinePoint G = generator_affine();
    uchar h_tag[] = {'Z','K','/','d','l','e','q','/','H'};
    uchar h_hash[32];
    tagged_hash(h_tag, 9, h_tag, 9, h_hash);
    JacobianPoint H_jac;
    lift_x(h_hash, H_jac);
    AffinePoint H = jacobian_to_affine(H_jac);

    // Reconstruct P and Q from pubkey bytes
    JacobianPoint P, Q;
    lift_x(pubkeys_P + tid * 32, P);
    lift_x(pubkeys_Q + tid * 32, Q);

    results[tid] = zk_dleq_verify(proof, G, H, P, Q) ? 1u : 0u;
}

// =============================================================================
// Kernel 23: Bulletproof Init (generator computation)
// =============================================================================

kernel void bulletproof_init_kernel(
    device AffinePoint *bp_G           [[buffer(0)]],
    device AffinePoint *bp_H           [[buffer(1)]],
    device ZKTagMidstate *bp_ip_midstate [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;

    // Compute "Bulletproof/ip" midstate
    {
        uchar tag[14] = {'B','u','l','l','e','t','p','r','o','o','f','/','i','p'};
        uchar tag_hash[32];
        SHA256Ctx ctx; sha256_init(ctx);
        sha256_update(ctx, tag, 14);
        sha256_final(ctx, tag_hash);
        sha256_init(ctx);
        sha256_update(ctx, tag_hash, 32);
        sha256_update(ctx, tag_hash, 32);
        for (int i = 0; i < 8; i++) bp_ip_midstate[0].h[i] = ctx.h[i];
    }

    // Compute "Bulletproof/gen" midstate
    ZKTagMidstate gen_midstate;
    {
        uchar tag[15] = {'B','u','l','l','e','t','p','r','o','o','f','/','g','e','n'};
        uchar tag_hash[32];
        SHA256Ctx ctx; sha256_init(ctx);
        sha256_update(ctx, tag, 15);
        sha256_final(ctx, tag_hash);
        sha256_init(ctx);
        sha256_update(ctx, tag_hash, 32);
        sha256_update(ctx, tag_hash, 32);
        for (int i = 0; i < 8; i++) gen_midstate.h[i] = ctx.h[i];
    }

    // Generate 64 G_i and 64 H_i
    for (int i = 0; i < 64; i++) {
        uchar buf[5];
        buf[1] = (uchar)(i & 0xFF);
        buf[2] = (uchar)((i >> 8) & 0xFF);
        buf[3] = (uchar)((i >> 16) & 0xFF);
        buf[4] = (uchar)((i >> 24) & 0xFF);

        uchar hash[32];

        // G_i
        buf[0] = 'G';
        zk_tagged_hash_midstate(gen_midstate, buf, 5, hash);
        FieldElement gx = field_from_bytes(hash);
        bp_G[i] = hash_to_point_increment(gx);

        // H_i
        buf[0] = 'H';
        zk_tagged_hash_midstate(gen_midstate, buf, 5, hash);
        FieldElement hx = field_from_bytes(hash);
        bp_H[i] = hash_to_point_increment(hx);
    }
}

// =============================================================================
// Kernel 24: Bulletproof Batch Verify
// =============================================================================

kernel void bulletproof_verify_batch(
    device const RangeProofGPU *proofs     [[buffer(0)]],
    device const AffinePoint *commitments  [[buffer(1)]],
    device const AffinePoint *H_gen        [[buffer(2)]],
    device const AffinePoint *bp_G         [[buffer(3)]],
    device const AffinePoint *bp_H         [[buffer(4)]],
    device const ZKTagMidstate *bp_ip_midstate [[buffer(5)]],
    device uint *results                   [[buffer(6)]],
    constant uint &count                   [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    RangeProofGPU proof = proofs[tid];
    AffinePoint commit = commitments[tid];
    AffinePoint h_ped = H_gen[0];
    ZKTagMidstate ip_mid = bp_ip_midstate[0];

    results[tid] = range_verify_full(proof, commit, h_ped,
                                      bp_G, bp_H, ip_mid) ? 1u : 0u;
}

// =============================================================================
// Kernel 25: Range Proof Polynomial Check (batch)
// =============================================================================

kernel void range_proof_poly_batch(
    device const RangeProofPolyGPU *proofs   [[buffer(0)]],
    device const AffinePoint *commitments    [[buffer(1)]],
    device const AffinePoint *H_gen          [[buffer(2)]],
    device uint *results                     [[buffer(3)]],
    constant uint &count                     [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    RangeProofPolyGPU proof = proofs[tid];
    AffinePoint commit = commitments[tid];
    AffinePoint h_ped = H_gen[0];

    results[tid] = range_proof_poly_check(proof, commit, h_ped) ? 1u : 0u;
}

// =============================================================================
// Kernel 26: Pedersen Commit Batch
// =============================================================================

kernel void pedersen_commit_batch(
    device const uchar *values_in          [[buffer(0)]],
    device const uchar *blindings_in       [[buffer(1)]],
    device const AffinePoint *H_gen        [[buffer(2)]],
    device uchar *commitments_out          [[buffer(3)]],
    constant uint &count                   [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    Scalar256 val = scalar_from_bytes(values_in + tid * 32);
    Scalar256 blind = scalar_from_bytes(blindings_in + tid * 32);
    AffinePoint h_ped = H_gen[0];

    JacobianPoint result = pedersen_commit(val, blind, h_ped);

    // Convert Jacobian to affine and output as bytes (x || y, 64 bytes)
    AffinePoint aff = jacobian_to_affine(result);
    field_to_bytes(aff.x, commitments_out + tid * 64);
    field_to_bytes(aff.y, commitments_out + tid * 64 + 32);
}

// =============================================================================
// Kernel 27: Pedersen Verify Sum (homomorphic)
// =============================================================================

kernel void pedersen_verify_sum(
    device const AffinePoint *pos          [[buffer(0)]],
    constant uint &n_pos                   [[buffer(1)]],
    device const AffinePoint *neg          [[buffer(2)]],
    constant uint &n_neg                   [[buffer(3)]],
    device uint *result                    [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;

    JacobianPoint sum = point_at_infinity();

    for (uint i = 0; i < n_pos; ++i) {
        sum = jacobian_add_mixed(sum, pos[i]);
    }

    for (uint i = 0; i < n_neg; ++i) {
        AffinePoint neg_pt = neg[i];
        neg_pt.y = field_negate(neg_pt.y);
        sum = jacobian_add_mixed(sum, neg_pt);
    }

    // Check if sum is infinity (Z == 0)
    if (sum.infinity) { result[0] = 1u; return; }

    uchar z_bytes[32];
    field_to_bytes(sum.z, z_bytes);
    uint z_zero = 1u;
    for (int i = 0; i < 32; i++)
        if (z_bytes[i] != 0) z_zero = 0u;
    result[0] = z_zero;
}

// =============================================================================
// Kernel 20: FROST Partial Signature Verification
// =============================================================================
// Verifies one FROST-secp256k1 partial signature per thread.
//
// Algorithm (per thread i):
//   R_i = D_i + rho_i * E_i           (nonce combination)
//   lhs = z_i * G                     (partial sig on generator)
//   rhs = R_i + lambda_i_e * Y_i      (weighted verification share)
//   valid = (lhs == rhs)
//
// Optionally negate R_i (negate_R[i] != 0) and/or Y_i (negate_key[i] != 0)
// to handle even-y conventions.
// =============================================================================

// ---- Internal helpers -------------------------------------------------------

// Decompress a 33-byte SEC1 compressed point to a JacobianPoint (Z=1).
// Returns false on invalid prefix or non-square y.
inline bool frost_decompress_sec1(device const uchar* sec1_33,
                                   thread JacobianPoint &out)
{
    uchar prefix = sec1_33[0];
    if (prefix != 0x02u && prefix != 0x03u) return false;
    int parity = (prefix == 0x03u) ? 1 : 0;

    FieldElement x;
    for (int i = 0; i < 8; i++) {
        uint off = (uint)(1 + (7 - i) * 4);
        x.limbs[i] = ((uint)sec1_33[off]   << 24) |
                     ((uint)sec1_33[off+1]  << 16) |
                     ((uint)sec1_33[off+2]  << 8)  |
                     ((uint)sec1_33[off+3]);
    }
    return lift_x_field(x, parity, out);
}

// Read a 32-byte big-endian scalar from a device buffer at byte offset.
inline Scalar256 frost_read_scalar(device const uchar* buf, uint tid)
{
    Scalar256 s;
    uint off = tid * 32;
    for (int i = 0; i < 8; i++) {
        uint b = off + (uint)(7 - i) * 4;
        s.limbs[i] = ((uint)buf[b]   << 24) |
                     ((uint)buf[b+1] << 16) |
                     ((uint)buf[b+2] << 8)  |
                     ((uint)buf[b+3]);
    }
    return s;
}

// Compare two JacobianPoints for equality via affine x bytes + y parity.
// Returns true if both represent the same curve point.
// Its only caller is frost_verify_partial_batch: z_i, D_i, E_i, Y_i, rho_i and
// lambda_i*e are published to the aggregator, so z_i*G and R_i + lambda_i*e*Y_i
// are public and their Z coordinates take the variable-time inverse.
inline bool frost_jac_equal(thread const JacobianPoint &a_in,
                             thread const JacobianPoint &b_in)
{
    if (a_in.infinity && b_in.infinity) return true;
    if (a_in.infinity || b_in.infinity) return false;

    AffinePoint a_aff = jacobian_to_affine_var(a_in);
    AffinePoint b_aff = jacobian_to_affine_var(b_in);

    uchar ax[32], ay[32], bx[32], by[32];
    field_to_bytes(a_aff.x, ax);
    field_to_bytes(a_aff.y, ay);
    field_to_bytes(b_aff.x, bx);
    field_to_bytes(b_aff.y, by);

    for (int i = 0; i < 32; i++)
        if (ax[i] != bx[i] || ay[i] != by[i]) return false;
    return true;
}

// ---- Kernel -----------------------------------------------------------------

kernel void frost_verify_partial_batch(
    device const uchar *z_i32         [[buffer(0)]],   // N × 32  partial sig scalar
    device const uchar *D_i33         [[buffer(1)]],   // N × 33  hiding nonce
    device const uchar *E_i33         [[buffer(2)]],   // N × 33  binding nonce
    device const uchar *Y_i33         [[buffer(3)]],   // N × 33  verification share
    device const uchar *rho_i32       [[buffer(4)]],   // N × 32  binding factor
    device const uchar *lambda_ie32   [[buffer(5)]],   // N × 32  lambda_i * e
    device const uchar *negate_R      [[buffer(6)]],   // N × 1   negate R flag
    device const uchar *negate_key    [[buffer(7)]],   // N × 1   negate Y flag
    device uint        *results       [[buffer(8)]],   // N × 1   output (1=valid)
    constant uint      &count         [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) { return; }

    /* Parse scalars */
    Scalar256 z_i      = frost_read_scalar(z_i32,      tid);
    Scalar256 rho_i    = frost_read_scalar(rho_i32,    tid);
    Scalar256 lambda_ie = frost_read_scalar(lambda_ie32, tid);

    /* Decompress points */
    JacobianPoint D_jac, E_jac, Y_jac;
    if (!frost_decompress_sec1(D_i33 + tid * 33u, D_jac)) { results[tid] = 0u; return; }
    if (!frost_decompress_sec1(E_i33 + tid * 33u, E_jac)) { results[tid] = 0u; return; }
    if (!frost_decompress_sec1(Y_i33 + tid * 33u, Y_jac)) { results[tid] = 0u; return; }

    /* Extract affine for scalar_mul_glv (Z=1 after decompress) */
    AffinePoint E_aff = { E_jac.x, E_jac.y };
    AffinePoint Y_aff = { Y_jac.x, Y_jac.y };

    /* Optionally negate Y_i */
    if (negate_key[tid]) {
        Y_aff.y = field_negate(Y_aff.y);
    }

    /* R_i = D_i + rho_i * E_i */
    JacobianPoint rho_E = scalar_mul_glv(E_aff, rho_i);
    JacobianPoint R_i   = jacobian_add(D_jac, rho_E);

    /* Optionally negate R_i */
    if (negate_R[tid]) {
        R_i.y = field_negate(R_i.y);
    }

    /* lhs = z_i * G */
    JacobianPoint lhs = scalar_mul_generator_windowed(z_i);

    /* rhs = R_i + lambda_i_e * Y_i */
    JacobianPoint lambda_Y = scalar_mul_glv(Y_aff, lambda_ie);
    JacobianPoint rhs      = jacobian_add(R_i, lambda_Y);

    /* Compare */
    results[tid] = frost_jac_equal(lhs, rhs) ? 1u : 0u;
}

// =============================================================================
// BIP-324 Kernels — Batch ChaCha20-Poly1305 AEAD
// =============================================================================

// Kernel: batch ChaCha20 block (throughput ceiling)
kernel void kernel_bip324_chacha20_block_batch(
    device const uchar* keys    [[buffer(0)]],   // N * 32
    device const uchar* nonces  [[buffer(1)]],   // N * 12
    device uchar*       out     [[buffer(2)]],   // N * 64
    constant uint&      count   [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    uint state[16];
    bip324_chacha20_setup(state, keys + tid * 32, nonces + tid * 12, 0);

    uchar block[64];
    bip324_chacha20_block(state, block);

    for (int i = 0; i < 64; ++i)
        out[tid * 64 + i] = block[i];
}

// Kernel: batch AEAD encrypt
kernel void kernel_bip324_aead_encrypt(
    device const uchar* keys        [[buffer(0)]],   // N * 32
    device const uchar* nonces      [[buffer(1)]],   // N * 12
    device const uchar* plaintexts  [[buffer(2)]],   // N * max_payload
    device const uint*  sizes       [[buffer(3)]],   // N payload sizes
    device uchar*       wire_out    [[buffer(4)]],   // N * (max_payload + 19)
    constant uint&      max_payload [[buffer(5)]],
    constant uint&      count       [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    uint payload_sz = sizes[tid];
    device const uchar* key   = keys + tid * 32;
    device const uchar* nonce = nonces + tid * 12;
    device const uchar* pt    = plaintexts + (ulong)tid * max_payload;

    ulong wire_stride = max_payload + BIP324_OVERHEAD;
    device uchar* wire = wire_out + (ulong)tid * wire_stride;

    // BIP-324: 3-byte LE length header (simplified for benchmark)
    wire[0] = (uchar)(payload_sz);
    wire[1] = (uchar)(payload_sz >> 8);
    wire[2] = (uchar)(payload_sz >> 16);

    bip324_aead_encrypt(key, nonce, pt, payload_sz,
                        wire + 3, wire + 3 + payload_sz);
}

// Kernel: batch AEAD decrypt
kernel void kernel_bip324_aead_decrypt(
    device const uchar* keys         [[buffer(0)]],
    device const uchar* nonces       [[buffer(1)]],
    device const uchar* wire_in      [[buffer(2)]],   // N * (max_payload + 19)
    device const uint*  sizes        [[buffer(3)]],
    device uchar*       plaintext_out[[buffer(4)]],   // N * max_payload
    device uint*        ok           [[buffer(5)]],   // N success flags
    constant uint&      max_payload  [[buffer(6)]],
    constant uint&      count        [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    uint payload_sz = sizes[tid];
    device const uchar* key   = keys + tid * 32;
    device const uchar* nonce = nonces + tid * 12;

    ulong wire_stride = max_payload + BIP324_OVERHEAD;
    device const uchar* wire = wire_in + (ulong)tid * wire_stride;
    device uchar* pt_out = plaintext_out + (ulong)tid * max_payload;

    device const uchar* ct  = wire + 3;
    device const uchar* tag = wire + 3 + payload_sz;

    ok[tid] = bip324_aead_decrypt(key, nonce, ct, payload_sz, tag, pt_out) ? 1u : 0u;
}

// =============================================================================
// MSM Block Sum Kernel — GPU second pass for msm()
// Each thread (one per block) sums 256 scalar_mul AffinePoint results into one
// JacobianPoint without field inversions (uses jacobian_add_mixed internally).
// dispatch: grid_size=n_blocks, threadgroup_size=1
// =============================================================================
kernel void msm_block_sum_kernel(
    device const AffinePoint*  partials      [[buffer(0)]],
    constant uint&             n             [[buffer(1)]],
    device       JacobianPoint* block_results [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint start = gid * 256u;
    if (start >= n) { block_results[gid] = point_at_infinity(); return; }
    uint end = (start + 256u <= n) ? start + 256u : n;
    JacobianPoint acc = point_at_infinity();
    for (uint i = start; i < end; i++) {
        acc = jacobian_add_mixed(acc, partials[i]);
    }
    block_results[gid] = acc;
}

// =============================================================================
// BIP-352 Silent Payment scan pipeline
// =============================================================================
// Pipeline per thread:
//   1. shared  = scan_scalar × tweak_points[tid]   (scalar_mul_glv)
//   2. ser[37] = compress(shared) ++ [0,0,0,0]     (SEC1 + k=0 index)
//   3. hash    = SHA256("BIP0352/SharedSecret" || ser)  (tagged hash midstate)
//   4. out_pt  = hash × G                          (scalar_mul_generator_windowed)
//   5. cand    = out_pt + spend_point              (jacobian_add_mixed)
//   6. prefix  = upper 64 bits of cand.x           (Jacobian → affine → extract)
//
// Buffers:
//   0: device const AffinePoint* tweak_points  — N decompressed tweak points
//   1: constant Scalar256&       scan_scalar   — scan private key as Scalar256
//   2: device const AffinePoint* spend_point   — spend public key (1 point)
//   3: device ulong*             prefixes      — N × 8-byte output prefix
//   4: constant uint&            count         — N
// =============================================================================

constant uint BIP352_SHAREDSECRET_MIDSTATE[8] = {
    0x88831537U, 0x5127079bU, 0x69c2137bU, 0xab0303e6U,
    0x98fa21faU, 0x4a888523U, 0xbd99daabU, 0xf25e5e0aU
};

kernel void bip352_scan_pipeline(
    device const AffinePoint* tweak_points [[buffer(0)]],
    constant Scalar256&       scan_scalar  [[buffer(1)]],
    device const AffinePoint* spend_point  [[buffer(2)]],
    device ulong*             prefixes     [[buffer(3)]],
    constant uint&            count        [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    // Phase 1: shared_secret = scan_scalar × tweak_points[tid]
    // Copy constant-address-space scalar to thread-local so scalar_mul_glv
    // (which takes `thread const Scalar256&`) can accept it.
    AffinePoint tweak = tweak_points[tid];
    thread Scalar256 local_scan_scalar = scan_scalar;
    JacobianPoint shared = scalar_mul_glv(tweak, local_scan_scalar);
    if (shared.infinity != 0) { prefixes[tid] = 0; return; }

    // Phase 2: serialize to SEC1 compressed + 4 zero bytes (output index k=0)
    AffinePoint shared_aff = jacobian_to_affine(shared);
    uchar x_bytes[32], y_bytes[32];
    field_to_bytes(shared_aff.x, x_bytes);
    field_to_bytes(shared_aff.y, y_bytes);

    uchar ser[37];
    ser[0] = (y_bytes[31] & 1u) ? 0x03 : 0x02;
    for (int i = 0; i < 32; i++) ser[1 + i] = x_bytes[i];
    ser[33] = 0; ser[34] = 0; ser[35] = 0; ser[36] = 0;

    // Phase 3: tagged SHA-256 with precomputed BIP0352/SharedSecret midstate
    SHA256Ctx sha_ctx;
    for (int i = 0; i < 8; i++) sha_ctx.h[i] = BIP352_SHAREDSECRET_MIDSTATE[i];
    sha_ctx.buf_len = 0;
    sha_ctx.total_len_lo = 64; // midstate already consumed one 64-byte tag block
    sha_ctx.total_len_hi = 0;
    sha256_update(sha_ctx, ser, 37);
    uchar hash[32];
    sha256_final(sha_ctx, hash);

    // Phase 4: hash_scalar × G
    Scalar256 hs = scalar_from_bytes(hash);
    JacobianPoint out_pt = scalar_mul_generator_windowed(hs);

    // Phase 5: cand = out_pt + spend_point[0]
    AffinePoint spend = spend_point[0];
    JacobianPoint cand = jacobian_add_mixed(out_pt, spend);
    if (cand.infinity != 0) { prefixes[tid] = 0; return; }

    // Phase 6: extract upper 64 bits of cand.x (Jacobian → affine → BE bytes)
    AffinePoint cand_aff = jacobian_to_affine(cand);
    uchar cx[32];
    field_to_bytes(cand_aff.x, cx);
    ulong prefix = 0;
    for (int i = 0; i < 8; i++) prefix = (prefix << 8) | ulong(cx[i]);
    prefixes[tid] = prefix;
}

// BIP-352 scan pipeline — compressed pubkey variant (GPU-side decompress)
kernel void bip352_scan_pipeline_compressed(
    device const uchar* tweak_pubkeys33 [[buffer(0)]],
    constant Scalar256&       scan_scalar     [[buffer(1)]],
    device const uchar* spend_pubkey33  [[buffer(2)]],
    device ulong*             prefixes        [[buffer(3)]],
    constant uint&            count           [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    // Decompress tweak pubkey on GPU
    JacobianPoint tweak_jac;
    if (!lbtc_point_from_compressed(tweak_pubkeys33 + tid * 33, tweak_jac)) {
        prefixes[tid] = 0; return;
    }
    AffinePoint tweak; tweak.x = tweak_jac.x; tweak.y = tweak_jac.y;

    // Decompress spend pubkey on GPU
    JacobianPoint spend_jac;
    if (!lbtc_point_from_compressed(spend_pubkey33, spend_jac)) {
        prefixes[tid] = 0; return;
    }
    AffinePoint spend; spend.x = spend_jac.x; spend.y = spend_jac.y;

    // Phase 1: shared = scan_scalar × tweak
    thread Scalar256 local_scan_scalar = scan_scalar;
    JacobianPoint shared = scalar_mul_glv(tweak, local_scan_scalar);
    if (shared.infinity != 0) { prefixes[tid] = 0; return; }

    // Phase 2: serialize shared secret
    AffinePoint shared_aff = jacobian_to_affine(shared);
    uchar x_bytes[32], y_bytes[32];
    field_to_bytes(shared_aff.x, x_bytes);
    field_to_bytes(shared_aff.y, y_bytes);
    uchar ser[37];
    ser[0] = (y_bytes[31] & 1u) ? 0x03 : 0x02;
    for (int i = 0; i < 32; i++) ser[1 + i] = x_bytes[i];
    ser[33] = 0; ser[34] = 0; ser[35] = 0; ser[36] = 0;

    // Phase 3: tagged SHA-256
    SHA256Ctx sha_ctx;
    for (int i = 0; i < 8; i++) sha_ctx.h[i] = BIP352_SHAREDSECRET_MIDSTATE[i];
    sha_ctx.buf_len = 0;
    sha_ctx.total_len_lo = 64;
    sha_ctx.total_len_hi = 0;
    sha256_update(sha_ctx, ser, 37);
    uchar hash[32];
    sha256_final(sha_ctx, hash);

    // Phase 4-6: hash × G + spend → prefix
    Scalar256 hs = scalar_from_bytes(hash);
    JacobianPoint out_pt = scalar_mul_generator_windowed(hs);
    JacobianPoint cand = jacobian_add_mixed(out_pt, spend);
    if (cand.infinity != 0) { prefixes[tid] = 0; return; }
    AffinePoint cand_aff = jacobian_to_affine(cand);
    uchar cx[32];
    field_to_bytes(cand_aff.x, cx);
    ulong prefix = 0;
    for (int i = 0; i < 8; i++) prefix = (prefix << 8) | ulong(cx[i]);
    prefixes[tid] = prefix;
}

// =============================================================================
// BIP-352 multi-spend-key scan (GitHub issue #335)
// =============================================================================
// Generalizes bip352_scan_pipeline_compressed to n_spend candidate spend
// public keys (e.g. base spend key + change-label-derived spend keys,
// precomputed on the CPU by the caller -- this shader has no BIP-352 label
// semantics). Phases 1-4 (ECDH via scalar_mul_glv, tagged hash, hash×G) run
// EXACTLY ONCE per thread/tweak, identical to the single-spend kernel above;
// only the final mixed point add + prefix extraction repeats, once per
// spend-key candidate. spend_points/spend_valid are precomputed once (not
// per tweak) by bip352_decompress_points_kernel below.
//
// Buffers:
//   0: device const uchar*       tweak_pubkeys33 — N × 33-byte compressed
//   1: constant Scalar256&       scan_scalar     — scan private key
//   2: device const AffinePoint* spend_points    — n_spend, pre-decompressed
//   3: device const uchar*       spend_valid     — n_spend, 1=ok 0=invalid
//   4: constant uint&            n_spend         — spend candidate count
//   5: device ulong*             prefixes        — N × n_spend, row-major
//                                                   (tweak-major)
//   6: constant uint&            count           — N (tweak count)
// =============================================================================

kernel void bip352_decompress_points_kernel(
    device const uchar* pubkeys33     [[buffer(0)]],
    device AffinePoint* out_points    [[buffer(1)]],
    device uchar*       out_valid     [[buffer(2)]],
    constant uint&       count        [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    JacobianPoint p;
    if (lbtc_point_from_compressed(pubkeys33 + tid * 33, p)) {
        out_points[tid].x = p.x;
        out_points[tid].y = p.y;
        out_valid[tid] = 1;
    } else {
        out_valid[tid] = 0;
    }
}

kernel void bip352_scan_pipeline_compressed_multispend(
    device const uchar*       tweak_pubkeys33 [[buffer(0)]],
    constant Scalar256&       scan_scalar     [[buffer(1)]],
    device const AffinePoint* spend_points    [[buffer(2)]],
    device const uchar*       spend_valid     [[buffer(3)]],
    constant uint&            n_spend         [[buffer(4)]],
    device ulong*             prefixes        [[buffer(5)]],
    constant uint&            count           [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    device ulong* row = prefixes + (ulong)tid * (ulong)n_spend;

    // Decompress tweak pubkey on GPU
    JacobianPoint tweak_jac;
    if (!lbtc_point_from_compressed(tweak_pubkeys33 + tid * 33, tweak_jac)) {
        for (uint j = 0; j < n_spend; j++) row[j] = 0;
        return;
    }
    AffinePoint tweak; tweak.x = tweak_jac.x; tweak.y = tweak_jac.y;

    // Phase 1: shared = scan_scalar × tweak -- ONCE per tweak.
    thread Scalar256 local_scan_scalar = scan_scalar;
    JacobianPoint shared = scalar_mul_glv(tweak, local_scan_scalar);
    if (shared.infinity != 0) {
        for (uint j = 0; j < n_spend; j++) row[j] = 0;
        return;
    }

    // Phase 2: serialize shared secret -- ONCE per tweak.
    AffinePoint shared_aff = jacobian_to_affine(shared);
    uchar x_bytes[32], y_bytes[32];
    field_to_bytes(shared_aff.x, x_bytes);
    field_to_bytes(shared_aff.y, y_bytes);
    uchar ser[37];
    ser[0] = (y_bytes[31] & 1u) ? 0x03 : 0x02;
    for (int i = 0; i < 32; i++) ser[1 + i] = x_bytes[i];
    ser[33] = 0; ser[34] = 0; ser[35] = 0; ser[36] = 0;

    // Phase 3: tagged SHA-256 -- ONCE per tweak.
    SHA256Ctx sha_ctx;
    for (int i = 0; i < 8; i++) sha_ctx.h[i] = BIP352_SHAREDSECRET_MIDSTATE[i];
    sha_ctx.buf_len = 0;
    sha_ctx.total_len_lo = 64;
    sha_ctx.total_len_hi = 0;
    sha256_update(sha_ctx, ser, 37);
    uchar hash[32];
    sha256_final(sha_ctx, hash);

    // Phase 4: hash × G -- ONCE per tweak.
    Scalar256 hs = scalar_from_bytes(hash);
    JacobianPoint out_pt = scalar_mul_generator_windowed(hs);

    // Phase 5-6: per spend-key candidate -- one mixed add + prefix extract.
    for (uint j = 0; j < n_spend; j++) {
        if (!spend_valid[j]) { row[j] = 0; continue; }
        AffinePoint spend = spend_points[j];
        JacobianPoint cand = jacobian_add_mixed(out_pt, spend);
        if (cand.infinity != 0) { row[j] = 0; continue; }
        AffinePoint cand_aff = jacobian_to_affine(cand);
        uchar cx[32];
        field_to_bytes(cand_aff.x, cx);
        ulong prefix = 0;
        for (int i = 0; i < 8; i++) prefix = (prefix << 8) | ulong(cx[i]);
        row[j] = prefix;
    }
}

// =============================================================================
// ECDSA SNARK Witness Batch
// =============================================================================
// Computes one 760-byte foreign-field PLONK witness record per thread.
// Record layout (identical to CUDA and OpenCL):
//   11 × 32 bytes (msg, r, s, pub_x, pub_y, s_inv, u1, u2, rx, ry, rx_mod_n)
//   10 × 5 × 8 bytes (52-bit foreign-field limbs for each of the above scalars)
//   1 × 4 bytes (valid flag) + 1 × 4 bytes (padding) = 760 bytes total
//
// Buffers:
//   0: device const uchar* msg_hashes  — N × 32 bytes (BE SHA-256)
//   1: device const uchar* pubkeys64   — N × 64 bytes (x‖y big-endian, decompressed)
//   2: device const uchar* sigs64      — N × 64 bytes (r‖s big-endian)
//   3: device uchar*       out_flat    — N × 760 bytes
//   4: constant uint&      count       — N
// =============================================================================

// Helper: Scalar256 → 5 × 52-bit foreign-field limbs (ulong each).
inline void scalar_to_ff_limbs(thread const Scalar256 &s, thread ulong out[5]) {
    // Reconstruct 4 × ulong LE from 8 × uint LE Metal limbs
    ulong w0 = ulong(s.limbs[0]) | (ulong(s.limbs[1]) << 32);
    ulong w1 = ulong(s.limbs[2]) | (ulong(s.limbs[3]) << 32);
    ulong w2 = ulong(s.limbs[4]) | (ulong(s.limbs[5]) << 32);
    ulong w3 = ulong(s.limbs[6]) | (ulong(s.limbs[7]) << 32);
    const ulong M52 = (1UL << 52) - 1UL;
    out[0] =  w0                          & M52;
    out[1] = ((w0 >> 52) | (w1 << 12))   & M52;
    out[2] = ((w1 >> 40) | (w2 << 24))   & M52;
    out[3] = ((w2 >> 28) | (w3 << 36))   & M52;
    out[4] =   w3 >> 16;
}

// Helper: 32 BE bytes → 5 × 52-bit foreign-field limbs (ulong each).
inline void be32_to_ff_limbs(thread const uchar be[32], thread ulong out[5]) {
    ulong w[4];
    for (int i = 0; i < 4; i++) {
        ulong v = 0;
        int base = (3 - i) * 8;
        for (int b = 0; b < 8; b++) v = (v << 8) | ulong(be[base + b]);
        w[i] = v;
    }
    const ulong M52 = (1UL << 52) - 1UL;
    out[0] =  w[0]                          & M52;
    out[1] = ((w[0] >> 52) | (w[1] << 12)) & M52;
    out[2] = ((w[1] >> 40) | (w[2] << 24)) & M52;
    out[3] = ((w[2] >> 28) | (w[3] << 36)) & M52;
    out[4] =   w[3] >> 16;
}

// Helper: write uint at a byte offset into a device buffer.
inline void write_u32_le(device uchar* buf, uint offset, int val) {
    uint v = uint(val);
    buf[offset+0] = uchar(v & 0xFFu);
    buf[offset+1] = uchar((v >> 8) & 0xFFu);
    buf[offset+2] = uchar((v >> 16) & 0xFFu);
    buf[offset+3] = uchar((v >> 24) & 0xFFu);
}

// Helper: write ulong FF limbs at byte offset (LE 8 bytes each limb).
inline void write_ff_limbs(device uchar* buf, uint offset, thread ulong limbs[5]) {
    for (int i = 0; i < 5; i++) {
        ulong v = limbs[i];
        for (int b = 0; b < 8; b++) buf[offset + i*8 + b] = uchar((v >> (b*8)) & 0xFFu);
    }
}

kernel void ecdsa_snark_witness_batch(
    device const uchar* msg_hashes  [[buffer(0)]],
    device const uchar* pubkeys64   [[buffer(1)]],
    device const uchar* sigs64      [[buffer(2)]],
    device       uchar* out_flat    [[buffer(3)]],
    constant uint&      count       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    // Output record: 760 bytes starting at tid*760
    const uint rec_off = tid * 760u;

    // -- zero the record (valid=0 by default) --
    for (uint i = 0; i < 760u; i++) out_flat[rec_off + i] = 0;

    // -- load message hash (32 BE bytes) --
    uchar msg[32];
    for (int i = 0; i < 32; i++) msg[i] = msg_hashes[tid * 32 + i];

    // -- load sig r and s (each 32 BE bytes) --
    uchar r_be[32], s_be[32];
    for (int i = 0; i < 32; i++) {
        r_be[i] = sigs64[tid * 64 + i];
        s_be[i] = sigs64[tid * 64 + 32 + i];
    }
    Scalar256 sig_r = scalar_from_bytes(r_be);
    Scalar256 sig_s = scalar_from_bytes(s_be);
    if (scalar256_is_zero(sig_r) || scalar256_is_zero(sig_s)) return;

    // -- load decompressed pubkey (64 BE bytes: x‖y) --
    uchar pub_x_be[32], pub_y_be[32];
    for (int i = 0; i < 32; i++) {
        pub_x_be[i] = pubkeys64[tid * 64 + i];
        pub_y_be[i] = pubkeys64[tid * 64 + 32 + i];
    }
    AffinePoint pub_aff;
    // Load x limbs from BE bytes (LE limb order: limbs[0]=LSW, limbs[7]=MSW)
    for (int i = 0; i < 8; i++) {
        int base = (7 - i) * 4;
        pub_aff.x.limbs[i] = (uint(pub_x_be[base])   << 24) |
                              (uint(pub_x_be[base+1]) << 16) |
                              (uint(pub_x_be[base+2]) << 8)  |
                              (uint(pub_x_be[base+3]));
        pub_aff.y.limbs[i] = (uint(pub_y_be[base])   << 24) |
                              (uint(pub_y_be[base+1]) << 16) |
                              (uint(pub_y_be[base+2]) << 8)  |
                              (uint(pub_y_be[base+3]));
    }
    // pub_aff is a valid non-infinity point (AffinePoint has no infinity field).

    // -- witness scalars: z, s_inv, u1, u2 --
    // Public signature, pubkey and message: variable-time inversions.
    Scalar256 z     = scalar_from_bytes(msg);
    Scalar256 s_inv = scalar_inv_var(sig_s);
    Scalar256 u1    = scalar_mul_mod_n(z,     s_inv);
    Scalar256 u2    = scalar_mul_mod_n(sig_r, s_inv);

    // -- R = u1·G + u2·Q using separate muls + jacobian_add --
    AffinePoint G  = generator_affine();
    JacobianPoint u1G = scalar_mul_glv(G,       u1);
    JacobianPoint u2Q = scalar_mul_glv(pub_aff, u2);
    JacobianPoint R   = jacobian_add(u1G, u2Q);
    if (R.infinity != 0) return;

    // -- R affine --
    AffinePoint R_aff = jacobian_to_affine_var(R);
    uchar rx[32], ry[32];
    field_to_bytes(R_aff.x, rx);
    field_to_bytes(R_aff.y, ry);

    // -- result_x mod n = scalar parse of rx --
    Scalar256 v = scalar_from_bytes(rx);
    uchar rx_mod_n[32];
    scalar_to_bytes(v, rx_mod_n);

    // -- validity: v == sig_r --
    bool valid = scalar256_eq(v, sig_r);

    // ---- serialize into flat 760-byte record ----
    // bytes 0-31:   msg
    for (int i = 0; i < 32; i++) out_flat[rec_off +   0 + i] = msg[i];
    // bytes 32-63:  sig_r
    for (int i = 0; i < 32; i++) out_flat[rec_off +  32 + i] = r_be[i];
    // bytes 64-95:  sig_s
    for (int i = 0; i < 32; i++) out_flat[rec_off +  64 + i] = s_be[i];
    // bytes 96-127: pub_x
    for (int i = 0; i < 32; i++) out_flat[rec_off +  96 + i] = pub_x_be[i];
    // bytes 128-159: pub_y
    for (int i = 0; i < 32; i++) out_flat[rec_off + 128 + i] = pub_y_be[i];
    // bytes 160-191: s_inv
    uchar s_inv_bytes[32]; scalar_to_bytes(s_inv, s_inv_bytes);
    for (int i = 0; i < 32; i++) out_flat[rec_off + 160 + i] = s_inv_bytes[i];
    // bytes 192-223: u1
    uchar u1_bytes[32]; scalar_to_bytes(u1, u1_bytes);
    for (int i = 0; i < 32; i++) out_flat[rec_off + 192 + i] = u1_bytes[i];
    // bytes 224-255: u2
    uchar u2_bytes[32]; scalar_to_bytes(u2, u2_bytes);
    for (int i = 0; i < 32; i++) out_flat[rec_off + 224 + i] = u2_bytes[i];
    // bytes 256-287: result_x
    for (int i = 0; i < 32; i++) out_flat[rec_off + 256 + i] = rx[i];
    // bytes 288-319: result_y
    for (int i = 0; i < 32; i++) out_flat[rec_off + 288 + i] = ry[i];
    // bytes 320-351: result_x_mod_n
    for (int i = 0; i < 32; i++) out_flat[rec_off + 352 - 32 + i] = rx_mod_n[i];

    // 10 foreign-field limb arrays × 5 × 8 bytes = 400 bytes, offset 352..751
    // Each array is exactly 40 bytes (5 × ulong) with step = 40.
    ulong lmb[5];
    scalar_to_ff_limbs(sig_r,  lmb); write_ff_limbs(out_flat, rec_off + 352, lmb); // [0]
    scalar_to_ff_limbs(sig_s,  lmb); write_ff_limbs(out_flat, rec_off + 392, lmb); // [1]
    be32_to_ff_limbs(pub_x_be, lmb); write_ff_limbs(out_flat, rec_off + 432, lmb); // [2]
    be32_to_ff_limbs(pub_y_be, lmb); write_ff_limbs(out_flat, rec_off + 472, lmb); // [3]
    scalar_to_ff_limbs(s_inv,  lmb); write_ff_limbs(out_flat, rec_off + 512, lmb); // [4]
    scalar_to_ff_limbs(u1,     lmb); write_ff_limbs(out_flat, rec_off + 552, lmb); // [5]
    scalar_to_ff_limbs(u2,     lmb); write_ff_limbs(out_flat, rec_off + 592, lmb); // [6]
    be32_to_ff_limbs(rx,       lmb); write_ff_limbs(out_flat, rec_off + 632, lmb); // [7]
    be32_to_ff_limbs(ry,       lmb); write_ff_limbs(out_flat, rec_off + 672, lmb); // [8]
    be32_to_ff_limbs(rx_mod_n, lmb); write_ff_limbs(out_flat, rec_off + 712, lmb); // [9]
    // bytes 752-755: valid (int32 LE)
    write_u32_le(out_flat, rec_off + 752, valid ? 1 : 0);
    // bytes 756-759: _pad (already zero)
    // Total record size: 352 + 400 + 8 = 760 bytes ✓
}

// ecdsa_snark_witness_batch_compressed — GPU-side pubkey decompression variant
kernel void ecdsa_snark_witness_batch_compressed(
    device const uchar* msg_hashes  [[buffer(0)]],
    device const uchar* pubkeys33   [[buffer(1)]],
    device const uchar* sigs64      [[buffer(2)]],
    device       uchar* out_flat    [[buffer(3)]],
    constant uint&      count       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    const uint rec_off = tid * 760u;
    for (uint i = 0; i < 760u; i++) out_flat[rec_off + i] = 0;

    // Load message
    uchar msg[32];
    for (int i = 0; i < 32; i++) msg[i] = msg_hashes[tid * 32 + i];

    // Load sig r,s
    uchar r_be[32], s_be[32];
    for (int i = 0; i < 32; i++) {
        r_be[i] = sigs64[tid * 64 + i];
        s_be[i] = sigs64[tid * 64 + 32 + i];
    }
    Scalar256 sig_r = scalar_from_bytes(r_be);
    Scalar256 sig_s = scalar_from_bytes(s_be);
    if (scalar256_is_zero(sig_r) || scalar256_is_zero(sig_s)) return;

    // Decompress pubkey on GPU (33-byte SEC1 → JacobianPoint)
    JacobianPoint pub_jac;
    if (!lbtc_point_from_compressed(pubkeys33 + tid * 33, pub_jac)) return;

    // Convert Jacobian → Affine for snark witness. The witness is computed
    // from a public signature, pubkey and message, so the inversions below
    // use the variable-time SafeGCD (the parsed key has Z == 1: no inversion).
    AffinePoint pub_aff = jacobian_to_affine_var(pub_jac);

    // Continue with witness computation (same as original kernel from here)
    uchar pub_x_be[32], pub_y_be[32];
    field_to_bytes(pub_aff.x, pub_x_be);
    field_to_bytes(pub_aff.y, pub_y_be);

    // -- witness scalars: z, s_inv, u1, u2 --
    Scalar256 z     = scalar_from_bytes(msg);
    Scalar256 s_inv = scalar_inv_var(sig_s);
    Scalar256 u1    = scalar_mul_mod_n(z,     s_inv);
    Scalar256 u2    = scalar_mul_mod_n(sig_r, s_inv);

    // -- R = u1·G + u2·Q --
    AffinePoint G  = generator_affine();
    JacobianPoint u1G = scalar_mul_glv(G,       u1);
    JacobianPoint u2Q = scalar_mul_glv(pub_aff, u2);
    JacobianPoint R   = jacobian_add(u1G, u2Q);
    if (R.infinity != 0) return;

    AffinePoint R_aff = jacobian_to_affine_var(R);
    uchar rx[32], ry[32];
    field_to_bytes(R_aff.x, rx);
    field_to_bytes(R_aff.y, ry);

    Scalar256 rx_scalar = scalar_from_bytes(rx);
    bool valid = scalar256_eq(rx_scalar, sig_r);
    if (!valid) return;

    // rx_mod_n via scalar_from_bytes (already reduced mod n)
    uchar rx_mod_n[32];
    scalar_to_bytes(rx_scalar, rx_mod_n);

    // ---- serialize into flat 760-byte record ----
    // bytes 0-31:   msg
    for (int i = 0; i < 32; i++) out_flat[rec_off +   0 + i] = msg[i];
    // bytes 32-63:  sig_r
    for (int i = 0; i < 32; i++) out_flat[rec_off +  32 + i] = r_be[i];
    // bytes 64-95:  sig_s
    for (int i = 0; i < 32; i++) out_flat[rec_off +  64 + i] = s_be[i];
    // bytes 96-127: pub_x
    for (int i = 0; i < 32; i++) out_flat[rec_off +  96 + i] = pub_x_be[i];
    // bytes 128-159: pub_y
    for (int i = 0; i < 32; i++) out_flat[rec_off + 128 + i] = pub_y_be[i];
    // bytes 160-191: s_inv
    uchar s_inv_bytes[32]; scalar_to_bytes(s_inv, s_inv_bytes);
    for (int i = 0; i < 32; i++) out_flat[rec_off + 160 + i] = s_inv_bytes[i];
    // bytes 192-223: u1
    uchar u1_bytes[32]; scalar_to_bytes(u1, u1_bytes);
    for (int i = 0; i < 32; i++) out_flat[rec_off + 192 + i] = u1_bytes[i];
    // bytes 224-255: u2
    uchar u2_bytes[32]; scalar_to_bytes(u2, u2_bytes);
    for (int i = 0; i < 32; i++) out_flat[rec_off + 224 + i] = u2_bytes[i];
    // bytes 256-287: R.x
    for (int i = 0; i < 32; i++) out_flat[rec_off + 256 + i] = rx[i];
    // bytes 288-319: R.y
    for (int i = 0; i < 32; i++) out_flat[rec_off + 288 + i] = ry[i];
    // bytes 320-351: result_x_mod_n
    for (int i = 0; i < 32; i++) out_flat[rec_off + 352 - 32 + i] = rx_mod_n[i];

    // 10 foreign-field limb arrays × 5 × 8 bytes = 400 bytes, offset 352..751
    ulong lmb[5];
    scalar_to_ff_limbs(sig_r,  lmb); write_ff_limbs(out_flat, rec_off + 352, lmb); // [0]
    scalar_to_ff_limbs(sig_s,  lmb); write_ff_limbs(out_flat, rec_off + 392, lmb); // [1]
    be32_to_ff_limbs(pub_x_be, lmb); write_ff_limbs(out_flat, rec_off + 432, lmb); // [2]
    be32_to_ff_limbs(pub_y_be, lmb); write_ff_limbs(out_flat, rec_off + 472, lmb); // [3]
    scalar_to_ff_limbs(s_inv,  lmb); write_ff_limbs(out_flat, rec_off + 512, lmb); // [4]
    scalar_to_ff_limbs(u1,     lmb); write_ff_limbs(out_flat, rec_off + 552, lmb); // [5]
    scalar_to_ff_limbs(u2,     lmb); write_ff_limbs(out_flat, rec_off + 592, lmb); // [6]
    be32_to_ff_limbs(rx,       lmb); write_ff_limbs(out_flat, rec_off + 632, lmb); // [7]
    be32_to_ff_limbs(ry,       lmb); write_ff_limbs(out_flat, rec_off + 672, lmb); // [8]
    be32_to_ff_limbs(rx_mod_n, lmb); write_ff_limbs(out_flat, rec_off + 712, lmb); // [9]
    // bytes 752-755: valid (int32 LE)
    write_u32_le(out_flat, rec_off + 752, valid ? 1 : 0);
    // bytes 756-759: _pad (already zero)
    // Total record size: 352 + 400 + 8 = 760 bytes ✓
}

// =============================================================================
// BIP-340 Schnorr SNARK witness batch (eprint 2025/695)
// Output: 472-byte flat records, one per thread.
// Layout: msg[32] sig_r[32] sig_s[32] pub_x[32] r_y[32] pub_y[32] e[32]
//         + 6×40-byte FF-limb blocks + valid(4) + _pad(4)
// =============================================================================

kernel void schnorr_snark_witness_batch(
    device const uchar* msgs32      [[buffer(0)]],  // count × 32 bytes
    device const uchar* pubkeys_x32 [[buffer(1)]],  // count × 32 bytes (x-only)
    device const uchar* sigs64      [[buffer(2)]],  // count × 64 bytes (r||s)
    device       uchar* out_flat    [[buffer(3)]],
    constant uint&      count       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;

    const uint rec_off = tid * 472u;
    for (uint i = 0; i < 472u; i++) out_flat[rec_off + i] = 0;

    // Load inputs
    uchar msg[32], pub_x[32], r_be[32], s_be[32];
    for (int i = 0; i < 32; i++) msg[i]   = msgs32[tid * 32 + i];
    for (int i = 0; i < 32; i++) pub_x[i] = pubkeys_x32[tid * 32 + i];
    for (int i = 0; i < 32; i++) r_be[i]  = sigs64[tid * 64 + i];
    for (int i = 0; i < 32; i++) s_be[i]  = sigs64[tid * 64 + 32 + i];

    // Validate r < p (secp256k1 field prime)
    // p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
    const uchar P_BYTES[32] = {
        0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,
        0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,
        0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,
        0xFF,0xFF,0xFF,0xFE, 0xFF,0xFF,0xFC,0x2F
    };
    bool r_valid = false;
    for (int i = 0; i < 32; i++) {
        if (r_be[i] < P_BYTES[i]) { r_valid = true;  break; }
        if (r_be[i] > P_BYTES[i]) { r_valid = false; break; }
    }
    if (!r_valid) return;

    // Validate s in [1, n-1] (secp256k1 group order)
    // n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    bool s_nonzero = false;
    for (int i = 0; i < 32; i++) if (s_be[i] != 0) { s_nonzero = true; break; }
    if (!s_nonzero) return;

    const uchar N_BYTES[32] = {
        0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFF,
        0xFF,0xFF,0xFF,0xFF, 0xFF,0xFF,0xFF,0xFE,
        0xBA,0xAE,0xDC,0xE6, 0xAF,0x48,0xA0,0x3B,
        0xBF,0xD2,0x5E,0x8C, 0xD0,0x36,0x41,0x41
    };
    bool s_valid = false;
    for (int i = 0; i < 32; i++) {
        if (s_be[i] < N_BYTES[i]) { s_valid = true;  break; }
        if (s_be[i] > N_BYTES[i]) { s_valid = false; break; }
    }
    if (!s_valid) return;

    // lift_x(pub_x) → pub_y (even Y, BIP-340)
    JacobianPoint P;
    if (!lift_x(pub_x, P)) return;
    uchar pub_y[32];
    field_to_bytes(P.y, pub_y);

    // lift_x(sig_r) → r_y (even Y, BIP-340)
    JacobianPoint R;
    if (!lift_x(r_be, R)) return;
    uchar r_y[32];
    field_to_bytes(R.y, r_y);

    // Challenge e = tagged_hash("BIP0340/challenge", r_be || pub_x || msg)
    uchar challenge_in[96];
    for (int i = 0; i < 32; i++) challenge_in[i]      = r_be[i];
    for (int i = 0; i < 32; i++) challenge_in[32 + i] = pub_x[i];
    for (int i = 0; i < 32; i++) challenge_in[64 + i] = msg[i];
    uchar e_hash[32];
    tagged_hash_fast(2 /* BIP340_TAG_CHALLENGE */, challenge_in, 96, e_hash);

    // Serialize 472-byte flat record
    // bytes 0-31: msg
    for (int i = 0; i < 32; i++) out_flat[rec_off +   0 + i] = msg[i];
    // bytes 32-63: sig_r
    for (int i = 0; i < 32; i++) out_flat[rec_off +  32 + i] = r_be[i];
    // bytes 64-95: sig_s
    for (int i = 0; i < 32; i++) out_flat[rec_off +  64 + i] = s_be[i];
    // bytes 96-127: pub_x
    for (int i = 0; i < 32; i++) out_flat[rec_off +  96 + i] = pub_x[i];
    // bytes 128-159: r_y
    for (int i = 0; i < 32; i++) out_flat[rec_off + 128 + i] = r_y[i];
    // bytes 160-191: pub_y
    for (int i = 0; i < 32; i++) out_flat[rec_off + 160 + i] = pub_y[i];
    // bytes 192-223: e
    for (int i = 0; i < 32; i++) out_flat[rec_off + 192 + i] = e_hash[i];

    // 6 foreign-field limb arrays × 40 bytes = 240 bytes (bytes 224..463)
    Scalar256 sig_s = scalar_from_bytes(s_be);
    ulong lmb[5];
    be32_to_ff_limbs(r_be,    lmb); write_ff_limbs(out_flat, rec_off + 224, lmb); // sig_r
    scalar_to_ff_limbs(sig_s, lmb); write_ff_limbs(out_flat, rec_off + 264, lmb); // sig_s
    be32_to_ff_limbs(pub_x,   lmb); write_ff_limbs(out_flat, rec_off + 304, lmb); // pub_x
    be32_to_ff_limbs(r_y,     lmb); write_ff_limbs(out_flat, rec_off + 344, lmb); // r_y
    be32_to_ff_limbs(pub_y,   lmb); write_ff_limbs(out_flat, rec_off + 384, lmb); // pub_y
    be32_to_ff_limbs(e_hash,  lmb); write_ff_limbs(out_flat, rec_off + 424, lmb); // e

    // bytes 464-467: valid = 1 (LE int32)
    write_u32_le(out_flat, rec_off + 464, 1);
    // bytes 468-471: _pad (already zero)
    // Total record size: 7×32 + 6×40 + 8 = 224 + 240 + 8 = 472 bytes ✓
}

// =============================================================================
// CT Smoke Kernel -- Branchless Constant-Time Layer (Section 11)
// =============================================================================
// Exercises CT primitives, CT field/scalar/point ops, CT ECDSA sign, CT Schnorr
// sign.  All subtests run on thread 0; other threads return immediately.
//
// Output layout (out[0..3]):
//   out[0]: CT mask primitives (0 = pass)
//   out[1]: CT cmov / cswap    (0 = pass)
//   out[2]: CT ECDSA sign+verify with privkey=1 (0 = pass)
//   out[3]: CT Schnorr sign+verify with privkey=1 (0 = pass)
// =============================================================================

// SHA-256("test")
constant uchar CT_SMOKE_MSG[32] = {
    0x9f, 0x86, 0xd0, 0x81, 0x88, 0x4c, 0x7d, 0x65,
    0x9a, 0x2f, 0xea, 0xa0, 0xc5, 0x5a, 0xd0, 0x15,
    0xa3, 0xbf, 0x4f, 0x1b, 0x2b, 0x0b, 0x82, 0x2c,
    0xd1, 0x5d, 0x6c, 0x15, 0xb0, 0xf0, 0x0a, 0x08
};

constant uchar CT_SMOKE_AUX[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

kernel void ct_smoke_kernel(device int* out [[buffer(0)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;

    // ---- Subtest 0: CT mask primitives ----
    {
        int fail = 0;
        uint zm0 = ct_is_zero_mask(0u);
        uint zm1 = ct_is_zero_mask(1u);
        if (zm0 != 0xFFFFFFFFu) fail |= 1;
        if (zm1 != 0u)          fail |= 1;

        uint nz0 = ct_is_nonzero_mask(0u);
        uint nz1 = ct_is_nonzero_mask(42u);
        if (nz0 != 0u)          fail |= 2;
        if (nz1 != 0xFFFFFFFFu) fail |= 2;

        uint eq0 = ct_eq_mask(7u, 7u);
        uint eq1 = ct_eq_mask(7u, 8u);
        if (eq0 != 0xFFFFFFFFu) fail |= 4;
        if (eq1 != 0u)          fail |= 4;

        if (ct_bool_to_mask(true)  != 0xFFFFFFFFu) fail |= 8;
        if (ct_bool_to_mask(false) != 0u)          fail |= 16;

        out[0] = fail;
    }

    // ---- Subtest 1: CT cmov / cswap on 8-limb arrays ----
    {
        int fail = 0;
        uint all1 = 0xFFFFFFFFu, all0 = 0u;

        uint a[8] = {1,2,3,4,5,6,7,8};
        uint b[8] = {9,10,11,12,13,14,15,16};

        // cmov: mask=all-ones -> copy b into r
        uint r[8] = {1,2,3,4,5,6,7,8};
        ct_cmov_8limb(r, b, all1);
        for (int i = 0; i < 8; ++i) if (r[i] != b[i]) { fail |= 1; break; }

        // cmov: mask=0 -> keep a
        uint r2[8] = {1,2,3,4,5,6,7,8};
        ct_cmov_8limb(r2, b, all0);
        for (int i = 0; i < 8; ++i) if (r2[i] != a[i]) { fail |= 2; break; }

        // cswap: mask=all-ones -> swap
        uint sa[8] = {1,2,3,4,5,6,7,8};
        uint sb[8] = {9,10,11,12,13,14,15,16};
        ct_cswap_8limb(sa, sb, all1);
        for (int i = 0; i < 8; ++i) {
            if (sa[i] != b[i] || sb[i] != a[i]) { fail |= 4; break; }
        }

        // cswap: mask=0 -> no swap
        uint ca[8] = {1,2,3,4,5,6,7,8};
        uint cb[8] = {9,10,11,12,13,14,15,16};
        ct_cswap_8limb(ca, cb, all0);
        for (int i = 0; i < 8; ++i) {
            if (ca[i] != a[i] || cb[i] != b[i]) { fail |= 8; break; }
        }

        out[1] = fail;
    }

    // ---- Subtest 2: CT ECDSA sign (privkey=1) + fast-path verify ----
    {
        // privkey = scalar 1 (little-endian 8x32: limbs[0]=1, rest 0)
        Scalar256 priv;
        for (int i = 0; i < 8; ++i) priv.limbs[i] = 0;
        priv.limbs[0] = 1u;

        uchar msg_hash[32];
        for (int i = 0; i < 32; ++i) msg_hash[i] = CT_SMOKE_MSG[i];

        Scalar256 r_out, s_out;
        bool sign_ok = ct_ecdsa_sign_metal(msg_hash, priv, r_out, s_out);
        if (!sign_ok) { out[2] = 1; }
        else {
            // Derive pubkey = 1*G via CT
            CTJacobianPoint pub_ct = ct_generator_mul_metal(priv);
            JacobianPoint pub_jac = ct_to_jacobian(pub_ct);
            AffinePoint pub = jacobian_to_affine(pub_jac);

            // Verify via fast path
            Scalar256 msg_scalar = scalar_from_bytes(msg_hash);
            bool ok = ecdsa_verify(msg_scalar, pub, r_out, s_out);
            out[2] = ok ? 0 : 2;
        }
    }

    // ---- Subtest 3: CT Schnorr sign (privkey=1) + fast-path verify ----
    {
        Scalar256 priv;
        for (int i = 0; i < 8; ++i) priv.limbs[i] = 0;
        priv.limbs[0] = 1u;

        uchar msg_bytes[32], aux_bytes[32];
        for (int i = 0; i < 32; ++i) msg_bytes[i] = CT_SMOKE_MSG[i];
        for (int i = 0; i < 32; ++i) aux_bytes[i] = CT_SMOKE_AUX[i];

        uchar sig64[64];
        bool sign_ok = ct_schnorr_sign_metal(priv, msg_bytes, aux_bytes, sig64);
        if (!sign_ok) { out[3] = 1; }
        else {
            // xonly pubkey via CT
            FieldElement pub_x = ct_schnorr_pubkey_metal(priv);
            uchar pub_x_bytes[32];
            field_to_bytes(pub_x, pub_x_bytes);

            // Reconstruct SchnorrSignature from raw bytes
            SchnorrSignature ssig;
            for (int i = 0; i < 32; ++i) ssig.r[i] = sig64[i];
            uchar s_bytes[32];
            for (int i = 0; i < 32; ++i) s_bytes[i] = sig64[32 + i];
            ssig.s = scalar_from_bytes(s_bytes);

            bool ok = schnorr_verify(pub_x_bytes, msg_bytes, ssig);
            out[3] = ok ? 0 : 2;
        }
    }
}
