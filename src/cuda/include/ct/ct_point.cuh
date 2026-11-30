#pragma once
// ============================================================================
// Constant-Time Point Arithmetic -- CUDA Device
// ============================================================================
// Side-channel resistant point operations for secp256k1.
//
// Key features:
//   - Brier-Joye complete addition (11M+6S Jac+Jac, 7M+5S Jac+Aff)
//   - Handles ALL cases: P+Q, P+P, P+O, O+Q, P+(-P)=O
//   - Mask-based infinity flag (uint64_t, not bool)
//   - CT table lookup (scans ALL entries)
//   - CT generator_mul / scalar_mul: GLV + Hamburg signed odd digits
//     (K_CONST transform, 5-bit groups, 16 odd multiples, accumulator seeded
//     from the first lookup) -- same recoding as the CPU scalar_mul_jac
//
// Port of: cpu/include/secp256k1/ct/point.hpp + cpu/src/ct_point.cpp
// ============================================================================

#include "ct/ct_scalar.cuh"

namespace secp256k1 {
namespace cuda {
namespace ct {

// --- CT Point Types ----------------------------------------------------------

// Jacobian point with mask-based infinity flag (not bool)
struct CTJacobianPoint {
    FieldElement x;
    FieldElement y;
    FieldElement z;
    uint64_t infinity;  // 0 = normal, 0xFFFF... = point at infinity
};

// Affine point with mask-based infinity flag
struct CTAffinePoint {
    FieldElement x;
    FieldElement y;
    uint64_t infinity;  // 0 = normal, 0xFFFF... = point at infinity
};

// --- CT Point Utilities ------------------------------------------------------

__device__ __forceinline__
void ct_point_set_infinity(CTJacobianPoint* p) {
    field_set_zero(&p->x);
    field_set_zero(&p->y);
    field_set_zero(&p->z);
    p->infinity = ~(uint64_t)0;
}

__device__ __forceinline__
CTJacobianPoint ct_point_from_jacobian(const JacobianPoint* p) {
    CTJacobianPoint r;
    r.x = p->x; r.y = p->y; r.z = p->z;
    r.infinity = bool_to_mask((uint64_t)p->infinity);
    return r;
}

__device__ __forceinline__
JacobianPoint ct_point_to_jacobian(const CTJacobianPoint* p) {
    JacobianPoint r;
    r.x = p->x; r.y = p->y; r.z = p->z;
    r.infinity = (p->infinity != 0);
    return r;
}

__device__ __forceinline__
CTJacobianPoint ct_point_from_affine(const CTAffinePoint* a) {
    CTJacobianPoint r;
    r.x = a->x; r.y = a->y;
    field_set_one(&r.z);
    r.infinity = a->infinity;
    return r;
}

// CT conditional move for CT Jacobian points
__device__ __forceinline__
void ct_point_cmov(CTJacobianPoint* r, const CTJacobianPoint* a, uint64_t mask) {
    cmov256(r->x.limbs, a->x.limbs, mask);
    cmov256(r->y.limbs, a->y.limbs, mask);
    cmov256(r->z.limbs, a->z.limbs, mask);
    cmov64(&r->infinity, a->infinity, mask);
}

// CT conditional move for CT Affine points
__device__ __forceinline__
void ct_aff_cmov(CTAffinePoint* r, const CTAffinePoint* a, uint64_t mask) {
    cmov256(r->x.limbs, a->x.limbs, mask);
    cmov256(r->y.limbs, a->y.limbs, mask);
    cmov64(&r->infinity, a->infinity, mask);
}

// CT conditional negate Y
__device__ __forceinline__
void ct_point_cneg_y(CTAffinePoint* p, uint64_t mask) {
    FieldElement neg_y;
    secp256k1::cuda::field_negate(&p->y, &neg_y);
    cmov256(p->y.limbs, neg_y.limbs, mask);
}

// CT table lookup for affine points: scans ALL entries
__device__ inline
void ct_affine_table_lookup(const CTAffinePoint* table, int count,
                            int index, CTAffinePoint* out) {
    out->x.limbs[0] = 0; out->x.limbs[1] = 0;
    out->x.limbs[2] = 0; out->x.limbs[3] = 0;
    out->y.limbs[0] = 0; out->y.limbs[1] = 0;
    out->y.limbs[2] = 0; out->y.limbs[3] = 0;
    out->infinity = 0;

    for (int i = 0; i < count; i++) {
        uint64_t m = eq_mask((uint64_t)i, (uint64_t)index);
        out->x.limbs[0] |= (table[i].x.limbs[0] & m);
        out->x.limbs[1] |= (table[i].x.limbs[1] & m);
        out->x.limbs[2] |= (table[i].x.limbs[2] & m);
        out->x.limbs[3] |= (table[i].x.limbs[3] & m);
        out->y.limbs[0] |= (table[i].y.limbs[0] & m);
        out->y.limbs[1] |= (table[i].y.limbs[1] & m);
        out->y.limbs[2] |= (table[i].y.limbs[2] & m);
        out->y.limbs[3] |= (table[i].y.limbs[3] & m);
        out->infinity   |= (table[i].infinity & m);
    }
}

// --- CT Point Doubling (4M + 4S + 2add + 2sub) --------------------------------
// Standard Jacobian doubling (same formula as fast path's jacobian_double).
// Handles identity via cmov.

__device__ inline
void ct_point_dbl(const CTJacobianPoint* p, CTJacobianPoint* r) {
    using namespace secp256k1::cuda;

    FieldElement S, M, X3, Y3, Z3, YY, YYYY, t1;

    // YY = Y^2
    field_sqr(&p->y, &YY);

    // S = 4*X*Y^2
    field_mul(&p->x, &YY, &S);
    field_add(&S, &S, &S);
    field_add(&S, &S, &S);

    // M = 3*X^2
    field_sqr(&p->x, &M);
    field_add(&M, &M, &t1);     // t1 = 2*X^2
    field_add(&M, &t1, &M);     // M = 3*X^2

    // X3 = M^2 - 2*S
    field_sqr(&M, &X3);
    field_add(&S, &S, &t1);     // t1 = 2*S
    field_sub(&X3, &t1, &X3);

    // YYYY = Y^4
    field_sqr(&YY, &YYYY);

    // Y3 = M*(S - X3) - 8*Y^4
    field_add(&YYYY, &YYYY, &t1);   // 2*Y^4
    field_add(&t1, &t1, &t1);       // 4*Y^4
    field_add(&t1, &t1, &t1);       // 8*Y^4
    field_sub(&S, &X3, &S);         // S - X3 (reuse S)
    field_mul(&M, &S, &Y3);         // M*(S - X3)
    field_sub(&Y3, &t1, &Y3);       // Y3 final

    // Z3 = 2*Y*Z
    field_mul(&p->y, &p->z, &Z3);
    field_add(&Z3, &Z3, &Z3);

    r->x = X3;
    r->y = Y3;
    r->z = Z3;
    r->infinity = p->infinity;

    // If input was infinity, cmov to identity
    CTJacobianPoint inf;
    ct_point_set_infinity(&inf);
    ct_point_cmov(r, &inf, p->infinity);
}

// --- CT Complete Addition (Jac + Aff, Brier-Joye, 7M + 5S) ------------------
// Handles ALL cases in ONE codepath: P+Q, P+P (doubling), P+O, O+Q, P+(-P)=O

__device__ inline
void ct_point_add_mixed(const CTJacobianPoint* p, const CTAffinePoint* q,
                        CTJacobianPoint* r) {
    using namespace secp256k1::cuda;

    // ZZ = Z1^2
    FieldElement zz;
    field_sqr(&p->z, &zz);

    // U1 = X1, U2 = q.x * ZZ
    FieldElement u1, u2;
    u1 = p->x;
    field_mul(&q->x, &zz, &u2);

    // S1 = Y1, S2 = q.y * ZZ * Z1
    FieldElement s1, s2;
    s1 = p->y;
    FieldElement zzz;
    field_mul(&zz, &p->z, &zzz);
    field_mul(&q->y, &zzz, &s2);

    // T = U1 + U2
    FieldElement t;
    field_add(&u1, &u2, &t);

    // M = S1 + S2
    FieldElement m;
    field_add(&s1, &s2, &m);

    // R = T^2 - U1*U2
    FieldElement t_sq, u1u2, rr;
    field_sqr(&t, &t_sq);
    field_mul(&u1, &u2, &u1u2);
    field_sub(&t_sq, &u1u2, &rr);

    // Degenerate check: M == 0 means P == -Q (doubling case)
    uint64_t m_is_zero = ct::field_is_zero(&m);

    // Ralt = degen ? 2*S1 : R
    FieldElement ralt, s1_2;
    field_add(&s1, &s1, &s1_2);
    ct_select256(ralt.limbs, s1_2.limbs, rr.limbs, m_is_zero);

    // Malt = degen ? U1-U2 : M
    FieldElement malt, u1_u2;
    field_sub(&u1, &u2, &u1_u2);
    ct_select256(malt.limbs, u1_u2.limbs, m.limbs, m_is_zero);

    // N = Malt^2
    FieldElement n;
    field_sqr(&malt, &n);

    // Q_ = -T * N
    FieldElement q_;
    field_mul(&t, &n, &q_);
    field_negate(&q_, &q_);

    // N = N^2  (Malt^4)
    FieldElement nn;
    field_sqr(&n, &nn);

    // BJ degenerate fix: zero nn when M=0 (mirror CPU fe52_cmov)
    uint64_t keep = ~m_is_zero;
    nn.limbs[0] &= keep; nn.limbs[1] &= keep;
    nn.limbs[2] &= keep; nn.limbs[3] &= keep;

    // X3 = Ralt^2 + Q_
    FieldElement x3;
    field_sqr(&ralt, &x3);
    field_add(&x3, &q_, &x3);

    // Z3 = Malt * Z1
    FieldElement z3;
    field_mul(&malt, &p->z, &z3);

    // Y3 = -(Ralt * (2*X3 + Q_) + N) / 2  (Brier-Joye unified)
    FieldElement x3_2, y3_tmp, y3;
    field_add(&x3, &x3, &x3_2);
    field_add(&x3_2, &q_, &y3_tmp);
    field_mul(&ralt, &y3_tmp, &y3);
    field_add(&y3, &nn, &y3);
    field_negate(&y3, &y3);
    field_half(&y3, &y3);

    r->x = x3;
    r->y = y3;
    r->z = z3;
    r->infinity = 0;

    // Check Z3 == 0 (means P + (-P) = O)
    uint64_t z3_zero = ct::field_is_zero(&z3);
    r->infinity = z3_zero;

    // If P was infinity, result = Q (as Jacobian)
    CTJacobianPoint q_jac;
    q_jac.x = q->x; q_jac.y = q->y;
    field_set_one(&q_jac.z);
    q_jac.infinity = q->infinity;
    ct_point_cmov(r, &q_jac, p->infinity);

    // If Q was infinity, result = P
    ct_point_cmov(r, p, q->infinity);
}

// --- CT Complete Addition (Jac + Jac, Brier-Joye, 11M + 6S) -----------------

__device__ inline
void ct_point_add(const CTJacobianPoint* p, const CTJacobianPoint* q,
                  CTJacobianPoint* r) {
    using namespace secp256k1::cuda;

    // Z1Z1 = Z1^2, Z2Z2 = Z2^2
    FieldElement z1z1, z2z2;
    field_sqr(&p->z, &z1z1);
    field_sqr(&q->z, &z2z2);

    // U1 = X1 * Z2Z2, U2 = X2 * Z1Z1
    FieldElement u1, u2;
    field_mul(&p->x, &z2z2, &u1);
    field_mul(&q->x, &z1z1, &u2);

    // S1 = Y1 * Z2Z2 * Z2, S2 = Y2 * Z1Z1 * Z1
    FieldElement s1, s2, z2z2z2, z1z1z1;
    field_mul(&z2z2, &q->z, &z2z2z2);
    field_mul(&p->y, &z2z2z2, &s1);
    field_mul(&z1z1, &p->z, &z1z1z1);
    field_mul(&q->y, &z1z1z1, &s2);

    // Z = Z1 * Z2
    FieldElement z;
    field_mul(&p->z, &q->z, &z);

    // T = U1 + U2
    FieldElement t;
    field_add(&u1, &u2, &t);

    // M = S1 + S2
    FieldElement m;
    field_add(&s1, &s2, &m);

    // R = T^2 - U1*U2
    FieldElement t_sq, u1u2, rr;
    field_sqr(&t, &t_sq);
    field_mul(&u1, &u2, &u1u2);
    field_sub(&t_sq, &u1u2, &rr);

    // Degenerate check
    uint64_t m_is_zero = ct::field_is_zero(&m);

    FieldElement ralt, s1_2;
    field_add(&s1, &s1, &s1_2);
    ct_select256(ralt.limbs, s1_2.limbs, rr.limbs, m_is_zero);

    FieldElement malt, u1_u2;
    field_sub(&u1, &u2, &u1_u2);
    ct_select256(malt.limbs, u1_u2.limbs, m.limbs, m_is_zero);

    FieldElement n;
    field_sqr(&malt, &n);

    FieldElement q_;
    field_mul(&t, &n, &q_);
    field_negate(&q_, &q_);

    FieldElement nn;
    field_sqr(&n, &nn);

    // BJ degenerate fix: zero nn when M=0 (mirror CPU fe52_cmov)
    uint64_t keep = ~m_is_zero;
    nn.limbs[0] &= keep; nn.limbs[1] &= keep;
    nn.limbs[2] &= keep; nn.limbs[3] &= keep;

    FieldElement x3;
    field_sqr(&ralt, &x3);
    field_add(&x3, &q_, &x3);

    // Z3 = Z * Malt  (note: Z = Z1*Z2, not just Z1)
    FieldElement z3;
    field_mul(&z, &malt, &z3);

    FieldElement x3_2, y3_tmp, y3;
    field_add(&x3, &x3, &x3_2);
    field_add(&x3_2, &q_, &y3_tmp);
    field_mul(&ralt, &y3_tmp, &y3);
    field_add(&y3, &nn, &y3);
    field_negate(&y3, &y3);
    field_half(&y3, &y3);

    r->x = x3;
    r->y = y3;
    r->z = z3;
    r->infinity = 0;

    uint64_t z3_zero = ct::field_is_zero(&z3);
    r->infinity = z3_zero;

    ct_point_cmov(r, q, p->infinity);
    ct_point_cmov(r, p, q->infinity);
}

// --- CT Point Negation -------------------------------------------------------

__device__ __forceinline__
void ct_point_neg(const CTJacobianPoint* p, CTJacobianPoint* r) {
    r->x = p->x;
    secp256k1::cuda::field_negate(&p->y, &r->y);
    r->z = p->z;
    r->infinity = p->infinity;
}

// --- Montgomery Batch Field Inversion ----------------------------------------
// Inverts N field elements using only 1 field_inv + 3*(N-1) field_mul.
// inputs[i] and outputs[i] may alias.

static __device__ __noinline__
void ct_batch_field_inv(const FieldElement* inputs, FieldElement* outputs, int count) {
    using namespace secp256k1::cuda;

    if (count == 0) return;
    if (count == 1) { field_inv(&inputs[0], &outputs[0]); return; }

    // Running products: prod[i] = inputs[0] * inputs[1] * ... * inputs[i]
    FieldElement products[16];  // max supported count
    products[0] = inputs[0];
    for (int i = 1; i < count; i++) {
        field_mul(&products[i - 1], &inputs[i], &products[i]);
    }

    // Single inversion of the full product
    FieldElement inv_all;
    field_inv(&products[count - 1], &inv_all);

    // Recover individual inverses right-to-left
    for (int i = count - 1; i > 0; i--) {
        field_mul(&inv_all, &products[i - 1], &outputs[i]);
        field_mul(&inv_all, &inputs[i], &inv_all);
    }
    outputs[0] = inv_all;
}

// --- CT signed-digit scalar multiplication ------------------------------------
// DPA hardening, CPU-parity signed-digit recoding. Port of scalar_mul_jac
// (src/cpu/src/ct_point.cpp): ct_signed_digit_recode (ct_scalar.cuh) maps k to
// two 130-bit values v1, v2 whose 5-bit groups are odd, nonzero digits.
// Each table holds the 16 odd multiples 1Q, 3Q, ..., 31Q (Q = P or lambda*P);
// a negative digit is applied by a CT conditional negation of y. No table
// entry is the identity and the accumulator is seeded from the first lookup,
// so no doubling or addition runs on an all-zero operand while the leading
// digits of k1/k2 are zero. ct_point_add_mixed / ct_point_add are the
// complete Brier-Joye formulas (P + Q, P + P and P + (-P) in one trace), so an
// exceptional intermediate sum is still handled.
// Per call: 125 doublings + 51 mixed additions + 52 CT 16-entry lookups.

// Precomputed odd multiples of G in affine: (2i+1)G for i = 0..15.
// Layout: [16][8] = 16 points x (4 limbs X + 4 limbs Y), limbs[0] = LSW.
// Same values as CT_SD_G_ODD (OpenCL) and CT_SD_G_ODD_METAL.
__constant__ const uint64_t CT_SD_G_ODD[16][8] = {
    // 1G
    { 0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL, 0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL,
      0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL, 0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL },
    // 3G
    { 0x8601F113BCE036F9ULL, 0xB531C845836F99B0ULL, 0x49344F85F89D5229ULL, 0xF9308A019258C310ULL,
      0x6CB9FD7584B8E672ULL, 0x6500A99934C2231BULL, 0x0FE337E62A37F356ULL, 0x388F7B0F632DE814ULL },
    // 5G
    { 0xCBA8D569B240EFE4ULL, 0xE88B84BDDC619AB7ULL, 0x55B4A7250A5C5128ULL, 0x2F8BDE4D1A072093ULL,
      0xDCA87D3AA6AC62D6ULL, 0xF788271BAB0D6840ULL, 0xD4DBA9DDA6C9C426ULL, 0xD8AC222636E5E3D6ULL },
    // 7G
    { 0xE92BDDEDCAC4F9BCULL, 0x3D419B7E0330E39CULL, 0xA398F365F2EA7A0EULL, 0x5CBDF0646E5DB4EAULL,
      0xA5082628087264DAULL, 0xA813D0B813FDE7B5ULL, 0xA3178D6D861A54DBULL, 0x6AEBCA40BA255960ULL },
    // 9G
    { 0xC35F110DFC27CCBEULL, 0xE09796974C57E714ULL, 0x09AD178A9F559ABDULL, 0xACD484E2F0C7F653ULL,
      0x05CC262AC64F9C37ULL, 0xADD888A4375F8E0FULL, 0x64380971763B61E9ULL, 0xCC338921B0A7D9FDULL },
    // 11G
    { 0xBBEC17895DA008CBULL, 0x5649980BE5C17891ULL, 0x5EF4246B70C65AACULL, 0x774AE7F858A9411EULL,
      0x301D74C9C953C61BULL, 0x372DB1E2DFF9D6A8ULL, 0x0243DD56D7B7B365ULL, 0xD984A032EB6B5E19ULL },
    // 13G
    { 0xDEEDDF8F19405AA8ULL, 0xB075FBC6610E58CDULL, 0xC7D1D205C3748651ULL, 0xF28773C2D975288BULL,
      0x29B5CB52DB03ED81ULL, 0x3A1A06DA521FA91FULL, 0x758212EB65CDAF47ULL, 0x0AB0902E8D880A89ULL },
    // 15G
    { 0x44ADBCF8E27E080EULL, 0x31E5946F3C85F79EULL, 0x5A465AE3095FF411ULL, 0xD7924D4F7D43EA96ULL,
      0xC504DC9FF6A26B58ULL, 0xEA40AF2BD896D3A5ULL, 0x83842EC228CC6DEFULL, 0x581E2872A86C72A6ULL },
    // 17G
    { 0x66E4FAA04A2D4A34ULL, 0xEB9898AE79B97687ULL, 0xA420FEE807EACF21ULL, 0xDEFDEA4CDB677750ULL,
      0xCFB199F69E56EB77ULL, 0xCED1F4A04A95C0F6ULL, 0xE997B0EAD2A93DAEULL, 0x4211AB0694635168ULL },
    // 19G
    { 0x7475656138385B6CULL, 0xF06ACFEBD7E86D27ULL, 0x93EF5CFF444F4979ULL, 0x2B4EA0A797A443D2ULL,
      0xB570C854E5C09B7AULL, 0x1A01F60C50269763ULL, 0xB343083B5A1C8613ULL, 0x85E89BC037945D93ULL },
    // 21G
    { 0x81340AEF25BE59D5ULL, 0x1D9AD40271F81071ULL, 0x4F93FA332CE33330ULL, 0x352BBF4A4CDD1256ULL,
      0x67BD3D8BCF81998CULL, 0x4A1B3B2E71B1039CULL, 0xD59C18259DDA3E1FULL, 0x321EB4075348F534ULL },
    // 23G
    { 0xDC9CDADD4ECACC3FULL, 0xE42AB8DFEFF5FF29ULL, 0x0230010559879124ULL, 0x2FA2104D6B38D11BULL,
      0x423BA76B532B7D67ULL, 0x181D70ECFC882648ULL, 0xB64569335BD5DD80ULL, 0x02DE1068295DD865ULL },
    // 25G
    { 0x69CA0CD7F5453714ULL, 0x263C3D84E09572E2ULL, 0xAB21A9B066EDDA83ULL, 0x9248279B09B4D68DULL,
      0xE54A32CE97CB3402ULL, 0x3FC0DE2A887912FFULL, 0x5D1AA71BDEA2B1FFULL, 0x73016F7BF234AADEULL },
    // 27G
    { 0x7E996D443DEE8729ULL, 0x2F570E144BF615C0ULL, 0x8E70132FB0BEB752ULL, 0xDAED4F2BE3A8BF27ULL,
      0xAB40E52290BE1C55ULL, 0x3F83C230F3AFA726ULL, 0xD4A1ACA87EF8D700ULL, 0xA69DCE4A7D6C98E8ULL },
    // 29G
    { 0xE6A3B5E87D22E7DBULL, 0x11ECD9E9FDF281B0ULL, 0x8ACF28D7CBB19F90ULL, 0xC44D12C7065D812EULL,
      0xA039063F0E0E6482ULL, 0x0E106E861EDF61C5ULL, 0x76C45926C982FDACULL, 0x2119A460CE326CDCULL },
    // 31G
    { 0xB61C65CBD269E6B4ULL, 0x152B695336C28063ULL, 0xC89A20CFDED60853ULL, 0x6A245BF6DC698504ULL,
      0xFD5E6348100D8A82ULL, 0x8B33BA48D0423B6EULL, 0x8B3F5126F16A24ADULL, 0xE022CF42C2BD4A70ULL },
};

// lambda * (2i+1)G = (beta * x, y) for i = 0..15, same layout.
__constant__ const uint64_t CT_SD_LAMBDA_G_ODD[16][8] = {
    // lambda*1G
    { 0xA7BBA04400B88FCBULL, 0x872844067F15E98DULL, 0xAB0102B696902325ULL, 0xBCACE2E99DA01887ULL,
      0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL, 0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL },
    // lambda*3G
    { 0xF7F0728C77206B2FULL, 0x8AF1E022C6DC8E1CULL, 0x8DCD8DCF2A28FA2FULL, 0xDF6EDF03731F9B4BULL,
      0x6CB9FD7584B8E672ULL, 0x6500A99934C2231BULL, 0x0FE337E62A37F356ULL, 0x388F7B0F632DE814ULL },
    // lambda*5G
    { 0x138C694695A83668ULL, 0xA045693EE0D097CCULL, 0xF79F54FBCCB94671ULL, 0x337B52E3ACDA49DFULL,
      0xDCA87D3AA6AC62D6ULL, 0xF788271BAB0D6840ULL, 0xD4DBA9DDA6C9C426ULL, 0xD8AC222636E5E3D6ULL },
    // lambda*7G
    { 0x3BC4686E4E53BC94ULL, 0x0D3B20E20FAF7AAAULL, 0xA4FEC4D1C095C06EULL, 0x13F26E754BEA0B77ULL,
      0xA5082628087264DAULL, 0xA813D0B813FDE7B5ULL, 0xA3178D6D861A54DBULL, 0x6AEBCA40BA255960ULL },
    // lambda*9G
    { 0x20CD912E65953A52ULL, 0xB565CDF5EF6D44E1ULL, 0x7B6558AFEC58AB20ULL, 0x87B404037E44E819ULL,
      0x05CC262AC64F9C37ULL, 0xADD888A4375F8E0FULL, 0x64380971763B61E9ULL, 0xCC338921B0A7D9FDULL },
    // lambda*11G
    { 0xC5FF4334BB209CE7ULL, 0x79859BB70B5FF620ULL, 0x8D897C41BEBF1A26ULL, 0x51F4D3D1171DAC1DULL,
      0x301D74C9C953C61BULL, 0x372DB1E2DFF9D6A8ULL, 0x0243DD56D7B7B365ULL, 0xD984A032EB6B5E19ULL },
    // lambda*13G
    { 0x60AAEE6A475FB678ULL, 0x32907ED74A3D0562ULL, 0x07046C4578FC783BULL, 0xF14D58374BB890A2ULL,
      0x29B5CB52DB03ED81ULL, 0x3A1A06DA521FA91FULL, 0x758212EB65CDAF47ULL, 0x0AB0902E8D880A89ULL },
    // lambda*15G
    { 0x3AC0A40C71B1B3B4ULL, 0x05CC3BC9C1C0A639ULL, 0x0E1B4825512B6948ULL, 0x805F1105F5F9454AULL,
      0xC504DC9FF6A26B58ULL, 0xEA40AF2BD896D3A5ULL, 0x83842EC228CC6DEFULL, 0x581E2872A86C72A6ULL },
    // lambda*17G
    { 0xC640B26AF6433CC9ULL, 0x5CD58547A6754102ULL, 0xDD08754CC8986867ULL, 0xC2E95843A1F110E2ULL,
      0xCFB199F69E56EB77ULL, 0xCED1F4A04A95C0F6ULL, 0xE997B0EAD2A93DAEULL, 0x4211AB0694635168ULL },
    // lambda*19G
    { 0x5D2EB9142ED76769ULL, 0x57BAFB25D78EEB1CULL, 0x3272082DBFC45CC5ULL, 0x54F51A8F5A6BB0F6ULL,
      0xB570C854E5C09B7AULL, 0x1A01F60C50269763ULL, 0xB343083B5A1C8613ULL, 0x85E89BC037945D93ULL },
    // lambda*21G
    { 0x2FDEAAB069CBBC35ULL, 0x592BC884809F2969ULL, 0xA63D667A0A204325ULL, 0x680EB70F9B7E452EULL,
      0x67BD3D8BCF81998CULL, 0x4A1B3B2E71B1039CULL, 0xD59C18259DDA3E1FULL, 0x321EB4075348F534ULL },
    // lambda*23G
    { 0xB6704DCE788930FCULL, 0x47C5360F34A09B26ULL, 0xCFE162A03AED4DA4ULL, 0xBAE0440B1659BC6EULL,
      0x423BA76B532B7D67ULL, 0x181D70ECFC882648ULL, 0xB64569335BD5DD80ULL, 0x02DE1068295DD865ULL },
    // lambda*25G
    { 0x8D758E87EF3195BEULL, 0xE15B71F68400AA85ULL, 0x1F7497E0301D395FULL, 0xF7554ECE5468C831ULL,
      0xE54A32CE97CB3402ULL, 0x3FC0DE2A887912FFULL, 0x5D1AA71BDEA2B1FFULL, 0x73016F7BF234AADEULL },
    // lambda*27G
    { 0x837A2DFEF61B7229ULL, 0x546322C61318A794ULL, 0x1D6D435F1AC76911ULL, 0x8CA980CFE497BE98ULL,
      0xAB40E52290BE1C55ULL, 0x3F83C230F3AFA726ULL, 0xD4A1ACA87EF8D700ULL, 0xA69DCE4A7D6C98E8ULL },
    // lambda*29G
    { 0xC5C56571D53BA020ULL, 0x1B9C0525119BD70CULL, 0x188C807E0658F9EBULL, 0xE48590B373B31775ULL,
      0xA039063F0E0E6482ULL, 0x0E106E861EDF61C5ULL, 0x76C45926C982FDACULL, 0x2119A460CE326CDCULL },
    // lambda*31G
    { 0x8F8022A6AFAC1B9BULL, 0x20BA50015945EB46ULL, 0xE84D275183B19A3AULL, 0xE6034C74DAE527C2ULL,
      0xFD5E6348100D8A82ULL, 0x8B33BA48D0423B6EULL, 0x8B3F5126F16A24ADULL, 0xE022CF42C2BD4A70ULL },
};

// Odd-multiple lookup from a runtime table: scans all 16 entries, then
// CT-negates y for a negative digit. The result is never the identity.
__device__ __forceinline__
void ct_sd_table_lookup(const CTAffinePoint* table, uint64_t group_bits,
                        CTAffinePoint* out) {
    uint64_t index, neg;
    ct_sd_digit(group_bits, &index, &neg);
    *out = table[0];
    for (int m = 1; m < CT_SD_TABLE_SIZE; m++)
        ct_aff_cmov(out, &table[m], eq_mask((uint64_t)m, index));
    out->infinity = 0;
    ct_point_cneg_y(out, neg);
}

// Same lookup straight from a __constant__ odd-multiple table.
__device__ __forceinline__
void ct_sd_const_table_lookup(const uint64_t (*table)[8], uint64_t group_bits,
                              CTAffinePoint* out) {
    uint64_t index, neg;
    ct_sd_digit(group_bits, &index, &neg);
    for (int j = 0; j < 4; j++) {
        out->x.limbs[j] = table[0][j];
        out->y.limbs[j] = table[0][j + 4];
    }
    for (int m = 1; m < CT_SD_TABLE_SIZE; m++) {
        uint64_t const mask = eq_mask((uint64_t)m, index);
        cmov256(out->x.limbs, &table[m][0], mask);
        cmov256(out->y.limbs, &table[m][4], mask);
    }
    out->infinity = 0;
    ct_point_cneg_y(out, neg);
}

// A result equal to the point at infinity (k = 0, or P = infinity) gets the
// same encoding the multipliers always returned: x = y = z = 0, infinity set.
// Mask-based, no branch.
__device__ __forceinline__
void ct_point_clear_if_infinity(CTJacobianPoint* r) {
    uint64_t const keep = ~r->infinity;
    for (int i = 0; i < 4; i++) {
        r->x.limbs[i] &= keep;
        r->y.limbs[i] &= keep;
        r->z.limbs[i] &= keep;
    }
}

// --- CT Scalar Multiplication: k*P (variable base) ----------------------------
// Signed-digit ladder above; the odd-multiple table of P is built at runtime.
// P = infinity is fail-closed exactly as before: the table is built from G in
// its place (so it never holds the identity) and the result is forced to
// infinity. Any Z is accepted.
static __device__ __noinline__
void ct_scalar_mul(const JacobianPoint* p_in, const Scalar* k,
                   JacobianPoint* r_out) {
    using namespace secp256k1::cuda;

    CTJacobianPoint p = ct_point_from_jacobian(p_in);
    uint64_t const p_inf = p.infinity;
    CTJacobianPoint gen;
    for (int j = 0; j < 4; j++) {
        gen.x.limbs[j] = CT_SD_G_ODD[0][j];
        gen.y.limbs[j] = CT_SD_G_ODD[0][j + 4];
    }
    field_set_one(&gen.z);
    gen.infinity = 0;
    ct_point_cmov(&p, &gen, p_inf);

    Scalar v1, v2;
    ct_signed_digit_recode(k, &v1, &v2);

    // Odd multiples (2i+1)P: P, then +2P fifteen times (complete Jac+Jac add).
    CTJacobianPoint jac_pts[CT_SD_TABLE_SIZE];
    CTJacobianPoint p2;
    ct_point_dbl(&p, &p2);
    jac_pts[0] = p;
    for (int i = 1; i < CT_SD_TABLE_SIZE; i++)
        ct_point_add(&jac_pts[i - 1], &p2, &jac_pts[i]);

    // Batch invert the 16 Z values (1 field_inv + 45 field_mul)
    FieldElement z_vals[CT_SD_TABLE_SIZE], z_inv_vals[CT_SD_TABLE_SIZE];
    for (int i = 0; i < CT_SD_TABLE_SIZE; i++) z_vals[i] = jac_pts[i].z;
    ct_batch_field_inv(z_vals, z_inv_vals, CT_SD_TABLE_SIZE);

    // Affine odd multiples of P and of lambda*P = (beta*x, y)
    FieldElement beta;
    for (int i = 0; i < 4; i++) beta.limbs[i] = BETA[i];
    CTAffinePoint table_a[CT_SD_TABLE_SIZE];
    CTAffinePoint table_b[CT_SD_TABLE_SIZE];
    for (int i = 0; i < CT_SD_TABLE_SIZE; i++) {
        FieldElement z_inv2, z_inv3;
        field_sqr(&z_inv_vals[i], &z_inv2);
        field_mul(&z_inv_vals[i], &z_inv2, &z_inv3);
        field_mul(&jac_pts[i].x, &z_inv2, &table_a[i].x);
        field_mul(&jac_pts[i].y, &z_inv3, &table_a[i].y);
        table_a[i].infinity = 0;
        field_mul(&table_a[i].x, &beta, &table_b[i].x);
        table_b[i].y = table_a[i].y;
        table_b[i].infinity = 0;
    }

    // Seed from the top group, then 25 x (5 doublings + 2 adds).
    int const top = (CT_SD_GROUPS - 1) * CT_SD_GROUP_SIZE;
    CTAffinePoint t;
    CTJacobianPoint acc, tmp;
    ct_sd_table_lookup(table_a, ct::scalar_window(&v1, top, CT_SD_GROUP_SIZE), &t);
    acc = ct_point_from_affine(&t);
    ct_sd_table_lookup(table_b, ct::scalar_window(&v2, top, CT_SD_GROUP_SIZE), &t);
    ct_point_add_mixed(&acc, &t, &tmp);
    acc = tmp;

    for (int grp = CT_SD_GROUPS - 2; grp >= 0; --grp) {
        for (int d = 0; d < CT_SD_GROUP_SIZE; d++) {
            ct_point_dbl(&acc, &tmp);
            acc = tmp;
        }
        int const pos = grp * CT_SD_GROUP_SIZE;
        ct_sd_table_lookup(table_a, ct::scalar_window(&v1, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
        ct_sd_table_lookup(table_b, ct::scalar_window(&v2, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
    }

    acc.infinity |= p_inf;
    ct_point_clear_if_infinity(&acc);
    *r_out = ct_point_to_jacobian(&acc);
}

// --- CT Generator Multiplication: k*G (fixed base) ----------------------------
// Same signed-digit ladder as ct_scalar_mul, with the odd multiples of G and
// lambda*G read straight from __constant__ memory (every entry scanned).
__device__ inline
void ct_generator_mul(const Scalar* k, JacobianPoint* r_out) {
    using namespace secp256k1::cuda;

    Scalar v1, v2;
    ct_signed_digit_recode(k, &v1, &v2);

    int const top = (CT_SD_GROUPS - 1) * CT_SD_GROUP_SIZE;
    CTAffinePoint t;
    CTJacobianPoint acc, tmp;
    ct_sd_const_table_lookup(CT_SD_G_ODD, ct::scalar_window(&v1, top, CT_SD_GROUP_SIZE), &t);
    acc = ct_point_from_affine(&t);
    ct_sd_const_table_lookup(CT_SD_LAMBDA_G_ODD, ct::scalar_window(&v2, top, CT_SD_GROUP_SIZE), &t);
    ct_point_add_mixed(&acc, &t, &tmp);
    acc = tmp;

    for (int grp = CT_SD_GROUPS - 2; grp >= 0; --grp) {
        for (int d = 0; d < CT_SD_GROUP_SIZE; d++) {
            ct_point_dbl(&acc, &tmp);
            acc = tmp;
        }
        int const pos = grp * CT_SD_GROUP_SIZE;
        ct_sd_const_table_lookup(CT_SD_G_ODD, ct::scalar_window(&v1, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
        ct_sd_const_table_lookup(CT_SD_LAMBDA_G_ODD, ct::scalar_window(&v2, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
    }

    ct_point_clear_if_infinity(&acc);
    *r_out = ct_point_to_jacobian(&acc);
}

// --- CT Variable-Base Scalar Multiplication -----------------------------------
// Kept as an entry point for the BIP-352 scan path; it runs the same
// signed-digit ladder as ct_scalar_mul. Scalar limb layout: limbs[0] = LSW
// (issue #335 fixed a reversed-limb read in the former 256-step ladder here;
// ct::scalar_window reads limbs[0] as the least significant word).
// base->infinity gives an infinity result, as before.
__device__ inline
void ct_scalar_mul_varbase(const JacobianPoint* base, const Scalar* k,
                           JacobianPoint* r_out) {
    ct_scalar_mul(base, k, r_out);
}

} // namespace ct
} // namespace cuda
} // namespace secp256k1
