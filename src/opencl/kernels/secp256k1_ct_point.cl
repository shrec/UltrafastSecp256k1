// =============================================================================
// secp256k1_ct_point.cl -- Constant-time point operations for OpenCL
// =============================================================================
// Brier-Joye complete addition (handles all degenerate cases in single codepath).
// CT scalar multiplication: GLV + signed odd 5-bit digits (CPU-parity
// recoding, odd-multiple tables, accumulator seeded from the first lookup).
// Requires: secp256k1_point.cl, secp256k1_ct_ops.cl, secp256k1_ct_field.cl,
//           secp256k1_ct_scalar.cl
// =============================================================================

#ifndef SECP256K1_CT_POINT_CL
#define SECP256K1_CT_POINT_CL

// ---------------------------------------------------------------------------
// CT point types: infinity is a full 64-bit mask (all-ones or zero)
// This prevents branching on point-at-infinity checks.
// ---------------------------------------------------------------------------
typedef struct {
    FieldElement x;
    FieldElement y;
    FieldElement z;
    ulong infinity;  // 0 = not infinity, ~0 = infinity
} CTJacobianPoint;

typedef struct {
    FieldElement x;
    FieldElement y;
    ulong infinity;  // 0 = not infinity, ~0 = infinity
} CTAffinePoint;

// ---------------------------------------------------------------------------
// CT Jacobian to affine conversion (branchless field inversion)
// Used by ct_ecdsa_sign_impl and ct_schnorr_sign_impl in secp256k1_ct_sign.cl
// ---------------------------------------------------------------------------
static inline void ct_jacobian_to_affine(const CTJacobianPoint* p,
                                  FieldElement* x_out, FieldElement* y_out) {
    FieldElement zi, zi2, zi3;
    field_inv_impl(&zi, &p->z);
    field_sqr_impl(&zi2, &zi);
    field_mul_impl(&zi3, &zi, &zi2);
    field_mul_impl(x_out, &p->x, &zi2);
    field_mul_impl(y_out, &p->y, &zi3);
}

// ---------------------------------------------------------------------------
// Conversion utilities
// ---------------------------------------------------------------------------
static inline void ct_point_set_infinity(CTJacobianPoint* p) {
    for (int i = 0; i < 4; ++i) {
        p->x.limbs[i] = 0;
        p->y.limbs[i] = 0;
        p->z.limbs[i] = 0;
    }
    p->z.limbs[0] = 1;
    p->infinity = ~(ulong)0;
}

static inline JacobianPoint ct_point_to_jacobian(const CTJacobianPoint* p) {
    JacobianPoint r;
    r.x = p->x;
    r.y = p->y;
    r.z = p->z;
    r.infinity = (p->infinity != 0) ? 1 : 0;
    return r;
}

static inline CTJacobianPoint ct_point_from_jacobian(const JacobianPoint* p) {
    CTJacobianPoint r;
    r.x = p->x;
    r.y = p->y;
    r.z = p->z;
    r.infinity = p->infinity ? ~(ulong)0 : 0;
    return r;
}

// ---------------------------------------------------------------------------
// CT conditional ops on points
// ---------------------------------------------------------------------------
static inline void ct_point_cmov(CTJacobianPoint* r, const CTJacobianPoint* a, ulong mask) {
    ct_cmov256((ulong*)r->x.limbs, (const ulong*)a->x.limbs, mask);
    ct_cmov256((ulong*)r->y.limbs, (const ulong*)a->y.limbs, mask);
    ct_cmov256((ulong*)r->z.limbs, (const ulong*)a->z.limbs, mask);
    ct_cmov64(&r->infinity, a->infinity, mask);
}

static inline void ct_aff_cmov(CTAffinePoint* r, const CTAffinePoint* a, ulong mask) {
    ct_cmov256((ulong*)r->x.limbs, (const ulong*)a->x.limbs, mask);
    ct_cmov256((ulong*)r->y.limbs, (const ulong*)a->y.limbs, mask);
    ct_cmov64(&r->infinity, a->infinity, mask);
}

// Conditionally negate Y: if mask, y = -y
static inline void ct_point_cneg_y(CTAffinePoint* p, ulong mask) {
    FieldElement neg;
    ct_field_neg_impl(&neg, &p->y);
    ct_field_cmov(&p->y, &neg, mask);
}

// CT lookup from affine table (scans ALL entries)
static inline void ct_affine_table_lookup(const CTAffinePoint* table, int table_size,
                                   int index, CTAffinePoint* out) {
    *out = table[0];
    for (int i = 1; i < table_size; ++i) {
        ulong mask = ct_eq_mask((ulong)i, (ulong)index);
        ct_aff_cmov(out, &table[i], mask);
    }
}

// ---------------------------------------------------------------------------
// CT point doubling (standard 4M+4S, with CT infinity handling)
// ---------------------------------------------------------------------------
static inline void ct_point_dbl(const CTJacobianPoint* p, CTJacobianPoint* r) {
    // Standard Jacobian doubling
    FieldElement a, b, c, d, e, f;

    field_sqr_impl(&a, &p->x);           // a = x^2
    field_sqr_impl(&b, &p->y);           // b = y^2
    field_sqr_impl(&c, &b);              // c = y^4

    // d = 2*((x+b)^2 - a - c)
    FieldElement xb;
    field_add_impl(&xb, &p->x, &b);
    field_sqr_impl(&d, &xb);
    field_sub_impl(&d, &d, &a);
    field_sub_impl(&d, &d, &c);
    field_add_impl(&d, &d, &d);

    // e = 3*a
    field_add_impl(&e, &a, &a);
    field_add_impl(&e, &e, &a);

    // f = e^2
    field_sqr_impl(&f, &e);

    // x3 = f - 2*d
    FieldElement d2;
    field_add_impl(&d2, &d, &d);
    field_sub_impl(&r->x, &f, &d2);

    // z3 = 2*y*z
    field_mul_impl(&r->z, &p->y, &p->z);
    field_add_impl(&r->z, &r->z, &r->z);

    // y3 = e*(d - x3) - 8*c
    FieldElement dx;
    field_sub_impl(&dx, &d, &r->x);
    field_mul_impl(&r->y, &e, &dx);
    FieldElement c8;
    field_add_impl(&c8, &c, &c);
    field_add_impl(&c8, &c8, &c8);
    field_add_impl(&c8, &c8, &c8);
    field_sub_impl(&r->y, &r->y, &c8);

    // If p was infinity, result is infinity
    r->infinity = p->infinity;
}

// ---------------------------------------------------------------------------
// CT point add mixed (Jacobian + Affine -> Jacobian)
// Brier-Joye complete formula: 7M + 5S, handles all degenerate cases
// ---------------------------------------------------------------------------
static inline void ct_point_add_mixed(const CTJacobianPoint* p, const CTAffinePoint* q,
                               CTJacobianPoint* r) {
    FieldElement z2, u2, s2, h, hh, i, j, rr, v;

    field_sqr_impl(&z2, &p->z);          // z1^2
    field_mul_impl(&u2, &q->x, &z2);     // u2 = x2*z1^2
    FieldElement z3;
    field_mul_impl(&z3, &p->z, &z2);     // z1^3
    field_mul_impl(&s2, &q->y, &z3);     // s2 = y2*z1^3

    field_sub_impl(&h, &u2, &p->x);      // h = u2 - x1
    field_sqr_impl(&hh, &h);             // hh = h^2
    field_add_impl(&i, &hh, &hh);
    field_add_impl(&i, &i, &i);          // i = 4*h^2
    field_mul_impl(&j, &h, &i);          // j = h*i
    field_sub_impl(&rr, &s2, &p->y);
    field_add_impl(&rr, &rr, &rr);       // r = 2*(s2 - y1)
    field_mul_impl(&v, &p->x, &i);       // v = x1*i

    // x3 = r^2 - j - 2*v
    FieldElement rr2;
    field_sqr_impl(&rr2, &rr);
    field_sub_impl(&r->x, &rr2, &j);
    FieldElement v2;
    field_add_impl(&v2, &v, &v);
    field_sub_impl(&r->x, &r->x, &v2);

    // y3 = r*(v - x3) - 2*y1*j
    FieldElement vx, y1j;
    field_sub_impl(&vx, &v, &r->x);
    field_mul_impl(&r->y, &rr, &vx);
    field_mul_impl(&y1j, &p->y, &j);
    field_add_impl(&y1j, &y1j, &y1j);
    field_sub_impl(&r->y, &r->y, &y1j);

    // z3 = 2*z1*h  (since z2=1 for affine)
    field_mul_impl(&r->z, &p->z, &h);
    field_add_impl(&r->z, &r->z, &r->z);

    // Handle degenerate cases via CT select:
    // If h==0 && rr==0: P==Q, should double
    // If h==0 && rr!=0: P==-Q, the sum is the point at infinity. The formula
    // above then gives z3 = 2*z1*h = 0, so the result must carry the infinity
    // flag (and canonical infinity coordinates), or the Z = 0 value would be
    // treated as a finite point by every later addition.
    // Masks are full 64-bit (0 or ~0), the same width as CTJacobianPoint.infinity.
    ulong h_zero = ct_field_is_zero(&h);
    ulong rr_zero = ct_field_is_zero(&rr);
    ulong same_point = h_zero & rr_zero;
    ulong neg_point = h_zero & ~rr_zero & ~p->infinity & ~q->infinity;

    // Only compute double if needed (always computed for CT)
    CTJacobianPoint p_dbl;
    ct_point_dbl(p, &p_dbl);
    ct_point_cmov(r, &p_dbl, same_point & ~p->infinity & ~q->infinity);

    // If P == -Q, result = O
    CTJacobianPoint inf;
    ct_point_set_infinity(&inf);
    ct_point_cmov(r, &inf, neg_point);

    // If P is infinity, result = Q (as Jacobian)
    CTJacobianPoint q_jac;
    q_jac.x = q->x; q_jac.y = q->y;
    q_jac.z.limbs[0] = 1; q_jac.z.limbs[1] = 0;
    q_jac.z.limbs[2] = 0; q_jac.z.limbs[3] = 0;
    q_jac.infinity = q->infinity;
    ct_point_cmov(r, &q_jac, p->infinity);

    // If Q is infinity, result = P
    ct_point_cmov(r, p, q->infinity);

    // Final infinity flag: O + O, or P + (-P)
    r->infinity = (p->infinity & q->infinity) | neg_point;
}

// ---------------------------------------------------------------------------
// CT batch field inverse (Montgomery trick)
// ---------------------------------------------------------------------------
static inline void ct_batch_field_inv(FieldElement* vals, FieldElement* invs, int n) {
    if (n <= 0) return;
    FieldElement acc[16];  // max 16
    acc[0] = vals[0];
    for (int i = 1; i < n; ++i)
        field_mul_impl(&acc[i], &acc[i - 1], &vals[i]);
    FieldElement inv;
    ct_field_inv(&inv, &acc[n - 1]);
    for (int i = n - 1; i > 0; --i) {
        field_mul_impl(&invs[i], &inv, &acc[i - 1]);
        FieldElement tmp;
        field_mul_impl(&tmp, &inv, &vals[i]);
        inv = tmp;
    }
    invs[0] = inv;
}

// ---------------------------------------------------------------------------
// CT signed-digit scalar multiplication
// ---------------------------------------------------------------------------
// DPA hardening, CPU-parity signed-digit recoding. Mirror of the CUDA
// ct_generator_mul / ct_scalar_mul (src/cuda/include/ct/ct_point.cuh) and of
// scalar_mul_jac (src/cpu/src/ct_point.cpp): ct_signed_digit_recode_impl
// (secp256k1_ct_scalar.cl) maps k to v1, v2 whose 5-bit groups are odd,
// nonzero digits. Each table holds the 16 odd multiples 1Q, 3Q, ..., 31Q
// (Q = P or lambda*P); a negative digit is a CT conditional negation of y.
// No table entry is the identity and the accumulator is seeded from the first
// lookup, so no doubling or addition runs on an all-zero operand while the
// leading digits of k1/k2 are zero. ct_point_add_mixed covers P + Q, P + P and
// P + (-P) in one trace, so an exceptional intermediate sum is still handled.
// Per call: 125 doublings + 51 mixed additions + 52 CT 16-entry lookups.

// Odd multiples of G in affine: (2i+1)G for i = 0..15, 4 limbs X + 4 limbs Y.
// Same values as CT_SD_G_ODD (CUDA) and CT_SD_G_ODD_METAL.
__constant ulong CT_SD_G_ODD[16][8] = {
    // 1G
    { 0x59F2815B16F81798UL, 0x029BFCDB2DCE28D9UL, 0x55A06295CE870B07UL, 0x79BE667EF9DCBBACUL,
      0x9C47D08FFB10D4B8UL, 0xFD17B448A6855419UL, 0x5DA4FBFC0E1108A8UL, 0x483ADA7726A3C465UL },
    // 3G
    { 0x8601F113BCE036F9UL, 0xB531C845836F99B0UL, 0x49344F85F89D5229UL, 0xF9308A019258C310UL,
      0x6CB9FD7584B8E672UL, 0x6500A99934C2231BUL, 0x0FE337E62A37F356UL, 0x388F7B0F632DE814UL },
    // 5G
    { 0xCBA8D569B240EFE4UL, 0xE88B84BDDC619AB7UL, 0x55B4A7250A5C5128UL, 0x2F8BDE4D1A072093UL,
      0xDCA87D3AA6AC62D6UL, 0xF788271BAB0D6840UL, 0xD4DBA9DDA6C9C426UL, 0xD8AC222636E5E3D6UL },
    // 7G
    { 0xE92BDDEDCAC4F9BCUL, 0x3D419B7E0330E39CUL, 0xA398F365F2EA7A0EUL, 0x5CBDF0646E5DB4EAUL,
      0xA5082628087264DAUL, 0xA813D0B813FDE7B5UL, 0xA3178D6D861A54DBUL, 0x6AEBCA40BA255960UL },
    // 9G
    { 0xC35F110DFC27CCBEUL, 0xE09796974C57E714UL, 0x09AD178A9F559ABDUL, 0xACD484E2F0C7F653UL,
      0x05CC262AC64F9C37UL, 0xADD888A4375F8E0FUL, 0x64380971763B61E9UL, 0xCC338921B0A7D9FDUL },
    // 11G
    { 0xBBEC17895DA008CBUL, 0x5649980BE5C17891UL, 0x5EF4246B70C65AACUL, 0x774AE7F858A9411EUL,
      0x301D74C9C953C61BUL, 0x372DB1E2DFF9D6A8UL, 0x0243DD56D7B7B365UL, 0xD984A032EB6B5E19UL },
    // 13G
    { 0xDEEDDF8F19405AA8UL, 0xB075FBC6610E58CDUL, 0xC7D1D205C3748651UL, 0xF28773C2D975288BUL,
      0x29B5CB52DB03ED81UL, 0x3A1A06DA521FA91FUL, 0x758212EB65CDAF47UL, 0x0AB0902E8D880A89UL },
    // 15G
    { 0x44ADBCF8E27E080EUL, 0x31E5946F3C85F79EUL, 0x5A465AE3095FF411UL, 0xD7924D4F7D43EA96UL,
      0xC504DC9FF6A26B58UL, 0xEA40AF2BD896D3A5UL, 0x83842EC228CC6DEFUL, 0x581E2872A86C72A6UL },
    // 17G
    { 0x66E4FAA04A2D4A34UL, 0xEB9898AE79B97687UL, 0xA420FEE807EACF21UL, 0xDEFDEA4CDB677750UL,
      0xCFB199F69E56EB77UL, 0xCED1F4A04A95C0F6UL, 0xE997B0EAD2A93DAEUL, 0x4211AB0694635168UL },
    // 19G
    { 0x7475656138385B6CUL, 0xF06ACFEBD7E86D27UL, 0x93EF5CFF444F4979UL, 0x2B4EA0A797A443D2UL,
      0xB570C854E5C09B7AUL, 0x1A01F60C50269763UL, 0xB343083B5A1C8613UL, 0x85E89BC037945D93UL },
    // 21G
    { 0x81340AEF25BE59D5UL, 0x1D9AD40271F81071UL, 0x4F93FA332CE33330UL, 0x352BBF4A4CDD1256UL,
      0x67BD3D8BCF81998CUL, 0x4A1B3B2E71B1039CUL, 0xD59C18259DDA3E1FUL, 0x321EB4075348F534UL },
    // 23G
    { 0xDC9CDADD4ECACC3FUL, 0xE42AB8DFEFF5FF29UL, 0x0230010559879124UL, 0x2FA2104D6B38D11BUL,
      0x423BA76B532B7D67UL, 0x181D70ECFC882648UL, 0xB64569335BD5DD80UL, 0x02DE1068295DD865UL },
    // 25G
    { 0x69CA0CD7F5453714UL, 0x263C3D84E09572E2UL, 0xAB21A9B066EDDA83UL, 0x9248279B09B4D68DUL,
      0xE54A32CE97CB3402UL, 0x3FC0DE2A887912FFUL, 0x5D1AA71BDEA2B1FFUL, 0x73016F7BF234AADEUL },
    // 27G
    { 0x7E996D443DEE8729UL, 0x2F570E144BF615C0UL, 0x8E70132FB0BEB752UL, 0xDAED4F2BE3A8BF27UL,
      0xAB40E52290BE1C55UL, 0x3F83C230F3AFA726UL, 0xD4A1ACA87EF8D700UL, 0xA69DCE4A7D6C98E8UL },
    // 29G
    { 0xE6A3B5E87D22E7DBUL, 0x11ECD9E9FDF281B0UL, 0x8ACF28D7CBB19F90UL, 0xC44D12C7065D812EUL,
      0xA039063F0E0E6482UL, 0x0E106E861EDF61C5UL, 0x76C45926C982FDACUL, 0x2119A460CE326CDCUL },
    // 31G
    { 0xB61C65CBD269E6B4UL, 0x152B695336C28063UL, 0xC89A20CFDED60853UL, 0x6A245BF6DC698504UL,
      0xFD5E6348100D8A82UL, 0x8B33BA48D0423B6EUL, 0x8B3F5126F16A24ADUL, 0xE022CF42C2BD4A70UL },
};

// lambda * (2i+1)G = (beta * x, y) for i = 0..15, same layout.
__constant ulong CT_SD_LAMBDA_G_ODD[16][8] = {
    // lambda*1G
    { 0xA7BBA04400B88FCBUL, 0x872844067F15E98DUL, 0xAB0102B696902325UL, 0xBCACE2E99DA01887UL,
      0x9C47D08FFB10D4B8UL, 0xFD17B448A6855419UL, 0x5DA4FBFC0E1108A8UL, 0x483ADA7726A3C465UL },
    // lambda*3G
    { 0xF7F0728C77206B2FUL, 0x8AF1E022C6DC8E1CUL, 0x8DCD8DCF2A28FA2FUL, 0xDF6EDF03731F9B4BUL,
      0x6CB9FD7584B8E672UL, 0x6500A99934C2231BUL, 0x0FE337E62A37F356UL, 0x388F7B0F632DE814UL },
    // lambda*5G
    { 0x138C694695A83668UL, 0xA045693EE0D097CCUL, 0xF79F54FBCCB94671UL, 0x337B52E3ACDA49DFUL,
      0xDCA87D3AA6AC62D6UL, 0xF788271BAB0D6840UL, 0xD4DBA9DDA6C9C426UL, 0xD8AC222636E5E3D6UL },
    // lambda*7G
    { 0x3BC4686E4E53BC94UL, 0x0D3B20E20FAF7AAAUL, 0xA4FEC4D1C095C06EUL, 0x13F26E754BEA0B77UL,
      0xA5082628087264DAUL, 0xA813D0B813FDE7B5UL, 0xA3178D6D861A54DBUL, 0x6AEBCA40BA255960UL },
    // lambda*9G
    { 0x20CD912E65953A52UL, 0xB565CDF5EF6D44E1UL, 0x7B6558AFEC58AB20UL, 0x87B404037E44E819UL,
      0x05CC262AC64F9C37UL, 0xADD888A4375F8E0FUL, 0x64380971763B61E9UL, 0xCC338921B0A7D9FDUL },
    // lambda*11G
    { 0xC5FF4334BB209CE7UL, 0x79859BB70B5FF620UL, 0x8D897C41BEBF1A26UL, 0x51F4D3D1171DAC1DUL,
      0x301D74C9C953C61BUL, 0x372DB1E2DFF9D6A8UL, 0x0243DD56D7B7B365UL, 0xD984A032EB6B5E19UL },
    // lambda*13G
    { 0x60AAEE6A475FB678UL, 0x32907ED74A3D0562UL, 0x07046C4578FC783BUL, 0xF14D58374BB890A2UL,
      0x29B5CB52DB03ED81UL, 0x3A1A06DA521FA91FUL, 0x758212EB65CDAF47UL, 0x0AB0902E8D880A89UL },
    // lambda*15G
    { 0x3AC0A40C71B1B3B4UL, 0x05CC3BC9C1C0A639UL, 0x0E1B4825512B6948UL, 0x805F1105F5F9454AUL,
      0xC504DC9FF6A26B58UL, 0xEA40AF2BD896D3A5UL, 0x83842EC228CC6DEFUL, 0x581E2872A86C72A6UL },
    // lambda*17G
    { 0xC640B26AF6433CC9UL, 0x5CD58547A6754102UL, 0xDD08754CC8986867UL, 0xC2E95843A1F110E2UL,
      0xCFB199F69E56EB77UL, 0xCED1F4A04A95C0F6UL, 0xE997B0EAD2A93DAEUL, 0x4211AB0694635168UL },
    // lambda*19G
    { 0x5D2EB9142ED76769UL, 0x57BAFB25D78EEB1CUL, 0x3272082DBFC45CC5UL, 0x54F51A8F5A6BB0F6UL,
      0xB570C854E5C09B7AUL, 0x1A01F60C50269763UL, 0xB343083B5A1C8613UL, 0x85E89BC037945D93UL },
    // lambda*21G
    { 0x2FDEAAB069CBBC35UL, 0x592BC884809F2969UL, 0xA63D667A0A204325UL, 0x680EB70F9B7E452EUL,
      0x67BD3D8BCF81998CUL, 0x4A1B3B2E71B1039CUL, 0xD59C18259DDA3E1FUL, 0x321EB4075348F534UL },
    // lambda*23G
    { 0xB6704DCE788930FCUL, 0x47C5360F34A09B26UL, 0xCFE162A03AED4DA4UL, 0xBAE0440B1659BC6EUL,
      0x423BA76B532B7D67UL, 0x181D70ECFC882648UL, 0xB64569335BD5DD80UL, 0x02DE1068295DD865UL },
    // lambda*25G
    { 0x8D758E87EF3195BEUL, 0xE15B71F68400AA85UL, 0x1F7497E0301D395FUL, 0xF7554ECE5468C831UL,
      0xE54A32CE97CB3402UL, 0x3FC0DE2A887912FFUL, 0x5D1AA71BDEA2B1FFUL, 0x73016F7BF234AADEUL },
    // lambda*27G
    { 0x837A2DFEF61B7229UL, 0x546322C61318A794UL, 0x1D6D435F1AC76911UL, 0x8CA980CFE497BE98UL,
      0xAB40E52290BE1C55UL, 0x3F83C230F3AFA726UL, 0xD4A1ACA87EF8D700UL, 0xA69DCE4A7D6C98E8UL },
    // lambda*29G
    { 0xC5C56571D53BA020UL, 0x1B9C0525119BD70CUL, 0x188C807E0658F9EBUL, 0xE48590B373B31775UL,
      0xA039063F0E0E6482UL, 0x0E106E861EDF61C5UL, 0x76C45926C982FDACUL, 0x2119A460CE326CDCUL },
    // lambda*31G
    { 0x8F8022A6AFAC1B9BUL, 0x20BA50015945EB46UL, 0xE84D275183B19A3AUL, 0xE6034C74DAE527C2UL,
      0xFD5E6348100D8A82UL, 0x8B33BA48D0423B6EUL, 0x8B3F5126F16A24ADUL, 0xE022CF42C2BD4A70UL },
};

// Odd-multiple lookup from a private table: scans all 16 entries, then
// CT-negates y for a negative digit. The result is never the identity.
static inline void ct_sd_table_lookup(const CTAffinePoint* table, ulong group_bits,
                                      CTAffinePoint* out) {
    ulong index, neg;
    ct_sd_digit(group_bits, &index, &neg);
    *out = table[0];
    for (int m = 1; m < CT_SD_TABLE_SIZE; ++m)
        ct_aff_cmov(out, &table[m], ct_eq_mask((ulong)m, index));
    out->infinity = 0;
    ct_point_cneg_y(out, neg);
}

// Same lookup straight from a __constant odd-multiple table.
static inline void ct_sd_const_table_lookup(__constant ulong (*table)[8], ulong group_bits,
                                            CTAffinePoint* out) {
    ulong index, neg;
    ct_sd_digit(group_bits, &index, &neg);
    for (int j = 0; j < 4; ++j) {
        out->x.limbs[j] = table[0][j];
        out->y.limbs[j] = table[0][j + 4];
    }
    for (int m = 1; m < CT_SD_TABLE_SIZE; ++m) {
        ulong const mask = ct_eq_mask((ulong)m, index);
        for (int j = 0; j < 4; ++j) {
            out->x.limbs[j] = (out->x.limbs[j] & ~mask) | (table[m][j] & mask);
            out->y.limbs[j] = (out->y.limbs[j] & ~mask) | (table[m][j + 4] & mask);
        }
    }
    out->infinity = 0;
    ct_point_cneg_y(out, neg);
}

// A result equal to the point at infinity (k = 0, or P = infinity) gets the
// encoding these multipliers always returned: x = y = 0, z = 1, infinity set.
// Mask-based, no branch.
static inline void ct_point_clear_if_infinity(CTJacobianPoint* r) {
    ulong const keep = ~r->infinity;
    for (int i = 0; i < 4; ++i) {
        r->x.limbs[i] &= keep;
        r->y.limbs[i] &= keep;
        r->z.limbs[i] &= keep;
    }
    r->z.limbs[0] |= (1UL & ~keep);
}

// Accumulator seed: the first lookup as a Jacobian point with Z = 1.
static inline void ct_sd_seed(const CTAffinePoint* t, CTJacobianPoint* acc) {
    acc->x = t->x;
    acc->y = t->y;
    for (int i = 0; i < 4; ++i) acc->z.limbs[i] = 0;
    acc->z.limbs[0] = 1;
    acc->infinity = 0;
}

// ---------------------------------------------------------------------------
// CT scalar multiplication: k*P (variable base)
// ---------------------------------------------------------------------------
// The odd-multiple table of P is built at runtime. P = infinity is fail-closed
// as before: the table is built from G in its place (so it never holds the
// identity) and the result is forced to infinity.
static inline void ct_scalar_mul_point(const CTJacobianPoint* p_in, const Scalar* k,
                                CTJacobianPoint* r_out) {
    CTJacobianPoint p = *p_in;
    ulong const p_inf = p.infinity;
    CTJacobianPoint gen;
    for (int j = 0; j < 4; ++j) {
        gen.x.limbs[j] = CT_SD_G_ODD[0][j];
        gen.y.limbs[j] = CT_SD_G_ODD[0][j + 4];
        gen.z.limbs[j] = 0;
    }
    gen.z.limbs[0] = 1;
    gen.infinity = 0;
    ct_point_cmov(&p, &gen, p_inf);

    Scalar v1, v2;
    ct_signed_digit_recode_impl(k, &v1, &v2);

    // 2P in affine (one inversion), then (2i+1)P = (2i-1)P + 2P by CT mixed adds
    CTJacobianPoint p2j;
    ct_point_dbl(&p, &p2j);
    CTAffinePoint p2;
    FieldElement zi, zi2, zi3;
    ct_field_inv(&zi, &p2j.z);
    field_sqr_impl(&zi2, &zi);
    field_mul_impl(&zi3, &zi, &zi2);
    field_mul_impl(&p2.x, &p2j.x, &zi2);
    field_mul_impl(&p2.y, &p2j.y, &zi3);
    p2.infinity = 0;

    CTJacobianPoint jac_pts[CT_SD_TABLE_SIZE];
    jac_pts[0] = p;
    for (int i = 1; i < CT_SD_TABLE_SIZE; ++i)
        ct_point_add_mixed(&jac_pts[i - 1], &p2, &jac_pts[i]);

    // Batch invert the 16 Z values, then affine odd multiples of P and of
    // lambda*P = (beta*x, y). Uses canonical GLV_BETA from secp256k1_extended.cl.
    FieldElement z_vals[CT_SD_TABLE_SIZE], z_inv_vals[CT_SD_TABLE_SIZE];
    for (int i = 0; i < CT_SD_TABLE_SIZE; ++i) z_vals[i] = jac_pts[i].z;
    ct_batch_field_inv(z_vals, z_inv_vals, CT_SD_TABLE_SIZE);
    FieldElement beta;
    beta.limbs[0] = GLV_BETA0;
    beta.limbs[1] = GLV_BETA1;
    beta.limbs[2] = GLV_BETA2;
    beta.limbs[3] = GLV_BETA3;
    CTAffinePoint table_a[CT_SD_TABLE_SIZE];
    CTAffinePoint table_b[CT_SD_TABLE_SIZE];
    for (int i = 0; i < CT_SD_TABLE_SIZE; ++i) {
        FieldElement w2, w3;
        field_sqr_impl(&w2, &z_inv_vals[i]);
        field_mul_impl(&w3, &z_inv_vals[i], &w2);
        field_mul_impl(&table_a[i].x, &jac_pts[i].x, &w2);
        field_mul_impl(&table_a[i].y, &jac_pts[i].y, &w3);
        table_a[i].infinity = 0;
        field_mul_impl(&table_b[i].x, &table_a[i].x, &beta);
        table_b[i].y = table_a[i].y;
        table_b[i].infinity = 0;
    }

    // Seed from the top group, then 25 x (5 doublings + 2 adds).
    int const top = (CT_SD_GROUPS - 1) * CT_SD_GROUP_SIZE;
    CTAffinePoint t;
    CTJacobianPoint acc, tmp;
    ct_sd_table_lookup(table_a, (ulong)ct_scalar_window(&v1, top, CT_SD_GROUP_SIZE), &t);
    ct_sd_seed(&t, &acc);
    ct_sd_table_lookup(table_b, (ulong)ct_scalar_window(&v2, top, CT_SD_GROUP_SIZE), &t);
    ct_point_add_mixed(&acc, &t, &tmp);
    acc = tmp;

    for (int grp = CT_SD_GROUPS - 2; grp >= 0; --grp) {
        for (int d = 0; d < CT_SD_GROUP_SIZE; ++d) {
            ct_point_dbl(&acc, &tmp);
            acc = tmp;
        }
        int const pos = grp * CT_SD_GROUP_SIZE;
        ct_sd_table_lookup(table_a, (ulong)ct_scalar_window(&v1, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
        ct_sd_table_lookup(table_b, (ulong)ct_scalar_window(&v2, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
    }

    acc.infinity |= p_inf;
    ct_point_clear_if_infinity(&acc);
    *r_out = acc;
}

// ---------------------------------------------------------------------------
// CT generator multiplication: k*G (fixed base)
// ---------------------------------------------------------------------------
// Same signed-digit ladder, with the odd multiples of G and lambda*G read
// straight from __constant memory (every entry scanned).
static inline void ct_generator_mul_impl(const Scalar* k, CTJacobianPoint* r_out) {
    Scalar v1, v2;
    ct_signed_digit_recode_impl(k, &v1, &v2);

    int const top = (CT_SD_GROUPS - 1) * CT_SD_GROUP_SIZE;
    CTAffinePoint t;
    CTJacobianPoint acc, tmp;
    ct_sd_const_table_lookup(CT_SD_G_ODD, (ulong)ct_scalar_window(&v1, top, CT_SD_GROUP_SIZE), &t);
    ct_sd_seed(&t, &acc);
    ct_sd_const_table_lookup(CT_SD_LAMBDA_G_ODD, (ulong)ct_scalar_window(&v2, top, CT_SD_GROUP_SIZE), &t);
    ct_point_add_mixed(&acc, &t, &tmp);
    acc = tmp;

    for (int grp = CT_SD_GROUPS - 2; grp >= 0; --grp) {
        for (int d = 0; d < CT_SD_GROUP_SIZE; ++d) {
            ct_point_dbl(&acc, &tmp);
            acc = tmp;
        }
        int const pos = grp * CT_SD_GROUP_SIZE;
        ct_sd_const_table_lookup(CT_SD_G_ODD, (ulong)ct_scalar_window(&v1, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
        ct_sd_const_table_lookup(CT_SD_LAMBDA_G_ODD, (ulong)ct_scalar_window(&v2, pos, CT_SD_GROUP_SIZE), &t);
        ct_point_add_mixed(&acc, &t, &tmp);
        acc = tmp;
    }

    ct_point_clear_if_infinity(&acc);
    *r_out = acc;
}

#endif // SECP256K1_CT_POINT_CL
