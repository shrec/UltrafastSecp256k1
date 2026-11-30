// =============================================================================
// secp256k1_ct_point.h -- Constant-time point operations for Metal
// =============================================================================
// 8x32-bit limbs. Brier-Joye complete addition. CT scalar mul with GLV.
// Requires: secp256k1_point.h, secp256k1_ct_ops.h, secp256k1_ct_field.h,
//           secp256k1_ct_scalar.h
// =============================================================================

#ifndef SECP256K1_CT_POINT_H
#define SECP256K1_CT_POINT_H

// ---------------------------------------------------------------------------
// CT point types: infinity is a uint mask (0 or 0xFFFFFFFF)
// ---------------------------------------------------------------------------
struct CTJacobianPoint {
    FieldElement x;
    FieldElement y;
    FieldElement z;
    uint infinity;  // 0 = not infinity, 0xFFFFFFFF = infinity
};

struct CTAffinePoint {
    FieldElement x;
    FieldElement y;
    uint infinity;  // 0 = not infinity, 0xFFFFFFFF = infinity
};

// ---------------------------------------------------------------------------
// Conversion utilities
// ---------------------------------------------------------------------------
inline CTJacobianPoint ct_point_infinity() {
    CTJacobianPoint p;
    p.x = field_zero();
    p.y = field_zero();
    p.z = field_one();
    p.infinity = 0xFFFFFFFFu;
    return p;
}

inline JacobianPoint ct_to_jacobian(thread const CTJacobianPoint &p) {
    JacobianPoint r;
    r.x = p.x; r.y = p.y; r.z = p.z;
    r.infinity = (p.infinity != 0) ? 1 : 0;
    return r;
}

inline CTJacobianPoint ct_from_jacobian(thread const JacobianPoint &p) {
    CTJacobianPoint r;
    r.x = p.x; r.y = p.y; r.z = p.z;
    r.infinity = p.infinity ? 0xFFFFFFFFu : 0;
    return r;
}

// ---------------------------------------------------------------------------
// CT conditional ops on points
// ---------------------------------------------------------------------------
inline void ct_point_cmov(thread CTJacobianPoint &r, thread const CTJacobianPoint &a, uint mask) {
    ct_field_cmov(r.x, a.x, mask);
    ct_field_cmov(r.y, a.y, mask);
    ct_field_cmov(r.z, a.z, mask);
    r.infinity = (r.infinity & ~mask) | (a.infinity & mask);
}

inline void ct_aff_cmov(thread CTAffinePoint &r, thread const CTAffinePoint &a, uint mask) {
    ct_field_cmov(r.x, a.x, mask);
    ct_field_cmov(r.y, a.y, mask);
    r.infinity = (r.infinity & ~mask) | (a.infinity & mask);
}

inline void ct_point_cneg_y(thread CTAffinePoint &p, uint mask) {
    FieldElement neg = ct_field_neg(p.y);
    p.y = ct_field_select(neg, p.y, mask);
}

// CT lookup from affine table
inline CTAffinePoint ct_affine_table_lookup(thread const CTAffinePoint* table,
                                            int table_size, int index) {
    CTAffinePoint out = table[0];
    for (int i = 1; i < table_size; ++i) {
        uint mask = ct_eq_mask((uint)i, (uint)index);
        ct_aff_cmov(out, table[i], mask);
    }
    return out;
}

// ---------------------------------------------------------------------------
// CT point doubling (4M+4S)
// ---------------------------------------------------------------------------
inline CTJacobianPoint ct_point_dbl(thread const CTJacobianPoint &p) {
    FieldElement a = field_sqr(p.x);            // x^2
    FieldElement b = field_sqr(p.y);            // y^2
    FieldElement c = field_sqr(b);              // y^4

    FieldElement xb = field_add(p.x, b);
    FieldElement d = field_sqr(xb);
    d = field_sub(d, a);
    d = field_sub(d, c);
    d = field_add(d, d);                        // 2*((x+b)^2-a-c)

    FieldElement e = field_add(a, field_add(a, a)); // 3*a
    FieldElement f = field_sqr(e);              // e^2

    CTJacobianPoint r;
    FieldElement d2 = field_add(d, d);
    r.x = field_sub(f, d2);

    r.z = field_mul(p.y, p.z);
    r.z = field_add(r.z, r.z);                 // 2*y*z

    FieldElement dx = field_sub(d, r.x);
    r.y = field_mul(e, dx);
    FieldElement c8 = field_add(c, c);
    c8 = field_add(c8, c8);
    c8 = field_add(c8, c8);
    r.y = field_sub(r.y, c8);

    r.infinity = p.infinity;
    return r;
}

// ---------------------------------------------------------------------------
// CT point add mixed (Brier-Joye complete: Jacobian + Affine -> Jacobian)
// ---------------------------------------------------------------------------
inline CTJacobianPoint ct_point_add_mixed(thread const CTJacobianPoint &p,
                                          thread const CTAffinePoint &q) {
    FieldElement z2 = field_sqr(p.z);
    FieldElement u2 = field_mul(q.x, z2);
    FieldElement z3 = field_mul(p.z, z2);
    FieldElement s2 = field_mul(q.y, z3);

    FieldElement h = field_sub(u2, p.x);
    FieldElement hh = field_sqr(h);
    FieldElement i_val = field_add(hh, hh);
    i_val = field_add(i_val, i_val);           // 4*h^2
    FieldElement j = field_mul(h, i_val);
    FieldElement rr = field_sub(s2, p.y);
    rr = field_add(rr, rr);                    // 2*(s2-y1)
    FieldElement v = field_mul(p.x, i_val);

    // x3 = r^2 - j - 2*v
    CTJacobianPoint result;
    FieldElement rr2 = field_sqr(rr);
    result.x = field_sub(rr2, j);
    FieldElement v2 = field_add(v, v);
    result.x = field_sub(result.x, v2);

    // y3 = r*(v-x3) - 2*y1*j
    FieldElement vx = field_sub(v, result.x);
    result.y = field_mul(rr, vx);
    FieldElement y1j = field_mul(p.y, j);
    y1j = field_add(y1j, y1j);
    result.y = field_sub(result.y, y1j);

    // z3 = 2*z1*h
    result.z = field_mul(p.z, h);
    result.z = field_add(result.z, result.z);

    // Degenerate case: h==0 && rr==0 -> P==Q, double
    // Degenerate case: h==0 && rr!=0 -> P==-Q, the sum is the point at
    // infinity. The formula above then gives z3 = 2*z1*h = 0, so the result
    // must carry the infinity flag (and canonical infinity coordinates), or the
    // Z = 0 value would be treated as a finite point by every later addition.
    // Masks are 32-bit (0 or 0xFFFFFFFF), the same width as CTJacobianPoint.infinity.
    uint h_zero = ct_field_is_zero_mask(h);
    uint rr_zero = ct_field_is_zero_mask(rr);
    uint same_point = h_zero & rr_zero;
    uint neg_point = h_zero & ~rr_zero & ~p.infinity & ~q.infinity;

    CTJacobianPoint p_dbl = ct_point_dbl(p);
    ct_point_cmov(result, p_dbl, same_point & ~p.infinity & ~q.infinity);

    // P == -Q -> result = O
    CTJacobianPoint inf = ct_point_infinity();
    ct_point_cmov(result, inf, neg_point);

    // P is infinity -> result = Q
    CTJacobianPoint q_jac;
    q_jac.x = q.x; q_jac.y = q.y;
    q_jac.z = field_one();
    q_jac.infinity = q.infinity;
    ct_point_cmov(result, q_jac, p.infinity);

    // Q is infinity -> result = P
    ct_point_cmov(result, p, q.infinity);

    // Final infinity flag: O + O, or P + (-P)
    result.infinity = (p.infinity & q.infinity) | neg_point;
    return result;
}

// ---------------------------------------------------------------------------
// CT batch field inverse (Montgomery trick)
// ---------------------------------------------------------------------------
inline void ct_batch_field_inv_metal(thread FieldElement* vals,
                                     thread FieldElement* invs, int n) {
    if (n <= 0) return;
    FieldElement acc[16];
    acc[0] = vals[0];
    for (int i = 1; i < n; ++i)
        acc[i] = field_mul(acc[i - 1], vals[i]);
    FieldElement inv_val = ct_field_inv(acc[n - 1]);
    for (int i = n - 1; i > 0; --i) {
        invs[i] = field_mul(inv_val, acc[i - 1]);
        inv_val = field_mul(inv_val, vals[i]);
    }
    invs[0] = inv_val;
}

// ---------------------------------------------------------------------------
// CT signed-digit scalar multiplication
// ---------------------------------------------------------------------------
// DPA hardening, CPU-parity signed-digit recoding. Line-for-line mirror of
// ct_scalar_mul_point / ct_generator_mul_impl in
// src/opencl/kernels/secp256k1_ct_point.cl, in 8x32-bit limbs.
// ct_signed_digit_recode (secp256k1_ct_scalar.h) maps k to v1, v2 whose 5-bit
// groups are odd, nonzero digits. Each table holds the 16 odd multiples
// 1Q, 3Q, ..., 31Q (Q = P or lambda*P); a negative digit is a CT conditional
// negation of y. No table entry is the identity and the accumulator is seeded
// from the first lookup. ct_point_add_mixed covers P + Q, P + P and P + (-P)
// in one trace. Per call: 125 doublings + 51 mixed additions + 52 lookups.

// Odd multiples of G in 8x32 LE: (2i+1)G for i = 0..15,
// each entry 8 limbs X + 8 limbs Y. Same values as CT_SD_G_ODD (CUDA/OpenCL).
constant uint CT_SD_G_ODD_METAL[16][16] = {
    // 1G
    { 0x16F81798u, 0x59F2815Bu, 0x2DCE28D9u, 0x029BFCDBu,
      0xCE870B07u, 0x55A06295u, 0xF9DCBBACu, 0x79BE667Eu,
      0xFB10D4B8u, 0x9C47D08Fu, 0xA6855419u, 0xFD17B448u,
      0x0E1108A8u, 0x5DA4FBFCu, 0x26A3C465u, 0x483ADA77u },
    // 3G
    { 0xBCE036F9u, 0x8601F113u, 0x836F99B0u, 0xB531C845u,
      0xF89D5229u, 0x49344F85u, 0x9258C310u, 0xF9308A01u,
      0x84B8E672u, 0x6CB9FD75u, 0x34C2231Bu, 0x6500A999u,
      0x2A37F356u, 0x0FE337E6u, 0x632DE814u, 0x388F7B0Fu },
    // 5G
    { 0xB240EFE4u, 0xCBA8D569u, 0xDC619AB7u, 0xE88B84BDu,
      0x0A5C5128u, 0x55B4A725u, 0x1A072093u, 0x2F8BDE4Du,
      0xA6AC62D6u, 0xDCA87D3Au, 0xAB0D6840u, 0xF788271Bu,
      0xA6C9C426u, 0xD4DBA9DDu, 0x36E5E3D6u, 0xD8AC2226u },
    // 7G
    { 0xCAC4F9BCu, 0xE92BDDEDu, 0x0330E39Cu, 0x3D419B7Eu,
      0xF2EA7A0Eu, 0xA398F365u, 0x6E5DB4EAu, 0x5CBDF064u,
      0x087264DAu, 0xA5082628u, 0x13FDE7B5u, 0xA813D0B8u,
      0x861A54DBu, 0xA3178D6Du, 0xBA255960u, 0x6AEBCA40u },
    // 9G
    { 0xFC27CCBEu, 0xC35F110Du, 0x4C57E714u, 0xE0979697u,
      0x9F559ABDu, 0x09AD178Au, 0xF0C7F653u, 0xACD484E2u,
      0xC64F9C37u, 0x05CC262Au, 0x375F8E0Fu, 0xADD888A4u,
      0x763B61E9u, 0x64380971u, 0xB0A7D9FDu, 0xCC338921u },
    // 11G
    { 0x5DA008CBu, 0xBBEC1789u, 0xE5C17891u, 0x5649980Bu,
      0x70C65AACu, 0x5EF4246Bu, 0x58A9411Eu, 0x774AE7F8u,
      0xC953C61Bu, 0x301D74C9u, 0xDFF9D6A8u, 0x372DB1E2u,
      0xD7B7B365u, 0x0243DD56u, 0xEB6B5E19u, 0xD984A032u },
    // 13G
    { 0x19405AA8u, 0xDEEDDF8Fu, 0x610E58CDu, 0xB075FBC6u,
      0xC3748651u, 0xC7D1D205u, 0xD975288Bu, 0xF28773C2u,
      0xDB03ED81u, 0x29B5CB52u, 0x521FA91Fu, 0x3A1A06DAu,
      0x65CDAF47u, 0x758212EBu, 0x8D880A89u, 0x0AB0902Eu },
    // 15G
    { 0xE27E080Eu, 0x44ADBCF8u, 0x3C85F79Eu, 0x31E5946Fu,
      0x095FF411u, 0x5A465AE3u, 0x7D43EA96u, 0xD7924D4Fu,
      0xF6A26B58u, 0xC504DC9Fu, 0xD896D3A5u, 0xEA40AF2Bu,
      0x28CC6DEFu, 0x83842EC2u, 0xA86C72A6u, 0x581E2872u },
    // 17G
    { 0x4A2D4A34u, 0x66E4FAA0u, 0x79B97687u, 0xEB9898AEu,
      0x07EACF21u, 0xA420FEE8u, 0xDB677750u, 0xDEFDEA4Cu,
      0x9E56EB77u, 0xCFB199F6u, 0x4A95C0F6u, 0xCED1F4A0u,
      0xD2A93DAEu, 0xE997B0EAu, 0x94635168u, 0x4211AB06u },
    // 19G
    { 0x38385B6Cu, 0x74756561u, 0xD7E86D27u, 0xF06ACFEBu,
      0x444F4979u, 0x93EF5CFFu, 0x97A443D2u, 0x2B4EA0A7u,
      0xE5C09B7Au, 0xB570C854u, 0x50269763u, 0x1A01F60Cu,
      0x5A1C8613u, 0xB343083Bu, 0x37945D93u, 0x85E89BC0u },
    // 21G
    { 0x25BE59D5u, 0x81340AEFu, 0x71F81071u, 0x1D9AD402u,
      0x2CE33330u, 0x4F93FA33u, 0x4CDD1256u, 0x352BBF4Au,
      0xCF81998Cu, 0x67BD3D8Bu, 0x71B1039Cu, 0x4A1B3B2Eu,
      0x9DDA3E1Fu, 0xD59C1825u, 0x5348F534u, 0x321EB407u },
    // 23G
    { 0x4ECACC3Fu, 0xDC9CDADDu, 0xEFF5FF29u, 0xE42AB8DFu,
      0x59879124u, 0x02300105u, 0x6B38D11Bu, 0x2FA2104Du,
      0x532B7D67u, 0x423BA76Bu, 0xFC882648u, 0x181D70ECu,
      0x5BD5DD80u, 0xB6456933u, 0x295DD865u, 0x02DE1068u },
    // 25G
    { 0xF5453714u, 0x69CA0CD7u, 0xE09572E2u, 0x263C3D84u,
      0x66EDDA83u, 0xAB21A9B0u, 0x09B4D68Du, 0x9248279Bu,
      0x97CB3402u, 0xE54A32CEu, 0x887912FFu, 0x3FC0DE2Au,
      0xDEA2B1FFu, 0x5D1AA71Bu, 0xF234AADEu, 0x73016F7Bu },
    // 27G
    { 0x3DEE8729u, 0x7E996D44u, 0x4BF615C0u, 0x2F570E14u,
      0xB0BEB752u, 0x8E70132Fu, 0xE3A8BF27u, 0xDAED4F2Bu,
      0x90BE1C55u, 0xAB40E522u, 0xF3AFA726u, 0x3F83C230u,
      0x7EF8D700u, 0xD4A1ACA8u, 0x7D6C98E8u, 0xA69DCE4Au },
    // 29G
    { 0x7D22E7DBu, 0xE6A3B5E8u, 0xFDF281B0u, 0x11ECD9E9u,
      0xCBB19F90u, 0x8ACF28D7u, 0x065D812Eu, 0xC44D12C7u,
      0x0E0E6482u, 0xA039063Fu, 0x1EDF61C5u, 0x0E106E86u,
      0xC982FDACu, 0x76C45926u, 0xCE326CDCu, 0x2119A460u },
    // 31G
    { 0xD269E6B4u, 0xB61C65CBu, 0x36C28063u, 0x152B6953u,
      0xDED60853u, 0xC89A20CFu, 0xDC698504u, 0x6A245BF6u,
      0x100D8A82u, 0xFD5E6348u, 0xD0423B6Eu, 0x8B33BA48u,
      0xF16A24ADu, 0x8B3F5126u, 0xC2BD4A70u, 0xE022CF42u },
};

// lambda * (2i+1)G = (beta * x, y) for i = 0..15, same layout.
constant uint CT_SD_LAMBDA_G_ODD_METAL[16][16] = {
    // lambda*1G
    { 0x00B88FCBu, 0xA7BBA044u, 0x7F15E98Du, 0x87284406u,
      0x96902325u, 0xAB0102B6u, 0x9DA01887u, 0xBCACE2E9u,
      0xFB10D4B8u, 0x9C47D08Fu, 0xA6855419u, 0xFD17B448u,
      0x0E1108A8u, 0x5DA4FBFCu, 0x26A3C465u, 0x483ADA77u },
    // lambda*3G
    { 0x77206B2Fu, 0xF7F0728Cu, 0xC6DC8E1Cu, 0x8AF1E022u,
      0x2A28FA2Fu, 0x8DCD8DCFu, 0x731F9B4Bu, 0xDF6EDF03u,
      0x84B8E672u, 0x6CB9FD75u, 0x34C2231Bu, 0x6500A999u,
      0x2A37F356u, 0x0FE337E6u, 0x632DE814u, 0x388F7B0Fu },
    // lambda*5G
    { 0x95A83668u, 0x138C6946u, 0xE0D097CCu, 0xA045693Eu,
      0xCCB94671u, 0xF79F54FBu, 0xACDA49DFu, 0x337B52E3u,
      0xA6AC62D6u, 0xDCA87D3Au, 0xAB0D6840u, 0xF788271Bu,
      0xA6C9C426u, 0xD4DBA9DDu, 0x36E5E3D6u, 0xD8AC2226u },
    // lambda*7G
    { 0x4E53BC94u, 0x3BC4686Eu, 0x0FAF7AAAu, 0x0D3B20E2u,
      0xC095C06Eu, 0xA4FEC4D1u, 0x4BEA0B77u, 0x13F26E75u,
      0x087264DAu, 0xA5082628u, 0x13FDE7B5u, 0xA813D0B8u,
      0x861A54DBu, 0xA3178D6Du, 0xBA255960u, 0x6AEBCA40u },
    // lambda*9G
    { 0x65953A52u, 0x20CD912Eu, 0xEF6D44E1u, 0xB565CDF5u,
      0xEC58AB20u, 0x7B6558AFu, 0x7E44E819u, 0x87B40403u,
      0xC64F9C37u, 0x05CC262Au, 0x375F8E0Fu, 0xADD888A4u,
      0x763B61E9u, 0x64380971u, 0xB0A7D9FDu, 0xCC338921u },
    // lambda*11G
    { 0xBB209CE7u, 0xC5FF4334u, 0x0B5FF620u, 0x79859BB7u,
      0xBEBF1A26u, 0x8D897C41u, 0x171DAC1Du, 0x51F4D3D1u,
      0xC953C61Bu, 0x301D74C9u, 0xDFF9D6A8u, 0x372DB1E2u,
      0xD7B7B365u, 0x0243DD56u, 0xEB6B5E19u, 0xD984A032u },
    // lambda*13G
    { 0x475FB678u, 0x60AAEE6Au, 0x4A3D0562u, 0x32907ED7u,
      0x78FC783Bu, 0x07046C45u, 0x4BB890A2u, 0xF14D5837u,
      0xDB03ED81u, 0x29B5CB52u, 0x521FA91Fu, 0x3A1A06DAu,
      0x65CDAF47u, 0x758212EBu, 0x8D880A89u, 0x0AB0902Eu },
    // lambda*15G
    { 0x71B1B3B4u, 0x3AC0A40Cu, 0xC1C0A639u, 0x05CC3BC9u,
      0x512B6948u, 0x0E1B4825u, 0xF5F9454Au, 0x805F1105u,
      0xF6A26B58u, 0xC504DC9Fu, 0xD896D3A5u, 0xEA40AF2Bu,
      0x28CC6DEFu, 0x83842EC2u, 0xA86C72A6u, 0x581E2872u },
    // lambda*17G
    { 0xF6433CC9u, 0xC640B26Au, 0xA6754102u, 0x5CD58547u,
      0xC8986867u, 0xDD08754Cu, 0xA1F110E2u, 0xC2E95843u,
      0x9E56EB77u, 0xCFB199F6u, 0x4A95C0F6u, 0xCED1F4A0u,
      0xD2A93DAEu, 0xE997B0EAu, 0x94635168u, 0x4211AB06u },
    // lambda*19G
    { 0x2ED76769u, 0x5D2EB914u, 0xD78EEB1Cu, 0x57BAFB25u,
      0xBFC45CC5u, 0x3272082Du, 0x5A6BB0F6u, 0x54F51A8Fu,
      0xE5C09B7Au, 0xB570C854u, 0x50269763u, 0x1A01F60Cu,
      0x5A1C8613u, 0xB343083Bu, 0x37945D93u, 0x85E89BC0u },
    // lambda*21G
    { 0x69CBBC35u, 0x2FDEAAB0u, 0x809F2969u, 0x592BC884u,
      0x0A204325u, 0xA63D667Au, 0x9B7E452Eu, 0x680EB70Fu,
      0xCF81998Cu, 0x67BD3D8Bu, 0x71B1039Cu, 0x4A1B3B2Eu,
      0x9DDA3E1Fu, 0xD59C1825u, 0x5348F534u, 0x321EB407u },
    // lambda*23G
    { 0x788930FCu, 0xB6704DCEu, 0x34A09B26u, 0x47C5360Fu,
      0x3AED4DA4u, 0xCFE162A0u, 0x1659BC6Eu, 0xBAE0440Bu,
      0x532B7D67u, 0x423BA76Bu, 0xFC882648u, 0x181D70ECu,
      0x5BD5DD80u, 0xB6456933u, 0x295DD865u, 0x02DE1068u },
    // lambda*25G
    { 0xEF3195BEu, 0x8D758E87u, 0x8400AA85u, 0xE15B71F6u,
      0x301D395Fu, 0x1F7497E0u, 0x5468C831u, 0xF7554ECEu,
      0x97CB3402u, 0xE54A32CEu, 0x887912FFu, 0x3FC0DE2Au,
      0xDEA2B1FFu, 0x5D1AA71Bu, 0xF234AADEu, 0x73016F7Bu },
    // lambda*27G
    { 0xF61B7229u, 0x837A2DFEu, 0x1318A794u, 0x546322C6u,
      0x1AC76911u, 0x1D6D435Fu, 0xE497BE98u, 0x8CA980CFu,
      0x90BE1C55u, 0xAB40E522u, 0xF3AFA726u, 0x3F83C230u,
      0x7EF8D700u, 0xD4A1ACA8u, 0x7D6C98E8u, 0xA69DCE4Au },
    // lambda*29G
    { 0xD53BA020u, 0xC5C56571u, 0x119BD70Cu, 0x1B9C0525u,
      0x0658F9EBu, 0x188C807Eu, 0x73B31775u, 0xE48590B3u,
      0x0E0E6482u, 0xA039063Fu, 0x1EDF61C5u, 0x0E106E86u,
      0xC982FDACu, 0x76C45926u, 0xCE326CDCu, 0x2119A460u },
    // lambda*31G
    { 0xAFAC1B9Bu, 0x8F8022A6u, 0x5945EB46u, 0x20BA5001u,
      0x83B19A3Au, 0xE84D2751u, 0xDAE527C2u, 0xE6034C74u,
      0x100D8A82u, 0xFD5E6348u, 0xD0423B6Eu, 0x8B33BA48u,
      0xF16A24ADu, 0x8B3F5126u, 0xC2BD4A70u, 0xE022CF42u },
};

// Odd-multiple lookup from a thread table: scans all 16 entries, then
// CT-negates y for a negative digit. The result is never the identity.
inline CTAffinePoint ct_sd_table_lookup(thread const CTAffinePoint* table, uint group_bits) {
    uint index, neg;
    ct_sd_digit(group_bits, index, neg);
    CTAffinePoint out = table[0];
    for (int m = 1; m < CT_SD_TABLE_SIZE; ++m)
        ct_aff_cmov(out, table[m], ct_eq_mask((uint)m, index));
    out.infinity = 0;
    ct_point_cneg_y(out, neg);
    return out;
}

// Same lookup straight from a constant odd-multiple table, passed flattened
// (16 entries x 16 limbs).
inline CTAffinePoint ct_sd_const_table_lookup(constant const uint *table, uint group_bits) {
    uint index, neg;
    ct_sd_digit(group_bits, index, neg);
    CTAffinePoint out;
    for (int j = 0; j < 8; ++j) {
        out.x.limbs[j] = table[j];
        out.y.limbs[j] = table[j + 8];
    }
    for (int m = 1; m < CT_SD_TABLE_SIZE; ++m) {
        uint const mask = ct_eq_mask((uint)m, index);
        for (int j = 0; j < 8; ++j) {
            out.x.limbs[j] = (out.x.limbs[j] & ~mask) | (table[m * 16 + j] & mask);
            out.y.limbs[j] = (out.y.limbs[j] & ~mask) | (table[m * 16 + j + 8] & mask);
        }
    }
    out.infinity = 0;
    ct_point_cneg_y(out, neg);
    return out;
}

// A result equal to the point at infinity (k = 0, or P = infinity) gets the
// encoding these multipliers always returned: x = y = 0, z = 1, infinity set.
// Mask-based, no branch.
inline void ct_point_clear_if_infinity(thread CTJacobianPoint &r) {
    uint const keep = ~r.infinity;
    FieldElement one = field_one();
    for (int i = 0; i < 8; ++i) {
        r.x.limbs[i] &= keep;
        r.y.limbs[i] &= keep;
        r.z.limbs[i] = (r.z.limbs[i] & keep) | (one.limbs[i] & ~keep);
    }
}

// Accumulator seed: the first lookup as a Jacobian point with Z = 1.
inline CTJacobianPoint ct_sd_seed(thread const CTAffinePoint &t) {
    CTJacobianPoint acc;
    acc.x = t.x;
    acc.y = t.y;
    acc.z = field_one();
    acc.infinity = 0;
    return acc;
}

// ---------------------------------------------------------------------------
// CT scalar multiplication: k*P (variable base)
// ---------------------------------------------------------------------------
// The odd-multiple table of P is built at runtime. P = infinity is fail-closed
// as before: the table is built from G in its place (so it never holds the
// identity) and the result is forced to infinity.
inline CTJacobianPoint ct_scalar_mul_point(thread const CTJacobianPoint &p_in,
                                           thread const Scalar256 &k) {
    CTJacobianPoint p = p_in;
    uint const p_inf = p.infinity;
    CTJacobianPoint gen;
    for (int j = 0; j < 8; ++j) {
        gen.x.limbs[j] = CT_SD_G_ODD_METAL[0][j];
        gen.y.limbs[j] = CT_SD_G_ODD_METAL[0][j + 8];
    }
    gen.z = field_one();
    gen.infinity = 0;
    ct_point_cmov(p, gen, p_inf);

    CTSignedDigitsMetal sd = ct_signed_digit_recode(k);

    // 2P in affine (one inversion), then (2i+1)P = (2i-1)P + 2P by CT mixed adds
    CTJacobianPoint p2j = ct_point_dbl(p);
    FieldElement zi = ct_field_inv(p2j.z);
    FieldElement zi2 = field_sqr(zi);
    FieldElement zi3 = field_mul(zi, zi2);
    CTAffinePoint p2;
    p2.x = field_mul(p2j.x, zi2);
    p2.y = field_mul(p2j.y, zi3);
    p2.infinity = 0;

    CTJacobianPoint jac_pts[CT_SD_TABLE_SIZE];
    jac_pts[0] = p;
    for (int i = 1; i < CT_SD_TABLE_SIZE; ++i)
        jac_pts[i] = ct_point_add_mixed(jac_pts[i - 1], p2);

    // Batch invert the 16 Z values, then affine odd multiples of P and of
    // lambda*P = (beta*x, y). Uses canonical BETA_LIMBS from secp256k1_point.h.
    FieldElement z_vals[CT_SD_TABLE_SIZE], z_inv_vals[CT_SD_TABLE_SIZE];
    for (int i = 0; i < CT_SD_TABLE_SIZE; ++i) z_vals[i] = jac_pts[i].z;
    ct_batch_field_inv_metal(z_vals, z_inv_vals, CT_SD_TABLE_SIZE);
    FieldElement beta;
    for (int i = 0; i < 8; ++i) beta.limbs[i] = BETA_LIMBS[i];
    CTAffinePoint table_a[CT_SD_TABLE_SIZE];
    CTAffinePoint table_b[CT_SD_TABLE_SIZE];
    for (int i = 0; i < CT_SD_TABLE_SIZE; ++i) {
        FieldElement w2 = field_sqr(z_inv_vals[i]);
        FieldElement w3 = field_mul(z_inv_vals[i], w2);
        table_a[i].x = field_mul(jac_pts[i].x, w2);
        table_a[i].y = field_mul(jac_pts[i].y, w3);
        table_a[i].infinity = 0;
        table_b[i].x = field_mul(table_a[i].x, beta);
        table_b[i].y = table_a[i].y;
        table_b[i].infinity = 0;
    }

    // Seed from the top group, then 25 x (5 doublings + 2 adds).
    int const top = (CT_SD_GROUPS - 1) * CT_SD_GROUP_SIZE;
    CTAffinePoint t = ct_sd_table_lookup(table_a, (uint)ct_scalar_window(sd.v1, top, CT_SD_GROUP_SIZE));
    CTJacobianPoint acc = ct_sd_seed(t);
    t = ct_sd_table_lookup(table_b, (uint)ct_scalar_window(sd.v2, top, CT_SD_GROUP_SIZE));
    acc = ct_point_add_mixed(acc, t);

    for (int grp = CT_SD_GROUPS - 2; grp >= 0; --grp) {
        for (int d = 0; d < CT_SD_GROUP_SIZE; ++d)
            acc = ct_point_dbl(acc);
        int const pos = grp * CT_SD_GROUP_SIZE;
        t = ct_sd_table_lookup(table_a, (uint)ct_scalar_window(sd.v1, pos, CT_SD_GROUP_SIZE));
        acc = ct_point_add_mixed(acc, t);
        t = ct_sd_table_lookup(table_b, (uint)ct_scalar_window(sd.v2, pos, CT_SD_GROUP_SIZE));
        acc = ct_point_add_mixed(acc, t);
    }

    acc.infinity |= p_inf;
    ct_point_clear_if_infinity(acc);
    return acc;
}

// ---------------------------------------------------------------------------
// CT generator multiplication: k*G (fixed base)
// ---------------------------------------------------------------------------
// Same signed-digit ladder, with the odd multiples of G and lambda*G read
// straight from constant memory (every entry scanned).
inline CTJacobianPoint ct_generator_mul_metal(thread const Scalar256 &k) {
    CTSignedDigitsMetal sd = ct_signed_digit_recode(k);

    int const top = (CT_SD_GROUPS - 1) * CT_SD_GROUP_SIZE;
    CTAffinePoint t = ct_sd_const_table_lookup(&CT_SD_G_ODD_METAL[0][0],
                                               (uint)ct_scalar_window(sd.v1, top, CT_SD_GROUP_SIZE));
    CTJacobianPoint acc = ct_sd_seed(t);
    t = ct_sd_const_table_lookup(&CT_SD_LAMBDA_G_ODD_METAL[0][0],
                                 (uint)ct_scalar_window(sd.v2, top, CT_SD_GROUP_SIZE));
    acc = ct_point_add_mixed(acc, t);

    for (int grp = CT_SD_GROUPS - 2; grp >= 0; --grp) {
        for (int d = 0; d < CT_SD_GROUP_SIZE; ++d)
            acc = ct_point_dbl(acc);
        int const pos = grp * CT_SD_GROUP_SIZE;
        t = ct_sd_const_table_lookup(&CT_SD_G_ODD_METAL[0][0],
                                     (uint)ct_scalar_window(sd.v1, pos, CT_SD_GROUP_SIZE));
        acc = ct_point_add_mixed(acc, t);
        t = ct_sd_const_table_lookup(&CT_SD_LAMBDA_G_ODD_METAL[0][0],
                                     (uint)ct_scalar_window(sd.v2, pos, CT_SD_GROUP_SIZE));
        acc = ct_point_add_mixed(acc, t);
    }

    ct_point_clear_if_infinity(acc);
    return acc;
}

#endif // SECP256K1_CT_POINT_H
