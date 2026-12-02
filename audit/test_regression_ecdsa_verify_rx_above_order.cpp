// ============================================================================
// test_regression_ecdsa_verify_rx_above_order.cpp
// ============================================================================
// Regression: ECDSA verification when x(R) lies in [n, p), so r = x(R) - n.
//
// ECDSA accepts when x(R) mod n == r. For the ~2^-128 of points whose x is at
// least the group order n, r is x(R) - n, and a verifier that compares x(R)
// with r directly -- or, projectively, only X == r*Z^2 without the
// (r < p - n and X == (r + n)*Z^2) branch -- rejects a valid signature. The
// GPU verifiers switched to that projective compare (CUDA / OpenCL, then
// Metal), so the branch is a consensus-relevant edge: one missing term and
// a valid signature verifies on the CPU but not on the GPU.
//
// Random signatures never reach this case, so it is constructed: step x up
// from n + t until 02||x lifts to a curve point R (x < p, x^3 + 7 a square),
// set r = x - n, pick z and a low s, and solve the verify equation for the key:
//     R = (z/s)*G + (r/s)*Q   =>   Q = r^-1 * (s*R - z*G).
// Two starting offsets (t = 1: r tiny; t ~ 2^120: r wide) and both parities
// of R (02 / 03) give four signatures.
//
// This module is the CPU oracle half (the GPU half is gpu_ecdsa_verify_rx_above_order):
//   RX-0  the fixture is what it claims: x(R) >= n, r = x - n < p - n
//   RX-1  ufsecp_ecdsa_verify and the C++ ecdsa_verify accept (r, s) for Q
//   RX-2  the non-reduced r' = x(R) (>= n) is rejected
//   RX-3  r + 1 is rejected (a real compare, not a range check)
//   RX-4  ufsecp_ecdsa_recover with recid = 2 | parity(R) returns Q; recid
//         without bit 1 does not
//   RX-5  (standalone target, shim linked) the libsecp256k1 shim accepts,
//         rejects r + 1, and recovers Q
// ============================================================================

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "secp256k1/ecdsa.hpp"
#include "secp256k1/scalar.hpp"
#include "ufsecp/ufsecp.h"

#if defined(SECP256K1_BUILD_COMPAT_SHIM)
#include "secp256k1.h"
#include "secp256k1_recovery.h"
#endif

#include "audit_check.hpp"

static int g_pass = 0, g_fail = 0;

namespace {

const std::uint8_t kOrderBE[32] = {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE,
    0xBA, 0xAE, 0xDC, 0xE6, 0xAF, 0x48, 0xA0, 0x3B, 0xBF, 0xD2, 0x5E, 0x8C, 0xD0, 0x36, 0x41, 0x41 };
const std::uint8_t kPMinusOrderBE[32] = {
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x45, 0x51, 0x23, 0x19, 0x50, 0xB7, 0x5F, 0xC4, 0x40, 0x2D, 0xA1, 0x72, 0x2F, 0xC9, 0xBA, 0xEE };

// out = a + b (big-endian, 256-bit, carry dropped)
void rx_add_be(std::uint8_t out[32], const std::uint8_t a[32], const std::uint8_t b[32]) {
    unsigned carry = 0;
    for (int i = 31; i >= 0; --i) {
        unsigned const s = static_cast<unsigned>(a[i]) + b[i] + carry;
        out[i] = static_cast<std::uint8_t>(s);
        carry = s >> 8;
    }
}

void rx_add_u32_be(std::uint8_t v[32], std::uint32_t k) {
    std::uint8_t b[32] = {};
    b[28] = static_cast<std::uint8_t>(k >> 24); b[29] = static_cast<std::uint8_t>(k >> 16);
    b[30] = static_cast<std::uint8_t>(k >> 8);  b[31] = static_cast<std::uint8_t>(k);
    rx_add_be(v, v, b);
}

struct RxFixture {
    std::uint8_t msg[32];
    std::uint8_t sig[64];        // r || s, r = x(R) - n
    std::uint8_t sig_rx[64];     // x(R) || s  (non-reduced r)
    std::uint8_t sig_r1[64];     // (r + 1) || s
    std::uint8_t pub[33];        // Q
    std::uint8_t R33[33];
    int recid;
};

// Builds one fixture; false when the construction fails (reported by caller).
bool rx_make(ufsecp_ctx* ctx, const std::uint8_t t0[32], std::uint8_t parity, RxFixture& f) {
    std::uint8_t t[32];
    std::memcpy(t, t0, 32);
    std::uint8_t cand[33];
    bool found = false;
    for (int tries = 0; tries < 1024 && !found; ++tries) {
        cand[0] = static_cast<std::uint8_t>(0x02 | parity);
        rx_add_be(cand + 1, kOrderBE, t);
        std::uint8_t out[33];
        if (ufsecp_pubkey_parse(ctx, cand, 33, out) == UFSECP_OK && std::memcmp(out, cand, 33) == 0)
            found = true;
        else
            rx_add_u32_be(t, 1);
    }
    if (!found) return false;
    std::memcpy(f.R33, cand, 33);

    // z and a low s (both nonzero, < n/2)
    for (int i = 0; i < 32; ++i) {
        f.msg[i] = static_cast<std::uint8_t>(0x3C + 7 * i + parity);
        f.sig[32 + i] = static_cast<std::uint8_t>(0x11 + 3 * i);
    }
    f.msg[0] = 0x5A;
    f.sig[32] = 0x2B;
    std::memcpy(f.sig, t, 32);                       // r = x - n = t

    // Q = r^-1 * (s*R - z*G)
    std::uint8_t sR[33], zG[33], nzG[33], T[33];
    if (ufsecp_pubkey_tweak_mul(ctx, f.R33, f.sig + 32, sR) != UFSECP_OK) return false;
    if (ufsecp_pubkey_create(ctx, f.msg, zG) != UFSECP_OK) return false;
    if (ufsecp_pubkey_negate(ctx, zG, nzG) != UFSECP_OK) return false;
    if (ufsecp_pubkey_add(ctx, sR, nzG, T) != UFSECP_OK) return false;
    auto const rinv = secp256k1::fast::Scalar::from_bytes(f.sig).inverse().to_bytes();
    if (ufsecp_pubkey_tweak_mul(ctx, T, rinv.data(), f.pub) != UFSECP_OK) return false;

    std::memcpy(f.sig_rx, f.sig, 64);
    std::memcpy(f.sig_rx, cand + 1, 32);             // r' = x(R)
    std::memcpy(f.sig_r1, f.sig, 64);
    rx_add_u32_be(f.sig_r1, 1);                      // r + 1
    f.recid = 2 | (parity & 1);
    return true;
}

bool rx_cpp_verify(const std::uint8_t msg[32], const std::uint8_t sig64[64], const std::uint8_t pub33[33]) {
    secp256k1::ECDSASignature s;
    if (!secp256k1::ECDSASignature::parse_compact_strict(sig64, s)) return false;
    secp256k1::EcdsaPublicKey pk;
    if (!secp256k1::ecdsa_pubkey_parse(pk, pub33, 33)) return false;
    return secp256k1::ecdsa_verify(msg, pk, s);
}

} // namespace

int test_regression_ecdsa_verify_rx_above_order_run() {
    g_pass = 0; g_fail = 0;
    std::printf("======================================================================\n");
    std::printf("  Regression: ECDSA verify with x(R) in [n, p) (r = x(R) - n), CPU\n");
    std::printf("======================================================================\n\n");

    ufsecp_ctx* ctx = nullptr;
    CHECK(ufsecp_ctx_create(&ctx) == UFSECP_OK && ctx != nullptr, "RX-0: CPU context");
    if (ctx == nullptr) return 1;

    std::uint8_t t_small[32] = {};
    t_small[31] = 1;
    std::uint8_t t_wide[32] = {};
    for (int i = 17; i < 32; ++i) t_wide[i] = static_cast<std::uint8_t>(0xA5 ^ (i * 29));
    t_wide[16] = 0x00;                                   // t < 2^120 << p - n

    std::vector<RxFixture> fx;
    const std::uint8_t* const starts[2] = { t_small, t_wide };
    for (const std::uint8_t* t0 : starts) {
        for (std::uint8_t parity = 0; parity < 2; ++parity) {
            RxFixture f{};
            bool const ok = rx_make(ctx, t0, parity, f);
            CHECK(ok, std::string("RX-0: fixture built (") + (t0 == t_small ? "t = 1" : "t ~ 2^120")
                  + ", R prefix " + (parity ? "03" : "02") + ")");
            if (ok) fx.push_back(f);
        }
    }

#if defined(SECP256K1_BUILD_COMPAT_SHIM)
    secp256k1_context* sctx = secp256k1_context_create(SECP256K1_CONTEXT_NONE);
    CHECK(sctx != nullptr, "RX-5: shim context");
#endif

    for (std::size_t i = 0; i < fx.size(); ++i) {
        const RxFixture& f = fx[i];
        char tag[48];
        std::snprintf(tag, sizeof(tag), "[fixture %zu] ", i);
        std::string const T = tag;

        CHECK(std::memcmp(f.R33 + 1, kOrderBE, 32) > 0 && std::memcmp(f.sig, kPMinusOrderBE, 32) < 0,
              T + "RX-0: x(R) >= n and r = x(R) - n < p - n");

        CHECK(ufsecp_ecdsa_verify(ctx, f.msg, f.sig, f.pub) == UFSECP_OK,
              T + "RX-1: ufsecp_ecdsa_verify accepts r = x(R) - n");
        CHECK(rx_cpp_verify(f.msg, f.sig, f.pub), T + "RX-1: C++ ecdsa_verify accepts r = x(R) - n");

        CHECK(ufsecp_ecdsa_verify(ctx, f.msg, f.sig_rx, f.pub) != UFSECP_OK,
              T + "RX-2: ufsecp_ecdsa_verify rejects the non-reduced r = x(R)");
        CHECK(!rx_cpp_verify(f.msg, f.sig_rx, f.pub), T + "RX-2: C++ ecdsa_verify rejects r = x(R)");

        CHECK(ufsecp_ecdsa_verify(ctx, f.msg, f.sig_r1, f.pub) != UFSECP_OK,
              T + "RX-3: ufsecp_ecdsa_verify rejects r + 1");
        CHECK(!rx_cpp_verify(f.msg, f.sig_r1, f.pub), T + "RX-3: C++ ecdsa_verify rejects r + 1");

        std::uint8_t rec[33] = {};
        CHECK(ufsecp_ecdsa_recover(ctx, f.msg, f.sig, f.recid, rec) == UFSECP_OK
                  && std::memcmp(rec, f.pub, 33) == 0,
              T + "RX-4: ufsecp_ecdsa_recover(recid = 2 | parity) returns Q");
        std::uint8_t rec_low[33] = {};
        ufsecp_error_t const e_low = ufsecp_ecdsa_recover(ctx, f.msg, f.sig, f.recid & 1, rec_low);
        CHECK(e_low != UFSECP_OK || std::memcmp(rec_low, f.pub, 33) != 0,
              T + "RX-4: recid without bit 1 (R.x = r) does not return Q");

#if defined(SECP256K1_BUILD_COMPAT_SHIM)
        if (sctx != nullptr) {
            secp256k1_pubkey pk;
            secp256k1_ecdsa_signature sg, sg1;
            bool const parsed = secp256k1_ec_pubkey_parse(sctx, &pk, f.pub, 33) == 1
                && secp256k1_ecdsa_signature_parse_compact(sctx, &sg, f.sig) == 1
                && secp256k1_ecdsa_signature_parse_compact(sctx, &sg1, f.sig_r1) == 1;
            CHECK(parsed, T + "RX-5: shim parses Q and the signatures");
            if (parsed) {
                CHECK(secp256k1_ecdsa_verify(sctx, &sg, f.msg, &pk) == 1,
                      T + "RX-5: shim secp256k1_ecdsa_verify accepts r = x(R) - n");
                CHECK(secp256k1_ecdsa_verify(sctx, &sg1, f.msg, &pk) == 0,
                      T + "RX-5: shim secp256k1_ecdsa_verify rejects r + 1");
            }
            secp256k1_ecdsa_recoverable_signature rs;
            secp256k1_pubkey rpk;
            std::uint8_t ser[33];
            std::size_t len = sizeof(ser);
            bool const rec_ok = secp256k1_ecdsa_recoverable_signature_parse_compact(sctx, &rs, f.sig, f.recid) == 1
                && secp256k1_ecdsa_recover(sctx, &rpk, &rs, f.msg) == 1
                && secp256k1_ec_pubkey_serialize(sctx, ser, &len, &rpk, SECP256K1_EC_COMPRESSED) == 1;
            CHECK(rec_ok && len == 33 && std::memcmp(ser, f.pub, 33) == 0,
                  T + "RX-5: shim secp256k1_ecdsa_recover(recid = 2 | parity) returns Q");
        }
#endif
    }

#if defined(SECP256K1_BUILD_COMPAT_SHIM)
    if (sctx != nullptr) secp256k1_context_destroy(sctx);
#else
    std::printf("  (shim checks RX-5 run in the shim-linked standalone target)\n");
#endif
    ufsecp_ctx_destroy(ctx);

    std::printf("\n[regression_ecdsa_verify_rx_above_order] %d/%d checks passed\n",
                g_pass, g_pass + g_fail);
    return (g_fail > 0) ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() {
    return test_regression_ecdsa_verify_rx_above_order_run();
}
#endif
