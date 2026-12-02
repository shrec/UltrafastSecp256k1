/* ============================================================================
 * test_gpu_ecdsa_verify_rx_above_order.cpp
 * ============================================================================
 * Regression: GPU ECDSA verification when x(R) lies in [n, p) (r = x(R) - n),
 * on every GPU backend compiled in and present, with the CPU as the oracle.
 *
 * The CUDA and OpenCL verifiers (then Metal) stopped inverting R.z and compare
 * x(R) mod n with r projectively:
 *     X == r*Z^2   or   (r < p - n  and  X == (r + n)*Z^2).
 * Without the second term every valid signature whose R has x(R) >= n is
 * rejected on the GPU while the CPU accepts it: a consensus split on a
 * (rare but constructible) valid signature. Random signatures never hit it,
 * so the fixture is built (see test_regression_ecdsa_verify_rx_above_order,
 * the CPU half): x = n + t lifted to R, r = t, Q = r^-1 * (s*R - z*G).
 *
 * Per backend (public GPU C ABI, include/ufsecp/ufsecp_gpu.h):
 *   GRX-1 ufsecp_gpu_ecdsa_verify_batch: a mixed batch (ordinary valid
 *         signatures, the x(R) >= n signatures, their r + 1 and their
 *         non-reduced r = x(R)) returns, row by row, ufsecp_ecdsa_verify --
 *         the x(R) >= n rows accept, r + 1 and r = x(R) reject
 *   GRX-2 ufsecp_gpu_ecdsa_verify_opaque_rows and _lbtc_columns: the same
 *         rows in libsecp opaque form return what the CPU opaque row API
 *         (secp256k1::ecdsa_batch_verify_opaque_rows) returns
 *   GRX-3 ufsecp_gpu_ecdsa_verify_collect: a valid row's marker is zeroed,
 *         an invalid row's marker is left, matching GRX-1
 *   GRX-4 ufsecp_gpu_ecrecover_batch with recid = 2 | parity(R) returns Q
 *         (and valid = 1), like ufsecp_ecdsa_recover
 *
 * Returns ADVISORY_SKIP_CODE (77) when no GPU backend/device is present, or
 * when no backend ran any of these ops; never 0 for a skip. An op a backend
 * reports UNSUPPORTED (or cannot run on this device) is skipped for that
 * backend only and printed.
 * ============================================================================ */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "secp256k1/batch_verify.hpp"
#include "secp256k1/scalar.hpp"
#include "ufsecp/ufsecp.h"
#include "ufsecp/ufsecp_gpu.h"

#ifndef ADVISORY_SKIP_CODE
#define ADVISORY_SKIP_CODE 77
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (cond) { ++g_pass; }                                                  \
        else { ++g_fail; std::printf("  FAIL: %s\n", std::string(msg).c_str()); } \
    } while (0)

namespace {

const std::uint8_t kOrderBE[32] = {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE,
    0xBA, 0xAE, 0xDC, 0xE6, 0xAF, 0x48, 0xA0, 0x3B, 0xBF, 0xD2, 0x5E, 0x8C, 0xD0, 0x36, 0x41, 0x41 };

void grx_add_be(std::uint8_t out[32], const std::uint8_t a[32], const std::uint8_t b[32]) {
    unsigned carry = 0;
    for (int i = 31; i >= 0; --i) {
        unsigned const s = static_cast<unsigned>(a[i]) + b[i] + carry;
        out[i] = static_cast<std::uint8_t>(s);
        carry = s >> 8;
    }
}

void grx_add_u32_be(std::uint8_t v[32], std::uint32_t k) {
    std::uint8_t b[32] = {};
    b[28] = static_cast<std::uint8_t>(k >> 24); b[29] = static_cast<std::uint8_t>(k >> 16);
    b[30] = static_cast<std::uint8_t>(k >> 8);  b[31] = static_cast<std::uint8_t>(k);
    grx_add_be(v, v, b);
}

struct Row {
    std::uint8_t msg[32];
    std::uint8_t pub[33];
    std::uint8_t sig[64];
    int recid;          // -1: not a recovery row
    const char* kind;
};

// x(R) >= n signature (same construction as the CPU half).
bool grx_make(ufsecp_ctx* ctx, const std::uint8_t t0[32], std::uint8_t parity,
              Row& ok, Row& r_plus_1, Row& r_unreduced) {
    std::uint8_t t[32];
    std::memcpy(t, t0, 32);
    std::uint8_t R33[33];
    bool found = false;
    for (int tries = 0; tries < 1024 && !found; ++tries) {
        R33[0] = static_cast<std::uint8_t>(0x02 | parity);
        grx_add_be(R33 + 1, kOrderBE, t);
        std::uint8_t out[33];
        if (ufsecp_pubkey_parse(ctx, R33, 33, out) == UFSECP_OK && std::memcmp(out, R33, 33) == 0)
            found = true;
        else
            grx_add_u32_be(t, 1);
    }
    if (!found) return false;
    for (int i = 0; i < 32; ++i) {
        ok.msg[i] = static_cast<std::uint8_t>(0x3C + 7 * i + parity);
        ok.sig[32 + i] = static_cast<std::uint8_t>(0x11 + 3 * i);
    }
    ok.msg[0] = 0x5A;
    ok.sig[32] = 0x2B;
    std::memcpy(ok.sig, t, 32);
    std::uint8_t sR[33], zG[33], nzG[33], T[33];
    if (ufsecp_pubkey_tweak_mul(ctx, R33, ok.sig + 32, sR) != UFSECP_OK) return false;
    if (ufsecp_pubkey_create(ctx, ok.msg, zG) != UFSECP_OK) return false;
    if (ufsecp_pubkey_negate(ctx, zG, nzG) != UFSECP_OK) return false;
    if (ufsecp_pubkey_add(ctx, sR, nzG, T) != UFSECP_OK) return false;
    auto const rinv = secp256k1::fast::Scalar::from_bytes(ok.sig).inverse().to_bytes();
    if (ufsecp_pubkey_tweak_mul(ctx, T, rinv.data(), ok.pub) != UFSECP_OK) return false;
    ok.recid = 2 | (parity & 1);
    ok.kind = "x(R) >= n, r = x(R) - n";
    r_plus_1 = ok;
    grx_add_u32_be(r_plus_1.sig, 1);
    r_plus_1.recid = -1;
    r_plus_1.kind = "r + 1";
    r_unreduced = ok;
    std::memcpy(r_unreduced.sig, R33 + 1, 32);
    r_unreduced.recid = -1;
    r_unreduced.kind = "r = x(R) (not reduced)";
    return true;
}

bool grx_ordinary(ufsecp_ctx* ctx, int seed, Row& row) {
    std::uint8_t sk[32];
    for (int i = 0; i < 32; ++i) {
        sk[i] = static_cast<std::uint8_t>(seed * 37 + i * 11 + 1);
        row.msg[i] = static_cast<std::uint8_t>(seed * 13 + i * 5 + 3);
    }
    sk[0] &= 0x7F;
    int recid = 0;
    if (ufsecp_pubkey_create(ctx, sk, row.pub) != UFSECP_OK) return false;
    if (ufsecp_ecdsa_sign_recoverable(ctx, row.msg, sk, row.sig, &recid) != UFSECP_OK) return false;
    row.recid = recid;
    row.kind = "ordinary";
    return true;
}

void grx_be_to_le(std::uint8_t* out, const std::uint8_t* in32) {
    for (int i = 0; i < 32; ++i) out[i] = in32[31 - i];
}

bool grx_unusable(ufsecp_error_t e) {
    return e == UFSECP_ERR_GPU_UNSUPPORTED || e == UFSECP_ERR_GPU_LAUNCH || e == UFSECP_ERR_GPU_MEMORY
        || e == UFSECP_ERR_GPU_BACKEND || e == UFSECP_ERR_GPU_QUEUE || e == UFSECP_ERR_GPU_DEVICE;
}

} // namespace

int test_gpu_ecdsa_verify_rx_above_order_run() {
    g_pass = 0; g_fail = 0;
    std::printf("=== GPU ECDSA verify with x(R) in [n, p) (r = x(R) - n) ===\n\n");

    ufsecp_ctx* cpu = nullptr;
    if (ufsecp_ctx_create(&cpu) != UFSECP_OK || cpu == nullptr) {
        std::printf("  FAIL: CPU context\n");
        return 1;
    }

    // ---- corpus ---------------------------------------------------------------
    std::vector<Row> rows;
    {
        Row o{};
        for (int i = 0; i < 3; ++i)
            if (grx_ordinary(cpu, i, o)) rows.push_back(o);
        std::uint8_t t_small[32] = {};
        t_small[31] = 1;
        std::uint8_t t_wide[32] = {};
        for (int i = 17; i < 32; ++i) t_wide[i] = static_cast<std::uint8_t>(0xA5 ^ (i * 29));
        const std::uint8_t* const starts[2] = { t_small, t_wide };
        int built = 0;
        for (const std::uint8_t* t0 : starts)
            for (std::uint8_t parity = 0; parity < 2; ++parity) {
                Row a{}, b{}, c{};
                if (grx_make(cpu, t0, parity, a, b, c)) {
                    rows.push_back(a); rows.push_back(b); rows.push_back(c);
                    ++built;
                }
            }
        CHECK(built == 4, "fixture: four x(R) >= n signatures built");
        for (int i = 3; i < 6; ++i)
            if (grx_ordinary(cpu, i, o)) rows.push_back(o);
    }
    const std::size_t n = rows.size();

    // CPU oracles
    std::vector<std::uint8_t> want(n), want_opaque(n, 0xEE);
    std::vector<std::uint8_t> opaque_rows, dig, pubs, osigs;
    for (std::size_t i = 0; i < n; ++i) {
        want[i] = ufsecp_ecdsa_verify(cpu, rows[i].msg, rows[i].sig, rows[i].pub) == UFSECP_OK ? 1 : 0;
        std::uint8_t le[64];
        grx_be_to_le(le, rows[i].sig);
        grx_be_to_le(le + 32, rows[i].sig + 32);
        opaque_rows.insert(opaque_rows.end(), rows[i].msg, rows[i].msg + 32);
        opaque_rows.insert(opaque_rows.end(), rows[i].pub, rows[i].pub + 33);
        opaque_rows.insert(opaque_rows.end(), le, le + 64);
        dig.insert(dig.end(), rows[i].msg, rows[i].msg + 32);
        pubs.insert(pubs.end(), rows[i].pub, rows[i].pub + 33);
        osigs.insert(osigs.end(), le, le + 64);
    }
    (void)secp256k1::ecdsa_batch_verify_opaque_rows(opaque_rows.data(), 129, n, want_opaque.data(), 1);
    for (std::size_t i = 0; i < n; ++i) {
        std::string const k = rows[i].kind;
        bool const expect = k == "ordinary" || k == "x(R) >= n, r = x(R) - n";
        CHECK(want[i] == (expect ? 1 : 0), "CPU oracle: row " + std::to_string(i) + " (" + k + ") verdict");
    }

    std::vector<std::uint8_t> msgs, cpubs, csigs;
    for (const Row& r : rows) {
        msgs.insert(msgs.end(), r.msg, r.msg + 32);
        cpubs.insert(cpubs.end(), r.pub, r.pub + 33);
        csigs.insert(csigs.end(), r.sig, r.sig + 64);
    }

    // ---- per backend ------------------------------------------------------------
    uint32_t ids[8] = {};
    uint32_t const nb = ufsecp_gpu_backend_count(ids, 8);
    int backends_run = 0, ops_run = 0;
    for (uint32_t b = 0; b < nb && b < 8; ++b) {
        if (!ufsecp_gpu_is_available(ids[b])) continue;
        ufsecp_gpu_ctx* g = nullptr;
        if (ufsecp_gpu_ctx_create(&g, ids[b], 0) != UFSECP_OK || g == nullptr) {
            std::printf("  SKIP: %s context could not be created\n", ufsecp_gpu_backend_name(ids[b]));
            continue;
        }
        ++backends_run;
        std::string const be = ufsecp_gpu_backend_name(ids[b]);
        std::printf("  [%s]\n", be.c_str());

        // GRX-1
        {
            std::vector<std::uint8_t> out(n, 0xEE);
            ufsecp_error_t const e = ufsecp_gpu_ecdsa_verify_batch(g, msgs.data(), cpubs.data(), csigs.data(), n, out.data());
            if (grx_unusable(e)) std::printf("    SKIP ecdsa_verify_batch (%s)\n", ufsecp_gpu_error_str(e));
            else {
                ++ops_run;
                CHECK(e == UFSECP_OK, be + " GRX-1: ecdsa_verify_batch returns OK");
                for (std::size_t i = 0; i < n && e == UFSECP_OK; ++i)
                    CHECK(out[i] == want[i], be + " GRX-1: ecdsa_verify_batch row " + std::to_string(i)
                          + " (" + rows[i].kind + ") == CPU");
            }
        }
        // GRX-2
        {
            std::vector<std::uint8_t> out(n, 0xEE);
            ufsecp_error_t const e = ufsecp_gpu_ecdsa_verify_opaque_rows(g, opaque_rows.data(), 129, n, out.data());
            if (grx_unusable(e)) std::printf("    SKIP ecdsa_verify_opaque_rows (%s)\n", ufsecp_gpu_error_str(e));
            else {
                ++ops_run;
                CHECK(e == UFSECP_OK, be + " GRX-2: ecdsa_verify_opaque_rows returns OK");
                for (std::size_t i = 0; i < n && e == UFSECP_OK; ++i)
                    CHECK(out[i] == want_opaque[i], be + " GRX-2: opaque row " + std::to_string(i)
                          + " (" + rows[i].kind + ") == CPU opaque rows");
            }
            std::vector<std::uint8_t> outc(n, 0xEE);
            ufsecp_error_t const ec = ufsecp_gpu_ecdsa_verify_lbtc_columns(g, dig.data(), pubs.data(), osigs.data(), n, outc.data());
            if (grx_unusable(ec)) std::printf("    SKIP ecdsa_verify_lbtc_columns (%s)\n", ufsecp_gpu_error_str(ec));
            else {
                ++ops_run;
                CHECK(ec == UFSECP_OK, be + " GRX-2: ecdsa_verify_lbtc_columns returns OK");
                for (std::size_t i = 0; i < n && ec == UFSECP_OK; ++i)
                    CHECK((outc[i] != 0) == (want_opaque[i] != 0), be + " GRX-2: column " + std::to_string(i)
                          + " (" + rows[i].kind + ") == CPU opaque rows");
            }
        }
        // GRX-3
        {
            std::vector<std::uint8_t> key(n, 0xA5);
            ufsecp_error_t const e = ufsecp_gpu_ecdsa_verify_collect(g, msgs.data(), cpubs.data(), csigs.data(), n, key.data());
            if (grx_unusable(e)) std::printf("    SKIP ecdsa_verify_collect (%s)\n", ufsecp_gpu_error_str(e));
            else {
                ++ops_run;
                CHECK(e == UFSECP_OK, be + " GRX-3: ecdsa_verify_collect returns OK");
                for (std::size_t i = 0; i < n && e == UFSECP_OK; ++i)
                    CHECK((key[i] == 0) == (want[i] == 1) && (key[i] == 0 || key[i] == 0xA5),
                          be + " GRX-3: collect row " + std::to_string(i) + " (" + rows[i].kind + ") == CPU");
            }
        }
        // GRX-4
        {
            std::vector<std::uint8_t> rm, rs;
            std::vector<int> rid;
            std::vector<std::size_t> idx;
            for (std::size_t i = 0; i < n; ++i) {
                if (rows[i].recid < 0) continue;
                rm.insert(rm.end(), rows[i].msg, rows[i].msg + 32);
                rs.insert(rs.end(), rows[i].sig, rows[i].sig + 64);
                rid.push_back(rows[i].recid);
                idx.push_back(i);
            }
            std::vector<std::uint8_t> pk(idx.size() * 33, 0xEE), valid(idx.size(), 0xEE);
            ufsecp_error_t const e = ufsecp_gpu_ecrecover_batch(g, rm.data(), rs.data(), rid.data(), idx.size(),
                                                                pk.data(), valid.data());
            if (grx_unusable(e)) std::printf("    SKIP ecrecover_batch (%s)\n", ufsecp_gpu_error_str(e));
            else {
                ++ops_run;
                CHECK(e == UFSECP_OK, be + " GRX-4: ecrecover_batch returns OK");
                for (std::size_t j = 0; j < idx.size() && e == UFSECP_OK; ++j) {
                    const Row& r = rows[idx[j]];
                    std::uint8_t cpu_pk[33] = {};
                    bool const cpu_ok = ufsecp_ecdsa_recover(cpu, r.msg, r.sig, r.recid, cpu_pk) == UFSECP_OK
                        && std::memcmp(cpu_pk, r.pub, 33) == 0;
                    CHECK(cpu_ok, "CPU ufsecp_ecdsa_recover row " + std::to_string(idx[j]) + " (" + r.kind
                          + ", recid " + std::to_string(r.recid) + ") returns Q");
                    CHECK(valid[j] == 1 && std::memcmp(pk.data() + j * 33, r.pub, 33) == 0,
                          be + " GRX-4: ecrecover row " + std::to_string(idx[j]) + " (" + r.kind
                          + ", recid " + std::to_string(r.recid) + ") returns Q");
                }
            }
        }
        ufsecp_gpu_ctx_destroy(g);
    }
    ufsecp_ctx_destroy(cpu);

    if (backends_run == 0 || ops_run == 0) {
        std::printf("\n  SKIP: no GPU backend/device ran these ops (advisory skip, %d checks)\n", g_pass + g_fail);
        return g_fail > 0 ? 1 : ADVISORY_SKIP_CODE;
    }
    std::printf("\n=== gpu_ecdsa_verify_rx_above_order: %d passed, %d failed (%d backends, %d ops) ===\n",
                g_pass, g_fail, backends_run, ops_run);
    return g_fail > 0 ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() { return test_gpu_ecdsa_verify_rx_above_order_run(); }
#endif
