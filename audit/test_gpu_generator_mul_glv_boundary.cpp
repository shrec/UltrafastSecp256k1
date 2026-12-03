/* ============================================================================
 * test_gpu_generator_mul_glv_boundary.cpp
 * ============================================================================
 * Regression: GPU k*G equals the CPU at GLV-boundary scalars, on every GPU
 * backend compiled in and present (public GPU C ABI, CPU oracle).
 *
 * ufsecp_gpu_generator_mul_batch runs the CONSTANT-TIME generator multiplier
 * on CUDA (ct_generator_mul_batch_kernel) and Metal (generator_mul_batch ->
 * ct_generator_mul_metal); OpenCL runs its windowed generator multiplier. The
 * CT multipliers split s = (k + K)/2 with a CT GLV decomposition and read only
 * 128-bit halves; when the OpenCL / Metal split was a stub (k1 = k, k2 = 0)
 * the top bits of almost every k were dropped and CT k*G was wrong. The
 * existing equivalence test uses masked random scalars only; this one aims at
 * the split's corners, where a wrong lattice constant, a dropped rounding
 * carry or a wrong sign mask shows first.
 *
 *   GGB-1 for 1, 2, 3, n-1, n-2, lambda, lambda +- 1, -lambda, 2^127,
 *         2^128 - 1, 2^128, 2^128 + 1, (n-1)/2, (n+1)/2, a + b*lambda with
 *         |a|, |b| ~ 2^127 in all four sign combinations, and 512 seeded
 *         full-range scalars: generator_mul_batch == ufsecp_pubkey_create
 *         (compressed), per backend
 *
 * Returns ADVISORY_SKIP_CODE (77) when no GPU backend/device is present or
 * none ran the op; never 0 for a skip.
 * ============================================================================ */

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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

using secp256k1::fast::Scalar;
using Limbs = std::array<std::uint64_t, 4>;

const Limbs kLambda = {{ 0xDF02967C1B23BD72ULL, 0x122E22EA20816678ULL,
                         0xA5261C028812645AULL, 0x5363AD4CC05C30E0ULL }};
const Limbs kHalfN = {{ 0xDFE92F46681B20A0ULL, 0x5D576E7357A4501DULL,
                        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL }};

std::uint64_t ggb_rng_state = 0x6A09E667F3BCC909ULL;
std::uint64_t ggb_rng() {
    ggb_rng_state ^= ggb_rng_state << 13;
    ggb_rng_state ^= ggb_rng_state >> 7;
    ggb_rng_state ^= ggb_rng_state << 17;
    return ggb_rng_state;
}

struct Named { Scalar k; std::string name; };

std::vector<Named> ggb_scalars() {
    std::vector<Named> v;
    Scalar const one = Scalar::one();
    Scalar const lam = Scalar::from_limbs(kLambda);
    Scalar const zero = Scalar::zero();
    v.push_back({ one, "1" });
    v.push_back({ Scalar::from_uint64(2), "2" });
    v.push_back({ Scalar::from_uint64(3), "3" });
    v.push_back({ zero - one, "n-1" });
    v.push_back({ zero - one - one, "n-2" });
    v.push_back({ lam, "lambda" });
    v.push_back({ lam + one, "lambda+1" });
    v.push_back({ lam - one, "lambda-1" });
    v.push_back({ lam.negate(), "-lambda" });
    v.push_back({ Scalar::from_limbs({{ 0, 0x8000000000000000ULL, 0, 0 }}), "2^127" });
    v.push_back({ Scalar::from_limbs({{ ~0ULL, ~0ULL, 0, 0 }}), "2^128-1" });
    v.push_back({ Scalar::from_limbs({{ 0, 0, 1, 0 }}), "2^128" });
    v.push_back({ Scalar::from_limbs({{ 1, 0, 1, 0 }}), "2^128+1" });
    v.push_back({ Scalar::from_limbs(kHalfN), "(n-1)/2" });
    v.push_back({ Scalar::from_limbs(kHalfN) + one, "(n+1)/2" });
    Scalar const a = Scalar::from_limbs({{ 0x0123456789ABCDEFULL, 0x7FFFFFFFFFFFFFF0ULL, 0, 0 }});
    Scalar const b = Scalar::from_limbs({{ 0xFEDCBA9876543210ULL, 0x7FFFFFFFFFFFFF00ULL, 0, 0 }});
    for (int sa = 0; sa < 2; ++sa)
        for (int sb = 0; sb < 2; ++sb)
            v.push_back({ (sa ? a.negate() : a) + (sb ? b.negate() : b) * lam,
                          std::string(sa ? "-a" : "a") + (sb ? "-b*lambda" : "+b*lambda") });
    for (int i = 0; i < 512; ++i) {
        Scalar const r = Scalar::from_limbs({{ ggb_rng(), ggb_rng(), ggb_rng(), ggb_rng() }});
        if (!r.is_zero()) v.push_back({ r, "random #" + std::to_string(i) });
    }
    return v;
}

bool ggb_unusable(ufsecp_error_t e) {
    return e == UFSECP_ERR_GPU_UNSUPPORTED || e == UFSECP_ERR_GPU_LAUNCH || e == UFSECP_ERR_GPU_MEMORY
        || e == UFSECP_ERR_GPU_BACKEND || e == UFSECP_ERR_GPU_QUEUE || e == UFSECP_ERR_GPU_DEVICE;
}

} // namespace

int test_gpu_generator_mul_glv_boundary_run() {
    g_pass = 0; g_fail = 0;
    std::printf("=== GPU k*G at GLV-boundary scalars vs CPU (every backend) ===\n\n");

    ufsecp_ctx* cpu = nullptr;
    if (ufsecp_ctx_create(&cpu) != UFSECP_OK || cpu == nullptr) {
        std::printf("  FAIL: CPU context\n");
        return 1;
    }
    std::vector<Named> const ks = ggb_scalars();
    std::size_t const n = ks.size();
    std::vector<std::uint8_t> sc(n * 32), want(n * 33);
    for (std::size_t i = 0; i < n; ++i) {
        ks[i].k.write_bytes(sc.data() + i * 32);
        CHECK(ufsecp_pubkey_create(cpu, sc.data() + i * 32, want.data() + i * 33) == UFSECP_OK,
              "CPU ufsecp_pubkey_create(" + ks[i].name + ")");
    }

    uint32_t ids[8] = {};
    uint32_t const nb = ufsecp_gpu_backend_count(ids, 8);
    int ran = 0;
    for (uint32_t b = 0; b < nb && b < 8; ++b) {
        if (!ufsecp_gpu_is_available(ids[b])) continue;
        ufsecp_gpu_ctx* g = nullptr;
        if (ufsecp_gpu_ctx_create(&g, ids[b], 0) != UFSECP_OK || g == nullptr) {
            std::printf("  SKIP: %s context could not be created\n", ufsecp_gpu_backend_name(ids[b]));
            continue;
        }
        std::string const be = ufsecp_gpu_backend_name(ids[b]);
        std::vector<std::uint8_t> out(n * 33, 0xEE);
        ufsecp_error_t const e = ufsecp_gpu_generator_mul_batch(g, sc.data(), n, out.data());
        if (ggb_unusable(e)) {
            std::printf("  SKIP: %s generator_mul_batch (%s)\n", be.c_str(), ufsecp_gpu_error_str(e));
        } else {
            ++ran;
            CHECK(e == UFSECP_OK, be + " GGB-1: generator_mul_batch returns OK");
            int bad = 0;
            for (std::size_t i = 0; i < n && e == UFSECP_OK; ++i) {
                if (std::memcmp(out.data() + i * 33, want.data() + i * 33, 33) != 0) {
                    if (bad < 6) std::printf("    %s mismatch at k = %s\n", be.c_str(), ks[i].name.c_str());
                    ++bad;
                }
            }
            CHECK(e == UFSECP_OK && bad == 0, be + " GGB-1: k*G == CPU on " + std::to_string(n)
                  + " GLV-boundary + seeded scalars (" + std::to_string(bad) + " mismatches)");
        }
        ufsecp_gpu_ctx_destroy(g);
    }
    ufsecp_ctx_destroy(cpu);

    if (ran == 0) {
        std::printf("\n  SKIP: no GPU backend/device ran generator_mul_batch (advisory skip)\n");
        return g_fail > 0 ? 1 : ADVISORY_SKIP_CODE;
    }
    std::printf("\n=== gpu_generator_mul_glv_boundary: %d passed, %d failed (%d backends) ===\n",
                g_pass, g_fail, ran);
    return g_fail > 0 ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() { return test_gpu_generator_mul_glv_boundary_run(); }
#endif
