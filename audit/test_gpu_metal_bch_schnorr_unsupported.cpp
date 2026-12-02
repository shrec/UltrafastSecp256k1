/* ============================================================================
 * test_gpu_metal_bch_schnorr_unsupported.cpp
 * ============================================================================
 * Regression (Metal, runtime): on the Apple Paravirtual device -- the GPU of
 * macOS virtual machines, including the macOS CI runners -- BCH 2019 Schnorr
 * batch verification reports UNSUPPORTED, clears its outputs, and leaves the
 * rest of the Metal backend working.
 *
 * That device cannot compile the bch_schnorr_verify_batch kernel, and on
 * macOS 15 the failed compile also made every later pipeline compile in the
 * process fail: one BCH call disabled the whole Metal backend (the BIP-352
 * and gpu_abi_gate checks after it went red). The Metal backend now returns
 * Unsupported on a device whose name contains "Paravirtual" without
 * compiling that pipeline (source guard: regression_metal_buffer_binding_order
 * MBB-6).
 *
 * On a Metal device whose name contains "Paravirtual":
 *   MBU-1 ufsecp_gpu_bch_schnorr_verify_batch returns
 *         UFSECP_ERR_GPU_UNSUPPORTED and every out_results byte (pre-filled
 *         with 0xA5) is 0 -- no success verdict is written; a second call
 *         behaves the same
 *   MBU-2 afterwards the backend still works: hash160_pubkey_batch of the
 *         generator (02||Gx and the 0x03 twin of a second key) returns the
 *         known answer / the CPU hash, and ecdsa_verify_batch accepts a valid
 *         CPU signature and rejects a tampered one
 *
 * Everywhere else (no Metal backend, or a Metal device that is not
 * paravirtual) the module returns ADVISORY_SKIP_CODE (77): the behaviour under
 * test only exists on that device. Never 0 for a skip.
 * ============================================================================ */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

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

// hash160(02 || Gx) -- the compressed generator.
const std::uint8_t kHash160G[20] = {
    0x75, 0x1e, 0x76, 0xe8, 0x19, 0x91, 0x96, 0xd4, 0x54, 0x94,
    0x1c, 0x45, 0xd1, 0xb3, 0xa3, 0x23, 0xf1, 0x43, 0x3b, 0xd6 };

bool mbu_all_zero(const std::uint8_t* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (p[i] != 0) return false;
    return true;
}

} // namespace

int test_gpu_metal_bch_schnorr_unsupported_run() {
    g_pass = 0; g_fail = 0;
    std::printf("=== Metal Paravirtual: BCH Schnorr batch verify reports unsupported, outputs cleared ===\n\n");

    if (!ufsecp_gpu_is_available(UFSECP_GPU_BACKEND_METAL)) {
        std::printf("  SKIP: no Metal backend/device (Metal-only module)\n");
        return ADVISORY_SKIP_CODE;
    }
    ufsecp_gpu_device_info_t info{};
    if (ufsecp_gpu_device_info(UFSECP_GPU_BACKEND_METAL, 0, &info) != UFSECP_OK) {
        std::printf("  SKIP: Metal device info unavailable\n");
        return ADVISORY_SKIP_CODE;
    }
    info.name[sizeof(info.name) - 1] = '\0';
    if (std::strstr(info.name, "Paravirtual") == nullptr) {
        std::printf("  SKIP: Metal device '%s' is not the Apple Paravirtual device\n", info.name);
        return ADVISORY_SKIP_CODE;
    }
    std::printf("  device: %s\n", info.name);

    ufsecp_gpu_ctx* g = nullptr;
    CHECK(ufsecp_gpu_ctx_create(&g, UFSECP_GPU_BACKEND_METAL, 0) == UFSECP_OK && g != nullptr,
          "MBU-0: Metal context on the Paravirtual device");
    if (g == nullptr) return 1;

    ufsecp_ctx* cpu = nullptr;
    CHECK(ufsecp_ctx_create(&cpu) == UFSECP_OK && cpu != nullptr, "MBU-0: CPU context");
    if (cpu == nullptr) { ufsecp_gpu_ctx_destroy(g); return 1; }

    // A well-formed BCH 2019 Schnorr item: key 1 (02||Gx), any message, any r||s.
    std::uint8_t sk[32] = {};
    sk[31] = 1;
    std::uint8_t pub[33];
    CHECK(ufsecp_pubkey_create(cpu, sk, pub) == UFSECP_OK, "MBU-0: CPU pubkey of key 1");
    constexpr std::size_t N = 4;
    std::uint8_t msgs[N * 32], pubs[N * 33], sigs[N * 64], out[N];
    for (std::size_t i = 0; i < N; ++i) {
        for (int j = 0; j < 32; ++j) msgs[i * 32 + j] = static_cast<std::uint8_t>(i * 17 + j);
        std::memcpy(pubs + i * 33, pub, 33);
        for (int j = 0; j < 64; ++j) sigs[i * 64 + j] = static_cast<std::uint8_t>(0x10 + i + j);
    }

    // MBU-1
    for (int call = 0; call < 2; ++call) {
        std::memset(out, 0xA5, sizeof(out));
        ufsecp_error_t const e = ufsecp_gpu_bch_schnorr_verify_batch(g, msgs, pubs, sigs, N, out);
        std::string const tag = std::string("MBU-1 (call ") + std::to_string(call + 1) + "): ";
        CHECK(e == UFSECP_ERR_GPU_UNSUPPORTED,
              tag + "bch_schnorr_verify_batch returns UFSECP_ERR_GPU_UNSUPPORTED (got "
              + std::to_string(static_cast<int>(e)) + ")");
        CHECK(mbu_all_zero(out, N), tag + "out_results cleared, no success verdict written");
    }

    // MBU-2: the backend still works after the BCH call.
    {
        std::uint8_t h[20];
        std::memset(h, 0xA5, sizeof(h));
        ufsecp_error_t const e = ufsecp_gpu_hash160_pubkey_batch(g, pub, 1, h);
        CHECK(e == UFSECP_OK && std::memcmp(h, kHash160G, 20) == 0,
              "MBU-2: hash160_pubkey_batch(02||Gx) == 751e76e8...433bd6 after the BCH call");
    }
    {
        std::uint8_t sk2[32];
        for (int j = 0; j < 32; ++j) sk2[j] = static_cast<std::uint8_t>(0x21 + j);
        std::uint8_t pub2[33], msg[32], sig[64], sigs2[128], msgs2[64], pubs2[66], res[2] = { 0xEE, 0xEE };
        for (int j = 0; j < 32; ++j) msg[j] = static_cast<std::uint8_t>(0x77 ^ j);
        bool const ok = ufsecp_pubkey_create(cpu, sk2, pub2) == UFSECP_OK
            && ufsecp_ecdsa_sign(cpu, msg, sk2, sig) == UFSECP_OK;
        CHECK(ok, "MBU-2: CPU ECDSA fixture");
        std::memcpy(msgs2, msg, 32); std::memcpy(msgs2 + 32, msg, 32);
        std::memcpy(pubs2, pub2, 33); std::memcpy(pubs2 + 33, pub2, 33);
        std::memcpy(sigs2, sig, 64); std::memcpy(sigs2 + 64, sig, 64);
        sigs2[64 + 63] ^= 0x01;
        ufsecp_error_t const e = ufsecp_gpu_ecdsa_verify_batch(g, msgs2, pubs2, sigs2, 2, res);
        CHECK(e == UFSECP_OK && res[0] == 1 && res[1] == 0,
              "MBU-2: ecdsa_verify_batch after the BCH call: valid accepted, tampered rejected");

        std::uint8_t h2[20], hc[20];
        CHECK(ufsecp_gpu_hash160_pubkey_batch(g, pub2, 1, h2) == UFSECP_OK
                  && ufsecp_hash160(pub2, 33, hc) == UFSECP_OK && std::memcmp(h2, hc, 20) == 0,
              "MBU-2: hash160_pubkey_batch of a second key == CPU after the BCH call");
    }

    ufsecp_ctx_destroy(cpu);
    ufsecp_gpu_ctx_destroy(g);
    std::printf("\n=== gpu_metal_bch_schnorr_unsupported: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}

#ifdef STANDALONE_TEST
int main() { return test_gpu_metal_bch_schnorr_unsupported_run(); }
#endif
