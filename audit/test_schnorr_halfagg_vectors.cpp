// ============================================================================
// BIP-340 Schnorr half-aggregation -- reference vectors + negative fixtures
// (CAAS module)
// ============================================================================
//
// Module id: schnorr_halfagg_vectors (section standard_vectors,
// advisory=false, CPU-only). Built with SECP256K1_BUILD_PIPPENGER (the module
// that carries halfagg.cpp and msm()).
//
// REFERENCE VECTORS AND ASSERTIONS (DRAFT specification):
//   Source : https://github.com/BlockstreamResearch/cross-input-aggregation
//   Paths  : half-aggregation.mediawiki
//            hacspec-halfagg/src/halfagg.rs
//            hacspec-halfagg/tests/tests.rs
//   Commit : e44d77807fd9c2ed0f5c3cfb327a692a48056380
//   License: BSD-3-Clause (as stated by half-aggregation.mediawiki).
//   The specification is a DRAFT; the vectors are the "preliminary test
//   vectors" of that commit.
//
// tests.rs, reproduced here test by test, through BOTH the C++ API
// (secp256k1::halfagg) and the C ABI (ufsecp_schnorr_halfagg_*):
//   [1] test_verify_vectors          -- the three embedded (pm, aggsig) vectors
//       (+ regeneration: vectors 1 and 2 are rebuilt from their secret keys
//        with schnorr_sign + Aggregate and must match byte for byte)
//   [2] test_aggregate_verify        -- Aggregate / IncAggregate for 1..3 sigs
//   [3] test_aggregate_verify_strange -- two INVALID signatures whose
//       aggregate is valid (Aggregate does not verify its inputs)
//   [4] test_edge_cases              -- empty aggregate, malformed length,
//       and the 2^16 - 1 limit (AggSigTooBig) for every entry point
//
// NEGATIVE FIXTURES (this file):
//   [N1] flipped bit of s, and of every R_i          [N2] reordered (pk, msg) pairs
//   [N3] one changed message                         [N4] two swapped public keys
//   [N5] over-limit counts (incl. size_t overflow)   [N6] empty-aggregate rule
//   [N7] bad encodings: pk / r >= p or off-curve, s >= n, wrong lengths
//   [N8] an invalid input signature: Aggregate succeeds, Verify rejects
//   [N9] NULL args, small output buffer: documented codes + zeroed output
//   [N10] C++ vs C ABI parity on seeded random batches
// PROPERTY CHECKS:
//   [P1] VerifyAggregate(Aggregate(x)) for seeded batches of 1, 2, 3, 17, 100
//   [P2] IncAggregate composed from two halves == Aggregate of the whole
// ============================================================================

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "secp256k1/field.hpp"
#include "secp256k1/halfagg.hpp"
#include "secp256k1/scalar.hpp"
#include "secp256k1/schnorr.hpp"
#include "secp256k1/sha256.hpp"
#include "ufsecp/ufsecp.h"

using secp256k1::fast::FieldElement;
using secp256k1::fast::Scalar;
namespace halfagg = secp256k1::halfagg;
using halfagg::AggSig;
using halfagg::Error;
using halfagg::PubkeyMsg;
using halfagg::PubkeyMsgSig;

static int g_pass = 0, g_fail = 0;

#include "audit_check.hpp"

namespace {

using Bytes32 = std::array<std::uint8_t, 32>;

// ---- tests.rs test_verify_vectors (verbatim hex) ---------------------------
struct PmHex {
    const char* pk;
    const char* msg;
};
struct VerifyVector {
    std::vector<PmHex> pm;
    const char* aggsig;
};

const std::vector<VerifyVector>& verify_vectors() {
    static const std::vector<VerifyVector> v = {
        {{}, "0000000000000000000000000000000000000000000000000000000000000000"},
        {{{"1b84c5567b126440995d3ed5aaba0565d71e1834604819ff9c17f5e9d5dd078f",
           "0202020202020202020202020202020202020202020202020202020202020202"}},
         "b070aafcea439a4f6f1bbfc2eb66d29d24b0cab74d6b745c3cfb009cc8fe4aa80e066c34819936549ff49b6fd4d41edfc401a367b87ddd59fee38177961c225f"},
        {{{"1b84c5567b126440995d3ed5aaba0565d71e1834604819ff9c17f5e9d5dd078f",
           "0202020202020202020202020202020202020202020202020202020202020202"},
          {"462779ad4aad39514614751a71085f2f10e1c7a593e4e030efb5b8721ce55b0b",
           "0505050505050505050505050505050505050505050505050505050505050505"}},
         "b070aafcea439a4f6f1bbfc2eb66d29d24b0cab74d6b745c3cfb009cc8fe4aa8a3afbdb45a6a34bf7c8c00f1b6d7e7d375b54540f13716c87b62e51e2f4f22ffbf8913ec53226a34892d60252a7052614ca79ae939986828d81d2311957371ad"},
    };
    return v;
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::vector<std::uint8_t> from_hex(const char* hex) {
    std::vector<std::uint8_t> out;
    std::size_t const len = std::strlen(hex);
    for (std::size_t i = 0; i + 1 < len; i += 2) {
        out.push_back(static_cast<std::uint8_t>((hex_nibble(hex[i]) << 4) | hex_nibble(hex[i + 1])));
    }
    return out;
}

Bytes32 b32_from_hex(const char* hex) {
    Bytes32 b{};
    auto const v = from_hex(hex);
    if (v.size() == 32) std::memcpy(b.data(), v.data(), 32);
    return b;
}

Bytes32 filled(std::uint8_t byte) {
    Bytes32 b;
    b.fill(byte);
    return b;
}

// Deterministic seeded bytes: SHA256(tag || le64(i)).
Bytes32 derive32(const char* tag, std::uint64_t i) {
    secp256k1::SHA256 h;
    h.update(tag, std::strlen(tag));
    std::uint8_t le[8];
    for (int k = 0; k < 8; ++k) le[k] = static_cast<std::uint8_t>(i >> (8 * k));
    h.update(le, sizeof(le));
    return h.finalize();
}

// ---- C ABI adapters --------------------------------------------------------
std::vector<std::uint8_t> pack_pm(const std::vector<PubkeyMsg>& pm) {
    std::vector<std::uint8_t> out;
    out.reserve(pm.size() * UFSECP_HALFAGG_PM_ENTRY_LEN);
    for (auto const& e : pm) {
        out.insert(out.end(), e.pubkey.begin(), e.pubkey.end());
        out.insert(out.end(), e.msg.begin(), e.msg.end());
    }
    return out;
}

std::vector<std::uint8_t> pack_pms(const std::vector<PubkeyMsgSig>& pms) {
    std::vector<std::uint8_t> out;
    out.reserve(pms.size() * UFSECP_HALFAGG_PMS_ENTRY_LEN);
    for (auto const& e : pms) {
        out.insert(out.end(), e.pubkey.begin(), e.pubkey.end());
        out.insert(out.end(), e.msg.begin(), e.msg.end());
        out.insert(out.end(), e.sig.begin(), e.sig.end());
    }
    return out;
}

const std::uint8_t* ptr_or_null(const std::vector<std::uint8_t>& v) {
    return v.empty() ? nullptr : v.data();
}

bool all_zero(const std::uint8_t* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

// Calls the ABI aggregate with an exactly sized output buffer.
int abi_aggregate(ufsecp_ctx* ctx, const std::vector<PubkeyMsgSig>& pms, AggSig& out) {
    auto const packed = pack_pms(pms);
    std::size_t cap = 32 * (pms.size() + 1);
    out.assign(cap, 0xAA);
    int const rc = ufsecp_schnorr_halfagg_aggregate(ctx, ptr_or_null(packed), pms.size(), out.data(), &cap);
    out.resize(cap);
    return rc;
}

int abi_inc_aggregate(ufsecp_ctx* ctx, const AggSig& aggsig, const std::vector<PubkeyMsg>& pm,
                      const std::vector<PubkeyMsgSig>& pms, AggSig& out) {
    auto const packed_pm = pack_pm(pm);
    auto const packed_pms = pack_pms(pms);
    std::size_t cap = 32 * (pm.size() + pms.size() + 1);
    out.assign(cap, 0xAA);
    int const rc = ufsecp_schnorr_halfagg_inc_aggregate(
        ctx, ptr_or_null(aggsig), aggsig.size(), ptr_or_null(packed_pm), pm.size(),
        ptr_or_null(packed_pms), pms.size(), out.data(), &cap);
    out.resize(cap);
    return rc;
}

int abi_verify(ufsecp_ctx* ctx, const AggSig& aggsig, const std::vector<PubkeyMsg>& pm) {
    auto const packed = pack_pm(pm);
    return ufsecp_schnorr_halfagg_verify(ctx, ptr_or_null(aggsig), aggsig.size(), ptr_or_null(packed),
                                         pm.size());
}

// C++ verify and ABI verify must agree; returns the C++ verdict.
bool verify_both(ufsecp_ctx* ctx, const AggSig& aggsig, const std::vector<PubkeyMsg>& pm,
                 const char* what) {
    bool const cpp = halfagg::VerifyAggregate(aggsig, pm);
    int const rc = abi_verify(ctx, aggsig, pm);
    CHECK(cpp == (rc == UFSECP_OK), std::string("[parity] C++ and ABI verify agree: ") + what);
    return cpp && rc == UFSECP_OK;
}

std::vector<PubkeyMsg> strip_sigs(const std::vector<PubkeyMsgSig>& pms) {
    std::vector<PubkeyMsg> out;
    out.reserve(pms.size());
    for (auto const& e : pms) out.push_back(PubkeyMsg{e.pubkey, e.msg});
    return out;
}

// sign(msg, sk, aux) + pubkey_gen(sk) with the BIP-340 implementation.
PubkeyMsgSig make_triple(const Bytes32& sk_bytes, const Bytes32& msg, const Bytes32& aux) {
    Scalar const sk = Scalar::from_bytes(sk_bytes);
    PubkeyMsgSig t;
    t.pubkey = secp256k1::schnorr_pubkey(sk);
    t.msg = msg;
    t.sig = secp256k1::schnorr_sign(sk, msg, aux).to_bytes();
    return t;
}

// Seeded random batch of `n` valid triples.
std::vector<PubkeyMsgSig> random_batch(std::size_t n, std::uint64_t seed) {
    std::vector<PubkeyMsgSig> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t const k = (seed << 20) ^ i;
        Bytes32 sk = derive32("halfagg-sk", k);
        Scalar s;
        while (!Scalar::parse_bytes_strict_nonzero(sk, s)) sk = derive32("halfagg-sk-retry", k);
        out.push_back(make_triple(sk, derive32("halfagg-msg", k), derive32("halfagg-aux", k)));
    }
    return out;
}

// z_i computed independently of the engine: tagged_hash over the full prefix.
Scalar spec_randomizer(const std::vector<PubkeyMsgSig>& pms, std::size_t index) {
    if (index == 0) return Scalar::one();
    std::vector<std::uint8_t> buf;
    for (std::size_t j = 0; j <= index; ++j) {
        buf.insert(buf.end(), pms[j].sig.begin(), pms[j].sig.begin() + 32);
        buf.insert(buf.end(), pms[j].pubkey.begin(), pms[j].pubkey.end());
        buf.insert(buf.end(), pms[j].msg.begin(), pms[j].msg.end());
    }
    auto const h = secp256k1::tagged_hash("HalfAgg/randomizer", buf.data(), buf.size());
    return Scalar::from_bytes(h);
}

// ---- [1] test_verify_vectors ----------------------------------------------
void test_verify_vectors(ufsecp_ctx* ctx) {
    (void)std::printf("  [1] tests.rs test_verify_vectors (3 vectors, C++ + C ABI)\n");
    auto const& vecs = verify_vectors();
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        std::vector<PubkeyMsg> pm;
        for (auto const& e : vecs[i].pm) pm.push_back(PubkeyMsg{b32_from_hex(e.pk), b32_from_hex(e.msg)});
        AggSig const aggsig = from_hex(vecs[i].aggsig);
        CHECK(halfagg::VerifyAggregateEx(aggsig, pm) == Error::kOk,
              "[1] C++ VerifyAggregate accepts vector " + std::to_string(i));
        CHECK(abi_verify(ctx, aggsig, pm) == UFSECP_OK,
              "[1] ABI verify accepts vector " + std::to_string(i));
    }

    // Regeneration (test_verify_vectors_gen): sk/msg/aux = [1;32]/[2;32]/[3;32]
    // and [4;32]/[5;32]/[6;32]; Aggregate must reproduce the embedded bytes.
    PubkeyMsgSig const t0 = make_triple(filled(1), filled(2), filled(3));
    PubkeyMsgSig const t1 = make_triple(filled(4), filled(5), filled(6));
    std::vector<std::vector<PubkeyMsgSig>> inputs = {{}, {t0}, {t0, t1}};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        AggSig cpp;
        AggSig abi;
        CHECK(halfagg::Aggregate(inputs[i], cpp) == Error::kOk, "[1] regen C++ Aggregate ok " + std::to_string(i));
        CHECK(abi_aggregate(ctx, inputs[i], abi) == UFSECP_OK, "[1] regen ABI aggregate ok " + std::to_string(i));
        AggSig const expect = from_hex(vecs[i].aggsig);
        CHECK(cpp == expect, "[1] regen C++ aggregate == embedded vector " + std::to_string(i));
        CHECK(abi == expect, "[1] regen ABI aggregate == embedded vector " + std::to_string(i));
        for (std::size_t j = 0; j < inputs[i].size(); ++j) {
            CHECK(inputs[i][j].pubkey == b32_from_hex(vecs[i].pm[j].pk),
                  "[1] regen pubkey matches vector " + std::to_string(i));
        }
    }
}

// ---- [2] test_aggregate_verify --------------------------------------------
void test_aggregate_verify(ufsecp_ctx* ctx) {
    (void)std::printf("  [2] tests.rs test_aggregate_verify (Aggregate + IncAggregate, 1..3 sigs)\n");
    std::vector<PubkeyMsgSig> triples;
    std::vector<AggSig> aggsigs;
    for (std::size_t i = 0; i < 3; ++i) {
        auto const b = static_cast<std::uint8_t>(i);
        triples.push_back(make_triple(filled(b + 1), filled(b + 2), filled(b + 3)));
        AggSig aggsig;
        CHECK(halfagg::Aggregate(triples, aggsig) == Error::kOk, "[2] Aggregate ok i=" + std::to_string(i));
        AggSig abi;
        CHECK(abi_aggregate(ctx, triples, abi) == UFSECP_OK && abi == aggsig,
              "[2] ABI aggregate == C++ aggregate i=" + std::to_string(i));
        aggsigs.push_back(aggsig);
        auto const pm = strip_sigs(triples);
        CHECK(verify_both(ctx, aggsig, pm, "aggregate_verify"), "[2] verify(Aggregate) i=" + std::to_string(i));
        for (std::size_t j = 0; j < i; ++j) {
            std::vector<PubkeyMsg> const pm_head(pm.begin(), pm.begin() + static_cast<std::ptrdiff_t>(j + 1));
            std::vector<PubkeyMsgSig> const tail(triples.begin() + static_cast<std::ptrdiff_t>(j + 1), triples.end());
            AggSig inc;
            CHECK(halfagg::IncAggregate(aggsigs[j], pm_head, tail, inc) == Error::kOk,
                  "[2] IncAggregate ok i=" + std::to_string(i) + " j=" + std::to_string(j));
            CHECK(verify_both(ctx, inc, pm, "inc_aggregate"),
                  "[2] verify(IncAggregate) i=" + std::to_string(i) + " j=" + std::to_string(j));
            CHECK(inc == aggsig, "[2] IncAggregate bytes == Aggregate bytes");
            AggSig inc_abi;
            CHECK(abi_inc_aggregate(ctx, aggsigs[j], pm_head, tail, inc_abi) == UFSECP_OK && inc_abi == inc,
                  "[2] ABI inc_aggregate == C++ IncAggregate");
        }
    }
}

// ---- [3] test_aggregate_verify_strange ------------------------------------
void test_aggregate_verify_strange(ufsecp_ctx* ctx) {
    (void)std::printf("  [3] tests.rs test_aggregate_verify_strange (invalid sigs, valid aggregate)\n");
    std::vector<PubkeyMsgSig> triples;
    for (std::size_t i = 0; i < 2; ++i) {
        auto const b = static_cast<std::uint8_t>(i);
        triples.push_back(make_triple(filled(b + 1), filled(b + 2), filled(b + 3)));
    }
    AggSig aggsig;
    CHECK(halfagg::Aggregate(triples, aggsig) == Error::kOk, "[3] Aggregate ok");
    CHECK(verify_both(ctx, aggsig, strip_sigs(triples), "strange/base"), "[3] base aggregate verifies");

    Scalar const z0 = spec_randomizer(triples, 0);
    Scalar const z1 = spec_randomizer(triples, 1);
    Scalar const sagg = Scalar::from_bytes(aggsig.data() + 64);
    // tests.rs draws s1 at random; a seeded value keeps the run reproducible.
    Scalar const s1 = Scalar::from_bytes(derive32("halfagg-strange-s1", 0));
    Scalar const s0 = (sagg - z1 * s1) * z0.inverse();

    PubkeyMsgSig bad0 = triples[0];
    PubkeyMsgSig bad1 = triples[1];
    s0.write_bytes(bad0.sig.data() + 32);
    s1.write_bytes(bad1.sig.data() + 32);
    auto const sig0 = secp256k1::SchnorrSignature::from_bytes(bad0.sig.data());
    auto const sig1 = secp256k1::SchnorrSignature::from_bytes(bad1.sig.data());
    CHECK(!secp256k1::schnorr_verify(bad0.pubkey, bad0.msg, sig0), "[3] shifted sig0 is invalid on its own");
    CHECK(!secp256k1::schnorr_verify(bad1.pubkey, bad1.msg, sig1), "[3] shifted sig1 is invalid on its own");
    CHECK(ufsecp_schnorr_verify(ctx, bad0.msg.data(), bad0.sig.data(), bad0.pubkey.data()) != UFSECP_OK,
          "[3] ABI schnorr_verify rejects shifted sig0");

    std::vector<PubkeyMsgSig> const strange = {bad0, bad1};
    AggSig agg_strange;
    CHECK(halfagg::Aggregate(strange, agg_strange) == Error::kOk, "[3] Aggregate of invalid sigs succeeds");
    AggSig agg_strange_abi;
    CHECK(abi_aggregate(ctx, strange, agg_strange_abi) == UFSECP_OK && agg_strange_abi == agg_strange,
          "[3] ABI aggregate of invalid sigs succeeds, same bytes");
    CHECK(verify_both(ctx, agg_strange, strip_sigs(strange), "strange"), "[3] strange aggregate verifies");
}

// ---- [4] test_edge_cases ---------------------------------------------------
void test_edge_cases(ufsecp_ctx* ctx) {
    (void)std::printf("  [4] tests.rs test_edge_cases (empty, malformed, 2^16 limit)\n");
    std::vector<PubkeyMsg> const empty_pm;
    std::vector<PubkeyMsgSig> const empty_pms;

    AggSig aggsig;
    CHECK(halfagg::Aggregate(empty_pms, aggsig) == Error::kOk, "[4] Aggregate([]) ok");
    AggSig inc;
    CHECK(halfagg::IncAggregate(aggsig, empty_pm, empty_pms, inc) == Error::kOk, "[4] IncAggregate(agg, [], []) ok");
    CHECK(verify_both(ctx, aggsig, empty_pm, "empty"), "[4] verify(Aggregate([]), []) ok");
    CHECK(verify_both(ctx, inc, empty_pm, "empty/inc"), "[4] verify(IncAggregate(...), []) ok");
    AggSig abi_empty;
    CHECK(abi_aggregate(ctx, empty_pms, abi_empty) == UFSECP_OK && abi_empty == AggSig(32, 0),
          "[4] ABI aggregate(n=0, pms=NULL) -> 32 zero bytes");

    AggSig const zero32(32, 0);
    AggSig inc2;
    CHECK(halfagg::IncAggregate(zero32, empty_pm, empty_pms, inc2) == Error::kOk, "[4] IncAggregate(new(32)) ok");
    CHECK(verify_both(ctx, zero32, empty_pm, "new32"), "[4] verify(new(32), []) ok");
    CHECK(verify_both(ctx, inc2, empty_pm, "new32/inc"), "[4] verify(IncAggregate(new(32)), []) ok");

    AggSig const zero0;
    AggSig out;
    CHECK(halfagg::IncAggregate(zero0, empty_pm, empty_pms, out) == Error::kMalformedSignature,
          "[4] IncAggregate(new(0)) == MalformedSignature");
    CHECK(out.empty(), "[4] failed IncAggregate leaves an empty output");
    CHECK(halfagg::VerifyAggregateEx(zero0, empty_pm) == Error::kInvalidSignature,
          "[4] VerifyAggregate(new(0)) == InvalidSignature");
    AggSig abi_out;
    CHECK(abi_inc_aggregate(ctx, zero0, empty_pm, empty_pms, abi_out) == UFSECP_ERR_BAD_SIG && abi_out.empty(),
          "[4] ABI inc_aggregate(len 0) == BAD_SIG, len 0");
    CHECK(abi_verify(ctx, zero0, empty_pm) == UFSECP_ERR_BAD_SIG, "[4] ABI verify(len 0) == BAD_SIG");

    // big_pms / big_pm: 0xffff + 1 entries (all zero, as Seq::new does).
    std::vector<PubkeyMsgSig> const big_pms(halfagg::kMaxSignatures + 1);
    std::vector<PubkeyMsg> const big_pm(halfagg::kMaxSignatures + 1);
    CHECK(halfagg::Aggregate(big_pms, out) == Error::kAggSigTooBig, "[4] Aggregate(big) == AggSigTooBig");
    CHECK(halfagg::IncAggregate(zero32, big_pm, empty_pms, out) == Error::kAggSigTooBig,
          "[4] IncAggregate(big_pm, []) == AggSigTooBig");
    CHECK(halfagg::IncAggregate(zero32, empty_pm, big_pms, out) == Error::kAggSigTooBig,
          "[4] IncAggregate([], big_pms) == AggSigTooBig");
    CHECK(halfagg::VerifyAggregateEx(zero32, big_pm) == Error::kAggSigTooBig,
          "[4] VerifyAggregate(new(32), big_pm) == AggSigTooBig");

    // Same assertions through the C ABI (real buffers of the stated size).
    std::vector<std::uint8_t> const big_pms_buf(big_pms.size() * UFSECP_HALFAGG_PMS_ENTRY_LEN, 0);
    std::vector<std::uint8_t> const big_pm_buf(big_pm.size() * UFSECP_HALFAGG_PM_ENTRY_LEN, 0);
    std::vector<std::uint8_t> obuf(64, 0xAA);
    std::size_t olen = obuf.size();
    CHECK(ufsecp_schnorr_halfagg_aggregate(ctx, big_pms_buf.data(), big_pms.size(), obuf.data(), &olen) ==
              UFSECP_ERR_BAD_INPUT && olen == 0 && all_zero(obuf.data(), obuf.size()),
          "[4] ABI aggregate(65536) == BAD_INPUT, output zeroed");
    obuf.assign(64, 0xAA);
    olen = obuf.size();
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, zero32.data(), 32, big_pm_buf.data(), big_pm.size(), nullptr, 0,
                                               obuf.data(), &olen) == UFSECP_ERR_BAD_INPUT &&
              olen == 0 && all_zero(obuf.data(), obuf.size()),
          "[4] ABI inc_aggregate(big_pm, []) == BAD_INPUT, output zeroed");
    obuf.assign(64, 0xAA);
    olen = obuf.size();
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, zero32.data(), 32, nullptr, 0, big_pms_buf.data(), big_pms.size(),
                                               obuf.data(), &olen) == UFSECP_ERR_BAD_INPUT &&
              olen == 0 && all_zero(obuf.data(), obuf.size()),
          "[4] ABI inc_aggregate([], big_pms) == BAD_INPUT, output zeroed");
    CHECK(ufsecp_schnorr_halfagg_verify(ctx, zero32.data(), 32, big_pm_buf.data(), big_pm.size()) ==
              UFSECP_ERR_BAD_INPUT,
          "[4] ABI verify(new(32), big_pm) == BAD_INPUT");

    // The limit itself is inclusive: exactly 2^16 - 1 signatures aggregate.
    std::vector<PubkeyMsgSig> const max_pms(halfagg::kMaxSignatures);
    CHECK(halfagg::Aggregate(max_pms, out) == Error::kOk && out.size() == 32 * (halfagg::kMaxSignatures + 1),
          "[4] Aggregate(65535) ok (limit is inclusive)");
}

// ---- negative fixtures on a valid 5-signature aggregate --------------------
void test_negative(ufsecp_ctx* ctx) {
    (void)std::printf("  [N1-N8] negative fixtures (tamper, reorder, swap, encodings)\n");
    auto const triples = random_batch(5, 7);
    auto const pm = strip_sigs(triples);
    AggSig aggsig;
    CHECK(halfagg::Aggregate(triples, aggsig) == Error::kOk, "[N] base Aggregate ok");
    CHECK(verify_both(ctx, aggsig, pm, "base"), "[N] base aggregate verifies");
    std::size_t const n = pm.size();

    // [N1] flip a bit of s, then of each R_i.
    for (int bit = 0; bit < 8; ++bit) {
        AggSig t = aggsig;
        t[32 * n + 31] ^= static_cast<std::uint8_t>(1U << bit);
        CHECK(!verify_both(ctx, t, pm, "flip s"), "[N1] flipped bit of s rejected");
        CHECK(abi_verify(ctx, t, pm) == UFSECP_ERR_VERIFY_FAIL, "[N1] flipped s -> VERIFY_FAIL");
    }
    for (std::size_t i = 0; i < n; ++i) {
        AggSig t = aggsig;
        t[32 * i + 31] ^= 0x01;
        CHECK(!verify_both(ctx, t, pm, "flip R"), "[N1] flipped bit of R_" + std::to_string(i) + " rejected");
        int const rc = abi_verify(ctx, t, pm);
        CHECK(rc == UFSECP_ERR_VERIFY_FAIL || rc == UFSECP_ERR_BAD_SIG,
              "[N1] flipped R_i -> VERIFY_FAIL or BAD_SIG (off-curve x)");
    }

    // [N2] reorder (pk, msg) pairs.
    {
        auto p = pm;
        std::swap(p[0], p[1]);
        CHECK(!verify_both(ctx, aggsig, p, "reorder"), "[N2] reordered pairs rejected");
        auto q = pm;
        std::swap(q[n - 1], q[n - 2]);
        CHECK(!verify_both(ctx, aggsig, q, "reorder tail"), "[N2] reordered tail pairs rejected");
    }
    // [N3] change one message.
    for (std::size_t i = 0; i < n; ++i) {
        auto p = pm;
        p[i].msg[0] ^= 0x01;
        CHECK(!verify_both(ctx, aggsig, p, "msg"), "[N3] changed message " + std::to_string(i) + " rejected");
    }
    // [N4] swap two public keys (messages stay in place).
    {
        auto p = pm;
        std::swap(p[1].pubkey, p[3].pubkey);
        CHECK(!verify_both(ctx, aggsig, p, "swap pk"), "[N4] swapped public keys rejected");
    }

    // [N5] over-limit counts and size_t overflow (count checked before reads).
    {
        std::uint8_t dummy[UFSECP_HALFAGG_PMS_ENTRY_LEN] = {0};
        std::uint8_t obuf[64];
        std::memset(obuf, 0xAA, sizeof(obuf));
        std::size_t olen = sizeof(obuf);
        CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, aggsig.data(), aggsig.size(), dummy,
                                                   UFSECP_HALFAGG_MAX_SIGS, dummy, 1, obuf, &olen) ==
                  UFSECP_ERR_BAD_INPUT && olen == 0 && all_zero(obuf, sizeof(obuf)),
              "[N5] inc_aggregate 65535 + 1 -> BAD_INPUT, zeroed");
        std::memset(obuf, 0xAA, sizeof(obuf));
        olen = sizeof(obuf);
        CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, aggsig.data(), aggsig.size(), dummy, SIZE_MAX, dummy, 2,
                                                   obuf, &olen) == UFSECP_ERR_BAD_INPUT &&
                  olen == 0 && all_zero(obuf, sizeof(obuf)),
              "[N5] inc_aggregate SIZE_MAX + 2 (wrap) -> BAD_INPUT, zeroed");
        std::memset(obuf, 0xAA, sizeof(obuf));
        olen = sizeof(obuf);
        CHECK(ufsecp_schnorr_halfagg_aggregate(ctx, dummy, SIZE_MAX, obuf, &olen) == UFSECP_ERR_BAD_INPUT &&
                  olen == 0 && all_zero(obuf, sizeof(obuf)),
              "[N5] aggregate SIZE_MAX -> BAD_INPUT, zeroed");
        CHECK(ufsecp_schnorr_halfagg_verify(ctx, aggsig.data(), aggsig.size(), dummy, SIZE_MAX) ==
                  UFSECP_ERR_BAD_INPUT,
              "[N5] verify SIZE_MAX -> BAD_INPUT");
    }

    // [N6] empty-aggregate rule: [] verifies only with 32 bytes encoding s = 0.
    {
        std::vector<PubkeyMsg> const none;
        AggSig s_one(32, 0);
        s_one[31] = 1;
        CHECK(halfagg::VerifyAggregateEx(s_one, none) == Error::kInvalidSignature, "[N6] [] with s = 1 rejected");
        CHECK(abi_verify(ctx, s_one, none) == UFSECP_ERR_VERIFY_FAIL, "[N6] ABI [] with s = 1 -> VERIFY_FAIL");
        AggSig const s_n = from_hex("fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141");
        CHECK(halfagg::VerifyAggregateEx(s_n, none) == Error::kInvalidSignature, "[N6] [] with s = n rejected");
        CHECK(abi_verify(ctx, s_n, none) == UFSECP_ERR_BAD_SIG, "[N6] ABI [] with s = n -> BAD_SIG");
        AggSig const long64(64, 0);
        CHECK(halfagg::VerifyAggregateEx(long64, none) == Error::kInvalidSignature, "[N6] [] with 64 bytes rejected");
        CHECK(abi_verify(ctx, long64, none) == UFSECP_ERR_BAD_SIG, "[N6] ABI [] with 64 bytes -> BAD_SIG");
        CHECK(ufsecp_schnorr_halfagg_verify(ctx, nullptr, 0, nullptr, 0) == UFSECP_ERR_BAD_SIG,
              "[N6] ABI verify(NULL, 0, NULL, 0) -> BAD_SIG (length 0 != 32)");
    }

    // [N7] bad encodings.
    {
        // Smallest x in 1.. that is not the x-coordinate of a curve point.
        Bytes32 off_curve{};
        for (std::uint64_t x = 1; x < 1000; ++x) {
            FieldElement const fx = FieldElement::from_uint64(x);
            FieldElement const c = fx.square() * fx + FieldElement::from_uint64(7);
            if (!(c.sqrt().square() == c)) {
                off_curve = fx.to_bytes();
                break;
            }
        }
        Bytes32 const ge_p = b32_from_hex("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f");
        const Bytes32* const bad_xs[] = {&off_curve, &ge_p};
        for (const Bytes32* bad : bad_xs) {
            auto p = pm;
            p[2].pubkey = *bad;
            halfagg::VerifyDetail d;
            CHECK(halfagg::VerifyAggregateEx(aggsig, p, &d) == Error::kInvalidPublicKey && d.index == 2,
                  "[N7] bad pubkey -> InvalidPublicKey at index 2");
            CHECK(abi_verify(ctx, aggsig, p) == UFSECP_ERR_BAD_PUBKEY, "[N7] ABI bad pubkey -> BAD_PUBKEY");
            AggSig t = aggsig;
            std::memcpy(t.data() + 32 * 3, bad->data(), 32);
            CHECK(halfagg::VerifyAggregateEx(t, pm, &d) == Error::kInvalidSignature && d.index == 3 &&
                      !d.equation_failed,
                  "[N7] bad R_3 -> InvalidSignature at index 3 (encoding)");
            CHECK(abi_verify(ctx, t, pm) == UFSECP_ERR_BAD_SIG, "[N7] ABI bad R -> BAD_SIG");
        }
        AggSig t = aggsig;
        std::memset(t.data() + 32 * n, 0xFF, 32);  // s = 2^256 - 1 >= n
        CHECK(halfagg::VerifyAggregateEx(t, pm) == Error::kInvalidSignature, "[N7] s >= n rejected");
        CHECK(abi_verify(ctx, t, pm) == UFSECP_ERR_BAD_SIG, "[N7] ABI s >= n -> BAD_SIG");
        // Mismatched lengths: one entry too many / too few.
        AggSig longer = aggsig;
        longer.insert(longer.end(), 32, 0);
        CHECK(halfagg::VerifyAggregateEx(longer, pm) == Error::kInvalidSignature, "[N7] aggsig too long rejected");
        CHECK(abi_verify(ctx, longer, pm) == UFSECP_ERR_BAD_SIG, "[N7] ABI aggsig too long -> BAD_SIG");
        auto fewer = pm;
        fewer.pop_back();
        CHECK(halfagg::VerifyAggregateEx(aggsig, fewer) == Error::kInvalidSignature, "[N7] fewer pairs rejected");
        CHECK(abi_verify(ctx, aggsig, fewer) == UFSECP_ERR_BAD_SIG, "[N7] ABI fewer pairs -> BAD_SIG");
        AggSig out;
        CHECK(halfagg::IncAggregate(aggsig, fewer, {}, out) == Error::kMalformedSignature && out.empty(),
              "[N7] IncAggregate with mismatched pm_aggd -> MalformedSignature");
        AggSig abi_out;
        CHECK(abi_inc_aggregate(ctx, aggsig, fewer, {}, abi_out) == UFSECP_ERR_BAD_SIG && abi_out.empty(),
              "[N7] ABI inc_aggregate mismatched -> BAD_SIG");
    }

    // [N8] an invalid input signature: Aggregate does not verify inputs
    // (spec), so it succeeds -- and VerifyAggregate rejects the result.
    {
        auto bad = triples;
        bad[1].sig[63] ^= 0x01;
        auto const sig = secp256k1::SchnorrSignature::from_bytes(bad[1].sig.data());
        CHECK(!secp256k1::schnorr_verify(bad[1].pubkey, bad[1].msg, sig), "[N8] tampered input sig is invalid");
        AggSig agg_bad;
        CHECK(halfagg::Aggregate(bad, agg_bad) == Error::kOk, "[N8] Aggregate accepts it (spec: no input verify)");
        CHECK(!verify_both(ctx, agg_bad, pm, "invalid input"), "[N8] aggregate with an invalid input rejected");
        auto bad_r = triples;
        bad_r[2].sig[0] ^= 0x01;
        CHECK(halfagg::Aggregate(bad_r, agg_bad) == Error::kOk, "[N8] Aggregate copies r unchecked");
        CHECK(!verify_both(ctx, agg_bad, pm, "invalid input r"), "[N8] aggregate with a tampered r rejected");
    }
}

// ---- [N9] C ABI hostile-caller contract ------------------------------------
void test_abi_contract(ufsecp_ctx* ctx) {
    (void)std::printf("  [N9] C ABI: NULL args, buffer sizes, zeroed output\n");
    auto const triples = random_batch(3, 9);
    auto const packed = pack_pms(triples);
    auto const pm = strip_sigs(triples);
    auto const packed_pm = pack_pm(pm);
    AggSig aggsig;
    CHECK(halfagg::Aggregate(triples, aggsig) == Error::kOk, "[N9] base Aggregate ok");
    std::size_t const need = aggsig.size();

    std::vector<std::uint8_t> obuf(need + 16, 0xAA);
    std::size_t olen = obuf.size();
    auto reset = [&]() {
        obuf.assign(need + 16, 0xAA);
        olen = obuf.size();
    };
    auto zeroed = [&]() { return olen == 0 && all_zero(obuf.data(), obuf.size()); };

    CHECK(ufsecp_schnorr_halfagg_aggregate(nullptr, packed.data(), 3, obuf.data(), &olen) == UFSECP_ERR_NULL_ARG &&
              zeroed(),
          "[N9] aggregate ctx NULL -> NULL_ARG, zeroed");
    reset();
    CHECK(ufsecp_schnorr_halfagg_aggregate(ctx, nullptr, 3, obuf.data(), &olen) == UFSECP_ERR_NULL_ARG && zeroed(),
          "[N9] aggregate pms NULL (n=3) -> NULL_ARG, zeroed");
    reset();
    CHECK(ufsecp_schnorr_halfagg_aggregate(ctx, packed.data(), 3, nullptr, &olen) == UFSECP_ERR_NULL_ARG && olen == 0,
          "[N9] aggregate out NULL -> NULL_ARG, len 0");
    reset();
    CHECK(ufsecp_schnorr_halfagg_aggregate(ctx, packed.data(), 3, obuf.data(), nullptr) == UFSECP_ERR_NULL_ARG,
          "[N9] aggregate out_len NULL -> NULL_ARG");
    reset();
    olen = need - 1;
    CHECK(ufsecp_schnorr_halfagg_aggregate(ctx, packed.data(), 3, obuf.data(), &olen) == UFSECP_ERR_BUF_TOO_SMALL &&
              olen == 0 && all_zero(obuf.data(), need - 1) && obuf[need - 1] == 0xAA,
          "[N9] aggregate capacity 32(n+1)-1 -> BUF_TOO_SMALL, capacity zeroed");
    reset();
    CHECK(ufsecp_schnorr_halfagg_aggregate(ctx, packed.data(), 3, obuf.data(), &olen) == UFSECP_OK && olen == need &&
              std::memcmp(obuf.data(), aggsig.data(), need) == 0 && all_zero(obuf.data() + need, 16),
          "[N9] aggregate with larger capacity: exact bytes, tail zeroed");

    // inc_aggregate NULL / length rules.
    AggSig const zero32(32, 0);
    reset();
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(nullptr, zero32.data(), 32, nullptr, 0, packed.data(), 3, obuf.data(),
                                               &olen) == UFSECP_ERR_NULL_ARG && zeroed(),
          "[N9] inc ctx NULL -> NULL_ARG, zeroed");
    reset();
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, nullptr, 32, nullptr, 0, packed.data(), 3, obuf.data(), &olen) ==
              UFSECP_ERR_NULL_ARG && zeroed(),
          "[N9] inc aggsig NULL (len 32) -> NULL_ARG, zeroed");
    reset();
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, aggsig.data(), aggsig.size(), nullptr, 3, packed.data(), 0,
                                               obuf.data(), &olen) == UFSECP_ERR_NULL_ARG && zeroed(),
          "[N9] inc pm_aggd NULL (n=3) -> NULL_ARG, zeroed");
    reset();
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, zero32.data(), 32, nullptr, 0, nullptr, 3, obuf.data(), &olen) ==
              UFSECP_ERR_NULL_ARG && zeroed(),
          "[N9] inc pms_to_agg NULL (n=3) -> NULL_ARG, zeroed");
    reset();
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, aggsig.data(), aggsig.size() - 1, packed_pm.data(), 3, nullptr, 0,
                                               obuf.data(), &olen) == UFSECP_ERR_BAD_SIG && zeroed(),
          "[N9] inc aggsig_len off by one -> BAD_SIG, zeroed");
    reset();
    olen = need - 32;
    CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, zero32.data(), 32, nullptr, 0, packed.data(), 3, obuf.data(),
                                               &olen) == UFSECP_ERR_BUF_TOO_SMALL &&
              olen == 0 && all_zero(obuf.data(), need - 32),
          "[N9] inc capacity too small -> BUF_TOO_SMALL, zeroed");

    // inc_aggregate in place: aggsig_out aliases aggsig.
    {
        AggSig head;
        std::vector<PubkeyMsgSig> const first(triples.begin(), triples.begin() + 1);
        CHECK(halfagg::Aggregate(first, head) == Error::kOk, "[N9] head aggregate ok");
        std::vector<std::uint8_t> buf(need, 0);
        std::memcpy(buf.data(), head.data(), head.size());
        auto const rest = pack_pms(std::vector<PubkeyMsgSig>(triples.begin() + 1, triples.end()));
        auto const pm_head = pack_pm(std::vector<PubkeyMsg>(pm.begin(), pm.begin() + 1));
        std::size_t blen = buf.size();
        CHECK(ufsecp_schnorr_halfagg_inc_aggregate(ctx, buf.data(), head.size(), pm_head.data(), 1, rest.data(), 2,
                                                   buf.data(), &blen) == UFSECP_OK &&
                  blen == need && std::memcmp(buf.data(), aggsig.data(), need) == 0,
              "[N9] inc_aggregate with aggsig_out == aggsig gives the Aggregate bytes");
    }

    // verify NULL rules.
    CHECK(ufsecp_schnorr_halfagg_verify(nullptr, aggsig.data(), need, packed_pm.data(), 3) == UFSECP_ERR_NULL_ARG,
          "[N9] verify ctx NULL -> NULL_ARG");
    CHECK(ufsecp_schnorr_halfagg_verify(ctx, nullptr, need, packed_pm.data(), 3) == UFSECP_ERR_NULL_ARG,
          "[N9] verify aggsig NULL -> NULL_ARG");
    CHECK(ufsecp_schnorr_halfagg_verify(ctx, aggsig.data(), need, nullptr, 3) == UFSECP_ERR_NULL_ARG,
          "[N9] verify pm NULL (n=3) -> NULL_ARG");
    CHECK(ufsecp_schnorr_halfagg_verify(ctx, aggsig.data(), need, packed_pm.data(), 3) == UFSECP_OK,
          "[N9] verify valid -> OK");
}

// ---- [N10] parity + [P1] / [P2] properties ---------------------------------
void test_properties(ufsecp_ctx* ctx) {
    (void)std::printf("  [P1/P2/N10] seeded batches 1, 2, 3, 17, 100: verify, halves, C++ vs ABI parity\n");
    const std::size_t sizes[] = {1, 2, 3, 17, 100};
    for (std::size_t const sz : sizes) {
        auto const triples = random_batch(sz, 1000 + sz);
        auto const pm = strip_sigs(triples);
        std::string const tag = " n=" + std::to_string(sz);
        AggSig whole;
        CHECK(halfagg::Aggregate(triples, whole) == Error::kOk, "[P1] Aggregate ok" + tag);
        CHECK(whole.size() == 32 * (sz + 1), "[P1] aggregate is 32(n+1) bytes" + tag);
        CHECK(verify_both(ctx, whole, pm, "property"), "[P1] VerifyAggregate(Aggregate(x))" + tag);
        AggSig abi;
        CHECK(abi_aggregate(ctx, triples, abi) == UFSECP_OK && abi == whole, "[N10] ABI aggregate == C++" + tag);

        // [P2] split at k: Aggregate(first k) then IncAggregate(rest) == whole.
        for (std::size_t const k : {std::size_t{0}, sz / 2, sz}) {
            std::vector<PubkeyMsgSig> const a(triples.begin(), triples.begin() + static_cast<std::ptrdiff_t>(k));
            std::vector<PubkeyMsgSig> const b(triples.begin() + static_cast<std::ptrdiff_t>(k), triples.end());
            std::vector<PubkeyMsg> const pm_a(pm.begin(), pm.begin() + static_cast<std::ptrdiff_t>(k));
            AggSig head;
            AggSig inc;
            CHECK(halfagg::Aggregate(a, head) == Error::kOk, "[P2] head Aggregate ok" + tag);
            CHECK(halfagg::IncAggregate(head, pm_a, b, inc) == Error::kOk && inc == whole,
                  "[P2] IncAggregate(Aggregate(head), tail) == Aggregate(all)" + tag + " k=" + std::to_string(k));
            AggSig inc_abi;
            CHECK(abi_inc_aggregate(ctx, head, pm_a, b, inc_abi) == UFSECP_OK && inc_abi == whole,
                  "[N10] ABI inc_aggregate == Aggregate(all)" + tag);
        }
        // A one-signature tamper on the large batch is still caught.
        AggSig t = whole;
        t[32 * sz] ^= 0x01;
        CHECK(!verify_both(ctx, t, pm, "property tamper"), "[P1] tampered s rejected" + tag);
    }
}

} // namespace

int test_schnorr_halfagg_vectors_run() {
    g_pass = 0;
    g_fail = 0;
    (void)std::printf("\n=== Schnorr half-aggregation (DRAFT spec @e44d7780): vectors + negative fixtures ===\n");

    ufsecp_ctx* ctx = nullptr;
    if (ufsecp_ctx_create(&ctx) != UFSECP_OK || ctx == nullptr) {
        (void)std::printf("  [FAIL] ufsecp_ctx_create failed\n");
        return 1;
    }

    test_verify_vectors(ctx);
    test_aggregate_verify(ctx);
    test_aggregate_verify_strange(ctx);
    test_edge_cases(ctx);
    test_negative(ctx);
    test_abi_contract(ctx);
    test_properties(ctx);

    ufsecp_ctx_destroy(ctx);
    (void)std::printf("\n--- Schnorr half-aggregation Summary: %d passed, %d failed ---\n\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

#ifdef STANDALONE_TEST
int main() {
    return test_schnorr_halfagg_vectors_run();
}
#endif
