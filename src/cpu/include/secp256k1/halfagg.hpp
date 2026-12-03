#ifndef SECP256K1_HALFAGG_HPP
#define SECP256K1_HALFAGG_HPP
#pragma once

// ============================================================================
// Half-aggregation of BIP-340 Schnorr signatures (DRAFT specification)
// ============================================================================
// Implements "Half-Aggregation of BIP 340 Signatures" (Status: Draft) from
// BlockstreamResearch/cross-input-aggregation, half-aggregation.mediawiki and
// its hacspec reference hacspec-halfagg/src/halfagg.rs, at upstream commit
// e44d77807fd9c2ed0f5c3cfb327a692a48056380. The specification is a DRAFT and
// may change; aggregate signatures produced here follow that exact commit.
//
//   Aggregate(pms)                          -> aggsig
//   IncAggregate(aggsig, pm_aggd, pms_to_agg) -> aggsig'
//   VerifyAggregate(aggsig, pm_aggd)        -> bool
//
// Encoding: an aggregate of u signatures is (u+1)*32 bytes,
//   r_0 || ... || r_{u-1} || bytes(s)
// where r_i is the 32-byte x-only R of input signature i and
//   s = sum z_i * s_i mod n,   z_0 = 1,
//   z_i = int(hash_{HalfAgg/randomizer}(r_0||pk_0||m_0||...||r_i||pk_i||m_i)) mod n.
// At most kMaxSignatures (2^16 - 1) signatures can be aggregated.
//
// IMPORTANT (spec semantics): Aggregate and IncAggregate do NOT verify their
// input signatures. Per the spec, aggregating a set that contains invalid
// signatures can still yield an aggregate that VerifyAggregate accepts (the
// spec's "strange" case). Callers that need every input signature to be
// valid on its own must verify each one with schnorr_verify before
// aggregating. The s value of every input signature and of the input
// aggregate is reduced mod n, and the r values are copied unchecked, exactly
// as the specification does; only VerifyAggregate rejects bad encodings.
//
// Inputs are byte encodings only: x-only public keys, 32-byte messages,
// 64-byte signatures and aggregate signature bytes. This API takes NO
// fast::Point objects, so a caller cannot hand it an off-curve point: every
// point is decoded from bytes by lift_x inside VerifyAggregate, which rejects
// x >= p and x values that are not on the curve.
//
// Every input is public, so the implementation is variable-time and uses no
// ct:: primitive. VerifyAggregate evaluates
//   (-s)*G + sum_i ( z_i*R_i + (z_i*e_i)*P_i ) == infinity
// with one multi-scalar multiplication through secp256k1::msm()
// (pippenger.hpp); it is built with the SECP256K1_BUILD_PIPPENGER module.
// ============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace secp256k1 {
namespace halfagg {

// Largest total number of signatures in one aggregate (spec: v + u < 2^16).
inline constexpr std::size_t kMaxSignatures = 0xffff;

using Bytes32 = std::array<std::uint8_t, 32>;
using Signature64 = std::array<std::uint8_t, 64>;
using AggSig = std::vector<std::uint8_t>;

// (public key, message) tuple: a 32-byte x-only key and a 32-byte message.
struct PubkeyMsg {
    Bytes32 pubkey{};
    Bytes32 msg{};
};

// (public key, message, signature) triple; sig is a 64-byte BIP-340
// signature r || s.
struct PubkeyMsgSig {
    Bytes32 pubkey{};
    Bytes32 msg{};
    Signature64 sig{};
};

// Failure kinds, mirroring the hacspec reference's Error enum.
enum class Error : int {
    kOk = 0,
    kInvalidPublicKey = 1,    // VerifyAggregate: pubkey i is x >= p or not on the curve
    kInvalidSignature = 2,    // VerifyAggregate: wrong length, bad r_i, s >= n, or the equation fails
    kAggSigTooBig = 3,        // more than kMaxSignatures signatures in total
    kMalformedSignature = 4,  // IncAggregate: len(aggsig) != 32 * (len(pm_aggd) + 1)
};

// Aggregate(pms): IncAggregate(bytes(0), [], pms).
// On success aggsig_out holds 32 * (pms.size() + 1) bytes; on every failure it
// is cleared (empty). Fails only with kAggSigTooBig. An empty pms is allowed
// and yields 32 zero bytes (the empty aggregate).
Error Aggregate(const std::vector<PubkeyMsgSig>& pms, AggSig& aggsig_out);

// IncAggregate(aggsig, pm_aggd, pms_to_agg): aggregates the signatures of
// pms_to_agg into aggsig, whose signed (pubkey, message) pairs are pm_aggd.
// Checks, in the spec's order: the total count (kAggSigTooBig), then
// aggsig.size() == 32 * (pm_aggd.size() + 1) (kMalformedSignature).
// On every failure aggsig_out is cleared. aggsig_out may alias aggsig.
Error IncAggregate(const AggSig& aggsig,
                   const std::vector<PubkeyMsg>& pm_aggd,
                   const std::vector<PubkeyMsgSig>& pms_to_agg,
                   AggSig& aggsig_out);

// Which check rejected an aggregate (filled by VerifyAggregateEx on failure).
// The spec reports a bad r_i, s >= n and a failed equation all as
// kInvalidSignature; `equation_failed` separates the last case (every
// encoding decoded, the MSM sum is not infinity) from the encoding failures.
struct VerifyDetail {
    std::size_t index = 0;         // index i of the rejected pubkey / r_i
    bool equation_failed = false;  // true only when the final equation fails
};

// VerifyAggregate with the failure kind. Returns kOk if the aggregate is
// valid. Checks, in the spec's order: count (kAggSigTooBig), length
// (kInvalidSignature), then for each i: pubkey i (kInvalidPublicKey) and r_i
// (kInvalidSignature), with i in detail->index; then s < n
// (kInvalidSignature) and the MSM equation (kInvalidSignature with
// detail->equation_failed = true). detail may be null.
// An empty pm_aggd is valid exactly when aggsig is 32 bytes encoding s = 0.
Error VerifyAggregateEx(const AggSig& aggsig,
                        const std::vector<PubkeyMsg>& pm_aggd,
                        VerifyDetail* detail = nullptr);

// VerifyAggregate(aggsig, pm_aggd) -> true iff VerifyAggregateEx returns kOk.
bool VerifyAggregate(const AggSig& aggsig, const std::vector<PubkeyMsg>& pm_aggd);

} // namespace halfagg
} // namespace secp256k1

#endif // SECP256K1_HALFAGG_HPP
