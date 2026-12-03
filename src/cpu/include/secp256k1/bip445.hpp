#ifndef SECP256K1_BIP445_HPP
#define SECP256K1_BIP445_HPP
#pragma once

// ============================================================================
// BIP-445: FROST Signing Protocol for BIP340 Signatures (spec-exact)
// ============================================================================
// Spec status: DRAFT, BIP 445 Version 0.12.1 (Assigned 2026-01-30). Pinned to
// the reference implementation and vectors at upstream commit
// ba299badfbe647e670686de75578dd501a627028 (frost_ref/signing.py and
// vectors/*.json); see audit/test_bip445_vectors.cpp for the attribution.
// A DRAFT spec can still change; this module tracks that exact revision.
//
// This is the FROST3 signing protocol with BIP340-compatible x-only keys,
// plain and x-only tweaking, partial-signature verification and identifiable
// abort. It is SEPARATE from, and wire-incompatible with, the older
// secp256k1::frost_* API (frost.hpp): that API uses 1-based participant ids,
// RFC-9591-style per-signer binding factors ("FROST_binding" tag), a 32-byte
// message and no tweaks. Nothing in frost.hpp / ufsecp_frost_* changes.
//
// Conventions (exactly as the spec):
//   * Participant identifiers are 0-based: 0 <= id <= n-1, n <= 128.
//     Participant id sits at polynomial x-coordinate id + 1.
//   * Public shares and the threshold public key are 33-byte compressed
//     points ("PlainPk"); BIP340 keys/signatures are x-only.
//   * secnonce = bytes(32, k1) || bytes(32, k2)   (64 bytes, opaque)
//     pubnonce = cbytes(R1) || cbytes(R2)          (66 bytes)
//     aggnonce = cbytes_ext(R1) || cbytes_ext(R2)  (66 bytes; a half may be
//                33 zero bytes = point at infinity)
//   * Tagged hashes: BIP0445/aux, BIP0445/nonce, BIP0445/noncecoef,
//     BIP0445/deterministic/nonce, and BIP0340/challenge (inherited).
//
// Error model. Every fallible function returns an Error that identifies the
// spec failure exactly:
//   * a ValueError kind (Error::status) whose ErrorMessage() is the spec's
//     exact message string (with the list index where the spec has one), or
//   * Status::InvalidContribution with the culprit: Error::blame is
//     Blame::Signer (Error::index = position in the input list) or
//     Blame::Coordinator (the spec's signer_index = None), and Error::contrib
//     names the contribution kind (pubnonce / aggnonce / aggothernonce / psig).
// Check order follows frost_ref/signing.py statement by statement, so the
// FIRST failing condition is reported exactly as the reference reports it.
//
// Inputs are byte serialisations only: no function takes a fast::Point. Every
// point is decoded here (strict: prefix 02/03, x < p, x on the curve), so no
// off-curve point can reach a multiplication by a secret.
//
// CT/VT boundary:
//   * Constant-time in the secrets (secshare, secnonce k1/k2, NonceGen rand /
//     secshare, DeterministicSign aux_rand / masked share): NonceGen, Sign and
//     DeterministicSign. secshare is parsed with
//     Scalar::parse_bytes_strict_nonzero; every product with a secret uses
//     ct::scalar_mul / ct::scalar_add / ct::scalar_cneg / ct::generator_mul;
//     every secret copy (scalars, byte buffers, SHA-256 states that absorbed
//     a secret) is securely erased on every return path.
//   * Variable-time (all inputs public): ValidateThresholdInfo, the tweak
//     functions, NonceAgg, GetSessionValues, PartialSigVerify, PartialSigAgg.
//
// Secnonce lifecycle. Sign() takes the 64-byte secnonce by mutable reference
// and overwrites it with zeros on EVERY return path (success or failure) --
// stricter than the reference, which zeroes it only after the two halves
// parse. A second Sign() with the same (now zero) secnonce therefore fails
// with "The first half of secnonce is out of range." (MuSig2 pattern).
// ============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "secp256k1/point.hpp"
#include "secp256k1/scalar.hpp"

namespace secp256k1 {
namespace bip445 {

inline constexpr std::uint32_t kMaxParticipants = 128;  // spec MAX_PARTICIPANTS

using PlainPk    = std::array<std::uint8_t, 33>;
using XonlyPk    = std::array<std::uint8_t, 32>;
using Bytes32    = std::array<std::uint8_t, 32>;
using SecNonce   = std::array<std::uint8_t, 64>;
using PubNonce   = std::array<std::uint8_t, 66>;
using AggNonce   = std::array<std::uint8_t, 66>;
using PartialSig = std::array<std::uint8_t, 32>;
using Signature  = std::array<std::uint8_t, 64>;

// Spec failure kinds. Each ValueError kind maps to exactly one spec message
// (see ErrorMessage()).
enum class Status : std::uint8_t {
    Ok = 0,
    ThresholdRange,              // The threshold must be 1 <= t <= n.
    TooManyParticipants,         // The number of participants must be n <= 128.
    ThreshPkInvalid,             // The thresh_pk is not a valid point.
    PubshareInvalid,             // The pubshare at index {i} is not a valid point.
    NotEnoughPubshares,          // At least t pubshares must be present.
    PubsharesNotOnPolynomial,    // ...the public shares do not lie on a single polynomial.
    PubsharesThreshPkMismatch,   // ...the public shares do not match the threshold public key.
    ThreshPkInfinity,            // The threshold public key must not be the point at infinity.
    SignerCountRange,            // The number of signers must satisfy t <= u <= n.
    PubsharesIdsLength,          // The pubshares and ids lists must have the same length.
    IdOutOfRange,                // The id at index {i} must satisfy 0 <= id <= n - 1.
    DuplicateIds,                // The ids list contains duplicate elements.
    TweaksIsXonlyLength,         // The tweaks and is_xonly lists must have the same length.
    TweakOutOfRange,             // The tweak value is out of range.
    TweakedInfinity,             // The tweaked threshold public key must not be the point at infinity.
    SignerIdRange,               // The optional signer_id must be less than 128.
    ExtraInTooLong,              // The extra_in input is too long. (len >= 2^32)
    SecnonceK1OutOfRange,        // The first half of secnonce is out of range.
    SecnonceK2OutOfRange,        // The second half of secnonce is out of range.
    SecshareOutOfRange,          // The secshare is out of range.
    SignerIdMissing,             // The signer's id is missing from the ids list.
    SignerPubshareMismatch,      // The signer's pubshare does not match its entry in the pubshares list.
    AggothernonceMustBeOmitted,  // The aggothernonce must be omitted when u = 1.
    AggothernonceRequired,       // The aggothernonce must be present and a 66-byte array when u > 1.
    VerifyListsLength,           // The pubnonces, pubshares and ids lists must have the same length.
    SignerIndexRange,            // The signer index must satisfy 0 <= i <= u - 1.
    PsigsIdsLength,              // The psigs and ids lists must have the same length.
    InvalidContribution,         // InvalidContributionError(signer_index, contrib)
    Internal,                    // negligible-probability event (zero nonce, failed self-check)
};

// Spec ContribKind ("pubnonce", "aggnonce", "aggothernonce", "psig").
enum class Contrib : std::uint8_t { None = 0, Pubnonce, Aggnonce, Aggothernonce, Psig };
enum class Blame : std::uint8_t { None = 0, Signer, Coordinator };

struct Error {
    Status status = Status::Ok;
    std::size_t index = 0;        // list index for PubshareInvalid / IdOutOfRange,
                                  // culprit position for Blame::Signer
    Contrib contrib = Contrib::None;
    Blame blame = Blame::None;
    bool ok() const noexcept { return status == Status::Ok; }
};

// The spec's exact exception message for a ValueError kind (index-formatted),
// or "InvalidContributionError(<index|None>, <contrib>)" for a contribution
// error.
std::string ErrorMessage(const Error& err);
// Spec contribution-kind string: "pubnonce", "aggnonce", "aggothernonce",
// "psig" ("" for Contrib::None).
const char* ContribName(Contrib c) noexcept;

// -- Participant info ---------------------------------------------------------

// ValidateThresholdInfo(t, thresh_pk, pubshares). pubshares has length n;
// entry i belongs to participant i, std::nullopt = unavailable. Public, VT.
Error ValidateThresholdInfo(std::uint32_t t,
                            const PlainPk& thresh_pk,
                            const std::vector<std::optional<PlainPk>>& pubshares);

// -- Tweaking ------------------------------------------------------------------

struct TweakContext {
    fast::Point Q;      // (tweaked) threshold public key
    fast::Scalar gacc;  // accumulated sign
    fast::Scalar tacc;  // accumulated tweak
};

Error TweakCtxInit(const PlainPk& thresh_pk, TweakContext& out);
// Plain tweak (is_xonly = false) or x-only tweak (is_xonly = true).
Error ApplyTweak(TweakContext& ctx, const Bytes32& tweak, bool is_xonly);
XonlyPk GetXonlyPk(const TweakContext& ctx);
PlainPk GetPlainPk(const TweakContext& ctx);
// ThreshPubkeyAndTweak(thresh_pk, tweaks, is_xonly): TweakCtxInit + ApplyTweak*.
Error ThreshPubkeyAndTweak(const PlainPk& thresh_pk,
                           const std::vector<Bytes32>& tweaks,
                           const std::vector<bool>& is_xonly,
                           TweakContext& out);

// -- Nonce generation ----------------------------------------------------------

// NonceGen (the spec's nonce_gen_internal with caller-supplied randomness).
// rand MUST be 32 bytes of fresh uniform randomness for every call: reusing
// rand with the same other inputs reproduces the same secnonce.
// Every other input is optional (nullptr / std::nullopt = absent). An absent
// msg and an empty msg are DIFFERENT inputs; absent extra_in == empty.
// secshare is only XOR-masked into the hash input (spec: no range check).
// extra_in longer than 0xFFFFFFFF bytes cannot be length-prefixed with the
// spec's 4-byte length and returns Status::ExtraInTooLong before any hashing.
// On failure secnonce_out and pubnonce_out are zero.
Error NonceGen(const Bytes32& rand,
               const Bytes32* secshare,
               const std::uint32_t* signer_id,
               const PlainPk* pubshare,
               const XonlyPk* thresh_pk_xonly,
               const std::vector<std::uint8_t>* msg,
               const std::vector<std::uint8_t>* extra_in,
               SecNonce& secnonce_out,
               PubNonce& pubnonce_out);

// NonceAgg(pubnonces). Public, VT. On failure aggnonce_out is zero and the
// Error blames the first undecodable pubnonce (Blame::Signer, Contrib::Pubnonce).
Error NonceAgg(const std::vector<PubNonce>& pubnonces, AggNonce& aggnonce_out);

// -- Session --------------------------------------------------------------------

struct SessionContext {
    std::uint32_t n = 0;
    std::uint32_t t = 0;
    std::vector<std::uint32_t> ids;                 // u signer ids
    std::optional<std::vector<PlainPk>> pubshares;  // u entries, or absent
    PlainPk thresh_pk{};
    AggNonce aggnonce{};
    std::vector<Bytes32> tweaks;
    std::vector<bool> is_xonly;
    std::vector<std::uint8_t> msg;                  // any length
};

struct SessionValues {
    fast::Point Q;       // tweaked threshold public key
    fast::Scalar gacc;
    fast::Scalar tacc;
    fast::Scalar b;      // nonce coefficient
    fast::Point R;       // final nonce (R1 + b*R2, or G if that is infinity)
    fast::Scalar e;      // BIP340 challenge
};

// validate_session_params(n, t, ids, pubshares, thresh_pk). Public, VT.
Error ValidateSessionParams(std::uint32_t n, std::uint32_t t,
                            const std::vector<std::uint32_t>& ids,
                            const std::vector<PlainPk>* pubshares,
                            const PlainPk& thresh_pk);

// GetSessionValues(session_ctx). Public, VT. An undecodable aggnonce half is
// InvalidContribution (Blame::Coordinator, Contrib::Aggnonce).
Error GetSessionValues(const SessionContext& session, SessionValues& out);

// -- Signing ----------------------------------------------------------------------

// Sign(secnonce, secshare, signer_id, session_ctx). Constant-time in secnonce
// and secshare. secnonce is CONSUMED: zeroed on every return path. The signer
// is located in ids by a fail-closed lookup (an absent id is an error, never
// a default position). On failure psig_out is zero.
Error Sign(SecNonce& secnonce,
           const Bytes32& secshare,
           std::uint32_t signer_id,
           const SessionContext& session,
           PartialSig& psig_out);

// DeterministicSign(secshare, signer_id, aggothernonce, n, t, ids, pubshares,
// thresh_pk, tweaks, is_xonly, msg, aux_rand). aggothernonce must be nullptr
// iff u = 1. aux_rand is optional. Constant-time in secshare / aux_rand.
// On failure pubnonce_out and psig_out are zero.
Error DeterministicSign(const Bytes32& secshare,
                        std::uint32_t signer_id,
                        const AggNonce* aggothernonce,
                        std::uint32_t n, std::uint32_t t,
                        const std::vector<std::uint32_t>& ids,
                        const std::vector<PlainPk>* pubshares,
                        const PlainPk& thresh_pk,
                        const std::vector<Bytes32>& tweaks,
                        const std::vector<bool>& is_xonly,
                        const std::vector<std::uint8_t>& msg,
                        const Bytes32* aux_rand,
                        PubNonce& pubnonce_out,
                        PartialSig& psig_out);

// PartialSigVerify(psig, pubnonces, n, t, ids, pubshares, thresh_pk, tweaks,
// is_xonly, msg, i). Public, VT. Returns an Error for spec exceptions; when
// the Error is Ok, valid_out carries the verdict (false = invalid psig).
Error PartialSigVerify(const PartialSig& psig,
                       const std::vector<PubNonce>& pubnonces,
                       std::uint32_t n, std::uint32_t t,
                       const std::vector<std::uint32_t>& ids,
                       const std::vector<PlainPk>& pubshares,
                       const PlainPk& thresh_pk,
                       const std::vector<Bytes32>& tweaks,
                       const std::vector<bool>& is_xonly,
                       const std::vector<std::uint8_t>& msg,
                       std::size_t i,
                       bool& valid_out);

// PartialSigAgg(psigs, session_ctx). Public, VT. A psig >= n is
// InvalidContribution(Signer index, Psig). On failure sig_out is zero.
Error PartialSigAgg(const std::vector<PartialSig>& psigs,
                    const SessionContext& session,
                    Signature& sig_out);

} // namespace bip445
} // namespace secp256k1

#endif // SECP256K1_BIP445_HPP
