#ifndef SECP256K1_CHILLDKG_HPP
#define SECP256K1_CHILLDKG_HPP
#pragma once

// ============================================================================
// ChillDKG: Distributed Key Generation for FROST (spec-exact)
// ============================================================================
// Spec status: DRAFT, ChillDKG Version 0.3.0-dev ("Requires: 445"), pinned to
// the reference implementation (chilldkg_ref/: chilldkg.py, encpedpop.py,
// simplpedpop.py, vss.py, util.py) and the JSON vectors of
// BlockstreamResearch/bip-frost-dkg at upstream commit
// 6d02583c7c251125f88552915b70380816a6e6e6. A DRAFT can still change; this
// module tracks that exact revision (audit/test_chilldkg_vectors.cpp carries
// the vector attribution and checks every vector file).
//
// Layers, exactly as the reference:
//   * VSS       Feldman commitments to a polynomial f, f(i+1) is the share of
//               participant i, tagged hash "BIP DKG/vss coeffs".
//   * SimplPedPop  commitments + BIP340 proof of possession of f(0) (tag
//               prefix "BIP DKG/pop message"), summed commitments, the
//               "invalid Taproot commit" (TapTweak) of the threshold key.
//   * EncPedPop multi-recipient hashed-ElGamal encryption of the shares with
//               ephemeral-static ECDH pads ("BIP DKG/encpedpop ecdh") and a
//               symmetric self pad ("BIP DKG/encaps_multi self_pad").
//   * CertEq    a BIP340 signature by every host key over the transcript
//               eq_input (prefix "BIP DKG/certeq message", 33 bytes, zero
//               padded); the concatenation is the success certificate.
//   * Recovery  recovery data = eq_input || certificate; recovery
//               acknowledgments sign eq_input under the prefix
//               "BIP DKG/recovery acknowledgment".
// Wire formats are the spec's byte serialisations (see the *Len() helpers).
//
// Outputs feed BIP-445 directly: ThresholdInfo::thresh_pk and ::pubshares are
// bip445::PlainPk, the secret share is a bip445::Bytes32 and participant ids
// are the same 0-based ids, so (n, t, thresh_pk, pubshares, secshare) go
// straight into bip445::ValidateThresholdInfo / SessionContext / Sign.
//
// Error model. Every fallible function returns an Error naming the spec
// exception (Status, see StatusName()), the culprit participant where the spec
// names one (participant_id; participant_id2 for DuplicateHostPubkeyError) and
// the reference's message string (message, "" where the reference has none).
// Check order follows the reference statement by statement, so the FIRST
// failing condition is reported exactly as the reference reports it.
//
// Inputs are byte serialisations only: no function takes a fast::Point. Every
// point is decoded here (strict: prefix 02/03, x < p, x on the curve; 33 zero
// bytes is the point at infinity only where the spec allows it), so no
// off-curve point reaches a multiplication by a secret. Every length is
// checked against the session parameters before it is used; a length or count
// that does not fit its 4-byte encoding is rejected, never truncated.
//
// States. ParticipantState1, ParticipantState2, CoordinatorState and
// InvestigationData are opaque, versioned byte blobs (the C ABI passes the
// same bytes). Each is SINGLE USE: the consuming call erases it on every
// return path, so a second call with the same state fails with
// Status::InvalidState ("reused session refused"). ParticipantState2 and
// InvestigationData hold secrets (the secret share, decryption pads); every
// state erases its bytes when destroyed.
//
// CT/VT boundary:
//   * Constant-time in the secrets (host secret key, VSS coefficients,
//     received / own / summed shares, encryption nonce, ECDH outputs and pads,
//     session randomness, aux randomness): hostpubkey_gen, ParticipantStep1,
//     ParticipantStep2, ParticipantFinalize (erasure only), ParticipantInvestigate,
//     ParticipantRecover, RecoveryAckSign. The host key is parsed with
//     Scalar::parse_bytes_strict_nonzero; every product with a secret uses
//     ct::generator_mul / ct::scalar_mul / ct::scalar_add / ct::scalar_sub /
//     ct::scalar_cneg or the CT ECDH (ecdh_compute); every secret copy
//     (scalars, byte buffers, SHA-256 states that absorbed a secret) is
//     securely erased on every return path.
//   * Variable-time (all inputs public): params validation / ParamsHash,
//     commitment sums and pubshares, proof-of-possession and certificate
//     verification, CoordinatorStep1 / Finalize / Investigate,
//     CoordinatorRecover and RecoveryAcksVerify.
// ============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "secp256k1/bip445.hpp"

namespace secp256k1 {
namespace chilldkg {

inline constexpr std::uint32_t kMaxParticipants = 128;  // spec MAX_PARTICIPANTS

using Bytes      = std::vector<std::uint8_t>;
using Bytes32    = bip445::Bytes32;   // host secret key, randomness, secshare, hashes
using HostSeckey = Bytes32;
using HostPubkey = bip445::PlainPk;   // 33-byte compressed
using PlainPk    = bip445::PlainPk;
using Signature  = bip445::Signature; // 64-byte BIP340 signature

// The common session parameters (spec SessionParams).
struct SessionParams {
    std::vector<HostPubkey> hostpubkeys;
    std::uint32_t t = 0;
};

bool operator==(const SessionParams& a, const SessionParams& b);

// The public output of a session (spec ThresholdInfo): the input BIP-445
// expects. pubshares[i] belongs to participant i.
struct ThresholdInfo {
    std::uint32_t t = 0;
    PlainPk thresh_pk{};
    std::vector<PlainPk> pubshares;
};

// Spec exception kinds.
enum class Status : std::uint8_t {
    Ok = 0,
    HostSeckeyError,                       // HostSeckeyError
    InvalidHostPubkey,                     // InvalidHostPubkeyError(participant_id)
    DuplicateHostPubkey,                   // DuplicateHostPubkeyError(participant_id1, participant_id2)
    ThresholdOrCount,                      // ThresholdOrCountError
    Randomness,                            // RandomnessError
    LengthDoesNotMatchParams,              // LengthDoesNotMatchParamsError
    FaultyParticipant,                     // FaultyParticipantError(participant_id)
    FaultyParticipantOrCoordinator,        // FaultyParticipantOrCoordinatorError(participant_id)
    FaultyCoordinator,                     // FaultyCoordinatorError
    UnknownFaultyParticipantOrCoordinator, // UnknownFaultyParticipantOrCoordinatorError(inv_data)
    RecoveryData,                          // RecoveryDataError
    InvalidRecoveryAck,                    // InvalidRecoveryAckError(participant_id)
    InvalidState,                          // not in the spec: a state blob that is malformed,
                                           // zero, or was already consumed (single use)
    Internal,                              // negligible-probability event, or the reference's
                                           // RuntimeError (investigation found every input consistent)
};

struct Error {
    Status status = Status::Ok;
    std::uint32_t participant_id = 0;   // culprit / suspect; first duplicate
    std::uint32_t participant_id2 = 0;  // second duplicate (DuplicateHostPubkey only)
    const char* message = "";           // the reference's message ("" where it has none)
    bool ok() const noexcept { return status == Status::Ok; }
};

// The reference's exception class name ("FaultyParticipantError", ...; "" for
// Ok, "InvalidState" / "InternalError" for the two implementation kinds).
const char* StatusName(Status s) noexcept;

// -- Opaque single-use states ------------------------------------------------

// A byte blob that is securely erased when destroyed, cleared or moved from.
struct OpaqueState {
    Bytes bytes;

    OpaqueState() = default;
    OpaqueState(const OpaqueState&) = delete;
    OpaqueState& operator=(const OpaqueState&) = delete;
    OpaqueState(OpaqueState&& other) noexcept;
    OpaqueState& operator=(OpaqueState&& other) noexcept;
    ~OpaqueState();
    void clear() noexcept;  // erase + empty
};

struct ParticipantState1 : OpaqueState {};  // public data; consumed by ParticipantStep2
struct ParticipantState2 : OpaqueState {};  // SECRET (secshare); consumed by ParticipantFinalize
struct CoordinatorState  : OpaqueState {};  // public data; consumed by CoordinatorFinalize
struct InvestigationData : OpaqueState {};  // SECRET (secshare, pads); consumed by ParticipantInvestigate

// -- Serialisation lengths (spec) ----------------------------------------------
// t and n are the session parameters (1 <= t <= n <= 128).
std::size_t ParticipantMsg1Len(std::uint32_t t, std::size_t n);  // 33t + 32n + 97
std::size_t CoordinatorMsg1Len(std::uint32_t t, std::size_t n);  // 162n + 33(t-1)
std::size_t CoordinatorMsg2Len(std::size_t n);                   // 64n
std::size_t CoordinatorInvestigationMsgLen(std::size_t n);       // 65n
std::size_t EqInputLen(std::uint32_t t, std::size_t n);          // 4 + 33t + 98n
std::size_t RecoveryDataLen(std::uint32_t t, std::size_t n);     // 4 + 33t + 162n

// -- Host keys and parameters ----------------------------------------------------

// hostpubkey_gen(hostseckey): compressed plain public key. CT in hostseckey.
Error HostpubkeyGen(const HostSeckey& hostseckey, HostPubkey& hostpubkey_out);

// params_hash(params). Public, VT. On failure hash_out is zero.
Error ParamsHash(const SessionParams& params, Bytes32& hash_out);

// -- Participant -------------------------------------------------------------------

// participant_step1(hostseckey, params, random). random MUST be fresh.
// On failure state1_out and pmsg1_out are empty.
Error ParticipantStep1(const HostSeckey& hostseckey,
                       const SessionParams& params,
                       const Bytes32& random,
                       ParticipantState1& state1_out,
                       Bytes& pmsg1_out);

// participant_step2(hostseckey, state1, cmsg1, aux_rand). state1 is CONSUMED.
// On Status::UnknownFaultyParticipantOrCoordinator, *inv_out (when non-null)
// receives the investigation data for ParticipantInvestigate; it is empty on
// every other outcome. On failure state2_out and pmsg2_out are zero/empty.
Error ParticipantStep2(const HostSeckey& hostseckey,
                       ParticipantState1& state1,
                       const Bytes& cmsg1,
                       const Bytes32& aux_rand,
                       ParticipantState2& state2_out,
                       Signature& pmsg2_out,
                       InvestigationData* inv_out);

// participant_finalize(state2, cmsg2). state2 is CONSUMED. On failure every
// output is zero/empty.
Error ParticipantFinalize(ParticipantState2& state2,
                          const Bytes& cmsg2,
                          Bytes32& secshare_out,
                          ThresholdInfo& info_out,
                          Bytes& recovery_data_out);

// participant_investigate(error, cinv). inv is CONSUMED. Never returns Ok:
// FaultyParticipantOrCoordinator (participant_id = suspect), FaultyCoordinator,
// LengthDoesNotMatchParams, InvalidState, or Internal (all inputs consistent).
Error ParticipantInvestigate(InvestigationData& inv, const Bytes& cinv);

// -- Coordinator ---------------------------------------------------------------------

// coordinator_step1(pmsgs1, params). Public, VT. On failure the outputs are
// empty.
Error CoordinatorStep1(const std::vector<Bytes>& pmsgs1,
                       const SessionParams& params,
                       CoordinatorState& state_out,
                       Bytes& cmsg1_out);

// coordinator_finalize(state, pmsgs2). state is CONSUMED. Public, VT.
Error CoordinatorFinalize(CoordinatorState& state,
                          const std::vector<Signature>& pmsgs2,
                          Bytes& cmsg2_out,
                          ThresholdInfo& info_out,
                          Bytes& recovery_data_out);

// coordinator_investigate(pmsgs1, params). Public, VT. cinvs_out[i] is the
// investigation message for participant i (65n bytes each).
Error CoordinatorInvestigate(const std::vector<Bytes>& pmsgs1,
                             const SessionParams& params,
                             std::vector<Bytes>& cinvs_out);

// -- Recovery --------------------------------------------------------------------------

// participant_recover(hostseckey, recovery_data). CT in hostseckey and the
// recovered share. On failure every output is zero/empty.
Error ParticipantRecover(const HostSeckey& hostseckey,
                         const Bytes& recovery_data,
                         Bytes32& secshare_out,
                         ThresholdInfo& info_out,
                         SessionParams& params_out);

// coordinator_recover(recovery_data). Public, VT.
Error CoordinatorRecover(const Bytes& recovery_data,
                         ThresholdInfo& info_out,
                         SessionParams& params_out);

// participant_recovery_ack_sign(hostseckey, recovery_data, params, aux_rand).
Error RecoveryAckSign(const HostSeckey& hostseckey,
                      const Bytes& recovery_data,
                      const SessionParams& params,
                      const Bytes32& aux_rand,
                      Signature& ack_out);

// participant_recovery_acks_verify(recovery_data, params, ack_sigs). Public, VT.
Error RecoveryAcksVerify(const Bytes& recovery_data,
                         const SessionParams& params,
                         const std::vector<Signature>& ack_sigs);

} // namespace chilldkg
} // namespace secp256k1

#endif // SECP256K1_CHILLDKG_HPP
