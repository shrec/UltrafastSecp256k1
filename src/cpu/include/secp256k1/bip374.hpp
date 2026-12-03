#ifndef SECP256K1_BIP374_HPP
#define SECP256K1_BIP374_HPP
#pragma once

// ============================================================================
// BIP-374: Discrete Log Equality Proofs (DLEQ) for secp256k1
// ============================================================================
// Spec-exact implementation of https://github.com/bitcoin/bips/blob/master/
// bip-0374.mediawiki (the DLEQ used by BIP-375 silent-payment PSBTs).
//
// A proof shows that A = a*G and C = a*B share the same scalar a, without
// revealing a. G is an arbitrary non-infinity point (usually, but not
// necessarily, the secp256k1 generator).
//
//   GenerateProof(a, B, r, G, m) -> proof = bytes(32, e) || bytes(32, s)
//   VerifyProof(A, B, C, proof, G, m) -> bool
//
// Tagged hashes: "BIP0374/aux", "BIP0374/nonce", "BIP0374/challenge".
// m is an optional 32-byte message; "absent" (nullptr) and "32 zero bytes"
// are DIFFERENT inputs (m' is the empty string when m is absent).
//
// This API is separate from, and wire-incompatible with, zk::dleq_prove /
// zk::dleq_verify (which use "ZK/..." tags and a different transcript).
//
// CT/VT boundary:
//   * GenerateProof is constant-time in the secret a and the nonce k:
//     a is parsed with Scalar::parse_bytes_strict_nonzero, every
//     multiplication by a or k goes through ct::generator_mul /
//     ct::scalar_mul, s = k + e*a uses ct::scalar_mul / ct::scalar_add, and
//     every secret intermediate is securely erased on all return paths.
//   * VerifyProof is variable-time: all of its inputs are public.
// ============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include "secp256k1/point.hpp"

namespace secp256k1 {
namespace bip374 {

inline constexpr std::size_t kProofSize = 64;
using Proof = std::array<std::uint8_t, kProofSize>;

// GenerateProof (BIP-374 "DLEQ Proof Generation").
//
//   a32   : secret scalar a, 32 bytes big-endian. Fails if a == 0 or a >= n
//           (strict: no reduction).
//   B     : public point B. Fails if infinity or not on the curve.
//   r32   : 32 bytes of auxiliary randomness.
//   G     : base point G. Fails if infinity or not on the curve.
//
// Precondition (checked, fail-closed): B and G must be finite points ON the
// secp256k1 curve. fast::Point can be built from arbitrary affine
// coordinates; an off-curve B or G is rejected before any multiplication by
// the secret a (an invalid-curve oracle otherwise), with proof_out zeroed.
//   m32   : optional 32-byte message; nullptr means "no message".
//   proof_out : receives e || s on success; set to all zero on every failure.
//
// Returns true on success. Also fails if the derived nonce k is zero or if
// the self-check VerifyProof(A, B, C, proof, G, m) rejects the result.
bool GenerateProof(const std::array<std::uint8_t, 32>& a32,
                   const fast::Point& B,
                   const std::array<std::uint8_t, 32>& r32,
                   const fast::Point& G,
                   const std::array<std::uint8_t, 32>* m32,
                   Proof& proof_out);

// VerifyProof (BIP-374 "DLEQ Proof Verification"). Variable-time.
//
// Fails if any of A, B, C, G is infinity or not on the curve (fast::Point can
// carry arbitrary affine coordinates), if e >= n or s >= n (strict; e or s
// equal to zero is allowed by the spec), if R1 = s*G - e*A or R2 = s*B - e*C
// is infinity, or if e differs from the recomputed challenge.
bool VerifyProof(const fast::Point& A,
                 const fast::Point& B,
                 const fast::Point& C,
                 const Proof& proof,
                 const fast::Point& G,
                 const std::array<std::uint8_t, 32>* m32);

} // namespace bip374
} // namespace secp256k1

#endif // SECP256K1_BIP374_HPP
