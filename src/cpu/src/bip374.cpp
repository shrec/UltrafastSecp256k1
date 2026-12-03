// ============================================================================
// BIP-374: Discrete Log Equality Proofs -- Implementation
// ============================================================================
// Spec: bitcoin/bips bip-0374.mediawiki. Byte-exact against the official
// test_vectors_generate_proof.csv / test_vectors_verify_proof.csv (see
// audit/test_bip374_dleq_vectors.cpp).
//
// Secret handling in GenerateProof (a and the nonce k are secret):
//   a       -- parsed strictly (parse_bytes_strict_nonzero), multiplied only
//              through ct::generator_mul / ct::scalar_mul (point and scalar).
//   k       -- derived from the BIP0374/nonce hash, reduced branch-free by
//              Scalar::from_bytes, multiplied only through the ct layer.
//   s       -- k + e*a via ct::scalar_mul + ct::scalar_add.
// Every secret copy lives in a SecretState whose destructor securely erases
// it, so erasure happens on every return path. VerifyProof is variable-time;
// all of its inputs are public.
// ============================================================================

#include "secp256k1/bip374.hpp"
#include "secp256k1/scalar.hpp"
#include "secp256k1/sha256.hpp"
#include "secp256k1/tagged_hash.hpp"
#include "secp256k1/ct/point.hpp"
#include "secp256k1/ct/scalar.hpp"
#include "secp256k1/detail/secure_erase.hpp"

#include <cstring>

namespace secp256k1 {
namespace bip374 {

using fast::Point;
using fast::Scalar;

namespace {

// Function-local statics: initialised on first use (thread-safe), which also
// keeps them out of the global-constructor phase on bare-metal targets.
const SHA256& aux_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("BIP0374/aux");
    return ms;
}
const SHA256& nonce_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("BIP0374/nonce");
    return ms;
}
const SHA256& challenge_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("BIP0374/challenge");
    return ms;
}

using Compressed = std::array<std::uint8_t, 33>;

// e = int(hash_BIP0374/challenge(cbytes(A) || cbytes(B) || cbytes(C) ||
//         cbytes(G) || cbytes(R1) || cbytes(R2) || m')) mod n
// Every input is public.
Scalar challenge(const Compressed& A, const Compressed& B, const Compressed& C,
                 const Compressed& G, const Compressed& R1, const Compressed& R2,
                 const std::array<std::uint8_t, 32>* m32) {
    SHA256 ctx = challenge_midstate();
    ctx.update(A.data(), A.size());
    ctx.update(B.data(), B.size());
    ctx.update(C.data(), C.size());
    ctx.update(G.data(), G.size());
    ctx.update(R1.data(), R1.size());
    ctx.update(R2.data(), R2.size());
    if (m32 != nullptr) {
        ctx.update(m32->data(), m32->size());
    }
    auto const h = ctx.finalize();
    return Scalar::from_bytes(h);
}

bool is_generator(const Compressed& g_comp) {
    // G is public, so a variable-time compare is fine.
    static const Compressed gen = Point::generator().to_compressed();
    return std::memcmp(g_comp.data(), gen.data(), gen.size()) == 0;
}

// Every secret value derived inside GenerateProof. The destructor erases all
// of them, so no return path can leave a secret copy on the stack.
struct SecretState {
    Scalar a{};                              // parsed secret a
    Scalar k{};                              // nonce
    Scalar ea{};                             // e * a
    Scalar s{};                              // k + e*a (secret until released)
    std::array<std::uint8_t, 32> aux_hash{}; // hash_BIP0374/aux(r)
    std::array<std::uint8_t, 32> t{};        // bytes(32, a) XOR aux_hash
    std::array<std::uint8_t, 32> rand{};     // hash_BIP0374/nonce(...)
    std::array<std::uint8_t, 32> s_bytes{};  // serialised s
    SHA256 nonce_ctx{};                      // absorbs t

    SecretState() = default;
    SecretState(const SecretState&) = delete;
    SecretState& operator=(const SecretState&) = delete;
    ~SecretState() {
        detail::secure_erase(&a, sizeof(a));
        detail::secure_erase(&k, sizeof(k));
        detail::secure_erase(&ea, sizeof(ea));
        detail::secure_erase(&s, sizeof(s));
        detail::secure_erase(aux_hash.data(), aux_hash.size());
        detail::secure_erase(t.data(), t.size());
        detail::secure_erase(rand.data(), rand.size());
        detail::secure_erase(s_bytes.data(), s_bytes.size());
        detail::secure_erase(&nonce_ctx, sizeof(nonce_ctx));
    }
};

} // anonymous namespace

bool GenerateProof(const std::array<std::uint8_t, 32>& a32,
                   const Point& B,
                   const std::array<std::uint8_t, 32>& r32,
                   const Point& G,
                   const std::array<std::uint8_t, 32>* m32,
                   Proof& proof_out) {
    proof_out.fill(0);
    SecretState sec;

    // Fail if a = 0 or a >= n (strict: no reduction).
    if (!Scalar::parse_bytes_strict_nonzero(a32, sec.a)) return false;
    // Fail if is_infinite(B). G must be a real point as well.
    if (B.is_infinity() || G.is_infinity()) return false;
    // B and G are caller-supplied fast::Point objects, which can be built from
    // arbitrary affine coordinates. Multiplying the secret a by an off-curve
    // point would turn C = a*B into an invalid-curve oracle on a, so reject
    // both before any multiplication by a. B and G are public: the branch on
    // the check result leaks nothing secret.
    if (ct::point_is_on_curve(B) == 0 || ct::point_is_on_curve(G) == 0) return false;

    Compressed const G_comp = G.to_compressed();
    bool const g_is_gen = is_generator(G_comp);

    // A = a*G, C = a*B  (a secret -> CT layer)
    Point const A = g_is_gen ? ct::generator_mul(sec.a) : ct::scalar_mul(G, sec.a);
    Point const C = ct::scalar_mul(B, sec.a);
    if (A.is_infinity() || C.is_infinity()) return false;
    Compressed const A_comp = A.to_compressed();
    Compressed const B_comp = B.to_compressed();
    Compressed const C_comp = C.to_compressed();

    // t = bytes(32, a) XOR hash_BIP0374/aux(r). a32 was strictly parsed, so it
    // already is bytes(32, a).
    sec.aux_hash = detail::cached_tagged_hash(aux_midstate(), r32.data(), r32.size());
    for (std::size_t i = 0; i < 32; ++i) {
        sec.t[i] = static_cast<std::uint8_t>(a32[i] ^ sec.aux_hash[i]);
    }

    // rand = hash_BIP0374/nonce(t || cbytes(A) || cbytes(C) || m')
    sec.nonce_ctx = nonce_midstate();
    sec.nonce_ctx.update(sec.t.data(), sec.t.size());
    sec.nonce_ctx.update(A_comp.data(), A_comp.size());
    sec.nonce_ctx.update(C_comp.data(), C_comp.size());
    if (m32 != nullptr) {
        sec.nonce_ctx.update(m32->data(), m32->size());
    }
    sec.rand = sec.nonce_ctx.finalize();

    // k = int(rand) mod n (branch-free reduction); fail if k = 0.
    sec.k = Scalar::from_bytes(sec.rand);
    if (ct::scalar_is_zero(sec.k) != 0) return false;

    // R1 = k*G, R2 = k*B  (k secret -> CT layer)
    Point const R1 = g_is_gen ? ct::generator_mul(sec.k) : ct::scalar_mul(G, sec.k);
    Point const R2 = ct::scalar_mul(B, sec.k);
    if (R1.is_infinity() || R2.is_infinity()) return false;

    Scalar const e = challenge(A_comp, B_comp, C_comp, G_comp,
                               R1.to_compressed(), R2.to_compressed(), m32);

    // s = (k + e*a) mod n  (CT scalar ops)
    sec.ea = ct::scalar_mul(e, sec.a);
    sec.s = ct::scalar_add(sec.k, sec.ea);
    sec.s_bytes = sec.s.to_bytes();

    Proof proof{};
    auto const e_bytes = e.to_bytes();
    std::memcpy(proof.data(), e_bytes.data(), 32);
    std::memcpy(proof.data() + 32, sec.s_bytes.data(), 32);

    // If VerifyProof(A, B, C, proof, G, m) fails, abort.
    if (!VerifyProof(A, B, C, proof, G, m32)) {
        detail::secure_erase(proof.data(), proof.size());
        return false;
    }
    proof_out = proof;
    detail::secure_erase(proof.data(), proof.size());
    return true;
}

bool VerifyProof(const Point& A,
                 const Point& B,
                 const Point& C,
                 const Proof& proof,
                 const Point& G,
                 const std::array<std::uint8_t, 32>* m32) {
    // Variable-time: every input is public.
    if (A.is_infinity() || B.is_infinity() || C.is_infinity() || G.is_infinity()) {
        return false;
    }
    // Reject off-curve inputs (the C++ API accepts Points built from arbitrary
    // affine coordinates). Public data, so branching on the result is fine.
    if (ct::point_is_on_curve(A) == 0 || ct::point_is_on_curve(B) == 0 ||
        ct::point_is_on_curve(C) == 0 || ct::point_is_on_curve(G) == 0) {
        return false;
    }
    // e = int(proof[0:32]), s = int(proof[32:64]); fail if >= n (0 allowed).
    Scalar e;
    Scalar s;
    if (!Scalar::parse_bytes_strict(proof.data(), e)) return false;
    if (!Scalar::parse_bytes_strict(proof.data() + 32, s)) return false;

    // R1 = s*G - e*A
    Point const R1 = G.scalar_mul(s).add(A.scalar_mul(e).negate());
    if (R1.is_infinity()) return false;
    // R2 = s*B - e*C
    Point const R2 = B.scalar_mul(s).add(C.scalar_mul(e).negate());
    if (R2.is_infinity()) return false;

    Scalar const e_check = challenge(A.to_compressed(), B.to_compressed(),
                                     C.to_compressed(), G.to_compressed(),
                                     R1.to_compressed(), R2.to_compressed(), m32);
    return e_check == e;
}

} // namespace bip374
} // namespace secp256k1
