// ============================================================================
// Half-aggregation of BIP-340 Schnorr signatures -- Implementation
// ============================================================================
// DRAFT specification: BlockstreamResearch/cross-input-aggregation,
// half-aggregation.mediawiki + hacspec-halfagg/src/halfagg.rs at commit
// e44d77807fd9c2ed0f5c3cfb327a692a48056380. Checked against the reference
// vectors and assertions of hacspec-halfagg/tests/tests.rs (see
// audit/test_schnorr_halfagg_vectors.cpp).
//
// Every input is public (keys, messages, signatures, aggregate signatures),
// so this file is variable-time by design and uses no ct:: primitive.
// VerifyAggregate is one multi-scalar multiplication through secp256k1::msm().
// ============================================================================

#include "secp256k1/halfagg.hpp"
#include "secp256k1/field.hpp"
#include "secp256k1/pippenger.hpp"
#include "secp256k1/point.hpp"
#include "secp256k1/scalar.hpp"
#include "secp256k1/sha256.hpp"
#include "secp256k1/tagged_hash.hpp"

#include <cstring>

namespace secp256k1 {
namespace halfagg {

using fast::FieldElement;
using fast::Point;
using fast::Scalar;

namespace {

// hash_{HalfAgg/randomizer} midstate. Function-local static: initialised on
// first use (thread-safe), which keeps it out of the global-constructor phase.
const SHA256& randomizer_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("HalfAgg/randomizer");
    return ms;
}

// The spec's randomizer input is the concatenation of every (r_j, pk_j, m_j)
// for j <= i, so a running hash that absorbs one tuple per index and is
// finalized on a copy yields exactly hash(r_0||pk_0||m_0||...||r_i||pk_i||m_i).
void absorb(SHA256& h, const std::uint8_t* r32, const Bytes32& pk, const Bytes32& m) {
    h.update(r32, 32);
    h.update(pk.data(), pk.size());
    h.update(m.data(), m.size());
}

// z_0 = 1; z_i = int(hash) mod n for i > 0. `h` has already absorbed tuple i.
Scalar randomizer(const SHA256& h, std::size_t i) {
    if (i == 0) {
        return Scalar::one();
    }
    SHA256 copy = h;
    auto const digest = copy.finalize();
    return Scalar::from_bytes(digest);
}

// lift_x(int(x32)): fails if x >= p or x^3 + 7 is not a square mod p;
// otherwise returns the point with x(P) = x and even y. Variable-time (public).
bool lift_x(const std::uint8_t* x32, Point& out) {
    FieldElement x;
    if (!FieldElement::parse_bytes_strict(x32, x)) {
        return false;
    }
    FieldElement const c = x.square() * x + FieldElement::from_uint64(7);
    FieldElement y = c.sqrt();
    if (!(y.square() == c)) {
        return false;
    }
    if ((y.to_bytes()[31] & 1U) != 0U) {
        y = y.negate();
    }
    out = Point::from_affine(x, y);
    return true;
}

// Count check shared by IncAggregate and VerifyAggregate: total <= 0xffff,
// written so the addition cannot wrap.
bool count_ok(std::size_t a, std::size_t b) {
    return a <= kMaxSignatures && b <= kMaxSignatures - a;
}

} // anonymous namespace

Error Aggregate(const std::vector<PubkeyMsgSig>& pms, AggSig& aggsig_out) {
    // aggsig = bytes(0) (32 zero bytes), pm_aggd = [].
    AggSig const empty(32, 0);
    return IncAggregate(empty, std::vector<PubkeyMsg>{}, pms, aggsig_out);
}

Error IncAggregate(const AggSig& aggsig,
                   const std::vector<PubkeyMsg>& pm_aggd,
                   const std::vector<PubkeyMsgSig>& pms_to_agg,
                   AggSig& aggsig_out) {
    std::size_t const v = pm_aggd.size();
    std::size_t const u = pms_to_agg.size();
    // Fail if v + u >= 2^16 (checked first, as in the spec).
    if (!count_ok(v, u)) {
        aggsig_out.clear();
        return Error::kAggSigTooBig;
    }
    // Fail if len(aggsig) != 32 * (v + 1). v <= 0xffff, so no overflow.
    if (aggsig.size() != 32 * (v + 1)) {
        aggsig_out.clear();
        return Error::kMalformedSignature;
    }

    // Build into a local buffer so aggsig_out may alias aggsig.
    AggSig out(32 * (v + u + 1), 0);
    SHA256 h = randomizer_midstate();
    for (std::size_t i = 0; i < v; ++i) {
        const std::uint8_t* r = aggsig.data() + 32 * i;
        absorb(h, r, pm_aggd[i].pubkey, pm_aggd[i].msg);
        std::memcpy(out.data() + 32 * i, r, 32);
    }
    // s = int(aggsig[32v : 32(v+1)]) mod n (reduced, as hacspec's Scalar does).
    Scalar s = Scalar::from_bytes(aggsig.data() + 32 * v);
    for (std::size_t i = v; i < v + u; ++i) {
        const PubkeyMsgSig& t = pms_to_agg[i - v];
        absorb(h, t.sig.data(), t.pubkey, t.msg);
        std::memcpy(out.data() + 32 * i, t.sig.data(), 32);
        Scalar const z = randomizer(h, i);
        Scalar const s_i = Scalar::from_bytes(t.sig.data() + 32);  // reduced mod n
        s += z * s_i;
    }
    s.write_bytes(out.data() + 32 * (v + u));
    aggsig_out = std::move(out);
    return Error::kOk;
}

Error VerifyAggregateEx(const AggSig& aggsig,
                        const std::vector<PubkeyMsg>& pm_aggd,
                        VerifyDetail* out_detail) {
    VerifyDetail local{};
    VerifyDetail& d = (out_detail != nullptr) ? *out_detail : local;
    d = VerifyDetail{};

    std::size_t const u = pm_aggd.size();
    if (u > kMaxSignatures) {
        return Error::kAggSigTooBig;
    }
    if (aggsig.size() != 32 * (u + 1)) {
        return Error::kInvalidSignature;
    }

    // MSM terms: index 0 is (-s, G); then (z_i, R_i), (z_i*e_i, P_i).
    std::vector<Scalar> scalars(2 * u + 1);
    std::vector<Point> points(2 * u + 1, Point::infinity());
    points[0] = Point::generator();

    SHA256 h = randomizer_midstate();
    for (std::size_t i = 0; i < u; ++i) {
        const PubkeyMsg& pm = pm_aggd[i];
        Point P = Point::infinity();
        if (!lift_x(pm.pubkey.data(), P)) {
            d.index = i;
            return Error::kInvalidPublicKey;
        }
        const std::uint8_t* r = aggsig.data() + 32 * i;
        Point R = Point::infinity();
        if (!lift_x(r, R)) {
            d.index = i;
            return Error::kInvalidSignature;
        }
        // e_i = int(hash_{BIP0340/challenge}(r_i || pk_i || m_i)) mod n
        std::uint8_t challenge_input[96];
        std::memcpy(challenge_input, r, 32);
        std::memcpy(challenge_input + 32, pm.pubkey.data(), 32);
        std::memcpy(challenge_input + 64, pm.msg.data(), 32);
        Scalar const e = Scalar::from_bytes(
            detail::cached_tagged_hash(detail::g_challenge_midstate, challenge_input,
                                       sizeof(challenge_input)));
        absorb(h, r, pm.pubkey, pm.msg);
        Scalar const z = randomizer(h, i);
        scalars[1 + 2 * i] = z;
        points[1 + 2 * i] = R;
        scalars[2 + 2 * i] = z * e;
        points[2 + 2 * i] = P;
    }

    // s = int(aggsig[32u : 32(u+1)]); fail if s >= n.
    Scalar s;
    if (!Scalar::parse_bytes_strict(aggsig.data() + 32 * u, s)) {
        d.index = u;
        return Error::kInvalidSignature;
    }
    if (u == 0) {
        // Empty sum: s*G must be the point at infinity, i.e. s == 0.
        if (s.is_zero()) {
            return Error::kOk;
        }
        d.equation_failed = true;
        return Error::kInvalidSignature;
    }
    scalars[0] = s.negate_var();  // public scalar

    // One MSM: (-s)*G + sum_i z_i*R_i + (z_i*e_i)*P_i must be infinity.
    Point const acc = msm(scalars.data(), points.data(), scalars.size());
    if (acc.is_infinity()) {
        return Error::kOk;
    }
    d.equation_failed = true;
    return Error::kInvalidSignature;
}

bool VerifyAggregate(const AggSig& aggsig, const std::vector<PubkeyMsg>& pm_aggd) {
    return VerifyAggregateEx(aggsig, pm_aggd, nullptr) == Error::kOk;
}

} // namespace halfagg
} // namespace secp256k1
