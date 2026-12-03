// ============================================================================
// BIP-445: FROST Signing Protocol for BIP340 Signatures -- Implementation
// ============================================================================
// DRAFT spec, Version 0.12.1, reference frost_ref/signing.py at upstream commit
// ba299badfbe647e670686de75578dd501a627028. Byte-exact against every vector
// file of that commit (audit/test_bip445_vectors.cpp). Every function below
// follows the reference statement by statement so the first failing check is
// the one the reference reports.
//
// Reused from the existing FROST module (frost.cpp): frost_lagrange_coefficient.
// Measured to conform under the identifier mapping x = id + 1:
//   frost_lagrange_coefficient(id + 1, {id_k + 1}) == derive_interpolating_value
// (prod (id_k + 1) / (id_k - id_i)). Nothing else in frost.cpp conforms (its
// nonce derivation, binding factor, message length and lack of tweaks all
// differ), so the rest is implemented here.
//
// Secret handling (NonceGen, Sign, DeterministicSign): every secret copy lives
// in a holder whose destructor securely erases it, so erasure happens on every
// return path; products with secrets use the ct:: layer only.
// ============================================================================

#include "secp256k1/bip445.hpp"
#include "secp256k1/frost.hpp"
#include "secp256k1/field.hpp"
#include "secp256k1/sha256.hpp"
#include "secp256k1/tagged_hash.hpp"
#include "secp256k1/ct/point.hpp"
#include "secp256k1/ct/scalar.hpp"
#include "secp256k1/detail/secure_erase.hpp"

#include <algorithm>
#include <cstring>

namespace secp256k1 {
namespace bip445 {

using fast::FieldElement;
using fast::Point;
using fast::Scalar;

namespace {

// Function-local statics: initialised on first use (thread-safe).
const SHA256& aux_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("BIP0445/aux");
    return ms;
}
const SHA256& nonce_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("BIP0445/nonce");
    return ms;
}
const SHA256& noncecoef_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("BIP0445/noncecoef");
    return ms;
}
const SHA256& det_nonce_midstate() {
    static const SHA256 ms = detail::make_tag_midstate("BIP0445/deterministic/nonce");
    return ms;
}

Error value_error(Status s, std::size_t index = 0) {
    Error e;
    e.status = s;
    e.index = index;
    return e;
}

Error contribution_error(Blame blame, std::size_t index, Contrib contrib) {
    Error e;
    e.status = Status::InvalidContribution;
    e.blame = blame;
    e.index = index;
    e.contrib = contrib;
    return e;
}

void put_be32(std::uint8_t* out, std::uint32_t v) {
    out[0] = static_cast<std::uint8_t>(v >> 24);
    out[1] = static_cast<std::uint8_t>(v >> 16);
    out[2] = static_cast<std::uint8_t>(v >> 8);
    out[3] = static_cast<std::uint8_t>(v);
}

void put_be64(std::uint8_t* out, std::uint64_t v) {
    for (int i = 7; i >= 0; --i) {
        out[i] = static_cast<std::uint8_t>(v);
        v >>= 8;
    }
}

// GE.from_bytes_compressed: strict (prefix 02/03, x < p, x on the curve).
// Public data only.
bool decode_point(const std::uint8_t* p33, Point& out) {
    if (p33[0] != 0x02 && p33[0] != 0x03) return false;
    FieldElement x;
    if (!FieldElement::parse_bytes_strict(p33 + 1, x)) return false;
    FieldElement const y2 = x.square() * x + FieldElement::from_uint64(7);
    FieldElement y = y2.sqrt();
    if (!(y.square() == y2)) return false;
    bool const y_odd = (y.to_bytes()[31] & 1U) != 0;
    if (y_odd != (p33[0] == 0x03)) {
        y = FieldElement::zero() - y;
    }
    out = Point::from_affine(x, y);
    return !out.is_infinity();
}

// GE.from_bytes_compressed_with_infinity: 33 zero bytes is the point at
// infinity; anything else must decode strictly.
bool decode_point_ext(const std::uint8_t* p33, Point& out) {
    std::uint8_t acc = 0;
    for (std::size_t i = 0; i < 33; ++i) acc = static_cast<std::uint8_t>(acc | p33[i]);
    if (acc == 0) {
        out = Point::infinity();
        return true;
    }
    return decode_point(p33, out);
}

// to_bytes_compressed_with_infinity.
void encode_point_ext(const Point& p, std::uint8_t* out33) {
    if (p.is_infinity()) {
        std::memset(out33, 0, 33);
        return;
    }
    auto const c = p.to_compressed();
    std::memcpy(out33, c.data(), 33);
}

Point add_points(const Point& a, const Point& b) {
    if (a.is_infinity()) return b;
    if (b.is_infinity()) return a;
    return a.add(b);
}

// k * P for public k and public P (variable time).
Point mul_public(const Point& p, const Scalar& k) {
    if (p.is_infinity() || k.is_zero()) return Point::infinity();
    return p.scalar_mul(k);
}

bool points_equal(const Point& a, const Point& b) {
    if (a.is_infinity() || b.is_infinity()) return a.is_infinity() && b.is_infinity();
    return a.to_compressed() == b.to_compressed();
}

Scalar minus_one() {
    return Scalar::zero() - Scalar::one();
}

bool has_duplicates(const std::vector<std::uint32_t>& ids) {
    std::vector<std::uint32_t> sorted(ids);
    std::sort(sorted.begin(), sorted.end());
    return std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
}

// Fail-closed signer lookup: found == false means the id is absent; index is
// never a usable default in that case.
struct SignerLookup {
    std::size_t index;
    bool found;
};

SignerLookup find_signer(const std::vector<std::uint32_t>& ids, std::uint32_t id) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == id) return SignerLookup{i, true};
    }
    return SignerLookup{0, false};
}

// serialize_ids: the ids sorted ascending, 4 bytes big-endian each.
std::vector<std::uint8_t> serialize_ids(const std::vector<std::uint32_t>& ids) {
    std::vector<std::uint32_t> sorted(ids);
    std::sort(sorted.begin(), sorted.end());
    std::vector<std::uint8_t> out(sorted.size() * 4);
    for (std::size_t i = 0; i < sorted.size(); ++i) put_be32(out.data() + i * 4, sorted[i]);
    return out;
}

// derive_interpolating_value(ids, id_i). Reuses the existing FROST Lagrange
// coefficient, which computes prod x_k / (x_k - x_i) over 1-based x; with
// x = id + 1 this is exactly the spec's prod (id_k + 1) / (id_k - id_i).
// Preconditions (checked by the callers): ids unique, id_i in ids, ids < 2^32-1.
Scalar derive_interpolating_value(const std::vector<std::uint32_t>& ids, std::uint32_t id_i) {
    std::vector<ParticipantId> xs(ids.size());
    for (std::size_t k = 0; k < ids.size(); ++k) xs[k] = ids[k] + 1U;
    return frost_lagrange_coefficient(id_i + 1U, xs);
}

// derive_pubshare_at(ids, pubshares, x), x in identifier space. Public, VT.
Point derive_pubshare_at(const std::vector<std::uint32_t>& ids,
                         const std::vector<Point>& pubshares,
                         const Scalar& x) {
    Point Q = Point::infinity();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        Scalar num = Scalar::one();
        Scalar deno = Scalar::one();
        Scalar const id_i = Scalar::from_uint64(ids[i]);
        for (std::size_t k = 0; k < ids.size(); ++k) {
            if (ids[k] == ids[i]) continue;
            Scalar const id_k = Scalar::from_uint64(ids[k]);
            num = num * (x - id_k);
            deno = deno * (id_i - id_k);
        }
        Q = add_points(Q, mul_public(pubshares[i], num * deno.inverse()));
    }
    return Q;
}

// derive_thresh_pubkey without the serialisation: Q at identifier -1.
Point derive_thresh_point(const std::vector<std::uint32_t>& ids,
                          const std::vector<Point>& pubshares) {
    return derive_pubshare_at(ids, pubshares, minus_one());
}

Scalar challenge(const XonlyPk& rx, const XonlyPk& qx, const std::vector<std::uint8_t>& msg) {
    SHA256 h = detail::g_challenge_midstate;
    h.update(rx.data(), rx.size());
    h.update(qx.data(), qx.size());
    if (!msg.empty()) h.update(msg.data(), msg.size());
    return Scalar::from_bytes(h.finalize());
}

// Secret holder for NonceGen / DeterministicSign / Sign: erased on every exit.
struct SecretState {
    Scalar k1{};
    Scalar k2{};
    Scalar k1n{};
    Scalar k2n{};
    Scalar d0{};
    Scalar d{};
    Scalar bk2{};
    Scalar ead{};
    Scalar s{};
    std::array<std::uint8_t, 32> buf_a{};
    std::array<std::uint8_t, 32> buf_b{};
    std::array<std::uint8_t, 32> buf_c{};
    SecNonce secnonce{};
    SHA256 h{};

    SecretState() = default;
    SecretState(const SecretState&) = delete;
    SecretState& operator=(const SecretState&) = delete;
    ~SecretState() {
        detail::secure_erase(&k1, sizeof(k1));
        detail::secure_erase(&k2, sizeof(k2));
        detail::secure_erase(&k1n, sizeof(k1n));
        detail::secure_erase(&k2n, sizeof(k2n));
        detail::secure_erase(&d0, sizeof(d0));
        detail::secure_erase(&d, sizeof(d));
        detail::secure_erase(&bk2, sizeof(bk2));
        detail::secure_erase(&ead, sizeof(ead));
        detail::secure_erase(&s, sizeof(s));
        detail::secure_erase(buf_a.data(), buf_a.size());
        detail::secure_erase(buf_b.data(), buf_b.size());
        detail::secure_erase(buf_c.data(), buf_c.size());
        detail::secure_erase(secnonce.data(), secnonce.size());
        detail::secure_erase(&h, sizeof(h));
    }
};

std::uint64_t mask_of(bool cond) {
    return static_cast<std::uint64_t>(0) - static_cast<std::uint64_t>(cond ? 1U : 0U);
}

// partial_sig_verify_internal with the session values already computed.
bool verify_with_values(const PartialSig& psig,
                        std::uint32_t signer_id,
                        const std::uint8_t* pubnonce66,
                        const std::uint8_t* pubshare33,
                        const std::vector<std::uint32_t>& ids,
                        const SessionValues& sv) {
    Scalar s;
    if (!Scalar::parse_bytes_strict(psig.data(), s)) return false;
    Point R1;
    Point R2;
    if (!decode_point(pubnonce66, R1) || !decode_point(pubnonce66 + 33, R2)) return false;
    Point Re_s = add_points(R1, mul_public(R2, sv.b));
    if (!sv.R.has_even_y() && !Re_s.is_infinity()) Re_s = Re_s.negate();
    Point P;
    if (!decode_point(pubshare33, P)) return false;
    Scalar const a = derive_interpolating_value(ids, signer_id);
    Scalar const g = sv.Q.has_even_y() ? Scalar::one() : minus_one();
    Scalar const g_ = g * sv.gacc;
    Point const lhs = mul_public(Point::generator(), s);
    Point const rhs = add_points(Re_s, mul_public(P, sv.e * a * g_));
    return points_equal(lhs, rhs);
}

} // anonymous namespace

const char* ContribName(Contrib c) noexcept {
    switch (c) {
    case Contrib::Pubnonce:      return "pubnonce";
    case Contrib::Aggnonce:      return "aggnonce";
    case Contrib::Aggothernonce: return "aggothernonce";
    case Contrib::Psig:          return "psig";
    case Contrib::None:          break;
    }
    return "";
}

std::string ErrorMessage(const Error& err) {
    switch (err.status) {
    case Status::Ok: return "";
    case Status::ThresholdRange: return "The threshold must be 1 <= t <= n.";
    case Status::TooManyParticipants: return "The number of participants must be n <= 128.";
    case Status::ThreshPkInvalid: return "The thresh_pk is not a valid point.";
    case Status::PubshareInvalid:
        return "The pubshare at index " + std::to_string(err.index) + " is not a valid point.";
    case Status::NotEnoughPubshares: return "At least t pubshares must be present.";
    case Status::PubsharesNotOnPolynomial:
        return "The provided key material is incorrect: the public shares do not lie on a single polynomial.";
    case Status::PubsharesThreshPkMismatch:
        return "The provided key material is incorrect: the public shares do not match the threshold public key.";
    case Status::ThreshPkInfinity: return "The threshold public key must not be the point at infinity.";
    case Status::SignerCountRange: return "The number of signers must satisfy t <= u <= n.";
    case Status::PubsharesIdsLength: return "The pubshares and ids lists must have the same length.";
    case Status::IdOutOfRange:
        return "The id at index " + std::to_string(err.index) + " must satisfy 0 <= id <= n - 1.";
    case Status::DuplicateIds: return "The ids list contains duplicate elements.";
    case Status::TweaksIsXonlyLength: return "The tweaks and is_xonly lists must have the same length.";
    case Status::TweakOutOfRange: return "The tweak value is out of range.";
    case Status::TweakedInfinity:
        return "The tweaked threshold public key must not be the point at infinity.";
    case Status::SignerIdRange: return "The optional signer_id must be less than 128.";
    case Status::ExtraInTooLong: return "The extra_in input is too long.";
    case Status::SecnonceK1OutOfRange: return "The first half of secnonce is out of range.";
    case Status::SecnonceK2OutOfRange: return "The second half of secnonce is out of range.";
    case Status::SecshareOutOfRange: return "The secshare is out of range.";
    case Status::SignerIdMissing: return "The signer's id is missing from the ids list.";
    case Status::SignerPubshareMismatch:
        return "The signer's pubshare does not match its entry in the pubshares list.";
    case Status::AggothernonceMustBeOmitted: return "The aggothernonce must be omitted when u = 1.";
    case Status::AggothernonceRequired:
        return "The aggothernonce must be present and a 66-byte array when u > 1.";
    case Status::VerifyListsLength:
        return "The pubnonces, pubshares and ids lists must have the same length.";
    case Status::SignerIndexRange: return "The signer index must satisfy 0 <= i <= u - 1.";
    case Status::PsigsIdsLength: return "The psigs and ids lists must have the same length.";
    case Status::InvalidContribution:
        return std::string("InvalidContributionError(") +
               (err.blame == Blame::Signer ? std::to_string(err.index) : std::string("None")) +
               ", " + ContribName(err.contrib) + ")";
    case Status::Internal: return "BIP-445 internal error (negligible-probability event).";
    }
    return "";
}

// -- Participant info ----------------------------------------------------------

Error ValidateThresholdInfo(std::uint32_t t,
                            const PlainPk& thresh_pk,
                            const std::vector<std::optional<PlainPk>>& pubshares) {
    std::size_t const n = pubshares.size();
    if (!(1 <= t && t <= n)) return value_error(Status::ThresholdRange);
    if (n > kMaxParticipants) return value_error(Status::TooManyParticipants);

    // 1. thresh_pk must decode before any interpolation.
    Point thresh_point;
    if (!decode_point(thresh_pk.data(), thresh_point)) return value_error(Status::ThreshPkInvalid);

    // 2. Parse the present public shares.
    std::vector<std::uint32_t> present_ids;
    std::vector<Point> present_points;
    for (std::size_t i = 0; i < n; ++i) {
        if (!pubshares[i].has_value()) continue;
        Point p;
        if (!decode_point(pubshares[i]->data(), p)) return value_error(Status::PubshareInvalid, i);
        present_ids.push_back(static_cast<std::uint32_t>(i));
        present_points.push_back(p);
    }
    if (present_ids.size() < t) return value_error(Status::NotEnoughPubshares);

    // 3. Base set = the first t present shares.
    std::vector<std::uint32_t> const base_ids(present_ids.begin(), present_ids.begin() + t);
    std::vector<Point> const base_points(present_points.begin(), present_points.begin() + t);

    // 3.1 Every further share lies on the same polynomial.
    for (std::size_t j = t; j < present_ids.size(); ++j) {
        Point const at = derive_pubshare_at(base_ids, base_points,
                                            Scalar::from_uint64(present_ids[j]));
        if (!points_equal(at, present_points[j])) {
            return value_error(Status::PubsharesNotOnPolynomial);
        }
    }
    // 3.2 The derived threshold key matches thresh_pk.
    Point const Q = derive_thresh_point(base_ids, base_points);
    if (Q.is_infinity()) return value_error(Status::ThreshPkInfinity);
    if (Q.to_compressed() != thresh_pk) return value_error(Status::PubsharesThreshPkMismatch);
    return Error{};
}

// -- Tweaking ------------------------------------------------------------------

Error TweakCtxInit(const PlainPk& thresh_pk, TweakContext& out) {
    Point Q;
    if (!decode_point(thresh_pk.data(), Q)) return value_error(Status::ThreshPkInvalid);
    out.Q = Q;
    out.gacc = Scalar::one();
    out.tacc = Scalar::zero();
    return Error{};
}

Error ApplyTweak(TweakContext& ctx, const Bytes32& tweak, bool is_xonly) {
    bool const neg = is_xonly && !ctx.Q.has_even_y();
    Scalar twk;
    if (!Scalar::parse_bytes_strict(tweak.data(), twk)) return value_error(Status::TweakOutOfRange);
    Point const gQ = neg ? ctx.Q.negate() : ctx.Q;
    Point const Q_ = add_points(gQ, mul_public(Point::generator(), twk));
    if (Q_.is_infinity()) return value_error(Status::TweakedInfinity);
    ctx.Q = Q_;
    ctx.gacc = neg ? ctx.gacc.negate() : ctx.gacc;
    ctx.tacc = twk + (neg ? ctx.tacc.negate() : ctx.tacc);
    return Error{};
}

XonlyPk GetXonlyPk(const TweakContext& ctx) {
    return ctx.Q.x_only_bytes();
}

PlainPk GetPlainPk(const TweakContext& ctx) {
    return ctx.Q.to_compressed();
}

Error ThreshPubkeyAndTweak(const PlainPk& thresh_pk,
                           const std::vector<Bytes32>& tweaks,
                           const std::vector<bool>& is_xonly,
                           TweakContext& out) {
    if (tweaks.size() != is_xonly.size()) return value_error(Status::TweaksIsXonlyLength);
    TweakContext ctx;
    Error err = TweakCtxInit(thresh_pk, ctx);
    if (!err.ok()) return err;
    for (std::size_t i = 0; i < tweaks.size(); ++i) {
        err = ApplyTweak(ctx, tweaks[i], is_xonly[i]);
        if (!err.ok()) return err;
    }
    out = ctx;
    return Error{};
}

// -- Nonce generation -----------------------------------------------------------

Error NonceGen(const Bytes32& rand,
               const Bytes32* secshare,
               const std::uint32_t* signer_id,
               const PlainPk* pubshare,
               const XonlyPk* thresh_pk_xonly,
               const std::vector<std::uint8_t>* msg,
               const std::vector<std::uint8_t>* extra_in,
               SecNonce& secnonce_out,
               PubNonce& pubnonce_out) {
    secnonce_out.fill(0);
    pubnonce_out.fill(0);
    if (signer_id != nullptr && *signer_id >= kMaxParticipants) {
        return value_error(Status::SignerIdRange);
    }
    // The spec prefixes extra_in with len(extra_in).to_bytes(4, 'big'), which
    // rejects a length >= 2^32; reject it here before any hashing instead of
    // truncating the 4-byte length prefix.
    if (extra_in != nullptr &&
        static_cast<std::uint64_t>(extra_in->size()) > std::uint64_t{0xFFFFFFFFu}) {
        return value_error(Status::ExtraInTooLong);
    }
    SecretState sec;
    // rand_ = secshare XOR hash_aux(rand), or rand when secshare is absent.
    // buf_a holds rand_ (secret either way: it is the nonce seed).
    if (secshare != nullptr) {
        sec.buf_b = detail::cached_tagged_hash(aux_midstate(), rand.data(), rand.size());
        for (std::size_t i = 0; i < 32; ++i) {
            sec.buf_a[i] = static_cast<std::uint8_t>((*secshare)[i] ^ sec.buf_b[i]);
        }
    } else {
        sec.buf_a = rand;
    }
    std::uint8_t id_buf[4] = {0, 0, 0, 0};
    std::uint8_t const id_len = signer_id != nullptr ? 4 : 0;
    if (signer_id != nullptr) put_be32(id_buf, *signer_id);
    std::uint8_t const pk_len = pubshare != nullptr ? 33 : 0;
    std::uint8_t const xo_len = thresh_pk_xonly != nullptr ? 32 : 0;
    std::uint8_t len8[8];
    std::uint8_t len4[4];
    std::size_t const extra_len = extra_in != nullptr ? extra_in->size() : 0;
    put_be32(len4, static_cast<std::uint32_t>(extra_len));

    for (std::uint8_t i = 0; i < 2; ++i) {
        sec.h = nonce_midstate();
        sec.h.update(sec.buf_a.data(), 32);
        sec.h.update(&id_len, 1);
        if (id_len != 0) sec.h.update(id_buf, 4);
        sec.h.update(&pk_len, 1);
        if (pubshare != nullptr) sec.h.update(pubshare->data(), 33);
        sec.h.update(&xo_len, 1);
        if (thresh_pk_xonly != nullptr) sec.h.update(thresh_pk_xonly->data(), 32);
        if (msg == nullptr) {
            std::uint8_t const zero = 0x00;
            sec.h.update(&zero, 1);
        } else {
            std::uint8_t const one = 0x01;
            sec.h.update(&one, 1);
            put_be64(len8, static_cast<std::uint64_t>(msg->size()));
            sec.h.update(len8, 8);
            if (!msg->empty()) sec.h.update(msg->data(), msg->size());
        }
        sec.h.update(len4, 4);
        if (extra_len != 0) sec.h.update(extra_in->data(), extra_len);
        sec.h.update(&i, 1);
        sec.buf_c = sec.h.finalize();
        (i == 0 ? sec.k1 : sec.k2) = Scalar::from_bytes(sec.buf_c);
    }
    // k1 == 0 or k2 == 0: negligible probability.
    if (ct::scalar_is_zero(sec.k1) != 0 || ct::scalar_is_zero(sec.k2) != 0) {
        return value_error(Status::Internal);
    }
    Point const R1 = ct::generator_mul(sec.k1);
    Point const R2 = ct::generator_mul(sec.k2);
    if (R1.is_infinity() || R2.is_infinity()) return value_error(Status::Internal);
    auto const r1 = R1.to_compressed();
    auto const r2 = R2.to_compressed();
    std::memcpy(pubnonce_out.data(), r1.data(), 33);
    std::memcpy(pubnonce_out.data() + 33, r2.data(), 33);
    sec.buf_a = sec.k1.to_bytes();
    sec.buf_b = sec.k2.to_bytes();
    std::memcpy(secnonce_out.data(), sec.buf_a.data(), 32);
    std::memcpy(secnonce_out.data() + 32, sec.buf_b.data(), 32);
    return Error{};
}

Error NonceAgg(const std::vector<PubNonce>& pubnonces, AggNonce& aggnonce_out) {
    aggnonce_out.fill(0);
    AggNonce out{};
    for (std::size_t j = 0; j < 2; ++j) {
        Point R_j = Point::infinity();
        for (std::size_t idx = 0; idx < pubnonces.size(); ++idx) {
            Point R_ij;
            if (!decode_point(pubnonces[idx].data() + j * 33, R_ij)) {
                return contribution_error(Blame::Signer, idx, Contrib::Pubnonce);
            }
            R_j = add_points(R_j, R_ij);
        }
        encode_point_ext(R_j, out.data() + j * 33);
    }
    aggnonce_out = out;
    return Error{};
}

// -- Session ----------------------------------------------------------------------

Error ValidateSessionParams(std::uint32_t n, std::uint32_t t,
                            const std::vector<std::uint32_t>& ids,
                            const std::vector<PlainPk>* pubshares,
                            const PlainPk& thresh_pk) {
    if (!(1 <= t && t <= n)) return value_error(Status::ThresholdRange);
    if (n > kMaxParticipants) return value_error(Status::TooManyParticipants);
    if (!(t <= ids.size() && ids.size() <= n)) return value_error(Status::SignerCountRange);
    if (pubshares != nullptr && pubshares->size() != ids.size()) {
        return value_error(Status::PubsharesIdsLength);
    }
    std::vector<Point> points;
    for (std::size_t idx = 0; idx < ids.size(); ++idx) {
        if (!(ids[idx] <= n - 1)) return value_error(Status::IdOutOfRange, idx);
        if (pubshares != nullptr) {
            Point p;
            if (!decode_point((*pubshares)[idx].data(), p)) {
                return value_error(Status::PubshareInvalid, idx);
            }
            points.push_back(p);
        }
    }
    if (has_duplicates(ids)) return value_error(Status::DuplicateIds);
    if (pubshares != nullptr) {
        Point const Q = derive_thresh_point(ids, points);
        if (Q.is_infinity()) return value_error(Status::ThreshPkInfinity);
        if (Q.to_compressed() != thresh_pk) return value_error(Status::PubsharesThreshPkMismatch);
    }
    return Error{};
}

Error GetSessionValues(const SessionContext& session, SessionValues& out) {
    Error err = ValidateSessionParams(session.n, session.t, session.ids,
                                      session.pubshares ? &*session.pubshares : nullptr,
                                      session.thresh_pk);
    if (!err.ok()) return err;
    TweakContext tw;
    err = ThreshPubkeyAndTweak(session.thresh_pk, session.tweaks, session.is_xonly, tw);
    if (!err.ok()) return err;

    XonlyPk const qx = tw.Q.x_only_bytes();
    std::vector<std::uint8_t> const ser_ids = serialize_ids(session.ids);
    std::uint8_t u_be[4];
    put_be32(u_be, static_cast<std::uint32_t>(session.ids.size()));
    SHA256 h = noncecoef_midstate();
    h.update(u_be, 4);
    if (!ser_ids.empty()) h.update(ser_ids.data(), ser_ids.size());
    h.update(session.aggnonce.data(), session.aggnonce.size());
    h.update(qx.data(), qx.size());
    if (!session.msg.empty()) h.update(session.msg.data(), session.msg.size());
    Scalar const b = Scalar::from_bytes(h.finalize());

    Point R1;
    Point R2;
    if (!decode_point_ext(session.aggnonce.data(), R1) ||
        !decode_point_ext(session.aggnonce.data() + 33, R2)) {
        return contribution_error(Blame::Coordinator, 0, Contrib::Aggnonce);
    }
    Point const R_ = add_points(R1, mul_public(R2, b));
    Point const R = R_.is_infinity() ? Point::generator() : R_;
    Scalar const e = challenge(R.x_only_bytes(), qx, session.msg);

    out.Q = tw.Q;
    out.gacc = tw.gacc;
    out.tacc = tw.tacc;
    out.b = b;
    out.R = R;
    out.e = e;
    return Error{};
}

// -- Signing ----------------------------------------------------------------------

Error Sign(SecNonce& secnonce,
           const Bytes32& secshare,
           std::uint32_t signer_id,
           const SessionContext& session,
           PartialSig& psig_out) {
    psig_out.fill(0);
    SecretState sec;
    // Take the secnonce into the erasing holder and zero the caller's copy
    // immediately: single use on EVERY return path.
    sec.secnonce = secnonce;
    detail::secure_erase(secnonce.data(), secnonce.size());

    SessionValues sv;
    Error err = GetSessionValues(session, sv);
    if (!err.ok()) return err;

    if (!Scalar::parse_bytes_strict_nonzero(sec.secnonce.data(), sec.k1n)) {
        return value_error(Status::SecnonceK1OutOfRange);
    }
    if (!Scalar::parse_bytes_strict_nonzero(sec.secnonce.data() + 32, sec.k2n)) {
        return value_error(Status::SecnonceK2OutOfRange);
    }
    // R is public: the mask is public; the conditional negation of the secret
    // nonces is branch-free.
    std::uint64_t const r_odd = mask_of(!sv.R.has_even_y());
    sec.k1 = ct::scalar_cneg(sec.k1n, r_odd);
    sec.k2 = ct::scalar_cneg(sec.k2n, r_odd);

    if (!Scalar::parse_bytes_strict_nonzero(secshare.data(), sec.d0)) {
        return value_error(Status::SecshareOutOfRange);
    }
    Point const P = ct::generator_mul(sec.d0);
    if (P.is_infinity()) return value_error(Status::Internal);
    PlainPk const signer_pubshare = P.to_compressed();  // public share

    SignerLookup const me = find_signer(session.ids, signer_id);
    if (!me.found) return value_error(Status::SignerIdMissing);
    if (session.pubshares && (*session.pubshares)[me.index] != signer_pubshare) {
        return value_error(Status::SignerPubshareMismatch);
    }

    Scalar const a = derive_interpolating_value(session.ids, signer_id);
    Scalar const g = sv.Q.has_even_y() ? Scalar::one() : minus_one();
    // d = g * gacc * d_ ; g * gacc is public (+-1).
    sec.d = ct::scalar_mul(g * sv.gacc, sec.d0);
    // s = k1 + b*k2 + e*a*d
    sec.bk2 = ct::scalar_mul(sv.b, sec.k2);
    sec.ead = ct::scalar_mul(sv.e * a, sec.d);
    sec.s = ct::scalar_add(ct::scalar_add(sec.k1, sec.bk2), sec.ead);
    PartialSig psig{};
    sec.buf_a = sec.s.to_bytes();
    std::memcpy(psig.data(), sec.buf_a.data(), 32);

    // Public nonce of this secnonce, for the spec's self-verification.
    Point const R1p = ct::generator_mul(sec.k1n);
    Point const R2p = ct::generator_mul(sec.k2n);
    if (R1p.is_infinity() || R2p.is_infinity()) return value_error(Status::Internal);
    PubNonce pubnonce{};
    auto const c1 = R1p.to_compressed();
    auto const c2 = R2p.to_compressed();
    std::memcpy(pubnonce.data(), c1.data(), 33);
    std::memcpy(pubnonce.data() + 33, c2.data(), 33);
    if (!verify_with_values(psig, signer_id, pubnonce.data(), signer_pubshare.data(),
                            session.ids, sv)) {
        return value_error(Status::Internal);
    }
    psig_out = psig;
    return Error{};
}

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
                        PartialSig& psig_out) {
    pubnonce_out.fill(0);
    psig_out.fill(0);
    Error err = ValidateSessionParams(n, t, ids, pubshares, thresh_pk);
    if (!err.ok()) return err;
    if (ids.size() == 1 && aggothernonce != nullptr) {
        return value_error(Status::AggothernonceMustBeOmitted);
    }
    if (ids.size() > 1 && aggothernonce == nullptr) {
        return value_error(Status::AggothernonceRequired);
    }
    TweakContext tw;
    err = ThreshPubkeyAndTweak(thresh_pk, tweaks, is_xonly, tw);
    if (!err.ok()) return err;
    XonlyPk const qx = tw.Q.x_only_bytes();

    SecretState sec;
    if (!Scalar::parse_bytes_strict_nonzero(secshare.data(), sec.d0)) {
        return value_error(Status::SecshareOutOfRange);
    }
    Scalar const g = tw.Q.has_even_y() ? Scalar::one() : minus_one();
    // Hash the possibly negated share so the nonce binds to g * gacc.
    sec.d = ct::scalar_mul(g * tw.gacc, sec.d0);
    sec.buf_a = sec.d.to_bytes();  // masked_secshare
    if (aux_rand != nullptr) {
        sec.buf_b = detail::cached_tagged_hash(aux_midstate(), aux_rand->data(), aux_rand->size());
        for (std::size_t i = 0; i < 32; ++i) {
            sec.buf_a[i] = static_cast<std::uint8_t>(sec.buf_a[i] ^ sec.buf_b[i]);
        }
    }

    std::uint8_t id_be[4];
    put_be32(id_be, signer_id);
    std::uint8_t u_be[4];
    put_be32(u_be, static_cast<std::uint32_t>(ids.size()));
    std::vector<std::uint8_t> const ser_ids = serialize_ids(ids);
    std::uint8_t const aon_len = aggothernonce != nullptr ? 66 : 0;
    std::uint8_t msg_len8[8];
    put_be64(msg_len8, static_cast<std::uint64_t>(msg.size()));
    for (std::uint8_t i = 0; i < 2; ++i) {
        sec.h = det_nonce_midstate();
        sec.h.update(sec.buf_a.data(), 32);
        sec.h.update(id_be, 4);
        sec.h.update(u_be, 4);
        if (!ser_ids.empty()) sec.h.update(ser_ids.data(), ser_ids.size());
        sec.h.update(&aon_len, 1);
        if (aggothernonce != nullptr) sec.h.update(aggothernonce->data(), 66);
        sec.h.update(qx.data(), 32);
        sec.h.update(msg_len8, 8);
        if (!msg.empty()) sec.h.update(msg.data(), msg.size());
        sec.h.update(&i, 1);
        sec.buf_c = sec.h.finalize();
        (i == 0 ? sec.k1 : sec.k2) = Scalar::from_bytes(sec.buf_c);
    }
    if (ct::scalar_is_zero(sec.k1) != 0 || ct::scalar_is_zero(sec.k2) != 0) {
        return value_error(Status::Internal);
    }
    Point const R1 = ct::generator_mul(sec.k1);
    Point const R2 = ct::generator_mul(sec.k2);
    if (R1.is_infinity() || R2.is_infinity()) return value_error(Status::Internal);
    PubNonce pubnonce{};
    auto const c1 = R1.to_compressed();
    auto const c2 = R2.to_compressed();
    std::memcpy(pubnonce.data(), c1.data(), 33);
    std::memcpy(pubnonce.data() + 33, c2.data(), 33);
    sec.buf_b = sec.k1.to_bytes();
    sec.buf_c = sec.k2.to_bytes();
    std::memcpy(sec.secnonce.data(), sec.buf_b.data(), 32);
    std::memcpy(sec.secnonce.data() + 32, sec.buf_c.data(), 32);

    SessionContext session;
    session.n = n;
    session.t = t;
    session.ids = ids;
    if (pubshares != nullptr) session.pubshares = *pubshares;
    session.thresh_pk = thresh_pk;
    session.tweaks = tweaks;
    session.is_xonly = is_xonly;
    session.msg = msg;
    if (aggothernonce == nullptr) {
        session.aggnonce = pubnonce;
    } else {
        std::vector<PubNonce> pair(2);
        pair[0] = pubnonce;
        pair[1] = *aggothernonce;
        if (!NonceAgg(pair, session.aggnonce).ok()) {
            // Our own pubnonce is always valid: the fault is the aggothernonce.
            return contribution_error(Blame::Coordinator, 0, Contrib::Aggothernonce);
        }
    }
    PartialSig psig{};
    err = Sign(sec.secnonce, secshare, signer_id, session, psig);
    if (!err.ok()) return err;
    pubnonce_out = pubnonce;
    psig_out = psig;
    return Error{};
}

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
                       bool& valid_out) {
    valid_out = false;
    if (pubnonces.size() != ids.size() || pubshares.size() != ids.size()) {
        return value_error(Status::VerifyListsLength);
    }
    if (!(i < ids.size())) return value_error(Status::SignerIndexRange);
    if (tweaks.size() != is_xonly.size()) return value_error(Status::TweaksIsXonlyLength);
    Error err = ValidateSessionParams(n, t, ids, &pubshares, thresh_pk);
    if (!err.ok()) return err;
    SessionContext session;
    err = NonceAgg(pubnonces, session.aggnonce);
    if (!err.ok()) return err;
    session.n = n;
    session.t = t;
    session.ids = ids;
    session.pubshares = pubshares;
    session.thresh_pk = thresh_pk;
    session.tweaks = tweaks;
    session.is_xonly = is_xonly;
    session.msg = msg;
    SessionValues sv;
    err = GetSessionValues(session, sv);
    if (!err.ok()) return err;
    valid_out = verify_with_values(psig, ids[i], pubnonces[i].data(), pubshares[i].data(),
                                   ids, sv);
    return Error{};
}

Error PartialSigAgg(const std::vector<PartialSig>& psigs,
                    const SessionContext& session,
                    Signature& sig_out) {
    sig_out.fill(0);
    SessionValues sv;
    Error err = GetSessionValues(session, sv);
    if (!err.ok()) return err;
    if (psigs.size() != session.ids.size()) return value_error(Status::PsigsIdsLength);
    Scalar s = Scalar::zero();
    for (std::size_t idx = 0; idx < psigs.size(); ++idx) {
        Scalar s_i;
        if (!Scalar::parse_bytes_strict(psigs[idx].data(), s_i)) {
            return contribution_error(Blame::Signer, idx, Contrib::Psig);
        }
        s = s + s_i;
    }
    Scalar const g = sv.Q.has_even_y() ? Scalar::one() : minus_one();
    s = s + sv.e * g * sv.tacc;
    XonlyPk const rx = sv.R.x_only_bytes();
    auto const sb = s.to_bytes();
    std::memcpy(sig_out.data(), rx.data(), 32);
    std::memcpy(sig_out.data() + 32, sb.data(), 32);
    return Error{};
}

} // namespace bip445
} // namespace secp256k1
