// ============================================================================
// ChillDKG: Distributed Key Generation for FROST -- Implementation
// ============================================================================
// DRAFT spec, Version 0.3.0-dev, reference chilldkg_ref/ (chilldkg.py,
// encpedpop.py, simplpedpop.py, vss.py, util.py) at upstream commit
// 6d02583c7c251125f88552915b70380816a6e6e6 of BlockstreamResearch/bip-frost-dkg.
// Byte-exact against every vector file of that commit
// (audit/test_chilldkg_vectors.cpp). Every function follows the reference
// statement by statement so the first failing check is the one the reference
// reports, with the reference's culprit.
//
// Reused primitives (not duplicated):
//   * tagged hashes: detail::make_tag_midstate / cached_tagged_hash and the
//     TapTweak midstate (tagged_hash.hpp);
//   * ECDH: ecdh_compute (CT, SHA-256 of the compressed shared point -- the
//     libsecp256k1 default hash the reference's ecdh_libsecp256k1 uses);
//   * BIP340 with the standard tags over variable-length messages (CertEq and
//     recovery acknowledgments): ct::schnorr_keypair_create + ct::schnorr_sign
//     (msg, msglen) to sign, schnorr_verify(pubkey_x, msg, msglen) to verify;
//   * the BIP-445 output types (bip445::PlainPk / Bytes32).
// Implemented here because no existing primitive provides it:
//   * the proof of possession is BIP340 with tag PREFIX "BIP DKG/pop message"
//     (tags "<prefix>/aux", "/nonce", "/challenge"); ct::schnorr_sign
//     hard-wires the BIP0340/* midstates, so SignPop() below is the same CT
//     construction over these three midstates, and VerifyPop() the matching
//     variable-time verification;
//   * strict compressed point decoding (with / without the 33-zero-byte
//     infinity encoding): the equivalent helpers in bip445.cpp are file-local.
//
// Secret handling: every secret copy lives in a holder whose destructor
// securely erases it (SecretScalars / SecretBytes / OpaqueState), so erasure
// happens on every return path. Secret arithmetic uses the ct:: layer only.
// ============================================================================

#include "secp256k1/chilldkg.hpp"
#include "secp256k1/ct/ops.hpp"
#include "secp256k1/ct/point.hpp"
#include "secp256k1/ct/scalar.hpp"
#include "secp256k1/ct/sign.hpp"
#include "secp256k1/detail/secure_erase.hpp"
#include "secp256k1/ecdh.hpp"
#include "secp256k1/field.hpp"
#include "secp256k1/schnorr.hpp"
#include "secp256k1/sha256.hpp"
#include "secp256k1/tagged_hash.hpp"

#include <cstring>
#include <utility>

namespace secp256k1 {
namespace chilldkg {

using detail::secure_erase;
using fast::FieldElement;
using fast::Point;
using fast::Scalar;

namespace {

// -- Reference message strings ---------------------------------------------------
constexpr const char* kMsgHostNoMatch = "Host secret key does not match any host public key";
constexpr const char* kMsgHostNotStep1 =
    "Host secret key does not match the one used in participant_step1";
constexpr const char* kMsgHostNoMatchRecovery =
    "Host secret key does not match any host public key in the recovery data";
constexpr const char* kMsgInvalidVssCommitment = "invalid VSS commitment";
constexpr const char* kMsgInvalidEncShare = "invalid encrypted secret share";
constexpr const char* kMsgInvalidEncShares = "invalid encrypted secret shares";
constexpr const char* kMsgInvalidComToSecret = "invalid commitment to secret";
constexpr const char* kMsgInvalidSumNonconst = "invalid sum commitment to non-constant term";
constexpr const char* kMsgWrongPubnonce = "Coordinator replied with wrong pubnonce";
constexpr const char* kMsgInvalidPubnonce = "invalid public nonce";
constexpr const char* kMsgUnexpectedFirstGe =
    "Coordinator sent unexpected first group element for local participant id";
constexpr const char* kMsgInvalidCommitment = "Participant sent invalid commitment";
constexpr const char* kMsgInvalidPop = "Participant sent invalid proof-of-knowledge";
constexpr const char* kMsgInvalidSecshare =
    "Received invalid secshare; consider using participant_investigate() to determine a faulty party";
constexpr const char* kMsgCertInvalidSigCoord =
    "Coordinator has provided a certificate with an invalid signature";
constexpr const char* kMsgCertInfPubshareCoord =
    "Coordinator has provided a certificate with an infinite pubshare";
constexpr const char* kMsgCertInvalidSigPart =
    "Participant has provided an invalid signature for the certificate";
constexpr const char* kMsgInfiniteSumPart =
    "Participant has signed despite an infinite sum of commitments to secrets";
constexpr const char* kMsgInfPubsharePart =
    "Participant has signed the certificate despite an infinite pubshare";
constexpr const char* kMsgInvalidEncPartial = "invalid encrypted partial secshare";
constexpr const char* kMsgInvalidPartialPubshare = "invalid partial pubshare";
constexpr const char* kMsgSumPartialPubshares = "Sum of partial pubshares not equal to pubshare";
constexpr const char* kMsgSumEncPartial =
    "Sum of encrypted partial secshares not equal to encrypted secshare";
constexpr const char* kMsgInvalidPartialSecshare = "Participant sent invalid partial secshare";
constexpr const char* kMsgFiddledSelf = "Coordinator fiddled with the share from me to myself";
constexpr const char* kMsgAllConsistent =
    "participant_investigate() was called, but all inputs are consistent.";
constexpr const char* kMsgRdDeserialize = "Failed to deserialize recovery data";
constexpr const char* kMsgRdParams = "Invalid session parameters in recovery data";
constexpr const char* kMsgRdCert = "Invalid certificate in recovery data";
constexpr const char* kMsgRdInfiniteSum = "Infinite sum of commitments to secrets in recovery data";
constexpr const char* kMsgRdInfPubshare = "Infinite pubshare in recovery data";
constexpr const char* kMsgRdMismatch = "Recovery data does not match the provided session parameters";
constexpr const char* kMsgInvalidState = "ChillDKG state is invalid or was already used";
constexpr const char* kMsgInternal = "ChillDKG internal error (negligible-probability event)";

// -- Opaque state magics (implementation-defined, versioned) ---------------------
constexpr std::uint8_t kMagicState1[4] = {'C', 'D', 'S', '1'};
constexpr std::uint8_t kMagicState2[4] = {'C', 'D', 'S', '2'};
constexpr std::uint8_t kMagicCoord[4] = {'C', 'D', 'S', 'C'};
constexpr std::uint8_t kMagicInv[4] = {'C', 'D', 'S', 'I'};

// -- Tagged-hash midstates ("BIP DKG/" + tag), function-local statics ------------
const SHA256& ms_params_hash() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/params_hash");
    return ms;
}
const SHA256& ms_encpedpop_seed() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/encpedpop seed");
    return ms;
}
const SHA256& ms_simplpedpop_aux() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/simplpedpop aux");
    return ms;
}
const SHA256& ms_encpedpop_secnonce() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/encpedpop secnonce");
    return ms;
}
const SHA256& ms_vss_coeffs() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/vss coeffs");
    return ms;
}
const SHA256& ms_encpedpop_ecdh() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/encpedpop ecdh");
    return ms;
}
const SHA256& ms_self_pad() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/encaps_multi self_pad");
    return ms;
}
// BIP340 with tag_prefix = "BIP DKG/pop message" (secp256k1lab bip340).
const SHA256& ms_pop_aux() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/pop message/aux");
    return ms;
}
const SHA256& ms_pop_nonce() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/pop message/nonce");
    return ms;
}
const SHA256& ms_pop_challenge() {
    static const SHA256 ms = detail::make_tag_midstate("BIP DKG/pop message/challenge");
    return ms;
}

// 33-byte, zero-padded message prefixes ("Domain separation as described in
// BIP 340"). These are message bytes, not tagged-hash tags.
constexpr const char kCertEqPrefix[] = "BIP DKG/certeq message";
constexpr const char kRecoveryAckPrefix[] = "BIP DKG/recovery acknowledgment";

// -- Small helpers ------------------------------------------------------------------

Error make_err(Status s, const char* msg = "", std::uint32_t id = 0, std::uint32_t id2 = 0) {
    Error e;
    e.status = s;
    e.message = msg;
    e.participant_id = id;
    e.participant_id2 = id2;
    return e;
}

void put_be32(std::uint8_t* out, std::uint32_t v) {
    out[0] = static_cast<std::uint8_t>(v >> 24);
    out[1] = static_cast<std::uint8_t>(v >> 16);
    out[2] = static_cast<std::uint8_t>(v >> 8);
    out[3] = static_cast<std::uint8_t>(v);
}

std::uint32_t get_be32(const std::uint8_t* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}

void append(Bytes& out, const std::uint8_t* p, std::size_t n) {
    if (n != 0) out.insert(out.end(), p, p + n);
}

void append_be32(Bytes& out, std::uint32_t v) {
    std::uint8_t b[4];
    put_be32(b, v);
    append(out, b, 4);
}

bool all_zero(const std::uint8_t* p, std::size_t n) {
    std::uint8_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) acc = static_cast<std::uint8_t>(acc | p[i]);
    return acc == 0;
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
    if (y_odd != (p33[0] == 0x03)) y = FieldElement::zero() - y;
    out = Point::from_affine(x, y);
    return !out.is_infinity();
}

// GE.from_bytes_compressed_with_infinity: 33 zero bytes is infinity.
bool decode_point_ext(const std::uint8_t* p33, Point& out) {
    if (all_zero(p33, 33)) {
        out = Point::infinity();
        return true;
    }
    return decode_point(p33, out);
}

// to_bytes_compressed_with_infinity.
void encode_ext(const Point& p, std::uint8_t* out33) {
    if (p.is_infinity()) {
        std::memset(out33, 0, 33);
        return;
    }
    auto const c = p.to_compressed();
    std::memcpy(out33, c.data(), 33);
}

void append_ext(Bytes& out, const Point& p) {
    std::uint8_t b[33];
    encode_ext(p, b);
    append(out, b, 33);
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
    std::uint8_t ea[33];
    std::uint8_t eb[33];
    encode_ext(a, ea);
    encode_ext(b, eb);
    return std::memcmp(ea, eb, 33) == 0;
}

// secret * G compared against a public point (VSSCommitment.verify_secshare).
// CT in the secret except for the zero test: a zero share is a
// negligible-probability event and is mapped to infinity explicitly.
bool secret_matches_point(const Scalar& secret, const Point& expected) {
    if (ct::scalar_is_zero(secret) != 0) return expected.is_infinity();
    if (expected.is_infinity()) return false;
    Point const actual = ct::generator_mul(secret);
    return points_equal(actual, expected);
}

// Holders whose destructors erase secrets on every return path.
struct SecretScalars {
    std::vector<Scalar> v;
    SecretScalars() = default;
    SecretScalars(const SecretScalars&) = delete;
    SecretScalars& operator=(const SecretScalars&) = delete;
    ~SecretScalars() {
        if (!v.empty()) secure_erase(v.data(), v.size() * sizeof(Scalar));
    }
};

struct SecretWork {
    Scalar d{};          // host secret key
    Scalar a{};          // scratch secret scalar
    Scalar b{};          // scratch secret scalar
    Scalar c{};          // scratch secret scalar
    Scalar secnonce{};   // encryption nonce
    std::array<std::uint8_t, 32> buf_a{};
    std::array<std::uint8_t, 32> buf_b{};
    std::array<std::uint8_t, 32> buf_c{};
    std::array<std::uint8_t, 32> buf_d{};
    SHA256 h{};
    SecretWork() = default;
    SecretWork(const SecretWork&) = delete;
    SecretWork& operator=(const SecretWork&) = delete;
    ~SecretWork() {
        secure_erase(&d, sizeof(d));
        secure_erase(&a, sizeof(a));
        secure_erase(&b, sizeof(b));
        secure_erase(&c, sizeof(c));
        secure_erase(&secnonce, sizeof(secnonce));
        secure_erase(buf_a.data(), buf_a.size());
        secure_erase(buf_b.data(), buf_b.size());
        secure_erase(buf_c.data(), buf_c.size());
        secure_erase(buf_d.data(), buf_d.size());
        secure_erase(&h, sizeof(h));
    }
};

// Take ownership of a state blob: the caller's copy is emptied immediately,
// the returned holder erases the bytes when it goes out of scope.
OpaqueState take(OpaqueState& st) {
    OpaqueState out;
    out.bytes = std::move(st.bytes);
    st.bytes.clear();
    st.bytes.shrink_to_fit();
    return out;
}

// -- Host keys ----------------------------------------------------------------------

// pubkey_gen_plain: d in [1, n-1] (strict), P = d*G (CT), compressed.
Error host_key(const HostSeckey& hostseckey, Scalar& d_out, HostPubkey& pk_out) {
    if (!Scalar::parse_bytes_strict_nonzero(hostseckey.data(), d_out)) {
        return make_err(Status::HostSeckeyError);
    }
    Point const P = ct::generator_mul(d_out);
    if (P.is_infinity()) return make_err(Status::Internal, kMsgInternal);
    pk_out = P.to_compressed();
    return Error{};
}

struct IdLookup {
    std::uint32_t id;
    bool found;
};

IdLookup find_id(const std::vector<HostPubkey>& hostpubkeys, const HostPubkey& pk) {
    for (std::size_t i = 0; i < hostpubkeys.size(); ++i) {
        if (hostpubkeys[i] == pk) return IdLookup{static_cast<std::uint32_t>(i), true};
    }
    return IdLookup{0, false};
}

// params_validate. The bound check runs on size_t before any narrowing.
Error params_validate(const SessionParams& params) {
    std::size_t const n = params.hostpubkeys.size();
    if (!(1 <= params.t && params.t <= n && n <= kMaxParticipants)) {
        return make_err(Status::ThresholdOrCount);
    }
    for (std::size_t i = 0; i < n; ++i) {
        Point p;
        if (!decode_point(params.hostpubkeys[i].data(), p)) {
            return make_err(Status::InvalidHostPubkey, "", static_cast<std::uint32_t>(i));
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (params.hostpubkeys[j] == params.hostpubkeys[i]) {
                return make_err(Status::DuplicateHostPubkey, "", static_cast<std::uint32_t>(j),
                                static_cast<std::uint32_t>(i));
            }
        }
    }
    return Error{};
}

// serialize_enc_context(t, enckeys) = be32(t) || enckeys.
Bytes enc_context(std::uint32_t t, const std::vector<HostPubkey>& hostpubkeys) {
    Bytes ctx;
    ctx.reserve(4 + 33 * hostpubkeys.size());
    append_be32(ctx, t);
    for (const auto& pk : hostpubkeys) append(ctx, pk.data(), 33);
    return ctx;
}

// -- VSS commitments (public, VT) -------------------------------------------------------

// VSSCommitment.pubshare(i) = sum_j (i+1)^j * ges[j].
Point pubshare_of(const std::vector<Point>& ges, std::uint32_t i) {
    Scalar const x = Scalar::from_uint64(static_cast<std::uint64_t>(i) + 1U);
    Scalar pw = Scalar::one();
    Point acc = Point::infinity();
    for (const auto& g : ges) {
        acc = add_points(acc, mul_public(g, pw));
        pw = pw * x;
    }
    return acc;
}

// invalid_taproot_commit: tweak = int(TapTweak(xonly(com[0]))) (checked < n),
// tweaked = com + [tweak*G, inf, ...]. False only if com[0] is infinity (the
// tweak is undefined; every caller rules this out first) or the tweak hash is
// >= n (negligible; the reference raises).
bool invalid_taproot_commit(const std::vector<Point>& coms, Scalar& tweak, Point& pubtweak,
                            std::vector<Point>& tweaked) {
    if (coms.empty() || coms[0].is_infinity()) return false;
    auto const x = coms[0].x_only_bytes();
    auto const h = detail::cached_tagged_hash(detail::g_taptweak_midstate, x.data(), x.size());
    if (!Scalar::parse_bytes_strict(h.data(), tweak)) return false;
    pubtweak = mul_public(Point::generator(), tweak);
    tweaked = coms;
    tweaked[0] = add_points(coms[0], pubtweak);
    return true;
}

enum class InfoResult : std::uint8_t { Ok, InfinitePubshare, Internal };

// threshold_info_from_sum_coms(sum_coms, n). Caller guarantees sum_coms[0]
// is not infinity.
InfoResult threshold_info_from_sum_coms(const std::vector<Point>& sum_coms, std::size_t n,
                                        ThresholdInfo& info, Scalar& tweak,
                                        std::uint32_t& infinite_id) {
    Point pubtweak;
    std::vector<Point> tweaked;
    if (!invalid_taproot_commit(sum_coms, tweak, pubtweak, tweaked)) return InfoResult::Internal;
    ThresholdInfo out;
    out.t = static_cast<std::uint32_t>(sum_coms.size());
    std::vector<Point> pubshares(n);
    for (std::size_t i = 0; i < n; ++i) pubshares[i] = pubshare_of(tweaked, static_cast<std::uint32_t>(i));
    for (std::size_t i = 0; i < n; ++i) {
        if (pubshares[i].is_infinity()) {
            infinite_id = static_cast<std::uint32_t>(i);
            return InfoResult::InfinitePubshare;
        }
    }
    if (tweaked[0].is_infinity()) return InfoResult::Internal;  // negligible
    out.thresh_pk = tweaked[0].to_compressed();
    out.pubshares.resize(n);
    for (std::size_t i = 0; i < n; ++i) out.pubshares[i] = pubshares[i].to_compressed();
    info = std::move(out);
    return InfoResult::Ok;
}

// -- BIP340 signatures --------------------------------------------------------------------

// BIP340 Sign with tag prefix "BIP DKG/pop message" (constant time in d0 and
// the nonce; the same construction as ct::schnorr_sign over different
// midstates). False only on a negligible-probability event.
bool sign_pop(const Scalar& d0, const std::uint8_t* msg, std::size_t msg_len,
              const Bytes32& aux_rand, Signature& sig_out) {
    SecretWork w;
    Point const P = ct::generator_mul(d0);
    if (P.is_infinity()) return false;
    auto const px_par = P.x_bytes_and_parity();
    auto const& px = px_par.first;
    w.a = ct::scalar_cneg(d0, ct::bool_to_mask(px_par.second));  // d
    w.buf_a = detail::cached_tagged_hash(ms_pop_aux(), aux_rand.data(), aux_rand.size());
    w.buf_b = w.a.to_bytes();
    for (std::size_t i = 0; i < 32; ++i) w.buf_c[i] = static_cast<std::uint8_t>(w.buf_b[i] ^ w.buf_a[i]);
    w.h = ms_pop_nonce();
    w.h.update(w.buf_c.data(), 32);
    w.h.update(px.data(), 32);
    if (msg_len != 0) w.h.update(msg, msg_len);
    w.buf_d = w.h.finalize();
    w.b = Scalar::from_bytes(w.buf_d);  // k0 = int(hash) mod n
    if (ct::scalar_is_zero(w.b) != 0) return false;
    Point const R = ct::generator_mul(w.b);
    if (R.is_infinity()) return false;
    auto const rx_par = R.x_bytes_and_parity();
    auto const& rx = rx_par.first;
    w.c = ct::scalar_cneg(w.b, ct::bool_to_mask(rx_par.second));  // k
    SHA256 hc = ms_pop_challenge();
    hc.update(rx.data(), 32);
    hc.update(px.data(), 32);
    if (msg_len != 0) hc.update(msg, msg_len);
    Scalar const e = Scalar::from_bytes(hc.finalize());
    w.b = ct::scalar_add(w.c, ct::scalar_mul(e, w.a));  // s = k + e*d
    if (ct::scalar_is_zero(w.b) != 0) return false;     // degenerate s: internal error
    w.buf_a = w.b.to_bytes();
    std::memcpy(sig_out.data(), rx.data(), 32);
    std::memcpy(sig_out.data() + 32, w.buf_a.data(), 32);
    return true;
}

// BIP340 Verify with tag prefix "BIP DKG/pop message" against the x-only key
// of a (non-infinity) commitment. Public, VT.
bool verify_pop(const std::uint8_t* sig64, const Point& com, const std::uint8_t* msg,
                std::size_t msg_len) {
    auto const px = com.x_only_bytes();
    std::uint8_t enc[33];
    enc[0] = 0x02;
    std::memcpy(enc + 1, px.data(), 32);
    Point P;
    if (!decode_point(enc, P)) return false;  // lift_x
    FieldElement r;
    if (!FieldElement::parse_bytes_strict(sig64, r)) return false;
    Scalar s;
    if (!Scalar::parse_bytes_strict(sig64 + 32, s)) return false;
    SHA256 hc = ms_pop_challenge();
    hc.update(sig64, 32);
    hc.update(px.data(), 32);
    if (msg_len != 0) hc.update(msg, msg_len);
    Scalar const e = Scalar::from_bytes(hc.finalize());
    Point const R = add_points(mul_public(Point::generator(), s), mul_public(P, e).negate());
    if (R.is_infinity() || !R.has_even_y()) return false;
    auto const rx = R.x_only_bytes();
    return std::memcmp(rx.data(), sig64, 32) == 0;
}

// Standard BIP340 (BIP0340/* tags) over a variable-length message: reuses the
// CT signer. CT in d. A zero s or an all-zero R (unreachable with honest
// inputs) is an internal error: both are detected without data-dependent
// branches (CT scalar zero test, OR-accumulated R bytes) and sig_out is left
// zeroed; only the combined, public verdict is branched on.
bool sign_bip340(const Scalar& d, const Bytes& msg, const Bytes32& aux_rand, Signature& sig_out) {
    sig_out.fill(0);
    SchnorrKeypair kp = ct::schnorr_keypair_create(d);
    SchnorrSignature const sig = ct::schnorr_sign(kp, msg.data(), msg.size(), aux_rand);
    secure_erase(&kp, sizeof(kp));
    std::uint8_t r_acc = 0;
    for (std::size_t i = 0; i < sig.r.size(); ++i) r_acc = static_cast<std::uint8_t>(r_acc | sig.r[i]);
    std::uint32_t const s_zero = (ct::scalar_is_zero(sig.s) != 0) ? 1U : 0U;
    std::uint32_t const r_zero = static_cast<std::uint32_t>((static_cast<std::uint32_t>(r_acc) - 1U) >> 31);
    if ((s_zero | r_zero) != 0) return false;
    sig_out = sig.to_bytes();
    return true;
}

bool verify_bip340(const std::uint8_t* pubkey_x32, const Bytes& msg, const std::uint8_t* sig64) {
    SchnorrSignature sig;
    if (!SchnorrSignature::parse_strict(sig64, sig)) return false;
    return schnorr_verify(pubkey_x32, msg.data(), msg.size(), sig);
}

// prefix33 || be32(participant_id) || x.
Bytes prefixed_message(const char* prefix, const std::uint8_t* x, std::size_t x_len,
                       std::uint32_t participant_id) {
    Bytes msg(33, 0);
    std::size_t const plen = std::strlen(prefix);
    std::memcpy(msg.data(), prefix, plen);  // plen < 33 for both prefixes
    msg.reserve(37 + x_len);
    append_be32(msg, participant_id);
    append(msg, x, x_len);
    return msg;
}

// certeq_verify: the first invalid signature index, or -1 when all are valid.
long certeq_first_invalid(const std::vector<HostPubkey>& hostpubkeys, const std::uint8_t* x,
                          std::size_t x_len, const std::uint8_t* cert) {
    for (std::size_t i = 0; i < hostpubkeys.size(); ++i) {
        Bytes const msg = prefixed_message(kCertEqPrefix, x, x_len, static_cast<std::uint32_t>(i));
        if (!verify_bip340(hostpubkeys[i].data() + 1, msg, cert + 64 * i)) {
            return static_cast<long>(i);
        }
    }
    return -1;
}

// -- EncPedPop pads (secret) ------------------------------------------------------------

// ecdh(seckey, my_pubkey, their_pubkey, context, sending): CT in seckey.
Scalar ecdh_pad(const Scalar& seckey, const Point& their_point, const std::uint8_t* my33,
                const std::uint8_t* their33, const Bytes& context, bool sending) {
    SecretWork w;
    w.buf_a = ecdh_compute(seckey, their_point);
    w.h = ms_encpedpop_ecdh();
    w.h.update(w.buf_a.data(), 32);
    if (sending) {
        w.h.update(my33, 33);
        w.h.update(their33, 33);
    } else {
        w.h.update(their33, 33);
        w.h.update(my33, 33);
    }
    w.h.update(context.data(), context.size());
    w.buf_b = w.h.finalize();
    return Scalar::from_bytes(w.buf_b);  // from_bytes_wrapping
}

// self_pad(symkey, nonce, context). CT in symkey.
Scalar self_pad(const HostSeckey& symkey, const std::uint8_t* nonce33, const Bytes& context) {
    SecretWork w;
    w.h = ms_self_pad();
    w.h.update(symkey.data(), 32);
    w.h.update(nonce33, 33);
    w.h.update(context.data(), context.size());
    w.buf_a = w.h.finalize();
    return Scalar::from_bytes(w.buf_a);
}

// context_ = be32(index) || enc_context.
Bytes indexed_context(std::uint32_t index, const Bytes& ctx) {
    Bytes out;
    out.reserve(4 + ctx.size());
    append_be32(out, index);
    append(out, ctx.data(), ctx.size());
    return out;
}

// decaps_multi(deckey, enckey, pubnonces, context, participant_id). On an
// undecodable pubnonce, bad_sender receives its index and false is returned.
bool decaps_multi(const HostSeckey& deckey_bytes, const Scalar& deckey, const std::uint8_t* enckey33,
                  const std::vector<std::array<std::uint8_t, 33>>& pubnonces, const Bytes& ctx,
                  std::uint32_t participant_id, SecretScalars& pads, std::uint32_t& bad_sender) {
    Bytes const context = indexed_context(participant_id, ctx);
    pads.v.assign(pubnonces.size(), Scalar::zero());
    for (std::size_t sender = 0; sender < pubnonces.size(); ++sender) {
        if (sender == participant_id) {
            pads.v[sender] = self_pad(deckey_bytes, pubnonces[sender].data(), context);
        } else {
            Point their;
            if (!decode_point(pubnonces[sender].data(), their)) {
                bad_sender = static_cast<std::uint32_t>(sender);
                return false;
            }
            pads.v[sender] = ecdh_pad(deckey, their, enckey33, pubnonces[sender].data(), context, false);
        }
    }
    return true;
}

// -- eq_input parsing ---------------------------------------------------------------------

// eq_input = be32(t) || sum_coms (33t) || hostpubkeys (33n) || pubnonces (33n)
//            || enc_secshares (32n)
struct EqInput {
    std::uint32_t t = 0;
    std::size_t n = 0;
    std::vector<Point> sum_coms;
    std::vector<HostPubkey> hostpubkeys;
    std::vector<std::array<std::uint8_t, 33>> pubnonces;
    std::vector<Scalar> enc_secshares;
};

// Parses an eq_input that this module produced (state blobs). Rejects
// anything malformed; never trusts an embedded length.
bool parse_eq_input(const std::uint8_t* p, std::size_t len, EqInput& out) {
    if (len < 4) return false;
    std::uint32_t const t = get_be32(p);
    if (t < 1 || t > kMaxParticipants) return false;
    std::size_t const coms_len = 33U * static_cast<std::size_t>(t);
    if (len - 4 < coms_len) return false;
    std::size_t const rest = len - 4 - coms_len;
    if (rest % 98 != 0) return false;  // hostpubkey 33 + pubnonce 33 + enc_secshare 32
    std::size_t const n = rest / 98;
    if (n < t || n > kMaxParticipants) return false;
    out.t = t;
    out.n = n;
    out.sum_coms.resize(t);
    const std::uint8_t* q = p + 4;
    for (std::uint32_t j = 0; j < t; ++j, q += 33) {
        if (!decode_point_ext(q, out.sum_coms[j])) return false;
    }
    out.hostpubkeys.resize(n);
    for (std::size_t i = 0; i < n; ++i, q += 33) std::memcpy(out.hostpubkeys[i].data(), q, 33);
    out.pubnonces.resize(n);
    for (std::size_t i = 0; i < n; ++i, q += 33) std::memcpy(out.pubnonces[i].data(), q, 33);
    out.enc_secshares.resize(n);
    for (std::size_t i = 0; i < n; ++i, q += 32) {
        if (!Scalar::parse_bytes_strict(q, out.enc_secshares[i])) return false;
    }
    return true;
}

// -- Recovery data ------------------------------------------------------------------------

struct Recovered {
    std::uint32_t t = 0;
    std::vector<Point> sum_coms;
    std::vector<HostPubkey> hostpubkeys;
    std::vector<std::array<std::uint8_t, 33>> pubnonces;
    std::vector<Scalar> enc_secshares;
    std::size_t cert_offset = 0;
};

// deserialize_recovery_data. t is a hostile 4-byte value: every length is
// computed in 64-bit before it is compared.
bool deserialize_recovery_data(const Bytes& b, Recovered& out) {
    if (b.size() < 4) return false;
    std::uint32_t const t = get_be32(b.data());
    std::uint64_t const rest0 = static_cast<std::uint64_t>(b.size()) - 4U;
    std::uint64_t const coms_len = 33ULL * static_cast<std::uint64_t>(t);
    if (rest0 < coms_len) return false;
    out.t = t;
    out.sum_coms.resize(t);
    const std::uint8_t* q = b.data() + 4;
    for (std::uint32_t j = 0; j < t; ++j, q += 33) {
        if (!decode_point_ext(q, out.sum_coms[j])) return false;
    }
    std::uint64_t const rest = rest0 - coms_len;
    if (rest % 162U != 0) return false;
    std::size_t const n = static_cast<std::size_t>(rest / 162U);
    out.hostpubkeys.resize(n);
    for (std::size_t i = 0; i < n; ++i, q += 33) std::memcpy(out.hostpubkeys[i].data(), q, 33);
    out.pubnonces.resize(n);
    for (std::size_t i = 0; i < n; ++i, q += 33) std::memcpy(out.pubnonces[i].data(), q, 33);
    out.enc_secshares.resize(n);
    for (std::size_t i = 0; i < n; ++i, q += 32) {
        if (!Scalar::parse_bytes_strict(q, out.enc_secshares[i])) return false;
    }
    out.cert_offset = static_cast<std::size_t>(q - b.data());
    return true;
}

struct PublicRecovery {
    ThresholdInfo info;
    SessionParams params;
    std::vector<std::array<std::uint8_t, 33>> pubnonces;
    std::vector<Scalar> enc_secshares;
    Scalar tweak;
    std::size_t eq_input_len = 0;
};

// recover_public(recovery_data).
Error recover_public(const Bytes& rd, PublicRecovery& out) {
    Recovered r;
    if (!deserialize_recovery_data(rd, r)) return make_err(Status::RecoveryData, kMsgRdDeserialize);
    SessionParams params;
    params.hostpubkeys = r.hostpubkeys;
    params.t = r.t;
    if (!params_validate(params).ok()) return make_err(Status::RecoveryData, kMsgRdParams);
    std::size_t const n = params.hostpubkeys.size();
    // eq_input = recovery_data[:-len(cert)]; n >= 1 here, so the cert is non-empty.
    if (certeq_first_invalid(params.hostpubkeys, rd.data(), r.cert_offset, rd.data() + r.cert_offset) >= 0) {
        return make_err(Status::RecoveryData, kMsgRdCert);
    }
    if (r.sum_coms[0].is_infinity()) return make_err(Status::RecoveryData, kMsgRdInfiniteSum);
    std::uint32_t inf_id = 0;
    InfoResult const ir = threshold_info_from_sum_coms(r.sum_coms, n, out.info, out.tweak, inf_id);
    if (ir == InfoResult::InfinitePubshare) return make_err(Status::RecoveryData, kMsgRdInfPubshare);
    if (ir == InfoResult::Internal) return make_err(Status::Internal, kMsgInternal);
    out.params = std::move(params);
    out.pubnonces = std::move(r.pubnonces);
    out.enc_secshares = std::move(r.enc_secshares);
    out.eq_input_len = r.cert_offset;
    return Error{};
}

// recovery_data_eq_input(recovery_data, params): the eq_input length.
Error recovery_data_eq_input(const Bytes& rd, const SessionParams& params, std::size_t& eq_len) {
    PublicRecovery pr;
    Error const e = recover_public(rd, pr);
    if (!e.ok()) return e;
    if (!(pr.params == params)) return make_err(Status::RecoveryData, kMsgRdMismatch);
    eq_len = rd.size() - 64U * params.hostpubkeys.size();
    return Error{};
}

// -- Message parsing (spec) ------------------------------------------------------------------

struct ParsedPmsg1 {
    std::vector<Point> com;                // t entries (may be infinity)
    const std::uint8_t* com_bytes = nullptr;
    const std::uint8_t* pop = nullptr;     // 64 bytes
    const std::uint8_t* pubnonce = nullptr;  // 33 bytes, not validated (spec)
    std::vector<Scalar> enc_shares;        // n entries
    const std::uint8_t* enc_share_bytes = nullptr;
};

// chilldkg.ParticipantMsg1.from_bytes (length first, then encpedpop parse).
Error parse_pmsg1(const Bytes& b, std::uint32_t t, std::size_t n, std::uint32_t participant_id,
                  ParsedPmsg1& out) {
    if (b.size() != ParticipantMsg1Len(t, n)) return make_err(Status::LengthDoesNotMatchParams);
    const std::uint8_t* q = b.data();
    out.com_bytes = q;
    out.com.resize(t);
    for (std::uint32_t j = 0; j < t; ++j, q += 33) {
        if (!decode_point_ext(q, out.com[j])) {
            return make_err(Status::FaultyParticipant, kMsgInvalidVssCommitment, participant_id);
        }
    }
    out.pop = q;
    q += 64;
    out.pubnonce = q;
    q += 33;
    out.enc_share_bytes = q;
    out.enc_shares.resize(n);
    for (std::size_t i = 0; i < n; ++i, q += 32) {
        if (!Scalar::parse_bytes_strict(q, out.enc_shares[i])) {
            return make_err(Status::FaultyParticipant, kMsgInvalidEncShare, participant_id);
        }
    }
    return Error{};
}

Error parse_all_pmsgs1(const std::vector<Bytes>& pmsgs, std::uint32_t t, std::size_t n,
                       std::vector<ParsedPmsg1>& out) {
    if (pmsgs.size() != n) return make_err(Status::LengthDoesNotMatchParams);
    out.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        Error const e = parse_pmsg1(pmsgs[j], t, n, static_cast<std::uint32_t>(j), out[j]);
        if (!e.ok()) return e;
    }
    return Error{};
}

} // anonymous namespace

// ===========================================================================
// Public API
// ===========================================================================

bool operator==(const SessionParams& a, const SessionParams& b) {
    return a.t == b.t && a.hostpubkeys == b.hostpubkeys;
}

const char* StatusName(Status s) noexcept {
    switch (s) {
    case Status::Ok: return "";
    case Status::HostSeckeyError: return "HostSeckeyError";
    case Status::InvalidHostPubkey: return "InvalidHostPubkeyError";
    case Status::DuplicateHostPubkey: return "DuplicateHostPubkeyError";
    case Status::ThresholdOrCount: return "ThresholdOrCountError";
    case Status::Randomness: return "RandomnessError";
    case Status::LengthDoesNotMatchParams: return "LengthDoesNotMatchParamsError";
    case Status::FaultyParticipant: return "FaultyParticipantError";
    case Status::FaultyParticipantOrCoordinator: return "FaultyParticipantOrCoordinatorError";
    case Status::FaultyCoordinator: return "FaultyCoordinatorError";
    case Status::UnknownFaultyParticipantOrCoordinator:
        return "UnknownFaultyParticipantOrCoordinatorError";
    case Status::RecoveryData: return "RecoveryDataError";
    case Status::InvalidRecoveryAck: return "InvalidRecoveryAckError";
    case Status::InvalidState: return "InvalidState";
    case Status::Internal: return "InternalError";
    }
    return "";
}

OpaqueState::OpaqueState(OpaqueState&& other) noexcept : bytes(std::move(other.bytes)) {
    other.bytes.clear();
}

OpaqueState& OpaqueState::operator=(OpaqueState&& other) noexcept {
    if (this != &other) {
        clear();
        bytes = std::move(other.bytes);
        other.bytes.clear();
    }
    return *this;
}

OpaqueState::~OpaqueState() {
    clear();
}

void OpaqueState::clear() noexcept {
    if (!bytes.empty()) secure_erase(bytes.data(), bytes.size());
    bytes.clear();
}

std::size_t ParticipantMsg1Len(std::uint32_t t, std::size_t n) {
    return 33U * static_cast<std::size_t>(t) + 32U * n + 97U;
}
std::size_t CoordinatorMsg1Len(std::uint32_t t, std::size_t n) {
    return t == 0 ? 0 : 162U * n + 33U * (static_cast<std::size_t>(t) - 1U);
}
std::size_t CoordinatorMsg2Len(std::size_t n) { return 64U * n; }
std::size_t CoordinatorInvestigationMsgLen(std::size_t n) { return 65U * n; }
std::size_t EqInputLen(std::uint32_t t, std::size_t n) {
    return 4U + 33U * static_cast<std::size_t>(t) + 98U * n;
}
std::size_t RecoveryDataLen(std::uint32_t t, std::size_t n) {
    return 4U + 33U * static_cast<std::size_t>(t) + 162U * n;
}

// -- Host keys and parameters ----------------------------------------------------------------

Error HostpubkeyGen(const HostSeckey& hostseckey, HostPubkey& hostpubkey_out) {
    hostpubkey_out.fill(0);
    SecretWork w;
    HostPubkey pk{};
    Error const e = host_key(hostseckey, w.d, pk);
    if (!e.ok()) return e;
    hostpubkey_out = pk;
    return Error{};
}

Error ParamsHash(const SessionParams& params, Bytes32& hash_out) {
    hash_out.fill(0);
    Error const e = params_validate(params);
    if (!e.ok()) return e;
    SHA256 h = ms_params_hash();
    std::uint8_t tb[4];
    put_be32(tb, params.t);
    h.update(tb, 4);
    for (const auto& pk : params.hostpubkeys) h.update(pk.data(), 33);
    hash_out = h.finalize();
    return Error{};
}

// -- Participant ----------------------------------------------------------------------------

Error ParticipantStep1(const HostSeckey& hostseckey,
                       const SessionParams& params,
                       const Bytes32& random,
                       ParticipantState1& state1_out,
                       Bytes& pmsg1_out) {
    state1_out.clear();
    pmsg1_out.clear();
    SecretWork w;
    HostPubkey hostpubkey{};
    Error e = host_key(hostseckey, w.d, hostpubkey);
    if (!e.ok()) return e;
    e = params_validate(params);
    if (!e.ok()) return e;
    IdLookup const me = find_id(params.hostpubkeys, hostpubkey);
    if (!me.found) return make_err(Status::HostSeckeyError, kMsgHostNoMatch);
    if (all_zero(random.data(), random.size())) return make_err(Status::Randomness);

    std::uint32_t const t = params.t;
    std::size_t const n = params.hostpubkeys.size();
    std::uint32_t const pid = me.id;
    Bytes const ctx = enc_context(t, params.hostpubkeys);

    // simpl_seed = H("encpedpop seed", seed || random || enc_context), seed =
    // hostseckey; simpl_aux_rand and secnonce derive from simpl_seed.
    w.h = ms_encpedpop_seed();
    w.h.update(hostseckey.data(), 32);
    w.h.update(random.data(), 32);
    w.h.update(ctx.data(), ctx.size());
    w.buf_a = w.h.finalize();  // simpl_seed
    w.buf_b = detail::cached_tagged_hash(ms_simplpedpop_aux(), w.buf_a.data(), 32);  // aux
    w.buf_c = detail::cached_tagged_hash(ms_encpedpop_secnonce(), w.buf_a.data(), 32);
    if (!Scalar::parse_bytes_strict_nonzero(w.buf_c.data(), w.secnonce)) {
        return make_err(Status::Internal, kMsgInternal);  // pubkey_gen_plain rejects (negligible)
    }
    Point const pubnonce_pt = ct::generator_mul(w.secnonce);
    if (pubnonce_pt.is_infinity()) return make_err(Status::Internal, kMsgInternal);
    auto const pubnonce = pubnonce_pt.to_compressed();

    // VSS.generate(simpl_seed, t): coeffs[i] = from_bytes_checked(H("vss coeffs", seed || be32(i))).
    SecretScalars coeffs;
    coeffs.v.assign(t, Scalar::zero());
    for (std::uint32_t i = 0; i < t; ++i) {
        w.h = ms_vss_coeffs();
        w.h.update(w.buf_a.data(), 32);
        std::uint8_t ib[4];
        put_be32(ib, i);
        w.h.update(ib, 4);
        w.buf_d = w.h.finalize();
        if (!Scalar::parse_bytes_strict(w.buf_d.data(), coeffs.v[i])) {
            return make_err(Status::Internal, kMsgInternal);  // >= n (negligible)
        }
    }
    // Shares f(i + 1), Horner, CT.
    SecretScalars shares;
    shares.v.assign(n, Scalar::zero());
    for (std::size_t i = 0; i < n; ++i) {
        Scalar const x = Scalar::from_uint64(static_cast<std::uint64_t>(i) + 1U);
        w.a = Scalar::zero();
        for (std::size_t k = t; k-- > 0;) w.a = ct::scalar_add(ct::scalar_mul(w.a, x), coeffs.v[k]);
        shares.v[i] = w.a;
    }
    // Proof of possession of f(0) for message be32(participant_id).
    if (ct::scalar_is_zero(coeffs.v[0]) != 0) return make_err(Status::Internal, kMsgInternal);
    std::uint8_t pop_msg[4];
    put_be32(pop_msg, pid);
    Signature pop{};
    if (!sign_pop(coeffs.v[0], pop_msg, sizeof(pop_msg), w.buf_b, pop)) {
        return make_err(Status::Internal, kMsgInternal);
    }
    // Commitments c_j * G (CT; a zero coefficient encodes as infinity).
    Bytes com_bytes;
    com_bytes.reserve(33U * t);
    for (std::uint32_t j = 0; j < t; ++j) {
        Point const C = ct::scalar_is_zero(coeffs.v[j]) != 0 ? Point::infinity()
                                                              : ct::generator_mul(coeffs.v[j]);
        append_ext(com_bytes, C);
    }
    // encrypt_multi: enc_shares[i] = shares[i] + pad_i.
    SecretScalars pads;
    pads.v.assign(n, Scalar::zero());
    for (std::size_t i = 0; i < n; ++i) {
        Bytes const context = indexed_context(static_cast<std::uint32_t>(i), ctx);
        if (i == pid) {
            pads.v[i] = self_pad(hostseckey, pubnonce.data(), context);
        } else {
            Point their;
            if (!decode_point(params.hostpubkeys[i].data(), their)) {
                return make_err(Status::Internal, kMsgInternal);  // validated above
            }
            pads.v[i] = ecdh_pad(w.secnonce, their, pubnonce.data(), params.hostpubkeys[i].data(),
                                 context, true);
        }
    }
    Bytes pmsg;
    pmsg.reserve(ParticipantMsg1Len(t, n));
    append(pmsg, com_bytes.data(), com_bytes.size());
    append(pmsg, pop.data(), 64);
    append(pmsg, pubnonce.data(), 33);
    for (std::size_t i = 0; i < n; ++i) {
        w.a = ct::scalar_add(shares.v[i], pads.v[i]);  // ciphertext (public)
        w.buf_d = w.a.to_bytes();
        append(pmsg, w.buf_d.data(), 32);
    }

    // State1 = magic || be32(t) || be32(n) || be32(id) || hostpubkeys || com_to_secret || pubnonce.
    ParticipantState1 st;
    st.bytes.reserve(16 + 33 * n + 66);
    append(st.bytes, kMagicState1, 4);
    append_be32(st.bytes, t);
    append_be32(st.bytes, static_cast<std::uint32_t>(n));
    append_be32(st.bytes, pid);
    for (const auto& pk : params.hostpubkeys) append(st.bytes, pk.data(), 33);
    append(st.bytes, com_bytes.data(), 33);
    append(st.bytes, pubnonce.data(), 33);

    pmsg1_out = std::move(pmsg);
    state1_out = std::move(st);
    return Error{};
}

namespace {

struct State1 {
    std::uint32_t t = 0;
    std::size_t n = 0;
    std::uint32_t pid = 0;
    std::vector<HostPubkey> hostpubkeys;
    std::array<std::uint8_t, 33> com_to_secret{};
    std::array<std::uint8_t, 33> pubnonce{};
};

bool parse_state1(const Bytes& b, State1& out) {
    if (b.size() < 16 || std::memcmp(b.data(), kMagicState1, 4) != 0) return false;
    std::uint32_t const t = get_be32(b.data() + 4);
    std::uint32_t const n = get_be32(b.data() + 8);
    std::uint32_t const pid = get_be32(b.data() + 12);
    if (!(1 <= t && t <= n && n <= kMaxParticipants) || pid >= n) return false;
    if (b.size() != 16U + 33U * static_cast<std::size_t>(n) + 66U) return false;
    out.t = t;
    out.n = n;
    out.pid = pid;
    out.hostpubkeys.resize(n);
    const std::uint8_t* q = b.data() + 16;
    for (std::size_t i = 0; i < n; ++i, q += 33) {
        std::memcpy(out.hostpubkeys[i].data(), q, 33);
        Point p;
        if (!decode_point(q, p)) return false;
    }
    std::memcpy(out.com_to_secret.data(), q, 33);
    std::memcpy(out.pubnonce.data(), q + 33, 33);
    Point p;
    return decode_point_ext(out.com_to_secret.data(), p) && decode_point(out.pubnonce.data(), p);
}

} // anonymous namespace

Error ParticipantStep2(const HostSeckey& hostseckey,
                       ParticipantState1& state1,
                       const Bytes& cmsg1,
                       const Bytes32& aux_rand,
                       ParticipantState2& state2_out,
                       Signature& pmsg2_out,
                       InvestigationData* inv_out) {
    state2_out.clear();
    pmsg2_out.fill(0);
    if (inv_out != nullptr) inv_out->clear();
    OpaqueState const blob = take(state1);  // consumed on every path
    SecretWork w;
    HostPubkey hostpubkey{};
    Error e = host_key(hostseckey, w.d, hostpubkey);
    if (!e.ok()) return e;
    State1 st;
    if (!parse_state1(blob.bytes, st)) return make_err(Status::InvalidState, kMsgInvalidState);
    std::uint32_t const t = st.t;
    std::size_t const n = st.n;
    std::uint32_t const pid = st.pid;
    if (hostpubkey != st.hostpubkeys[pid]) return make_err(Status::HostSeckeyError, kMsgHostNotStep1);

    // CoordinatorMsg1.from_bytes.
    if (cmsg1.size() != CoordinatorMsg1Len(t, n)) return make_err(Status::LengthDoesNotMatchParams);
    const std::uint8_t* q = cmsg1.data();
    std::vector<Point> coms_to_secrets(n);
    const std::uint8_t* coms_bytes = q;
    for (std::size_t i = 0; i < n; ++i, q += 33) {
        if (!decode_point_ext(q, coms_to_secrets[i])) {
            return make_err(Status::FaultyCoordinator, kMsgInvalidComToSecret);
        }
    }
    std::vector<Point> nonconst(t - 1);
    for (std::uint32_t j = 0; j + 1 < t; ++j, q += 33) {
        if (!decode_point_ext(q, nonconst[j])) {
            return make_err(Status::FaultyCoordinator, kMsgInvalidSumNonconst);
        }
    }
    const std::uint8_t* pops = q;
    q += 64U * n;
    std::vector<std::array<std::uint8_t, 33>> pubnonces(n);
    for (std::size_t i = 0; i < n; ++i, q += 33) std::memcpy(pubnonces[i].data(), q, 33);
    const std::uint8_t* enc_bytes = q;
    std::vector<Scalar> enc_secshares(n);
    for (std::size_t i = 0; i < n; ++i, q += 32) {
        if (!Scalar::parse_bytes_strict(q, enc_secshares[i])) {
            return make_err(Status::FaultyCoordinator, kMsgInvalidEncShares);
        }
    }

    // encpedpop.participant_step2.
    if (pubnonces[pid] != st.pubnonce) return make_err(Status::FaultyCoordinator, kMsgWrongPubnonce);
    Bytes const ctx = enc_context(t, st.hostpubkeys);
    SecretScalars pads;
    std::uint32_t bad_sender = 0;
    if (!decaps_multi(hostseckey, w.d, st.hostpubkeys[pid].data(), pubnonces, ctx, pid, pads,
                      bad_sender)) {
        return make_err(Status::FaultyParticipantOrCoordinator, kMsgInvalidPubnonce, bad_sender);
    }
    // secshare = enc_secshare - sum(pads) (CT).
    w.a = enc_secshares[pid];
    for (std::size_t i = 0; i < n; ++i) w.a = ct::scalar_sub(w.a, pads.v[i]);

    // simplpedpop.participant_step2.
    if (std::memcmp(coms_bytes + 33U * pid, st.com_to_secret.data(), 33) != 0) {
        return make_err(Status::FaultyCoordinator, kMsgUnexpectedFirstGe);
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (i == pid) continue;
        if (coms_to_secrets[i].is_infinity()) {
            return make_err(Status::FaultyParticipantOrCoordinator, kMsgInvalidCommitment,
                            static_cast<std::uint32_t>(i));
        }
        std::uint8_t pop_msg[4];
        put_be32(pop_msg, static_cast<std::uint32_t>(i));
        if (!verify_pop(pops + 64U * i, coms_to_secrets[i], pop_msg, sizeof(pop_msg))) {
            return make_err(Status::FaultyParticipantOrCoordinator, kMsgInvalidPop,
                            static_cast<std::uint32_t>(i));
        }
    }
    std::vector<Point> sum_coms(t);
    sum_coms[0] = Point::infinity();
    for (const auto& c : coms_to_secrets) sum_coms[0] = add_points(sum_coms[0], c);
    for (std::uint32_t j = 1; j < t; ++j) sum_coms[j] = nonconst[j - 1];
    Scalar tweak;
    Point pubtweak;
    std::vector<Point> tweaked;
    if (!invalid_taproot_commit(sum_coms, tweak, pubtweak, tweaked)) {
        return make_err(Status::Internal, kMsgInternal);  // every pop verified: negligible
    }
    Point const pubshare_tweaked = pubshare_of(tweaked, pid);
    w.b = ct::scalar_add(w.a, tweak);  // secshare_tweaked
    if (!secret_matches_point(w.b, pubshare_tweaked)) {
        if (inv_out != nullptr) {
            Point const pubshare = add_points(pubshare_tweaked, pubtweak.negate());
            InvestigationData inv;
            inv.bytes.reserve(12 + 32 + 33 + 32 + 32 * n);
            append(inv.bytes, kMagicInv, 4);
            append_be32(inv.bytes, static_cast<std::uint32_t>(n));
            append_be32(inv.bytes, pid);
            w.buf_a = w.a.to_bytes();
            append(inv.bytes, w.buf_a.data(), 32);  // secshare (untweaked)
            append_ext(inv.bytes, pubshare);
            append(inv.bytes, enc_bytes + 32U * pid, 32);  // enc_secshare
            for (std::size_t i = 0; i < n; ++i) {
                w.buf_a = pads.v[i].to_bytes();
                append(inv.bytes, w.buf_a.data(), 32);
            }
            *inv_out = std::move(inv);
        }
        return make_err(Status::UnknownFaultyParticipantOrCoordinator, kMsgInvalidSecshare);
    }
    if (pubshare_tweaked.is_infinity()) return make_err(Status::Internal, kMsgInternal);

    // eq_input = be32(t) || sum_coms || enckeys || pubnonces || enc_secshares.
    Bytes eq;
    eq.reserve(EqInputLen(t, n));
    append_be32(eq, t);
    for (const auto& c : sum_coms) append_ext(eq, c);
    for (const auto& pk : st.hostpubkeys) append(eq, pk.data(), 33);
    for (const auto& pn : pubnonces) append(eq, pn.data(), 33);
    append(eq, enc_bytes, 32U * n);

    Bytes const msg = prefixed_message(kCertEqPrefix, eq.data(), eq.size(), pid);
    Signature sig{};
    if (!sign_bip340(w.d, msg, aux_rand, sig)) return make_err(Status::Internal, kMsgInternal);

    ParticipantState2 st2;
    st2.bytes.reserve(4 + 32 + eq.size());
    append(st2.bytes, kMagicState2, 4);
    w.buf_a = w.b.to_bytes();
    append(st2.bytes, w.buf_a.data(), 32);
    append(st2.bytes, eq.data(), eq.size());

    state2_out = std::move(st2);
    pmsg2_out = sig;
    return Error{};
}

Error ParticipantFinalize(ParticipantState2& state2,
                          const Bytes& cmsg2,
                          Bytes32& secshare_out,
                          ThresholdInfo& info_out,
                          Bytes& recovery_data_out) {
    secshare_out.fill(0);
    info_out = ThresholdInfo{};
    recovery_data_out.clear();
    OpaqueState const blob = take(state2);  // consumed on every path (holds the secshare)
    EqInput eq;
    if (blob.bytes.size() < 36 || std::memcmp(blob.bytes.data(), kMagicState2, 4) != 0 ||
        !parse_eq_input(blob.bytes.data() + 36, blob.bytes.size() - 36, eq)) {
        return make_err(Status::InvalidState, kMsgInvalidState);
    }
    const std::uint8_t* eq_bytes = blob.bytes.data() + 36;
    std::size_t const eq_len = blob.bytes.size() - 36;
    if (cmsg2.size() != CoordinatorMsg2Len(eq.n)) return make_err(Status::LengthDoesNotMatchParams);
    if (certeq_first_invalid(eq.hostpubkeys, eq_bytes, eq_len, cmsg2.data()) >= 0) {
        return make_err(Status::FaultyCoordinator, kMsgCertInvalidSigCoord);
    }
    if (eq.sum_coms[0].is_infinity()) return make_err(Status::InvalidState, kMsgInvalidState);
    ThresholdInfo info;
    Scalar tweak;
    std::uint32_t inf_id = 0;
    InfoResult const ir = threshold_info_from_sum_coms(eq.sum_coms, eq.n, info, tweak, inf_id);
    if (ir == InfoResult::InfinitePubshare) {
        return make_err(Status::FaultyCoordinator, kMsgCertInfPubshareCoord);
    }
    if (ir == InfoResult::Internal) return make_err(Status::Internal, kMsgInternal);
    Bytes rd;
    rd.reserve(eq_len + cmsg2.size());
    append(rd, eq_bytes, eq_len);
    append(rd, cmsg2.data(), cmsg2.size());
    std::memcpy(secshare_out.data(), blob.bytes.data() + 4, 32);
    info_out = std::move(info);
    recovery_data_out = std::move(rd);
    return Error{};
}

Error ParticipantInvestigate(InvestigationData& inv, const Bytes& cinv) {
    OpaqueState const blob = take(inv);  // consumed on every path (holds secrets)
    const Bytes& b = blob.bytes;
    if (b.size() < 12 || std::memcmp(b.data(), kMagicInv, 4) != 0) {
        return make_err(Status::InvalidState, kMsgInvalidState);
    }
    std::uint32_t const n = get_be32(b.data() + 4);
    std::uint32_t const pid = get_be32(b.data() + 8);
    if (n < 1 || n > kMaxParticipants || pid >= n ||
        b.size() != 12U + 32U + 33U + 32U + 32U * static_cast<std::size_t>(n)) {
        return make_err(Status::InvalidState, kMsgInvalidState);
    }
    SecretWork w;
    SecretScalars pads;
    pads.v.assign(n, Scalar::zero());
    Point pubshare;
    Scalar enc_secshare;
    if (!Scalar::parse_bytes_strict(b.data() + 12, w.a) ||          // secshare
        !decode_point_ext(b.data() + 44, pubshare) ||
        !Scalar::parse_bytes_strict(b.data() + 77, enc_secshare)) {
        return make_err(Status::InvalidState, kMsgInvalidState);
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        if (!Scalar::parse_bytes_strict(b.data() + 109 + 32U * i, pads.v[i])) {
            return make_err(Status::InvalidState, kMsgInvalidState);
        }
    }
    // chilldkg / encpedpop CoordinatorInvestigationMsg.from_bytes.
    if (cinv.size() != CoordinatorInvestigationMsgLen(n)) {
        return make_err(Status::LengthDoesNotMatchParams);
    }
    std::vector<Scalar> enc_partial(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        if (!Scalar::parse_bytes_strict(cinv.data() + 32U * i, enc_partial[i])) {
            return make_err(Status::FaultyCoordinator, kMsgInvalidEncPartial);
        }
    }
    std::vector<Point> partial_pubshares(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        if (!decode_point_ext(cinv.data() + 32U * n + 33U * i, partial_pubshares[i])) {
            return make_err(Status::FaultyCoordinator, kMsgInvalidPartialPubshare);
        }
    }
    // partial_secshares = enc_partial - pads (CT; they are this participant's shares).
    SecretScalars partial;
    partial.v.assign(n, Scalar::zero());
    for (std::uint32_t i = 0; i < n; ++i) partial.v[i] = ct::scalar_sub(enc_partial[i], pads.v[i]);

    // simplpedpop.participant_investigate.
    Point sum = Point::infinity();
    for (const auto& p : partial_pubshares) sum = add_points(sum, p);
    if (!points_equal(sum, pubshare)) return make_err(Status::FaultyCoordinator, kMsgSumPartialPubshares);
    w.b = Scalar::zero();
    for (std::uint32_t i = 0; i < n; ++i) w.b = ct::scalar_add(w.b, partial.v[i]);
    if (ct::scalar_eq(w.b, w.a) == 0) {
        // SecshareSumError -> the coordinator's fault (encryption is additively
        // homomorphic).
        return make_err(Status::FaultyCoordinator, kMsgSumEncPartial);
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        if (!secret_matches_point(partial.v[i], partial_pubshares[i])) {
            if (i != pid) return make_err(Status::FaultyParticipantOrCoordinator, kMsgInvalidPartialSecshare, i);
            return make_err(Status::FaultyCoordinator, kMsgFiddledSelf);
        }
    }
    return make_err(Status::Internal, kMsgAllConsistent);
}

// -- Coordinator --------------------------------------------------------------------------------

Error CoordinatorStep1(const std::vector<Bytes>& pmsgs1,
                       const SessionParams& params,
                       CoordinatorState& state_out,
                       Bytes& cmsg1_out) {
    state_out.clear();
    cmsg1_out.clear();
    Error e = params_validate(params);
    if (!e.ok()) return e;
    std::uint32_t const t = params.t;
    std::size_t const n = params.hostpubkeys.size();
    std::vector<ParsedPmsg1> parsed;
    e = parse_all_pmsgs1(pmsgs1, t, n, parsed);
    if (!e.ok()) return e;

    std::vector<Point> coms_to_secrets(n);
    for (std::size_t j = 0; j < n; ++j) coms_to_secrets[j] = parsed[j].com[0];
    std::vector<Point> nonconst(t - 1, Point::infinity());
    for (std::uint32_t k = 0; k + 1 < t; ++k) {
        for (std::size_t j = 0; j < n; ++j) nonconst[k] = add_points(nonconst[k], parsed[j].com[k + 1]);
    }
    std::vector<Scalar> enc_secshares(n, Scalar::zero());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) enc_secshares[i] = enc_secshares[i] + parsed[j].enc_shares[i];
    }
    Bytes cmsg;
    cmsg.reserve(CoordinatorMsg1Len(t, n));
    for (const auto& c : coms_to_secrets) append_ext(cmsg, c);
    for (const auto& c : nonconst) append_ext(cmsg, c);
    for (std::size_t j = 0; j < n; ++j) append(cmsg, parsed[j].pop, 64);
    for (std::size_t j = 0; j < n; ++j) append(cmsg, parsed[j].pubnonce, 33);
    Bytes enc_bytes;
    enc_bytes.reserve(32 * n);
    for (const auto& s : enc_secshares) {
        auto const sb = s.to_bytes();
        append(enc_bytes, sb.data(), 32);
    }
    append(cmsg, enc_bytes.data(), enc_bytes.size());

    Point sum0 = Point::infinity();
    for (const auto& c : coms_to_secrets) sum0 = add_points(sum0, c);
    CoordinatorState st;
    st.bytes.reserve(4 + EqInputLen(t, n));
    append(st.bytes, kMagicCoord, 4);
    append_be32(st.bytes, t);
    append_ext(st.bytes, sum0);
    for (const auto& c : nonconst) append_ext(st.bytes, c);
    for (const auto& pk : params.hostpubkeys) append(st.bytes, pk.data(), 33);
    for (std::size_t j = 0; j < n; ++j) append(st.bytes, parsed[j].pubnonce, 33);
    append(st.bytes, enc_bytes.data(), enc_bytes.size());

    cmsg1_out = std::move(cmsg);
    state_out = std::move(st);
    return Error{};
}

Error CoordinatorFinalize(CoordinatorState& state,
                          const std::vector<Signature>& pmsgs2,
                          Bytes& cmsg2_out,
                          ThresholdInfo& info_out,
                          Bytes& recovery_data_out) {
    cmsg2_out.clear();
    info_out = ThresholdInfo{};
    recovery_data_out.clear();
    OpaqueState const blob = take(state);  // consumed on every path
    EqInput eq;
    if (blob.bytes.size() < 4 || std::memcmp(blob.bytes.data(), kMagicCoord, 4) != 0 ||
        !parse_eq_input(blob.bytes.data() + 4, blob.bytes.size() - 4, eq)) {
        return make_err(Status::InvalidState, kMsgInvalidState);
    }
    const std::uint8_t* eq_bytes = blob.bytes.data() + 4;
    std::size_t const eq_len = blob.bytes.size() - 4;
    if (pmsgs2.size() != eq.n) return make_err(Status::LengthDoesNotMatchParams);
    Bytes cert;
    cert.reserve(64 * eq.n);
    for (const auto& s : pmsgs2) append(cert, s.data(), 64);
    long const bad = certeq_first_invalid(eq.hostpubkeys, eq_bytes, eq_len, cert.data());
    if (bad >= 0) {
        return make_err(Status::FaultyParticipant, kMsgCertInvalidSigPart, static_cast<std::uint32_t>(bad));
    }
    if (eq.sum_coms[0].is_infinity()) return make_err(Status::FaultyParticipant, kMsgInfiniteSumPart, 0);
    ThresholdInfo info;
    Scalar tweak;
    std::uint32_t inf_id = 0;
    InfoResult const ir = threshold_info_from_sum_coms(eq.sum_coms, eq.n, info, tweak, inf_id);
    if (ir == InfoResult::InfinitePubshare) {
        return make_err(Status::FaultyParticipant, kMsgInfPubsharePart, inf_id);
    }
    if (ir == InfoResult::Internal) return make_err(Status::Internal, kMsgInternal);
    Bytes rd;
    rd.reserve(eq_len + cert.size());
    append(rd, eq_bytes, eq_len);
    append(rd, cert.data(), cert.size());
    cmsg2_out = std::move(cert);
    info_out = std::move(info);
    recovery_data_out = std::move(rd);
    return Error{};
}

Error CoordinatorInvestigate(const std::vector<Bytes>& pmsgs1,
                             const SessionParams& params,
                             std::vector<Bytes>& cinvs_out) {
    cinvs_out.clear();
    Error e = params_validate(params);
    if (!e.ok()) return e;
    std::uint32_t const t = params.t;
    std::size_t const n = params.hostpubkeys.size();
    std::vector<ParsedPmsg1> parsed;
    e = parse_all_pmsgs1(pmsgs1, t, n, parsed);
    if (!e.ok()) return e;
    std::vector<Bytes> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i].reserve(CoordinatorInvestigationMsgLen(n));
        for (std::size_t j = 0; j < n; ++j) append(out[i], parsed[j].enc_share_bytes + 32U * i, 32);
        for (std::size_t j = 0; j < n; ++j) {
            append_ext(out[i], pubshare_of(parsed[j].com, static_cast<std::uint32_t>(i)));
        }
    }
    cinvs_out = std::move(out);
    return Error{};
}

// -- Recovery ------------------------------------------------------------------------------------

Error ParticipantRecover(const HostSeckey& hostseckey,
                         const Bytes& recovery_data,
                         Bytes32& secshare_out,
                         ThresholdInfo& info_out,
                         SessionParams& params_out) {
    secshare_out.fill(0);
    info_out = ThresholdInfo{};
    params_out = SessionParams{};
    PublicRecovery pr;
    Error e = recover_public(recovery_data, pr);
    if (!e.ok()) return e;
    SecretWork w;
    HostPubkey hostpubkey{};
    e = host_key(hostseckey, w.d, hostpubkey);
    if (!e.ok()) return e;
    IdLookup const me = find_id(pr.params.hostpubkeys, hostpubkey);
    if (!me.found) return make_err(Status::HostSeckeyError, kMsgHostNoMatchRecovery);
    Bytes const ctx = enc_context(pr.params.t, pr.params.hostpubkeys);
    SecretScalars pads;
    std::uint32_t bad_sender = 0;
    if (!decaps_multi(hostseckey, w.d, pr.params.hostpubkeys[me.id].data(), pr.pubnonces, ctx, me.id,
                      pads, bad_sender)) {
        return make_err(Status::FaultyParticipantOrCoordinator, kMsgInvalidPubnonce, bad_sender);
    }
    w.a = pr.enc_secshares[me.id];
    for (const auto& pad : pads.v) w.a = ct::scalar_sub(w.a, pad);
    w.b = ct::scalar_add(w.a, pr.tweak);  // secshare_tweaked
    Point pub;
    if (!decode_point(pr.info.pubshares[me.id].data(), pub) || !secret_matches_point(w.b, pub)) {
        return make_err(Status::Internal, kMsgInternal);  // the reference asserts
    }
    w.buf_a = w.b.to_bytes();
    secshare_out = w.buf_a;
    info_out = std::move(pr.info);
    params_out = std::move(pr.params);
    return Error{};
}

Error CoordinatorRecover(const Bytes& recovery_data,
                         ThresholdInfo& info_out,
                         SessionParams& params_out) {
    info_out = ThresholdInfo{};
    params_out = SessionParams{};
    PublicRecovery pr;
    Error const e = recover_public(recovery_data, pr);
    if (!e.ok()) return e;
    info_out = std::move(pr.info);
    params_out = std::move(pr.params);
    return Error{};
}

Error RecoveryAckSign(const HostSeckey& hostseckey,
                      const Bytes& recovery_data,
                      const SessionParams& params,
                      const Bytes32& aux_rand,
                      Signature& ack_out) {
    ack_out.fill(0);
    SecretWork w;
    HostPubkey hostpubkey{};
    Error e = host_key(hostseckey, w.d, hostpubkey);
    if (!e.ok()) return e;
    e = params_validate(params);
    if (!e.ok()) return e;
    IdLookup const me = find_id(params.hostpubkeys, hostpubkey);
    if (!me.found) return make_err(Status::HostSeckeyError, kMsgHostNoMatch);
    std::size_t eq_len = 0;
    e = recovery_data_eq_input(recovery_data, params, eq_len);
    if (!e.ok()) return e;
    Bytes const msg = prefixed_message(kRecoveryAckPrefix, recovery_data.data(), eq_len, me.id);
    if (!sign_bip340(w.d, msg, aux_rand, ack_out)) return make_err(Status::Internal, kMsgInternal);
    return Error{};
}

Error RecoveryAcksVerify(const Bytes& recovery_data,
                         const SessionParams& params,
                         const std::vector<Signature>& ack_sigs) {
    Error e = params_validate(params);
    if (!e.ok()) return e;
    if (ack_sigs.size() != params.hostpubkeys.size()) return make_err(Status::LengthDoesNotMatchParams);
    std::size_t eq_len = 0;
    e = recovery_data_eq_input(recovery_data, params, eq_len);
    if (!e.ok()) return e;
    for (std::size_t i = 0; i < ack_sigs.size(); ++i) {
        Bytes const msg = prefixed_message(kRecoveryAckPrefix, recovery_data.data(), eq_len,
                                           static_cast<std::uint32_t>(i));
        if (!verify_bip340(params.hostpubkeys[i].data() + 1, msg, ack_sigs[i].data())) {
            return make_err(Status::InvalidRecoveryAck, "", static_cast<std::uint32_t>(i));
        }
    }
    return Error{};
}

} // namespace chilldkg
} // namespace secp256k1
