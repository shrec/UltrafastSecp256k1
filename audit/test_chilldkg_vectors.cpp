// ============================================================================
// ChillDKG (distributed key generation for FROST) -- reference vectors,
// negative fixtures and ChillDKG -> BIP-445 -> BIP340 end-to-end (CAAS module)
// ============================================================================
//
// Module id: chilldkg_vectors (section standard_vectors, advisory=false,
// CPU-only). Built with SECP256K1_BUILD_FROST (row under SECP256K1_HAS_FROST).
//
// SPEC: "ChillDKG: Distributed Key Generation for FROST", Status DRAFT,
// Version 0.3.0-dev, Requires: 445 (Tim Ruffing, Jonas Nick, Illia Melnyk,
// Mariia Zhvanko, Sivaram Dhakshinamoorthy). A DRAFT can still change; this
// module pins the exact revision below.
//
// REFERENCE VECTORS (embedded VERBATIM, every file, every case):
//   Source : https://github.com/BlockstreamResearch/bip-frost-dkg
//            (README.md = the BIP text, chilldkg_ref/ = reference
//            implementation, vectors/*.json = the test vectors)
//   Commit : 6d02583c7c251125f88552915b70380816a6e6e6
//   License: vectors MIT OR CC0-1.0 (vectors/COPYING); reference code MIT;
//            BIP text CC0-1.0.
//   Embedded by ci/gen_chilldkg_vectors.py into audit/chilldkg_vectors.h,
//   which records the path, size and SHA-256 of every file; the bytes are
//   re-hashed at run time, so the embedded copy cannot drift.
//
// Every case of every file runs through BOTH the C++ API
// (secp256k1::chilldkg) and the C ABI (ufsecp_chilldkg_*): valid cases must
// reproduce the expected bytes exactly; error cases must fail with the
// reference's exception type, the reference's culprit (participantId /
// participantId1 / participantId2) and the reference's message where the
// vector has one -- for the C ABI through the fault kind / ids and
// ufsecp_last_error_msg(). The only cases not executed are the files'
// inputValidationErrorTestCases whose argument has a wrong FIXED size (a
// 16-byte host key, a 63-byte signature, ...): the files state that
// implementations whose types rule such arguments out may skip them; the
// fixed-size C++ arrays and the ABI's fixed-size buffers rule them out. The
// test asserts that every skipped case is of exactly that kind and that
// executed + skipped == totalTests for every file.
//
// NEGATIVE / PROPERTY FIXTURES (this file):
//   [N1] tampered share: participant_step2 reports
//        UnknownFaultyParticipantOrCoordinatorError and
//        participant_investigate blames the tampering participant (C++ + ABI)
//   [N2] tampered certificate: rejected by participant_finalize
//        (FaultyCoordinatorError), coordinator_finalize blames the signer,
//        recovery rejects it (RecoveryDataError)
//   [N3] wrong session parameters: params_hash differs on t / order; a cmsg1
//        of a session with another t is rejected; recovery acks are refused
//        for mismatched params
//   [N4] reused session refused: every state is single use (C++ and ABI);
//        the ABI zeroes the consumed buffer
//   [N5] C++ vs C ABI parity of every state / message, NULL arguments,
//        BUF_TOO_SMALL before consumption
//   [N6] failure clears every output (C++ and ABI)
//   [N7] hostile lengths: recovery data with t = 2^32 - 1, n > 128, huge
//        message counts -> spec errors, no out-of-bounds read
//   [N8] ABI zero counts / zero lengths (n = 0, n_pmsgs = 0, n_pmsgs2 = 0,
//        n_acks = 0, empty recovery data) and invalid content (malformed
//        commitment, tampered recovery data, tampered acknowledgment), each
//        with its exact spec fault / culprit and zeroed outputs
//   [E2E] n = 3, t = 2 ChillDKG -> threshold info validated by
//        bip445::ValidateThresholdInfo -> BIP-445 signing by every 2-subset
//        -> schnorr_verify (C++ and ufsecp_schnorr_verify); recover
//        reproduces every secret share; recovery acknowledgments verify.
// ============================================================================

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "secp256k1/bip445.hpp"
#include "secp256k1/chilldkg.hpp"
#include "secp256k1/schnorr.hpp"
#include "secp256k1/sha256.hpp"
#include "ufsecp/ufsecp.h"

#include "chilldkg_vectors.h"

namespace cdkg = secp256k1::chilldkg;
namespace b445 = secp256k1::bip445;

static int g_pass = 0, g_fail = 0;

#include "audit_check.hpp"

namespace {

// ---------------------------------------------------------------------------
// Minimal JSON reader (objects, arrays, strings without escapes, integers,
// true / false / null) -- enough for the vector files, which contain no
// escape sequences (the generator rejects anything else).
// ---------------------------------------------------------------------------
struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj };
    Kind kind = Null;
    bool b = false;
    long long num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::string> keys;
    std::vector<Json> vals;

    const Json& operator[](const char* key) const {
        static const Json null_json;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return vals[i];
        }
        return null_json;
    }
    const Json& operator[](std::size_t i) const { return arr[i]; }
    bool is_null() const { return kind == Null; }
    bool has(const char* key) const {
        for (const auto& k : keys) {
            if (k == key) return true;
        }
        return false;
    }
    std::size_t size() const { return arr.size(); }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    bool parse(Json& out) {
        pos_ = 0;
        if (!value(out)) return false;
        ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    std::size_t pos_ = 0;

    void ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' ||
                                    s_[pos_] == '\t')) {
            ++pos_;
        }
    }
    bool lit(const char* w) {
        std::size_t const n = std::strlen(w);
        if (s_.compare(pos_, n, w) != 0) return false;
        pos_ += n;
        return true;
    }
    bool string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        std::size_t const start = pos_;
        while (pos_ < s_.size() && s_[pos_] != '"') {
            if (s_[pos_] == '\\') return false;
            ++pos_;
        }
        if (pos_ >= s_.size()) return false;
        out.assign(s_, start, pos_ - start);
        ++pos_;
        return true;
    }
    bool value(Json& out) {
        ws();
        if (pos_ >= s_.size()) return false;
        char const c = s_[pos_];
        if (c == '{') {
            out.kind = Json::Obj;
            ++pos_;
            ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            for (;;) {
                ws();
                std::string key;
                if (!string(key)) return false;
                ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                Json v;
                if (!value(v)) return false;
                out.keys.push_back(std::move(key));
                out.vals.push_back(std::move(v));
                ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                return false;
            }
        }
        if (c == '[') {
            out.kind = Json::Arr;
            ++pos_;
            ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            for (;;) {
                Json v;
                if (!value(v)) return false;
                out.arr.push_back(std::move(v));
                ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                return false;
            }
        }
        if (c == '"') {
            out.kind = Json::Str;
            return string(out.str);
        }
        if (lit("true")) { out.kind = Json::Bool; out.b = true; return true; }
        if (lit("false")) { out.kind = Json::Bool; out.b = false; return true; }
        if (lit("null")) { out.kind = Json::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            bool neg = false;
            if (c == '-') { neg = true; ++pos_; }
            long long v = 0;
            std::size_t digits = 0;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
                v = v * 10 + (s_[pos_] - '0');
                ++pos_;
                ++digits;
            }
            if (digits == 0) return false;
            out.kind = Json::Num;
            out.num = neg ? -v : v;
            return true;
        }
        return false;
    }
};

std::string hex_of(const std::uint8_t* p, std::size_t n) {
    static const char* const kHex = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (std::size_t i = 0; i < n; ++i) {
        s[2 * i] = kHex[p[i] >> 4];
        s[2 * i + 1] = kHex[p[i] & 0xF];
    }
    return s;
}

std::string lower(std::string s) {
    for (auto& ch : s) {
        if (ch >= 'A' && ch <= 'F') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return s;
}

bool hex_eq(const std::uint8_t* p, std::size_t n, const std::string& want) {
    return hex_of(p, n) == lower(want);
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::vector<std::uint8_t> unhex(const std::string& h) {
    std::vector<std::uint8_t> out(h.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
        int const hi = hex_nibble(h[2 * i]);
        int const lo = hex_nibble(h[2 * i + 1]);
        out[i] = static_cast<std::uint8_t>(((hi < 0 ? 0 : hi) << 4) | (lo < 0 ? 0 : lo));
    }
    return out;
}

template <std::size_t N>
std::array<std::uint8_t, N> arr_of(const std::string& h) {
    std::array<std::uint8_t, N> out{};
    auto const v = unhex(h);
    std::memcpy(out.data(), v.data(), v.size() < N ? v.size() : N);
    return out;
}

bool all_zero(const std::uint8_t* p, std::size_t n) {
    std::uint8_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) acc = static_cast<std::uint8_t>(acc | p[i]);
    return acc == 0;
}

bool load_vector_file(const char* const* lines, std::size_t n_lines, const char* sha_hex,
                      std::size_t size, const char* name, Json& out) {
    std::string text;
    for (std::size_t i = 0; i < n_lines; ++i) text += lines[i];
    auto const digest = secp256k1::SHA256::hash(text.data(), text.size());
    bool const sha_ok = hex_of(digest.data(), digest.size()) == sha_hex && text.size() == size;
    CHECK(sha_ok, std::string("embedded ") + name + " matches the pinned upstream size and SHA-256");
    JsonParser parser(text);
    bool const parsed = parser.parse(out);
    CHECK(parsed, std::string("embedded ") + name + " parses");
    return sha_ok && parsed;
}

// ---------------------------------------------------------------------------
// Expectations
// ---------------------------------------------------------------------------
struct Want {
    std::string type;
    bool has_pid = false;
    std::uint32_t pid = 0;
    bool has_pid2 = false;
    std::uint32_t pid1 = 0;
    std::uint32_t pid2 = 0;
    bool has_message = false;
    std::string message;
};

Want want_of(const Json& e) {
    Want w;
    w.type = e["type"].str;
    if (e.has("participantId")) {
        w.has_pid = true;
        w.pid = static_cast<std::uint32_t>(e["participantId"].num);
    }
    if (e.has("participantId1")) {
        w.has_pid2 = true;
        w.pid1 = static_cast<std::uint32_t>(e["participantId1"].num);
        w.pid2 = static_cast<std::uint32_t>(e["participantId2"].num);
    }
    if (e.has("message")) {
        w.has_message = true;
        w.message = e["message"].str;
    }
    return w;
}

std::uint32_t kind_of_type(const std::string& type) {
    if (type == "HostSeckeyError") return UFSECP_CHILLDKG_FAULT_HOSTSECKEY;
    if (type == "InvalidHostPubkeyError") return UFSECP_CHILLDKG_FAULT_INVALID_HOSTPUBKEY;
    if (type == "DuplicateHostPubkeyError") return UFSECP_CHILLDKG_FAULT_DUPLICATE_HOSTPUBKEY;
    if (type == "ThresholdOrCountError") return UFSECP_CHILLDKG_FAULT_THRESHOLD_OR_COUNT;
    if (type == "RandomnessError") return UFSECP_CHILLDKG_FAULT_RANDOMNESS;
    if (type == "LengthDoesNotMatchParamsError") return UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS;
    if (type == "FaultyParticipantError") return UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT;
    if (type == "FaultyParticipantOrCoordinatorError") {
        return UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT_OR_COORDINATOR;
    }
    if (type == "FaultyCoordinatorError") return UFSECP_CHILLDKG_FAULT_FAULTY_COORDINATOR;
    if (type == "UnknownFaultyParticipantOrCoordinatorError") {
        return UFSECP_CHILLDKG_FAULT_UNKNOWN_FAULTY_PARTICIPANT_OR_COORDINATOR;
    }
    if (type == "RecoveryDataError") return UFSECP_CHILLDKG_FAULT_RECOVERY_DATA;
    if (type == "InvalidRecoveryAckError") return UFSECP_CHILLDKG_FAULT_INVALID_RECOVERY_ACK;
    return 0xFFFFFFFFu;
}

bool cpp_matches(const cdkg::Error& got, const Want& w) {
    if (got.ok() || w.type != cdkg::StatusName(got.status)) return false;
    if (w.has_pid && got.participant_id != w.pid) return false;
    if (w.has_pid2 && (got.participant_id != w.pid1 || got.participant_id2 != w.pid2)) return false;
    // The reference's message where the vector has one; none otherwise.
    if (w.has_message ? (w.message != got.message) : (std::string(got.message) != "")) return false;
    return true;
}

bool abi_matches(ufsecp_ctx* ctx, ufsecp_error_t rc, const ufsecp_chilldkg_fault& f, const Want& w) {
    if (rc == UFSECP_OK) return false;
    if (f.kind != kind_of_type(w.type)) return false;
    if (w.has_pid && f.participant_id != w.pid) return false;
    if (w.has_pid2 && (f.participant_id != w.pid1 || f.participant_id2 != w.pid2)) return false;
    std::string const msg = ufsecp_last_error_msg(ctx);
    if (w.has_message) return msg == w.message;
    // Without a reference message the ABI reports the exception class name.
    return msg == w.type;
}

std::string label_of(const char* file, const Json& group, const char* kind, const Json& tc) {
    std::string g = group.has("tgId") ? group["tgId"].str : std::string("-");
    return std::string(file) + " " + g + " " + kind + " tc " + std::to_string(tc["tcId"].num);
}

// Per-file bookkeeping: executed + skipped must equal totalTests.
struct Tally {
    long long executed = 0;
    long long skipped = 0;
};

// A wrong-FIXED-size argument (the only kind of case the files allow to skip).
bool fixed_size_violation(const Json& tc, const Json& group) {
    for (const char* key : {"hostseckey", "random", "auxRand"}) {
        const Json& v = tc[key];
        if (v.kind == Json::Str && v.str.size() != 64) return true;
    }
    struct PoolRef { const char* idx; const char* pool; std::size_t hexlen; };
    for (const PoolRef& r : {PoolRef{"pmsg2Indices", "pmsg2Pool", 128}, PoolRef{"ackSigIndices", "ackSigPool", 128}}) {
        if (!tc.has(r.idx)) continue;
        for (const auto& i : tc[r.idx].arr) {
            if (group[r.pool][static_cast<std::size_t>(i.num)].str.size() != r.hexlen) return true;
        }
    }
    return false;
}

void note_skip(Tally& tally, const Json& tc, const Json& group, const std::string& lbl) {
    ++tally.skipped;
    CHECK(tc["expectedError"]["type"].str == "ValueError" && fixed_size_violation(tc, group),
          lbl + " skipped: a wrong fixed-size argument the types rule out (ValueError)");
}

void check_total(const char* file, const Json& root, const Tally& tally) {
    CHECK(tally.executed + tally.skipped == root["totalTests"].num,
          std::string(file) + ": executed (" + std::to_string(tally.executed) + ") + skipped (" +
              std::to_string(tally.skipped) + ") == totalTests (" +
              std::to_string(root["totalTests"].num) + ")");
}

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------
cdkg::SessionParams params_of(const Json& j) {
    cdkg::SessionParams p;
    p.t = static_cast<std::uint32_t>(j["t"].num);
    for (const auto& h : j["hostpubkeys"].arr) p.hostpubkeys.push_back(arr_of<33>(h.str));
    return p;
}

std::vector<std::uint8_t> flat_pubkeys(const cdkg::SessionParams& p) {
    std::vector<std::uint8_t> out;
    for (const auto& pk : p.hostpubkeys) out.insert(out.end(), pk.begin(), pk.end());
    if (out.empty()) out.push_back(0);
    return out;
}

bool tn_valid(const cdkg::SessionParams& p) {
    return p.t >= 1 && p.t <= p.hostpubkeys.size() && p.hostpubkeys.size() <= 128;
}

// Capacity for an ABI output that depends on (t, n): exact when the
// parameters are valid, a generous bound otherwise (the call fails first).
std::size_t cap_or(bool valid, std::size_t exact) {
    return valid ? exact : std::size_t{1} << 16;
}

struct FlatMsgs {
    std::vector<std::uint8_t> data;
    std::vector<std::size_t> lens;
    const std::uint8_t* ptr() const { return data.empty() ? reinterpret_cast<const std::uint8_t*>("") : data.data(); }
    const std::size_t* lens_ptr() const { static const std::size_t z = 0; return lens.empty() ? &z : lens.data(); }
};

FlatMsgs flat_msgs(const std::vector<cdkg::Bytes>& msgs) {
    FlatMsgs f;
    for (const auto& m : msgs) {
        f.data.insert(f.data.end(), m.begin(), m.end());
        f.lens.push_back(m.size());
    }
    return f;
}

std::vector<cdkg::Bytes> pool_select(const Json& pool, const Json& indices) {
    std::vector<cdkg::Bytes> out;
    for (const auto& i : indices.arr) out.push_back(unhex(pool[static_cast<std::size_t>(i.num)].str));
    return out;
}

std::vector<cdkg::Signature> sigs_select(const Json& pool, const Json& indices) {
    std::vector<cdkg::Signature> out;
    for (const auto& i : indices.arr) out.push_back(arr_of<64>(pool[static_cast<std::size_t>(i.num)].str));
    return out;
}

std::vector<std::uint8_t> flat_sigs(const std::vector<cdkg::Signature>& s) {
    std::vector<std::uint8_t> out;
    for (const auto& x : s) out.insert(out.end(), x.begin(), x.end());
    if (out.empty()) out.push_back(0);
    return out;
}

bool info_matches(const cdkg::ThresholdInfo& info, const Json& want) {
    if (info.t != static_cast<std::uint32_t>(want["t"].num)) return false;
    if (!hex_eq(info.thresh_pk.data(), 33, want["threshPk"].str)) return false;
    if (info.pubshares.size() != want["pubshares"].size()) return false;
    for (std::size_t i = 0; i < info.pubshares.size(); ++i) {
        if (!hex_eq(info.pubshares[i].data(), 33, want["pubshares"][i].str)) return false;
    }
    return true;
}

bool flat_info_matches(std::uint32_t t, const std::uint8_t* tpk, const std::uint8_t* pubs, std::size_t n,
                       const Json& want) {
    if (t != static_cast<std::uint32_t>(want["t"].num) || n != want["pubshares"].size()) return false;
    if (!hex_eq(tpk, 33, want["threshPk"].str)) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!hex_eq(pubs + 33 * i, 33, want["pubshares"][i].str)) return false;
    }
    return true;
}

// C++ and ABI participant_step1 (the ABI's state must equal the C++ state).
struct Step1Out {
    cdkg::Error err;
    cdkg::ParticipantState1 st;
    cdkg::Bytes pmsg1;
};

Step1Out step1(const cdkg::HostSeckey& sk, const cdkg::SessionParams& p, const cdkg::Bytes32& rnd) {
    Step1Out o;
    o.err = cdkg::ParticipantStep1(sk, p, rnd, o.st, o.pmsg1);
    return o;
}

struct AbiStep1 {
    ufsecp_error_t rc = UFSECP_OK;
    ufsecp_chilldkg_fault fault{};
    std::vector<std::uint8_t> state1;
    std::vector<std::uint8_t> pmsg1;
};

AbiStep1 abi_step1(ufsecp_ctx* ctx, const std::array<std::uint8_t, 32>& sk, const cdkg::SessionParams& p,
                   const std::array<std::uint8_t, 32>& rnd) {
    AbiStep1 o;
    bool const v = tn_valid(p);
    std::size_t const n = p.hostpubkeys.size();
    o.state1.assign(cap_or(v, UFSECP_CHILLDKG_STATE1_LEN(n)), 0xAA);
    o.pmsg1.assign(cap_or(v, UFSECP_CHILLDKG_PMSG1_LEN(p.t, n)), 0xAA);
    auto const pk = flat_pubkeys(p);
    o.rc = ufsecp_chilldkg_participant_step1(ctx, sk.data(), pk.data(), n, p.t, rnd.data(), o.state1.data(),
                                             o.state1.size(), o.pmsg1.data(), o.pmsg1.size(), &o.fault);
    return o;
}

// ---------------------------------------------------------------------------
// [1] hostpubkey_gen
// ---------------------------------------------------------------------------
void run_hostpubkey_gen(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [1] hostpubkey_gen_vectors.json\n");
    const char* f = "hostpubkey_gen";
    Tally tally;
    for (const auto& tc : root["validTestCases"].arr) {
        std::string const lbl = label_of(f, root, "valid", tc);
        auto const sk = arr_of<32>(tc["hostseckey"].str);
        cdkg::HostPubkey pk{};
        CHECK(cdkg::HostpubkeyGen(sk, pk).ok() && hex_eq(pk.data(), 33, tc["expectedHostpubkey"].str),
              lbl + " C++ hostpubkey");
        std::uint8_t apk[33];
        CHECK(ufsecp_chilldkg_hostpubkey_gen(ctx, sk.data(), apk) == UFSECP_OK &&
                  hex_eq(apk, 33, tc["expectedHostpubkey"].str),
              lbl + " ABI hostpubkey");
        ++tally.executed;
    }
    for (const auto& tc : root["errorTestCases"].arr) {
        std::string const lbl = label_of(f, root, "error", tc);
        Want const w = want_of(tc["expectedError"]);
        auto const sk = arr_of<32>(tc["hostseckey"].str);
        cdkg::HostPubkey pk{};
        pk.fill(0xAA);
        CHECK(cpp_matches(cdkg::HostpubkeyGen(sk, pk), w) && all_zero(pk.data(), 33), lbl + " C++ error");
        std::uint8_t apk[33];
        std::memset(apk, 0xAA, sizeof(apk));
        ufsecp_error_t const rc = ufsecp_chilldkg_hostpubkey_gen(ctx, sk.data(), apk);
        CHECK(rc == UFSECP_ERR_BAD_KEY && all_zero(apk, 33), lbl + " ABI error (BAD_KEY, zeroed)");
        ++tally.executed;
    }
    for (const auto& tc : root["inputValidationErrorTestCases"].arr) {
        note_skip(tally, tc, root, label_of(f, root, "input", tc));
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [2] params_hash
// ---------------------------------------------------------------------------
void run_params_hash(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [2] params_hash_vectors.json\n");
    const char* f = "params_hash";
    Tally tally;
    for (const char* kind : {"validTestCases", "errorTestCases"}) {
        bool const valid = std::string(kind) == "validTestCases";
        for (const auto& tc : root[kind].arr) {
            std::string const lbl = label_of(f, root, valid ? "valid" : "error", tc);
            cdkg::SessionParams const p = params_of(tc["params"]);
            cdkg::Bytes32 h{};
            cdkg::Error const e = cdkg::ParamsHash(p, h);
            auto const pk = flat_pubkeys(p);
            std::uint8_t ah[32];
            ufsecp_chilldkg_fault fault{};
            ufsecp_error_t const rc =
                ufsecp_chilldkg_params_hash(ctx, pk.data(), p.hostpubkeys.size(), p.t, ah, &fault);
            if (valid) {
                CHECK(e.ok() && hex_eq(h.data(), 32, tc["expectedParamsHash"].str), lbl + " C++ hash");
                CHECK(rc == UFSECP_OK && hex_eq(ah, 32, tc["expectedParamsHash"].str), lbl + " ABI hash");
            } else {
                Want const w = want_of(tc["expectedError"]);
                CHECK(cpp_matches(e, w) && all_zero(h.data(), 32), lbl + " C++ error");
                CHECK(abi_matches(ctx, rc, fault, w) && all_zero(ah, 32), lbl + " ABI error");
            }
            ++tally.executed;
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [3] participant_step1
// ---------------------------------------------------------------------------
void run_participant_step1(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [3] participant_step1_vectors.json\n");
    const char* f = "participant_step1";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                cdkg::SessionParams const p = params_of(tc["params"]);
                auto const sk = arr_of<32>(tc["hostseckey"].str);
                auto const rnd = arr_of<32>(tc["random"].str);
                Step1Out const c = step1(sk, p, rnd);
                AbiStep1 const a = abi_step1(ctx, sk, p, rnd);
                if (valid) {
                    CHECK(c.err.ok() && hex_eq(c.pmsg1.data(), c.pmsg1.size(), tc["expectedPmsg1"].str),
                          lbl + " C++ pmsg1");
                    CHECK(a.rc == UFSECP_OK && hex_eq(a.pmsg1.data(), a.pmsg1.size(), tc["expectedPmsg1"].str),
                          lbl + " ABI pmsg1");
                    CHECK(a.state1.size() == c.st.bytes.size() &&
                              std::memcmp(a.state1.data(), c.st.bytes.data(), a.state1.size()) == 0,
                          lbl + " [N5] ABI state1 == C++ state1");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(c.err, w) && c.st.bytes.empty() && c.pmsg1.empty(), lbl + " C++ error");
                    CHECK(abi_matches(ctx, a.rc, a.fault, w) && all_zero(a.state1.data(), a.state1.size()) &&
                              all_zero(a.pmsg1.data(), a.pmsg1.size()),
                          lbl + " ABI error, outputs zeroed");
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// participant_step2 helpers (C++ and ABI)
// ---------------------------------------------------------------------------
struct Step2Out {
    cdkg::Error err;
    cdkg::ParticipantState2 st2;
    cdkg::Signature pmsg2{};
    cdkg::InvestigationData inv;
};

Step2Out step2_cpp(const cdkg::HostSeckey& sk, cdkg::ParticipantState1& st1, const cdkg::Bytes& cmsg1,
                   const cdkg::Bytes32& aux) {
    Step2Out o;
    o.err = cdkg::ParticipantStep2(sk, st1, cmsg1, aux, o.st2, o.pmsg2, &o.inv);
    return o;
}

struct AbiStep2 {
    ufsecp_error_t rc = UFSECP_OK;
    ufsecp_chilldkg_fault fault{};
    std::vector<std::uint8_t> state1;  // the consumed copy (must be zero after)
    std::vector<std::uint8_t> state2;
    std::uint8_t pmsg2[64];
    std::vector<std::uint8_t> inv;
};

AbiStep2 step2_abi(ufsecp_ctx* ctx, const cdkg::HostSeckey& sk, const cdkg::Bytes& state1_bytes,
                   const cdkg::SessionParams& p, const cdkg::Bytes& cmsg1, const cdkg::Bytes32& aux) {
    AbiStep2 o;
    o.state1 = state1_bytes;
    std::size_t const n = p.hostpubkeys.size();
    o.state2.assign(UFSECP_CHILLDKG_STATE2_LEN(p.t, n), 0xAA);
    o.inv.assign(UFSECP_CHILLDKG_INVDATA_LEN(n), 0xAA);
    std::memset(o.pmsg2, 0xAA, sizeof(o.pmsg2));
    o.rc = ufsecp_chilldkg_participant_step2(ctx, sk.data(), o.state1.data(), o.state1.size(),
                                             cmsg1.empty() ? nullptr : cmsg1.data(), cmsg1.size(),
                                             aux.data(), o.state2.data(), o.state2.size(), o.pmsg2,
                                             o.inv.data(), o.inv.size(), &o.fault);
    return o;
}

// ---------------------------------------------------------------------------
// [4] participant_step2
// ---------------------------------------------------------------------------
void run_participant_step2(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [4] participant_step2_vectors.json\n");
    const char* f = "participant_step2";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        cdkg::SessionParams const p = params_of(g["params"]);
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                auto const gsk = arr_of<32>(g["hostseckey"].str);
                auto const sk = tc.has("hostseckey") ? arr_of<32>(tc["hostseckey"].str) : gsk;
                auto const rnd = arr_of<32>((tc.has("random") ? tc["random"] : g["random"]).str);
                auto const aux = arr_of<32>((tc.has("auxRand") ? tc["auxRand"] : g["auxRand"]).str);
                // Valid cases re-derive state1 from the case values; error
                // cases use the group's state1 (harness description).
                Step1Out s1 = step1(valid ? sk : gsk, p, rnd);
                const Json& want_pmsg1 = tc.has("pmsg1") ? tc["pmsg1"] : g["pmsg1"];
                CHECK(s1.err.ok() && hex_eq(s1.pmsg1.data(), s1.pmsg1.size(), want_pmsg1.str),
                      lbl + " setup: pmsg1 matches");
                cdkg::Bytes const st1_bytes = s1.st.bytes;
                cdkg::Bytes const cmsg1 = unhex(tc["cmsg1"].str);
                Step2Out const c = step2_cpp(sk, s1.st, cmsg1, aux);
                CHECK(s1.st.bytes.empty(), lbl + " [N4] C++ state1 consumed");
                AbiStep2 const a = step2_abi(ctx, sk, st1_bytes, p, cmsg1, aux);
                CHECK(all_zero(a.state1.data(), a.state1.size()), lbl + " [N4] ABI state1 zeroed");
                if (valid) {
                    CHECK(c.err.ok() && hex_eq(c.pmsg2.data(), 64, tc["expectedPmsg2"].str), lbl + " C++ pmsg2");
                    CHECK(a.rc == UFSECP_OK && hex_eq(a.pmsg2, 64, tc["expectedPmsg2"].str), lbl + " ABI pmsg2");
                    CHECK(a.state2.size() == c.st2.bytes.size() &&
                              std::memcmp(a.state2.data(), c.st2.bytes.data(), a.state2.size()) == 0,
                          lbl + " [N5] ABI state2 == C++ state2");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(c.err, w) && c.st2.bytes.empty() && all_zero(c.pmsg2.data(), 64),
                          lbl + " C++ error (" + c.err.message + ")");
                    CHECK(abi_matches(ctx, a.rc, a.fault, w) && all_zero(a.state2.data(), a.state2.size()) &&
                              all_zero(a.pmsg2, 64),
                          lbl + " ABI error, outputs zeroed");
                    bool const unknown = w.type == "UnknownFaultyParticipantOrCoordinatorError";
                    CHECK(unknown ? (!c.inv.bytes.empty() && a.inv.size() == c.inv.bytes.size() &&
                                     std::memcmp(a.inv.data(), c.inv.bytes.data(), a.inv.size()) == 0)
                                  : (c.inv.bytes.empty() && all_zero(a.inv.data(), a.inv.size())),
                          lbl + " investigation data only on UnknownFaulty..., C++ == ABI");
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [5] participant_finalize
// ---------------------------------------------------------------------------
void run_participant_finalize(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [5] participant_finalize_vectors.json\n");
    const char* f = "participant_finalize";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        cdkg::SessionParams const p = params_of(g["params"]);
        std::size_t const n = p.hostpubkeys.size();
        cdkg::Bytes const cmsg1 = unhex(g["cmsg1"].str);
        auto const aux = arr_of<32>(g["auxRand"].str);
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                auto const sk = arr_of<32>((tc.has("hostseckey") ? tc["hostseckey"] : g["hostseckey"]).str);
                auto const rnd = arr_of<32>((tc.has("random") ? tc["random"] : g["random"]).str);
                Step1Out s1 = step1(sk, p, rnd);
                CHECK(s1.err.ok() && hex_eq(s1.pmsg1.data(), s1.pmsg1.size(),
                                            (tc.has("pmsg1") ? tc["pmsg1"] : g["pmsg1"]).str),
                      lbl + " setup: pmsg1 matches");
                Step2Out s2 = step2_cpp(sk, s1.st, cmsg1, aux);
                CHECK(s2.err.ok() && hex_eq(s2.pmsg2.data(), 64, (tc.has("pmsg2") ? tc["pmsg2"] : g["pmsg2"]).str),
                      lbl + " setup: pmsg2 matches");
                cdkg::Bytes const st2_bytes = s2.st2.bytes;
                cdkg::Bytes const cmsg2 = unhex(tc["cmsg2"].str);
                cdkg::Bytes32 share{};
                share.fill(0xAA);
                cdkg::ThresholdInfo info;
                cdkg::Bytes rd;
                cdkg::Error const e = cdkg::ParticipantFinalize(s2.st2, cmsg2, share, info, rd);
                CHECK(s2.st2.bytes.empty(), lbl + " [N4] C++ state2 consumed");
                // ABI
                std::vector<std::uint8_t> ast2(st2_bytes);
                std::uint8_t ashare[32];
                std::uint8_t atpk[33];
                std::vector<std::uint8_t> apubs(33 * n, 0xAA);
                std::vector<std::uint8_t> ard(UFSECP_CHILLDKG_RECOVERY_DATA_LEN(p.t, n), 0xAA);
                std::memset(ashare, 0xAA, 32);
                std::memset(atpk, 0xAA, 33);
                ufsecp_chilldkg_fault fault{};
                ufsecp_error_t const rc = ufsecp_chilldkg_participant_finalize(
                    ctx, ast2.data(), ast2.size(), cmsg2.empty() ? nullptr : cmsg2.data(), cmsg2.size(),
                    ashare, atpk, apubs.data(), apubs.size(), ard.data(), ard.size(), &fault);
                CHECK(all_zero(ast2.data(), ast2.size()), lbl + " [N4] ABI state2 zeroed");
                if (valid) {
                    const Json& want = tc["expectedOutput"];
                    CHECK(e.ok() && hex_eq(share.data(), 32, want["secshare"].str) &&
                              info_matches(info, want["thresholdInfo"]) &&
                              hex_eq(rd.data(), rd.size(), want["recoveryData"].str),
                          lbl + " C++ secshare / threshold info / recovery data");
                    CHECK(rc == UFSECP_OK && hex_eq(ashare, 32, want["secshare"].str) &&
                              flat_info_matches(p.t, atpk, apubs.data(), n, want["thresholdInfo"]) &&
                              hex_eq(ard.data(), ard.size(), want["recoveryData"].str),
                          lbl + " ABI secshare / threshold info / recovery data");
                    // The output is exactly what BIP-445 consumes.
                    std::vector<std::optional<b445::PlainPk>> ps(info.pubshares.begin(), info.pubshares.end());
                    CHECK(b445::ValidateThresholdInfo(info.t, info.thresh_pk, ps).ok(),
                          lbl + " threshold info passes bip445::ValidateThresholdInfo");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(e, w) && all_zero(share.data(), 32) && info.pubshares.empty() && rd.empty(),
                          lbl + " C++ error, outputs cleared");
                    CHECK(abi_matches(ctx, rc, fault, w) && all_zero(ashare, 32) && all_zero(atpk, 33) &&
                              all_zero(apubs.data(), apubs.size()) && all_zero(ard.data(), ard.size()),
                          lbl + " ABI error, outputs zeroed");
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [6] participant_investigate
// ---------------------------------------------------------------------------
void run_participant_investigate(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [6] participant_investigate_vectors.json\n");
    const char* f = "participant_investigate";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        cdkg::SessionParams const p = params_of(g["params"]);
        auto const sk = arr_of<32>(g["hostseckey"].str);
        auto const rnd = arr_of<32>(g["random"].str);
        auto const aux = arr_of<32>(g["auxRand"].str);
        for (const auto& tc : g["errorTestCases"].arr) {
            std::string const lbl = label_of(f, g, "error", tc);
            Step1Out s1 = step1(sk, p, rnd);
            CHECK(s1.err.ok() && hex_eq(s1.pmsg1.data(), s1.pmsg1.size(), g["pmsg1"].str),
                  lbl + " setup: pmsg1 matches");
            cdkg::Bytes const st1_bytes = s1.st.bytes;
            cdkg::Bytes const cmsg1 = unhex(g["cmsg1Pool"][static_cast<std::size_t>(tc["cmsg1Index"].num)].str);
            Step2Out s2 = step2_cpp(sk, s1.st, cmsg1, aux);
            CHECK(s2.err.status == cdkg::Status::UnknownFaultyParticipantOrCoordinator && !s2.inv.bytes.empty(),
                  lbl + " setup: participant_step2 raises UnknownFaultyParticipantOrCoordinatorError");
            AbiStep2 a2 = step2_abi(ctx, sk, st1_bytes, p, cmsg1, aux);
            CHECK(a2.fault.kind == UFSECP_CHILLDKG_FAULT_UNKNOWN_FAULTY_PARTICIPANT_OR_COORDINATOR,
                  lbl + " setup: ABI participant_step2 reports UNKNOWN_FAULTY...");
            cdkg::Bytes const cinv = unhex(tc["cinvMsg"].str);
            Want const w = want_of(tc["expectedError"]);
            cdkg::Error const e = cdkg::ParticipantInvestigate(s2.inv, cinv);
            CHECK(cpp_matches(e, w), lbl + " C++ verdict (" + e.message + ")");
            CHECK(s2.inv.bytes.empty(), lbl + " [N4] C++ investigation data consumed");
            ufsecp_chilldkg_fault fault{};
            ufsecp_error_t const rc = ufsecp_chilldkg_participant_investigate(
                ctx, a2.inv.data(), a2.inv.size(), cinv.empty() ? nullptr : cinv.data(), cinv.size(), &fault);
            CHECK(abi_matches(ctx, rc, fault, w), lbl + " ABI verdict");
            CHECK(all_zero(a2.inv.data(), a2.inv.size()), lbl + " [N4] ABI investigation data zeroed");
            ++tally.executed;
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [7] coordinator_step1
// ---------------------------------------------------------------------------
void run_coordinator_step1(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [7] coordinator_step1_vectors.json\n");
    const char* f = "coordinator_step1";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                cdkg::SessionParams const p = params_of(tc["params"]);
                std::vector<cdkg::Bytes> const msgs = pool_select(g["pmsg1Pool"], tc["pmsg1Indices"]);
                cdkg::CoordinatorState st;
                cdkg::Bytes cmsg1;
                cdkg::Error const e = cdkg::CoordinatorStep1(msgs, p, st, cmsg1);
                FlatMsgs const fm = flat_msgs(msgs);
                bool const v = tn_valid(p);
                std::size_t const n = p.hostpubkeys.size();
                std::vector<std::uint8_t> ast(cap_or(v, UFSECP_CHILLDKG_CSTATE_LEN(p.t, n)), 0xAA);
                std::vector<std::uint8_t> acm(cap_or(v, UFSECP_CHILLDKG_CMSG1_LEN(p.t, n)), 0xAA);
                auto const pk = flat_pubkeys(p);
                ufsecp_chilldkg_fault fault{};
                ufsecp_error_t const rc = ufsecp_chilldkg_coordinator_step1(
                    ctx, pk.data(), n, p.t, fm.ptr(), fm.lens_ptr(), msgs.size(), ast.data(), ast.size(),
                    acm.data(), acm.size(), &fault);
                if (valid) {
                    CHECK(e.ok() && hex_eq(cmsg1.data(), cmsg1.size(), tc["expectedCmsg1"].str), lbl + " C++ cmsg1");
                    CHECK(rc == UFSECP_OK && hex_eq(acm.data(), acm.size(), tc["expectedCmsg1"].str), lbl + " ABI cmsg1");
                    CHECK(ast.size() == st.bytes.size() && std::memcmp(ast.data(), st.bytes.data(), ast.size()) == 0,
                          lbl + " [N5] ABI cstate == C++ cstate");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(e, w) && st.bytes.empty() && cmsg1.empty(), lbl + " C++ error");
                    CHECK(abi_matches(ctx, rc, fault, w) && all_zero(ast.data(), ast.size()) &&
                              all_zero(acm.data(), acm.size()),
                          lbl + " ABI error, outputs zeroed");
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [8] coordinator_finalize
// ---------------------------------------------------------------------------
void run_coordinator_finalize(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [8] coordinator_finalize_vectors.json\n");
    const char* f = "coordinator_finalize";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        cdkg::SessionParams const p = params_of(g["params"]);
        std::size_t const n = p.hostpubkeys.size();
        std::vector<cdkg::Bytes> pmsgs1;
        for (const auto& m : g["pmsgs1"].arr) pmsgs1.push_back(unhex(m.str));
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                cdkg::CoordinatorState st;
                cdkg::Bytes cmsg1;
                CHECK(cdkg::CoordinatorStep1(pmsgs1, p, st, cmsg1).ok() &&
                          hex_eq(cmsg1.data(), cmsg1.size(), g["cmsg1"].str),
                      lbl + " setup: coordinator_step1 cmsg1 matches");
                cdkg::Bytes const st_bytes = st.bytes;
                std::vector<cdkg::Signature> const sigs = sigs_select(g["pmsg2Pool"], tc["pmsg2Indices"]);
                cdkg::Bytes cmsg2;
                cdkg::ThresholdInfo info;
                cdkg::Bytes rd;
                cdkg::Error const e = cdkg::CoordinatorFinalize(st, sigs, cmsg2, info, rd);
                CHECK(st.bytes.empty(), lbl + " [N4] C++ cstate consumed");
                std::vector<std::uint8_t> ast(st_bytes);
                std::vector<std::uint8_t> acm2(UFSECP_CHILLDKG_CMSG2_LEN(n), 0xAA);
                std::uint8_t atpk[33];
                std::memset(atpk, 0xAA, 33);
                std::vector<std::uint8_t> apubs(33 * n, 0xAA);
                std::vector<std::uint8_t> ard(UFSECP_CHILLDKG_RECOVERY_DATA_LEN(p.t, n), 0xAA);
                auto const fs = flat_sigs(sigs);
                ufsecp_chilldkg_fault fault{};
                ufsecp_error_t const rc = ufsecp_chilldkg_coordinator_finalize(
                    ctx, ast.data(), ast.size(), fs.data(), sigs.size(), acm2.data(), acm2.size(), atpk,
                    apubs.data(), apubs.size(), ard.data(), ard.size(), &fault);
                CHECK(all_zero(ast.data(), ast.size()), lbl + " [N4] ABI cstate zeroed");
                if (valid) {
                    const Json& want = tc["expectedOutput"];
                    CHECK(e.ok() && hex_eq(cmsg2.data(), cmsg2.size(), want["cmsg2"].str) &&
                              info_matches(info, want["thresholdInfo"]) &&
                              hex_eq(rd.data(), rd.size(), want["recoveryData"].str),
                          lbl + " C++ cmsg2 / threshold info / recovery data");
                    CHECK(rc == UFSECP_OK && hex_eq(acm2.data(), acm2.size(), want["cmsg2"].str) &&
                              flat_info_matches(p.t, atpk, apubs.data(), n, want["thresholdInfo"]) &&
                              hex_eq(ard.data(), ard.size(), want["recoveryData"].str),
                          lbl + " ABI cmsg2 / threshold info / recovery data");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(e, w) && cmsg2.empty() && rd.empty(), lbl + " C++ error (" + e.message + ")");
                    CHECK(abi_matches(ctx, rc, fault, w) && all_zero(acm2.data(), acm2.size()) &&
                              all_zero(atpk, 33) && all_zero(ard.data(), ard.size()),
                          lbl + " ABI error, outputs zeroed");
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [9] coordinator_investigate
// ---------------------------------------------------------------------------
void run_coordinator_investigate(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [9] coordinator_investigate_vectors.json\n");
    const char* f = "coordinator_investigate";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                cdkg::SessionParams const p = params_of(tc["params"]);
                std::vector<cdkg::Bytes> const msgs = pool_select(g["pmsg1Pool"], tc["pmsg1Indices"]);
                std::vector<cdkg::Bytes> cinvs;
                cdkg::Error const e = cdkg::CoordinatorInvestigate(msgs, p, cinvs);
                FlatMsgs const fm = flat_msgs(msgs);
                bool const v = tn_valid(p);
                std::size_t const n = p.hostpubkeys.size();
                std::vector<std::uint8_t> acinv(cap_or(v, n * UFSECP_CHILLDKG_CINV_LEN(n)), 0xAA);
                auto const pk = flat_pubkeys(p);
                ufsecp_chilldkg_fault fault{};
                ufsecp_error_t const rc = ufsecp_chilldkg_coordinator_investigate(
                    ctx, pk.data(), n, p.t, fm.ptr(), fm.lens_ptr(), msgs.size(), acinv.data(), acinv.size(),
                    &fault);
                if (valid) {
                    bool ok = e.ok() && cinvs.size() == tc["expectedCinvMsgs"].size();
                    bool aok = rc == UFSECP_OK;
                    for (std::size_t i = 0; ok && i < cinvs.size(); ++i) {
                        ok = hex_eq(cinvs[i].data(), cinvs[i].size(), tc["expectedCinvMsgs"][i].str);
                        aok = aok && hex_eq(acinv.data() + i * UFSECP_CHILLDKG_CINV_LEN(n),
                                            UFSECP_CHILLDKG_CINV_LEN(n), tc["expectedCinvMsgs"][i].str);
                    }
                    CHECK(ok, lbl + " C++ investigation messages");
                    CHECK(aok, lbl + " ABI investigation messages");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(e, w) && cinvs.empty(), lbl + " C++ error");
                    CHECK(abi_matches(ctx, rc, fault, w) && all_zero(acinv.data(), acinv.size()),
                          lbl + " ABI error, outputs zeroed");
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [10] recover (participant and coordinator)
// ---------------------------------------------------------------------------
struct AbiRecover {
    ufsecp_error_t rc = UFSECP_OK;
    ufsecp_chilldkg_fault fault{};
    std::uint8_t share[32];
    std::uint32_t t = 0;
    std::uint8_t tpk[33];
    std::vector<std::uint8_t> pubs = std::vector<std::uint8_t>(33 * 128, 0xAA);
    std::vector<std::uint8_t> hpks = std::vector<std::uint8_t>(33 * 128, 0xAA);
    std::size_t n = 0;
};

AbiRecover abi_recover(ufsecp_ctx* ctx, const std::array<std::uint8_t, 32>* sk, const cdkg::Bytes& rd) {
    AbiRecover o;
    std::memset(o.share, 0xAA, 32);
    std::memset(o.tpk, 0xAA, 33);
    const std::uint8_t* rdp = rd.empty() ? nullptr : rd.data();
    if (sk != nullptr) {
        o.rc = ufsecp_chilldkg_participant_recover(ctx, sk->data(), rdp, rd.size(), o.share, &o.t, o.tpk,
                                                   o.pubs.data(), o.pubs.size(), o.hpks.data(), o.hpks.size(),
                                                   &o.n, &o.fault);
    } else {
        std::memset(o.share, 0, 32);
        o.rc = ufsecp_chilldkg_coordinator_recover(ctx, rdp, rd.size(), &o.t, o.tpk, o.pubs.data(),
                                                   o.pubs.size(), o.hpks.data(), o.hpks.size(), &o.n, &o.fault);
    }
    return o;
}

void run_recover(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [10] recover_vectors.json\n");
    const char* f = "recover";
    Tally tally;
    for (const char* kind : {"validTestCases", "errorTestCases"}) {
        bool const valid = std::string(kind) == "validTestCases";
        for (const auto& tc : root[kind].arr) {
            std::string const lbl = label_of(f, root, valid ? "valid" : "error", tc);
            cdkg::Bytes const rd = unhex(tc["recoveryData"].str);
            bool const coord = tc["hostseckey"].is_null();
            auto const sk = coord ? std::array<std::uint8_t, 32>{} : arr_of<32>(tc["hostseckey"].str);
            cdkg::Bytes32 share{};
            cdkg::ThresholdInfo info;
            cdkg::SessionParams params;
            cdkg::Error const e = coord ? cdkg::CoordinatorRecover(rd, info, params)
                                        : cdkg::ParticipantRecover(sk, rd, share, info, params);
            AbiRecover const a = abi_recover(ctx, coord ? nullptr : &sk, rd);
            if (valid) {
                const Json& want = tc["expectedOutput"];
                cdkg::SessionParams const wp = params_of(want["params"]);
                bool const share_ok = want["secshare"].is_null() ? coord : hex_eq(share.data(), 32, want["secshare"].str);
                CHECK(e.ok() && share_ok && info_matches(info, want["thresholdInfo"]) && params == wp,
                      lbl + " C++ recovery");
                bool const ashare_ok = want["secshare"].is_null() ? all_zero(a.share, 32)
                                                                  : hex_eq(a.share, 32, want["secshare"].str);
                bool hpk_ok = a.n == wp.hostpubkeys.size();
                for (std::size_t i = 0; hpk_ok && i < a.n; ++i) {
                    hpk_ok = std::memcmp(a.hpks.data() + 33 * i, wp.hostpubkeys[i].data(), 33) == 0;
                }
                CHECK(a.rc == UFSECP_OK && ashare_ok && hpk_ok &&
                          flat_info_matches(a.t, a.tpk, a.pubs.data(), a.n, want["thresholdInfo"]),
                      lbl + " ABI recovery");
            } else {
                Want const w = want_of(tc["expectedError"]);
                CHECK(cpp_matches(e, w) && all_zero(share.data(), 32) && info.pubshares.empty() &&
                          params.hostpubkeys.empty(),
                      lbl + " C++ error (" + e.message + "), outputs cleared");
                CHECK(abi_matches(ctx, a.rc, a.fault, w) && all_zero(a.share, 32) && all_zero(a.tpk, 33) &&
                          a.n == 0 && a.t == 0 && all_zero(a.pubs.data(), a.pubs.size()) &&
                          all_zero(a.hpks.data(), a.hpks.size()),
                      lbl + " ABI error, outputs zeroed");
            }
            ++tally.executed;
        }
    }
    for (const auto& tc : root["inputValidationErrorTestCases"].arr) {
        note_skip(tally, tc, root, label_of(f, root, "input", tc));
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [11] participant_recovery_ack_sign
// ---------------------------------------------------------------------------
void run_recovery_ack_sign(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [11] participant_recovery_ack_sign_vectors.json\n");
    const char* f = "recovery_ack_sign";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                cdkg::SessionParams const p = params_of(tc.has("params") ? tc["params"] : g["params"]);
                cdkg::Bytes const rd = unhex((tc.has("recoveryData") ? tc["recoveryData"] : g["recoveryData"]).str);
                auto const aux = arr_of<32>((tc.has("auxRand") ? tc["auxRand"] : g["auxRand"]).str);
                auto const sk = arr_of<32>(tc["hostseckey"].str);
                cdkg::Signature sig{};
                sig.fill(0xAA);
                cdkg::Error const e = cdkg::RecoveryAckSign(sk, rd, p, aux, sig);
                auto const pk = flat_pubkeys(p);
                std::uint8_t asig[64];
                std::memset(asig, 0xAA, 64);
                ufsecp_chilldkg_fault fault{};
                ufsecp_error_t const rc = ufsecp_chilldkg_recovery_ack_sign(
                    ctx, sk.data(), rd.empty() ? nullptr : rd.data(), rd.size(), pk.data(), p.hostpubkeys.size(),
                    p.t, aux.data(), asig, &fault);
                if (valid) {
                    CHECK(e.ok() && hex_eq(sig.data(), 64, tc["expectedAckSig"].str), lbl + " C++ ack");
                    CHECK(rc == UFSECP_OK && hex_eq(asig, 64, tc["expectedAckSig"].str), lbl + " ABI ack");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(e, w) && all_zero(sig.data(), 64), lbl + " C++ error (" + e.message + ")");
                    CHECK(abi_matches(ctx, rc, fault, w) && all_zero(asig, 64), lbl + " ABI error, zeroed");
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// [12] participant_recovery_acks_verify
// ---------------------------------------------------------------------------
void run_recovery_acks_verify(ufsecp_ctx* ctx, const Json& root) {
    (void)std::printf("  [12] participant_recovery_acks_verify_vectors.json\n");
    const char* f = "recovery_acks_verify";
    Tally tally;
    for (const auto& g : root["testGroups"].arr) {
        for (const char* kind : {"validTestCases", "errorTestCases"}) {
            bool const valid = std::string(kind) == "validTestCases";
            for (const auto& tc : g[kind].arr) {
                std::string const lbl = label_of(f, g, valid ? "valid" : "error", tc);
                cdkg::SessionParams const p = params_of(tc.has("params") ? tc["params"] : g["params"]);
                cdkg::Bytes const rd = unhex((tc.has("recoveryData") ? tc["recoveryData"] : g["recoveryData"]).str);
                std::vector<cdkg::Signature> const sigs = sigs_select(g["ackSigPool"], tc["ackSigIndices"]);
                cdkg::Error const e = cdkg::RecoveryAcksVerify(rd, p, sigs);
                auto const pk = flat_pubkeys(p);
                auto const fs = flat_sigs(sigs);
                ufsecp_chilldkg_fault fault{};
                ufsecp_error_t const rc = ufsecp_chilldkg_recovery_acks_verify(
                    ctx, rd.empty() ? nullptr : rd.data(), rd.size(), pk.data(), p.hostpubkeys.size(), p.t,
                    fs.data(), sigs.size(), &fault);
                if (valid) {
                    CHECK(e.ok(), lbl + " C++ acks verify");
                    CHECK(rc == UFSECP_OK && fault.kind == UFSECP_CHILLDKG_FAULT_NONE, lbl + " ABI acks verify");
                } else {
                    Want const w = want_of(tc["expectedError"]);
                    CHECK(cpp_matches(e, w), lbl + " C++ error (" + e.message + ")");
                    CHECK(abi_matches(ctx, rc, fault, w), lbl + " ABI error");
                    if (w.type == "InvalidRecoveryAckError") {
                        CHECK(rc == UFSECP_ERR_VERIFY_FAIL, lbl + " ABI invalid ack -> VERIFY_FAIL");
                    }
                }
                ++tally.executed;
            }
        }
        for (const auto& tc : g["inputValidationErrorTestCases"].arr) {
            note_skip(tally, tc, g, label_of(f, g, "input", tc));
        }
    }
    check_total(f, root, tally);
}

// ---------------------------------------------------------------------------
// A full session driver (used by the negatives and the end-to-end run)
// ---------------------------------------------------------------------------
cdkg::Bytes32 seeded(std::uint32_t domain, std::uint32_t counter) {
    std::uint8_t buf[12] = {'C', 'D', 'K', 'G',
                            static_cast<std::uint8_t>(domain >> 24), static_cast<std::uint8_t>(domain >> 16),
                            static_cast<std::uint8_t>(domain >> 8), static_cast<std::uint8_t>(domain),
                            static_cast<std::uint8_t>(counter >> 24), static_cast<std::uint8_t>(counter >> 16),
                            static_cast<std::uint8_t>(counter >> 8), static_cast<std::uint8_t>(counter)};
    return secp256k1::SHA256::hash(buf, sizeof(buf));
}

struct Session {
    std::vector<cdkg::HostSeckey> seckeys;
    cdkg::SessionParams params;
    std::vector<cdkg::ParticipantState1> st1;
    std::vector<cdkg::Bytes> pmsgs1;
};

Session make_session(std::uint32_t n, std::uint32_t t, std::uint32_t seed) {
    Session s;
    s.params.t = t;
    for (std::uint32_t i = 0; i < n; ++i) {
        s.seckeys.push_back(seeded(seed, i));
        cdkg::HostPubkey pk{};
        (void)cdkg::HostpubkeyGen(s.seckeys.back(), pk);
        s.params.hostpubkeys.push_back(pk);
    }
    s.st1.resize(n);
    s.pmsgs1.resize(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        (void)cdkg::ParticipantStep1(s.seckeys[i], s.params, seeded(seed + 1, i), s.st1[i], s.pmsgs1[i]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// Negative fixtures
// ---------------------------------------------------------------------------
void run_negative(ufsecp_ctx* ctx) {
    (void)std::printf("  [N] negative fixtures\n");
    auto const aux = seeded(0xA0, 0);

    // [N1] Tampered share: participant 1 corrupts the share it encrypts to
    // participant 0; participant 0's step2 reports UnknownFaulty..., the
    // coordinator's investigation message makes investigate blame 1.
    {
        Session s = make_session(3, 2, 0x100);
        std::size_t const n = 3;
        std::size_t const off = 33U * s.params.t + 64 + 33;  // enc_shares[0] of pmsg1
        s.pmsgs1[1][off + 31] ^= 0x01;
        cdkg::CoordinatorState cst;
        cdkg::Bytes cmsg1;
        CHECK(cdkg::CoordinatorStep1(s.pmsgs1, s.params, cst, cmsg1).ok(), "[N1] coordinator_step1 accepts");
        cdkg::Bytes const st1_bytes = s.st1[0].bytes;
        Step2Out r = step2_cpp(s.seckeys[0], s.st1[0], cmsg1, aux);
        CHECK(r.err.status == cdkg::Status::UnknownFaultyParticipantOrCoordinator,
              "[N1] participant 0 step2 -> UnknownFaultyParticipantOrCoordinatorError");
        std::vector<cdkg::Bytes> cinvs;
        CHECK(cdkg::CoordinatorInvestigate(s.pmsgs1, s.params, cinvs).ok() && cinvs.size() == n,
              "[N1] coordinator_investigate");
        cdkg::Error const v = cdkg::ParticipantInvestigate(r.inv, cinvs[0]);
        CHECK(v.status == cdkg::Status::FaultyParticipantOrCoordinator && v.participant_id == 1,
              "[N1] C++ investigate blames participant 1");
        AbiStep2 a = step2_abi(ctx, s.seckeys[0], st1_bytes, s.params, cmsg1, aux);
        ufsecp_chilldkg_fault fault{};
        ufsecp_error_t const rc = ufsecp_chilldkg_participant_investigate(ctx, a.inv.data(), a.inv.size(),
                                                                          cinvs[0].data(), cinvs[0].size(), &fault);
        CHECK(rc == UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT_OR_COORDINATOR && fault.participant_id == 1,
              "[N1] ABI investigate blames participant 1");
        // Participant 2 received a correct share and proceeds normally.
        Step2Out ok2 = step2_cpp(s.seckeys[2], s.st1[2], cmsg1, aux);
        CHECK(ok2.err.ok(), "[N1] untouched participant 2 proceeds");
        // A tampered share from participant 2 to participant 1 blames 2.
        Session s2 = make_session(3, 2, 0x110);
        s2.pmsgs1[2][off + 32 + 5] ^= 0x40;  // enc_shares[1] of participant 2
        cdkg::CoordinatorState cst2;
        cdkg::Bytes cm2;
        (void)cdkg::CoordinatorStep1(s2.pmsgs1, s2.params, cst2, cm2);
        Step2Out r2 = step2_cpp(s2.seckeys[1], s2.st1[1], cm2, aux);
        std::vector<cdkg::Bytes> ci2;
        (void)cdkg::CoordinatorInvestigate(s2.pmsgs1, s2.params, ci2);
        cdkg::Error const v2 = cdkg::ParticipantInvestigate(r2.inv, ci2[1]);
        CHECK(r2.err.status == cdkg::Status::UnknownFaultyParticipantOrCoordinator &&
                  v2.status == cdkg::Status::FaultyParticipantOrCoordinator && v2.participant_id == 2,
              "[N1] participant 1 blames participant 2 for its tampered share");
    }

    // [N2] Tampered certificate.
    {
        Session s = make_session(3, 2, 0x200);
        cdkg::CoordinatorState cst;
        cdkg::Bytes cmsg1;
        (void)cdkg::CoordinatorStep1(s.pmsgs1, s.params, cst, cmsg1);
        std::vector<cdkg::ParticipantState2> st2(3);
        std::vector<cdkg::Signature> sigs(3);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(cdkg::ParticipantStep2(s.seckeys[i], s.st1[i], cmsg1, aux, st2[i], sigs[i], nullptr).ok(),
                  "[N2] step2");
        }
        cdkg::Bytes const cst_bytes = cst.bytes;
        std::vector<cdkg::Signature> bad = sigs;
        bad[2][40] ^= 0x01;
        cdkg::Bytes cmsg2;
        cdkg::ThresholdInfo info;
        cdkg::Bytes rd;
        cdkg::Error const e = cdkg::CoordinatorFinalize(cst, bad, cmsg2, info, rd);
        CHECK(e.status == cdkg::Status::FaultyParticipant && e.participant_id == 2 && cmsg2.empty() && rd.empty(),
              "[N2] coordinator_finalize blames the signer of a tampered certificate signature");
        cdkg::CoordinatorState cst2;
        cst2.bytes = cst_bytes;
        CHECK(cdkg::CoordinatorFinalize(cst2, sigs, cmsg2, info, rd).ok(), "[N2] honest certificate");
        cdkg::Bytes tampered = cmsg2;
        tampered[64 * 1 + 3] ^= 0x80;
        cdkg::Bytes32 share{};
        share.fill(0xAA);
        cdkg::ThresholdInfo pinfo;
        cdkg::Bytes prd;
        cdkg::Bytes const st2_0 = st2[0].bytes;
        cdkg::Error const pe = cdkg::ParticipantFinalize(st2[0], tampered, share, pinfo, prd);
        CHECK(pe.status == cdkg::Status::FaultyCoordinator && all_zero(share.data(), 32) && prd.empty() &&
                  pinfo.pubshares.empty(),
              "[N2] participant_finalize rejects a tampered certificate, outputs cleared");
        // The ABI agrees.
        std::vector<std::uint8_t> ast2(st2_0);
        std::uint8_t ashare[32], atpk[33];
        std::vector<std::uint8_t> apubs(99, 0xAA), ard(UFSECP_CHILLDKG_RECOVERY_DATA_LEN(2, 3), 0xAA);
        ufsecp_chilldkg_fault fault{};
        ufsecp_error_t const rc = ufsecp_chilldkg_participant_finalize(
            ctx, ast2.data(), ast2.size(), tampered.data(), tampered.size(), ashare, atpk, apubs.data(),
            apubs.size(), ard.data(), ard.size(), &fault);
        CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_FAULTY_COORDINATOR &&
                  all_zero(ashare, 32) && all_zero(ard.data(), ard.size()),
              "[N2] ABI participant_finalize rejects a tampered certificate");
        // Recovery data with a tampered certificate.
        cdkg::Bytes rd_bad = rd;
        rd_bad[rd_bad.size() - 1] ^= 0x01;
        cdkg::ThresholdInfo ri;
        cdkg::SessionParams rp;
        cdkg::Error const re = cdkg::CoordinatorRecover(rd_bad, ri, rp);
        CHECK(re.status == cdkg::Status::RecoveryData &&
                  std::string(re.message) == "Invalid certificate in recovery data",
              "[N2] recovery rejects a tampered certificate");
    }

    // [N3] Wrong session parameters.
    {
        Session s = make_session(3, 2, 0x300);
        cdkg::Bytes32 h1{}, h2{}, h3{};
        cdkg::SessionParams p2 = s.params;
        p2.t = 3;
        cdkg::SessionParams p3 = s.params;
        std::swap(p3.hostpubkeys[0], p3.hostpubkeys[1]);
        CHECK(cdkg::ParamsHash(s.params, h1).ok() && cdkg::ParamsHash(p2, h2).ok() &&
                  cdkg::ParamsHash(p3, h3).ok() && h1 != h2 && h1 != h3 && h2 != h3,
              "[N3] params_hash separates t and host order");
        // A cmsg1 from a session with another t does not fit this session.
        Session other = make_session(3, 3, 0x300);
        cdkg::CoordinatorState ocst;
        cdkg::Bytes ocmsg1;
        (void)cdkg::CoordinatorStep1(other.pmsgs1, other.params, ocst, ocmsg1);
        Step2Out r = step2_cpp(s.seckeys[0], s.st1[0], ocmsg1, aux);
        CHECK(r.err.status == cdkg::Status::LengthDoesNotMatchParams, "[N3] cmsg1 of a t=3 session rejected (t=2)");
        // A cmsg1 for the same keys in another order: the participant's own
        // commitment slot no longer matches.
        Session s4 = make_session(3, 2, 0x310);
        cdkg::SessionParams p4 = s4.params;
        std::swap(p4.hostpubkeys[0], p4.hostpubkeys[2]);
        std::vector<cdkg::Bytes> sw = s4.pmsgs1;
        std::swap(sw[0], sw[2]);
        cdkg::CoordinatorState c4;
        cdkg::Bytes cm4;
        (void)cdkg::CoordinatorStep1(sw, p4, c4, cm4);
        Step2Out r4 = step2_cpp(s4.seckeys[1], s4.st1[1], cm4, aux);
        CHECK(!r4.err.ok(), "[N3] cmsg1 of a reordered session rejected");
        // Recovery acknowledgments refuse mismatched params.
        Session s5 = make_session(3, 2, 0x320);
        cdkg::CoordinatorState c5;
        cdkg::Bytes cm5;
        (void)cdkg::CoordinatorStep1(s5.pmsgs1, s5.params, c5, cm5);
        std::vector<cdkg::Signature> sg5(3);
        for (std::size_t i = 0; i < 3; ++i) {
            cdkg::ParticipantState2 st2;
            (void)cdkg::ParticipantStep2(s5.seckeys[i], s5.st1[i], cm5, aux, st2, sg5[i], nullptr);
        }
        cdkg::Bytes cmsg2, rd;
        cdkg::ThresholdInfo info;
        (void)cdkg::CoordinatorFinalize(c5, sg5, cmsg2, info, rd);
        cdkg::SessionParams wrong = s5.params;
        wrong.t = 3;
        cdkg::Signature ack{};
        cdkg::Error const ae = cdkg::RecoveryAckSign(s5.seckeys[0], rd, wrong, aux, ack);
        CHECK(ae.status == cdkg::Status::RecoveryData &&
                  std::string(ae.message) == "Recovery data does not match the provided session parameters",
              "[N3] recovery_ack_sign refuses mismatched params");
    }

    // [N4] Reused session refused (C++ and ABI).
    {
        Session s = make_session(3, 2, 0x400);
        cdkg::Bytes const st1_bytes = s.st1[0].bytes;
        cdkg::CoordinatorState cst;
        cdkg::Bytes cmsg1;
        (void)cdkg::CoordinatorStep1(s.pmsgs1, s.params, cst, cmsg1);
        cdkg::ParticipantState2 st2;
        cdkg::Signature sig{};
        CHECK(cdkg::ParticipantStep2(s.seckeys[0], s.st1[0], cmsg1, aux, st2, sig, nullptr).ok(),
              "[N4] first participant_step2");
        cdkg::ParticipantState2 again;
        cdkg::Error const e = cdkg::ParticipantStep2(s.seckeys[0], s.st1[0], cmsg1, aux, again, sig, nullptr);
        CHECK(e.status == cdkg::Status::InvalidState && again.bytes.empty(), "[N4] reused state1 refused (C++)");
        // ABI: the buffer is zeroed by the first call, the second fails.
        std::vector<std::uint8_t> buf(st1_bytes);
        std::vector<std::uint8_t> ast2(UFSECP_CHILLDKG_STATE2_LEN(2, 3));
        std::uint8_t pm2[64];
        ufsecp_chilldkg_fault fault{};
        CHECK(ufsecp_chilldkg_participant_step2(ctx, s.seckeys[0].data(), buf.data(), buf.size(), cmsg1.data(),
                                                cmsg1.size(), aux.data(), ast2.data(), ast2.size(), pm2, nullptr, 0,
                                                &fault) == UFSECP_OK &&
                  all_zero(buf.data(), buf.size()),
              "[N4] ABI step2 succeeds and zeroes state1");
        CHECK(ufsecp_chilldkg_participant_step2(ctx, s.seckeys[0].data(), buf.data(), buf.size(), cmsg1.data(),
                                                cmsg1.size(), aux.data(), ast2.data(), ast2.size(), pm2, nullptr, 0,
                                                &fault) == UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_INVALID_STATE && all_zero(ast2.data(), ast2.size()),
              "[N4] ABI reused state1 refused (INVALID_STATE), outputs zeroed");
        // state2 and cstate are single use as well.
        std::vector<cdkg::Signature> sigs(3);
        std::vector<cdkg::ParticipantState2> st2s(3);
        Session s2 = make_session(3, 2, 0x410);
        cdkg::CoordinatorState c2;
        cdkg::Bytes cm2;
        (void)cdkg::CoordinatorStep1(s2.pmsgs1, s2.params, c2, cm2);
        for (std::size_t i = 0; i < 3; ++i) {
            (void)cdkg::ParticipantStep2(s2.seckeys[i], s2.st1[i], cm2, aux, st2s[i], sigs[i], nullptr);
        }
        cdkg::Bytes cmsg2, rd;
        cdkg::ThresholdInfo info;
        CHECK(cdkg::CoordinatorFinalize(c2, sigs, cmsg2, info, rd).ok(), "[N4] first coordinator_finalize");
        cdkg::Bytes cmsg2_again, rd_again;
        cdkg::ThresholdInfo info_again;
        CHECK(cdkg::CoordinatorFinalize(c2, sigs, cmsg2_again, info_again, rd_again).status ==
                      cdkg::Status::InvalidState &&
                  cmsg2_again.empty() && rd_again.empty(),
              "[N4] reused coordinator state refused, outputs cleared");
        cdkg::Bytes32 share{};
        cdkg::ThresholdInfo pi;
        cdkg::Bytes prd;
        CHECK(cdkg::ParticipantFinalize(st2s[0], cmsg2, share, pi, prd).ok(), "[N4] first participant_finalize");
        CHECK(cdkg::ParticipantFinalize(st2s[0], cmsg2, share, pi, prd).status == cdkg::Status::InvalidState &&
                  all_zero(share.data(), 32),
              "[N4] reused state2 refused");
        cdkg::InvestigationData empty;
        CHECK(cdkg::ParticipantInvestigate(empty, cdkg::Bytes(195, 0)).status == cdkg::Status::InvalidState,
              "[N4] empty / reused investigation data refused");
    }

    // [N5] NULL arguments and BUF_TOO_SMALL before consumption.
    {
        Session s = make_session(3, 2, 0x500);
        auto const pk = flat_pubkeys(s.params);
        std::uint8_t out33[33];
        std::memset(out33, 0xAA, 33);
        CHECK(ufsecp_chilldkg_hostpubkey_gen(ctx, nullptr, out33) == UFSECP_ERR_NULL_ARG && all_zero(out33, 33),
              "[N5] hostpubkey_gen NULL key -> NULL_ARG, output zeroed");
        CHECK(ufsecp_chilldkg_hostpubkey_gen(nullptr, s.seckeys[0].data(), out33) == UFSECP_ERR_NULL_ARG,
              "[N5] hostpubkey_gen NULL ctx -> NULL_ARG");
        std::uint8_t h[32];
        CHECK(ufsecp_chilldkg_params_hash(ctx, nullptr, 3, 2, h, nullptr) == UFSECP_ERR_NULL_ARG,
              "[N5] params_hash NULL hostpubkeys with n > 0 -> NULL_ARG");
        std::vector<std::uint8_t> st1(UFSECP_CHILLDKG_STATE1_LEN(3)), pm1(UFSECP_CHILLDKG_PMSG1_LEN(2, 3));
        CHECK(ufsecp_chilldkg_participant_step1(ctx, s.seckeys[0].data(), pk.data(), 3, 2, nullptr, st1.data(),
                                                st1.size(), pm1.data(), pm1.size(), nullptr) == UFSECP_ERR_NULL_ARG,
              "[N5] step1 NULL random -> NULL_ARG");
        auto const rnd = seeded(0x501, 0);
        CHECK(ufsecp_chilldkg_participant_step1(ctx, s.seckeys[0].data(), pk.data(), 3, 2, rnd.data(), st1.data(),
                                                st1.size() - 1, pm1.data(), pm1.size(), nullptr) ==
                  UFSECP_ERR_BUF_TOO_SMALL,
              "[N5] step1 short state1 buffer -> BUF_TOO_SMALL");
        cdkg::CoordinatorState cst;
        cdkg::Bytes cmsg1;
        (void)cdkg::CoordinatorStep1(s.pmsgs1, s.params, cst, cmsg1);
        std::vector<std::uint8_t> buf(s.st1[0].bytes);
        std::vector<std::uint8_t> ast2(UFSECP_CHILLDKG_STATE2_LEN(2, 3) - 1);
        std::uint8_t pm2[64];
        CHECK(ufsecp_chilldkg_participant_step2(ctx, s.seckeys[0].data(), buf.data(), buf.size(), cmsg1.data(),
                                                cmsg1.size(), seeded(0x502, 0).data(), ast2.data(), ast2.size(), pm2,
                                                nullptr, 0, nullptr) == UFSECP_ERR_BUF_TOO_SMALL &&
                  buf == s.st1[0].bytes,
              "[N5] step2 short state2 buffer -> BUF_TOO_SMALL, state1 NOT consumed");
        std::vector<std::uint8_t> nbuf(s.st1[1].bytes);
        CHECK(ufsecp_chilldkg_participant_step2(ctx, nullptr, nbuf.data(), nbuf.size(), cmsg1.data(), cmsg1.size(),
                                                seeded(0x502, 0).data(), ast2.data(), ast2.size(), pm2, nullptr, 0,
                                                nullptr) == UFSECP_ERR_NULL_ARG &&
                  all_zero(nbuf.data(), nbuf.size()),
              "[N5] step2 NULL host key -> NULL_ARG, state1 still consumed");
    }

    // [N7] Hostile lengths.
    {
        cdkg::Bytes rd(4 + 33 * 3, 0);
        rd[0] = rd[1] = rd[2] = rd[3] = 0xFF;  // t = 2^32 - 1
        cdkg::ThresholdInfo info;
        cdkg::SessionParams params;
        cdkg::Error const e = cdkg::CoordinatorRecover(rd, info, params);
        CHECK(e.status == cdkg::Status::RecoveryData && std::string(e.message) == "Failed to deserialize recovery data",
              "[N7] recovery data with t = 2^32-1 -> deserialization error (no wrap)");
        Session s = make_session(3, 2, 0x700);
        // n > 128: only the first 129 keys are read; the spec error is ThresholdOrCount.
        std::vector<std::uint8_t> keys(33 * 129, 0x02);
        std::uint8_t h[32];
        ufsecp_chilldkg_fault fault{};
        // A count far above any buffer (portable for 32- and 64-bit size_t).
        std::size_t const kHuge = SIZE_MAX / 2;
        CHECK(ufsecp_chilldkg_params_hash(ctx, keys.data(), kHuge, 2, h, &fault) == UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_THRESHOLD_OR_COUNT,
              "[N7] n = SIZE_MAX/2 -> ThresholdOrCountError without reading past 129 keys");
        // A huge message count is a length error, not a read.
        auto const pk = flat_pubkeys(s.params);
        std::size_t const lens[1] = {0};
        std::vector<std::uint8_t> cst(UFSECP_CHILLDKG_CSTATE_LEN(2, 3)), cm(UFSECP_CHILLDKG_CMSG1_LEN(2, 3));
        CHECK(ufsecp_chilldkg_coordinator_step1(ctx, pk.data(), 3, 2, reinterpret_cast<const std::uint8_t*>(""), lens,
                                                kHuge, cst.data(), cst.size(), cm.data(), cm.size(), &fault) ==
                      UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS,
              "[N7] n_pmsgs1 = SIZE_MAX/2 -> LengthDoesNotMatchParamsError without reading");
        // t beyond n in the 4-byte encoding of the state header: rejected.
        std::vector<std::uint8_t> bogus(UFSECP_CHILLDKG_STATE1_LEN(3), 0);
        std::memcpy(bogus.data(), "CDS1", 4);
        bogus[4] = 0x7F;  // t huge
        std::vector<std::uint8_t> s2(UFSECP_CHILLDKG_STATE2_LEN(2, 3));
        std::uint8_t pm2[64];
        CHECK(ufsecp_chilldkg_participant_step2(ctx, s.seckeys[0].data(), bogus.data(), bogus.size(), nullptr, 0,
                                                seeded(1, 1).data(), s2.data(), s2.size(), pm2, nullptr, 0, &fault) ==
                      UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_INVALID_STATE,
              "[N7] forged state1 header rejected (INVALID_STATE)");
    }

    // [N9] Oversized caller state length: every state-consuming ABI function
    // bounds the declared length by the largest valid state (t = n = 128)
    // BEFORE allocating, returns BAD_INPUT / INVALID_STATE and leaves the
    // caller's (secret) buffer zeroed.
    {
        constexpr std::size_t kN = UFSECP_CHILLDKG_MAX_PARTICIPANTS;
        Session s = make_session(3, 2, 0x900);
        cdkg::CoordinatorState cst;
        cdkg::Bytes cmsg1;
        (void)cdkg::CoordinatorStep1(s.pmsgs1, s.params, cst, cmsg1);
        ufsecp_chilldkg_fault fault{};

        std::vector<std::uint8_t> big1(UFSECP_CHILLDKG_STATE1_LEN(kN) + 1, 0xAA);
        std::memcpy(big1.data(), s.st1[0].bytes.data(), s.st1[0].bytes.size());
        std::vector<std::uint8_t> ast2(UFSECP_CHILLDKG_STATE2_LEN(2, 3), 0xAA);
        std::uint8_t pm2[64];
        std::memset(pm2, 0xAA, sizeof(pm2));
        CHECK(ufsecp_chilldkg_participant_step2(ctx, s.seckeys[0].data(), big1.data(), big1.size(), cmsg1.data(),
                                                cmsg1.size(), seeded(0x901, 0).data(), ast2.data(), ast2.size(), pm2,
                                                nullptr, 0, &fault) == UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_INVALID_STATE && all_zero(big1.data(), big1.size()) &&
                  all_zero(ast2.data(), ast2.size()) && all_zero(pm2, sizeof(pm2)),
              "[N9] step2 oversized state1 length -> INVALID_STATE, state1 and outputs zeroed");

        std::vector<std::uint8_t> big2(UFSECP_CHILLDKG_STATE2_LEN(kN, kN) + 1, 0xAA);
        std::memcpy(big2.data(), "CDS2", 4);
        std::uint8_t share[32], tpk[33];
        std::vector<std::uint8_t> pubs(99, 0xAA), rd(UFSECP_CHILLDKG_RECOVERY_DATA_LEN(2, 3), 0xAA);
        CHECK(ufsecp_chilldkg_participant_finalize(ctx, big2.data(), big2.size(), nullptr, 0, share, tpk,
                                                   pubs.data(), pubs.size(), rd.data(), rd.size(), &fault) ==
                      UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_INVALID_STATE && all_zero(big2.data(), big2.size()) &&
                  all_zero(share, 32) && all_zero(rd.data(), rd.size()),
              "[N9] participant_finalize oversized state2 length -> INVALID_STATE, state2 and outputs zeroed");

        std::vector<std::uint8_t> bigi(UFSECP_CHILLDKG_INVDATA_LEN(kN) + 1, 0xAA);
        CHECK(ufsecp_chilldkg_participant_investigate(ctx, bigi.data(), bigi.size(), nullptr, 0, &fault) ==
                      UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_INVALID_STATE && all_zero(bigi.data(), bigi.size()),
              "[N9] investigate oversized invdata length -> INVALID_STATE, invdata zeroed");
        std::fill(bigi.begin(), bigi.end(), std::uint8_t{0xAA});
        CHECK(ufsecp_chilldkg_participant_investigate(nullptr, bigi.data(), bigi.size(), nullptr, 0, nullptr) ==
                      UFSECP_ERR_NULL_ARG &&
                  all_zero(bigi.data(), bigi.size()),
              "[N9] investigate NULL ctx with oversized invdata -> NULL_ARG, invdata still zeroed");

        std::vector<std::uint8_t> bigc(UFSECP_CHILLDKG_CSTATE_LEN(kN, kN) + 1, 0xAA);
        std::memcpy(bigc.data(), "CDSC", 4);
        std::vector<std::uint8_t> cm2(UFSECP_CHILLDKG_CMSG2_LEN(3), 0xAA);
        std::vector<std::uint8_t> cpubs(99, 0xAA), crd(UFSECP_CHILLDKG_RECOVERY_DATA_LEN(2, 3), 0xAA);
        std::uint8_t ctpk[33];
        std::uint8_t const sigs[64 * 3] = {0};
        CHECK(ufsecp_chilldkg_coordinator_finalize(ctx, bigc.data(), bigc.size(), sigs, 3, cm2.data(), cm2.size(),
                                                   ctpk, cpubs.data(), cpubs.size(), crd.data(), crd.size(),
                                                   &fault) == UFSECP_ERR_BAD_INPUT &&
                  fault.kind == UFSECP_CHILLDKG_FAULT_INVALID_STATE && all_zero(bigc.data(), bigc.size()) &&
                  all_zero(cm2.data(), cm2.size()) && all_zero(crd.data(), crd.size()),
              "[N9] coordinator_finalize oversized cstate length -> INVALID_STATE, cstate and outputs zeroed");
    }
}

// ---------------------------------------------------------------------------
// [N8] ABI hostile edges: zero counts / zero lengths and invalid (tampered,
// malformed) content for every list- and data-taking function, each with the
// exact spec fault and zeroed outputs.
// ---------------------------------------------------------------------------
void run_abi_hostile_edges(ufsecp_ctx* ctx) {
    (void)std::printf("  [N8] ABI zero-count / invalid-content edges\n");
    Session s = make_session(3, 2, 0x800);
    auto const aux = seeded(0x801, 0);
    auto const pk = flat_pubkeys(s.params);
    FlatMsgs const fm = flat_msgs(s.pmsgs1);
    ufsecp_chilldkg_fault fault{};
    std::vector<std::uint8_t> cst(UFSECP_CHILLDKG_CSTATE_LEN(2, 3), 0xAA);
    std::vector<std::uint8_t> cm1(UFSECP_CHILLDKG_CMSG1_LEN(2, 3), 0xAA);
    std::vector<std::uint8_t> cinvs(3 * UFSECP_CHILLDKG_CINV_LEN(3), 0xAA);

    // coordinator_step1: zero count of participant messages.
    ufsecp_error_t rc = ufsecp_chilldkg_coordinator_step1(ctx, pk.data(), 3, 2, nullptr, nullptr, 0, cst.data(),
                                                          cst.size(), cm1.data(), cm1.size(), &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS &&
              all_zero(cst.data(), cst.size()) && all_zero(cm1.data(), cm1.size()),
          "[N8] coordinator_step1 zero count (n_pmsgs1 = 0) -> LengthDoesNotMatchParams, outputs zeroed");
    // coordinator_step1: zero participants (n = 0).
    rc = ufsecp_chilldkg_coordinator_step1(ctx, nullptr, 0, 2, fm.ptr(), fm.lens_ptr(), 3, cst.data(), cst.size(),
                                           cm1.data(), cm1.size(), &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_THRESHOLD_OR_COUNT,
          "[N8] coordinator_step1 zero participants (n = 0) -> ThresholdOrCount");
    // coordinator_step1: invalid content -- malformed commitment prefix in pmsg 1.
    std::vector<cdkg::Bytes> bad = s.pmsgs1;
    bad[1][0] = 0x05;
    FlatMsgs const fb = flat_msgs(bad);
    rc = ufsecp_chilldkg_coordinator_step1(ctx, pk.data(), 3, 2, fb.ptr(), fb.lens_ptr(), 3, cst.data(), cst.size(),
                                           cm1.data(), cm1.size(), &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT &&
              fault.participant_id == 1 && all_zero(cm1.data(), cm1.size()),
          "[N8] coordinator_step1 invalid (malformed) commitment blamed on participant 1");
    // coordinator_investigate: zero count, zero participants, invalid content.
    rc = ufsecp_chilldkg_coordinator_investigate(ctx, pk.data(), 3, 2, nullptr, nullptr, 0, cinvs.data(),
                                                 cinvs.size(), &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS &&
              all_zero(cinvs.data(), cinvs.size()),
          "[N8] coordinator_investigate zero count (n_pmsgs1 = 0) -> LengthDoesNotMatchParams");
    rc = ufsecp_chilldkg_coordinator_investigate(ctx, nullptr, 0, 2, fm.ptr(), fm.lens_ptr(), 3, cinvs.data(),
                                                 cinvs.size(), &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_THRESHOLD_OR_COUNT,
          "[N8] coordinator_investigate zero participants (n = 0) -> ThresholdOrCount");
    rc = ufsecp_chilldkg_coordinator_investigate(ctx, pk.data(), 3, 2, fb.ptr(), fb.lens_ptr(), 3, cinvs.data(),
                                                 cinvs.size(), &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT &&
              fault.participant_id == 1,
          "[N8] coordinator_investigate invalid (malformed) commitment blamed on participant 1");

    // An honest session up to the coordinator state.
    cdkg::CoordinatorState cs;
    cdkg::Bytes cmsg1;
    CHECK(cdkg::CoordinatorStep1(s.pmsgs1, s.params, cs, cmsg1).ok(), "[N8] setup: coordinator_step1");
    std::vector<cdkg::Signature> sigs(3);
    for (std::size_t i = 0; i < 3; ++i) {
        cdkg::ParticipantState2 st2;
        CHECK(cdkg::ParticipantStep2(s.seckeys[i], s.st1[i], cmsg1, aux, st2, sigs[i], nullptr).ok(),
              "[N8] setup: participant_step2");
    }
    // coordinator_finalize: zero count of signatures (the state is consumed).
    std::vector<std::uint8_t> cbuf(cs.bytes);
    std::vector<std::uint8_t> cm2(UFSECP_CHILLDKG_CMSG2_LEN(3), 0xAA), pubs(99, 0xAA),
        rdb(UFSECP_CHILLDKG_RECOVERY_DATA_LEN(2, 3), 0xAA);
    std::uint8_t tpk[33];
    rc = ufsecp_chilldkg_coordinator_finalize(ctx, cbuf.data(), cbuf.size(), nullptr, 0, cm2.data(), cm2.size(), tpk,
                                              pubs.data(), pubs.size(), rdb.data(), rdb.size(), &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS &&
              all_zero(cbuf.data(), cbuf.size()) && all_zero(cm2.data(), cm2.size()) && all_zero(rdb.data(), rdb.size()),
          "[N8] coordinator_finalize zero count (n_pmsgs2 = 0) -> LengthDoesNotMatchParams, cstate consumed");
    cdkg::Bytes cmsg2, rd;
    cdkg::ThresholdInfo info;
    CHECK(cdkg::CoordinatorFinalize(cs, sigs, cmsg2, info, rd).ok(), "[N8] setup: coordinator_finalize");

    // Recovery with zero-length and invalid (tampered) recovery data.
    cdkg::Bytes tampered = rd;
    tampered[4 + 33 * 2 + 33 * 3 + 33 * 3 - 1] ^= 0x01;  // last pubnonce byte: certificate no longer matches
    std::uint32_t t_out = 0;
    std::size_t n_out = 0;
    std::vector<std::uint8_t> hpks(33 * 128, 0xAA), rpubs(33 * 128, 0xAA);
    std::uint8_t share[32];
    rc = ufsecp_chilldkg_coordinator_recover(ctx, nullptr, 0, &t_out, tpk, rpubs.data(), rpubs.size(), hpks.data(),
                                             hpks.size(), &n_out, &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_RECOVERY_DATA && n_out == 0 &&
              std::string(ufsecp_last_error_msg(ctx)) == "Failed to deserialize recovery data",
          "[N8] coordinator_recover zero-length recovery data -> RecoveryDataError");
    rc = ufsecp_chilldkg_coordinator_recover(ctx, tampered.data(), tampered.size(), &t_out, tpk, rpubs.data(),
                                             rpubs.size(), hpks.data(), hpks.size(), &n_out, &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_RECOVERY_DATA &&
              std::string(ufsecp_last_error_msg(ctx)) == "Invalid certificate in recovery data" &&
              all_zero(hpks.data(), hpks.size()) && all_zero(rpubs.data(), rpubs.size()),
          "[N8] coordinator_recover invalid (tampered) recovery data rejected, outputs zeroed");
    std::memset(share, 0xAA, sizeof(share));
    rc = ufsecp_chilldkg_participant_recover(ctx, s.seckeys[0].data(), tampered.data(), tampered.size(), share, &t_out,
                                             tpk, rpubs.data(), rpubs.size(), hpks.data(), hpks.size(), &n_out, &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_RECOVERY_DATA && all_zero(share, 32),
          "[N8] participant_recover invalid (tampered) recovery data rejected, share zeroed");
    // Recovery acknowledgments over invalid (tampered) recovery data.
    std::uint8_t ack[64];
    std::memset(ack, 0xAA, sizeof(ack));
    rc = ufsecp_chilldkg_recovery_ack_sign(ctx, s.seckeys[0].data(), tampered.data(), tampered.size(), pk.data(), 3, 2,
                                           aux.data(), ack, &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_RECOVERY_DATA && all_zero(ack, 64),
          "[N8] recovery_ack_sign invalid (tampered) recovery data rejected, ack zeroed");
    std::vector<cdkg::Signature> acks(3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(cdkg::RecoveryAckSign(s.seckeys[i], rd, s.params, seeded(0x802, static_cast<std::uint32_t>(i)), acks[i]).ok(),
              "[N8] setup: recovery_ack_sign");
    }
    std::vector<std::uint8_t> fa = flat_sigs(acks);
    CHECK(ufsecp_chilldkg_recovery_acks_verify(ctx, rd.data(), rd.size(), pk.data(), 3, 2, fa.data(), 3, &fault) ==
              UFSECP_OK,
          "[N8] recovery_acks_verify accepts valid acknowledgments");
    // zero count of acknowledgments.
    rc = ufsecp_chilldkg_recovery_acks_verify(ctx, rd.data(), rd.size(), pk.data(), 3, 2, nullptr, 0, &fault);
    CHECK(rc == UFSECP_ERR_BAD_INPUT && fault.kind == UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS,
          "[N8] recovery_acks_verify zero count (n_acks = 0) -> LengthDoesNotMatchParams");
    // invalid (tampered) acknowledgment of participant 2.
    fa[2 * 64 + 7] ^= 0x10;
    rc = ufsecp_chilldkg_recovery_acks_verify(ctx, rd.data(), rd.size(), pk.data(), 3, 2, fa.data(), 3, &fault);
    CHECK(rc == UFSECP_ERR_VERIFY_FAIL && fault.kind == UFSECP_CHILLDKG_FAULT_INVALID_RECOVERY_ACK &&
              fault.participant_id == 2,
          "[N8] recovery_acks_verify invalid (tampered) acknowledgment blamed on participant 2");
}

// ---------------------------------------------------------------------------
// [E2E] n = 3, t = 2 ChillDKG -> BIP-445 signing by every 2-subset
// ---------------------------------------------------------------------------
void run_e2e(ufsecp_ctx* ctx) {
    (void)std::printf("  [E2E] ChillDKG (n=3, t=2) -> BIP-445 -> BIP340 verify\n");
    std::uint32_t const n = 3;
    std::uint32_t const t = 2;
    Session s = make_session(n, t, 0xE2E0);
    // Participant 1 runs entirely through the C ABI; 0 and 2 through C++.
    auto const pk = flat_pubkeys(s.params);
    std::vector<std::uint8_t> a_st1(UFSECP_CHILLDKG_STATE1_LEN(n)), a_pm1(UFSECP_CHILLDKG_PMSG1_LEN(t, n));
    CHECK(ufsecp_chilldkg_participant_step1(ctx, s.seckeys[1].data(), pk.data(), n, t, seeded(0xE2E1, 1).data(),
                                            a_st1.data(), a_st1.size(), a_pm1.data(), a_pm1.size(), nullptr) ==
              UFSECP_OK &&
              cdkg::Bytes(a_pm1) == s.pmsgs1[1],
          "E2E: ABI participant_step1 == C++ participant_step1");
    // Coordinator through the ABI.
    FlatMsgs const fm = flat_msgs(s.pmsgs1);
    std::vector<std::uint8_t> a_cst(UFSECP_CHILLDKG_CSTATE_LEN(t, n)), a_cm1(UFSECP_CHILLDKG_CMSG1_LEN(t, n));
    CHECK(ufsecp_chilldkg_coordinator_step1(ctx, pk.data(), n, t, fm.ptr(), fm.lens_ptr(), n, a_cst.data(),
                                            a_cst.size(), a_cm1.data(), a_cm1.size(), nullptr) == UFSECP_OK,
          "E2E: ABI coordinator_step1");
    cdkg::Bytes const cmsg1(a_cm1);
    auto const aux = seeded(0xE2E2, 0);
    std::vector<cdkg::ParticipantState2> st2(n);
    std::vector<cdkg::Signature> sigs(n);
    for (std::uint32_t i = 0; i < n; i += 2) {
        CHECK(cdkg::ParticipantStep2(s.seckeys[i], s.st1[i], cmsg1, aux, st2[i], sigs[i], nullptr).ok(),
              "E2E: C++ participant_step2 " + std::to_string(i));
    }
    std::vector<std::uint8_t> a_st2(UFSECP_CHILLDKG_STATE2_LEN(t, n));
    CHECK(ufsecp_chilldkg_participant_step2(ctx, s.seckeys[1].data(), a_st1.data(), a_st1.size(), cmsg1.data(),
                                            cmsg1.size(), aux.data(), a_st2.data(), a_st2.size(), sigs[1].data(),
                                            nullptr, 0, nullptr) == UFSECP_OK,
          "E2E: ABI participant_step2 1");
    auto const fs = flat_sigs(sigs);
    std::vector<std::uint8_t> a_cm2(UFSECP_CHILLDKG_CMSG2_LEN(n)), a_pubs(33 * n),
        a_rd(UFSECP_CHILLDKG_RECOVERY_DATA_LEN(t, n));
    std::uint8_t a_tpk[33];
    CHECK(ufsecp_chilldkg_coordinator_finalize(ctx, a_cst.data(), a_cst.size(), fs.data(), n, a_cm2.data(),
                                               a_cm2.size(), a_tpk, a_pubs.data(), a_pubs.size(), a_rd.data(),
                                               a_rd.size(), nullptr) == UFSECP_OK,
          "E2E: ABI coordinator_finalize");
    cdkg::Bytes const cmsg2(a_cm2);
    cdkg::Bytes const rd(a_rd);
    std::vector<cdkg::Bytes32> shares(n);
    cdkg::ThresholdInfo info;
    for (std::uint32_t i = 0; i < n; i += 2) {
        cdkg::ThresholdInfo pi;
        cdkg::Bytes prd;
        CHECK(cdkg::ParticipantFinalize(st2[i], cmsg2, shares[i], pi, prd).ok() && prd == rd &&
                  std::memcmp(pi.thresh_pk.data(), a_tpk, 33) == 0,
              "E2E: C++ participant_finalize " + std::to_string(i) + " agrees with the coordinator");
        info = pi;
    }
    std::uint8_t a_tpk1[33];
    std::vector<std::uint8_t> a_pubs1(33 * n), a_rd1(rd.size());
    CHECK(ufsecp_chilldkg_participant_finalize(ctx, a_st2.data(), a_st2.size(), cmsg2.data(), cmsg2.size(),
                                               shares[1].data(), a_tpk1, a_pubs1.data(), a_pubs1.size(),
                                               a_rd1.data(), a_rd1.size(), nullptr) == UFSECP_OK &&
              cdkg::Bytes(a_rd1) == rd && a_pubs1 == a_pubs,
          "E2E: ABI participant_finalize 1 agrees");

    // The threshold info is valid BIP-445 participant info.
    std::vector<std::optional<b445::PlainPk>> ps(info.pubshares.begin(), info.pubshares.end());
    CHECK(b445::ValidateThresholdInfo(t, info.thresh_pk, ps).ok() &&
              ufsecp_bip445_validate_threshold_info(ctx, t, info.thresh_pk.data(), a_pubs.data(), nullptr, n) ==
                  UFSECP_OK,
          "E2E: threshold info passes BIP-445 ValidateThresholdInfo (C++ and ABI)");
    // Each secret share matches its pubshare.
    for (std::uint32_t i = 0; i < n; ++i) {
        cdkg::HostPubkey ppk{};
        CHECK(cdkg::HostpubkeyGen(shares[i], ppk).ok() && ppk == info.pubshares[i],
              "E2E: secshare " + std::to_string(i) + " * G == pubshare " + std::to_string(i));
    }

    // BIP-445 signing by every 2-subset; the signature verifies under the
    // x-only threshold key.
    b445::TweakContext tw;
    CHECK(b445::ThreshPubkeyAndTweak(info.thresh_pk, {}, {}, tw).ok(), "E2E: BIP-445 key context");
    b445::XonlyPk const xpk = b445::GetXonlyPk(tw);
    std::vector<std::vector<std::uint32_t>> const subsets = {{0, 1}, {0, 2}, {1, 2}};
    std::uint32_t round = 0;
    for (const auto& ids : subsets) {
        std::string const lbl = "E2E: signers {" + std::to_string(ids[0]) + "," + std::to_string(ids[1]) + "}";
        std::vector<std::uint8_t> msg = {'c', 'h', 'i', 'l', 'l', 'd', 'k', 'g', static_cast<std::uint8_t>(round)};
        b445::SessionContext sc;
        sc.n = n;
        sc.t = t;
        sc.ids = ids;
        sc.pubshares = std::vector<b445::PlainPk>{info.pubshares[ids[0]], info.pubshares[ids[1]]};
        sc.thresh_pk = info.thresh_pk;
        sc.msg = msg;
        std::vector<b445::SecNonce> secn(2);
        std::vector<b445::PubNonce> pubn(2);
        bool ok = true;
        for (std::size_t j = 0; j < 2; ++j) {
            std::uint32_t const id = ids[j];
            ok = b445::NonceGen(seeded(0xB445, round * 2 + static_cast<std::uint32_t>(j)), &shares[id], &id,
                                &info.pubshares[id], &xpk, &msg, nullptr, secn[j], pubn[j]).ok() && ok;
        }
        ok = b445::NonceAgg(pubn, sc.aggnonce).ok() && ok;
        std::vector<b445::PartialSig> psigs(2);
        for (std::size_t j = 0; j < 2; ++j) {
            ok = b445::Sign(secn[j], shares[ids[j]], ids[j], sc, psigs[j]).ok() && ok;
            bool valid = false;
            ok = b445::PartialSigVerify(psigs[j], pubn, n, t, ids, *sc.pubshares, info.thresh_pk, {}, {}, msg, j,
                                        valid).ok() && valid && ok;
        }
        b445::Signature sig{};
        ok = b445::PartialSigAgg(psigs, sc, sig).ok() && ok;
        CHECK(ok, lbl + " BIP-445 round completes (NonceGen/NonceAgg/Sign/PartialSigVerify/PartialSigAgg)");
        CHECK(secp256k1::schnorr_verify(xpk.data(), msg.data(), msg.size(),
                                        secp256k1::SchnorrSignature::from_bytes(sig.data())),
              lbl + " schnorr_verify accepts the threshold signature");
        std::array<std::uint8_t, 32> m32{};
        std::memcpy(m32.data(), msg.data(), msg.size());
        // A 32-byte message through the C ABI verifier as well.
        b445::SessionContext sc32 = sc;
        sc32.msg.assign(m32.begin(), m32.end());
        std::vector<b445::SecNonce> sn2(2);
        std::vector<b445::PubNonce> pn2(2);
        bool ok32 = true;
        for (std::size_t j = 0; j < 2; ++j) {
            std::uint32_t const id = ids[j];
            ok32 = b445::NonceGen(seeded(0xB446, round * 2 + static_cast<std::uint32_t>(j)), &shares[id], &id,
                                  &info.pubshares[id], &xpk, &sc32.msg, nullptr, sn2[j], pn2[j]).ok() && ok32;
        }
        ok32 = b445::NonceAgg(pn2, sc32.aggnonce).ok() && ok32;
        std::vector<b445::PartialSig> ps2(2);
        for (std::size_t j = 0; j < 2; ++j) ok32 = b445::Sign(sn2[j], shares[ids[j]], ids[j], sc32, ps2[j]).ok() && ok32;
        b445::Signature sig32{};
        ok32 = b445::PartialSigAgg(ps2, sc32, sig32).ok() && ok32;
        CHECK(ok32 && ufsecp_schnorr_verify(ctx, m32.data(), sig32.data(), xpk.data()) == UFSECP_OK,
              lbl + " ufsecp_schnorr_verify accepts a 32-byte-message threshold signature");
        std::vector<std::uint8_t> other(msg);
        other[0] ^= 1;
        CHECK(!secp256k1::schnorr_verify(xpk.data(), other.data(), other.size(),
                                         secp256k1::SchnorrSignature::from_bytes(sig.data())),
              lbl + " wrong message rejected");
        ++round;
    }

    // Recovery reproduces every secret share and the threshold info.
    for (std::uint32_t i = 0; i < n; ++i) {
        cdkg::Bytes32 rs{};
        cdkg::ThresholdInfo ri;
        cdkg::SessionParams rp;
        CHECK(cdkg::ParticipantRecover(s.seckeys[i], rd, rs, ri, rp).ok() && rs == shares[i] &&
                  ri.thresh_pk == info.thresh_pk && ri.pubshares == info.pubshares && rp == s.params,
              "E2E: participant_recover " + std::to_string(i) + " reproduces the secret share");
        AbiRecover const a = abi_recover(ctx, &s.seckeys[i], rd);
        CHECK(a.rc == UFSECP_OK && std::memcmp(a.share, shares[i].data(), 32) == 0 && a.n == n && a.t == t,
              "E2E: ABI participant_recover " + std::to_string(i) + " reproduces the secret share");
    }
    // Recovery acknowledgments from everyone verify.
    std::vector<cdkg::Signature> acks(n);
    bool acks_ok = true;
    for (std::uint32_t i = 0; i < n; ++i) {
        acks_ok = cdkg::RecoveryAckSign(s.seckeys[i], rd, s.params, seeded(0xACC, i), acks[i]).ok() && acks_ok;
    }
    CHECK(acks_ok && cdkg::RecoveryAcksVerify(rd, s.params, acks).ok(), "E2E: recovery acknowledgments verify");
    std::swap(acks[0], acks[1]);
    cdkg::Error const ae = cdkg::RecoveryAcksVerify(rd, s.params, acks);
    CHECK(ae.status == cdkg::Status::InvalidRecoveryAck && ae.participant_id == 0,
          "E2E: swapped acknowledgments blame participant 0");
}

} // namespace

int test_chilldkg_vectors_run() {
    g_pass = 0;
    g_fail = 0;
    (void)std::printf("\n=== ChillDKG (DRAFT v0.3.0-dev @6d02583c): reference vectors + negative fixtures + E2E ===\n");

    ufsecp_ctx* ctx = nullptr;
    if (ufsecp_ctx_create(&ctx) != UFSECP_OK || ctx == nullptr) {
        (void)std::printf("  [FAIL] ufsecp_ctx_create failed\n");
        return 1;
    }

    namespace v = chilldkg_vectors;
    CHECK(std::string(v::kUpstreamCommit) == "6d02583c7c251125f88552915b70380816a6e6e6",
          "vectors pinned to upstream commit 6d02583c");
#define CDKG_LOAD(stem, json) \
    load_vector_file(v::k_##stem##_lines, v::k_##stem##_line_count, v::k_##stem##_sha256, v::k_##stem##_size, \
                     v::k_##stem##_path, json)
    Json j_hpk, j_ph, j_s1, j_s2, j_fin, j_inv, j_c1, j_cf, j_ci, j_rec, j_as, j_av;
    bool loaded = true;
    loaded = CDKG_LOAD(hostpubkey_gen, j_hpk) && loaded;
    loaded = CDKG_LOAD(params_hash, j_ph) && loaded;
    loaded = CDKG_LOAD(participant_step1, j_s1) && loaded;
    loaded = CDKG_LOAD(participant_step2, j_s2) && loaded;
    loaded = CDKG_LOAD(participant_finalize, j_fin) && loaded;
    loaded = CDKG_LOAD(participant_investigate, j_inv) && loaded;
    loaded = CDKG_LOAD(coordinator_step1, j_c1) && loaded;
    loaded = CDKG_LOAD(coordinator_finalize, j_cf) && loaded;
    loaded = CDKG_LOAD(coordinator_investigate, j_ci) && loaded;
    loaded = CDKG_LOAD(recover, j_rec) && loaded;
    loaded = CDKG_LOAD(recovery_ack_sign, j_as) && loaded;
    loaded = CDKG_LOAD(recovery_acks_verify, j_av) && loaded;
#undef CDKG_LOAD
    if (loaded) {
        run_hostpubkey_gen(ctx, j_hpk);
        run_params_hash(ctx, j_ph);
        run_participant_step1(ctx, j_s1);
        run_participant_step2(ctx, j_s2);
        run_participant_finalize(ctx, j_fin);
        run_participant_investigate(ctx, j_inv);
        run_coordinator_step1(ctx, j_c1);
        run_coordinator_finalize(ctx, j_cf);
        run_coordinator_investigate(ctx, j_ci);
        run_recover(ctx, j_rec);
        run_recovery_ack_sign(ctx, j_as);
        run_recovery_acks_verify(ctx, j_av);
    }
    run_negative(ctx);
    run_abi_hostile_edges(ctx);
    run_e2e(ctx);

    ufsecp_ctx_destroy(ctx);
    (void)std::printf("\n--- ChillDKG Summary: %d passed, %d failed ---\n\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

#ifdef STANDALONE_TEST
int main() {
    return test_chilldkg_vectors_run();
}
#endif
