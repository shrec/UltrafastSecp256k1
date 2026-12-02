/* ============================================================================
 * ChillDKG distributed key generation for FROST (DRAFT spec v0.3.0-dev) -- C ABI
 * ============================================================================
 * Included by ufsecp_impl.cpp (unity build). Not a standalone compilation unit.
 * All includes, type aliases and helpers are provided by ufsecp_impl.cpp.
 *
 * Every wrapper does ONLY NULL / count / capacity checks, copies the inputs
 * and delegates to secp256k1::chilldkg, so spec errors are reported in the
 * reference's order with the reference's culprit. A spec exception sets the
 * context message to the reference's message string (or the exception class
 * name where the reference has none) and fills the optional fault_out.
 *
 * Fail-closed contract: every output buffer is zeroed first whenever it is
 * non-NULL, so every failure (including NULL ctx / NULL args) leaves zeros.
 * Single-use states: state1 / state2 / cstate / invdata are zeroed in the
 * caller's buffer on EVERY return path of the consuming function, after the
 * capacity checks (which read only the public (t, n) header). Secret copies
 * (host secret key, randomness, aux randomness, state2 / invdata bytes, the
 * secret share) live in erasing holders (SecureEraseGuard / OpaqueState).
 * ============================================================================ */

namespace {

namespace cdkg = secp256k1::chilldkg;

// Hostile-count bound for every list read from the caller. Any count above
// it fails the spec's count / length checks anyway, so the wrappers pass a
// short placeholder list instead of reading it.
constexpr std::size_t kChillDkgCountCap = cdkg::kMaxParticipants + 1U;

uint32_t chilldkg_fault_kind(cdkg::Status s) {
    switch (s) {
    case cdkg::Status::Ok: return UFSECP_CHILLDKG_FAULT_NONE;
    case cdkg::Status::HostSeckeyError: return UFSECP_CHILLDKG_FAULT_HOSTSECKEY;
    case cdkg::Status::InvalidHostPubkey: return UFSECP_CHILLDKG_FAULT_INVALID_HOSTPUBKEY;
    case cdkg::Status::DuplicateHostPubkey: return UFSECP_CHILLDKG_FAULT_DUPLICATE_HOSTPUBKEY;
    case cdkg::Status::ThresholdOrCount: return UFSECP_CHILLDKG_FAULT_THRESHOLD_OR_COUNT;
    case cdkg::Status::Randomness: return UFSECP_CHILLDKG_FAULT_RANDOMNESS;
    case cdkg::Status::LengthDoesNotMatchParams: return UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS;
    case cdkg::Status::FaultyParticipant: return UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT;
    case cdkg::Status::FaultyParticipantOrCoordinator:
        return UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT_OR_COORDINATOR;
    case cdkg::Status::FaultyCoordinator: return UFSECP_CHILLDKG_FAULT_FAULTY_COORDINATOR;
    case cdkg::Status::UnknownFaultyParticipantOrCoordinator:
        return UFSECP_CHILLDKG_FAULT_UNKNOWN_FAULTY_PARTICIPANT_OR_COORDINATOR;
    case cdkg::Status::RecoveryData: return UFSECP_CHILLDKG_FAULT_RECOVERY_DATA;
    case cdkg::Status::InvalidRecoveryAck: return UFSECP_CHILLDKG_FAULT_INVALID_RECOVERY_ACK;
    case cdkg::Status::InvalidState: return UFSECP_CHILLDKG_FAULT_INVALID_STATE;
    case cdkg::Status::Internal: return UFSECP_CHILLDKG_FAULT_INTERNAL;
    }
    return UFSECP_CHILLDKG_FAULT_INTERNAL;
}

void chilldkg_clear_fault(ufsecp_chilldkg_fault* fault_out) {
    if (fault_out != nullptr) {
        fault_out->kind = UFSECP_CHILLDKG_FAULT_NONE;
        fault_out->participant_id = 0;
        fault_out->participant_id2 = 0;
    }
}

ufsecp_error_t chilldkg_error(ufsecp_ctx* ctx, const cdkg::Error& err, ufsecp_chilldkg_fault* fault_out) {
    if (err.ok()) return UFSECP_OK;
    if (fault_out != nullptr) {
        fault_out->kind = chilldkg_fault_kind(err.status);
        fault_out->participant_id = err.participant_id;
        fault_out->participant_id2 = err.participant_id2;
    }
    ufsecp_error_t code = UFSECP_ERR_BAD_INPUT;
    switch (err.status) {
    case cdkg::Status::HostSeckeyError: code = UFSECP_ERR_BAD_KEY; break;
    case cdkg::Status::InvalidHostPubkey: code = UFSECP_ERR_BAD_PUBKEY; break;
    case cdkg::Status::InvalidRecoveryAck: code = UFSECP_ERR_VERIFY_FAIL; break;
    case cdkg::Status::Internal: code = UFSECP_ERR_INTERNAL; break;
    default: code = UFSECP_ERR_BAD_INPUT; break;
    }
    const char* msg = (err.message != nullptr && err.message[0] != '\0') ? err.message
                                                                          : cdkg::StatusName(err.status);
    return ctx_set_err(ctx, code, msg);
}

void chilldkg_zero(uint8_t* p, size_t len) {
    if (p != nullptr && len != 0) std::memset(p, 0, len);
}

// Largest valid serialization of each caller-held state (t = n = 128); a
// longer declared length can never parse, so it is rejected before any
// allocation is sized from it.
constexpr size_t kChillDkgMaxN       = UFSECP_CHILLDKG_MAX_PARTICIPANTS;
constexpr size_t kChillDkgState1Max  = UFSECP_CHILLDKG_STATE1_LEN(kChillDkgMaxN);
constexpr size_t kChillDkgState2Max  = UFSECP_CHILLDKG_STATE2_LEN(kChillDkgMaxN, kChillDkgMaxN);
constexpr size_t kChillDkgCstateMax  = UFSECP_CHILLDKG_CSTATE_LEN(kChillDkgMaxN, kChillDkgMaxN);
constexpr size_t kChillDkgInvdataMax = UFSECP_CHILLDKG_INVDATA_LEN(kChillDkgMaxN);

// A caller state whose declared length exceeds max_len: zero the caller's
// buffer (it is consumed) and report true. No allocation, cannot throw.
bool chilldkg_state_oversized(uint8_t* buf, size_t len, size_t max_len) noexcept {
    if (len <= max_len) return false;
    if (buf != nullptr) secp256k1::detail::secure_erase(buf, len);
    return true;
}

ufsecp_error_t chilldkg_oversized_error(ufsecp_ctx* ctx, ufsecp_chilldkg_fault* fault_out) {
    cdkg::Error err;
    err.status = cdkg::Status::InvalidState;
    err.message = "ChillDKG state length exceeds the largest valid state";
    return chilldkg_error(ctx, err, fault_out);  // UFSECP_ERR_BAD_INPUT, fault INVALID_STATE
}

// Consume a caller state buffer (len already bounded by the caller): copy it
// into an erasing holder and zero the caller's buffer. The wipe runs from a
// destructor, so an allocation failure in reserve/assign still zeroes the
// caller's buffer while the exception unwinds to UFSECP_CATCH_RETURN.
void chilldkg_take(uint8_t* buf, size_t len, cdkg::OpaqueState& out) {
    out.clear();
    if (buf == nullptr || len == 0) return;
    struct CallerWipe {
        uint8_t* p;
        size_t n;
        ~CallerWipe() { secp256k1::detail::secure_erase(p, n); }
    } const wipe{buf, len};
    out.bytes.reserve(len);
    out.bytes.assign(buf, buf + len);
}

// Session parameters from a caller buffer. A count above the cap fails the
// spec's count check whatever the keys are, so only the first cap keys are
// read (the result is still n > 128).
cdkg::SessionParams chilldkg_params(const uint8_t* hostpubkeys33, size_t n, uint32_t t) {
    cdkg::SessionParams p;
    p.t = t;
    size_t const m = n < kChillDkgCountCap ? n : kChillDkgCountCap;
    p.hostpubkeys.resize(m);
    for (size_t i = 0; i < m; ++i) std::memcpy(p.hostpubkeys[i].data(), hostpubkeys33 + 33 * i, 33);
    return p;
}

// Participant messages from (concatenated buffer, lengths). The engine only
// checks the count against n and each length against the spec length, so a
// count above the cap becomes a placeholder list of cap entries and a
// message whose length is wrong becomes a 1-byte placeholder (still wrong);
// neither is read. Returns false on a length-sum overflow.
bool chilldkg_pmsgs(const uint8_t* pmsgs, const size_t* lens, size_t count,
                    const cdkg::SessionParams& params, std::vector<cdkg::Bytes>& out) {
    out.clear();
    if (count >= kChillDkgCountCap) {
        out.assign(kChillDkgCountCap, cdkg::Bytes(1, 0));
        return true;
    }
    size_t const n = params.hostpubkeys.size();
    bool const tn_ok = params.t >= 1 && params.t <= n && n <= cdkg::kMaxParticipants;
    size_t const want = tn_ok ? cdkg::ParticipantMsg1Len(params.t, n) : 0;
    out.resize(count);
    size_t off = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t const len = lens[i];
        if (len > SIZE_MAX - off) return false;
        if (!tn_ok || len != want) {
            out[i].assign(1, 0);
        } else {
            out[i].assign(pmsgs + off, pmsgs + off + len);
        }
        off += len;
    }
    return true;
}

// Public (t, n) header of a state blob, for the capacity checks.
bool chilldkg_peek_state1(const uint8_t* s, size_t len, uint32_t& t, size_t& n) {
    if (s == nullptr || len < 16 || std::memcmp(s, "CDS1", 4) != 0) return false;
    t = (uint32_t(s[4]) << 24) | (uint32_t(s[5]) << 16) | (uint32_t(s[6]) << 8) | uint32_t(s[7]);
    n = (size_t(s[8]) << 24) | (size_t(s[9]) << 16) | (size_t(s[10]) << 8) | size_t(s[11]);
    return t >= 1 && t <= n && n <= cdkg::kMaxParticipants;
}

// state2 = "CDS2" || secshare || eq_input; cstate = "CDSC" || eq_input;
// eq_input = be32(t) || 33t || 98n (hostpubkeys, pubnonces, enc_secshares).
bool chilldkg_peek_eq(const uint8_t* s, size_t len, const char* magic, size_t eq_off,
                      uint32_t& t, size_t& n) {
    if (s == nullptr || len < eq_off + 4 || std::memcmp(s, magic, 4) != 0) return false;
    const uint8_t* e = s + eq_off;
    t = (uint32_t(e[0]) << 24) | (uint32_t(e[1]) << 16) | (uint32_t(e[2]) << 8) | uint32_t(e[3]);
    if (t < 1 || t > cdkg::kMaxParticipants) return false;
    size_t const head = eq_off + 4 + 33U * t;
    if (len < head || (len - head) % 98 != 0) return false;
    n = (len - head) / 98;
    return t <= n && n <= cdkg::kMaxParticipants;
}

void chilldkg_write_info(const cdkg::ThresholdInfo& info, uint8_t* thresh_pk33_out,
                         uint8_t* pubshares33_out) {
    std::memcpy(thresh_pk33_out, info.thresh_pk.data(), 33);
    for (size_t i = 0; i < info.pubshares.size(); ++i) {
        std::memcpy(pubshares33_out + 33 * i, info.pubshares[i].data(), 33);
    }
}

} // namespace

ufsecp_error_t ufsecp_chilldkg_hostpubkey_gen(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    uint8_t hostpubkey33_out[33]) {
    chilldkg_zero(hostpubkey33_out, 33);
    if (SECP256K1_UNLIKELY(!ctx || !hostseckey32 || !hostpubkey33_out)) return UFSECP_ERR_NULL_ARG;
    ctx_clear_err(ctx);
    try {
    cdkg::HostSeckey sk;
    SecureEraseGuard<cdkg::HostSeckey> sk_guard(&sk);
    std::memcpy(sk.data(), hostseckey32, 32);
    cdkg::HostPubkey pk{};
    auto const err = cdkg::HostpubkeyGen(sk, pk);
    if (!err.ok()) return chilldkg_error(ctx, err, nullptr);
    std::memcpy(hostpubkey33_out, pk.data(), 33);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_params_hash(
    ufsecp_ctx* ctx,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    uint8_t params_hash32_out[32],
    ufsecp_chilldkg_fault* fault_out) {
    // Variable-time: every input is public.
    chilldkg_zero(params_hash32_out, 32);
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || !params_hash32_out || (!hostpubkeys33 && n != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::Bytes32 h{};
    auto const err = cdkg::ParamsHash(chilldkg_params(hostpubkeys33, n, t), h);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    std::memcpy(params_hash32_out, h.data(), 32);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_participant_step1(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t random32[32],
    uint8_t* state1_out, size_t state1_len,
    uint8_t* pmsg1_out, size_t pmsg1_len,
    ufsecp_chilldkg_fault* fault_out) {
    chilldkg_zero(state1_out, state1_len);
    chilldkg_zero(pmsg1_out, pmsg1_len);
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || !hostseckey32 || !random32 || !state1_out || !pmsg1_out ||
                           (!hostpubkeys33 && n != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::HostSeckey sk;
    SecureEraseGuard<cdkg::HostSeckey> sk_guard(&sk);
    std::memcpy(sk.data(), hostseckey32, 32);
    cdkg::Bytes32 rnd;
    SecureEraseGuard<cdkg::Bytes32> rnd_guard(&rnd);
    std::memcpy(rnd.data(), random32, 32);
    cdkg::ParticipantState1 st;
    cdkg::Bytes pmsg;
    auto const err = cdkg::ParticipantStep1(sk, chilldkg_params(hostpubkeys33, n, t), rnd, st, pmsg);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    if (state1_len < st.bytes.size() || pmsg1_len < pmsg.size()) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    std::memcpy(state1_out, st.bytes.data(), st.bytes.size());
    std::memcpy(pmsg1_out, pmsg.data(), pmsg.size());
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_participant_step2(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    uint8_t* state1, size_t state1_len,
    const uint8_t* cmsg1, size_t cmsg1_len,
    const uint8_t aux_rand32[32],
    uint8_t* state2_out, size_t state2_len,
    uint8_t pmsg2_out[64],
    uint8_t* invdata_out, size_t invdata_len,
    ufsecp_chilldkg_fault* fault_out) {
    chilldkg_zero(state2_out, state2_len);
    chilldkg_zero(pmsg2_out, 64);
    chilldkg_zero(invdata_out, invdata_len);
    chilldkg_clear_fault(fault_out);
    try {
    if (SECP256K1_UNLIKELY(!ctx || !hostseckey32 || !state1 || !aux_rand32 || !state2_out ||
                           !pmsg2_out || (!cmsg1 && cmsg1_len != 0))) {
        // A NULL-argument reject still consumes a non-NULL state1.
        if (state1 != nullptr) secp256k1::detail::secure_erase(state1, state1_len);
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (chilldkg_state_oversized(state1, state1_len, kChillDkgState1Max)) {
        return chilldkg_oversized_error(ctx, fault_out);
    }
    // Capacity checks from the public (t, n) header, BEFORE consuming state1.
    uint32_t t = 0;
    size_t n = 0;
    if (chilldkg_peek_state1(state1, state1_len, t, n) &&
        (state2_len < UFSECP_CHILLDKG_STATE2_LEN(t, n) ||
         (invdata_out != nullptr && invdata_len < UFSECP_CHILLDKG_INVDATA_LEN(n)))) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    cdkg::ParticipantState1 st1;
    chilldkg_take(state1, state1_len, st1);
    cdkg::HostSeckey sk;
    SecureEraseGuard<cdkg::HostSeckey> sk_guard(&sk);
    std::memcpy(sk.data(), hostseckey32, 32);
    cdkg::Bytes32 aux;
    SecureEraseGuard<cdkg::Bytes32> aux_guard(&aux);
    std::memcpy(aux.data(), aux_rand32, 32);
    cdkg::Bytes const cm = cmsg1_len == 0 ? cdkg::Bytes() : cdkg::Bytes(cmsg1, cmsg1 + cmsg1_len);
    cdkg::ParticipantState2 st2;
    cdkg::Signature sig{};
    cdkg::InvestigationData inv;
    auto const err = cdkg::ParticipantStep2(sk, st1, cm, aux, st2, sig,
                                            invdata_out != nullptr ? &inv : nullptr);
    if (!err.ok()) {
        if (err.status == cdkg::Status::UnknownFaultyParticipantOrCoordinator &&
            invdata_out != nullptr && inv.bytes.size() <= invdata_len) {
            std::memcpy(invdata_out, inv.bytes.data(), inv.bytes.size());
        }
        return chilldkg_error(ctx, err, fault_out);
    }
    if (state2_len < st2.bytes.size()) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    std::memcpy(state2_out, st2.bytes.data(), st2.bytes.size());
    std::memcpy(pmsg2_out, sig.data(), 64);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_participant_finalize(
    ufsecp_ctx* ctx,
    uint8_t* state2, size_t state2_len,
    const uint8_t* cmsg2, size_t cmsg2_len,
    uint8_t secshare32_out[32],
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* recovery_data_out, size_t recovery_data_len,
    ufsecp_chilldkg_fault* fault_out) {
    chilldkg_zero(secshare32_out, 32);
    chilldkg_zero(thresh_pk33_out, 33);
    chilldkg_zero(pubshares33_out, pubshares_len);
    chilldkg_zero(recovery_data_out, recovery_data_len);
    chilldkg_clear_fault(fault_out);
    try {
    if (SECP256K1_UNLIKELY(!ctx || !state2 || !secshare32_out || !thresh_pk33_out ||
                           !pubshares33_out || !recovery_data_out || (!cmsg2 && cmsg2_len != 0))) {
        if (state2 != nullptr) secp256k1::detail::secure_erase(state2, state2_len);
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (chilldkg_state_oversized(state2, state2_len, kChillDkgState2Max)) {
        return chilldkg_oversized_error(ctx, fault_out);
    }
    uint32_t t = 0;
    size_t n = 0;
    if (chilldkg_peek_eq(state2, state2_len, "CDS2", 36, t, n) &&
        (pubshares_len < 33 * n || recovery_data_len < UFSECP_CHILLDKG_RECOVERY_DATA_LEN(t, n))) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    cdkg::ParticipantState2 st2;
    chilldkg_take(state2, state2_len, st2);
    cdkg::Bytes const cm = cmsg2_len == 0 ? cdkg::Bytes() : cdkg::Bytes(cmsg2, cmsg2 + cmsg2_len);
    cdkg::Bytes32 share{};
    SecureEraseGuard<cdkg::Bytes32> share_guard(&share);
    cdkg::ThresholdInfo info;
    cdkg::Bytes rd;
    auto const err = cdkg::ParticipantFinalize(st2, cm, share, info, rd);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    if (pubshares_len < 33 * info.pubshares.size() || recovery_data_len < rd.size()) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    std::memcpy(secshare32_out, share.data(), 32);
    chilldkg_write_info(info, thresh_pk33_out, pubshares33_out);
    std::memcpy(recovery_data_out, rd.data(), rd.size());
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_participant_investigate(
    ufsecp_ctx* ctx,
    uint8_t* invdata, size_t invdata_len,
    const uint8_t* cinv, size_t cinv_len,
    ufsecp_chilldkg_fault* fault_out) {
    chilldkg_clear_fault(fault_out);
    try {
    // invdata is consumed on every path: an oversized declared length is
    // erased without allocating, anything else is taken (and erased) here.
    bool const oversized = chilldkg_state_oversized(invdata, invdata_len, kChillDkgInvdataMax);
    cdkg::InvestigationData inv;
    if (!oversized) chilldkg_take(invdata, invdata_len, inv);
    if (SECP256K1_UNLIKELY(!ctx || !invdata || (!cinv && cinv_len != 0))) return UFSECP_ERR_NULL_ARG;
    ctx_clear_err(ctx);
    if (oversized) return chilldkg_oversized_error(ctx, fault_out);
    cdkg::Bytes const ci = cinv_len == 0 ? cdkg::Bytes() : cdkg::Bytes(cinv, cinv + cinv_len);
    return chilldkg_error(ctx, cdkg::ParticipantInvestigate(inv, ci), fault_out);
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_coordinator_step1(
    ufsecp_ctx* ctx,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t* pmsgs1, const size_t* pmsg1_lens, size_t n_pmsgs1,
    uint8_t* cstate_out, size_t cstate_len,
    uint8_t* cmsg1_out, size_t cmsg1_len,
    ufsecp_chilldkg_fault* fault_out) {
    // Variable-time: every input is public.
    chilldkg_zero(cstate_out, cstate_len);
    chilldkg_zero(cmsg1_out, cmsg1_len);
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || !cstate_out || !cmsg1_out || (!hostpubkeys33 && n != 0) ||
                           (!pmsg1_lens && n_pmsgs1 != 0) || (!pmsgs1 && n_pmsgs1 != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::SessionParams const params = chilldkg_params(hostpubkeys33, n, t);
    std::vector<cdkg::Bytes> msgs;
    if (!chilldkg_pmsgs(pmsgs1, pmsg1_lens, n_pmsgs1, params, msgs)) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "ChillDKG message lengths overflow");
    }
    cdkg::CoordinatorState st;
    cdkg::Bytes cm;
    auto const err = cdkg::CoordinatorStep1(msgs, params, st, cm);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    if (cstate_len < st.bytes.size() || cmsg1_len < cm.size()) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    std::memcpy(cstate_out, st.bytes.data(), st.bytes.size());
    std::memcpy(cmsg1_out, cm.data(), cm.size());
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_coordinator_finalize(
    ufsecp_ctx* ctx,
    uint8_t* cstate, size_t cstate_len,
    const uint8_t* pmsgs2, size_t n_pmsgs2,
    uint8_t* cmsg2_out, size_t cmsg2_len,
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* recovery_data_out, size_t recovery_data_len,
    ufsecp_chilldkg_fault* fault_out) {
    // Variable-time: every input is public.
    chilldkg_zero(cmsg2_out, cmsg2_len);
    chilldkg_zero(thresh_pk33_out, 33);
    chilldkg_zero(pubshares33_out, pubshares_len);
    chilldkg_zero(recovery_data_out, recovery_data_len);
    chilldkg_clear_fault(fault_out);
    try {
    if (SECP256K1_UNLIKELY(!ctx || !cstate || !cmsg2_out || !thresh_pk33_out || !pubshares33_out ||
                           !recovery_data_out || (!pmsgs2 && n_pmsgs2 != 0))) {
        if (cstate != nullptr) secp256k1::detail::secure_erase(cstate, cstate_len);
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (chilldkg_state_oversized(cstate, cstate_len, kChillDkgCstateMax)) {
        return chilldkg_oversized_error(ctx, fault_out);
    }
    uint32_t t = 0;
    size_t n = 0;
    if (chilldkg_peek_eq(cstate, cstate_len, "CDSC", 4, t, n) &&
        (cmsg2_len < UFSECP_CHILLDKG_CMSG2_LEN(n) || pubshares_len < 33 * n ||
         recovery_data_len < UFSECP_CHILLDKG_RECOVERY_DATA_LEN(t, n))) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    cdkg::CoordinatorState st;
    chilldkg_take(cstate, cstate_len, st);
    size_t const m = n_pmsgs2 < kChillDkgCountCap ? n_pmsgs2 : kChillDkgCountCap;
    std::vector<cdkg::Signature> sigs(m);
    if (n_pmsgs2 < kChillDkgCountCap) {
        for (size_t i = 0; i < m; ++i) std::memcpy(sigs[i].data(), pmsgs2 + 64 * i, 64);
    }
    cdkg::Bytes cm;
    cdkg::ThresholdInfo info;
    cdkg::Bytes rd;
    auto const err = cdkg::CoordinatorFinalize(st, sigs, cm, info, rd);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    if (cmsg2_len < cm.size() || pubshares_len < 33 * info.pubshares.size() ||
        recovery_data_len < rd.size()) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    std::memcpy(cmsg2_out, cm.data(), cm.size());
    chilldkg_write_info(info, thresh_pk33_out, pubshares33_out);
    std::memcpy(recovery_data_out, rd.data(), rd.size());
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_coordinator_investigate(
    ufsecp_ctx* ctx,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t* pmsgs1, const size_t* pmsg1_lens, size_t n_pmsgs1,
    uint8_t* cinvs_out, size_t cinvs_len,
    ufsecp_chilldkg_fault* fault_out) {
    // Variable-time: every input is public.
    chilldkg_zero(cinvs_out, cinvs_len);
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || !cinvs_out || (!hostpubkeys33 && n != 0) ||
                           (!pmsg1_lens && n_pmsgs1 != 0) || (!pmsgs1 && n_pmsgs1 != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::SessionParams const params = chilldkg_params(hostpubkeys33, n, t);
    std::vector<cdkg::Bytes> msgs;
    if (!chilldkg_pmsgs(pmsgs1, pmsg1_lens, n_pmsgs1, params, msgs)) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "ChillDKG message lengths overflow");
    }
    std::vector<cdkg::Bytes> cinvs;
    auto const err = cdkg::CoordinatorInvestigate(msgs, params, cinvs);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    size_t total = 0;
    for (const auto& c : cinvs) total += c.size();
    if (cinvs_len < total) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    size_t off = 0;
    for (const auto& c : cinvs) {
        std::memcpy(cinvs_out + off, c.data(), c.size());
        off += c.size();
    }
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

namespace {

ufsecp_error_t chilldkg_write_recovered(ufsecp_ctx* ctx, const cdkg::ThresholdInfo& info,
                                        const cdkg::SessionParams& params, uint32_t* t_out,
                                        uint8_t* thresh_pk33_out, uint8_t* pubshares33_out,
                                        size_t pubshares_len, uint8_t* hostpubkeys33_out,
                                        size_t hostpubkeys_len, size_t* n_out) {
    size_t const n = params.hostpubkeys.size();
    if (pubshares_len < 33 * n || hostpubkeys_len < 33 * n) {
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL, "ChillDKG output buffer too small");
    }
    *t_out = info.t;
    chilldkg_write_info(info, thresh_pk33_out, pubshares33_out);
    for (size_t i = 0; i < n; ++i) std::memcpy(hostpubkeys33_out + 33 * i, params.hostpubkeys[i].data(), 33);
    *n_out = n;
    return UFSECP_OK;
}

} // namespace

ufsecp_error_t ufsecp_chilldkg_participant_recover(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    const uint8_t* recovery_data, size_t recovery_data_len,
    uint8_t secshare32_out[32],
    uint32_t* t_out,
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* hostpubkeys33_out, size_t hostpubkeys_len,
    size_t* n_out,
    ufsecp_chilldkg_fault* fault_out) {
    chilldkg_zero(secshare32_out, 32);
    if (t_out != nullptr) *t_out = 0;
    if (n_out != nullptr) *n_out = 0;
    chilldkg_zero(thresh_pk33_out, 33);
    chilldkg_zero(pubshares33_out, pubshares_len);
    chilldkg_zero(hostpubkeys33_out, hostpubkeys_len);
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || !hostseckey32 || !secshare32_out || !t_out || !thresh_pk33_out ||
                           !pubshares33_out || !hostpubkeys33_out || !n_out ||
                           (!recovery_data && recovery_data_len != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::HostSeckey sk;
    SecureEraseGuard<cdkg::HostSeckey> sk_guard(&sk);
    std::memcpy(sk.data(), hostseckey32, 32);
    cdkg::Bytes const rd = recovery_data_len == 0
                               ? cdkg::Bytes()
                               : cdkg::Bytes(recovery_data, recovery_data + recovery_data_len);
    cdkg::Bytes32 share{};
    SecureEraseGuard<cdkg::Bytes32> share_guard(&share);
    cdkg::ThresholdInfo info;
    cdkg::SessionParams params;
    auto const err = cdkg::ParticipantRecover(sk, rd, share, info, params);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    ufsecp_error_t const rc = chilldkg_write_recovered(ctx, info, params, t_out, thresh_pk33_out,
                                                       pubshares33_out, pubshares_len,
                                                       hostpubkeys33_out, hostpubkeys_len, n_out);
    if (rc != UFSECP_OK) return rc;
    std::memcpy(secshare32_out, share.data(), 32);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_coordinator_recover(
    ufsecp_ctx* ctx,
    const uint8_t* recovery_data, size_t recovery_data_len,
    uint32_t* t_out,
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* hostpubkeys33_out, size_t hostpubkeys_len,
    size_t* n_out,
    ufsecp_chilldkg_fault* fault_out) {
    // Variable-time: every input is public.
    if (t_out != nullptr) *t_out = 0;
    if (n_out != nullptr) *n_out = 0;
    chilldkg_zero(thresh_pk33_out, 33);
    chilldkg_zero(pubshares33_out, pubshares_len);
    chilldkg_zero(hostpubkeys33_out, hostpubkeys_len);
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || !t_out || !thresh_pk33_out || !pubshares33_out ||
                           !hostpubkeys33_out || !n_out || (!recovery_data && recovery_data_len != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::Bytes const rd = recovery_data_len == 0
                               ? cdkg::Bytes()
                               : cdkg::Bytes(recovery_data, recovery_data + recovery_data_len);
    cdkg::ThresholdInfo info;
    cdkg::SessionParams params;
    auto const err = cdkg::CoordinatorRecover(rd, info, params);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    return chilldkg_write_recovered(ctx, info, params, t_out, thresh_pk33_out, pubshares33_out,
                                    pubshares_len, hostpubkeys33_out, hostpubkeys_len, n_out);
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_recovery_ack_sign(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    const uint8_t* recovery_data, size_t recovery_data_len,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t aux_rand32[32],
    uint8_t ack_sig64_out[64],
    ufsecp_chilldkg_fault* fault_out) {
    chilldkg_zero(ack_sig64_out, 64);
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || !hostseckey32 || !aux_rand32 || !ack_sig64_out ||
                           (!hostpubkeys33 && n != 0) || (!recovery_data && recovery_data_len != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::HostSeckey sk;
    SecureEraseGuard<cdkg::HostSeckey> sk_guard(&sk);
    std::memcpy(sk.data(), hostseckey32, 32);
    cdkg::Bytes32 aux;
    SecureEraseGuard<cdkg::Bytes32> aux_guard(&aux);
    std::memcpy(aux.data(), aux_rand32, 32);
    cdkg::Bytes const rd = recovery_data_len == 0
                               ? cdkg::Bytes()
                               : cdkg::Bytes(recovery_data, recovery_data + recovery_data_len);
    cdkg::Signature sig{};
    auto const err = cdkg::RecoveryAckSign(sk, rd, chilldkg_params(hostpubkeys33, n, t), aux, sig);
    if (!err.ok()) return chilldkg_error(ctx, err, fault_out);
    std::memcpy(ack_sig64_out, sig.data(), 64);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_chilldkg_recovery_acks_verify(
    ufsecp_ctx* ctx,
    const uint8_t* recovery_data, size_t recovery_data_len,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t* ack_sigs64, size_t n_acks,
    ufsecp_chilldkg_fault* fault_out) {
    // Variable-time: every input is public.
    chilldkg_clear_fault(fault_out);
    if (SECP256K1_UNLIKELY(!ctx || (!hostpubkeys33 && n != 0) || (!ack_sigs64 && n_acks != 0) ||
                           (!recovery_data && recovery_data_len != 0))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    cdkg::Bytes const rd = recovery_data_len == 0
                               ? cdkg::Bytes()
                               : cdkg::Bytes(recovery_data, recovery_data + recovery_data_len);
    size_t const m = n_acks < kChillDkgCountCap ? n_acks : kChillDkgCountCap;
    std::vector<cdkg::Signature> sigs(m);
    if (n_acks < kChillDkgCountCap) {
        for (size_t i = 0; i < m; ++i) std::memcpy(sigs[i].data(), ack_sigs64 + 64 * i, 64);
    }
    return chilldkg_error(ctx, cdkg::RecoveryAcksVerify(rd, chilldkg_params(hostpubkeys33, n, t), sigs),
                          fault_out);
    } UFSECP_CATCH_RETURN(ctx)
}
