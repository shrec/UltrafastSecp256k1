/* ============================================================================
 * BIP-445 FROST signing for BIP340 (DRAFT spec v0.12.1) -- C ABI
 * ============================================================================
 * Included by ufsecp_impl.cpp (unity build). Not a standalone compilation unit.
 * All includes, type aliases and helpers are provided by ufsecp_impl.cpp.
 *
 * Every wrapper does ONLY NULL / count / size checks and then delegates to
 * secp256k1::bip445, so spec errors are reported in the reference's order
 * (no secret is parsed at the ABI gate ahead of a session check). A spec
 * ValueError sets the context message to the spec's exact string.
 *
 * Fail-closed contract: every output buffer is zeroed first whenever it is
 * non-NULL, so every failure (including NULL ctx / NULL args) leaves zeros.
 * The secnonce passed to ufsecp_bip445_sign is zeroed on every return path.
 * Secret copies (secshare, secnonce, aux_rand, rand, the k1/k2 output) are
 * erased by RAII guards here and by bip445::SecretState inside the engine.
 * ============================================================================ */

namespace {

constexpr std::size_t kBip445MaxList = std::size_t{1} << 16;  // hostile-count bound

void bip445_set_blame(uint32_t* blame_out, size_t* culprit_out,
                      const secp256k1::bip445::Error& err) {
    if (blame_out != nullptr) {
        *blame_out = UFSECP_BIP445_BLAME_NONE;
        if (err.status == secp256k1::bip445::Status::InvalidContribution) {
            *blame_out = err.blame == secp256k1::bip445::Blame::Signer
                             ? UFSECP_BIP445_BLAME_SIGNER
                             : UFSECP_BIP445_BLAME_COORDINATOR;
        }
    }
    if (culprit_out != nullptr) {
        *culprit_out = (err.status == secp256k1::bip445::Status::InvalidContribution &&
                        err.blame == secp256k1::bip445::Blame::Signer)
                           ? err.index
                           : 0;
    }
}

void bip445_clear_blame(uint32_t* blame_out, size_t* culprit_out) {
    if (blame_out != nullptr) *blame_out = UFSECP_BIP445_BLAME_NONE;
    if (culprit_out != nullptr) *culprit_out = 0;
}

ufsecp_error_t bip445_error(ufsecp_ctx* ctx, const secp256k1::bip445::Error& err) {
    using secp256k1::bip445::Status;
    ufsecp_error_t code = UFSECP_ERR_BAD_INPUT;
    switch (err.status) {
    case Status::Ok: return UFSECP_OK;
    case Status::SecshareOutOfRange:
    case Status::SignerPubshareMismatch:
        code = UFSECP_ERR_BAD_KEY;
        break;
    case Status::ThreshPkInvalid:
    case Status::PubshareInvalid:
        code = UFSECP_ERR_BAD_PUBKEY;
        break;
    case Status::Internal:
        code = UFSECP_ERR_INTERNAL;
        break;
    default:
        code = UFSECP_ERR_BAD_INPUT;
        break;
    }
    std::string const msg = secp256k1::bip445::ErrorMessage(err);
    return ctx_set_err(ctx, code, msg.c_str());
}

// A (pointer, count) pair is valid if the pointer is non-NULL or the count is 0.
bool bip445_span_ok(const void* p, size_t count) {
    return p != nullptr || count == 0;
}

bool bip445_count_ok(size_t count) {
    return count <= kBip445MaxList;
}

std::vector<uint8_t> bip445_bytes(const uint8_t* p, size_t len) {
    return len == 0 ? std::vector<uint8_t>() : std::vector<uint8_t>(p, p + len);
}

// Session-parameter decoding shared by sign / det_sign / verify / agg.
// Returns false (NULL_ARG / BAD_INPUT already set) on a bad pointer or count.
bool bip445_session_inputs(ufsecp_ctx* ctx, ufsecp_error_t& rc,
                           const uint32_t* ids, size_t u,
                           const uint8_t* pubshares33,
                           const uint8_t* tweaks32, size_t n_tweaks,
                           const uint8_t* is_xonly, size_t n_is_xonly,
                           const uint8_t* msg, size_t msg_len,
                           std::vector<uint32_t>& ids_v,
                           std::optional<std::vector<secp256k1::bip445::PlainPk>>& pubshares_v,
                           std::vector<secp256k1::bip445::Bytes32>& tweaks_v,
                           std::vector<bool>& xonly_v,
                           std::vector<uint8_t>& msg_v) {
    if (!bip445_span_ok(ids, u) || !bip445_span_ok(tweaks32, n_tweaks) ||
        !bip445_span_ok(is_xonly, n_is_xonly) || !bip445_span_ok(msg, msg_len)) {
        rc = UFSECP_ERR_NULL_ARG;
        return false;
    }
    if (!bip445_count_ok(u) || !bip445_count_ok(n_tweaks) || !bip445_count_ok(n_is_xonly)) {
        rc = ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "BIP-445 list count too large");
        return false;
    }
    ids_v.assign(ids, ids + u);
    if (pubshares33 != nullptr) {
        std::vector<secp256k1::bip445::PlainPk> ps(u);
        for (size_t i = 0; i < u; ++i) std::memcpy(ps[i].data(), pubshares33 + i * 33, 33);
        pubshares_v = std::move(ps);
    }
    tweaks_v.resize(n_tweaks);
    for (size_t i = 0; i < n_tweaks; ++i) std::memcpy(tweaks_v[i].data(), tweaks32 + i * 32, 32);
    xonly_v.resize(n_is_xonly);
    for (size_t i = 0; i < n_is_xonly; ++i) xonly_v[i] = is_xonly[i] != 0;
    msg_v = bip445_bytes(msg, msg_len);
    return true;
}

} // namespace

ufsecp_error_t ufsecp_bip445_validate_threshold_info(
    ufsecp_ctx* ctx,
    uint32_t t,
    const uint8_t thresh_pk33[33],
    const uint8_t* pubshares33,
    const uint8_t* present,
    size_t n) {
    // Variable-time: every input is public.
    if (SECP256K1_UNLIKELY(!ctx || !thresh_pk33 || !bip445_span_ok(pubshares33, n))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (!bip445_count_ok(n)) return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "BIP-445 list count too large");
    try {
    std::vector<std::optional<secp256k1::bip445::PlainPk>> shares(n);
    for (size_t i = 0; i < n; ++i) {
        if (present != nullptr && present[i] == 0) continue;
        secp256k1::bip445::PlainPk pk;
        std::memcpy(pk.data(), pubshares33 + i * 33, 33);
        shares[i] = pk;
    }
    secp256k1::bip445::PlainPk tpk;
    std::memcpy(tpk.data(), thresh_pk33, 33);
    return bip445_error(ctx, secp256k1::bip445::ValidateThresholdInfo(t, tpk, shares));
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_bip445_thresh_pubkey_and_tweak(
    ufsecp_ctx* ctx,
    const uint8_t thresh_pk33[33],
    const uint8_t* tweaks32, size_t n_tweaks,
    const uint8_t* is_xonly, size_t n_is_xonly,
    uint8_t tweaked_pk33_out[33],
    uint8_t tweaked_xonly32_out[32]) {
    if (tweaked_pk33_out != nullptr) std::memset(tweaked_pk33_out, 0, 33);
    if (tweaked_xonly32_out != nullptr) std::memset(tweaked_xonly32_out, 0, 32);
    if (SECP256K1_UNLIKELY(!ctx || !thresh_pk33 || !tweaked_pk33_out || !tweaked_xonly32_out ||
                           !bip445_span_ok(tweaks32, n_tweaks) ||
                           !bip445_span_ok(is_xonly, n_is_xonly))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (!bip445_count_ok(n_tweaks) || !bip445_count_ok(n_is_xonly)) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "BIP-445 list count too large");
    }
    try {
    secp256k1::bip445::PlainPk tpk;
    std::memcpy(tpk.data(), thresh_pk33, 33);
    std::vector<secp256k1::bip445::Bytes32> tw(n_tweaks);
    for (size_t i = 0; i < n_tweaks; ++i) std::memcpy(tw[i].data(), tweaks32 + i * 32, 32);
    std::vector<bool> xo(n_is_xonly);
    for (size_t i = 0; i < n_is_xonly; ++i) xo[i] = is_xonly[i] != 0;
    secp256k1::bip445::TweakContext tctx;
    auto const err = secp256k1::bip445::ThreshPubkeyAndTweak(tpk, tw, xo, tctx);
    if (!err.ok()) return bip445_error(ctx, err);
    auto const plain = secp256k1::bip445::GetPlainPk(tctx);
    auto const xonly = secp256k1::bip445::GetXonlyPk(tctx);
    std::memcpy(tweaked_pk33_out, plain.data(), 33);
    std::memcpy(tweaked_xonly32_out, xonly.data(), 32);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_bip445_nonce_gen(
    ufsecp_ctx* ctx,
    const uint8_t rand32[32],
    const uint8_t* secshare32,
    const uint32_t* signer_id,
    const uint8_t* pubshare33,
    const uint8_t* thresh_pk_xonly32,
    const uint8_t* msg, size_t msg_len,
    const uint8_t* extra_in, size_t extra_in_len,
    uint8_t secnonce_out[UFSECP_BIP445_SECNONCE_LEN],
    uint8_t pubnonce_out[UFSECP_BIP445_PUBNONCE_LEN]) {
    if (secnonce_out != nullptr) std::memset(secnonce_out, 0, UFSECP_BIP445_SECNONCE_LEN);
    if (pubnonce_out != nullptr) std::memset(pubnonce_out, 0, UFSECP_BIP445_PUBNONCE_LEN);
    if (SECP256K1_UNLIKELY(!ctx || !rand32 || !secnonce_out || !pubnonce_out ||
                           !bip445_span_ok(msg, msg_len) ||
                           !bip445_span_ok(extra_in, extra_in_len))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    // The spec's 4-byte length prefix cannot encode extra_in_len >= 2^32.
    // Reject before extra_in is read or copied (outputs are already zero).
    if (static_cast<std::uint64_t>(extra_in_len) > std::uint64_t{0xFFFFFFFFu}) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "The extra_in input is too long.");
    }
    try {
    secp256k1::bip445::Bytes32 rand_arr;
    SecureEraseGuard<secp256k1::bip445::Bytes32> rand_guard(&rand_arr);
    std::memcpy(rand_arr.data(), rand32, 32);
    secp256k1::bip445::Bytes32 share_arr{};
    SecureEraseGuard<secp256k1::bip445::Bytes32> share_guard(&share_arr);
    if (secshare32 != nullptr) std::memcpy(share_arr.data(), secshare32, 32);
    secp256k1::bip445::PlainPk pk_arr{};
    if (pubshare33 != nullptr) std::memcpy(pk_arr.data(), pubshare33, 33);
    secp256k1::bip445::XonlyPk xo_arr{};
    if (thresh_pk_xonly32 != nullptr) std::memcpy(xo_arr.data(), thresh_pk_xonly32, 32);
    // msg == NULL (with msg_len == 0) is "absent"; a non-NULL msg is present.
    std::vector<uint8_t> const msg_v = bip445_bytes(msg, msg_len);
    std::vector<uint8_t> const extra_v = bip445_bytes(extra_in, extra_in_len);
    secp256k1::bip445::SecNonce sn{};
    SecureEraseGuard<secp256k1::bip445::SecNonce> sn_guard(&sn);
    secp256k1::bip445::PubNonce pn{};
    auto const err = secp256k1::bip445::NonceGen(
        rand_arr,
        secshare32 != nullptr ? &share_arr : nullptr,
        signer_id,
        pubshare33 != nullptr ? &pk_arr : nullptr,
        thresh_pk_xonly32 != nullptr ? &xo_arr : nullptr,
        msg != nullptr ? &msg_v : nullptr,
        extra_in != nullptr ? &extra_v : nullptr,
        sn, pn);
    if (!err.ok()) return bip445_error(ctx, err);
    std::memcpy(secnonce_out, sn.data(), UFSECP_BIP445_SECNONCE_LEN);
    std::memcpy(pubnonce_out, pn.data(), UFSECP_BIP445_PUBNONCE_LEN);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_bip445_nonce_agg(
    ufsecp_ctx* ctx,
    const uint8_t* pubnonces, size_t n,
    uint8_t aggnonce_out[UFSECP_BIP445_AGGNONCE_LEN],
    uint32_t* blame_out, size_t* culprit_out) {
    // Variable-time: every input is public.
    if (aggnonce_out != nullptr) std::memset(aggnonce_out, 0, UFSECP_BIP445_AGGNONCE_LEN);
    bip445_clear_blame(blame_out, culprit_out);
    if (SECP256K1_UNLIKELY(!ctx || !aggnonce_out || !bip445_span_ok(pubnonces, n))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (!bip445_count_ok(n)) return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "BIP-445 list count too large");
    try {
    std::vector<secp256k1::bip445::PubNonce> pns(n);
    for (size_t i = 0; i < n; ++i) std::memcpy(pns[i].data(), pubnonces + i * 66, 66);
    secp256k1::bip445::AggNonce agg{};
    auto const err = secp256k1::bip445::NonceAgg(pns, agg);
    if (!err.ok()) {
        bip445_set_blame(blame_out, culprit_out, err);
        return bip445_error(ctx, err);
    }
    std::memcpy(aggnonce_out, agg.data(), UFSECP_BIP445_AGGNONCE_LEN);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_bip445_sign(
    ufsecp_ctx* ctx,
    uint8_t secnonce[UFSECP_BIP445_SECNONCE_LEN],
    const uint8_t secshare32[32],
    uint32_t signer_id,
    uint32_t n, uint32_t t,
    const uint32_t* ids, size_t u,
    const uint8_t* pubshares33,
    const uint8_t thresh_pk33[33],
    const uint8_t aggnonce[UFSECP_BIP445_AGGNONCE_LEN],
    const uint8_t* tweaks32, size_t n_tweaks,
    const uint8_t* is_xonly, size_t n_is_xonly,
    const uint8_t* msg, size_t msg_len,
    uint8_t psig32_out[UFSECP_BIP445_PSIG_LEN],
    uint32_t* blame_out, size_t* culprit_out) {
    if (psig32_out != nullptr) std::memset(psig32_out, 0, UFSECP_BIP445_PSIG_LEN);
    bip445_clear_blame(blame_out, culprit_out);
    // Single use: copy the secnonce into an erasing holder and zero the
    // caller's buffer before ANY other check, so even a NULL-argument reject
    // consumes it.
    secp256k1::bip445::SecNonce sn{};
    SecureEraseGuard<secp256k1::bip445::SecNonce> sn_guard(&sn);
    if (secnonce != nullptr) {
        std::memcpy(sn.data(), secnonce, UFSECP_BIP445_SECNONCE_LEN);
        secp256k1::detail::secure_erase(secnonce, UFSECP_BIP445_SECNONCE_LEN);
    }
    if (SECP256K1_UNLIKELY(!ctx || !secnonce || !secshare32 || !thresh_pk33 || !aggnonce ||
                           !psig32_out)) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    ufsecp_error_t rc = UFSECP_OK;
    secp256k1::bip445::SessionContext session;
    if (!bip445_session_inputs(ctx, rc, ids, u, pubshares33, tweaks32, n_tweaks, is_xonly,
                               n_is_xonly, msg, msg_len, session.ids, session.pubshares,
                               session.tweaks, session.is_xonly, session.msg)) {
        return rc;
    }
    session.n = n;
    session.t = t;
    std::memcpy(session.thresh_pk.data(), thresh_pk33, 33);
    std::memcpy(session.aggnonce.data(), aggnonce, 66);
    secp256k1::bip445::Bytes32 share{};
    SecureEraseGuard<secp256k1::bip445::Bytes32> share_guard(&share);
    std::memcpy(share.data(), secshare32, 32);
    secp256k1::bip445::PartialSig psig{};
    auto const err = secp256k1::bip445::Sign(sn, share, signer_id, session, psig);
    if (!err.ok()) {
        bip445_set_blame(blame_out, culprit_out, err);
        return bip445_error(ctx, err);
    }
    std::memcpy(psig32_out, psig.data(), UFSECP_BIP445_PSIG_LEN);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_bip445_deterministic_sign(
    ufsecp_ctx* ctx,
    const uint8_t secshare32[32],
    uint32_t signer_id,
    const uint8_t* aggothernonce66,
    uint32_t n, uint32_t t,
    const uint32_t* ids, size_t u,
    const uint8_t* pubshares33,
    const uint8_t thresh_pk33[33],
    const uint8_t* tweaks32, size_t n_tweaks,
    const uint8_t* is_xonly, size_t n_is_xonly,
    const uint8_t* msg, size_t msg_len,
    const uint8_t* aux_rand32,
    uint8_t pubnonce_out[UFSECP_BIP445_PUBNONCE_LEN],
    uint8_t psig32_out[UFSECP_BIP445_PSIG_LEN],
    uint32_t* blame_out, size_t* culprit_out) {
    if (pubnonce_out != nullptr) std::memset(pubnonce_out, 0, UFSECP_BIP445_PUBNONCE_LEN);
    if (psig32_out != nullptr) std::memset(psig32_out, 0, UFSECP_BIP445_PSIG_LEN);
    bip445_clear_blame(blame_out, culprit_out);
    if (SECP256K1_UNLIKELY(!ctx || !secshare32 || !thresh_pk33 || !pubnonce_out || !psig32_out)) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    ufsecp_error_t rc = UFSECP_OK;
    std::vector<uint32_t> ids_v;
    std::optional<std::vector<secp256k1::bip445::PlainPk>> pubshares_v;
    std::vector<secp256k1::bip445::Bytes32> tweaks_v;
    std::vector<bool> xonly_v;
    std::vector<uint8_t> msg_v;
    if (!bip445_session_inputs(ctx, rc, ids, u, pubshares33, tweaks32, n_tweaks, is_xonly,
                               n_is_xonly, msg, msg_len, ids_v, pubshares_v, tweaks_v,
                               xonly_v, msg_v)) {
        return rc;
    }
    secp256k1::bip445::PlainPk tpk;
    std::memcpy(tpk.data(), thresh_pk33, 33);
    secp256k1::bip445::AggNonce aon{};
    if (aggothernonce66 != nullptr) std::memcpy(aon.data(), aggothernonce66, 66);
    secp256k1::bip445::Bytes32 share{};
    SecureEraseGuard<secp256k1::bip445::Bytes32> share_guard(&share);
    std::memcpy(share.data(), secshare32, 32);
    secp256k1::bip445::Bytes32 aux{};
    SecureEraseGuard<secp256k1::bip445::Bytes32> aux_guard(&aux);
    if (aux_rand32 != nullptr) std::memcpy(aux.data(), aux_rand32, 32);
    secp256k1::bip445::PubNonce pn{};
    secp256k1::bip445::PartialSig psig{};
    auto const err = secp256k1::bip445::DeterministicSign(
        share, signer_id, aggothernonce66 != nullptr ? &aon : nullptr, n, t, ids_v,
        pubshares_v ? &*pubshares_v : nullptr, tpk, tweaks_v, xonly_v, msg_v,
        aux_rand32 != nullptr ? &aux : nullptr, pn, psig);
    if (!err.ok()) {
        bip445_set_blame(blame_out, culprit_out, err);
        return bip445_error(ctx, err);
    }
    std::memcpy(pubnonce_out, pn.data(), UFSECP_BIP445_PUBNONCE_LEN);
    std::memcpy(psig32_out, psig.data(), UFSECP_BIP445_PSIG_LEN);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_bip445_partial_sig_verify(
    ufsecp_ctx* ctx,
    const uint8_t psig32[UFSECP_BIP445_PSIG_LEN],
    const uint8_t* pubnonces,
    uint32_t n, uint32_t t,
    const uint32_t* ids, size_t u,
    const uint8_t* pubshares33,
    const uint8_t thresh_pk33[33],
    const uint8_t* tweaks32, size_t n_tweaks,
    const uint8_t* is_xonly, size_t n_is_xonly,
    const uint8_t* msg, size_t msg_len,
    size_t signer_index,
    uint32_t* blame_out, size_t* culprit_out) {
    // Variable-time: every input is public.
    bip445_clear_blame(blame_out, culprit_out);
    if (SECP256K1_UNLIKELY(!ctx || !psig32 || !thresh_pk33 || !bip445_span_ok(pubnonces, u) ||
                           !bip445_span_ok(pubshares33, u))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    try {
    ufsecp_error_t rc = UFSECP_OK;
    std::vector<uint32_t> ids_v;
    std::optional<std::vector<secp256k1::bip445::PlainPk>> pubshares_v;
    std::vector<secp256k1::bip445::Bytes32> tweaks_v;
    std::vector<bool> xonly_v;
    std::vector<uint8_t> msg_v;
    if (!bip445_session_inputs(ctx, rc, ids, u, pubshares33, tweaks32, n_tweaks, is_xonly,
                               n_is_xonly, msg, msg_len, ids_v, pubshares_v, tweaks_v,
                               xonly_v, msg_v)) {
        return rc;
    }
    if (!pubshares_v) pubshares_v.emplace();  // u == 0 with a NULL pointer
    std::vector<secp256k1::bip445::PubNonce> pns(u);
    for (size_t i = 0; i < u; ++i) std::memcpy(pns[i].data(), pubnonces + i * 66, 66);
    secp256k1::bip445::PartialSig ps;
    std::memcpy(ps.data(), psig32, 32);
    secp256k1::bip445::PlainPk tpk;
    std::memcpy(tpk.data(), thresh_pk33, 33);
    bool valid = false;
    auto const err = secp256k1::bip445::PartialSigVerify(
        ps, pns, n, t, ids_v, *pubshares_v, tpk, tweaks_v, xonly_v, msg_v, signer_index, valid);
    if (!err.ok()) {
        bip445_set_blame(blame_out, culprit_out, err);
        return bip445_error(ctx, err);
    }
    if (!valid) {
        return ctx_set_err(ctx, UFSECP_ERR_VERIFY_FAIL, "BIP-445 partial signature is invalid");
    }
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}

ufsecp_error_t ufsecp_bip445_partial_sig_agg(
    ufsecp_ctx* ctx,
    const uint8_t* psigs, size_t n_psigs,
    uint32_t n, uint32_t t,
    const uint32_t* ids, size_t u,
    const uint8_t* pubshares33,
    const uint8_t thresh_pk33[33],
    const uint8_t aggnonce[UFSECP_BIP445_AGGNONCE_LEN],
    const uint8_t* tweaks32, size_t n_tweaks,
    const uint8_t* is_xonly, size_t n_is_xonly,
    const uint8_t* msg, size_t msg_len,
    uint8_t sig64_out[64],
    uint32_t* blame_out, size_t* culprit_out) {
    // Variable-time: every input is public.
    if (sig64_out != nullptr) std::memset(sig64_out, 0, 64);
    bip445_clear_blame(blame_out, culprit_out);
    if (SECP256K1_UNLIKELY(!ctx || !thresh_pk33 || !aggnonce || !sig64_out ||
                           !bip445_span_ok(psigs, n_psigs))) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (!bip445_count_ok(n_psigs)) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "BIP-445 list count too large");
    }
    try {
    ufsecp_error_t rc = UFSECP_OK;
    secp256k1::bip445::SessionContext session;
    if (!bip445_session_inputs(ctx, rc, ids, u, pubshares33, tweaks32, n_tweaks, is_xonly,
                               n_is_xonly, msg, msg_len, session.ids, session.pubshares,
                               session.tweaks, session.is_xonly, session.msg)) {
        return rc;
    }
    session.n = n;
    session.t = t;
    std::memcpy(session.thresh_pk.data(), thresh_pk33, 33);
    std::memcpy(session.aggnonce.data(), aggnonce, 66);
    std::vector<secp256k1::bip445::PartialSig> ps(n_psigs);
    for (size_t i = 0; i < n_psigs; ++i) std::memcpy(ps[i].data(), psigs + i * 32, 32);
    secp256k1::bip445::Signature sig{};
    auto const err = secp256k1::bip445::PartialSigAgg(ps, session, sig);
    if (!err.ok()) {
        bip445_set_blame(blame_out, culprit_out, err);
        return bip445_error(ctx, err);
    }
    std::memcpy(sig64_out, sig.data(), 64);
    return UFSECP_OK;
    } UFSECP_CATCH_RETURN(ctx)
}
