/* ============================================================================
 * Half-aggregation of BIP-340 Schnorr signatures -- C ABI
 * ============================================================================
 * Included by ufsecp_impl.cpp (unity build). Not a standalone compilation unit.
 * All includes, type aliases and helpers are provided by ufsecp_impl.cpp.
 *
 * DRAFT specification: BlockstreamResearch/cross-input-aggregation,
 * half-aggregation.mediawiki at commit e44d77807fd9c2ed0f5c3cfb327a692a48056380.
 * The engine is secp256k1::halfagg (halfagg.cpp, SECP256K1_BUILD_PIPPENGER
 * source set, like ufsecp_schnorr_batch_verify's batch_verify.cpp).
 *
 * Every input is public: variable-time, no ct:: primitive, no secret.
 *
 * Fail-closed output contract (aggregate / inc_aggregate): whenever aggsig_out
 * and aggsig_out_len are both non-NULL, every failure zeroes the caller's
 * whole output capacity (*aggsig_out_len bytes, as passed in) and sets
 * *aggsig_out_len = 0. The result is built in a private buffer first, so
 * aggsig_out may alias the input aggsig of inc_aggregate.
 *
 * Counts are checked against UFSECP_HALFAGG_MAX_SIGS before any size is
 * computed or any array is read, so an over-limit call never dereferences
 * its inputs and 32 * (count + 1) cannot overflow.
 * ============================================================================ */

namespace {

namespace halfagg_abi = secp256k1::halfagg;

static_assert(UFSECP_HALFAGG_MAX_SIGS == halfagg_abi::kMaxSignatures,
              "C ABI limit must equal the engine limit");

/* Zero the caller's output capacity and report len 0 (fail-closed). */
void halfagg_zero_out(uint8_t* out, size_t* out_len, size_t capacity) {
    if (out != nullptr && out_len != nullptr && capacity != 0) {
        std::memset(out, 0, capacity);
    }
    if (out_len != nullptr) {
        *out_len = 0;
    }
}

std::vector<halfagg_abi::PubkeyMsg> halfagg_load_pm(const uint8_t* buf, size_t n) {
    std::vector<halfagg_abi::PubkeyMsg> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* e = buf + i * UFSECP_HALFAGG_PM_ENTRY_LEN;
        std::memcpy(v[i].pubkey.data(), e, 32);
        std::memcpy(v[i].msg.data(), e + 32, 32);
    }
    return v;
}

std::vector<halfagg_abi::PubkeyMsgSig> halfagg_load_pms(const uint8_t* buf, size_t n) {
    std::vector<halfagg_abi::PubkeyMsgSig> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* e = buf + i * UFSECP_HALFAGG_PMS_ENTRY_LEN;
        std::memcpy(v[i].pubkey.data(), e, 32);
        std::memcpy(v[i].msg.data(), e + 32, 32);
        std::memcpy(v[i].sig.data(), e + 64, 64);
    }
    return v;
}

/* Shared body of aggregate and inc_aggregate (all arguments already
 * NULL-checked and count-checked by the caller). */
ufsecp_error_t halfagg_inc_impl(ufsecp_ctx* ctx,
                                const uint8_t* aggsig, size_t aggsig_len,
                                const uint8_t* pm_aggd, size_t n_aggd,
                                const uint8_t* pms_to_agg, size_t n_to_agg,
                                uint8_t* aggsig_out, size_t* aggsig_out_len,
                                size_t capacity) {
    /* Fail if len(aggsig) != 32 * (v + 1). */
    if (aggsig_len != 32 * (n_aggd + 1)) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_BAD_SIG,
                           "half-agg: aggsig length != 32 * (n_aggd + 1)");
    }
    size_t const need = 32 * (n_aggd + n_to_agg + 1);
    if (capacity < need) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_BUF_TOO_SMALL,
                           "half-agg: output buffer smaller than 32 * (n + 1)");
    }
    halfagg_abi::AggSig in(aggsig, aggsig + aggsig_len);
    auto const pm = halfagg_load_pm(pm_aggd, n_aggd);
    auto const pms = halfagg_load_pms(pms_to_agg, n_to_agg);
    halfagg_abi::AggSig out;
    halfagg_abi::Error const err = halfagg_abi::IncAggregate(in, pm, pms, out);
    if (err != halfagg_abi::Error::kOk || out.size() != need) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        if (err == halfagg_abi::Error::kAggSigTooBig) {
            return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "half-agg: too many signatures");
        }
        if (err == halfagg_abi::Error::kMalformedSignature) {
            return ctx_set_err(ctx, UFSECP_ERR_BAD_SIG, "half-agg: malformed aggregate");
        }
        return ctx_set_err(ctx, UFSECP_ERR_INTERNAL, "half-agg: aggregation failed");
    }
    std::memcpy(aggsig_out, out.data(), need);
    if (capacity > need) {
        std::memset(aggsig_out + need, 0, capacity - need);
    }
    *aggsig_out_len = need;
    return UFSECP_OK;
}

} // namespace

ufsecp_error_t ufsecp_schnorr_halfagg_aggregate(
    ufsecp_ctx* ctx,
    const uint8_t* pms, size_t n,
    uint8_t* aggsig_out, size_t* aggsig_out_len) {
    size_t const capacity = (aggsig_out_len != nullptr) ? *aggsig_out_len : 0;
    if (SECP256K1_UNLIKELY(!ctx || !aggsig_out || !aggsig_out_len)) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (n > UFSECP_HALFAGG_MAX_SIGS) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "half-agg: more than 65535 signatures");
    }
    if (SECP256K1_UNLIKELY(n != 0 && !pms)) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_NULL_ARG, "half-agg: pms is NULL");
    }
    try {
        /* Aggregate(pms) = IncAggregate(bytes(0), [], pms). */
        static const uint8_t kZero32[32] = {0};
        return halfagg_inc_impl(ctx, kZero32, 32, nullptr, 0, pms, n,
                                aggsig_out, aggsig_out_len, capacity);
    } catch (...) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_INTERNAL, "half-agg: internal error");
    }
}

ufsecp_error_t ufsecp_schnorr_halfagg_inc_aggregate(
    ufsecp_ctx* ctx,
    const uint8_t* aggsig, size_t aggsig_len,
    const uint8_t* pm_aggd, size_t n_aggd,
    const uint8_t* pms_to_agg, size_t n_to_agg,
    uint8_t* aggsig_out, size_t* aggsig_out_len) {
    size_t const capacity = (aggsig_out_len != nullptr) ? *aggsig_out_len : 0;
    if (SECP256K1_UNLIKELY(!ctx || !aggsig_out || !aggsig_out_len)) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    /* Fail if v + u >= 2^16 (written so the sum cannot wrap). */
    if (n_aggd > UFSECP_HALFAGG_MAX_SIGS || n_to_agg > UFSECP_HALFAGG_MAX_SIGS - n_aggd) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "half-agg: more than 65535 signatures");
    }
    if (SECP256K1_UNLIKELY((aggsig_len != 0 && !aggsig) || (n_aggd != 0 && !pm_aggd) ||
                           (n_to_agg != 0 && !pms_to_agg))) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_NULL_ARG, "half-agg: NULL input with nonzero length");
    }
    try {
        return halfagg_inc_impl(ctx, aggsig, aggsig_len, pm_aggd, n_aggd, pms_to_agg, n_to_agg,
                                aggsig_out, aggsig_out_len, capacity);
    } catch (...) {
        halfagg_zero_out(aggsig_out, aggsig_out_len, capacity);
        return ctx_set_err(ctx, UFSECP_ERR_INTERNAL, "half-agg: internal error");
    }
}

ufsecp_error_t ufsecp_schnorr_halfagg_verify(
    ufsecp_ctx* ctx,
    const uint8_t* aggsig, size_t aggsig_len,
    const uint8_t* pm_aggd, size_t n) {
    if (SECP256K1_UNLIKELY(!ctx)) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    if (n > UFSECP_HALFAGG_MAX_SIGS) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "half-agg: more than 65535 signatures");
    }
    if (SECP256K1_UNLIKELY((aggsig_len != 0 && !aggsig) || (n != 0 && !pm_aggd))) {
        return ctx_set_err(ctx, UFSECP_ERR_NULL_ARG, "half-agg: NULL input with nonzero length");
    }
    if (aggsig_len != 32 * (n + 1)) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_SIG, "half-agg: aggsig length != 32 * (n + 1)");
    }
    try {
        halfagg_abi::AggSig const in(aggsig, aggsig + aggsig_len);
        auto const pm = halfagg_load_pm(pm_aggd, n);
        halfagg_abi::VerifyDetail detail{};
        halfagg_abi::Error const err = halfagg_abi::VerifyAggregateEx(in, pm, &detail);
        switch (err) {
        case halfagg_abi::Error::kOk:
            return UFSECP_OK;
        case halfagg_abi::Error::kInvalidPublicKey:
            return ctx_set_err(ctx, UFSECP_ERR_BAD_PUBKEY, "half-agg: public key not on the curve");
        case halfagg_abi::Error::kAggSigTooBig:
            return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "half-agg: more than 65535 signatures");
        case halfagg_abi::Error::kInvalidSignature:
            if (detail.equation_failed) {
                return ctx_set_err(ctx, UFSECP_ERR_VERIFY_FAIL, "half-agg: aggregate signature invalid");
            }
            return ctx_set_err(ctx, UFSECP_ERR_BAD_SIG, "half-agg: R not on the curve or s >= n");
        case halfagg_abi::Error::kMalformedSignature:
        default:
            return ctx_set_err(ctx, UFSECP_ERR_BAD_SIG, "half-agg: malformed aggregate");
        }
    } UFSECP_CATCH_RETURN(ctx)
}
