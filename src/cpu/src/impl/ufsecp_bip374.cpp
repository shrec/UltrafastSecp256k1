/* ============================================================================
 * BIP-374 DLEQ proofs (generate / verify) -- C ABI
 * ============================================================================
 * Included by ufsecp_impl.cpp (unity build). Not a standalone compilation unit.
 * All includes, type aliases and helpers are provided by ufsecp_impl.cpp.
 *
 * Spec-exact BIP-374 ("BIP0374/..." tags). Distinct from, and wire-incompatible
 * with, ufsecp_zk_dleq_prove / ufsecp_zk_dleq_verify.
 *
 * Fail-closed contract (prove): proof_out is zeroed FIRST whenever it is
 * non-NULL, so every failure -- including NULL ctx / other NULL args --
 * leaves 64 zero bytes behind. Secret copies (the parsed scalar and the byte
 * copy of a) are erased by RAII guards on every return path.
 * ============================================================================ */

ufsecp_error_t ufsecp_bip374_dleq_prove(
    ufsecp_ctx* ctx,
    const uint8_t secret_a[32],
    const uint8_t B33[33],
    const uint8_t aux_rand[32],
    const uint8_t G33[33],
    const uint8_t* msg32,
    uint8_t proof_out[UFSECP_BIP374_DLEQ_PROOF_LEN]) {
    if (proof_out != nullptr) {
        std::memset(proof_out, 0, UFSECP_BIP374_DLEQ_PROOF_LEN);
    }
    if (SECP256K1_UNLIKELY(!ctx || !secret_a || !B33 || !aux_rand || !G33 || !proof_out)) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);

    // Strict secret parse at the ABI gate: a == 0 or a >= n -> BAD_KEY.
    Scalar a_check;
    SecureEraseGuard<Scalar> a_check_guard(&a_check);
    if (SECP256K1_UNLIKELY(!scalar_parse_strict_nonzero(secret_a, a_check))) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_KEY, "BIP-374 secret a is zero or >= n");
    }

    auto const B = point_from_compressed(B33);
    if (B.is_infinity()) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_PUBKEY, "BIP-374 invalid point B");
    }
    auto const G = point_from_compressed(G33);
    if (G.is_infinity()) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_PUBKEY, "BIP-374 invalid point G");
    }

    std::array<uint8_t, 32> a_arr;
    SecureEraseGuard<std::array<uint8_t, 32>> a_arr_guard(&a_arr);
    std::memcpy(a_arr.data(), secret_a, 32);
    std::array<uint8_t, 32> aux_arr;
    SecureEraseGuard<std::array<uint8_t, 32>> aux_arr_guard(&aux_arr);
    std::memcpy(aux_arr.data(), aux_rand, 32);
    std::array<uint8_t, 32> msg_arr{};
    if (msg32 != nullptr) {
        std::memcpy(msg_arr.data(), msg32, 32);
    }

    secp256k1::bip374::Proof proof{};
    SecureEraseGuard<secp256k1::bip374::Proof> proof_guard(&proof);
    if (!secp256k1::bip374::GenerateProof(a_arr, B, aux_arr, G,
                                          msg32 != nullptr ? &msg_arr : nullptr,
                                          proof)) {
        // a and B were validated above, so only k == 0 (probability ~2^-256)
        // or a failed self-verification can land here.
        return ctx_set_err(ctx, UFSECP_ERR_INTERNAL, "BIP-374 proof generation failed");
    }
    std::memcpy(proof_out, proof.data(), UFSECP_BIP374_DLEQ_PROOF_LEN);
    return UFSECP_OK;
}

ufsecp_error_t ufsecp_bip374_dleq_verify(
    ufsecp_ctx* ctx,
    const uint8_t A33[33],
    const uint8_t B33[33],
    const uint8_t C33[33],
    const uint8_t proof[UFSECP_BIP374_DLEQ_PROOF_LEN],
    const uint8_t G33[33],
    const uint8_t* msg32) {
    // Variable-time: every input is public.
    if (SECP256K1_UNLIKELY(!ctx || !A33 || !B33 || !C33 || !proof || !G33)) {
        return UFSECP_ERR_NULL_ARG;
    }
    ctx_clear_err(ctx);
    auto const A = point_from_compressed(A33);
    auto const B = point_from_compressed(B33);
    auto const C = point_from_compressed(C33);
    auto const G = point_from_compressed(G33);
    if (A.is_infinity() || B.is_infinity() || C.is_infinity() || G.is_infinity()) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_PUBKEY, "BIP-374 invalid point");
    }
    // e and s must each be < n (zero is allowed by the spec).
    Scalar e_chk;
    Scalar s_chk;
    if (!scalar_parse_strict(proof, e_chk) || !scalar_parse_strict(proof + 32, s_chk)) {
        return ctx_set_err(ctx, UFSECP_ERR_BAD_INPUT, "BIP-374 proof scalar >= n");
    }
    secp256k1::bip374::Proof proof_arr;
    std::memcpy(proof_arr.data(), proof, UFSECP_BIP374_DLEQ_PROOF_LEN);
    std::array<uint8_t, 32> msg_arr{};
    if (msg32 != nullptr) {
        std::memcpy(msg_arr.data(), msg32, 32);
    }
    if (!secp256k1::bip374::VerifyProof(A, B, C, proof_arr, G,
                                        msg32 != nullptr ? &msg_arr : nullptr)) {
        return ctx_set_err(ctx, UFSECP_ERR_VERIFY_FAIL, "BIP-374 DLEQ proof failed");
    }
    return UFSECP_OK;
}
