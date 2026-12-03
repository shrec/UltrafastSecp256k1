# Feature Assurance Ledger -- UltrafastSecp256k1

**Generated:** 2026-04-06
**Scope:** All `UFSECP_API` exported functions + internal library capabilities
**Total API functions:** 236

## Legend

| Symbol | Meaning |
|--------|---------|
| Y | Yes -- fully covered |
| P | Partial -- some coverage, not exhaustive |
| - | No coverage |
| N/A | Not applicable for this category |

---

## 1. Context Management (9 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_abi_version` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_version` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_version_string` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_ctx_create` | Y | Y | Y (null) | N/A | N/A | - | N/A | N/A |
| `ufsecp_ctx_clone` | Y | - | Y (null) | N/A | N/A | - | N/A | N/A |
| `ufsecp_ctx_destroy` | Y | Y | Y (null-safe) | N/A | N/A | - | N/A | N/A |
| `ufsecp_last_error` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_last_error_msg` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_ctx_size` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_set_cache_dir` | Y | - | Y (null dir) | N/A | N/A | - | N/A | N/A |
| `ufsecp_ctx_clone` | Y | - | Y (null) | N/A | N/A | - | N/A | N/A |
| `ufsecp_ctx_destroy` | Y | Y | Y (null-safe) | N/A | N/A | - | N/A | N/A |
| `ufsecp_last_error` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_last_error_msg` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_ctx_size` | Y | - | - | N/A | N/A | - | N/A | N/A |
| `ufsecp_context_randomize` | Y | Y | Y (null ctx, null seed) | N/A | N/A | CT blinding | N/A | N/A |
| `ufsecp_release_process_resources` | Y | - | Y (idempotent: called twice from both the pristine and the used state) | N/A | N/A | - | N/A | Frees the dual-mul generator tables and joins the batch worker pool (GH#430) |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp` (`test_i6_context_randomize`), `audit/test_regression_process_resource_release.cpp` (PRR-1..7)

---

## 2. Private Key Utilities (4 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_seckey_verify` | Y | Y | Y | Y | Y (CT scalar) | - | Y (Wycheproof) | N/A |
| `ufsecp_seckey_negate` | Y | Y | Y | Y | Y | - | - | Y |
| `ufsecp_seckey_tweak_add` | Y | Y | Y | Y | Y | - | - | Y |
| `ufsecp_seckey_tweak_mul` | Y | Y | Y | Y | Y | - | - | Y |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/audit_fuzz.cpp`
**CT:** All secret-key ops wired through CT layer in `ufsecp_impl.cpp`
**Zeroization:** `secure_erase` in `ufsecp_impl.cpp`

---

## 3. Public Key (4 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_pubkey_create` | Y | Y | Y | Y | Y (k*G via CT) | Y (CUDA/OCL/Metal) | Y | N/A |
| `ufsecp_pubkey_create_uncompressed` | Y | Y | - | Y | Y | Y | - | N/A |
| `ufsecp_pubkey_parse` | Y | Y | Y (malformed) | - | N/A (public) | - | Y (Wycheproof) | N/A |
| `ufsecp_pubkey_xonly` | Y | Y | Y | Y | Y | - | Y (BIP-340) | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/audit_fuzz.cpp`, `audit/differential_test.cpp`
**GPU:** Scalar multiplication (k*G) on CUDA (`secp256k1.cuh`), OpenCL (`secp256k1_point.cl`), Metal (`secp256k1_point.h`)

---

## 4. ECDSA (13 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_ecdsa_sign` | Y | Y | Y | Y | Y (CT sign) | Y (CUDA) | Y (RFC 6979) | Y |
| `ufsecp_ecdsa_sign_verified` | Y | Y | - | - | Y (CT sign + verify) | - | - | Y |
| `ufsecp_ecdsa_verify` | Y | Y | Y (r=0,s=0,>=n) | Y | N/A (public) | Y (CUDA) | Y (Wycheproof) | N/A |
| `ufsecp_ecdsa_sig_to_der` | Y | Y | Y | - | N/A | - | - | N/A |
| `ufsecp_ecdsa_sig_from_der` | Y | Y | Y (malformed DER) | - | N/A | - | Y (Wycheproof) | N/A |
| `ufsecp_ecdsa_sig_compact_to_opaque` | Y | - | Y (bad/null args) | Y (libsecp layout parity) | N/A (public signature encoding) | - | - | N/A |
| `ufsecp_ecdsa_sig_opaque_to_compact` | Y | - | Y (bad/null args) | Y (libsecp layout parity) | N/A (public signature encoding) | - | - | N/A |
| `ufsecp_ecdsa_sig_normalize_opaque` | Y | - | Y (high-S normalization) | Y (libsecp normalize semantics) | N/A (public signature encoding) | - | - | N/A |
| `ufsecp_ecdsa_verify_opaque` | Y | - | Y (opaque parse + low-S normalize) | Y (libbitcoin/libsecp wrapper parity) | N/A (public verify) | - | Y (block 704789 tuple via verify path) | N/A |
| `ufsecp_ecdsa_verify_opaque_batch` | Y | - | Y (invalid row result isolation) | Y (compact batch parity) | N/A (public verify) | - | - | N/A |
| `ufsecp_ecdsa_batch_verify_mt` | Y (regression_ecdsa_batch_verify_mt) | - | Y (single-sig corruption at every thread count) | Y (MT==serial parity {0,1,2,4,8,64} + multi-chunk propagation) | N/A (public verify — threading no side-channel) | - | - | N/A |
| `ufsecp_schnorr_batch_verify_mt` | Y (test_lbtc_bridge MT parity) | - | Y (n=0/null via test_c_abi_negative) | Y (MT==serial parity {0,1,2,8} via libbitcoin bridge) | N/A (public verify — threading no side-channel) | - | - | N/A |
| `ufsecp_ecdsa_verify_opaque_rows` | Y | - | Y (stride/null/invalid rows) | Y (libbitcoin row parity) | N/A (public verify) | - | - | N/A |
| `ufsecp_ecdsa_verify_opaque_rows_mt` | Y (test_lbtc_bridge MT parity) | - | Y (stride/null via test_c_abi_negative) | Y (MT==serial libbitcoin row parity {0,1,2,8} + 4096-boundary) | N/A (public verify — threading no side-channel) | - | - | N/A |
| `ufsecp_ecdsa_sign_recoverable` | Y | Y | Y (edge recids) | Y | Y (CT sign) | Y (CUDA `recovery.cuh`) | - | Y |
| `ufsecp_ecdsa_recover` | Y | Y | Y (recid=4, wrong) | Y | N/A (public) | Y (CUDA `recovery.cuh`) | - | N/A |

**Test files:**
- Unit: `audit/test_ffi_round_trip.cpp`, `audit/differential_test.cpp`
- Fuzz: `audit/audit_fuzz.cpp` (malformed pubkeys, invalid sigs, DER round-trip, normalization)
- Adversarial: `audit/test_adversarial_protocol.cpp`
- Wycheproof: `audit/test_wycheproof_ecdsa.cpp` (r=0,s=0,r>=n,s>=n, bit-flips, boundary values, wrong key/msg, infinity pk, High-S)
- Fault injection: `audit/test_fault_injection.cpp` (signature bit-flip, message bit-flip)
- CT sidechannel: `audit/test_ct_sidechannel.cpp` (dudect timing on ECDSA sign)
- Batch randomness: `audit/test_batch_randomness.cpp`
- Cross-lib: `audit/test_cross_libsecp256k1.cpp`
- Opaque/libbitcoin ABI: `audit/test_ffi_round_trip.cpp`,
  `audit/test_c_abi_negative.cpp`, `audit/test_gpu_abi_gate.cpp`,
  `compat/libbitcoin_bridge/tests/test_lbtc_bridge.cpp`

**CT:** Signing via `ct_sign.cpp` with `secure_erase` of nonce/key/intermediate. Verification uses fast path (public data).
**GPU:** CUDA sign+verify (`src/cuda/include/ecdsa.cuh`), batch verify (`src/cuda/include/batch_verify.cuh`), recovery (`src/cuda/include/recovery.cuh`)
**Zeroization:** 10 `secure_erase` calls in `ct_sign.cpp` covering nonce (k), private key bytes, challenge hash, aux rand XOR

---

## 5. Schnorr / BIP-340 (3 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_schnorr_sign` | Y | Y | Y | Y | Y (CT sign) | Y (CUDA) | Y (BIP-340) | Y |
| `ufsecp_schnorr_sign_verified` | Y | - | - | - | Y (CT sign + verify) | - | - | Y |
| `ufsecp_schnorr_verify` | Y | Y | Y (zero pk, wrong msg) | Y | N/A (public) | Y (CUDA) | Y (BIP-340) | N/A |

**Test files:**
- Unit: `audit/test_ffi_round_trip.cpp`, `audit/differential_test.cpp`
- Fuzz: `audit/audit_fuzz.cpp` (corrupted r, zero pk, wrong msg, byte round-trip)
- BIP-340 vectors: `audit/differential_test.cpp` (test_bip340_vectors)
- Fault injection: `audit/test_fault_injection.cpp` (schnorr sig bit-flip)
- CT sidechannel: `audit/test_ct_sidechannel.cpp` (dudect timing on Schnorr sign)

**GPU:** CUDA sign+verify (`src/cuda/include/schnorr.cuh`) with BIP-340 midstate optimization. Batch verify (`src/cuda/include/batch_verify.cuh`).

---

## 6. ECDH (3 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_ecdh` | Y | - | Y (infinity, off-curve, zero key) | Y | Y (CT scalar_mul) | Y (CUDA/OCL/Metal) | Y (Wycheproof) | Y |
| `ufsecp_ecdh_xonly` | Y | - | Y | Y | Y | Y | Y (Wycheproof) | Y |
| `ufsecp_ecdh_raw` | Y | - | Y | Y | Y | Y | Y (Wycheproof) | Y |

**Test files:**
- Wycheproof: `audit/test_wycheproof_ecdh.cpp` (infinity, off-curve, twist attack, zero key, commutativity, point validation, variant consistency)
- Adversarial: `audit/test_adversarial_protocol.cpp`
- FFI: `audit/test_ffi_round_trip.cpp`

**GPU:** CUDA (`src/cuda/include/ecdh.cuh`), OpenCL (`src/opencl/kernels/secp256k1_ecdh.cl`), Metal (`src/metal/shaders/secp256k1_ecdh.h`)
**Zeroization:** `secure_erase` in `src/cpu/src/ecdh.cpp`

---

## 7. Hashing (4 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_sha256` | Y | - | - | - | N/A (deterministic) | Y (all backends) | Y (NIST) | N/A |
| `ufsecp_sha512` | Y | - | - | - | N/A | - | - | N/A |
| `ufsecp_hash160` | Y | - | - | - | N/A | Y (all backends) | - | N/A |
| `ufsecp_tagged_hash` | Y | - | - | - | N/A | Y (CUDA midstate) | Y (BIP-340) | N/A |

**GPU:** SHA-256 on CUDA/OCL/Metal, Hash160 on all backends (`hash160.cuh`, `secp256k1_hash160.cl`, `secp256k1_hash160.h`). Keccak-256 on all backends.

---

## 8. Bitcoin Addresses (6 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_addr_p2pkh` | Y | Y | Y | - | N/A (public) | - | - | N/A |
| `ufsecp_addr_p2wpkh` | Y | Y | Y | - | N/A | - | - | N/A |
| `ufsecp_addr_p2tr` | Y | Y | Y | - | N/A | - | Y (BIP-341) | N/A |
| `ufsecp_addr_p2sh` | Y | Y | Y | Y (context-entry parity) | N/A (public) | - | - | N/A |
| `ufsecp_addr_p2sh_with_ctx` | Y (`regression_p2sh_context_abi`) | - | Y (null/network/buffer) | Y (legacy output parity) | N/A (public) | - | - | N/A |
| `ufsecp_addr_p2sh_p2wpkh` | Y | Y | Y | - | N/A (public) | - | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_fuzz_address_bip32_ffi.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/test_regression_p2sh_context_abi.cpp`

---

## 9. WIF (2 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_wif_encode` | Y | Y | Y | - | N/A | - | - | N/A |
| `ufsecp_wif_decode` | Y | Y | Y | - | N/A | - | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_fuzz_address_bip32_ffi.cpp`, `audit/test_adversarial_protocol.cpp`

---

## 10. BIP-32 HD Key Derivation (5 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_bip32_master` | Y | Y | Y (bad seed) | - | Y | Y (CUDA/OCL/Metal) | Y (BIP-32) | Y |
| `ufsecp_bip32_derive` | Y | Y | Y (depth overflow) | - | Y | Y | Y (BIP-32) | Y |
| `ufsecp_bip32_derive_path` | Y | Y | Y (bad path) | - | Y | Y | Y (BIP-32) | Y |
| `ufsecp_bip32_privkey` | Y | Y | Y (xpub rejection) | - | N/A | - | - | N/A |
| `ufsecp_bip32_pubkey` | Y | Y | - | - | N/A (public) | - | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/test_fuzz_address_bip32_ffi.cpp`
**GPU:** CUDA (`src/cuda/include/bip32.cuh`), OpenCL (`src/opencl/kernels/secp256k1_bip32.cl`), Metal (`src/metal/shaders/secp256k1_bip32.h`)

---

## 11. Taproot / BIP-341 (3 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_taproot_output_key` | Y | - | Y | - | Y (tweak via CT) | - | Y (BIP-341) | N/A |
| `ufsecp_taproot_tweak_seckey` | Y | - | Y | - | Y | - | - | Y |
| `ufsecp_taproot_verify` | Y | - | Y | - | N/A (public) | - | Y (BIP-341) | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`

---

## 12. Public Key Arithmetic (5 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_pubkey_add` | Y | - | Y | Y | N/A (public) | Y (all backends) | - | N/A |
| `ufsecp_pubkey_negate` | Y | - | Y | Y | N/A | - | - | N/A |
| `ufsecp_pubkey_tweak_add` | Y | - | Y | - | N/A | - | - | N/A |
| `ufsecp_pubkey_tweak_mul` | Y | - | Y | - | Y (CT scalar_mul) | - | - | N/A |
| `ufsecp_pubkey_combine` | Y | - | Y | - | N/A | - | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/differential_test.cpp`

---

## 13. BIP-39 Mnemonic (4 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_bip39_generate` | Y | Y | Y | - | N/A | - | Y (BIP-39) | Y |
| `ufsecp_bip39_validate` | Y | Y | Y | - | N/A | - | Y (BIP-39) | N/A |
| `ufsecp_bip39_to_seed` | Y | Y | Y | - | N/A | - | Y (BIP-39) | Y |
| `ufsecp_bip39_to_entropy` | Y | Y | Y | - | N/A | - | Y (BIP-39) | Y |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/test_fuzz_address_bip32_ffi.cpp`

---

## 14. Batch Verification (7 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_schnorr_batch_verify` | Y | - | Y | - | N/A (public) | Y (CUDA) | - | N/A |
| `ufsecp_ecdsa_batch_verify` | Y | - | Y | - | N/A | Y (CUDA) | - | N/A |
| `ufsecp_schnorr_batch_identify_invalid` | Y | - | Y | - | N/A | Y (CUDA) | - | N/A |
| `ufsecp_ecdsa_batch_identify_invalid` | Y | - | Y | - | N/A | Y (CUDA) | - | N/A |
| `ufsecp_schnorr_halfagg_aggregate` | Y | - | Y | - | N/A (public) | - | Y (halfagg tests.rs, DRAFT) | N/A |
| `ufsecp_schnorr_halfagg_inc_aggregate` | Y | - | Y | - | N/A (public) | - | Y (halfagg tests.rs, DRAFT) | N/A |
| `ufsecp_schnorr_halfagg_verify` | Y | - | Y | - | N/A (public) | - | Y (halfagg tests.rs, DRAFT) | N/A |

**Test files:** `audit/test_adversarial_protocol.cpp`, `audit/test_batch_randomness.cpp`, `audit/test_schnorr_halfagg_vectors.cpp` (half-aggregation, DRAFT spec @e44d7780: every tests.rs vector and assertion via C++ and C ABI; CPU only, no GPU path)
**GPU:** CUDA batch verify kernels (`src/cuda/include/batch_verify.cuh`) -- parallel per-thread verification

### 14a. BCH 2019 Schnorr verification (3 functions, not BIP-340)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_bch_schnorr_verify` | Y | - | Y | Y (BCHN shim) | N/A (public) | - | - | N/A |
| `ufsecp_bch_schnorr_batch_verify` | Y | - | Y | Y (BCHN shim) | N/A (public) | - | - | N/A |
| `ufsecp_bch_schnorr_batch_identify` | Y | - | Y | Y (BCHN shim) | N/A (public) | - | - | N/A |

**Test files:** `audit/test_bch_schnorr_differential.cpp`, `audit/test_exploit_bch_schnorr_batch_forgery.cpp`, `audit/test_regression_bch_schnorr_spec.cpp`

---

## 15. Multi-Scalar Multiplication (2 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_shamir_trick` | Y | - | Y | - | N/A (public) | Y (CUDA/OCL/Metal) | - | N/A |
| `ufsecp_multi_scalar_mul` | Y | - | Y | - | N/A | Y (CUDA/OCL/Metal) | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`
**GPU:** MSM (Pippenger) on CUDA (`src/cuda/include/msm.cuh`), OpenCL (`src/opencl/kernels/secp256k1_msm.cl`), Metal (`src/metal/shaders/secp256k1_msm.h`)

---

## 16. MuSig2 / BIP-327 (7 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_musig2_key_agg` | Y | - | Y (null, n=0) | - | N/A (public agg) | - | Y (BIP-327) | N/A |
| `ufsecp_musig2_nonce_gen` | Y | - | Y (null ctx) | - | Y (CT nonce gen) | - | Y (BIP-327) | Y |
| `ufsecp_musig2_nonce_agg` | Y | - | Y (null ctx) | - | N/A | - | - | N/A |
| `ufsecp_musig2_start_sign_session` | Y | - | Y (null ctx) | - | N/A | - | - | N/A |
| `ufsecp_musig2_partial_sign` | Y | - | Y (nonce reuse) | - | Y (CT sign) | - | Y (BIP-327) | Y (nonce consumed) |
| `ufsecp_musig2_partial_sign_v2` | Y | - | Y (wrong-index, null-pubkeys, OOB-index) | - | Y (CT sign + CT compare) | - | Y (BIP-327) | Y (nonce consumed all paths) |
| `ufsecp_musig2_partial_verify` | Y | - | Y (cross-session replay) | - | N/A (public) | - | Y (BIP-327) | N/A |
| `ufsecp_musig2_partial_sig_agg` | Y | - | Y (replayed partial) | - | N/A | - | Y (BIP-327) | N/A |

**Test files:**
- Unit: `audit/test_musig2_frost.cpp`, `audit/test_ffi_round_trip.cpp`
- Advanced: `audit/test_musig2_frost_advanced.cpp`
- Adversarial: `audit/test_adversarial_protocol.cpp` (nonce reuse, partial sig replay, hostile null/junk args)
- External vectors: `audit/test_musig2_bip327_vectors.cpp` (BIP-327 official test vectors)
- CT sidechannel: `audit/test_ct_sidechannel.cpp` (MuSig2 timing)

**Nonce safety:** `secnonce` is zeroed after `partial_sign` to prevent reuse. Second call fails.
**Zeroization:** `secure_erase` in `src/cpu/src/musig2.cpp`

---

## 17. FROST Threshold Signatures (6 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_frost_keygen_begin` | Y | - | Y | - | Y | - | Y (FROST KAT) | Y |
| `ufsecp_frost_keygen_finalize` | Y | - | Y | - | Y | - | Y (FROST KAT) | Y |
| `ufsecp_frost_sign_nonce_gen` | Y | - | Y | - | Y | - | - | Y |
| `ufsecp_frost_sign` | Y | - | Y (below threshold) | - | Y (CT sign) | - | Y (FROST KAT) | Y |
| `ufsecp_frost_verify_partial` | Y | - | Y (malformed commit) | - | N/A (public) | - | Y (FROST KAT) | N/A |
| `ufsecp_frost_aggregate` | Y | - | Y (below threshold) | - | N/A | - | Y (FROST KAT) | N/A |

**Test files:**
- Unit: `audit/test_musig2_frost.cpp`, `audit/test_ffi_round_trip.cpp`
- Advanced: `audit/test_musig2_frost_advanced.cpp`
- Adversarial: `audit/test_adversarial_protocol.cpp` (below-threshold, malformed commitment)
- KAT: `audit/test_frost_kat.cpp`
- CT sidechannel: `audit/test_ct_sidechannel.cpp` (FROST timing)

### 17a. BIP-445 FROST Signing for BIP340, DRAFT spec (8 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_bip445_validate_threshold_info` | Y | - | Y | - | N/A (public) | - | Y (BIP-445 threshold_info) | N/A |
| `ufsecp_bip445_thresh_pubkey_and_tweak` | Y | - | Y | - | N/A (public) | - | Y (BIP-445 tweak) | N/A |
| `ufsecp_bip445_nonce_gen` | Y | - | Y | - | Y (CT) | - | Y (BIP-445 nonce_gen) | Y |
| `ufsecp_bip445_nonce_agg` | Y | - | Y (culprit) | - | N/A (public) | - | Y (BIP-445 nonce_agg) | N/A |
| `ufsecp_bip445_sign` | Y | - | Y (reuse, culprit) | - | Y (CT) | - | Y (BIP-445 sign_verify, tweak) | Y (secnonce consumed) |
| `ufsecp_bip445_deterministic_sign` | Y | - | Y (culprit) | - | Y (CT) | - | Y (BIP-445 det_sign) | Y |
| `ufsecp_bip445_partial_sig_verify` | Y | - | Y (tampered psig) | - | N/A (public) | - | Y (BIP-445 sign_verify) | N/A |
| `ufsecp_bip445_partial_sig_agg` | Y | - | Y (culprit) | - | N/A (public) | - | Y (BIP-445 sig_agg) | N/A |

**Test files:** `audit/test_bip445_vectors.cpp` (module `bip445_vectors`: every case of the 7 reference vector files @ba299bad through C++ and C ABI, negative fixtures, trusted-dealer end-to-end; CPU only, no GPU path)

### 17b. ChillDKG Distributed Key Generation for FROST, DRAFT spec (13 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_chilldkg_hostpubkey_gen` | Y | - | Y | - | Y (CT) | - | Y (ChillDKG hostpubkey_gen) | Y |
| `ufsecp_chilldkg_params_hash` | Y | - | Y | - | N/A (public) | - | Y (ChillDKG params_hash) | N/A |
| `ufsecp_chilldkg_participant_step1` | Y | - | Y | - | Y (CT) | - | Y (ChillDKG participant_step1) | Y |
| `ufsecp_chilldkg_participant_step2` | Y | - | Y (culprit, reuse) | - | Y (CT) | - | Y (ChillDKG participant_step2) | Y (state1 consumed) |
| `ufsecp_chilldkg_participant_finalize` | Y | - | Y (tampered cert, reuse) | - | Y (CT) | - | Y (ChillDKG participant_finalize) | Y (state2 consumed) |
| `ufsecp_chilldkg_participant_investigate` | Y | - | Y (tampered share -> culprit) | - | Y (CT) | - | Y (ChillDKG participant_investigate) | Y (invdata consumed) |
| `ufsecp_chilldkg_coordinator_step1` | Y | - | Y (culprit) | - | N/A (public) | - | Y (ChillDKG coordinator_step1) | N/A |
| `ufsecp_chilldkg_coordinator_finalize` | Y | - | Y (culprit, reuse) | - | N/A (public) | - | Y (ChillDKG coordinator_finalize) | N/A |
| `ufsecp_chilldkg_coordinator_investigate` | Y | - | Y | - | N/A (public) | - | Y (ChillDKG coordinator_investigate) | N/A |
| `ufsecp_chilldkg_participant_recover` | Y | - | Y | - | Y (CT) | - | Y (ChillDKG recover) | Y |
| `ufsecp_chilldkg_coordinator_recover` | Y | - | Y | - | N/A (public) | - | Y (ChillDKG recover) | N/A |
| `ufsecp_chilldkg_recovery_ack_sign` | Y | - | Y | - | Y (CT) | - | Y (ChillDKG recovery_ack_sign) | Y |
| `ufsecp_chilldkg_recovery_acks_verify` | Y | - | Y (culprit) | - | N/A (public) | - | Y (ChillDKG recovery_acks_verify) | N/A |

**Test files:** `audit/test_chilldkg_vectors.cpp` (module `chilldkg_vectors`: every case of the 12 reference vector files @6d02583c through C++ and C ABI, negative fixtures, ChillDKG -> BIP-445 -> `schnorr_verify` end-to-end; CPU only, no GPU path)

---

## 18. Adaptor Signatures (8 functions)

### Schnorr Adaptor (4 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_schnorr_adaptor_sign` | Y | - | Y (invalid/wrong point) | - | Y | - | - | Y |
| `ufsecp_schnorr_adaptor_verify` | Y | - | Y | - | N/A (public) | - | - | N/A |
| `ufsecp_schnorr_adaptor_adapt` | Y | - | Y | - | N/A | - | - | N/A |
| `ufsecp_schnorr_adaptor_extract` | Y | - | Y (transcript check) | - | N/A | - | - | N/A |

### ECDSA Adaptor (4 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_ecdsa_adaptor_sign` | Y | - | Y (full round-trip) | - | Y | - | - | Y |
| `ufsecp_ecdsa_adaptor_verify` | Y | - | Y | - | N/A (public) | - | - | N/A |
| `ufsecp_ecdsa_adaptor_adapt` | Y | - | Y | - | N/A | - | - | N/A |
| `ufsecp_ecdsa_adaptor_extract` | Y | - | Y | - | N/A | - | - | N/A |

**Test files:** `audit/test_adversarial_protocol.cpp` (ECDSA adaptor full round-trip, Schnorr adaptor adversarial), `audit/test_ffi_round_trip.cpp`

---

## 19. Pedersen Commitments (5 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_pedersen_commit` | Y | - | Y | - | Y | Y (CUDA/OCL/Metal) | - | N/A |
| `ufsecp_pedersen_verify` | Y | - | Y | - | N/A (public) | Y | - | N/A |
| `ufsecp_pedersen_verify_sum` | Y | - | Y | - | N/A | Y | - | N/A |
| `ufsecp_pedersen_blind_sum` | Y | - | Y | - | Y | - | - | Y |
| `ufsecp_pedersen_switch_commit` | Y | - | - | - | Y | - | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`
**GPU:** CUDA (`src/cuda/include/pedersen.cuh`), OpenCL (`src/opencl/kernels/secp256k1_pedersen.cl`), Metal (`src/metal/shaders/secp256k1_pedersen.h`)

---

## 20. Zero-Knowledge Proofs (8 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_zk_knowledge_prove` | Y | - | Y | - | Y | Y (CUDA/OCL/Metal) | - | Y |
| `ufsecp_zk_knowledge_verify` | Y | - | Y | - | N/A (public) | Y | - | N/A |
| `ufsecp_zk_dleq_prove` | Y | - | Y | - | Y | Y | - | Y |
| `ufsecp_zk_dleq_verify` | Y | - | Y | - | N/A | Y | - | N/A |
| `ufsecp_bip374_dleq_prove` | Y | - | Y | - | Y | - | Y (BIP-374 CSV) | Y |
| `ufsecp_bip374_dleq_verify` | Y | - | Y | - | N/A (public) | - | Y (BIP-374 CSV) | N/A |
| `ufsecp_zk_range_prove` | Y | - | - | - | Y | Y | - | Y |
| `ufsecp_zk_range_verify` | Y | - | - | - | N/A | Y | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/test_bip374_dleq_vectors.cpp` (BIP-374: all official CSV rows via C++ and C ABI; CPU only, no GPU path)
**GPU:** CUDA (`src/cuda/include/zk.cuh`), OpenCL (`src/opencl/kernels/secp256k1_zk.cl`, `secp256k1_ct_zk.cl`), Metal (`src/metal/shaders/secp256k1_zk.h`, `secp256k1_ct_zk.h`)
**Bulletproof generator table:** CUDA (`bp_gen_table.cuh`), OpenCL (`secp256k1_bp_gen_table.cl`), Metal (`secp256k1_bp_gen_table.h`)

---

## 21. Multi-Coin Wallet (3 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_coin_address` | Y | Y | Y | - | N/A (public) | - | - | N/A |
| `ufsecp_coin_derive_from_seed` | Y | Y | Y | - | Y (secret derivation) | - | - | Y |
| `ufsecp_coin_wif_encode` | Y | Y | Y | - | N/A | - | - | N/A |

**Supported coins:** Bitcoin (0), Litecoin (2), Dogecoin (3), Dash (5), Ethereum (60), Bitcoin Cash (145), Tron (195)
**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/test_fuzz_address_bip32_ffi.cpp`

---

## 22. Bitcoin Message Signing (3 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_btc_message_sign` | Y | - | Y | - | Y (CT sign) | - | - | Y |
| `ufsecp_btc_message_verify` | Y | - | Y | - | N/A (public) | - | - | N/A |
| `ufsecp_btc_message_hash` | Y | - | Y | - | N/A | - | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`

---

## 23. BIP-352 Silent Payments (3 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_silent_payment_address` | Y | - | Y (wrong ordering, dup keys) | - | Y | - | - | Y |
| `ufsecp_silent_payment_create_output` | Y | - | Y (bad keys) | - | Y (CT scalar_mul) | - | - | Y |
| `ufsecp_silent_payment_scan` | Y | - | Y | - | Y | - | - | Y |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`

---

## 24. ECIES Encryption (2 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_ecies_encrypt` | Y | Y | Y | - | Y (CT ECDH) | - | - | Y |
| `ufsecp_ecies_decrypt` | Y | Y | Y | - | Y (CT scalar_mul) | - | - | Y |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_ecies_regression.cpp`
**Regression suite (85 tests):**
- (A) Parity tamper: flip 0x02/0x03 on ephemeral pubkey -> decrypt must fail
- (B) Invalid prefix: bad prefixes 0x00, 0x04, 0xFF -> decrypt must fail
- (C) Truncated envelope: 6 truncated sizes (0, 1, 32, 33, 49, 81 bytes) -> clean failure
- (D) Tamper matrix: flip 1 bit in each field (ephemeral pubkey, IV, ciphertext, HMAC tag)
- (E) Round-trip KAT: 3 plaintext sizes (1, 13, 32 bytes), envelope structure, wrong-key rejection
- (F) ABI prefix rejection: 6 bad prefixes x 5 ABI endpoints = 30 checks
- (G) Pubkey parser consistency: 3 malformed x-coords -> consistent `BAD_PUBKEY` across `pubkey_parse`, `ecdh`, `ecies_encrypt`
- (H) RNG fail-closed: fork + seccomp blocks `getrandom` -> process must SIGABRT (Linux x86-64 only)
**Zeroization:** Extensive -- 14+ `secure_erase` calls in `src/cpu/src/ecies.cpp` covering ephemeral key, shared secret, KDF output, AES keystream, HMAC pads

---

## 25. Ethereum (6 functions, conditional: `SECP256K1_BUILD_ETHEREUM`)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_keccak256` | Y | - | - | - | N/A | Y (CUDA/OCL/Metal) | - | N/A |
| `ufsecp_eth_address` | Y | - | Y | - | N/A (public) | Y (CUDA/OCL/Metal) | - | N/A |
| `ufsecp_eth_address_checksummed` | Y | - | Y | - | N/A | Y (CUDA/OCL/Metal) | - | N/A |
| `ufsecp_eth_personal_hash` | Y | - | - | - | N/A | - | - | N/A |
| `ufsecp_eth_sign` | Y | - | Y | - | Y (CT sign) | - | - | Y |
| `ufsecp_eth_ecrecover` | Y | - | Y | - | N/A (public) | - | - | N/A |

**Test files:** `audit/test_ffi_round_trip.cpp`, `audit/test_adversarial_protocol.cpp`
**GPU:** Keccak-256 on all 3 backends (`keccak256.cuh`, `secp256k1_keccak256.cl`, `secp256k1_keccak256.h`). ETH address derivation on all backends. EIP-55 checksum on OpenCL/Metal.

---

## GPU Operation Matrix

| Operation | CUDA | OpenCL | Metal |
|-----------|------|--------|-------|
| Field arithmetic (mul, sqr, inv, add, sub) | Y | Y | Y |
| Scalar arithmetic | Y | Y | Y |
| Point arithmetic (add, dbl, mixed add) | Y | Y | Y |
| Scalar multiplication (k*G, k*P) | Y | Y | Y |
| GLV endomorphism | Y | Y | Y |
| Generator table (w8 precomp) | Y | Y | Y |
| MSM / Pippenger | Y | Y | Y |
| Batch Montgomery inversion | Y | Y | Y |
| Batch Jacobian-to-affine | Y | Y | Y |
| Affine batch add | Y | Y | Y |
| ECDSA sign (RFC 6979) | Y | Y | Y |
| ECDSA verify | Y | Y | Y |
| ECDSA recovery | Y | Y | Y |
| Schnorr sign (BIP-340) | Y | Y | Y |
| Schnorr verify (BIP-340) | Y | Y | Y |
| BIP-340 midstate optimization | Y | Y | Y |
| Batch verify (ECDSA + Schnorr) | Y | - | Y |
| SHA-256 | Y | Y | Y |
| Hash160 (RIPEMD160(SHA256)) | Y | Y | Y |
| Keccak-256 (Ethereum) | Y | Y | Y |
| ETH address + EIP-55 | Y | Y | Y |
| BIP-32 HD derivation | Y | Y | Y |
| ECDH (x-only + raw) | Y | Y | Y |
| Pedersen commitment | Y | Y | Y |
| ZK proofs (knowledge, DLEQ) | Y | Y | Y |
| Bulletproof range proof verify | Y | Y | Y |
| Bulletproof generator table | Y | Y | Y |
| CT field ops | Y | Y | Y |
| CT scalar ops | Y | Y | Y |
| CT point ops | Y | Y | Y |
| CT sign (ECDSA + Schnorr) | Y | Y | Y |
| CT ZK proofs | Y | Y | Y |
| Bloom filter lookup | Y | Y | Y |

---

## 26. AEAD / ChaCha20-Poly1305 (2 functions, conditional: `SECP256K1_BUILD_BIP324`)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_aead_chacha20_poly1305_encrypt` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_aead_chacha20_poly1305_decrypt` | Y | - | Y | - | N/A | - | N/A | N/A |

**Test files:** `tests/test_ffi_coverage.cpp`, `audit/test_adversarial_protocol.cpp`
**Implementation:** `ufsecp/ufsecp_impl.cpp`, `src/chacha20_poly1305.cpp`

---

## 27. BIP-324 / EllSwift (7 functions, conditional: `SECP256K1_BUILD_BIP324`)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_bip324_create` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_bip324_destroy` | Y | - | Y (null-safe) | - | Y | - | N/A | Y |
| `ufsecp_bip324_handshake` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_bip324_encrypt` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_bip324_decrypt` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_ellswift_create` | P | - | Y | - | Y | - | N/A | Y |
| `ufsecp_ellswift_xdh` | P | - | Y | - | Y | - | N/A | Y |

**Test files:** `tests/test_ffi_coverage.cpp`, `audit/test_adversarial_protocol.cpp`, `audit/test_exploit_bip324_transcript_splice.cpp`, `audit/test_exploit_bip324_counter_desync.cpp`
**Implementation:** `ufsecp/ufsecp_impl.cpp`, `include/secp256k1/bip324.hpp`

---

## 28. Bitcoin Serialization / SegWit / Sighash (13 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_bip143_p2wpkh_script_code` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_bip143_sighash` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_bip144_txid` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_bip144_witness_commitment` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_bip144_wtxid` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_segwit_is_witness_program` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_segwit_p2tr_spk` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_segwit_p2wpkh_spk` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_segwit_p2wsh_spk` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_segwit_parse_program` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_segwit_witness_script_hash` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_taproot_keypath_sighash` | P | - | Y | - | N/A | - | Y (BIP-341) | N/A |
| `ufsecp_tapscript_sighash` | P | - | Y | - | N/A | - | Y (BIP-341) | N/A |

**Test files:** `audit/test_adversarial_protocol.cpp`, `tests/test_ffi_coverage.cpp`
**Implementation:** `ufsecp/ufsecp_impl.cpp`, `src/bip143.cpp`

---

## 29. Batch Signing (2 functions)

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_ecdsa_sign_batch` | P | - | Y | - | Y | - | N/A | Y |
| `ufsecp_schnorr_sign_batch` | P | - | Y | - | Y | - | N/A | Y |

**Test files:** `audit/test_adversarial_protocol.cpp`
**Implementation:** `ufsecp/ufsecp_impl.cpp`

---

## 29A. Coverage Addendum (19 functions)

Rows added to close the ledger/header drift that remained after the audit-fortress
closure pass on 2026-04-06.

### Addressing and Message Helpers

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_addr_p2sh` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_addr_p2sh_p2wpkh` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_bip322_sign` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_bip322_verify` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_schnorr_sign_msg` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_schnorr_verify_msg` | Y | - | Y | - | N/A | - | N/A | N/A |

**Test files:** `audit/test_exploit_p2sh_address_confusion.cpp`, `audit/test_exploit_bip322_type_confusion.cpp`, `audit/test_exploit_schnorr_msg_length_confusion.cpp`

### Wallet / Descriptor / PSBT Helpers

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_bip85_entropy` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_bip85_bip39` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_descriptor_parse` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_descriptor_address` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_psbt_derive_key` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_psbt_sign_legacy` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_psbt_sign_segwit` | Y | - | Y | - | Y | - | N/A | Y |
| `ufsecp_psbt_sign_taproot` | Y | - | Y | - | Y | - | N/A | Y |

**Test files:** `audit/test_exploit_bip85_path_collision.cpp`, `audit/test_exploit_descriptor_injection.cpp`, `audit/test_exploit_psbt_input_confusion.cpp`

### Filter and GPU Audit Helpers

| Function | Unit Test | Fuzz | Adversarial | Differential | CT Path | GPU | Ext. Vectors | Zeroization |
|----------|-----------|------|-------------|--------------|---------|-----|-------------|-------------|
| `ufsecp_gcs_build` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_gcs_match` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_gcs_match_any` | Y | - | Y | - | N/A | - | N/A | N/A |
| `ufsecp_bip352_prepare_scan_plan` | Y | - | Y | - | - | - | N/A | N/A |
| `ufsecp_zk_ecdsa_snark_witness` | Y | - | Y | Y | N/A | Y (CUDA/OCL/Metal batch parity) | N/A | N/A |
| `ufsecp_zk_schnorr_snark_witness` | Y | - | Y | - | N/A | Y (GPU batch via `ufsecp_gpu_zk_schnorr_snark_witness_batch`) | N/A | N/A |

**Test files:** `audit/test_exploit_gcs_false_positive.cpp`, `audit/test_gpu_bip352_scan.cpp`, `audit/test_gpu_ecdsa_snark_witness.cpp`, `src/cpu/tests/test_ffi_coverage.cpp`

---

## 30. GPU C ABI (`ufsecp_gpu_*`) -- 39 functions

Backend-neutral GPU acceleration surface (`ufsecp_gpu.h`). Separate opaque context (`ufsecp_gpu_ctx*`).

### Discovery & Lifecycle

| Function | Unit Test | Negative/NULL | Error Strings | Notes |
|----------|-----------|---------------|---------------|-------|
| `ufsecp_gpu_backend_count` | Y | Y (empty output) | N/A | Returns compiled backend IDs |
| `ufsecp_gpu_backend_name` | Y | Y (invalid ID → "none") | N/A | CUDA/OpenCL/Metal/none |
| `ufsecp_gpu_is_available` | Y | Y (invalid ID → 0) | N/A | Runtime probe |
| `ufsecp_gpu_device_count` | Y | Y (invalid ID → 0) | N/A | Per-backend device count |
| `ufsecp_gpu_device_info` | Y | Y (NULL info, invalid dev) | N/A | Name, memory, CUs, clock |
| `ufsecp_gpu_ctx_create` | Y | Y (NULL ctx_out, invalid bid, bad dev) | N/A | Returns ERR_GPU_UNAVAILABLE |
| `ufsecp_gpu_ctx_destroy` | Y | Y (NULL safe) | N/A | delete + shutdown |
| `ufsecp_gpu_is_ready` | Y | Y (NULL ctx → 0, uninitialized → 0) | N/A | Smoke: valid ctx → 1 (`audit/test_gpu_abi_gate.cpp`) |
| `ufsecp_gpu_last_error` | Y | Y (NULL → ERR_NULL_ARG) | N/A | Last op result |
| `ufsecp_gpu_last_error_msg` | Y | Y (NULL → fixed msg) | N/A | Human-readable |
| `ufsecp_gpu_error_str` | Y | Y (unknown code → "unknown error") | Y | CPU + GPU codes |

### Batch Operations (First Wave)

| Function | OpenCL | CUDA | Metal | Equivalence Test | Notes |
|----------|--------|------|-------|-----------------|-------|
| `ufsecp_gpu_generator_mul_batch` | Y | Y | Y | Y (1*G == G) | Scalar→compressed pubkey |
| `ufsecp_gpu_ecdsa_verify_batch` | Y | Y | Y | - | Batch ECDSA verify |
| `ufsecp_gpu_ecdsa_verify_opaque_rows` | Y | Y | Y | Y (GPU==CPU opaque row) | Strided `hash|pubkey|opaque-sig|tail` rows; parses copied libsecp-compatible signature storage in-kernel |
| `ufsecp_gpu_ecdsa_verify_lbtc_rows` | Y | Y | Y | Y (alias parity) | Libbitcoin compatibility alias for opaque ECDSA rows; fail-closed null/stride checks before forwarding |
| `ufsecp_gpu_schnorr_verify_batch` | Y | Y | Y | - | BIP-340 batch verify |
| `ufsecp_gpu_bch_schnorr_verify_batch` | Y | Y | Y (code-complete, not runtime-verified) | Y (GPU==CPU per item: valid, each field corrupted, r >= p, r off-curve, R negated, s >= n, s = 0, bad and non-canonical keys, mixed batch) | Bitcoin Cash 2019 Schnorr (NOT BIP-340), variable-time on public data; per-item results equal `ufsecp_bch_schnorr_verify`. Throughput: not yet measured |
| `ufsecp_gpu_ecdsa_verify_collect` | Y | Y | Y | Y (GPU==CPU==libsecp) | libbitcoin collect: native on-device kernel on all 3 backends (verbatim clone of `*_verify_lbtc_columns` verify, collect output store). OpenCL verified on-device (NVIDIA); Metal native, runtime parity pending Apple validation |
| `ufsecp_gpu_schnorr_verify_collect` | Y | Y | Y | Y (GPU==CPU==libsecp) | libbitcoin collect: native on-device kernel on all 3 backends (verbatim clone of `*_verify_lbtc_columns` verify, collect output store). OpenCL verified on-device (NVIDIA); Metal native, runtime parity pending Apple validation |
| `ufsecp_gpu_ecdh_batch` | Y | Y | Y | - | SECRET-BEARING |
| `ufsecp_gpu_hash160_pubkey_batch` | Y | Y | Y | - | SHA-256+RIPEMD-160 |
| `ufsecp_gpu_msm` | Y | Y | Y | - | Multi-scalar multiplication |
| `ufsecp_gpu_xonly_validate` | fb | Y | fb | Y (GPU==shim xonly_parse) | libbitcoin: batch x-only lift_x validation; CUDA native kernel, OpenCL/Metal CPU fallback |
| `ufsecp_gpu_commitment_verify` | fb | Y | fb | Y (GPU==shim tweak_add_check) | libbitcoin: BIP-341 per-item tweak-add-check; CUDA native kernel, OpenCL/Metal CPU fallback |
| `ufsecp_gpu_tagged_hash` | fb | Y | fb | Y (GPU==shim tagged_sha256) | libbitcoin: Taproot tagged hash (multi-block SHA-256); CUDA native kernel, OpenCL/Metal CPU fallback |
| `ufsecp_gpu_pubkey_validate` | fb | Y | fb | Y (GPU==shim ec_pubkey_parse) | libbitcoin: batch full compressed-pubkey validation; CUDA native kernel, OpenCL/Metal CPU fallback |
| `ufsecp_gpu_tagged_hash_var` | fb | Y | fb | Y (GPU==shim tagged_sha256) | libbitcoin: TapLeaf per-item-length tagged hash; CUDA native kernel, OpenCL/Metal CPU fallback |
| `ufsecp_gpu_hash256` | fb | Y | fb | Y (GPU==SHA256d ref) | libbitcoin: batch HASH256 / merkle node hashing; CUDA native kernel, OpenCL/Metal CPU fallback |
| `ufsecp_gpu_hash256_var` | Y | Y | Y | Y (GPU==SHA256d ref, cross-backend parity) | libbitcoin: batch variable-length HASH256 (txid/wtxid preimage primitive, no tag prefix, no tx parsing); CUDA/OpenCL/Metal native block-streaming SHA-256 kernels (no fixed-buffer cap); stride <= kMaxHash256VarStride (4 MiB); host-validates per-row input_lens[i] in [1,stride] |
| `ufsecp_gpu_merkle_pair_hash` | Y | Y | Y | Y (GPU==SHA256d ref, cross-backend parity) | libbitcoin: batch Merkle pair HASH256 (left32 || right32, SoA column layout, fixed 2×32-byte input per row); CUDA/OpenCL/Metal native on-device kernels; PUBLIC-DATA variable-time; covered by test_regression_merkle_pair_hash.cpp + test_exploit_merkle_pair_bounds.cpp |
| `ufsecp_gpu_sighash_descriptor_hash` | Y | Y (real hardware, RTX 5060 Ti) | Y (source-complete, code-reviewed; NOT Apple-hardware-verified) | Y (GPU==CPU HASH256 oracle, KAT) | libbitcoin: descriptor-shaped Bitcoin sighash preimage HASH256 (legacy/BIP143-style only; rejects Taproot field IDs 0x0C-0x0F); streams each referenced field column directly into a running SHA-256 context (no full preimage buffer materialized). PUBLIC-DATA variable-time — no secret key/nonce/scalar touched. CUDA and OpenCL were both built and executed on real NVIDIA hardware (RTX 5060 Ti): `regression_sighash_descriptor_gpu` passed 66/66 and `exploit_sighash_descriptor_malformed` passed 77/77 across both backends (round-4 evidence, accepted 2026-07-12). Metal remains source-implemented and code-reviewed only — NOT hardware-run (no Apple device available). Covered by `test_regression_sighash_descriptor_gpu.cpp` (KAT/boundary) + `test_exploit_sighash_descriptor_malformed.cpp` (hostile-input/malformed-descriptor). |
| `ufsecp_gpu_ecdsa_verify_lbtc_columns` | Y | Y | Y | Y (GPU==CPU lbtc columns) | libbitcoin: batch ECDSA column verify (digests32 | pubkeys33 | opaque-LE sig64); Structure-of-Arrays layout |
| `ufsecp_gpu_schnorr_verify_lbtc_columns` | Y | Y | Y | Y (GPU==CPU lbtc columns) | libbitcoin: batch Schnorr column verify (digests32 | xonly32 | BIP-340 sig64); Structure-of-Arrays layout |
| `ufsecp_gpu_frost_verify_partial_batch` | Y | Y | Y | - | Batch FROST partial verification |
| `ufsecp_gpu_ecrecover_batch` | Y | Y | Y | - | Recover compressed pubkeys from recoverable ECDSA sigs |
| `ufsecp_gpu_zk_knowledge_verify_batch` | - | - | - | CUDA only | Batch ZK knowledge proof verification |
| `ufsecp_gpu_zk_dleq_verify_batch` | - | - | - | CUDA only | Batch DLEQ proof verification |
| `ufsecp_gpu_bulletproof_verify_batch` | - | - | - | CUDA only | Batch Bulletproof range proof verification |
| `ufsecp_gpu_bip324_aead_encrypt_batch` | - | - | - | CUDA only | Batch BIP-324 AEAD encrypt |
| `ufsecp_gpu_bip324_aead_decrypt_batch` | - | - | - | CUDA only | Batch BIP-324 AEAD decrypt |
| `ufsecp_gpu_zk_ecdsa_snark_witness_batch` | Y | Y | Y | CUDA+OpenCL | ECDSA SNARK witness batch (eprint 2025/695) |
| `ufsecp_gpu_zk_schnorr_snark_witness_batch` | Y | Y | Y | - | Schnorr SNARK witness batch (GPU kernel pending — stubs return Unsupported) |
| `ufsecp_gpu_bip352_scan_batch` | Y | Y | Y | CUDA+OpenCL | BIP-352 Silent Payment GPU batch scan; scan_privkey SECRET-BEARING; non-virtual `n_spend=1` wrapper around `bip352_scan_batch_multispend` (issue #335) |
| `ufsecp_gpu_bip352_scan_batch_multispend` | Y | Y | Y | CUDA (CPU-oracle verified, byte-exact at every 64-bit limb boundary); OpenCL (2026-07-16, RTX 5060 Ti, real on-device end-to-end run — see below) | Multi-spend-key BIP-352 scan (issue #335): ECDH/tagged-hash/hash×G once per tweak, one mixed add per (tweak,spend) cell; scan_privkey SECRET-BEARING. `GpuBackend::bip352_scan_batch_multispend` is pure virtual (2026-07-15 acceptance repair) — no backend can silently rely on an `Unsupported` default; `ci/check_gpu_backend_parity.py`'s `MUST_BE_PURE_VIRTUAL`/`NO_EXCEPTION_ALLOWED` (2026-07-16) hard-reject any future regression of this or any doc-table waiver attempt. ABI rejects output/input pointer-range overlap; OpenCL checks every driver call (all 18 documented control-call sites, not just some) and fails closed; CUDA has local bounds validation + a fail-closed output guard. OpenCL implemented natively and on-device VERIFIED 2026-07-16 (`audit/test_exploit_opencl_bip352_control_call_failclosed.cpp`: `37 passed, 0 failed, 0 inconclusive`; `audit/test_regression_opencl_kernel_resolver_unrelated_cwd.cpp`: `3 passed, 0 failed`) — the independently-documented OpenCL JIT-compile stall on `secp256k1_bip352.cl` is non-deterministic (confirmed present on some runs, absent on others, same machine/driver) and did not occur on this run; Metal on-device run remains blocked by lack of Apple hardware on this machine — see `benchmarks/github_issue_335/README.md` and `benchmarks/github_issue_335/opencl_round3_evidence/README.md` |
| `ufsecp_gpu_set_metal_shader_path` | N/A (Metal-only) | N/A (Metal-only) | Y | N/A (no cross-backend equivalence — config, not a batch op) | Explicit absolute-path override for Metal shader/metallib discovery (issue #335); no-op-safe (symbol present, validates input, has no effect) on CUDA/OpenCL builds and non-Metal platforms |

**Test file:** `audit/test_gpu_abi_gate.cpp` (opaque-row alias negative tests),
`audit/test_gpu_ops_equivalence.cpp`, `audit/test_gpu_lbtc_columns_diff.cpp`,
`compat/libbitcoin_bridge/tests/test_lbtc_bridge.cpp`

---

## Audit & Testing Methodology Matrix

| Test Methodology | Files | Features Covered |
|-----------------|-------|-----------------|
| **Unit / FFI round-trip** | `test_ffi_round_trip.cpp` (286 ufsecp_ calls) | All 96 API functions |
| **Fuzzing (random input)** | `audit_fuzz.cpp` | ECDSA, Schnorr, scalars, field, DER, recovery, state fuzzing |
| **Parser fuzzing** | `test_fuzz_parsers.cpp` | Pubkey parse, DER parse |
| **Address/BIP32/FFI fuzzing** | `test_fuzz_address_bip32_ffi.cpp` | Addresses, WIF, BIP-32, BIP-39, coin deriv |
| **Adversarial protocol** | `test_adversarial_protocol.cpp` (89 unique ufsecp_ functions, 186 checks) | MuSig2 (nonce reuse/replay, rogue-key, transcript mutation, signer ordering, malicious aggregator), FROST (below-threshold, malformed commitment, malicious coordinator, duplicate nonce), Silent Payments, ECDSA adaptor (round-trip, invalid/wrong point, transcript mismatch, extraction misuse), Schnorr adaptor, DLEQ (malformed proof, wrong generators), BIP-32, FFI hostile-caller (null args, undersized buffers, overlapping buffers, malformed counts) |
| **Wycheproof ECDSA** | `test_wycheproof_ecdsa.cpp` | r/s validation, boundary scalars, bit-flip, DER, High-S |
| **Wycheproof ECDH** | `test_wycheproof_ecdh.cpp` | Infinity, off-curve, twist, zero key, commutativity |
| **Differential (fast vs CT)** | `audit_ct.cpp`, `differential_test.cpp` | Field, scalar, point ops, ECDSA, Schnorr |
| **CT sidechannel (dudect)** | `test_ct_sidechannel.cpp` | CT primitives, field, scalar, point, ECDSA sign, Schnorr sign, MuSig2, FROST |
| **Fault injection** | `test_fault_injection.cpp` | Scalar bit-flip, point coord flip, ECDSA/Schnorr sig flip, CT compare, cascading faults |
| **Carry propagation** | `test_carry_propagation.cpp` | Field/scalar boundary arithmetic correctness |
| **Cross-platform KAT** | `test_cross_platform_kat.cpp` | Known-answer tests across x86/ARM/RISC-V |
| **ABI gate** | `test_abi_gate.cpp` | ABI version, struct sizes, symbol visibility |
| **Debug invariants** | `test_debug_invariants.cpp` | Internal assertion coverage |
| **Independent reference vectors** | `test_fiat_crypto_vectors.cpp` | Reference field arithmetic golden vectors from Sage |
| **Independent reference linkage** | `test_fiat_crypto_linkage.cpp` | Field arithmetic cross-check against schoolbook oracle |
| **CT formal verification** | `test_ct_verif_formal.cpp` | Formal CT property checking |
| **BIP-327 vectors** | `test_musig2_bip327_vectors.cpp` | Official BIP-327 MuSig2 test vectors |
| **FROST KAT** | `test_frost_kat.cpp` | FROST known-answer tests |
| **Batch randomness** | `test_batch_randomness.cpp` | Random-linear-combination batch verify integrity |
| **Cross-libsecp256k1** | `test_cross_libsecp256k1.cpp` | Differential against upstream libsecp256k1 |

---

## Zeroization Coverage

Files with `secure_erase` for secret data cleanup:

| File | # Erase calls | Secrets covered |
|------|--------------|-----------------|
| `src/cpu/src/ct_sign.cpp` | 10 | Private key bytes, nonce (k, k'), challenge hash, aux XOR, tag hash |
| `src/cpu/src/ecies.cpp` | 14+ | Ephemeral privkey, shared secret X, KDF output, AES keystream, HMAC ipad/opad |
| `src/cpu/src/ecdh.cpp` | Multiple | Shared secret intermediate values |
| `src/cpu/src/ecdsa.cpp` | Multiple | RFC 6979 nonce intermediates |
| `src/cpu/src/musig2.cpp` | Multiple | Secret nonce (consumed after sign), partial sign intermediates |
| `include/ufsecp/ufsecp_impl.cpp` | Multiple | ABI boundary cleanup of parsed secrets |

**Implementation:** `secp256k1::detail::secure_erase` (compiler-barrier-protected memset that cannot be optimized away).

---

## Informational: header-only libbitcoin public-data batch ops (non-ABI)

The six `ufsecp::lbtc::*` public-data batch ops added 2026-07-04 —
`xonly_validate_batch`, `pubkey_validate_batch`,
`taproot_commitment_verify_batch`, `tagged_hash_batch`, `tagged_hash_var_batch`,
`hash256_batch` — are **header-only C++ inline functions** in
`compat/libbitcoin_direct/include/ufsecp/libbitcoin.hpp`, NOT `UFSECP_API`
C-ABI (`ufsecp_*`) exports. They therefore carry **no ABI ledger-row
obligation**: `ci/validate_assurance.py` mandates rows only for `UFSECP_API
ufsecp_*` declarations, and zero such declarations are added (no C ABI, no new
`GpuBackend` virtual). Their assurance is carried by the `lbtc_direct_verify`
CTest (success + hostile-caller coverage per op) and the six rows in
`docs/BACKEND_ASSURANCE_MATRIX.md` (§ *libbitcoin public-data batch ops*).
All six are PUBLIC-DATA / variable-time — no secret is touched, so the CT-path
and Zeroization columns are N/A.

## Summary Statistics

| Metric | Count |
|--------|-------|
| Total `UFSECP_API` functions | 200 (163 CPU + 37 GPU) |
| Functions with ledger-row coverage | 200 (100%) |
| Functions tested in adversarial protocol | 89+, 186 individual checks |
| Functions with fuzzing | ~40 (42%) |
| Functions with external test vectors | ~35 (36%) |
| Functions using CT signing path | ~25 (all secret-dependent ops) |
| Functions with GPU support | ~50+ (point/field/scalar/hash + derived ops) |
| Audit source files | 32 (.cpp files in `audit/`) |
| GPU backends | 3 (CUDA, OpenCL, Metal) |
| `secure_erase` call sites | 141 across 6 files |
| CTest targets | 56 |

### Coverage Gaps (items for future work)

1. ~~**ECIES:** No fuzz or adversarial testing (only FFI round-trip)~~ **RESOLVED** -- `test_ecies_regression.cpp` (85 tests: parity tamper, invalid prefix, truncated envelope, tamper matrix, KAT, ABI prefix rejection, pubkey parser consistency, RNG fail-closed)
2. ~~**ZK range proofs:** No adversarial/malformed proof testing~~ **RESOLVED** -- `test_exploit_zk_adversarial.cpp` (14 tests: garbage bytes, all-zero proof, scalar overflow, truncated data, identity pubkey, identity generator, degenerate G==H DLEQ, wrong commitment, overflow e, 64-byte-flip sensitivity)
3. ~~**Pedersen switch commit:** No adversarial testing~~ **RESOLVED** -- `test_exploit_pedersen_adversarial.cpp` (12 tests: switch roundtrip, zero-blind equivalence, switch binding, zero-commit identity, negation cancellation, imbalanced verify_sum, blind_sum subtraction, switch-as-normal rejection, double-spend detection, generator J independence)
4. ~~**Ethereum functions:** No differential testing against reference (e.g., ethers.js)~~ **RESOLVED** -- `audit/test_exploit_ethereum_differential.cpp` (10 tests, 15 sub-checks: address derivation go-ethereum KAT, privkey=1 canonical address, ecrecover vs ADDR_GOETH with go-ethereum test msg, EIP-191 hash vs web3.py, sign+ecrecover roundtrip, EIP-155 v encoding, eth_personal_sign roundtrip, tamper detection, keccak256("abc") go-ethereum KAT, anti-collision)
5. ~~**GPU sign (CUDA-only):** ECDSA/Schnorr signing only on CUDA, not on OpenCL/Metal~~ **PARTIALLY RESOLVED** -- OpenCL: wired `zk_knowledge_verify_batch`, `zk_dleq_verify_batch`, `bip324_aead_encrypt_batch`, `bip324_aead_decrypt_batch` (4 new kernels); `bulletproof_verify_batch` has PARITY-EXCEPTION (no OpenCL WNAF multi-scalar). Metal: stubs documented with PARITY-EXCEPTION/TODO markers pointing to OpenCL path. See `docs/BACKEND_ASSURANCE_MATRIX.md`.
6. ~~**Batch verify GPU:** Only CUDA has batch verify kernels; OpenCL/Metal missing~~ **PARTIALLY RESOLVED** -- see Gap #5 above; CUDA+OpenCL now have 4 matching ZK/BIP-324 batch ops. Bulletproof batch on OpenCL/Metal remains PARITY-EXCEPTION.
7. ~~**Parser fuzzing for advanced protocols:** MuSig2/FROST/adaptor have null-arg testing but no random-byte fuzz~~ **RESOLVED** -- `audit/test_fuzz_musig2_frost.cpp` (15 tests, 16 sub-checks: musig2 key_agg/nonce_agg/partial_verify/partial_sig_agg random inputs, FROST keygen_finalize/sign/verify_partial/aggregate random inputs, schnorr+ecdsa adaptor random inputs, boundary n_signers=0 → must error). Also added ClusterFuzzLite harnesses: `src/cpu/fuzz/fuzz_ecdsa.cpp` (ECDSA sign/verify invariants) and `src/cpu/fuzz/fuzz_schnorr.cpp` (BIP-340 Schnorr invariants) — total ClusterFuzzLite targets now 5.
