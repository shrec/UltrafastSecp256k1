// ============================================================================
// Unified Audit Runner -- UltrafastSecp256k1
// ============================================================================
//
// Unified self-audit application. Single binary for all platforms.
// Build, run, validate all tests, save report.
//
// Single binary that runs ALL library tests and produces a structured
// JSON + text audit report. Build once, run on any platform.
//
// Usage:
//   unified_audit_runner              # run all tests, write report
//   unified_audit_runner --json-only  # suppress console, write JSON only
//   unified_audit_runner --report-dir <dir>  # write reports to <dir>
//
// Generates:
//   audit_report.json   -- machine-readable structured result
//   audit_report.txt    -- human-readable summary
// ============================================================================

#ifndef UNIFIED_AUDIT_RUNNER
#define UNIFIED_AUDIT_RUNNER  // Guard standalone main() in test modules
#endif

#include "secp256k1/selftest.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <chrono>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#include <sys/utsname.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#endif

// Library version (injected by CMake from VERSION.txt)
#if __has_include("secp256k1/version.hpp")
#include "secp256k1/version.hpp"
#endif
#include "secp256k1/precompute.hpp"
#ifndef SECP256K1_VERSION_STRING
#define SECP256K1_VERSION_STRING "unknown"
#endif

// Git hash (injected at compile time via -DGIT_HASH=...)
#ifndef GIT_HASH
#define GIT_HASH "unknown"
#endif

// ============================================================================
// Feature detection macros (zero-default guards)
// Actual 1/0 values are injected by CMake via add_compile_definitions()
// in src/cpu/CMakeLists.txt when the corresponding module is enabled.
// ============================================================================
#if __has_include("secp256k1/secp256k1_features.h")
#include "secp256k1/secp256k1_features.h"
#endif
#ifndef SECP256K1_HAS_FROST
#define SECP256K1_HAS_FROST 0
#endif
#ifndef SECP256K1_HAS_ZK
#define SECP256K1_HAS_ZK 0
#endif
#ifndef SECP256K1_HAS_ECIES
#define SECP256K1_HAS_ECIES 0
#endif
#ifndef SECP256K1_HAS_BIP352
#define SECP256K1_HAS_BIP352 0
#endif
#ifndef SECP256K1_HAS_ADAPTOR
#define SECP256K1_HAS_ADAPTOR 0
#endif
#ifndef SECP256K1_HAS_WALLET
#define SECP256K1_HAS_WALLET 0
#endif
#ifndef SECP256K1_HAS_PIPPENGER
#define SECP256K1_HAS_PIPPENGER 0
#endif

// Audit framework version (bump when report schema changes)
static constexpr const char* AUDIT_FRAMEWORK_VERSION = "2.0.0";

using namespace secp256k1::fast;

static void reset_fixed_base_state_for_module() {
    FixedBaseConfig cfg{};
    cfg.window_bits = 15U;
    cfg.enable_glv = false;
    cfg.use_jsf = false;
    cfg.adaptive_glv = false;
    cfg.use_cache = false;
    cfg.cache_path.clear();
    cfg.cache_dir.clear();
    cfg.max_windows_to_load = 0U;
    configure_fixed_base(cfg);
}

// ============================================================================
// Forward declarations -- selftest modules (from run_selftest.cpp sources)
// ============================================================================
int test_large_scalar_multiplication_run();
int test_mul_run();
int test_arithmetic_correctness_run();
int test_ct_run();
int test_ct_equivalence_run();
int test_ecdsa_schnorr_run();
int test_multiscalar_batch_run();
int test_bip32_run();
int test_bip32_vectors_run();
int test_bip39_run();
int test_musig2_run();
int test_ecdh_recovery_taproot_run();
int test_edge_cases_run();
int test_v4_features_run();
int test_coins_run();
int test_batch_add_affine_run();
int test_hash_accel_run();
int run_exhaustive_tests();
int test_comprehensive_run();
int test_bip340_vectors_run();
int test_rfc6979_vectors_run();
int test_ecc_properties_run();

// ============================================================================
// Forward declarations -- additional standalone test _run() functions
// ============================================================================
int test_carry_propagation_run();
int test_u128_compat_parity_run();
int test_fault_injection_run();
int test_fiat_crypto_vectors_run();
int test_cross_platform_kat_run();
int test_debug_invariants_run();
int test_abi_gate_run();
int test_ct_sidechannel_smoke_run();
int test_differential_run();
int test_bip340_strict_run();

// ============================================================================
// Forward declarations -- MuSig2 / FROST protocol tests
// ============================================================================
int test_musig2_frost_protocol_run();
int test_musig2_frost_advanced_run();
int test_frost_kat_run();
int test_musig2_bip327_vectors_run();
int test_bip374_dleq_vectors_run();   // BIP-374 DLEQ official vectors (ZK module)
int test_schnorr_halfagg_vectors_run();   // Schnorr half-aggregation DRAFT-spec vectors (Pippenger module)
int test_bip445_vectors_run();   // BIP-445 FROST signing DRAFT-spec vectors (FROST module)
int test_chilldkg_vectors_run(); // ChillDKG DRAFT-spec vectors + E2E into BIP-445 (FROST module)

// ============================================================================
// Forward declarations -- Cross-ABI / FFI round-trip tests
// ============================================================================
int test_ffi_round_trip_run();
int test_adversarial_protocol_run();
int test_ecies_regression_run();

// ============================================================================
// Forward declarations -- GPU ABI tests (no hardware required for null-guard paths)
// ============================================================================
int test_gpu_host_api_negative_run(); // NULL guards, invalid backend/device, error strings
int test_gpu_abi_gate_run();          // Discovery, lifecycle, ops-if-available
int test_gpu_zk_prove_verify_differential_run(); // CPU range-proof → GPU poly-check accept/reject
int test_gpu_lbtc_columns_diff_run(); // GPU vs CPU lbtc columns + engine dispatcher fallback
int test_gpu_collect_verify_parity_run(); // native collect verdict == verify_batch verdict (per-row)
int test_gpu_ecdsa_compact_range_run(); // GPU ECDSA strict r/s<n range: source gate + boundary differential
int test_gpu_ecdsa_verify_rx_above_order_run(); // GPU ECDSA verify routes + ecrecover accept x(R) in [n, p) (r = x(R) - n), CPU oracle
int test_gpu_metal_bch_schnorr_unsupported_run(); // Metal Paravirtual: BCH Schnorr verify UNSUPPORTED, outputs cleared, backend keeps working
int test_gpu_generator_mul_glv_boundary_run(); // GPU k*G (CT multiplier on CUDA / Metal) == CPU at GLV-boundary scalars, every backend
int test_regression_hash256_var_batch_run(); // hash256_var batch structural/boundary KAT vs SHA256::hash256 oracle
int test_regression_hash256_var_parity_run(); // hash256_var cross-backend (CUDA/OpenCL/Metal) byte-identical parity
int test_regression_merkle_pair_hash_run(); // merkle_pair_hash structural/boundary KAT + cross-backend parity vs SHA256::hash256 oracle
int test_regression_sighash_descriptor_gpu_run(); // sighash_descriptor_hash structural/boundary KAT vs direct-concatenation SHA256::hash256 oracle

// ============================================================================
// Forward declarations -- adversarial / fuzz tests
// ============================================================================
int test_audit_fuzz_run();
int test_fuzz_parsers_run();
int test_fuzz_address_bip32_ffi_run();
int test_fuzz_musig2_frost_run();
int test_libfuzzer_unified_run();  // deterministic LibFuzzer harness regression suite
int test_mutation_kill_rate_run(); // mutation kill-rate tracker (advisory: needs Python)
int test_exploit_mutation_residue_run(); // mutation residue exploit vectors (wNAF OOB + divsteps mask)
int test_mutation_artifact_scan_run();   // source-file integrity scanner for mutation artifacts
int test_exploit_metal_field_reduce_run(); // Metal field_reduce_512 acc[8] truncation (issue #226)
int test_exploit_network_validation_bypass_run(); // Network selector validation bypass (address/WIF ABI)
int test_exploit_ecdsa_half_half_nonce_run();     // ePrint 2023/841 half-half nonce key recovery
int test_exploit_ecdsa_nonce_modular_bias_run();  // CVE-2024-31497 nonce modular reduction bias
int test_exploit_ecdsa_differential_fault_run();  // ePrint 2017/975 differential fault on RFC 6979
int test_exploit_eucleak_inversion_correctness_run(); // EUC-1..EUC-12 input-output equivalence on pathological scalars (no timing)
int test_exploit_eucleak_inversion_timing_run();      // Welch t-test on ct::scalar_inverse cycle counts (ePrint 2024/1380)
int test_exploit_ecdsa_cross_key_nonce_reuse_run(); // ePrint 2025/654 cross-key nonce reuse cascade
int test_exploit_schnorr_hash_order_run();          // ePrint 2025/1846 Fiat-Shamir hash order
int test_exploit_zvp_glv_dcp_multiscalar_run();     // ePrint 2025/076 ZVP-DCP on GLV multiscalar
int test_exploit_lattice_sieve_hnp_run();            // ePrint 2024/296 lattice sieve HNP sub-bit
int test_exploit_deterministic_sig_dfa_run();        // ePrint 2017/975 DFA on RFC 6979 det. sigs
int test_exploit_sign_type_confusion_kreuse_run();   // CVE-2024-49364/49365/2022-41340 type confusion k-reuse
int test_exploit_ros_concurrent_schnorr_run();       // ePrint 2020/945 ROS concurrent Schnorr
int test_exploit_cross_protocol_kreuse_run();         // Original: Cross-Protocol Key Reuse (CPK-1..5)
int test_exploit_tagged_hash_ext_run();               // Original: BIP-340 Tagged SHA-256 Length Extension (TAGEXT-1..5)
int test_exploit_wnaf_cache_ampl_run();               // Original: wNAF Window-18 Cache Amplification (WCACHE-1..5)
int test_exploit_musig2_fingerprint_collision_run();  // Original: MuSig2 KeyAgg Fingerprint Collision (FPC-1..6)
int test_exploit_blinding_recovery_hnp_run();         // Original: Context Blinding Recovery via HNP (BLIND-1..7)
int test_exploit_shim_noncefp_bypass_run();           // N6: Shim noncefp Callback Bypass (NONCEFP-1..5)
int test_exploit_encoding_memory_corruption_run();    // N7: Encoding Memory Corruption (ENCORR-1..6)
int test_exploit_batch_verify_malleability_run();     // N8: Batch Verify Malleability (BVM-1..6)
int test_exploit_thread_local_blinding_run();         // N9: Thread-Local Blinding State Race (TLB-1..4)
int test_exploit_hedged_return_value_run();           // N10: Hedged Sign Return-Value Silence (HEDGED-1..4)
int test_exploit_gpu_memory_safety_run();             // N11: GPU Kernel Memory Safety (GPU-1..5)
int test_exploit_rs_zero_check_run();                 // N12: ECDSA r,s Zero Check Gap (RZERO-1..5)
int test_exploit_bip352_address_collision_run();      // N13: BIP-352 Address Collision (SP-1..4)
int test_exploit_ltcsp_isolation_run();               // LTC-SP cross-chain isolation + roundtrip
int test_exploit_sp_scanner_parity_run();             // SilentPaymentScanner + scan_batch parity
int test_exploit_frost_weak_binding_run();            // ePrint 2026/075, 2025/1001 FROST weak binding
int test_exploit_blind_spa_cmov_leak_run();           // ePrint 2024/589, 2025/935 Blind SPA + cmov leak
int test_exploit_ectester_point_validation_run();     // ePrint 2025/1293 ECTester point validation
int test_exploit_ros_dimensional_erosion_run();       // ePrint 2025/306, 2025/1353 eROS + BZ blind sig
int test_exploit_ecdsa_batch_verify_rand_run();       // ePrint 2026/663 modified ECDSA batch verify
int test_exploit_bip324_aead_forgery_run();           // BIP-324 AEAD forgery boundary attacks
int test_exploit_frost_rogue_key_run();               // ePrint 2020/852 FROST rogue-key
int test_exploit_musig2_partial_forgery_run();        // ePrint 2020/1261 MuSig2 partial sig forgery
int test_exploit_adaptor_extraction_soundness_run();  // ePrint 2020/476 adaptor extraction soundness
int test_exploit_ecdh_twist_injection_run();          // ePrint 2015/1233 ECDH twist injection
int test_exploit_schnorr_batch_inflation_run();       // BIP-340 Schnorr batch inflation
int test_cryptol_specs_run();      // Cryptol formal spec property check (blocking: apt-get install cryptol)
int test_exploit_safegcd_divsteps_run();              // Bernstein-Yang SafeGCD divstep count + correctness
int test_exploit_ecdsa_pmn_wraparound_run();          // ECDSA PMN wraparound: r ∈ [n,p) constant + logic (2026-05-05)
int test_exploit_custom_nonce_injection_run();        // RFC 6979 nonce edge cases (null/zero/n/n-1)
int test_regression_ct_blinding_nonce_path_run();    // CT nonce path uses generator_mul_blinded (2026-05-12)
int test_regression_hmac_guard_fail_closed_run();    // RFC 6979 HMAC length guards zero out[32] before returning
int test_regression_metal_shader_closure_run();      // Metal shader include closure complete + copied
int test_regression_opencl_kernel_closure_run();     // OpenCL scan-only embed is self-contained (#415)
int test_regression_gpu_ct_signed_digit_recoding_run();  // GPU CT k*G / k*P: CPU-parity signed-digit recoding, no infinity seed / identity entry
int test_regression_gpu_ct_glv_split_mixed_add_run();     // OpenCL/Metal CT mixed add P + (-P) = flagged O; CT GLV split == CPU ct_glv_decompose
int test_regression_gpu_ct_signer_zero_key_run();         // every GPU CT signer (OpenCL/CUDA/Metal) rejects a zero private key
int test_regression_ecdsa_verify_rx_above_order_run();    // CPU (+ shim standalone) ECDSA verify / recover with x(R) in [n, p)
int test_regression_opencl_static_inline_link_run();   // GH-436: all .cl helpers use static inline (AMD link fix, no bare `inline` external-def hazard)
int test_regression_metal_buffer_binding_order_run(); // Metal dispatch order == kernel [[buffer(N)]] order
int test_regression_precompute_noop_reconfigure_run();// identical configure_fixed_base must not rebuild the table
int test_regression_fixed_base_cache_lifecycle_run(); // fixed-base cache: no CWD litter, cache_dir honoured on write
int test_regression_process_resource_release_run();  // release_process_resources() frees the retained tables + pool (#430)
int test_regression_tls_segment_alignment_run();      // PT_TLS p_align >= 64 (Android arm64 loadability)
int test_regression_ct_scalar_inverse_zero_run();   // SEC-001: CT scalar_inverse zero-branch removal (2026-05-21)
int test_regression_ct_ops_run();                   // SEC-002/007/008/010, CT-004/005: CT ops regressions (consolidated 2026-06-09 — was split across two byte-identical files)
int test_regression_bip324_privkey_lifetime_run();  // SEC-006: Bip324Session privkey_ lifetime documentation (2026-05-21)
int test_regression_ct_secret_is_zero_run();        // SIZ-1..4: adaptor CT nonce + taproot is_
int test_regression_segwit_hash160_decouple_run();             // SHD-1..3: P2WPKH hash160 decoupled from BIP-352 (no-LTO link)zero_ct fixes (2026-05-21)
int test_regression_rfc6979_ct_loop_run();          // RFC6979-CT: fixed 2-iteration CT nonce loop (2026-05-21)
int test_shim_recovery_and_noncefp_run();           // PASS3-001/002: recovery parse compat + noncefp callback (2026-05-21)
int test_regression_shim_security_v9_run();         // SHIM-NEW-012/015: serialize + seckey NULL arg callbacks (2026-05-22)
int test_regression_adaptor_blinded_nonce_run();    // SEC-NEW-001/002, P3-SHIM-STACK/BATCH-MEM: adaptor blinded nonce + BCH shim is_zero_ct + kStackMsgMax + shrink_to_fit (2026-05-23)
int test_regression_musig_noncegen_extra_input_run(); // SHIM-NONCEGEN-001: secp256k1_musig_nonce_gen ignores extra_input32 — behavioral freeze (2026-05-23)
int test_regression_dedup_refactors_2026_05_24_run(); // DEDUP-2026-05-24: bip39 decode helper + sp_scan_batch_impl + to_data_cast + ellswift retry-loop invariants (2026-05-24)
int test_regression_adaptor_ct_secret_extract_run(); // SEC-001/CT-001: adaptor extract uses ct::scalar_mul + erases s_inv (2026-05-23)
int test_regression_secret_scalar_residue_erase_run(); // FROST-SIGN-RESIDUE: frost_sign rho_ei/lambda_s_e + schnorr_keypair_create d_prime secure_erase (2026-06-10)
int test_regression_precompute_gcontext_race_run(); // PRECOMPUTE-GCONTEXT-UAF: shared_ptr snapshot of g_context prevents use-after-free vs concurrent configure_fixed_base (2026-06-10)
int test_soundness_adaptor_dleq_forgery_run(); // SOUNDNESS-PROBE: negative test — forged ECDSA-adaptor pre-sig with mismatched dlog MUST be rejected by the DLEQ binding (GHSA-c7q2 regression) (2026-06-11)
int test_metamorphic_adaptor_run(); // METAMORPHIC-PROBE: positive complement — adapt/extract algebraic relations (adapt-validity, extract inverts adapt to +/-t, r-invariant, witness correspondence) must hold across the transform (2026-06-11)
int test_soundness_snark_witness_attestation_run(); // SOUNDNESS-PROBE: ecdsa/schnorr_snark_witness.valid==1 MUST IMPLY canonical verify==OK across forged inputs (r>=p, tampered/malleable scalars) — GHSA-c7q2 shape on SNARK attestations (2026-06-11)
int test_regression_musig_keyagg_lifetime_run(); // UAF-REGRESSION (blind-zone #4): shim g_ka holds shared_ptr<KAEntry> + ka_get returns a snapshot, not raw it->second.get() — unlock-then-use UAF class (2026-06-11)
int test_regression_bip39_csprng_failclosed_run(); // ENTROPY-SOURCE (blind-zone #5): bip39.cpp uses canonical fail-closed detail::csprng_fill, not a local fail-open duplicate (2026-06-11)
int test_regression_audit_source_root_cwd_independence_run(); // issue #335 acceptance repair round 5: source-reading audit modules resolve in-tree source identically from repo root and an unrelated CWD, and hard-fail (never silently 0-check PASS or advisory-skip) when resolution genuinely fails (SECP256K1_HAS_WALLET must be enabled — this module's [3] probe calls test_regression_bip39_csprng_failclosed_run)
int test_regression_batch_dos_cap_run(); // RESOURCE-EXHAUSTION (blind-zone #15): batch sign ABI rejects count>kMaxBatchN (1<<20) before allocation — DoS ceiling (2026-06-11)
int test_regression_abi_invalid_reject_run(); // VALID/INVALID coverage: live ABI reject branches (seckey_negate >=n, shamir/MSM scalar>=n + off-curve) that the blocking suite never exercised — wrong-accept trap (2026-06-11)
int test_regression_table_build_invariants_run(); // odd-multiple table: window-constant agreement + shared-Z contract
int test_regression_bch_schnorr_spec_run(); // BCH 2019 Schnorr: Jacobi(R.y) + RFC6979 "Schnorr+SHA256  " tag
int test_exploit_bch_schnorr_batch_forgery_run(); // BCH 2019 Schnorr batch verify: cancellation pair, bad entry at every position, range/-R twin, weight randomness (issue #466)
int test_bch_schnorr_differential_run(); // BCH 2019 Schnorr: engine/shim/ABI verifiers == pre-delegation shim verifier; batch == AND of singles (issue #466)
int test_external_anchor_kat_run(); // EXTERNAL-ANCHOR KAT: ufsecp_sha512 vs NIST FIPS 180-4 + ufsecp_taproot_output_key vs official BIP-341 vectors — defeats common-mode self-anchoring (2026-06-11)
int test_regression_ecdh_xy64_erase_run();           // SEC-002: shim_ecdh xy64 erased after hashfp call (2026-05-23)
int test_regression_ecdh_off_curve_run();            // SEC-005: ecdh_compute* reject off-curve and infinity pubkeys (2026-05-27)
int test_regression_musig_xonly_zero_tweak_run();    // SHIM-001: xonly_tweak_add accepts zero tweak (2026-05-23)
int test_regression_shim_tweak_recover_null_cb_run(); // TRNC-1..4: NULL non-ctx arg fires illegal_callback in xonly_tweak_add, tweak_add_check, keypair_xonly_tweak_add, recoverable_sig_convert (2026-05-28)
int test_regression_gpu_beta_constants_run();      // Metal + OpenCL CT GLV beta constant mismatch fix — canonical β verified (2026-07-08)
int test_regression_opencl_generator_w4_run();     // OpenCL scalar_mul_generator_windowed_impl: table[16] hoisted from per-call local rebuild to single __constant GENERATOR_TABLE_W4[16] (storage-only, ~1056B->~32B private mem, RTX 5060 Ti measured) (2026-07-12)

// ============================================================================
// Forward declarations -- Wycheproof & batch-randomness (Track I3, I6-3)
// ============================================================================
int test_wycheproof_ecdsa_run();
int test_wycheproof_ecdh_run();
int test_batch_randomness_run();

// ============================================================================
// Forward declarations -- CT formal verification & independent reference linkage (I5)
// ============================================================================
int test_ct_verif_formal_run();
int test_fiat_crypto_linkage_run();

// ============================================================================
// Forward declarations -- deep audit modules
// ============================================================================
int audit_field_run();       // Section I.1: Field Fp correctness
int audit_scalar_run();      // Section I.2: Scalar Zn correctness
int audit_point_run();       // Section I.3: Point & signature correctness
int audit_ct_run();          // Section II:  CT & side-channel deep audit
int audit_integration_run(); // Section VI:  Integration & cross-protocol
int audit_security_run();    // Section V:   Security hardening
int audit_perf_run();        // Section IV:  Performance validation

// ============================================================================
// Forward declarations -- field representation tests
// ============================================================================
#ifdef __SIZEOF_INT128__
int test_field_52_main();   // 5x52 lazy-reduction (requires __uint128_t)
#endif
int test_field_26_main();   // 10x26 lazy-reduction

// ============================================================================
// Forward declarations -- diagnostics
// ============================================================================
int diag_scalar_mul_run();

// ============================================================================
// Forward declarations -- ZK proof layer
// ============================================================================
int audit_zk_run();

// ============================================================================
// Forward declarations -- Specification oracle & invariant monitor
// ============================================================================
int test_secp256k1_spec_run();    // SEC2 v2.0 curve constant oracle
int audit_invariants_run();       // Post-operation on-curve invariant checker
int test_c_abi_negative_run();    // C ABI null/bad-input contract tests
int test_c_abi_thread_stress_run(); // C ABI thread stress using one ctx per thread

// ============================================================================
// Forward declarations -- Security audit modules (new)
// ============================================================================
int audit_secure_erase_run();       // Secure memory erasure verification
int audit_ct_namespace_run();       // CT namespace discipline (source-level)
int test_kat_all_operations_run();  // KAT for ops not in standard vector suite
int test_nonce_uniqueness_run();    // RFC 6979 nonce determinism + uniqueness
int test_parse_strictness_run();    // Public parse path strictness audit

// ============================================================================
// Forward declarations -- Ethereum (conditional)
// ============================================================================
#ifdef SECP256K1_BUILD_ETHEREUM
int test_ethereum_run();
#endif

// ============================================================================
// Forward declarations -- Exploit PoC tests
// ============================================================================
int test_exploit_adaptor_extended_run();
int test_exploit_adaptor_parity_run();
int test_exploit_address_encoding_run();
int test_exploit_address_generation_run();
int test_exploit_bech32_underflow_run();
int test_exploit_aead_integrity_run();
int test_exploit_backend_divergence_run();
int test_exploit_batch_schnorr_run();
int test_exploit_batch_schnorr_forge_run();
int test_exploit_batch_soundness_run();
int test_exploit_batch_weight_seed_binding_run();
int test_regression_single_affine_materialisation_run();
int test_regression_scalar_decomposition_and_comb_run();
int test_regression_pippenger_window_bands_run();
int test_regression_inplace_point_ops_run();
int test_regression_scalar_reduce_and_safegcd_divstep_run();
int test_exploit_batch_verify_correctness_run();
int test_exploit_batch_verify_poison_run();
int test_exploit_bip143_sighash_run();
int test_exploit_bip144_serialization_run();
int test_exploit_bip324_counter_desync_run();
int test_exploit_bip324_session_run();
int test_exploit_bip324_transcript_splice_run();
int test_exploit_bip32_ckd_hardened_run();
int test_exploit_bip32_depth_run();
int test_exploit_bip32_derivation_run();
int test_exploit_bip32_parent_fingerprint_confusion_run();
int test_exploit_bip32_path_overflow_run();
int test_exploit_bip39_entropy_run();
int test_exploit_bip39_mnemonic_run();
int test_exploit_bip39_nfkd_run();
int test_exploit_bitcoin_message_signing_run();
int test_exploit_chacha20_kat_run();
int test_exploit_kat_corpus_run();
int test_exploit_primitive_kat_run();
int test_exploit_chacha20_nonce_reuse_run();
int test_exploit_chacha20_poly1305_run();
int test_exploit_coin_hd_derivation_run();
int test_exploit_ct_fast_equivalence_run();
int test_exploit_ct_recov_run();
int test_exploit_ct_systematic_run();
int test_exploit_ctx_clone_run();
int test_exploit_ctx_lifecycle_hostile_run();
int test_exploit_der_parsing_differential_run();
int test_exploit_ecdh_run();
int test_exploit_ecdh_degenerate_run();
int test_exploit_ecdh_variants_run();
int test_exploit_ecdsa_der_confusion_run();
int test_exploit_ecdsa_edge_cases_run();
int test_exploit_ecdsa_malleability_run();
int test_exploit_batch_verify_low_s_run();  // batch low-S regression (2026-04-27)
int test_exploit_binding_retval_run();       // ABI return-value coverage (2026-04-27)
int test_exploit_ecdsa_recovery_run();
int test_exploit_ecdsa_rfc6979_kat_run();
int test_exploit_ecies_auth_run();
int test_exploit_ecies_encryption_run();
int test_exploit_ecies_envelope_confusion_run();
int test_exploit_ecies_roundtrip_run();
int test_exploit_ecrecover_confusion_run();
int test_exploit_ellswift_run();
int test_exploit_ellswift_ecdh_run();
int test_exploit_ethereum_differential_run();
int test_exploit_eth_signing_run();
int test_exploit_field_arithmetic_run();
int test_exploit_field_boundary_exhaustive_run();
int test_exploit_frost_binding_factor_mismatch_run();
int test_exploit_frost_byzantine_run();
int test_exploit_frost_commitment_reuse_run();
int test_exploit_frost_dkg_run();
int test_exploit_frost_index_run();
int test_exploit_frost_lagrange_duplicate_run();
int test_exploit_frost_participant_zero_run();
int test_exploit_frost_signing_run();
int test_exploit_frost_threshold_degenerate_run();
int test_exploit_glv_endomorphism_run();
int test_exploit_glv_kat_run();
int test_exploit_gpu_cpu_divergence_run();
int test_exploit_gpu_noncanonical_point_encoding_run();
int test_exploit_gpu_host_api_shape_run();
int test_exploit_hash256_var_bounds_run(); // hash256_var hostile-input / bounds contract (ctx-null, n=0, oversize n/stride, per-row length)
int test_exploit_hedged_nonce_bias_run();
int test_exploit_hkdf_kat_run();
int test_infinity_edge_cases_run();
int test_exploit_invalid_curve_twist_run();
int test_exploit_keccak256_kat_run();
int test_exploit_merkle_pair_bounds_run(); // merkle_pair_hash hostile-input / bounds contract (ctx-null, n=0, oversize n, NULL left32/right32/out32)
int test_exploit_sighash_descriptor_malformed_run(); // sighash_descriptor_hash hostile-input / malformed-descriptor contract (ctx-null, count=0, oversize count, malformed grammar, var_len>stride, preimage>4MiB)
int test_exploit_multiscalar_run();
int test_exploit_musig2_run();
int test_exploit_musig2_key_agg_run();
int test_exploit_musig2_nonce_reuse_run();
int test_exploit_musig2_ordering_run();
int test_exploit_musig2_transcript_fork_run();
int test_exploit_pedersen_adversarial_run();
int test_exploit_pedersen_homomorphism_run();
int test_exploit_pedersen_switch_misuse_run();
int test_exploit_pippenger_msm_run();
int test_exploit_point_group_law_run();
int test_exploit_point_serialization_run();
int test_exploit_private_key_run();
int test_exploit_recovery_extended_run();
int test_exploit_ripemd160_kat_run();
int test_exploit_scalar_group_order_run();
int test_exploit_scalar_invariants_run();
int test_exploit_scalar_systematic_run();
int test_exploit_schnorr_bip340_kat_run();
int test_exploit_schnorr_edge_cases_run();
int test_exploit_schnorr_forgery_vectors_run();
int test_exploit_schnorr_xonly_parity_confusion_run();
int test_exploit_seckey_arith_run();
int test_exploit_seckey_tweak_cancel_run();
int test_exploit_segwit_encoding_run();
int test_exploit_selftest_api_run();
int test_exploit_sha256_kat_run();
int test_exploit_sha512_kat_run();
int test_exploit_sha_kat_run();
int test_exploit_silent_payment_confusion_run();
int test_exploit_taproot_merkle_path_alias_run();
int test_exploit_taproot_scripts_run();
int test_exploit_taproot_tweak_run();
int test_exploit_wallet_api_run();
int test_exploit_wallet_cross_domain_replay_run();
int test_exploit_zk_adversarial_run();
int test_exploit_zk_proofs_run();
int test_exploit_fe_set_b32_limit_uninit_run();
int test_exploit_zk_new_schemes_run();
int test_exploit_foreign_field_plonk_run();

// ============================================================================
// Forward declarations -- Feature Exploit PoC tests (P2SH, BIP-85, BIP-340 var,
//                          BIP-322, BIP-158 GCS, PSBT, Descriptors)
// ============================================================================
int test_exploit_p2sh_address_confusion_run();
int test_exploit_bip85_path_collision_run();
int test_exploit_schnorr_msg_length_confusion_run();
int test_exploit_bip322_type_confusion_run();
int test_exploit_gcs_false_positive_run();
int test_exploit_psbt_input_confusion_run();
int test_exploit_descriptor_injection_run();
int test_exploit_pubkey_arith_run();
int test_exploit_batch_sign_run();
int test_exploit_ecdsa_nonce_reuse_run();
int test_exploit_cross_scheme_pubkey_run();
int test_exploit_wif_security_run();
int test_exploit_buffer_type_confusion_run();
int test_exploit_differential_libsecp_run();
int test_exploit_differential_openssl_run();
int test_exploit_bip352_scan_dos_run();
int test_exploit_taproot_commitment_adversarial_run();
int test_exploit_bip352_parity_confusion_run();
int test_exploit_bip352_batch_correctness_run();
int test_exploit_rfc6979_truncation_bias_run();
int test_exploit_binding_adversarial_api_run();
int test_exploit_quantum_exposure_run();
int test_exploit_ecies_ephemeral_reuse_run();
int test_exploit_address_prefix_collision_run();
int test_exploit_binding_invalid_curve_run();
int test_exploit_frost_ct_nonce_run();
int test_exploit_frost_participant_set_malleability_run();
int test_exploit_musig2_parallel_session_cross_run();
int test_exploit_ecdh_zvp_glv_static_run();
int test_exploit_frost_adaptive_corruption_run();
int test_exploit_ecdsa_fault_injection_run();
int test_exploit_cache_sidechannel_amplification_run();
int test_exploit_ladderleak_subbit_nonce_run();
int test_exploit_minerva_noisy_hnp_run();
int test_exploit_hertzbleed_dvfs_timing_run();
int test_exploit_biased_nonce_chain_scan_run();
int test_exploit_kr_ecdsa_buff_binding_run();
int test_exploit_jni_retval_ignored_run();     // JNI return-value ignored (RVI-1..8) — 2026-04-23
int test_exploit_dark_skippy_exfil_run();      // Dark Skippy nonce exfiltration (DS-1..8) — ePrint 2024/1225
int test_exploit_fiat_shamir_frozen_heart_run(); // Frozen Heart ZK Fiat-Shamir incomplete binding (FH-1..10) — ePrint 2022/411
int test_exploit_hertzbleed_scalar_blind_run(); // Hertzbleed scalar blinding Hamming-weight defence (SB-1..9) — ePrint 2022/823
int test_exploit_thread_unsafe_lazy_init_run(); // Thread-safe gen_fb_table init: std::once_flag regression (TIR-1..5) — 2026-04-27
int test_regression_z_fe_nonzero_run();         // z_fe_nonzero | vs & correctness regression (ZFN-1..6) — 2026-04-27
int test_regression_cuda_pool_cap_run();         // CUDA pool minimum-capacity rounding regression (CAP-1..4) — 2026-04-27
int test_regression_musig2_verify_run();        // musig2_partial_verify OOB + infinity-nonce regression (MVV-1..6) — 2026-04-23
int test_regression_bip324_session_run();       // Bip324Session sk-leak + destructor secure-erase regression (BPS-1..8) — 2026-04-23
int test_regression_exception_erase_run();      // Exception-path sk/ek/entropy leakage in C ABI layer (EPE-RAII + EPE-1..12) — 2026-04-23
int test_exploit_recoverable_sign_ct_run();     // C ABI recovery signing CT path (RCTX-1..8) — C-1 fix — 2026-04-27
int test_exploit_pippenger_batch_regression_run(); // Pippenger batch verify regression guard (PIPBATCH-1..8) — M-6 — 2026-04-27
int test_exploit_eth_signing_ct_run();          // Ethereum signing CT path (ETHCT-1..8) — B-01 fix — 2026-04-27
int test_exploit_wallet_sign_ct_run();          // Wallet sign_hash CT path (WALCT-1..8) — B-02 fix — 2026-04-27
int test_exploit_monolith_split_run();          // Monolith split integrity (MONO-1..12) — B-04 fix — 2026-04-27
int test_exploit_gpu_secret_erase_run();        // GPU secret erase + batch sign partial (B08-1..4, B09-1..5) — B-08/B-09 — 2026-04-27
int test_exploit_libsecp_eckey_api_run();       // libsecp256k1 EC key API compat (ECKEY-1..17) — L-01 — 2026-04-27
int test_exploit_bitcoin_core_rgrinding_run();  // Bitcoin Core R-grinding nonce pattern (RGRIND-1..8) — BC-01 — 2026-04-27
int test_exploit_pubkey_cmp_run();              // Pubkey comparison ordering (GAP-3) — upstream run_pubkey_comparison — 2026-04-28
int test_exploit_pubkey_sort_run();             // Pubkey sort + MuSig2 ordering (GAP-4) — upstream run_pubkey_sort — 2026-04-28
int test_exploit_alloc_bounds_run();            // Allocation boundary batch verify (GAP-1) — upstream run_scratch_tests — 2026-04-28
int test_exploit_hsort_run();                   // Heap sort / batch ordering (GAP-2) — upstream run_hsort_tests — 2026-04-28
int test_exploit_wnaf_run();                    // wNAF window decomposition boundaries (GAP-5) — upstream run_wnaf_tests — 2026-04-28
int test_exploit_int128_run();                  // 128-bit arithmetic field boundaries (GAP-7) — upstream run_int128_tests — 2026-04-28
int test_exploit_scratch_run();                 // Scratch allocator risk surface — upstream run_scratch_tests — 2026-04-28
int test_exploit_xoshiro_run();                 // xoshiro256** PRNG / context randomization — upstream run_xoshiro256pp_tests — 2026-04-28

// ============================================================================
// Forward declarations -- orphan PoCs previously built as CTest targets but
// not registered in unified_audit_runner. Wired in 2026-04-17 to close the
// Conversion Standard gap (docs/EXPLOIT_BACKLOG.md).
// ============================================================================
int test_exploit_bip32_child_key_attack_run();
int test_exploit_boundary_sentinels_run();
int test_exploit_buff_kr_ecdsa_run();
int test_exploit_ecdsa_affine_nonce_relation_run();
int test_exploit_ecdsa_r_overflow_run();
int test_exploit_ecdsa_sign_sentinels_run();
int test_exploit_ellswift_bad_scalar_ecdh_run();
int test_exploit_ellswift_xdh_overflow_run();
int test_exploit_frost_identifiable_abort_run();
int test_exploit_hash_algo_sig_isolation_run();
int test_exploit_minerva_cve_2024_23342_run();
int test_exploit_musig2_byzantine_multiparty_run();
int test_exploit_rfc6979_minerva_amplified_run();
int test_exploit_scalar_mul_run();
int test_exploit_schnorr_nonce_reuse_run();
int test_exploit_eip712_kat_run();

// ============================================================================
// Forward declarations -- BUG-001..008 fixes (2026-04-28 full audit)
// ============================================================================
int test_exploit_bug001_addr_overflow_run();  // BUG-001/007: addr off-by-one + p2sh null
int test_exploit_bug002_recovery_ct_run();    // BUG-002: recovery.cpp CT recid overflow
int test_exploit_bug003_normalize_ct_run();   // BUG-003/008: ECDSASignature::normalize() CT
int test_exploit_bug004_batch_failclosed_run(); // BUG-004: schnorr batch sign fail-closed (BFC-1..9)
int test_exploit_shim_der_bip66_run();        // HIGH-2/3: shim DER parser BIP-66 (DER66-1..8)
int test_exploit_shim_musig_secnonce_run();   // CRIT-1: shim MuSig2 secnonce reuse (MSN-1..6)
int test_exploit_shim_musig_ka_cap_run();     // RED-TEAM-009: ka_put DoS-cap fail-closed
int test_exploit_shim_recovery_null_arg_run(); // SHIM-005: NULL arg fail-closed (a3f56ae)

// ============================================================================
// Forward declarations -- 2026-05-01 Red Team Audit Fixes
// ============================================================================
int test_exploit_musig_unknown_signer_run();
int test_exploit_context_flag_bypass_run();
int test_exploit_metal_schnorr_aux_rand_run();
int test_exploit_metal_batch_failclosed_run();
int test_exploit_gpu_bip352_key_erase_run();
int test_exploit_metal_ecdh_key_erase_run();
int test_exploit_shim_pubkey_ct_run();   // P-01/02/03: shim pubkey CT generator mul (SPC-1..10)
int test_exploit_opencl_runner_key_erase_run();  // Q-01/02/03: OpenCL audit runner key erase (OCR-1..8)
int test_exploit_ecdsa_fast_path_isolation_run();  // FPI-1..10: ecdsa fast path not used in production

// ============================================================================
// Forward declarations -- ABI/CT/memory-safety regression guards
// ============================================================================
int test_exploit_abi_recoverable_schnorr_ct_regression_run(); // ABI recid+recov+schnorr_verified CT regressions
int test_exploit_frost_ocl_shim_bip32_ct_regression_run();   // FROST+OCL+shim+BIP32 CT regression guards
int test_exploit_musig2_nonce_erasure_le32_ecdh_run();        // secnonce/nonce erasure + LE32 + ECDH Y-parity

// ============================================================================
// Forward declarations -- 2026-05-02 Bitcoin Core PR security audit fixes
// ============================================================================
int test_regression_schnorr_ct_arithmetic_run();  // HIGH-03+HIGH-06: schnorr_sign CT arithmetic + r==0 check
int test_regression_musig2_zero_psig_run();       // CRIT-03: musig2 zero partial-sig → UFSECP_ERR_INTERNAL

// ============================================================================
// Forward declarations -- 2026-05-11 shim regression tests (SHIM-001/002/003 + DER r=0)
// ============================================================================
int test_shim_der_zero_r_run();   // DER parse r=0 rejection (shim vs libsecp divergence)
int test_shim_null_ctx_run();     // NULL context illegal-callback enforcement (SHIM-001/002/003)

// ============================================================================
// Forward declarations -- 2026-05-12 SEC-007 shim high-S verify diagnostic
// ============================================================================
int test_regression_shim_high_s_verify_run();

// ============================================================================
// Forward declarations -- 2026-05-12 PERF-001/005 shim hot-path correctness
// ============================================================================
int test_regression_shim_perf_correctness_run(); // PERF-001: recovery fast path, PERF-005: schnorr verify raw ptr
int test_regression_ecdsa_batch_curve_check_run(); // CA-001: curve membership check in large-batch ECDSA verify path
int test_regression_fe52_var_paths_run();          // PERF-VAR: fe52 mul_var/square_var must use var-time path (not CT fallback)

// ============================================================================
// Forward declarations -- 2026-05-21 SEC-005/SEC-009 MuSig2 infinity nonce fix
// ============================================================================
int test_regression_musig2_infinity_nonce_run(); // SEC-005/SEC-009: musig2_start_sign_session infinity rejection

// ============================================================================
// Forward declarations -- 2026-05-21 CT ops regression (SEC-002, SEC-007, SEC-008, SEC-010, CT-004, CT-005)
// ============================================================================
int test_regression_ct_ops_run(); // CT correctness: FROST lagrange CT, batch_weight nonzero, adaptor sentinel, BIP-32 strict, MuSig2 nonce blinded, ecdsa_sign_verified direct

// ============================================================================
// Forward declarations -- 2026-05-12 SEC-001 MuSig2 ABI signer-index fix
// ============================================================================
int test_regression_musig2_abi_signer_index_run(); // SEC-001: partial_sign_v2 validates privkey<->signer_index
int test_regression_musig2_v1_partial_sign_deprecated_run(); // v9 RT-001 / TASK-001: v1 partial_sign hard-fails with UFSECP_ERR_DEPRECATED_API
int test_regression_secret_stack_residue_v9_run(); // v9 RT-006/-007/-014/-015 / TASK-022: schnorr raw-key erase + BIP32 is_zero_ct + FROST SHA erase + adaptor degen-r erase
int test_regression_shim_seckey_erase_run(); // 2026-05-28 CT-01/SHIM-01/02 + CT-02 + RT-02: shim ecdsa/ellswift secret-key erase + bip32 il_scalar erase + strict-DER exact-SEQUENCE

// ============================================================================
// Forward declarations -- 2026-05-12 SEC-002/004/006/010 security fixes
// ============================================================================
int test_regression_opencl_bip352_scan_key_boundary_run(); // SEC-002
int test_regression_hash_three_block_bounds_run();          // SEC-004
int test_regression_frost_threshold_zero_run();             // SEC-010
int test_regression_schnorr_r_zero_ct_run();                // SEC-006 // SEC-007: high-S sig acceptance divergence diagnostic

// ============================================================================
// Forward declarations -- 2026-05-06 performance review fixes
// ============================================================================
int test_regression_pippenger_stale_used_run();  // BUG-01: Pippenger used[] stale across windows
int test_regression_schnorr_batch_short_weights_run();  // Schnorr batch: 128-bit BIP-340 weights stay sound
int test_regression_negate_inplace_generator_flag_run();  // B1: negate_inplace must clear is_generator_
int test_regression_recover_rplus_n_overflow_run();  // bbhunt-001: ECDSA recover must reject r >= p-n in recid&2
int test_regression_ct_glv_make_v_branchless_run();  // CT-CRYPTO-001: branchless make_v in ct::scalar_mul
int test_exploit_frost_secret_share_ct_run();    // SEC-01: FROST DKG non-CT generator mul on secret share
int test_regression_comb_gen_lockfree_run();     // CRIT-01: comb_gen_mul lock-free thread safety
// GPU RAII test requires GPU symbols; stub returns advisory-skip when GPU not built.
#if defined(SECP256K1_BUILD_GPU_AUDIT)
int test_regression_gpu_key_erase_raii_run();
#else
static inline int test_regression_gpu_key_erase_raii_run() { return 77; }
#endif

// FE52-compute verify differential — pairs commit 875d5bee (SECP256K1_FE52_COMPUTE).
int test_fe52_compute_verify_run();
int test_regression_bip352_ct_varbase_run();      // CRIT-02: BIP-352 CT variable-base scalar mul
// issue #335 acceptance repair (2026-07): GPU BIP-352 multi-spend-key scan
// wiring + adversarial PoCs. Same GPU-ABI-availability shape as CRIT-02
// above (ufsecp_gpu_* C ABI symbols are always linked; GPU hardware absence
// is handled by an internal runtime advisory-skip inside each _run(), not by
// a compile-time stub) -- each file also has always-run CPU-only/static
// checks, so these are registered advisory=false, matching the existing
// test_exploit_gpu_bip352_key_erase precedent.
int test_gpu_bip352_scan_run();                                    // SW-BIP352-*: GPU BIP-352 scan + multi-spend-key coverage
int test_exploit_gpu_bip352_scalar_limb_order_run();                // P0-CUDA-BIP352-CT-SCALAR-MUL-LIMB-REVERSAL (LO-1..N, IM-1..2)
int test_exploit_gpu_bip352_multispend_failclosed_run();            // issue #335 repair: ABI overlap + OpenCL/CUDA fail-closed hazards (FC-1..11)
// issue #335 acceptance repair, round 3 (Codex's 2nd rejection, OpenCL
// track): see benchmarks/github_issue_335/opencl_round3_evidence/README.md
// for the full evidence bundle. These 3 files were written by the OpenCL
// Phase-1 agent but never wired into ALL_MODULES[] until this pass.
int test_regression_opencl_bip352_faultinject_symbols_absent_run(); // SAS-1..3: fault-injection hooks absent from release symbol table (nm/nm -D on running binary)
int test_exploit_opencl_bip352_control_call_failclosed_run();       // per-site E2E fail-closed proof for all 18 OpenCL control-call sites (complements exploit_gpu_bip352_multispend_failclosed's single-site E2E case)
int test_regression_opencl_kernel_resolver_unrelated_cwd_run();     // RCU-1..8: systemic OpenCL kernel-resolver fix (5 loaders), unrelated-CWD + installed-layout + genuine relocated-install (round 10)
int test_regression_signing_ct_scalar_correctness_run(); // CT gen-mul, inv, cswap, Pippenger, BatchVerify
int test_regression_ct_fast_scalar_v01_run();            // V-01: fast::Scalar operator* timing guard (advisory)
int test_regression_schnorr_abi_edge_cases_run();        // TQ-005: Schnorr r==0/r>=p/s==0/s>=n ABI rejection
int test_regression_ct_mixed_add_magnitude_run();        // CA-mixed-add: point_add_mixed_complete magnitude contract
int test_regression_ct_sanitizer_detection_run();        // 2026-05-14: Clang TSan/MSan/ASan macro detection in ct_field.cpp
int test_regression_field_reduce_carry_run();            // 2026-05-14: FE64 reduce() carry propagation result[2..4]
int test_regression_field_26_exact_limb_run();           // 2026-09-08: FE26 exact-limb KATs (Python truth) — fe26 equivalent of the reduce-carry guard
int test_regression_mul128_portability_run();            // 2026-06-16: 64x64->128 multiply path equivalence (Windows-ARM64 clang-cl port)
int test_regression_shim_static_ctx_run();              // ecf47967: g_static_ctx PERF-005 field alignment fix
int test_regression_ellswift_ct_path_run();              // CT-001: ellswift_create CT path + XDH round-trip
int test_regression_musig2_nonce_strict_run();           // CT-006: MuSig2 k1/k2 strict nonce parsing
int test_regression_bip32_private_key_strict_run();      // RT-011: BIP-32 private_key()/public_key() strict parse
int test_regression_shim_pubkey_sort_run();              // SHIM-012: pubkey_sort no-crash + correct order
int test_regression_shim_per_context_blinding_run();     // SHIM-001: per-context blinding semantics
int test_regression_musig2_session_token_run();          // SHIM-010: MuSig2 token-keyed map
int test_regression_musig2_signer_index_validation_run(); // SEC-007: signer_index cross-check (Rule 13)
int test_regression_adaptor_binding_domain_run();         // SEC-010: adaptor binding BIP-340 domain separation (ADB-1..6)
int test_regression_shim_security_v7_run();               // 2026-05-13 v7: T-01/T-07/T-08/T-10 shim security regression
int test_regression_adaptor_degenerate_v7_run();          // 2026-05-13 v7: T-09 adaptor degenerate output guard
// 2026-05-13 v8 security fixes (P1-SEC-NEW-001, RED-TEAM-008, P2-SEC-NEW-002)
int test_regression_shim_security_v8_run();               // advisory=true: shim must be linked
// 2026-05-24 TASK-008: preallocated context API
int test_regression_shim_preallocated_ctx_run();          // advisory=true: shim must be linked
// 2026-05-24 SHIM-P3-006: R-grinding functional coverage (not byte-identical)
int test_regression_shim_rgrind_functional_run();         // advisory=true: shim must be linked
// 2026-05-26 SHIM-NEW-004: NULL ctx rejected by 4 MuSig shim functions
int test_regression_shim_musig_null_ctx_run();            // advisory=true: shim must be linked

// ============================================================================
// Forward declarations -- 2026-05-21 P1 security fixes (SEC-001, SEC-002, SEC-003)
// ============================================================================
int test_exploit_frost_absent_signer_id_run();       // P1-SEC-001: frost_sign absent signer ID
int test_regression_schnorr_sign_e_hash_erased_run(); // P1-SEC-002: schnorr_sign e_hash+e erasure
int test_exploit_musig2_infinity_pubnonce_run();      // P1-SEC-003: pubnonce_parse infinity rejection

// ============================================================================
// Forward declarations -- 2026-05-21 varlen sign_custom CT fixes (review v8)
// ============================================================================
int test_regression_schnorr_varlen_ct_fixes_run();   // VCS-1..6: varlen sign_custom CT: blinding, is_zero_ct, full erasure

// ============================================================================
// Forward declarations -- 2026-05-21 P2 CT/shim fixes
// ============================================================================
int test_regression_p2_ct_shim_fixes_run();              // CT-001/002/003 + SHIM-002/003/004
int test_regression_musig2_nonce_gen_seckey_run();        // P2-SEC-002/003: musig nonce_gen seckey
int test_regression_shim_ndata_rgrind_run();             // SHIM-010: ndata hedged nonce R-grind
int test_regression_ecdsa_batch_verify_mt_run();         // MT-BATCH: ecdsa_batch_verify_mt == serial (first-class engine parallelism)

// ============================================================================
// Forward declarations -- 2026-05-21 shim security edge cases
// ============================================================================
int test_shim_security_edge_cases_run(); // SHIM-003/004/006/008, SEC-003, PERF-003

// ============================================================================
// Forward declarations -- 2026-05-21 P2-SEC-002: batch verify CSPRNG seeding
// ============================================================================
int test_regression_batch_csprng_seed_run();   // P2-SEC-002: CSPRNG-seeded batch verify weights
int test_regression_batch_gterm_vt_run();      // PERF-008: g_coeff*G generator term uses VT path

// ============================================================================
// Forward declarations -- 2026-05-21 P2-CT-RT-004: adaptor nonce CT fix
// ============================================================================
int test_regression_adaptor_ct_nonce_run();    // P2-CT-RT-004: adaptor_nonce fixed 2-iter CT

// ============================================================================
// Forward declarations -- 2026-05-21 P2-CT-001/002/003/007: nonce candidate erase
// ============================================================================
int test_regression_nonce_candidate_erase_run(); // P2-CT-001/002/003/007: cand1+cand2 erased after ct::scalar_select

// ============================================================================
// Forward declarations -- 2026-05-21 SHIM-A01/A02/A03/A07/A08: null callback
// ============================================================================
int test_regression_shim_null_callback_run(); // SHIM-A01..A08: illegal_callback on NULL args
int test_regression_shim_null_arg_cb_run();   // SHIM-NEW-001/002/003: NULL non-ctx args fire illegal_callback
int test_regression_shim_xonly_parse_run();   // PASS4-003: xonly_parse via schnorr_xonly_pubkey_parse

// ============================================================================
// Forward declarations -- 2026-05-21 P1-SEC-001: GPU extended ECDH CT fix
// ============================================================================
int test_regression_gpu_ecdh_extended_ct_run(); // GEC-1..7: correctness guard after VT→CT fix in extended kernels
int test_regression_metal_snark_readiness_run(); // #344: Metal SNARK methods guard runtime_ before dispatch
int test_regression_cuda_buffer_raii_run(); // #345: CUDA_TRY early returns retain no device allocations
int test_regression_metal_batch_sentinel_run(); // #347: dispatch failure is not a signature verdict
int test_regression_opencl_collect_dispatch_run(); // #346: padded collect dispatch + checked queue sync
int test_regression_p2sh_context_abi_run(); // #348: additive P2SH context diagnostics ABI
int test_regression_fe52_magnitude_model_run(); // #396: FE52 magnitude model pinned against the live formulas

// === CI contract regressions (source-coupled, no library dependency) ===
// Both read a workflow file out of the checked-out tree and assert the
// invariants that keep a mandatory job honest. They were on disk with a
// _run() entry point but no ALL_MODULES row, which check_exploit_wiring.py
// reports as unwired -- the exact drift that gate exists to catch.
int test_shim_security_gate_policy_run();        // gate.yml shim-security step: report policy + executable scenarios
int test_windows_cuda_workflow_contract_run();   // windows-cuda.yml: pinned toolkit, valid sub-packages, unmasked hook job
// ============================================================================
// Forward declarations -- 2026-05-22 SHIM-013: ecdsa_verify cache consistency
// ============================================================================
int test_regression_ecdsa_verify_cache_consistency_run(); // CVC-1..3: 1st-encounter strict parse + curve check

// ============================================================================
// Forward declarations -- 2026-05-25 T-08: s/r scalar erasure in ecdsa_sign + musig2_partial_sig_agg
// ============================================================================
int test_regression_s_scalar_erasure_run(); // SSR-1..3: r/s erase in ecdsa_sign; s erase in musig2_partial_sig_agg

// ============================================================================
// Forward declarations -- 2026-05-25 T-09/10: NULL-arg illegal_callback in shim extrakeys + ecdsa parse
// ============================================================================
int test_regression_shim_keypair_null_cb_run(); // NCA-1..9: keypair_create/sec/pub/xonly_pub + parse_compact/der

// ============================================================================
// Forward declarations -- 2026-05-25 T-11/12: memset→secure_erase + is_zero→is_zero_ct in shim_context.cpp
// ============================================================================
int test_regression_shim_context_erase_run(); // SCE-1..5: blind erase + is_zero_ct in ContextBlindingScope

// ============================================================================
// Forward declarations -- 2026-05-26 SHIM-P3-006: rfc6979_nonce_libsecp_compat
// ============================================================================
int test_regression_shim_rfc6979_compat_run(); // SHIM-P3-006: rfc6979_nonce_libsecp_compat determinism + signing correctness

// ============================================================================
// Forward declarations -- 2026-05-26 ILLCB-001/002, DER-STRICT, keypair_sec BIP-340 normalization
// ============================================================================
int test_regression_shim_divergence_fixes_run(); // SDF-1..6: pubkey_parse NULL callbacks, DER r=0, keypair BIP-340

// ============================================================================
// Forward declarations -- 2026-05-28 SEC-002/003/004/005 degenerate input guards
// ============================================================================
int test_regression_frost_musig2_degenerate_run(); // FMD-1..4: FROST infinity group key + MuSig2 e=0 guard

// ============================================================================
// Forward declarations -- lane-parallel verify differential (RM-2026-00009)
// ============================================================================
int test_lanes_verify_differential_run(); // ecdsa/schnorr_verify_lanes == scalar verifiers, every lane backend
int test_lanes_field_differential_run();  // lane field ops == FieldElement on every available backend + CPU-feature dispatch

// ============================================================================
// Report section IDs -- 10 audit categories
// ============================================================================
//   1. math_invariants   -- Mathematical Invariants (Fp, Zn, Group Laws)
//   2. ct_analysis       -- Constant-Time / Side-Channel Analysis
//   3. differential      -- Differential & Cross-Library Testing
//   4. standard_vectors  -- Standard Test Vectors (BIP-340, RFC-6979, BIP-32)
//   5. fuzzing           -- Fuzzing & Adversarial Attack Resilience
//   6. protocol_security -- Protocol Security (ECDSA, Schnorr, MuSig2, FROST)
//   7. memory_safety     -- ABI & Memory Safety (sanitizer, zeroization)
//   8. performance       -- Performance Validation & Regression
//   9. exploit_poc       -- Exploit PoC Security Probes
//  10. shim_regression   -- libsecp256k1 Shim Regression Guards
// ============================================================================

struct AuditModule {
    const char* id;           // short ID for JSON
    const char* name;         // human-readable name
    const char* section;      // one of 10 report sections
    int (*run)();             // returns 0=PASS, non-zero=FAIL
    bool advisory;            // if true, failure does not block audit verdict
};

// Section display names (Georgian + English)
struct SectionInfo {
    const char* id;
    const char* title_ka;     // Georgian
    const char* title_en;     // English
};

static const SectionInfo SECTIONS[] = {
    { "math_invariants",   "\xe1\x83\x9b\xe1\x83\x90\xe1\x83\x97\xe1\x83\x94\xe1\x83\x9b\xe1\x83\x90\xe1\x83\xa2\xe1\x83\x98\xe1\x83\x99\xe1\x83\xa3\xe1\x83\xa0\xe1\x83\x98 \xe1\x83\x98\xe1\x83\x9c\xe1\x83\x95\xe1\x83\x90\xe1\x83\xa0\xe1\x83\x98\xe1\x83\x90\xe1\x83\x9c\xe1\x83\xa2\xe1\x83\x94\xe1\x83\x91\xe1\x83\x98",
                           "Mathematical Invariants (Fp, Zn, Group Laws)" },
    { "ct_analysis",       "Constant-Time \xe1\x83\x90\xe1\x83\x9c\xe1\x83\x90\xe1\x83\x9a\xe1\x83\x98\xe1\x83\x96\xe1\x83\x98",
                           "Constant-Time & Side-Channel Analysis" },
    { "differential",      "\xe1\x83\x93\xe1\x83\x98\xe1\x83\xa4\xe1\x83\x94\xe1\x83\xa0\xe1\x83\x94\xe1\x83\x9c\xe1\x83\xaa\xe1\x83\x98\xe1\x83\x90\xe1\x83\x9a\xe1\x83\xa3\xe1\x83\xa0\xe1\x83\x98 \xe1\x83\xa2\xe1\x83\x94\xe1\x83\xa1\xe1\x83\xa2\xe1\x83\x98\xe1\x83\xa0\xe1\x83\x94\xe1\x83\x91\xe1\x83\x90",
                           "Differential & Cross-Library Testing" },
    { "standard_vectors",  "\xe1\x83\xa1\xe1\x83\xa2\xe1\x83\x90\xe1\x83\x9c\xe1\x83\x93\xe1\x83\x90\xe1\x83\xa0\xe1\x83\xa2\xe1\x83\xa3\xe1\x83\x9a\xe1\x83\x98 \xe1\x83\x95\xe1\x83\x94\xe1\x83\xa5\xe1\x83\xa2\xe1\x83\x9d\xe1\x83\xa0\xe1\x83\x94\xe1\x83\x91\xe1\x83\x98",
                           "Standard Test Vectors (BIP-340, RFC-6979, BIP-32)" },
    { "fuzzing",           "\xe1\x83\xa4\xe1\x83\x90\xe1\x83\x96\xe1\x83\x98\xe1\x83\x9c\xe1\x83\x92\xe1\x83\x98 & \xe1\x83\x90\xe1\x83\x93\xe1\x83\x95\xe1\x83\x94\xe1\x83\xa0\xe1\x83\xa1\xe1\x83\x90\xe1\x83\xa0\xe1\x83\x98",
                           "Fuzzing & Adversarial Attack Resilience" },
    { "protocol_security", "\xe1\x83\x9e\xe1\x83\xa0\xe1\x83\x9d\xe1\x83\xa2\xe1\x83\x9d\xe1\x83\x99\xe1\x83\x9d\xe1\x83\x9a\xe1\x83\x94\xe1\x83\x91\xe1\x83\x98\xe1\x83\xa1 \xe1\x83\xa3\xe1\x83\xa1\xe1\x83\x90\xe1\x83\xa4\xe1\x83\xa0\xe1\x83\x97\xe1\x83\xae\xe1\x83\x9d\xe1\x83\x94\xe1\x83\x91\xe1\x83\x90",
                           "Protocol Security (ECDSA, Schnorr, MuSig2, FROST)" },
    { "memory_safety",     "ABI & \xe1\x83\x9b\xe1\x83\x94\xe1\x83\xae\xe1\x83\xa1\xe1\x83\x98\xe1\x83\x94\xe1\x83\xa0\xe1\x83\x94\xe1\x83\x91\xe1\x83\x98\xe1\x83\xa1 \xe1\x83\xa3\xe1\x83\xa1\xe1\x83\x90\xe1\x83\xa4\xe1\x83\xa0\xe1\x83\x97\xe1\x83\xae\xe1\x83\x9d\xe1\x83\x94\xe1\x83\x91\xe1\x83\x90",
                           "ABI & Memory Safety (zeroization, hardening)" },
    { "performance",       "\xe1\x83\x9e\xe1\x83\x94\xe1\x83\xa0\xe1\x83\xa4\xe1\x83\x9d\xe1\x83\xa0\xe1\x83\x9b\xe1\x83\x90\xe1\x83\x9c\xe1\x83\xa1\xe1\x83\x98\xe1\x83\xa1 \xe1\x83\x95\xe1\x83\x90\xe1\x83\x9a\xe1\x83\x98\xe1\x83\x93\xe1\x83\x90\xe1\x83\xaa\xe1\x83\x98\xe1\x83\x90",
                           "Performance Validation & Regression" },
    { "exploit_poc",       "\xe1\x83\x94\xe1\x83\xa5\xe1\x83\xa1\xe1\x83\x9e\xe1\x83\x9a\xe1\x83\x9d\xe1\x83\x98\xe1\x83\xa2 PoC \xe1\x83\xa2\xe1\x83\x94\xe1\x83\xa1\xe1\x83\xa2\xe1\x83\x94\xe1\x83\x91\xe1\x83\x98",
                           "Exploit PoC Security Probes" },
    { "shim_regression",   "Shim \xe1\x83\xa0\xe1\x83\x94\xe1\x83\x92\xe1\x83\xa0\xe1\x83\x94\xe1\x83\xa1\xe1\x83\x98\xe1\x83\x98\xe1\x83\xa1 \xe1\x83\x9d\xe1\x83\xae\xe1\x83\xa0\xe1\x83\x90\xe1\x83\x9b\xe1\x83\x93\xe1\x83\x94\xe1\x83\x91\xe1\x83\x98",
                           "libsecp256k1 Shim Regression Guards" },
    // 2026-07-16, issue #335 round 3 (OpenCL track): release-artifact
    // symbol-hygiene / fault-injection-hook-absence gates. Distinct from
    // exploit_poc (attacker-facing PoC) and memory_safety (runtime data
    // hazard) -- this section is specifically "does the shipped binary/lib
    // itself carry test-only attack surface it should not."
    { "security_gate",     "\xe1\x83\x92\xe1\x83\x90\xe1\x83\x9b\xe1\x83\x9d\xe1\x83\xa9\xe1\x83\x94\xe1\x83\x9c\xe1\x83\x98\xe1\x83\xa1 \xe1\x83\x99\xe1\x83\x90\xe1\x83\xa0\xe1\x83\x98\xe1\x83\x91\xe1\x83\xa9\xe1\x83\x94",
                           "Security Gate (Release Artifact Hygiene)" },
};
static constexpr int NUM_SECTIONS = sizeof(SECTIONS) / sizeof(SECTIONS[0]);

static const AuditModule ALL_MODULES[] = {
    // ===================================================================
    // Section 1: Mathematical Invariants (Fp, Zn, Group Laws)
    // ===================================================================
    { "secp256k1_spec",    "SEC2 v2.0 curve constant oracle",              "math_invariants", test_secp256k1_spec_run, false },
    { "audit_invariants",  "Post-op invariant monitor (on-curve/normalized)","math_invariants", audit_invariants_run, false },
    { "audit_field",       "Field Fp deep audit (add/mul/inv/sqrt/batch)", "math_invariants", audit_field_run, false },
    { "audit_scalar",      "Scalar Zn deep audit (mod/GLV/edge/inv)",      "math_invariants", audit_scalar_run, false },
    { "audit_point",       "Point ops deep audit (Jac/affine/sigs)",       "math_invariants", audit_point_run, false },
    { "mul",               "Field & scalar arithmetic",                    "math_invariants", test_mul_run, false },
    { "arith_correct",     "Arithmetic correctness",                       "math_invariants", test_arithmetic_correctness_run, false },
    { "scalar_mul",        "Scalar multiplication",                        "math_invariants", test_large_scalar_multiplication_run, false },
    { "exhaustive",        "Exhaustive algebraic verification",            "math_invariants", run_exhaustive_tests, false },
    { "comprehensive",     "Comprehensive 500+ suite",                     "math_invariants", test_comprehensive_run, false },
    { "ecc_properties",    "ECC property-based invariants",                "math_invariants", test_ecc_properties_run, false },
    { "batch_add",         "Affine batch addition",                        "math_invariants", test_batch_add_affine_run, false },
    { "carry_propagation", "Carry chain stress (limb boundary)",           "math_invariants", test_carry_propagation_run, false },
    { "u128_compat_parity", "Portable u128 struct parity vs __int128 (FE52 op patterns) — 2026-05-13", "math_invariants", test_u128_compat_parity_run, false },
#ifdef __SIZEOF_INT128__
    { "field_52",          "FieldElement52 (5x52) vs 4x64",               "math_invariants", test_field_52_main, false },
#endif
    { "field_26",          "FieldElement26 (10x26) vs 4x64",              "math_invariants", test_field_26_main, false },
    { "regression_field_26_exact_limb", "FE26 exact-limb KATs + trigger family (Python truth)", "math_invariants", test_regression_field_26_exact_limb_run, false },

    // ===================================================================
    // Section 2: Constant-Time / Side-Channel Analysis
    // ===================================================================
    { "audit_ct",          "CT deep audit (masks/cmov/cswap/timing)",      "ct_analysis",    audit_ct_run, false },
    { "ct",                "Constant-time layer",                          "ct_analysis",    test_ct_run, false },
    { "ct_equivalence",    "FAST == CT equivalence",                       "ct_analysis",    test_ct_equivalence_run, false },
    { "ct_sidechannel",    "Side-channel dudect (smoke)",                  "ct_analysis",    test_ct_sidechannel_smoke_run, true },
    { "ct_verif_formal",   "Formal CT verification (ctgrind/MSAN)",       "ct_analysis",    test_ct_verif_formal_run, true },
    { "diag_scalar_mul",   "CT scalar_mul vs fast (diagnostic)",           "ct_analysis",    diag_scalar_mul_run, false },
    { "ct_blinding_nonce", "CT nonce path uses generator_mul_blinded",      "ct_analysis",    test_regression_ct_blinding_nonce_path_run, false },
    { "hmac_guard_fail_closed", "RFC 6979 HMAC length guards zero out[32] instead of returning it untouched", "ct_analysis", test_regression_hmac_guard_fail_closed_run, false },

    // ===================================================================
    // Section 3: Differential & Cross-Library Testing
    // ===================================================================
    { "differential",      "Differential correctness",                     "differential",   test_differential_run, false },
    { "fiat_crypto",       "Independent reference golden vectors",         "differential",   test_fiat_crypto_vectors_run, false },
    { "fiat_crypto_link",  "Independent reference linkage (100%% parity)","differential",   test_fiat_crypto_linkage_run, true  /* advisory=true: requires __int128 (MSVC skips with code 77) */ },
    { "cross_platform_kat","Cross-platform KAT",                          "differential",   test_cross_platform_kat_run, false },
    { "fe52_compute_verify","FE52-compute verify: dual-mul==single-mul + ECDSA/Schnorr KAT","differential",   test_fe52_compute_verify_run, false },
    // advisory=false: CPU C++ API only. Every available lane backend must match the
    // scalar verifiers bit for bit; with no lane backend (non-x86, no AVX2) the
    // module reports SKIP and returns 0 (the standalone binary exits 77).
    { "lanes_verify_differential","Lane-parallel ECDSA/BIP-340 verify == scalar verify (every lane backend)","differential", test_lanes_verify_differential_run, false },
    // advisory=false: CPU C++ API only. The feature-decode / dispatch checks are pure
    // functions and run on every host; the per-backend field differential runs every
    // lane backend compiled in and supported here (none on non-x86 / no AVX2).
    { "lanes_field_differential", "Lane-parallel field ops (Avx2x4/AvxIfma256x4/Ifma256x4/Ifma512x8) == FieldElement on edge + random elements; XCR0-aware feature decode, mask-down and UFSECP_LANES dispatch never select an unavailable backend (LF-1..3)", "differential", test_lanes_field_differential_run, false },

    // ===================================================================
    // Section 4: Standard Test Vectors (BIP-340, RFC-6979, BIP-32)
    // ===================================================================
    { "bip340_vectors",    "BIP-340 official vectors",                     "standard_vectors", test_bip340_vectors_run, false },
    { "bip340_strict",     "BIP-340 strict encoding (non-canonical)",      "standard_vectors", test_bip340_strict_run, false },
#if SECP256K1_HAS_WALLET
    { "bip32_vectors",     "BIP-32 official vectors TV1-5",               "standard_vectors", test_bip32_vectors_run, false },
#endif // SECP256K1_HAS_WALLET
    { "rfc6979_vectors",   "RFC 6979 ECDSA vectors",                      "standard_vectors", test_rfc6979_vectors_run, false },
#if SECP256K1_HAS_FROST
    { "frost_kat",         "FROST reference KAT vectors",                 "standard_vectors", test_frost_kat_run, false },
    { "musig2_bip327",     "MuSig2 BIP-327 reference vectors",            "standard_vectors", test_musig2_bip327_vectors_run, false },
#endif // SECP256K1_HAS_FROST
    { "wycheproof_ecdsa",  "Wycheproof ECDSA secp256k1 vectors",          "standard_vectors", test_wycheproof_ecdsa_run, false },
    { "wycheproof_ecdh",   "Wycheproof ECDH secp256k1 vectors",           "standard_vectors", test_wycheproof_ecdh_run, false },
#if SECP256K1_HAS_ZK
    // advisory=false: CPU-only. Every official BIP-374 generate/verify CSV row
    // (bitcoin/bips@8455d73d) via C++ and C ABI + fail-closed negative fixtures.
    { "bip374_dleq_vectors", "BIP-374 DLEQ official vectors (C++ + C ABI) and negative fixtures", "standard_vectors", test_bip374_dleq_vectors_run, false },
#endif // SECP256K1_HAS_ZK
#if SECP256K1_HAS_PIPPENGER
    // advisory=false: CPU-only. Every tests.rs vector and assertion of the
    // DRAFT half-aggregation spec (BlockstreamResearch/cross-input-aggregation
    // @e44d7780) via C++ and C ABI + negative fixtures + property checks.
    { "schnorr_halfagg_vectors", "Schnorr half-aggregation DRAFT-spec vectors (C++ + C ABI) and negative fixtures", "standard_vectors", test_schnorr_halfagg_vectors_run, false },
#endif // SECP256K1_HAS_PIPPENGER
#if SECP256K1_HAS_FROST
    // advisory=false: CPU-only. Every case of the 7 BIP-445 vector files
    // (DRAFT v0.12.1, reference @ba299bad) via C++ and C ABI incl. error
    // culprits + negative fixtures + trusted-dealer end-to-end.
    { "bip445_vectors", "BIP-445 FROST signing DRAFT-spec vectors (C++ + C ABI), negative fixtures and end-to-end", "standard_vectors", test_bip445_vectors_run, false },
    // advisory=false: CPU-only. Every case of the 12 ChillDKG vector files
    // (DRAFT v0.3.0-dev, BlockstreamResearch/bip-frost-dkg @6d02583c) via C++
    // and C ABI incl. error culprits + negative fixtures + ChillDKG (n=3,
    // t=2) -> BIP-445 signing by every 2-subset -> schnorr_verify.
    { "chilldkg_vectors", "ChillDKG DRAFT-spec vectors (C++ + C ABI), negative fixtures and ChillDKG->BIP-445 end-to-end", "standard_vectors", test_chilldkg_vectors_run, false },
#endif // SECP256K1_HAS_FROST

    // ===================================================================
    // Section 5: Fuzzing & Adversarial Attack Resilience
    // ===================================================================
    { "audit_fuzz",        "Adversarial fuzz (malform/edge)",              "fuzzing",        test_audit_fuzz_run, false },
    { "fuzz_parsers",      "Parser fuzz (DER/Schnorr/Pubkey)",            "fuzzing",        test_fuzz_parsers_run, false },
    { "fuzz_addr_bip32",   "Address/BIP32/FFI boundary fuzz",             "fuzzing",        test_fuzz_address_bip32_ffi_run, false },
#if SECP256K1_HAS_FROST
    { "fuzz_musig2_frost", "Parser fuzz: MuSig2/FROST/Adaptor (15 probes)","fuzzing",        test_fuzz_musig2_frost_run, false },
#endif // SECP256K1_HAS_FROST
    { "libfuzzer_unified", "LibFuzzer deterministic regression (6 parsers)","fuzzing",        test_libfuzzer_unified_run, false },
    { "mutation_kill_rate","Mutation kill-rate audit (advisory)",          "fuzzing",        test_mutation_kill_rate_run, true  },
    { "cryptol_specs",     "Cryptol formal spec — arithmetic primitives",  "differential",   test_cryptol_specs_run, true  },
    // advisory=true: GPU + ZK module required. CPU prover ↔ GPU Bulletproof poly-check
    // consistency (valid CPU range proof → GPU verdict 1; tampered scalar → 0). Skips
    // when no GPU backend (GitHub runners) or backend built without SECP256K1_GPU_HAS_ZK
    // (bulletproof_verify_batch → ERR_GPU_UNSUPPORTED) — cannot be made mandatory in CI.
    { "gpu_zk_prove_verify_differential", "GPU Bulletproof poly-check vs CPU prover (CPU-prove → GPU-verify)", "differential", test_gpu_zk_prove_verify_differential_run, true  },
    // advisory=false: null-ctx contract + engine-dispatcher (installable GPU-columns
    // hook decline/handled/fail-closed) run CPU-only and MUST pass everywhere; the
    // GPU-native columns-vs-CPU differential self-skips when no GPU backend.
    { "gpu_lbtc_columns_diff", "GPU vs CPU libbitcoin column verify + engine dispatcher CPU fallback", "differential", test_gpu_lbtc_columns_diff_run, false },
    // advisory=false: the null-ctx contract runs CPU-only and MUST pass everywhere;
    // the on-device collect-vs-verify_batch per-row parity self-skips when no GPU
    // backend is present (or a backend lacks a native collect override).
    { "gpu_collect_verify_parity", "GPU collect-verify parity (native OpenCL/Metal/CUDA collect == verify_batch verdict)", "differential", test_gpu_collect_verify_parity_run, false },
    // advisory=false: the CPU-only source gate scans the in-tree kernel sources
    // and MUST pass everywhere (it failed against the pre-fix permissive
    // ecdsa_verify paths); the on-device boundary-scalar differential
    // self-skips when no GPU backend is available.
    { "gpu_ecdsa_compact_range", "GPU ECDSA compact-sig strict r/s<n range (source gate + boundary-scalar differential)", "differential", test_gpu_ecdsa_compact_range_run, false },
    // advisory=false: CPU C++/C ABI oracle for the x(R) >= n case; the shim half
    // (RX-5) runs in the shim-linked standalone CTest target.
    { "regression_ecdsa_verify_rx_above_order", "ECDSA verify with x(R) in [n, p): constructed valid signature with r = x(R) - n accepted by the CPU C++ / C ABI, non-reduced r and r + 1 rejected, recid 2|parity recovers Q (RX-0..5)", "differential", test_regression_ecdsa_verify_rx_above_order_run, false },
    // advisory=true: needs a GPU device; returns 77 (never 0) with no backend/device.
    { "gpu_ecdsa_verify_rx_above_order", "GPU ECDSA projective x(R) mod n == r compare keeps the (r + n)*Z^2 branch: every backend's verify_batch / opaque rows / columns / collect and ecrecover agree with the CPU on x(R) in [n, p) signatures (GRX-1..4)", "differential", test_gpu_ecdsa_verify_rx_above_order_run, true },
    // advisory=true: Metal-only (Apple Paravirtual device, macOS CI); returns 77 elsewhere.
    { "gpu_metal_bch_schnorr_unsupported", "Metal Paravirtual device: BCH 2019 Schnorr batch verify returns UNSUPPORTED with outputs cleared and the Metal backend keeps working afterwards (MBU-1..2)", "differential", test_gpu_metal_bch_schnorr_unsupported_run, true },
    // advisory=true: needs a GPU device; returns 77 (never 0) with no backend/device.
    { "gpu_generator_mul_glv_boundary", "GPU generator_mul_batch (CT k*G on CUDA and Metal) == CPU pubkey_create at GLV-boundary scalars (1, n-1, lambda, 2^128 +- 1, (n+-1)/2, a + b*lambda near 2^127) + seeded scalars, every backend (GGB-1)", "differential", test_gpu_generator_mul_glv_boundary_run, true },
    // advisory=false: null-ctx contract runs CPU-only and MUST pass everywhere;
    // the on-device KAT/boundary checks (per backend) self-skip when no GPU
    // backend is compiled in or a device is unavailable.
    { "hash256_var_batch", "hash256_var batch structural/boundary KAT vs SHA256::hash256 oracle", "differential", test_regression_hash256_var_batch_run, false },
    // advisory=false: cross-backend byte-identical parity self-skips (zero
    // on-device assertions is not a failure) when no GPU backend is present.
    { "hash256_var_parity", "hash256_var cross-backend (CUDA/OpenCL/Metal) byte-identical output vs CPU oracle", "differential", test_regression_hash256_var_parity_run, false },
    // advisory=false: null-ctx contract runs CPU-only and MUST pass everywhere;
    // the on-device KAT + cross-backend parity checks self-skip when no GPU
    // backend overrides merkle_pair_hash natively (base virtual default is
    // GpuError::Unsupported).
    { "merkle_pair_hash",  "merkle_pair_hash structural/boundary KAT + cross-backend parity vs SHA256::hash256 oracle", "differential", test_regression_merkle_pair_hash_run, false },
    // advisory=false: null-ctx contract runs CPU-only and MUST pass everywhere;
    // the on-device KAT checks self-skip when no GPU backend overrides
    // sighash_descriptor_hash natively (base virtual default is
    // GpuError::Unsupported). Oracle concatenates the same per-row field
    // bytes directly (not by re-parsing the descriptor).
    { "sighash_descriptor_gpu", "sighash_descriptor_hash structural/boundary KAT vs direct-concatenation SHA256::hash256 oracle", "differential", test_regression_sighash_descriptor_gpu_run, false },
    { "fault_injection",   "Fault injection simulation",                   "fuzzing",        test_fault_injection_run, false },

    // ===================================================================
    // Section 6: Protocol Security (ECDSA, Schnorr, MuSig2, FROST)
    // ===================================================================
    { "ecdsa_schnorr",     "ECDSA + Schnorr",                             "protocol_security", test_ecdsa_schnorr_run, false },
#if SECP256K1_HAS_WALLET
    { "bip32",             "BIP-32 HD derivation",                        "protocol_security", test_bip32_run, false },
    { "bip39",             "BIP-39 mnemonic seed phrases",                "protocol_security", test_bip39_run, false },
#endif // SECP256K1_HAS_WALLET
    { "musig2",            "MuSig2",                                       "protocol_security", test_musig2_run, false },
    { "ecdh_recovery",     "ECDH + recovery + taproot",                   "protocol_security", test_ecdh_recovery_taproot_run, false },
#if SECP256K1_HAS_FROST && SECP256K1_HAS_ZK
    { "v4_features",       "v4 (Pedersen/FROST/etc)",                     "protocol_security", test_v4_features_run, false },
#endif // SECP256K1_HAS_FROST && SECP256K1_HAS_ZK
    { "coins",             "Coins layer",                                  "protocol_security", test_coins_run, false },
#if SECP256K1_HAS_FROST
    { "musig2_frost",      "MuSig2 + FROST protocol suite",              "protocol_security", test_musig2_frost_protocol_run, false },
    { "musig2_frost_adv",  "MuSig2 + FROST advanced/adversar",           "protocol_security", test_musig2_frost_advanced_run, false },
    // 2026-07-15 acceptance-repair: SEC-010 was forward-declared (2026-05-12)
    // but never registered here — orphan module, never executed in unified
    // evidence. real _run() (test_regression_frost_threshold_zero.cpp) runs
    // when SECP256K1_HAS_FROST; feature_run_stubs_unified.cpp supplies the
    // ADVISORY_SKIP_CODE(77) stub under the mirrored !SECP256K1_HAS_FROST guard
    // so the row is never a phantom/link-error either way.
    { "regression_frost_threshold_zero", "SEC-010: frost_sign threshold==0 unsigned-comparison bypass guard + ABI ufsecp_frost_sign threshold<2 rejection (FTZ-1..5)", "protocol_security", test_regression_frost_threshold_zero_run, false },
#endif // SECP256K1_HAS_FROST
    { "frost_musig2_degen","FROST infinity key + MuSig2 e=0 guard (FMD-1..4)", "protocol_security", test_regression_frost_musig2_degenerate_run, false },
    { "audit_integration", "Integration (ECDH/batch/cross-proto)",        "protocol_security", audit_integration_run, false },
    { "batch_randomness",  "Batch verify weight randomness audit",        "protocol_security", test_batch_randomness_run, false },
#if SECP256K1_HAS_ZK
    { "audit_zk",          "ZK proofs (knowledge/DLEQ/Bulletproof range)","protocol_security", audit_zk_run, false },
#endif // SECP256K1_HAS_ZK
#ifdef SECP256K1_BUILD_ETHEREUM
    { "ethereum",          "Ethereum signing layer (EIP-191/155/ecrecover)","protocol_security", test_ethereum_run, false },
#endif

    // ===================================================================
    // Section 7: ABI & Memory Safety (zeroization, hardening)
    // ===================================================================
    { "audit_security",    "Security hardening (zero/bitflip/nonce)",      "memory_safety",  audit_security_run, false },
    { "debug_invariants",  "Debug invariant assertions",                   "memory_safety",  test_debug_invariants_run, false },
    { "abi_gate",          "ABI version gate (compile-time)",              "memory_safety",  test_abi_gate_run, false },
    { "ffi_round_trip",    "Cross-ABI/FFI round-trip (ufsecp C API)",     "memory_safety",  test_ffi_round_trip_run, false },
    { "c_abi_negative",    "C ABI null/bad-key/bad-sig contract tests",   "memory_safety",  test_c_abi_negative_run, false },
    { "c_abi_thread_stress", "C ABI thread stress (one ctx per thread)",  "memory_safety",  test_c_abi_thread_stress_run, false },
    { "secure_erase",      "Secure memory erasure (volatile readback)",   "memory_safety",  audit_secure_erase_run, false },
    { "s_scalar_erasure",  "s/r scalar erase in ecdsa_sign + musig2_partial_sig_agg (SSR-1..3)", "memory_safety", test_regression_s_scalar_erasure_run, false },
    // 2026-07-15 acceptance-repair: SEC-004 was forward-declared (2026-05-12)
    // but never registered here — orphan module. No feature flag / stub:
    // compute_three_block is always compiled (core ECDSA hedged-sign path).
    { "regression_hash_three_block_bounds", "SEC-004: compute_three_block missing input bounds guard (msg_len<128 caused size_t underflow in memset length) — hedged-sign correctness across sig/determinism/pubkey/verify (HTB-1..5)", "memory_safety", test_regression_hash_three_block_bounds_run, false },
    // advisory=true: returns ADVISORY_SKIP_CODE (77) when source tree is absent (e.g. out-of-tree build).
    { "ct_namespace",      "CT namespace discipline (source-level scan)", "memory_safety",  audit_ct_namespace_run, true },
    { "kat_all_ops",       "KAT: ECDH/WIF/P2PKH/P2WPKH/P2TR/hash/arith","standard_vectors", test_kat_all_operations_run, false },
    { "nonce_uniqueness",  "RFC 6979 nonce determinism + uniqueness",     "memory_safety",  test_nonce_uniqueness_run, false },
    { "parse_strictness",  "Public parse path strictness (malformed inputs)","memory_safety", test_parse_strictness_run, false },
    { "adversarial_proto", "Adversarial protocol & FFI hostile-caller",   "fuzzing",         test_adversarial_protocol_run, false },
#if SECP256K1_HAS_ECIES
    { "ecies_regression",  "ECIES regression + C ABI prefix enforce",   "fuzzing",         test_ecies_regression_run, false },
#endif // SECP256K1_HAS_ECIES
    { "gpu_api_negative",  "GPU C ABI null/invalid-backend/error paths", "memory_safety",   test_gpu_host_api_negative_run, false },
    { "gpu_abi_gate",      "GPU ABI discovery, lifecycle, ops-if-avail", "memory_safety",   test_gpu_abi_gate_run, false },

    // ===================================================================
    // Section 8: Performance Validation & Regression
    // ===================================================================
    // advisory=true: hash_accel propagates ADVISORY_SKIP_CODE(77) on non-x86
    // platforms (macOS arm64, linux-riscv64, linux-arm64) where the SHA-NI
    // cross-check cannot run. With advisory=false a 77 return is treated as
    // a hard failure even though all 678 internal asserts pass — that
    // breaks every non-x86 CI runner. The actual scalar SHA-256/RIPEMD-160
    // correctness coverage is included in run_selftest's hash tests, which
    // run unconditionally on every platform.
    { "hash_accel",        "Accelerated hashing",                          "performance",    test_hash_accel_run, true },
    { "edge_cases",         "Edge cases & coverage gaps",                  "math_invariants",test_edge_cases_run, false },
    { "multiscalar",       "Multi-scalar & batch verify",                  "performance",    test_multiscalar_batch_run, false },
    { "audit_perf",        "Performance smoke (sign/verify roundtrip)",    "performance",    audit_perf_run, false },

    // ===================================================================
    // Section 9: Exploit PoC Security Probes
    // ===================================================================
#if SECP256K1_HAS_ADAPTOR
    { "exploit_adaptor_extended",       "Adaptor Signature Extended Security",          "exploit_poc", test_exploit_adaptor_extended_run, false },
    { "exploit_adaptor_parity",         "Adaptor Signature R.y Parity",                "exploit_poc", test_exploit_adaptor_parity_run, false },
#endif // SECP256K1_HAS_ADAPTOR
    { "exploit_address_encoding",       "Bitcoin Address Encoding Security",            "exploit_poc", test_exploit_address_encoding_run, false },
    { "exploit_address_generation",     "Bitcoin Address Generation Security",          "exploit_poc", test_exploit_address_generation_run, false },
    { "exploit_bech32_underflow",       "bech32_decode SIZE_MAX Underflow Regression",  "exploit_poc", test_exploit_bech32_underflow_run, false },
    { "exploit_aead_integrity",         "AEAD ChaCha20-Poly1305 Integrity",            "exploit_poc", test_exploit_aead_integrity_run, false },
    { "exploit_backend_divergence",     "Backend Divergence Detection",                "exploit_poc", test_exploit_backend_divergence_run, false },
    { "exploit_batch_schnorr",          "Schnorr Batch Verification Soundness",        "exploit_poc", test_exploit_batch_schnorr_run, false },
    { "exploit_batch_schnorr_forge",    "Schnorr Batch Forge Detection",               "exploit_poc", test_exploit_batch_schnorr_forge_run, false },
    { "exploit_batch_soundness",        "Batch Signature Verification Soundness",      "exploit_poc", test_exploit_batch_soundness_run, false },
    { "exploit_batch_weight_seed_binding", "Schnorr Batch Weight/Seed Binding",        "exploit_poc", test_exploit_batch_weight_seed_binding_run, false },
    { "regression_single_affine_materialisation", "Single Affine Materialisation Per Point", "math_invariants", test_regression_single_affine_materialisation_run, false },
    { "regression_scalar_decomposition_and_comb", "GLV Decomposition, Comb Geometry, wNAF Scan", "math_invariants", test_regression_scalar_decomposition_and_comb_run, false },
    { "regression_pippenger_window_bands", "Pippenger Window Bands + Strauss Crossover", "math_invariants", test_regression_pippenger_window_bands_run, false },
    { "regression_inplace_point_ops", "In-Place Point Ops Match Returning Twins", "math_invariants", test_regression_inplace_point_ops_run, false },
    { "regression_scalar_reduce_and_safegcd_divstep", "Scalar Reduction + SafeGCD Divstep Rewrites", "math_invariants", test_regression_scalar_reduce_and_safegcd_divstep_run, false },
    { "exploit_batch_verify_correct",   "Schnorr Batch Verify Correctness",            "exploit_poc", test_exploit_batch_verify_correctness_run, false },
    { "exploit_batch_verify_poison",    "Batch Verification Poisoning",                "exploit_poc", test_exploit_batch_verify_poison_run, false },
    { "exploit_bip143_sighash",         "BIP-143 SegWit v0 Signature Hash",            "exploit_poc", test_exploit_bip143_sighash_run, false },
    { "exploit_bip144_serialization",   "BIP-144 Witness Tx Serialization",            "exploit_poc", test_exploit_bip144_serialization_run, false },
    { "exploit_bip324_counter_desync",  "BIP-324 Counter Desync via Forged Packet",    "exploit_poc", test_exploit_bip324_counter_desync_run, false },
    { "exploit_bip324_session",         "BIP-324 Encrypted Transport Session",         "exploit_poc", test_exploit_bip324_session_run, false },
    { "exploit_bip324_transcript_splice","BIP-324 Transcript Splice / Packet Mix",     "exploit_poc", test_exploit_bip324_transcript_splice_run, false },
#if SECP256K1_HAS_WALLET
    { "exploit_bip32_ckd_hardened",     "BIP-32 Hardened Derivation Edge Cases",       "exploit_poc", test_exploit_bip32_ckd_hardened_run, false },
    { "exploit_bip32_depth",            "BIP-32 Depth uint8_t Silent Overflow",        "exploit_poc", test_exploit_bip32_depth_run, false },
    { "exploit_bip32_derivation",       "BIP-32 HD Key Derivation",                    "exploit_poc", test_exploit_bip32_derivation_run, false },
    { "exploit_bip32_fingerprint",      "BIP-32 Parent Fingerprint Confusion",         "exploit_poc", test_exploit_bip32_parent_fingerprint_confusion_run, false },
    { "exploit_bip32_path_overflow",    "BIP-32 Path Parser Integer Overflow",         "exploit_poc", test_exploit_bip32_path_overflow_run, false },
    { "exploit_bip39_entropy",          "BIP-39 Mnemonic Security Properties",         "exploit_poc", test_exploit_bip39_entropy_run, false },
    { "exploit_bip39_mnemonic",         "BIP-39 Mnemonic Security Properties",         "exploit_poc", test_exploit_bip39_mnemonic_run, false },
    { "exploit_bip39_nfkd",             "BIP-39 NFKD Normalization Correctness",       "exploit_poc", test_exploit_bip39_nfkd_run, false },
    { "exploit_btc_msg_signing",        "Bitcoin Message Signing Security",             "exploit_poc", test_exploit_bitcoin_message_signing_run, false },
#endif // SECP256K1_HAS_WALLET
    { "exploit_chacha20_kat",           "ChaCha20-Poly1305 RFC 8439 KAT",              "exploit_poc", test_exploit_chacha20_kat_run, false },
    { "exploit_kat_corpus",             "KAT Corpus — runtime JSON loader (all layers)", "exploit_poc", test_exploit_kat_corpus_run, true  },
    { "exploit_primitive_kat",           "Primitive-layer KAT (bitops/QR/block/AEAD)",   "exploit_poc", test_exploit_primitive_kat_run, false },
    { "exploit_chacha20_nonce_reuse",   "ChaCha20-Poly1305 Nonce Reuse",               "exploit_poc", test_exploit_chacha20_nonce_reuse_run, false },
    { "exploit_chacha20_poly1305",      "ChaCha20-Poly1305 AEAD (RFC 8439)",           "exploit_poc", test_exploit_chacha20_poly1305_run, false },
#if SECP256K1_HAS_WALLET
    { "exploit_coin_hd_derivation",     "Multi-Coin BIP-44 HD Derivation",             "exploit_poc", test_exploit_coin_hd_derivation_run, false },
#endif // SECP256K1_HAS_WALLET
    { "exploit_ct_fast_equiv",          "CT vs Fast Signing Equivalence",              "exploit_poc", test_exploit_ct_fast_equivalence_run, false },
    { "exploit_ct_recov",              "CT ct::ecdsa_sign_recoverable",               "exploit_poc", test_exploit_ct_recov_run, false },
    { "exploit_ct_systematic",          "CT vs FAST Output Divergence",                "exploit_poc", test_exploit_ct_systematic_run, false },
    { "exploit_ctx_clone",              "Context Clone Isolation Security",            "exploit_poc", test_exploit_ctx_clone_run, false },
    { "exploit_ctx_lifecycle",          "Context / Precompute Lifecycle Abuse",         "exploit_poc", test_exploit_ctx_lifecycle_hostile_run, false },
    { "exploit_der_parse_diff",         "DER Parsing Differential",                    "exploit_poc", test_exploit_der_parsing_differential_run, false },
    { "exploit_ecdh",                   "ECDH Key Exchange Security",                  "exploit_poc", test_exploit_ecdh_run, false },
    { "exploit_ecdh_degenerate",        "ECDH Degenerate Input Handling",              "exploit_poc", test_exploit_ecdh_degenerate_run, false },
    { "exploit_ecdh_variants",          "ECDH Variants Security",                      "exploit_poc", test_exploit_ecdh_variants_run, false },
    { "exploit_ecdsa_der_confusion",    "ECDSA DER Encoding Confusion",                "exploit_poc", test_exploit_ecdsa_der_confusion_run, false },
    { "exploit_ecdsa_edge_cases",       "ECDSA Edge Cases and Normalization",          "exploit_poc", test_exploit_ecdsa_edge_cases_run, false },
    { "exploit_ecdsa_malleability",     "ECDSA Signature Malleability",                "exploit_poc", test_exploit_ecdsa_malleability_run, false },
    { "exploit_batch_verify_low_s",     "ECDSA Batch Verify Low-S Enforcement",        "exploit_poc", test_exploit_batch_verify_low_s_run, false },
    { "exploit_ecdsa_pmn_wraparound",  "ECDSA PMN Wraparound r∈[n,p) (2026-05-05)", "exploit_poc", test_exploit_ecdsa_pmn_wraparound_run, false },
    { "exploit_binding_retval",         "ABI Return-Value Coverage (binding guard)",   "exploit_poc", test_exploit_binding_retval_run, false },
    { "exploit_ecdsa_recovery",         "ECDSA Key Recovery Edge Cases",               "exploit_poc", test_exploit_ecdsa_recovery_run, false },
    { "exploit_ecdsa_rfc6979_kat",      "ECDSA RFC 6979 Nonce KAT",                   "exploit_poc", test_exploit_ecdsa_rfc6979_kat_run, false },
#if SECP256K1_HAS_ECIES
    { "exploit_ecies_auth",             "ECIES Authentication Bypass",                 "exploit_poc", test_exploit_ecies_auth_run, false },
    { "exploit_ecies_encryption",       "ECIES Encryption Security",                   "exploit_poc", test_exploit_ecies_encryption_run, false },
    { "exploit_ecies_envelope",         "ECIES Envelope Confusion",                    "exploit_poc", test_exploit_ecies_envelope_confusion_run, false },
    { "exploit_ecies_roundtrip",        "ECIES End-to-End Security",                   "exploit_poc", test_exploit_ecies_roundtrip_run, false },
#endif // SECP256K1_HAS_ECIES
    { "exploit_ecrecover_confusion",    "ECDSA ecrecover Key Confusion",               "exploit_poc", test_exploit_ecrecover_confusion_run, false },
    { "exploit_ellswift",               "ElligatorSwift (BIP-324) Security",           "exploit_poc", test_exploit_ellswift_run, false },
    { "exploit_ellswift_ecdh",          "ElligatorSwift BIP-324 ECDH",                 "exploit_poc", test_exploit_ellswift_ecdh_run, false },
    { "exploit_eth_differential",       "Ethereum Differential Test",                  "exploit_poc", test_exploit_ethereum_differential_run, false },
    { "exploit_eth_signing",            "Ethereum Signing / ecrecover",                "exploit_poc", test_exploit_eth_signing_run, false },
    { "exploit_field_arithmetic",       "Field Arithmetic Invariants",                 "exploit_poc", test_exploit_field_arithmetic_run, false },
    { "exploit_field_boundary",         "Field Boundary / Carry Exhaustive",           "exploit_poc", test_exploit_field_boundary_exhaustive_run, false },
#if SECP256K1_HAS_FROST
    { "exploit_frost_binding",          "FROST Binding Factor Mismatch",               "exploit_poc", test_exploit_frost_binding_factor_mismatch_run, false },
    { "exploit_frost_byzantine",        "FROST Byzantine Signer Detection",            "exploit_poc", test_exploit_frost_byzantine_run, false },
    { "exploit_frost_commit_reuse",     "FROST Commitment Reuse",                      "exploit_poc", test_exploit_frost_commitment_reuse_run, false },
    { "exploit_frost_dkg",              "FROST DKG and Threshold Signing",             "exploit_poc", test_exploit_frost_dkg_run, false },
    { "exploit_frost_index",            "FROST Participant Index Edge Cases",           "exploit_poc", test_exploit_frost_index_run, false },
    { "exploit_frost_lagrange_dup",     "FROST Lagrange Duplicate",                    "exploit_poc", test_exploit_frost_lagrange_duplicate_run, false },
    { "exploit_frost_part_zero",        "FROST Participant Zero",                      "exploit_poc", test_exploit_frost_participant_zero_run, false },
    { "exploit_frost_signing",          "FROST Threshold Signing E2E",                 "exploit_poc", test_exploit_frost_signing_run, false },
    { "exploit_frost_threshold_degen",  "FROST Degenerate Threshold",                  "exploit_poc", test_exploit_frost_threshold_degenerate_run, false },
#endif // SECP256K1_HAS_FROST
    { "exploit_glv_endomorphism",       "GLV Endomorphism Correctness",                "exploit_poc", test_exploit_glv_endomorphism_run, false },
    { "exploit_glv_kat",                "GLV Decomposition KAT",                       "exploit_poc", test_exploit_glv_kat_run, false },
    { "exploit_gpu_cpu_divergence",     "GPU/CPU Algebraic Consistency",               "exploit_poc", test_exploit_gpu_cpu_divergence_run, false },
    { "exploit_gpu_noncanonical_point_encoding", "GPU Non-Canonical Point Encoding Gate", "exploit_poc", test_exploit_gpu_noncanonical_point_encoding_run, false },
    { "exploit_gpu_host_api_shape",     "GPU Host API Hostile Caller",                 "exploit_poc", test_exploit_gpu_host_api_shape_run, false },
    { "exploit_hash256_var_bounds",     "hash256_var Hostile-Input / Bounds Contract", "exploit_poc", test_exploit_hash256_var_bounds_run, false },
    { "exploit_hedged_nonce_bias",      "Hedged Signature Nonce Bias",                 "exploit_poc", test_exploit_hedged_nonce_bias_run, false },
    { "exploit_hkdf_kat",               "HKDF-SHA256 KAT (RFC 5869)",                 "exploit_poc", test_exploit_hkdf_kat_run, false },
    { "infinity_edge_cases",            "Point-at-Infinity Edge Cases (INF-1..28)",    "exploit_poc", test_infinity_edge_cases_run, false },
    { "exploit_invalid_curve_twist",    "Invalid Curve / Twist Point Injection",       "exploit_poc", test_exploit_invalid_curve_twist_run, false },
    { "exploit_keccak256_kat",          "Keccak-256 KAT Vectors",                      "exploit_poc", test_exploit_keccak256_kat_run, false },
    { "exploit_merkle_pair_bounds",     "merkle_pair_hash Hostile-Input / Bounds Contract", "exploit_poc", test_exploit_merkle_pair_bounds_run, false },
    { "exploit_sighash_descriptor_malformed", "sighash_descriptor_hash Hostile-Input / Malformed-Descriptor Contract", "exploit_poc", test_exploit_sighash_descriptor_malformed_run, false },
    { "exploit_multiscalar",            "Multi-Scalar Multiplication",                 "exploit_poc", test_exploit_multiscalar_run, false },
    { "exploit_musig2",                 "MuSig2 Multi-Signature Security",             "exploit_poc", test_exploit_musig2_run, false },
    { "exploit_musig2_key_agg",         "MuSig2 Key Aggregation (BIP-327)",            "exploit_poc", test_exploit_musig2_key_agg_run, false },
    { "exploit_musig2_nonce_reuse",     "MuSig2 Nonce Reuse Attack",                   "exploit_poc", test_exploit_musig2_nonce_reuse_run, false },
    { "exploit_musig2_ordering",        "MuSig2 Key Aggregation Order",                "exploit_poc", test_exploit_musig2_ordering_run, false },
    { "exploit_musig2_transcript_fork", "MuSig2 Transcript Fork",                     "exploit_poc", test_exploit_musig2_transcript_fork_run, false },
#if SECP256K1_HAS_ZK
    { "exploit_pedersen_adversarial",   "Pedersen Adversarial / Switch-Commit",        "exploit_poc", test_exploit_pedersen_adversarial_run, false },
    { "exploit_pedersen_homomorphism",  "Pedersen Commitment Homomorphic",             "exploit_poc", test_exploit_pedersen_homomorphism_run, false },
    { "exploit_pedersen_switch_misuse", "Pedersen Switch Commitment Misuse",           "exploit_poc", test_exploit_pedersen_switch_misuse_run, false },
#endif // SECP256K1_HAS_ZK
    { "exploit_pippenger_msm",          "Pippenger MSM Security",                      "exploit_poc", test_exploit_pippenger_msm_run, false },
    { "exploit_point_group_law",        "Point Group Law Correctness",                 "exploit_poc", test_exploit_point_group_law_run, false },
    { "exploit_point_serialization",    "Point Serialization Edge Cases",              "exploit_poc", test_exploit_point_serialization_run, false },
    { "exploit_private_key",            "PrivateKey Strong Type Security",              "exploit_poc", test_exploit_private_key_run, false },
    { "exploit_recovery_extended",      "ECDSA Recovery Extended Security",            "exploit_poc", test_exploit_recovery_extended_run, false },
    { "exploit_ripemd160_kat",          "RIPEMD-160 KAT + hash160",                    "exploit_poc", test_exploit_ripemd160_kat_run, false },
    { "exploit_scalar_group_order",     "Scalar Group Order Invariants",               "exploit_poc", test_exploit_scalar_group_order_run, false },
    { "exploit_scalar_invariants",      "Scalar Arithmetic Edge Cases",                "exploit_poc", test_exploit_scalar_invariants_run, false },
    { "exploit_scalar_systematic",      "Scalar Arithmetic Systematic",                "exploit_poc", test_exploit_scalar_systematic_run, false },
    { "exploit_schnorr_bip340_kat",     "Schnorr BIP-340 Official Vectors",            "exploit_poc", test_exploit_schnorr_bip340_kat_run, false },
    { "exploit_schnorr_edge_cases",     "Schnorr Signature Edge Cases",                "exploit_poc", test_exploit_schnorr_edge_cases_run, false },
    { "exploit_schnorr_forgery",        "Schnorr BIP-340 Forgery Rejection",           "exploit_poc", test_exploit_schnorr_forgery_vectors_run, false },
    { "exploit_schnorr_xonly_parity",   "Schnorr X-Only Parity Confusion",             "exploit_poc", test_exploit_schnorr_xonly_parity_confusion_run, false },
    { "exploit_seckey_arith",           "Secret Key Arithmetic (tweak/negate/cross)",  "exploit_poc", test_exploit_seckey_arith_run, false },
    { "exploit_seckey_tweak_cancel",    "Secret Key Tweak Cancellation",               "exploit_poc", test_exploit_seckey_tweak_cancel_run, false },
    { "exploit_segwit_encoding",        "SegWit Script Encoding Security",             "exploit_poc", test_exploit_segwit_encoding_run, false },
    { "exploit_selftest_api",           "Selftest API Security",                       "exploit_poc", test_exploit_selftest_api_run, false },
    { "exploit_sha256_kat",             "SHA-256 KAT + BIP-340 Tagged Hash",           "exploit_poc", test_exploit_sha256_kat_run, false },
    { "exploit_sha512_kat",             "SHA-512 KAT Vectors",                         "exploit_poc", test_exploit_sha512_kat_run, false },
    { "exploit_sha_kat",                "SHA-256/512 NIST FIPS 180-4 KAT",             "exploit_poc", test_exploit_sha_kat_run, false },
#if SECP256K1_HAS_BIP352
    { "exploit_silent_payment",         "Silent Payment BIP-352 Confusion",            "exploit_poc", test_exploit_silent_payment_confusion_run, false },
#endif // SECP256K1_HAS_BIP352
    { "exploit_taproot_merkle",         "Taproot Merkle Path Alias",                   "exploit_poc", test_exploit_taproot_merkle_path_alias_run, false },
    { "exploit_taproot_scripts",        "Taproot Script Tree Security",                "exploit_poc", test_exploit_taproot_scripts_run, false },
    { "exploit_taproot_tweak",          "Taproot Key Tweak / Commitment",              "exploit_poc", test_exploit_taproot_tweak_run, false },
#if SECP256K1_HAS_WALLET
    { "exploit_wallet_api",             "Unified Wallet API Security",                 "exploit_poc", test_exploit_wallet_api_run, false },
    { "exploit_wallet_cross_domain",    "Wallet Cross-Domain Replay",                  "exploit_poc", test_exploit_wallet_cross_domain_replay_run, false },
#endif // SECP256K1_HAS_WALLET
#if SECP256K1_HAS_ZK
    { "exploit_zk_adversarial",         "ZK Proof Adversarial / Malformed",            "exploit_poc", test_exploit_zk_adversarial_run, false },
    { "exploit_zk_proofs",              "ZK Proof Soundness",                          "exploit_poc", test_exploit_zk_proofs_run, false },
#endif // SECP256K1_HAS_ZK
    { "exploit_fe_set_b32_limit_uninit","Fe set_b32 Limit / Uninit Overflow Flag (libsecp PR #1839 bug class)", "exploit_poc", test_exploit_fe_set_b32_limit_uninit_run, false },
#if SECP256K1_HAS_ZK
    { "exploit_zk_new_schemes",         "ZK New Schemes — Bulletproof + Anon Cred (eprint 2024/2010)", "exploit_poc", test_exploit_zk_new_schemes_run, false },
#endif // SECP256K1_HAS_ZK
    { "exploit_foreign_field_plonk",    "Foreign-Field PLONK secp256k1 (eprint 2025/695)",   "exploit_poc", test_exploit_foreign_field_plonk_run, false },
    // Feature exploit PoC tests (P2SH, BIP-85, BIP-340 var, BIP-322, GCS, PSBT, Desc)
    { "exploit_p2sh_addr_confusion",    "P2SH / P2SH-P2WPKH Address Type Confusion",  "exploit_poc", test_exploit_p2sh_address_confusion_run, false },
    { "exploit_bip85_path_collision",   "BIP-85 Path Collision and Entropy Security",  "exploit_poc", test_exploit_bip85_path_collision_run, false },
    { "exploit_schnorr_msg_len",        "Schnorr Variable-Length Message Confusion",   "exploit_poc", test_exploit_schnorr_msg_length_confusion_run, false },
    { "exploit_bip322_type_confusion",  "BIP-322 Generic Message Signing Type Confusion", "exploit_poc", test_exploit_bip322_type_confusion_run, false },
    { "exploit_gcs_false_positive",     "BIP-158 GCS Filter False Positive Correctness", "exploit_poc", test_exploit_gcs_false_positive_run, false },
    { "exploit_psbt_input_confusion",   "PSBT Input Type Confusion (BIP-174/370)",     "exploit_poc", test_exploit_psbt_input_confusion_run, false },
    { "exploit_descriptor_injection",   "Output Descriptor Injection / Type Confusion","exploit_poc", test_exploit_descriptor_injection_run, false },
    { "exploit_pubkey_arith",           "Public Key Arithmetic Security (PUB-1..9)",   "exploit_poc", test_exploit_pubkey_arith_run, false },
    { "exploit_batch_sign",             "Batch Signing Edge-Case Security (BSG-1..9)", "exploit_poc", test_exploit_batch_sign_run, false },
    { "exploit_ecdsa_nonce_reuse",      "ECDSA Nonce Reuse Key Recovery (NRR-1..8)",   "exploit_poc", test_exploit_ecdsa_nonce_reuse_run, false },
    { "exploit_cross_scheme_pubkey",    "Cross-Scheme Pubkey Consistency (CSP-1..8)",  "exploit_poc", test_exploit_cross_scheme_pubkey_run, false },
    { "exploit_wif_security",           "WIF Key Format Security (WIF-1..10)",         "exploit_poc", test_exploit_wif_security_run, false },
    { "exploit_buffer_type_confusion",  "Buffer/Type-Confusion (BTC-0..12)",           "exploit_poc", test_exploit_buffer_type_confusion_run, false },
    { "exploit_differential_libsecp",   "Differential Correctness (DIF-1..10)",        "exploit_poc", test_exploit_differential_libsecp_run, false },
    { "exploit_differential_openssl",   "INTEROP: Differential vs OpenSSL libcrypto",  "differential", test_exploit_differential_openssl_run, true },
#if SECP256K1_HAS_BIP352
    { "exploit_bip352_scan_dos",        "BIP-352 Scan DoS Prevention (DOS-0..3)",      "exploit_poc", test_exploit_bip352_scan_dos_run, false },
#endif // SECP256K1_HAS_BIP352
    { "exploit_taproot_commit_adv",     "Taproot Commitment Adversarial (TCA-1..5)",   "exploit_poc", test_exploit_taproot_commitment_adversarial_run, false },
#if SECP256K1_HAS_BIP352
    { "exploit_bip352_parity",          "BIP-352 Parity Confusion (PAR-1..6)",         "exploit_poc", test_exploit_bip352_parity_confusion_run, false },
    { "exploit_bip352_batch_correct",   "BIP-352 Batch ScalarMul + Input Agg (BSM/IAG-1..10)", "math_invariants", test_exploit_bip352_batch_correctness_run, false },
#endif // SECP256K1_HAS_BIP352
    { "exploit_rfc6979_trunc_bias",     "RFC6979 Nonce Truncation Bias (NTB-1..5)",    "exploit_poc", test_exploit_rfc6979_truncation_bias_run, false },
    { "exploit_binding_adv_api",        "Binding Adversarial API (BAT-1..11)",         "exploit_poc", test_exploit_binding_adversarial_api_run, false },
    { "exploit_quantum_exposure",       "Quantum Exposure Surface (QEX-1..6) [functional smoke]", "math_invariants", test_exploit_quantum_exposure_run, false },
#if SECP256K1_HAS_ECIES
    { "exploit_ecies_ephemeral_reuse",  "ECIES Ephemeral Reuse (EKR-1..4)",            "exploit_poc", test_exploit_ecies_ephemeral_reuse_run, false },
#endif // SECP256K1_HAS_ECIES
    { "exploit_addr_prefix_collision",  "Address Prefix Collision (APC-1..6)",         "exploit_poc", test_exploit_address_prefix_collision_run, false },
    { "exploit_binding_invalid_curve",  "Binding Invalid Curve (BIC)",                 "exploit_poc", test_exploit_binding_invalid_curve_run, false },
#if SECP256K1_HAS_FROST
    { "exploit_frost_ct_nonce",         "FROST CT Nonce (FCN)",                        "exploit_poc", test_exploit_frost_ct_nonce_run, false },
    { "exploit_frost_part_set_mall",    "FROST Participant Set Malleability (FPS)",    "exploit_poc", test_exploit_frost_participant_set_malleability_run, false },
#endif // SECP256K1_HAS_FROST
    { "exploit_musig2_par_session",     "MuSig2 Parallel Session Cross (MPS)",         "exploit_poc", test_exploit_musig2_parallel_session_cross_run, false },
    { "exploit_ecdh_zvp_glv_static",    "ECDH ZVP/GLV Static-Key Abuse",               "exploit_poc", test_exploit_ecdh_zvp_glv_static_run, false },
#if SECP256K1_HAS_FROST
    { "exploit_frost_adaptive_corr",    "FROST Adaptive Corruption Misuse",            "exploit_poc", test_exploit_frost_adaptive_corruption_run, false },
#endif // SECP256K1_HAS_FROST
    { "exploit_ecdsa_fault_injection",  "Deterministic ECDSA Fault-Injection Surface", "exploit_poc", test_exploit_ecdsa_fault_injection_run, false },
    { "exploit_cache_sidechannel_amp",  "Cache Side-Channel Amplification Surface",    "exploit_poc", test_exploit_cache_sidechannel_amplification_run, false },
    { "exploit_ladderleak_subbit_nonce", "LadderLeak-Style Sub-Bit Nonce Leakage",     "exploit_poc", test_exploit_ladderleak_subbit_nonce_run, false },
    { "exploit_minerva_noisy_hnp",       "Minerva-Style Noisy HNP Leakage Surface",    "exploit_poc", test_exploit_minerva_noisy_hnp_run, false },
    // advisory=true: timing-ratio test unreliable on shared CI runners with DVFS
    // (macOS ARM64 Apple Silicon shows 2.26x on M-series due to aggressive p/e-core
    // frequency switching; the 2x guardrail is for catastrophic leakage, not CI noise).
    { "exploit_hertzbleed_dvfs_timing",  "Hertzbleed-Style DVFS Timing Surface",       "exploit_poc", test_exploit_hertzbleed_dvfs_timing_run, true },
    { "exploit_biased_nonce_chain_scan", "Biased-Nonce Chain-Scale Scan Surface",      "exploit_poc", test_exploit_biased_nonce_chain_scan_run, false },
    { "exploit_kr_ecdsa_buff_binding",   "KR-ECDSA/BUFF Binding Regression Surface",   "exploit_poc", test_exploit_kr_ecdsa_buff_binding_run, false },
    { "exploit_mutation_residue",        "Mutation Residue Detection (MR-1..MR-7)",    "exploit_poc", test_exploit_mutation_residue_run, false },
    { "mutation_artifact_scan",          "Source Integrity Scanner (MA-1..MA-4)",       "exploit_poc", test_mutation_artifact_scan_run, false },
    { "exploit_metal_field_reduce",       "Metal field_reduce_512 Regression (#226)",    "exploit_poc", test_exploit_metal_field_reduce_run, false },
    { "exploit_network_validation_bypass", "Network Selector Bypass (NVB-1..NVB-8)",     "exploit_poc", test_exploit_network_validation_bypass_run, false },
    { "exploit_half_half_nonce",         "Half-Half Nonce Key Recovery (HH-1..HH-10)", "exploit_poc", test_exploit_ecdsa_half_half_nonce_run, false },
    { "exploit_nonce_modular_bias",      "Nonce Modular Reduction Bias (NMB-1..NMB-6)","exploit_poc", test_exploit_ecdsa_nonce_modular_bias_run, false },
    { "exploit_differential_fault",      "Differential Fault RFC 6979 (DF-1..DF-8)",   "exploit_poc", test_exploit_ecdsa_differential_fault_run, false },
    // TASK-008 split: the original `exploit_eucleak_inversion` module was
    // labelled "Timing" but only ran correctness round-trips. Renamed to
    // `exploit_eucleak_inversion_correctness` (mandatory, no timing) and a
    // new `exploit_eucleak_inversion_timing` (advisory — returns 77 in the
    // borderline-noise zone, FAIL only on |t| ≥ 7) added alongside it.
    { "exploit_eucleak_inversion_correctness", "EUC-1..EUC-12 input/output equivalence on pathological scalars (no timing measurement)", "exploit_poc", test_exploit_eucleak_inversion_correctness_run, false },
    { "exploit_eucleak_inversion_timing",      "EUCLEAK timing harness — Welch t-test on rdtsc cycle counts of ct::scalar_inverse over N=1M samples; threshold |t|<4.5 PASS, |t|<7 advisory-skip (noise), |t|>=7 leak (ePrint 2024/1380 Roche/NinjaLab)", "exploit_poc", test_exploit_eucleak_inversion_timing_run, true },
    { "exploit_cross_key_nonce_reuse",    "Cross-Key Nonce Reuse (CKN-1..CKN-10)",      "exploit_poc", test_exploit_ecdsa_cross_key_nonce_reuse_run, false },
    { "exploit_schnorr_hash_order",       "Schnorr Hash Order (SHO-1..SHO-10)",         "exploit_poc", test_exploit_schnorr_hash_order_run, false },
    { "exploit_zvp_glv_dcp_multiscalar",   "ZVP-DCP GLV Multiscalar (ZVPDCP-1..8)",      "exploit_poc", test_exploit_zvp_glv_dcp_multiscalar_run, false },
    { "exploit_lattice_sieve_hnp",         "Lattice Sieve HNP Sub-bit (LSHNP-1..8)",    "exploit_poc", test_exploit_lattice_sieve_hnp_run, false },
    { "exploit_deterministic_sig_dfa",     "Det. Sig DFA RFC 6979 (DSDFA-1..8)",         "exploit_poc", test_exploit_deterministic_sig_dfa_run, false },
    { "exploit_sign_type_confusion",       "Type Confusion k-Reuse (STCK-1..10)",        "exploit_poc", test_exploit_sign_type_confusion_kreuse_run, false },
    { "exploit_ros_concurrent_schnorr",    "ROS Concurrent Schnorr (ROS-1..10)",         "exploit_poc", test_exploit_ros_concurrent_schnorr_run, false },
#if SECP256K1_HAS_FROST
    { "exploit_frost_weak_binding",        "FROST Weak Binding (FWB-1..8)",              "exploit_poc", test_exploit_frost_weak_binding_run, false },
#endif // SECP256K1_HAS_FROST
    { "exploit_blind_spa_cmov_leak",       "Blind SPA & cmov Leak (BSPA-1..12)",        "exploit_poc", test_exploit_blind_spa_cmov_leak_run, false },
    { "exploit_ectester_point_validation", "ECTester Point Validation (ECT-1..18)",     "exploit_poc", test_exploit_ectester_point_validation_run, false },
    { "exploit_ros_dimensional_erosion",   "ROS Dimensional eROS (RDE-1..12)",          "exploit_poc", test_exploit_ros_dimensional_erosion_run, false },
    { "exploit_ecdsa_batch_verify_rand",   "ECDSA Batch Verify Rand (BVR-1..16)",      "exploit_poc", test_exploit_ecdsa_batch_verify_rand_run, false },
    { "exploit_bip324_aead_forgery",       "BIP-324 AEAD Forgery (BAF-1..15)",          "exploit_poc", test_exploit_bip324_aead_forgery_run, false },
#if SECP256K1_HAS_FROST
    { "exploit_frost_rogue_key",           "FROST Rogue-Key Attack (FRK-1..12)",        "exploit_poc", test_exploit_frost_rogue_key_run, false },
#endif // SECP256K1_HAS_FROST
    { "exploit_musig2_partial_forgery",    "MuSig2 Partial Forgery (MPF-1..10)",        "exploit_poc", test_exploit_musig2_partial_forgery_run, false },
#if SECP256K1_HAS_ADAPTOR
    { "exploit_adaptor_extraction",        "Adaptor Extraction Soundness (ASE-1..12)",  "exploit_poc", test_exploit_adaptor_extraction_soundness_run, false },
#endif // SECP256K1_HAS_ADAPTOR
    { "exploit_ecdh_twist_injection",      "ECDH Twist Injection (ETP-1..12)",          "exploit_poc", test_exploit_ecdh_twist_injection_run, false },
    { "exploit_schnorr_batch_inflation",   "Schnorr Batch Inflation (SBI-1..12)",       "exploit_poc", test_exploit_schnorr_batch_inflation_run, false },

    // ===================================================================
    // Section 9 (continued): Orphan PoCs wired 2026-04-17 — close the gap
    // between on-disk audit/test_exploit_*.cpp files and registered modules
    // per the Conversion Standard in docs/EXPLOIT_BACKLOG.md.
    // ===================================================================
#if SECP256K1_HAS_WALLET
    { "exploit_bip32_child_key_attack",    "BIP-32 Child Key Attack",                   "exploit_poc", test_exploit_bip32_child_key_attack_run, false },
#endif // SECP256K1_HAS_WALLET
    { "exploit_boundary_sentinels",        "ABI Boundary Sentinel / OOB Detection",     "exploit_poc", test_exploit_boundary_sentinels_run, false },
    { "exploit_buff_kr_ecdsa",             "BUFF KR-ECDSA Binding (ePrint 2021/1514)",  "exploit_poc", test_exploit_buff_kr_ecdsa_run, false },
    { "exploit_ecdsa_affine_nonce_rel",    "ECDSA Affine Nonce Relation Attack",        "exploit_poc", test_exploit_ecdsa_affine_nonce_relation_run, false },
    { "exploit_ecdsa_r_overflow",          "ECDSA Large-r Verify Bug (Stark Bank class)", "exploit_poc", test_exploit_ecdsa_r_overflow_run, false },
    { "exploit_ecdsa_sign_sentinels",      "ECDSA Sign Sentinel / Boundary Inputs",     "exploit_poc", test_exploit_ecdsa_sign_sentinels_run, false },
    { "exploit_eip712_kat",                "EIP-712 Typed Structured Data KAT",         "exploit_poc", test_exploit_eip712_kat_run, false },
    { "exploit_ellswift_bad_scalar_ecdh",  "ElligatorSwift Bad-Scalar ECDH",            "exploit_poc", test_exploit_ellswift_bad_scalar_ecdh_run, false },
    { "exploit_ellswift_xdh_overflow",     "ElligatorSwift xDH Overflow",               "exploit_poc", test_exploit_ellswift_xdh_overflow_run, false },
#if SECP256K1_HAS_FROST
    { "exploit_frost_identifiable_abort",  "FROST Identifiable Abort (ePrint 2022/550)", "exploit_poc", test_exploit_frost_identifiable_abort_run, false },
#endif // SECP256K1_HAS_FROST
    { "exploit_hash_algo_sig_isolation",   "Hash-Algorithm vs Signature Scheme Isolation", "exploit_poc", test_exploit_hash_algo_sig_isolation_run, false },
    { "exploit_minerva_cve_2024_23342",    "Minerva CVE-2024-23342 Regression",         "exploit_poc", test_exploit_minerva_cve_2024_23342_run, false },
    { "exploit_musig2_byzantine_multi",    "MuSig2 Byzantine Multi-Party",              "exploit_poc", test_exploit_musig2_byzantine_multiparty_run, false },
    { "exploit_rfc6979_minerva_amplified", "RFC 6979 Minerva-Amplified Bias",           "exploit_poc", test_exploit_rfc6979_minerva_amplified_run, false },
    { "exploit_scalar_mul",                "Point::scalar_mul Edge Cases (SM-1..SM-12)", "exploit_poc", test_exploit_scalar_mul_run, false },
    { "exploit_schnorr_nonce_reuse",       "Schnorr Nonce Reuse Key Recovery",          "exploit_poc", test_exploit_schnorr_nonce_reuse_run, false },

    // ===================================================================
    // Section 10: Math Invariants — SafeGCD & Nonce Edge Cases
    // ===================================================================
    { "exploit_safegcd_divsteps",  "SafeGCD/Bernstein-Yang divstep count + correctness (SGD-1..11)", "math_invariants", test_exploit_safegcd_divsteps_run, false },
    { "exploit_nonce_injection",   "RFC 6979 nonce edge cases: null/zero/n/n-1/det (NIN-1..15)",    "protocol_security", test_exploit_custom_nonce_injection_run, false },
    { "exploit_jni_retval_ignored", "JNI Return-Value Ignored: sha256/hash160/tagged_hash/negate (RVI-1..8)", "exploit_poc", test_exploit_jni_retval_ignored_run, false },
    { "exploit_dark_skippy_exfil",         "Dark Skippy Nonce Exfiltration: RFC6979/aux_rand anti-grinding (DS-1..8) — ePrint 2024/1225",         "exploit_poc", test_exploit_dark_skippy_exfil_run, false },
#if SECP256K1_HAS_ZK
    { "exploit_fiat_shamir_frozen_heart",  "Frozen Heart: ZK Fiat-Shamir incomplete binding (FH-1..10) — ePrint 2022/411",                       "exploit_poc", test_exploit_fiat_shamir_frozen_heart_run, false },
#endif // SECP256K1_HAS_ZK
    { "exploit_hertzbleed_scalar_blind",   "Hertzbleed Scalar Blinding: Hamming-weight oracle + aux_rand mitigation (SB-1..9) — ePrint 2022/823",  "exploit_poc", test_exploit_hertzbleed_scalar_blind_run, false },
    { "exploit_thread_unsafe_lazy_init",   "Thread-safe gen_fb_table lazy init: std::once_flag regression (TIR-1..5)",                             "exploit_poc", test_exploit_thread_unsafe_lazy_init_run, false },
    { "regression_z_fe_nonzero",           "z_fe_nonzero | vs & correctness regression (ZFN-1..6)",                                                 "math_invariants", test_regression_z_fe_nonzero_run, false },
    { "regression_cuda_pool_cap",          "CUDA pool minimum-capacity rounding regression (CAP-1..4)",                                              "math_invariants", test_regression_cuda_pool_cap_run, false },
    { "regression_musig2_verify",          "musig2_partial_verify OOB + infinity-nonce regression (MVV-1..6)",                                      "math_invariants", test_regression_musig2_verify_run, false },
    { "regression_bip324_session",         "Bip324Session sk-leak + destructor secure-erase regression (BPS-1..8)",                                   "memory_safety",  test_regression_bip324_session_run, false },
    { "regression_exception_erase",        "Exception-path sk/ek/entropy leakage in C ABI layer (EPE-RAII+EPE-1..12)",                               "memory_safety",  test_regression_exception_erase_run, false },
    { "regression_segwit_hash160_decouple","P2WPKH validate hash160 decoupled from BIP-352 — no-LTO link regression (SHD-1..3)",                     "math_invariants", test_regression_segwit_hash160_decouple_run, false },
    // ===================================================================
    // Section 11: Quality Audit Fixes (2026-04-27 Comprehensive Report)
    // ===================================================================
    { "exploit_recoverable_sign_ct",         "C ABI recovery signing CT path (RCTX-1..8) — C-1 fix 2026-04-27",              "exploit_poc",   test_exploit_recoverable_sign_ct_run, false },
    { "exploit_pippenger_batch_regression",  "Pippenger batch verify regression guard (PIPBATCH-1..8) — M-6 2026-04-27",     "exploit_poc",   test_exploit_pippenger_batch_regression_run, false },
    { "exploit_eth_signing_ct",              "Ethereum signing CT path (ETHCT-1..8) — B-01 fix 2026-04-27",                  "exploit_poc",   test_exploit_eth_signing_ct_run, false },
#if SECP256K1_HAS_WALLET
    { "exploit_wallet_sign_ct",              "Wallet sign_hash CT path (WALCT-1..8) — B-02 fix 2026-04-27",                  "exploit_poc",   test_exploit_wallet_sign_ct_run, false },
#endif // SECP256K1_HAS_WALLET
    { "exploit_monolith_split",              "ufsecp_impl.cpp unity-build split integrity (MONO-1..12) — B-04 2026-04-27",   "exploit_poc",   test_exploit_monolith_split_run, false },
    { "exploit_gpu_secret_erase",            "GPU secret erase + batch sign partial (B08-1..4, B09-1..5) — B-08/B-09 2026-04-27", "exploit_poc", test_exploit_gpu_secret_erase_run, false },
    { "exploit_libsecp_eckey_api",           "libsecp256k1 EC key API compat (ECKEY-1..17) — L-01 2026-04-27",                   "differential", test_exploit_libsecp_eckey_api_run, false },
    { "exploit_bitcoin_core_rgrinding",      "Bitcoin Core R-grinding nonce pattern (RGRIND-1..8) — BC-01 2026-04-27",           "differential", test_exploit_bitcoin_core_rgrinding_run, false },
    // Section 12: Upstream libsecp256k1 test parity (2026-04-28 gap closure)
    // ===================================================================
    { "exploit_pubkey_cmp",                  "Pubkey comparison ordering (GAP-3) — upstream run_pubkey_comparison 2026-04-28",   "exploit_poc",  test_exploit_pubkey_cmp_run, false },
    { "exploit_pubkey_sort",                 "Pubkey sort + MuSig2 ordering (GAP-4) — upstream run_pubkey_sort 2026-04-28",      "exploit_poc",  test_exploit_pubkey_sort_run, false },
    { "exploit_alloc_bounds",                "Allocation boundary batch verify (GAP-1) — upstream run_scratch_tests 2026-04-28", "exploit_poc",  test_exploit_alloc_bounds_run, false },
    { "exploit_hsort",                       "Heap sort / batch ordering (GAP-2) — upstream run_hsort_tests 2026-04-28",         "exploit_poc",  test_exploit_hsort_run, false },
    { "exploit_wnaf",                        "wNAF window decomposition boundaries (GAP-5) — upstream run_wnaf_tests 2026-04-28","exploit_poc",  test_exploit_wnaf_run, false },
    { "exploit_int128",                      "128-bit arithmetic field boundaries (GAP-7) — upstream run_int128_tests 2026-04-28","exploit_poc", test_exploit_int128_run, false },
    { "exploit_scratch",                     "Scratch allocator risk surface — upstream run_scratch_tests 2026-04-28",            "exploit_poc",  test_exploit_scratch_run, false },
    { "exploit_xoshiro",                     "xoshiro256** PRNG context randomization — upstream run_xoshiro256pp_tests 2026-04-28","exploit_poc",test_exploit_xoshiro_run, false },
    { "exploit_cross_protocol_kreuse",       "Cross-Protocol Key Reuse: MuSig2+FROST+ECDSA same sk (CPK-1..5) — Original 2026-04-28", "exploit_poc", test_exploit_cross_protocol_kreuse_run, false },
    { "exploit_tagged_hash_ext",             "BIP-340 Tagged SHA-256 Length Extension (TAGEXT-1..5) — Original 2026-04-28",           "exploit_poc", test_exploit_tagged_hash_ext_run, false },
    { "exploit_wnaf_cache_ampl",             "wNAF Window-18 Cache Amplification 8× (WCACHE-1..5) — Original 2026-04-28",            "exploit_poc", test_exploit_wnaf_cache_ampl_run, false },
    { "exploit_musig2_fingerprint_collision","MuSig2 KeyAgg Fingerprint Collision (FPC-1..6) — Original 2026-04-28",                  "exploit_poc", test_exploit_musig2_fingerprint_collision_run, false },
    { "exploit_blinding_recovery_hnp",       "Context Blinding Recovery via HNP (BLIND-1..7) — Original 2026-04-28",                  "exploit_poc", test_exploit_blinding_recovery_hnp_run, false },
    { "exploit_shim_noncefp_bypass",         "Shim noncefp Callback Bypass: callback silently ignored (NONCEFP-1..5) — Original 2026-04-28", "exploit_poc", test_exploit_shim_noncefp_bypass_run, false },
    { "exploit_encoding_memory_corruption",  "Encoding Memory Corruption: DER/field/pubkey adversarial inputs (ENCORR-1..6) — Original 2026-04-28", "exploit_poc", test_exploit_encoding_memory_corruption_run, false },
    { "exploit_batch_verify_malleability",   "Batch Verify Malleability: order/dup/poison/ECDSA correctness (BVM-1..6) — Original 2026-04-28", "exploit_poc", test_exploit_batch_verify_malleability_run, false },
    { "exploit_thread_local_blinding",       "Thread-Local Blinding Race: shared ctx concurrent randomize+sign (TLB-1..4) — Original 2026-04-28", "exploit_poc", test_exploit_thread_local_blinding_run, false },
    { "exploit_hedged_return_value",         "Hedged Sign Return Silence: fail-closed zero-sig invariant (HEDGED-1..4) — Original 2026-04-28", "exploit_poc", test_exploit_hedged_return_value_run, false },
    { "exploit_gpu_memory_safety",           "GPU Kernel Memory Safety: NULL/invalid API boundary (GPU-1..5) — Original 2026-04-28", "exploit_poc", test_exploit_gpu_memory_safety_run, true },
    { "exploit_rs_zero_check",               "ECDSA r,s Zero Check Gap: CVE-2022-39272-class rejection (RZERO-1..5) — Original 2026-04-28", "exploit_poc", test_exploit_rs_zero_check_run, false },
#if SECP256K1_HAS_BIP352
    { "exploit_bip352_address_collision",    "BIP-352 Address Collision: domain separation collision resistance (SP-1..4) — Original 2026-04-28", "exploit_poc", test_exploit_bip352_address_collision_run, false },
#if SECP256K1_HAS_LTC_SP
    { "ltcsp_isolation",                   "LTC-SP cross-chain isolation: LTCSP/ tags prevent BTC↔LTC replay + roundtrip", "exploit_poc", test_exploit_ltcsp_isolation_run, false },
#if SECP256K1_HAS_BIP352 && SECP256K1_HAS_LTC_SP
    { "sp_scanner_parity",                 "SilentPaymentScanner + LtcSpScanner parity: scan_tx == scan_batch, cross-chain isolation", "exploit_poc", test_exploit_sp_scanner_parity_run, false },
#endif
#endif
#endif // SECP256K1_HAS_BIP352
    // Section 13: BUG-001..008 fixes (2026-04-28 full audit)
    // ===================================================================
    { "exploit_bug001_addr_overflow",    "BUG-001/007: ufsecp_addr_* off-by-one overflow + p2sh null (AOF-1..15) — 2026-04-28", "exploit_poc", test_exploit_bug001_addr_overflow_run, false },
    { "exploit_bug002_recovery_ct",      "BUG-002: recovery.cpp CT recid overflow check (RCT-1..8) — 2026-04-28",               "exploit_poc", test_exploit_bug002_recovery_ct_run, false },
    { "exploit_bug003_normalize_ct",     "BUG-003/008: ECDSASignature::normalize() CT path (NCT-1..8) — 2026-04-28",            "exploit_poc", test_exploit_bug003_normalize_ct_run, false },
    { "exploit_bug004_batch_failclosed", "BUG-004 + Guardrail #4: batch fail-closed + zero-sig ABI checks (BFC-1..9) — 2026-05-01", "exploit_poc", test_exploit_bug004_batch_failclosed_run, false },
    // Section 14: 2026-05-01 security audit fixes (shim layer)
    // ===================================================================
    { "exploit_shim_der_bip66",         "HIGH-2/3: shim DER parser BIP-66 negative-int + trailing-bytes (DER66-1..8) — 2026-05-01", "exploit_poc", test_exploit_shim_der_bip66_run, true },
    { "exploit_shim_musig_secnonce",    "CRIT-1: shim MuSig2 secnonce reuse key-leak prevention (MSN-1..6) — 2026-05-01",           "exploit_poc", test_exploit_shim_musig_secnonce_run, true },
    // advisory=true: in UNIFIED mode the test returns ADVISORY_SKIP_CODE (77)
    // because it requires the shim's secp256k1.h API; standalone build covers it.
    { "exploit_shim_musig_ka_cap",      "RED-TEAM-009: ka_put DoS-cap fail-closed — pubkey_agg returns 0 at session limit",            "exploit_poc", test_exploit_shim_musig_ka_cap_run,    true  },
    { "exploit_shim_recovery_null_arg", "SHIM-005: secp256k1_ecdsa_sign_recoverable NULL arg fail-closed (REC-NULL-1..4)",                "exploit_poc", test_exploit_shim_recovery_null_arg_run, true },
    // === 2026-05-01 Red Team Audit Fixes — advisory=true: shim not linked in unified runner ===
    { "test_exploit_musig_unknown_signer",       "MuSig2 partial_sign with unknown signer key (MUS-1..5) — 2026-05-01",                         "exploit_poc", test_exploit_musig_unknown_signer_run,       true },
    // advisory=true: the test uses #ifndef STANDALONE_TEST to gate shim-header-dependent code;
    // inside unified_audit_runner (where STANDALONE_TEST is never defined) it always returns
    // ADVISORY_SKIP_CODE(77). Run the standalone CTest target for functional CFB coverage.
    { "test_exploit_context_flag_bypass",        "libsecp256k1 shim context flag enforcement v0.6+ semantics (CFB-1..9) — 2026-05-01",         "exploit_poc", test_exploit_context_flag_bypass_run,        true },
    // advisory=true: the test reads src/metal/shaders/secp256k1_extended.h
    // via a relative path. Linux CI runners that build without Metal sources
    // (or that run the binary from a different cwd than the repo root) will
    // not find the file and the test correctly returns ADVISORY_SKIP_CODE(77).
    // The macOS audit job verifies the actual Metal source content.
    { "test_exploit_metal_schnorr_aux_rand",     "Metal Schnorr batch aux_rand uses private key CRITICAL-1 (MA-1..4) — 2026-05-01",             "exploit_poc", test_exploit_metal_schnorr_aux_rand_run,     true },
    { "test_exploit_metal_batch_failclosed",     "Metal batch sign ignored return + non-CT path CRITICAL-2+HIGH-1 (MB-1..6) — 2026-05-01",     "exploit_poc", test_exploit_metal_batch_failclosed_run,     true },
#if SECP256K1_HAS_BIP352
    { "test_exploit_gpu_bip352_key_erase",       "GPU BIP-352 scan key not zeroed before device memory free HIGH-3 (BK-1..8) — 2026-05-01",   "exploit_poc", test_exploit_gpu_bip352_key_erase_run,       false },
#endif // SECP256K1_HAS_BIP352
    { "test_exploit_metal_ecdh_key_erase",       "Metal ECDH batch private key not erased from shared buffer HIGH-2+LOW-5 (ME-1..5) — 2026-05-01", "exploit_poc", test_exploit_metal_ecdh_key_erase_run,  false },
    { "test_exploit_opencl_runner_key_erase",    "OpenCL audit runner d_priv/d_scalar not zeroed before release Q-01/02/03 (OCR-1..8) — 2026-05-02", "exploit_poc", test_exploit_opencl_runner_key_erase_run, true },
    { "test_exploit_ecdsa_fast_path_isolation",  "ecdsa.cpp fast path isolation: public APIs must use ct::ecdsa_sign (FPI-1..10) — 2026-05-02",       "exploit_poc", test_exploit_ecdsa_fast_path_isolation_run, false },
    // === 2026-05-01 Red Team Audit Round 3 (P-01..P-09) ===
    // Shim not linked in unified runner — _run() returns ADVISORY_SKIP_CODE (77).
    // Actual SPC-1..10 checks run via test_exploit_shim_pubkey_ct_standalone CTest target.
    { "exploit_shim_pubkey_ct",                 "P-01/02/03: shim pubkey_create/keypair CT generator mul + key rejection (SPC-1..10) — 2026-05-01", "exploit_poc", test_exploit_shim_pubkey_ct_run, true },
    // === 2026-05-02 Bitcoin Core PR Security Audit Fixes ===
    // (forward declarations at top of file)
    { "regression_schnorr_ct_arithmetic",  "Schnorr s=k+e*d uses ct:: arithmetic, r==all-zeros rejected (HIGH-03, HIGH-06) — 2026-05-02", "exploit_poc", test_regression_schnorr_ct_arithmetic_run,  false },
    { "regression_musig2_zero_psig",       "musig2_partial_sign degenerate zero psig → UFSECP_ERR_INTERNAL (CRIT-03) — 2026-05-02",       "exploit_poc", test_regression_musig2_zero_psig_run,         false },
    { "regression_gpu_key_erase_raii",     "GPU key material erased on all exit paths: CUDA RAII + OpenCL pubkey-first + scalar buffer zero (CRIT-01, HIGH-01, HIGH-02, HIGH-04) — 2026-05-02", "memory_safety", test_regression_gpu_key_erase_raii_run, true },
#if SECP256K1_HAS_BIP352
    { "regression_bip352_ct_varbase",      "BIP-352 scan kernel uses CT variable-base scalar mul for scan_k, byte-exact vs independent CPU oracle at every 64-bit limb boundary (CRIT-02) — 2026-05-02, repaired 2026-07 (issue #335 acceptance repair)", "ct_analysis",  test_regression_bip352_ct_varbase_run,        false },
    // 2026-07-15 acceptance-repair: SEC-002 was forward-declared 2026-05-12
    // but never registered here — orphan module. Guarded like its BIP-352
    // siblings below: real _run() when SECP256K1_HAS_BIP352, mirrored
    // ADVISORY_SKIP_CODE(77) stub in feature_run_stubs_unified.cpp otherwise.
    { "regression_opencl_bip352_scan_key_boundary", "SEC-002: BIP-352 GPU scan private key must use parse_bytes_strict_nonzero (Scalar::from_bytes silently reduces mod n: scan_key==n becomes 0, n+1 becomes 1) — boundary rejection at n/n+1/0/0xFF..FF, valid key accepted (SKB-1..5)", "memory_safety", test_regression_opencl_bip352_scan_key_boundary_run, false },
    // issue #335 acceptance repair (2026-07): GPU BIP-352 multi-spend-key
    // scan wiring (previously compiled/CTest-only, never registered here)
    // + the two new bug-to-CAAS PoCs for the P0 limb-reversal bug and the
    // multi-spend ABI-overlap/fail-open hazards fixed in the same repair.
    { "gpu_bip352_scan",                    "GPU BIP-352 scan + multi-spend-key coverage: CPU plan, single/multi-spend GPU dispatch, byte-exact independent-oracle cross-check, legacy/multispend(n_spend=1) parity (SW-BIP352-*) — issue #335", "differential", test_gpu_bip352_scan_run, false },
    { "exploit_gpu_bip352_scalar_limb_order", "P0 GPU BIP-352 scan key limb-order reversal in ct_scalar_mul_varbase: static regression guard + boundary-bit byte-exact oracle cross-check + wallet-scan-miss impact PoC (LO-1..N, IM-1..2) — issue #335", "exploit_poc", test_exploit_gpu_bip352_scalar_limb_order_run, false },
    { "exploit_gpu_bip352_multispend_failclosed", "GPU BIP-352 multi-spend ABI overlap rejection + OpenCL/CUDA fail-closed output on error (FC-1..11) — issue #335 acceptance repair", "exploit_poc", test_exploit_gpu_bip352_multispend_failclosed_run, false },
    // issue #335 round 3 (OpenCL track, 2026-07-16): full evidence bundle at
    // benchmarks/github_issue_335/opencl_round3_evidence/README.md.
    // Complements exploit_gpu_bip352_multispend_failclosed directly above:
    // that file's SW-FI-E2E case exercises exactly ONE OpenCL control-call
    // site (clFinish) end-to-end; this file exercises all 18 documented
    // sites (queue-info, both work-group-info queries, all 11
    // clSetKernelArg calls across both kernels, both launches, finish,
    // readback) individually, each through a real dispatch via the public
    // C ABI -- not a generic fi_call() probe. Not a duplicate: the two files
    // are deliberately different granularity (impact PoC vs exhaustive
    // per-site fail-closed verification) and are both required.
    { "exploit_opencl_bip352_control_call_failclosed", "OpenCL BIP-352 multi-spend: every one of the 18 control-call sites (queue/WG-info queries, all clSetKernelArg calls, both launches, finish, readback) fails closed under a real end-to-end dispatch, individually armed — issue #335 round 3", "exploit_poc", test_exploit_opencl_bip352_control_call_failclosed_run, false },
#endif // SECP256K1_HAS_BIP352
    // issue #335 round 3 (OpenCL track, 2026-07-16): release-artifact symbol
    // hygiene -- proves the 4 OpenCL BIP-352 fault-injection hook functions
    // (test-only attack surface fixed by gating them behind
    // SECP256K1_BUILD_FAULT_INJECTION_TESTS, see gpu_backend_opencl.cpp) are
    // genuinely absent from this binary's own static AND dynamic symbol
    // tables. No BIP-352 feature dependency (pure nm/self-exe inspection).
    { "regression_opencl_bip352_faultinject_symbols_absent", "SAS-1..3: OpenCL BIP-352 fault-injection test hooks (ufsecp_test_opencl_bip352_*) are compiled out of every normal build and absent from the running binary's static (nm) and dynamic (nm -D) symbol tables — issue #335 round 3", "security_gate", test_regression_opencl_bip352_faultinject_symbols_absent_run, false },
    // issue #335 round 3 (OpenCL track, 2026-07-16): systemic OpenCL kernel-
    // resolver fix — ensure_frost_kernel/ensure_hash160_kernel/
    // ensure_zk_kernels/ensure_bip324_kernels/ensure_bip352_kernel all now
    // share resolve_opencl_kernel() instead of their own CWD-only search
    // paths; resolve_opencl_kernel() itself gained a walk-up-from-CWD
    // fallback. Round 9 (2026-07-19): fixed RCU-3's own CWD-dependent
    // bootstrap (newly caught by round 8's repaired dual-CWD gate on its
    // first-ever clean run); extended RCU coverage to the 3 previously-
    // untested loaders (BIP-352, ZK, BIP-324, RCU-4..6); added RCU-7 proving
    // the explicit UFSECP_OPENCL_KERNEL_DIR override now fails closed (no
    // fallthrough) instead of silently degrading to weaker strategies;
    // resolver gained a compile-time install-prefix-baked production
    // discovery strategy (gpu_backend_opencl.cpp Strategy 2,
    // src/gpu/CMakeLists.txt). Always compiles, runtime advisory-skips
    // without an OpenCL device.
    { "regression_opencl_kernel_resolver_unrelated_cwd", "RCU-1..8: OpenCL kernel-source resolver (5 loaders: BIP-352/FROST/hash160/ZK/BIP-324) resolves correctly from an unrelated CWD (out-of-tree build dirs, CTest WORKING_DIRECTORY==repo-root), honors UFSECP_OPENCL_KERNEL_DIR for an installed-layout simulation, fails closed (no fallthrough) on an invalid explicit override, covers every admitted loader (round 9), and proves the production (no-override) path survives a GENUINE relocated `cmake --install` (RCU-8, POSIX-only, round 10)", "differential", test_regression_opencl_kernel_resolver_unrelated_cwd_run, false },
    // === 2026-05-04 Performance Review Security + Correctness Fixes ===
    { "signing_ct_scalar_correctness_regression", "CT signing scalar correctness: gen-mul, inv, cswap, Pippenger, BatchVerify (PRF-1..8)", "exploit_poc", test_regression_signing_ct_scalar_correctness_run, false },
    // === 2026-05-05 Full Red-Team Audit Regression Guards ===
    // CPU-testable regressions: P1-5 (double-normalize removed), P2-3 (r==0 check),
    // P0-3 (ct_ecdsa_sign_verified actually verifies), P0-2 (low-S correctness).
    { "abi_recoverable_schnorr_ct_regression", "ABI recid+recov+schnorr_verified CT regression guards", "exploit_poc", test_exploit_abi_recoverable_schnorr_ct_regression_run, false },
    // === 2026-05-05 Bug Bounty Red-Team Regression Guards ===
    // C1: OCL recovery scalar_is_even→scalar_is_low_s  C2: non-CT nonce k*G
    // C3: FROST n_signers<threshold  C4: FROST signing share strict_nonzero
    // H1: GPU BIP32 depth overflow  H3: shim secp256k1_ecdsa_sign_recoverable ctx_can_sign
#if SECP256K1_HAS_FROST
    { "frost_ocl_shim_bip32_ct_regression", "FROST+OCL+shim+BIP32 CT regression guards", "exploit_poc", test_exploit_frost_ocl_shim_bip32_ct_regression_run, false },
#endif // SECP256K1_HAS_FROST
    { "musig2_nonce_erasure_le32_ecdh", "MuSig2 secnonce/nonce erasure + LE32 round-trip + ECDH Y-parity prefix", "memory_safety", test_exploit_musig2_nonce_erasure_le32_ecdh_run, false },
    { "regression_pippenger_stale_used", "Pippenger used[] not cleared per-window — stale bits corrupt MSM for n>=48 (BUG-01, PIP-R1..R7)", "math_invariants", test_regression_pippenger_stale_used_run, false },
    { "regression_schnorr_batch_short_weights", "Schnorr batch verify with 128-bit BIP-340 randomizers (a_0=1): single-invalid and equal-weight cancelling pairs rejected, weight shape and seed binding", "protocol_security", test_regression_schnorr_batch_short_weights_run, false },
    { "regression_negate_inplace_generator_flag", "negate_inplace must clear is_generator_ — (-G).scalar_mul(k) == -(k*G), not k*G via the fixed-base path (B1, NEG-1..5)", "math_invariants", test_regression_negate_inplace_generator_flag_run, false },
    { "regression_recover_rplus_n_overflow", "ECDSA recover rejects r >= (p-n) in the recid&2 branch — else r+n wraps mod p to a different x and returns a bogus pubkey as success vs upstream's 0 (bbhunt-001, REC-1..4)", "math_invariants", test_regression_recover_rplus_n_overflow_run, false },
    { "regression_ct_glv_make_v_branchless", "ct::scalar_mul uses branchless ct_glv_make_v (no secret if(k_neg) branch on the ECDH/ellswift/tweak_mul path) and stays numerically identical to the variable-time reference (CT-CRYPTO-001, CT-GLV-1..3)", "ct_analysis", test_regression_ct_glv_make_v_branchless_run, false },
#if SECP256K1_HAS_FROST
    { "exploit_frost_secret_share_ct",   "FROST DKG share.value processed with ct::generator_mul not variable-time scalar_mul (SEC-01, FROST-CT1..5)", "ct_analysis",    test_exploit_frost_secret_share_ct_run,    false },
#endif // SECP256K1_HAS_FROST
    { "regression_comb_gen_lockfree",    "comb_gen_mul/ct lock-free after once_flag init: no mutex on read path (CRIT-01, COMB-LF1..6)", "math_invariants", test_regression_comb_gen_lockfree_run,     false },
    // === CT timing regression: V-01 fast::Scalar operator* on secrets ===
    { "ct_fast_scalar_v01_timing", "V-01: fast::Scalar operator* banned on secret material — Welch t-test on ECDSA sign with HW=1 vs HW=80 keys", "ct_analysis", test_regression_ct_fast_scalar_v01_run, true },
    { "schnorr_abi_edge_cases", "TQ-005: Schnorr BIP-340 ABI edge cases — r==0, r>=p, s==0, s>=n, wrong-msg, NULL args all rejected", "exploit_poc", test_regression_schnorr_abi_edge_cases_run, false },
    { "regression_ct_mixed_add_magnitude", "CA-mixed-add: point_add_mixed_complete FE52 magnitude contract — normalize_weak X1/Y1 guard, 2G+3G=5G, blinded==unblinded, ct vs fast recover", "math_invariants", test_regression_ct_mixed_add_magnitude_run, false },
    // P2-TEST-003: advisory=true — test verifies ct/fast field arithmetic parity which
    // is always identical in Release builds. The sanitizer guard bug only manifests
    // in TSan/ASan builds; this Release-build test cannot detect the guarded regression.
    { "regression_ct_sanitizer_detection", "2026-05-14: Clang sanitizer macro detection — ct field_add/sub/mul/sqr vs fast parity; advisory (only catches guard regression in sanitizer builds, not Release)", "ct_analysis", test_regression_ct_sanitizer_detection_run, true },
    { "regression_field_reduce_carry", "FE64 reduce() carry propagation, both losses: the C first fold must cascade through every remaining limb (2026-05-14), and the x86-64 GAS second fold must expand the 0/1 carry to a full mask before ANDing with K — it added K&1 == 1, so a = 2^256-2^33-1 (legal, a < p) squared came out short by exactly K-1 (2026-09-06). Exact-limb KATs vs Python truth plus direct KATs on all three GAS reduction copies including their self-aliased forms", "math_invariants", test_regression_field_reduce_carry_run, false },
    { "regression_mul128_portability", "2026-06-16: 64x64->128 multiply path equivalence — portable schoolbook == __int128 == detail::mulhi64 over edge+random; guards the Windows-ARM64 (clang-cl) _umul128/mulhi64 port off the x86-only MSVC <intrin.h> intrinsic", "math_invariants", test_regression_mul128_portability_run, false },
    { "regression_shim_static_ctx", "ecf47967: g_static_ctx field alignment after PERF-005 cached_r_G addition", "math_invariants", test_regression_shim_static_ctx_run, true },
    // === 2026-05-11 Security audit regression guards (CT-001, CT-006, RT-011, SHIM-001, SHIM-010, SHIM-012) ===
    // advisory=true: these modules depend on the libsecp256k1 shim being linked.
    // On GitHub CI (shim absent) the stubs return ADVISORY_SKIP_CODE (77).
    // The advisory flag MUST match the stub behaviour — false would falsely claim mandatory pass.
    { "regression_ellswift_ct_path",           "CT-001: ellswift_create routes through ct::generator_mul — deterministic encoding, XDH round-trip, zero/null key rejection", "ct_analysis",    test_regression_ellswift_ct_path_run,           true },
    { "regression_musig2_nonce_strict",        "CT-006: MuSig2 k1/k2 nonces via parse_bytes_strict_nonzero — non-zero R1/R2 commitments, distinct nonces per extra_input",  "ct_analysis",    test_regression_musig2_nonce_strict_run,        true },
#if SECP256K1_HAS_WALLET
    { "regression_bip32_private_key_strict",   "RT-011: BIP-32 private_key() strict parsing — key==n → zero, key==0 → zero, valid key round-trips, HD child derivation",    "protocol_security", test_regression_bip32_private_key_strict_run, true },
#endif // SECP256K1_HAS_WALLET
    { "regression_shim_pubkey_sort",           "SHIM-012: secp256k1_ec_pubkey_sort no longer crashes via nullptr ctx — lexicographic order correctness (PST-1..4)",          "memory_safety",  test_regression_shim_pubkey_sort_run,           true },
    { "regression_shim_per_context_blinding",  "SHIM-001: per-context blinding — two contexts on same thread sign independently, unblinded ctx works, NULL seed clears",     "ct_analysis",    test_regression_shim_per_context_blinding_run,  true },
    { "regression_musig2_session_token",       "SHIM-010: MuSig2 token-keyed session map — non-zero token after agg, distinct tokens, reuse gets fresh token, 2-of-2 sign", "memory_safety",  test_regression_musig2_session_token_run,       true },
    { "regression_shim_musig_null_ctx",        "SHIM-NEW-004: NULL ctx rejected (return 0) by pubnonce_serialize/parse, nonce_agg, nonce_process (MNC-1..4)", "memory_safety",  test_regression_shim_musig_null_ctx_run,        true },
    // SEC-005/SEC-009: MuSig2 infinity nonce rejection — C++ API, no shim required.
    // advisory=false: uses C++ API + fastsecp256k1 only, no GPU/shim dependency.
    { "regression_musig2_infinity_nonce",      "SEC-005/SEC-009: musig2_start_sign_session rejects infinity R1/R2 (BIP-327 §GetSessionValues step 2); musig2_nonce_agg empty-vector guard", "protocol_security", test_regression_musig2_infinity_nonce_run, false },
    // SEC-007: MuSig2 signer_index cross-check — uses C++ API directly (no shim required).
    // advisory=false: all four sub-tests use CHECK() and are mandatory. MSI-4 asserts that
    // an empty individual_pubkeys context fail-closes (MED-3 / P1-SEC-01 closed — Rule-13 is
    // now mandatory in musig2_partial_sign; production never hits it because v1 ABI hard-fails
    // and v2 populates the pubkeys array).
    { "regression_musig2_signer_index",        "SEC-007: musig2_partial_sign validates secret_key<->signer_index (Rule 13); MSI-4 asserts that empty individual_pubkeys fail-closes (MED-3 / P1-SEC-01 closed — Rule-13 now mandatory)", "protocol_security", test_regression_musig2_signer_index_validation_run, false },
    // SEC-010: adaptor binding BIP-340 domain separation (wire format: ecdsa_adaptor_bind_v2)
#if SECP256K1_HAS_ADAPTOR
    { "regression_adaptor_binding_domain",     "SEC-010: ecdsa_adaptor_binding uses BIP-340 tagged hash (v2) — sign/verify/adapt/extract round-trips, needs_negation integrity, domain separation confirmed", "protocol_security", test_regression_adaptor_binding_domain_run, false },
#endif // SECP256K1_HAS_ADAPTOR
    // === 2026-05-11 Shim regression tests (Agent 5) ===
    // advisory=true: depend on the libsecp256k1 shim being linked.
    // On GitHub CI (shim absent) the stubs return ADVISORY_SKIP_CODE (77).
    { "exploit_shim_der_zero_r", "DER parse r=0 rejection (shim vs libsecp divergence)", "exploit_poc", test_shim_der_zero_r_run, true },
    { "exploit_shim_null_ctx",   "NULL context illegal-callback enforcement (SHIM-001/002/003)", "exploit_poc", test_shim_null_ctx_run, true },
    // === 2026-05-12 SEC-007: high-S verify divergence diagnostic ===
    // advisory=true: unified_audit_runner gets the shim stub in this CMake order.
    // The real shim-linked body is mandatory in the standalone CTest gate.
    { "regression_shim_high_s_verify", "SEC-007/SHIM-008: secp256k1_ecdsa_verify REJECTS high-S (libsecp parity, BIP-62 malleability)", "exploit_poc", test_regression_shim_high_s_verify_run, true },
    // === 2026-05-12 PERF-001/005: shim hot-path optimization correctness ===
    // advisory=true: stub in shim_run_stubs_unified.cpp returns ADVISORY_SKIP_CODE
    // when the shim is not linked into unified_audit_runner. Standalone CTest target
    // (regression_shim_perf_correctness_standalone) exercises the real shim path.
    { "regression_shim_perf_correctness", "PERF-001/005: shim_recovery is_normalized fast path + schnorr_verify raw-ptr parse — recovery roundtrip, ECDSA/Schnorr correctness (SPC-1..4)", "differential", test_regression_shim_perf_correctness_run, true  },
    // === 2026-05-12 SEC-001: MuSig2 ABI signer-index cross-validation ===
    // advisory=false: uses C ABI via ufsecp_static, no GPU dependency.
    { "regression_musig2_abi_signer_index", "SEC-001: ufsecp_musig2_partial_sign_v2 enforces privkey<->signer_index at ABI boundary — wrong index → UFSECP_ERR_BAD_KEY (SIV-1..7)", "exploit_poc", test_regression_musig2_abi_signer_index_run, false },
    // === 2026-05-24 v9 RT-001 / TASK-001: MuSig2 v1 ABI hard-fail closure ===
    // advisory=false: uses C ABI via ufsecp_static, no GPU dependency.
    // v1 partial_sign now returns UFSECP_ERR_DEPRECATED_API on every call;
    // output zeroed and secnonce erased on the reject path (fail-closed).
    { "regression_musig2_v1_partial_sign_deprecated", "v9 RT-001 / TASK-001: ufsecp_musig2_partial_sign (v1) hard-fails with UFSECP_ERR_DEPRECATED_API — closes signer-index bypass that remained in v1 after parse_musig2_keyagg left individual_pubkeys empty", "exploit_poc", test_regression_musig2_v1_partial_sign_deprecated_run, false },
    // === 2026-05-24 v9 RT-006/-007/-014/-015 / TASK-022: secret stack residue bundle ===
    // schnorr raw-key overloads erase kp.d; BIP32 derive_child uses is_zero_ct;
    // FROST derive_scalar erases SHA state; adaptor degenerate-r early return erases secrets.
    { "regression_secret_stack_residue_v9", "v9 RT-006/-007/-014/-015 / TASK-022: schnorr raw-key overload + BIP32 + FROST + adaptor — secret stack residue hardening", "differential", test_regression_secret_stack_residue_v9_run, false },
    // === 2026-05-28 read-only review: shim/bip32 secret-key erasure + strict-DER ===
    // CT-01 shim ecdsa_sign/sign_recoverable erase parsed key; SHIM-01/02 ellswift
    // create/xdh erase sk/kb on all returns; CT-02 bip32 derive_child erases il_scalar;
    // RT-02 parse_der requires exact SEQUENCE consumption. Source-scan + functional.
    { "regression_shim_seckey_erase", "2026-05-28 CT-01/SHIM-01/02/CT-02/RT-02: shim ecdsa+ellswift secret-key erasure, bip32 il_scalar erasure, strict-DER exact-SEQUENCE consumption", "differential", test_regression_shim_seckey_erase_run, false },
    // === 2026-05-13 v7 security regression guards ===
    // advisory=true: shim must be linked.
    { "regression_shim_security_v7", "v7: T-01 MuSig2 blinding scope + T-07 sig strict parse + T-08 cache memcmp + T-10 context_randomize NULL callback", "exploit_poc", test_regression_shim_security_v7_run, true },
    // advisory=false: uses C++ API + ufsecp_static, no shim/GPU dependency.
#if SECP256K1_HAS_ADAPTOR
    { "regression_adaptor_degenerate_v7", "v7: T-09 ufsecp_ecdsa_adaptor_sign degenerate output guard (R_hat/s_hat/r non-zero) + round-trip + null-arg fail-closed", "exploit_poc", test_regression_adaptor_degenerate_v7_run, false },
#endif // SECP256K1_HAS_ADAPTOR
    // === 2026-05-13 v8 security regression guards ===
    // advisory=true: depend on the libsecp256k1 shim being linked.
    { "regression_shim_security_v8", "v8: P1-SEC-NEW-001 ecdh strict privkey (Rule 11) + RED-TEAM-008 ecdsa_verify on-curve + P2-SEC-NEW-002 ecdh pubkey on-curve", "exploit_poc", test_regression_shim_security_v8_run, true },
    // === 2026-05-24 TASK-008: preallocated context API ===
    { "regression_shim_preallocated_ctx", "TASK-008: secp256k1_context_preallocated_* create/clone/destroy/size correctness", "exploit_poc", test_regression_shim_preallocated_ctx_run, true },
    // === 2026-05-24 SHIM-P3-006: R-grinding functional ===
    { "regression_shim_rgrind_functional", "SHIM-P3-006: R-grind 32 iterations produce valid distinct sigs (not byte-identical to libsecp)", "exploit_poc", test_regression_shim_rgrind_functional_run, true },
    // === 2026-05-16 CA-001: curve membership check restored in large-batch ECDSA verify ===
    // advisory=true: shim must be linked (secp256k1_ecdsa_verify_batch is shim-only).
    { "regression_ecdsa_batch_curve_check", "CA-001: secp256k1_ecdsa_verify_batch rejects invalid-curve pubkeys (y^2 != x^3+7) consistently in small-batch (n<8) and large-batch (n>=8) paths (BCK-1..6)", "exploit_poc", test_regression_ecdsa_batch_curve_check_run, true },
    // === 2026-05-16 PERF-VAR: fe52 var-time paths correctness ===
    // advisory=false: uses C++ API only, no GPU/shim dependency.
    { "regression_fe52_var_paths", "PERF-VAR: FE52 mul_var/mul_assign_var/square_var/square_inplace_var produce same results as CT paths (VAR-1..4)", "math_invariants", test_regression_fe52_var_paths_run, false },
    // === 2026-05-21 SEC-001: CT scalar_inverse zero-branch removal ===
    // advisory=true (P2-TEST-002): fix is PARTIAL — mul chain in non-int128 Fermat
    // fallback still uses fast:: (SEC-001-INCOMPLETE). Platforms without __int128
    // (WASM, MSVC 32-bit) have a VT CT scalar_inverse. Mark advisory until resolved.
    { "regression_ct_scalar_inverse_zero", "SEC-001-PARTIAL: ct::scalar_inverse zero-branch CT fix (int128 path only; non-int128 fast:: mul chain is SEC-001-INCOMPLETE); a*a^{-1}==1, (a^{-1})^{-1}==a, inverse(0)==0", "ct_analysis", test_regression_ct_scalar_inverse_zero_run, true },
    // === 2026-05-21 SEC-002/007/008/010, CT-004/005 ===
    // advisory=false: C++ API only, no shim/GPU dependency. Consolidated 2026-06-09:
    // the former regression_ct_ops_v2 (test_regression_ct_ops_2026_05_21.cpp) was a
    // byte-identical duplicate of the six fixes below + SEC-002-EXTRACT; its only unique
    // sub-test (10-random-key ecdsa_sign_verified loop) was merged into this module.
    { "regression_ct_ops", "SEC-002/007/008/010,CT-004/005,SEC-002-EXTRACT: FROST lagrange CT, batch weight non-zero, adaptor fail-closed, bip32 strict nonzero, musig2 blinded nonce, ecdsa_sign_verified direct ct:: call + schnorr_adaptor_extract ct::scalar_sub/cneg/is_zero_ct + 10-random-key sign/verify", "ct_analysis", test_regression_ct_ops_run, false },
    // === 2026-05-23 SEC-NEW-001/002, P3-SHIM-STACK, P3-BATCH-MEM ===
    // advisory=false: source-scan + C++ adaptor round-trip; no shim/GPU dependency.
    { "regression_adaptor_blinded_nonce", "SEC-NEW-001: adaptor.cpp generator_mul_blinded(k) DPA defence; SEC-NEW-002: BCH shim is_zero_ct on nonce k; P3-SHIM-STACK: kStackMsgMax 256->1024; P3-BATCH-MEM: batch vector shrink_to_fit -- source-scan + adaptor sign+adapt+verify round-trip", "ct_analysis", test_regression_adaptor_blinded_nonce_run, false },
    // === 2026-06-10 FROST-SIGN-RESIDUE ===
    // advisory=false: source-scan + schnorr keypair sign/verify round-trip; no shim/GPU dependency.
    { "regression_secret_scalar_residue_erase", "FROST-SIGN-RESIDUE: frost_sign erases secret-derived rho_ei (my_binding*ei) and lambda_s_e (lambda_i*s_i*e) carrying binding nonce ei + share s_i; schnorr_keypair_create (ct_sign.cpp + schnorr.cpp) erases d_prime private-key copy -- source-scan + keypair sign+verify round-trip", "ct_analysis", test_regression_secret_scalar_residue_erase_run, false },
    // === 2026-06-10 PRECOMPUTE-GCONTEXT-UAF ===
    // advisory=false: source-scan + concurrent reconfigure/compute smoke (no shim/GPU dependency).
    { "regression_precompute_gcontext_race", "PRECOMPUTE-GCONTEXT-UAF: g_context is shared_ptr; scalar_mul_generator/batch_scalar_mul_generator snapshot it under g_mutex so a concurrent configure_fixed_base()->g_context.reset() cannot free the table mid-read (use-after-free) -- source-scan + concurrent reconfigure/compute-vs-reference smoke", "memory_safety", test_regression_precompute_gcontext_race_run, false },
    // === 2026-06-11 SOUNDNESS-PROBE (negative-soundness gate seed) ===
    // advisory=false: forges a verifying-but-unbound adaptor pre-sig; the DLEQ MUST reject it.
    { "soundness_adaptor_dleq_forgery", "SOUNDNESS-PROBE (GHSA-c7q2): forge an ECDSA-adaptor pre-signature with log_G(R_hat) != log_T(R) that still satisfies r==R.x AND the ECDSA relation s_hat*R_hat==z*G+r*P; the Chaum-Pedersen DLEQ binding MUST reject it (else the adaptor is unbindable). The 'test the WRONG case' invariant inversion that a positive roundtrip cannot catch", "protocol_security", test_soundness_adaptor_dleq_forgery_run, false },
    // === 2026-06-11 METAMORPHIC-PROBE (positive complement to the negative-soundness gate) ===
    // advisory=false: ECDSA-adaptor C++ API only, no shim/GPU dependency.
#if SECP256K1_HAS_ADAPTOR
    { "metamorphic_adaptor", "METAMORPHIC-PROBE: positive algebraic relations that must hold across the adaptor adapt/extract transform — MR1 adapt-validity (ecdsa_verify(adapt(pre,t))==OK), MR2 extract inverts adapt (recovers +/-t), MR3 r-invariant under adapt, MR4 pre-sig != sig validity-boundary crossing, MR5 adapt determinism, MR6 witness correspondence across distinct adaptors. Complements soundness_adaptor_dleq_forgery: a structural break in adapt/extract escapes a single honest roundtrip but breaks the relation family", "protocol_security", test_metamorphic_adaptor_run, false },
#endif // SECP256K1_HAS_ADAPTOR
    // === 2026-06-11 SOUNDNESS-PROBE: SNARK-witness attestation (blind-zone #1, P1) ===
    // advisory=false: ECDSA/Schnorr-in-SNARK foreign-field witness; C++ API only.
#if SECP256K1_HAS_ZK
    { "soundness_snark_witness_attestation", "SOUNDNESS-PROBE (eprint 2025/695, GHSA-c7q2 class): ecdsa_snark_witness/schnorr_snark_witness reimplement the verify equation and their .valid flag is consumed by a SNARK circuit as ground truth. Asserts witness.valid==1 IFF the canonical ufsecp verifier accepts the SAME (msg,pubkey,sig) across forged inputs — tampered/malleable s, tampered r, non-canonical r>=p (schnorr_verify strict-rejects, the witness silent-reduces mod p), s==0, wrong message. A verifying-but-unsound attestation lets a prover attest an invalid signature", "protocol_security", test_soundness_snark_witness_attestation_run, false },
#endif // SECP256K1_HAS_ZK
    // === 2026-06-11 UAF-REGRESSION: shim MuSig2 keyagg-cache lifetime (blind-zone #4) ===
    // advisory=false: source-scan of shim_musig.cpp; no shim link required.
    { "regression_musig_keyagg_lifetime", "UAF-REGRESSION (blind-zone #4): shim_musig.cpp ka_get/ka_get_by_token returned a RAW it->second.get() from the mutex-guarded g_ka map (unique_ptr<KAEntry>), so a caller dereferenced it after unlock while a concurrent ka_remove/partial_sig_agg could free the secret-adjacent KAEntry — same unlock-then-use UAF class as PRECOMPUTE-GCONTEXT-UAF. Source-scan asserts g_ka now holds shared_ptr<KAEntry> and the accessors return a shared_ptr snapshot, never a raw .get()", "memory_safety", test_regression_musig_keyagg_lifetime_run, false },
#if SECP256K1_HAS_WALLET
    // === 2026-06-11 ENTROPY-SOURCE-INTEGRITY: BIP-39 fail-closed CSPRNG (blind-zone #5) ===
    { "regression_bip39_csprng_failclosed", "ENTROPY-SOURCE (blind-zone #5): bip39.cpp shipped a local fail-OPEN csprng_fill (returned false on /dev/urandom failure) duplicating + weakening the single canonical fail-CLOSED detail::csprng_fill (std::abort on RNG failure). Fixed to use the canonical helper; source-scan asserts no local csprng_fill + detail::csprng_fill usage; functional smoke generates+validates a CSPRNG mnemonic and a deterministic fixed-entropy one", "memory_safety", test_regression_bip39_csprng_failclosed_run, false },
    // === 2026-07-17 issue #335 acceptance repair round 5: audit source-file resolution is CWD-independent ===
    // advisory=false: [1]/[2] are self-contained (no external infra); [3] re-invokes the
    // repaired production _run() entry points from a CWD unrelated to the repo — those
    // always resolve their source now (UFSECP_SOURCE_ROOT), so this must be a hard PASS.
    { "regression_audit_source_root_cwd_independence", "CWD-INDEPENDENCE (issue #335 round 5, extended round 6): regression_bip39_csprng_failclosed / regression_nonce_candidate_erase / regression_secret_stack_residue_v9 / regression_ct_blinding_nonce_path silently reported a 0-checks PASS (a [SKIP] printf with no CHECK()) when unified_audit_runner ran from a CWD unrelated to the repo, because their source-scan resolvers were CWD-relative only; audit_ct_namespace (advisory) silently returned ADVISORY_SKIP_CODE(77) for the same reason. Fixed via a shared UFSECP_SOURCE_ROOT-aware audit_read_source_file() (audit_check.hpp) plus CHECK(!src.empty(), ...) hard-fail at every call site. [1] proves the old CWD-only walk-up genuinely fails from an unrelated CWD (fail-before anchor); [2] proves the new resolver succeeds from the identical CWD; [3] re-runs the five repaired production modules from that same unrelated CWD with stdout captured, asserting rc==0 AND no silent-skip marker in their output; [4] (standalone-only) spawns 8 real concurrent child processes racing capture_stdout() to prove its round-6 collision-safe (PID-unique) temp path never clobbers between processes — the exact false-pass Codex found (ct_blinding_nonce, round 5) plus the shared-filename race Codex found in this harness (round 6) are now both impossible. The exhaustive sweep over every OTHER mandatory module is ci/check_audit_cwd_independence.py (needs a real binary; run separately, see ci_local.sh --full)", "memory_safety", test_regression_audit_source_root_cwd_independence_run, false },
#endif // SECP256K1_HAS_WALLET
    // === 2026-06-11 RESOURCE-EXHAUSTION: batch-sign DoS count ceiling (blind-zone #15) ===
    { "regression_batch_dos_cap", "RESOURCE-EXHAUSTION (blind-zone #15): ufsecp_ecdsa_sign_batch / ufsecp_schnorr_sign_batch enforce a hard count ceiling kMaxBatchN=1<<20 BEFORE any count*size allocation, so a hostile count cannot drive an unbounded malloc/DoS. The cap existed but was untested/ungated. Asserts count>kMaxBatchN and count==0 -> BAD_INPUT (no alloc), and a small valid batch still succeeds", "memory_safety", test_regression_batch_dos_cap_run, false },
    // === 2026-06-11 VALID/INVALID coverage: live ABI reject branches never exercised ===
    { "regression_abi_invalid_reject", "VALID/INVALID COVERAGE: the 'live reject branch, no invalid-gate' wrong-accept trap. ufsecp_seckey_negate (>=n/0 -> BAD_KEY, buffer intact), ufsecp_shamir_trick + ufsecp_multi_scalar_mul (scalar>=n -> BAD_INPUT, invalid/off-curve point -> BAD_PUBKEY, n==0 -> BAD_INPUT) all have live rejection branches in src/cpu/src/impl that the blocking suite never fed an invalid input — a regression dropping the strict check (wrong-accept) would have passed every gate. Feeds each branch an invalid input + a valid control so the reject path is not vacuous", "memory_safety", test_regression_abi_invalid_reject_run, false },
    // === 2026-09-02 representation-search: table-build invariants ===
    { "regression_table_build_invariants", "ODD-MULTIPLE TABLE BUILD: the two invariants that hold every windowed scalar-mul table together, neither previously asserted. (1) WINDOW-CONSTANT AGREEMENT -- dual_scalar_mul_gen_point recodes wNAF digits at WINDOW_G while tbl_G/tbl_H are SIZED from a separate constant kDualMulWindowG; they were independently-written literals, and setting one alone indexed past the table end (segfault at window 12, and at window 13 no crash at all, just five silently wrong dual_mul results). Asserts the BEHAVIOUR, not the static_assert: a*G+b*P through the table must equal two independent scalar multiplications. (2) SHARED-Z TABLE CONTRACT -- table entries share one implied global Z built with zero inversions, so a build that lands on the wrong Z is wrong in EVERY entry by the same factor and a spot check of one entry proves nothing; walks all 16 odd multiples on BOTH the fast:: and ct:: tracks and cross-checks the two against each other. Compares canonical serialised points, so the checks survive a change of coordinate or table representation -- which is exactly what they guard", "math_invariants", test_regression_table_build_invariants_run, false },
    // === 2026-09-14 BCH 2019 Schnorr specification conformance (issue #374) ===
    { "regression_bch_schnorr_spec", "BCH 2019 SCHNORR (OP_CHECKDATASIG): the BCHN shim violated the spec it is named after, and no gate ran it -- the BCH shim builds only under SECP256K1_BCHN_SHIM_BUILD_TESTS, default OFF, which no workflow and no ci/ script ever set. (1) JACOBI(R.y)==1 was absent on BOTH sides: the signer never negated its nonce for a non-residue R.y and the verifier never applied verification step 10, so the omission concealed itself -- our verifier accepted signatures precisely because it skipped the same check BCHN applies. Over 16 fixed (key,msg) pairs only 6 had a residue R.y, so 10 of 16 signatures would have been REJECTED by BCHN and Libauth while our own verifier took all 16. (2) The RFC6979 nonce carried no BCH domain separator -- the plain ECDSA path instead of algo16 \"Schnorr+SHA256  \" -- so 0 of 16 signatures were byte-identical to BCHN/Libauth for the same key and message; now 16 of 16 are. Vectors come from an INDEPENDENT pure-Python implementation of the spec whose RFC6979 was itself cross-checked 8/8 against rfc6979_nonce_libsecp_compat with the ECDSA tag. Carries a negative control that builds the -R twin of each signature (same r, s = 2ed-s) and requires rejection: that is the direct probe for (1), and it fails 0/8 against the pre-fix shim", "standard_vectors", test_regression_bch_schnorr_spec_run, false },
    // === BCH 2019 Schnorr batch verification (issue #466) ===
    { "exploit_bch_schnorr_batch_forgery", "BCH 2019 SCHNORR BATCH FORGERY (issue #466): bch_schnorr_batch_verify checks sum a_i*(s_i*G - e_i*P_i - R_i) == O with a_0 = 1, 128-bit odd a_i bound to every (sig, msg, pubkey33) plus CSPRNG bytes, and R_i the quadratic-residue lift of r_i. Forges inputs that VIOLATE the invariant and requires rejection: a cancellation pair (s1+d, s2-d) whose unweighted error terms sum to O; one corrupted signature at every position for batch sizes 2..64 (per-entry and 3n-point MSM paths, a_0 = 1 included); wrong message, wrong key, -P; r >= p, r off the curve, and the -R twin (same r, non-residue y) a wrong-root lift would accept; s >= n and s == 0; bad prefix, x >= p, off-curve key. Mixed batches must equal the AND of single verdicts and identify must equal them entry by entry; the engine's own seed/weight functions must give a_0 = 1, odd a_i < 2^128, a digest bound to every entry byte, and fresh weights on every call with or without a caller seed", "exploit_poc", test_exploit_bch_schnorr_batch_forgery_run, false },
    { "bch_schnorr_differential", "BCH 2019 SCHNORR DIFFERENTIAL (issue #466): the optimised verifier (one dual mul, Jacobi on Y*Z, projective r*Z^2 == X -- no inversion, no sqrt) replaced the BCHN shim's verify body. Every surface -- bch_schnorr_verify on a wire key and on a parsed key, the delegating secp256k1_schnorr_verify, and ufsecp_bch_schnorr_verify -- must equal a verbatim copy of the pre-delegation shim verifier on valid signatures and 13 mutation classes (s+1, -R twin, s = 0 / n / 2^256-1, r = p / 2^256-1, r bit flip, wrong msg, wrong key, zero and random sigs), plus the eight regression_bch_schnorr_spec vectors and their twins. Batch surfaces -- secp256k1_schnorr_verify_batch (Knuth PR #826 contract: n == 0 -> 1, NULL arrays -> 0) and ufsecp_bch_schnorr_batch_verify / _identify (BAD_PUBKEY / BAD_SIG / VERIFY_FAIL, fail-closed results) -- must equal the AND of their singles", "differential", test_bch_schnorr_differential_run, false },
    // === 2026-06-11 EXTERNAL-ANCHOR KAT: defeat common-mode self-anchoring ===
    { "external_anchor_kat", "EXTERNAL-ANCHOR KAT (common-mode defence): pins ops to authorities that did NOT come from this engine. ufsecp_sha512 vs NIST FIPS 180-4 (\"\"/\"abc\") — the SHA-512 ABI was KAT-checked only vs the internal C++ impl, never the ABI; SHA-512 underlies BIP-32 HMAC. ufsecp_taproot_output_key vs the OFFICIAL BIP-341 wallet-test-vectors (scriptPubKey[0] keypath-only) — the native taproot path was self-roundtrip only; this pins H_TapTweak(P) to the BIP-341 reference", "standard_vectors", test_external_anchor_kat_run, false },
    // === 2026-05-24 DEDUP refactors (SonarCloud-driven, no security/ABI change) ===
    // advisory=false: deterministic roundtrips + tag-separation + cast-invariance.
    { "regression_dedup_refactors_2026_05_24", "DEDUP-2026-05-24: bip39 decode_bip39_words helper, sp_scanner+ltc_sp shared sp_scan_batch_impl, types.hpp to_data_cast<T> template, ellswift retry-loop helper -- invariant roundtrips proving no behavioural drift", "differential", test_regression_dedup_refactors_2026_05_24_run, false },
    // === 2026-05-21 SEC-006 ===
    { "regression_bip324_privkey_lifetime", "SEC-006: Bip324Session privkey_ raw-byte window documented; complete_handshake erases after use (full store-Scalar fix tracked SEC-006)", "memory_safety", test_regression_bip324_privkey_lifetime_run, false },
    // === 2026-05-21 SHIM-010: ndata R-grind bounded termination ===
    // advisory=true: requires shim; stub returns 77 when not linked.
    { "regression_shim_ndata_rgrind", "SHIM-010: secp256k1_ecdsa_sign ndata hedged nonce — valid sig, different ndata→different sigs, deterministic, Bitcoin Core R-grind terminates <100 iters, no-ndata path (NRG-1..5)", "exploit_poc", test_regression_shim_ndata_rgrind_run, true },
    // === 2026-05-21 P2-SEC-002/003: musig_nonce_gen seckey null + sk erase ===
    // advisory=true: requires shim; stub returns 77 when shim not linked.
    { "regression_musig2_nonce_gen_seckey", "P2-SEC-002: NULL seckey uses zero scalar (not session_id32 as HMAC key); P2-SEC-003: sk erased after nonce_gen; full 2-of-2 signing roundtrip (MNG-1..4)", "exploit_poc", test_regression_musig2_nonce_gen_seckey_run, true },
    // === 2026-05-21 P2: CT-001/002/003 + SHIM-002/003/004 ===
    // advisory=true: shim-dependent tests skip gracefully when shim not linked;
    // pure C++ CT tests (musig2_agg, hedged_nonce) always run.
    { "regression_p2_ct_shim_fixes", "CT-002: musig2_agg ct::scalar_add; CT-001: hedged_nonce fixed-iter; CT-002b: keypair_xonly is_zero_ct; CT-003: context_randomize strict parse; SHIM-002: pubkey_negate off-curve reject; SHIM-003: musig_ec_tweak_add allows tweak=0", "ct_analysis", test_regression_p2_ct_shim_fixes_run, false },
    // === MT-BATCH: first-class engine parallelism for ECDSA batch verify ===
    // advisory=false: pure C++ engine test (no shim/GPU). Asserts the threaded
    // ecdsa_batch_verify_mt returns the same boolean as serial ecdsa_batch_verify
    // for thread counts {0,1,2,4,8,64}, detects single-sig corruption at every
    // count, and propagates corruption across multi-chunk (>4096) work queues.
    { "regression_ecdsa_batch_verify_mt", "MT-BATCH: ecdsa_batch_verify_mt parity with serial ecdsa_batch_verify across thread counts + multi-chunk corruption propagation (variable-time public-data verify)", "differential", test_regression_ecdsa_batch_verify_mt_run, false },
    // === 2026-05-21 P1-SEC-001: FROST frost_sign absent signer ID ===
    // advisory=false: uses internal C++ FROST API only, no GPU/shim dependency.
    { "exploit_frost_absent_signer_id", "P1-SEC-001: frost_sign returns zero partial sig when caller ID absent from nonce_commitments signing set (FSI-1..3)", "exploit_poc", test_exploit_frost_absent_signer_id_run, false },
    // === 2026-05-21 P1-SEC-002: schnorr_sign e_hash erasure ===
    // advisory=false: uses internal C++ Schnorr API only, no GPU/shim dependency.
    { "regression_schnorr_sign_e_hash_erased", "P1-SEC-002/SEC-009: schnorr_sign now erases e_hash+e (nonce-derived BIP0340/challenge intermediates) — correctness guard: 50 sign+verify round-trips, determinism, distinct-message distinct-sig (SHE-1..4)", "ct_analysis", test_regression_schnorr_sign_e_hash_erased_run, false },
    // === 2026-05-21 P1-SEC-003: MuSig2 infinity pubnonce rejection ===
    // advisory=true: depends on libsecp256k1 shim being linked (MuSig2 C API).
    { "exploit_musig2_infinity_pubnonce", "P1-SEC-003: secp256k1_musig_pubnonce_parse rejects invalid/infinity point encodings — invalid prefix, off-curve x, NULL args (MIP-1..6)", "exploit_poc", test_exploit_musig2_infinity_pubnonce_run, true },
    // === 2026-05-21 SHIM-003/004/006/008, SEC-003, PERF-003 ===
    // advisory=true: depends on libsecp256k1 shim being linked (stub returns ADVISORY_SKIP_CODE when absent).
    { "shim_security_edge_cases", "SHIM-003/004/006/008+SEC-003+PERF-003: NULL msg msglen==0 allowed, context_clone callback, batch msglen illegal, ellswift_xdh NULL hashfp, deprecated from_compact, small-batch raw ptr", "exploit_poc", test_shim_security_edge_cases_run, true },
    // === 2026-05-21 SIZ-1..4: CT is_zero → is_zero_ct in adaptor + taproot ===
    // advisory=false: C++ API only, no shim/GPU dependency.
#if SECP256K1_HAS_ADAPTOR
    { "regression_ct_secret_is_zero", "SIZ-1..4: adaptor.cpp VT is_zero() removed before ct::scalar_inverse (T-006); taproot.cpp is_zero()→is_zero_ct() on private_key and tweaked (T-007); adaptor round-trip + taproot edge cases", "ct_analysis", test_regression_ct_secret_is_zero_run, false },
#endif
    // === 2026-05-21 RFC6979-CT: fixed 2-iteration CT nonce loop ===
    // advisory=false: C++ API only, no shim/GPU dependency.
    { "regression_rfc6979_ct_loop", "RFC6979-CT: rfc6979_nonce loop replaced with fixed 2-iteration CT path + ct::scalar_select; iteration count no longer data-dependent; correctness verified via 200 sign+verify round-trips", "ct_analysis", test_regression_rfc6979_ct_loop_run, false },
    // === 2026-05-21 PASS3-001/002: recovery parse compat + noncefp callback ===
    // advisory=true: depends on libsecp256k1 shim being linked.
    { "shim_recovery_and_noncefp", "PASS3-001/002: recoverable sig parse accepts r==0/s==0 (REC-1..4); ecdsa_sign/recoverable/schnorr_sign_custom fire illegal_callback for custom noncefp before returning 0 (NFP-1..3)", "exploit_poc", test_shim_recovery_and_noncefp_run, true },
    // === 2026-05-21 review v8: varlen sign_custom CT fixes ===
    // advisory=true: depends on libsecp256k1 shim (returns ADVISORY_SKIP_CODE when absent).
    { "regression_schnorr_varlen_ct_fixes", "VCS-1..6: sign_custom varlen path CT fixes — generator_mul_blinded, is_zero_ct on nonce/s, full stack erasure (e_hash/e/nonce_input/rand_hash/challenge_input/t_hash); correctness guard: 33/64/256/300-byte msgs, determinism, fast-path delegation", "ct_analysis", test_regression_schnorr_varlen_ct_fixes_run, true },
    // === 2026-05-21 P2-SEC-002: batch verify CSPRNG-seeded weights ===
    // advisory=false: uses C++ API only, no shim/GPU dependency.
#if SECP256K1_HAS_ADAPTOR
    { "regression_batch_csprng_seed", "P2-SEC-002: schnorr_batch_verify CSPRNG-seeded weights — adversary cannot pre-compute batch weights; correctness (BWC-1..4): large-batch valid→true, fail-closed, two-call soundness, ECDSA unchanged", "protocol_security", test_regression_batch_csprng_seed_run, false },
#endif // SECP256K1_HAS_ADAPTOR (used as proxy for adaptor module presence; batch verify always built)
    // === PERF-008: batch verify generator term uses VT path (not CT) ===
    // advisory=false: pure C++ API, no shim/GPU dependency; tests large-batch MSM path.
    { "regression_batch_gterm_vt", "PERF-008: schnorr_batch_verify g_coeff*G uses Point::generator().scalar_mul (VT) not ct::generator_mul; correctness (GTM-1..3): valid batch→true, corrupted-s→false, mismatched-pubkey→false", "protocol_security", test_regression_batch_gterm_vt_run, false },
    // === 2026-05-21 P2-CT-RT-004: adaptor_nonce fixed 2-iteration CT loop ===
    // advisory=false: C++ API only, no shim/GPU dependency.
#if SECP256K1_HAS_ADAPTOR
    { "regression_adaptor_ct_nonce", "P2-CT-RT-004: adaptor_nonce/ecdsa_adaptor_binding fixed 2-iter CT — data-dependent retry loop removed; ct::scalar_select picks first valid candidate; correctness (ACN-1..5): sign+verify 50× Schnorr, 50× ECDSA, adapt+extract, determinism, nonce uniqueness", "ct_analysis", test_regression_adaptor_ct_nonce_run, false },
#endif // SECP256K1_HAS_ADAPTOR
    // === 2026-05-21 P2-CT-001/002/003/007: nonce candidate scalar zeroization ===
    // advisory=false: C++ API only (ct::ecdsa_sign, musig2_nonce_gen), no shim/GPU dependency.
    { "regression_nonce_candidate_erase", "P2-CT-001/002/003/007: cand1+cand2 secure_erase after ct::scalar_select in rfc6979_nonce, rfc6979_nonce_hedged, musig2_nonce_gen (k1+k2), derive_scalar_from_hash — stack residue zeroization; correctness (NCER-1..5): 200 ECDSA roundtrips, determinism, uniqueness, 50 hedged roundtrips, source scan", "ct_analysis", test_regression_nonce_candidate_erase_run, false },
    // === 2026-05-21 SHIM-A01/A02/A03/A07/A08: null-arg illegal_callback ===
    { "regression_shim_null_callback", "SHIM-A01/A02/A03/A07/A08: libsecp256k1 shim fires illegal_callback on NULL args — normalize(NULL sigin), pubkey_sort(NULL ctx), tagged_sha256(NULL msg/len=0 OK vs len>0 fires CB), pubkey_negate(NULL pubkey); (SNC-1..5)", "shim_regression", test_regression_shim_null_callback_run, false },
    // === 2026-05-25 T-09/10: NULL-arg illegal_callback for extrakeys + ecdsa parse ===
    // advisory=true: requires shim to be linked (stub returns ADVISORY_SKIP_CODE when absent).
    { "regression_shim_keypair_null_cb", "T-09/10: shim fires illegal_callback on NULL args — keypair_create/sec/pub/xonly_pub + ecdsa_signature_parse_compact/der; previously silent return 0 (NCA-1..9)", "shim_regression", test_regression_shim_keypair_null_cb_run, true },
    // === 2026-05-25 T-11/12: memset→secure_erase + is_zero→is_zero_ct in shim_context.cpp ===
    // advisory=true: requires shim to be linked (source-scan + functional round-trip).
    { "regression_shim_context_erase", "T-11/12: std::memset(blind)→secure_erase in context_destroy/randomize/preallocated_destroy; ContextBlindingScope is_zero()→is_zero_ct() on secret scalar (SCE-1..5)", "shim_regression", test_regression_shim_context_erase_run, true },
    // === 2026-05-26 SHIM-NEW-001/002/003: NULL non-ctx args must fire illegal_callback ===
    // advisory=true: requires shim to be linked (stub returns ADVISORY_SKIP_CODE when absent).
    { "regression_shim_null_arg_cb", "SHIM-NEW-001/002/003: ec_pubkey_create/serialize, xonly_pubkey_parse/serialize, recoverable_sig_parse/serialize fire illegal_callback on NULL non-ctx args (NAC-1..8)", "shim_regression", test_regression_shim_null_arg_cb_run, true },
    // === 2026-05-28 PASS4-003: xonly_parse via schnorr_xonly_pubkey_parse ===
    { "regression_shim_xonly_parse", "PASS4-003: secp256k1_xonly_pubkey_parse uses schnorr_xonly_pubkey_parse (FE52 Jacobi QR + lift_x cache) — parse roundtrip (SXP-1), not-on-curve (SXP-2), x>=p (SXP-3), from_pubkey/parse consistency (SXP-4), parity flag (SXP-5)", "shim_regression", test_regression_shim_xonly_parse_run, false },
    // === 2026-05-21 P1-SEC-001: GPU extended ECDH CT fix ===
    // advisory=false: exercises ufsecp_ecdh() CPU API — no GPU/shim dependency.
    // Verifies correctness of ECDH arithmetic after secp256k1_extended.cl and
    // secp256k1_extended.h replaced scalar_mul_glv_impl/scalar_mul_glv (VT wNAF)
    // with the constant-time bit-by-bit double-and-add loop (ct_ecdh_scalar_mul_affine /
    // ct_ecdh_scalar_mul_metal) in all three ECDH entry points: raw, xonly, and compressed.
    { "regression_gpu_ecdh_extended_ct", "P1-SEC-001: GPU extended ECDH paths use CT scalar mul — commutativity, non-zero output, zero-key rejection, determinism, key/peer sensitivity (GEC-1..7)", "ct_analysis", test_regression_gpu_ecdh_extended_ct_run, false },
    // === 2026-05-22 SHIM-013: ecdsa_verify cache consistency ===
    // advisory=true: depends on libsecp256k1 shim (returns 77 when absent).
    { "regression_ecdsa_verify_cache_consistency", "SHIM-013: secp256k1_ecdsa_verify 1st-encounter direct-Point path now runs the same parse_bytes_strict + curve check (y²=x³+7) as the 2nd-encounter cache path — eliminates cache-state-dependent verify verdict for hostile callers that bypass ec_pubkey_parse (CVC-1..3: x>=p, y>=p, off-curve)", "shim_regression", test_regression_ecdsa_verify_cache_consistency_run, true },
    // === 2026-05-22 SHIM-NEW-012/015: serialize + seckey NULL arg callbacks ===
    // advisory=true: depends on libsecp256k1 shim (returns ADVISORY_SKIP_CODE when absent).
    { "regression_shim_security_v9", "SHIM-NEW-012: serialize_compact/der NULL output/sig now fires illegal_callback matching libsecp256k1; SHIM-NEW-015: seckey_verify/negate/tweak_add/tweak_mul NULL seckey/tweak now fires illegal_callback (v9-012/015)", "shim_regression", test_regression_shim_security_v9_run, true },
    // === 2026-05-23 SHIM-NONCEGEN-001: musig_nonce_gen extra_input32 behavioral freeze ===
    // advisory=true: depends on libsecp256k1 shim (returns ADVISORY_SKIP_CODE when absent).
    { "regression_musig_noncegen_extra_input", "SHIM-NONCEGEN-001 fixed: secp256k1_musig_nonce_gen now forwards extra_input32 to musig2_nonce_gen — pubnonce differs with NULL vs non-NULL extra_input32 (NCI-1..3)", "shim_regression", test_regression_musig_noncegen_extra_input_run, true },
    // === 2026-05-23 SEC-001/CT-001: adaptor extract CT scalar mul + s_inv erase ===
    // advisory=false: ufsecp ABI always available.
    { "regression_adaptor_ct_secret_extract", "SEC-001/CT-001: ecdsa_adaptor_extract now uses ct::scalar_mul(s_hat, s_inv) + secure_erase(s_inv) — correctness verified via round-trip sign/adapt/extract (ACE-1..4)", "ct_analysis", test_regression_adaptor_ct_secret_extract_run, false },
    // === 2026-05-23 SEC-002: shim_ecdh xy64 secure_erase ===
    // advisory=true: depends on libsecp256k1 shim (secp256k1_ecdh ABI).
    { "regression_ecdh_xy64_erase", "SEC-002: secp256k1_ecdh() erases xy64 shared-secret buffer after hashfp call — correctness verified (both parties same output, X-coord match, non-zero output, null-ctx rejection) (EXY-1..4)", "shim_regression", test_regression_ecdh_xy64_erase_run, true },
    // === 2026-07-15 acceptance-repair: SEC-006/SEC-007 orphan registration ===
    // Forward-declared 2026-05-12 but never registered here. advisory=true:
    // weak-linked shim symbols (SHIM_WEAK) resolve to null and the _run()
    // itself returns ADVISORY_SKIP_CODE(77) at runtime when the libsecp256k1
    // shim is not linked into this binary — same runtime-detection pattern as
    // regression_ecdh_xy64_erase above, no compile-time #if needed.
    { "regression_schnorr_r_zero_ct", "SEC-006/SEC-007: shim secp256k1_schnorrsig_sign32/sign_custom R-zero check now uses CT OR-accumulator (r_nonzero|=byte) instead of a variable-time for+break loop — non-zero r, key-sensitivity, determinism, sign_custom 32/64-byte (SRC-1..5)", "shim_regression", test_regression_schnorr_r_zero_ct_run, true },
    // === 2026-05-27 SEC-005: ecdh_compute* reject off-curve and infinity pubkeys ===
    // advisory=false: uses CPU C++ API only, no GPU/shim dependency.
    { "regression_ecdh_off_curve", "SEC-005: ecdh_compute/ecdh_compute_xonly/ecdh_compute_raw reject off-curve pubkeys (y²≠x³+7) and point-at-infinity before ct::scalar_mul — closes ePrint 2015/1233 invalid-curve twist-injection (OCK-1..5)", "memory_safety", test_regression_ecdh_off_curve_run, false },
    // === 2026-05-23 SHIM-001: musig xonly_tweak_add accepts zero tweak ===
    // advisory=true: depends on libsecp256k1 shim (secp256k1_musig.h).
    { "regression_musig_xonly_zero_tweak", "SHIM-001: secp256k1_musig_pubkey_xonly_tweak_add now accepts zero tweak32 (parse_bytes_strict, not _nonzero) matching libsecp256k1 behaviour (MXT-1..3)", "shim_regression", test_regression_musig_xonly_zero_tweak_run, true },
    // === 2026-05-26 SHIM-P3-006: rfc6979_nonce_libsecp_compat ===
    // advisory=false: uses CPU C++ API only, no GPU/shim dependency.
    { "regression_shim_rfc6979_compat", "SHIM-P3-006: rfc6979_nonce_libsecp_compat determinism + signing correctness — same inputs → same nonce, NULL vs non-NULL ndata differ, ecdsa_sign_libsecp_compat verifies (RFC-1..9)", "protocol_security", test_regression_shim_rfc6979_compat_run, false },
    // === 2026-05-26 ILLCB-001/002, DER-STRICT, keypair_sec BIP-340 normalization ===
    // advisory=true: depends on libsecp256k1 shim ABI.
    { "regression_shim_divergence_fixes", "ILLCB-001/002: pubkey_parse NULL args fire illegal_cb; DER-STRICT: r=0/s=0 REJECTED at parse (minimal-encoding rule; documented divergence — verify also rejects); keypair_sec BIP-340: stored sk produces even-Y pubkey (SDF-1..6)", "protocol_security", test_regression_shim_divergence_fixes_run, true },
    // === 2026-05-28 TRNC-1..4: NULL non-ctx arg illegal_callback in extrakeys + recovery tweak/convert ===
    // advisory=true: requires shim to be linked (stub returns ADVISORY_SKIP_CODE when absent).
    { "regression_shim_tweak_recover_null_cb", "TRNC-1..4: xonly_pubkey_tweak_add, tweak_add_check, keypair_xonly_tweak_add, recoverable_sig_convert now fire illegal_callback on NULL non-ctx args (SHIM-NULL-CB-2026)", "shim_regression", test_regression_shim_tweak_recover_null_cb_run, true },
    // === 2026-07-08 Metal + OpenCL CT GLV beta constant mismatch fix ===
    // advisory=false: static constant check, no GPU/shim dependency.
    { "regression_gpu_beta_constants", "Metal + OpenCL CT GLV beta constant matches canonical secp256k1 β", "math_invariants", test_regression_gpu_beta_constants_run, false },
    // === 2026-07-12 OpenCL generator w4 constant-table hoist (storage-only) ===
    // advisory=false: static source scan + value check, no GPU/shim dependency.
    { "regression_opencl_generator_w4", "OpenCL generator_mul_windowed table[16] hoisted to single __constant GENERATOR_TABLE_W4[16], values match canonical {0*G..15*G}", "math_invariants", test_regression_opencl_generator_w4_run, false },
    // === 2026-07-21 Metal SNARK readiness crash regression (#344) ===
    { "regression_metal_snark_readiness", "Metal ECDSA/Schnorr SNARK witness methods reject an uninitialised runtime with GpuError::Device before count/null handling or buffer allocation (MSR-0..3)", "memory_safety", test_regression_metal_snark_readiness_run, false },
    // === 2026-07-21 CUDA batch allocation lifetime regression (#345) ===
    { "regression_cuda_buffer_raii", "CUDA ECDSA/Schnorr verify, FROST partial verify, and ECDSA/Schnorr SNARK witness allocations are RAII-owned across every CUDA_TRY early return (CBR-0..8)", "memory_safety", test_regression_cuda_buffer_raii_run, false },
    // === 2026-09-07 Android arm64 loadability: PT_TLS alignment ===
    { "regression_tls_segment_alignment", "The linked image's PT_TLS segment is aligned to >= 64 bytes, which Android arm64 Bionic requires to load an executable at all (TLS-ALIGN-1..2)", "memory_safety", test_regression_tls_segment_alignment_run, false },
    // === 2026-09-07 fixed-base disk cache lifecycle (evoskuil: cache_w18.bin left behind) ===
    { "regression_fixed_base_cache_lifecycle", "Fixed-base precompute cache writes nothing by default, honours a configured cache_dir on the FIRST write (not only on read), never falls back to the CWD, and leaves a caller-named file alone (FBC-1..4)", "memory_safety", test_regression_fixed_base_cache_lifecycle_run, false },
    // === 2026-09-22 process-wide resource teardown (#430, evoskuil: 259 blocks live at exit) ===
    { "regression_process_resource_release", "release_process_resources() frees the fused dual-mul generator tables and joins the batch worker pool, is idempotent from both the pristine and the used state, and the library rebuilds correctly afterwards -- the rebuilt a*G + b*P is byte-identical AND matches an independent two-scalar-mul answer, and the ufsecp_release_process_resources() C ABI wrapper reaches the same machinery (PRR-1..7)", "memory_safety", test_regression_process_resource_release_run, false },
    // === 2026-09-07 Metal shader include closure (macOS runtime-compile fallback) ===
    { "regression_metal_shader_closure", "Metal shader include closure is complete and fully copied: every quoted include of secp256k1_kernels.metal resolves, SHADER_FILES covers the whole closure, and the loader keeps no hardcoded header list (MSC-1..4)", "memory_safety", test_regression_metal_shader_closure_run, false },
    // === 2026-09-21 OpenCL scan-only embed closure (#415, the OpenCL twin of #335) ===
    { "regression_opencl_kernel_closure", "OpenCL scan-only kernel embed is self-contained: with -DSECP256K1_OPENCL_SCAN_ONLY the six embedded .cl files reference no ct_* symbol and no CT* type, and without it they do -- so the check cannot pass vacuously (OKC-1..4)", "memory_safety", test_regression_opencl_kernel_closure_run, false },
    // === GPU CT signed-digit recoding (DPA hardening, CPU-parity signed-digit recoding) ===
    { "regression_gpu_ct_signed_digit_recoding", "CUDA/OpenCL/Metal CT k*G and k*P: no accumulator seeded with the point at infinity, no identity or zero-coordinate table entry, K_CONST transform and CPU window applied, odd-multiple G tables identical across backends and on the curve; negative controls on the old pattern (SDR-1..6)", "ct_analysis", test_regression_gpu_ct_signed_digit_recoding_run, false },
    // === GPU CT point layer (DPA hardening): mixed add P + (-P), CT GLV split ===
    { "regression_gpu_ct_glv_split_mixed_add", "OpenCL/Metal CT mixed addition returns the flagged point at infinity for P + (-P) (CUDA Brier-Joye parity); OpenCL/Metal CT GLV split uses the CPU lattice constants and, emulated limb for limb, equals the CPU ct_glv_decompose with halves < 2^128 on GLV-boundary + seeded scalars; negative controls on the pre-fix add and stub split (MA-1..2, GS-1..3)", "ct_analysis", test_regression_gpu_ct_glv_split_mixed_add_run, false },
    // === GPU CT signers reject a zero private key (fail-closed batch slots) ===
    { "regression_gpu_ct_signer_zero_key", "Every GPU CT signer (OpenCL/CUDA/Metal ECDSA, recoverable ECDSA, BIP-340) tests the private key for zero and returns failure, so a d = 0 batch slot is never reported signed; negative controls on the pre-fix OpenCL BIP-340 verdict (ZK-0..2)", "ct_analysis", test_regression_gpu_ct_signer_zero_key_run, false },
    // === 2026-09-25 OpenCL AMD static-inline link regression (GH-436) ===
    { "regression_opencl_static_inline_link", "All OpenCL .cl helpers use `static inline` (not bare `inline`): prevents AMD/ROCm 'undefined hidden symbol' for field_inv_impl etc when compiler declines to inline (GH-436).", "differential", test_regression_opencl_static_inline_link_run, false },
    { "regression_metal_buffer_binding_order", "Metal host dispatch argument order matches each kernel's [[buffer(N)]] parameter order: schnorr_verify_batch bound the message and the x-only pubkey swapped and rejected every valid BIP-340 signature; MetalRuntime never dispatches an invalid pipeline and caches a failed compile as nil; BCH Schnorr returns Unsupported on the Paravirtual device before compiling (MBB-1..6)", "memory_safety", test_regression_metal_buffer_binding_order_run, false },
    { "regression_precompute_noop_reconfigure", "Re-applying an identical FixedBaseConfig keeps the built fixed-base context instead of recomputing the ~250 MB table; a real change still invalidates (PNR-1..4)", "memory_safety", test_regression_precompute_noop_reconfigure_run, false },
    // === 2026-07-21 Metal generic batch fatal-not-invalid regression (#347) ===
    { "regression_metal_batch_sentinel", "Metal ECDSA/Schnorr generic batch verification detects unwritten result buffers and returns GpuError::Launch for CPU fallback instead of emitting signature verdicts (MBS-0..4)", "memory_safety", test_regression_metal_batch_sentinel_run, false },
    // === 2026-07-21 OpenCL collect dispatch/synchronisation regression (#346) ===
    { "regression_opencl_collect_dispatch", "OpenCL ECDSA/Schnorr collect paths check kernel arguments and queue completion, use padded explicit-local dispatch, and retain bounds guards for ghost work-items (OCD-0..7)", "memory_safety", test_regression_opencl_collect_dispatch_run, false },
    // === 2026-07-21 P2SH context diagnostics ABI regression (#348) ===
    { "regression_p2sh_context_abi", "ufsecp_addr_p2sh_with_ctx provides context diagnostics while preserving the legacy ufsecp_addr_p2sh symbol and byte-identical output, including the zero-length edge (PCA-0..9 + PCA-5Z)", "memory_safety", test_regression_p2sh_context_abi_run, false },
    // === #396: the 5x52 magnitude model, written down and measured ===
    // The bounds holding the point formulas together lived only as integer
    // literals at the negate() call sites and as prose beside them. This pins
    // the live formulas against GEJ_{X,Y,Z}_MAGNITUDE_MAX every run, so a
    // formula swap that violates a bound fails here instead of corrupting
    // silently. Per-value tracking (shadow fields on FieldElement52) is the
    // other half of #396 and is still open.
    { "regression_fe52_magnitude_model", "#396: FE52 magnitude model -- classification incl. wrapped limbs, measured kernel postconditions (mul 1/1, sqr 1/2, normalize_weak 1/1), negate() bounds proven honest, live dbl/add steady state inside GEJ_{X,Y,Z}_MAGNITUDE_MAX, and the EFD dbl-2009-l near-miss shown to corrupt real products (FMM-1..5)", "math_invariants", test_regression_fe52_magnitude_model_run, false },
    // === CI contract regressions: the gate configuration is part of the
    // security surface, so it is audited like any other invariant. Both are
    // non-advisory: they read a file that always exists in a checked-out tree.
    { "shim_security_gate_policy", "gate.yml's shim security regression step reconciles the runner exit code with advisory/non-advisory module results -- static contract plus the real extracted bash+python pipeline executed against synthetic audit reports", "security_gate", test_shim_security_gate_policy_run, false },
    { "windows_cuda_workflow_contract", "windows-cuda.yml keeps the pinned CUDA toolkit revision, Windows-valid sub-packages, fail-fast toolchain diagnostics, outputs confined to out/windows-cuda, and the libbitcoin-direct hook job real and unmasked", "security_gate", test_windows_cuda_workflow_contract_run, false },
};

static constexpr int NUM_MODULES = sizeof(ALL_MODULES) / sizeof(ALL_MODULES[0]);

// ============================================================================
// Platform detection
// ============================================================================
struct PlatformInfo {
    std::string os;
    std::string arch;
    std::string compiler;
    std::string build_type;
    std::string timestamp;
    std::string library_version;
    std::string git_hash;
    std::string framework_version;
};

static PlatformInfo detect_platform() {
    PlatformInfo info;

    // -- OS --
#if defined(_WIN32)
    info.os = "Windows";
#elif defined(__APPLE__)
    info.os = "macOS";
#elif defined(__linux__)
    info.os = "Linux";
#elif defined(__FreeBSD__)
    info.os = "FreeBSD";
#else
    info.os = "Unknown";
#endif

    // -- Architecture --
#if defined(__x86_64__) || defined(_M_X64)
    info.arch = "x86-64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    info.arch = "ARM64";
#elif defined(__riscv) && (__riscv_xlen == 64)
    info.arch = "RISC-V 64";
#elif defined(__riscv)
    info.arch = "RISC-V 32";
#elif defined(__EMSCRIPTEN__)
    info.arch = "WASM";
#elif defined(__arm__) || defined(_M_ARM)
    info.arch = "ARM32";
#else
    info.arch = "Unknown";
#endif

    // -- Compiler --
#if defined(__clang__)
    char buf[128];
    (void)std::snprintf(buf, sizeof(buf), "Clang %d.%d.%d", __clang_major__, __clang_minor__, __clang_patchlevel__);
    info.compiler = buf;
#elif defined(__GNUC__)
    char buf[128];
    (void)std::snprintf(buf, sizeof(buf), "GCC %d.%d.%d", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
    info.compiler = buf;
#elif defined(_MSC_VER)
    char buf[128];
    (void)std::snprintf(buf, sizeof(buf), "MSVC %d", _MSC_VER);
    info.compiler = buf;
#else
    info.compiler = "Unknown";
#endif

    // -- Build type --
#if defined(NDEBUG)
    info.build_type = "Release";
#else
    info.build_type = "Debug";
#endif

    // -- Timestamp --
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    char timebuf[64];
    struct tm tm_buf{};
#ifdef _WIN32
    (void)localtime_s(&tm_buf, &t);
#else
    (void)localtime_r(&t, &tm_buf);
#endif
    (void)std::strftime(timebuf, sizeof(timebuf), "%Y-%m-%dT%H:%M:%S", &tm_buf);
    info.timestamp = timebuf;

    // -- Version / git / framework --
    info.library_version  = SECP256K1_VERSION_STRING;
    info.git_hash         = GIT_HASH;
    info.framework_version = AUDIT_FRAMEWORK_VERSION;

    return info;
}

// ============================================================================
// JSON escaping
// ============================================================================
static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char const c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
                break;
        }
    }
    return out;
}

// ============================================================================
// Module result
// ============================================================================
// MEDIUM-5: advisory skip/fail classification uses return_code (sentinel 77)
// as the primary signal; elapsed_ms < 1.0 is kept as a backward-compat fallback.
static constexpr int ADVISORY_SKIP_CODE = 77;  // mirrors audit_check.hpp

struct ModuleResult {
    const char* id;
    const char* name;
    const char* section;
    bool        passed;
    bool        advisory;
    double      elapsed_ms;
    int         return_code;  // raw return value from m.run() (MEDIUM-5 fix)
};

// ============================================================================
// Section summary helper
// ============================================================================
struct SectionSummary {
    const char* section_id;
    const char* title_en;
    int total;
    int passed;
    int failed;
    int advisory_skipped;
    int advisory_failed;
    double time_ms;
};

static std::vector<SectionSummary> compute_section_summaries(
    const std::vector<ModuleResult>& results)
{
    std::vector<SectionSummary> out;
    for (int s = 0; s < NUM_SECTIONS; ++s) {
        SectionSummary ss{};
        ss.section_id       = SECTIONS[s].id;
        ss.title_en         = SECTIONS[s].title_en;
        ss.total = ss.passed = ss.failed = 0;
        ss.advisory_skipped = ss.advisory_failed = 0;
        ss.time_ms = 0;
        for (auto& r : results) {
            if (std::strcmp(r.section, SECTIONS[s].id) == 0) {
                ++ss.total;
                if (r.passed) {
                    ++ss.passed;
                } else if (r.advisory) {
                    if (r.return_code == ADVISORY_SKIP_CODE) {
                        ++ss.advisory_skipped;
                    } else {
                        ++ss.advisory_failed;
                    }
                } else {
                    ++ss.failed;
                }
                ss.time_ms += r.elapsed_ms;
            }
        }
        out.push_back(ss);
    }
    return out;
}

// ============================================================================
// Report writer -- JSON (structured by 8 sections)
// ============================================================================
static void write_json_report(const char* path,
                               const PlatformInfo& plat,
                               const std::vector<ModuleResult>& results,
                               bool selftest_passed,
                               double selftest_ms,
                               double total_ms) {
#ifdef _WIN32
    FILE* f = std::fopen(path, "w");
#else
    int const fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    FILE* f = (fd >= 0) ? fdopen(fd, "w") : nullptr;
#endif
    if (!f) {
        (void)std::fprintf(stderr, "WARNING: Cannot open %s for writing\n", path);
        return;
    }

    int total_pass = 0, total_fail = 0, total_advisory = 0;
    int total_advisory_skipped = 0, total_advisory_failed = 0;
    for (auto& r : results) {
        if (r.passed) {
            ++total_pass;
        } else if (r.advisory) {
            ++total_advisory;
            // MEDIUM-5 fix: use return_code sentinel as primary classifier.
            // elapsed_ms heuristic removed — it caused fast non-advisory tests
            // to be mis-classified as advisory_skipped.
            if (r.return_code == ADVISORY_SKIP_CODE) {
                ++total_advisory_skipped;
            } else {
                ++total_advisory_failed;
            }
        } else {
            ++total_fail;
        }
    }
    if (selftest_passed) { ++total_pass; } else { ++total_fail; }

    auto sections = compute_section_summaries(results);

    (void)std::fprintf(f, "{\n");
    (void)std::fprintf(f, "  \"report_type\": \"industrial_self_audit\",\n");
    (void)std::fprintf(f, "  \"library\": \"UltrafastSecp256k1\",\n");
    (void)std::fprintf(f, "  \"library_version\": \"%s\",\n", json_escape(plat.library_version).c_str());
    (void)std::fprintf(f, "  \"git_hash\": \"%s\",\n", json_escape(plat.git_hash).c_str());
    (void)std::fprintf(f, "  \"audit_framework_version\": \"%s\",\n", json_escape(plat.framework_version).c_str());
    (void)std::fprintf(f, "  \"timestamp\": \"%s\",\n", json_escape(plat.timestamp).c_str());
    (void)std::fprintf(f, "  \"platform\": {\n");
    (void)std::fprintf(f, "    \"os\": \"%s\",\n", json_escape(plat.os).c_str());
    (void)std::fprintf(f, "    \"arch\": \"%s\",\n", json_escape(plat.arch).c_str());
    (void)std::fprintf(f, "    \"compiler\": \"%s\",\n", json_escape(plat.compiler).c_str());
    (void)std::fprintf(f, "    \"build_type\": \"%s\"\n", json_escape(plat.build_type).c_str());
    (void)std::fprintf(f, "  },\n");
    (void)std::fprintf(f, "  \"summary\": {\n");
    (void)std::fprintf(f, "    \"total_modules\": %d,\n", (int)results.size() + 1);
    (void)std::fprintf(f, "    \"passed\": %d,\n", total_pass);
    (void)std::fprintf(f, "    \"failed\": %d,\n", total_fail);
    (void)std::fprintf(f, "    \"advisory_warnings\": %d,\n", total_advisory);
    (void)std::fprintf(f, "    \"advisory_skipped\": %d,\n", total_advisory_skipped);
    (void)std::fprintf(f, "    \"advisory_failed\": %d,\n", total_advisory_failed);
    (void)std::fprintf(f, "    \"all_passed\": %s,\n", (total_fail == 0) ? "true" : "false");
    (void)std::fprintf(f, "    \"total_time_ms\": %.1f,\n", total_ms);
    // Verdict rules (2026-04-17):
    //   AUDIT-BLOCKED       -- any non-advisory module failed
    //   AUDIT-READY         -- everything mandatory passed, no advisory failures
    //   AUDIT-READY-DEGRADED -- mandatory modules passed, but one or more
    //                          advisory modules ran and failed; the report is
    //                          usable but no longer a clean pass.
    const char* verdict;
    if (total_fail != 0) {
        verdict = "AUDIT-BLOCKED";
    } else if (total_advisory_failed != 0) {
        verdict = "AUDIT-READY-DEGRADED";
    } else {
        verdict = "AUDIT-READY";
    }
    (void)std::fprintf(f, "    \"audit_verdict\": \"%s\"\n", verdict);
    (void)std::fprintf(f, "  },\n");

    // Selftest
    (void)std::fprintf(f, "  \"selftest\": {\n");
    (void)std::fprintf(f, "    \"passed\": %s,\n", selftest_passed ? "true" : "false");
    (void)std::fprintf(f, "    \"time_ms\": %.1f\n", selftest_ms);
    (void)std::fprintf(f, "  },\n");

    // Sections summary
    (void)std::fprintf(f, "  \"sections\": [\n");
    for (int s = 0; s < (int)sections.size(); ++s) {
        auto& sec = sections[s];
        (void)std::fprintf(f, "    {\n");
        (void)std::fprintf(f, "      \"id\": \"%s\",\n", sec.section_id);
        (void)std::fprintf(f, "      \"title\": \"%s\",\n", json_escape(sec.title_en).c_str());
        (void)std::fprintf(f, "      \"total\": %d,\n", sec.total);
        (void)std::fprintf(f, "      \"passed\": %d,\n", sec.passed);
        (void)std::fprintf(f, "      \"failed\": %d,\n", sec.failed);
        (void)std::fprintf(f, "      \"advisory_skipped\": %d,\n", sec.advisory_skipped);
        (void)std::fprintf(f, "      \"advisory_failed\": %d,\n", sec.advisory_failed);
        (void)std::fprintf(f, "      \"time_ms\": %.1f,\n", sec.time_ms);
        (void)std::fprintf(f, "      \"status\": \"%s\",\n", (sec.failed == 0) ? "PASS" : "FAIL");

        // Nested modules for this section
        (void)std::fprintf(f, "      \"modules\": [\n");
        bool first = true;
        for (auto& r : results) {
            if (std::strcmp(r.section, sec.section_id) != 0) continue;
            if (!first) (void)std::fprintf(f, ",\n");
            first = false;
            (void)std::fprintf(f, "        { \"id\": \"%s\", \"name\": \"%s\", \"passed\": %s, \"advisory\": %s, \"return_code\": %d, \"time_ms\": %.1f }",
                         r.id, json_escape(r.name).c_str(),
                         r.passed ? "true" : "false",
                         r.advisory ? "true" : "false", r.return_code, r.elapsed_ms);
        }
        (void)std::fprintf(f, "\n      ]\n");
        (void)std::fprintf(f, "    }%s\n", (s + 1 < (int)sections.size()) ? "," : "");
    }
    (void)std::fprintf(f, "  ]\n");
    (void)std::fprintf(f, "}\n");

    (void)std::fclose(f);
}

// ============================================================================
// Report writer -- Text (structured by 8 sections)
// ============================================================================
static void write_text_report(const char* path,
                               const PlatformInfo& plat,
                               const std::vector<ModuleResult>& results,
                               bool selftest_passed,
                               double selftest_ms,
                               double total_ms) {
#ifdef _WIN32
    FILE* f = std::fopen(path, "w");
#else
    int const fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    FILE* f = (fd >= 0) ? fdopen(fd, "w") : nullptr;
#endif
    if (!f) {
        (void)std::fprintf(stderr, "WARNING: Cannot open %s for writing\n", path);
        return;
    }

    int total_pass = 0, total_fail = 0, total_advisory = 0, total_advisory_failed = 0;
    for (auto& r : results) {
        if (r.passed) {
            ++total_pass;
        } else if (r.advisory) {
            ++total_advisory;
            if (r.return_code != ADVISORY_SKIP_CODE) {
                ++total_advisory_failed;
            }
        } else {
            ++total_fail;
        }
    }
    if (selftest_passed) { ++total_pass; } else { ++total_fail; }

    auto sections = compute_section_summaries(results);

    (void)std::fprintf(f, "================================================================\n");
    (void)std::fprintf(f, "  UltrafastSecp256k1 -- Industrial Self-Audit Report\n");
    (void)std::fprintf(f, "================================================================\n\n");
    (void)std::fprintf(f, "Library:    UltrafastSecp256k1 v%s\n", plat.library_version.c_str());
    (void)std::fprintf(f, "Git Hash:   %s\n", plat.git_hash.c_str());
    (void)std::fprintf(f, "Framework:  Audit Framework v%s\n", plat.framework_version.c_str());
    (void)std::fprintf(f, "Timestamp:  %s\n", plat.timestamp.c_str());
    (void)std::fprintf(f, "OS:         %s\n", plat.os.c_str());
    (void)std::fprintf(f, "Arch:       %s\n", plat.arch.c_str());
    (void)std::fprintf(f, "Compiler:   %s\n", plat.compiler.c_str());
    (void)std::fprintf(f, "Build:      %s\n", plat.build_type.c_str());
    (void)std::fprintf(f, "\n");

    // -- Library selftest ---
    (void)std::fprintf(f, "----------------------------------------------------------------\n");
    (void)std::fprintf(f, "  [0] Library Selftest (core KAT)          %s  (%.0f ms)\n",
                 selftest_passed ? "PASS" : "FAIL", selftest_ms);
    (void)std::fprintf(f, "----------------------------------------------------------------\n\n");

    // -- 8 Sections ---
    int module_idx = 1;
    for (int s = 0; s < (int)sections.size(); ++s) {
        auto& sec = sections[s];
        (void)std::fprintf(f, "================================================================\n");
        (void)std::fprintf(f, "  Section %d/%d: %s\n", s + 1, NUM_SECTIONS, sec.title_en);
        (void)std::fprintf(f, "================================================================\n");

        for (auto& r : results) {
            if (std::strcmp(r.section, sec.section_id) != 0) continue;
            const char* status = r.passed ? "PASS" : (r.advisory ? "WARN" : "FAIL");
            (void)std::fprintf(f, "  [%2d] %-45s %s  (%.0f ms)\n",
                         module_idx++, r.name,
                         status, r.elapsed_ms);
        }

        (void)std::fprintf(f, "  -------- Section Result: %d/%d passed", sec.passed, sec.total);
        if (sec.failed > 0) (void)std::fprintf(f, " (%d FAILED)", sec.failed);
        (void)std::fprintf(f, " (%.0f ms)\n\n", sec.time_ms);
    }

    // -- Grand total ---
    int const total_count = total_pass + total_fail + total_advisory;
    const char* text_verdict;
    if (total_fail != 0) {
        text_verdict = "AUDIT-BLOCKED (FAILURES DETECTED)";
    } else if (total_advisory_failed != 0) {
        text_verdict = "AUDIT-READY-DEGRADED";
    } else {
        text_verdict = "AUDIT-READY";
    }
    (void)std::fprintf(f, "================================================================\n");
    (void)std::fprintf(f, "  AUDIT VERDICT: %s\n", text_verdict);
    (void)std::fprintf(f, "  TOTAL: %d/%d modules passed", total_pass, total_count);
    if (total_advisory > 0) {
        (void)std::fprintf(f, "  (%d advisory warnings)", total_advisory);
    }
    (void)std::fprintf(f, "  (%.1f s)\n", total_ms / 1000.0);
    (void)std::fprintf(f, "  Platform: %s %s | %s | %s\n",
                 plat.os.c_str(), plat.arch.c_str(),
                 plat.compiler.c_str(), plat.build_type.c_str());
    (void)std::fprintf(f, "================================================================\n");

    (void)std::fclose(f);
}

// ============================================================================
// Report writer -- SARIF v2.1.0 (for GitHub Code Scanning integration)
// ============================================================================
// SARIF (Static Analysis Results Interchange Format) output enables
// GitHub Advanced Security code scanning alerts from audit failures.
// Upload with: github/codeql-action/upload-sarif@v3
// ============================================================================
static void write_sarif_report(const char* path,
                                const PlatformInfo& plat,
                                const std::vector<ModuleResult>& results,
                                bool selftest_passed,
                                double /* selftest_ms */,
                                double /* total_ms */) {
#ifdef _WIN32
    FILE* f = std::fopen(path, "w");
#else
    int const fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    FILE* f = (fd >= 0) ? fdopen(fd, "w") : nullptr;
#endif
    if (!f) {
        (void)std::fprintf(stderr, "WARNING: Cannot open %s for SARIF writing\n", path);
        return;
    }

    // Collect failed modules (non-advisory) as SARIF results
    // Advisory warnings become "warning" level; hard failures become "error"
    int result_count = 0;

    (void)std::fprintf(f, "{\n");
    (void)std::fprintf(f, "  \"$schema\": \"https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/sarif-2.1/schema/sarif-schema-2.1.0.json\",\n");
    (void)std::fprintf(f, "  \"version\": \"2.1.0\",\n");
    (void)std::fprintf(f, "  \"runs\": [\n");
    (void)std::fprintf(f, "    {\n");
    (void)std::fprintf(f, "      \"tool\": {\n");
    (void)std::fprintf(f, "        \"driver\": {\n");
    (void)std::fprintf(f, "          \"name\": \"UltrafastSecp256k1 Audit Runner\",\n");
    (void)std::fprintf(f, "          \"version\": \"%s\",\n", json_escape(plat.library_version).c_str());
    (void)std::fprintf(f, "          \"semanticVersion\": \"%s\",\n", json_escape(plat.framework_version).c_str());
    (void)std::fprintf(f, "          \"informationUri\": \"https://github.com/shrec/UltrafastSecp256k1\",\n");
    (void)std::fprintf(f, "          \"rules\": [\n");

    (void)std::fprintf(f, "            {\n");
    (void)std::fprintf(f, "              \"id\": \"AUDIT/selftest\",\n");
    (void)std::fprintf(f, "              \"name\": \"Library selftest (core KAT)\",\n");
    (void)std::fprintf(f, "              \"shortDescription\": { \"text\": \"Library selftest (core KAT)\" },\n");
    (void)std::fprintf(f, "              \"defaultConfiguration\": { \"level\": \"error\" },\n");
    (void)std::fprintf(f, "              \"properties\": { \"section\": \"selftest\" }\n");
    (void)std::fprintf(f, "            },\n");

    // Emit rule definitions for all modules
    for (int i = 0; i < NUM_MODULES; ++i) {
        auto& m = ALL_MODULES[i];
        (void)std::fprintf(f, "            {\n");
        (void)std::fprintf(f, "              \"id\": \"AUDIT/%s\",\n", m.id);
        (void)std::fprintf(f, "              \"name\": \"%s\",\n", json_escape(m.name).c_str());
        (void)std::fprintf(f, "              \"shortDescription\": { \"text\": \"%s\" },\n", json_escape(m.name).c_str());
        (void)std::fprintf(f, "              \"defaultConfiguration\": { \"level\": \"%s\" },\n",
                     m.advisory ? "warning" : "error");
        (void)std::fprintf(f, "              \"properties\": { \"section\": \"%s\" }\n", m.section);
        (void)std::fprintf(f, "            }%s\n", (i + 1 < NUM_MODULES) ? "," : "");
    }
    (void)std::fprintf(f, "          ]\n");
    (void)std::fprintf(f, "        }\n");
    (void)std::fprintf(f, "      },\n");

    // Results array: only failed modules produce SARIF results
    (void)std::fprintf(f, "      \"results\": [\n");
    bool first_result = true;

    // Selftest failure
    if (!selftest_passed) {
        (void)std::fprintf(f, "        {\n");
        (void)std::fprintf(f, "          \"ruleId\": \"AUDIT/selftest\",\n");
        (void)std::fprintf(f, "          \"level\": \"error\",\n");
        (void)std::fprintf(f, "          \"message\": { \"text\": \"Library selftest (core KAT) FAILED\" },\n");
        (void)std::fprintf(f, "          \"locations\": [{ \"physicalLocation\": { \"artifactLocation\": { \"uri\": \"src/cpu/include/secp256k1/selftest.hpp\" } } }]\n");
        (void)std::fprintf(f, "        }");
        first_result = false;
        ++result_count;
    }

    for (auto& r : results) {
        if (r.passed) {
            continue;
        }
        // Skip advisory-failed entries: a missing piece of optional
        // infrastructure (cryptol, Z3, GPU runtime, CT-verif, etc.) is not a
        // security finding. Surfacing every advisory_failed as a Code Scanning
        // alert produced 27 noise entries in the GitHub Security tab whose
        // dismissal had to be done manually — see CI ownership matrix work.
        // Hard failures (advisory=false AND !passed) are real audit regressions
        // and DO need a SARIF result so reviewers see them in the Security tab.
        if (r.advisory) {
            continue;
        }
        if (!first_result) {
            (void)std::fprintf(f, ",\n");
        } else {
            (void)std::fprintf(f, "\n");
        }
        first_result = false;

        const char* level = "error";
        // Map section to a representative source file
        const char* uri = "audit/unified_audit_runner.cpp";
        if (std::strcmp(r.section, "math_invariants") == 0) {
            uri = "src/cpu/src/field.cpp";
        } else if (std::strcmp(r.section, "ct_analysis") == 0) {
            uri = "src/cpu/include/secp256k1/ct/ops.hpp";
        } else if (std::strcmp(r.section, "standard_vectors") == 0) {
            uri = "audit/test_cross_platform_kat.cpp";
        } else if (std::strcmp(r.section, "protocol_security") == 0) {
            uri = "src/cpu/src/musig2.cpp";
        } else if (std::strcmp(r.section, "fuzzing") == 0) {
            uri = "audit/audit_fuzz.cpp";
        } else if (std::strcmp(r.section, "memory_safety") == 0) {
            uri = "audit/test_abi_gate.cpp";
        } else if (std::strcmp(r.section, "performance") == 0) {
            uri = "src/cpu/bench/bench_unified.cpp";
        } else if (std::strcmp(r.section, "differential") == 0) {
            uri = "audit/test_fiat_crypto_vectors.cpp";
        } else if (std::strcmp(r.section, "exploit_poc") == 0) {
            uri = "audit/test_exploit_ecdsa_malleability.cpp";
        }

        (void)std::fprintf(f, "        {\n");
        (void)std::fprintf(f, "          \"ruleId\": \"AUDIT/%s\",\n", r.id);
        (void)std::fprintf(f, "          \"level\": \"%s\",\n", level);
        (void)std::fprintf(f, "          \"message\": { \"text\": \"Audit module '%s' FAILED (section: %s, %.0f ms)\" },\n",
                     json_escape(r.name).c_str(), r.section, r.elapsed_ms);
        (void)std::fprintf(f, "          \"locations\": [{ \"physicalLocation\": { \"artifactLocation\": { \"uri\": \"%s\" } } }]\n", uri);
        (void)std::fprintf(f, "        }");
        ++result_count;
    }

    (void)std::fprintf(f, "\n      ],\n");

    // Invocation properties
    (void)std::fprintf(f, "      \"invocations\": [\n");
    (void)std::fprintf(f, "        {\n");
    (void)std::fprintf(f, "          \"executionSuccessful\": true,\n");
    (void)std::fprintf(f, "          \"toolExecutionNotifications\": []\n");
    (void)std::fprintf(f, "        }\n");
    (void)std::fprintf(f, "      ],\n");

    // Properties
    (void)std::fprintf(f, "      \"properties\": {\n");
    (void)std::fprintf(f, "        \"platform\": \"%s %s\",\n", plat.os.c_str(), plat.arch.c_str());
    (void)std::fprintf(f, "        \"compiler\": \"%s\",\n", json_escape(plat.compiler).c_str());
    (void)std::fprintf(f, "        \"gitHash\": \"%s\"\n", json_escape(plat.git_hash).c_str());
    (void)std::fprintf(f, "      }\n");
    (void)std::fprintf(f, "    }\n");
    (void)std::fprintf(f, "  ]\n");
    (void)std::fprintf(f, "}\n");

    (void)std::fclose(f);
}

// ============================================================================
// Resolve output directory (executable dir by default)
// ============================================================================
static std::string get_exe_dir() {
#ifdef _WIN32
    char buf[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string const path(buf);
    auto pos = path.find_last_of("\\/");
    return (pos != std::string::npos) ? path.substr(0, pos) : ".";
#else
    char buf[4096] = {};
    ssize_t const len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len <= 0) return ".";
    buf[len] = '\0';
    std::string const path(buf);
    auto pos = path.find_last_of('/');
    return (pos != std::string::npos) ? path.substr(0, pos) : ".";
#endif
}

// ============================================================================
// Main
// ============================================================================
static void print_usage() {
    std::printf("Usage: unified_audit_runner [OPTIONS]\n\n");
    std::printf("Options:\n");
    std::printf("  --json-only            Suppress console output; write JSON only\n");
    std::printf("  --sarif                Also generate SARIF v2.1.0 report (for GitHub Code Scanning)\n");
    std::printf("  --report-dir <dir>     Write reports to <dir> (default: exe dir)\n");
    std::printf("  --section <id>         Run only modules in section <id>\n");
    std::printf("  --list-sections        Print available sections and exit\n");
    std::printf("  --list-modules         Print this build's exact active module-id set and exit\n");
    std::printf("  --help                 Show this message\n\n");
    std::printf("Sections:\n");
    for (int s = 0; s < NUM_SECTIONS; ++s) {
        std::printf("  %-20s %s\n", SECTIONS[s].id, SECTIONS[s].title_en);
    }
}

int main(int argc, char* argv[]) {
    // Disable full-buffering so sub-test progress appears in real-time
    // (CTest / Docker / CI runners buffer stdout when it is not a TTY)
#ifdef _WIN32
    (void)std::setvbuf(stdout, nullptr, _IONBF, 0);  // Windows: unbuffered
#else
    (void)std::setvbuf(stdout, nullptr, _IOLBF, 0);  // POSIX: line-buffered
#endif

    // Parse args
    bool json_only = false;
    bool sarif_enabled = false;
    std::string report_dir = "";
    std::string section_filter = "";  // empty = run all
    {
        int i = 1;
        while (i < argc) {
            if (std::strcmp(argv[i], "--json-only") == 0) {
                json_only = true;
                ++i;
            } else if (std::strcmp(argv[i], "--sarif") == 0) {
                sarif_enabled = true;
                ++i;
            } else if (std::strcmp(argv[i], "--report-dir") == 0 && i + 1 < argc) {
                report_dir = argv[i + 1];
                i += 2;
            } else if (std::strcmp(argv[i], "--section") == 0 && i + 1 < argc) {
                section_filter = argv[i + 1];
                i += 2;
            } else if (std::strcmp(argv[i], "--list-sections") == 0) {
                for (int s = 0; s < NUM_SECTIONS; ++s) {
                    std::printf("%s\n", SECTIONS[s].id);
                }
                return 0;
            } else if (std::strcmp(argv[i], "--list-modules") == 0) {
                // Round 8 (issue #335 acceptance repair): print the EXACT
                // module-id set this compiled binary will actually run --
                // i.e. ALL_MODULES[] as resolved by the preprocessor for
                // this build's SECP256K1_HAS_{FROST,ZK,ECIES,BIP352,ADAPTOR,
                // WALLET,...} flags, not the superset a source-text scan of
                // unified_audit_runner.cpp would see (which cannot evaluate
                // #if conditions). Zero file I/O, zero side effects, exits
                // immediately -- CWD-independent by construction. This is
                // the authoritative source ci/check_audit_cwd_independence.py
                // now compares against for exact module-set equality,
                // replacing the old fuzzy completeness-floor heuristic.
                for (int m = 0; m < NUM_MODULES; ++m) {
                    std::printf("%s\n", ALL_MODULES[m].id);
                }
                return 0;
            } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
                print_usage();
                return 0;
            } else {
                ++i;
            }
        }
    }
    if (report_dir.empty()) {
        report_dir = get_exe_dir();
    }

    // Validate section filter
    if (!section_filter.empty()) {
        bool found = false;
        for (int s = 0; s < NUM_SECTIONS; ++s) {
            if (section_filter == SECTIONS[s].id) { found = true; break; }
        }
        if (!found) {
            (void)std::fprintf(stderr, "ERROR: unknown section '%s'\n", section_filter.c_str());
            print_usage();
            return 1;
        }
    }

    auto plat = detect_platform();

    auto total_start = std::chrono::steady_clock::now();

    if (!json_only) {
        std::printf("================================================================\n");
        std::printf("  UltrafastSecp256k1 -- Unified Audit Runner\n");
        std::printf("  Library v%s  |  Git: %.8s  |  Framework v%s\n",
                    plat.library_version.c_str(), plat.git_hash.c_str(),
                    plat.framework_version.c_str());
        std::printf("  %s | %s | %s | %s\n",
                    plat.os.c_str(), plat.arch.c_str(),
                    plat.compiler.c_str(), plat.build_type.c_str());
        std::printf("  %s\n", plat.timestamp.c_str());
        if (!section_filter.empty()) {
            std::printf("  Filter: section=%s\n", section_filter.c_str());
}
        std::printf("================================================================\n\n");
    }

    // -- Phase 1: Library selftest ----------------------------------------
    if (!json_only) std::printf("[Phase 1/3] Library selftest (ci mode)...\n");
    auto st_start = std::chrono::steady_clock::now();
    bool const selftest_passed = Selftest(false, SelftestMode::ci, 0);
    auto st_end = std::chrono::steady_clock::now();
    double const selftest_ms = std::chrono::duration<double, std::milli>(st_end - st_start).count();

    if (!json_only) {
        if (selftest_passed) {
            std::printf("[Phase 1/3] Selftest PASSED (%.0f ms)\n\n", selftest_ms);
        } else {
            std::printf("[Phase 1/3] *** Selftest FAILED *** (%.0f ms)\n\n", selftest_ms);
        }
    }

    // -- Phase 2: All test modules (grouped by 8 sections) ----------------
    // Count modules to run (with filter)
    int modules_to_run = 0;
    for (int i = 0; i < NUM_MODULES; ++i) {
        if (section_filter.empty() || section_filter == ALL_MODULES[i].section) {
            ++modules_to_run;
}
    }

    if (!json_only) {
        std::printf("[Phase 2/3] Running %d test modules across %d audit sections...\n\n",
                    modules_to_run, NUM_SECTIONS);
    }

    std::vector<ModuleResult> results;
    results.reserve(NUM_MODULES);

    int modules_passed = 0;
    int modules_failed = 0;
    int modules_advisory_warned = 0;  // skips + advisory failures combined
    int modules_advisory_failed = 0;  // advisory actual failures (rc != SKIP_CODE, rc != 0)

    // Track which section we're in for console grouping
    const char* current_section = "";
    int section_num = 0;
    int run_idx = 0;

    for (int i = 0; i < NUM_MODULES; ++i) {
        auto& m = ALL_MODULES[i];

        // Apply section filter
        if (!section_filter.empty() && section_filter != m.section) {
            continue;
}

        // Print section header on transition
        if (!json_only && std::strcmp(m.section, current_section) != 0) {
            current_section = m.section;
            ++section_num;
            // Find the section title
            for (int s = 0; s < NUM_SECTIONS; ++s) {
                if (std::strcmp(SECTIONS[s].id, current_section) == 0) {
                    std::printf("  ----------------------------------------------------------\n");
                    std::printf("  Section %d/%d: %s\n", section_num, NUM_SECTIONS, SECTIONS[s].title_en);
                    std::printf("  ----------------------------------------------------------\n");
                    break;
                }
            }
        }

        ++run_idx;
        if (!json_only) {
            std::printf("  [%2d/%d] %-45s ", run_idx, modules_to_run, m.name);
            (void)std::fflush(stdout);
        }

        reset_fixed_base_state_for_module();

        auto t0 = std::chrono::steady_clock::now();
        int const rc = m.run();
        auto t1 = std::chrono::steady_clock::now();
        double const ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        bool const ok = (rc == 0);
        if (ok) {
            ++modules_passed;
            if (!json_only) std::printf("PASS  (%.0f ms)\n", ms);
        } else if (m.advisory) {
            ++modules_advisory_warned;
            if (rc == ADVISORY_SKIP_CODE) {
                if (!json_only) std::printf("SKIP  (%.0f ms) [advisory — infrastructure absent]\n", ms);
            } else {
                ++modules_advisory_failed;  // actual advisory failure, not a skip
                if (!json_only) std::printf("WARN  (%.0f ms) [advisory]\n", ms);
            }
        } else {
            ++modules_failed;
            if (!json_only) std::printf("FAIL  (%.0f ms)\n", ms);
        }

        results.push_back({ m.id, m.name, m.section, ok, m.advisory, ms, rc });
    }

    auto total_end = std::chrono::steady_clock::now();
    double const total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();

    // -- Phase 3: Generate reports ---------------------------------------
    if (!json_only) std::printf("\n[Phase 3/3] Generating audit reports...\n");

    std::string const json_path = report_dir + "/audit_report.json";
    std::string const text_path = report_dir + "/audit_report.txt";

    write_json_report(json_path.c_str(), plat, results, selftest_passed, selftest_ms, total_ms);
    if (!json_only) {
        write_text_report(text_path.c_str(), plat, results, selftest_passed, selftest_ms, total_ms);
    }

    // SARIF report (for GitHub Code Scanning)
    std::string sarif_path;
    if (sarif_enabled) {
        sarif_path = report_dir + "/audit_report.sarif";
        write_sarif_report(sarif_path.c_str(), plat, results, selftest_passed, selftest_ms, total_ms);
    }

    if (!json_only) {
        std::printf("  JSON:  %s\n", json_path.c_str());
        std::printf("  Text:  %s\n", text_path.c_str());
        if (sarif_enabled) {
            std::printf("  SARIF: %s\n", sarif_path.c_str());
        }
    }

    // -- Section Summary Table -------------------------------------------
    auto sections = compute_section_summaries(results);

    if (!json_only) {
        std::printf("\n================================================================\n");
        std::printf("  %-4s %-50s %s\n", "#", "Audit Section", "Result");
        std::printf("  ---- -------------------------------------------------- ------\n");
        for (int s = 0; s < (int)sections.size(); ++s) {
            auto& sec = sections[s];
            if (sec.total == 0) continue;  // skip empty sections (filtered)
            std::printf("  %-4d %-50s %d/%d %s\n",
                        s + 1, sec.title_en, sec.passed, sec.total,
                        sec.failed == 0 ? "PASS" : "FAIL");
        }
    }

    // -- Final Summary ---------------------------------------------------
    int const total_pass = modules_passed + (selftest_passed ? 1 : 0);
    int const total_fail = modules_failed + (selftest_passed ? 0 : 1);
    int const total_count = total_pass + total_fail + modules_advisory_warned;

    if (!json_only) {
        std::printf("\n================================================================\n");
        // F-13 fix: match the three-way verdict that the JSON report emits.
        // Previously the console always said "AUDIT-READY" when total_fail == 0,
        // even when advisory modules had failed (AUDIT-READY-DEGRADED).
        // Use modules_advisory_failed (not modules_advisory_warned) so that
        // pure advisory skips (infrastructure absent) do not cause DEGRADED.
        const char* console_verdict =
            (total_fail > 0)                ? "AUDIT-BLOCKED"        :
            (modules_advisory_failed > 0)   ? "AUDIT-READY-DEGRADED" :
                                              "AUDIT-READY";
        std::printf("  AUDIT VERDICT: %s\n", console_verdict);
        std::printf("  TOTAL: %d/%d modules passed", total_pass, total_count);
        if (total_fail == 0) {
            std::printf("  --  ALL PASSED");
        } else {
            std::printf("  --  %d FAILED", total_fail);
        }
        if (modules_advisory_warned > 0) {
            std::printf("  (%d advisory warnings)", modules_advisory_warned);
        }
        std::printf("  (%.1f s)\n", total_ms / 1000.0);
        std::printf("  Platform: %s %s | %s | %s\n",
                    plat.os.c_str(), plat.arch.c_str(),
                    plat.compiler.c_str(), plat.build_type.c_str());
        std::printf("================================================================\n");
    }

    return total_fail > 0 ? 1 : 0;
}
