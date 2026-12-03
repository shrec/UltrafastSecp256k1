/* ============================================================================
 * UltrafastSecp256k1 -- Stable C ABI
 * ============================================================================
 *
 * SINGLE HEADER that exposes the entire public C API.
 * Include only this file from application / binding code.
 *
 * ## Design principles
 *
 *   1. Opaque context (`ufsecp_ctx*`) -- all state lives here.
 *   2. Every function returns `ufsecp_error_t` (0 = OK).
 *   3. No internal types leak -- all I/O is `uint8_t[]` with documented sizes.
 *   4. ABI version checked at link time via `ufsecp_abi_version()`.
 *      Full policy: docs/ABI_VERSIONING.md
 *   5. Thread safety: each ctx is single-thread; create one per thread or
 *      protect externally. Blinding state (ufsecp_context_randomize) is
 *      thread-local and orthogonal to context ownership.
 *      Full policy: docs/THREAD_SAFETY.md
 *   6. Dual-layer constant-time: secret-dependent operations (scalar mul,
 *      nonce gen, key tweak) ALWAYS use the CT layer; public operations
 *      (verification, point serialisation) ALWAYS use the fast layer.
 *      Both layers are architecturally wired -- no flag, no opt-in.
 *      This removes flag-based routing mistakes inside the core ABI.
 *      Bindings and callers must still enforce context ownership, buffer
 *      lifetime, and secret-handling discipline.
 *
 * ## Naming
 *
 *   ufsecp_<noun>_<verb>()   e.g. ufsecp_ecdsa_sign()
 *   UFSECP_<CONSTANT>        e.g. UFSECP_PUBKEY_COMPRESSED_LEN
 *
 * ## Memory
 *
 *   Caller always owns output buffers.
 *   Library never allocates on behalf of caller (except ctx create/clone).
 *
 * ============================================================================ */

#ifndef UFSECP_H
#define UFSECP_H

#include "ufsecp_version.h"
#include "ufsecp_error.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -- Size constants --------------------------------------------------------- */

#define UFSECP_PRIVKEY_LEN          32
#define UFSECP_PUBKEY_COMPRESSED_LEN 33
#define UFSECP_PUBKEY_UNCOMPRESSED_LEN 65
#define UFSECP_PUBKEY_XONLY_LEN     32
#define UFSECP_SIG_COMPACT_LEN      64  /* R||S for ECDSA, r||s for Schnorr */
#define UFSECP_ECDSA_OPAQUE_SIG_LEN 64  /* copied secp256k1_ecdsa_signature scalar storage */
#define UFSECP_SIG_DER_MAX_LEN      72
#define UFSECP_HASH_LEN             32
#define UFSECP_HASH160_LEN          20
#define UFSECP_SHARED_SECRET_LEN    32
#define UFSECP_BIP32_SERIALIZED_LEN 78

/* -- Network constants ------------------------------------------------------ */

#define UFSECP_NET_MAINNET  0
#define UFSECP_NET_TESTNET  1

/* ===========================================================================
 * Context
 * ===========================================================================
 *
 * Constant-time safety is architectural, NOT flag-based.
 *
 *   +-------------------------------------------------------------+
 *   |  Layer 1 -- FAST:  public operations (verify, point arith)  |
 *   |  Layer 2 -- CT  :  secret operations (sign, nonce, tweak)   |
 *   |  Both layers are ALWAYS ACTIVE simultaneously.              |
 *   |  No opt-in / opt-out in the core ABI.                       |
 *   +-------------------------------------------------------------+
 *
 * CT layer guarantees:
 *   - Complete addition formula (branchless, 12M+2S)
 *   - Fixed-trace scalar multiplication (no early exit)
 *   - CT table lookup (scans all entries)
 *   - Valgrind/MSAN verifiable (SECP256K1_CLASSIFY / DECLASSIFY)
 *
 * =========================================================================== */

/** Opaque context handle.  One per thread (or externally synchronised). */
typedef struct ufsecp_ctx ufsecp_ctx;

/** Create a new context.
 *  Runs library self-test on first call (cached globally).
 *  Both fast and CT layers are always active -- no flags needed.
 *  @param ctx_out  receives the new context pointer.
 *  @return UFSECP_OK on success. */
UFSECP_API ufsecp_error_t ufsecp_ctx_create(ufsecp_ctx** ctx_out);

/** Clone an existing context (deep copy). */
UFSECP_API ufsecp_error_t ufsecp_ctx_clone(const ufsecp_ctx* src,
                                           ufsecp_ctx** ctx_out);

/** Destroy context and free resources. NULL is safe. */
UFSECP_API void ufsecp_ctx_destroy(ufsecp_ctx* ctx);

/** Last error code on this context (0 = none). */
UFSECP_API ufsecp_error_t ufsecp_last_error(const ufsecp_ctx* ctx);

/** Last error message on this context (never NULL).
 *  The returned pointer is borrowed storage owned by ctx.
 *  It remains valid until the next call that mutates the same ctx, or until
 *  ufsecp_ctx_destroy(ctx). Copy it if it must outlive the context/call. */
UFSECP_API const char* ufsecp_last_error_msg(const ufsecp_ctx* ctx);

/** Size of the compiled ufsecp_ctx struct (for FFI layout assertions). */
UFSECP_API size_t ufsecp_ctx_size(void);

/** Set the directory the engine uses for its fixed-base precompute cache files
 *  (cache_w{bits}[ _glv].bin). The engine reads an existing cache from this
 *  directory and writes a freshly built one there. Pass NULL or "" to use the
 *  current working directory.
 *
 *  This is the programmatic replacement for the legacy config.ini: point the
 *  engine at your own cache location instead of relying on an INI file. The
 *  library never creates or reads a config.ini.
 *
 *  Call before the first ufsecp_ctx_create()/signing call to influence the
 *  initial cache build; a later call forces a rebuild on next use. The setting
 *  is process-global (not bound to a single ctx).
 *
 *  @param dir  cache directory path, or NULL/"" for the current directory.
 *  @return UFSECP_OK on success. */
UFSECP_API ufsecp_error_t ufsecp_set_cache_dir(const char* dir);

/** Randomize scalar blinding for constant-time signing operations.
 *
 *  Installs a fresh random blinding scalar r derived from seed32 into the
 *  calling thread's blinding state.  Subsequent signing calls (ECDSA, Schnorr,
 *  recoverable ECDSA) compute (k+r)*G - r*G instead of k*G, protecting against
 *  DPA and fault-injection attacks without changing the output signature.
 *
 *  @param ctx    valid context (used only for error reporting).
 *  @param seed32 32 bytes of entropy.  Pass NULL to clear blinding.
 *  @return UFSECP_OK on success.
 *
 *  Thread safety: blinding state is thread-local; each thread must call this
 *  independently.  A single context may be shared by multiple threads as long
 *  as each thread randomizes its own blinding state.
 *
 *  Recommended: call once after context creation and periodically thereafter
 *  (e.g. every 2^32 signing operations or whenever a new session begins). */
UFSECP_API ufsecp_error_t ufsecp_context_randomize(ufsecp_ctx*    ctx,
                                                    const uint8_t* seed32);

/** Free the library's process-wide lazily-built state.
 *
 *  Two things are built on first use and then kept for the life of the process:
 *  the fused dual-mul generator tables (built on the first verify that needs
 *  them) and the batch-verify worker pool (one thread per hardware thread).
 *  Both are deliberate -- an immortal table has no static-destruction-order
 *  hazard, and the pool has NO automatic destruction because its destructor
 *  joins threads, which deadlocks if it runs while the Windows loader lock is
 *  held during DLL unload.
 *
 *  What is not deliberate is how that looks from outside: an embedder under the
 *  MSVC debug CRT or a leak sanitizer sees those blocks reported as live at
 *  exit, indistinguishable from a real leak, and their threads still running.
 *  This entry point hands them back explicitly.
 *
 *  Idempotent, and a no-op if the library was never used. NOT a one-way door:
 *  the next call into the library rebuilds whatever it needs.
 *
 *  Process-global, not bound to any ufsecp_ctx, and independent of
 *  ufsecp_ctx_destroy() -- destroying a context does not and must not free
 *  state another context may still be using.
 *
 *  PRECONDITION: no other thread may be inside the library. This joins the
 *  batch worker threads. Do NOT call it from DllMain or from a static
 *  destructor; call it from your own code, e.g. at the end of main(). */
UFSECP_API void ufsecp_release_process_resources(void);

/* ===========================================================================
 * Private key utilities
 * =========================================================================== */

/** Verify that privkey[32] is valid (non-zero, < order).
 *  Returns UFSECP_OK if valid, UFSECP_ERR_BAD_KEY otherwise. */
UFSECP_API ufsecp_error_t ufsecp_seckey_verify(const ufsecp_ctx* ctx,
                                               const uint8_t privkey[32]);

/** Negate privkey in-place: key <- -key mod n. */
UFSECP_API ufsecp_error_t ufsecp_seckey_negate(ufsecp_ctx* ctx,
                                               uint8_t privkey[32]);

/** privkey <- (privkey + tweak) mod n. */
UFSECP_API ufsecp_error_t ufsecp_seckey_tweak_add(ufsecp_ctx* ctx,
                                                  uint8_t privkey[32],
                                                  const uint8_t tweak[32]);

/** privkey <- (privkey x tweak) mod n. */
UFSECP_API ufsecp_error_t ufsecp_seckey_tweak_mul(ufsecp_ctx* ctx,
                                                  uint8_t privkey[32],
                                                  const uint8_t tweak[32]);

/* ===========================================================================
 * Public key
 * =========================================================================== */

/** Derive compressed public key (33 bytes) from private key. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_create(ufsecp_ctx* ctx,
                                               const uint8_t privkey[32],
                                               uint8_t pubkey33_out[33]);

/** Derive uncompressed public key (65 bytes) from private key. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_create_uncompressed(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    uint8_t pubkey65_out[65]);

/** Parse any public key (33 compressed or 65 uncompressed).
 *  Output is always 33-byte compressed. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_parse(ufsecp_ctx* ctx,
                                              const uint8_t* input,
                                              size_t input_len,
                                              uint8_t pubkey33_out[33]);

/** Derive x-only (32 bytes, BIP-340) public key from private key. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_xonly(ufsecp_ctx* ctx,
                                              const uint8_t privkey[32],
                                              uint8_t xonly32_out[32]);

/* ===========================================================================
 * ECDSA (secp256k1, RFC 6979 deterministic nonce)
 * =========================================================================== */

/** Sign a 32-byte hash. Output: 64-byte compact R||S (low-S normalised). */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sign(ufsecp_ctx* ctx,
                                            const uint8_t msg32[32],
                                            const uint8_t privkey[32],
                                            uint8_t sig64_out[64]);

/** Sign + verify (FIPS 186-4 fault attack countermeasure).
 *  Verifies the produced signature before returning it.
 *  Use this when fault injection resistance is required. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sign_verified(ufsecp_ctx* ctx,
                                                     const uint8_t msg32[32],
                                                     const uint8_t privkey[32],
                                                     uint8_t sig64_out[64]);

/** Verify an ECDSA compact signature.
 *  Returns UFSECP_OK if valid, UFSECP_ERR_VERIFY_FAIL if invalid. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_verify(ufsecp_ctx* ctx,
                                              const uint8_t msg32[32],
                                              const uint8_t sig64[64],
                                              const uint8_t pubkey33[33]);

/** Convert a compact ECDSA signature to secp256k1-compatible opaque scalar
 *  storage. Does not normalize; use ufsecp_ecdsa_sig_normalize_opaque() for
 *  libsecp-style low-S normalization of the opaque form. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sig_compact_to_opaque(
    ufsecp_ctx* ctx,
    const uint8_t sig64[64],
    uint8_t opaque64_out[64]);

/** Convert secp256k1-compatible opaque scalar storage to compact R||S.
 *  Does not normalize. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sig_opaque_to_compact(
    ufsecp_ctx* ctx,
    const uint8_t opaque64[64],
    uint8_t sig64_out[64]);

/** Normalize a secp256k1-compatible opaque ECDSA signature to low-S opaque
 *  storage. in/out may alias. changed_out is optional and receives 1 when the
 *  signature was rewritten, 0 when it was already low-S. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sig_normalize_opaque(
    ufsecp_ctx* ctx,
    const uint8_t opaque64[64],
    uint8_t opaque64_out[64],
    int* changed_out);

/** Verify an ECDSA signature stored as copied secp256k1_ecdsa_signature opaque
 *  scalar bytes. This matches libsecp256k1's runtime verify path: parse opaque
 *  r/s, normalize high-S to low-S internally, then verify. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_verify_opaque(
    ufsecp_ctx* ctx,
    const uint8_t msg32[32],
    const uint8_t opaque64[64],
    const uint8_t pubkey33[33]);

/** Per-row ECDSA verify from independent columns using opaque signatures.
 *  out_results[i] = 1 valid, 0 invalid. Malformed rows are per-row invalid,
 *  not batch-aborting errors. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_verify_opaque_batch(
    ufsecp_ctx* ctx,
    const uint8_t* msg_hashes32,
    const uint8_t* pubkeys33,
    const uint8_t* opaque_sigs64,
    size_t count,
    uint8_t* out_results);

/** Per-row ECDSA verify from strided rows:
 *  32 msg | 33 compressed pubkey | 64 opaque signature | optional tail.
 *  out_results[i] = 1 valid, 0 invalid. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_verify_opaque_rows(
    ufsecp_ctx* ctx,
    const uint8_t* rows,
    size_t stride,
    size_t count,
    uint8_t* out_results);

/** Multi-threaded twin of ufsecp_ecdsa_verify_opaque_rows: same strided-row
 *  contract and per-row out_results (1 valid / 0 invalid), but the all-valid
 *  fast path fans the batch across up to `max_threads` CPU threads
 *  (0 = auto/hardware_concurrency, 1 = serial = identical to the non-mt variant,
 *  N = up to N). The per-row locate fallback (used only once a row fails) stays
 *  serial. Verification is variable-time over public data. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_verify_opaque_rows_mt(
    ufsecp_ctx* ctx,
    const uint8_t* rows,
    size_t stride,
    size_t count,
    uint8_t* out_results,
    size_t max_threads);

/** Encode compact sig to DER.
 *  der_len: in = buffer size (>=72), out = actual DER length. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sig_to_der(ufsecp_ctx* ctx,
                                                   const uint8_t sig64[64],
                                                   uint8_t* der_out,
                                                   size_t* der_len);

/** Decode DER-encoded sig back to compact 64 bytes. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sig_from_der(ufsecp_ctx* ctx,
                                                    const uint8_t* der,
                                                    size_t der_len,
                                                    uint8_t sig64_out[64]);

/* -- ECDSA recovery --------------------------------------------------------- */

/** Sign with recovery id.
 *  recid_out: recovery id (0-3). */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sign_recoverable(
    ufsecp_ctx* ctx,
    const uint8_t msg32[32],
    const uint8_t privkey[32],
    uint8_t sig64_out[64],
    int* recid_out);

/** Recover public key from an ECDSA recoverable signature. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_recover(ufsecp_ctx* ctx,
                                               const uint8_t msg32[32],
                                               const uint8_t sig64[64],
                                               int recid,
                                               uint8_t pubkey33_out[33]);

/* ===========================================================================
 * Schnorr / BIP-340
 * =========================================================================== */

/** BIP-340 Schnorr sign.
 *  aux_rand: 32 bytes auxiliary randomness (all-zeros for deterministic). */
UFSECP_API ufsecp_error_t ufsecp_schnorr_sign(ufsecp_ctx* ctx,
                                              const uint8_t msg32[32],
                                              const uint8_t privkey[32],
                                              const uint8_t aux_rand[32],
                                              uint8_t sig64_out[64]);

/** BIP-340 Schnorr sign + verify (FIPS 186-4 fault attack countermeasure).
 *  Verifies the produced signature before returning it. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_sign_verified(ufsecp_ctx* ctx,
                                                       const uint8_t msg32[32],
                                                       const uint8_t privkey[32],
                                                       const uint8_t aux_rand[32],
                                                       uint8_t sig64_out[64]);

/** BIP-340 Schnorr verify.
 *  pubkey_x: 32-byte x-only public key. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_verify(ufsecp_ctx* ctx,
                                                const uint8_t msg32[32],
                                                const uint8_t sig64[64],
                                                const uint8_t pubkey_x[32]);

/* ===========================================================================
 * Batch signing (CPU constant-time dispatch -- private keys never leave host)
 * =========================================================================== */

/** ECDSA sign a batch of messages.
 *  Signs each (msgs32[i], privkeys32[i]) pair in order using the CT sign path.
 *  The private key for each entry is immediately erased from memory after use.
 *  Fail-closed: sigs64_out is zeroed before processing; on any failure all
 *  output entries are zeroed so no partial valid signatures remain visible.
 *
 *  @param ctx         CPU context.
 *  @param count       Number of (message, key) pairs.
 *  @param msgs32      Input: count * 32 bytes (message hashes, contiguous).
 *  @param privkeys32  Input: count * 32 bytes (private keys, contiguous).
 *  @param sigs64_out  Output: count * 64 bytes (compact R||S per entry). */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_sign_batch(
    ufsecp_ctx* ctx,
    size_t count,
    const uint8_t* msgs32,
    const uint8_t* privkeys32,
    uint8_t* sigs64_out);

/** BIP-340 Schnorr sign a batch of messages.
 *  Signs each (msgs32[i], privkeys32[i], aux_rands32[i]) triple in order.
 *  The private key for each entry is immediately erased from memory after use.
 *  Fail-closed: sigs64_out is zeroed before processing; on any failure all
 *  output entries are zeroed so no partial valid signatures remain visible.
 *
 *  @param ctx         CPU context.
 *  @param count       Number of (message, key) pairs.
 *  @param msgs32      Input: count * 32 bytes (message hashes, contiguous).
 *  @param privkeys32  Input: count * 32 bytes (private keys, contiguous).
 *  @param aux_rands32 Input: count * 32 bytes (aux randomness). REQUIRED — must
 *                     NOT be NULL. A NULL pointer means "no hedging" and is
 *                     rejected with UFSECP_ERR_NULL_ARG (SEC-006). To opt out of
 *                     hedging explicitly, pass a buffer of count*32 zero bytes.
 *  @param sigs64_out  Output: count * 64 bytes (BIP-340 Schnorr signatures). */
UFSECP_API ufsecp_error_t ufsecp_schnorr_sign_batch(
    ufsecp_ctx* ctx,
    size_t count,
    const uint8_t* msgs32,
    const uint8_t* privkeys32,
    const uint8_t* aux_rands32,
    uint8_t* sigs64_out);

/* ===========================================================================
 * ECDH (Diffie-Hellman key agreement)
 * =========================================================================== */

/** ECDH shared secret: SHA256(compressed shared point). */
UFSECP_API ufsecp_error_t ufsecp_ecdh(ufsecp_ctx* ctx,
                                      const uint8_t privkey[32],
                                      const uint8_t pubkey33[33],
                                      uint8_t secret32_out[32]);

/** ECDH x-only: SHA256(x-coordinate). */
UFSECP_API ufsecp_error_t ufsecp_ecdh_xonly(ufsecp_ctx* ctx,
                                            const uint8_t privkey[32],
                                            const uint8_t pubkey33[33],
                                            uint8_t secret32_out[32]);

/** ECDH raw: raw x-coordinate (32 bytes, no hash). */
UFSECP_API ufsecp_error_t ufsecp_ecdh_raw(ufsecp_ctx* ctx,
                                          const uint8_t privkey[32],
                                          const uint8_t pubkey33[33],
                                          uint8_t secret32_out[32]);

/* ===========================================================================
 * Hashing
 * =========================================================================== */

/** SHA-256 (hardware-accelerated when available). */
UFSECP_API ufsecp_error_t ufsecp_sha256(const uint8_t* data, size_t len,
                                        uint8_t digest32_out[32]);

/** RIPEMD160(SHA256(data)) = Hash160. */
UFSECP_API ufsecp_error_t ufsecp_hash160(const uint8_t* data, size_t len,
                                         uint8_t digest20_out[20]);

/** BIP-340 tagged hash. */
UFSECP_API ufsecp_error_t ufsecp_tagged_hash(const char* tag,
                                             const uint8_t* data, size_t len,
                                             uint8_t digest32_out[32]);

/* ===========================================================================
 * Bitcoin addresses
 * =========================================================================== */

/** P2PKH address from compressed pubkey.
 *  addr_len: in = buffer size (must be > strlen(result), i.e. >= strlen+1 to hold NUL), out = strlen (excl. NUL).
 *  Returns UFSECP_ERR_BUF_TOO_SMALL if *addr_len <= strlen(result). */
UFSECP_API ufsecp_error_t ufsecp_addr_p2pkh(ufsecp_ctx* ctx,
                                            const uint8_t pubkey33[33],
                                            int network,
                                            char* addr_out, size_t* addr_len);

/** P2WPKH (Bech32, SegWit v0).
 *  addr_len: in = buffer size (must be >= strlen(result)+1 to hold NUL), out = strlen (excl. NUL).
 *  Returns UFSECP_ERR_BUF_TOO_SMALL if *addr_len <= strlen(result). */
UFSECP_API ufsecp_error_t ufsecp_addr_p2wpkh(ufsecp_ctx* ctx,
                                             const uint8_t pubkey33[33],
                                             int network,
                                             char* addr_out, size_t* addr_len);

/** P2TR (Bech32m, Taproot) from x-only internal key.
 *  addr_len: in = buffer size (must be >= strlen(result)+1 to hold NUL), out = strlen (excl. NUL).
 *  Returns UFSECP_ERR_BUF_TOO_SMALL if *addr_len <= strlen(result). */
UFSECP_API ufsecp_error_t ufsecp_addr_p2tr(ufsecp_ctx* ctx,
                                           const uint8_t internal_key_x[32],
                                           int network,
                                           char* addr_out, size_t* addr_len);

/** P2SH address from arbitrary redeem script (legacy stateless ABI).
 *  addr_len: in = buffer size (min 36, must be >= strlen(result)+1 to hold NUL), out = strlen (excl. NUL).
 *  redeem_script must be non-NULL. Returns UFSECP_ERR_BUF_TOO_SMALL if *addr_len <= strlen(result).
 *  New code should prefer ufsecp_addr_p2sh_with_ctx() for diagnostic details. */
UFSECP_API ufsecp_error_t ufsecp_addr_p2sh(
    const uint8_t* redeem_script, size_t redeem_script_len,
    int network,
    char* addr_out, size_t* addr_len);

/** Context-aware P2SH address generation.
 *  Output and error-code behavior matches ufsecp_addr_p2sh(). On failure,
 *  ufsecp_last_error(ctx) and ufsecp_last_error_msg(ctx) provide diagnostics. */
UFSECP_API ufsecp_error_t ufsecp_addr_p2sh_with_ctx(
    ufsecp_ctx* ctx,
    const uint8_t* redeem_script, size_t redeem_script_len,
    int network,
    char* addr_out, size_t* addr_len);

/** P2SH-P2WPKH (WrappedSegWit) address from compressed pubkey.
 *  addr_len: in = buffer size (min 36, must be >= strlen(result)+1 to hold NUL), out = strlen (excl. NUL).
 *  Returns UFSECP_ERR_BUF_TOO_SMALL if *addr_len <= strlen(result). */
UFSECP_API ufsecp_error_t ufsecp_addr_p2sh_p2wpkh(
    ufsecp_ctx* ctx,
    const uint8_t pubkey33[33],
    int network,
    char* addr_out, size_t* addr_len);

/* ===========================================================================
 * WIF (Wallet Import Format)
 * =========================================================================== */

/** Encode private key -> WIF string.
 *  wif_len: in = buffer size (must be >= strlen(result)+1 to hold NUL), out = strlen (excl. NUL).
 *  Returns UFSECP_ERR_BUF_TOO_SMALL if *wif_len <= strlen(result). */
UFSECP_API ufsecp_error_t ufsecp_wif_encode(ufsecp_ctx* ctx,
                                            const uint8_t privkey[32],
                                            int compressed, int network,
                                            char* wif_out, size_t* wif_len);

/** Decode WIF string -> private key. */
UFSECP_API ufsecp_error_t ufsecp_wif_decode(ufsecp_ctx* ctx,
                                            const char* wif,
                                            uint8_t privkey32_out[32],
                                            int* compressed_out,
                                            int* network_out);

/* ===========================================================================
 * BIP-32 (HD key derivation)
 * =========================================================================== */

/** Opaque serialised BIP-32 extended key.
 *  Reserved bytes must remain zero.
 *  Caller-supplied keys are rejected unless is_private, serialized version bytes,
 *  and serialized key material form a valid xprv/xpub encoding. */
typedef struct {
    uint8_t data[UFSECP_BIP32_SERIALIZED_LEN];
    uint8_t is_private;   /**< 1 = xprv, 0 = xpub */
    uint8_t _pad[3];      /**< Reserved, must be zero */
} ufsecp_bip32_key;

/** Master key from seed (16-64 bytes). */
UFSECP_API ufsecp_error_t ufsecp_bip32_master(ufsecp_ctx* ctx,
                                              const uint8_t* seed, size_t seed_len,
                                              ufsecp_bip32_key* key_out);

/** Normal or hardened child derivation (index >= 0x80000000 = hardened). */
UFSECP_API ufsecp_error_t ufsecp_bip32_derive(ufsecp_ctx* ctx,
                                              const ufsecp_bip32_key* parent,
                                              uint32_t index,
                                              ufsecp_bip32_key* child_out);

/** Full path derivation, e.g. "m/44'/0'/0'/0/0". */
UFSECP_API ufsecp_error_t ufsecp_bip32_derive_path(ufsecp_ctx* ctx,
                                                   const ufsecp_bip32_key* master,
                                                   const char* path,
                                                   ufsecp_bip32_key* key_out);

/** Extract 32-byte private key (fails if xpub). */
UFSECP_API ufsecp_error_t ufsecp_bip32_privkey(ufsecp_ctx* ctx,
                                               const ufsecp_bip32_key* key,
                                               uint8_t privkey32_out[32]);

/** Extract 33-byte compressed public key. */
UFSECP_API ufsecp_error_t ufsecp_bip32_pubkey(ufsecp_ctx* ctx,
                                              const ufsecp_bip32_key* key,
                                              uint8_t pubkey33_out[33]);

/* ===========================================================================
 * Taproot (BIP-341)
 * =========================================================================== */

/** Derive Taproot output key from internal key.
 *  merkle_root: 32 bytes or NULL for key-path-only. */
UFSECP_API ufsecp_error_t ufsecp_taproot_output_key(
    ufsecp_ctx* ctx,
    const uint8_t internal_x[32],
    const uint8_t* merkle_root,
    uint8_t output_x_out[32],
    int* parity_out);

/** Tweak a private key for Taproot key-path spending. */
UFSECP_API ufsecp_error_t ufsecp_taproot_tweak_seckey(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    const uint8_t* merkle_root,
    uint8_t tweaked32_out[32]);

/** Verify Taproot commitment. Returns UFSECP_OK if valid. */
UFSECP_API ufsecp_error_t ufsecp_taproot_verify(
    ufsecp_ctx* ctx,
    const uint8_t output_x[32], int output_parity,
    const uint8_t internal_x[32],
    const uint8_t* merkle_root, size_t merkle_root_len);

/* ===========================================================================
 * BIP-143: SegWit v0 Sighash
 * =========================================================================== */

/** Compute BIP-143 sighash digest for a SegWit v0 input.
 *  hash_prevouts, hash_sequence, hash_outputs: precomputed 32-byte hashes.
 *  outpoint_txid: 32-byte LE txid of the input being signed.
 *  outpoint_vout: output index of the input being signed.
 *  script_code / script_code_len: the scriptCode for this input.
 *  value: satoshi amount of the output being spent.
 *  sequence: nSequence of this input.
 *  sighash_type: SIGHASH_ALL etc. */
UFSECP_API ufsecp_error_t ufsecp_bip143_sighash(
    ufsecp_ctx* ctx,
    uint32_t version,
    const uint8_t hash_prevouts[32],
    const uint8_t hash_sequence[32],
    const uint8_t outpoint_txid[32], uint32_t outpoint_vout,
    const uint8_t* script_code, size_t script_code_len,
    uint64_t value,
    uint32_t sequence,
    const uint8_t hash_outputs[32],
    uint32_t locktime,
    uint32_t sighash_type,
    uint8_t sighash_out[32]);

/** Build P2WPKH scriptCode (25 bytes) from a 20-byte pubkey hash. */
UFSECP_API ufsecp_error_t ufsecp_bip143_p2wpkh_script_code(
    const uint8_t pubkey_hash[20],
    uint8_t script_code_out[25]);

/* ===========================================================================
 * BIP-144: Witness Transaction Serialization
 * =========================================================================== */

/** Compute txid (legacy hash, no witness) from raw witness-serialized tx.
 *  raw_tx/raw_tx_len: complete witness-format transaction bytes.
 *  txid_out: 32-byte LE txid. */
UFSECP_API ufsecp_error_t ufsecp_bip144_txid(
    ufsecp_ctx* ctx,
    const uint8_t* raw_tx, size_t raw_tx_len,
    uint8_t txid_out[32]);

/** Compute wtxid from raw witness-serialized transaction bytes. */
UFSECP_API ufsecp_error_t ufsecp_bip144_wtxid(
    ufsecp_ctx* ctx,
    const uint8_t* raw_tx, size_t raw_tx_len,
    uint8_t wtxid_out[32]);

/** Compute witness commitment: SHA256d(witness_root || witness_nonce). */
UFSECP_API ufsecp_error_t ufsecp_bip144_witness_commitment(
    const uint8_t witness_root[32],
    const uint8_t witness_nonce[32],
    uint8_t commitment_out[32]);

/* ===========================================================================
 * BIP-141: Segregated Witness — Witness Programs
 * =========================================================================== */

/** Check if a scriptPubKey is a witness program. Returns 1 if yes, 0 if no. */
UFSECP_API int ufsecp_segwit_is_witness_program(
    const uint8_t* script, size_t script_len);

/** Parse a witness program from a scriptPubKey.
 *  version_out: witness version (0-16), or -1 if not a witness program.
 *  program_out: buffer for the program (at least 40 bytes).
 *  program_len_out: actual program length.
 *  Returns UFSECP_OK on success, UFSECP_ERR_BAD_INPUT if not a witness program. */
UFSECP_API ufsecp_error_t ufsecp_segwit_parse_program(
    const uint8_t* script, size_t script_len,
    int* version_out,
    uint8_t* program_out, size_t* program_len_out);

/** Build P2WPKH scriptPubKey (22 bytes) from 20-byte pubkey hash. */
UFSECP_API ufsecp_error_t ufsecp_segwit_p2wpkh_spk(
    const uint8_t pubkey_hash[20],
    uint8_t spk_out[22]);

/** Build P2WSH scriptPubKey (34 bytes) from 32-byte script hash. */
UFSECP_API ufsecp_error_t ufsecp_segwit_p2wsh_spk(
    const uint8_t script_hash[32],
    uint8_t spk_out[34]);

/** Build P2TR scriptPubKey (34 bytes) from 32-byte x-only output key. */
UFSECP_API ufsecp_error_t ufsecp_segwit_p2tr_spk(
    const uint8_t output_key[32],
    uint8_t spk_out[34]);

/** Compute SHA256 of witness script (for P2WSH program). */
UFSECP_API ufsecp_error_t ufsecp_segwit_witness_script_hash(
    const uint8_t* script, size_t script_len,
    uint8_t hash_out[32]);

/* ===========================================================================
 * BIP-342: Tapscript Sighash
 * =========================================================================== */

/** Compute BIP-341 key-path sighash.
 *  All input prevout txids, vouts, amounts, sequences, and scriptPubKeys
 *  must be provided as flat arrays. */
UFSECP_API ufsecp_error_t ufsecp_taproot_keypath_sighash(
    ufsecp_ctx* ctx,
    uint32_t version, uint32_t locktime,
    size_t input_count,
    const uint8_t* prevout_txids,   /* input_count*32 bytes, flattened */
    const uint32_t* prevout_vouts,
    const uint64_t* input_amounts,
    const uint32_t* input_sequences,
    const uint8_t* const* input_spks,
    const size_t* input_spk_lens,
    size_t output_count,
    const uint64_t* output_values,
    const uint8_t* const* output_spks,
    const size_t* output_spk_lens,
    size_t input_index,
    uint8_t hash_type,
    const uint8_t* annex, size_t annex_len,
    uint8_t sighash_out[32]);

/** Compute BIP-342 tapscript sighash. Same as key-path + extension data. */
UFSECP_API ufsecp_error_t ufsecp_tapscript_sighash(
    ufsecp_ctx* ctx,
    uint32_t version, uint32_t locktime,
    size_t input_count,
    const uint8_t* prevout_txids,
    const uint32_t* prevout_vouts,
    const uint64_t* input_amounts,
    const uint32_t* input_sequences,
    const uint8_t* const* input_spks,
    const size_t* input_spk_lens,
    size_t output_count,
    const uint64_t* output_values,
    const uint8_t* const* output_spks,
    const size_t* output_spk_lens,
    size_t input_index,
    uint8_t hash_type,
    const uint8_t tapleaf_hash[32],
    uint8_t key_version,
    uint32_t code_separator_pos,
    const uint8_t* annex, size_t annex_len,
    uint8_t sighash_out[32]);

/* ===========================================================================
 * Ethereum (conditional: SECP256K1_BUILD_ETHEREUM)
 * =========================================================================== */

/* ===========================================================================
 * Public key arithmetic
 * =========================================================================== */

/** Add two compressed public keys: out = a + b. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_add(ufsecp_ctx* ctx,
                                            const uint8_t a33[33],
                                            const uint8_t b33[33],
                                            uint8_t out33[33]);

/** Negate a compressed public key: out = -P. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_negate(ufsecp_ctx* ctx,
                                               const uint8_t pubkey33[33],
                                               uint8_t out33[33]);

/** Tweak-add a public key: out = P + tweak*G. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_tweak_add(ufsecp_ctx* ctx,
                                                  const uint8_t pubkey33[33],
                                                  const uint8_t tweak[32],
                                                  uint8_t out33[33]);

/** Tweak-mul a public key: out = tweak * P. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_tweak_mul(ufsecp_ctx* ctx,
                                                  const uint8_t pubkey33[33],
                                                  const uint8_t tweak[32],
                                                  uint8_t out33[33]);

/** Combine N compressed public keys: out = sum(pubkeys[i]).
 *  pubkeys: array of 33-byte compressed keys, contiguous.
 *  The total contiguous byte span n * 33 must fit in size_t. */
UFSECP_API ufsecp_error_t ufsecp_pubkey_combine(ufsecp_ctx* ctx,
                                                const uint8_t* pubkeys,
                                                size_t n,
                                                uint8_t out33[33]);

/* ===========================================================================
 * BIP-39 (Mnemonic seed phrases)
 * =========================================================================== */

/** Generate BIP-39 mnemonic from entropy.
 *  entropy_bytes: 16 (12 words), 20 (15), 24 (18), 28 (21), 32 (24 words).
 *  entropy_in: NULL for random, or pointer to entropy bytes.
 *  mnemonic_out: buffer for NUL-terminated mnemonic.
 *  mnemonic_len: in = buffer size (must be >= strlen(result)+1 to hold NUL), out = strlen (excl. NUL).
 *  Returns UFSECP_ERR_BUF_TOO_SMALL if *mnemonic_len <= strlen(result). */
UFSECP_API ufsecp_error_t ufsecp_bip39_generate(ufsecp_ctx* ctx,
                                                size_t entropy_bytes,
                                                const uint8_t* entropy_in,
                                                char* mnemonic_out,
                                                size_t* mnemonic_len);

/** Validate BIP-39 mnemonic (checksum + word list).
 *  Returns UFSECP_OK if valid, UFSECP_ERR_BAD_INPUT if invalid. */
UFSECP_API ufsecp_error_t ufsecp_bip39_validate(const ufsecp_ctx* ctx,
                                                const char* mnemonic);

/** Convert mnemonic to 64-byte seed (PBKDF2-HMAC-SHA512, 2048 rounds).
 *  passphrase: optional BIP-39 passphrase (NULL or "" for none). */
UFSECP_API ufsecp_error_t ufsecp_bip39_to_seed(ufsecp_ctx* ctx,
                                               const char* mnemonic,
                                               const char* passphrase,
                                               uint8_t seed64_out[64]);

/** Convert mnemonic back to raw entropy bytes.
 *  entropy_out: buffer (>=32 bytes).
 *  entropy_len: out = actual entropy length. */
UFSECP_API ufsecp_error_t ufsecp_bip39_to_entropy(ufsecp_ctx* ctx,
                                                  const char* mnemonic,
                                                  uint8_t* entropy_out,
                                                  size_t* entropy_len);

/* ===========================================================================
 * Batch verification
 * =========================================================================== */

/** Schnorr batch verify: verify N signatures in one call.
 *  Each entry: [32-byte xonly pubkey | 32-byte msg | 64-byte sig] = 128 bytes.
 *  Returns UFSECP_OK if ALL valid. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_batch_verify(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n);

/* -- Schnorr half-aggregation (DRAFT spec) ----------------------------------
 * Non-interactive half-aggregation of BIP-340 signatures as specified by the
 * DRAFT "Half-Aggregation of BIP 340 Signatures" (BlockstreamResearch/
 * cross-input-aggregation, half-aggregation.mediawiki, commit e44d7780...;
 * e44d77807fd9c2ed0f5c3cfb327a692a48056380). The spec may still change.
 * An aggregate of n signatures is 32 * (n + 1) bytes: r_0 || ... || r_{n-1} || s.
 * Input rows are packed back to back:
 *   pms row : [32-byte x-only pubkey | 32-byte msg | 64-byte sig] = 128 bytes
 *   pm row  : [32-byte x-only pubkey | 32-byte msg]               =  64 bytes
 * Every input is public; these functions are variable-time.
 * Count zero is valid everywhere (the spec's empty aggregate is 32 zero bytes)
 * and the matching data pointer may then be NULL.
 * Aggregation does NOT verify the input signatures (spec semantics): verify
 * each signature with ufsecp_schnorr_verify first if that is required.
 * Output contract (aggregate / inc_aggregate): *aggsig_out_len is the
 * capacity of aggsig_out on input and the written length on success; on
 * EVERY failure with aggsig_out and aggsig_out_len non-NULL, all capacity
 * bytes of aggsig_out are zeroed and *aggsig_out_len is set to 0.
 * Built with SECP256K1_BUILD_PIPPENGER (like ufsecp_schnorr_batch_verify). */
#define UFSECP_HALFAGG_MAX_SIGS       65535  /**< spec limit: n < 2^16 */
#define UFSECP_HALFAGG_PMS_ENTRY_LEN  128    /**< pubkey32 | msg32 | sig64 */
#define UFSECP_HALFAGG_PM_ENTRY_LEN   64     /**< pubkey32 | msg32 */

/** Aggregate(pms): half-aggregate n BIP-340 signatures.
 *  @return UFSECP_OK on success (*aggsig_out_len = 32 * (n + 1));
 *          UFSECP_ERR_NULL_ARG if ctx, aggsig_out or aggsig_out_len is NULL,
 *            or pms is NULL while n > 0;
 *          UFSECP_ERR_BAD_INPUT if n > UFSECP_HALFAGG_MAX_SIGS;
 *          UFSECP_ERR_BUF_TOO_SMALL if *aggsig_out_len < 32 * (n + 1). */
UFSECP_API ufsecp_error_t ufsecp_schnorr_halfagg_aggregate(
    ufsecp_ctx* ctx,
    const uint8_t* pms, size_t n,
    uint8_t* aggsig_out, size_t* aggsig_out_len);

/** IncAggregate(aggsig, pm_aggd, pms_to_agg): add n_to_agg signatures to an
 *  aggregate of n_aggd signatures. aggsig_out may alias aggsig.
 *  @return UFSECP_OK on success (*aggsig_out_len = 32 * (n_aggd + n_to_agg + 1));
 *          UFSECP_ERR_NULL_ARG if ctx, aggsig_out or aggsig_out_len is NULL, or
 *            aggsig / pm_aggd / pms_to_agg is NULL with a nonzero length/count;
 *          UFSECP_ERR_BAD_INPUT if n_aggd + n_to_agg > UFSECP_HALFAGG_MAX_SIGS;
 *          UFSECP_ERR_BAD_SIG if aggsig_len != 32 * (n_aggd + 1);
 *          UFSECP_ERR_BUF_TOO_SMALL if the output capacity is too small. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_halfagg_inc_aggregate(
    ufsecp_ctx* ctx,
    const uint8_t* aggsig, size_t aggsig_len,
    const uint8_t* pm_aggd, size_t n_aggd,
    const uint8_t* pms_to_agg, size_t n_to_agg,
    uint8_t* aggsig_out, size_t* aggsig_out_len);

/** VerifyAggregate(aggsig, pm_aggd): verify an aggregate of n signatures.
 *  @return UFSECP_OK if valid;
 *          UFSECP_ERR_NULL_ARG if ctx is NULL, or aggsig / pm_aggd is NULL
 *            with a nonzero length/count;
 *          UFSECP_ERR_BAD_INPUT if n > UFSECP_HALFAGG_MAX_SIGS;
 *          UFSECP_ERR_BAD_SIG if aggsig_len != 32 * (n + 1), an r_i is not the
 *            x-coordinate of a curve point (or >= p), or s >= n;
 *          UFSECP_ERR_BAD_PUBKEY if a public key is >= p or not on the curve;
 *          UFSECP_ERR_VERIFY_FAIL if every encoding is valid but the
 *            aggregate equation does not hold. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_halfagg_verify(
    ufsecp_ctx* ctx,
    const uint8_t* aggsig, size_t aggsig_len,
    const uint8_t* pm_aggd, size_t n);

/** ECDSA batch verify: verify N signatures in one call.
 *  Each entry: [32-byte msg | 33-byte pubkey | 64-byte sig] = 129 bytes.
 *  Returns UFSECP_OK if ALL valid. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_batch_verify(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n);

/** ECDSA batch verify (multi-threaded): same contract as
 *  ufsecp_ecdsa_batch_verify, but fans the batch across up to `max_threads`
 *  CPU threads using dynamic 4096-row chunking. Per-thread verify scratch is
 *  bounded (O(chunk), never an O(n) inversion arena); verification is
 *  variable-time over public data, so threading is purely a throughput win and
 *  the boolean result is identical to the single-threaded path for any thread
 *  count.
 *    max_threads == 0  -> auto: std::thread::hardware_concurrency(). An explicit
 *                         request is honoured, reduced only to what the hardware
 *                         can run (no arbitrary upper cap); the caller owns
 *                         thread priority via its process thread priority.
 *    max_threads == 1  -> identical to ufsecp_ecdsa_batch_verify (serial).
 *  Each entry: [32-byte msg | 33-byte pubkey | 64-byte sig] = 129 bytes.
 *  Returns UFSECP_OK if ALL valid.
 *  MEMORY: this entry point parses the n wire rows into an O(n) internal
 *  ECDSABatchEntry array before verifying — the input is held in memory in full.
 *  For very large batches (hundreds of millions to billions of rows) feed the
 *  batch in segments (e.g. a few million rows per call, max_threads == 0 so the
 *  engine uses all cores on each segment) rather than one monolithic call.
 *  NOTE: integrators that already parallelise across their own thread pool
 *  should keep calling the single-threaded ufsecp_ecdsa_batch_verify per chunk
 *  to avoid nested thread pools / oversubscription. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_batch_verify_mt(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n, size_t max_threads);

/** Schnorr batch verify (multi-threaded): Schnorr twin of
 *  ufsecp_ecdsa_batch_verify_mt. Same contract and thread semantics
 *  (max_threads == 0 -> auto/hardware_concurrency, == 1 -> serial, == N -> up to N);
 *  variable-time over public data, so the boolean result is identical to the
 *  single-threaded ufsecp_schnorr_batch_verify for any thread count.
 *  Each entry: [32-byte xonly pubkey | 32-byte msg | 64-byte sig] = 128 bytes.
 *  Returns UFSECP_OK if ALL valid. Integrators that already parallelise across
 *  their own thread pool should keep calling the single-threaded variant per
 *  chunk to avoid nested pools / oversubscription. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_batch_verify_mt(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n, size_t max_threads);

/** Schnorr batch identify invalid: returns indices of invalid sigs.
 *  invalid_out: caller-owned array of size_t.
 *  invalid_count: in = invalid_out capacity, out = total number of invalid entries. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_batch_identify_invalid(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n,
    size_t* invalid_out, size_t* invalid_count);

/** ECDSA batch identify invalid: returns indices of invalid sigs.
 *  invalid_out: caller-owned array of size_t.
 *  invalid_count: in = invalid_out capacity, out = total number of invalid entries. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_batch_identify_invalid(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n,
    size_t* invalid_out, size_t* invalid_count);

/* ===========================================================================
 * Bitcoin Cash 2019 Schnorr (OP_CHECKSIG / OP_CHECKDATASIG) -- NOT BIP-340
 * ===========================================================================
 * Spec: https://upgradespecs.bitcoincashnode.org/2019-05-15-schnorr/
 *   sig = r[32] || s[32], e = SHA256(r || pubkey33 || msg32) mod n,
 *   R = s*G - e*P; valid iff R != O, R.y is a quadratic residue, x(R) == r.
 * pubkey33 is SEC1 compressed (0x02/0x03 prefix, x < p, on the curve).
 * Verification only: variable-time over public data.
 * Errors: NULL_ARG; BAD_PUBKEY (bad prefix, x >= p, off curve);
 *         BAD_SIG (r >= p, s >= n, s == 0 -- the reference rejects only s >= n;
 *         s == 0 cannot verify without a discrete log, see
 *         docs/SHIM_KNOWN_DIVERGENCES.md); VERIFY_FAIL. */

/** Verify one BCH Schnorr signature. Returns UFSECP_OK iff valid. */
UFSECP_API ufsecp_error_t ufsecp_bch_schnorr_verify(
    ufsecp_ctx* ctx,
    const uint8_t msg32[32],
    const uint8_t sig64[64],
    const uint8_t pubkey33[33]);

/** BCH Schnorr batch verify: verify N signatures in one call.
 *  Each entry: [33-byte compressed pubkey | 32-byte msg | 64-byte sig] = 129 bytes.
 *  Random 128-bit weights bound to every entry plus CSPRNG bytes; the result
 *  equals the AND of ufsecp_bch_schnorr_verify over the entries.
 *  n == 0 -> UFSECP_OK. A malformed entry fails the call with BAD_PUBKEY or
 *  BAD_SIG. Returns UFSECP_OK if ALL valid, else UFSECP_ERR_VERIFY_FAIL. */
UFSECP_API ufsecp_error_t ufsecp_bch_schnorr_batch_verify(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n);

/** BCH Schnorr batch identify: per-entry verdicts.
 *  Same 129-byte entry layout. results_out: caller-owned, n bytes; on
 *  UFSECP_OK results_out[i] = 1 if entry i is valid, else 0. Zeroed first, so
 *  on any error every entry reads as invalid. A malformed entry fails the call
 *  with BAD_PUBKEY or BAD_SIG. n == 0 -> UFSECP_OK. */
UFSECP_API ufsecp_error_t ufsecp_bch_schnorr_batch_identify(
    ufsecp_ctx* ctx,
    const uint8_t* entries, size_t n,
    uint8_t* results_out);

/* ===========================================================================
 * SHA-512
 * =========================================================================== */

/** SHA-512 hash. */
UFSECP_API ufsecp_error_t ufsecp_sha512(const uint8_t* data, size_t len,
                                        uint8_t digest64_out[64]);

/* ===========================================================================
 * Multi-scalar multiplication
 * =========================================================================== */

/** Shamir's trick: compute a*P + b*Q.
 *  All scalars are 32-byte big-endian. All points are 33-byte compressed. */
UFSECP_API ufsecp_error_t ufsecp_shamir_trick(
    ufsecp_ctx* ctx,
    const uint8_t a[32], const uint8_t P33[33],
    const uint8_t b[32], const uint8_t Q33[33],
    uint8_t out33[33]);

/** Multi-scalar multiplication: compute sum(scalars[i] * points[i]).
 *  scalars: n * 32 bytes contiguous. points: n * 33 bytes contiguous.
 *  Both contiguous byte spans must fit in size_t. */
UFSECP_API ufsecp_error_t ufsecp_multi_scalar_mul(
    ufsecp_ctx* ctx,
    const uint8_t* scalars, const uint8_t* points, size_t n,
    uint8_t out33[33]);

/* ===========================================================================
 * MuSig2 (BIP-327 multi-signatures)
 * =========================================================================== */

#define UFSECP_MUSIG2_PUBNONCE_LEN   66  /**< 33 + 33 bytes */
#define UFSECP_MUSIG2_AGGNONCE_LEN   66
#define UFSECP_MUSIG2_KEYAGG_LEN     165 /**< opaque serialised key agg context */
#define UFSECP_MUSIG2_SESSION_LEN    165 /**< opaque serialised session state, including participant count metadata */
#define UFSECP_MUSIG2_SECNONCE_LEN   64  /**< secret nonce (2 x 32 bytes) */

/** Aggregate public keys for MuSig2.
 *  pubkeys: n * 33-byte compressed public keys (BIP-327 plain public keys).
 *  keyagg_out: opaque context.
 *  The current fixed-size keyagg/session format supports 2 to 3 participants. */
UFSECP_API ufsecp_error_t ufsecp_musig2_key_agg(
    ufsecp_ctx* ctx,
    const uint8_t* pubkeys, size_t n,
    uint8_t keyagg_out[UFSECP_MUSIG2_KEYAGG_LEN],
    uint8_t agg_pubkey32_out[32]);

/** Generate MuSig2 nonce pair. */
UFSECP_API ufsecp_error_t ufsecp_musig2_nonce_gen(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    const uint8_t pubkey32[32],
    const uint8_t agg_pubkey32[32],
    const uint8_t msg32[32],
    const uint8_t extra_in[32],
    uint8_t secnonce_out[UFSECP_MUSIG2_SECNONCE_LEN],
    uint8_t pubnonce_out[UFSECP_MUSIG2_PUBNONCE_LEN]);

/** Aggregate public nonces.
 *  pubnonces must contain exactly n records of UFSECP_MUSIG2_PUBNONCE_LEN bytes.
 *  Each record must contain two valid 33-byte compressed curve points.
 *  n must be at least 2. */
UFSECP_API ufsecp_error_t ufsecp_musig2_nonce_agg(
    ufsecp_ctx* ctx,
    const uint8_t* pubnonces, size_t n,
    uint8_t aggnonce_out[UFSECP_MUSIG2_AGGNONCE_LEN]);

/** Start a MuSig2 signing session.
 *  keyagg must be a valid opaque context previously produced by ufsecp_musig2_key_agg.
 *  session_out binds the participant count from keyagg and must later be paired
 *  with exactly the same signer set arity during partial signing, verification,
 *  and aggregation.
 *
 *  SESSION TRUST BOUNDARY: session_out is signer-local state. Each signer must
 *  produce it here from the aggregate nonce it received and the message it
 *  intends to sign. ufsecp_musig2_partial_sign_v2 signs with the b and e stored
 *  in it without re-deriving them, so a session blob received from a coordinator
 *  or peer must NEVER be used for signing. */
UFSECP_API ufsecp_error_t ufsecp_musig2_start_sign_session(
    ufsecp_ctx* ctx,
    const uint8_t aggnonce[UFSECP_MUSIG2_AGGNONCE_LEN],
    const uint8_t keyagg[UFSECP_MUSIG2_KEYAGG_LEN],
    const uint8_t msg32[32],
    uint8_t session_out[UFSECP_MUSIG2_SESSION_LEN]);

/** Produce a MuSig2 partial signature — DISABLED (returns UFSECP_ERR_DEPRECATED_API).
 *
 *  v9 RT-001 / TASK-001 finalisation (2026-05-24):
 *    The v1 ABI cannot enforce the Rule-13 (privkey <-> signer_index) cross-
 *    check because the keyagg blob carries no per-signer pubkeys. Prior
 *    revisions left v1 functional for non-migrated callers; a fresh adversarial
 *    review confirmed that this kept the Rule-13 check silently disarmed and
 *    that v1 produced valid partial signatures for arbitrary (sk, signer_index)
 *    pairs. The only correct hardening without an ABI break is to fail-close
 *    unconditionally. v1 now returns UFSECP_ERR_DEPRECATED_API on every call;
 *    callers MUST migrate to ufsecp_musig2_partial_sign_v2(), which carries the
 *    pubkeys[] array and validates the binding at the ABI boundary.
 *
 *  Fail-closed behaviour preserved on every exit path: the output buffer is
 *  zeroed and the secnonce is consumed (zeroed) before the function returns —
 *  protecting callers that ignore the error code from accidental nonce reuse.
 *
 *  @deprecated Always returns UFSECP_ERR_DEPRECATED_API. Use ufsecp_musig2_partial_sign_v2(). */
UFSECP_DEPRECATED("ufsecp_musig2_partial_sign (v1) is disabled (v9 RT-001 / TASK-001): returns UFSECP_ERR_DEPRECATED_API on every call. Use ufsecp_musig2_partial_sign_v2() which takes a `pubkeys` array and validates privkey<->signer_index at the ABI boundary.")
UFSECP_API ufsecp_error_t ufsecp_musig2_partial_sign(
    ufsecp_ctx* ctx,
    uint8_t secnonce[UFSECP_MUSIG2_SECNONCE_LEN],
    const uint8_t privkey[32],
    const uint8_t keyagg[UFSECP_MUSIG2_KEYAGG_LEN],
    const uint8_t session[UFSECP_MUSIG2_SESSION_LEN],
    size_t signer_index,
    uint8_t partial_sig32_out[32]);

/** Produce a partial signature with signer-index cross-validation (SEC-001 fix).
 *  Identical to ufsecp_musig2_partial_sign() but also accepts the full pubkeys
 *  array (n * 33 bytes, compressed, same order as passed to ufsecp_musig2_key_agg)
 *  so that privkey <-> signer_index can be validated at the ABI boundary.
 *
 *  The validation derives pubkey = ct::generator_mul(privkey) (constant-time) and
 *  compares it against pubkeys[signer_index * 33 .. +33] in constant time.
 *  If they do not match, the function returns UFSECP_ERR_BAD_KEY.
 *  IMPORTANT: secnonce is zeroed on ALL exit paths (including validation failure)
 *  to prevent nonce reuse even when the wrong signer_index is supplied.
 *
 *  SESSION TRUST BOUNDARY: the session blob is signer-local state. This function
 *  signs with the nonce coefficient b and challenge e stored in the
 *  session and does NOT re-derive them (same contract as libsecp256k1's
 *  secp256k1_musig_session from secp256k1_musig_nonce_process). Each signer must
 *  produce the session itself with ufsecp_musig2_start_sign_session, from the
 *  aggregate nonce it received and the message it intends to sign. A session
 *  blob received from a coordinator or any other peer must NEVER be passed in.
 *
 *  @param pubkeys  Array of n compressed public keys (33 bytes each), in the same
 *                  order that was passed to ufsecp_musig2_key_agg.  Must not be NULL. */
UFSECP_API ufsecp_error_t ufsecp_musig2_partial_sign_v2(
    ufsecp_ctx* ctx,
    uint8_t secnonce[UFSECP_MUSIG2_SECNONCE_LEN],
    const uint8_t privkey[32],
    const uint8_t* pubkeys,
    const uint8_t keyagg[UFSECP_MUSIG2_KEYAGG_LEN],
    const uint8_t session[UFSECP_MUSIG2_SESSION_LEN],
    size_t signer_index,
    uint8_t partial_sig32_out[32]);

/** Verify a partial signature.
 *  keyagg must be a valid opaque context previously produced by ufsecp_musig2_key_agg.
 *  signer_index must be a valid participant index within the aggregated key set.
 *  session must carry the same participant count as keyagg. */
UFSECP_API ufsecp_error_t ufsecp_musig2_partial_verify(
    ufsecp_ctx* ctx,
    const uint8_t partial_sig32[32],
    const uint8_t pubnonce[UFSECP_MUSIG2_PUBNONCE_LEN],
    const uint8_t pubkey32[32],
    const uint8_t keyagg[UFSECP_MUSIG2_KEYAGG_LEN],
    const uint8_t session[UFSECP_MUSIG2_SESSION_LEN],
    size_t signer_index);

/** Aggregate partial signatures into a final BIP-340 Schnorr signature.
 *  partial_sigs must contain exactly n records of 32 bytes.
 *  n must be non-zero and must match the participant count bound into session. */
UFSECP_API ufsecp_error_t ufsecp_musig2_partial_sig_agg(
    ufsecp_ctx* ctx,
    const uint8_t* partial_sigs, size_t n,
    const uint8_t session[UFSECP_MUSIG2_SESSION_LEN],
    uint8_t sig64_out[64]);

/* ===========================================================================
 * FROST (Threshold signatures)
 * =========================================================================== */

#define UFSECP_FROST_SHARE_LEN         36   /**< 4 (from) + 32 (value) */
#define UFSECP_FROST_KEYPKG_LEN        141  /**< serialised key package */
#define UFSECP_FROST_NONCE_LEN         64   /**< hiding + binding nonce */
#define UFSECP_FROST_NONCE_COMMIT_LEN  70   /**< id + hiding_pt + binding_pt */

/** FROST key generation phase 1: produce commitment + shares.
 *  participant_id must be in [1, num_participants] and threshold must satisfy
 *  2 <= threshold <= num_participants.
 *  commits_out must have room for 8 + threshold * 33 bytes.
 *  shares_out must have room for num_participants * UFSECP_FROST_SHARE_LEN bytes.
 *  commits_out: commitment blob. shares_out: n shares of UFSECP_FROST_SHARE_LEN each. */
UFSECP_API ufsecp_error_t ufsecp_frost_keygen_begin(
    ufsecp_ctx* ctx,
    uint32_t participant_id, uint32_t threshold, uint32_t num_participants,
    const uint8_t seed[32],
    uint8_t* commits_out, size_t* commits_len,
    uint8_t* shares_out, size_t* shares_len);

/** FROST key generation phase 2: finalise key package.
 *  participant_id must be in [1, num_participants] and threshold must satisfy
 *  2 <= threshold <= num_participants.
 *  all_commits length must equal num_participants * (8 + threshold * 33) and
 *  must contain exactly num_participants unique commitment records, each with
 *  exactly threshold coefficients.
 *  received_shares length must equal num_participants * UFSECP_FROST_SHARE_LEN
 *  and must contain exactly num_participants unique share records. */
UFSECP_API ufsecp_error_t ufsecp_frost_keygen_finalize(
    ufsecp_ctx* ctx,
    uint32_t participant_id,
    const uint8_t* all_commits, size_t commits_len,
    const uint8_t* received_shares, size_t shares_len,
    uint32_t threshold, uint32_t num_participants,
    uint8_t keypkg_out[UFSECP_FROST_KEYPKG_LEN]);

/** Generate FROST signing nonce.
 *  participant_id must be non-zero and use the protocol's 1-based participant numbering. */
UFSECP_API ufsecp_error_t ufsecp_frost_sign_nonce_gen(
    ufsecp_ctx* ctx,
    uint32_t participant_id,
    const uint8_t nonce_seed[32],
    uint8_t nonce_out[UFSECP_FROST_NONCE_LEN],
    uint8_t nonce_commit_out[UFSECP_FROST_NONCE_COMMIT_LEN]);

/** Produce FROST partial signature.
 *  nonce_commits must contain exactly n_signers records of
 *  UFSECP_FROST_NONCE_COMMIT_LEN bytes and n_signers must be non-zero.
 *  Signer IDs in nonce_commits must be unique, within the key package participant
 *  range, and must include the caller's own participant ID exactly once. */
UFSECP_API ufsecp_error_t ufsecp_frost_sign(
    ufsecp_ctx* ctx,
    const uint8_t keypkg[UFSECP_FROST_KEYPKG_LEN],
    uint8_t nonce[UFSECP_FROST_NONCE_LEN],
    const uint8_t msg32[32],
    const uint8_t* nonce_commits, size_t n_signers,
    uint8_t partial_sig_out[36]);

/** Verify FROST partial signature.
 *  verification_share33: 33-byte compressed signer verification share Y_i.
 *  nonce_commits must contain exactly n_signers records of
 *  UFSECP_FROST_NONCE_COMMIT_LEN bytes and n_signers must be non-zero.
 *  partial_sig[0..3] and all nonce commitment signer IDs must be non-zero and
 *  unique, and partial_sig's signer ID must appear exactly once in
 *  nonce_commits. */
UFSECP_API ufsecp_error_t ufsecp_frost_verify_partial(
    ufsecp_ctx* ctx,
    const uint8_t partial_sig[36],
    const uint8_t verification_share33[33],
    const uint8_t* nonce_commits, size_t n_signers,
    const uint8_t msg32[32],
    const uint8_t group_pubkey33[33]);

/** Aggregate FROST partial signatures into final Schnorr signature.
 *  partial_sigs must contain exactly n records of 36 bytes.
 *  nonce_commits must contain exactly n_signers records of
 *  UFSECP_FROST_NONCE_COMMIT_LEN bytes.
 *  Both n and n_signers must be non-zero and must describe the same signer set.
 *  Partial signature IDs and nonce commitment IDs must be unique, non-zero, and
 *  each partial signature signer must appear exactly once in nonce_commits. */
UFSECP_API ufsecp_error_t ufsecp_frost_aggregate(
    ufsecp_ctx* ctx,
    const uint8_t* partial_sigs, size_t n,
    const uint8_t* nonce_commits, size_t n_signers,
    const uint8_t group_pubkey33[33],
    const uint8_t msg32[32],
    uint8_t sig64_out[64]);

/* -- BIP-445 FROST signing for BIP340 (DRAFT spec, Version 0.12.1) ---------
 * Spec-exact BIP-445 ("BIP0445/..." tags), pinned to the reference
 * implementation and vectors at upstream commit
 * ba299badfbe647e670686de75578dd501a627028. SEPARATE from, and
 * wire-incompatible with, ufsecp_frost_* above (1-based ids, RFC-9591-style
 * binding, 32-byte messages, no tweaks); those functions are unchanged.
 *
 * Conventions (exactly as the spec):
 *   - participant ids are 0-based, 0 <= id <= n - 1, n <= 128;
 *   - pubshares / thresh_pk are 33-byte compressed points;
 *   - secnonce = k1 || k2 (64 bytes, treat as OPAQUE and single-use),
 *     pubnonce = cbytes(R1) || cbytes(R2) (66 bytes),
 *     aggnonce = cbytes_ext(R1) || cbytes_ext(R2) (66 bytes; a half may be
 *     33 zero bytes = point at infinity);
 *   - msg is any length: msg may be NULL only when msg_len == 0.
 * Session parameters (shared by sign / deterministic_sign / verify / agg):
 *   n, t, ids[u] (uint32_t), pubshares33 (u * 33 bytes; NULL = absent where
 *   the spec allows it), thresh_pk33, tweaks32 (n_tweaks * 32 bytes),
 *   is_xonly (n_is_xonly bytes, 0 = plain tweak, non-zero = x-only tweak),
 *   msg / msg_len. n_tweaks and n_is_xonly are separate so the spec's
 *   length-mismatch check is reachable; tweaks32 / is_xonly may be NULL only
 *   when their count is 0.
 *
 * Errors. A spec ValueError returns UFSECP_ERR_BAD_INPUT (BAD_KEY for an
 * out-of-range secshare or a secshare that does not match the signer's
 * pubshare; BAD_PUBKEY for an undecodable thresh_pk or pubshare) and sets
 * ufsecp_last_error_msg() to the spec's exact message string. A spec
 * InvalidContributionError returns UFSECP_ERR_BAD_INPUT and reports the
 * culprit through the optional blame_out / culprit_out (either may be NULL):
 *   *blame_out = UFSECP_BIP445_BLAME_SIGNER, *culprit_out = position of the
 *                offending entry in the input list, or
 *   *blame_out = UFSECP_BIP445_BLAME_COORDINATOR (the spec's signer_index =
 *                None; *culprit_out = 0).
 * The contribution kind is fixed per function: nonce_agg / partial_sig_verify
 * -> pubnonce, sign -> aggnonce, deterministic_sign -> aggothernonce,
 * partial_sig_agg -> psig. On every other outcome *blame_out =
 * UFSECP_BIP445_BLAME_NONE and *culprit_out = 0.
 * Every output buffer is zeroed first whenever it is non-NULL, so it holds
 * zeros after EVERY failure. Built with SECP256K1_BUILD_FROST. */
#define UFSECP_BIP445_MAX_PARTICIPANTS   128
#define UFSECP_BIP445_SECNONCE_LEN       64   /**< k1 || k2 (opaque, single-use) */
#define UFSECP_BIP445_PUBNONCE_LEN       66   /**< cbytes(R1) || cbytes(R2) */
#define UFSECP_BIP445_AGGNONCE_LEN       66   /**< cbytes_ext(R1) || cbytes_ext(R2) */
#define UFSECP_BIP445_PSIG_LEN           32
#define UFSECP_BIP445_BLAME_NONE         0u
#define UFSECP_BIP445_BLAME_SIGNER       1u
#define UFSECP_BIP445_BLAME_COORDINATOR  2u

/** BIP-445 ValidateThresholdInfo(t, thresh_pk, pubshares). Variable-time.
 *  pubshares33 holds n entries of 33 bytes; present[i] == 0 marks entry i as
 *  unavailable (its bytes are ignored); present == NULL means all present.
 *  @return UFSECP_OK if the threshold info is valid;
 *          UFSECP_ERR_NULL_ARG if ctx or thresh_pk33 is NULL, or pubshares33
 *            is NULL with n > 0;
 *          UFSECP_ERR_BAD_PUBKEY if thresh_pk33 or a present pubshare does not
 *            decode;
 *          UFSECP_ERR_BAD_INPUT for every other spec ValueError. */
UFSECP_API ufsecp_error_t ufsecp_bip445_validate_threshold_info(
    ufsecp_ctx* ctx,
    uint32_t t,
    const uint8_t thresh_pk33[33],
    const uint8_t* pubshares33,
    const uint8_t* present,
    size_t n);

/** BIP-445 thresh_pubkey_and_tweak: apply plain / x-only tweaks in order.
 *  Variable-time. Outputs the tweaked threshold key (33-byte compressed) and
 *  its x-only form (the BIP340 key the final signature verifies under).
 *  @return UFSECP_OK; UFSECP_ERR_NULL_ARG; UFSECP_ERR_BAD_PUBKEY if
 *          thresh_pk33 does not decode; UFSECP_ERR_BAD_INPUT if the counts
 *          differ, a tweak is >= n, or a tweaked key is infinity. */
UFSECP_API ufsecp_error_t ufsecp_bip445_thresh_pubkey_and_tweak(
    ufsecp_ctx* ctx,
    const uint8_t thresh_pk33[33],
    const uint8_t* tweaks32, size_t n_tweaks,
    const uint8_t* is_xonly, size_t n_is_xonly,
    uint8_t tweaked_pk33_out[33],
    uint8_t tweaked_xonly32_out[32]);

/** BIP-445 NonceGen with caller randomness (the spec's nonce_gen_internal).
 *  rand32 MUST be fresh uniform randomness on every call. Optional inputs
 *  (NULL = absent): secshare32, signer_id (must be < 128), pubshare33,
 *  thresh_pk_xonly32, msg (absent != empty), extra_in (absent == empty).
 *  Constant-time in rand32 and secshare32.
 *  @return UFSECP_OK; UFSECP_ERR_NULL_ARG if ctx, rand32, secnonce_out or
 *          pubnonce_out is NULL, or msg / extra_in is NULL with a non-zero
 *          length; UFSECP_ERR_BAD_INPUT if *signer_id >= 128, or if
 *          extra_in_len > 0xFFFFFFFF ("The extra_in input is too long.",
 *          rejected before extra_in is read; outputs zeroed);
 *          UFSECP_ERR_INTERNAL if a derived nonce is zero (negligible). */
UFSECP_API ufsecp_error_t ufsecp_bip445_nonce_gen(
    ufsecp_ctx* ctx,
    const uint8_t rand32[32],
    const uint8_t* secshare32,
    const uint32_t* signer_id,
    const uint8_t* pubshare33,
    const uint8_t* thresh_pk_xonly32,
    const uint8_t* msg, size_t msg_len,
    const uint8_t* extra_in, size_t extra_in_len,
    uint8_t secnonce_out[UFSECP_BIP445_SECNONCE_LEN],
    uint8_t pubnonce_out[UFSECP_BIP445_PUBNONCE_LEN]);

/** BIP-445 NonceAgg(pubnonces). Variable-time. pubnonces holds n entries of
 *  66 bytes. An undecodable pubnonce is an InvalidContributionError blamed on
 *  its position (UFSECP_BIP445_BLAME_SIGNER).
 *  @return UFSECP_OK; UFSECP_ERR_NULL_ARG; UFSECP_ERR_BAD_INPUT. */
UFSECP_API ufsecp_error_t ufsecp_bip445_nonce_agg(
    ufsecp_ctx* ctx,
    const uint8_t* pubnonces, size_t n,
    uint8_t aggnonce_out[UFSECP_BIP445_AGGNONCE_LEN],
    uint32_t* blame_out, size_t* culprit_out);

/** BIP-445 Sign(secnonce, secshare, signer_id, session_ctx).
 *  Constant-time in secnonce and secshare. secnonce is CONSUMED: it is
 *  overwritten with zeros on EVERY return path (whenever non-NULL), so a
 *  second call with the same buffer fails with "The first half of secnonce is
 *  out of range.". An undecodable aggnonce half is an InvalidContributionError
 *  blamed on the coordinator. pubshares33 may be NULL.
 *  @return UFSECP_OK; UFSECP_ERR_NULL_ARG; UFSECP_ERR_BAD_KEY (secshare zero /
 *          >= n, or it does not match the signer's pubshare);
 *          UFSECP_ERR_BAD_PUBKEY (a pubshare does not decode);
 *          UFSECP_ERR_BAD_INPUT (every other spec error);
 *          UFSECP_ERR_INTERNAL (failed self-verification, negligible). */
UFSECP_API ufsecp_error_t ufsecp_bip445_sign(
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
    uint32_t* blame_out, size_t* culprit_out);

/** BIP-445 DeterministicSign(secshare, signer_id, aggothernonce, ..., aux_rand).
 *  Stateless signing for the LAST signer of a round. aggothernonce must be
 *  NULL iff u == 1; aux_rand32 is optional (NULL = absent). Constant-time in
 *  secshare32 and aux_rand32. An undecodable aggothernonce is an
 *  InvalidContributionError blamed on the coordinator. Outputs this signer's
 *  pubnonce (to be sent to the coordinator) and its partial signature.
 *  @return as ufsecp_bip445_sign. */
UFSECP_API ufsecp_error_t ufsecp_bip445_deterministic_sign(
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
    uint32_t* blame_out, size_t* culprit_out);

/** BIP-445 PartialSigVerify(psig, pubnonces, ..., i). Variable-time.
 *  pubnonces and pubshares33 each hold u entries (66 / 33 bytes);
 *  signer_index is the position i of the signer in ids. An undecodable
 *  pubnonce is an InvalidContributionError blamed on its position.
 *  @return UFSECP_OK if the partial signature is valid;
 *          UFSECP_ERR_VERIFY_FAIL only for a well-formed but invalid psig
 *            (psig >= n, or the verification equation fails);
 *          UFSECP_ERR_NULL_ARG;
 *          UFSECP_ERR_BAD_INPUT with blame (UFSECP_BIP445_BLAME_SIGNER,
 *            culprit = its position) for an undecodable pubnonce;
 *          UFSECP_ERR_BAD_PUBKEY if a pubshare does not decode;
 *          UFSECP_ERR_BAD_INPUT (other spec errors). */
UFSECP_API ufsecp_error_t ufsecp_bip445_partial_sig_verify(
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
    uint32_t* blame_out, size_t* culprit_out);

/** BIP-445 PartialSigAgg(psigs, session_ctx) -> 64-byte BIP340 signature.
 *  Variable-time. psigs holds n_psigs entries of 32 bytes (must equal u). A
 *  psig >= n is an InvalidContributionError blamed on its position.
 *  pubshares33 may be NULL.
 *  @return UFSECP_OK; UFSECP_ERR_NULL_ARG; UFSECP_ERR_BAD_PUBKEY;
 *          UFSECP_ERR_BAD_INPUT. */
UFSECP_API ufsecp_error_t ufsecp_bip445_partial_sig_agg(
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
    uint32_t* blame_out, size_t* culprit_out);

/* -- ChillDKG distributed key generation for FROST (DRAFT spec, v0.3.0-dev) --
 * Spec-exact ChillDKG ("BIP DKG/..." tags; Status DRAFT, Version 0.3.0-dev,
 * "Requires: 445"), pinned to the reference implementation and vectors of
 * BlockstreamResearch/bip-frost-dkg at upstream commit
 * 6d02583c7c251125f88552915b70380816a6e6e6. Its output feeds the
 * ufsecp_bip445_* functions above directly: the threshold public key and the
 * pubshares are 33-byte compressed points, the secret share is 32 bytes and
 * participant ids are the same 0-based ids.
 *
 * Conventions (exactly as the spec):
 *   - session parameters = hostpubkeys33 (n entries of 33 bytes, compressed
 *     host public keys, in the agreed order) and the threshold t,
 *     1 <= t <= n <= 128 (otherwise the spec's ThresholdOrCountError);
 *   - every message, the recovery data and the investigation messages are
 *     the spec's byte serialisations; their lengths are given by the
 *     UFSECP_CHILLDKG_*_LEN macros below and are checked against (t, n);
 *   - lists of variable-length participant messages are passed as one
 *     concatenated buffer plus an array of per-message lengths, so the spec's
 *     per-message length check is reachable;
 *   - states (state1, state2, cstate, invdata) are OPAQUE, versioned byte
 *     blobs of the given length. Each is SINGLE USE: the consuming function
 *     overwrites the caller's buffer with zeros on EVERY return path after
 *     the up-front capacity check (UFSECP_ERR_BUF_TOO_SMALL leaves the state
 *     intact), so a second call with the same buffer fails
 *     (UFSECP_CHILLDKG_FAULT_INVALID_STATE).
 *     state2 and invdata contain SECRETS (the secret share, decryption pads):
 *     keep them as confidential as the host secret key and erase any copy.
 *   - an output buffer of a given length must be at least as large as the
 *     corresponding *_LEN macro (UFSECP_ERR_BUF_TOO_SMALL otherwise; the
 *     state-consuming functions check this BEFORE consuming the state).
 *
 * Errors. A spec exception returns a non-OK code, sets
 * ufsecp_last_error_msg() to the reference's message (or the exception
 * class name where the reference has none) and, when fault_out is non-NULL,
 * reports the exception kind and the culprit identity:
 *   HOSTSECKEY -> UFSECP_ERR_BAD_KEY; INVALID_HOSTPUBKEY -> UFSECP_ERR_BAD_PUBKEY;
 *   INVALID_RECOVERY_ACK -> UFSECP_ERR_VERIFY_FAIL; INTERNAL -> UFSECP_ERR_INTERNAL;
 *   every other kind -> UFSECP_ERR_BAD_INPUT.
 * fault_out->participant_id is the culprit for INVALID_HOSTPUBKEY,
 * FAULTY_PARTICIPANT, FAULTY_PARTICIPANT_OR_COORDINATOR and
 * INVALID_RECOVERY_ACK, and the first duplicate for DUPLICATE_HOSTPUBKEY
 * (participant_id2 = the second); otherwise both are 0. On success and on
 * NULL_ARG / BUF_TOO_SMALL, fault_out->kind is UFSECP_CHILLDKG_FAULT_NONE.
 * Every output buffer is zeroed first whenever it is non-NULL, so it holds
 * zeros after EVERY failure. Built with SECP256K1_BUILD_FROST. */
#define UFSECP_CHILLDKG_MAX_PARTICIPANTS 128
#define UFSECP_CHILLDKG_PMSG1_LEN(t, n)  (33u * (size_t)(t) + 32u * (size_t)(n) + 97u)
#define UFSECP_CHILLDKG_PMSG2_LEN        64u
#define UFSECP_CHILLDKG_CMSG1_LEN(t, n)  (162u * (size_t)(n) + 33u * ((size_t)(t) - 1u))
#define UFSECP_CHILLDKG_CMSG2_LEN(n)     (64u * (size_t)(n))
#define UFSECP_CHILLDKG_CINV_LEN(n)      (65u * (size_t)(n))
#define UFSECP_CHILLDKG_RECOVERY_DATA_LEN(t, n) (4u + 33u * (size_t)(t) + 162u * (size_t)(n))
#define UFSECP_CHILLDKG_STATE1_LEN(n)    (82u + 33u * (size_t)(n))
#define UFSECP_CHILLDKG_STATE2_LEN(t, n) (40u + 33u * (size_t)(t) + 98u * (size_t)(n))
#define UFSECP_CHILLDKG_CSTATE_LEN(t, n) (8u + 33u * (size_t)(t) + 98u * (size_t)(n))
#define UFSECP_CHILLDKG_INVDATA_LEN(n)   (109u + 32u * (size_t)(n))

/* fault_out->kind: the spec exception that was raised. */
#define UFSECP_CHILLDKG_FAULT_NONE                               0u
#define UFSECP_CHILLDKG_FAULT_HOSTSECKEY                         1u
#define UFSECP_CHILLDKG_FAULT_INVALID_HOSTPUBKEY                 2u
#define UFSECP_CHILLDKG_FAULT_DUPLICATE_HOSTPUBKEY               3u
#define UFSECP_CHILLDKG_FAULT_THRESHOLD_OR_COUNT                 4u
#define UFSECP_CHILLDKG_FAULT_RANDOMNESS                         5u
#define UFSECP_CHILLDKG_FAULT_LENGTH_DOES_NOT_MATCH_PARAMS       6u
#define UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT                 7u
#define UFSECP_CHILLDKG_FAULT_FAULTY_PARTICIPANT_OR_COORDINATOR  8u
#define UFSECP_CHILLDKG_FAULT_FAULTY_COORDINATOR                 9u
#define UFSECP_CHILLDKG_FAULT_UNKNOWN_FAULTY_PARTICIPANT_OR_COORDINATOR 10u
#define UFSECP_CHILLDKG_FAULT_RECOVERY_DATA                      11u
#define UFSECP_CHILLDKG_FAULT_INVALID_RECOVERY_ACK               12u
#define UFSECP_CHILLDKG_FAULT_INVALID_STATE                      13u  /**< malformed / reused state */
#define UFSECP_CHILLDKG_FAULT_INTERNAL                           14u

typedef struct {
    uint32_t kind;            /**< UFSECP_CHILLDKG_FAULT_* */
    uint32_t participant_id;  /**< culprit / suspect, or the first duplicate */
    uint32_t participant_id2; /**< the second duplicate (DUPLICATE_HOSTPUBKEY) */
} ufsecp_chilldkg_fault;

/** hostpubkey_gen(hostseckey): the 33-byte compressed host public key.
 *  Constant-time in hostseckey32.
 *  @return UFSECP_OK; UFSECP_ERR_NULL_ARG; UFSECP_ERR_BAD_KEY (zero or >= n). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_hostpubkey_gen(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    uint8_t hostpubkey33_out[33]);

/** params_hash(params): 32-byte hash for out-of-band comparison. Variable-time.
 *  @return UFSECP_OK; UFSECP_ERR_NULL_ARG (ctx / output NULL, or hostpubkeys33
 *          NULL with n > 0); BAD_PUBKEY / BAD_INPUT for the spec errors. */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_params_hash(
    ufsecp_ctx* ctx,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    uint8_t params_hash32_out[32],
    ufsecp_chilldkg_fault* fault_out);

/** participant_step1(hostseckey, params, random). random32 MUST be fresh
 *  randomness. Writes state1 (UFSECP_CHILLDKG_STATE1_LEN(n) bytes) and pmsg1
 *  (UFSECP_CHILLDKG_PMSG1_LEN(t, n) bytes). Constant-time in hostseckey32 and
 *  random32.
 *  @return UFSECP_OK; NULL_ARG; BUF_TOO_SMALL; BAD_KEY (HOSTSECKEY: invalid,
 *          or not in hostpubkeys); BAD_PUBKEY; BAD_INPUT (RANDOMNESS for an
 *          all-zero random32, THRESHOLD_OR_COUNT, DUPLICATE_HOSTPUBKEY). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_participant_step1(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t random32[32],
    uint8_t* state1_out, size_t state1_len,
    uint8_t* pmsg1_out, size_t pmsg1_len,
    ufsecp_chilldkg_fault* fault_out);

/** participant_step2(hostseckey, state1, cmsg1, aux_rand). state1 is CONSUMED
 *  (zeroed on every return path). Writes state2 (SECRET,
 *  UFSECP_CHILLDKG_STATE2_LEN(t, n) bytes) and pmsg2 (64 bytes). On
 *  UNKNOWN_FAULTY_PARTICIPANT_OR_COORDINATOR, invdata_out (optional; SECRET,
 *  UFSECP_CHILLDKG_INVDATA_LEN(n) bytes) receives the investigation data for
 *  ufsecp_chilldkg_participant_investigate. Constant-time in hostseckey32,
 *  the decrypted share and aux_rand32.
 *  @return UFSECP_OK; NULL_ARG; BUF_TOO_SMALL; BAD_KEY; BAD_INPUT
 *          (LENGTH_DOES_NOT_MATCH_PARAMS, FAULTY_COORDINATOR,
 *          FAULTY_PARTICIPANT_OR_COORDINATOR with the suspect,
 *          UNKNOWN_FAULTY_PARTICIPANT_OR_COORDINATOR, INVALID_STATE). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_participant_step2(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    uint8_t* state1, size_t state1_len,
    const uint8_t* cmsg1, size_t cmsg1_len,
    const uint8_t aux_rand32[32],
    uint8_t* state2_out, size_t state2_len,
    uint8_t pmsg2_out[64],
    uint8_t* invdata_out, size_t invdata_len,
    ufsecp_chilldkg_fault* fault_out);

/** participant_finalize(state2, cmsg2). state2 is CONSUMED (zeroed on every
 *  return path). Outputs the secret share (32 bytes), the threshold public
 *  key (33 bytes), the n pubshares (n * 33 bytes) and the recovery data
 *  (UFSECP_CHILLDKG_RECOVERY_DATA_LEN(t, n) bytes).
 *  @return UFSECP_OK; NULL_ARG; BUF_TOO_SMALL; BAD_INPUT
 *          (LENGTH_DOES_NOT_MATCH_PARAMS, FAULTY_COORDINATOR, INVALID_STATE). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_participant_finalize(
    ufsecp_ctx* ctx,
    uint8_t* state2, size_t state2_len,
    const uint8_t* cmsg2, size_t cmsg2_len,
    uint8_t secshare32_out[32],
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* recovery_data_out, size_t recovery_data_len,
    ufsecp_chilldkg_fault* fault_out);

/** participant_investigate(error, cinv). invdata (from participant_step2) is
 *  CONSUMED (zeroed on every return path). NEVER returns UFSECP_OK: the
 *  verdict is fault_out->kind = FAULTY_PARTICIPANT_OR_COORDINATOR (suspect in
 *  participant_id) or FAULTY_COORDINATOR (UFSECP_ERR_BAD_INPUT), or
 *  LENGTH_DOES_NOT_MATCH_PARAMS / INVALID_STATE (BAD_INPUT), or INTERNAL when
 *  every input is consistent. Constant-time in the decrypted partial shares. */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_participant_investigate(
    ufsecp_ctx* ctx,
    uint8_t* invdata, size_t invdata_len,
    const uint8_t* cinv, size_t cinv_len,
    ufsecp_chilldkg_fault* fault_out);

/** coordinator_step1(pmsgs1, params). Variable-time. pmsgs1 holds n_pmsgs1
 *  concatenated messages, pmsg1_lens[i] the length of message i. Writes
 *  cstate (UFSECP_CHILLDKG_CSTATE_LEN(t, n)) and cmsg1
 *  (UFSECP_CHILLDKG_CMSG1_LEN(t, n)).
 *  @return UFSECP_OK; NULL_ARG; BUF_TOO_SMALL; BAD_PUBKEY; BAD_INPUT
 *          (THRESHOLD_OR_COUNT, DUPLICATE_HOSTPUBKEY,
 *          LENGTH_DOES_NOT_MATCH_PARAMS, FAULTY_PARTICIPANT with the culprit). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_coordinator_step1(
    ufsecp_ctx* ctx,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t* pmsgs1, const size_t* pmsg1_lens, size_t n_pmsgs1,
    uint8_t* cstate_out, size_t cstate_len,
    uint8_t* cmsg1_out, size_t cmsg1_len,
    ufsecp_chilldkg_fault* fault_out);

/** coordinator_finalize(cstate, pmsgs2). cstate is CONSUMED. pmsgs2 holds
 *  n_pmsgs2 signatures of 64 bytes. Outputs cmsg2 (64n), the threshold public
 *  key, the pubshares (n * 33) and the recovery data. Variable-time.
 *  @return UFSECP_OK; NULL_ARG; BUF_TOO_SMALL; BAD_INPUT
 *          (LENGTH_DOES_NOT_MATCH_PARAMS, FAULTY_PARTICIPANT with the culprit,
 *          INVALID_STATE). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_coordinator_finalize(
    ufsecp_ctx* ctx,
    uint8_t* cstate, size_t cstate_len,
    const uint8_t* pmsgs2, size_t n_pmsgs2,
    uint8_t* cmsg2_out, size_t cmsg2_len,
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* recovery_data_out, size_t recovery_data_len,
    ufsecp_chilldkg_fault* fault_out);

/** coordinator_investigate(pmsgs1, params). Variable-time. Writes n
 *  investigation messages of UFSECP_CHILLDKG_CINV_LEN(n) bytes each,
 *  concatenated (message i is for participant i).
 *  @return as ufsecp_chilldkg_coordinator_step1. */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_coordinator_investigate(
    ufsecp_ctx* ctx,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t* pmsgs1, const size_t* pmsg1_lens, size_t n_pmsgs1,
    uint8_t* cinvs_out, size_t cinvs_len,
    ufsecp_chilldkg_fault* fault_out);

/** participant_recover(hostseckey, recovery_data). Recovers the secret share,
 *  the threshold info (t, threshold public key, pubshares) and the session's
 *  hostpubkeys; *n_out = n. pubshares33_out / hostpubkeys33_out must hold
 *  n * 33 bytes (n <= 128). Constant-time in hostseckey32 and the share.
 *  @return UFSECP_OK; NULL_ARG; BUF_TOO_SMALL; BAD_KEY (HOSTSECKEY);
 *          BAD_INPUT (RECOVERY_DATA, FAULTY_PARTICIPANT_OR_COORDINATOR). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_participant_recover(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    const uint8_t* recovery_data, size_t recovery_data_len,
    uint8_t secshare32_out[32],
    uint32_t* t_out,
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* hostpubkeys33_out, size_t hostpubkeys_len,
    size_t* n_out,
    ufsecp_chilldkg_fault* fault_out);

/** coordinator_recover(recovery_data). Variable-time. Outputs as
 *  ufsecp_chilldkg_participant_recover without the secret share.
 *  @return UFSECP_OK; NULL_ARG; BUF_TOO_SMALL; BAD_INPUT (RECOVERY_DATA). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_coordinator_recover(
    ufsecp_ctx* ctx,
    const uint8_t* recovery_data, size_t recovery_data_len,
    uint32_t* t_out,
    uint8_t thresh_pk33_out[33],
    uint8_t* pubshares33_out, size_t pubshares_len,
    uint8_t* hostpubkeys33_out, size_t hostpubkeys_len,
    size_t* n_out,
    ufsecp_chilldkg_fault* fault_out);

/** participant_recovery_ack_sign(hostseckey, recovery_data, params, aux_rand):
 *  a 64-byte acknowledgment signature over the transcript in the recovery
 *  data (not the certificate). Constant-time in hostseckey32 / aux_rand32.
 *  @return UFSECP_OK; NULL_ARG; BAD_KEY; BAD_PUBKEY; BAD_INPUT
 *          (RECOVERY_DATA, THRESHOLD_OR_COUNT, DUPLICATE_HOSTPUBKEY). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_recovery_ack_sign(
    ufsecp_ctx* ctx,
    const uint8_t hostseckey32[32],
    const uint8_t* recovery_data, size_t recovery_data_len,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t aux_rand32[32],
    uint8_t ack_sig64_out[64],
    ufsecp_chilldkg_fault* fault_out);

/** participant_recovery_acks_verify(recovery_data, params, ack_sigs).
 *  Variable-time. ack_sigs64 holds n_acks signatures of 64 bytes, in
 *  hostpubkeys order.
 *  @return UFSECP_OK if every acknowledgment is valid; UFSECP_ERR_VERIFY_FAIL
 *          (INVALID_RECOVERY_ACK, participant_id = the first invalid one);
 *          NULL_ARG; BAD_PUBKEY; BAD_INPUT (RECOVERY_DATA,
 *          LENGTH_DOES_NOT_MATCH_PARAMS, THRESHOLD_OR_COUNT,
 *          DUPLICATE_HOSTPUBKEY). */
UFSECP_API ufsecp_error_t ufsecp_chilldkg_recovery_acks_verify(
    ufsecp_ctx* ctx,
    const uint8_t* recovery_data, size_t recovery_data_len,
    const uint8_t* hostpubkeys33, size_t n, uint32_t t,
    const uint8_t* ack_sigs64, size_t n_acks,
    ufsecp_chilldkg_fault* fault_out);

/* ===========================================================================
 * Adaptor signatures (Atomic swaps / DLCs)
 * =========================================================================== */

#define UFSECP_SCHNORR_ADAPTOR_SIG_LEN 97  /**< 33 R_hat + 32 s_hat + 32 proof */
/* GHSA-c7q2-gv3g-rgxm: DLEQ-bound layout. 33 R_hat(=k*G) + 33 R(=k*T) + 32 s_hat +
 * 32 dleq_e + 32 dleq_s = 162. r is derived as R.x mod n (not transmitted). The
 * DLEQ proof (e,s) binds r to the adaptor point; the previous 130-byte zero-padded
 * "proof" was never produced/verified, so adaptor_verify==OK did not imply
 * adaptability. This is a breaking wire-format change for ECDSA adaptor signatures. */
#define UFSECP_ECDSA_ADAPTOR_SIG_LEN   162 /**< 33 R_hat + 33 R + 32 s_hat + 32 dleq_e + 32 dleq_s */

/** BIP-340 Schnorr adaptor pre-sign. adaptor_point: 33-byte compressed. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_adaptor_sign(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    const uint8_t msg32[32],
    const uint8_t adaptor_point33[33],
    const uint8_t aux_rand[32],
    uint8_t pre_sig_out[UFSECP_SCHNORR_ADAPTOR_SIG_LEN]);

/** Verify Schnorr adaptor pre-signature. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_adaptor_verify(
    ufsecp_ctx* ctx,
    const uint8_t pre_sig[UFSECP_SCHNORR_ADAPTOR_SIG_LEN],
    const uint8_t pubkey_x[32],
    const uint8_t msg32[32],
    const uint8_t adaptor_point33[33]);

/** Adapt a Schnorr pre-signature into a valid signature. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_adaptor_adapt(
    ufsecp_ctx* ctx,
    const uint8_t pre_sig[UFSECP_SCHNORR_ADAPTOR_SIG_LEN],
    const uint8_t adaptor_secret[32],
    uint8_t sig64_out[64]);

/** Extract adaptor secret from pre-signature + completed signature. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_adaptor_extract(
    ufsecp_ctx* ctx,
    const uint8_t pre_sig[UFSECP_SCHNORR_ADAPTOR_SIG_LEN],
    const uint8_t sig64[64],
    uint8_t secret32_out[32]);

/** ECDSA adaptor pre-sign. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_adaptor_sign(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    const uint8_t msg32[32],
    const uint8_t adaptor_point33[33],
    uint8_t pre_sig_out[UFSECP_ECDSA_ADAPTOR_SIG_LEN]);

/** Verify ECDSA adaptor pre-signature. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_adaptor_verify(
    ufsecp_ctx* ctx,
    const uint8_t pre_sig[UFSECP_ECDSA_ADAPTOR_SIG_LEN],
    const uint8_t pubkey33[33],
    const uint8_t msg32[32],
    const uint8_t adaptor_point33[33]);

/** Adapt ECDSA pre-signature into valid signature. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_adaptor_adapt(
    ufsecp_ctx* ctx,
    const uint8_t pre_sig[UFSECP_ECDSA_ADAPTOR_SIG_LEN],
    const uint8_t adaptor_secret[32],
    uint8_t sig64_out[64]);

/** Extract adaptor secret from ECDSA pre-sig + completed sig. */
UFSECP_API ufsecp_error_t ufsecp_ecdsa_adaptor_extract(
    ufsecp_ctx* ctx,
    const uint8_t pre_sig[UFSECP_ECDSA_ADAPTOR_SIG_LEN],
    const uint8_t sig64[64],
    uint8_t secret32_out[32]);

/* ===========================================================================
 * Pedersen commitments
 * =========================================================================== */

/** Pedersen commitment: C = value * H + blinding * G.
 *  commitment33_out: 33-byte compressed point. */
UFSECP_API ufsecp_error_t ufsecp_pedersen_commit(
    ufsecp_ctx* ctx,
    const uint8_t value[32],
    const uint8_t blinding[32],
    uint8_t commitment33_out[33]);

/** Verify Pedersen commitment. */
UFSECP_API ufsecp_error_t ufsecp_pedersen_verify(
    ufsecp_ctx* ctx,
    const uint8_t commitment33[33],
    const uint8_t value[32],
    const uint8_t blinding[32]);

/** Verify that sum of positive commitments equals sum of negative commitments.
 *  pos/neg: arrays of 33-byte compressed commitments. */
UFSECP_API ufsecp_error_t ufsecp_pedersen_verify_sum(
    ufsecp_ctx* ctx,
    const uint8_t* pos, size_t n_pos,
    const uint8_t* neg, size_t n_neg);

/** Compute blinding sum: sum(in) - sum(out).
 *  blinds: all blindings contiguous (32 bytes each), first n_in are inputs. */
UFSECP_API ufsecp_error_t ufsecp_pedersen_blind_sum(
    ufsecp_ctx* ctx,
    const uint8_t* blinds_in, size_t n_in,
    const uint8_t* blinds_out, size_t n_out,
    uint8_t sum32_out[32]);

/** Switch commitment: C = value*H + blinding*G + switch_blind*J. */
UFSECP_API ufsecp_error_t ufsecp_pedersen_switch_commit(
    ufsecp_ctx* ctx,
    const uint8_t value[32],
    const uint8_t blinding[32],
    const uint8_t switch_blind[32],
    uint8_t commitment33_out[33]);

/* ===========================================================================
 * Zero-knowledge proofs
 * =========================================================================== */

#define UFSECP_ZK_KNOWLEDGE_PROOF_LEN  64  /**< 32 rx + 32 s */
#define UFSECP_ZK_DLEQ_PROOF_LEN       64  /**< 32 e + 32 s */
#define UFSECP_ZK_RANGE_PROOF_MAX_LEN  688 /**< max Bulletproof range proof */

/** Knowledge proof: prove knowledge of discrete log. */
UFSECP_API ufsecp_error_t ufsecp_zk_knowledge_prove(
    ufsecp_ctx* ctx,
    const uint8_t secret[32],
    const uint8_t pubkey33[33],
    const uint8_t msg32[32],
    const uint8_t aux_rand[32],
    uint8_t proof_out[UFSECP_ZK_KNOWLEDGE_PROOF_LEN]);

/** Verify knowledge proof. */
UFSECP_API ufsecp_error_t ufsecp_zk_knowledge_verify(
    ufsecp_ctx* ctx,
    const uint8_t proof[UFSECP_ZK_KNOWLEDGE_PROOF_LEN],
    const uint8_t pubkey33[33],
    const uint8_t msg32[32]);

/** DLEQ proof: prove that P/G == Q/H (same discrete log).
 *  G, H, P, Q: 33-byte compressed points. */
UFSECP_API ufsecp_error_t ufsecp_zk_dleq_prove(
    ufsecp_ctx* ctx,
    const uint8_t secret[32],
    const uint8_t G33[33], const uint8_t H33[33],
    const uint8_t P33[33], const uint8_t Q33[33],
    const uint8_t aux_rand[32],
    uint8_t proof_out[UFSECP_ZK_DLEQ_PROOF_LEN]);

/** Verify DLEQ proof. */
UFSECP_API ufsecp_error_t ufsecp_zk_dleq_verify(
    ufsecp_ctx* ctx,
    const uint8_t proof[UFSECP_ZK_DLEQ_PROOF_LEN],
    const uint8_t G33[33], const uint8_t H33[33],
    const uint8_t P33[33], const uint8_t Q33[33]);

/* -- BIP-374 DLEQ proofs (spec-exact, "BIP0374/..." tags) -------------------
 * Discrete Log Equality proofs as specified by BIP-374 (used by BIP-375
 * silent-payment PSBTs). Wire-incompatible with ufsecp_zk_dleq_*: different
 * tagged hashes and transcript. Proof = bytes(32, e) || bytes(32, s).
 * Points are 33-byte compressed SEC1 encodings; the point at infinity has no
 * 33-byte encoding, so any undecodable point (bad prefix, x >= p, x not on
 * the curve) is rejected as UFSECP_ERR_BAD_PUBKEY.
 * msg32 is OPTIONAL: pass NULL for "no message". NULL and 32 zero bytes are
 * different inputs and produce different proofs. Built with SECP256K1_BUILD_ZK. */
#define UFSECP_BIP374_DLEQ_PROOF_LEN   64  /**< 32 e + 32 s */

/** BIP-374 GenerateProof(a, B, r, G, m): prove A = a*G and C = a*B share a.
 *  Constant-time in secret_a and the derived nonce.
 *  proof_out is zeroed first whenever it is non-NULL, so it holds 64 zero
 *  bytes after EVERY failure.
 *  @return UFSECP_OK on success;
 *          UFSECP_ERR_NULL_ARG if ctx, secret_a, B33, aux_rand, G33 or
 *            proof_out is NULL (msg32 may be NULL);
 *          UFSECP_ERR_BAD_KEY if secret_a is zero or >= n;
 *          UFSECP_ERR_BAD_PUBKEY if B33 or G33 does not decode to a point;
 *          UFSECP_ERR_INTERNAL if the derived nonce is zero or the spec's
 *            self-verification fails (negligible probability). */
UFSECP_API ufsecp_error_t ufsecp_bip374_dleq_prove(
    ufsecp_ctx* ctx,
    const uint8_t secret_a[32],
    const uint8_t B33[33],
    const uint8_t aux_rand[32],
    const uint8_t G33[33],
    const uint8_t* msg32,
    uint8_t proof_out[UFSECP_BIP374_DLEQ_PROOF_LEN]);

/** BIP-374 VerifyProof(A, B, C, proof, G, m). Variable-time (public inputs).
 *  @return UFSECP_OK if the proof is valid;
 *          UFSECP_ERR_NULL_ARG if ctx, A33, B33, C33, proof or G33 is NULL
 *            (msg32 may be NULL);
 *          UFSECP_ERR_BAD_PUBKEY if A33, B33, C33 or G33 does not decode;
 *          UFSECP_ERR_BAD_INPUT if e >= n or s >= n;
 *          UFSECP_ERR_VERIFY_FAIL if R1 or R2 is infinity or the challenge
 *            does not match. */
UFSECP_API ufsecp_error_t ufsecp_bip374_dleq_verify(
    ufsecp_ctx* ctx,
    const uint8_t A33[33],
    const uint8_t B33[33],
    const uint8_t C33[33],
    const uint8_t proof[UFSECP_BIP374_DLEQ_PROOF_LEN],
    const uint8_t G33[33],
    const uint8_t* msg32);

/** Bulletproof range proof: prove commitment hides value in [0, 2^64).
 *  proof_len: in = buffer size, out = actual proof size. */
UFSECP_API ufsecp_error_t ufsecp_zk_range_prove(
    ufsecp_ctx* ctx,
    uint64_t value,
    const uint8_t blinding[32],
    const uint8_t commitment33[33],
    const uint8_t aux_rand[32],
    uint8_t* proof_out, size_t* proof_len);

/** Verify Bulletproof range proof.
 *  proof must be exactly one serialized range-proof record. */
UFSECP_API ufsecp_error_t ufsecp_zk_range_verify(
    ufsecp_ctx* ctx,
    const uint8_t commitment33[33],
    const uint8_t* proof, size_t proof_len);

/** Foreign-field 5×52-bit limb decomposition (eprint 2025/695).
 *  5 × uint64_t, each holding ≤ 52 bits of the field/scalar value. */
typedef struct {
    uint64_t limbs[5];  /**< little-endian 52-bit limbs */
} ufsecp_ff_limbs_t;

/** ECDSA-in-SNARK prover witness  (eprint 2025/695 §5).
 *
 *  Contains every intermediate value required by a PLONK circuit to verify
 *  one secp256k1 ECDSA signature using foreign-field arithmetic.
 *  Values are provided in canonical 32-byte big-endian encoding AND in
 *  5×52-bit limb form (ufsecp_ff_limbs_t) for direct PLONK gate wiring.
 *
 *  ECDSA verify circuit steps:
 *    s_inv = sig_s^{-1} mod n
 *    u1    = msg * s_inv mod n
 *    u2    = sig_r * s_inv mod n
 *    R     = u1*G + u2*pubkey
 *    valid = (R ≠ ∞) AND (R.x mod n == sig_r)
 */
typedef struct {
    /* ── public inputs ─────────────────────────────────────────────────── */
    uint8_t msg[32];       /**< message hash e (big-endian)   */
    uint8_t sig_r[32];     /**< signature r                   */
    uint8_t sig_s[32];     /**< signature s                   */
    uint8_t pub_x[32];     /**< public key P.x (Fp element)   */
    uint8_t pub_y[32];     /**< public key P.y (Fp element)   */

    /* ── private witness (circuit signals) ─────────────────────────────── */
    uint8_t s_inv[32];             /**< s^{-1} mod n           */
    uint8_t u1[32];                /**< e * s^{-1} mod n       */
    uint8_t u2[32];                /**< r * s^{-1} mod n       */
    uint8_t result_x[32];          /**< R.x (Fp)               */
    uint8_t result_y[32];          /**< R.y (Fp)               */
    uint8_t result_x_mod_n[32];    /**< R.x mod n (Fr)         */

    /* ── 5×52-bit foreign-field limb decompositions ─────────────────────── */
    ufsecp_ff_limbs_t lmb_sig_r;           /**< sig_r limbs       */
    ufsecp_ff_limbs_t lmb_sig_s;           /**< sig_s limbs       */
    ufsecp_ff_limbs_t lmb_pub_x;           /**< pub_x limbs       */
    ufsecp_ff_limbs_t lmb_pub_y;           /**< pub_y limbs       */
    ufsecp_ff_limbs_t lmb_s_inv;           /**< s_inv limbs       */
    ufsecp_ff_limbs_t lmb_u1;              /**< u1 limbs          */
    ufsecp_ff_limbs_t lmb_u2;              /**< u2 limbs          */
    ufsecp_ff_limbs_t lmb_result_x;        /**< R.x limbs         */
    ufsecp_ff_limbs_t lmb_result_y;        /**< R.y limbs         */
    ufsecp_ff_limbs_t lmb_result_x_mod_n;  /**< R.x mod n limbs   */

    /* ── verdict ──────────────────────────────────────────────────────── */
    int valid;  /**< 1 = signature valid, 0 = invalid */
} ufsecp_ecdsa_snark_witness_t;

/** Compute ECDSA foreign-field prover witness (eprint 2025/695).
 *
 *  Runs a full secp256k1 ECDSA verification and captures all intermediate
 *  values (s_inv, u1, u2, MSM result) in both canonical bytes and 5×52-bit
 *  foreign-field limb form — ready to feed into any PLONK framework.
 *
 *  msg_hash32  : 32-byte big-endian message hash
 *  pubkey33    : 33-byte compressed secp256k1 public key
 *  sig64       : 64-byte compact signature  (r[32] || s[32], big-endian)
 *  out         : caller-allocated output structure (zero-initialised on call)
 *
 *  Returns UFSECP_OK on all well-formed inputs, even when the signature is
 *  invalid — check out->valid for the verification result.
 *  Returns UFSECP_ERR_BAD_INPUT on malformed pubkey, r=0, or s=0. */
UFSECP_API ufsecp_error_t ufsecp_zk_ecdsa_snark_witness(
    ufsecp_ctx* ctx,
    const uint8_t msg_hash32[32],
    const uint8_t pubkey33[33],
    const uint8_t sig64[64],
    ufsecp_ecdsa_snark_witness_t* out);

/* ===========================================================================
 * BIP340 Schnorr-in-SNARK Foreign-Field Witness
 * =========================================================================== */

/** Complete PLONK prover witness for one BIP-340 Schnorr verification.
 *
 *  BIP-340 verify steps:
 *    R      = lift_x(sig_r)       (even Y)
 *    P      = lift_x(pubkey_x)    (even Y)
 *    e      = H("BIP0340/challenge" || R.x || P.x || msg) mod n
 *    valid  = (s*G == R + e*P) AND (R.y is even)
 */
typedef struct {
    /* ── public inputs ─────────────────────────────────────────────────── */
    uint8_t msg[32];       /**< message (32 bytes, per BIP-340)   */
    uint8_t sig_r[32];     /**< R.x from signature                */
    uint8_t sig_s[32];     /**< s scalar from signature           */
    uint8_t pub_x[32];     /**< x-only public key                 */

    /* ── private witness (circuit signals) ─────────────────────────────── */
    uint8_t r_y[32];       /**< R.y (lifted, even Y)              */
    uint8_t pub_y[32];     /**< P.y (lifted, even Y)              */
    uint8_t e[32];         /**< challenge scalar                  */

    /* ── 5×52-bit foreign-field limb decompositions ─────────────────────── */
    ufsecp_ff_limbs_t lmb_sig_r;           /**< R.x limbs         */
    ufsecp_ff_limbs_t lmb_sig_s;           /**< s limbs           */
    ufsecp_ff_limbs_t lmb_pub_x;           /**< P.x limbs         */
    ufsecp_ff_limbs_t lmb_r_y;             /**< R.y limbs         */
    ufsecp_ff_limbs_t lmb_pub_y;           /**< P.y limbs         */
    ufsecp_ff_limbs_t lmb_e;               /**< challenge limbs   */

    /* ── verdict ──────────────────────────────────────────────────────── */
    int valid;  /**< 1 = signature valid, 0 = invalid */
} ufsecp_schnorr_snark_witness_t;

/** Compute BIP-340 Schnorr foreign-field prover witness.
 *
 *  Runs a full BIP-340 Schnorr verification and captures all intermediate
 *  values (R.y, P.y, challenge e) in both canonical bytes and 5×52-bit
 *  foreign-field limb form — ready to feed into any PLONK framework.
 *
 *  msg32       : 32-byte message (per BIP-340 spec)
 *  pubkey_x32  : 32-byte x-only public key (big-endian)
 *  sig64       : 64-byte BIP-340 signature (R.x[32] || s[32])
 *  out         : caller-allocated output structure
 *
 *  Returns UFSECP_OK on all well-formed inputs, even when the signature is
 *  invalid — check out->valid for the verification result.
 *  Returns UFSECP_ERR_BAD_INPUT on malformed inputs . */
UFSECP_API ufsecp_error_t ufsecp_zk_schnorr_snark_witness(
    ufsecp_ctx* ctx,
    const uint8_t msg32[32],
    const uint8_t pubkey_x32[32],
    const uint8_t sig64[64],
    ufsecp_schnorr_snark_witness_t* out);

/* ===========================================================================
 * Multi-coin wallet infrastructure
 * =========================================================================== */

/** Maximum address string length for any supported coin. */
#define UFSECP_COIN_ADDR_MAX_LEN 128

/** Coin identifiers (BIP-44 coin_type). */
#define UFSECP_COIN_BITCOIN      0
#define UFSECP_COIN_LITECOIN     2
#define UFSECP_COIN_DOGECOIN     3
#define UFSECP_COIN_DASH         5
#define UFSECP_COIN_ETHEREUM     60
#define UFSECP_COIN_BITCOIN_CASH 145
#define UFSECP_COIN_TRON         195

/** Get default address for a coin from a compressed public key.
 *  coin_type: BIP-44 coin type index.
 *  addr_out: buffer for NUL-terminated address.
 *  addr_len: in = buffer size, out = strlen. */
UFSECP_API ufsecp_error_t ufsecp_coin_address(
    ufsecp_ctx* ctx,
    const uint8_t pubkey33[33],
    uint32_t coin_type, int testnet,
    char* addr_out, size_t* addr_len);

/** Derive full key from seed for a specific coin.
 *  seed must be 16 to 64 bytes.
 *  Derives using best_purpose for the coin.
 *  privkey32_out, pubkey33_out: optional (NULL to skip).
 *  addr_out and addr_len are optional as a pair and must be both NULL or both non-NULL. */
UFSECP_API ufsecp_error_t ufsecp_coin_derive_from_seed(
    ufsecp_ctx* ctx,
    const uint8_t* seed, size_t seed_len,
    uint32_t coin_type, uint32_t account, int change, uint32_t index,
    int testnet,
    uint8_t* privkey32_out,
    uint8_t* pubkey33_out,
    char* addr_out, size_t* addr_len);

/** Encode WIF for any supported coin. */
UFSECP_API ufsecp_error_t ufsecp_coin_wif_encode(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    uint32_t coin_type, int testnet,
    char* wif_out, size_t* wif_len);

/** Bitcoin message signing (BIP-137).
 *  base64_out: buffer for base64-encoded signature.
 *  base64_len: in = buffer size, out = strlen. */
UFSECP_API ufsecp_error_t ufsecp_btc_message_sign(
    ufsecp_ctx* ctx,
    const uint8_t* msg, size_t msg_len,
    const uint8_t privkey[32],
    char* base64_out, size_t* base64_len);

/** Bitcoin message verify.
 *  Returns UFSECP_OK if signature is valid. */
UFSECP_API ufsecp_error_t ufsecp_btc_message_verify(
    ufsecp_ctx* ctx,
    const uint8_t* msg, size_t msg_len,
    const uint8_t pubkey33[33],
    const char* base64_sig);

/** Bitcoin message hash (double SHA-256 with prefix). */
UFSECP_API ufsecp_error_t ufsecp_btc_message_hash(
    const uint8_t* msg, size_t msg_len,
    uint8_t digest32_out[32]);

/* ===========================================================================
 * BIP-352 Silent Payments
 * =========================================================================== */

/** Generate a Silent Payment address from scan and spend private keys.
 *  scan_privkey:  32-byte scan private key.
 *  spend_privkey: 32-byte spend private key.
 *  scan_pubkey33_out:  33-byte compressed scan public key (B_scan).
 *  spend_pubkey33_out: 33-byte compressed spend public key (B_spend).
 *  addr_out: buffer for bech32m-encoded address (min 128 bytes).
 *  addr_len: in = buffer size, out = strlen (excl. NUL). */
UFSECP_API ufsecp_error_t ufsecp_silent_payment_address(
    ufsecp_ctx* ctx,
    const uint8_t scan_privkey[32],
    const uint8_t spend_privkey[32],
    uint8_t scan_pubkey33_out[33],
    uint8_t spend_pubkey33_out[33],
    char* addr_out, size_t* addr_len);

/** Create a Silent Payment output (sender side).
 *  Computes the tweaked output pubkey for the recipient.
 *  input_privkeys: array of 32-byte private keys (N keys, one per input).
 *  n_inputs: number of input private keys.
 *  scan_pubkey33:  33-byte recipient scan pubkey (B_scan).
 *  spend_pubkey33: 33-byte recipient spend pubkey (B_spend).
 *  k: output index (for multiple outputs to same recipient).
 *  output_pubkey33_out: 33-byte compressed tweaked output pubkey.
 *  tweak32_out: 32-byte tweak scalar (optional, may be NULL). */
UFSECP_API ufsecp_error_t ufsecp_silent_payment_create_output(
    ufsecp_ctx* ctx,
    const uint8_t* input_privkeys, size_t n_inputs,
    const uint8_t scan_pubkey33[33],
    const uint8_t spend_pubkey33[33],
    uint32_t k,
    uint8_t output_pubkey33_out[33],
    uint8_t* tweak32_out);

/** Scan for Silent Payment outputs (receiver side).
 *  scan_privkey:  32-byte scan private key.
 *  spend_privkey: 32-byte spend private key.
 *  input_pubkeys33: array of 33-byte compressed pubkeys (sender inputs).
 *  n_input_pubkeys: number of input pubkeys.
 *  output_xonly32: array of 32-byte x-only output pubkeys to check.
 *  n_outputs: number of output pubkeys.
 *  found_indices_out: array to receive indices of matched outputs.
 *  found_privkeys_out: array to receive 32-byte spending private keys (one per match).
 *  n_found: in = array capacity, out = number of matches found. */
UFSECP_API ufsecp_error_t ufsecp_silent_payment_scan(
    ufsecp_ctx* ctx,
    const uint8_t scan_privkey[32],
    const uint8_t spend_privkey[32],
    const uint8_t* input_pubkeys33, size_t n_input_pubkeys,
    const uint8_t* output_xonly32, size_t n_outputs,
    uint32_t* found_indices_out,
    uint8_t* found_privkeys_out,
    size_t* n_found);

/* ===========================================================================
 * ECIES (Elliptic Curve Integrated Encryption Scheme)
 * =========================================================================== */

/** ECIES envelope overhead: 33 (ephemeral pubkey) + 16 (IV) + 32 (HMAC) = 81 */
#define UFSECP_ECIES_OVERHEAD 81

/** ECIES encrypt: encrypt plaintext for a recipient's public key.
 *  recipient_pubkey33: 33-byte compressed public key.
 *  plaintext, plaintext_len: message to encrypt.
 *  envelope_out: buffer for encrypted envelope (min plaintext_len + 81).
 *  envelope_len: in = buffer size, out = actual envelope size. */
UFSECP_API ufsecp_error_t ufsecp_ecies_encrypt(
    ufsecp_ctx* ctx,
    const uint8_t recipient_pubkey33[33],
    const uint8_t* plaintext, size_t plaintext_len,
    uint8_t* envelope_out, size_t* envelope_len);

/** ECIES decrypt: decrypt an ECIES envelope with a private key.
 *  privkey: 32-byte private key.
 *  envelope, envelope_len: encrypted envelope.
 *  plaintext_out: buffer for decrypted plaintext (min envelope_len - 81).
 *  plaintext_len: in = buffer size, out = actual plaintext size. */
UFSECP_API ufsecp_error_t ufsecp_ecies_decrypt(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    const uint8_t* envelope, size_t envelope_len,
    uint8_t* plaintext_out, size_t* plaintext_len);

/* ========================================================================== */
/* BIP-324: Version 2 P2P Encrypted Transport (conditional: SECP256K1_BIP324) */
/* ========================================================================== */
#ifdef SECP256K1_BIP324

/** Opaque BIP-324 session handle. */
typedef struct ufsecp_bip324_session ufsecp_bip324_session;

/** Create a new BIP-324 session.
 *  initiator: must be exactly 1 if this peer initiates the connection, or 0 if responder.
 *  session_out: receives the session handle (caller must free with ufsecp_bip324_destroy).
 *  ellswift64_out: receives our 64-byte ElligatorSwift-encoded public key to send to the peer. */
UFSECP_API ufsecp_error_t ufsecp_bip324_create(
    ufsecp_ctx* ctx,
    int initiator,
    ufsecp_bip324_session** session_out,
    uint8_t ellswift64_out[64]);

/** Complete the BIP-324 handshake by providing the peer's 64-byte ElligatorSwift encoding.
 *  session_id32_out: if non-NULL, receives the 32-byte session ID.
 *  Returns UFSECP_OK on success. */
UFSECP_API ufsecp_error_t ufsecp_bip324_handshake(
    ufsecp_bip324_session* session,
    const uint8_t peer_ellswift64[64],
    uint8_t session_id32_out[32]);

/** Encrypt a BIP-324 packet.
 *  plaintext: the message payload.
 *  out: buffer for encrypted output ([3B enc length][encrypted payload][16B tag]).
 *  out_len: in = buffer size, out = bytes written. Must be >= plaintext_len + 19. */
UFSECP_API ufsecp_error_t ufsecp_bip324_encrypt(
    ufsecp_bip324_session* session,
    const uint8_t* plaintext, size_t plaintext_len,
    uint8_t* out, size_t* out_len);

/** Decrypt a BIP-324 packet.
 *  encrypted: the full encrypted packet ([3B header][payload][16B tag]).
 *  encrypted_len: total length of encrypted data.
 *  plaintext_out: buffer for decrypted payload.
 *  plaintext_len: in = buffer size, out = payload bytes written.
 *  Returns UFSECP_OK on success, including valid zero-length payloads.
 *  Returns UFSECP_ERR_VERIFY_FAIL on authentication or integrity failure. */
UFSECP_API ufsecp_error_t ufsecp_bip324_decrypt(
    ufsecp_bip324_session* session,
    const uint8_t* encrypted, size_t encrypted_len,
    uint8_t* plaintext_out, size_t* plaintext_len);

/** Destroy a BIP-324 session and securely erase key material. */
UFSECP_API void ufsecp_bip324_destroy(ufsecp_bip324_session* session);

/** ChaCha20-Poly1305 AEAD encrypt (standalone, independent of BIP-324 sessions).
 *  key32: 256-bit key.
 *  nonce12: 96-bit nonce.
 *  aad/aad_len: additional authenticated data.
 *  plaintext/plaintext_len: input.
 *  out: ciphertext (same length as plaintext).
 *  tag16_out: 128-bit authentication tag. */
UFSECP_API ufsecp_error_t ufsecp_aead_chacha20_poly1305_encrypt(
    const uint8_t key[32], const uint8_t nonce[12],
    const uint8_t* aad, size_t aad_len,
    const uint8_t* plaintext, size_t plaintext_len,
    uint8_t* out, uint8_t tag[16]);

/** ChaCha20-Poly1305 AEAD decrypt (standalone).
 *  Returns UFSECP_OK if tag is valid, UFSECP_ERR_VERIFY_FAIL on authentication failure. */
UFSECP_API ufsecp_error_t ufsecp_aead_chacha20_poly1305_decrypt(
    const uint8_t key[32], const uint8_t nonce[12],
    const uint8_t* aad, size_t aad_len,
    const uint8_t* ciphertext, size_t ciphertext_len,
    const uint8_t tag[16], uint8_t* out);

/** ElligatorSwift: create a 64-byte encoding of a public key.
 *  privkey32: private key (used to compute the public key).
 *  encoding64_out: receives the 64-byte uniformly random-looking encoding. */
UFSECP_API ufsecp_error_t ufsecp_ellswift_create(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    uint8_t encoding64_out[64]);

/** ElligatorSwift ECDH: compute shared secret from ElligatorSwift encodings.
 *  ell_a64: initiator's 64-byte encoding.
 *  ell_b64: responder's 64-byte encoding.
 *  our_privkey32: our private key.
 *  initiating: 1 if we are the initiator, 0 if responder.
 *  secret32_out: 32-byte shared secret. */
UFSECP_API ufsecp_error_t ufsecp_ellswift_xdh(
    ufsecp_ctx* ctx,
    const uint8_t ell_a64[64],
    const uint8_t ell_b64[64],
    const uint8_t our_privkey[32],
    int initiating,
    uint8_t secret32_out[32]);

#endif /* SECP256K1_BIP324 */

#ifdef SECP256K1_BUILD_ETHEREUM

/** Ethereum address size (20 bytes). */
#define UFSECP_ETH_ADDR_LEN 20

/** Keccak-256 hash (Ethereum variant, NOT SHA3-256).
 *  Output: 32 bytes. */
UFSECP_API ufsecp_error_t ufsecp_keccak256(const uint8_t* data, size_t len,
                                           uint8_t digest32_out[32]);

/** Derive Ethereum address (20 bytes) from compressed public key.
 *  pubkey33: 33-byte compressed public key.
 *  addr20_out: 20-byte Ethereum address. */
UFSECP_API ufsecp_error_t ufsecp_eth_address(ufsecp_ctx* ctx,
                                             const uint8_t pubkey33[33],
                                             uint8_t addr20_out[20]);

/** Derive EIP-55 checksummed Ethereum address string from compressed pubkey.
 *  addr_out: buffer for "0x" + 40 hex chars + NUL (min 43 bytes).
 *  addr_len: in = buffer size, out = strlen (excl. NUL). */
UFSECP_API ufsecp_error_t ufsecp_eth_address_checksummed(
    ufsecp_ctx* ctx,
    const uint8_t pubkey33[33],
    char* addr_out, size_t* addr_len);

/** EIP-191 personal_sign: hash a message with Ethereum prefix.
 *  Computes Keccak256("\x19Ethereum Signed Message:\n" + len(msg) + msg).
 *  digest32_out: 32-byte hash. */
UFSECP_API ufsecp_error_t ufsecp_eth_personal_hash(const uint8_t* msg, size_t msg_len,
                                                   uint8_t digest32_out[32]);

/** Sign message hash with ECDSA recovery (Ethereum v,r,s format).
 *  msg32: 32-byte message hash (pre-hashed, e.g. output of personal_hash).
 *  privkey: 32-byte private key.
 *  r_out, s_out: 32 bytes each.
 *  v_out: EIP-155 v value (27+recid for legacy, 35+2*chainId+recid). */
UFSECP_API ufsecp_error_t ufsecp_eth_sign(ufsecp_ctx* ctx,
                                          const uint8_t msg32[32],
                                          const uint8_t privkey[32],
                                          uint8_t r_out[32],
                                          uint8_t s_out[32],
                                          uint64_t* v_out,
                                          uint64_t chain_id);

/** ecrecover: recover 20-byte Ethereum address from ECDSA(v,r,s) + msg hash.
 *  This is Ethereum's ecrecover precompile (address 0x01).
 *  Returns UFSECP_OK if recovery succeeds. */
UFSECP_API ufsecp_error_t ufsecp_eth_ecrecover(ufsecp_ctx* ctx,
                                               const uint8_t msg32[32],
                                               const uint8_t r[32],
                                               const uint8_t s[32],
                                               uint64_t v,
                                               uint8_t addr20_out[20]);

#endif /* SECP256K1_BUILD_ETHEREUM */

/* ===========================================================================
 * BIP-85 — Deterministic Entropy from BIP-32 Keychains
 * =========================================================================== */

/** Derive application entropy from a BIP-32 master xprv.
 *  path: BIP-85 derivation path string, e.g. "m/83696968'/2'/0'"
 *  entropy_out: output buffer (caller-supplied, min entropy_len bytes).
 *  entropy_len: number of entropy bytes to derive (16, 24, or 32).
 *  Internally: HMAC-SHA512(key="bip-85", data=derived_privkey),
 *  take first entropy_len bytes. */
UFSECP_API ufsecp_error_t ufsecp_bip85_entropy(
    ufsecp_ctx* ctx,
    const ufsecp_bip32_key* master_xprv,
    const char* path,
    uint8_t* entropy_out, size_t entropy_len);

/** Derive a BIP-39 mnemonic using BIP-85.
 *  words: 12, 18, or 24.
 *  language_index: 0=English.
 *  index: child index.
 *  mnemonic_out: buffer, min 500 bytes. */
UFSECP_API ufsecp_error_t ufsecp_bip85_bip39(
    ufsecp_ctx* ctx,
    const ufsecp_bip32_key* master_xprv,
    uint32_t words, uint32_t language_index, uint32_t index,
    char* mnemonic_out, size_t* mnemonic_len);

/* ===========================================================================
 * BIP-340 Variable-Length Schnorr
 * =========================================================================== */

/** Sign an arbitrary-length message with BIP-340 Schnorr.
 *  Internally: msg_hash = tagged_hash("BIP0340/msg", msg, msg_len).
 *  Use this instead of ufsecp_schnorr_sign when msg is not exactly 32 bytes. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_sign_msg(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    const uint8_t* msg, size_t msg_len,
    const uint8_t* aux_rand32,
    uint8_t sig64_out[64]);

/** Verify Schnorr signature over arbitrary-length message. */
UFSECP_API ufsecp_error_t ufsecp_schnorr_verify_msg(
    ufsecp_ctx* ctx,
    const uint8_t pubkey_x[32],
    const uint8_t* msg, size_t msg_len,
    const uint8_t sig64[64]);

/* ===========================================================================
 * BIP-322 — Generic Message Signing
 * =========================================================================== */

typedef enum {
    UFSECP_BIP322_ADDR_P2PKH        = 0,
    UFSECP_BIP322_ADDR_P2WPKH       = 1,
    UFSECP_BIP322_ADDR_P2TR         = 2,
    UFSECP_BIP322_ADDR_P2SH_P2WPKH  = 3,
} ufsecp_bip322_addr_type;

/** Sign a message using BIP-322 "simple" type.
 *  privkey: 32-byte private key.
 *  addr_type: address type (determines signing scheme and sighash).
 *  sig_out: buffer for the witness/signature bytes (min 128 bytes).
 *  sig_len: in = buffer size, out = actual bytes written. */
UFSECP_API ufsecp_error_t ufsecp_bip322_sign(
    ufsecp_ctx* ctx,
    const uint8_t privkey[32],
    ufsecp_bip322_addr_type addr_type,
    const uint8_t* msg, size_t msg_len,
    uint8_t* sig_out, size_t* sig_len);

/** Verify a BIP-322 "simple" signature.
 *  pubkey: 33-byte compressed (P2PKH/P2WPKH/P2SH-P2WPKH) or 32-byte x-only (P2TR).
 *  pubkey_len: 33 or 32.
 *  Returns UFSECP_OK if valid. */
UFSECP_API ufsecp_error_t ufsecp_bip322_verify(
    ufsecp_ctx* ctx,
    const uint8_t* pubkey, size_t pubkey_len,
    ufsecp_bip322_addr_type addr_type,
    const uint8_t* msg, size_t msg_len,
    const uint8_t* sig, size_t sig_len);

/* ===========================================================================
 * BIP-157/158 — Compact Block Filters (Golomb-Coded Set)
 * =========================================================================== */

/** Build a BIP-158 "basic" GCS filter.
 *  key: 16-byte SipHash key (from block hash).
 *  data: array of count variable-length items (each a script or txid).
 *  data_sizes: array of count sizes for each data item.
 *  filter_out: output buffer for encoded filter (caller-supplied).
 *  filter_len: in = buffer size, out = actual bytes written.
 *  N = count of items, P = 19, M = 784931 (BIP-158 defaults). */
UFSECP_API ufsecp_error_t ufsecp_gcs_build(
    const uint8_t key[16],
    const uint8_t** data, const size_t* data_sizes, size_t count,
    uint8_t* filter_out, size_t* filter_len);

/** Test if a single item is in the filter.
 *  Returns UFSECP_OK if item is in filter, UFSECP_ERR_NOT_FOUND if not. */
UFSECP_API ufsecp_error_t ufsecp_gcs_match(
    const uint8_t key[16],
    const uint8_t* filter, size_t filter_len,
    size_t n_items,
    const uint8_t* item, size_t item_len);

/** Test if any of the query items is in the filter (OR match).
 *  Returns UFSECP_OK if any item matches. */
UFSECP_API ufsecp_error_t ufsecp_gcs_match_any(
    const uint8_t key[16],
    const uint8_t* filter, size_t filter_len,
    size_t n_items,
    const uint8_t** query, const size_t* query_sizes, size_t query_count);

/* ===========================================================================
 * BIP-174/370 — PSBT Signing Helpers
 * =========================================================================== */

/** PSBT input sighash types. */
#define UFSECP_SIGHASH_ALL          0x01
#define UFSECP_SIGHASH_NONE         0x02
#define UFSECP_SIGHASH_SINGLE       0x03
#define UFSECP_SIGHASH_ANYONECANPAY 0x80
#define UFSECP_SIGHASH_DEFAULT      0x00  /* BIP-341 Taproot default */

/** Sign a PSBT non-witness input (legacy P2PKH).
 *  sighash: 32-byte BIP-143 or BIP-341 sighash pre-image digest.
 *  privkey: signing private key.
 *  sig_out: DER+sighash_type, min 73 bytes.
 *  sig_len: in = buffer size, out = actual bytes. */
UFSECP_API ufsecp_error_t ufsecp_psbt_sign_legacy(
    ufsecp_ctx* ctx,
    const uint8_t sighash32[32],
    const uint8_t privkey[32],
    uint8_t sighash_type,
    uint8_t* sig_out, size_t* sig_len);

/** Sign a PSBT SegWit v0 input (P2WPKH or P2WSH).
 *  Returns compact ECDSA sig (64 bytes) + sighash_type (1 byte) = 65 bytes total. */
UFSECP_API ufsecp_error_t ufsecp_psbt_sign_segwit(
    ufsecp_ctx* ctx,
    const uint8_t sighash32[32],
    const uint8_t privkey[32],
    uint8_t sighash_type,
    uint8_t* sig_out, size_t* sig_len);

/** Sign a PSBT Taproot key-path input (P2TR).
 *  Returns 64-byte Schnorr sig (+ optional sighash_type byte if not SIGHASH_DEFAULT). */
UFSECP_API ufsecp_error_t ufsecp_psbt_sign_taproot(
    ufsecp_ctx* ctx,
    const uint8_t sighash32[32],
    const uint8_t privkey[32],
    uint8_t sighash_type,
    const uint8_t* aux_rand32,
    uint8_t* sig_out, size_t* sig_len);

/** Derive the signing key from a BIP-32 xprv + key-path record.
 *  key_path: e.g. "m/84'/0'/0'/0/0"
 *  privkey_out: 32-byte derived private key. */
UFSECP_API ufsecp_error_t ufsecp_psbt_derive_key(
    ufsecp_ctx* ctx,
    const ufsecp_bip32_key* master_xprv,
    const char* key_path,
    uint8_t privkey_out[32]);

/* ===========================================================================
 * BIP-380..386 — Output Descriptors (key expression parser)
 * =========================================================================== */

typedef enum {
    UFSECP_DESC_PK       = 0,   /**< pk(KEY) — P2PK */
    UFSECP_DESC_PKH      = 1,   /**< pkh(KEY) — P2PKH */
    UFSECP_DESC_WPKH     = 2,   /**< wpkh(KEY) — P2WPKH */
    UFSECP_DESC_TR       = 3,   /**< tr(KEY) — P2TR key-path only */
    UFSECP_DESC_SH_WPKH  = 4,   /**< sh(wpkh(KEY)) — P2SH-P2WPKH */
} ufsecp_desc_type;

/** Parsed descriptor result. */
typedef struct {
    ufsecp_desc_type type;
    uint8_t pubkey[33];        /**< Compressed pubkey (or x-only [32] for TR). */
    uint8_t pubkey_len;        /**< 33 for compressed, 32 for x-only. */
    int network;               /**< UFSECP_NET_MAINNET or UFSECP_NET_TESTNET. */
    char path[64];             /**< Derivation path suffix, e.g. "/0/0", or empty. */
} ufsecp_desc_key;

/** Parse a descriptor string and derive the key + address type.
 *  descriptor: e.g. "wpkh(xpub.../<0;1>/[*])" or "tr(xpub.../0/0)"
 *  index: child index to resolve (replaces * wildcard).
 *  key_out: receives the parsed key information.
 *  addr_out: buffer for the derived address (min 128 bytes), or NULL.
 *  addr_len: in/out for address buffer. */
UFSECP_API ufsecp_error_t ufsecp_descriptor_parse(
    ufsecp_ctx* ctx,
    const char* descriptor,
    uint32_t index,
    ufsecp_desc_key* key_out,
    char* addr_out, size_t* addr_len);

/** Derive address directly from a descriptor string.
 *  Convenience wrapper around ufsecp_descriptor_parse. */
UFSECP_API ufsecp_error_t ufsecp_descriptor_address(
    ufsecp_ctx* ctx,
    const char* descriptor,
    uint32_t index,
    char* addr_out, size_t* addr_len);

#ifdef __cplusplus
}

/* -- ABI layout guards (C++ only) ------------------------------------------ */
/* These fire at compile time if struct layout changes, preventing silent ABI  */
/* breaks when bindings or cached objects assume a fixed layout.               */
static_assert(sizeof(ufsecp_bip32_key) == 82,
              "ABI break: ufsecp_bip32_key size changed (expected 82)");
static_assert(UFSECP_BIP32_SERIALIZED_LEN == 78,
              "ABI break: UFSECP_BIP32_SERIALIZED_LEN changed (expected 78)");
static_assert(UFSECP_PRIVKEY_LEN == 32,
              "ABI break: UFSECP_PRIVKEY_LEN changed");
static_assert(UFSECP_PUBKEY_COMPRESSED_LEN == 33,
              "ABI break: UFSECP_PUBKEY_COMPRESSED_LEN changed");
static_assert(UFSECP_SIG_COMPACT_LEN == 64,
              "ABI break: UFSECP_SIG_COMPACT_LEN changed");
#else
/* C11 _Static_assert equivalent for pure-C consumers */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ufsecp_bip32_key) == 82,
               "ABI break: ufsecp_bip32_key size changed (expected 82)");
#endif
#endif

#endif /* UFSECP_H */
