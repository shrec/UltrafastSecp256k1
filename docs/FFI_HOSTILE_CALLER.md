# FFI Hostile-Caller Coverage

**Last updated**: 2026-12-02 | **Version**: 4.7.0

### 2026-12-02 - `ufsecp_chilldkg_*` (ChillDKG, DRAFT spec) hostile-caller contract (paired with `include/ufsecp/ufsecp.h`)

Thirteen new stable functions implement "ChillDKG: Distributed Key Generation
for FROST" (DRAFT, Version 0.3.0-dev, reference implementation and vectors of
BlockstreamResearch/bip-frost-dkg at upstream commit
`6d02583c7c251125f88552915b70380816a6e6e6`); C ABI unit
`src/cpu/src/impl/ufsecp_chilldkg.cpp`, engine `src/cpu/src/chilldkg.cpp`.

- **Order of checks.** Each wrapper checks only NULL pointers, list counts and
  output capacities, copies the inputs and calls `secp256k1::chilldkg`, which
  runs the reference's checks in the reference's order (the host key before
  the session parameters in participant_step1 / step2 / recovery_ack_sign;
  the recovery data before the host key in participant_recover).
- **Zeroed outputs.** Every output buffer (`hostpubkey33_out`,
  `params_hash32_out`, `state1_out`, `pmsg1_out`, `state2_out`, `pmsg2_out`,
  `invdata_out`, `secshare32_out`, `thresh_pk33_out`, `pubshares33_out`,
  `recovery_data_out`, `cstate_out`, `cmsg1_out`, `cmsg2_out`, `cinvs_out`,
  `hostpubkeys33_out`, `ack_sig64_out`, `*t_out`, `*n_out`) is zeroed first
  whenever it is non-NULL (over its full stated length), including when `ctx`
  is NULL, so it holds zeros after every failure. `fault_out` is set to
  `UFSECP_CHILLDKG_FAULT_NONE` / 0 / 0 on entry.
- **Single-use states.** participant_step2 consumes `state1`,
  participant_finalize `state2`, participant_investigate `invdata`,
  coordinator_finalize `cstate`: the caller's buffer is copied into an erasing
  holder and zeroed on EVERY return path, including NULL-argument rejects. A
  second call with the same buffer -> `UFSECP_ERR_BAD_INPUT`,
  `UFSECP_CHILLDKG_FAULT_INVALID_STATE` ("ChillDKG state is invalid or was
  already used"). A malformed or forged state (wrong magic, `t` / `n` / id out
  of range, length mismatch, undecodable point) is rejected the same way.
- **Oversized state lengths.** A declared state length above the largest
  valid state (`UFSECP_CHILLDKG_STATE1_LEN(128)`,
  `UFSECP_CHILLDKG_STATE2_LEN(128, 128)`, `UFSECP_CHILLDKG_INVDATA_LEN(128)`,
  `UFSECP_CHILLDKG_CSTATE_LEN(128, 128)`) is rejected before anything is
  allocated for it: the buffer is zeroed (over the declared length) and the
  call returns `UFSECP_ERR_BAD_INPUT` / `UFSECP_CHILLDKG_FAULT_INVALID_STATE`
  ("ChillDKG state length exceeds the largest valid state"); this check
  precedes the capacity check. The NULL checks, this check and the copy all
  run inside the wrapper's `try`: an allocation failure while copying the
  state zeroes the caller's buffer as the exception unwinds and returns
  `UFSECP_ERR_INTERNAL`.
- **Capacities.** Each output length must be at least the matching
  `UFSECP_CHILLDKG_*_LEN` macro, otherwise `UFSECP_ERR_BUF_TOO_SMALL`. For the
  state-consuming functions this is checked from the state's public (t, n)
  header BEFORE the state is consumed, so a too-small buffer leaves the state
  usable.
- **NULL arguments.** A NULL `ctx`, required input or required output ->
  `UFSECP_ERR_NULL_ARG`. A NULL data pointer with a nonzero count / length ->
  NULL_ARG (`hostpubkeys33`/`n`, `pmsgs1`+`pmsg1_lens`/`n_pmsgs1`,
  `pmsgs2`/`n_pmsgs2`, `ack_sigs64`/`n_acks`, `cmsg1`/`cmsg2`/`cinv` and
  `recovery_data` with their lengths). `invdata_out` is optional (NULL = not
  wanted).
- **Hostile counts.** `n` and the message counts are `size_t`. A count above
  128 fails the spec's count / length check whatever the data is, so at most
  129 entries are read and no larger buffer is ever touched; a message whose
  length does not match the spec length is never read. A sum of message
  lengths that overflows `size_t` -> `UFSECP_ERR_BAD_INPUT`.
- **Error codes.** A spec exception sets `ufsecp_last_error_msg()` to the
  reference message (or the exception class name where the reference has
  none) and `fault_out->kind` to the exception:
  - HOSTSECKEY -> `UFSECP_ERR_BAD_KEY` (host key zero / >= n, or not in
    hostpubkeys, or not the key used in step1);
  - INVALID_HOSTPUBKEY -> `UFSECP_ERR_BAD_PUBKEY` (`participant_id` = index);
  - INVALID_RECOVERY_ACK -> `UFSECP_ERR_VERIFY_FAIL` (`participant_id`);
  - INTERNAL -> `UFSECP_ERR_INTERNAL` (negligible-probability events, and
    participant_investigate when every input is consistent; a degenerate
    signature from the CT signers -- zero s or all-zero R for the CertEq
    signature in participant_step2 and the recovery acknowledgment in
    recovery_ack_sign, zero s for the step1 proof of possession -- is an
    internal error with `pmsg2_out` / `ack_sig64_out` zeroed; unreachable with
    honest inputs);
  - every other kind -> `UFSECP_ERR_BAD_INPUT`: DUPLICATE_HOSTPUBKEY
    (`participant_id`, `participant_id2`), THRESHOLD_OR_COUNT, RANDOMNESS,
    LENGTH_DOES_NOT_MATCH_PARAMS, FAULTY_PARTICIPANT (`participant_id`),
    FAULTY_PARTICIPANT_OR_COORDINATOR (`participant_id`), FAULTY_COORDINATOR,
    UNKNOWN_FAULTY_PARTICIPANT_OR_COORDINATOR, RECOVERY_DATA, INVALID_STATE.
- **Per function.** hostpubkey_gen: OK / NULL_ARG / BAD_KEY. params_hash: OK /
  NULL_ARG / BAD_PUBKEY / BAD_INPUT. participant_step1: OK / NULL_ARG /
  BUF_TOO_SMALL / BAD_KEY / BAD_PUBKEY / BAD_INPUT / INTERNAL (degenerate
  proof of possession). participant_step2: OK /
  NULL_ARG / BUF_TOO_SMALL / BAD_KEY / BAD_INPUT (invdata written only for
  UNKNOWN_FAULTY...) / INTERNAL (degenerate CertEq signature).
  participant_finalize: OK / NULL_ARG / BUF_TOO_SMALL /
  BAD_INPUT. participant_investigate: never OK (BAD_INPUT with the verdict,
  NULL_ARG, INTERNAL). coordinator_step1 / coordinator_investigate: OK /
  NULL_ARG / BUF_TOO_SMALL / BAD_PUBKEY / BAD_INPUT. coordinator_finalize: OK /
  NULL_ARG / BUF_TOO_SMALL / BAD_INPUT. participant_recover: OK / NULL_ARG /
  BUF_TOO_SMALL / BAD_KEY / BAD_INPUT. coordinator_recover: OK / NULL_ARG /
  BUF_TOO_SMALL / BAD_INPUT. recovery_ack_sign: OK / NULL_ARG / BAD_KEY /
  BAD_PUBKEY / BAD_INPUT / INTERNAL (degenerate acknowledgment signature).
  recovery_acks_verify: OK / NULL_ARG / BAD_PUBKEY /
  BAD_INPUT / VERIFY_FAIL. Any function may also return INTERNAL on an
  allocation failure (outputs zeroed, a consumed state buffer zeroed).
- **Evidence.** `audit/test_chilldkg_vectors.cpp` [N4]-[N7] and [N9] (reuse, NULL,
  BUF_TOO_SMALL before consumption, zeroed outputs, n = SIZE_MAX/2, SIZE_MAX/2 messages,
  forged state header, oversized state length for each of the four consuming
  functions, NULL ctx with an oversized invdata) and every error vector through the ABI.

### 2026-12-02 - `ufsecp_bip445_*` (BIP-445 FROST signing, DRAFT spec) hostile-caller contract (paired with `include/ufsecp/ufsecp.h`)

Eight new stable functions implement BIP-445 "FROST Signing Protocol for BIP340
Signatures" (DRAFT, Version 0.12.1, reference implementation and vectors at
upstream commit `ba299badfbe647e670686de75578dd501a627028`); C ABI unit
`src/cpu/src/impl/ufsecp_bip445.cpp`, engine `src/cpu/src/bip445.cpp`. They are
separate from `ufsecp_frost_*`, which is unchanged.

- **Order of checks.** Each wrapper checks only NULL pointers and list counts,
  then calls `secp256k1::bip445`. That function runs the spec's checks in the
  reference's order, so the first failing spec condition is the one reported.
  No secret is parsed at the ABI gate ahead of a session check.
- **Zeroed outputs.** Every output buffer (`secnonce_out`, `pubnonce_out`,
  `aggnonce_out`, `psig32_out`, `sig64_out`, `tweaked_pk33_out`,
  `tweaked_xonly32_out`) is zeroed first whenever it is non-NULL, including when
  `ctx` is NULL. It therefore holds zeros after every failure. The optional
  `blame_out` / `culprit_out` are set to `UFSECP_BIP445_BLAME_NONE` / 0 on entry.
- **Secnonce (sign).** `ufsecp_bip445_sign` copies the 64-byte secnonce into
  an erasing holder and zeroes the caller's buffer before any other check. Even
  a NULL-argument reject consumes it. A second call with the same buffer fails
  with `UFSECP_ERR_BAD_INPUT` and "The first half of secnonce is out of range.".
- **NULL arguments.** A NULL `ctx`, required pointer, or required output ->
  `UFSECP_ERR_NULL_ARG`. A NULL data pointer with a nonzero count -> NULL_ARG:
  this covers `ids`/`u`, `tweaks32`/`n_tweaks`, `is_xonly`/`n_is_xonly`,
  `msg`/`msg_len`, `extra_in`/`extra_in_len`, `pubnonces`, `psigs`/`n_psigs`
  and `pubshares33`/`n`. Optional inputs where a NULL pointer means "absent":
  - nonce_gen: `secshare32`, `signer_id`, `pubshare33`, `thresh_pk_xonly32`,
    `msg` (absent differs from empty), `extra_in`;
  - sign, deterministic_sign and partial_sig_agg: `pubshares33`;
  - deterministic_sign: `aggothernonce66` (must be NULL iff u = 1) and
    `aux_rand32`.
- **Counts.** A list count above 65536 -> `UFSECP_ERR_BAD_INPUT` before any
  read. The spec bounds themselves (n <= 128, 1 <= t <= n, t <= u <= n) are
  reported with their spec messages.
- **extra_in length (nonce_gen).** `extra_in_len > 0xFFFFFFFF` ->
  `UFSECP_ERR_BAD_INPUT` ("The extra_in input is too long."), checked before
  `extra_in` is read or copied, with both outputs zeroed. The spec's 4-byte
  length prefix cannot encode it, so it is never truncated.
- **Error codes.**
  - A spec ValueError -> `UFSECP_ERR_BAD_INPUT`, and `ufsecp_last_error_msg()`
    returns the spec's exact message (for example "The ids list contains
    duplicate elements.", "The id at index 1 must satisfy 0 <= id <= n - 1.").
    Exceptions: an out-of-range secshare, or a secshare that does not match the
    signer's pubshare, -> `UFSECP_ERR_BAD_KEY`. An undecodable `thresh_pk33` or
    pubshare -> `UFSECP_ERR_BAD_PUBKEY`.
  - A spec InvalidContributionError -> `UFSECP_ERR_BAD_INPUT` with the culprit
    reported. `*blame_out = UFSECP_BIP445_BLAME_SIGNER` sets `*culprit_out` to
    the position in the input list. `UFSECP_BIP445_BLAME_COORDINATOR` is the
    spec's `signer_index = None`. The contribution kind is fixed per function:
    - nonce_agg, partial_sig_verify: pubnonce;
    - sign: aggnonce;
    - deterministic_sign: aggothernonce;
    - partial_sig_agg: psig.
  - partial_sig_verify: only a well-formed but invalid partial signature ->
    `UFSECP_ERR_VERIFY_FAIL`. This covers psig >= n and a failed equation.
    An undecodable pubnonce -> `UFSECP_ERR_BAD_INPUT`, blamed on its position
    (`UFSECP_BIP445_BLAME_SIGNER`). An undecodable pubshare ->
    `UFSECP_ERR_BAD_PUBKEY`.
  - A derived nonce of zero or a failed self-verification (negligible
    probability) -> `UFSECP_ERR_INTERNAL`.
- **Encodings.**
  - Points are 33-byte compressed encodings. The prefix must be 02 or 03, x < p,
    and x must be on the curve.
  - An aggnonce half may be 33 zero bytes, which is the point at infinity and
    valid per spec. A pubnonce half or an aggothernonce half may not.
  - Tweaks and psigs must be < n.
  - `is_xonly[i] != 0` marks an x-only tweak.
- **Tests.** `audit/test_bip445_vectors.cpp` (module `bip445_vectors`) runs
  every case of the 7 reference vector files through the ABI. It also runs the
  NULL / zero-output / reuse / culprit fixtures listed in
  `docs/EXPLOIT_TEST_CATALOG.md` (BIP445-V, BIP445-N1..N7).

### 2026-12-02 - `ufsecp_schnorr_halfagg_aggregate` / `_inc_aggregate` / `_verify` hostile-caller contract (paired with `include/ufsecp/ufsecp.h`)

Three new stable functions implement half-aggregation of BIP-340 signatures
per the DRAFT spec (BlockstreamResearch/cross-input-aggregation
`half-aggregation.mediawiki` at commit
`e44d77807fd9c2ed0f5c3cfb327a692a48056380`); C ABI unit
`src/cpu/src/impl/ufsecp_halfagg.cpp`, engine `src/cpu/src/halfagg.cpp`. Every
input is public; none of them takes a secret. Rows are packed: `pms` rows are
128 bytes (pubkey32 | msg32 | sig64), `pm` rows are 64 bytes (pubkey32 | msg32).

- **Zeroed output (aggregate / inc_aggregate).** `*aggsig_out_len` is the
  capacity on input. On every failure where `aggsig_out` and `aggsig_out_len`
  are both non-NULL, the whole capacity is zeroed and `*aggsig_out_len` is set
  to 0. This includes NULL `ctx`. With `aggsig_out_len` NULL the capacity is
  unknown and the buffer is left untouched. The result is built in a private
  buffer, so `aggsig_out` may alias `aggsig`.
- **NULL arguments.** NULL `ctx`, `aggsig_out` or `aggsig_out_len` ->
  `UFSECP_ERR_NULL_ARG`. A NULL data pointer with a nonzero count or length
  (`pms`, `pm_aggd`, `pms_to_agg`, `aggsig`) -> `UFSECP_ERR_NULL_ARG`. A count
  of zero is valid for every function, and its pointer may then be NULL. The
  spec's empty aggregate is 32 zero bytes.
- **Counts.** A total above `UFSECP_HALFAGG_MAX_SIGS` (65535) ->
  `UFSECP_ERR_BAD_INPUT`. For inc_aggregate the total is `n_aggd + n_to_agg`,
  and the check cannot wrap (`SIZE_MAX + 2` is rejected). Counts are checked
  before any size is computed and before any input is read, so an over-limit
  call never dereferences its arrays.
- **Buffer lengths.** For inc_aggregate, `aggsig_len != 32 * (n_aggd + 1)` ->
  `UFSECP_ERR_BAD_SIG`; for verify, `aggsig_len != 32 * (n + 1)` ->
  `UFSECP_ERR_BAD_SIG`. An output capacity below `32 * (total + 1)` ->
  `UFSECP_ERR_BUF_TOO_SMALL`, with the output zeroed.
- **Bad encodings (verify).**
  - A public key that is `>= p` or not on the curve -> `UFSECP_ERR_BAD_PUBKEY`.
  - An `r_i` that is `>= p` or not the x-coordinate of a curve point ->
    `UFSECP_ERR_BAD_SIG`.
  - `s >= n` -> `UFSECP_ERR_BAD_SIG`.
  - Well-formed inputs whose aggregate equation fails -> `UFSECP_ERR_VERIFY_FAIL`.
- **Aggregation does not validate signatures.** This follows the spec:
  aggregate and inc_aggregate copy `r` unchecked and reduce `s` mod n. An
  invalid input signature therefore yields an aggregate that verify rejects
  (or, in the spec's constructed "strange" case, accepts). Callers that need
  each signature to be valid must verify each one first.

Coverage: `audit/test_schnorr_halfagg_vectors.cpp` (module
`schnorr_halfagg_vectors`) runs every `tests.rs` vector and assertion through
the C++ API and the C ABI. It also checks NULL arguments for every pointer, the
output zeroing on each error path, an off-by-one capacity, over-limit and
wrapping counts, off-curve and `>= p` keys and `r`, `s >= n`, mismatched
lengths, in-place inc_aggregate, and C++ vs ABI parity.

### 2026-12-02 - `ufsecp_bip374_dleq_prove` / `ufsecp_bip374_dleq_verify` hostile-caller contract (paired with `include/ufsecp/ufsecp.h`)

Two new stable functions implement BIP-374 DLEQ proofs
(`src/cpu/src/impl/ufsecp_bip374.cpp`, engine `src/cpu/src/bip374.cpp`). They
are separate from, and wire-incompatible with, `ufsecp_zk_dleq_*`.

- **prove** (secret-bearing: `secret_a`). `proof_out` is zeroed first whenever
  it is non-NULL, so every failure leaves 64 zero bytes. NULL `ctx`,
  `secret_a`, `B33`, `aux_rand`, `G33` or `proof_out` -> `UFSECP_ERR_NULL_ARG`.
  `secret_a` is parsed strictly: zero or `>= n` -> `UFSECP_ERR_BAD_KEY`, never
  reduced. A `B33` or `G33` that is not a valid compressed curve point ->
  `UFSECP_ERR_BAD_PUBKEY`. `msg32` may be NULL (no message). A failed
  generation (nonce zero, failed self-verification) -> `UFSECP_ERR_INTERNAL`
  with the output still zero. The parsed scalar, the byte copies of `a` and
  `aux_rand` and the local proof are erased by RAII guards on every return path.
- **verify** (public inputs only, variable-time). NULL `ctx`, `A33`, `B33`,
  `C33`, `proof` or `G33` -> `UFSECP_ERR_NULL_ARG`. An invalid point ->
  `UFSECP_ERR_BAD_PUBKEY`. `e` or `s` `>= n` -> `UFSECP_ERR_BAD_INPUT`. A proof
  that does not verify -> `UFSECP_ERR_VERIFY_FAIL`.

Coverage: `audit/test_bip374_dleq_vectors.cpp` (module `bip374_dleq_vectors`)
runs every official CSV row through the C++ API and the C ABI, plus negative
fixtures (`a = 0` and `a >= n` through the C ABI with the zeroed
output checked, infinity and off-curve points, flipped `e`/`s`, wrong `m`,
swapped `B`/`C`).

### 2026-11-02 - MuSig2 session blob and key_agg input: caller contract stated (doc-only, paired with `include/ufsecp/ufsecp.h`)

No ABI or behaviour change. Two caller contracts that the header had not
stated are now written down:

- **Session blob is signer-local.** `ufsecp_musig2_partial_sign_v2` signs with
  the nonce coefficient `b` and challenge `e` stored in the session blob and
  does not re-derive them. This is the same contract as libsecp256k1's
  `secp256k1_musig_session` from `secp256k1_musig_nonce_process`. A hostile
  party that gets a signer to use a session it built picks `e`, and so picks
  what the signer signs. Each signer must therefore produce the session itself
  with `ufsecp_musig2_start_sign_session`, from the aggregate nonce it received
  and the message it intends to sign, and must never pass in a session received
  from a coordinator or peer. A wrong aggregate nonce from an untrusted
  aggregator only makes the final signature invalid, as BIP-327 allows.
- **`ufsecp_musig2_key_agg` reads `n * 33` bytes** (compressed BIP-327 plain
  public keys). The header used to say 32-byte x-only. A caller that follows
  the old text passes `n * 32` bytes and the function reads `n` bytes past them.

Coverage: the official BIP-327 key_agg vectors now run through the core in
`audit/test_musig2_bip327_vectors.cpp` (module `musig2_bip327`).

### 2026-09-22 - `ufsecp_release_process_resources` hostile-caller contract (GitHub #430, paired with `include/ufsecp/ufsecp.h`)

New C ABI entry point `void ufsecp_release_process_resources(void)`. It takes no
arguments, so there is no pointer, length or key for a hostile caller to feed; the
surface is call ordering:

- **Called before the library was ever used**: no-op. PRR-1.
- **Called twice in a row**, from the pristine or the used state: no-op the second
  time, no double free (the pointer is swapped to null under the construction
  mutex before the delete). PRR-1, PRR-4, PRR-7.
- **Any library call afterwards**: rebuilds lazily and returns the same results as
  before the release. PRR-5, PRR-6, PRR-7.
- **Called while another thread is inside the library**: undefined, and documented
  as such in the header. The worker threads are joined, so a caller doing this
  from inside a batch-verify callback would deadlock on itself; a concurrent
  verify could observe the generator table being freed. Not guarded, on purpose:
  a guard would cost every verify call a lock to protect a teardown path.
- **Called from `DllMain` or a static destructor**: may deadlock on the Windows
  loader lock (it joins threads). Documented; this is the exact reason the pool
  has no automatic destruction.
- **Independence from contexts**: does not touch any `ufsecp_ctx`, and
  `ufsecp_ctx_destroy` does not call it -- destroying one context must not free
  state another is using.

`docs/ABI_NEGATIVE_TEST_MANIFEST` requires only `success_smoke` for a
zero-argument function; covered by PRR-7.

### 2026-07-15 - `ufsecp_gpu_bip352_scan_batch_multispend` hostile-caller contract (GitHub issue #335, paired with `include/ufsecp/ufsecp_gpu.h`)

New GPU C ABI entry point `ufsecp_gpu_bip352_scan_batch_multispend`
(`scan_privkey32` SECRET, all other params public). Hostile-caller contract,
per parameter:

- **`ctx == NULL`**: `UFSECP_ERR_NULL_ARG` (no dispatch).
- **`scan_privkey32 == NULL`** (with `n_tweaks>0 && n_spend>0`): `UFSECP_ERR_NULL_ARG`.
- **`scan_privkey32` invalid** (all-zero, or `>= group order`, or
  `0xFF..FF`): `UFSECP_ERR_BAD_KEY`, `prefix64_out` fully zeroed. Covered by
  `audit/test_regression_opencl_bip352_scan_key_boundary.cpp` (SKB-1..5) and
  `audit/test_exploit_gpu_bip352_multispend_failclosed.cpp` (FC-6).
- **`spend_pubkeys33 == NULL`** (`n_spend>0`) / **`tweak_pubkeys33 == NULL`**
  (`n_tweaks>0`) / **`prefix64_out == NULL`**: `UFSECP_ERR_NULL_ARG`.
- **`n_tweaks == 0` or `n_spend == 0`**: valid no-op, `UFSECP_OK`, no output
  written — even with otherwise-degenerate/aliased pointers (FC-5).
- **`n_spend`, `n_tweaks`, or `n_tweaks * n_spend` too large** (overflow or
  `> kMaxGpuBatchN`/`kMaxBip352Spend`): `UFSECP_ERR_BAD_INPUT`. Checked
  redundantly at the C ABI layer AND independently inside each concrete
  `GpuBackend` (CUDA/OpenCL/Metal), since the backend virtual is a
  documented direct-call surface bypassing the ABI wrapper.
- **Malformed spend/tweak pubkey** (bad compressed-point prefix byte, or
  off-curve x-coordinate): does not fail the whole batch — the affected
  row/column's `prefix64` entry is `0`, all other rows/columns are computed
  normally (matches the pre-existing single-spend `ufsecp_gpu_bip352_scan_batch`
  contract).
- **Pointer-range overlap** between `prefix64_out` and any of
  `scan_privkey32`/`spend_pubkeys33`/`tweak_pubkeys33`: `UFSECP_ERR_BAD_INPUT`,
  rejected BEFORE the pre-dispatch output-zeroing step (an aliased output
  buffer's zeroing would otherwise corrupt input data the backend reads
  immediately afterward). Overflow-safe range-overlap check
  (`ranges_overlap()`, `src/cpu/src/ufsecp_gpu_impl.cpp`). Exact alias and
  partial (start/end) overlap are both rejected; disjoint buffers are never
  false-positive-rejected. Covered by FC-1..4 in
  `audit/test_exploit_gpu_bip352_multispend_failclosed.cpp`.
- **Backend/driver failure at any stage** (kernel init, kernel-argument
  binding, launch, finish/synchronize, readback): non-OK return,
  `prefix64_out` fully zeroed for its entire validated size — never a
  partial/torn output row. On OpenCL this is proven by DETERMINISTIC RUNTIME
  fault injection (not a source-text check): `SW-FI-PROBE-1..8`
  (mechanism-level, GPU-independent proof the injector itself works, all 18
  sites individually injectable) and `SW-FI-E2E-1..2` (real end-to-end,
  bounded-timeout, `clFinish` site) in
  `audit/test_exploit_gpu_bip352_multispend_failclosed.cpp`; **round 3
  (2026-07-16) extended the real end-to-end proof to all 18 documented
  control-call stages individually** (command-queue/work-group queries, all
  11 `clSetKernelArg` calls across both kernel launches, both
  `clEnqueueNDRangeKernel` launches, `clFinish`, `clEnqueueReadBuffer`) — a
  round-2 gap review flagged (only `clFinish` had real end-to-end coverage;
  every other site was only proven at the injector-mechanism level). Each
  site is armed, dispatched through the real public ABI, confirmed hit,
  confirmed non-OK, confirmed `prefix64_out` fully zeroed — verified on this
  machine's RTX 5060 Ti, `Result: 37 passed, 0 failed, 0 inconclusive`, see
  `audit/test_exploit_opencl_bip352_control_call_failclosed.cpp`. The
  `SITE_QUEUE_INFO`/`SITE_WG_INFO_*` queries also no longer fall back to a
  default work-group size on failure (round 2 left this fail-open; round 3
  fixed it). On Metal, a
  command-buffer dispatch failure is now propagated via
  `MetalRuntime::dispatch_sync_checked()` (round 2 — round 1 could only log
  it to stderr and silently proceed) and fails closed identically; runtime
  confirmation on real Apple hardware remains
  `METAL_RUNTIME_CONFIRMATION_PENDING` (no macOS machine in this
  development environment — see `benchmarks/github_issue_335/macos_replay.sh`).
- **Same-context concurrent callers** (Metal): serialized by
  `bip352_pool_mtx_` covering the whole per-call span; no torn/corrupted
  output row observable across concurrent threads on one `MetalBackend`
  instance. Covered by `SW-BIP352-METAL-1/3`
  (`audit/test_gpu_bip352_scan.cpp`, advisory-skips without Metal hardware).
- **Context destroy+recreate** (Metal): no stale device-buffer reuse across
  a `shutdown()`+`init()` cycle (`shutdown()` now frees all three buffer
  pools, not just the MSM pool). Covered by `SW-BIP352-METAL-2`.

Coverage: `audit/test_gpu_bip352_scan.cpp` (SW-BIP352-4..14, SW-BIP352-M*,
SW-BIP352-METAL-1..3), `audit/test_exploit_gpu_bip352_multispend_failclosed.cpp`
(FC-1..7/10/11, SW-FI-PROBE-1..8, SW-FI-E2E-1..2),
`audit/test_exploit_gpu_bip352_scalar_limb_order.cpp`,
`audit/test_regression_opencl_bip352_scan_key_boundary.cpp` (SEC-002).

### 2026-06-22 - CPU batch-verify pool + decompress: no new secret-bearing ABI boundary

The 2026-06-22 batch-verify changes (persistent worker pool, fused parse+verify, FE52
point-only decompress) touch internal verify implementation only — no new ABI export and no
change to any secret-bearing boundary. Hostile-caller coverage for the affected verify entry
points (`ufsecp_ecdsa_verify_opaque_rows_mt` and the `ufsecp_lbtc_verify_*_mt` bridge
wrappers) is unchanged: NULL ctx/rows/results, `n == 0`, oversized counts, off-curve /
out-of-range public keys, and malformed signatures are all rejected fail-closed, and per-row
verdicts under `_mt` are bit-identical to serial at every thread count (covered by
`test_lbtc_bridge`).

### 2026-06-13 - Opaque ECDSA ABI compatibility

`include/ufsecp/ufsecp.h` now exposes opaque ECDSA helpers for consumers whose
public signature type stores copied libsecp-compatible
`secp256k1_ecdsa_signature` scalar storage: compact↔opaque conversion,
opaque low-S normalization, single verify, column batch verify, and strided-row
verify. These APIs reject NULL pointers, zero/invalid scalar limbs, malformed
compressed public keys, oversized batch counts, and undersized row strides. The
verify APIs return per-row verdict bytes for batch/row calls; malformed rows are
reported as invalid verdicts rather than aborting the whole batch.

`include/ufsecp/ufsecp_gpu.h` also exposes
`ufsecp_gpu_ecdsa_verify_opaque_rows`; `ufsecp_gpu_ecdsa_verify_lbtc_rows` is a
compatibility alias. Hostile-caller quartet coverage is in
`audit/test_gpu_abi_gate.cpp`: NULL context/buffer rejection, `count=0`
zero-edge, `stride < 129` invalid-content rejection, and valid opaque-row smoke
when GPU hardware is present.

Coverage: `audit/test_ffi_round_trip.cpp` checks compact↔opaque conversion,
high-S normalization, single verify, column batch, and strided-row batch;
`audit/test_c_abi_negative.cpp` checks NULL/zero/invalid argument contracts;
`compat/libbitcoin_bridge/tests/test_lbtc_bridge.cpp` checks libbitcoin opaque
rows and columns are accepted without rewriting caller-owned signatures.

### 2026-06-06 - GPU C ABI fail-closed output contract

`include/ufsecp/ufsecp_gpu.h` and `src/cpu/src/ufsecp_gpu_impl.cpp` now
document and enforce a hostile-caller fail-closed contract for result-bearing
GPU C ABI calls:

- Output buffers are cleared to zero/invalid defaults before backend dispatch.
- If a backend returns non-OK, the same output buffers are cleared again before
  the ABI returns to the caller.
- The in-place collect APIs are excluded because `key_buffer` is caller-owned
  verdict-marker state used for CPU fallback; it is not a secret buffer.

This prevents a hostile or buggy caller from observing stale or partial GPU
results after failures in generator multiplication, batch verification, ECDH,
Hash160, MSM, FROST partial verification, ecrecover, ZK verification,
Bulletproof verification, BIP-324 AEAD, SNARK witness helpers, or BIP-352 scan.

BIP-352 scan is now explicitly hostile-input hardened at the C ABI and backend
boundary: zero or order-or-larger scan keys fail with `UFSECP_ERR_BAD_KEY` /
`GpuError::BadKey`, invalid spend/tweak public keys fail before kernel use, and
`prefix64_out` remains zero on failure. CUDA, OpenCL, and Metal additionally
erase uploaded scan-key or scan-plan buffers before device memory release.

Coverage: `audit/test_gpu_host_api_negative.cpp` checks NULL/invalid content
and fail-closed output behavior; `audit/test_gpu_bip352_scan.cpp` checks
BIP-352 zero/order scan key rejection and prefix clearing; and
`audit/test_exploit_gpu_bip352_key_erase.cpp` source-scans CUDA/OpenCL
scan-key/plan erasure.

### 2026-06-02 - failure-path output zeroing + recover overflow guard (review fixes)

ABI/shim hardening from the 2026-06-01 review tightens the hostile-caller
contract at the C boundary (`include/ufsecp/ufsecp.h` and the libsecp256k1 shim):

- **Failure-path output zeroing (PASS-COMPAT-001/002/004).** On any FAILED
  operation the output buffer is zeroed before return, matching upstream:
  `secp256k1_ec_seckey_negate/_tweak_add/_tweak_mul` zero the caller's seckey
  (`shim_seckey.cpp`); `secp256k1_ecdsa_recover` zeros the output pubkey
  (`shim_recovery.cpp`); `secp256k1_xonly_pubkey_tweak_add` zeros the output
  pubkey (`shim_extrakeys.cpp`). A hostile caller cannot read a stale/partial
  key or pubkey out of a failed call.
- **ECDSA recover overflow guard (bbhunt-001).** `ecdsa_recover` (CPU + shim +
  ABI + CUDA/OpenCL kernels) rejects any `r >= (p - n)` in the recid&2 branch,
  matching upstream `secp256k1_ecdsa_sig_recover`. A hostile caller crafting
  `recid&2` with `r ∈ [p-n, n)` can no longer obtain a bogus public key returned
  as success — recovery returns failure (0), as upstream does.
- **Constant-time variable-base scalar mul (CT-CRYPTO-001).**
  `secp256k1::ct::scalar_mul(Point,Scalar)` (reached from ECDH /
  `ec_seckey_tweak_mul`) no longer branches on the secret GLV sign bit; the GLV
  "v" half-scalars are built with a branchless masked select.
- **ABI version contract.** `ufsecp_abi_version()` returns `4` (== `PROJECT_VERSION_MAJOR`);
  all bindings pin `EXPECTED_ABI = 4` and fail closed at context creation on
  mismatch — a mismatched/hostile binding cannot construct a context.

Coverage: `audit/test_regression_recover_rplus_n_overflow` (REC-1..4),
`audit/test_regression_ct_glv_make_v_branchless` (CT-GLV-1..3),
`compat/libsecp256k1_shim/tests/shim_test.cpp`
(`test_seckey_failure_clear` + `test_passcompat_failure_clear`),
`ci/check_abi_version_sync.py`.

### 2026-05-28 — batch parallel dispatch: hostile-caller contract

`ufsecp_ecdsa_sign_batch` / `ufsecp_schnorr_sign_batch` (ABI layer in
`src/cpu/src/ufsecp_impl.cpp`): a hostile caller supplying overlapping or
aliased `sigs64_out` / `privkeys32` / `msgs32` buffers triggers undefined
behaviour at the C layer (same as any other buffer-overlap violation). The
parallel path does not create new aliasing vulnerabilities: threads operate on
non-overlapping slot-index ranges computed at entry. On first error the entire
`sigs64_out` is zeroed before return — a hostile caller cannot read a partial
valid signature out of a failed batch call.

### 2026-05-24 — v9 RT-002 / TASK-002: Adaptor signing DPA blinding

`src/cpu/src/adaptor.cpp`: every secret-scalar generator multiplication
now uses `ct::generator_mul_blinded(...)` (was `ct::generator_mul(...)`):
- `schnorr_adaptor_sign` long-term key derivation `P = sk*G`.
- `ecdsa_adaptor_sign` secret nonce derivation `base_nonce = k*G`.
A hostile caller observing power/EM traces cannot recover `sk` or the
adaptor `k` from a single trace; the blinding mask is applied when
`secp256k1_context_randomize()` has been called. Verifier-facing ABI
behaviour is unchanged — these are micro-architectural side-channel
hardening only.

Hostile-caller coverage: `audit/test_regression_adaptor_blinded_nonce.cpp`
adds `test_adaptor_blinded_all_secret_sites_source_scan` enforcing the
presence of `generator_mul_blinded` and the absence of any bare
`ct::generator_mul(k)` / `ct::generator_mul(private_key)` in the adaptor
source.

### 2026-05-24 — v9 RT-006/-007/-014/-015 / TASK-022: secret stack residue bundle

CPU signing paths hardened against secret residue on the stack frame
after the function returns:

- `schnorr_sign(const Scalar&)` / `schnorr_sign_verified(const Scalar&)`
  (`src/cpu/src/schnorr.cpp:502,511`): raw-key overloads now
  `secure_erase(&kp.d, ...)` after the sub-call returns. A hostile
  caller that scrapes its caller's stack frame after the call returns
  finds only zeros where the negated signing scalar used to live.
- `bip32::derive_child` (`src/cpu/src/bip32.cpp:414`): uses CT
  `child_scalar.is_zero_ct()` on the secret-derived child scalar —
  closes a probabilistic timing side-channel on the
  (extremely unlikely) wraparound case.
- FROST `derive_scalar` / `derive_scalar_pair`
  (`src/cpu/src/frost.cpp:60-106`): SHA256 state, tag hash, and the
  finalized hash buffer are all securely erased before return; they
  incorporate the seed (secret material) into a stack-resident state.
- `ecdsa_adaptor_sign` degenerate-r early return
  (`src/cpu/src/adaptor.cpp:311`): pre-erases `k`, `binding`, and
  `R_x_bytes` before returning the zero sentinel — the success-path
  erase block is unreachable from this branch.

Hostile-caller coverage:
`audit/test_regression_secret_stack_residue_v9.cpp` source-scans every
affected function for the required erase / CT-predicate calls and
round-trips the schnorr raw-key overloads. 16/16 checks pass on the
patched code; pre-fix code would fail the four source-scan assertions.

### 2026-05-24 — v9 RT-001 / TASK-001: MuSig2 v1 partial_sign hard-fail

`ufsecp_musig2_partial_sign` (v1) at
`src/cpu/src/impl/ufsecp_musig2.cpp:203` now returns
`UFSECP_ERR_DEPRECATED_API` (new error code 12) on every call. The output
buffer is zeroed and the `secnonce` is securely erased on the reject path
to protect callers that ignore the return code from accidental nonce
reuse. NULL-arg validation still takes precedence — a NULL `ctx` /
`secnonce` / `privkey` / `keyagg` / `session` / `partial_sig32_out` still
returns `UFSECP_ERR_NULL_ARG`, preserving argument-discipline coverage.

Rationale (v9 RT-001): the v1 ABI cannot enforce the Rule-13
privkey↔signer_index cross-check because the keyagg blob does not carry
per-signer pubkeys; the prior revision left this check silently disarmed.
Callers must migrate to `ufsecp_musig2_partial_sign_v2`, which carries
the `pubkeys[]` array and validates the binding in constant time at the
ABI boundary.

Hostile-caller coverage added:
`audit/test_regression_musig2_v1_partial_sign_deprecated.cpp` —
verifies the reject path, the output-zero and secnonce-erase invariants,
the NULL-arg precedence, and confirms v2 is unaffected.

### 2026-05-22 — TASK-007: ufsecp_musig2_partial_sign v1 ABI deprecation restored (SUPERSEDED 2026-05-24)

`include/ufsecp/ufsecp.h` `ufsecp_musig2_partial_sign` once again carries
`UFSECP_DEPRECATED(...)` directing callers to
`ufsecp_musig2_partial_sign_v2()` for the safe path. The attribute was
previously dropped to keep -Werror builds green; this commit's compromise:
* v2's internal delegation to v1 (already validated) is wrapped in a
  `#pragma GCC diagnostic ignored "-Wdeprecated-declarations"` push/pop;
* seven audit-test files that intentionally call v1 to verify the ABI
  contract get per-source `-Wno-deprecated-declarations` via
  `set_source_files_properties` in `audit/CMakeLists.txt`
  (test_adversarial_protocol, test_ffi_round_trip,
  test_regression_musig2_abi_signer_index, test_regression_musig2_zero_psig,
  test_exploit_musig2_nonce_erasure_le32_ecdh,
  test_exploit_musig2_parallel_session_cross,
  test_exploit_musig2_partial_forgery).
External callers get the compile-time warning that points them at v2 —
loud, unambiguous, and impossible to miss; internal call sites stay
buildable under -Werror.

Documents the hostile-caller test coverage for the C ABI (`ufsecp_*` functions). All tests are in `audit/test_adversarial_protocol.cpp`:
- Section G (FFI Hostile-Caller) — original 97-function coverage
- Section H (New ABI Surface Edge Cases) — 26 additional functions added in v3.22+

Secret-bearing ABI boundary changes are under stricter change control:
`ci/check_secret_path_changes.py` requires paired updates to this document
and `docs/SECURITY_CLAIMS.md` whenever secret-bearing ABI surfaces change.

---

## Attack Vectors Tested

| Vector | Test ID | Description | Functions covered |
|--------|---------|-------------|-------------------|
| **Null context** | G.1 | Pass `ctx = NULL` | All 97 functions |
| **Null output pointer** | G.2 | Valid inputs but `out = NULL` | sign, pubkey_create, ecdh, bip32, addresses |
| **Null input pointer** | G.3 | `privkey = NULL`, `sig = NULL`, `pubkey = NULL` | sign, verify, ecdh, parse |
| **All-zero private key** | G.4 | `privkey = {0}` (scalar == 0) | seckey_verify, sign, pubkey_create |
| **All-0xFF private key** | G.5 | `privkey = {0xFF..FF}` (scalar > n) | seckey_verify, sign, pubkey_create |
| **Invalid pubkey prefix** | G.6 | Prefix byte `0x00`, `0x01`, `0x05`, `0xFF` | pubkey_parse, ecdsa_verify, ecdh |
| **Off-curve pubkey** | G.7 | Valid prefix `0x02` + random x not on curve | pubkey_parse, ecdsa_verify |
| **Zero signature (r=0, s=0)** | G.8 | 64 zero bytes as compact sig | ecdsa_verify, ecdsa_recover |
| **Max scalar signature** | G.9 | r = n, s = n (>= order) | ecdsa_verify, schnorr_verify |
| **Malformed DER** | G.10 | Truncated, wrong tags, long-form length, trailing bytes | ecdsa_sig_from_der |
| **Empty batch arrays** | G.11 | `count = 0` with valid pointers | ecdsa_batch_verify, schnorr_batch_verify |
| **Single-element batch** | G.12 | `count = 1` (edge case) | ecdsa_batch_verify, schnorr_batch_verify |
| **Oversized batch count** | G.13 | `count = UINT32_MAX` with small buffer | ecdsa_batch_verify, schnorr_batch_verify |
| **Undersized pubkey buffer** | G.14 | 32 bytes instead of 33 for compressed | pubkey_parse |
| **Undersized sig buffer** | G.15 | 63 bytes instead of 64 for compact | ecdsa_verify |
| **Overlapping input/output** | G.16 | `privkey == out_pubkey` (aliased pointers) | pubkey_create |
| **Invalid WIF string** | G.17 | Non-base58 chars, wrong checksum, truncated | wif_decode |
| **Invalid mnemonic** | G.18 | Wrong checksum, non-wordlist words, empty | bip39_validate |
| **Invalid BIP-32 path** | G.19 | Empty, missing `m/`, negative index, overflow | bip32_derive_path |
| **ECIES hostile inputs** | G.20 | Zero-length plaintext, truncated envelope (<82B), wrong HMAC, corrupted ciphertext, oversized (1MB) | ecies_encrypt, ecies_decrypt |

---

## Coverage Matrix by Error Code

| Error code | What triggers it | Hostile-caller test? |
|------------|-----------------|---------------------|
| `ERR_NULL_ARG` (1) | Any NULL pointer argument | G.1, G.2, G.3 |
| `ERR_BAD_KEY` (2) | privkey == 0 or >= n | G.4, G.5 |
| `ERR_BAD_PUBKEY` (3) | Bad prefix, off-curve, x >= p, infinity | G.6, G.7, G.14 |
| `ERR_BAD_SIG` (4) | r/s == 0 or >= n, malformed DER | G.8, G.9, G.10, G.15 |
| `ERR_BAD_INPUT` (5) | Wrong length, invalid format, bad count | G.11-G.14, G.17-G.19 |
| `ERR_VERIFY_FAIL` (6) | Signature verification failed (valid format, wrong key) | Standard verify tests |
| `ERR_ARITH` (7) | Scalar overflow during tweak | Tweak tests |
| `ERR_BUF_TOO_SMALL` (10) | Output buffer insufficient | G.14, ECIES |

---

## Additional Coverage (beyond section G)

| Source | Hostile patterns | Check count |
|--------|-----------------|-------------|
| `test_fuzz_parsers.cpp` | 580K+ random malformed pubkeys + DER sigs | ~580,000 |
| `test_fuzz_address_bip32_ffi.cpp` | Random invalid addresses, WIF, BIP-32 paths, BIP-39 | ~83,000 |
| `test_wycheproof_ecdsa.cpp` | Boundary r/s, bit-flipped sigs, invalid DER | 500+ vectors |
| `test_wycheproof_ecdh.cpp` | Infinity, twist, off-curve, zero key | 200+ vectors |
| `test_ecies_regression.cpp` | Wrong key, truncated, empty, 1MB, overlapping | 85 checks |
| `test_ffi_round_trip.cpp` | Full round-trip all 97 functions with valid inputs | 286 calls |
| `test_fault_injection.cpp` | Bit-flip in scalar/point/signature mid-computation | 50+ checks |

---

## Section H: New ABI Surface Edge Cases (v3.22+)

A gap analysis found 26 `ufsecp_*` functions with no dedicated edge-case tests.
All gaps are closed by `test_h1_*`–`test_h12_*` in `test_adversarial_protocol.cpp`.

| Test ID | Functions | Coverage |
|---------|-----------|----------|
| H.1 | `ufsecp_ctx_size` | positive-size smoke |
| H.2 | `ufsecp_aead_chacha20_poly1305_encrypt`, `ufsecp_aead_chacha20_poly1305_decrypt` | NULL guards, bad-tag, wrong-nonce, zero-length roundtrip |
| H.3 | `ufsecp_ecies_encrypt/decrypt` | NULL guards, off-curve pubkey, tampered envelope |
| H.4 | `ufsecp_ellswift_create/xdh` | NULL guards, zero privkey, symmetric shared secret |
| H.5 | `ufsecp_eth_address_checksummed`, `ufsecp_eth_personal_hash` | NULL guards, undersized buffer |
| H.6 | `ufsecp_pedersen_switch_commit` | NULL guards, prefix byte validation |
| H.7 | `ufsecp_schnorr_adaptor_extract` | NULL guards, zero inputs |
| H.8 | `ufsecp_ecdsa_sign_batch`, `ufsecp_schnorr_sign_batch` | NULL ctx/msgs/keys/output, count=0 |
| H.9 | `ufsecp_bip143_sighash`, `ufsecp_bip143_p2wpkh_script_code` | NULL guards, OP_DUP OP_HASH160 PUSH20 format |
| H.10 | `ufsecp_bip144_txid/wtxid/witness_commitment` | NULL guards, determinism |
| H.11 | `ufsecp_segwit_is_witness_program`, `ufsecp_segwit_parse_program`, `ufsecp_segwit_p2wpkh_spk`, `ufsecp_segwit_p2wsh_spk`, `ufsecp_segwit_p2tr_spk`, `ufsecp_segwit_witness_script_hash` | NULL guards, format correctness, non-witness rejection |
| H.12 | `ufsecp_taproot_keypath_sighash`, `ufsecp_tapscript_sighash` | NULL guards, count=0, OOB index, determinism |

---

## Section I: Remaining ABI Surface (v3.23+)

A second gap analysis found 8 `ufsecp_*` functions with zero edge-case coverage, plus
shallow batch-verify paths. All gaps are closed by `test_i1_*`–`test_i5_*` in
`test_adversarial_protocol.cpp`.

| Test ID | Functions | Coverage |
|---------|-----------|----------|
| I.1 | `ufsecp_ctx_clone`, `ufsecp_last_error_msg` | NULL guards, independent clone (results match), error state propagation |
| I.2 | `ufsecp_pubkey_parse`, `ufsecp_pubkey_create_uncompressed` | NULL guards, bad prefix/length, 0x04 output format, compressed round-trip |
| I.3 | `ufsecp_ecdsa_sign_recoverable`, `ufsecp_ecdsa_recover` | NULL guards (all 4 args), recid in [0,3], recovery round-trip, invalid recid rejection |
| I.4 | `ufsecp_ecdsa_sign_verified`, `ufsecp_schnorr_sign_verified` | NULL guards, zero privkey, output verified via ecdsa_verify / schnorr_verify |
| I.5 | `ufsecp_schnorr_batch_verify`, `ufsecp_ecdsa_batch_verify`, `ufsecp_batch_identify_invalid` | Valid entry passes, tampered sig fails, identify_invalid returns correct index, count=0 vacuously OK |
| I.5a | `ufsecp_ecdsa_batch_verify_mt` | NULL ctx/entries rejected; valid batch passes (smoke) and result is identical to serial for every thread count, including counts above the former 64-thread cap (no arbitrary upper limit; dynamic `std::vector<std::thread>` pool, reduced only to `hardware_concurrency`); tampered/invalid sig fails; count=0 (n=0) vacuously OK; max_threads=0 auto, 1 serial — public-data variable-time verify, threading has no side-channel relevance |
| I.5b | `ufsecp_schnorr_batch_verify_mt`, `ufsecp_ecdsa_verify_opaque_rows_mt` | Schnorr / opaque-row MT twins of I.5a: NULL ctx/entries/rows rejected; count=0 (n=0) vacuously OK; stride<129 (opaque-rows) → `UFSECP_ERR_BAD_INPUT`; valid batch result identical to the serial `ufsecp_schnorr_batch_verify` / `ufsecp_ecdsa_verify_opaque_rows` for every thread count; max_threads=0 auto, 1 serial — public-data variable-time verify, threading has no side-channel relevance (negatives in `test_c_abi_negative`; MT per-row parity + 4096-boundary in `test_lbtc_bridge`) |
| I.5c | `ufsecp_bch_schnorr_verify`, `ufsecp_bch_schnorr_batch_verify`, `ufsecp_bch_schnorr_batch_identify` | BCH 2019 Schnorr (not BIP-340), rows `pubkey33 \| msg32 \| sig64`: NULL ctx/entries rejected (`UFSECP_ERR_NULL_ARG`); n=0 (empty batch) OK; n > kMaxBatchN → `UFSECP_ERR_BAD_INPUT`; bad pubkey prefix/off-curve → `UFSECP_ERR_BAD_PUBKEY`; r >= p, s >= n, s == 0 → `UFSECP_ERR_BAD_SIG`; one tampered entry → `UFSECP_ERR_VERIFY_FAIL`; identify returns per-entry verdicts equal to the single verifies and zeroes every result on a structural error (fail closed). Public-data variable-time verify (`audit/test_bch_schnorr_differential.cpp` `test_abi_batch`) |
| I.5d | `ufsecp_gpu_bch_schnorr_verify_batch` | GPU twin of I.5c with per-item results and the `ufsecp_gpu_schnorr_verify_batch` contract: NULL ctx → `UFSECP_ERR_NULL_ARG`; count=0 OK; count > kMaxGpuBatchN → `UFSECP_ERR_BAD_INPUT`; `out_results` (when non-NULL) is cleared before the pointer checks, then NULL msgs/pubkeys/sigs/results → `UFSECP_ERR_NULL_ARG`; a non-canonical SEC1 key makes only its own item 0; every item equals `ufsecp_bch_schnorr_verify` on valid and invalid inputs (`audit/test_gpu_host_api_negative.cpp`, `audit/test_gpu_abi_gate.cpp`, `audit/test_gpu_ops_equivalence.cpp`) |
| I.6 | `ufsecp_context_randomize` | NULL ctx rejected; zero-seed (all-zero 32 bytes) accepted — clears/resets blinding; valid random seed succeeds (smoke); signing after randomize produces valid signature |
| I.7 | `ufsecp_ecdsa_sign` with non-NULL `noncefp` | NULL noncefp treated as RFC 6979 default; custom noncefp returning valid scalar succeeds; custom noncefp returning zero scalar triggers retry; output valid after custom nonce |

---

## Section J: GPU C ABI (v3.24+)

`test_gpu_host_api_negative.cpp` and `test_gpu_abi_gate.cpp` cover all 22
`ufsecp_gpu_*` functions without requiring GPU hardware (GPU-only smoke paths run
when a device is present). Both files are integrated into the unified audit runner
(modules `gpu_api_negative` and `gpu_abi_gate`).

| Test File | Checks | Coverage |
|-----------|--------|----------|
| `test_gpu_host_api_negative` | 38 | NULL ctx for all batch ops; NULL ctx_out / info_out; ctx_create with backend 0/99/255; is_available/device_count for invalid backend; count=0 no-ops; NULL buffers + count>0; invalid device index; GPU error strings (7 codes); backend name edge cases (0, 99, 0xFFFFFFFF) |
| `test_gpu_abi_gate` | 39 | Backend count/ids/names (CUDA/OpenCL/Metal/none/invalid); device_info null guard + invalid backend + available device; ctx_create null/invalid/valid lifecycle; ctx_destroy(nullptr) no-crash; last_error/last_error_msg(nullptr); NULL buffer batch ops; error_str(OK/UNAVAILABLE/UNSUPPORTED/999); GPU ops if available (1*G smoke, count=0, NULL-scalar failure); `ufsecp_gpu_is_ready` NULL guard (returns 0) + valid ctx succeeds (smoke, returns 1) |

**J.collect — `ufsecp_gpu_ecdsa_verify_collect` / `ufsecp_gpu_schnorr_verify_collect`**
(libbitcoin bridge, PUBLIC-DATA; `key_buffer` carries only opaque verdict markers,
never secret material). Hostile-caller quartet in `test_gpu_abi_gate.cpp`:

| Function | null | zero | invalid | smoke |
|----------|------|------|---------|-------|
| `ufsecp_gpu_ecdsa_verify_collect`   | NULL ctx and NULL buffer → `UFSECP_ERR_NULL_ARG` | count=0 → no-op OK (zero-edge) | oversized count > cap → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid signature zeroes its 1-byte verdict (success, when GPU present) |
| `ufsecp_gpu_schnorr_verify_collect` | NULL ctx → `UFSECP_ERR_NULL_ARG` | count=0 → no-op OK (zero-edge) | oversized count > cap → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid Schnorr signature zeroes its verdict (success smoke) |

**J.opaque-ecdsa — `ufsecp_gpu_ecdsa_verify_opaque_rows` /
`ufsecp_gpu_ecdsa_verify_lbtc_rows`** (PUBLIC-DATA; direct strided rows carrying
copied libsecp-compatible ECDSA opaque scalar storage). Hostile-caller quartet in
`test_gpu_abi_gate.cpp`:

| Function | null | zero | invalid | smoke |
|----------|------|------|---------|-------|
| `ufsecp_gpu_ecdsa_verify_opaque_rows` | NULL ctx / NULL rows / NULL output → `UFSECP_ERR_NULL_ARG` | count=0 → no-op OK (zero-edge) | stride < 129 → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid opaque row returns result 1 (success, when GPU present) |
| `ufsecp_gpu_ecdsa_verify_lbtc_rows` | NULL ctx / NULL rows / NULL output → `UFSECP_ERR_NULL_ARG` | count=0 → no-op OK (zero-edge) | stride < 129 → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | alias of `ufsecp_gpu_ecdsa_verify_opaque_rows`; same valid-row smoke path |

**J.lbtc-columns — `ufsecp_gpu_ecdsa_verify_lbtc_columns` /
`ufsecp_gpu_schnorr_verify_lbtc_columns`** (PUBLIC-DATA; column-major libbitcoin
batch layout — digests / pubkeys-or-xonly / signatures in separate parallel arrays,
no secret material). Guard order is `ctx` → `count==0` → `count>cap` → clear-output →
`NULL` buffers. Hostile-caller matrix in `test_c_abi_negative.cpp` (NEG-24 pins the
null-ctx fail-closed contract; NEG-25 adds the full quartet across both symbols):

| Function | null | zero | invalid | smoke |
|----------|------|------|---------|-------|
| `ufsecp_gpu_ecdsa_verify_lbtc_columns`   | NULL ctx / NULL digests / NULL output → `UFSECP_ERR_NULL_ARG`, out sentinel left untouched (fail-closed) | count=0 → no-op OK (zero-edge; `NULL_ARG` when no ctx can be created) | oversized count > cap (`1<<26`) → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid column batch verified when a GPU backend is present (smoke) |
| `ufsecp_gpu_schnorr_verify_lbtc_columns` | NULL ctx / NULL digests / NULL output → `UFSECP_ERR_NULL_ARG`, out sentinel left untouched (fail-closed) | count=0 → no-op OK (zero-edge; `NULL_ARG` when no ctx can be created) | oversized count > cap (`1<<26`) → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid x-only column batch verified when a GPU backend is present (smoke) |

For the collect APIs, backends without a native collect kernel (OpenCL/Metal)
return `Unsupported`; the libbitcoin bridge then falls back to the host-collapse
path (consensus-identical).

**J.lbtc-batch — `ufsecp_gpu_xonly_validate` / `ufsecp_gpu_commitment_verify` /
`ufsecp_gpu_tagged_hash`** (libbitcoin bridge, PUBLIC-DATA; no secret material on
these paths). CUDA, OpenCL, and Metal each dispatch native per-item on-device
kernels for all six ops in this family (no host-CPU fallback). Hostile-caller
quartet cross-checked against the libsecp shim in `tests/test_lbtc_commitment.cpp`
(section 9: GPU verdict == shim per row/key):

| Function | null | zero | invalid | smoke |
|----------|------|------|---------|-------|
| `ufsecp_gpu_xonly_validate`    | NULL ctx / NULL buffer → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | x ≥ p / off-curve key → result 0 (invalid/reject), matches shim xonly_parse | valid x-only key succeeds (smoke, GPU present) |
| `ufsecp_gpu_commitment_verify` | NULL ctx / any NULL column → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | corrupted tweaked_x / wrong parity / internal x ≥ p → result 0 (invalid/reject) | valid BIP-341 commitment succeeds (smoke); matches shim tweak_add_check |
| `ufsecp_gpu_tagged_hash`       | NULL ctx / NULL msgs → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | msg_len 0 or > 256 → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid TapBranch digest succeeds (smoke); matches shim tagged_sha256 |
| `ufsecp_gpu_pubkey_validate`   | NULL ctx / NULL buffer → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | bad prefix / x ≥ p / off-curve → result 0 (invalid/reject), matches shim ec_pubkey_parse | valid compressed pubkey succeeds (smoke, GPU present) |
| `ufsecp_gpu_tagged_hash_var`   | NULL ctx / NULL msgs / NULL lens → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | stride 0 or > 256 → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid TapLeaf per-item digest succeeds (smoke); matches shim tagged_sha256 |
| `ufsecp_gpu_hash256`           | NULL ctx / NULL inputs → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | input_len 0 or > 320 → `UFSECP_ERR_BAD_INPUT` (invalid/reject) | valid SHA256d digest succeeds (smoke); matches SHA256d reference |
| `ufsecp_gpu_hash256_var`       | NULL ctx / NULL inputs / NULL input_lens → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | stride 0 or > 4 MiB (`kMaxHash256VarStride`), or any `input_lens[i]==0`/`>stride` → `UFSECP_ERR_BAD_INPUT` (invalid/reject); out32 never partial/stale on reject | valid variable-length SHA256d digest succeeds (smoke, CUDA+OpenCL native); matches SHA256d reference (`audit/test_regression_hash256_var_batch.cpp`, `audit/test_exploit_hash256_var_bounds.cpp`) |
| `ufsecp_gpu_merkle_pair_hash` | NULL ctx / NULL left32 / NULL right32 / NULL out32 → `UFSECP_ERR_NULL_ARG` | n=0 → no-op OK (zero-edge) | n > kMaxGpuBatchN (1<<26) → `UFSECP_ERR_BAD_INPUT` (rejected before buffer dereference); out32 zeroed on NULL-left32/right32 reject (fail-closed: clear_output_bytes already ran); out32 left untouched on oversize-n reject (pre-clear_output_bytes) | valid Merkle pair batch succeeds (smoke, CUDA+OpenCL native); matches SHA256d oracle (`audit/test_regression_merkle_pair_hash.cpp`, `audit/test_exploit_merkle_pair_bounds.cpp`) |

**2026-07-08 — `ufsecp_gpu_merkle_pair_hash` added, no new secret-bearing surface**: same
PUBLIC-DATA / variable-time-only contract as `ufsecp_gpu_hash256_var` — Merkle tree
preimages are public on-chain data; no private key, nonce, or scalar is ever passed
through this path.

**2026-07-06 — `ufsecp_gpu_hash256_var` added, no new secret-bearing surface**: this
function shares the `include/ufsecp/ufsecp_gpu.h` header file with secret-bearing
GPU ops (e.g. `ufsecp_gpu_ecdh_batch`), which is why this doc is touched, but
`hash256_var` itself is PUBLIC-DATA only (Bitcoin tx/merkle-tree preimages) — no
private key, nonce, or scalar is ever passed through it, and it introduces no new
secret-bearing ABI boundary.

---

## Section K: Deep Session Security (v3.4+)

`audit/test_adversarial_protocol.cpp` (K.1-K.6) covers BIP324 session protocol
security and scalar arithmetic edge cases.  K.1-K.3 are conditionally compiled
under `SECP256K1_BIP324`; K.4-K.6 are always-on.

| Test ID | Functions | Coverage |
|---------|-----------|----------|
| K.1 | `ufsecp_bip324_create`, `ufsecp_bip324_handshake`, `ufsecp_bip324_encrypt`, `ufsecp_bip324_decrypt` | 10-packet round-trip with counter integrity; tampered ciphertext rejected |
| K.2 | same | Cross-session isolation: session B cannot decrypt session A's ciphertext |
| K.3 | `ufsecp_bip324_handshake` | Double-handshake rejection (calling handshake twice on the same session object) |
| K.4 | `ufsecp_seckey_tweak_add` | Arithmetic overflow: k+t≡0 (mod n) must fail; identity tweak t=0 is valid |
| K.5 | `ufsecp_seckey_tweak_add`, `ufsecp_seckey_tweak_mul` | Out-of-range tweaks (≥ n) rejected; zero tweak for mul rejected; valid n-1 tweak succeeds |
| K.6 | `ufsecp_ecdh`, `ufsecp_ecdh_raw`, `ufsecp_ecdh_xonly` | Semantic differentiation (all three produce distinct encodings); ECDH commutativity; bad pubkey rejection |

---

## Guarantee

Every `ufsecp_*` function is tested with at least:
1. Valid inputs (FFI round-trip)
2. NULL context (G.1)
3. NULL critical pointers (G.2, G.3)
4. Malformed domain-specific input (G.4-G.20 / H.1-H.12 / I.1-I.5 / J.1-J.2, per function category)

**Mandatory edge-case rule for new ABI functions** (enforced since v3.22):
Every new `ufsecp_*` function MUST be covered by all four checks below before
an audit release commits it to the coverage matrix:
1. NULL rejection for every pointer parameter
2. Zero-count / zero-length / zero-key rejection where the contract requires it
3. Invalid-content rejection (bad prefix, off-curve, truncated, wrong tag, OOB index)
4. A success smoke test with valid inputs

No function can crash, hang, or leak memory on any hostile input. All reject with the appropriate `ufsecp_error_t` and leave output buffers untouched.

---

## Section L: MuSig2 ABI v2 — Signer-Index Cross-Validation (2026-05-12)

`ufsecp_musig2_partial_sign_v2` is a new secret-bearing ABI function that performs
`privkey ↔ signer_index` cross-validation before signing. Hostile-caller coverage
is provided by `audit/test_regression_musig2_abi_signer_index.cpp` (SIV-1..7).

| Test ID | Function | Coverage |
|---------|----------|----------|
| SIV-1 | `ufsecp_musig2_partial_sign_v2` | NULL pointer rejection (ctx=NULL, pubkeys=NULL) → `UFSECP_ERR_NULL_ARG` |
| SIV-2 | `ufsecp_musig2_partial_sign_v2` | Zero-value privkey → `UFSECP_ERR_BAD_KEY` (via parse_bytes_strict_nonzero) |
| SIV-3 | `ufsecp_musig2_partial_sign_v2` | signer_index out-of-range (99 for 2-signer keyagg) → `UFSECP_ERR_BAD_INPUT` |
| SIV-4 | `ufsecp_musig2_partial_sign_v2` | Wrong signer_index (SK0 claiming index 1) → `UFSECP_ERR_BAD_KEY` |
| SIV-5 | `ufsecp_musig2_partial_sign_v2` | 3-of-3: all signers succeed with correct index → `UFSECP_OK` |
| SIV-6 | `ufsecp_musig2_partial_sign_v2` | 3-of-3: all signers fail with neighbour index → `UFSECP_ERR_BAD_KEY` |
| SIV-7 | `ufsecp_musig2_partial_sign_v2` | Full 2-of-2 round-trip → valid Schnorr signature (success smoke) |

**Nonce erase guarantee:** `secnonce` is zeroed via `ScopeSecureErase` on ALL exit
paths — including validation failure — to prevent nonce reuse even when the wrong
`signer_index` is supplied. This matches BIP-327 nonce-erasure requirements.

<!-- 2026-04-28: ufsecp_gpu.h docstring corrected — ufsecp_gpu_context_create → ufsecp_gpu_ctx_create. Phantom export removed from misuse_resistance gate. No hostile-caller contract changes. -->
<!-- 2026-05-12: SEC-001 fix — ufsecp_musig2_partial_sign_v2 added (Section L). Hostile-caller quartet documented above. -->
<!-- 2026-07-06: ufsecp_gpu.h section banner above the six J.lbtc-batch ops (xonly_validate, commitment_verify, tagged_hash, pubkey_validate, tagged_hash_var, hash256) corrected: CUDA, OpenCL, and Metal all provide native on-device implementations, no host-CPU fallback — matches the gpu_backend.hpp/BACKEND_ASSURANCE_MATRIX.md fix in the same-day AUDIT_CHANGELOG entry. Comment-only; no ABI/dispatch change. All six remain PUBLIC-DATA — hostile-caller quartet above is unaffected. -->
